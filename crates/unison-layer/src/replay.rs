//! Async replay: the twin's command recording runs on worker threads.
//!
//! The game's thread makes its own call, deep-copies what the command points
//! to (see `twin::Map::identity`) and queues the rest; a worker translates
//! the handles and calls the twin's driver.
//!
//! Workers: RECORDERS threads record command buffers, each command going to
//! the worker that owns its command buffer's pool (Vulkan wants a pool used
//! by one thread at a time; it also keeps each command buffer in order), and
//! one submit thread submits in the game's order, each submit after the
//! recorders finished everything queued before it.
//!
//! Commands are batched per recording thread and worker (one channel send
//! and at most one wake-up per batch): a batch goes out when it is full, when
//! a command buffer ends (it must be complete before any submit), and on
//! drain. Before anything that needs the twin's work queued so far (a pool
//! reset, the present's band, queue waits), the game's thread drains.
//!
//! Live settings `async_replay` (default off while it is measured) and
//! `replay_workers` (recorders in use, 1..=RECORDERS).

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Sender, TryRecvError};
use std::sync::{Mutex, OnceLock};

/// Recording workers (the submit thread comes on top).
pub const RECORDERS: usize = 3;
const SUBMITTER: usize = RECORDERS;
const WORKERS: usize = RECORDERS + 1;

/// Per worker: commands sent to it and done (drain waits until they meet;
/// commands still in a thread's unsent batch are not counted).
static QUEUED: [AtomicU64; WORKERS] = [const { AtomicU64::new(0) }; WORKERS];
static DONE: [AtomicU64; WORKERS] = [const { AtomicU64::new(0) }; WORKERS];
/// Deferring now (follows the live setting, switched only when drained).
static ON: AtomicBool = AtomicBool::new(false);
/// Game-thread time spent waiting in drain, since the last stats read.
pub static DRAIN_NS: AtomicU64 = AtomicU64::new(0);
/// Workers' busy time (summed), since the last stats read.
pub static WORK_NS: AtomicU64 = AtomicU64::new(0);
/// Submit thread time spent waiting for the recorders.
pub static SUBMIT_WAIT_NS: AtomicU64 = AtomicU64::new(0);
/// Recorder count in use (live setting `replay_workers`, 1..=RECORDERS).
static ACTIVE: AtomicUsize = AtomicUsize::new(RECORDERS);
/// Bumped when routing changes: cached routes of an older generation are
/// recomputed (every thread must agree on a command buffer's worker).
static GEN: AtomicU64 = AtomicU64::new(0);

/// Commands per batch before it is sent without waiting for a flush point.
const BATCH: usize = 256;

type Job = (&'static str, Box<dyn FnOnce() + Send>);

/// When a worker started its current batch (µs since START + 1; 0 = idle).
static BUSY_SINCE_US: [AtomicU64; WORKERS] = [const { AtomicU64::new(0) }; WORKERS];
static PANICS: AtomicU64 = AtomicU64::new(0);
static START: std::sync::LazyLock<std::time::Instant> =
    std::sync::LazyLock::new(std::time::Instant::now);

/// What a job is doing: 0 other, 1 waiting for the twin's map lock, 2 inside
/// the twin's driver (for the watchdog; the last writer wins).
static PHASE: AtomicU8 = AtomicU8::new(0);
#[inline]
pub fn phase(p: u8) {
    PHASE.store(p, Ordering::Relaxed);
}

/// Name of the job each worker is running (for the watchdog), lock-free.
static CURRENT_PTR: [std::sync::atomic::AtomicPtr<u8>; WORKERS] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; WORKERS];
static CURRENT_LEN: [AtomicUsize; WORKERS] = [const { AtomicUsize::new(0) }; WORKERS];
fn current(w: usize) -> &'static str {
    let p = CURRENT_PTR[w].load(Ordering::Relaxed);
    if p.is_null() {
        return "";
    }
    unsafe {
        std::str::from_utf8_unchecked(std::slice::from_raw_parts(
            p,
            CURRENT_LEN[w].load(Ordering::Relaxed),
        ))
    }
}

/// Makes a closure that holds raw pointers sendable. Everything it points to
/// is owned by the closure (copied into an Arena it captures) or is a
/// Vulkan handle, which may be used from any thread.
struct AssertSend<F>(F);
unsafe impl<F> Send for AssertSend<F> {}
impl<F: FnOnce()> AssertSend<F> {
    fn call(self) {
        (self.0)()
    }
}

thread_local! {
    /// This thread's commands not yet sent, per worker.
    static LOCAL: RefCell<[Vec<Job>; WORKERS]> = RefCell::new(std::array::from_fn(|_| Vec::new()));
    /// Command buffer -> worker, as this thread last computed it.
    static ROUTES: RefCell<crate::twin::FastMap<u64, (usize, u64)>> = RefCell::new(Default::default());
}

fn run_job(w: usize, name: &'static str, job: Box<dyn FnOnce() + Send>) {
    CURRENT_LEN[w].store(name.len(), Ordering::Relaxed);
    CURRENT_PTR[w].store(name.as_ptr() as *mut u8, Ordering::Relaxed);
    // A panicking job must not take its worker down (drain would wait
    // forever): log it and go on.
    if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)) {
        let msg = e
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| e.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        PANICS.fetch_add(1, Ordering::Relaxed);
        crate::log_line(format!(
            "Async replay: a twin command panicked ({name}): {msg}"
        ));
    }
}

fn senders() -> &'static [Mutex<Sender<Vec<Job>>>; WORKERS] {
    static S: OnceLock<[Mutex<Sender<Vec<Job>>>; WORKERS]> = OnceLock::new();
    S.get_or_init(|| {
        std::array::from_fn(|w| {
            let (tx, rx) = channel::<Vec<Job>>();
            std::thread::Builder::new()
                .name(if w == SUBMITTER {
                    "unison-replay-submit".into()
                } else {
                    format!("unison-replay-{w}")
                })
                .spawn(move || loop {
                    // Spin a little before sleeping: a busy stream of batches
                    // then never pays for a wake-up.
                    let mut batch = None;
                    for i in 0..20_000u32 {
                        match rx.try_recv() {
                            Ok(b) => {
                                batch = Some(b);
                                break;
                            }
                            Err(TryRecvError::Disconnected) => return,
                            Err(TryRecvError::Empty) => {
                                if i < 2_000 {
                                    std::hint::spin_loop();
                                } else {
                                    std::thread::yield_now();
                                }
                            }
                        }
                    }
                    let batch = match batch {
                        Some(b) => b,
                        None => match rx.recv() {
                            Ok(b) => b,
                            Err(_) => return,
                        },
                    };
                    let t0 = std::time::Instant::now();
                    BUSY_SINCE_US[w]
                        .store(START.elapsed().as_micros() as u64 + 1, Ordering::Relaxed);
                    for (name, job) in batch {
                        run_job(w, name, job);
                        DONE[w].fetch_add(1, Ordering::Release);
                    }
                    BUSY_SINCE_US[w].store(0, Ordering::Relaxed);
                    WORK_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                })
                .expect("replay thread");
            Mutex::new(tx)
        })
    })
}

/// Send this thread's batches to the workers.
pub fn flush() {
    let batches = LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        std::array::from_fn::<Vec<Job>, WORKERS, _>(|w| std::mem::take(&mut l[w]))
    });
    for (w, b) in batches.into_iter().enumerate() {
        if !b.is_empty() {
            let tx = senders()[w].lock().unwrap();
            QUEUED[w].fetch_add(b.len() as u64, Ordering::Relaxed);
            let _ = tx.send(b);
        }
    }
}

/// Commands are being deferred to the workers. When deferring has just been
/// switched off, this thread's leftovers are run first (order is kept).
#[inline]
pub fn deferring() -> bool {
    if ON.load(Ordering::Relaxed) {
        return true;
    }
    if LOCAL.with(|l| l.borrow().iter().any(|v| !v.is_empty())) {
        drain_at("switching off");
    }
    false
}

/// The recorder for a command buffer: by its pool, so one pool is only ever
/// used by one worker (deterministic, so every thread agrees).
fn route(cb: u64) -> usize {
    let n = ACTIVE.load(Ordering::Relaxed).clamp(1, RECORDERS);
    let gen = GEN.load(Ordering::Relaxed);
    let old = ROUTES.with(|r| r.borrow().get(&cb).copied());
    if let Some((w, g)) = old {
        if g == gen {
            return w;
        }
    }
    let pool = crate::twin::pool_of(cb);
    if pool == 0 {
        UNKNOWN_POOL.fetch_add(1, Ordering::Relaxed);
    }
    let w = pool_route(if pool != 0 { pool } else { cb }, n);
    // The command buffer moves to another worker (the worker count changed):
    // what this thread queued for it on the old one must run first, or its
    // commands would be recorded out of order (measured: device lost).
    if let Some((w_old, _)) = old {
        if w_old != w {
            drain_at("route change");
        }
    }
    ROUTES.with(|r| r.borrow_mut().insert(cb, (w, gen)));
    w
}

/// Commands whose command buffer's pool was unknown (routed by the buffer).
pub static UNKNOWN_POOL: AtomicU64 = AtomicU64::new(0);

/// Command buffers or pools came or went: every thread's cached routes are
/// recomputed (a handle can come back in another pool).
pub fn invalidate_routes() {
    GEN.fetch_add(1, Ordering::Relaxed);
}

fn pool_route(key: u64, n: usize) -> usize {
    ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize) % n
}

/// Queue a job on the worker that owns game command pool `pool`.
pub fn push_pool<'a, F: FnOnce() + 'a>(pool: u64, name: &'static str, f: F) {
    let n = ACTIVE.load(Ordering::Relaxed).clamp(1, RECORDERS);
    enqueue(pool_route(pool, n), name, f);
}

/// Forget a command buffer's route (the handle may come back in another pool).
pub fn forget(cb: u64) {
    let _ = ROUTES.try_with(|r| r.borrow_mut().remove(&cb));
}

fn enqueue<'a, F: FnOnce() + 'a>(w: usize, name: &'static str, f: F) {
    let a = AssertSend(f);
    let job: Box<dyn FnOnce() + Send + 'a> = Box::new(move || a.call());
    let job: Box<dyn FnOnce() + Send> = unsafe {
        std::mem::transmute::<Box<dyn FnOnce() + Send + 'a>, Box<dyn FnOnce() + Send>>(job)
    };
    let full = LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        l[w].push((name, job));
        l[w].len() >= BATCH
    });
    if full {
        flush();
    }
}

/// Queue a twin command recorded into game command buffer `cb` (runs on
/// that buffer's worker, in order).
///
/// The closure may hold pointers typed with a call's lifetime: what they
/// point to must be owned by the closure (an Arena it captures), which the
/// generated hooks guarantee. Hence the lifetime is erased here.
pub fn push<'a, F: FnOnce() + 'a>(cb: u64, name: &'static str, f: F) {
    enqueue(route(cb), name, f);
}

/// Queue a twin submit: on the submit thread, after the recorders finished
/// everything sent to them so far (this thread's batches are sent first).
pub fn push_submit<'a, F: FnOnce() + 'a>(f: F) {
    flush();
    let need: [u64; RECORDERS] = std::array::from_fn(|w| QUEUED[w].load(Ordering::Relaxed));
    enqueue(SUBMITTER, "submit", move || {
        let t0 = std::time::Instant::now();
        for (w, &n) in need.iter().enumerate() {
            while DONE[w].load(Ordering::Acquire) < n {
                std::hint::spin_loop();
                if t0.elapsed().as_secs_f32() > 2.0 {
                    crate::log_line(format!(
                        "Async replay: submit waited 2 s for recorder {w} ({})",
                        current(w)
                    ));
                    break;
                }
            }
        }
        SUBMIT_WAIT_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        f();
    });
    flush();
}

/// Run now if not deferring, else queue (for hand-written twin calls).
pub fn run<'a, F: FnOnce() + 'a>(cb: ash::vk::CommandBuffer, name: &'static str, f: F) {
    if deferring() {
        use ash::vk::Handle;
        push(cb.as_raw(), name, f);
    } else {
        f();
    }
}

/// Wait until the workers have run everything queued so far.
pub fn drain() {
    drain_at("?")
}

/// drain, naming the caller for the watchdog. Sends this thread's batches
/// first; batches of other threads went out when their command buffers
/// ended, which happens before any submit of them.
/// Where the game's threads waited for the workers (place -> ns, count),
/// since the last stats read.
static DRAINS: Mutex<Vec<(&'static str, u64, u64)>> = Mutex::new(Vec::new());

pub fn drain_report() -> String {
    let mut d = DRAINS.lock().unwrap();
    let s = d
        .iter()
        .map(|(p, ns, n)| format!("{p}: {:.2} ms in {n}", *ns as f64 / 1e6))
        .collect::<Vec<_>>()
        .join(", ");
    d.clear();
    s
}

pub fn drain_at(place: &'static str) {
    flush();
    let target: [u64; WORKERS] = std::array::from_fn(|w| QUEUED[w].load(Ordering::Relaxed));
    let behind = |t: &[u64; WORKERS]| (0..WORKERS).any(|w| DONE[w].load(Ordering::Acquire) < t[w]);
    if !behind(&target) {
        return;
    }
    let t0 = std::time::Instant::now();
    let mut spins = 0u32;
    while behind(&target) {
        spins += 1;
        if spins < 200 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
        if spins % 4096 == 0 && t0.elapsed().as_secs_f32() > 2.0 {
            // Watchdog: say why, then let the game go on.
            let mut state = String::new();
            for w in 0..WORKERS {
                let busy = BUSY_SINCE_US[w].load(Ordering::Relaxed);
                let s = if busy == 0 {
                    "idle".to_string()
                } else {
                    format!(
                        "busy {:.1} s in {}",
                        (START.elapsed().as_micros() as u64 + 1 - busy) as f64 / 1e6,
                        current(w)
                    )
                };
                state += &format!(
                    " [{w}: done {} of {}, {s}]",
                    DONE[w].load(Ordering::Relaxed),
                    target[w]
                );
            }
            crate::log_line(format!(
                "Async replay: drain at {place} gave up after 2 s:{state}; phase {}; {} panics; waiting thread:\n{}",
                ["other", "waiting for the map lock", "in the twin driver"][PHASE.load(Ordering::Relaxed).min(2) as usize],
                PANICS.load(Ordering::Relaxed),
                std::backtrace::Backtrace::force_capture()
            ));
            break;
        }
    }
    let ns = t0.elapsed().as_nanos() as u64;
    DRAIN_NS.fetch_add(ns, Ordering::Relaxed);
    let mut d = DRAINS.lock().unwrap();
    match d.iter_mut().find(|e| e.0 == place) {
        Some(e) => {
            e.1 += ns;
            e.2 += 1;
        }
        None => d.push((place, ns, 1)),
    }
}

static POOL_JOBS: AtomicBool = AtomicBool::new(false);
/// Twin command pool resets run as jobs on the pool's worker (live
/// `pool_jobs`; otherwise the game's thread drains first).
pub fn pool_jobs() -> bool {
    POOL_JOBS.load(Ordering::Relaxed)
}

/// Follow the live settings; switching only happens with the queues empty.
pub fn set_pool_jobs(on: bool) {
    if on != POOL_JOBS.load(Ordering::Relaxed) {
        drain_at("switch");
        POOL_JOBS.store(on, Ordering::Relaxed);
    }
}

pub fn set(on: bool, workers: usize) {
    let workers = workers.clamp(1, RECORDERS);
    if on != ON.load(Ordering::Relaxed) || workers != ACTIVE.load(Ordering::Relaxed) {
        drain_at("switch");
        ON.store(on, Ordering::Relaxed);
        ACTIVE.store(workers, Ordering::Relaxed);
        GEN.fetch_add(1, Ordering::Relaxed);
        crate::log_line(format!(
            "Async replay {} ({workers} recording workers)",
            if on { "on" } else { "off" }
        ));
    }
}
