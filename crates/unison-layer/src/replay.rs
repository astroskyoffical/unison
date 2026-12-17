//! Async replay: the twin's command recording runs on a worker thread.
//!
//! The game's thread makes its own call, deep-copies what the command points
//! to (see `twin::Map::identity`) and queues the rest; the worker translates
//! the handles and calls the twin's driver, in the order the game made the
//! calls. Before anything that needs the twin's command buffers complete (a
//! submit, a pool reset, the present), the game's thread waits for the
//! worker to catch up (`drain`).
//!
//! Commands are batched per recording thread (one channel send and at most
//! one worker wake-up per batch): a batch goes out when it is full, when a
//! command buffer ends (it must be complete before any submit), and on drain.
//!
//! Live setting `async_replay` (default off while it is measured).

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{channel, Sender, TryRecvError};
use std::sync::{Mutex, OnceLock};

/// Commands sent to the worker and done (drain waits until they meet;
/// commands still in a thread's unsent batch are not counted).
static QUEUED: AtomicU64 = AtomicU64::new(0);
static DONE: AtomicU64 = AtomicU64::new(0);
/// Deferring now (follows the live setting, switched only when drained).
static ON: AtomicBool = AtomicBool::new(false);
/// Game-thread time spent waiting in drain, since the last stats read.
pub static DRAIN_NS: AtomicU64 = AtomicU64::new(0);
/// Worker busy time, since the last stats read.
pub static WORK_NS: AtomicU64 = AtomicU64::new(0);

/// Commands per batch before it is sent without waiting for a flush point.
const BATCH: usize = 256;

type Job = (&'static str, Box<dyn FnOnce() + Send>);

/// When the worker started its current job (µs since START + 1; 0 = idle).
static BUSY_SINCE_US: AtomicU64 = AtomicU64::new(0);
static PANICS: AtomicU64 = AtomicU64::new(0);
static START: std::sync::LazyLock<std::time::Instant> = std::sync::LazyLock::new(std::time::Instant::now);

/// What the worker's job is doing: 0 other, 1 waiting for the twin's map
/// lock, 2 inside the twin's driver (for the watchdog).
static PHASE: AtomicU8 = AtomicU8::new(0);
#[inline]
pub fn phase(p: u8) {
    PHASE.store(p, Ordering::Relaxed);
}

/// Name of the job the worker is running (for the watchdog), lock-free.
static CURRENT_PTR: std::sync::atomic::AtomicPtr<u8> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());
static CURRENT_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
fn current() -> &'static str {
    let p = CURRENT_PTR.load(Ordering::Relaxed);
    if p.is_null() {
        return "";
    }
    unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(p, CURRENT_LEN.load(Ordering::Relaxed))) }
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
    /// This thread's commands not yet sent to the worker.
    static LOCAL: RefCell<Vec<Job>> = const { RefCell::new(Vec::new()) };
}

fn run_job(name: &'static str, job: Box<dyn FnOnce() + Send>) {
    CURRENT_LEN.store(name.len(), Ordering::Relaxed);
    CURRENT_PTR.store(name.as_ptr() as *mut u8, Ordering::Relaxed);
    // A panicking job must not take the worker down (drain would wait
    // forever): log it and go on.
    if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)) {
        let msg = e.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| e.downcast_ref::<String>().cloned()).unwrap_or_default();
        PANICS.fetch_add(1, Ordering::Relaxed);
        crate::log_line(format!("Async replay: a twin command panicked ({name}): {msg}"));
    }
    PHASE.store(0, Ordering::Relaxed);
}

fn sender() -> &'static Mutex<Sender<Vec<Job>>> {
    static S: OnceLock<Mutex<Sender<Vec<Job>>>> = OnceLock::new();
    S.get_or_init(|| {
        let (tx, rx) = channel::<Vec<Job>>();
        std::thread::Builder::new()
            .name("unison-replay".into())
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
                let n = batch.len() as u64;
                BUSY_SINCE_US.store(START.elapsed().as_micros() as u64 + 1, Ordering::Relaxed);
                for (name, job) in batch {
                    run_job(name, job);
                    DONE.fetch_add(1, Ordering::Release);
                }
                BUSY_SINCE_US.store(0, Ordering::Relaxed);
                WORK_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                let _ = n;
            })
            .expect("replay thread");
        Mutex::new(tx)
    })
}

/// Send this thread's batch to the worker.
pub fn flush() {
    let batch = LOCAL.with(|l| std::mem::take(&mut *l.borrow_mut()));
    if !batch.is_empty() {
        let tx = sender().lock().unwrap();
        QUEUED.fetch_add(batch.len() as u64, Ordering::Relaxed);
        let _ = tx.send(batch);
    }
}

/// Commands are being deferred to the worker. When deferring has just been
/// switched off, this thread's leftovers are run first (order is kept).
#[inline]
pub fn deferring() -> bool {
    if ON.load(Ordering::Relaxed) {
        return true;
    }
    if LOCAL.with(|l| !l.borrow().is_empty()) {
        drain_at("switching off");
    }
    false
}

/// Queue a twin command (runs on the worker, in order).
///
/// The closure may hold pointers typed with a call's lifetime: what they
/// point to must be owned by the closure (an Arena it captures), which the
/// generated hooks guarantee. Hence the lifetime is erased here.
pub fn push<'a, F: FnOnce() + 'a>(name: &'static str, f: F) {
    let w = AssertSend(f);
    let job: Box<dyn FnOnce() + Send + 'a> = Box::new(move || w.call());
    let job: Box<dyn FnOnce() + Send> = unsafe { std::mem::transmute::<Box<dyn FnOnce() + Send + 'a>, Box<dyn FnOnce() + Send>>(job) };
    let full = LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        l.push((name, job));
        l.len() >= BATCH
    });
    if full {
        flush();
    }
}

/// Run now if not deferring, else queue (for hand-written twin calls).
pub fn run<'a, F: FnOnce() + 'a>(name: &'static str, f: F) {
    if deferring() {
        push(name, f);
    } else {
        f();
    }
}

/// Wait until the worker has run everything queued so far.
pub fn drain() {
    drain_at("?")
}

/// drain, naming the caller for the watchdog. Sends this thread's batch
/// first; batches of other threads went out when their command buffers
/// ended, which happens before any submit of them.
pub fn drain_at(place: &'static str) {
    flush();
    let target = QUEUED.load(Ordering::Relaxed);
    if DONE.load(Ordering::Acquire) >= target {
        return;
    }
    let t0 = std::time::Instant::now();
    let mut spins = 0u32;
    while DONE.load(Ordering::Acquire) < target {
        spins += 1;
        if spins < 200 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
        if spins % 4096 == 0 && t0.elapsed().as_secs_f32() > 2.0 {
            // Watchdog: say why, then let the game go on.
            let busy = BUSY_SINCE_US.load(Ordering::Relaxed);
            let state = if busy == 0 {
                "worker idle (jobs not sent yet, or lost)".to_string()
            } else {
                format!("worker inside one batch for {:.1} s", (START.elapsed().as_micros() as u64 + 1 - busy) as f64 / 1e6)
            };
            let current = format!("{}, {}", current(), ["other", "waiting for the map lock", "in the twin driver"][PHASE.load(Ordering::Relaxed).min(2) as usize]);
            crate::log_line(format!(
                "Async replay: drain at {place} gave up after 2 s: done {} of {}, {state} ({current}), {} panics; waiting thread:\n{}",
                DONE.load(Ordering::Relaxed),
                target,
                PANICS.load(Ordering::Relaxed),
                std::backtrace::Backtrace::force_capture()
            ));
            break;
        }
    }
    DRAIN_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Follow the live setting; switching only happens with the queue empty.
pub fn set(on: bool) {
    if on != ON.load(Ordering::Relaxed) {
        drain_at("switch");
        ON.store(on, Ordering::Relaxed);
        crate::log_line(format!("Async replay {}", if on { "on" } else { "off" }));
    }
}
