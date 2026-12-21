//! Split frame: the second GPU (the twin) renders a band of the frame,
//! which is stitched into the game GPU's image before it is shown.
//!
//! - Exchange: the band is copied to host memory and into the game GPU's
//!   swapchain image at present.
//! - Clipping (step 2): frame-sized passes are cut to each GPU's own rows.
//! - Auto: the band follows the load: when the game GPU has to wait for the
//!   twin it shrinks, when the twin is early it grows.
//! - Check: every MEASURE_EVERY frames the game GPU's own rows are read back
//!   and compared with the twin's (PSNR, DXVK's overlay area left out).
//! - split-stats.json next to the live status, twice a second, for the bench.

use crate::twin::{self, Twin};
use ash::vk;
use ash::vk::Handle;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const MEASURE_EVERY: u64 = 30;
/// Overlap at the seam, in rows of the full frame: effects that read
/// neighbouring pixels (blur, ambient occlusion) stay correct across it.
const MARGIN: i32 = 32;
/// Width of DXVK's overlay at the top left, left out of the image check.
const OVERLAY_W: usize = 440;

/// CPU time copying bands into the upload buffers, since the last stats.
pub static COPY_NS: AtomicU64 = AtomicU64::new(0);
struct CopyTimer(Instant);
impl Drop for CopyTimer {
    fn drop(&mut self) {
        COPY_NS.fetch_add(self.0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// Time the game waited for the twin (all waits), since the last frame.
pub static LATE_NS: AtomicU64 = AtomicU64::new(0);

/// Which queue family each of the game's queues belongs to.
fn families() -> &'static Mutex<HashMap<u64, u32>> {
    static F: OnceLock<Mutex<HashMap<u64, u32>>> = OnceLock::new();
    F.get_or_init(Default::default)
}

pub fn note_queue(q: vk::Queue, family: u32) {
    families().lock().unwrap().insert(q.as_raw(), family);
}

/// A host-visible buffer on one device, mapped for its whole life.
struct HostBuf {
    buf: vk::Buffer,
    #[allow(dead_code)]
    mem: vk::DeviceMemory,
    ptr: *mut u8,
}

/// Frames of exchange in flight (each with its own buffers and fences).
const SLOTS: usize = 3;

/// One frame's exchange: twin copy-out, host buffers, game copy-in.
struct Slot {
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    upload: HostBuf,
    t_cb: vk::CommandBuffer,
    t_fence: vk::Fence,
    t_buf: HostBuf,
    /// The game's stitch for this slot is submitted and not yet waited for.
    busy: bool,
    /// The twin's band copy into t_buf is submitted and not yet waited for.
    t_pending: bool,
    /// Rows the band copy of this slot holds.
    rows: (u32, u32),
    /// Live readout pixels (split lab), copied into the image after the stitch.
    hud: HostBuf,
}

struct Split {
    game_dev: vk::Device,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::Format,
    extent: vk::Extent2D,
    /// Most rows the buffers hold.
    cap_rows: u32,
    slots: Vec<Slot>,
    readback: HostBuf,
    /// Per swapchain image: the stitch is done, the present waits for it.
    done: Vec<vk::Semaphore>,
    /// Game-device timeline the helper thread signals when a band is in host
    /// memory (null: no timeline, the exchange stays synchronous).
    ready: vk::Semaphore,
    ready_val: u64,
    /// Slot whose band was stitched this frame (with band lag, the previous).
    src_slot: usize,
    /// Frame-rate seeking state (live setting `auto_seek`).
    seek_t0: Instant,
    seek_frames: u32,
    seek_last: f64,
    seek_dir: f32,
    seek_step: f32,
    /// Frame rate (smoothed) and when the last present was, for the readout.
    fps_ema: f64,
    last_present: Option<Instant>,
    frames: u64,
    psnr: Option<f64>,
    cost_ms: f64,
    /// Current share of the frame and the twin's rows [t0, t1).
    frac: f32,
    rows: (u32, u32),
    late_ema: f64,
    stats: Stats,
}
unsafe impl Send for Split {}

struct Stats {
    since: Instant,
    started: Instant,
    frames: u32,
    late_ns: u64,
    exch_ms: f64,
    /// Twin command count at the start of this stats window.
    cmds0: u64,
}

fn splits() -> &'static Mutex<HashMap<u64, Split>> {
    static S: OnceLock<Mutex<HashMap<u64, Split>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

type Pending = (
    vk::Device,
    vk::SwapchainKHR,
    Vec<vk::Image>,
    vk::Format,
    vk::Extent2D,
);

/// Swapchain images as the game sees them, recorded when it asks for them.
fn pending() -> &'static Mutex<HashMap<u64, Pending>> {
    static P: OnceLock<Mutex<HashMap<u64, Pending>>> = OnceLock::new();
    P.get_or_init(Default::default)
}

pub fn note_swapchain_images(
    tw: &Twin,
    dev: vk::Device,
    sc: vk::SwapchainKHR,
    images: &[vk::Image],
    format: vk::Format,
    extent: vk::Extent2D,
) {
    pending().lock().unwrap().insert(
        tw.device.as_raw(),
        (dev, sc, images.to_vec(), format, extent),
    );
}

fn find_type(
    p: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    want: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..p.memory_type_count)
        .find(|&i| bits & (1 << i) != 0 && p.memory_types[i as usize].property_flags.contains(want))
}

unsafe fn host_buf(
    fns: &crate::gen::fns::DeviceFns,
    dev: vk::Device,
    props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    cached: bool,
) -> Option<HostBuf> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let mut buf = vk::Buffer::null();
    if (fns.vkCreateBuffer?)(dev, &info, std::ptr::null(), &mut buf) != vk::Result::SUCCESS {
        return None;
    }
    let mut req = vk::MemoryRequirements::default();
    (fns.vkGetBufferMemoryRequirements?)(dev, buf, &mut req);
    let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let ty = if cached {
        find_type(
            props,
            req.memory_type_bits,
            coherent | vk::MemoryPropertyFlags::HOST_CACHED,
        )
    } else {
        None
    }
    .or_else(|| find_type(props, req.memory_type_bits, coherent))?;
    let ai = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(ty);
    let mut mem = vk::DeviceMemory::null();
    if (fns.vkAllocateMemory?)(dev, &ai, std::ptr::null(), &mut mem) != vk::Result::SUCCESS {
        return None;
    }
    (fns.vkBindBufferMemory?)(dev, buf, mem, 0);
    let mut ptr = std::ptr::null_mut();
    if (fns.vkMapMemory?)(
        dev,
        mem,
        0,
        vk::WHOLE_SIZE,
        vk::MemoryMapFlags::empty(),
        &mut ptr,
    ) != vk::Result::SUCCESS
    {
        return None;
    }
    Some(HostBuf {
        buf,
        mem,
        ptr: ptr as *mut u8,
    })
}

unsafe fn one_cb(
    fns: &crate::gen::fns::DeviceFns,
    dev: vk::Device,
    family: u32,
) -> Option<(vk::CommandBuffer, vk::Fence)> {
    let pi = vk::CommandPoolCreateInfo::default()
        .queue_family_index(family)
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    let mut pool = vk::CommandPool::null();
    if (fns.vkCreateCommandPool?)(dev, &pi, std::ptr::null(), &mut pool) != vk::Result::SUCCESS {
        return None;
    }
    let ai = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let mut cb = vk::CommandBuffer::null();
    if (fns.vkAllocateCommandBuffers?)(dev, &ai, &mut cb) != vk::Result::SUCCESS {
        return None;
    }
    // Created below the loader: it needs the device's dispatch pointer.
    *(cb.as_raw() as *mut usize) = *(dev.as_raw() as *const usize);
    let mut fence = vk::Fence::null();
    (fns.vkCreateFence?)(
        dev,
        &vk::FenceCreateInfo::default(),
        std::ptr::null(),
        &mut fence,
    );
    Some((cb, fence))
}

unsafe fn setup(
    tw: &Twin,
    game: &crate::gen::fns::DeviceFns,
    q: vk::Queue,
    cap: f32,
    start: f32,
) -> Option<Split> {
    let (dev, sc, images, format, extent) = pending()
        .lock()
        .unwrap()
        .get(&tw.device.as_raw())
        .cloned()?;
    let family = *families().lock().unwrap().get(&q.as_raw())?;
    let st = twin::state(tw);
    let cap_rows = ((extent.height as f32 * cap).ceil() as u32).clamp(1, extent.height);
    let size = extent.width as u64 * cap_rows as u64 * 4;
    let readback = host_buf(
        game,
        dev,
        &st.game_mem_props,
        size,
        vk::BufferUsageFlags::TRANSFER_DST,
        true,
    )?;
    let qf_b = tw.map.lock().unwrap().qf_b;
    let mut slots = Vec::new();
    for _ in 0..SLOTS {
        let (cb, fence) = one_cb(game, dev, family)?;
        let upload = host_buf(
            game,
            dev,
            &st.game_mem_props,
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            false,
        )?;
        let (t_cb, t_fence) = one_cb(&tw.fns, tw.device, qf_b)?;
        let t_buf = host_buf(
            &tw.fns,
            tw.device,
            &st.mem_props,
            size,
            vk::BufferUsageFlags::TRANSFER_DST,
            true,
        )?;
        let hud = host_buf(
            game,
            dev,
            &st.game_mem_props,
            (crate::hud::W * crate::hud::H * 4) as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            false,
        )?;
        slots.push(Slot {
            cb,
            fence,
            upload,
            t_cb,
            t_fence,
            t_buf,
            busy: false,
            t_pending: false,
            rows: (0, 0),
            hud,
        });
    }
    let mut done = Vec::new();
    for _ in 0..images.len() {
        let mut sem = vk::Semaphore::null();
        (game.vkCreateSemaphore?)(
            dev,
            &vk::SemaphoreCreateInfo::default(),
            std::ptr::null(),
            &mut sem,
        );
        done.push(sem);
    }
    let ready = {
        let mut ty = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let ci = vk::SemaphoreCreateInfo::default().push_next(&mut ty);
        let mut sem = vk::Semaphore::null();
        if game.vkSignalSemaphore.is_none()
            || (game.vkCreateSemaphore?)(dev, &ci, std::ptr::null(), &mut sem)
                != vk::Result::SUCCESS
        {
            crate::log_line(
                "Split: no timeline semaphore on the game GPU; the exchange stays synchronous"
                    .into(),
            );
            sem = vk::Semaphore::null();
        }
        sem
    };
    crate::log_line(format!(
        "Split on: {} renders a band of the {}x{} frame (up to {cap_rows} rows)",
        st.name, extent.width, extent.height
    ));
    let now = Instant::now();
    Some(Split {
        game_dev: dev,
        swapchain: sc,
        images,
        format,
        extent,
        cap_rows,
        slots,
        readback,
        done,
        ready,
        ready_val: 0,
        src_slot: 0,
        fps_ema: 0.0,
        last_present: None,
        seek_t0: now,
        seek_frames: 0,
        seek_last: 0.0,
        seek_dir: 1.0,
        seek_step: 0.04,
        frames: 0,
        psnr: None,
        cost_ms: 0.0,
        frac: start.min(cap),
        rows: (0, 0),
        late_ema: 0.0,
        stats: Stats {
            since: now,
            started: now,
            frames: 0,
            late_ns: 0,
            exch_ms: 0.0,
            cmds0: twin::CMDS.load(Ordering::Relaxed),
        },
    })
}

fn barrier(
    img: vk::Image,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src: vk::AccessFlags,
    dst: vk::AccessFlags,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .image(img)
        .old_layout(old)
        .new_layout(new)
        .src_access_mask(src)
        .dst_access_mask(dst)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
}

fn region(s: &Split) -> vk::BufferImageCopy {
    vk::BufferImageCopy {
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        image_offset: vk::Offset3D {
            x: 0,
            y: s.rows.0 as i32,
            z: 0,
        },
        image_extent: vk::Extent3D {
            width: s.extent.width,
            height: s.rows.1 - s.rows.0,
            depth: 1,
        },
    }
}

/// PSNR of the colour channels (alpha ignored) of two RGBA8 bands, columns
/// from `skip` on (DXVK's overlay sits at the left).
fn psnr(a: &[u8], b: &[u8], width: usize, skip: usize) -> f64 {
    let mut se = 0u64;
    let mut n = 0u64;
    for (ra, rb) in a.chunks_exact(width * 4).zip(b.chunks_exact(width * 4)) {
        for (pa, pb) in ra[skip.min(width) * 4..]
            .chunks_exact(4)
            .zip(rb[skip.min(width) * 4..].chunks_exact(4))
        {
            for c in 0..3 {
                let d = pa[c] as i64 - pb[c] as i64;
                se += (d * d) as u64;
            }
            n += 3;
        }
    }
    if se == 0 || n == 0 {
        return f64::INFINITY;
    }
    10.0 * (255.0f64 * 255.0 / (se as f64 / n as f64)).log10()
}

/// Status line for the Live page.
pub fn status(tw: &Twin) -> Option<String> {
    let g = splits().lock().unwrap();
    let s = g.get(&tw.device.as_raw())?;
    let quality = match s.psnr {
        Some(p) if p.is_infinite() => "identical to the game GPU's pixels".to_string(),
        Some(p) => format!("PSNR {p:.1} dB vs the game GPU"),
        None => "measuring".to_string(),
    };
    Some(format!(
        "{} draws rows {}..{} ({:.0} %), stitched in: {}; exchange {:.2} ms",
        twin::state(tw).name,
        s.rows.0,
        s.rows.1,
        (s.rows.1 - s.rows.0) as f32 / s.extent.height as f32 * 100.0,
        quality,
        s.cost_ms
    ))
}

/// The band for this frame: the controller moves it with the load.
fn choose(s: &mut Split, lv: &crate::Live, late_ms: f64) {
    if lv.seek {
        // Frame-rate seeking: every 0.6 s move the band a step; keep the
        // direction while fps improves, reverse with a smaller step when it
        // drops. Needs no model of either GPU's fixed costs.
        s.seek_frames += 1;
        let el = s.seek_t0.elapsed().as_secs_f64();
        if el >= 0.6 {
            let fps = s.seek_frames as f64 / el;
            if s.seek_last > 0.0 {
                if fps < s.seek_last * 0.995 {
                    s.seek_dir = -s.seek_dir;
                    s.seek_step = (s.seek_step * 0.6).max(0.01);
                } else {
                    s.seek_step = (s.seek_step * 1.15).min(0.08);
                }
            }
            s.seek_last = fps;
            s.frac = (s.frac + s.seek_dir * s.seek_step).clamp(lv.min, lv.max);
            s.seek_t0 = Instant::now();
            s.seek_frames = 0;
        }
    } else if lv.auto {
        s.late_ema = s.late_ema * 0.8 + late_ms * 0.2;
        if s.late_ema > 0.5 {
            // The game GPU waits for the twin: give it less.
            s.frac -= (0.002 + 0.002 * s.late_ema.min(10.0)) as f32;
        } else if s.late_ema < 0.15 {
            s.frac += 0.002;
        }
        s.frac = s.frac.clamp(lv.min, lv.max);
    } else {
        s.frac = lv.split;
    }
    let h = s.extent.height;
    let n = ((h as f32 * s.frac).round() as u32).clamp(1, s.cap_rows);
    s.rows = if lv.top { (0, n) } else { (h - n, h) };
}

fn write_stats(tw: &Twin, s: &mut Split, lv: &crate::Live) {
    let el = s.stats.since.elapsed().as_secs_f64();
    if el < 0.5 || s.stats.frames == 0 {
        return;
    }
    let path = std::env::var_os("UNISON_LIVE")
        .map(std::path::PathBuf::from)
        .map(|p| p.with_file_name("split-stats.json"));
    if let Some(path) = path {
        let (ma, mb, mn) = twin::mapped_totals(tw);
        let mapped = format!(
            "{mn} allocations, {:.0} MB shadowed, {:.0} MB cached",
            ma as f64 / 1e6,
            mb as f64 / 1e6
        );
        let j = serde_json::json!({
            "t": s.stats.started.elapsed().as_secs_f64(),
            "frame": s.frames,
            "fps": s.stats.frames as f64 / el,
            "width": s.extent.width,
            "height": s.extent.height,
            "frac": (s.rows.1 - s.rows.0) as f64 / s.extent.height as f64,
            "rows": [s.rows.0, s.rows.1],
            "late_ms": s.stats.late_ns as f64 / 1e6 / s.stats.frames as f64,
            "exchange_ms": s.stats.exch_ms / s.stats.frames as f64,
            "psnr": s.psnr.map(|p| if p.is_infinite() { 99.0 } else { p }),
            "pipelines": twin::PIPELINES.load(Ordering::Relaxed),
            // Commands recorded per frame: menus and loading screens draw
            // little, a level a lot (the bench uses it to know where it is).
            "cmds_per_frame": (twin::CMDS.load(Ordering::Relaxed) - s.stats.cmds0) as f64 / s.stats.frames as f64,
            // CPU cost of mirroring, per frame.
            "sync_ms": twin::SYNC_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / s.stats.frames as f64,
            "drain_ms": crate::replay::DRAIN_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / s.stats.frames as f64,
            "drains": crate::replay::drain_report(),
            "afr_diag": format!("game skips {}, twin skips {}, secondaries {}, scene passes {} of {}, clipped scissors {}",
                crate::afr::GAME_SKIPS.load(Ordering::Relaxed), crate::afr::TWIN_SKIPS.load(Ordering::Relaxed),
                crate::afr::SECONDARIES.load(Ordering::Relaxed), crate::afr::SCENE_PASSES.load(Ordering::Relaxed),
                crate::afr::PASSES.load(Ordering::Relaxed), CLIPPED_SCISSORS.load(Ordering::Relaxed)),
            "copy_ms": COPY_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / s.stats.frames as f64,
            "unknown_pool": crate::replay::UNKNOWN_POOL.load(Ordering::Relaxed),
            "submit_wait_ms": crate::replay::SUBMIT_WAIT_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / s.stats.frames as f64,
            "worker_ms": crate::replay::WORK_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / s.stats.frames as f64,
            "cmd_ms": twin::CMD_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / s.stats.frames as f64,
            "drv_ms": twin::DRV_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / s.stats.frames as f64,
            "submit_ms": twin::SUBMIT_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / s.stats.frames as f64,
            "syncs": twin::SYNC_CALLS.swap(0, Ordering::Relaxed) as f64 / s.stats.frames as f64,
            "shared_mb": twin::SHARED_BYTES.load(Ordering::Relaxed) as f64 / 1e6,
            "shared_fallback": twin::SHARED_FALLBACK.load(Ordering::Relaxed),
            "shadow_mb": twin::SYNC_BYTES.swap(0, Ordering::Relaxed) as f64 / 1e6 / s.stats.frames as f64,
            "cached_mb": twin::CACHED_BYTES.swap(0, Ordering::Relaxed) as f64 / 1e6 / s.stats.frames as f64,
            "readback_mb": twin::READBACK_BYTES.swap(0, Ordering::Relaxed) as f64 / 1e6 / s.stats.frames as f64,
            "mapped": mapped,
            "quad": crate::quad::status(),
            "quad_coverage": crate::quad::coverage(),
            "settings": format!("{lv:?}"),
        });
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, j.to_string()).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    }
    s.stats.since = Instant::now();
    s.stats.frames = 0;
    s.stats.late_ns = 0;
    s.stats.exch_ms = 0.0;
    s.stats.cmds0 = twin::CMDS.load(Ordering::Relaxed);
}

/// Before the game's present: stitch the twin's band into the image.
/// Returns Some when it submitted work that already waited on the present's
/// wait semaphores: the present must then wait on the returned semaphore
/// alone (null: on nothing).
pub unsafe fn before_present(
    tw: &Twin,
    game: &crate::gen::fns::DeviceFns,
    q: vk::Queue,
    info: &vk::PresentInfoKHR,
    lv: crate::Live,
) -> Option<vk::Semaphore> {
    if info.swapchain_count != 1 || (lv.split <= 0.0 && !lv.auto) || twin::lost() {
        set_frame(None);
        return None;
    }
    let t0 = Instant::now();
    let mut all = splits().lock().unwrap();
    let key = tw.device.as_raw();
    let sc = *info.p_swapchains;
    let cap = if lv.afr { 1.0 } else { lv.max.max(lv.split) };
    let stale = all
        .get(&key)
        .map(|s| s.swapchain != sc || (s.cap_rows as f32) < (s.extent.height as f32 * cap).floor())
        .unwrap_or(true);
    if stale {
        all.remove(&key);
        match setup(
            tw,
            game,
            q,
            cap,
            if lv.auto {
                (lv.min + lv.max) * 0.25
            } else {
                lv.split
            },
        ) {
            Some(s) if s.swapchain == sc => {
                all.insert(key, s);
            }
            _ => {
                set_frame(None);
                return None;
            }
        }
    }
    let s = all.get_mut(&key).unwrap();
    // AFR (split lab): the frame being presented was the second GPU's when
    // its recording was marked so at the previous present.
    crate::afr::ON.store(lv.afr, Ordering::Relaxed);
    let presented_twin = lv.afr && crate::afr::TWIN_FRAME.load(Ordering::Relaxed);
    if lv.afr {
        s.rows = if presented_twin {
            (0, s.extent.height)
        } else {
            (0, 0)
        };
    }
    crate::replay::set(lv.async_replay, lv.replay_workers as usize);
    crate::replay::set_pool_jobs(lv.pool_jobs);
    twin::TIMERS.store(lv.timers, Ordering::Relaxed);
    crate::quad::ON.store(lv.quad_on, Ordering::Relaxed);
    crate::quad::ONLY_W.store(lv.quad_only_w as u64, Ordering::Relaxed);
    crate::quad::MAX_PASS.store(lv.quad_max_pass as u64, Ordering::Relaxed);
    // Pass numbering restarts with each frame's recording (see quad.rs).
    {
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let on = crate::quad::LOG_PASSES.swap(false, Ordering::Relaxed);
        if on {
            crate::log_line("Scene pass list done".into());
        }
        if lv.log_passes && !LOGGED.swap(true, Ordering::Relaxed) {
            crate::log_line("Scene passes of one frame:".into());
            crate::quad::LOG_PASSES.store(true, Ordering::Relaxed);
        }
    }
    if !matches!(
        s.format,
        vk::Format::R8G8B8A8_UNORM
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::A2B10G10R10_UNORM_PACK32
    ) {
        set_frame(None);
        return None;
    }
    let idx = *info.p_image_indices as usize;
    let Some(&img) = s.images.get(idx) else {
        return None;
    };
    let t_img = tw.map.lock().unwrap().get(img);
    if t_img.as_raw() == 0 {
        return None;
    }
    // The band of THIS frame was fixed when the frame's passes were recorded
    // (set at the previous present); the next frame gets the new choice below.
    let size = s.extent.width as usize * (s.rows.1 - s.rows.0) as usize * 4;
    let have_band = s.rows.1 > s.rows.0;
    let reg = region(s);

    // 1. Twin: its band copy is queued behind its frame (queue order).
    //    Synchronous mode (or profiling) waits for the twin to be idle first.
    let tf = &tw.fns;
    // (A GPU wait on a value the CPU signals later froze Metro in NVIDIA's
    // present: the band is waited for on the CPU, only the band itself.)
    let sync = lv.sync || lv.profile;
    // Band lag 1: the 5080 shows the band the twin finished for the previous
    // frame; this frame's band copy is only queued (after the frame's twin
    // submits), so nothing here waits for the twin.
    let lag = lv.band_lag > 0 && !sync;
    // Otherwise the frame's twin submits (async replay: worker jobs) go
    // before the band copy on the twin's queue.
    if !lag {
        crate::replay::drain_at("present");
    }
    if sync {
        twin::wait_twin(tw, "split: twin frame");
    }
    {
        // Camera search: scan the game's writes for 10 frames, then report.
        static SCAN_LEFT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        static SCAN_WAS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if lv.find_camera && !SCAN_WAS.swap(true, Ordering::Relaxed) {
            // Metro renders the scene at its own internal size, same aspect.
            twin::CAMERA_ASPECT.store(
                (s.extent.width as f32 / s.extent.height as f32).to_bits(),
                Ordering::Relaxed,
            );
            twin::CAMERA_SCAN.store(true, Ordering::Relaxed);
            SCAN_LEFT.store(10, Ordering::Relaxed);
        } else if !lv.find_camera {
            SCAN_WAS.store(false, Ordering::Relaxed);
        }
        if twin::CAMERA_SCAN.load(Ordering::Relaxed)
            && SCAN_LEFT.fetch_sub(1, Ordering::Relaxed) <= 1
        {
            twin::CAMERA_SCAN.store(false, Ordering::Relaxed);
            twin::camera_report();
        }
    }
    if sync {
        static WAS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        crate::profile::frame_done(tw, s.extent.width, s.extent.height);
        if lv.profile && !WAS.swap(true, Ordering::Relaxed) {
            crate::profile::start(tw);
        } else if !lv.profile {
            WAS.store(false, Ordering::Relaxed);
        }
    }
    s.frames += 1;
    let k = (s.frames % SLOTS as u64) as usize;
    // This slot was last used SLOTS frames ago: its stitch must be done
    // (that also means the helper has finished with its buffers).
    if s.slots[k].busy {
        wait_game(game, s.game_dev, s.slots[k].fence);
        s.slots[k].busy = false;
    }
    let measure = have_band && !lv.afr && s.frames % MEASURE_EVERY == 1;
    let ready_val = 0u64;
    if have_band {
        let sl = &s.slots[k];
        (tf.vkResetCommandBuffer.unwrap())(sl.t_cb, vk::CommandBufferResetFlags::empty());
        (tf.vkBeginCommandBuffer.unwrap())(
            sl.t_cb,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        );
        let to_src = barrier(
            t_img,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::TRANSFER_READ,
        );
        (tf.vkCmdPipelineBarrier.unwrap())(
            sl.t_cb,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            1,
            &to_src,
        );
        if lv.test {
            let b = barrier(
                t_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::TRANSFER_WRITE,
            );
            (tf.vkCmdPipelineBarrier.unwrap())(
                sl.t_cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                1,
                &b,
            );
            let colour = vk::ClearColorValue {
                float32: [1.0, 0.0, 1.0, 1.0],
            };
            let range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            (tf.vkCmdClearColorImage.unwrap())(
                sl.t_cb,
                t_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &colour,
                1,
                &range,
            );
            let b = barrier(
                t_img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            );
            (tf.vkCmdPipelineBarrier.unwrap())(
                sl.t_cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                1,
                &b,
            );
        }
        (tf.vkCmdCopyImageToBuffer.unwrap())(
            sl.t_cb,
            t_img,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            sl.t_buf.buf,
            1,
            &reg,
        );
        let back = barrier(
            t_img,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::AccessFlags::TRANSFER_READ,
            vk::AccessFlags::MEMORY_READ,
        );
        let host = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        (tf.vkCmdPipelineBarrier.unwrap())(
            sl.t_cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::DependencyFlags::empty(),
            1,
            &host,
            0,
            std::ptr::null(),
            1,
            &back,
        );
        (tf.vkEndCommandBuffer.unwrap())(sl.t_cb);
        let tsub = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&sl.t_cb));
        if sl.t_pending {
            // Never consumed (the band moved): finish it before reuse.
            wait_twin_fence(tf, tw.device, sl.t_fence);
        }
        (tf.vkResetFences.unwrap())(tw.device, 1, &sl.t_fence);
        let (t_cb, t_fence, queue_b, submit_fn) =
            (sl.t_cb, sl.t_fence, tw.queue_b, tf.vkQueueSubmit.unwrap());
        let band_submit = move || {
            let tsub = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&t_cb));
            let _q = twin::queue_lock();
            submit_fn(queue_b, 1, &tsub, t_fence);
        };
        if lag && crate::replay::deferring() {
            crate::replay::push_submit(band_submit);
        } else {
            band_submit();
        }
        let rows_now = s.rows;
        s.slots[k].t_pending = true;
        s.slots[k].rows = rows_now;
        let sl = &s.slots[k];
        // 2. Host: twin band -> game upload buffer (here, or on the helper).
        let row = s.extent.width as usize * 4;
        let mark = lv.marker.then(|| {
            (
                if lv.top {
                    size.saturating_sub(2 * row)
                } else {
                    0
                },
                (2 * row).min(size),
            )
        });
        // Source: this frame's band, or with lag the previous frame's (when
        // it holds the same rows).
        let kp = (k + SLOTS - 1) % SLOTS;
        let src_k = if lag && s.frames > 1 && s.slots[kp].rows == s.rows && s.slots[kp].t_pending {
            kp
        } else {
            k
        };
        s.slots[src_k].t_pending = false;
        s.src_slot = src_k;
        let sl = &s.slots[k];
        let job = Job {
            twin_dev: tw.device,
            wait: tf.vkWaitForFences.unwrap(),
            t_fence: s.slots[src_k].t_fence,
            src: s.slots[src_k].t_buf.ptr,
            dst: sl.upload.ptr,
            size,
            mark,
            tint: (lv.show && !lv.afr).then_some(matches!(
                s.format,
                vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
            )),
            game_dev: s.game_dev,
            signal: game.vkSignalSemaphore,
            ready: s.ready,
            value: 0,
        };
        run_job(job, !sync);
    }

    // 3. Game GPU: (read back its own band,) then write the twin's band.
    let cb = s.slots[k].cb;
    let upload_buf = s.slots[k].upload.buf;
    (game.vkResetCommandBuffer.unwrap())(cb, vk::CommandBufferResetFlags::empty());
    (game.vkBeginCommandBuffer.unwrap())(
        cb,
        &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
    );
    if have_band {
        if measure {
            let b = barrier(
                img,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            );
            (game.vkCmdPipelineBarrier.unwrap())(
                cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                1,
                &b,
            );
            (game.vkCmdCopyImageToBuffer.unwrap())(
                cb,
                img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                s.readback.buf,
                1,
                &reg,
            );
            let b = barrier(
                img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::TRANSFER_WRITE,
            );
            (game.vkCmdPipelineBarrier.unwrap())(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                1,
                &b,
            );
        } else {
            let b = barrier(
                img,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::TRANSFER_WRITE,
            );
            (game.vkCmdPipelineBarrier.unwrap())(
                cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
                1,
                &b,
            );
        }
        (game.vkCmdCopyBufferToImage.unwrap())(
            cb,
            upload_buf,
            img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            1,
            &reg,
        );
        if lv.show
            && s.extent.width as usize > crate::hud::W + 20
            && s.extent.height as usize > crate::hud::H + 20
        {
            // Live readout, top right (split lab).
            let bgr = matches!(
                s.format,
                vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
            );
            let share = (s.rows.1 - s.rows.0) as f32 / s.extent.height as f32;
            s.fps_ema = if s.fps_ema == 0.0 { 0.0 } else { s.fps_ema };
            let lines = hud_lines(s, &lv);
            let px = crate::hud::render(&lines, share, bgr);
            std::ptr::copy_nonoverlapping(px.as_ptr(), s.slots[k].hud.ptr, px.len());
            let b = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
            (game.vkCmdPipelineBarrier.unwrap())(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                1,
                &b,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
            let hreg = vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D {
                    x: (s.extent.width as usize - crate::hud::W - 10) as i32,
                    y: 10,
                    z: 0,
                },
                image_extent: vk::Extent3D {
                    width: crate::hud::W as u32,
                    height: crate::hud::H as u32,
                    depth: 1,
                },
            };
            (game.vkCmdCopyBufferToImage.unwrap())(
                cb,
                s.slots[k].hud.buf,
                img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                1,
                &hreg,
            );
        }
        let b = barrier(
            img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::MEMORY_READ,
        );
        let host = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        (game.vkCmdPipelineBarrier.unwrap())(
            cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::DependencyFlags::empty(),
            1,
            &host,
            0,
            std::ptr::null(),
            1,
            &b,
        );
    }
    (game.vkEndCommandBuffer.unwrap())(cb);
    // Waits: the present's own semaphores (binary), plus the band's
    // timeline value when the helper delivers it.
    let mut waits: Vec<vk::Semaphore> = (0..info.wait_semaphore_count as usize)
        .map(|i| *info.p_wait_semaphores.add(i))
        .collect();
    let mut stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
    let mut values = vec![0u64; waits.len()];
    if ready_val > 0 {
        waits.push(s.ready);
        stages.push(vk::PipelineStageFlags::TRANSFER);
        values.push(ready_val);
    }
    let done = s.done.get(idx).copied().unwrap_or(vk::Semaphore::null());
    let signals = [done];
    let signal_vals = [0u64];
    let mut ts = vk::TimelineSemaphoreSubmitInfo::default()
        .wait_semaphore_values(&values)
        .signal_semaphore_values(&signal_vals);
    let mut sub = vk::SubmitInfo::default()
        .command_buffers(std::slice::from_ref(&cb))
        .wait_semaphores(&waits)
        .wait_dst_stage_mask(&stages);
    if done.as_raw() != 0 {
        sub = sub.signal_semaphores(&signals);
    }
    if ready_val > 0 {
        sub = sub.push_next(&mut ts);
    }
    let fence = s.slots[k].fence;
    (game.vkResetFences.unwrap())(s.game_dev, 1, &fence);
    if (game.vkQueueSubmit.unwrap())(q, 1, &sub, fence) != vk::Result::SUCCESS {
        return None;
    }
    s.slots[k].busy = true;
    if sync || measure {
        wait_game(game, s.game_dev, fence);
        s.slots[k].busy = false;
    }

    if measure {
        let a = std::slice::from_raw_parts(s.readback.ptr, size);
        let b = std::slice::from_raw_parts(s.slots[s.src_slot].t_buf.ptr, size);
        // With the game GPU clipped, it draws only the overlap rows of the
        // band: compare those (the rest of its band is not drawn by design).
        let row = s.extent.width as usize * 4;
        let (ca, cb) = if lv.clip_game {
            let m = (MARGIN as usize).min(size / row);
            if lv.top {
                (&a[size - m * row..], &b[size - m * row..])
            } else {
                (&a[..m * row], &b[..m * row])
            }
        } else {
            (a, b)
        };
        s.psnr = Some(psnr(ca, cb, s.extent.width as usize, OVERLAY_W));
        if s.frames % (MEASURE_EVERY * 10) == 1 {
            if let Some(dir) = std::env::var_os("UNISON_LIVE")
                .map(std::path::PathBuf::from)
                .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            {
                let bgr = matches!(
                    s.format,
                    vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
                );
                for (name, v) in [("split-game.ppm", a), ("split-twin.ppm", b)] {
                    let mut out = format!("P6\n{} {}\n255\n", s.extent.width, s.rows.1 - s.rows.0)
                        .into_bytes();
                    for p in v.chunks_exact(4) {
                        if bgr {
                            out.extend_from_slice(&[p[2], p[1], p[0]]);
                        } else {
                            out.extend_from_slice(&p[..3]);
                        }
                    }
                    let _ = std::fs::write(dir.join(name), out);
                }
            }
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    s.cost_ms = if s.cost_ms == 0.0 {
        ms
    } else {
        s.cost_ms * 0.9 + ms * 0.1
    };
    // Time the game spent waiting for the twin since the last frame
    // (fence and semaphore waits, and the wait just above).
    let late_ns = LATE_NS.swap(0, Ordering::Relaxed);
    s.stats.frames += 1;
    s.stats.late_ns += late_ns;
    s.stats.exch_ms += ms;

    if lv.afr {
        // Next frame: the other GPU's; no clipping (each draws whole frames),
        // but the frame size is kept so scene passes are recognised.
        crate::afr::TWIN_FRAME.store(!presented_twin, Ordering::Relaxed);
        set_frame(Some(afr_frame(
            s.extent.width,
            s.extent.height,
            !presented_twin,
        )));
        write_stats(tw, s, &lv);
        return Some(done);
    }
    crate::afr::TWIN_FRAME.store(false, Ordering::Relaxed);
    // The next frame's band, from this frame's measured lateness.
    choose(s, &lv, late_ns as f64 / 1e6);
    set_frame(Some(Frame {
        width: s.extent.width,
        height: s.extent.height,
        t0: s.rows.0 as i32,
        t1: s.rows.1 as i32,
        top: lv.top,
        clip_game: lv.clip_game,
        clip_twin: lv.clip_twin,
    }));
    write_stats(tw, s, &lv);
    Some(done)
}

// ===========================================================================
// Step 2: each GPU renders only its own region.
//
// Passes the size of the frame (scene, lighting, post effects) are clipped:
// their render area and every scissor inside them. The twin keeps the rows
// from the seam (minus an overlap margin) down; the game GPU keeps the rows
// down to the seam (plus the margin). Passes of other sizes (shadow maps,
// reduced-size buffers) stay whole on both, so lighting and exposure match.
// ===========================================================================

#[derive(Clone, Copy)]
struct Frame {
    width: u32,
    height: u32,
    /// The twin's rows [t0, t1); the game GPU has the rest.
    t0: i32,
    t1: i32,
    top: bool,
    clip_game: bool,
    clip_twin: bool,
}

fn frame() -> &'static Mutex<Option<Frame>> {
    static F: OnceLock<Mutex<Option<Frame>>> = OnceLock::new();
    F.get_or_init(Default::default)
}

fn set_frame(f: Option<Frame>) {
    *frame().lock().unwrap() = f;
}

/// Rows each GPU keeps for a pass of this size: (game, twin), each [y0, y1).
///
/// Clipped: passes with the frame's shape and at least half its width. Games
/// render the scene at an internal resolution (Metro: 2/3 of the output)
/// and upscale at the end; the band and margin scale with the pass. Other
/// shapes (shadow maps) and small passes (bloom and exposure chains) stay
/// whole on both GPUs, so lighting and exposure match.
fn regions(w: u32, h: u32) -> Option<((i32, i32), (i32, i32))> {
    let f = (*frame().lock().unwrap())?;
    if !(f.clip_game || f.clip_twin) || h == 0 {
        return None;
    }
    let aspect = f.width as f64 / f.height as f64;
    if ((w as f64 / h as f64) - aspect).abs() > aspect * 0.01 || w * 2 < f.width {
        return None;
    }
    let k = h as f64 / f.height as f64;
    let (t0, t1) = (
        (f.t0 as f64 * k).floor() as i32,
        (f.t1 as f64 * k).ceil() as i32,
    );
    let m = (MARGIN as f64 * k).ceil() as i32;
    let h = h as i32;
    let game = if !f.clip_game {
        (0, h)
    } else if f.top {
        ((t1 - m).max(0), h)
    } else {
        (0, (t0 + m).min(h))
    };
    let twin = if f.clip_twin {
        ((t0 - m).max(0), (t1 + m).min(h))
    } else {
        (0, h)
    };
    Some((game, twin))
}

/// A scene pass: the frame's shape and at least half its width (the scene
/// at an internal resolution, or the frame itself). Shadow maps are not.
pub fn is_scene_pass(w: u32, h: u32) -> bool {
    let Some(f) = *frame().lock().unwrap() else {
        return false;
    };
    if h == 0 {
        return false;
    }
    let aspect = f.width as f64 / f.height as f64;
    ((w as f64 / h as f64) - aspect).abs() <= aspect * 0.01 && w * 2 >= f.width
}

/// A pass the size of the output frame.
pub fn is_full_frame(w: u32, h: u32) -> bool {
    frame()
        .lock()
        .unwrap()
        .is_some_and(|f| f.width == w && f.height == h)
}

/// Framebuffer sizes (secondary command buffers name their framebuffer in
/// their inheritance info).
fn framebuffers() -> &'static Mutex<HashMap<u64, (u32, u32)>> {
    static F: OnceLock<Mutex<HashMap<u64, (u32, u32)>>> = OnceLock::new();
    F.get_or_init(Default::default)
}

pub fn note_framebuffer(fb: u64, w: u32, h: u32) {
    framebuffers().lock().unwrap().insert(fb, (w, h));
}

/// A secondary command buffer that continues a render pass begins: it is
/// part of that pass (clip region for band splits, scene flag for AFR).
/// Measured: SuperTuxKart draws and sets its scissors in secondaries, so
/// without this neither band clipping nor AFR skipping reached its draws.
/// Without a known framebuffer (dynamic rendering) it is taken as a scene
/// pass of the frame's size.
pub fn secondary_begin(cb: vk::CommandBuffer, framebuffer: u64) {
    let size = framebuffers()
        .lock()
        .unwrap()
        .get(&framebuffer)
        .copied()
        .or_else(|| (*frame().lock().unwrap()).map(|f| (f.width, f.height)));
    let Some((w, h)) = size else { return };
    crate::afr::SECONDARIES.fetch_add(1, Ordering::Relaxed);
    crate::afr::pass_begin(cb.as_raw(), is_scene_pass(w, h));
    match regions(w, h) {
        Some(r) => {
            open().lock().unwrap().insert(cb.as_raw(), r);
        }
        None => {
            open().lock().unwrap().remove(&cb.as_raw());
        }
    }
}

pub fn secondary_end(cb: vk::CommandBuffer) {
    open().lock().unwrap().remove(&cb.as_raw());
    crate::afr::pass_end(cb.as_raw());
}

/// Clip rows of open passes, per game command buffer: (game, twin).
fn open() -> &'static Mutex<HashMap<u64, ((i32, i32), (i32, i32))>> {
    static O: OnceLock<Mutex<HashMap<u64, ((i32, i32), (i32, i32))>>> = OnceLock::new();
    O.get_or_init(Default::default)
}

fn clip(r: vk::Rect2D, rows: (i32, i32)) -> vk::Rect2D {
    let y0 = r.offset.y.max(rows.0);
    let y1 = (r.offset.y + r.extent.height as i32).min(rows.1);
    vk::Rect2D {
        offset: vk::Offset2D {
            x: r.offset.x,
            y: y0,
        },
        extent: vk::Extent2D {
            width: r.extent.width,
            height: (y1 - y0).max(0) as u32,
        },
    }
}

pub unsafe extern "system" fn cmd_begin_rendering(
    cb: vk::CommandBuffer,
    info: *const vk::RenderingInfo,
) {
    let (a, tw) = twin::context(cb);
    let i = *info;
    crate::afr::pass_begin(
        cb.as_raw(),
        is_scene_pass(i.render_area.extent.width, i.render_area.extent.height),
    );
    let reg = regions(i.render_area.extent.width, i.render_area.extent.height);
    let mut gi = i;
    if let Some((g, t)) = reg {
        gi.render_area = clip(i.render_area, g);
        open().lock().unwrap().insert(cb.as_raw(), (g, t));
    } else {
        open().lock().unwrap().remove(&cb.as_raw());
    }
    (a.vkCmdBeginRendering.unwrap())(cb, &gi);
    let Some(tw) = tw else { return };
    let Some(tb) = twin::twin_cb(tw, cb) else {
        return;
    };
    let map = tw.map.lock().unwrap();
    let mut ar = twin::Arena::default();
    map.clear_missing();
    let ti =
        crate::gen::translate::tr_VkRenderingInfo(&map, &mut ar, info) as *mut vk::RenderingInfo;
    if let Some((_, t)) = reg {
        (*ti).render_area = clip(i.render_area, t);
    }
    if map.missing() > 0 {
        drop(map);
        twin::note_skip("vkCmdBeginRendering");
        return;
    }
    drop(map);
    let (w, h) = (i.render_area.extent.width, i.render_area.extent.height);
    crate::replay::run(cb, "begin rendering (split)", move || {
        let _ar = ar;
        (tw.fns.vkCmdBeginRendering.unwrap())(tb, ti);
        crate::profile::pass_begin(tw, tb, w, h);
    });
    crate::quad::pass_begin(
        cb,
        i.render_area.extent.width,
        i.render_area.extent.height,
        &describe(&i),
    );
}

/// Attachments of a dynamic rendering pass, for the pass log.
unsafe fn describe(i: &vk::RenderingInfo) -> String {
    let d = if i.p_depth_attachment.is_null() || (*i.p_depth_attachment).image_view.as_raw() == 0 {
        "no depth".to_string()
    } else {
        let a = &*i.p_depth_attachment;
        format!(
            "depth {:?} load {:?} store {:?}",
            a.image_layout, a.load_op, a.store_op
        )
    };
    format!("{} colour, {d}", i.color_attachment_count)
}

unsafe fn profile_pass_end(cb: vk::CommandBuffer) {
    let (_, tw) = twin::context(cb);
    if let Some(tw) = tw {
        if let Some(tb) = twin::twin_cb(tw, cb) {
            crate::replay::run(cb, "pass end (profile)", move || {
                crate::profile::pass_end(tw, tb)
            });
        }
    }
}

pub unsafe extern "system" fn cmd_end_rendering(cb: vk::CommandBuffer) {
    crate::afr::pass_end(cb.as_raw());
    open().lock().unwrap().remove(&cb.as_raw());
    profile_pass_end(cb);
    crate::gen::hooks::hook_vkCmdEndRendering(cb);
}

pub unsafe extern "system" fn cmd_begin_render_pass(
    cb: vk::CommandBuffer,
    info: *const vk::RenderPassBeginInfo,
    contents: vk::SubpassContents,
) {
    begin_pass_common(
        cb,
        info,
        |c, i| {
            let (a, _) = twin::context(c);
            (a.vkCmdBeginRenderPass.unwrap())(c, i, contents);
        },
        move |tw, tb, ti| (tw.fns.vkCmdBeginRenderPass.unwrap())(tb, ti, contents),
    );
}

pub unsafe extern "system" fn cmd_begin_render_pass2(
    cb: vk::CommandBuffer,
    info: *const vk::RenderPassBeginInfo,
    sub: *const vk::SubpassBeginInfo,
) {
    begin_pass_common(
        cb,
        info,
        |c, i| {
            let (a, _) = twin::context(c);
            (a.vkCmdBeginRenderPass2.unwrap())(c, i, sub);
        },
        {
            // Owned copy (pNext dropped): the call may run on the replay worker.
            let sb = if sub.is_null() {
                None
            } else {
                let mut c: vk::SubpassBeginInfo<'static> = std::mem::transmute(*sub);
                c.p_next = std::ptr::null();
                Some(c)
            };
            move |tw, tb, ti| {
                (tw.fns.vkCmdBeginRenderPass2.unwrap())(
                    tb,
                    ti,
                    sb.as_ref().map_or(std::ptr::null(), |c| c as *const _),
                )
            }
        },
    );
}

unsafe fn begin_pass_common(
    cb: vk::CommandBuffer,
    info: *const vk::RenderPassBeginInfo,
    game: impl Fn(vk::CommandBuffer, *const vk::RenderPassBeginInfo),
    twin_call: impl FnOnce(&'static Twin, vk::CommandBuffer, *const vk::RenderPassBeginInfo) + 'static,
) {
    let (_, tw) = twin::context(cb);
    let i = *info;
    crate::afr::pass_begin(
        cb.as_raw(),
        is_scene_pass(i.render_area.extent.width, i.render_area.extent.height),
    );
    let reg = regions(i.render_area.extent.width, i.render_area.extent.height);
    let mut gi = i;
    if let Some((g, t)) = reg {
        gi.render_area = clip(i.render_area, g);
        open().lock().unwrap().insert(cb.as_raw(), (g, t));
    } else {
        open().lock().unwrap().remove(&cb.as_raw());
    }
    game(cb, &gi);
    let Some(tw) = tw else { return };
    let Some(tb) = twin::twin_cb(tw, cb) else {
        return;
    };
    let map = tw.map.lock().unwrap();
    let mut ar = twin::Arena::default();
    map.clear_missing();
    let ti = crate::gen::translate::tr_VkRenderPassBeginInfo(&map, &mut ar, info)
        as *mut vk::RenderPassBeginInfo;
    if let Some((_, t)) = reg {
        (*ti).render_area = clip(i.render_area, t);
    }
    if map.missing() > 0 {
        drop(map);
        twin::note_skip("vkCmdBeginRenderPass");
        return;
    }
    drop(map);
    let (w, h) = (i.render_area.extent.width, i.render_area.extent.height);
    crate::replay::run(cb, "begin render pass (split)", move || {
        let _ar = ar;
        twin_call(tw, tb, ti);
        crate::profile::pass_begin(tw, tb, w, h);
    });
    crate::quad::pass_begin(
        cb,
        i.render_area.extent.width,
        i.render_area.extent.height,
        "render pass",
    );
}

pub unsafe extern "system" fn cmd_end_render_pass(cb: vk::CommandBuffer) {
    crate::afr::pass_end(cb.as_raw());
    open().lock().unwrap().remove(&cb.as_raw());
    profile_pass_end(cb);
    crate::gen::hooks::hook_vkCmdEndRenderPass(cb);
}

pub unsafe extern "system" fn cmd_end_render_pass2(
    cb: vk::CommandBuffer,
    info: *const vk::SubpassEndInfo,
) {
    crate::afr::pass_end(cb.as_raw());
    open().lock().unwrap().remove(&cb.as_raw());
    profile_pass_end(cb);
    crate::gen::hooks::hook_vkCmdEndRenderPass2(cb, info);
}

pub static CLIPPED_SCISSORS: AtomicU64 = AtomicU64::new(0);

unsafe fn scissors(
    cb: vk::CommandBuffer,
    n: u32,
    rects: *const vk::Rect2D,
) -> Option<(Vec<vk::Rect2D>, Vec<vk::Rect2D>)> {
    let (g, t) = *open().lock().unwrap().get(&cb.as_raw())?;
    CLIPPED_SCISSORS.fetch_add(1, Ordering::Relaxed);
    let src = std::slice::from_raw_parts(rects, n as usize);
    Some((
        src.iter().map(|r| clip(*r, g)).collect(),
        src.iter().map(|r| clip(*r, t)).collect(),
    ))
}

pub unsafe extern "system" fn cmd_set_scissor(
    cb: vk::CommandBuffer,
    first: u32,
    n: u32,
    rects: *const vk::Rect2D,
) {
    let (a, tw) = twin::context(cb);
    let Some((g, t)) = scissors(cb, n, rects) else {
        crate::gen::hooks::hook_vkCmdSetScissor(cb, first, n, rects);
        return;
    };
    (a.vkCmdSetScissor.unwrap())(cb, first, n, g.as_ptr());
    if let Some(tw) = tw {
        if let Some(tb) = twin::twin_cb(tw, cb) {
            crate::replay::run(cb, "set scissor (split)", move || {
                (tw.fns.vkCmdSetScissor.unwrap())(tb, first, n, t.as_ptr())
            });
        }
    }
}

pub unsafe extern "system" fn cmd_set_scissor_with_count(
    cb: vk::CommandBuffer,
    n: u32,
    rects: *const vk::Rect2D,
) {
    let (a, tw) = twin::context(cb);
    let Some((g, t)) = scissors(cb, n, rects) else {
        crate::gen::hooks::hook_vkCmdSetScissorWithCount(cb, n, rects);
        return;
    };
    (a.vkCmdSetScissorWithCount.unwrap())(cb, n, g.as_ptr());
    if let Some(tw) = tw {
        if let Some(tb) = twin::twin_cb(tw, cb) {
            crate::replay::run(cb, "set scissor with count (split)", move || {
                (tw.fns.vkCmdSetScissorWithCount.unwrap())(tb, n, t.as_ptr())
            });
        }
    }
}

/// Hooks of this file by command name (used when a twin is running and the
/// split clips passes).
pub fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    unsafe {
        let f: *const () = match name {
            b"vkCmdBeginRendering" | b"vkCmdBeginRenderingKHR" => cmd_begin_rendering as *const (),
            b"vkCmdEndRendering" | b"vkCmdEndRenderingKHR" => cmd_end_rendering as *const (),
            b"vkCmdBeginRenderPass" => cmd_begin_render_pass as *const (),
            b"vkCmdBeginRenderPass2" | b"vkCmdBeginRenderPass2KHR" => {
                cmd_begin_render_pass2 as *const ()
            }
            b"vkCmdEndRenderPass" => cmd_end_render_pass as *const (),
            b"vkCmdEndRenderPass2" | b"vkCmdEndRenderPass2KHR" => cmd_end_render_pass2 as *const (),
            b"vkCmdSetScissor" => cmd_set_scissor as *const (),
            b"vkCmdSetScissorWithCount" | b"vkCmdSetScissorWithCountEXT" => {
                cmd_set_scissor_with_count as *const ()
            }
            _ => return None,
        };
        Some(std::mem::transmute::<*const (), unsafe extern "system" fn()>(f))
    }
}

// ---- Pipelined exchange ---------------------------------------------------------

/// One band hand-over: wait for the twin's copy-out, move the band into the
/// game's upload buffer, then release the game GPU's stitch.
struct Job {
    twin_dev: vk::Device,
    wait: vk::PFN_vkWaitForFences,
    t_fence: vk::Fence,
    src: *mut u8,
    dst: *mut u8,
    size: usize,
    /// Seam marker: byte offset and length to paint magenta.
    mark: Option<(usize, usize)>,
    /// Tint the band (split lab): Some(bgr).
    tint: Option<bool>,
    game_dev: vk::Device,
    signal: Option<vk::PFN_vkSignalSemaphore>,
    ready: vk::Semaphore,
    /// Timeline value to signal (0: synchronous, nothing to signal).
    value: u64,
}
unsafe impl Send for Job {}

/// Runs a job. Always signals, even if the twin is lost or late, so the
/// game GPU is never left waiting forever.
unsafe fn run_job(j: Job, late: bool) {
    let t0 = Instant::now();
    loop {
        let r = (j.wait)(j.twin_dev, 1, &j.t_fence, vk::TRUE, 250_000_000);
        if r != vk::Result::TIMEOUT {
            if r == vk::Result::ERROR_DEVICE_LOST {
                twin::note_mismatch("split: band copy", r);
            }
            break;
        }
        if t0.elapsed().as_secs_f32() > 2.0 {
            crate::log_line("Split: twin band late by over 2 s; stitching what is there".into());
            break;
        }
    }
    if late {
        LATE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let tc = Instant::now();
    let _copy = CopyTimer(tc);
    match j.tint {
        // Tinted on the way (dst is write-combined: never read it back).
        Some(bgr) => crate::hud::tint_copy(std::slice::from_raw_parts(j.src, j.size), j.dst, bgr),
        None => std::ptr::copy_nonoverlapping(j.src, j.dst, j.size),
    }
    if let Some((at, len)) = j.mark {
        for i in 0..len / 4 {
            let p = j.dst.add(at + i * 4);
            *p = 255;
            *p.add(1) = 0;
            *p.add(2) = 255;
        }
    }
    if j.value > 0 {
        if let Some(sig) = j.signal {
            let si = vk::SemaphoreSignalInfo::default()
                .semaphore(j.ready)
                .value(j.value);
            sig(j.game_dev, &si);
        }
    }
}

/// The live readout's lines (split lab).
fn hud_lines(s: &mut Split, lv: &crate::Live) -> Vec<String> {
    let now = Instant::now();
    if let Some(t) = s.last_present.replace(now) {
        let fps = 1.0 / (now - t).as_secs_f64().max(1e-6);
        s.fps_ema = if s.fps_ema == 0.0 {
            fps
        } else {
            s.fps_ema * 0.95 + fps * 0.05
        };
    }
    let share = (s.rows.1 - s.rows.0) as f64 / s.extent.height as f64 * 100.0;
    let mode = if lv.afr {
        "AFR"
    } else if lv.seek {
        "BAND SEEK"
    } else if lv.auto {
        "BAND AUTO"
    } else {
        "BAND FIXED"
    };
    vec![
        "UNISON SPLIT LAB".to_string(),
        format!("MODE {mode}"),
        if lv.afr {
            format!("FRAME BY {}", if share > 50.0 { "2ND GPU" } else { "5080" })
        } else {
            format!("5080 {:.0}%  2ND {:.0}%", 100.0 - share, share)
        },
        format!("FPS {:.0}  WAIT {:.2} MS", s.fps_ema, s.late_ema),
        match s.psnr {
            Some(p) if p.is_finite() => format!("MATCH {:.0} DB", p),
            Some(_) => "MATCH EXACT".to_string(),
            None => "MATCH -".to_string(),
        },
    ]
}

/// Bounded wait for one of our own fences on the twin.
unsafe fn wait_twin_fence(tf: &crate::gen::fns::DeviceFns, dev: vk::Device, fence: vk::Fence) {
    let t0 = Instant::now();
    while (tf.vkWaitForFences.unwrap())(dev, 1, &fence, vk::TRUE, 250_000_000)
        == vk::Result::TIMEOUT
    {
        if t0.elapsed().as_secs_f32() > 2.0 {
            break;
        }
    }
}

/// Bounded wait for one of our own fences on the game GPU.
unsafe fn wait_game(game: &crate::gen::fns::DeviceFns, dev: vk::Device, fence: vk::Fence) {
    let t0 = Instant::now();
    while (game.vkWaitForFences.unwrap())(dev, 1, &fence, vk::TRUE, 250_000_000)
        == vk::Result::TIMEOUT
    {
        if t0.elapsed().as_secs_f32() > 5.0 {
            crate::log_line("Split: stitch not done after 5 s; going on".into());
            break;
        }
    }
}

/// AFR clip for the next frame: the GPU that does not own it keeps only a
/// 32-row sliver of each scene pass (render area and scissors), so it does
/// not load, clear, resolve and store full-frame attachments (measured: at
/// 405 MHz memory the 5080's scene pass cost ~10 ms with zero draws).
fn afr_frame(width: u32, height: u32, twin_owns_next: bool) -> Frame {
    if twin_owns_next {
        Frame {
            width,
            height,
            t0: 0,
            t1: height as i32,
            top: false,
            clip_game: true,
            clip_twin: false,
        }
    } else {
        Frame {
            width,
            height,
            t0: height as i32,
            t1: height as i32,
            top: false,
            clip_game: false,
            clip_twin: true,
        }
    }
}

// ===========================================================================
// AFR with deferred present (split lab): the second GPU's frame N is only
// queued at its present; the game goes on to record frame N+1 for the 5080.
// At frame N+1's present, frame N is finished (band wait, stitch, present)
// and then N+1 is presented: both GPUs work at the same time, frames still
// appear in order (in pairs).
// ===========================================================================

/// A second-GPU frame waiting to be presented.
struct PendingFrame {
    swapchain: vk::SwapchainKHR,
    index: u32,
    img: vk::Image,
    slot: usize,
    waits: Vec<vk::Semaphore>,
}
unsafe impl Send for PendingFrame {}

fn pending_frame() -> &'static Mutex<Option<PendingFrame>> {
    static P: OnceLock<Mutex<Option<PendingFrame>>> = OnceLock::new();
    P.get_or_init(Default::default)
}

pub enum AfrPresent {
    /// Present the game's call as it is.
    Pass,
    /// Do not present now (the frame is the second GPU's; presented later).
    Defer,
}

pub unsafe fn afr_present(
    tw: &Twin,
    game: &crate::gen::fns::DeviceFns,
    q: vk::Queue,
    info: &vk::PresentInfoKHR,
    lv: crate::Live,
    present: &dyn Fn(&vk::PresentInfoKHR) -> vk::Result,
) -> AfrPresent {
    if info.swapchain_count != 1 || twin::lost() {
        return AfrPresent::Pass;
    }
    let mut all = splits().lock().unwrap();
    let key = tw.device.as_raw();
    let sc = *info.p_swapchains;
    let stale = all
        .get(&key)
        .map(|s| s.swapchain != sc || s.cap_rows < s.extent.height)
        .unwrap_or(true);
    if stale {
        all.remove(&key);
        match setup(tw, game, q, 1.0, 1.0) {
            Some(s) if s.swapchain == sc => {
                all.insert(key, s);
            }
            _ => return AfrPresent::Pass,
        }
    }
    let s = all.get_mut(&key).unwrap();
    crate::afr::ON.store(true, Ordering::Relaxed);
    crate::replay::set(lv.async_replay, lv.replay_workers as usize);
    let tf = &tw.fns;
    let this_twin = crate::afr::TWIN_FRAME.load(Ordering::Relaxed);
    s.rows = (0, s.extent.height);
    let reg = region(s);
    let size = s.extent.width as usize * s.extent.height as usize * 4;
    // The next frame belongs to the other GPU; frame size kept so scene
    // passes are recognised, no clipping.
    crate::afr::TWIN_FRAME.store(!this_twin, Ordering::Relaxed);
    set_frame(Some(afr_frame(s.extent.width, s.extent.height, !this_twin)));
    s.frames += 1;
    s.stats.frames += 1;
    s.stats.late_ns += LATE_NS.swap(0, Ordering::Relaxed);
    s.rows = if this_twin {
        (0, s.extent.height)
    } else {
        (0, 0)
    };
    if this_twin {
        // Queue the copy of the second GPU's whole frame; present later.
        let idx = *info.p_image_indices as usize;
        let Some(&img) = s.images.get(idx) else {
            return AfrPresent::Pass;
        };
        let t_img = tw.map.read().unwrap().get(img);
        if t_img.as_raw() == 0 {
            return AfrPresent::Pass;
        }
        let k = (s.frames % SLOTS as u64) as usize;
        if s.slots[k].busy {
            wait_game(game, s.game_dev, s.slots[k].fence);
            s.slots[k].busy = false;
        }
        let sl = &s.slots[k];
        if sl.t_pending {
            wait_twin_fence(tf, tw.device, sl.t_fence);
        }
        (tf.vkResetCommandBuffer.unwrap())(sl.t_cb, vk::CommandBufferResetFlags::empty());
        (tf.vkBeginCommandBuffer.unwrap())(
            sl.t_cb,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        );
        let to_src = barrier(
            t_img,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::TRANSFER_READ,
        );
        (tf.vkCmdPipelineBarrier.unwrap())(
            sl.t_cb,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            1,
            &to_src,
        );
        (tf.vkCmdCopyImageToBuffer.unwrap())(
            sl.t_cb,
            t_img,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            sl.t_buf.buf,
            1,
            &reg,
        );
        let back = barrier(
            t_img,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::AccessFlags::TRANSFER_READ,
            vk::AccessFlags::MEMORY_READ,
        );
        let host = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        (tf.vkCmdPipelineBarrier.unwrap())(
            sl.t_cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::DependencyFlags::empty(),
            1,
            &host,
            0,
            std::ptr::null(),
            1,
            &back,
        );
        (tf.vkEndCommandBuffer.unwrap())(sl.t_cb);
        (tf.vkResetFences.unwrap())(tw.device, 1, &sl.t_fence);
        let (t_cb, t_fence, queue_b, submit_fn) =
            (sl.t_cb, sl.t_fence, tw.queue_b, tf.vkQueueSubmit.unwrap());
        let submit = move || {
            let tsub = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&t_cb));
            let _q = twin::queue_lock();
            submit_fn(queue_b, 1, &tsub, t_fence);
        };
        if crate::replay::deferring() {
            crate::replay::push_submit(submit);
        } else {
            submit();
        }
        s.slots[k].t_pending = true;
        let waits: Vec<vk::Semaphore> = (0..info.wait_semaphore_count as usize)
            .map(|i| *info.p_wait_semaphores.add(i))
            .collect();
        *pending_frame().lock().unwrap() = Some(PendingFrame {
            swapchain: sc,
            index: idx as u32,
            img,
            slot: k,
            waits,
        });
        s.rows = (0, s.extent.height);
        write_stats(tw, s, &lv);
        return AfrPresent::Defer;
    }
    // A 5080 frame: first finish and present the second GPU's frame before it.
    if let Some(p) = pending_frame().lock().unwrap().take() {
        let k = p.slot;
        let job = Job {
            twin_dev: tw.device,
            wait: tf.vkWaitForFences.unwrap(),
            t_fence: s.slots[k].t_fence,
            src: s.slots[k].t_buf.ptr,
            dst: s.slots[k].upload.ptr,
            size,
            mark: None,
            tint: None,
            game_dev: s.game_dev,
            signal: game.vkSignalSemaphore,
            ready: s.ready,
            value: 0,
        };
        run_job(job, true);
        s.slots[k].t_pending = false;
        let cb = s.slots[k].cb;
        (game.vkResetCommandBuffer.unwrap())(cb, vk::CommandBufferResetFlags::empty());
        (game.vkBeginCommandBuffer.unwrap())(
            cb,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        );
        let b = barrier(
            p.img,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::TRANSFER_WRITE,
        );
        (game.vkCmdPipelineBarrier.unwrap())(
            cb,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            1,
            &b,
        );
        (game.vkCmdCopyBufferToImage.unwrap())(
            cb,
            s.slots[k].upload.buf,
            p.img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            1,
            &reg,
        );
        if lv.show
            && s.extent.width as usize > crate::hud::W + 20
            && s.extent.height as usize > crate::hud::H + 20
        {
            let bgr = matches!(
                s.format,
                vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
            );
            let mut lines = hud_lines(s, &lv);
            lines[2] = "FRAME BY 2ND GPU".into();
            let px = crate::hud::render(&lines, 1.0, bgr);
            std::ptr::copy_nonoverlapping(px.as_ptr(), s.slots[k].hud.ptr, px.len());
            let mb = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
            (game.vkCmdPipelineBarrier.unwrap())(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                1,
                &mb,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
            let hreg = vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D {
                    x: (s.extent.width as usize - crate::hud::W - 10) as i32,
                    y: 10,
                    z: 0,
                },
                image_extent: vk::Extent3D {
                    width: crate::hud::W as u32,
                    height: crate::hud::H as u32,
                    depth: 1,
                },
            };
            (game.vkCmdCopyBufferToImage.unwrap())(
                cb,
                s.slots[k].hud.buf,
                p.img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                1,
                &hreg,
            );
        }
        let b = barrier(
            p.img,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::MEMORY_READ,
        );
        (game.vkCmdPipelineBarrier.unwrap())(
            cb,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::DependencyFlags::empty(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            1,
            &b,
        );
        (game.vkEndCommandBuffer.unwrap())(cb);
        let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; p.waits.len()];
        let done = s
            .done
            .get(p.index as usize)
            .copied()
            .unwrap_or(vk::Semaphore::null());
        let signals = [done];
        let mut sub = vk::SubmitInfo::default()
            .command_buffers(std::slice::from_ref(&cb))
            .wait_semaphores(&p.waits)
            .wait_dst_stage_mask(&stages);
        if done.as_raw() != 0 {
            sub = sub.signal_semaphores(&signals);
        }
        let fence = s.slots[k].fence;
        (game.vkResetFences.unwrap())(s.game_dev, 1, &fence);
        if (game.vkQueueSubmit.unwrap())(q, 1, &sub, fence) == vk::Result::SUCCESS {
            s.slots[k].busy = true;
            let pi = vk::PresentInfoKHR::default()
                .swapchains(std::slice::from_ref(&p.swapchain))
                .image_indices(std::slice::from_ref(&p.index));
            let pi = if done.as_raw() != 0 {
                pi.wait_semaphores(&signals)
            } else {
                pi
            };
            present(&pi);
        }
    }
    write_stats(tw, s, &lv);
    AfrPresent::Pass
}
