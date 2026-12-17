//! VK_LAYER_UNISON_split: the Unison runtime layer (milestone 1).
//!
//! Loaded into one game by the Unison app (environment variables only,
//! nothing installed system-wide). What it does now:
//!
//! 1. One-GPU view: the game sees a single Vulkan GPU (the display GPU),
//!    under the identity name Unison chooses; other GPUs are hidden from it.
//! 2. Calibration capture: after a warm-up, every render pass and compute
//!    dispatch of 120 frames is timed with GPU timestamps, and how each pass
//!    loads its attachments is recorded.
//! 3. Writes the result as a unison-core trace (JSON) for the calibrator.
//! 4. Live status file for the Unison app, rewritten a few times a second.
//!
//! Not yet: reads through descriptor sets (sampled images) are not
//! tracked, so the classification only sees attachment loads.

#![allow(clippy::missing_safety_doc, non_snake_case)]

use ash::vk;
use ash::vk::Handle;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;
mod gen;
mod spirv;
pub mod twin;
pub mod split;
mod profile;
mod quad;
mod replay;
mod hud;
mod afr;

use unison_core::live::{LiveStatus, StepState};
use unison_core::trace::{Access, AccessMode, Format, Frame, GraphicsApi, Pass, PassKind, Resource, Trace};

/// Frames to skip before measuring (UNISON_WARMUP_FRAMES) and frames to
/// measure (UNISON_CAPTURE_FRAMES).
fn warmup_frames() -> u64 {
    std::env::var("UNISON_WARMUP_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(300)
}
fn capture_frames() -> u64 {
    std::env::var("UNISON_CAPTURE_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(120)
}
const SLOTS: usize = 4;
const QUERIES_PER_SLOT: u32 = 4096;

// ---- Loader interface (vk_layer.h) -------------------------------------

#[repr(C)]
struct LayerInstanceLink {
    next: *mut LayerInstanceLink,
    next_gipa: vk::PFN_vkGetInstanceProcAddr,
    next_gpdpa: *const c_void,
}

#[repr(C)]
struct LayerInstanceCreateInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    function: i32,
    u: [*mut c_void; 2],
}

#[repr(C)]
struct LayerDeviceLink {
    next: *mut LayerDeviceLink,
    next_gipa: vk::PFN_vkGetInstanceProcAddr,
    next_gdpa: vk::PFN_vkGetDeviceProcAddr,
}

#[repr(C)]
struct LayerDeviceCreateInfo {
    s_type: vk::StructureType,
    p_next: *const c_void,
    function: i32,
    u: *mut c_void,
}

#[repr(C)]
pub struct NegotiateLayerInterface {
    s_type: i32,
    p_next: *mut c_void,
    version: u32,
    gipa: Option<vk::PFN_vkGetInstanceProcAddr>,
    gdpa: Option<vk::PFN_vkGetDeviceProcAddr>,
    gpdpa: *const c_void,
}

const LOADER_INSTANCE_CREATE_INFO: vk::StructureType = vk::StructureType::from_raw(47);
const LOADER_DEVICE_CREATE_INFO: vk::StructureType = vk::StructureType::from_raw(48);
const LAYER_LINK_INFO: i32 = 0;

/// Dispatch key: every dispatchable handle starts with the loader's table pointer.
unsafe fn key<T: vk::Handle>(h: T) -> usize {
    *(h.as_raw() as *const usize)
}

unsafe fn load<T>(f: vk::PFN_vkVoidFunction) -> Option<T> {
    f.map(|p| std::mem::transmute_copy(&p))
}

// ---- State -------------------------------------------------------------

struct Inst {
    handle: vk::Instance,
    gipa: vk::PFN_vkGetInstanceProcAddr,
    enumerate: vk::PFN_vkEnumeratePhysicalDevices,
    enumerate_groups: Option<vk::PFN_vkEnumeratePhysicalDeviceGroups>,
    props: vk::PFN_vkGetPhysicalDeviceProperties,
    props2: Option<vk::PFN_vkGetPhysicalDeviceProperties2>,
    mem_props: Option<vk::PFN_vkGetPhysicalDeviceMemoryProperties>,
    enum_dev_exts: Option<vk::PFN_vkEnumerateDeviceExtensionProperties>,
    features: Option<vk::PFN_vkGetPhysicalDeviceFeatures>,
    features2: Option<vk::PFN_vkGetPhysicalDeviceFeatures2>,
    format_props: Option<vk::PFN_vkGetPhysicalDeviceFormatProperties>,
    format_props2: Option<vk::PFN_vkGetPhysicalDeviceFormatProperties2>,
    image_format_props: Option<vk::PFN_vkGetPhysicalDeviceImageFormatProperties>,
    image_format_props2: Option<vk::PFN_vkGetPhysicalDeviceImageFormatProperties2>,
    destroy: vk::PFN_vkDestroyInstance,
    /// The GPU shown to the game; the others are hidden.
    shown: Option<vk::PhysicalDevice>,
}

#[derive(Clone, Copy)]
struct DevFns {
    destroy: vk::PFN_vkDestroyDevice,
    queue_submit: vk::PFN_vkQueueSubmit,
    queue_submit2: Option<vk::PFN_vkQueueSubmit2>,
    queue_present: Option<vk::PFN_vkQueuePresentKHR>,
    create_image: vk::PFN_vkCreateImage,
    create_image_view: vk::PFN_vkCreateImageView,
    create_framebuffer: vk::PFN_vkCreateFramebuffer,
    create_render_pass: vk::PFN_vkCreateRenderPass,
    create_render_pass2: Option<vk::PFN_vkCreateRenderPass2>,
    begin_cb: vk::PFN_vkBeginCommandBuffer,
    begin_rp: vk::PFN_vkCmdBeginRenderPass,
    begin_rp2: Option<vk::PFN_vkCmdBeginRenderPass2>,
    end_rp: vk::PFN_vkCmdEndRenderPass,
    end_rp2: Option<vk::PFN_vkCmdEndRenderPass2>,
    begin_rendering: Option<vk::PFN_vkCmdBeginRendering>,
    end_rendering: Option<vk::PFN_vkCmdEndRendering>,
    dispatch: vk::PFN_vkCmdDispatch,
    write_ts: vk::PFN_vkCmdWriteTimestamp,
    create_qp: vk::PFN_vkCreateQueryPool,
    get_qp_results: vk::PFN_vkGetQueryPoolResults,
    reset_qp: Option<vk::PFN_vkResetQueryPool>,
    create_swapchain: Option<vk::PFN_vkCreateSwapchainKHR>,
    get_swapchain_images: Option<vk::PFN_vkGetSwapchainImagesKHR>,
    create_shader_module: vk::PFN_vkCreateShaderModule,
    create_compute_pipelines: vk::PFN_vkCreateComputePipelines,
    create_rt_pipelines: Option<vk::PFN_vkCreateRayTracingPipelinesKHR>,
    update_descriptor_sets: vk::PFN_vkUpdateDescriptorSets,
    bind_pipeline: vk::PFN_vkCmdBindPipeline,
    bind_descriptor_sets: vk::PFN_vkCmdBindDescriptorSets,
    dispatch_indirect: vk::PFN_vkCmdDispatchIndirect,
    trace_rays: Option<vk::PFN_vkCmdTraceRaysKHR>,
    wait_fences: vk::PFN_vkWaitForFences,
    acquire: Option<vk::PFN_vkAcquireNextImageKHR>,
    queue_wait_idle: vk::PFN_vkQueueWaitIdle,
    device_wait_idle: vk::PFN_vkDeviceWaitIdle,
    wait_semaphores: Option<vk::PFN_vkWaitSemaphores>,
}

#[derive(Clone, Copy)]
struct ImageInfo {
    format: vk::Format,
    width: u32,
    height: u32,
    layers: u32,
    mips: u32,
    presented: bool,
}

#[derive(Clone)]
enum EventKind {
    Pass { width: u32, height: u32, attachments: Vec<(u64, bool)> },
    /// x = y = z = 0 for an indirect dispatch. Accesses: (image, use).
    Dispatch { x: u32, y: u32, z: u32, accesses: Vec<(u64, spirv::Use)> },
    TraceRays { w: u32, h: u32, accesses: Vec<(u64, spirv::Use)> },
}

/// Pipelines and descriptor sets bound in one command buffer, per bind point.
#[derive(Default, Clone)]
struct Bound {
    pipeline: HashMap<i32, u64>,
    sets: HashMap<(i32, u32), u64>,
}

#[derive(Clone)]
struct Event {
    kind: EventKind,
    slot: usize,
    q0: u32,
    q1: Option<u32>,
}

struct CapturedFrame {
    index: u64,
    events: Vec<Event>,
}

struct Dev {
    handle: vk::Device,
    gdpa: vk::PFN_vkGetDeviceProcAddr,
    fns: DevFns,
    ts_period_ns: f32,
    gpu_name: String,
    pool: Option<vk::QueryPool>,
    images: HashMap<u64, ImageInfo>,
    views: HashMap<u64, u64>,
    fbs: HashMap<u64, Vec<u64>>,
    rps: HashMap<u64, Vec<bool>>, // per attachment: previous contents loaded?
    cb_events: HashMap<u64, Vec<Event>>,
    swap_extent: (u32, u32),
    modules: HashMap<u64, spirv::Bindings>,
    pipelines: HashMap<u64, spirv::Bindings>,
    /// descriptor set -> binding -> images
    set_images: HashMap<u64, HashMap<u32, Vec<u64>>>,
    bound: HashMap<u64, Bound>,
    // capture
    slot: usize,
    next_query: u32,
    instrument: bool,
    pending: [Vec<CapturedFrame>; SLOTS],
    current: Vec<Event>,
    done_frames: Vec<(u64, Vec<(EventKind, f64)>)>,
}

struct Global {
    instances: HashMap<usize, Inst>,
    devices: HashMap<usize, Dev>,
    live: LiveStatus,
    live_path: Option<PathBuf>,
    trace_path: Option<PathBuf>,
    last_write: Instant,
    start: Instant,
    frame: u64,
    fps_frames: u32,
    fps_since: Instant,
    capture_started: Option<u64>,
    finished: bool,
    /// Thread that presents: only its waits count as "blocked on the GPU".
    present_thread: Option<std::thread::ThreadId>,
    /// Seconds the present thread spent waiting since the last present.
    wait_s: f64,
    last_present: Option<Instant>,
    /// Capture window: frames, total interval, total waiting (seconds).
    cap_frames: u64,
    cap_interval_s: f64,
    cap_wait_s: f64,
}

fn global() -> MutexGuard<'static, Global> {
    let G = &GLOBAL_CELL;
    G.get_or_init(|| {
        let live_path = std::env::var_os("UNISON_LIVE").map(PathBuf::from);
        let trace_path = std::env::var_os("UNISON_TRACE_OUT").map(PathBuf::from);
        let game = std::env::var("UNISON_GAME").unwrap_or_else(|_| {
            std::env::current_exe().ok().and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned())).unwrap_or_default()
        });
        let mut live = LiveStatus { game, pid: std::process::id(), ..Default::default() };
        for label in ["One-GPU view", "Warm-up", "Capture", "Timing readback", "Trace"] {
            live.step_mut(label);
        }
        live.log("Unison layer loaded");
        Mutex::new(Global {
            instances: HashMap::new(),
            devices: HashMap::new(),
            live,
            live_path,
            trace_path,
            last_write: Instant::now(),
            start: Instant::now(),
            frame: 0,
            fps_frames: 0,
            fps_since: Instant::now(),
            capture_started: None,
            finished: false,
            present_thread: None,
            wait_s: 0.0,
            last_present: None,
            cap_frames: 0,
            cap_interval_s: 0.0,
            cap_wait_s: 0.0,
        })
    })
    .lock()
    .unwrap_or_else(|e| e.into_inner())
}

impl Global {
    fn write_live(&mut self, force: bool) {
        if !force && self.last_write.elapsed().as_millis() < 200 {
            return;
        }
        self.last_write = Instant::now();
        self.live.uptime_s = self.start.elapsed().as_secs_f32();
        if let Some(p) = &self.live_path {
            let _ = self.live.write_atomic(p);
        }
    }
}

/// When a twin GPU is running for the device that owns `h`, the hook that
/// mirrors `name` (it runs the call on the game's GPU itself, then on the twin).
unsafe fn tw<T, H: Handle + Copy>(h: H, name: &[u8]) -> Option<T> {
    let ctx = twin::lookup_ctx(key(h))?;
    ctx.twin.as_ref()?;
    let f = quad::lookup(name).or_else(|| split::lookup(name)).or_else(|| twin::special_lookup(name)).or_else(|| gen::hooks::lookup(name))?;
    Some(std::mem::transmute_copy(&f))
}

/// Layer settings: `unison-settings.json` next to the DLL (environment
/// variables override): {"enabled_games": ["metro.exe", ...], "twin": "igpu"}.
/// With a non-empty list, games not on it get a dormant layer that passes
/// every call straight through.
#[derive(serde::Deserialize, Default, Clone)]
struct Settings {
    #[serde(default)]
    enabled_games: Vec<String>,
    #[serde(default)]
    twin: Option<String>,
    #[serde(default)]
    validate: bool,
    /// Split frame: share of the frame's rows (from the bottom) the second
    /// GPU renders; 0 = off (mirror only).
    #[serde(default)]
    split: f32,
    /// Draw a thin line on the seam where the second GPU's part starts.
    #[serde(default)]
    split_marker: bool,
    /// Step 2: clip frame-sized passes to each GPU's own region.
    #[serde(default)]
    clip_game: bool,
    #[serde(default)]
    clip_twin: bool,
    /// Diagnostic: paint the second GPU's image magenta before read-back.
    #[serde(default)]
    split_test: bool,
    /// Move the band with the measured load (between split_min and split_max).
    #[serde(default)]
    auto: bool,
    #[serde(default)]
    split_min: Option<f32>,
    #[serde(default)]
    split_max: Option<f32>,
    /// The second GPU's band at the top of the frame instead of the bottom.
    #[serde(default)]
    top: bool,
    /// Time the second GPU's work for 60 frames (when this turns on).
    #[serde(default)]
    profile: bool,
    /// Search the game's CPU-written data for its projection matrix.
    #[serde(default)]
    find_camera: bool,
    /// Quad view experiment (at launch): the twin gets zoomed variants of
    /// the game's 3D pipelines (inner view, zoom quad_zoom around
    /// quad_x, quad_y in clip space).
    #[serde(default)]
    quad_view: bool,
    #[serde(default)]
    quad_zoom: Option<f32>,
    #[serde(default)]
    quad_x: f32,
    #[serde(default)]
    quad_y: f32,
    /// Live: bind the zoomed variants in scene passes.
    #[serde(default)]
    quad_on: bool,
    /// Live diagnostic: zoom only scene passes of this width (0 = all).
    #[serde(default)]
    quad_only_w: u32,
    /// Live diagnostic: zoom only the first N scene passes of a frame.
    #[serde(default)]
    quad_max_pass: u32,
    /// Live diagnostic: log one frame's scene passes.
    #[serde(default)]
    log_passes: bool,
    /// Quad view without hiding pipeline libraries (variants then exist only
    /// for the game's whole pipelines).
    #[serde(default)]
    quad_keep_gpl: bool,
    /// Diagnostic (at launch): robust buffer/image access on the twin.
    #[serde(default)]
    twin_robust: bool,
    /// Diagnostic (at launch, with validate): GPU-assisted validation.
    #[serde(default)]
    gpu_av: bool,
    /// Live: the old fully synchronous present (both GPUs drained every
    /// frame). Off = pipelined: the band copy is queued and a helper thread
    /// releases the game GPU's stitch when the twin's band is ready.
    #[serde(default)]
    sync: bool,
    /// Live: record the twin's commands on a worker thread (async replay).
    #[serde(default)]
    async_replay: bool,
    /// Live: 1 = the 5080 shows the twin's band of the previous frame (no
    /// wait for the twin at present; one frame of lag inside the band).
    #[serde(default)]
    band_lag: u32,
    /// Live: split lab view (second GPU's pixels tinted, readout top right).
    #[serde(default)]
    show: bool,
    /// Live: the band seeks the highest frame rate (split lab balancer).
    #[serde(default)]
    auto_seek: bool,
    /// Live: alternate-frame rendering (split lab).
    #[serde(default)]
    afr: bool,
    /// Live: AFR presents the second GPU's frames one frame later, so both
    /// GPUs work at once (split lab).
    #[serde(default)]
    afr_defer: bool,
    /// Live (experimental): twin pool resets as worker jobs.
    #[serde(default)]
    pool_jobs: bool,
    /// Live: recording workers for async replay (1-3, default 3).
    #[serde(default)]
    replay_workers: Option<u32>,
    /// Live: per-command CPU timers (cmd_ms, drv_ms in split-stats).
    #[serde(default)]
    timers: bool,
    /// At launch: host-visible memory is one block of RAM both GPUs import
    /// (VK_EXT_external_memory_host): no write watching, no copies.
    #[serde(default)]
    shared_host: bool,
    /// Live: presents the twin may trail the game by (0 = wait for it to be
    /// idle at every present, the old behaviour). Default 2.
    #[serde(default)]
    twin_lag: Option<u32>,
}

pub fn shared_host() -> bool {
    settings().shared_host && twin_mode().is_some()
}

/// The game's device has VK_EXT_external_memory_host (added by us).
pub static GAME_HOST_IMPORT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn twin_gpu_av() -> bool {
    settings().gpu_av
}

pub fn twin_robust() -> bool {
    settings().twin_robust
}

pub fn quad_mode() -> bool {
    settings().quad_view && twin_mode().is_some()
}

pub fn quad_params() -> (f32, f32, f32) {
    let s = settings();
    (s.quad_zoom.unwrap_or(2.0), s.quad_x, s.quad_y)
}

/// Split settings, re-read from the settings file while the game runs (the
/// bench changes them without restarting the game).
#[derive(Clone, Copy, Default, Debug)]
pub struct Live {
    pub split: f32,
    pub marker: bool,
    pub clip_game: bool,
    pub clip_twin: bool,
    pub test: bool,
    pub auto: bool,
    pub min: f32,
    pub max: f32,
    pub top: bool,
    pub profile: bool,
    pub find_camera: bool,
    pub quad_on: bool,
    pub quad_only_w: u32,
    pub quad_max_pass: u32,
    pub log_passes: bool,
    pub sync: bool,
    pub lag: u32,
    pub async_replay: bool,
    pub timers: bool,
    pub replay_workers: u32,
    pub band_lag: u32,
    pub pool_jobs: bool,
    pub show: bool,
    pub seek: bool,
    pub afr: bool,
    pub afr_defer: bool,
}

fn settings_path() -> Option<PathBuf> {
    std::env::var_os("UNISON_SETTINGS").map(PathBuf::from).or_else(|| dll_dir().map(|d| d.join("unison-settings.json")))
}

fn live_from(s: &Settings) -> Live {
    let max = s.split_max.unwrap_or(0.6).clamp(0.01, 1.0);
    Live {
        split: s.split,
        marker: s.split_marker,
        clip_game: s.clip_game,
        clip_twin: s.clip_twin,
        test: s.split_test,
        auto: s.auto,
        min: s.split_min.unwrap_or(0.02).clamp(0.005, max),
        max,
        top: s.top,
        profile: s.profile,
        find_camera: s.find_camera,
        quad_on: s.quad_on,
        quad_only_w: s.quad_only_w,
        quad_max_pass: s.quad_max_pass,
        log_passes: s.log_passes,
        sync: s.sync,
        async_replay: s.async_replay,
        timers: s.timers,
        replay_workers: s.replay_workers.unwrap_or(3),
        band_lag: s.band_lag,
        pool_jobs: s.pool_jobs,
        show: s.show,
        seek: s.auto_seek,
        afr: s.afr,
        afr_defer: s.afr_defer,
        lag: if s.sync { 0 } else { s.twin_lag.unwrap_or(2) },
    }
}

/// Current split settings; the file is checked at most twice a second.
pub fn live() -> Live {
    struct L {
        v: Live,
        checked: Instant,
        mtime: Option<std::time::SystemTime>,
    }
    static S: OnceLock<Mutex<L>> = OnceLock::new();
    let m = S.get_or_init(|| Mutex::new(L { v: live_from(settings()), checked: Instant::now(), mtime: None }));
    let mut l = m.lock().unwrap();
    if l.checked.elapsed().as_millis() >= 500 {
        l.checked = Instant::now();
        if let Some(p) = settings_path() {
            let mt = std::fs::metadata(&p).and_then(|m| m.modified()).ok();
            if mt.is_some() && mt != l.mtime {
                l.mtime = mt;
                if let Some(s) = std::fs::read(&p).ok().and_then(|b| serde_json::from_slice::<Settings>(&b).ok()) {
                    let v = live_from(&s);
                    if format!("{:?}", v) != format!("{:?}", l.v) {
                        log_line(format!("Split settings now: {v:?}"));
                    }
                    l.v = v;
                }
            }
        }
    }
    l.v
}

pub fn split_test() -> bool {
    live().test
}

fn settings() -> &'static Settings {
    static S: OnceLock<Settings> = OnceLock::new();
    S.get_or_init(|| {
        settings_path().and_then(|p| std::fs::read(p).ok()).and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
    })
}

pub fn dll_dir() -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    extern "system" {
        fn GetModuleHandleExW(flags: u32, addr: *const c_void, out: *mut *mut c_void) -> i32;
        fn GetModuleFileNameW(m: *mut c_void, buf: *mut u16, n: u32) -> u32;
    }
    unsafe {
        let mut m = std::ptr::null_mut();
        // FROM_ADDRESS | UNCHANGED_REFCOUNT
        if GetModuleHandleExW(0x4 | 0x2, dll_dir as *const c_void, &mut m) == 0 {
            return None;
        }
        let mut buf = vec![0u16; 1024];
        let n = GetModuleFileNameW(m, buf.as_mut_ptr(), buf.len() as u32) as usize;
        PathBuf::from(std::ffi::OsString::from_wide(&buf[..n])).parent().map(|p| p.to_path_buf())
    }
}

/// Is Unison enabled for this process?
fn active() -> bool {
    static A: OnceLock<bool> = OnceLock::new();
    *A.get_or_init(|| {
        let list = &settings().enabled_games;
        if list.is_empty() {
            return true;
        }
        let exe = std::env::current_exe().ok().and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_lowercase())).unwrap_or_default();
        list.iter().any(|g| g.to_lowercase() == exe)
    })
}

pub fn twin_validate() -> bool {
    std::env::var("UNISON_TWIN_VALIDATE").map(|v| v == "1").unwrap_or(false) || settings().validate
}

fn twin_mode() -> Option<String> {
    if !active() {
        return None;
    }
    std::env::var("UNISON_TWIN").ok().or_else(|| settings().twin.clone()).filter(|v| v == "igpu" || v == "same")
}

/// Add a line to the live status log (used by the twin code).
pub fn log_line(line: String) {
    // Straight to the file first, without the global lock: a crash before
    // the next present would lose it, and the replay worker or a watchdog
    // must be able to log while another thread holds the lock.
    if let Some(p) = std::env::var_os("UNISON_LIVE").map(PathBuf::from).map(|p| p.with_file_name("layer.log")) {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
            let _ = writeln!(f, "{line}");
        }
    }
    // The Live page copy: skipped when the lock is busy (never wait here).
    if let Some(mut g) = global_try() {
        g.live.log(line);
    }
}

fn global_try() -> Option<MutexGuard<'static, Global>> {
    // Initialise through global() once, then only try.
    static READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !READY.load(std::sync::atomic::Ordering::Acquire) {
        drop(global());
        READY.store(true, std::sync::atomic::Ordering::Release);
    }
    GLOBAL_CELL.get()?.try_lock().ok()
}

static GLOBAL_CELL: OnceLock<Mutex<Global>> = OnceLock::new();

fn identity_override() -> Option<String> {
    std::env::var("UNISON_IDENTITY").ok().filter(|s| !s.is_empty())
}

fn device_name(p: &vk::PhysicalDeviceProperties) -> String {
    p.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default()
}

unsafe fn set_name(p: &mut vk::PhysicalDeviceProperties, name: &str) {
    let bytes = name.as_bytes();
    let n = bytes.len().min(p.device_name.len() - 1);
    for (i, b) in bytes[..n].iter().enumerate() {
        p.device_name[i] = *b as c_char;
    }
    p.device_name[n] = 0;
}

// ---- Instance ----------------------------------------------------------

#[no_mangle]
pub unsafe extern "system" fn vkNegotiateLoaderLayerInterfaceVersion(v: *mut NegotiateLayerInterface) -> vk::Result {
    let v = &mut *v;
    if v.version > 2 {
        v.version = 2;
    }
    v.gipa = Some(vkGetInstanceProcAddr);
    v.gdpa = Some(vkGetDeviceProcAddr);
    v.gpdpa = std::ptr::null();
    vk::Result::SUCCESS
}

unsafe extern "system" fn create_instance(
    info: *const vk::InstanceCreateInfo,
    alloc: *const vk::AllocationCallbacks,
    out: *mut vk::Instance,
) -> vk::Result {
    let mut p = (*info).p_next as *mut LayerInstanceCreateInfo;
    while !p.is_null() && !((*p).s_type == LOADER_INSTANCE_CREATE_INFO && (*p).function == LAYER_LINK_INFO) {
        p = (*p).p_next as *mut LayerInstanceCreateInfo;
    }
    if p.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let link = (*p).u[0] as *mut LayerInstanceLink;
    let gipa = (*link).next_gipa;
    (*p).u[0] = (*link).next as *mut c_void;
    let Some(next_create): Option<vk::PFN_vkCreateInstance> = load(gipa(vk::Instance::null(), c"vkCreateInstance".as_ptr())) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let r = next_create(info, alloc, out);
    if r != vk::Result::SUCCESS {
        return r;
    }
    let inst = *out;
    let get = |n: &CStr| gipa(inst, n.as_ptr());
    let data = Inst {
        handle: inst,
        gipa,
        enumerate: load(get(c"vkEnumeratePhysicalDevices")).unwrap(),
        enumerate_groups: load(get(c"vkEnumeratePhysicalDeviceGroups")),
        props: load(get(c"vkGetPhysicalDeviceProperties")).unwrap(),
        props2: load(get(c"vkGetPhysicalDeviceProperties2")).or_else(|| load(get(c"vkGetPhysicalDeviceProperties2KHR"))),
        mem_props: load(get(c"vkGetPhysicalDeviceMemoryProperties")),
        enum_dev_exts: load(get(c"vkEnumerateDeviceExtensionProperties")),
        features: load(get(c"vkGetPhysicalDeviceFeatures")),
        features2: load(get(c"vkGetPhysicalDeviceFeatures2")).or_else(|| load(get(c"vkGetPhysicalDeviceFeatures2KHR"))),
        format_props: load(get(c"vkGetPhysicalDeviceFormatProperties")),
        format_props2: load(get(c"vkGetPhysicalDeviceFormatProperties2")).or_else(|| load(get(c"vkGetPhysicalDeviceFormatProperties2KHR"))),
        image_format_props: load(get(c"vkGetPhysicalDeviceImageFormatProperties")),
        image_format_props2: load(get(c"vkGetPhysicalDeviceImageFormatProperties2")).or_else(|| load(get(c"vkGetPhysicalDeviceImageFormatProperties2KHR"))),
        destroy: load(get(c"vkDestroyInstance")).unwrap(),
        shown: None,
    };
    global().instances.insert(key(inst), data);
    r
}

unsafe extern "system" fn destroy_instance(inst: vk::Instance, alloc: *const vk::AllocationCallbacks) {
    let removed = global().instances.remove(&key(inst));
    if let Some(i) = removed {
        (i.destroy)(inst, alloc);
    }
}

/// Pick the GPU to show: UNISON_SHOW_GPU (name substring), else the first
/// discrete GPU, else the first one.
unsafe fn choose_shown(i: &Inst, all: &[vk::PhysicalDevice]) -> Option<vk::PhysicalDevice> {
    let want = std::env::var("UNISON_SHOW_GPU").ok().map(|s| s.to_lowercase());
    let props = |pd: vk::PhysicalDevice| {
        let mut p = vk::PhysicalDeviceProperties::default();
        (i.props)(pd, &mut p);
        p
    };
    if let Some(w) = want {
        if let Some(&pd) = all.iter().find(|&&pd| device_name(&props(pd)).to_lowercase().contains(&w)) {
            return Some(pd);
        }
    }
    all.iter().copied().find(|&pd| props(pd).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).or(all.first().copied())
}

unsafe extern "system" fn enumerate_physical_devices(inst: vk::Instance, count: *mut u32, out: *mut vk::PhysicalDevice) -> vk::Result {
    let mut g = global();
    let Some(i) = g.instances.get(&key(inst)) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let mut n = 0u32;
    let r = (i.enumerate)(inst, &mut n, std::ptr::null_mut());
    if r != vk::Result::SUCCESS {
        return r;
    }
    let mut all = vec![vk::PhysicalDevice::null(); n as usize];
    let r = (i.enumerate)(inst, &mut n, all.as_mut_ptr());
    if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
        return r;
    }
    all.truncate(n as usize);
    let shown = choose_shown(i, &all);
    let props_fn = i.props;
    if let Some(s) = shown {
        let mut hidden = Vec::new();
        for &pd in &all {
            if pd != s {
                let mut p = vk::PhysicalDeviceProperties::default();
                props_fn(pd, &mut p);
                hidden.push(device_name(&p));
            }
        }
        let mut p = vk::PhysicalDeviceProperties::default();
        props_fn(s, &mut p);
        let real = device_name(&p);
        let ident = identity_override().unwrap_or_else(|| real.clone());
        if let Some(i) = g.instances.get_mut(&key(inst)) {
            i.shown = Some(s);
        }
        if g.live.gpu.is_empty() {
            g.live.gpu = real.clone();
            g.live.identity = ident.clone();
            g.live.hidden = hidden.clone();
            let st = g.live.step_mut("One-GPU view");
            st.state = StepState::Done;
            st.progress = 1.0;
            st.detail = if hidden.is_empty() {
                format!("The game sees one GPU, \"{ident}\". No other GPU was found.")
            } else {
                format!("The game sees one GPU, \"{ident}\" (renders on {real}). Hidden from the game, kept for Unison: {}", hidden.join(", "))
            };
            g.live.log(format!("Showing 1 of {} GPUs to the game", all.len()));
            g.write_live(true);
        }
    }
    let list: Vec<vk::PhysicalDevice> = shown.into_iter().collect();
    if out.is_null() {
        *count = list.len() as u32;
        return vk::Result::SUCCESS;
    }
    let k = (*count as usize).min(list.len());
    std::ptr::copy_nonoverlapping(list.as_ptr(), out, k);
    *count = k as u32;
    if k < list.len() {
        vk::Result::INCOMPLETE
    } else {
        vk::Result::SUCCESS
    }
}

unsafe extern "system" fn enumerate_physical_device_groups(
    inst: vk::Instance,
    count: *mut u32,
    out: *mut vk::PhysicalDeviceGroupProperties,
) -> vk::Result {
    // Make sure the shown GPU is chosen, then report one group with it.
    let mut n = 0u32;
    enumerate_physical_devices(inst, &mut n, std::ptr::null_mut());
    let shown = global().instances.get(&key(inst)).and_then(|i| i.shown);
    let Some(s) = shown else {
        *count = 0;
        return vk::Result::SUCCESS;
    };
    if out.is_null() {
        *count = 1;
        return vk::Result::SUCCESS;
    }
    if *count == 0 {
        return vk::Result::INCOMPLETE;
    }
    let o = &mut *out;
    o.physical_device_count = 1;
    o.physical_devices[0] = s;
    o.subset_allocation = vk::FALSE;
    *count = 1;
    vk::Result::SUCCESS
}

unsafe extern "system" fn get_physical_device_properties(pd: vk::PhysicalDevice, p: *mut vk::PhysicalDeviceProperties) {
    let f = global().instances.get(&key(pd)).map(|i| i.props);
    if let Some(f) = f {
        f(pd, p);
        if let Some(name) = identity_override() {
            set_name(&mut *p, &name);
        }
    }
}

unsafe extern "system" fn get_physical_device_properties2(pd: vk::PhysicalDevice, p: *mut vk::PhysicalDeviceProperties2) {
    let f = global().instances.get(&key(pd)).and_then(|i| i.props2);
    if let Some(f) = f {
        f(pd, p);
        if let Some(name) = identity_override() {
            set_name(&mut (*p).properties, &name);
        }
    }
}

/// The second GPU, when twin mode is on.
unsafe fn twin_probe(pd: vk::PhysicalDevice) -> Option<&'static twin::Probe> {
    let which = twin_mode()?;
    let f = global().instances.get(&key(pd)).map(|i| i.props)?;
    let mut p = vk::PhysicalDeviceProperties::default();
    f(pd, &mut p);
    twin::probe(&device_name(&p), &which)
}

unsafe extern "system" fn get_features(pd: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceFeatures) {
    let f = global().instances.get(&key(pd)).and_then(|i| i.features);
    if let Some(f) = f {
        f(pd, out);
        if let Some(p) = twin_probe(pd) {
            twin::and_features(p, out);
        }
    }
}

unsafe extern "system" fn get_features2(pd: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceFeatures2) {
    let f = global().instances.get(&key(pd)).and_then(|i| i.features2);
    if let Some(f) = f {
        f(pd, out);
        if let Some(p) = twin_probe(pd) {
            twin::and_features2(p, out);
        }
    }
}

unsafe extern "system" fn get_format_props(pd: vk::PhysicalDevice, fmt: vk::Format, out: *mut vk::FormatProperties) {
    let f = global().instances.get(&key(pd)).and_then(|i| i.format_props);
    if let Some(f) = f {
        f(pd, fmt, out);
        if let Some(p) = twin_probe(pd) {
            twin::and_format(p, fmt, out);
        }
    }
}

unsafe extern "system" fn get_format_props2(pd: vk::PhysicalDevice, fmt: vk::Format, out: *mut vk::FormatProperties2) {
    let f = global().instances.get(&key(pd)).and_then(|i| i.format_props2);
    if let Some(f) = f {
        f(pd, fmt, out);
        if let Some(p) = twin_probe(pd) {
            twin::and_format2(p, fmt, out);
        }
    }
}

unsafe extern "system" fn get_image_format_props(
    pd: vk::PhysicalDevice,
    format: vk::Format,
    ty: vk::ImageType,
    tiling: vk::ImageTiling,
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
    out: *mut vk::ImageFormatProperties,
) -> vk::Result {
    let f = global().instances.get(&key(pd)).and_then(|i| i.image_format_props);
    let Some(f) = f else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    let r = f(pd, format, ty, tiling, usage, flags, out);
    if r == vk::Result::SUCCESS {
        if let Some(p) = twin_probe(pd) {
            let info = vk::PhysicalDeviceImageFormatInfo2::default().format(format).ty(ty).tiling(tiling).usage(usage).flags(flags);
            return twin::image_format_ok(p, &info);
        }
    }
    r
}

unsafe extern "system" fn get_image_format_props2(
    pd: vk::PhysicalDevice,
    info: *const vk::PhysicalDeviceImageFormatInfo2,
    out: *mut vk::ImageFormatProperties2,
) -> vk::Result {
    let f = global().instances.get(&key(pd)).and_then(|i| i.image_format_props2);
    let Some(f) = f else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    let r = f(pd, info, out);
    if r == vk::Result::SUCCESS {
        if let Some(p) = twin_probe(pd) {
            return twin::image_format_ok(p, &*info);
        }
    }
    r
}

/// In twin mode, extensions whose data cannot be mirrored to another GPU are
/// hidden, so the game (or DXVK / VKD3D-Proton) uses mirrorable paths.
const HIDDEN_IN_TWIN_MODE: &[&[u8]] = &[b"VK_EXT_descriptor_buffer", b"VK_EXT_descriptor_heap", b"VK_NV_device_generated_commands", b"VK_EXT_device_generated_commands"];

unsafe extern "system" fn enumerate_device_extension_properties(
    pd: vk::PhysicalDevice,
    layer: *const c_char,
    count: *mut u32,
    out: *mut vk::ExtensionProperties,
) -> vk::Result {
    let f = global().instances.get(&key(pd)).and_then(|i| i.enum_dev_exts);
    let Some(f) = f else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    if twin_mode().is_none() || !layer.is_null() {
        return f(pd, layer, count, out);
    }
    let mut n = 0u32;
    let r = f(pd, layer, &mut n, std::ptr::null_mut());
    if r != vk::Result::SUCCESS {
        return r;
    }
    let mut all = vec![vk::ExtensionProperties::default(); n as usize];
    f(pd, layer, &mut n, all.as_mut_ptr());
    all.truncate(n as usize);
    all.retain(|e| !HIDDEN_IN_TWIN_MODE.iter().any(|h| e.extension_name_as_c_str().map(|c| c.to_bytes() == *h).unwrap_or(false)));
    // Quad view swaps whole pipelines on the twin: pipeline libraries off.
    if quad_mode() && !settings().quad_keep_gpl {
        all.retain(|e| e.extension_name_as_c_str().map(|c| c.to_bytes() != b"VK_EXT_graphics_pipeline_library").unwrap_or(true));
    }
    // Only what the second GPU has too.
    if let Some(p) = twin_probe(pd) {
        all.retain(|e| e.extension_name_as_c_str().map(|c| p.exts.iter().any(|x| x.as_bytes() == c.to_bytes())).unwrap_or(false));
    }
    if out.is_null() {
        *count = all.len() as u32;
        return vk::Result::SUCCESS;
    }
    let k = (*count as usize).min(all.len());
    std::ptr::copy_nonoverlapping(all.as_ptr(), out, k);
    *count = k as u32;
    if k < all.len() {
        vk::Result::INCOMPLETE
    } else {
        vk::Result::SUCCESS
    }
}

// ---- Device ------------------------------------------------------------

/// Turn on host query reset (core in Vulkan 1.2) so the layer can reset
/// its timestamp queries from the CPU.
unsafe fn enable_host_query_reset(info: &vk::DeviceCreateInfo, extra: &mut vk::PhysicalDeviceHostQueryResetFeatures) -> vk::DeviceCreateInfo<'static> {
    let mut p = info.p_next as *mut vk::BaseOutStructure;
    while !p.is_null() {
        match (*p).s_type {
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => {
                (*(p as *mut vk::PhysicalDeviceVulkan12Features)).host_query_reset = vk::TRUE;
                return std::mem::transmute::<vk::DeviceCreateInfo, vk::DeviceCreateInfo<'static>>(*info);
            }
            vk::StructureType::PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES => {
                (*(p as *mut vk::PhysicalDeviceHostQueryResetFeatures)).host_query_reset = vk::TRUE;
                return std::mem::transmute::<vk::DeviceCreateInfo, vk::DeviceCreateInfo<'static>>(*info);
            }
            _ => p = (*p).p_next,
        }
    }
    extra.host_query_reset = vk::TRUE;
    extra.p_next = info.p_next as *mut c_void;
    let mut copy: vk::DeviceCreateInfo<'static> = std::mem::transmute(*info);
    copy.p_next = extra as *mut _ as *const c_void;
    copy
}

unsafe extern "system" fn create_device(
    pd: vk::PhysicalDevice,
    info: *const vk::DeviceCreateInfo,
    alloc: *const vk::AllocationCallbacks,
    out: *mut vk::Device,
) -> vk::Result {
    let mut p = (*info).p_next as *mut LayerDeviceCreateInfo;
    while !p.is_null() && !((*p).s_type == LOADER_DEVICE_CREATE_INFO && (*p).function == LAYER_LINK_INFO) {
        p = (*p).p_next as *mut LayerDeviceCreateInfo;
    }
    if p.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let link = (*p).u as *mut LayerDeviceLink;
    let gipa = (*link).next_gipa;
    let gdpa = (*link).next_gdpa;
    (*p).u = (*link).next as *mut c_void;
    let (inst_handle, props_fn) = {
        let g = global();
        match g.instances.get(&key(pd)) {
            Some(i) => (i.handle, i.props),
            None => return vk::Result::ERROR_INITIALIZATION_FAILED,
        }
    };
    let Some(next_create): Option<vk::PFN_vkCreateDevice> = load(gipa(inst_handle, c"vkCreateDevice".as_ptr())) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let mut extra = vk::PhysicalDeviceHostQueryResetFeatures::default();
    let mut patched = enable_host_query_reset(&*info, &mut extra);
    // Shared host memory: the game's device imports host allocations too.
    let mut game_exts: Vec<*const c_char> = (0..patched.enabled_extension_count as usize).map(|i| *patched.pp_enabled_extension_names.add(i)).collect();
    if shared_host() {
        let have = game_exts.iter().any(|&e| CStr::from_ptr(e).to_bytes() == b"VK_EXT_external_memory_host");
        let enum_ext: Option<vk::PFN_vkEnumerateDeviceExtensionProperties> = load(gipa(inst_handle, c"vkEnumerateDeviceExtensionProperties".as_ptr()));
        let supported = enum_ext.is_some_and(|f| {
            let mut n = 0u32;
            f(pd, std::ptr::null(), &mut n, std::ptr::null_mut());
            let mut v = vec![vk::ExtensionProperties::default(); n as usize];
            f(pd, std::ptr::null(), &mut n, v.as_mut_ptr());
            v.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|c| c.to_bytes() == b"VK_EXT_external_memory_host"))
        });
        if supported {
            if !have {
                game_exts.push(c"VK_EXT_external_memory_host".as_ptr());
            }
            patched.enabled_extension_count = game_exts.len() as u32;
            patched.pp_enabled_extension_names = game_exts.as_ptr();
            GAME_HOST_IMPORT.store(true, std::sync::atomic::Ordering::Relaxed);
        } else {
            log_line("Shared host memory: the game GPU lacks VK_EXT_external_memory_host".into());
        }
    }
    let r = next_create(pd, &patched, alloc, out);
    if r != vk::Result::SUCCESS {
        return r;
    }
    let dev = *out;
    let get = |n: &CStr| gdpa(dev, n.as_ptr());
    let fns = DevFns {
        destroy: load(get(c"vkDestroyDevice")).unwrap(),
        queue_submit: load(get(c"vkQueueSubmit")).unwrap(),
        queue_submit2: load(get(c"vkQueueSubmit2")).or_else(|| load(get(c"vkQueueSubmit2KHR"))),
        queue_present: load(get(c"vkQueuePresentKHR")),
        create_image: load(get(c"vkCreateImage")).unwrap(),
        create_image_view: load(get(c"vkCreateImageView")).unwrap(),
        create_framebuffer: load(get(c"vkCreateFramebuffer")).unwrap(),
        create_render_pass: load(get(c"vkCreateRenderPass")).unwrap(),
        create_render_pass2: load(get(c"vkCreateRenderPass2")).or_else(|| load(get(c"vkCreateRenderPass2KHR"))),
        begin_cb: load(get(c"vkBeginCommandBuffer")).unwrap(),
        begin_rp: load(get(c"vkCmdBeginRenderPass")).unwrap(),
        begin_rp2: load(get(c"vkCmdBeginRenderPass2")).or_else(|| load(get(c"vkCmdBeginRenderPass2KHR"))),
        end_rp: load(get(c"vkCmdEndRenderPass")).unwrap(),
        end_rp2: load(get(c"vkCmdEndRenderPass2")).or_else(|| load(get(c"vkCmdEndRenderPass2KHR"))),
        begin_rendering: load(get(c"vkCmdBeginRendering")).or_else(|| load(get(c"vkCmdBeginRenderingKHR"))),
        end_rendering: load(get(c"vkCmdEndRendering")).or_else(|| load(get(c"vkCmdEndRenderingKHR"))),
        dispatch: load(get(c"vkCmdDispatch")).unwrap(),
        write_ts: load(get(c"vkCmdWriteTimestamp")).unwrap(),
        create_qp: load(get(c"vkCreateQueryPool")).unwrap(),
        get_qp_results: load(get(c"vkGetQueryPoolResults")).unwrap(),
        reset_qp: load(get(c"vkResetQueryPool")).or_else(|| load(get(c"vkResetQueryPoolEXT"))),
        create_swapchain: load(get(c"vkCreateSwapchainKHR")),
        get_swapchain_images: load(get(c"vkGetSwapchainImagesKHR")),
        create_shader_module: load(get(c"vkCreateShaderModule")).unwrap(),
        create_compute_pipelines: load(get(c"vkCreateComputePipelines")).unwrap(),
        create_rt_pipelines: load(get(c"vkCreateRayTracingPipelinesKHR")),
        update_descriptor_sets: load(get(c"vkUpdateDescriptorSets")).unwrap(),
        bind_pipeline: load(get(c"vkCmdBindPipeline")).unwrap(),
        bind_descriptor_sets: load(get(c"vkCmdBindDescriptorSets")).unwrap(),
        dispatch_indirect: load(get(c"vkCmdDispatchIndirect")).unwrap(),
        trace_rays: load(get(c"vkCmdTraceRaysKHR")),
        wait_fences: load(get(c"vkWaitForFences")).unwrap(),
        acquire: load(get(c"vkAcquireNextImageKHR")),
        queue_wait_idle: load(get(c"vkQueueWaitIdle")).unwrap(),
        device_wait_idle: load(get(c"vkDeviceWaitIdle")).unwrap(),
        wait_semaphores: load(get(c"vkWaitSemaphores")).or_else(|| load(get(c"vkWaitSemaphoresKHR"))),
    };
    let mut props = vk::PhysicalDeviceProperties::default();
    props_fn(pd, &mut props);
    let pool = {
        let qi = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(QUERIES_PER_SLOT * SLOTS as u32);
        let mut qp = vk::QueryPool::null();
        if (fns.create_qp)(dev, &qi, std::ptr::null(), &mut qp) == vk::Result::SUCCESS {
            if let Some(reset) = fns.reset_qp {
                reset(dev, qp, 0, QUERIES_PER_SLOT * SLOTS as u32);
            }
            Some(qp)
        } else {
            None
        }
    };
    // Every device gets a context (the next layer's functions); with
    // UNISON_TWIN set, also a twin on the second GPU.
    let a_fns = gen::fns::DeviceFns::load(gdpa, dev);
    let twin = match twin_mode() {
        Some(which) => {
            let mut mp = vk::PhysicalDeviceMemoryProperties::default();
            let f = global().instances.get(&key(pd)).and_then(|i| i.mem_props);
            if let Some(f) = f {
                f(pd, &mut mp);
            }
            match twin::create(&*info, &device_name(&props), mp, &which) {
                Ok(t) => Some(t),
                Err(e) => {
                    global().live.log(format!("No twin: {e}"));
                    None
                }
            }
        }
        None => None,
    };
    let has_twin = twin.is_some();
    twin::register(key(dev), twin::DeviceCtx { a: a_fns, twin });
    let mut g = global();
    if has_twin {
        let st = g.live.step_mut("Twin GPU");
        st.state = StepState::Running;
        st.progress = -1.0;
        st.detail = "Twin device created; mirroring every call".into();
    }
    g.devices.insert(
        key(dev),
        Dev {
            handle: dev,
            gdpa,
            fns,
            ts_period_ns: props.limits.timestamp_period,
            gpu_name: device_name(&props),
            pool,
            images: HashMap::new(),
            views: HashMap::new(),
            fbs: HashMap::new(),
            rps: HashMap::new(),
            cb_events: HashMap::new(),
            swap_extent: (0, 0),
            modules: HashMap::new(),
            pipelines: HashMap::new(),
            set_images: HashMap::new(),
            bound: HashMap::new(),
            slot: 0,
            next_query: 0,
            instrument: false,
            pending: Default::default(),
            current: Vec::new(),
            done_frames: Vec::new(),
        },
    );
    g.live.log(format!("Device created on {}", device_name(&props)));
    r
}

unsafe extern "system" fn destroy_device(dev: vk::Device, alloc: *const vk::AllocationCallbacks) {
    let removed = global().devices.remove(&key(dev));
    if let Some(d) = removed {
        (d.fns.destroy)(dev, alloc);
    }
}

macro_rules! dev_fns {
    ($h:expr) => {{
        match global().devices.get(&key($h)) {
            Some(d) => d.fns,
            None => panic!("unknown device"),
        }
    }};
}

unsafe extern "system" fn create_image(dev: vk::Device, info: *const vk::ImageCreateInfo, a: *const vk::AllocationCallbacks, out: *mut vk::Image) -> vk::Result {
    let f = dev_fns!(dev);
    let r = match tw::<vk::PFN_vkCreateImage, _>(dev, b"vkCreateImage") { Some(h) => h(dev, info, a, out), None => (f.create_image)(dev, info, a, out) };
    if r == vk::Result::SUCCESS {
        let i = &*info;
        twin::note_image(*out, i.format);
        let mut g = global();
        if let Some(d) = g.devices.get_mut(&key(dev)) {
            d.images.insert(
                (*out).as_raw(),
                ImageInfo { format: i.format, width: i.extent.width, height: i.extent.height, layers: i.array_layers, mips: i.mip_levels, presented: false },
            );
        }
    }
    r
}

unsafe extern "system" fn create_image_view(dev: vk::Device, info: *const vk::ImageViewCreateInfo, a: *const vk::AllocationCallbacks, out: *mut vk::ImageView) -> vk::Result {
    let f = dev_fns!(dev);
    let r = match tw::<vk::PFN_vkCreateImageView, _>(dev, b"vkCreateImageView") { Some(h) => h(dev, info, a, out), None => (f.create_image_view)(dev, info, a, out) };
    if r == vk::Result::SUCCESS {
        if let Some(d) = global().devices.get_mut(&key(dev)) {
            d.views.insert((*out).as_raw(), (*info).image.as_raw());
        }
    }
    r
}

unsafe extern "system" fn create_framebuffer(dev: vk::Device, info: *const vk::FramebufferCreateInfo, a: *const vk::AllocationCallbacks, out: *mut vk::Framebuffer) -> vk::Result {
    let f = dev_fns!(dev);
    let r = match tw::<vk::PFN_vkCreateFramebuffer, _>(dev, b"vkCreateFramebuffer") { Some(h) => h(dev, info, a, out), None => (f.create_framebuffer)(dev, info, a, out) };
    if r == vk::Result::SUCCESS {
        let i = &*info;
        split::note_framebuffer((*out).as_raw(), i.width, i.height);
        let views: Vec<u64> = if i.attachment_count > 0 && !i.p_attachments.is_null() {
            std::slice::from_raw_parts(i.p_attachments, i.attachment_count as usize).iter().map(|v| v.as_raw()).collect()
        } else {
            Vec::new()
        };
        if let Some(d) = global().devices.get_mut(&key(dev)) {
            d.fbs.insert((*out).as_raw(), views);
        }
    }
    r
}

unsafe extern "system" fn create_render_pass(dev: vk::Device, info: *const vk::RenderPassCreateInfo, a: *const vk::AllocationCallbacks, out: *mut vk::RenderPass) -> vk::Result {
    let f = dev_fns!(dev);
    let r = match tw::<vk::PFN_vkCreateRenderPass, _>(dev, b"vkCreateRenderPass") { Some(h) => h(dev, info, a, out), None => (f.create_render_pass)(dev, info, a, out) };
    if r == vk::Result::SUCCESS {
        let i = &*info;
        let loads: Vec<bool> = if i.attachment_count > 0 {
            std::slice::from_raw_parts(i.p_attachments, i.attachment_count as usize)
                .iter()
                .map(|a| a.load_op == vk::AttachmentLoadOp::LOAD || a.stencil_load_op == vk::AttachmentLoadOp::LOAD)
                .collect()
        } else {
            Vec::new()
        };
        if let Some(d) = global().devices.get_mut(&key(dev)) {
            d.rps.insert((*out).as_raw(), loads);
        }
    }
    r
}

unsafe extern "system" fn create_render_pass2(dev: vk::Device, info: *const vk::RenderPassCreateInfo2, a: *const vk::AllocationCallbacks, out: *mut vk::RenderPass) -> vk::Result {
    let f = dev_fns!(dev);
    let Some(next) = f.create_render_pass2 else { return vk::Result::ERROR_EXTENSION_NOT_PRESENT };
    let r = match tw::<vk::PFN_vkCreateRenderPass2, _>(dev, b"vkCreateRenderPass2") { Some(h) => h(dev, info, a, out), None => next(dev, info, a, out) };
    if r == vk::Result::SUCCESS {
        let i = &*info;
        let loads: Vec<bool> = if i.attachment_count > 0 {
            std::slice::from_raw_parts(i.p_attachments, i.attachment_count as usize)
                .iter()
                .map(|a| a.load_op == vk::AttachmentLoadOp::LOAD || a.stencil_load_op == vk::AttachmentLoadOp::LOAD)
                .collect()
        } else {
            Vec::new()
        };
        if let Some(d) = global().devices.get_mut(&key(dev)) {
            d.rps.insert((*out).as_raw(), loads);
        }
    }
    r
}

unsafe extern "system" fn create_swapchain(dev: vk::Device, info: *const vk::SwapchainCreateInfoKHR, a: *const vk::AllocationCallbacks, out: *mut vk::SwapchainKHR) -> vk::Result {
    let f = dev_fns!(dev);
    let Some(next) = f.create_swapchain else { return vk::Result::ERROR_EXTENSION_NOT_PRESENT };
    let r = next(dev, info, a, out);
    if r == vk::Result::SUCCESS {
        let mut g = global();
        if let Some(d) = g.devices.get_mut(&key(dev)) {
            d.swap_extent = ((*info).image_extent.width, (*info).image_extent.height);
        }
        if let Some(t) = twin::lookup_ctx(key(dev)).and_then(|c| c.twin.as_ref()) {
            twin::note_swapchain(t, (*info).image_format, (*info).image_extent, (*info).image_usage);
        }
        g.live.log(format!("Swapchain {}x{}", (*info).image_extent.width, (*info).image_extent.height));
    }
    r
}

unsafe extern "system" fn get_swapchain_images(dev: vk::Device, sc: vk::SwapchainKHR, count: *mut u32, out: *mut vk::Image) -> vk::Result {
    let f = dev_fns!(dev);
    let Some(next) = f.get_swapchain_images else { return vk::Result::ERROR_EXTENSION_NOT_PRESENT };
    let r = next(dev, sc, count, out);
    if (r == vk::Result::SUCCESS || r == vk::Result::INCOMPLETE) && !out.is_null() {
        if let Some(t) = twin::lookup_ctx(key(dev)).and_then(|c| c.twin.as_ref()) {
            twin::swapchain_images(t, std::slice::from_raw_parts(out, *count as usize));
            let (fmt, ext, _) = *twin::state(t).swap_format.lock().unwrap();
            split::note_swapchain_images(t, dev, sc, std::slice::from_raw_parts(out, *count as usize), fmt, ext);
        }
        let mut g = global();
        if let Some(d) = g.devices.get_mut(&key(dev)) {
            let (w, h) = d.swap_extent;
            for img in std::slice::from_raw_parts(out, *count as usize) {
                d.images.insert(img.as_raw(), ImageInfo { format: vk::Format::B8G8R8A8_UNORM, width: w, height: h, layers: 1, mips: 1, presented: true });
            }
        }
    }
    r
}

// ---- Command recording -------------------------------------------------

unsafe extern "system" fn begin_command_buffer(cb: vk::CommandBuffer, info: *const vk::CommandBufferBeginInfo) -> vk::Result {
    let f = dev_fns!(cb);
    let r = match tw::<vk::PFN_vkBeginCommandBuffer, _>(cb, b"vkBeginCommandBuffer") { Some(h) => h(cb, info), None => (f.begin_cb)(cb, info) };
    if let Some(d) = global().devices.get_mut(&key(cb)) {
        d.cb_events.insert(cb.as_raw(), Vec::new());
    }
    r
}

/// Allocate a timestamp query in the current slot (None when not capturing).
fn alloc_query(d: &mut Dev) -> Option<(usize, u32)> {
    if !d.instrument || d.pool.is_none() || d.next_query >= QUERIES_PER_SLOT {
        return None;
    }
    let q = d.slot as u32 * QUERIES_PER_SLOT + d.next_query;
    d.next_query += 1;
    Some((d.slot, q))
}

unsafe fn pass_attachments(d: &Dev, rp: vk::RenderPass, fb: vk::Framebuffer) -> (u32, u32, Vec<(u64, bool)>) {
    let loads = d.rps.get(&rp.as_raw()).cloned().unwrap_or_default();
    let views = d.fbs.get(&fb.as_raw()).cloned().unwrap_or_default();
    let mut atts = Vec::new();
    let (mut w, mut h) = (0, 0);
    for (i, v) in views.iter().enumerate() {
        if let Some(&img) = d.views.get(v) {
            if let Some(ii) = d.images.get(&img) {
                w = w.max(ii.width);
                h = h.max(ii.height);
            }
            atts.push((img, loads.get(i).copied().unwrap_or(true)));
        }
    }
    (w, h, atts)
}

unsafe fn begin_pass_event(cb: vk::CommandBuffer, kind_of: impl FnOnce(&Dev) -> EventKind) {
    let (f, pool, slot_q, kind) = {
        let mut g = global();
        let Some(d) = g.devices.get_mut(&key(cb)) else { return };
        let Some(sq) = alloc_query(d) else { return };
        let kind = kind_of(d);
        (d.fns, d.pool.unwrap(), sq, kind)
    };
    (f.write_ts)(cb, vk::PipelineStageFlags::TOP_OF_PIPE, pool, slot_q.1);
    if let Some(d) = global().devices.get_mut(&key(cb)) {
        d.cb_events.entry(cb.as_raw()).or_default().push(Event { kind, slot: slot_q.0, q0: slot_q.1, q1: None });
    }
}

unsafe fn end_pass_event(cb: vk::CommandBuffer) {
    let (f, pool, q) = {
        let mut g = global();
        let Some(d) = g.devices.get_mut(&key(cb)) else { return };
        let open = d.cb_events.get(&cb.as_raw()).and_then(|v| v.last()).map(|e| e.q1.is_none()).unwrap_or(false);
        if !open {
            return;
        }
        let Some(sq) = alloc_query(d) else { return };
        (d.fns, d.pool.unwrap(), sq.1)
    };
    (f.write_ts)(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, q);
    if let Some(d) = global().devices.get_mut(&key(cb)) {
        if let Some(e) = d.cb_events.get_mut(&cb.as_raw()).and_then(|v| v.last_mut()) {
            e.q1 = Some(q);
        }
    }
}

unsafe extern "system" fn cmd_begin_render_pass(cb: vk::CommandBuffer, info: *const vk::RenderPassBeginInfo, contents: vk::SubpassContents) {
    GAME_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let f = dev_fns!(cb);
    let (rp, fb) = ((*info).render_pass, (*info).framebuffer);
    begin_pass_event(cb, |d| {
        let (width, height, attachments) = pass_attachments(d, rp, fb);
        EventKind::Pass { width, height, attachments }
    });
    match tw::<vk::PFN_vkCmdBeginRenderPass, _>(cb, b"vkCmdBeginRenderPass") { Some(h) => h(cb, info, contents), None => (f.begin_rp)(cb, info, contents) };
}

unsafe extern "system" fn cmd_begin_render_pass2(cb: vk::CommandBuffer, info: *const vk::RenderPassBeginInfo, sub: *const vk::SubpassBeginInfo) {
    GAME_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let f = dev_fns!(cb);
    let (rp, fb) = ((*info).render_pass, (*info).framebuffer);
    begin_pass_event(cb, |d| {
        let (width, height, attachments) = pass_attachments(d, rp, fb);
        EventKind::Pass { width, height, attachments }
    });
    match tw::<vk::PFN_vkCmdBeginRenderPass2, _>(cb, b"vkCmdBeginRenderPass2") {
        Some(h) => h(cb, info, sub),
        None => {
            if let Some(next) = f.begin_rp2 {
                next(cb, info, sub);
            }
        }
    }
}

unsafe extern "system" fn cmd_end_render_pass(cb: vk::CommandBuffer) {
    let f = dev_fns!(cb);
    match tw::<vk::PFN_vkCmdEndRenderPass, _>(cb, b"vkCmdEndRenderPass") { Some(h) => h(cb), None => (f.end_rp)(cb) };
    end_pass_event(cb);
}

unsafe extern "system" fn cmd_end_render_pass2(cb: vk::CommandBuffer, info: *const vk::SubpassEndInfo) {
    let f = dev_fns!(cb);
    match tw::<vk::PFN_vkCmdEndRenderPass2, _>(cb, b"vkCmdEndRenderPass2") {
        Some(h) => h(cb, info),
        None => {
            if let Some(next) = f.end_rp2 {
                next(cb, info);
            }
        }
    }
    end_pass_event(cb);
}

unsafe extern "system" fn cmd_begin_rendering(cb: vk::CommandBuffer, info: *const vk::RenderingInfo) {
    GAME_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let f = dev_fns!(cb);
    let i = &*info;
    begin_pass_event(cb, |d| {
        let mut atts = Vec::new();
        let mut add = |a: &vk::RenderingAttachmentInfo| {
            if let Some(&img) = d.views.get(&a.image_view.as_raw()) {
                atts.push((img, a.load_op == vk::AttachmentLoadOp::LOAD));
            }
        };
        if i.color_attachment_count > 0 {
            for a in std::slice::from_raw_parts(i.p_color_attachments, i.color_attachment_count as usize) {
                add(a);
            }
        }
        if !i.p_depth_attachment.is_null() {
            add(&*i.p_depth_attachment);
        }
        EventKind::Pass { width: i.render_area.extent.width, height: i.render_area.extent.height, attachments: atts }
    });
    match tw::<vk::PFN_vkCmdBeginRendering, _>(cb, b"vkCmdBeginRendering") {
        Some(h) => h(cb, info),
        None => {
            if let Some(next) = f.begin_rendering {
                next(cb, info);
            }
        }
    }
}

unsafe extern "system" fn cmd_end_rendering(cb: vk::CommandBuffer) {
    let f = dev_fns!(cb);
    match tw::<vk::PFN_vkCmdEndRendering, _>(cb, b"vkCmdEndRendering") {
        Some(h) => h(cb),
        None => {
            if let Some(next) = f.end_rendering {
                next(cb);
            }
        }
    }
    end_pass_event(cb);
}

/// Images the bound pipeline really uses at `bind_point`, from its shaders'
/// reflection and the descriptor sets bound in this command buffer.
fn bound_accesses(d: &Dev, cb: vk::CommandBuffer, bind_point: vk::PipelineBindPoint) -> Vec<(u64, spirv::Use)> {
    let bp = bind_point.as_raw();
    let Some(b) = d.bound.get(&cb.as_raw()) else { return Vec::new() };
    let Some(refl) = b.pipeline.get(&bp).and_then(|p| d.pipelines.get(p)) else { return Vec::new() };
    let mut out: HashMap<u64, spirv::Use> = HashMap::new();
    for (&(set_idx, binding), u) in refl {
        let Some(set) = b.sets.get(&(bp, set_idx)) else { continue };
        if let Some(imgs) = d.set_images.get(set).and_then(|m| m.get(&binding)) {
            for &img in imgs {
                let e = out.entry(img).or_default();
                e.read |= u.read;
                e.write |= u.write;
            }
        }
    }
    out.into_iter().collect()
}

unsafe extern "system" fn cmd_dispatch(cb: vk::CommandBuffer, x: u32, y: u32, z: u32) {
    let f = dev_fns!(cb);
    begin_pass_event(cb, |d| EventKind::Dispatch { x, y, z, accesses: bound_accesses(d, cb, vk::PipelineBindPoint::COMPUTE) });
    match tw::<vk::PFN_vkCmdDispatch, _>(cb, b"vkCmdDispatch") { Some(h) => h(cb, x, y, z), None => (f.dispatch)(cb, x, y, z) };
    end_pass_event(cb);
}

unsafe extern "system" fn cmd_dispatch_indirect(cb: vk::CommandBuffer, buf: vk::Buffer, off: vk::DeviceSize) {
    let f = dev_fns!(cb);
    begin_pass_event(cb, |d| EventKind::Dispatch { x: 0, y: 0, z: 0, accesses: bound_accesses(d, cb, vk::PipelineBindPoint::COMPUTE) });
    match tw::<vk::PFN_vkCmdDispatchIndirect, _>(cb, b"vkCmdDispatchIndirect") { Some(h) => h(cb, buf, off), None => (f.dispatch_indirect)(cb, buf, off) };
    end_pass_event(cb);
}

unsafe extern "system" fn cmd_trace_rays(
    cb: vk::CommandBuffer,
    rg: *const vk::StridedDeviceAddressRegionKHR,
    miss: *const vk::StridedDeviceAddressRegionKHR,
    hit: *const vk::StridedDeviceAddressRegionKHR,
    call: *const vk::StridedDeviceAddressRegionKHR,
    w: u32,
    h: u32,
    depth: u32,
) {
    let f = dev_fns!(cb);
    begin_pass_event(cb, |d| EventKind::TraceRays { w, h, accesses: bound_accesses(d, cb, vk::PipelineBindPoint::RAY_TRACING_KHR) });
    match tw::<vk::PFN_vkCmdTraceRaysKHR, _>(cb, b"vkCmdTraceRaysKHR") {
        Some(hk) => hk(cb, rg, miss, hit, call, w, h, depth),
        None => {
            if let Some(next) = f.trace_rays {
                next(cb, rg, miss, hit, call, w, h, depth);
            }
        }
    }
    end_pass_event(cb);
}

unsafe extern "system" fn cmd_bind_pipeline(cb: vk::CommandBuffer, bp: vk::PipelineBindPoint, p: vk::Pipeline) {
    let f = dev_fns!(cb);
    match tw::<vk::PFN_vkCmdBindPipeline, _>(cb, b"vkCmdBindPipeline") { Some(h) => h(cb, bp, p), None => (f.bind_pipeline)(cb, bp, p) };
    if let Some(d) = global().devices.get_mut(&key(cb)) {
        d.bound.entry(cb.as_raw()).or_default().pipeline.insert(bp.as_raw(), p.as_raw());
    }
}

unsafe extern "system" fn cmd_bind_descriptor_sets(
    cb: vk::CommandBuffer,
    bp: vk::PipelineBindPoint,
    layout: vk::PipelineLayout,
    first: u32,
    count: u32,
    sets: *const vk::DescriptorSet,
    dyn_count: u32,
    dyn_offsets: *const u32,
) {
    let f = dev_fns!(cb);
    match tw::<vk::PFN_vkCmdBindDescriptorSets, _>(cb, b"vkCmdBindDescriptorSets") { Some(h) => h(cb, bp, layout, first, count, sets, dyn_count, dyn_offsets), None => (f.bind_descriptor_sets)(cb, bp, layout, first, count, sets, dyn_count, dyn_offsets) };
    if count > 0 {
        if let Some(d) = global().devices.get_mut(&key(cb)) {
            let b = d.bound.entry(cb.as_raw()).or_default();
            for (i, s) in std::slice::from_raw_parts(sets, count as usize).iter().enumerate() {
                b.sets.insert((bp.as_raw(), first + i as u32), s.as_raw());
            }
        }
    }
}

unsafe extern "system" fn create_shader_module(dev: vk::Device, info: *const vk::ShaderModuleCreateInfo, a: *const vk::AllocationCallbacks, out: *mut vk::ShaderModule) -> vk::Result {
    GAME_MODULES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let f = dev_fns!(dev);
    let r = match tw::<vk::PFN_vkCreateShaderModule, _>(dev, b"vkCreateShaderModule") { Some(h) => h(dev, info, a, out), None => (f.create_shader_module)(dev, info, a, out) };
    if r == vk::Result::SUCCESS {
        let i = &*info;
        let words = std::slice::from_raw_parts(i.p_code, i.code_size / 4);
        let refl = spirv::reflect(words);
        if let Some(d) = global().devices.get_mut(&key(dev)) {
            d.modules.insert((*out).as_raw(), refl);
        }
    }
    r
}

fn union_stages(d: &Dev, modules: impl Iterator<Item = u64>) -> spirv::Bindings {
    let mut out = spirv::Bindings::new();
    for m in modules {
        if let Some(b) = d.modules.get(&m) {
            for (k, u) in b {
                let e = out.entry(*k).or_default();
                e.read |= u.read;
                e.write |= u.write;
            }
        }
    }
    out
}

unsafe extern "system" fn create_compute_pipelines(
    dev: vk::Device,
    cache: vk::PipelineCache,
    n: u32,
    infos: *const vk::ComputePipelineCreateInfo,
    a: *const vk::AllocationCallbacks,
    out: *mut vk::Pipeline,
) -> vk::Result {
    let f = dev_fns!(dev);
    let r = match tw::<vk::PFN_vkCreateComputePipelines, _>(dev, b"vkCreateComputePipelines") { Some(h) => h(dev, cache, n, infos, a, out), None => (f.create_compute_pipelines)(dev, cache, n, infos, a, out) };
    if r == vk::Result::SUCCESS && n > 0 {
        let mut g = global();
        if let Some(d) = g.devices.get_mut(&key(dev)) {
            for (info, p) in std::slice::from_raw_parts(infos, n as usize).iter().zip(std::slice::from_raw_parts(out, n as usize)) {
                let refl = union_stages(d, std::iter::once(info.stage.module.as_raw()));
                d.pipelines.insert(p.as_raw(), refl);
            }
        }
    }
    r
}

unsafe extern "system" fn create_rt_pipelines(
    dev: vk::Device,
    op: vk::DeferredOperationKHR,
    cache: vk::PipelineCache,
    n: u32,
    infos: *const vk::RayTracingPipelineCreateInfoKHR,
    a: *const vk::AllocationCallbacks,
    out: *mut vk::Pipeline,
) -> vk::Result {
    let f = dev_fns!(dev);
    let Some(next) = f.create_rt_pipelines else { return vk::Result::ERROR_EXTENSION_NOT_PRESENT };
    let r = next(dev, op, cache, n, infos, a, out);
    if r == vk::Result::SUCCESS && n > 0 {
        let mut g = global();
        if let Some(d) = g.devices.get_mut(&key(dev)) {
            for (info, p) in std::slice::from_raw_parts(infos, n as usize).iter().zip(std::slice::from_raw_parts(out, n as usize)) {
                let stages: Vec<u64> = if info.stage_count > 0 {
                    std::slice::from_raw_parts(info.p_stages, info.stage_count as usize).iter().map(|s| s.module.as_raw()).collect()
                } else {
                    Vec::new()
                };
                let refl = union_stages(d, stages.into_iter());
                d.pipelines.insert(p.as_raw(), refl);
            }
        }
    }
    r
}

unsafe extern "system" fn update_descriptor_sets(
    dev: vk::Device,
    nw: u32,
    writes: *const vk::WriteDescriptorSet,
    nc: u32,
    copies: *const vk::CopyDescriptorSet,
) {
    let f = dev_fns!(dev);
    if nw > 0 {
        let mut g = global();
        if let Some(d) = g.devices.get_mut(&key(dev)) {
            for w in std::slice::from_raw_parts(writes, nw as usize) {
                let is_image = matches!(
                    w.descriptor_type,
                    vk::DescriptorType::STORAGE_IMAGE | vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::COMBINED_IMAGE_SAMPLER | vk::DescriptorType::INPUT_ATTACHMENT
                );
                if !is_image || w.p_image_info.is_null() || w.descriptor_count == 0 {
                    continue;
                }
                let imgs: Vec<u64> = std::slice::from_raw_parts(w.p_image_info, w.descriptor_count as usize)
                    .iter()
                    .filter_map(|ii| d.views.get(&ii.image_view.as_raw()).copied())
                    .collect();
                let entry = d.set_images.entry(w.dst_set.as_raw()).or_default().entry(w.dst_binding).or_default();
                if w.dst_array_element == 0 && w.descriptor_count > 0 {
                    entry.clear();
                }
                for img in imgs {
                    if !entry.contains(&img) {
                        entry.push(img);
                    }
                }
            }
        }
    }
    match tw::<vk::PFN_vkUpdateDescriptorSets, _>(dev, b"vkUpdateDescriptorSets") { Some(h) => h(dev, nw, writes, nc, copies), None => (f.update_descriptor_sets)(dev, nw, writes, nc, copies) };
}

// ---- Waiting on the GPU ------------------------------------------------

fn add_wait(t: Instant) {
    let dt = t.elapsed().as_secs_f64();
    let mut g = global();
    if g.present_thread == Some(std::thread::current().id()) {
        g.wait_s += dt;
    }
}

unsafe extern "system" fn wait_for_fences(dev: vk::Device, n: u32, f: *const vk::Fence, all: vk::Bool32, timeout: u64) -> vk::Result {
    let fns = dev_fns!(dev);
    let t = Instant::now();
    let r = match tw::<vk::PFN_vkWaitForFences, _>(dev, b"vkWaitForFences") { Some(h) => h(dev, n, f, all, timeout), None => (fns.wait_fences)(dev, n, f, all, timeout) };
    add_wait(t);
    r
}

unsafe extern "system" fn acquire_next_image(dev: vk::Device, sc: vk::SwapchainKHR, timeout: u64, sem: vk::Semaphore, fence: vk::Fence, idx: *mut u32) -> vk::Result {
    let fns = dev_fns!(dev);
    let t = Instant::now();
    let r = match fns.acquire {
        Some(next) => next(dev, sc, timeout, sem, fence, idx),
        None => vk::Result::ERROR_EXTENSION_NOT_PRESENT,
    };
    add_wait(t);
    r
}

unsafe extern "system" fn queue_wait_idle(q: vk::Queue) -> vk::Result {
    let fns = dev_fns!(q);
    let t = Instant::now();
    let r = match tw::<vk::PFN_vkQueueWaitIdle, _>(q, b"vkQueueWaitIdle") { Some(h) => h(q), None => (fns.queue_wait_idle)(q) };
    add_wait(t);
    r
}

unsafe extern "system" fn device_wait_idle(dev: vk::Device) -> vk::Result {
    let fns = dev_fns!(dev);
    let t = Instant::now();
    let r = match tw::<vk::PFN_vkDeviceWaitIdle, _>(dev, b"vkDeviceWaitIdle") { Some(h) => h(dev), None => (fns.device_wait_idle)(dev) };
    add_wait(t);
    r
}

unsafe extern "system" fn wait_semaphores(dev: vk::Device, info: *const vk::SemaphoreWaitInfo, timeout: u64) -> vk::Result {
    let fns = dev_fns!(dev);
    let t = Instant::now();
    let r = match tw::<vk::PFN_vkWaitSemaphores, _>(dev, b"vkWaitSemaphores") {
        Some(h) => h(dev, info, timeout),
        None => match fns.wait_semaphores {
            Some(next) => next(dev, info, timeout),
            None => vk::Result::ERROR_EXTENSION_NOT_PRESENT,
        },
    };
    add_wait(t);
    r
}

// ---- Submission and frames ---------------------------------------------

fn collect_submitted(d: &mut Dev, cbs: impl Iterator<Item = u64>) {
    if !d.instrument {
        return;
    }
    for cb in cbs {
        if let Some(ev) = d.cb_events.get(&cb) {
            d.current.extend(ev.iter().cloned());
        }
    }
}

unsafe extern "system" fn queue_submit(q: vk::Queue, n: u32, submits: *const vk::SubmitInfo, fence: vk::Fence) -> vk::Result {
    let f = dev_fns!(q);
    if n > 0 {
        let mut g = global();
        if let Some(d) = g.devices.get_mut(&key(q)) {
            for s in std::slice::from_raw_parts(submits, n as usize) {
                if s.command_buffer_count > 0 {
                    let cbs = std::slice::from_raw_parts(s.p_command_buffers, s.command_buffer_count as usize);
                    collect_submitted(d, cbs.iter().map(|c| c.as_raw()));
                }
            }
        }
    }
    match tw::<vk::PFN_vkQueueSubmit, _>(q, b"vkQueueSubmit") { Some(h) => h(q, n, submits, fence), None => (f.queue_submit)(q, n, submits, fence) }
}

unsafe extern "system" fn queue_submit2(q: vk::Queue, n: u32, submits: *const vk::SubmitInfo2, fence: vk::Fence) -> vk::Result {
    let f = dev_fns!(q);
    if n > 0 {
        let mut g = global();
        if let Some(d) = g.devices.get_mut(&key(q)) {
            for s in std::slice::from_raw_parts(submits, n as usize) {
                if s.command_buffer_info_count > 0 {
                    let cbs = std::slice::from_raw_parts(s.p_command_buffer_infos, s.command_buffer_info_count as usize);
                    collect_submitted(d, cbs.iter().map(|c| c.command_buffer.as_raw()));
                }
            }
        }
    }
    // Through the twin when one runs (it submits the twin's copies too).
    match tw::<vk::PFN_vkQueueSubmit2, _>(q, b"vkQueueSubmit2") {
        Some(h) => h(q, n, submits, fence),
        None => match f.queue_submit2 {
            Some(next) => next(q, n, submits, fence),
            None => vk::Result::ERROR_EXTENSION_NOT_PRESENT,
        },
    }
}

/// Read the timestamps of frames recorded in `slot` and free the slot.
unsafe fn drain_slot(d: &mut Dev, slot: usize) {
    let frames = std::mem::take(&mut d.pending[slot]);
    let Some(pool) = d.pool else { return };
    for fr in frames {
        let mut out = Vec::new();
        for e in &fr.events {
            let Some(q1) = e.q1 else { continue };
            let mut v = [0u64; 2];
            let mut w = [0u64; 2];
            let ok0 = (d.fns.get_qp_results)(d.handle, pool, e.q0, 1, 16, v.as_mut_ptr() as *mut c_void, 16, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY);
            let ok1 = (d.fns.get_qp_results)(d.handle, pool, q1, 1, 16, w.as_mut_ptr() as *mut c_void, 16, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY);
            if ok0 == vk::Result::SUCCESS && ok1 == vk::Result::SUCCESS && v[1] != 0 && w[1] != 0 && w[0] >= v[0] {
                let ms = (w[0] - v[0]) as f64 * d.ts_period_ns as f64 / 1e6;
                out.push((e.kind.clone(), ms));
            }
        }
        d.done_frames.push((fr.index, out));
    }
    if let Some(reset) = d.fns.reset_qp {
        reset(d.handle, pool, slot as u32 * QUERIES_PER_SLOT, QUERIES_PER_SLOT);
    }
}

fn map_format(f: vk::Format) -> Format {
    match f {
        vk::Format::R16G16B16A16_SFLOAT => Format::Rgba16f,
        vk::Format::R16G16_SFLOAT => Format::Rg16f,
        vk::Format::R16_SFLOAT => Format::R16f,
        vk::Format::R32_SFLOAT => Format::R32f,
        vk::Format::D32_SFLOAT => Format::D32f,
        vk::Format::D24_UNORM_S8_UINT | vk::Format::X8_D24_UNORM_PACK32 => Format::D24s8,
        vk::Format::D32_SFLOAT_S8_UINT => Format::D32fS8,
        vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32 => Format::Rgb10a2,
        vk::Format::B10G11R11_UFLOAT_PACK32 => Format::R11g11b10f,
        vk::Format::R8_UNORM => Format::R8,
        _ => Format::Rgba8,
    }
}

/// Build the unison-core trace from the captured frames.
fn build_trace(g: &Global, d: &Dev) -> Trace {
    let mut ids: HashMap<u64, u32> = HashMap::new();
    let mut resources = Vec::new();
    let mut frames = Vec::new();
    for (index, events) in &d.done_frames {
        let mut passes = Vec::new();
        for (i, (kind, ms)) in events.iter().enumerate() {
            match kind {
                EventKind::Pass { width, height, attachments } => {
                    let mut accesses = Vec::new();
                    for &(img, loads) in attachments {
                        let next_id = ids.len() as u32;
                        let id = *ids.entry(img).or_insert_with(|| {
                            let ii = d.images.get(&img).copied().unwrap_or(ImageInfo {
                                format: vk::Format::R8G8B8A8_UNORM,
                                width: *width,
                                height: *height,
                                layers: 1,
                                mips: 1,
                                presented: false,
                            });
                            resources.push(Resource {
                                id: next_id,
                                name: format!("{}{}x{} {:?}", if ii.presented { "swapchain " } else { "" }, ii.width, ii.height, ii.format),
                                format: map_format(ii.format),
                                width: ii.width,
                                height: ii.height,
                                layers: ii.layers.max(1),
                                mips: ii.mips.max(1),
                                bytes: None,
                                presented: ii.presented,
                            });
                            next_id
                        });
                        accesses.push(if loads {
                            Access { resource: id, mode: AccessMode::ReadWrite, discard: false, region: None }
                        } else {
                            Access { resource: id, mode: AccessMode::Write, discard: true, region: None }
                        });
                    }
                    passes.push(Pass { name: format!("render pass {i} ({width}x{height})"), kind: PassKind::Graphics, gpu_ms: *ms, accesses, halo_px: None });
                }
                EventKind::Dispatch { accesses: acc, .. } | EventKind::TraceRays { accesses: acc, .. } => {
                    let mut accesses = Vec::new();
                    for &(img, u) in acc {
                        let next_id = ids.len() as u32;
                        let id = *ids.entry(img).or_insert_with(|| {
                            let ii = d.images.get(&img).copied().unwrap_or(ImageInfo {
                                format: vk::Format::R8G8B8A8_UNORM,
                                width: 1,
                                height: 1,
                                layers: 1,
                                mips: 1,
                                presented: false,
                            });
                            resources.push(Resource {
                                id: next_id,
                                name: format!("{}{}x{} {:?}", if ii.presented { "swapchain " } else { "" }, ii.width, ii.height, ii.format),
                                format: map_format(ii.format),
                                width: ii.width,
                                height: ii.height,
                                layers: ii.layers.max(1),
                                mips: ii.mips.max(1),
                                bytes: None,
                                presented: ii.presented,
                            });
                            next_id
                        });
                        let mode = match (u.read, u.write) {
                            (true, true) => AccessMode::ReadWrite,
                            (false, true) => AccessMode::Write,
                            _ => AccessMode::Read,
                        };
                        accesses.push(Access { resource: id, mode, discard: false, region: None });
                    }
                    let name = match kind {
                        EventKind::Dispatch { x, y, z, .. } if *x == 0 && *y == 0 => format!("dispatch {i} (indirect)"),
                        EventKind::Dispatch { x, y, z, .. } => format!("dispatch {i} ({x}x{y}x{z} groups)"),
                        EventKind::TraceRays { w, h, .. } => format!("trace rays {i} ({w}x{h})"),
                        _ => unreachable!(),
                    };
                    let kind = if matches!(kind, EventKind::TraceRays { .. }) { PassKind::RayTracing } else { PassKind::Compute };
                    passes.push(Pass { name, kind, gpu_ms: *ms, accesses, halo_px: None });
                }
            }
        }
        frames.push(Frame { index: *index, passes });
    }
    Trace {
        game: g.live.game.clone(),
        api: GraphicsApi::Vulkan,
        width: d.swap_extent.0,
        height: d.swap_extent.1,
        stereo: false,
        gpu: d.gpu_name.clone(),
        resources,
        frames,
        camera: None,
        samples: Vec::new(),
        validation: Vec::new(),
    }
}

/// Game-side counters, for game-stats.json (with or without a twin).
static GAME_PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GAME_MODULES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// game-stats.json next to the live status, twice a second: fps, shader
/// modules created so far (level loads create many) and render passes per
/// frame (a level draws far more than menus). The bench reads it when there
/// is no twin.
fn write_game_stats() {
    use std::sync::atomic::Ordering::Relaxed;
    struct W {
        since: Instant,
        frames: u64,
        passes0: u64,
        total: u64,
        /// Start of the run and frames since 10 s into it (whole-run average
        /// without loading).
        start: Instant,
        run_frames: u64,
    }
    static S: OnceLock<Mutex<W>> = OnceLock::new();
    let m = S.get_or_init(|| Mutex::new(W { since: Instant::now(), frames: 0, passes0: GAME_PASSES.load(Relaxed), total: 0, start: Instant::now(), run_frames: 0 }));
    let mut w = m.lock().unwrap();
    w.frames += 1;
    w.total += 1;
    let run_s = w.start.elapsed().as_secs_f64() - 10.0;
    if run_s > 0.0 {
        w.run_frames += 1;
    }
    let el = w.since.elapsed().as_secs_f64();
    if el < 0.5 {
        return;
    }
    let passes = GAME_PASSES.load(Relaxed);
    if let Some(path) = std::env::var_os("UNISON_LIVE").map(PathBuf::from).map(|p| p.with_file_name("game-stats.json")) {
        let j = serde_json::json!({
            "frame": w.total,
            "fps": w.frames as f64 / el,
            "pipelines": GAME_MODULES.load(Relaxed),
            "passes_per_frame": (passes - w.passes0) as f64 / w.frames as f64,
            "run_avg_fps": if run_s > 1.0 { w.run_frames as f64 / run_s } else { 0.0 },
            "run_s": run_s,
        });
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, j.to_string()).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    }
    w.since = Instant::now();
    w.frames = 0;
    w.passes0 = passes;
}

unsafe extern "system" fn queue_present(q: vk::Queue, info: *const vk::PresentInfoKHR) -> vk::Result {
    write_game_stats();
    let f = dev_fns!(q);
    // Split frame: the second GPU's strip is stitched in before the image is
    // shown. That submission waited on the present's semaphores already.
    let mut stitched = *info;
    let lv = live();
    // The stitch's own semaphore: the present waits for it alone.
    let mut done = vk::Semaphore::null();
    if let Some(ctx) = twin::lookup_ctx(key(q)) {
        if let Some(t) = ctx.twin.as_ref() {
            if lv.afr && lv.afr_defer {
                // AFR with deferred present (split lab).
                let next = f.queue_present;
                let present = |pi: &vk::PresentInfoKHR| match next {
                    Some(n) => n(q, pi),
                    None => vk::Result::ERROR_EXTENSION_NOT_PRESENT,
                };
                if let split::AfrPresent::Defer = split::afr_present(t, &ctx.a, q, &*info, lv, &present) {
                    return vk::Result::SUCCESS;
                }
            } else if let Some(sem) = split::before_present(t, &ctx.a, q, &*info, lv) {
                done = sem;
                stitched.wait_semaphore_count = (done.as_raw() != 0) as u32;
                stitched.p_wait_semaphores = if done.as_raw() != 0 { &done } else { std::ptr::null() };
            }
        }
    }
    let t0 = Instant::now();
    let result = match f.queue_present {
        Some(next) => next(q, &stitched),
        None => vk::Result::ERROR_EXTENSION_NOT_PRESENT,
    };
    let t1 = Instant::now();
    let twin_frame = twin::lookup_ctx(key(q)).and_then(|c| c.twin.as_ref()).map(|t| twin::after_present(t, lv.lag));
    {
        let mut guard = global();
        if let Some(n) = twin_frame {
            let tw_ref = twin::lookup_ctx(key(q)).and_then(|c| c.twin.as_ref()).unwrap();
            let objects = tw_ref.map.lock().unwrap().len();
            let name = twin::state(tw_ref).name.clone();
            let st = guard.live.step_mut("Twin GPU");
            st.state = StepState::Running;
            st.progress = -1.0;
            st.detail = format!("Every call mirrored on {name}: frame {n}, {objects} objects mirrored; waits for it each frame");
            if let Some(line) = split::status(tw_ref) {
                let sp = guard.live.step_mut("Split frame");
                sp.state = StepState::Running;
                sp.progress = -1.0;
                sp.detail = line;
            }
        }
        let g = &mut *guard;
        g.present_thread.get_or_insert(std::thread::current().id());
        // Frame interval and how much of it the game spent blocked on the GPU.
        let wait = g.wait_s + (t1 - t0).as_secs_f64();
        g.wait_s = 0.0;
        if let Some(last) = g.last_present.replace(t1) {
            let interval = (t1 - last).as_secs_f64();
            let capturing = g.capture_started.is_some_and(|s| g.frame > s && g.frame <= s + capture_frames());
            if capturing && !g.finished {
                g.cap_frames += 1;
                g.cap_interval_s += interval;
                g.cap_wait_s += wait.min(interval);
                g.live.capture_fps = (g.cap_frames as f64 / g.cap_interval_s) as f32;
                g.live.cpu_ms = ((g.cap_interval_s - g.cap_wait_s) / g.cap_frames as f64 * 1e3) as f32;
            }
        }
        g.frame += 1;
        g.fps_frames += 1;
        let el = g.fps_since.elapsed().as_secs_f32();
        if el >= 1.0 {
            g.live.fps = g.fps_frames as f32 / el;
            g.fps_frames = 0;
            g.fps_since = Instant::now();
        }
        g.live.frame = g.frame;
        let frame = g.frame;
        let k = key(q);

        // "Capture now" from the Unison app: a request file next to the live
        // status. Checked every 30 frames; starts a fresh capture right away.
        if frame % 30 == 0 {
            let req = g.live_path.as_ref().map(|p| p.with_file_name("capture.request"));
            if let Some(req) = req.filter(|r| r.exists()) {
                let _ = std::fs::remove_file(&req);
                g.finished = false;
                g.capture_started = Some(frame);
                g.cap_frames = 0;
                g.cap_interval_s = 0.0;
                g.cap_wait_s = 0.0;
                g.live.trace_path = None;
                g.live.capture_fps = 0.0;
                g.live.cpu_ms = 0.0;
                for label in ["Capture", "Timing readback", "Trace"] {
                    let st = g.live.step_mut(label);
                    st.state = StepState::Pending;
                    st.progress = 0.0;
                    st.detail.clear();
                }
                if let Some(d) = g.devices.get_mut(&k) {
                    for s in 0..SLOTS {
                        drain_slot(d, s);
                    }
                    d.done_frames.clear();
                    d.current.clear();
                    d.instrument = true;
                }
                g.live.log(format!("Capture requested at frame {frame}"));
            }
        }

        if !g.finished {
            if g.capture_started.is_none() {
                let st = g.live.step_mut("Warm-up");
                st.state = StepState::Running;
                st.progress = (frame as f32 / warmup_frames() as f32).min(1.0);
                st.detail = format!("Letting the game settle before measuring, play normally: frame {frame} / {}", warmup_frames());
                if frame >= warmup_frames() {
                    st.state = StepState::Done;
                    st.progress = 1.0;
                    g.capture_started = Some(frame);
                    if let Some(d) = g.devices.get_mut(&k) {
                        d.instrument = true;
                    }
                    g.live.log("Warm-up done; capturing");
                }
            }
            if let Some(start) = g.capture_started {
                let captured = frame - start;
                let mut finished_capture = false;
                let mut passes_last = 0;
                if let Some(d) = g.devices.get_mut(&k) {
                    // Close this frame's events into the current slot.
                    let events = std::mem::take(&mut d.current);
                    passes_last = events.len();
                    if captured > 0 && captured <= capture_frames() {
                        d.pending[d.slot].push(CapturedFrame { index: frame, events });
                    }
                    if captured >= capture_frames() {
                        d.instrument = false;
                        finished_capture = true;
                    }
                    // Next slot: read the frames recorded there SLOTS frames ago.
                    d.slot = (d.slot + 1) % SLOTS;
                    d.next_query = 0;
                    let s = d.slot;
                    drain_slot(d, s);
                }
                let st = g.live.step_mut("Capture");
                if finished_capture {
                    st.state = StepState::Done;
                    st.progress = 1.0;
                } else {
                    st.state = StepState::Running;
                    st.progress = captured as f32 / capture_frames() as f32;
                    st.detail = format!(
                        "Timing every pass with GPU timestamps while you play: frame {captured} / {}, {passes_last} passes in the last frame",
                        capture_frames()
                    );
                }
                if finished_capture {
                    let rb = g.live.step_mut("Timing readback");
                    rb.state = StepState::Running;
                    rb.progress = -1.0;
                    rb.detail = "Reading the last timestamps back from the GPU".into();
                }
                // A few frames after capture, all slots are drained: write the trace.
                if captured >= capture_frames() + SLOTS as u64 + 1 {
                    if let Some(d) = g.devices.get_mut(&k) {
                        for s in 0..SLOTS {
                            drain_slot(d, s);
                        }
                    }
                    let trace = g.devices.get(&k).map(|d| build_trace(g, d));
                    if let Some(trace) = trace {
                        let frames = trace.frames.len();
                        let avg_passes = trace.frames.iter().map(|f| f.passes.len()).sum::<usize>() as f64 / frames.max(1) as f64;
                        let avg_ms = trace.frames.iter().map(|f| f.passes.iter().map(|p| p.gpu_ms).sum::<f64>()).sum::<f64>() / frames.max(1) as f64;
                        let rb = g.live.step_mut("Timing readback");
                        rb.state = StepState::Done;
                        rb.progress = 1.0;
                        rb.detail = format!("{frames} frames read back");
                        let path = g.trace_path.clone();
                        let (cpu_ms, cap_fps) = (g.live.cpu_ms, g.live.capture_fps);
                        let st = g.live.step_mut("Trace");
                        match path.as_ref().map(|p| trace.save(p)) {
                            Some(Ok(())) => {
                                st.state = StepState::Done;
                                st.progress = 1.0;
                                st.detail = format!(
                                    "{} images, {avg_passes:.1} timed passes per frame, {avg_ms:.2} ms of GPU work and {:.2} ms of CPU work per frame at {:.0} fps",
                                    trace.resources.len(),
                                    cpu_ms,
                                    cap_fps
                                );
                                g.live.trace_path = path.map(|p| p.display().to_string());
                            }
                            Some(Err(e)) => {
                                st.state = StepState::Failed;
                                st.detail = format!("Could not write the trace: {e}");
                            }
                            None => {
                                st.state = StepState::Failed;
                                st.detail = "No UNISON_TRACE_OUT path set".into();
                            }
                        }
                        g.live.log("Calibration capture finished");
                    }
                    g.finished = true;
                    g.write_live(true);
                }
            }
        }
        g.write_live(false);
    }
    result
}

// ---- Proc address lookup -----------------------------------------------

unsafe fn ours(name: &CStr) -> vk::PFN_vkVoidFunction {
    if !active()
        && !matches!(
            name.to_bytes(),
            b"vkGetInstanceProcAddr" | b"vkGetDeviceProcAddr" | b"vkCreateInstance" | b"vkDestroyInstance" | b"vkCreateDevice" | b"vkDestroyDevice"
        )
    {
        return None;
    }
    macro_rules! f {
        ($f:expr) => {
            Some(std::mem::transmute::<*const (), unsafe extern "system" fn()>($f as *const ()))
        };
    }
    match name.to_bytes() {
        b"vkGetInstanceProcAddr" => f!(vkGetInstanceProcAddr),
        b"vkGetDeviceProcAddr" => f!(vkGetDeviceProcAddr),
        b"vkCreateInstance" => f!(create_instance),
        b"vkDestroyInstance" => f!(destroy_instance),
        b"vkEnumeratePhysicalDevices" => f!(enumerate_physical_devices),
        b"vkEnumeratePhysicalDeviceGroups" | b"vkEnumeratePhysicalDeviceGroupsKHR" => f!(enumerate_physical_device_groups),
        b"vkGetPhysicalDeviceProperties" => f!(get_physical_device_properties),
        b"vkGetPhysicalDeviceProperties2" | b"vkGetPhysicalDeviceProperties2KHR" => f!(get_physical_device_properties2),
        b"vkCreateDevice" => f!(create_device),
        b"vkEnumerateDeviceExtensionProperties" => f!(enumerate_device_extension_properties),
        b"vkGetPhysicalDeviceFeatures" => f!(get_features),
        b"vkGetPhysicalDeviceFeatures2" | b"vkGetPhysicalDeviceFeatures2KHR" => f!(get_features2),
        b"vkGetPhysicalDeviceFormatProperties" => f!(get_format_props),
        b"vkGetPhysicalDeviceFormatProperties2" | b"vkGetPhysicalDeviceFormatProperties2KHR" => f!(get_format_props2),
        b"vkGetPhysicalDeviceImageFormatProperties" => f!(get_image_format_props),
        b"vkGetPhysicalDeviceImageFormatProperties2" | b"vkGetPhysicalDeviceImageFormatProperties2KHR" => f!(get_image_format_props2),
        b"vkDestroyDevice" => f!(destroy_device),
        b"vkCreateImage" => f!(create_image),
        b"vkCreateImageView" => f!(create_image_view),
        b"vkCreateFramebuffer" => f!(create_framebuffer),
        b"vkCreateRenderPass" => f!(create_render_pass),
        b"vkCreateRenderPass2" | b"vkCreateRenderPass2KHR" => f!(create_render_pass2),
        b"vkCreateSwapchainKHR" => f!(create_swapchain),
        b"vkGetSwapchainImagesKHR" => f!(get_swapchain_images),
        b"vkBeginCommandBuffer" => f!(begin_command_buffer),
        b"vkCmdBeginRenderPass" => f!(cmd_begin_render_pass),
        b"vkCmdBeginRenderPass2" | b"vkCmdBeginRenderPass2KHR" => f!(cmd_begin_render_pass2),
        b"vkCmdEndRenderPass" => f!(cmd_end_render_pass),
        b"vkCmdEndRenderPass2" | b"vkCmdEndRenderPass2KHR" => f!(cmd_end_render_pass2),
        b"vkCmdBeginRendering" | b"vkCmdBeginRenderingKHR" => f!(cmd_begin_rendering),
        b"vkCmdEndRendering" | b"vkCmdEndRenderingKHR" => f!(cmd_end_rendering),
        b"vkCmdDispatch" => f!(cmd_dispatch),
        b"vkCmdDispatchIndirect" => f!(cmd_dispatch_indirect),
        b"vkCmdTraceRaysKHR" => f!(cmd_trace_rays),
        b"vkCmdBindPipeline" => f!(cmd_bind_pipeline),
        b"vkCmdBindDescriptorSets" => f!(cmd_bind_descriptor_sets),
        b"vkCreateShaderModule" => f!(create_shader_module),
        b"vkCreateComputePipelines" => f!(create_compute_pipelines),
        b"vkCreateRayTracingPipelinesKHR" => f!(create_rt_pipelines),
        b"vkUpdateDescriptorSets" => f!(update_descriptor_sets),
        b"vkQueueSubmit" => f!(queue_submit),
        b"vkQueueSubmit2" | b"vkQueueSubmit2KHR" => f!(queue_submit2),
        b"vkQueuePresentKHR" => f!(queue_present),
        b"vkWaitForFences" => f!(wait_for_fences),
        b"vkAcquireNextImageKHR" => f!(acquire_next_image),
        b"vkQueueWaitIdle" => f!(queue_wait_idle),
        b"vkDeviceWaitIdle" => f!(device_wait_idle),
        b"vkWaitSemaphores" | b"vkWaitSemaphoresKHR" => f!(wait_semaphores),
        _ => None,
    }
}

fn is_device_level(name: &[u8]) -> bool {
    !matches!(
        name,
        b"vkGetInstanceProcAddr"
            | b"vkCreateInstance"
            | b"vkDestroyInstance"
            | b"vkEnumeratePhysicalDevices"
            | b"vkEnumeratePhysicalDeviceGroups"
            | b"vkEnumeratePhysicalDeviceGroupsKHR"
            | b"vkGetPhysicalDeviceProperties"
            | b"vkGetPhysicalDeviceProperties2"
            | b"vkGetPhysicalDeviceProperties2KHR"
            | b"vkCreateDevice"
            | b"vkEnumerateDeviceExtensionProperties"
            | b"vkGetPhysicalDeviceFeatures"
            | b"vkGetPhysicalDeviceFeatures2"
            | b"vkGetPhysicalDeviceFeatures2KHR"
            | b"vkGetPhysicalDeviceFormatProperties"
            | b"vkGetPhysicalDeviceFormatProperties2"
            | b"vkGetPhysicalDeviceFormatProperties2KHR"
            | b"vkGetPhysicalDeviceImageFormatProperties"
            | b"vkGetPhysicalDeviceImageFormatProperties2"
            | b"vkGetPhysicalDeviceImageFormatProperties2KHR"
    )
}

#[no_mangle]
pub unsafe extern "system" fn vkGetInstanceProcAddr(inst: vk::Instance, name: *const c_char) -> vk::PFN_vkVoidFunction {
    let n = CStr::from_ptr(name);
    if let Some(f) = ours(n) {
        return Some(f);
    }
    if inst == vk::Instance::null() {
        return None;
    }
    let gipa = global().instances.get(&key(inst)).map(|i| i.gipa);
    gipa.and_then(|g| g(inst, name))
}

#[no_mangle]
pub unsafe extern "system" fn vkGetDeviceProcAddr(dev: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
    let n = CStr::from_ptr(name);
    if is_device_level(n.to_bytes()) {
        if let Some(f) = ours(n) {
            // Only hand out hooks the device actually supports.
            let next = global().devices.get(&key(dev)).map(|d| d.gdpa);
            if let Some(gdpa) = next {
                if gdpa(dev, name).is_some() || matches!(n.to_bytes(), b"vkGetDeviceProcAddr" | b"vkDestroyDevice") {
                    return Some(f);
                }
                return None;
            }
            return Some(f);
        }
    }
    if twin::lookup_ctx(key(dev)).is_some_and(|c| c.twin.is_some()) {
        if let Some(f) = quad::lookup(n.to_bytes()).or_else(|| split::lookup(n.to_bytes())).or_else(|| twin::special_lookup(n.to_bytes())).or_else(|| gen::hooks::lookup(n.to_bytes())) {
            return Some(f);
        }
    }
    let gdpa = global().devices.get(&key(dev)).map(|d| d.gdpa);
    gdpa.and_then(|g| g(dev, name))
}
