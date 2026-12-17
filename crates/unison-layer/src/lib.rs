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
use unison_core::live::{LiveStatus, StepState};
use unison_core::trace::{Access, AccessMode, Format, Frame, GraphicsApi, Pass, PassKind, Resource, Trace};

const WARMUP_FRAMES: u64 = 300;
const CAPTURE_FRAMES: u64 = 120;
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
    Dispatch { x: u32, y: u32, z: u32 },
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
}

fn global() -> MutexGuard<'static, Global> {
    static G: OnceLock<Mutex<Global>> = OnceLock::new();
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
    let patched = enable_host_query_reset(&*info, &mut extra);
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
    let mut g = global();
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
    let r = (f.create_image)(dev, info, a, out);
    if r == vk::Result::SUCCESS {
        let i = &*info;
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
    let r = (f.create_image_view)(dev, info, a, out);
    if r == vk::Result::SUCCESS {
        if let Some(d) = global().devices.get_mut(&key(dev)) {
            d.views.insert((*out).as_raw(), (*info).image.as_raw());
        }
    }
    r
}

unsafe extern "system" fn create_framebuffer(dev: vk::Device, info: *const vk::FramebufferCreateInfo, a: *const vk::AllocationCallbacks, out: *mut vk::Framebuffer) -> vk::Result {
    let f = dev_fns!(dev);
    let r = (f.create_framebuffer)(dev, info, a, out);
    if r == vk::Result::SUCCESS {
        let i = &*info;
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
    let r = (f.create_render_pass)(dev, info, a, out);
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
    let r = next(dev, info, a, out);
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
        g.live.log(format!("Swapchain {}x{}", (*info).image_extent.width, (*info).image_extent.height));
    }
    r
}

unsafe extern "system" fn get_swapchain_images(dev: vk::Device, sc: vk::SwapchainKHR, count: *mut u32, out: *mut vk::Image) -> vk::Result {
    let f = dev_fns!(dev);
    let Some(next) = f.get_swapchain_images else { return vk::Result::ERROR_EXTENSION_NOT_PRESENT };
    let r = next(dev, sc, count, out);
    if (r == vk::Result::SUCCESS || r == vk::Result::INCOMPLETE) && !out.is_null() {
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
    let r = (f.begin_cb)(cb, info);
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
    let f = dev_fns!(cb);
    let (rp, fb) = ((*info).render_pass, (*info).framebuffer);
    begin_pass_event(cb, |d| {
        let (width, height, attachments) = pass_attachments(d, rp, fb);
        EventKind::Pass { width, height, attachments }
    });
    (f.begin_rp)(cb, info, contents);
}

unsafe extern "system" fn cmd_begin_render_pass2(cb: vk::CommandBuffer, info: *const vk::RenderPassBeginInfo, sub: *const vk::SubpassBeginInfo) {
    let f = dev_fns!(cb);
    let (rp, fb) = ((*info).render_pass, (*info).framebuffer);
    begin_pass_event(cb, |d| {
        let (width, height, attachments) = pass_attachments(d, rp, fb);
        EventKind::Pass { width, height, attachments }
    });
    if let Some(next) = f.begin_rp2 {
        next(cb, info, sub);
    }
}

unsafe extern "system" fn cmd_end_render_pass(cb: vk::CommandBuffer) {
    let f = dev_fns!(cb);
    (f.end_rp)(cb);
    end_pass_event(cb);
}

unsafe extern "system" fn cmd_end_render_pass2(cb: vk::CommandBuffer, info: *const vk::SubpassEndInfo) {
    let f = dev_fns!(cb);
    if let Some(next) = f.end_rp2 {
        next(cb, info);
    }
    end_pass_event(cb);
}

unsafe extern "system" fn cmd_begin_rendering(cb: vk::CommandBuffer, info: *const vk::RenderingInfo) {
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
    if let Some(next) = f.begin_rendering {
        next(cb, info);
    }
}

unsafe extern "system" fn cmd_end_rendering(cb: vk::CommandBuffer) {
    let f = dev_fns!(cb);
    if let Some(next) = f.end_rendering {
        next(cb);
    }
    end_pass_event(cb);
}

unsafe extern "system" fn cmd_dispatch(cb: vk::CommandBuffer, x: u32, y: u32, z: u32) {
    let f = dev_fns!(cb);
    begin_pass_event(cb, |_| EventKind::Dispatch { x, y, z });
    (f.dispatch)(cb, x, y, z);
    end_pass_event(cb);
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
    (f.queue_submit)(q, n, submits, fence)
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
    match f.queue_submit2 {
        Some(next) => next(q, n, submits, fence),
        None => vk::Result::ERROR_EXTENSION_NOT_PRESENT,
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
                EventKind::Dispatch { x, y, z } => {
                    passes.push(Pass { name: format!("dispatch {i} ({x}x{y}x{z} groups)"), kind: PassKind::Compute, gpu_ms: *ms, accesses: Vec::new(), halo_px: None });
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

unsafe extern "system" fn queue_present(q: vk::Queue, info: *const vk::PresentInfoKHR) -> vk::Result {
    let f = dev_fns!(q);
    {
        let mut guard = global();
        let g = &mut *guard;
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

        if !g.finished {
            if g.capture_started.is_none() {
                let st = g.live.step_mut("Warm-up");
                st.state = StepState::Running;
                st.progress = (frame as f32 / WARMUP_FRAMES as f32).min(1.0);
                st.detail = format!("Letting the race settle before measuring: frame {frame} / {WARMUP_FRAMES}");
                if frame >= WARMUP_FRAMES {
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
                    if captured > 0 && captured <= CAPTURE_FRAMES {
                        d.pending[d.slot].push(CapturedFrame { index: frame, events });
                    }
                    if captured >= CAPTURE_FRAMES {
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
                    st.progress = captured as f32 / CAPTURE_FRAMES as f32;
                    st.detail = format!("Timing every render pass with GPU timestamps: frame {captured} / {CAPTURE_FRAMES}, {passes_last} passes in the last frame");
                }
                if finished_capture {
                    let rb = g.live.step_mut("Timing readback");
                    rb.state = StepState::Running;
                    rb.progress = -1.0;
                    rb.detail = "Reading the last timestamps back from the GPU".into();
                }
                // A few frames after capture, all slots are drained: write the trace.
                if captured >= CAPTURE_FRAMES + SLOTS as u64 + 1 {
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
                        let st = g.live.step_mut("Trace");
                        match path.as_ref().map(|p| trace.save(p)) {
                            Some(Ok(())) => {
                                st.state = StepState::Done;
                                st.progress = 1.0;
                                st.detail = format!(
                                    "{} images, {avg_passes:.1} timed passes per frame, {avg_ms:.2} ms of measured GPU work per frame",
                                    trace.resources.len()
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
    match f.queue_present {
        Some(next) => next(q, info),
        None => vk::Result::ERROR_EXTENSION_NOT_PRESENT,
    }
}

// ---- Proc address lookup -----------------------------------------------

unsafe fn ours(name: &CStr) -> vk::PFN_vkVoidFunction {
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
        b"vkQueueSubmit" => f!(queue_submit),
        b"vkQueueSubmit2" | b"vkQueueSubmit2KHR" => f!(queue_submit2),
        b"vkQueuePresentKHR" => f!(queue_present),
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
    let gdpa = global().devices.get(&key(dev)).map(|d| d.gdpa);
    gdpa.and_then(|g| g(dev, name))
}
