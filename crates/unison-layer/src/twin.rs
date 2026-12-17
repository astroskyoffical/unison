//! The twin GPU: support code for the generated mirroring hooks
//! (gen/hooks.rs, gen/translate.rs).
//!
//! Every device the game creates gets a `DeviceCtx`: the next layer's
//! function table for the game's GPU, and optionally a `Twin` on the second
//! GPU. Each generated hook forwards a call to the game's GPU and then
//! repeats it on the twin with every handle swapped through `Map`.

use crate::gen::fns::DeviceFns;
use ash::vk;
use ash::vk::Handle;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock, RwLock};

/// Game GPU handle -> twin GPU handle (raw values).
#[derive(Default)]
pub struct Map {
    /// The twin runs everything on one queue family.
    pub qf_b: u32,
    /// Lookups of a non-null game handle that has no twin counterpart since
    /// the last clear_missing(): a twin call with such a handle is skipped.
    missing: std::cell::Cell<u32>,
    handles: HashMap<u64, u64>,
    /// Dispatchable objects (command buffers, queues): game pointer -> twin pointer.
    dispatch: HashMap<u64, u64>,
}

impl Map {
    pub fn get<H: Handle + Copy>(&self, h: H) -> H {
        let raw = h.as_raw();
        if raw == 0 {
            return h;
        }
        H::from_raw(self.get_raw(raw))
    }
    pub fn clear_missing(&self) {
        self.missing.set(0);
    }
    pub fn missing(&self) -> u32 {
        self.missing.get()
    }
    /// Twin handle for a raw game handle (0 when it has none).
    pub fn get_raw(&self, raw: u64) -> u64 {
        if raw == 0 {
            return 0;
        }
        match self.handles.get(&raw) {
            Some(&v) => v,
            None => {
                self.missing.set(self.missing.get() + 1);
                0
            }
        }
    }
    /// Queue family index on the twin (special values are kept).
    pub fn qf(&self, f: u32) -> u32 {
        if f == vk::QUEUE_FAMILY_IGNORED || f == vk::QUEUE_FAMILY_EXTERNAL || f == vk::QUEUE_FAMILY_FOREIGN_EXT {
            f
        } else {
            self.qf_b
        }
    }
    /// A twin of 0 (its create failed or was skipped) means "no counterpart".
    pub fn put(&mut self, game: u64, twin: u64) {
        if game != 0 {
            if twin != 0 {
                self.handles.insert(game, twin);
            } else {
                self.handles.remove(&game);
            }
        }
    }
    pub fn remove(&mut self, game: u64) {
        self.handles.remove(&game);
    }
    pub fn get_dispatch(&self, game: u64) -> u64 {
        self.dispatch.get(&game).copied().unwrap_or(0)
    }
    pub fn put_dispatch(&mut self, game: u64, twin: u64) {
        self.dispatch.insert(game, twin);
    }
    pub fn remove_dispatch(&mut self, game: u64) {
        self.dispatch.remove(&game);
    }
    pub fn len(&self) -> usize {
        self.handles.len()
    }
}

/// Scratch memory for translated copies; lives for one hooked call.
#[derive(Default)]
pub struct Arena {
    blocks: Vec<Box<[u64]>>,
}

impl Arena {
    fn alloc_bytes(&mut self, bytes: usize) -> *mut u8 {
        let words = bytes.div_ceil(8).max(1);
        let mut b = vec![0u64; words].into_boxed_slice();
        let p = b.as_mut_ptr() as *mut u8;
        self.blocks.push(b);
        p
    }

    /// Bitwise copy of one value.
    pub unsafe fn copy<'x, T>(&mut self, src: *const T) -> &'x mut T {
        let p = self.alloc_bytes(std::mem::size_of::<T>()) as *mut T;
        std::ptr::copy_nonoverlapping(src, p, 1);
        &mut *p
    }

    /// Bitwise copy of `n` values.
    pub unsafe fn copy_slice<'x, T>(&mut self, src: *const T, n: usize) -> &'x mut [T] {
        let p = self.alloc_bytes(std::mem::size_of::<T>() * n) as *mut T;
        std::ptr::copy_nonoverlapping(src, p, n);
        std::slice::from_raw_parts_mut(p, n)
    }

    /// Copy of an array of handles, each swapped for the twin's.
    pub unsafe fn map_handles<H: Handle + Copy>(&mut self, src: *const H, n: usize, map: &Map) -> *const H {
        if src.is_null() || n == 0 {
            return src;
        }
        let v = self.copy_slice(src, n);
        for h in v.iter_mut() {
            *h = map.get(*h);
        }
        v.as_ptr()
    }
}

/// The twin device on the second GPU.
pub struct Twin {
    pub device: vk::Device,
    pub fns: DeviceFns,
    pub queue_b: vk::Queue,
    pub map: Mutex<Map>,
}

impl Twin {
    /// All of the game's queues run on the twin's one queue, in submission order.
    pub fn queue(&self, _game_queue: u64) -> vk::Queue {
        self.queue_b
    }
}

pub struct DeviceCtx {
    pub a: DeviceFns,
    pub twin: Option<Twin>,
}

fn contexts() -> &'static RwLock<HashMap<usize, &'static DeviceCtx>> {
    static C: OnceLock<RwLock<HashMap<usize, &'static DeviceCtx>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

/// Register a device (its dispatch key) with its function tables.
pub fn register(key: usize, ctx: DeviceCtx) -> &'static DeviceCtx {
    let leaked: &'static DeviceCtx = Box::leak(Box::new(ctx));
    contexts().write().unwrap().insert(key, leaked);
    leaked
}

pub fn lookup_ctx(key: usize) -> Option<&'static DeviceCtx> {
    contexts().read().unwrap().get(&key).copied()
}

/// Function table of the game's GPU, and the twin if one is running, for
/// the device that owns `h` (a device, queue or command buffer).
pub unsafe fn context<H: Handle>(h: H) -> (&'static DeviceFns, Option<&'static Twin>) {
    let key = *(h.as_raw() as *const usize);
    let ctx = lookup_ctx(key).expect("Unison: call on an unknown device");
    (&ctx.a, ctx.twin.as_ref())
}

/// A call was not repeated on the twin because a handle has no twin counterpart.
pub fn note_skip(call: &str) {
    static SEEN: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    let seen = SEEN.get_or_init(Default::default);
    if seen.lock().unwrap().insert(call.to_string()) {
        crate::log_line(format!("Twin GPU: {call} not repeated (handle without twin counterpart)"));
    }
}

/// The twin returned an error where the game's GPU succeeded.
pub fn note_mismatch(call: &str, r: vk::Result) {
    static SEEN: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    let seen = SEEN.get_or_init(Default::default);
    if seen.lock().unwrap().insert(call.to_string()) {
        crate::log_line(format!("Twin GPU: {call} failed with {r:?} (first time)"));
    }
}

// ===========================================================================
// Twin device creation and the hand-written special cases.
// ===========================================================================

use crate::gen::translate::tr_chain;
use std::ffi::{c_char, c_void, CStr};

/// What the twin knows about one of the game's memory allocations.
pub struct MemInfo {
    pub size: u64,
    pub host_visible: bool,
    /// Mapped pointer for offset 0 of the allocation, while the game has it mapped.
    pub mapped: Option<*mut u8>,
    /// Resources bound into host-visible memory: (offset, size, twin mapping).
    pub bound: Vec<(u64, u64, *mut u8)>,
}
unsafe impl Send for MemInfo {}

/// Everything about a twin that is not in `Twin` itself (kept separate so
/// the generated code only sees the map and function table).
pub struct TwinState {
    pub instance: ash::Instance,
    pub pd: vk::PhysicalDevice,
    pub name: String,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub game_mem_props: vk::PhysicalDeviceMemoryProperties,
    pub has_bda: bool,
    pub mems: Mutex<HashMap<u64, MemInfo>>,
    pub swap_format: Mutex<(vk::Format, vk::Extent2D, vk::ImageUsageFlags)>,
    pub frames: std::sync::atomic::AtomicU64,
}

fn states() -> &'static Mutex<HashMap<u64, &'static TwinState>> {
    static S: OnceLock<Mutex<HashMap<u64, &'static TwinState>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

pub fn state(tw: &Twin) -> &'static TwinState {
    *states().lock().unwrap().get(&tw.device.as_raw()).expect("twin state")
}

fn find_type(p: &vk::PhysicalDeviceMemoryProperties, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
    (0..p.memory_type_count).find(|&i| bits & (1 << i) != 0 && p.memory_types[i as usize].property_flags.contains(want))
}

/// Create the twin: its own Vulkan instance (all layers disabled, so Unison
/// does not load into itself) and a device on the second GPU with the
/// game's extensions and features. `which`: "igpu" (default) or "same".
pub unsafe fn create(
    app: &vk::DeviceCreateInfo,
    game_gpu_name: &str,
    game_mem_props: vk::PhysicalDeviceMemoryProperties,
    which: &str,
) -> Result<Twin, String> {
    let pr = probe(game_gpu_name, which).ok_or("no second GPU for the twin")?;
    let instance = pr.instance.clone();
    let pd = pr.pd;
    let name_of = |pd: vk::PhysicalDevice| {
        let p = instance.get_physical_device_properties(pd);
        (p.device_type, p.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default())
    };
    let (_, name) = name_of(pd);

    // Extensions: the game's, where the twin supports them.
    let supported: Vec<String> = instance
        .enumerate_device_extension_properties(pd)
        .map_err(|e| e.to_string())?
        .iter()
        .filter_map(|e| e.extension_name_as_c_str().ok().map(|c| c.to_string_lossy().into_owned()))
        .collect();
    let mut exts: Vec<*const c_char> = Vec::new();
    let mut missing = Vec::new();
    for i in 0..app.enabled_extension_count as usize {
        let p = *app.pp_enabled_extension_names.add(i);
        let n = CStr::from_ptr(p).to_string_lossy().into_owned();
        if supported.contains(&n) {
            exts.push(p);
        } else {
            missing.push(n);
        }
    }
    // Features: the game's pNext chain, copied (loader structs dropped) and
    // without device-group info that names the game's GPUs.
    let map = Map::default();
    let mut ar = Arena::default();
    let mut chain = tr_chain(&map, &mut ar, app.p_next) as *mut vk::BaseOutStructure<'static>;
    let mut prev: *mut vk::BaseOutStructure<'static> = std::ptr::null_mut();
    let mut has_bda = false;
    let mut p = chain;
    while !p.is_null() {
        let next = (*p).p_next;
        if (*p).s_type == vk::StructureType::DEVICE_GROUP_DEVICE_CREATE_INFO {
            if prev.is_null() {
                chain = next;
            } else {
                (*prev).p_next = next;
            }
        } else {
            if (*p).s_type == vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES {
                has_bda |= (*(p as *const vk::PhysicalDeviceVulkan12Features)).buffer_device_address == vk::TRUE;
            }
            if (*p).s_type == vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES {
                has_bda |= (*(p as *const vk::PhysicalDeviceBufferDeviceAddressFeatures)).buffer_device_address == vk::TRUE;
            }
            prev = p;
        }
        p = next;
    }
    let family = instance
        .get_physical_device_queue_family_properties(pd)
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
        .ok_or("twin GPU has no graphics queue")? as u32;
    let prio = [1.0f32];
    let qi = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
    let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&qi).enabled_extension_names(&exts);
    info.p_next = chain as *const c_void;
    info.p_enabled_features = app.p_enabled_features;
    let device = instance.create_device(pd, &info, None).map_err(|e| {
        format!("twin device on {name}: {e}{}", if missing.is_empty() { String::new() } else { format!(" (missing extensions: {})", missing.join(", ")) })
    })?;
    let queue_b = device.get_device_queue(family, 0);
    let gdpa = instance.fp_v1_0().get_device_proc_addr;
    let fns = DeviceFns::load(gdpa, device.handle());
    let st: &'static TwinState = Box::leak(Box::new(TwinState {
        mem_props: instance.get_physical_device_memory_properties(pd),
        instance,
        pd,
        name: name.clone(),
        game_mem_props,
        has_bda,
        mems: Mutex::new(HashMap::new()),
        swap_format: Mutex::new((vk::Format::B8G8R8A8_UNORM, vk::Extent2D::default(), vk::ImageUsageFlags::empty())),
        frames: Default::default(),
    }));
    states().lock().unwrap().insert(device.handle().as_raw(), st);
    if !missing.is_empty() {
        crate::log_line(format!("Twin on {name}: game extensions it lacks: {}", missing.join(", ")));
    }
    crate::log_line(format!("Twin device created on {name}"));
    let map = Map { qf_b: family, ..Default::default() };
    Ok(Twin { device: device.handle(), fns, queue_b, map: Mutex::new(map) })
}

// ---- Hand-written hooks (game GPU first, then the twin) -------------------

macro_rules! ctx {
    ($h:expr) => {
        context($h)
    };
}

pub unsafe extern "system" fn get_device_queue(dev: vk::Device, fam: u32, idx: u32, out: *mut vk::Queue) {
    let (a, tw) = ctx!(dev);
    (a.vkGetDeviceQueue.unwrap())(dev, fam, idx, out);
    if let Some(tw) = tw {
        tw.map.lock().unwrap().put_dispatch((*out).as_raw(), tw.queue_b.as_raw());
    }
}

pub unsafe extern "system" fn get_device_queue2(dev: vk::Device, info: *const vk::DeviceQueueInfo2, out: *mut vk::Queue) {
    let (a, tw) = ctx!(dev);
    (a.vkGetDeviceQueue2.unwrap())(dev, info, out);
    if let Some(tw) = tw {
        tw.map.lock().unwrap().put_dispatch((*out).as_raw(), tw.queue_b.as_raw());
    }
}

pub unsafe extern "system" fn allocate_command_buffers(dev: vk::Device, info: *const vk::CommandBufferAllocateInfo, out: *mut vk::CommandBuffer) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkAllocateCommandBuffers.unwrap())(dev, info, out);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        let n = (*info).command_buffer_count as usize;
        let mut map = tw.map.lock().unwrap();
        let mut bi = *info;
        bi.command_pool = map.get(bi.command_pool);
        bi.p_next = std::ptr::null();
        let mut outs = vec![vk::CommandBuffer::null(); n];
        if (tw.fns.vkAllocateCommandBuffers.unwrap())(tw.device, &bi, outs.as_mut_ptr()) == vk::Result::SUCCESS {
            for i in 0..n {
                // Command buffers created below the loader need its dispatch pointer.
                *(outs[i].as_raw() as *mut usize) = *(tw.device.as_raw() as *const usize);
                map.put_dispatch((*out.add(i)).as_raw(), outs[i].as_raw());
            }
        } else {
            note_mismatch("vkAllocateCommandBuffers", vk::Result::ERROR_UNKNOWN);
        }
    }
    r
}

pub unsafe extern "system" fn free_command_buffers(dev: vk::Device, pool: vk::CommandPool, n: u32, cbs: *const vk::CommandBuffer) {
    let (a, tw) = ctx!(dev);
    if let Some(tw) = tw {
        let mut map = tw.map.lock().unwrap();
        let tb: Vec<vk::CommandBuffer> = (0..n as usize)
            .map(|i| vk::CommandBuffer::from_raw(map.get_dispatch((*cbs.add(i)).as_raw())))
            .filter(|c| c.as_raw() != 0)
            .collect();
        if !tb.is_empty() {
            (tw.fns.vkFreeCommandBuffers.unwrap())(tw.device, map.get(pool), tb.len() as u32, tb.as_ptr());
        }
        for i in 0..n as usize {
            map.remove_dispatch((*cbs.add(i)).as_raw());
        }
    }
    (a.vkFreeCommandBuffers.unwrap())(dev, pool, n, cbs);
}

pub unsafe fn twin_cb(tw: &Twin, cb: vk::CommandBuffer) -> Option<vk::CommandBuffer> {
    let raw = tw.map.lock().unwrap().get_dispatch(cb.as_raw());
    (raw != 0).then(|| vk::CommandBuffer::from_raw(raw))
}

pub unsafe extern "system" fn begin_command_buffer(cb: vk::CommandBuffer, info: *const vk::CommandBufferBeginInfo) -> vk::Result {
    let (a, tw) = ctx!(cb);
    let r = (a.vkBeginCommandBuffer.unwrap())(cb, info);
    if let Some(tw) = tw {
        if let Some(tb) = twin_cb(tw, cb) {
            let map = tw.map.lock().unwrap();
            let mut ar = Arena::default();
            let ti = crate::gen::translate::tr_VkCommandBufferBeginInfo(&map, &mut ar, info);
            drop(map);
            (tw.fns.vkBeginCommandBuffer.unwrap())(tb, ti);
        }
    }
    r
}

pub unsafe extern "system" fn end_command_buffer(cb: vk::CommandBuffer) -> vk::Result {
    let (a, tw) = ctx!(cb);
    let r = (a.vkEndCommandBuffer.unwrap())(cb);
    if let Some(tb) = tw.and_then(|tw| twin_cb(tw, cb)) {
        (tw.unwrap().fns.vkEndCommandBuffer.unwrap())(tb);
    }
    r
}

pub unsafe extern "system" fn reset_command_buffer(cb: vk::CommandBuffer, flags: vk::CommandBufferResetFlags) -> vk::Result {
    let (a, tw) = ctx!(cb);
    let r = (a.vkResetCommandBuffer.unwrap())(cb, flags);
    if let Some(tb) = tw.and_then(|tw| twin_cb(tw, cb)) {
        (tw.unwrap().fns.vkResetCommandBuffer.unwrap())(tb, flags);
    }
    r
}

pub unsafe extern "system" fn cmd_execute_commands(cb: vk::CommandBuffer, n: u32, cbs: *const vk::CommandBuffer) {
    let (a, tw) = ctx!(cb);
    (a.vkCmdExecuteCommands.unwrap())(cb, n, cbs);
    if let Some(tw) = tw {
        if let Some(tb) = twin_cb(tw, cb) {
            let tl: Vec<vk::CommandBuffer> = (0..n as usize).filter_map(|i| twin_cb(tw, *cbs.add(i))).collect();
            (tw.fns.vkCmdExecuteCommands.unwrap())(tb, tl.len() as u32, tl.as_ptr());
        }
    }
}

// ---- Memory ----------------------------------------------------------------

pub unsafe extern "system" fn allocate_memory(dev: vk::Device, info: *const vk::MemoryAllocateInfo, alloc: *const vk::AllocationCallbacks, out: *mut vk::DeviceMemory) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkAllocateMemory.unwrap())(dev, info, alloc, out);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        let st = state(tw);
        let ty = (*info).memory_type_index as usize;
        let host_visible = st.game_mem_props.memory_types[ty].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        st.mems
            .lock()
            .unwrap()
            .insert((*out).as_raw(), MemInfo { size: (*info).allocation_size, host_visible, mapped: None, bound: Vec::new() });
    }
    r
}

pub unsafe extern "system" fn free_memory(dev: vk::Device, mem: vk::DeviceMemory, alloc: *const vk::AllocationCallbacks) {
    let (a, tw) = ctx!(dev);
    if let Some(tw) = tw {
        state(tw).mems.lock().unwrap().remove(&mem.as_raw());
    }
    (a.vkFreeMemory.unwrap())(dev, mem, alloc);
}

pub unsafe extern "system" fn map_memory(dev: vk::Device, mem: vk::DeviceMemory, off: u64, size: u64, flags: vk::MemoryMapFlags, pp: *mut *mut c_void) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkMapMemory.unwrap())(dev, mem, off, size, flags, pp);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        if let Some(m) = state(tw).mems.lock().unwrap().get_mut(&mem.as_raw()) {
            m.mapped = Some(((*pp) as *mut u8).wrapping_sub(off as usize));
        }
    }
    r
}

/// Copy what the game wrote into host-visible memory to the twin's copies of
/// the resources bound there.
pub unsafe fn sync_mapped(tw: &Twin, only: Option<u64>) {
    let st = state(tw);
    let mems = st.mems.lock().unwrap();
    for (k, m) in mems.iter() {
        if only.is_some_and(|o| o != *k) {
            continue;
        }
        let Some(base) = m.mapped else { continue };
        for &(off, size, b) in &m.bound {
            let size = size.min(m.size.saturating_sub(off));
            std::ptr::copy_nonoverlapping(base.add(off as usize), b, size as usize);
        }
    }
}

pub unsafe extern "system" fn unmap_memory(dev: vk::Device, mem: vk::DeviceMemory) {
    let (a, tw) = ctx!(dev);
    if let Some(tw) = tw {
        sync_mapped(tw, Some(mem.as_raw()));
        if let Some(m) = state(tw).mems.lock().unwrap().get_mut(&mem.as_raw()) {
            m.mapped = None;
        }
    }
    (a.vkUnmapMemory.unwrap())(dev, mem);
}

pub unsafe extern "system" fn flush_mapped(dev: vk::Device, n: u32, ranges: *const vk::MappedMemoryRange) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkFlushMappedMemoryRanges.unwrap())(dev, n, ranges);
    if let Some(tw) = tw {
        for i in 0..n as usize {
            sync_mapped(tw, Some((*ranges.add(i)).memory.as_raw()));
        }
    }
    r
}

/// Give a twin resource its own memory; returns the mapped pointer when host-visible.
unsafe fn twin_memory(tw: &Twin, req: vk::MemoryRequirements, host_visible: bool, device_address: bool) -> Option<(vk::DeviceMemory, *mut u8)> {
    let st = state(tw);
    let want = if host_visible {
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
    } else {
        vk::MemoryPropertyFlags::DEVICE_LOCAL
    };
    let ty = find_type(&st.mem_props, req.memory_type_bits, want).or_else(|| find_type(&st.mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::empty()))?;
    let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut info = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
    if device_address && st.has_bda {
        info = info.push_next(&mut flags);
    }
    let mut mem = vk::DeviceMemory::null();
    if (tw.fns.vkAllocateMemory.unwrap())(tw.device, &info, std::ptr::null(), &mut mem) != vk::Result::SUCCESS {
        note_mismatch("vkAllocateMemory (twin resource)", vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        return None;
    }
    let mut ptr: *mut c_void = std::ptr::null_mut();
    if st.mem_props.memory_types[ty as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
        (tw.fns.vkMapMemory.unwrap())(tw.device, mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty(), &mut ptr);
    }
    Some((mem, ptr as *mut u8))
}

unsafe fn bind_buffer_twin(tw: &Twin, buf: vk::Buffer, mem: vk::DeviceMemory, off: u64, a_size: u64) {
    let tb = tw.map.lock().unwrap().get(buf);
    if tb.as_raw() == 0 {
        return;
    }
    let mut req = vk::MemoryRequirements::default();
    (tw.fns.vkGetBufferMemoryRequirements.unwrap())(tw.device, tb, &mut req);
    let host_visible = state(tw).mems.lock().unwrap().get(&mem.as_raw()).is_some_and(|m| m.host_visible);
    if let Some((bm, ptr)) = twin_memory(tw, req, host_visible, true) {
        (tw.fns.vkBindBufferMemory.unwrap())(tw.device, tb, bm, 0);
        if host_visible && !ptr.is_null() {
            if let Some(m) = state(tw).mems.lock().unwrap().get_mut(&mem.as_raw()) {
                m.bound.push((off, a_size, ptr));
            }
        }
    }
}

unsafe fn bind_image_twin(tw: &Twin, img: vk::Image) {
    let ti = tw.map.lock().unwrap().get(img);
    if ti.as_raw() == 0 {
        return;
    }
    let mut req = vk::MemoryRequirements::default();
    (tw.fns.vkGetImageMemoryRequirements.unwrap())(tw.device, ti, &mut req);
    if let Some((bm, _)) = twin_memory(tw, req, false, false) {
        (tw.fns.vkBindImageMemory.unwrap())(tw.device, ti, bm, 0);
    }
}

unsafe fn game_buffer_size(a: &DeviceFns, dev: vk::Device, buf: vk::Buffer) -> u64 {
    let mut req = vk::MemoryRequirements::default();
    (a.vkGetBufferMemoryRequirements.unwrap())(dev, buf, &mut req);
    req.size
}

pub unsafe extern "system" fn bind_buffer_memory(dev: vk::Device, buf: vk::Buffer, mem: vk::DeviceMemory, off: u64) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkBindBufferMemory.unwrap())(dev, buf, mem, off);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        bind_buffer_twin(tw, buf, mem, off, game_buffer_size(a, dev, buf));
    }
    r
}

pub unsafe extern "system" fn bind_image_memory(dev: vk::Device, img: vk::Image, mem: vk::DeviceMemory, off: u64) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkBindImageMemory.unwrap())(dev, img, mem, off);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        bind_image_twin(tw, img);
    }
    r
}

pub unsafe extern "system" fn bind_buffer_memory2(dev: vk::Device, n: u32, infos: *const vk::BindBufferMemoryInfo) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkBindBufferMemory2.unwrap())(dev, n, infos);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        for i in 0..n as usize {
            let b = &*infos.add(i);
            bind_buffer_twin(tw, b.buffer, b.memory, b.memory_offset, game_buffer_size(a, dev, b.buffer));
        }
    }
    r
}

pub unsafe extern "system" fn bind_image_memory2(dev: vk::Device, n: u32, infos: *const vk::BindImageMemoryInfo) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkBindImageMemory2.unwrap())(dev, n, infos);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        for i in 0..n as usize {
            bind_image_twin(tw, (*infos.add(i)).image);
        }
    }
    r
}

// ---- Submission ----------------------------------------------------------------

unsafe fn submit_twin(tw: &Twin, cbs: Vec<vk::CommandBuffer>) {
    sync_mapped(tw, None);
    let tl: Vec<vk::CommandBuffer> = cbs.into_iter().filter_map(|c| twin_cb(tw, c)).collect();
    if tl.is_empty() {
        return;
    }
    let si = vk::SubmitInfo::default().command_buffers(&tl);
    let r = (tw.fns.vkQueueSubmit.unwrap())(tw.queue_b, 1, &si, vk::Fence::null());
    if r != vk::Result::SUCCESS {
        note_mismatch("vkQueueSubmit", r);
    }
}

pub unsafe extern "system" fn queue_submit(q: vk::Queue, n: u32, submits: *const vk::SubmitInfo, fence: vk::Fence) -> vk::Result {
    let (a, tw) = ctx!(q);
    if let Some(tw) = tw {
        let mut cbs = Vec::new();
        for i in 0..n as usize {
            let s = &*submits.add(i);
            for j in 0..s.command_buffer_count as usize {
                cbs.push(*s.p_command_buffers.add(j));
            }
        }
        submit_twin(tw, cbs);
    }
    (a.vkQueueSubmit.unwrap())(q, n, submits, fence)
}

pub unsafe extern "system" fn queue_submit2(q: vk::Queue, n: u32, submits: *const vk::SubmitInfo2, fence: vk::Fence) -> vk::Result {
    let (a, tw) = ctx!(q);
    if let Some(tw) = tw {
        let mut cbs = Vec::new();
        for i in 0..n as usize {
            let s = &*submits.add(i);
            for j in 0..s.command_buffer_info_count as usize {
                cbs.push((*s.p_command_buffer_infos.add(j)).command_buffer);
            }
        }
        submit_twin(tw, cbs);
    }
    let f = a.vkQueueSubmit2.unwrap();
    f(q, n, submits, fence)
}

pub unsafe extern "system" fn queue_wait_idle(q: vk::Queue) -> vk::Result {
    let (a, tw) = ctx!(q);
    if let Some(tw) = tw {
        (tw.fns.vkQueueWaitIdle.unwrap())(tw.queue_b);
    }
    (a.vkQueueWaitIdle.unwrap())(q)
}

pub unsafe extern "system" fn device_wait_idle(dev: vk::Device) -> vk::Result {
    let (a, tw) = ctx!(dev);
    if let Some(tw) = tw {
        (tw.fns.vkDeviceWaitIdle.unwrap())(tw.device);
    }
    (a.vkDeviceWaitIdle.unwrap())(dev)
}

/// After the game presents: keep the twin in step (stage 1: wait for it).
pub unsafe fn after_present(tw: &Twin) -> u64 {
    (tw.fns.vkQueueWaitIdle.unwrap())(tw.queue_b);
    state(tw).frames.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

// ---- Swapchain stand-ins ---------------------------------------------------------

pub fn note_swapchain(tw: &Twin, format: vk::Format, extent: vk::Extent2D, usage: vk::ImageUsageFlags) {
    *state(tw).swap_format.lock().unwrap() = (format, extent, usage);
}

/// The twin has no swapchain: each swapchain image gets an ordinary image
/// of the same format and size, so the game's commands have a target there.
pub unsafe fn swapchain_images(tw: &Twin, images: &[vk::Image]) {
    let (format, extent, usage) = *state(tw).swap_format.lock().unwrap();
    for &img in images {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::COLOR_ATTACHMENT)
            // Games view swapchain images as sRGB and UNORM (mutable-format swapchains).
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let mut ti = vk::Image::null();
        if (tw.fns.vkCreateImage.unwrap())(tw.device, &info, std::ptr::null(), &mut ti) == vk::Result::SUCCESS {
            tw.map.lock().unwrap().put(img.as_raw(), ti.as_raw());
            bind_image_twin(tw, img);
        }
    }
}

/// Hooks of this file by command name (used when a twin is running).
pub fn special_lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    unsafe {
        let f: *const () = match name {
            b"vkGetDeviceQueue" => get_device_queue as *const (),
            b"vkGetDeviceQueue2" => get_device_queue2 as *const (),
            b"vkAllocateCommandBuffers" => allocate_command_buffers as *const (),
            b"vkFreeCommandBuffers" => free_command_buffers as *const (),
            b"vkBeginCommandBuffer" => begin_command_buffer as *const (),
            b"vkEndCommandBuffer" => end_command_buffer as *const (),
            b"vkResetCommandBuffer" => reset_command_buffer as *const (),
            b"vkCmdExecuteCommands" => cmd_execute_commands as *const (),
            b"vkAllocateMemory" => allocate_memory as *const (),
            b"vkFreeMemory" => free_memory as *const (),
            b"vkMapMemory" => map_memory as *const (),
            b"vkUnmapMemory" => unmap_memory as *const (),
            b"vkFlushMappedMemoryRanges" => flush_mapped as *const (),
            b"vkBindBufferMemory" => bind_buffer_memory as *const (),
            b"vkBindImageMemory" => bind_image_memory as *const (),
            b"vkBindBufferMemory2" | b"vkBindBufferMemory2KHR" => bind_buffer_memory2 as *const (),
            b"vkBindImageMemory2" | b"vkBindImageMemory2KHR" => bind_image_memory2 as *const (),
            b"vkQueueSubmit" => queue_submit as *const (),
            b"vkQueueSubmit2" | b"vkQueueSubmit2KHR" => queue_submit2 as *const (),
            b"vkQueueWaitIdle" => queue_wait_idle as *const (),
            b"vkDeviceWaitIdle" => device_wait_idle as *const (),
            b"vkCreateDescriptorUpdateTemplate" | b"vkCreateDescriptorUpdateTemplateKHR" => create_update_template as *const (),
            b"vkCreateDescriptorPool" => create_descriptor_pool as *const (),
            b"vkUpdateDescriptorSetWithTemplate" | b"vkUpdateDescriptorSetWithTemplateKHR" => update_with_template as *const (),
            b"vkCmdPushDescriptorSetWithTemplateKHR" | b"vkCmdPushDescriptorSetWithTemplate" => cmd_push_with_template as *const (),
            b"vkCmdPushDescriptorSetWithTemplate2KHR" | b"vkCmdPushDescriptorSetWithTemplate2" => cmd_push_with_template2 as *const (),
            _ => return None,
        };
        Some(std::mem::transmute::<*const (), unsafe extern "system" fn()>(f))
    }
}

// ===========================================================================
// The second GPU, seen before the game creates its device: "the one GPU" the
// game is shown offers only what both GPUs support.
// ===========================================================================

pub struct Probe {
    _entry: ash::Entry,
    pub instance: ash::Instance,
    pub pd: vk::PhysicalDevice,
    pub name: String,
    pub exts: Vec<String>,
}

/// The twin's own instance and GPU (created once; all layers disabled so
/// Unison does not load into itself). `which`: "igpu" or "same".
pub fn probe(game_gpu_name: &str, which: &str) -> Option<&'static Probe> {
    static P: OnceLock<Option<Probe>> = OnceLock::new();
    P.get_or_init(|| unsafe {
        let entry = ash::Entry::load().ok()?;
        let saved_layers = std::env::var_os("VK_INSTANCE_LAYERS");
        std::env::remove_var("VK_INSTANCE_LAYERS");
        // No implicit layers and never Unison itself; Khronos validation on
        // request (UNISON_TWIN_VALIDATE=1 or "validate": true in settings).
        std::env::set_var("VK_LOADER_LAYERS_DISABLE", "~implicit~,VK_LAYER_UNISON_split");
        let validate = crate::twin_validate();
        let layers = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
        // Surface extensions: the game's swapchain-related device extensions
        // depend on them, even though the twin never presents.
        let mut exts: Vec<*const c_char> = vec![c"VK_KHR_surface".as_ptr(), c"VK_KHR_win32_surface".as_ptr(), c"VK_KHR_get_surface_capabilities2".as_ptr()];
        let available: Vec<String> = entry
            .enumerate_instance_extension_properties(None)
            .unwrap_or_default()
            .iter()
            .filter_map(|e| e.extension_name_as_c_str().ok().map(|c| c.to_string_lossy().into_owned()))
            .collect();
        exts.retain(|&e| available.iter().any(|a| a.as_bytes() == CStr::from_ptr(e).to_bytes()));
        if validate {
            exts.push(c"VK_EXT_debug_utils".as_ptr());
        }
        let app_info = vk::ApplicationInfo::default().application_name(c"unison-twin").api_version(vk::make_api_version(0, 1, 3, 0));
        let mut ci = vk::InstanceCreateInfo::default().application_info(&app_info).enabled_extension_names(&exts);
        if validate {
            ci = ci.enabled_layer_names(&layers);
        }
        let inst = entry.create_instance(&ci, None);
        std::env::remove_var("VK_LOADER_LAYERS_DISABLE");
        if let Some(v) = saved_layers {
            std::env::set_var("VK_INSTANCE_LAYERS", v);
        }
        let instance = match inst {
            Ok(i) => i,
            Err(e) => {
                crate::log_line(format!("Second GPU instance failed: {e}"));
                return None;
            }
        };
        if validate {
            let du = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING)
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL)
                .pfn_user_callback(Some(validation_message));
            let _ = du.create_debug_utils_messenger(&info, None);
            crate::log_line("Twin validation on: twin-validation.log".into());
        }
        let pds = instance.enumerate_physical_devices().ok()?;
        let info = |pd: vk::PhysicalDevice| {
            let p = instance.get_physical_device_properties(pd);
            (p.device_type, p.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default())
        };
        let pd = pds.iter().copied().find(|&pd| {
            let (t, n) = info(pd);
            if which == "same" {
                n == game_gpu_name
            } else {
                t == vk::PhysicalDeviceType::INTEGRATED_GPU || (t != vk::PhysicalDeviceType::CPU && n != game_gpu_name)
            }
        })?;
        let name = info(pd).1;
        let exts = instance
            .enumerate_device_extension_properties(pd)
            .ok()?
            .iter()
            .filter_map(|e| e.extension_name_as_c_str().ok().map(|c| c.to_string_lossy().into_owned()))
            .collect();
        crate::log_line(format!("Second GPU found: {name}"));
        Some(Probe { _entry: entry, instance, pd, name, exts })
    })
    .as_ref()
}

/// AND every feature flag in the game's VkPhysicalDeviceFeatures2 chain
/// (already filled for the game's GPU) with the second GPU's.
pub unsafe fn and_features2(p: &Probe, feats: *mut vk::PhysicalDeviceFeatures2) {
    let map = Map::default();
    let mut ar = Arena::default();
    // Same chain for the second GPU (copies; unknown structs are dropped).
    let mut b: vk::PhysicalDeviceFeatures2 = *feats;
    b.p_next = crate::gen::translate::tr_chain(&map, &mut ar, (*feats).p_next as *const c_void) as *mut c_void;
    p.instance.get_physical_device_features2(p.pd, &mut b);
    and_bools(feats as *mut u8, &b as *const _ as *const u8, std::mem::size_of::<vk::PhysicalDeviceFeatures2>());
    let mut a = (*feats).p_next as *mut vk::BaseOutStructure<'static>;
    while !a.is_null() {
        let mut q = b.p_next as *const vk::BaseOutStructure<'static>;
        while !q.is_null() && (*q).s_type != (*a).s_type {
            q = (*q).p_next;
        }
        let size = crate::gen::translate::struct_size((*a).s_type);
        if !q.is_null() && size > 16 {
            and_bools(a as *mut u8, q as *const u8, size);
        }
        a = (*a).p_next;
    }
}

/// AND the 32-bit words after the 16-byte header (sType, pNext) of two
/// feature structs of the same type: every field there is a VkBool32.
unsafe fn and_bools(a: *mut u8, b: *const u8, size: usize) {
    let mut off = 16;
    while off + 4 <= size {
        let pa = a.add(off) as *mut u32;
        let pb = b.add(off) as *const u32;
        if *pb == 0 {
            *pa = 0;
        }
        off += 4;
    }
}

pub unsafe fn and_features(p: &Probe, feats: *mut vk::PhysicalDeviceFeatures) {
    let b = p.instance.get_physical_device_features(p.pd);
    let n = std::mem::size_of::<vk::PhysicalDeviceFeatures>() / 4;
    let pa = feats as *mut u32;
    let pb = &b as *const _ as *const u32;
    for i in 0..n {
        if *pb.add(i) == 0 {
            *pa.add(i) = 0;
        }
    }
}

/// Keep only format capabilities both GPUs have.
pub unsafe fn and_format(p: &Probe, format: vk::Format, props: *mut vk::FormatProperties) {
    let b = p.instance.get_physical_device_format_properties(p.pd, format);
    (*props).linear_tiling_features &= b.linear_tiling_features;
    (*props).optimal_tiling_features &= b.optimal_tiling_features;
    (*props).buffer_features &= b.buffer_features;
}


/// Khronos validation messages about the twin: written to
/// twin-validation.log next to the live status (first 2000).
unsafe extern "system" fn validation_message(
    sev: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 2000 {
        return vk::FALSE;
    }
    let msg = if data.is_null() || (*data).p_message.is_null() { String::new() } else { CStr::from_ptr((*data).p_message).to_string_lossy().into_owned() };
    let path = std::env::var_os("UNISON_LIVE").map(std::path::PathBuf::from).map(|p| p.with_file_name("twin-validation.log"));
    if let Some(path) = path {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "[{:?}] {}", sev, msg);
        }
    }
    vk::FALSE
}

/// FormatProperties2 (+ FormatProperties3 in its chain): keep only what both GPUs have.
pub unsafe fn and_format2(p: &Probe, format: vk::Format, out: *mut vk::FormatProperties2) {
    let mut b3 = vk::FormatProperties3::default();
    let mut b = vk::FormatProperties2::default().push_next(&mut b3);
    p.instance.get_physical_device_format_properties2(p.pd, format, &mut b);
    (*out).format_properties.linear_tiling_features &= b.format_properties.linear_tiling_features;
    (*out).format_properties.optimal_tiling_features &= b.format_properties.optimal_tiling_features;
    (*out).format_properties.buffer_features &= b.format_properties.buffer_features;
    let mut q = (*out).p_next as *mut vk::BaseOutStructure<'static>;
    while !q.is_null() {
        if (*q).s_type == vk::StructureType::FORMAT_PROPERTIES_3 {
            let a3 = q as *mut vk::FormatProperties3;
            (*a3).linear_tiling_features &= b3.linear_tiling_features;
            (*a3).optimal_tiling_features &= b3.optimal_tiling_features;
            (*a3).buffer_features &= b3.buffer_features;
        }
        q = (*q).p_next;
    }
}

/// Whether the second GPU can make an image with these parameters.
pub unsafe fn image_format_ok(p: &Probe, info: &vk::PhysicalDeviceImageFormatInfo2) -> vk::Result {
    let mut plain = *info;
    plain.p_next = std::ptr::null();
    let mut props = vk::ImageFormatProperties2::default();
    match p.instance.get_physical_device_image_format_properties2(p.pd, &plain, &mut props) {
        Ok(()) => vk::Result::SUCCESS,
        Err(e) => e,
    }
}

// ===========================================================================
// Descriptor update templates: pData is raw memory laid out by the template,
// holding the game GPU's handles. Each template's entries are recorded at
// creation so the data can be rebuilt with twin handles on every update.
// ===========================================================================

fn templates() -> &'static Mutex<HashMap<u64, Vec<vk::DescriptorUpdateTemplateEntry>>> {
    static T: OnceLock<Mutex<HashMap<u64, Vec<vk::DescriptorUpdateTemplateEntry>>>> = OnceLock::new();
    T.get_or_init(Default::default)
}

pub unsafe extern "system" fn create_update_template(
    dev: vk::Device,
    info: *const vk::DescriptorUpdateTemplateCreateInfo,
    alloc: *const vk::AllocationCallbacks,
    out: *mut vk::DescriptorUpdateTemplate,
) -> vk::Result {
    let r = crate::gen::hooks::hook_vkCreateDescriptorUpdateTemplate(dev, info, alloc, out);
    if r == vk::Result::SUCCESS && (*info).descriptor_update_entry_count > 0 {
        let e = std::slice::from_raw_parts((*info).p_descriptor_update_entries, (*info).descriptor_update_entry_count as usize).to_vec();
        templates().lock().unwrap().insert((*out).as_raw(), e);
    }
    r
}

/// Size in bytes of one element of pData for this descriptor type.
fn element_size(t: vk::DescriptorType) -> usize {
    match t {
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER | vk::DescriptorType::ACCELERATION_STRUCTURE_KHR => 8,
        vk::DescriptorType::INLINE_UNIFORM_BLOCK => 1,
        _ => 24, // DescriptorImageInfo and DescriptorBufferInfo
    }
}

/// pData rebuilt with twin handles (None: unknown template).
unsafe fn translate_template_data(map: &Map, template: vk::DescriptorUpdateTemplate, data: *const c_void) -> Option<Vec<u64>> {
    let t = templates().lock().unwrap();
    let entries = t.get(&template.as_raw())?;
    let mut size = 0usize;
    for e in entries {
        if e.descriptor_count == 0 {
            continue;
        }
        let el = element_size(e.descriptor_type);
        let end = if e.descriptor_type == vk::DescriptorType::INLINE_UNIFORM_BLOCK {
            e.offset + e.descriptor_count as usize
        } else {
            e.offset + (e.descriptor_count as usize - 1) * e.stride + el
        };
        size = size.max(end);
    }
    // u64 storage keeps the copy 8-byte aligned like the game's data.
    let mut out = vec![0u64; size.div_ceil(8)];
    let dst = out.as_mut_ptr() as *mut u8;
    std::ptr::copy_nonoverlapping(data as *const u8, dst, size);
    let h = |p: *mut u8| {
        let v = (p as *mut u64).read_unaligned();
        if v != 0 {
            (p as *mut u64).write_unaligned(map.get_raw(v));
        }
    };
    for e in entries {
        if e.descriptor_type == vk::DescriptorType::INLINE_UNIFORM_BLOCK {
            continue;
        }
        for i in 0..e.descriptor_count as usize {
            let p = dst.add(e.offset + i * e.stride);
            match e.descriptor_type {
                vk::DescriptorType::SAMPLER
                | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                | vk::DescriptorType::SAMPLED_IMAGE
                | vk::DescriptorType::STORAGE_IMAGE
                | vk::DescriptorType::INPUT_ATTACHMENT => {
                    h(p); // sampler
                    h(p.add(8)); // image view
                }
                _ => h(p), // buffer, buffer view or acceleration structure
            }
        }
    }
    Some(out)
}

pub unsafe extern "system" fn update_with_template(dev: vk::Device, set: vk::DescriptorSet, template: vk::DescriptorUpdateTemplate, data: *const c_void) {
    let (a, tw) = ctx!(dev);
    (a.vkUpdateDescriptorSetWithTemplate.unwrap())(dev, set, template, data);
    let Some(tw) = tw else { return };
    let map = tw.map.lock().unwrap();
    let (tset, ttpl) = (map.get(set), map.get(template));
    if tset.as_raw() == 0 || ttpl.as_raw() == 0 {
        drop(map);
        note_skip("vkUpdateDescriptorSetWithTemplate");
        return;
    }
    if let Some(d) = translate_template_data(&map, template, data) {
        drop(map);
        (tw.fns.vkUpdateDescriptorSetWithTemplate.unwrap())(tw.device, tset, ttpl, d.as_ptr() as *const c_void);
    }
}

pub unsafe extern "system" fn cmd_push_with_template(cb: vk::CommandBuffer, template: vk::DescriptorUpdateTemplate, layout: vk::PipelineLayout, set: u32, data: *const c_void) {
    let (a, tw) = ctx!(cb);
    (a.vkCmdPushDescriptorSetWithTemplateKHR.unwrap())(cb, template, layout, set, data);
    let Some(tw) = tw else { return };
    let Some(tb) = twin_cb(tw, cb) else { return };
    let map = tw.map.lock().unwrap();
    let (ttpl, tlay) = (map.get(template), map.get(layout));
    if ttpl.as_raw() == 0 || tlay.as_raw() == 0 {
        drop(map);
        note_skip("vkCmdPushDescriptorSetWithTemplateKHR");
        return;
    }
    if let Some(d) = translate_template_data(&map, template, data) {
        drop(map);
        (tw.fns.vkCmdPushDescriptorSetWithTemplateKHR.unwrap())(tb, ttpl, tlay, set, d.as_ptr() as *const c_void);
    }
}

pub unsafe extern "system" fn cmd_push_with_template2(cb: vk::CommandBuffer, info: *const vk::PushDescriptorSetWithTemplateInfoKHR) {
    let (a, tw) = ctx!(cb);
    (a.vkCmdPushDescriptorSetWithTemplate2KHR.unwrap())(cb, info);
    let Some(tw) = tw else { return };
    let Some(tb) = twin_cb(tw, cb) else { return };
    let i = &*info;
    let map = tw.map.lock().unwrap();
    let (ttpl, tlay) = (map.get(i.descriptor_update_template), map.get(i.layout));
    if ttpl.as_raw() == 0 || tlay.as_raw() == 0 {
        drop(map);
        note_skip("vkCmdPushDescriptorSetWithTemplate2KHR");
        return;
    }
    if let Some(d) = translate_template_data(&map, i.descriptor_update_template, i.p_data) {
        drop(map);
        let mut c = *i;
        c.p_next = std::ptr::null();
        c.descriptor_update_template = ttpl;
        c.layout = tlay;
        c.p_data = d.as_ptr() as *const c_void;
        (tw.fns.vkCmdPushDescriptorSetWithTemplate2KHR.unwrap())(tb, &c);
    }
}


/// Descriptor pools: drivers may fragment a pool differently, so a pool the
/// game's GPU fills exactly can run out on the twin. The twin's pool gets
/// headroom (POOL_HEADROOM times every count).
const POOL_HEADROOM: u32 = 2;

pub unsafe extern "system" fn create_descriptor_pool(
    dev: vk::Device,
    info: *const vk::DescriptorPoolCreateInfo,
    alloc: *const vk::AllocationCallbacks,
    out: *mut vk::DescriptorPool,
) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkCreateDescriptorPool.unwrap())(dev, info, alloc, out);
    let Some(tw) = tw else { return r };
    if r != vk::Result::SUCCESS {
        return r;
    }
    let mut c = *info;
    let sizes: Vec<vk::DescriptorPoolSize> = std::slice::from_raw_parts(c.p_pool_sizes, c.pool_size_count as usize)
        .iter()
        .map(|s| vk::DescriptorPoolSize { ty: s.ty, descriptor_count: s.descriptor_count.saturating_mul(POOL_HEADROOM) })
        .collect();
    c.max_sets = c.max_sets.saturating_mul(POOL_HEADROOM);
    c.p_pool_sizes = sizes.as_ptr();
    let mut map = tw.map.lock().unwrap();
    let mut ar = Arena::default();
    c.p_next = crate::gen::translate::tr_chain(&map, &mut ar, c.p_next);
    let mut tp = vk::DescriptorPool::null();
    let rb = (tw.fns.vkCreateDescriptorPool.unwrap())(tw.device, &c, std::ptr::null(), &mut tp);
    if rb != vk::Result::SUCCESS {
        note_mismatch("vkCreateDescriptorPool", rb);
    }
    map.put((*out).as_raw(), tp.as_raw());
    r
}
