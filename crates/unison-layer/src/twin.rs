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

/// Hasher for handle values (pointers or ids): one multiply and shift
/// instead of SipHash. The hot maps are looked up ~10,000 times a frame.
#[derive(Default, Clone, Copy)]
pub struct HandleHasher(u64);
impl std::hash::Hasher for HandleHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    #[inline]
    fn write_u64(&mut self, x: u64) {
        let h = (x ^ (x >> 29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    #[inline]
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64)
    }
}
pub type FastMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<HandleHasher>>;
use std::sync::{Mutex, OnceLock, RwLock};

/// Game GPU handle -> twin GPU handle (raw values).
#[derive(Default)]
pub struct Map {
    /// The twin runs everything on one queue family.
    pub qf_b: u32,
    /// Lookups of a non-null game handle that has no twin counterpart since
    /// the last clear_missing(): a twin call with such a handle is skipped.
    /// (kept per thread, see MISSING: several replay workers read the map
    /// at once)
    _missing: (),
    handles: FastMap<u64, u64>,
    /// Dispatchable objects (command buffers, queues): game pointer -> twin pointer.
    dispatch: FastMap<u64, u64>,
    /// Identity map: every handle maps to itself. The generated translators
    /// run with it become deep copiers (async replay copies a command's
    /// data on the game's thread, translates it later on the worker).
    identity: bool,
}

thread_local! {
    /// Lookups without a twin counterpart since this thread's last clear_missing().
    static MISSING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// The twin's handle map: many readers (command translation, also on the
/// replay workers at once), one writer (creates and destroys). `lock()` is
/// the writer, `read()` the reader.
#[derive(Default)]
pub struct MapLock(std::sync::RwLock<Map>);
impl MapLock {
    pub fn new(m: Map) -> MapLock {
        MapLock(std::sync::RwLock::new(m))
    }
    pub fn lock(&self) -> std::sync::LockResult<std::sync::RwLockWriteGuard<'_, Map>> {
        self.0.write()
    }
    pub fn read(&self) -> std::sync::LockResult<std::sync::RwLockReadGuard<'_, Map>> {
        self.0.read()
    }
}

impl Map {
    pub fn identity() -> Map {
        Map {
            identity: true,
            ..Default::default()
        }
    }
    /// Copying pass: translators also deep-copy data that needs no translation.
    #[inline]
    pub fn deep(&self) -> bool {
        self.identity
    }
    pub fn get<H: Handle + Copy>(&self, h: H) -> H {
        let raw = h.as_raw();
        if raw == 0 {
            return h;
        }
        H::from_raw(self.get_raw(raw))
    }
    /// Like get_raw, without counting a miss.
    pub fn get_raw_quiet(&self, raw: u64) -> u64 {
        if raw == 0 || self.identity {
            return raw;
        }
        if raw == 0 {
            0
        } else {
            self.handles.get(&raw).copied().unwrap_or(0)
        }
    }
    pub fn clear_missing(&self) {
        MISSING.with(|m| m.set(0));
    }
    pub fn missing(&self) -> u32 {
        MISSING.with(|m| m.get())
    }
    /// Twin handle for a raw game handle (0 when it has none).
    pub fn get_raw(&self, raw: u64) -> u64 {
        if raw == 0 || self.identity {
            return raw;
        }
        match self.handles.get(&raw) {
            Some(&v) => v,
            None => {
                MISSING.with(|m| m.set(m.get() + 1));
                0
            }
        }
    }
    /// Queue family index on the twin (special values are kept).
    pub fn qf(&self, f: u32) -> u32 {
        if self.identity
            || f == vk::QUEUE_FAMILY_IGNORED
            || f == vk::QUEUE_FAMILY_EXTERNAL
            || f == vk::QUEUE_FAMILY_FOREIGN_EXT
        {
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
        if self.identity {
            return game;
        }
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

/// Scratch memory for translated copies; lives for one hooked call (or, in
/// async replay, until the worker ran the command). Bump allocation in 4 KB
/// chunks; each thread keeps a few freed chunks for reuse, so a typical
/// command allocates nothing from the heap.
#[derive(Default)]
pub struct Arena {
    first: Option<Box<[u64]>>,
    more: Vec<Box<[u64]>>,
    /// Words used in the newest chunk.
    used: usize,
}

const CHUNK_WORDS: usize = 512;

thread_local! {
    static CHUNKS: std::cell::RefCell<Vec<Box<[u64]>>> = const { std::cell::RefCell::new(Vec::new()) };
}

impl Drop for Arena {
    fn drop(&mut self) {
        let mut give = |b: Box<[u64]>| {
            if b.len() == CHUNK_WORDS {
                let _ = CHUNKS.try_with(|c| {
                    let mut c = c.borrow_mut();
                    if c.len() < 64 {
                        c.push(b);
                    }
                });
            }
        };
        if let Some(b) = self.first.take() {
            give(b);
        }
        for b in self.more.drain(..) {
            give(b);
        }
    }
}

impl Arena {
    fn alloc_bytes(&mut self, bytes: usize) -> *mut u8 {
        let words = bytes.div_ceil(8).max(1);
        let newest = self.more.last_mut().or(self.first.as_mut());
        if let Some(b) = newest {
            if b.len() - self.used >= words {
                let p = unsafe { b.as_mut_ptr().add(self.used) } as *mut u8;
                self.used += words;
                return p;
            }
        }
        let mut b = if words <= CHUNK_WORDS {
            CHUNKS
                .try_with(|c| c.borrow_mut().pop())
                .ok()
                .flatten()
                .unwrap_or_else(|| vec![0u64; CHUNK_WORDS].into_boxed_slice())
        } else {
            vec![0u64; words].into_boxed_slice()
        };
        let p = b.as_mut_ptr() as *mut u8;
        if self.first.is_none() {
            self.first = Some(b);
        } else {
            self.more.push(b);
        }
        self.used = words;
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
    pub unsafe fn map_handles<H: Handle + Copy>(
        &mut self,
        src: *const H,
        n: usize,
        map: &Map,
    ) -> *const H {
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
    pub map: MapLock,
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

fn contexts() -> &'static RwLock<FastMap<usize, &'static DeviceCtx>> {
    static C: OnceLock<RwLock<FastMap<usize, &'static DeviceCtx>>> = OnceLock::new();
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
        crate::log_line(format!(
            "Twin GPU: {call} not repeated (handle without twin counterpart)"
        ));
    }
}

/// The twin's device was lost: from then on nothing waits for it and the
/// split is off; the game runs on its own GPU.
pub static LOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn lost() -> bool {
    LOST.load(std::sync::atomic::Ordering::Relaxed)
}

/// The twin returned an error where the game's GPU succeeded.
pub fn note_mismatch(call: &str, r: vk::Result) {
    if r == vk::Result::ERROR_DEVICE_LOST && !LOST.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        crate::log_line(format!(
            "Twin GPU: device lost at {call}; the game continues on its own GPU (split off)"
        ));
        unsafe { report_fault() };
    }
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
    /// Resources bound into host-visible memory: (offset, size, twin
    /// mapping), sorted by offset.
    pub bound: Vec<(u64, u64, *mut u8)>,
    /// Largest bound size (bounds the backwards search in `bound`).
    pub max_bound: u64,
    /// Host-cached memory (readback): mapped straight through.
    pub cached: bool,
    /// Write-watched shadow of the whole allocation that the game writes
    /// instead of the driver's mapping (write-combined memory only).
    pub shadow: *mut u8,
    /// Shared host memory: the RAM block both GPUs imported (null if not).
    pub host: *mut u8,
    /// The twin's import of `host`.
    pub twin_mem: vk::DeviceMemory,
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
    /// Both devices import host allocations (shared host memory is on).
    pub host_import: bool,
    /// The twin's memory is system RAM (it may read shadows in place).
    pub integrated: bool,
    pub mems: Mutex<HashMap<u64, MemInfo>>,
    pub swap_format: Mutex<(vk::Format, vk::Extent2D, vk::ImageUsageFlags)>,
    pub frames: std::sync::atomic::AtomicU64,
}

fn states() -> &'static Mutex<HashMap<u64, &'static TwinState>> {
    static S: OnceLock<Mutex<HashMap<u64, &'static TwinState>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

pub fn state(tw: &Twin) -> &'static TwinState {
    *states()
        .lock()
        .unwrap()
        .get(&tw.device.as_raw())
        .expect("twin state")
}

fn find_type(
    p: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    want: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..p.memory_type_count)
        .find(|&i| bits & (1 << i) != 0 && p.memory_types[i as usize].property_flags.contains(want))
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
        (
            p.device_type,
            p.device_name_as_c_str()
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_default(),
        )
    };
    let (twin_type, name) = name_of(pd);

    // Extensions: the game's, where the twin supports them.
    let supported: Vec<String> = instance
        .enumerate_device_extension_properties(pd)
        .map_err(|e| e.to_string())?
        .iter()
        .filter_map(|e| {
            e.extension_name_as_c_str()
                .ok()
                .map(|c| c.to_string_lossy().into_owned())
        })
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
    // Fault reports on device loss (driver tells what faulted), if offered.
    let want_fault = supported.iter().any(|e| e == "VK_EXT_device_fault")
        && !exts
            .iter()
            .any(|&e| CStr::from_ptr(e).to_bytes() == b"VK_EXT_device_fault");
    if want_fault {
        exts.push(c"VK_EXT_device_fault".as_ptr());
    }
    let host_import =
        crate::shared_host() && supported.iter().any(|e| e == "VK_EXT_external_memory_host");
    if host_import
        && !exts
            .iter()
            .any(|&e| CStr::from_ptr(e).to_bytes() == b"VK_EXT_external_memory_host")
    {
        exts.push(c"VK_EXT_external_memory_host".as_ptr());
    }
    let mut fault_feat = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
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
                has_bda |= (*(p as *const vk::PhysicalDeviceVulkan12Features))
                    .buffer_device_address
                    == vk::TRUE;
            }
            if (*p).s_type == vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES {
                has_bda |= (*(p as *const vk::PhysicalDeviceBufferDeviceAddressFeatures))
                    .buffer_device_address
                    == vk::TRUE;
            }
            // Diagnostic: robust buffer/image access on the twin (out-of-range
            // reads and writes become harmless).
            if crate::twin_robust() {
                if (*p).s_type == vk::StructureType::PHYSICAL_DEVICE_FEATURES_2 {
                    (*(p as *mut vk::PhysicalDeviceFeatures2))
                        .features
                        .robust_buffer_access = vk::TRUE;
                }
                if (*p).s_type == vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES {
                    (*(p as *mut vk::PhysicalDeviceVulkan13Features)).robust_image_access =
                        vk::TRUE;
                }
            }
            prev = p;
        }
        p = next;
    }
    let family = instance
        .get_physical_device_queue_family_properties(pd)
        .iter()
        .position(|q| {
            q.queue_flags
                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
        })
        .ok_or("twin GPU has no graphics queue")? as u32;
    let prio = [1.0f32];
    let qi = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&prio)];
    let mut info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&qi)
        .enabled_extension_names(&exts);
    info.p_next = chain as *const c_void;
    if want_fault {
        fault_feat.p_next = chain as *mut c_void;
        info.p_next = &fault_feat as *const _ as *const c_void;
    }
    let mut base_features = if app.p_enabled_features.is_null() {
        None
    } else {
        Some(*app.p_enabled_features)
    };
    if crate::twin_robust() {
        if let Some(f) = base_features.as_mut() {
            f.robust_buffer_access = vk::TRUE;
        }
    }
    info.p_enabled_features = base_features
        .as_ref()
        .map(|f| f as *const _)
        .unwrap_or(std::ptr::null());
    let device = instance.create_device(pd, &info, None).map_err(|e| {
        format!(
            "twin device on {name}: {e}{}",
            if missing.is_empty() {
                String::new()
            } else {
                format!(" (missing extensions: {})", missing.join(", "))
            }
        )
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
        host_import,
        integrated: twin_type == vk::PhysicalDeviceType::INTEGRATED_GPU,
        mems: Mutex::new(HashMap::new()),
        swap_format: Mutex::new((
            vk::Format::B8G8R8A8_UNORM,
            vk::Extent2D::default(),
            vk::ImageUsageFlags::empty(),
        )),
        frames: Default::default(),
    }));
    states()
        .lock()
        .unwrap()
        .insert(device.handle().as_raw(), st);
    if !missing.is_empty() {
        crate::log_line(format!(
            "Twin on {name}: game extensions it lacks: {}",
            missing.join(", ")
        ));
    }
    crate::log_line(format!("Twin device created on {name}"));
    let map = Map {
        qf_b: family,
        ..Default::default()
    };
    LAST_TWIN.store(
        device.handle().as_raw(),
        std::sync::atomic::Ordering::Relaxed,
    );
    Ok(Twin {
        device: device.handle(),
        fns,
        queue_b,
        map: MapLock::new(map),
    })
}

// ---- Hand-written hooks (game GPU first, then the twin) -------------------

macro_rules! ctx {
    ($h:expr) => {
        context($h)
    };
}

pub unsafe extern "system" fn get_device_queue(
    dev: vk::Device,
    fam: u32,
    idx: u32,
    out: *mut vk::Queue,
) {
    let (a, tw) = ctx!(dev);
    (a.vkGetDeviceQueue.unwrap())(dev, fam, idx, out);
    crate::split::note_queue(*out, fam);
    if let Some(tw) = tw {
        tw.map
            .lock()
            .unwrap()
            .put_dispatch((*out).as_raw(), tw.queue_b.as_raw());
    }
}

pub unsafe extern "system" fn get_device_queue2(
    dev: vk::Device,
    info: *const vk::DeviceQueueInfo2,
    out: *mut vk::Queue,
) {
    let (a, tw) = ctx!(dev);
    (a.vkGetDeviceQueue2.unwrap())(dev, info, out);
    crate::split::note_queue(*out, (*info).queue_family_index);
    if let Some(tw) = tw {
        tw.map
            .lock()
            .unwrap()
            .put_dispatch((*out).as_raw(), tw.queue_b.as_raw());
    }
}

pub unsafe extern "system" fn allocate_command_buffers(
    dev: vk::Device,
    info: *const vk::CommandBufferAllocateInfo,
    out: *mut vk::CommandBuffer,
) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkAllocateCommandBuffers.unwrap())(dev, info, out);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        // The twin's pool may be in use by the replay worker (Vulkan wants
        // command pools externally synchronised).
        crate::replay::drain_at("allocate command buffers");
        crate::replay::invalidate_routes();
        let n = (*info).command_buffer_count as usize;
        let mut map = tw.map.lock().unwrap();
        let mut bi = *info;
        bi.command_pool = map.get(bi.command_pool);
        bi.p_next = std::ptr::null();
        let mut outs = vec![vk::CommandBuffer::null(); n];
        {
            let mut cp = cb_pool().lock().unwrap();
            for i in 0..n {
                cp.insert((*out.add(i)).as_raw(), (*info).command_pool.as_raw());
            }
        }
        if (tw.fns.vkAllocateCommandBuffers.unwrap())(tw.device, &bi, outs.as_mut_ptr())
            == vk::Result::SUCCESS
        {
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

pub unsafe extern "system" fn free_command_buffers(
    dev: vk::Device,
    pool: vk::CommandPool,
    n: u32,
    cbs: *const vk::CommandBuffer,
) {
    let (a, tw) = ctx!(dev);
    if let Some(tw) = tw {
        crate::replay::drain_at("free command buffers");
        crate::replay::invalidate_routes();
        let s = (0..n as usize)
            .map(|i| cb_serial(*cbs.add(i)))
            .max()
            .unwrap_or(0);
        wait_serial(tw, s, "command buffers freed");
        let mut map = tw.map.lock().unwrap();
        let tb: Vec<vk::CommandBuffer> = (0..n as usize)
            .map(|i| vk::CommandBuffer::from_raw(map.get_dispatch((*cbs.add(i)).as_raw())))
            .filter(|c| c.as_raw() != 0)
            .collect();
        if !tb.is_empty() {
            (tw.fns.vkFreeCommandBuffers.unwrap())(
                tw.device,
                map.get(pool),
                tb.len() as u32,
                tb.as_ptr(),
            );
        }
        for i in 0..n as usize {
            map.remove_dispatch((*cbs.add(i)).as_raw());
            crate::replay::forget((*cbs.add(i)).as_raw());
        }
    }
    (a.vkFreeCommandBuffers.unwrap())(dev, pool, n, cbs);
}

pub unsafe fn twin_cb(tw: &Twin, cb: vk::CommandBuffer) -> Option<vk::CommandBuffer> {
    let raw = tw.map.lock().unwrap().get_dispatch(cb.as_raw());
    (raw != 0).then(|| vk::CommandBuffer::from_raw(raw))
}

pub unsafe extern "system" fn begin_command_buffer(
    cb: vk::CommandBuffer,
    info: *const vk::CommandBufferBeginInfo,
) -> vk::Result {
    let (a, tw) = ctx!(cb);
    gpu_writes().lock().unwrap().remove(&cb.as_raw());
    crate::quad::cb_begin(cb);
    if let Some(tw) = tw {
        wait_serial(tw, cb_serial(cb), "command buffer begun again");
    }
    let r = (a.vkBeginCommandBuffer.unwrap())(cb, info);
    if !info.is_null()
        && (*info)
            .flags
            .contains(vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE)
        && !(*info).p_inheritance_info.is_null()
    {
        crate::split::secondary_begin(cb, (*(*info).p_inheritance_info).framebuffer.as_raw());
    }
    if let Some(tw) = tw {
        // Copied now (identity map), translated on the worker (async replay).
        let mut keep = Arena::default();
        let ci = if crate::replay::deferring() {
            crate::gen::translate::tr_VkCommandBufferBeginInfo(&Map::identity(), &mut keep, info)
        } else {
            info
        };
        crate::replay::run(cb, "begin command buffer", move || {
            let _keep = keep;
            if let Some(tb) = twin_cb(tw, cb) {
                let map = tw.map.lock().unwrap();
                let mut ar = Arena::default();
                let ti = crate::gen::translate::tr_VkCommandBufferBeginInfo(&map, &mut ar, ci);
                drop(map);
                (tw.fns.vkBeginCommandBuffer.unwrap())(tb, ti);
                crate::profile::cb_begin(tw, tb);
            }
        });
    }
    r
}

pub unsafe extern "system" fn end_command_buffer(cb: vk::CommandBuffer) -> vk::Result {
    let (a, tw) = ctx!(cb);
    let r = (a.vkEndCommandBuffer.unwrap())(cb);
    crate::split::secondary_end(cb);
    if let Some(tw) = tw {
        crate::replay::run(cb, "end command buffer", move || {
            if let Some(tb) = twin_cb(tw, cb) {
                crate::profile::cb_end(tw, tb);
                (tw.fns.vkEndCommandBuffer.unwrap())(tb);
            }
        });
        // The command buffer is complete: its batch goes to the worker now,
        // so a submit from another thread finds it sent.
        crate::replay::flush();
    }
    r
}

pub unsafe extern "system" fn reset_command_buffer(
    cb: vk::CommandBuffer,
    flags: vk::CommandBufferResetFlags,
) -> vk::Result {
    let (a, tw) = ctx!(cb);
    let r = (a.vkResetCommandBuffer.unwrap())(cb, flags);
    crate::quad::cb_begin(cb);
    if let Some(tw) = tw {
        wait_serial(tw, cb_serial(cb), "command buffer reset");
        crate::replay::run(cb, "reset command buffer", move || {
            if let Some(tb) = twin_cb(tw, cb) {
                (tw.fns.vkResetCommandBuffer.unwrap())(tb, flags);
            }
        });
    }
    r
}

pub unsafe extern "system" fn cmd_execute_commands(
    cb: vk::CommandBuffer,
    n: u32,
    cbs: *const vk::CommandBuffer,
) {
    let (a, tw) = ctx!(cb);
    // AFR (split lab): games that draw in secondary command buffers (STK's
    // 18 recording threads) run them inside the scene pass; the GPU that
    // does not own the frame does not run them.
    if !crate::afr::skip_game(cb.as_raw()) {
        (a.vkCmdExecuteCommands.unwrap())(cb, n, cbs);
    }
    if let Some(tw) = tw {
        if crate::afr::skip_twin(cb.as_raw()) {
            return;
        }
        let list: Vec<vk::CommandBuffer> = std::slice::from_raw_parts(cbs, n as usize).to_vec();
        // The secondaries may be recorded on other workers: they must be
        // complete first.
        if crate::replay::deferring() {
            crate::replay::drain_at("execute commands");
        }
        crate::replay::run(cb, "execute commands", move || {
            if let Some(tb) = twin_cb(tw, cb) {
                let tl: Vec<vk::CommandBuffer> =
                    list.iter().filter_map(|&c| twin_cb(tw, c)).collect();
                (tw.fns.vkCmdExecuteCommands.unwrap())(tb, tl.len() as u32, tl.as_ptr());
            }
        });
    }
}

// ---- Memory ----------------------------------------------------------------

pub static SHARED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SHARED_FALLBACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// pNext structs that rule out importing host memory instead.
unsafe fn plain_alloc(info: &vk::MemoryAllocateInfo) -> bool {
    let mut p = info.p_next as *const vk::BaseInStructure;
    while !p.is_null() {
        match (*p).s_type {
            vk::StructureType::MEMORY_ALLOCATE_FLAGS_INFO
            | vk::StructureType::MEMORY_PRIORITY_ALLOCATE_INFO_EXT => {}
            _ => return false,
        }
        p = (*p).p_next;
    }
    true
}

/// Shared host memory: one RAM block imported by both GPUs. Returns the
/// game's allocation result, or None to allocate the ordinary way.
unsafe fn allocate_shared(
    tw: &Twin,
    a: &DeviceFns,
    dev: vk::Device,
    info: &vk::MemoryAllocateInfo,
    alloc: *const vk::AllocationCallbacks,
    out: *mut vk::DeviceMemory,
) -> Option<(vk::Result, *mut u8, vk::DeviceMemory, u64)> {
    let st = state(tw);
    let ty = info.memory_type_index as usize;
    let flags = st.game_mem_props.memory_types[ty].property_flags;
    if !st.host_import
        || !crate::GAME_HOST_IMPORT.load(std::sync::atomic::Ordering::Relaxed)
        || !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        || flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        || !plain_alloc(info)
    {
        return None;
    }
    let size = info.allocation_size.div_ceil(65536) * 65536;
    // Like the driver's own mapping: write-combined unless the game asked
    // for cached memory (it reads that back). Cacheable RAM makes every GPU
    // read snoop the CPU caches (measured: twin ~20 ms/frame).
    let cached = flags.contains(vk::MemoryPropertyFlags::HOST_CACHED);
    let protect = if cached || std::env::var("UNISON_SHARED_WB").is_ok() {
        PAGE_READWRITE
    } else {
        PAGE_READWRITE | PAGE_WRITECOMBINE
    };
    let host = VirtualAlloc(
        std::ptr::null_mut(),
        size as usize,
        MEM_RESERVE | MEM_COMMIT,
        protect,
    );
    if host.is_null() {
        return None;
    }
    let ht = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
    let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    // Twin first: if it cannot import, nothing changes for the game.
    let mut tp = vk::MemoryHostPointerPropertiesEXT::default();
    if (tw.fns.vkGetMemoryHostPointerPropertiesEXT?)(tw.device, ht, host, &mut tp)
        != vk::Result::SUCCESS
    {
        VirtualFree(host, 0, MEM_RELEASE);
        return None;
    }
    // Uncached first: a GPU reads cached (snooped) system memory slowly
    // (measured: twin 20 ms/frame on HOST_CACHED vs the game's ~3 ms).
    let uncached = (0..st.mem_props.memory_type_count).find(|&i| {
        let f = st.mem_props.memory_types[i as usize].property_flags;
        tp.memory_type_bits & (1 << i) != 0
            && f.contains(coherent)
            && !f.contains(vk::MemoryPropertyFlags::HOST_CACHED)
    });
    let Some(tty) = uncached.or_else(|| find_type(&st.mem_props, tp.memory_type_bits, coherent))
    else {
        VirtualFree(host, 0, MEM_RELEASE);
        return None;
    };
    let mut timp = vk::ImportMemoryHostPointerInfoEXT::default()
        .handle_type(ht)
        .host_pointer(host);
    let mut tflags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut tai = vk::MemoryAllocateInfo::default()
        .allocation_size(size)
        .memory_type_index(tty)
        .push_next(&mut timp);
    if st.has_bda {
        tai = tai.push_next(&mut tflags);
    }
    let mut tmem = vk::DeviceMemory::null();
    if (tw.fns.vkAllocateMemory.unwrap())(tw.device, &tai, std::ptr::null(), &mut tmem)
        != vk::Result::SUCCESS
    {
        VirtualFree(host, 0, MEM_RELEASE);
        return None;
    }
    // The game: same block, the type it asked for if allowed.
    let mut gp = vk::MemoryHostPointerPropertiesEXT::default();
    let ok = a
        .vkGetMemoryHostPointerPropertiesEXT
        .is_some_and(|f| f(dev, ht, host, &mut gp) == vk::Result::SUCCESS);
    // Only where the game asked for system RAM anyway: moving its VRAM
    // (ReBAR) allocations to RAM made both GPUs ~7x slower (measured).
    let gty = (ok && gp.memory_type_bits & (1 << ty) != 0).then_some(ty as u32);
    let Some(gty) = gty else {
        (tw.fns.vkFreeMemory.unwrap())(tw.device, tmem, std::ptr::null());
        VirtualFree(host, 0, MEM_RELEASE);
        return None;
    };
    let mut gimp = vk::ImportMemoryHostPointerInfoEXT::default()
        .handle_type(ht)
        .host_pointer(host);
    gimp.p_next = info.p_next;
    let mut gai = *info;
    gai.allocation_size = size;
    gai.memory_type_index = gty;
    gai.p_next = &gimp as *const _ as *const c_void;
    let r = (a.vkAllocateMemory.unwrap())(dev, &gai, alloc, out);
    if r != vk::Result::SUCCESS {
        (tw.fns.vkFreeMemory.unwrap())(tw.device, tmem, std::ptr::null());
        VirtualFree(host, 0, MEM_RELEASE);
        return None;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::log_line(format!(
            "Shared host memory on: game type {ty} -> {gty}, twin type {tty}"
        ))
    });
    SHARED_BYTES.fetch_add(size, std::sync::atomic::Ordering::Relaxed);
    Some((r, host as *mut u8, tmem, size))
}

/// Integrated twin, VRAM-backed (ReBAR) game memory: the write-watched
/// shadow is created now and imported by the twin, which reads it in place
/// (its memory is system RAM anyway). Only the copy to the game's VRAM stays.
unsafe fn twin_reads_shadow(tw: &Twin, size: u64) -> Option<(*mut u8, vk::DeviceMemory)> {
    let st = state(tw);
    if !st.host_import || !st.integrated || std::env::var("UNISON_NO_SHADOW").is_ok() {
        return None;
    }
    let size = size.div_ceil(65536) * 65536;
    let p = VirtualAlloc(
        std::ptr::null_mut(),
        size as usize,
        MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
        PAGE_READWRITE,
    );
    if p.is_null() {
        return None;
    }
    let ht = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
    let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mut tp = vk::MemoryHostPointerPropertiesEXT::default();
    let ok = tw
        .fns
        .vkGetMemoryHostPointerPropertiesEXT
        .is_some_and(|f| f(tw.device, ht, p, &mut tp) == vk::Result::SUCCESS);
    let tty = ok
        .then(|| {
            (0..st.mem_props.memory_type_count)
                .find(|&i| {
                    let f = st.mem_props.memory_types[i as usize].property_flags;
                    tp.memory_type_bits & (1 << i) != 0
                        && f.contains(coherent)
                        && !f.contains(vk::MemoryPropertyFlags::HOST_CACHED)
                })
                .or_else(|| find_type(&st.mem_props, tp.memory_type_bits, coherent))
        })
        .flatten();
    let Some(tty) = tty else {
        VirtualFree(p, 0, MEM_RELEASE);
        return None;
    };
    let mut timp = vk::ImportMemoryHostPointerInfoEXT::default()
        .handle_type(ht)
        .host_pointer(p);
    let mut tflags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut tai = vk::MemoryAllocateInfo::default()
        .allocation_size(size)
        .memory_type_index(tty)
        .push_next(&mut timp);
    if st.has_bda {
        tai = tai.push_next(&mut tflags);
    }
    let mut tmem = vk::DeviceMemory::null();
    if (tw.fns.vkAllocateMemory.unwrap())(tw.device, &tai, std::ptr::null(), &mut tmem)
        != vk::Result::SUCCESS
    {
        VirtualFree(p, 0, MEM_RELEASE);
        return None;
    }
    ResetWriteWatch(p, size as usize);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| crate::log_line(format!("Shared shadows on: the twin reads the game's VRAM-backed mappings in place (type {tty})")));
    SHARED_BYTES.fetch_add(size, std::sync::atomic::Ordering::Relaxed);
    Some((p as *mut u8, tmem))
}

pub unsafe extern "system" fn allocate_memory(
    dev: vk::Device,
    info: *const vk::MemoryAllocateInfo,
    alloc: *const vk::AllocationCallbacks,
    out: *mut vk::DeviceMemory,
) -> vk::Result {
    let (a, tw) = ctx!(dev);
    if let Some(tw) = tw {
        if let Some((r, host, twin_mem, size)) = allocate_shared(tw, a, dev, &*info, alloc, out) {
            let st = state(tw);
            st.mems.lock().unwrap().insert(
                (*out).as_raw(),
                MemInfo {
                    size,
                    host_visible: true,
                    mapped: None,
                    bound: Vec::new(),
                    max_bound: 0,
                    cached: false,
                    shadow: std::ptr::null_mut(),
                    host,
                    twin_mem,
                },
            );
            return r;
        }
    }
    let r = (a.vkAllocateMemory.unwrap())(dev, info, alloc, out);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        let st = state(tw);
        let ty = (*info).memory_type_index as usize;
        let host_visible = st.game_mem_props.memory_types[ty]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let cached = st.game_mem_props.memory_types[ty]
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_CACHED);
        let (shadow, twin_mem) = if host_visible && !cached && plain_alloc(&*info) {
            twin_reads_shadow(tw, (*info).allocation_size)
                .unwrap_or((std::ptr::null_mut(), vk::DeviceMemory::null()))
        } else {
            (std::ptr::null_mut(), vk::DeviceMemory::null())
        };
        st.mems.lock().unwrap().insert(
            (*out).as_raw(),
            MemInfo {
                size: (*info).allocation_size,
                host_visible,
                mapped: None,
                bound: Vec::new(),
                max_bound: 0,
                cached,
                shadow,
                host: std::ptr::null_mut(),
                twin_mem,
            },
        );
    }
    r
}

pub unsafe extern "system" fn free_memory(
    dev: vk::Device,
    mem: vk::DeviceMemory,
    alloc: *const vk::AllocationCallbacks,
) {
    let (a, tw) = ctx!(dev);
    let mut release: *mut u8 = std::ptr::null_mut();
    if let Some(tw) = tw {
        if let Some(m) = state(tw).mems.lock().unwrap().remove(&mem.as_raw()) {
            if m.twin_mem.as_raw() != 0 {
                (tw.fns.vkFreeMemory.unwrap())(tw.device, m.twin_mem, std::ptr::null());
            }
            if !m.shadow.is_null() {
                VirtualFree(m.shadow as *mut c_void, 0, MEM_RELEASE);
            }
            if !m.host.is_null() {
                release = m.host;
            }
        }
    }
    (a.vkFreeMemory.unwrap())(dev, mem, alloc);
    // The RAM goes only after both imports of it are gone.
    if !release.is_null() {
        VirtualFree(release as *mut c_void, 0, MEM_RELEASE);
    }
}

pub unsafe extern "system" fn map_memory(
    dev: vk::Device,
    mem: vk::DeviceMemory,
    off: u64,
    size: u64,
    flags: vk::MemoryMapFlags,
    pp: *mut *mut c_void,
) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkMapMemory.unwrap())(dev, mem, off, size, flags, pp);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        shadow_map(tw, mem, off, pp);
    }
    r
}

pub unsafe extern "system" fn map_memory2(
    dev: vk::Device,
    info: *const vk::MemoryMapInfoKHR,
    pp: *mut *mut c_void,
) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkMapMemory2KHR.unwrap())(dev, info, pp);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        shadow_map(tw, (*info).memory, (*info).offset, pp);
    }
    r
}

pub unsafe extern "system" fn unmap_memory2(
    dev: vk::Device,
    info: *const vk::MemoryUnmapInfoKHR,
) -> vk::Result {
    let (a, tw) = ctx!(dev);
    if let Some(tw) = tw {
        let mem = (*info).memory;
        sync_mapped(tw, Some(mem.as_raw()));
        if let Some(m) = state(tw).mems.lock().unwrap().get_mut(&mem.as_raw()) {
            m.mapped = None;
        }
    }
    (a.vkUnmapMemory2KHR.unwrap())(dev, info)
}

// ---- Shadowed mappings ------------------------------------------------------
//
// Write-combined memory is fast for the CPU to write and very slow to read.
// The game gets a write-watched shadow in ordinary RAM instead; at each
// submit only the pages it wrote since the last one are copied, to the
// driver's real mapping and to the twin's copies. Nothing is read back from
// write-combined memory.

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_WRITE_WATCH: u32 = 0x20_0000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_WRITECOMBINE: u32 = 0x400;
const WRITE_WATCH_FLAG_RESET: u32 = 1;

#[link(name = "kernel32")]
extern "system" {
    fn VirtualAlloc(addr: *mut c_void, size: usize, ty: u32, protect: u32) -> *mut c_void;
    fn VirtualFree(addr: *mut c_void, size: usize, ty: u32) -> i32;
    fn GetWriteWatch(
        flags: u32,
        base: *mut c_void,
        size: usize,
        addrs: *mut *mut c_void,
        count: *mut usize,
        gran: *mut u32,
    ) -> u32;
    fn ResetWriteWatch(base: *mut c_void, size: usize) -> u32;
}

unsafe fn shadow_map(tw: &Twin, mem: vk::DeviceMemory, off: u64, pp: *mut *mut c_void) {
    let mut mems = state(tw).mems.lock().unwrap();
    let Some(m) = mems.get_mut(&mem.as_raw()) else {
        return;
    };
    if !m.host.is_null() {
        // Shared: the game writes the block both GPUs read.
        m.mapped = Some(m.host);
        *pp = m.host.add(off as usize) as *mut c_void;
        return;
    }
    m.mapped = Some(((*pp) as *mut u8).wrapping_sub(off as usize));
    if !m.host_visible || std::env::var("UNISON_NO_SHADOW").is_ok() {
        return;
    }
    if m.shadow.is_null() {
        let p = VirtualAlloc(
            std::ptr::null_mut(),
            m.size as usize,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        );
        if p.is_null() {
            return;
        }
        ResetWriteWatch(p, m.size as usize);
        m.shadow = p as *mut u8;
    }
    *pp = m.shadow.add(off as usize) as *mut c_void;
}

/// Bytes copied by the last syncs (shown in the twin log now and then).
pub static SYNC_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Copy [start, end) of a shadowed allocation to the real mapping and to the
/// twin resources bound across it.
unsafe fn push_range(m: &MemInfo, real: *mut u8, start: u64, end: u64) {
    if CAMERA_SCAN.load(std::sync::atomic::Ordering::Relaxed) {
        scan_camera(m.shadow, start, end);
    }
    std::ptr::copy_nonoverlapping(
        m.shadow.add(start as usize),
        real.add(start as usize),
        (end - start) as usize,
    );
    let mut n = (end - start) as u64;
    // Bound ranges overlapping [start, end): sorted by offset, none longer
    // than max_bound, so only those starting in (start - max_bound, end).
    let hi = m.bound.partition_point(|r| r.0 < end);
    let lo_off = start.saturating_sub(m.max_bound);
    let lo = m.bound.partition_point(|r| r.0 < lo_off);
    for &(boff, bsize, b) in &m.bound[lo..hi] {
        let s = start.max(boff);
        let e = end.min(boff + bsize);
        if s < e {
            std::ptr::copy_nonoverlapping(
                m.shadow.add(s as usize),
                b.add((s - boff) as usize),
                (e - s) as usize,
            );
            n += e - s;
        }
    }
    SYNC_BYTES.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

unsafe fn sync_shadow(m: &MemInfo, real: *mut u8, scratch: &mut Vec<*mut c_void>) {
    let size = m.size as usize;
    let pages = size.div_ceil(4096).max(1);
    scratch.resize(pages.min(65536), std::ptr::null_mut());
    let mut base = m.shadow as *mut c_void;
    let end_all = m.shadow.add(size);
    loop {
        let left = end_all as usize - base as usize;
        if left == 0 {
            break;
        }
        let mut count = scratch.len();
        let mut gran = 0u32;
        if GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            base,
            left,
            scratch.as_mut_ptr(),
            &mut count,
            &mut gran,
        ) != 0
        {
            return;
        }
        // Merge consecutive dirty pages into runs.
        let g = gran.max(1) as u64;
        let mut run: Option<(u64, u64)> = None;
        for &a in &scratch[..count] {
            let off = a as u64 - m.shadow as u64;
            let e = (off + g).min(m.size);
            run = match run {
                Some((s, re)) if re == off => Some((s, e)),
                Some((s, re)) => {
                    push_range(m, real, s, re);
                    Some((off, e))
                }
                None => Some((off, e)),
            };
        }
        if let Some((s, e)) = run {
            push_range(m, real, s, e);
        }
        if count < scratch.len() {
            break;
        }
        // The buffer was full: continue after the last page reported.
        base = (scratch[count - 1] as *mut u8).add(g as usize) as *mut c_void;
    }
}

/// Copy what the game wrote into host-visible memory to the twin's copies of
/// the resources bound there.
pub unsafe fn sync_mapped(tw: &Twin, only: Option<u64>) {
    let _t = CpuTimer(std::time::Instant::now(), &SYNC_NS);
    SYNC_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let st = state(tw);
    let mems = st.mems.lock().unwrap();
    let mut scratch = Vec::new();
    for (k, m) in mems.iter() {
        if only.is_some_and(|o| o != *k) {
            continue;
        }
        let Some(base) = m.mapped else { continue };
        if !m.host.is_null() {
            // Shared: nothing to copy, except twin resources that could not
            // be placed in the block (whole range each time).
            for &(off, size, b) in &m.bound {
                let size = size.min(m.size.saturating_sub(off));
                CACHED_BYTES.fetch_add(size, std::sync::atomic::Ordering::Relaxed);
                std::ptr::copy_nonoverlapping(m.host.add(off as usize), b, size as usize);
            }
            continue;
        }
        if !m.shadow.is_null() {
            sync_shadow(m, base, &mut scratch);
            continue;
        }
        for &(off, size, b) in &m.bound {
            let size = size.min(m.size.saturating_sub(off));
            CACHED_BYTES.fetch_add(size, std::sync::atomic::Ordering::Relaxed);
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

pub unsafe extern "system" fn flush_mapped(
    dev: vk::Device,
    n: u32,
    ranges: *const vk::MappedMemoryRange,
) -> vk::Result {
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
unsafe fn twin_memory(
    tw: &Twin,
    req: vk::MemoryRequirements,
    host_visible: bool,
    device_address: bool,
) -> Option<(vk::DeviceMemory, *mut u8)> {
    let st = state(tw);
    let want = if host_visible {
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
    } else {
        vk::MemoryPropertyFlags::DEVICE_LOCAL
    };
    let ty = find_type(&st.mem_props, req.memory_type_bits, want).or_else(|| {
        find_type(
            &st.mem_props,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::empty(),
        )
    })?;
    let mut flags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut info = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(ty);
    if device_address && st.has_bda {
        info = info.push_next(&mut flags);
    }
    let mut mem = vk::DeviceMemory::null();
    if (tw.fns.vkAllocateMemory.unwrap())(tw.device, &info, std::ptr::null(), &mut mem)
        != vk::Result::SUCCESS
    {
        note_mismatch(
            "vkAllocateMemory (twin resource)",
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        );
        return None;
    }
    let mut ptr: *mut c_void = std::ptr::null_mut();
    if st.mem_props.memory_types[ty as usize]
        .property_flags
        .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
    {
        (tw.fns.vkMapMemory.unwrap())(
            tw.device,
            mem,
            0,
            vk::WHOLE_SIZE,
            vk::MemoryMapFlags::empty(),
            &mut ptr,
        );
    }
    Some((mem, ptr as *mut u8))
}

unsafe fn bind_buffer_twin(
    tw: &Twin,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    off: u64,
    a_size: u64,
) {
    buffer_memory()
        .lock()
        .unwrap()
        .insert(buf.as_raw(), (mem.as_raw(), off, a_size));
    let tb = tw.map.lock().unwrap().get(buf);
    if tb.as_raw() == 0 {
        return;
    }
    let mut req = vk::MemoryRequirements::default();
    (tw.fns.vkGetBufferMemoryRequirements.unwrap())(tw.device, tb, &mut req);
    // Shared: the twin's buffer sits at the same place in the same RAM.
    let shared = state(tw)
        .mems
        .lock()
        .unwrap()
        .get(&mem.as_raw())
        .filter(|m| m.twin_mem.as_raw() != 0)
        .map(|m| (m.twin_mem, m.size.div_ceil(65536) * 65536));
    if let Some((tmem, msize)) = shared {
        if off % req.alignment.max(1) == 0
            && off + req.size <= msize
            && (tw.fns.vkBindBufferMemory.unwrap())(tw.device, tb, tmem, off) == vk::Result::SUCCESS
        {
            return;
        }
        SHARED_FALLBACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let host_visible = state(tw)
        .mems
        .lock()
        .unwrap()
        .get(&mem.as_raw())
        .is_some_and(|m| m.host_visible);
    if let Some((bm, ptr)) = twin_memory(tw, req, host_visible, true) {
        (tw.fns.vkBindBufferMemory.unwrap())(tw.device, tb, bm, 0);
        if host_visible && !ptr.is_null() {
            if let Some(m) = state(tw).mems.lock().unwrap().get_mut(&mem.as_raw()) {
                let i = m.bound.partition_point(|r| r.0 < off);
                m.bound.insert(i, (off, a_size, ptr));
                m.max_bound = m.max_bound.max(a_size);
                // Already written by the game: the twin copy starts equal.
                let src = if !m.host.is_null() { m.host } else { m.shadow };
                if !src.is_null() && (m.mapped.is_some() || !m.host.is_null()) {
                    let len = a_size.min(m.size.saturating_sub(off));
                    std::ptr::copy_nonoverlapping(src.add(off as usize), ptr, len as usize);
                }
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

pub unsafe extern "system" fn bind_buffer_memory(
    dev: vk::Device,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    off: u64,
) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkBindBufferMemory.unwrap())(dev, buf, mem, off);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        bind_buffer_twin(tw, buf, mem, off, game_buffer_size(a, dev, buf));
    }
    r
}

pub unsafe extern "system" fn bind_image_memory(
    dev: vk::Device,
    img: vk::Image,
    mem: vk::DeviceMemory,
    off: u64,
) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkBindImageMemory.unwrap())(dev, img, mem, off);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        bind_image_twin(tw, img);
    }
    r
}

pub unsafe extern "system" fn bind_buffer_memory2(
    dev: vk::Device,
    n: u32,
    infos: *const vk::BindBufferMemoryInfo,
) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkBindBufferMemory2.unwrap())(dev, n, infos);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        for i in 0..n as usize {
            let b = &*infos.add(i);
            bind_buffer_twin(
                tw,
                b.buffer,
                b.memory,
                b.memory_offset,
                game_buffer_size(a, dev, b.buffer),
            );
        }
    }
    r
}

pub unsafe extern "system" fn bind_image_memory2(
    dev: vk::Device,
    n: u32,
    infos: *const vk::BindImageMemoryInfo,
) -> vk::Result {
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

/// Submit the twin's copies of a game submission. Returns its number on the
/// twin's timeline (0 when there is no timeline).
unsafe fn submit_twin(tw: &'static Twin, cbs: Vec<vk::CommandBuffer>) -> u64 {
    if lost() {
        return 0;
    }
    let _t = CpuTimer(std::time::Instant::now(), &SUBMIT_NS);
    // Async replay: the submit itself is a worker job after the recording
    // jobs (queue order), so the game's thread does not wait for the worker
    // here; it waits only where the twin must be done (lockstep waits, the
    // present's band). Otherwise the twin's command buffers must be complete.
    let deferred = crate::replay::deferring();
    if !deferred {
        crate::replay::drain_at("submit");
    }
    sync_mapped(tw, None);
    let writes: Vec<(u64, u64, u64)> = {
        let g = gpu_writes().lock().unwrap();
        cbs.iter()
            .filter_map(|c| g.get(&c.as_raw()))
            .flatten()
            .copied()
            .collect()
    };
    let game_cbs = cbs.clone();
    let sem = timeline(tw);
    // The submission's number, in the game's order.
    let serial = {
        let mut ls = lockstep().lock().unwrap();
        let e = ls.entry(tw.device.as_raw()).or_default();
        if cbs.is_empty() && sem.is_none() {
            return e.last;
        }
        e.last += 1;
        e.last
    };
    let submit = move || {
        if lost() {
            return;
        }
        let tl: Vec<vk::CommandBuffer> = cbs.into_iter().filter_map(|c| twin_cb(tw, c)).collect();
        let vals = [serial];
        let sems = sem.map(|s| [s]);
        let mut ts = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&vals);
        let mut si = vk::SubmitInfo::default().command_buffers(&tl);
        if let Some(s) = sems.as_ref() {
            si = si.signal_semaphores(s).push_next(&mut ts);
        }
        let _q = queue_lock();
        let r = (tw.fns.vkQueueSubmit.unwrap())(tw.queue_b, 1, &si, vk::Fence::null());
        if r != vk::Result::SUCCESS {
            note_mismatch("vkQueueSubmit", r);
        }
    };
    if deferred {
        crate::replay::push_submit(submit);
    } else {
        submit();
    }
    {
        let cp = cb_pool().lock().unwrap();
        let mut cs = cb_serials().lock().unwrap();
        let mut ps = pool_serials().lock().unwrap();
        for c in &game_cbs {
            cs.insert(c.as_raw(), serial);
            if let Some(&p) = cp.get(&c.as_raw()) {
                ps.insert(p, serial);
            }
        }
    }
    if !writes.is_empty() {
        let mut f = in_flight().lock().unwrap();
        f.extend(writes.into_iter().map(|(m, o, n)| (serial, m, o, n)));
    }
    serial
}

// ---- Lockstep: the game's "GPU finished" means both GPUs finished ----------
//
// Every twin submission gets the next number on a timeline semaphore of the
// twin. Fences and semaphores the game's submission signals are noted with
// that number; when the game waits for one (or asks for its status), the
// twin must have reached the number too. So command buffers, pools, query
// pools and resources the game reuses or destroys after waiting are never
// still in use on the twin.

#[derive(Default)]
struct Lockstep {
    last: u64,
    fences: HashMap<u64, u64>,
    /// Signalled (value, twin serial) per semaphore, most recent last.
    sems: HashMap<u64, Vec<(u64, u64)>>,
}

fn lockstep() -> &'static Mutex<HashMap<u64, Lockstep>> {
    static L: OnceLock<Mutex<HashMap<u64, Lockstep>>> = OnceLock::new();
    L.get_or_init(Default::default)
}

/// The twin's timeline semaphore (None if it could not be made).
fn timeline(tw: &Twin) -> Option<vk::Semaphore> {
    static T: OnceLock<Mutex<HashMap<u64, u64>>> = OnceLock::new();
    let mut t = T.get_or_init(Default::default).lock().unwrap();
    let raw = *t.entry(tw.device.as_raw()).or_insert_with(|| unsafe {
        let mut ty = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let ci = vk::SemaphoreCreateInfo::default().push_next(&mut ty);
        let mut sem = vk::Semaphore::null();
        if (tw.fns.vkCreateSemaphore.unwrap())(tw.device, &ci, std::ptr::null(), &mut sem)
            != vk::Result::SUCCESS
        {
            crate::log_line(
                "Twin GPU: no timeline semaphore; waits fall back to idling the twin".into(),
            );
        }
        sem.as_raw()
    });
    (raw != 0).then(|| vk::Semaphore::from_raw(raw))
}

fn note_signals(tw: &Twin, serial: u64, fence: vk::Fence, sems: &[(vk::Semaphore, u64)]) {
    let mut ls = lockstep().lock().unwrap();
    let e = ls.entry(tw.device.as_raw()).or_default();
    if fence.as_raw() != 0 {
        e.fences.insert(fence.as_raw(), serial);
    }
    for &(s, v) in sems {
        let list = e.sems.entry(s.as_raw()).or_default();
        list.push((v, serial));
        if list.len() > 64 {
            list.drain(..list.len() - 64);
        }
    }
}

/// Wait until the twin has finished its submission `serial` (bounded).
unsafe fn wait_serial(tw: &Twin, serial: u64, place: &str) {
    if serial == 0 || lost() {
        return;
    }
    let Some(sem) = timeline(tw) else {
        wait_twin(tw, place);
        return;
    };
    let t0 = std::time::Instant::now();
    let _late = Late(t0);
    loop {
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(std::slice::from_ref(&sem))
            .values(std::slice::from_ref(&serial));
        let r = (tw.fns.vkWaitSemaphores.unwrap())(tw.device, &info, 250_000_000);
        if r == vk::Result::ERROR_DEVICE_LOST {
            note_mismatch(place, r);
            break;
        }
        if r != vk::Result::TIMEOUT {
            break;
        }
        let s = t0.elapsed().as_secs_f32();
        if s > 1.0 {
            note_slow(place);
        }
        if s > 20.0 {
            crate::log_line(format!("Twin GPU: gave up waiting after 20 s ({place})"));
            break;
        }
    }
}

unsafe fn twin_done(tw: &Twin, serial: u64) -> bool {
    let Some(sem) = timeline(tw) else { return true };
    let mut v = 0u64;
    (tw.fns.vkGetSemaphoreCounterValue.unwrap())(tw.device, sem, &mut v);
    v >= serial
}

fn fence_serial(tw: &Twin, f: vk::Fence) -> u64 {
    lockstep()
        .lock()
        .unwrap()
        .get(&tw.device.as_raw())
        .and_then(|e| e.fences.get(&f.as_raw()).copied())
        .unwrap_or(0)
}

/// Twin serial of the submission that signalled `value` (or more) on `sem`.
fn sem_serial(tw: &Twin, sem: vk::Semaphore, value: u64) -> u64 {
    let ls = lockstep().lock().unwrap();
    let Some(list) = ls
        .get(&tw.device.as_raw())
        .and_then(|e| e.sems.get(&sem.as_raw()))
    else {
        return 0;
    };
    list.iter()
        .find(|(v, _)| *v >= value)
        .or(list.last())
        .map(|(_, s)| *s)
        .unwrap_or(0)
}

pub unsafe extern "system" fn wait_for_fences(
    dev: vk::Device,
    n: u32,
    fences: *const vk::Fence,
    all: vk::Bool32,
    timeout: u64,
) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkWaitForFences.unwrap())(dev, n, fences, all, timeout);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        let s = (0..n as usize)
            .map(|i| fence_serial(tw, *fences.add(i)))
            .max()
            .unwrap_or(0);
        wait_serial(tw, s, "game waits for a fence");
        read_back(tw, s);
    }
    r
}

pub unsafe extern "system" fn get_fence_status(dev: vk::Device, fence: vk::Fence) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkGetFenceStatus.unwrap())(dev, fence);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        let s = fence_serial(tw, fence);
        if !twin_done(tw, s) {
            return vk::Result::NOT_READY;
        }
        read_back(tw, s);
    }
    r
}

pub unsafe extern "system" fn wait_semaphores(
    dev: vk::Device,
    info: *const vk::SemaphoreWaitInfo,
    timeout: u64,
) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let f = a.vkWaitSemaphores.unwrap();
    let r = f(dev, info, timeout);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        let i = &*info;
        let s = (0..i.semaphore_count as usize)
            .map(|k| sem_serial(tw, *i.p_semaphores.add(k), *i.p_values.add(k)))
            .max()
            .unwrap_or(0);
        wait_serial(tw, s, "game waits for a semaphore");
        read_back(tw, s);
    }
    r
}

pub unsafe extern "system" fn get_semaphore_counter_value(
    dev: vk::Device,
    sem: vk::Semaphore,
    out: *mut u64,
) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let f = a.vkGetSemaphoreCounterValue.unwrap();
    let r = f(dev, sem, out);
    if let (Some(tw), vk::Result::SUCCESS) = (tw, r) {
        let s = sem_serial(tw, sem, *out);
        wait_serial(tw, s, "game reads a semaphore");
        read_back(tw, s);
    }
    r
}

pub unsafe extern "system" fn queue_submit(
    q: vk::Queue,
    n: u32,
    submits: *const vk::SubmitInfo,
    fence: vk::Fence,
) -> vk::Result {
    let (a, tw) = ctx!(q);
    if let Some(tw) = tw {
        let mut cbs = Vec::new();
        for i in 0..n as usize {
            let s = &*submits.add(i);
            for j in 0..s.command_buffer_count as usize {
                cbs.push(*s.p_command_buffers.add(j));
            }
        }
        let serial = submit_twin(tw, cbs);
        let mut sig = Vec::new();
        for i in 0..n as usize {
            let s = &*submits.add(i);
            // Timeline values, if any, come in a TimelineSemaphoreSubmitInfo.
            let mut vals: *const u64 = std::ptr::null();
            let mut p = s.p_next as *const vk::BaseInStructure;
            while !p.is_null() {
                if (*p).s_type == vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO {
                    let t = &*(p as *const vk::TimelineSemaphoreSubmitInfo);
                    if t.signal_semaphore_value_count >= s.signal_semaphore_count {
                        vals = t.p_signal_semaphore_values;
                    }
                }
                p = (*p).p_next;
            }
            for j in 0..s.signal_semaphore_count as usize {
                sig.push((
                    *s.p_signal_semaphores.add(j),
                    if vals.is_null() { 1 } else { *vals.add(j) },
                ));
            }
        }
        note_signals(tw, serial, fence, &sig);
    }
    (a.vkQueueSubmit.unwrap())(q, n, submits, fence)
}

pub unsafe extern "system" fn queue_submit2(
    q: vk::Queue,
    n: u32,
    submits: *const vk::SubmitInfo2,
    fence: vk::Fence,
) -> vk::Result {
    let (a, tw) = ctx!(q);
    if let Some(tw) = tw {
        let mut cbs = Vec::new();
        for i in 0..n as usize {
            let s = &*submits.add(i);
            for j in 0..s.command_buffer_info_count as usize {
                cbs.push((*s.p_command_buffer_infos.add(j)).command_buffer);
            }
        }
        let serial = submit_twin(tw, cbs);
        let mut sig = Vec::new();
        for i in 0..n as usize {
            let s = &*submits.add(i);
            for j in 0..s.signal_semaphore_info_count as usize {
                let si = &*s.p_signal_semaphore_infos.add(j);
                sig.push((si.semaphore, si.value));
            }
        }
        note_signals(tw, serial, fence, &sig);
    }
    let f = a.vkQueueSubmit2.unwrap();
    f(q, n, submits, fence)
}

pub unsafe extern "system" fn queue_wait_idle(q: vk::Queue) -> vk::Result {
    let (a, tw) = ctx!(q);
    let r = (a.vkQueueWaitIdle.unwrap())(q);
    if let Some(tw) = tw {
        wait_twin(tw, "vkQueueWaitIdle");
        read_back(tw, u64::MAX);
    }
    r
}

pub unsafe extern "system" fn device_wait_idle(dev: vk::Device) -> vk::Result {
    let (a, tw) = ctx!(dev);
    let r = (a.vkDeviceWaitIdle.unwrap())(dev);
    if let Some(tw) = tw {
        crate::replay::drain_at("device wait idle");
        (tw.fns.vkDeviceWaitIdle.unwrap())(tw.device);
        read_back(tw, u64::MAX);
    }
    r
}

/// The twin's latest submission number.
pub fn last_serial(tw: &Twin) -> u64 {
    lockstep()
        .lock()
        .unwrap()
        .get(&tw.device.as_raw())
        .map(|e| e.last)
        .unwrap_or(0)
}

/// After the game presents: keep the twin in step. `lag` 0 waits for it to
/// be idle (the old way); otherwise it may trail by `lag` presents, so the
/// CPU and both GPUs overlap.
pub unsafe fn after_present(tw: &Twin, lag: u32) -> u64 {
    static RING: OnceLock<Mutex<std::collections::VecDeque<u64>>> = OnceLock::new();
    let ring = RING.get_or_init(Default::default);
    if lag == 0 {
        ring.lock().unwrap().clear();
        wait_twin(tw, "after present");
    } else {
        let due: Vec<u64> = {
            let mut r = ring.lock().unwrap();
            r.push_back(last_serial(tw));
            let mut v = Vec::new();
            while r.len() > lag as usize {
                v.push(r.pop_front().unwrap());
            }
            v
        };
        if let Some(&s) = due.last() {
            wait_serial(tw, s, "after present (twin lag)");
        }
    }
    save_cache(tw, false);
    state(tw)
        .frames
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        + 1
}

// ---- Swapchain stand-ins ---------------------------------------------------------

pub fn note_swapchain(
    tw: &Twin,
    format: vk::Format,
    extent: vk::Extent2D,
    usage: vk::ImageUsageFlags,
) {
    *state(tw).swap_format.lock().unwrap() = (format, extent, usage);
}

/// The twin has no swapchain: each swapchain image gets an ordinary image
/// of the same format and size, so the game's commands have a target there.
pub unsafe fn swapchain_images(tw: &Twin, images: &[vk::Image]) {
    let (format, extent, usage) = *state(tw).swap_format.lock().unwrap();
    for &img in images {
        // Games ask for the images more than once: keep the stand-in that
        // the game's views and commands already refer to.
        if tw.map.lock().unwrap().get_raw(img.as_raw()) != 0 {
            continue;
        }
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            )
            // Games view swapchain images as sRGB and UNORM (mutable-format swapchains).
            .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let mut ti = vk::Image::null();
        if (tw.fns.vkCreateImage.unwrap())(tw.device, &info, std::ptr::null(), &mut ti)
            == vk::Result::SUCCESS
        {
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
            b"vkMapMemory2KHR" | b"vkMapMemory2" => map_memory2 as *const (),
            b"vkUnmapMemory2KHR" | b"vkUnmapMemory2" => unmap_memory2 as *const (),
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
            b"vkWaitForFences" => wait_for_fences as *const (),
            b"vkResetCommandPool" => reset_command_pool as *const (),
            b"vkDestroyCommandPool" => destroy_command_pool as *const (),
            b"vkCmdCopyBuffer" => cmd_copy_buffer as *const (),
            b"vkCmdCopyBuffer2" | b"vkCmdCopyBuffer2KHR" => cmd_copy_buffer2 as *const (),
            b"vkCmdCopyImageToBuffer" => cmd_copy_image_to_buffer as *const (),
            b"vkCmdCopyImageToBuffer2" | b"vkCmdCopyImageToBuffer2KHR" => {
                cmd_copy_image_to_buffer2 as *const ()
            }
            b"vkCmdCopyQueryPoolResults" => cmd_copy_query_pool_results as *const (),
            b"vkCmdFillBuffer" => cmd_fill_buffer as *const (),
            b"vkCmdUpdateBuffer" => cmd_update_buffer as *const (),
            b"vkGetFenceStatus" => get_fence_status as *const (),
            b"vkWaitSemaphores" | b"vkWaitSemaphoresKHR" => wait_semaphores as *const (),
            b"vkGetSemaphoreCounterValue" | b"vkGetSemaphoreCounterValueKHR" => {
                get_semaphore_counter_value as *const ()
            }
            b"vkCreateDescriptorUpdateTemplate" | b"vkCreateDescriptorUpdateTemplateKHR" => {
                create_update_template as *const ()
            }
            b"vkCreateDescriptorPool" => create_descriptor_pool as *const (),
            b"vkUpdateDescriptorSets" => update_descriptor_sets as *const (),
            b"vkUpdateDescriptorSetWithTemplate" | b"vkUpdateDescriptorSetWithTemplateKHR" => {
                update_with_template as *const ()
            }
            b"vkCmdPushDescriptorSetWithTemplateKHR" | b"vkCmdPushDescriptorSetWithTemplate" => {
                cmd_push_with_template as *const ()
            }
            b"vkCmdPushDescriptorSetWithTemplate2KHR" | b"vkCmdPushDescriptorSetWithTemplate2" => {
                cmd_push_with_template2 as *const ()
            }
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

/// Which GPU hosts the twin, from the devices in Vulkan order.
/// "same": the game's GPU (the layer may have renamed it, so the first
/// discrete also counts). "igpu": the integrated GPU, else any other non-CPU
/// GPU. "dgpu": a discrete GPU that is not the game's. Vulkan lists discrete
/// cards before the iGPU, so "igpu" must look for integrated first, or a
/// second discrete card would win.
pub fn pick_twin(
    devices: &[(vk::PhysicalDeviceType, String)],
    game_gpu_name: &str,
    which: &str,
) -> Option<usize> {
    let find = |f: &dyn Fn(vk::PhysicalDeviceType, &str) -> bool| {
        devices.iter().position(|(t, n)| f(*t, n))
    };
    let other =
        |t: vk::PhysicalDeviceType, n: &str| t != vk::PhysicalDeviceType::CPU && n != game_gpu_name;
    match which {
        "same" => find(&|t, n| n == game_gpu_name || t == vk::PhysicalDeviceType::DISCRETE_GPU),
        "dgpu" => find(&|t, n| t == vk::PhysicalDeviceType::DISCRETE_GPU && other(t, n)),
        _ => find(&|t, _| t == vk::PhysicalDeviceType::INTEGRATED_GPU).or_else(|| find(&other)),
    }
}

/// The twin's own instance and GPU (created once; all layers disabled so
/// Unison does not load into itself). `which`: "igpu", "dgpu" or "same".
pub fn probe(game_gpu_name: &str, which: &str) -> Option<&'static Probe> {
    static P: OnceLock<Option<Probe>> = OnceLock::new();
    P.get_or_init(|| unsafe {
        let entry = ash::Entry::load().ok()?;
        let saved_layers = std::env::var_os("VK_INSTANCE_LAYERS");
        std::env::remove_var("VK_INSTANCE_LAYERS");
        // No implicit layers and never Unison itself; Khronos validation on
        // request (UNISON_TWIN_VALIDATE=1 or "validate": true in settings).
        std::env::set_var(
            "VK_LOADER_LAYERS_DISABLE",
            "~implicit~,VK_LAYER_UNISON_split",
        );
        let validate = crate::twin_validate();
        let layers = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
        // Surface extensions: the game's swapchain-related device extensions
        // depend on them, even though the twin never presents.
        let mut exts: Vec<*const c_char> = vec![
            c"VK_KHR_surface".as_ptr(),
            c"VK_KHR_win32_surface".as_ptr(),
            c"VK_KHR_get_surface_capabilities2".as_ptr(),
        ];
        let available: Vec<String> = entry
            .enumerate_instance_extension_properties(None)
            .unwrap_or_default()
            .iter()
            .filter_map(|e| {
                e.extension_name_as_c_str()
                    .ok()
                    .map(|c| c.to_string_lossy().into_owned())
            })
            .collect();
        exts.retain(|&e| {
            available
                .iter()
                .any(|a| a.as_bytes() == CStr::from_ptr(e).to_bytes())
        });
        if validate {
            exts.push(c"VK_EXT_debug_utils".as_ptr());
        }
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"unison-twin")
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let mut ci = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&exts);
        // GPU-assisted validation: shaders are instrumented and report the
        // exact invalid descriptor or buffer access.
        let gpu_av = [vk::ValidationFeatureEnableEXT::GPU_ASSISTED];
        let mut vf = vk::ValidationFeaturesEXT::default().enabled_validation_features(&gpu_av);
        if validate {
            ci = ci.enabled_layer_names(&layers);
            if crate::twin_gpu_av() {
                ci = ci.push_next(&mut vf);
            }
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
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::GENERAL,
                )
                .pfn_user_callback(Some(validation_message));
            let _ = du.create_debug_utils_messenger(&info, None);
            crate::log_line("Twin validation on: twin-validation.log".into());
        }
        let pds = instance.enumerate_physical_devices().ok()?;
        let info = |pd: vk::PhysicalDevice| {
            let p = instance.get_physical_device_properties(pd);
            (
                p.device_type,
                p.device_name_as_c_str()
                    .map(|c| c.to_string_lossy().into_owned())
                    .unwrap_or_default(),
            )
        };
        let devices: Vec<_> = pds.iter().map(|&pd| info(pd)).collect();
        let pd = pds[pick_twin(&devices, game_gpu_name, which)?];
        let name = info(pd).1;
        let exts = instance
            .enumerate_device_extension_properties(pd)
            .ok()?
            .iter()
            .filter_map(|e| {
                e.extension_name_as_c_str()
                    .ok()
                    .map(|c| c.to_string_lossy().into_owned())
            })
            .collect();
        crate::log_line(format!("Second GPU found: {name}"));
        Some(Probe {
            _entry: entry,
            instance,
            pd,
            name,
            exts,
        })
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
    b.p_next = crate::gen::translate::tr_chain(&map, &mut ar, (*feats).p_next as *const c_void)
        as *mut c_void;
    p.instance.get_physical_device_features2(p.pd, &mut b);
    and_bools(
        feats as *mut u8,
        &b as *const _ as *const u8,
        std::mem::size_of::<vk::PhysicalDeviceFeatures2>(),
    );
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
    let b = p
        .instance
        .get_physical_device_format_properties(p.pd, format);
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
    let msg = if data.is_null() || (*data).p_message.is_null() {
        String::new()
    } else {
        CStr::from_ptr((*data).p_message)
            .to_string_lossy()
            .into_owned()
    };
    let path = std::env::var_os("UNISON_LIVE")
        .map(std::path::PathBuf::from)
        .map(|p| p.with_file_name("twin-validation.log"));
    if let Some(path) = path {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = writeln!(f, "[{:?}] {}", sev, msg);
        }
    }
    vk::FALSE
}

/// FormatProperties2 (+ FormatProperties3 in its chain): keep only what both GPUs have.
pub unsafe fn and_format2(p: &Probe, format: vk::Format, out: *mut vk::FormatProperties2) {
    let mut b3 = vk::FormatProperties3::default();
    let mut b = vk::FormatProperties2::default().push_next(&mut b3);
    p.instance
        .get_physical_device_format_properties2(p.pd, format, &mut b);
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
    match p
        .instance
        .get_physical_device_image_format_properties2(p.pd, &plain, &mut props)
    {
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
    static T: OnceLock<Mutex<HashMap<u64, Vec<vk::DescriptorUpdateTemplateEntry>>>> =
        OnceLock::new();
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
        let e = std::slice::from_raw_parts(
            (*info).p_descriptor_update_entries,
            (*info).descriptor_update_entry_count as usize,
        )
        .to_vec();
        templates().lock().unwrap().insert((*out).as_raw(), e);
    }
    r
}

/// Size in bytes of one element of pData for this descriptor type.
fn element_size(t: vk::DescriptorType) -> usize {
    match t {
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER
        | vk::DescriptorType::STORAGE_TEXEL_BUFFER
        | vk::DescriptorType::ACCELERATION_STRUCTURE_KHR => 8,
        vk::DescriptorType::INLINE_UNIFORM_BLOCK => 1,
        _ => 24, // DescriptorImageInfo and DescriptorBufferInfo
    }
}

/// pData rebuilt with twin handles (None: unknown template).
unsafe fn translate_template_data(
    map: &Map,
    template: vk::DescriptorUpdateTemplate,
    data: *const c_void,
) -> Option<Vec<u64>> {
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
    let mut missing: Vec<(vk::DescriptorType, u64)> = Vec::new();
    let mut h = |p: *mut u8, t: vk::DescriptorType| {
        let v = (p as *mut u64).read_unaligned();
        if v != 0 {
            let t2 = map.get_raw_quiet(v);
            if t2 == 0 {
                missing.push((t, v));
            }
            (p as *mut u64).write_unaligned(t2);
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
                    if matches!(
                        e.descriptor_type,
                        vk::DescriptorType::SAMPLER | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                    ) {
                        h(p, vk::DescriptorType::SAMPLER);
                    }
                    if e.descriptor_type != vk::DescriptorType::SAMPLER {
                        h(p.add(8), e.descriptor_type);
                    }
                }
                _ => h(p, e.descriptor_type), // buffer, buffer view or acceleration structure
            }
        }
    }
    for (t, v) in missing {
        note_null(format!(
            "template {t:?}: game handle {v:#x} has no twin copy (written as null)"
        ));
    }
    Some(out)
}

pub unsafe extern "system" fn update_with_template(
    dev: vk::Device,
    set: vk::DescriptorSet,
    template: vk::DescriptorUpdateTemplate,
    data: *const c_void,
) {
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
        (tw.fns.vkUpdateDescriptorSetWithTemplate.unwrap())(
            tw.device,
            tset,
            ttpl,
            d.as_ptr() as *const c_void,
        );
    }
}

pub unsafe extern "system" fn cmd_push_with_template(
    cb: vk::CommandBuffer,
    template: vk::DescriptorUpdateTemplate,
    layout: vk::PipelineLayout,
    set: u32,
    data: *const c_void,
) {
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
        // d is owned: the call can run on the replay worker.
        crate::replay::run(cb, "push descriptors (template)", move || {
            (tw.fns.vkCmdPushDescriptorSetWithTemplateKHR.unwrap())(
                tb,
                ttpl,
                tlay,
                set,
                d.as_ptr() as *const c_void,
            )
        });
    }
}

pub unsafe extern "system" fn cmd_push_with_template2(
    cb: vk::CommandBuffer,
    info: *const vk::PushDescriptorSetWithTemplateInfoKHR,
) {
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
        let mut c: vk::PushDescriptorSetWithTemplateInfoKHR<'static> = std::mem::transmute(*i);
        c.p_next = std::ptr::null();
        c.descriptor_update_template = ttpl;
        c.layout = tlay;
        crate::replay::run(cb, "push descriptors (template 2)", move || {
            let mut c = c;
            c.p_data = d.as_ptr() as *const c_void;
            (tw.fns.vkCmdPushDescriptorSetWithTemplate2KHR.unwrap())(tb, &c);
        });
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
    let sizes: Vec<vk::DescriptorPoolSize> =
        std::slice::from_raw_parts(c.p_pool_sizes, c.pool_size_count as usize)
            .iter()
            .map(|s| vk::DescriptorPoolSize {
                ty: s.ty,
                descriptor_count: s.descriptor_count.saturating_mul(POOL_HEADROOM),
            })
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

// ---- Diagnostics: commands recorded on the twin vs dropped -----------------

pub static CMDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static NO_CB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn count_cmd() {
    CMDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// A command recorded on a game command buffer that has no twin command buffer.
pub fn count_no_cb(call: &str) {
    NO_CB.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    if SEEN
        .get_or_init(Default::default)
        .lock()
        .unwrap()
        .insert(call.to_string())
        && SEEN.get().unwrap().lock().unwrap().len() <= 5
    {
        crate::log_line(format!(
            "Twin GPU: {call} recorded on a command buffer with no twin copy"
        ));
    }
}

// ---- The twin's one queue --------------------------------------------------

/// The game may submit and present from different threads; the twin has one
/// queue, which Vulkan requires to be used by one thread at a time.
pub fn queue_lock() -> std::sync::MutexGuard<'static, ()> {
    static L: Mutex<()> = Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

/// Wait for everything submitted to the twin so far, without ever waiting
/// forever: past one second it is logged (once per place), past 20 seconds
/// the wait is abandoned so the game keeps running.
pub unsafe fn wait_twin(tw: &Twin, place: &str) {
    if lost() {
        return;
    }
    // Deferred submits (async replay) must reach the queue first.
    crate::replay::drain_at("wait for the twin");
    let f = &tw.fns;
    let mut fence = vk::Fence::null();
    if (f.vkCreateFence.unwrap())(
        tw.device,
        &vk::FenceCreateInfo::default(),
        std::ptr::null(),
        &mut fence,
    ) != vk::Result::SUCCESS
    {
        return;
    }
    {
        let _q = queue_lock();
        (f.vkQueueSubmit.unwrap())(tw.queue_b, 0, std::ptr::null(), fence);
    }
    wait_fence(tw, fence, place);
    (f.vkDestroyFence.unwrap())(tw.device, fence, std::ptr::null());
}

/// Bounded fence wait on the twin (see wait_twin).
pub unsafe fn wait_fence(tw: &Twin, fence: vk::Fence, place: &str) {
    if lost() {
        return;
    }
    let t0 = std::time::Instant::now();
    let _late = Late(t0);
    loop {
        let r = (tw.fns.vkWaitForFences.unwrap())(tw.device, 1, &fence, vk::TRUE, 250_000_000);
        if r == vk::Result::ERROR_DEVICE_LOST {
            note_mismatch(place, r);
            break;
        }
        if r != vk::Result::TIMEOUT {
            if r != vk::Result::SUCCESS {
                note_mismatch(&format!("twin wait ({place})"), r);
            }
            break;
        }
        let s = t0.elapsed().as_secs_f32();
        if s > 1.0 {
            note_slow(place);
        }
        if s > 20.0 {
            crate::log_line(format!("Twin GPU: gave up waiting after 20 s ({place})"));
            break;
        }
    }
}

fn note_slow(place: &str) {
    static SEEN: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    if SEEN
        .get_or_init(Default::default)
        .lock()
        .unwrap()
        .insert(place.to_string())
    {
        crate::log_line(format!("Twin GPU: still busy after 1 s ({place})"));
    }
}

// ---- Descriptor writes ---------------------------------------------------------
//
// Only the fields Vulkan reads for a write's descriptor type are translated:
// the others are ignored by the driver and may hold stale values. A write
// whose used handles have no twin copy is skipped alone (and logged), never
// the whole call.

static DESC_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn note_desc_skip(what: String) {
    let n = DESC_SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 8 {
        crate::log_line(format!("Twin GPU: descriptor write skipped: {what}"));
    }
}

pub unsafe extern "system" fn update_descriptor_sets(
    dev: vk::Device,
    nw: u32,
    writes: *const vk::WriteDescriptorSet,
    nc: u32,
    copies: *const vk::CopyDescriptorSet,
) {
    let (a, tw) = ctx!(dev);
    (a.vkUpdateDescriptorSets.unwrap())(dev, nw, writes, nc, copies);
    let Some(tw) = tw else { return };
    let map = tw.map.lock().unwrap();
    let mut ar = Arena::default();
    let mut out: Vec<vk::WriteDescriptorSet> = Vec::with_capacity(nw as usize);
    for i in 0..nw as usize {
        let w = *writes.add(i);
        let mut c = w;
        c.dst_set = map.get(w.dst_set);
        if c.dst_set.as_raw() == 0 {
            note_desc_skip(format!("set {:#x} has no twin copy", w.dst_set.as_raw()));
            continue;
        }
        map.clear_missing();
        c.p_next = tr_chain(&map, &mut ar, w.p_next);
        let n = w.descriptor_count as usize;
        let mut bad: Option<String> = None;
        c.p_image_info = std::ptr::null();
        c.p_buffer_info = std::ptr::null();
        c.p_texel_buffer_view = std::ptr::null();
        match w.descriptor_type {
            vk::DescriptorType::SAMPLER
            | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            | vk::DescriptorType::SAMPLED_IMAGE
            | vk::DescriptorType::STORAGE_IMAGE
            | vk::DescriptorType::INPUT_ATTACHMENT => {
                let v = ar.copy_slice(w.p_image_info, n);
                for ii in v.iter_mut() {
                    let uses_sampler = matches!(
                        w.descriptor_type,
                        vk::DescriptorType::SAMPLER | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                    );
                    let uses_view = w.descriptor_type != vk::DescriptorType::SAMPLER;
                    // Samplers: with immutable samplers the field is ignored,
                    // so an unknown one becomes null rather than a failure.
                    ii.sampler = if uses_sampler {
                        vk::Sampler::from_raw(map.get_raw_quiet(ii.sampler.as_raw()))
                    } else {
                        vk::Sampler::null()
                    };
                    if uses_sampler
                        && ii.sampler.as_raw() == 0
                        && (*w.p_image_info).sampler.as_raw() != 0
                    {
                        note_null(format!(
                            "{:?}: sampler without twin copy written as null",
                            w.descriptor_type
                        ));
                    }
                    if uses_view {
                        let t = map.get_raw_quiet(ii.image_view.as_raw());
                        if t == 0 && ii.image_view.as_raw() != 0 {
                            bad = Some(format!(
                                "{:?}: image view {:#x} has no twin copy",
                                w.descriptor_type,
                                ii.image_view.as_raw()
                            ));
                        }
                        ii.image_view = vk::ImageView::from_raw(t);
                    } else {
                        ii.image_view = vk::ImageView::null();
                    }
                }
                c.p_image_info = v.as_ptr();
            }
            vk::DescriptorType::UNIFORM_BUFFER
            | vk::DescriptorType::STORAGE_BUFFER
            | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
            | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => {
                let v = ar.copy_slice(w.p_buffer_info, n);
                for bi in v.iter_mut() {
                    let t = map.get_raw_quiet(bi.buffer.as_raw());
                    if t == 0 && bi.buffer.as_raw() != 0 {
                        bad = Some(format!(
                            "{:?}: buffer {:#x} has no twin copy",
                            w.descriptor_type,
                            bi.buffer.as_raw()
                        ));
                    }
                    bi.buffer = vk::Buffer::from_raw(t);
                }
                c.p_buffer_info = v.as_ptr();
            }
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                let v = ar.copy_slice(w.p_texel_buffer_view, n);
                for bv in v.iter_mut() {
                    let t = map.get_raw_quiet(bv.as_raw());
                    if t == 0 && bv.as_raw() != 0 {
                        bad = Some(format!(
                            "{:?}: buffer view {:#x} has no twin copy",
                            w.descriptor_type,
                            bv.as_raw()
                        ));
                    }
                    *bv = vk::BufferView::from_raw(t);
                }
                c.p_texel_buffer_view = v.as_ptr();
            }
            _ => {} // inline uniform blocks, acceleration structures: in pNext
        }
        if bad.is_none() && map.missing() > 0 {
            bad = Some(format!(
                "{:?}: a handle in its pNext has no twin copy",
                w.descriptor_type
            ));
        }
        match bad {
            Some(why) => note_desc_skip(why),
            None => out.push(c),
        }
    }
    let mut cs: Vec<vk::CopyDescriptorSet> = Vec::with_capacity(nc as usize);
    for i in 0..nc as usize {
        let mut c = *copies.add(i);
        c.src_set = map.get(c.src_set);
        c.dst_set = map.get(c.dst_set);
        if c.src_set.as_raw() != 0 && c.dst_set.as_raw() != 0 {
            cs.push(c);
        } else {
            note_desc_skip("copy between sets without twin copies".into());
        }
    }
    drop(map);
    if !out.is_empty() || !cs.is_empty() {
        (tw.fns.vkUpdateDescriptorSets.unwrap())(
            tw.device,
            out.len() as u32,
            out.as_ptr(),
            cs.len() as u32,
            cs.as_ptr(),
        );
    }
}

// ---- The twin's pipeline cache -----------------------------------------------
//
// Kept on disk next to the layer (cache\<second GPU>.bin): the second GPU
// compiles each of the game's pipelines once, not on every launch.

struct Cache {
    cache: u64,
    path: Option<std::path::PathBuf>,
    saved: usize,
    last_save: std::time::Instant,
}

fn caches() -> &'static Mutex<HashMap<u64, Cache>> {
    static C: OnceLock<Mutex<HashMap<u64, Cache>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

fn cache_path(tw: &Twin) -> Option<std::path::PathBuf> {
    let name: String = state(tw)
        .name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let exe = std::env::current_exe()
        .ok()?
        .file_stem()?
        .to_string_lossy()
        .into_owned();
    Some(
        crate::dll_dir()?
            .join("cache")
            .join(format!("{exe}-{name}.bin")),
    )
}

/// The game's pipeline cache on the twin, or the twin's own when it has none.
pub unsafe fn cache_or(tw: &Twin, c: vk::PipelineCache) -> vk::PipelineCache {
    PIPELINES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if c.as_raw() != 0 {
        return c;
    }
    let mut all = caches().lock().unwrap();
    let e = all.entry(tw.device.as_raw()).or_insert_with(|| {
        let path = cache_path(tw);
        let data = path
            .as_ref()
            .and_then(|p| std::fs::read(p).ok())
            .unwrap_or_default();
        let ci = vk::PipelineCacheCreateInfo::default().initial_data(&data);
        let mut pc = vk::PipelineCache::null();
        if (tw.fns.vkCreatePipelineCache.unwrap())(tw.device, &ci, std::ptr::null(), &mut pc)
            == vk::Result::SUCCESS
        {
            crate::log_line(format!(
                "Twin pipeline cache: {} loaded ({:.1} MB)",
                path.as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
                data.len() as f64 / 1e6
            ));
        }
        Cache {
            cache: pc.as_raw(),
            path,
            saved: data.len(),
            last_save: std::time::Instant::now(),
        }
    });
    vk::PipelineCache::from_raw(e.cache)
}

/// Write the twin's cache to disk when it grew (at most every 30 s).
pub unsafe fn save_cache(tw: &Twin, force: bool) {
    let mut all = caches().lock().unwrap();
    let Some(e) = all.get_mut(&tw.device.as_raw()) else {
        return;
    };
    if e.cache == 0 || (!force && e.last_save.elapsed().as_secs() < 30) {
        return;
    }
    e.last_save = std::time::Instant::now();
    let pc = vk::PipelineCache::from_raw(e.cache);
    let mut size = 0usize;
    (tw.fns.vkGetPipelineCacheData.unwrap())(tw.device, pc, &mut size, std::ptr::null_mut());
    if size <= e.saved {
        return;
    }
    let mut data = vec![0u8; size];
    if (tw.fns.vkGetPipelineCacheData.unwrap())(
        tw.device,
        pc,
        &mut size,
        data.as_mut_ptr() as *mut c_void,
    ) != vk::Result::SUCCESS
    {
        return;
    }
    data.truncate(size);
    if let Some(p) = &e.path {
        let _ = std::fs::create_dir_all(p.parent().unwrap());
        let tmp = p.with_extension("tmp");
        if std::fs::write(&tmp, &data).is_ok() && std::fs::rename(&tmp, p).is_ok() {
            e.saved = size;
        }
    }
}

/// Pipeline creations on the twin (the bench uses it to tell loading apart
/// from play: loading creates many).
pub static PIPELINES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Adds the time of a wait for the twin to the split's lateness counter.
struct Late(std::time::Instant);
impl Drop for Late {
    fn drop(&mut self) {
        crate::split::LATE_NS.fetch_add(
            self.0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

// ---- CPU cost of mirroring (reported in split-stats.json) -------------------

pub static SYNC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SYNC_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static CACHED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SUBMIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Adds the time until it is dropped to a counter.
/// Game-thread time in the twin side of command hooks, and inside the twin driver.
pub static CMD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static DRV_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Per-command timers (CMD_NS, DRV_NS) on: they cost two clock reads each,
/// so they run only while measuring (live setting `timers`).
pub static TIMERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[inline]
pub fn timer(acc: &'static std::sync::atomic::AtomicU64) -> Option<CpuTimer> {
    TIMERS
        .load(std::sync::atomic::Ordering::Relaxed)
        .then(|| CpuTimer(std::time::Instant::now(), acc))
}

pub struct CpuTimer(
    pub std::time::Instant,
    pub &'static std::sync::atomic::AtomicU64,
);
impl Drop for CpuTimer {
    fn drop(&mut self) {
        self.1.fetch_add(
            self.0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

/// Total size of host-visible memory the game has mapped, shadowed and not.
pub fn mapped_totals(tw: &Twin) -> (u64, u64, usize) {
    let mems = state(tw).mems.lock().unwrap();
    let mut sh = 0;
    let mut other = 0;
    let mut n = 0;
    for m in mems.values() {
        if m.mapped.is_some() {
            n += 1;
            if m.shadow.is_null() {
                other += m.size;
            } else {
                sh += m.size;
            }
        }
    }
    (sh, other, n)
}

// ---- GPU results into shadowed memory -----------------------------------------
//
// The game reads its shadow, not the driver's mapping. Where the game GPU
// writes into host-visible memory (copies to buffers, query results, fills,
// updates), those ranges are noted per command buffer; once the game has
// waited for that submission, they are copied from the driver's mapping
// into the shadow, so the game reads the GPU's results.

/// Game buffer -> (memory, offset, size) it is bound to.
fn buffer_memory() -> &'static Mutex<HashMap<u64, (u64, u64, u64)>> {
    static B: OnceLock<Mutex<HashMap<u64, (u64, u64, u64)>>> = OnceLock::new();
    B.get_or_init(Default::default)
}

/// Ranges (memory, offset, size) the GPU writes, per game command buffer.
fn gpu_writes() -> &'static Mutex<HashMap<u64, Vec<(u64, u64, u64)>>> {
    static W: OnceLock<Mutex<HashMap<u64, Vec<(u64, u64, u64)>>>> = OnceLock::new();
    W.get_or_init(Default::default)
}

/// Submitted GPU writes: (twin serial, memory, offset, size).
fn in_flight() -> &'static Mutex<Vec<(u64, u64, u64, u64)>> {
    static F: OnceLock<Mutex<Vec<(u64, u64, u64, u64)>>> = OnceLock::new();
    F.get_or_init(Default::default)
}

pub static READBACK_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Image formats, for the exact byte range of image-to-buffer copies.
fn image_formats() -> &'static Mutex<HashMap<u64, vk::Format>> {
    static F: OnceLock<Mutex<HashMap<u64, vk::Format>>> = OnceLock::new();
    F.get_or_init(Default::default)
}

pub fn note_image(img: vk::Image, format: vk::Format) {
    image_formats().lock().unwrap().insert(img.as_raw(), format);
}

/// (bytes per texel block, block width/height) of the copied aspect; None
/// for formats not listed (the whole buffer is then assumed written).
fn block(f: vk::Format, aspect: vk::ImageAspectFlags) -> Option<(u64, u32)> {
    use vk::Format as F;
    if aspect == vk::ImageAspectFlags::STENCIL {
        return Some((1, 1));
    }
    Some(match f {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT | F::S8_UINT => (1, 1),
        F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R8G8_UINT
        | F::R16_UNORM
        | F::R16_SFLOAT
        | F::R16_UINT
        | F::R16_SINT
        | F::D16_UNORM
        | F::B5G6R5_UNORM_PACK16 => (2, 1),
        F::D16_UNORM_S8_UINT => (2, 1),
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::R8G8B8A8_SNORM
        | F::R8G8B8A8_UINT
        | F::A2B10G10R10_UNORM_PACK32
        | F::A2R10G10B10_UNORM_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::E5B9G9R9_UFLOAT_PACK32
        | F::R16G16_SFLOAT
        | F::R16G16_UNORM
        | F::R16G16_UINT
        | F::R32_SFLOAT
        | F::R32_UINT
        | F::R32_SINT
        | F::D32_SFLOAT
        | F::X8_D24_UNORM_PACK32
        | F::D24_UNORM_S8_UINT
        | F::D32_SFLOAT_S8_UINT => (4, 1),
        F::R16G16B16A16_SFLOAT
        | F::R16G16B16A16_UNORM
        | F::R16G16B16A16_UINT
        | F::R32G32_SFLOAT
        | F::R32G32_UINT => (8, 1),
        F::R32G32B32A32_SFLOAT | F::R32G32B32A32_UINT | F::R32G32B32A32_SINT => (16, 1),
        F::BC1_RGB_UNORM_BLOCK
        | F::BC1_RGB_SRGB_BLOCK
        | F::BC1_RGBA_UNORM_BLOCK
        | F::BC1_RGBA_SRGB_BLOCK
        | F::BC4_UNORM_BLOCK
        | F::BC4_SNORM_BLOCK => (8, 4),
        F::BC2_UNORM_BLOCK
        | F::BC2_SRGB_BLOCK
        | F::BC3_UNORM_BLOCK
        | F::BC3_SRGB_BLOCK
        | F::BC5_UNORM_BLOCK
        | F::BC5_SNORM_BLOCK
        | F::BC6H_UFLOAT_BLOCK
        | F::BC6H_SFLOAT_BLOCK
        | F::BC7_UNORM_BLOCK
        | F::BC7_SRGB_BLOCK => (16, 4),
        _ => return None,
    })
}

/// The buffer bytes [start, end) an image-to-buffer copy writes.
fn copy_extent(f: vk::Format, r: &vk::BufferImageCopy) -> Option<(u64, u64)> {
    let (bs, bw) = block(f, r.image_subresource.aspect_mask)?;
    let w = r.image_extent.width.div_ceil(bw) as u64;
    let h = r.image_extent.height.div_ceil(bw) as u64;
    let row = if r.buffer_row_length == 0 {
        w
    } else {
        (r.buffer_row_length.div_ceil(bw)) as u64
    };
    let img_h = if r.buffer_image_height == 0 {
        h
    } else {
        (r.buffer_image_height.div_ceil(bw)) as u64
    };
    let slices = r.image_extent.depth.max(1) as u64 * r.image_subresource.layer_count.max(1) as u64;
    if w == 0 || h == 0 {
        return Some((r.buffer_offset, r.buffer_offset));
    }
    let blocks = (slices - 1) * img_h * row + (h - 1) * row + w;
    Some((r.buffer_offset, r.buffer_offset + blocks * bs))
}

/// Notes what an image-to-buffer copy writes (whole buffer if unknown).
unsafe fn note_image_copy(
    cb: vk::CommandBuffer,
    img: vk::Image,
    dst: vk::Buffer,
    regions: &[vk::BufferImageCopy],
) {
    let f = image_formats().lock().unwrap().get(&img.as_raw()).copied();
    for r in regions {
        match f.and_then(|f| copy_extent(f, r)) {
            Some((a, b)) => note_gpu_write_range(cb, dst, a, b - a),
            None => return note_gpu_write(cb, dst),
        }
    }
}

fn note_gpu_write(cb: vk::CommandBuffer, buf: vk::Buffer) {
    note_gpu_write_range(cb, buf, 0, vk::WHOLE_SIZE);
}

/// GPU writes bytes [at, at + len) of a buffer (len WHOLE_SIZE: to its end).
fn note_gpu_write_range(cb: vk::CommandBuffer, buf: vk::Buffer, at: u64, len: u64) {
    let Some(&(mem, off, size)) = buffer_memory().lock().unwrap().get(&buf.as_raw()) else {
        return;
    };
    if at >= size {
        return;
    }
    let len = if len == vk::WHOLE_SIZE {
        size - at
    } else {
        len.min(size - at)
    };
    gpu_writes()
        .lock()
        .unwrap()
        .entry(cb.as_raw())
        .or_default()
        .push((mem, off + at, len));
}

/// Copy finished GPU writes (submissions up to `upto`) into the shadows.
unsafe fn read_back(tw: &Twin, upto: u64) {
    let done: Vec<(u64, u64, u64, u64)> = {
        let mut f = in_flight().lock().unwrap();
        if f.is_empty() {
            return;
        }
        let (d, keep): (Vec<_>, Vec<_>) = f.drain(..).partition(|e| e.0 <= upto);
        *f = keep;
        d
    };
    let mems = state(tw).mems.lock().unwrap();
    for (_, mem, off, size) in done {
        let Some(m) = mems.get(&mem) else { continue };
        let (Some(real), false) = (m.mapped, m.shadow.is_null()) else {
            continue;
        };
        let n = size.min(m.size.saturating_sub(off)) as usize;
        std::ptr::copy_nonoverlapping(real.add(off as usize), m.shadow.add(off as usize), n);
        // Not written by the game: whole pages inside the range stay clean
        // (the driver mapping already holds these bytes).
        let p0 = (off + 4095) / 4096 * 4096;
        let p1 = (off + n as u64) / 4096 * 4096;
        if p1 > p0 {
            ResetWriteWatch(m.shadow.add(p0 as usize) as *mut c_void, (p1 - p0) as usize);
        }
        READBACK_BYTES.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Shared host memory: a GPU write into the shared block is done by the game
/// GPU alone (the twin's copy would land in the same RAM, possibly with
/// different values such as clipped query counts). Returns the game's
/// functions when the twin must skip the command.
unsafe fn twin_skips(cb: vk::CommandBuffer, buf: vk::Buffer) -> Option<&'static DeviceFns> {
    let (a, tw) = context(cb);
    let tw = tw?;
    let mem = buffer_memory().lock().unwrap().get(&buf.as_raw())?.0;
    state(tw)
        .mems
        .lock()
        .unwrap()
        .get(&mem)
        .filter(|m| m.twin_mem.as_raw() != 0)?;
    Some(a)
}

pub unsafe extern "system" fn cmd_copy_buffer(
    cb: vk::CommandBuffer,
    src: vk::Buffer,
    dst: vk::Buffer,
    n: u32,
    r: *const vk::BufferCopy,
) {
    if let Some(a) = twin_skips(cb, dst) {
        (a.vkCmdCopyBuffer.unwrap())(cb, src, dst, n, r);
        for c in std::slice::from_raw_parts(r, n as usize) {
            note_gpu_write_range(cb, dst, c.dst_offset, c.size);
        }
        return;
    }
    crate::gen::hooks::hook_vkCmdCopyBuffer(cb, src, dst, n, r);
    for c in std::slice::from_raw_parts(r, n as usize) {
        note_gpu_write_range(cb, dst, c.dst_offset, c.size);
    }
}

pub unsafe extern "system" fn cmd_copy_buffer2(
    cb: vk::CommandBuffer,
    info: *const vk::CopyBufferInfo2,
) {
    if let Some(a) = twin_skips(cb, (*info).dst_buffer) {
        (a.vkCmdCopyBuffer2.unwrap())(cb, info);
        let i = &*info;
        for c in std::slice::from_raw_parts(i.p_regions, i.region_count as usize) {
            note_gpu_write_range(cb, i.dst_buffer, c.dst_offset, c.size);
        }
        return;
    }
    crate::gen::hooks::hook_vkCmdCopyBuffer2(cb, info);
    let i = &*info;
    for c in std::slice::from_raw_parts(i.p_regions, i.region_count as usize) {
        note_gpu_write_range(cb, i.dst_buffer, c.dst_offset, c.size);
    }
}

pub unsafe extern "system" fn cmd_copy_image_to_buffer(
    cb: vk::CommandBuffer,
    img: vk::Image,
    layout: vk::ImageLayout,
    dst: vk::Buffer,
    n: u32,
    r: *const vk::BufferImageCopy,
) {
    if let Some(a) = twin_skips(cb, dst) {
        (a.vkCmdCopyImageToBuffer.unwrap())(cb, img, layout, dst, n, r);
        note_image_copy(cb, img, dst, std::slice::from_raw_parts(r, n as usize));
        return;
    }
    crate::gen::hooks::hook_vkCmdCopyImageToBuffer(cb, img, layout, dst, n, r);
    note_image_copy(cb, img, dst, std::slice::from_raw_parts(r, n as usize));
}

pub unsafe extern "system" fn cmd_copy_image_to_buffer2(
    cb: vk::CommandBuffer,
    info: *const vk::CopyImageToBufferInfo2,
) {
    if let Some(a) = twin_skips(cb, (*info).dst_buffer) {
        (a.vkCmdCopyImageToBuffer2.unwrap())(cb, info);
        note_gpu_write(cb, (*info).dst_buffer);
        return;
    }
    crate::gen::hooks::hook_vkCmdCopyImageToBuffer2(cb, info);
    note_gpu_write(cb, (*info).dst_buffer);
}

pub unsafe extern "system" fn cmd_copy_query_pool_results(
    cb: vk::CommandBuffer,
    pool: vk::QueryPool,
    first: u32,
    count: u32,
    dst: vk::Buffer,
    off: vk::DeviceSize,
    stride: vk::DeviceSize,
    flags: vk::QueryResultFlags,
) {
    if let Some(a) = twin_skips(cb, dst) {
        (a.vkCmdCopyQueryPoolResults.unwrap())(cb, pool, first, count, dst, off, stride, flags);
        note_gpu_write_range(cb, dst, off, stride * count as u64);
        return;
    }
    crate::gen::hooks::hook_vkCmdCopyQueryPoolResults(
        cb, pool, first, count, dst, off, stride, flags,
    );
    note_gpu_write_range(cb, dst, off, stride * count as u64);
}

pub unsafe extern "system" fn cmd_fill_buffer(
    cb: vk::CommandBuffer,
    dst: vk::Buffer,
    off: vk::DeviceSize,
    size: vk::DeviceSize,
    data: u32,
) {
    if let Some(a) = twin_skips(cb, dst) {
        (a.vkCmdFillBuffer.unwrap())(cb, dst, off, size, data);
        note_gpu_write_range(cb, dst, off, size);
        return;
    }
    crate::gen::hooks::hook_vkCmdFillBuffer(cb, dst, off, size, data);
    note_gpu_write_range(cb, dst, off, size);
}

pub unsafe extern "system" fn cmd_update_buffer(
    cb: vk::CommandBuffer,
    dst: vk::Buffer,
    off: vk::DeviceSize,
    size: vk::DeviceSize,
    data: *const c_void,
) {
    if let Some(a) = twin_skips(cb, dst) {
        (a.vkCmdUpdateBuffer.unwrap())(cb, dst, off, size, data);
        note_gpu_write_range(cb, dst, off, size);
        return;
    }
    crate::gen::hooks::hook_vkCmdUpdateBuffer(cb, dst, off, size, data);
    note_gpu_write_range(cb, dst, off, size);
    if CAMERA_SCAN.load(std::sync::atomic::Ordering::Relaxed) {
        scan_camera(data as *mut u8, 0, size);
    }
}

// ---- Camera search: where does the game keep its projection matrix? --------
//
// A perspective projection has P[0][0] = f / aspect and P[1][1] = f, with
// f = 1 / tan(fov_y / 2), at float 0 and float 5 of the matrix (row- or
// column-major alike), and zeros between them. While CAMERA_SCAN is on, every
// range the game wrote is scanned for that signature for the frame aspect.

pub static CAMERA_SCAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static CAMERA_ASPECT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn camera_hits() -> &'static Mutex<Vec<String>> {
    static H: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    H.get_or_init(Default::default)
}

unsafe fn scan_camera(base: *mut u8, start: u64, end: u64) {
    let aspect = f32::from_bits(CAMERA_ASPECT.load(std::sync::atomic::Ordering::Relaxed));
    if aspect <= 0.0 {
        return;
    }
    let mut hits = camera_hits().lock().unwrap();
    if hits.len() >= 40 {
        return;
    }
    let s = (start + 3) / 4 * 4;
    let mut o = s;
    while o + 64 <= end {
        let f = |i: u64| (base.add((o + i * 4) as usize) as *const f32).read_unaligned();
        let a = f(0);
        let b = f(5);
        let ok = |x: f32| x.is_finite() && x.abs() > 0.05 && x.abs() < 50.0;
        // Projection (b/a = aspect) or its inverse (a/b = aspect); either
        // sign (some engines flip y). Off-diagonals are not required to be 0
        // (combined view-projection matrices have none).
        let r = if ok(a) && ok(b) { (b / a).abs() } else { 0.0 };
        let kind = if (r - aspect).abs() < aspect * 0.002 {
            Some("projection-like")
        } else if r > 0.0 && (1.0 / r - aspect).abs() < aspect * 0.002 {
            Some("inverse-projection-like")
        } else {
            None
        };
        if let Some(kind) = kind {
            let fov = 2.0 * (1.0 / b.abs()).atan() * 180.0 / std::f32::consts::PI;
            let m: Vec<String> = (0..16).map(|i| format!("{:.4}", f(i))).collect();
            hits.push(format!(
                "{kind} at {:#x} (+{o:#x}): FOV from [1][1] {fov:.1} deg; [{}]",
                base as usize,
                m.join(", ")
            ));
            if hits.len() >= 40 {
                return;
            }
        }
        o += 4;
    }
}

/// Write what the scan found to layer.log (and reset it).
pub fn camera_report() {
    let mut hits = camera_hits().lock().unwrap();
    crate::log_line(format!(
        "Camera search: {} candidate projection matrices",
        hits.len()
    ));
    for h in hits.drain(..) {
        crate::log_line(format!("  {h}"));
    }
}

// ---- Reuse guard: never reset or begin what the twin still executes --------

/// The game command pool a game command buffer came from (0 if unknown).
pub fn pool_of(cb: u64) -> u64 {
    cb_pool().lock().unwrap().get(&cb).copied().unwrap_or(0)
}

fn cb_pool() -> &'static Mutex<HashMap<u64, u64>> {
    static M: OnceLock<Mutex<HashMap<u64, u64>>> = OnceLock::new();
    M.get_or_init(Default::default)
}

/// Twin serial of the last submission of each game command buffer.
fn cb_serials() -> &'static Mutex<HashMap<u64, u64>> {
    static M: OnceLock<Mutex<HashMap<u64, u64>>> = OnceLock::new();
    M.get_or_init(Default::default)
}

/// Twin serial of the last submission that used each game command pool.
fn pool_serials() -> &'static Mutex<HashMap<u64, u64>> {
    static M: OnceLock<Mutex<HashMap<u64, u64>>> = OnceLock::new();
    M.get_or_init(Default::default)
}

fn cb_serial(cb: vk::CommandBuffer) -> u64 {
    cb_serials()
        .lock()
        .unwrap()
        .get(&cb.as_raw())
        .copied()
        .unwrap_or(0)
}

pub unsafe extern "system" fn reset_command_pool(
    dev: vk::Device,
    pool: vk::CommandPool,
    flags: vk::CommandPoolResetFlags,
) -> vk::Result {
    let (a, tw) = ctx!(dev);
    if let Some(tw) = tw {
        // The twin's copies of the pool's command buffers must be done on
        // the twin's GPU (that also means submitted and recorded).
        let s = pool_serials()
            .lock()
            .unwrap()
            .get(&pool.as_raw())
            .copied()
            .unwrap_or(0);
        wait_serial(tw, s, "command pool reset");
        if crate::replay::deferring() && !crate::replay::pool_jobs() {
            crate::replay::drain_at("command pool reset");
        } else if crate::replay::deferring() {
            // Async replay: the reset is a job on the pool's own worker,
            // after the pool's earlier recording and before its next.
            let r = (a.vkResetCommandPool.unwrap())(dev, pool, flags);
            crate::replay::push_pool(pool.as_raw(), "reset command pool", move || {
                let tp = tw.map.read().unwrap().get(pool);
                if tp.as_raw() != 0 {
                    (tw.fns.vkResetCommandPool.unwrap())(tw.device, tp, flags);
                }
            });
            return r;
        }
    }
    crate::gen::hooks::hook_vkResetCommandPool(dev, pool, flags)
}

pub unsafe extern "system" fn destroy_command_pool(
    dev: vk::Device,
    pool: vk::CommandPool,
    alloc: *const vk::AllocationCallbacks,
) {
    let (_, tw) = ctx!(dev);
    if let Some(tw) = tw {
        crate::replay::drain_at("destroy command pool");
        crate::replay::invalidate_routes();
        let s = pool_serials()
            .lock()
            .unwrap()
            .remove(&pool.as_raw())
            .unwrap_or(0);
        wait_serial(tw, s, "command pool destroyed");
    }
    crate::gen::hooks::hook_vkDestroyCommandPool(dev, pool, alloc)
}

// ---- What faulted (VK_EXT_device_fault) ------------------------------------

/// The twin to ask about a device loss (the most recent one created).
pub static LAST_TWIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

unsafe fn report_fault() {
    let dev = LAST_TWIN.load(std::sync::atomic::Ordering::Relaxed);
    if dev == 0 {
        return;
    }
    let Some(ctx) = contexts()
        .read()
        .unwrap()
        .values()
        .find(|c| c.twin.as_ref().is_some_and(|t| t.device.as_raw() == dev))
        .copied()
    else {
        return;
    };
    let tw = ctx.twin.as_ref().unwrap();
    let Some(f) = tw.fns.vkGetDeviceFaultInfoEXT else {
        crate::log_line("Fault report: not available".into());
        return;
    };
    let mut counts = vk::DeviceFaultCountsEXT::default();
    let r = f(tw.device, &mut counts, std::ptr::null_mut());
    crate::log_line(format!(
        "Fault report: {r:?}, {} address records, {} vendor records",
        counts.address_info_count, counts.vendor_info_count
    ));
    let mut addrs =
        vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
    let mut vends =
        vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
    counts.vendor_binary_size = 0;
    let mut info = vk::DeviceFaultInfoEXT::default();
    info.p_address_infos = addrs.as_mut_ptr();
    info.p_vendor_infos = vends.as_mut_ptr();
    let r = f(tw.device, &mut counts, &mut info);
    let desc = info
        .description_as_c_str()
        .map(|c| c.to_string_lossy().into_owned())
        .unwrap_or_default();
    crate::log_line(format!("Fault report: {r:?}: {desc}"));
    for a in &addrs[..counts.address_info_count as usize] {
        crate::log_line(format!(
            "  address {:#x} (precision {:#x}): {:?}",
            a.reported_address, a.address_precision, a.address_type
        ));
    }
    for v in &vends[..counts.vendor_info_count as usize] {
        let d = v
            .description_as_c_str()
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_default();
        crate::log_line(format!(
            "  vendor: {d} (code {:#x}, data {:#x})",
            v.vendor_fault_code, v.vendor_fault_data
        ));
    }
}

/// A descriptor written as null on the twin because its handle has no twin
/// copy (first 12 logged, all counted).
pub static NULLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn note_null(what: String) {
    if NULLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        crate::log_line(format!("Twin GPU: descriptor {what}"));
    }
}

#[cfg(test)]
mod pick_twin_tests {
    use super::*;
    use vk::PhysicalDeviceType as T;

    /// This machine since the 5070 went in, in Vulkan order.
    fn rig() -> Vec<(T, String)> {
        vec![
            (T::DISCRETE_GPU, "NVIDIA GeForce RTX 5080".into()),
            (T::DISCRETE_GPU, "NVIDIA GeForce RTX 5070".into()),
            (T::INTEGRATED_GPU, "AMD Radeon(TM) Graphics".into()),
        ]
    }

    #[test]
    fn igpu_picks_integrated_even_after_a_second_discrete() {
        assert_eq!(
            pick_twin(&rig(), "NVIDIA GeForce RTX 5080", "igpu"),
            Some(2)
        );
    }

    #[test]
    fn dgpu_picks_the_other_discrete() {
        assert_eq!(
            pick_twin(&rig(), "NVIDIA GeForce RTX 5080", "dgpu"),
            Some(1)
        );
    }

    #[test]
    fn same_picks_the_game_gpu() {
        assert_eq!(
            pick_twin(&rig(), "NVIDIA GeForce RTX 5080", "same"),
            Some(0)
        );
    }

    #[test]
    fn igpu_without_integrated_falls_back_to_another_gpu() {
        let d = &rig()[..2];
        assert_eq!(pick_twin(d, "NVIDIA GeForce RTX 5080", "igpu"), Some(1));
    }

    #[test]
    fn dgpu_with_one_discrete_finds_nothing() {
        let d = vec![rig()[0].clone(), rig()[2].clone()];
        assert_eq!(pick_twin(&d, "NVIDIA GeForce RTX 5080", "dgpu"), None);
    }
}
