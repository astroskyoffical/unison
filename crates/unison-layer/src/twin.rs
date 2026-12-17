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
        H::from_raw(self.handles.get(&raw).copied().unwrap_or(0))
    }
    pub fn put(&mut self, game: u64, twin: u64) {
        if game != 0 {
            self.handles.insert(game, twin);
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

/// The twin returned an error where the game's GPU succeeded.
pub fn note_mismatch(call: &str, r: vk::Result) {
    static SEEN: OnceLock<Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    let seen = SEEN.get_or_init(Default::default);
    if seen.lock().unwrap().insert(call.to_string()) {
        crate::log_line(format!("Twin GPU: {call} failed with {r:?} (first time)"));
    }
}
