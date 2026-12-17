//! Alternate-frame rendering (split lab): every other frame is drawn by the
//! second GPU. Draw calls are skipped on the GPU that does not own the
//! frame being recorded; everything else (uploads, copies, barriers, render
//! pass begin/end) runs on both, so both keep the game's data current. At
//! present the second GPU's frames are copied in whole (a 100 % band).
//!
//! Frame ownership switches at each present: commands recorded after the
//! present of frame N belong to frame N+1.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// Command buffers inside a scene pass (frame-shaped). Only those draws
/// alternate: off-screen passes (minimap, shadow maps, render-to-texture
/// that later frames reuse) draw on both GPUs, so both copies stay current.
fn scene() -> &'static Mutex<crate::twin::FastMap<u64, bool>> {
    static S: OnceLock<Mutex<crate::twin::FastMap<u64, bool>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

pub fn pass_begin(cb: u64, is_scene: bool) {
    PASSES.fetch_add(1, Ordering::Relaxed);
    if is_scene {
        SCENE_PASSES.fetch_add(1, Ordering::Relaxed);
    }
    if ON.load(Ordering::Relaxed) {
        scene().lock().unwrap().insert(cb, is_scene);
    }
}

pub fn pass_end(cb: u64) {
    if ON.load(Ordering::Relaxed) {
        scene().lock().unwrap().remove(&cb);
    }
}

#[inline]
fn in_scene(cb: u64) -> bool {
    scene().lock().unwrap().get(&cb).copied().unwrap_or(false)
}

/// Diagnostics: skips per GPU, secondaries marked, scene passes seen.
pub static GAME_SKIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static TWIN_SKIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SECONDARIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SCENE_PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// AFR on (live setting `afr`).
pub static ON: AtomicBool = AtomicBool::new(false);
/// The frame being recorded now is the second GPU's.
pub static TWIN_FRAME: AtomicBool = AtomicBool::new(false);

/// The game's GPU skips this draw (the frame is the second GPU's).
#[inline]
pub fn skip_game(cb: u64) -> bool {
    let r = ON.load(Ordering::Relaxed) && TWIN_FRAME.load(Ordering::Relaxed) && in_scene(cb);
    if r {
        GAME_SKIPS.fetch_add(1, Ordering::Relaxed);
    }
    r
}

/// The second GPU skips this draw (the frame is the game GPU's).
#[inline]
pub fn skip_twin(cb: u64) -> bool {
    let r = ON.load(Ordering::Relaxed) && !TWIN_FRAME.load(Ordering::Relaxed) && in_scene(cb);
    if r {
        TWIN_SKIPS.fetch_add(1, Ordering::Relaxed);
    }
    r
}
