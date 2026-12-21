//! Where the second GPU's time goes: GPU timestamps around every twin
//! command buffer and every rendering pass, for 60 frames, grouped by pass
//! size. Started by the `profile` setting; the result is written to
//! twin-profile.json next to the live status and summarised in layer.log.

use crate::twin::{self, Twin};
use ash::vk;
use ash::vk::Handle;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

const CAP: u32 = 32768;
const FRAMES: u32 = 60;

pub static ON: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy)]
enum Kind {
    Cb,
    Pass(u32, u32),
}

struct Entry {
    kind: Kind,
    a: u32,
    b: u32,
}

#[derive(Default)]
struct P {
    pool: u64,
    next: u32,
    entries: Vec<Entry>,
    open_cb: HashMap<u64, u32>,
    open_pass: HashMap<u64, (u32, u32, u32)>,
    frames: u32,
    period_ns: f64,
}

fn p() -> &'static Mutex<P> {
    static S: OnceLock<Mutex<P>> = OnceLock::new();
    S.get_or_init(Default::default)
}

fn alloc(p: &mut P) -> Option<u32> {
    if p.next >= CAP {
        return None;
    }
    p.next += 1;
    Some(p.next - 1)
}

/// Start a profile: a fresh, reset query pool on the twin.
pub unsafe fn start(tw: &Twin) {
    let f = &tw.fns;
    let mut g = p().lock().unwrap();
    if g.pool == 0 {
        let ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(CAP);
        let mut pool = vk::QueryPool::null();
        if (f.vkCreateQueryPool.unwrap())(tw.device, &ci, std::ptr::null(), &mut pool)
            != vk::Result::SUCCESS
        {
            crate::log_line("Profile: no query pool on the twin".into());
            return;
        }
        g.pool = pool.as_raw();
        let st = twin::state(tw);
        g.period_ns = st
            .instance
            .get_physical_device_properties(st.pd)
            .limits
            .timestamp_period as f64;
    }
    // Reset the pool with a one-off command buffer on the twin's queue.
    let family = tw.map.lock().unwrap().qf_b;
    let pi = vk::CommandPoolCreateInfo::default().queue_family_index(family);
    let mut cp = vk::CommandPool::null();
    (f.vkCreateCommandPool.unwrap())(tw.device, &pi, std::ptr::null(), &mut cp);
    let ai = vk::CommandBufferAllocateInfo::default()
        .command_pool(cp)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let mut cb = vk::CommandBuffer::null();
    (f.vkAllocateCommandBuffers.unwrap())(tw.device, &ai, &mut cb);
    *(cb.as_raw() as *mut usize) = *(tw.device.as_raw() as *const usize);
    (f.vkBeginCommandBuffer.unwrap())(cb, &vk::CommandBufferBeginInfo::default());
    (f.vkCmdResetQueryPool.unwrap())(cb, vk::QueryPool::from_raw(g.pool), 0, CAP);
    (f.vkEndCommandBuffer.unwrap())(cb);
    let mut fence = vk::Fence::null();
    (f.vkCreateFence.unwrap())(
        tw.device,
        &vk::FenceCreateInfo::default(),
        std::ptr::null(),
        &mut fence,
    );
    {
        let _q = twin::queue_lock();
        (f.vkQueueSubmit.unwrap())(
            tw.queue_b,
            1,
            &vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb)),
            fence,
        );
    }
    twin::wait_fence(tw, fence, "profile: reset");
    (f.vkDestroyFence.unwrap())(tw.device, fence, std::ptr::null());
    (f.vkDestroyCommandPool.unwrap())(tw.device, cp, std::ptr::null());
    g.next = 0;
    g.entries.clear();
    g.open_cb.clear();
    g.open_pass.clear();
    g.frames = 0;
    ON.store(true, Ordering::Release);
    crate::log_line(format!("Profile: timing the twin for {FRAMES} frames"));
}

unsafe fn stamp(
    tw: &Twin,
    tb: vk::CommandBuffer,
    pool: u64,
    idx: u32,
    stage: vk::PipelineStageFlags,
) {
    (tw.fns.vkCmdWriteTimestamp.unwrap())(tb, stage, vk::QueryPool::from_raw(pool), idx);
}

pub unsafe fn cb_begin(tw: &Twin, tb: vk::CommandBuffer) {
    if !ON.load(Ordering::Acquire) {
        return;
    }
    let mut g = p().lock().unwrap();
    if let Some(i) = alloc(&mut g) {
        stamp(tw, tb, g.pool, i, vk::PipelineStageFlags::TOP_OF_PIPE);
        g.open_cb.insert(tb.as_raw(), i);
    }
}

pub unsafe fn cb_end(tw: &Twin, tb: vk::CommandBuffer) {
    if !ON.load(Ordering::Acquire) {
        return;
    }
    let mut g = p().lock().unwrap();
    let Some(a) = g.open_cb.remove(&tb.as_raw()) else {
        return;
    };
    if let Some(b) = alloc(&mut g) {
        stamp(tw, tb, g.pool, b, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
        g.entries.push(Entry {
            kind: Kind::Cb,
            a,
            b,
        });
    }
}

pub unsafe fn pass_begin(tw: &Twin, tb: vk::CommandBuffer, w: u32, h: u32) {
    if !ON.load(Ordering::Acquire) {
        return;
    }
    let mut g = p().lock().unwrap();
    if let Some(i) = alloc(&mut g) {
        stamp(tw, tb, g.pool, i, vk::PipelineStageFlags::TOP_OF_PIPE);
        g.open_pass.insert(tb.as_raw(), (i, w, h));
    }
}

pub unsafe fn pass_end(tw: &Twin, tb: vk::CommandBuffer) {
    if !ON.load(Ordering::Acquire) {
        return;
    }
    let mut g = p().lock().unwrap();
    let Some((a, w, h)) = g.open_pass.remove(&tb.as_raw()) else {
        return;
    };
    if let Some(b) = alloc(&mut g) {
        stamp(tw, tb, g.pool, b, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
        g.entries.push(Entry {
            kind: Kind::Pass(w, h),
            a,
            b,
        });
    }
}

/// After each present (the twin is idle then): count frames, and after
/// FRAMES read every timestamp and write the profile.
pub unsafe fn frame_done(tw: &Twin, frame_w: u32, frame_h: u32) {
    if !ON.load(Ordering::Acquire) {
        return;
    }
    let mut g = p().lock().unwrap();
    g.frames += 1;
    if g.frames < FRAMES && g.next < CAP - 64 {
        return;
    }
    ON.store(false, Ordering::Release);
    let n = g.next as usize;
    // (value, available) pairs; entries of never-submitted command buffers
    // stay unavailable and are left out.
    let mut data = vec![0u64; n * 2];
    let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
    (tw.fns.vkGetQueryPoolResults.unwrap())(
        tw.device,
        vk::QueryPool::from_raw(g.pool),
        0,
        n as u32,
        data.len() * 8,
        data.as_mut_ptr() as *mut _,
        16,
        flags,
    );
    let ms = |e: &Entry| -> Option<f64> {
        let (va, aa) = (data[e.a as usize * 2], data[e.a as usize * 2 + 1]);
        let (vb, ab) = (data[e.b as usize * 2], data[e.b as usize * 2 + 1]);
        (aa != 0 && ab != 0 && vb >= va).then(|| (vb - va) as f64 * g.period_ns / 1e6)
    };
    let frames = g.frames.max(1) as f64;
    let mut cb_total = 0.0;
    let mut by_size: HashMap<(u32, u32), (u32, f64)> = HashMap::new();
    for e in &g.entries {
        let Some(t) = ms(e) else { continue };
        match e.kind {
            Kind::Cb => cb_total += t,
            Kind::Pass(w, h) => {
                let s = by_size.entry((w, h)).or_default();
                s.0 += 1;
                s.1 += t;
            }
        }
    }
    let pass_total: f64 = by_size.values().map(|v| v.1).sum();
    let mut sizes: Vec<((u32, u32), (u32, f64))> = by_size.into_iter().collect();
    sizes.sort_by(|a, b| b.1 .1.partial_cmp(&a.1 .1).unwrap());
    let frame_size: f64 = sizes
        .iter()
        .filter(|(k, _)| *k == (frame_w, frame_h))
        .map(|v| v.1 .1)
        .sum();
    crate::log_line(format!(
        "Profile ({} frames): twin GPU busy {:.2} ms/frame; rendering passes {:.2} ms (frame-size {:.2} ms, other sizes {:.2} ms); outside passes (compute, copies) {:.2} ms",
        g.frames,
        cb_total / frames,
        pass_total / frames,
        frame_size / frames,
        (pass_total - frame_size) / frames,
        (cb_total - pass_total) / frames
    ));
    for ((w, h), (count, t)) in sizes.iter().take(8) {
        crate::log_line(format!(
            "  passes {w}x{h}: {:.1} per frame, {:.2} ms/frame",
            *count as f64 / frames,
            t / frames
        ));
    }
    let j = serde_json::json!({
        "frames": g.frames,
        "frame": [frame_w, frame_h],
        "busy_ms": cb_total / frames,
        "pass_ms": pass_total / frames,
        "frame_size_pass_ms": frame_size / frames,
        "other_pass_ms": (pass_total - frame_size) / frames,
        "outside_pass_ms": (cb_total - pass_total) / frames,
        "sizes": sizes.iter().map(|((w, h), (c, t))| serde_json::json!({"w": w, "h": h, "per_frame": *c as f64 / frames, "ms": t / frames})).collect::<Vec<_>>(),
    });
    if let Some(path) = std::env::var_os("UNISON_LIVE")
        .map(std::path::PathBuf::from)
        .map(|p| p.with_file_name("twin-profile.json"))
    {
        let _ = std::fs::write(path, j.to_string());
    }
}
