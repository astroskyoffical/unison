//! Split frame, step 1: exchange and stitch.
//!
//! The twin (second GPU) renders the frame too. At present, the bottom
//! `strip` rows of the twin's frame are copied to host memory, then into the
//! game GPU's swapchain image before it is shown. Every `MEASURE_EVERY`
//! frames the game GPU's own rows are read back first and compared with the
//! twin's (PSNR), which proves the stitched part is visually identical.
//!
//! This step proves the exchange path and the composite. Step 2 restricts
//! each GPU to its own region, which is where the speed comes from.

use crate::twin::{self, Twin};
use ash::vk;
use ash::vk::Handle;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const MEASURE_EVERY: u64 = 30;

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
    mem: vk::DeviceMemory,
    ptr: *mut u8,
}

struct Split {
    game_dev: vk::Device,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::Format,
    extent: vk::Extent2D,
    /// Rows the twin renders, at the bottom of the frame.
    strip: u32,
    family: u32,
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    upload: HostBuf,
    readback: HostBuf,
    t_pool: vk::CommandPool,
    t_cb: vk::CommandBuffer,
    t_fence: vk::Fence,
    t_buf: HostBuf,
    frames: u64,
    psnr: Option<f64>,
    cost_ms: f64,
}
unsafe impl Send for Split {}

fn splits() -> &'static Mutex<HashMap<u64, Split>> {
    static S: OnceLock<Mutex<HashMap<u64, Split>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

/// Swapchain images as the game sees them, recorded when it asks for them.
fn pending() -> &'static Mutex<HashMap<u64, (vk::Device, vk::SwapchainKHR, Vec<vk::Image>, vk::Format, vk::Extent2D)>> {
    static P: OnceLock<Mutex<HashMap<u64, (vk::Device, vk::SwapchainKHR, Vec<vk::Image>, vk::Format, vk::Extent2D)>>> = OnceLock::new();
    P.get_or_init(Default::default)
}

pub fn note_swapchain_images(tw: &Twin, dev: vk::Device, sc: vk::SwapchainKHR, images: &[vk::Image], format: vk::Format, extent: vk::Extent2D) {
    pending().lock().unwrap().insert(tw.device.as_raw(), (dev, sc, images.to_vec(), format, extent));
}

fn find_type(p: &vk::PhysicalDeviceMemoryProperties, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
    (0..p.memory_type_count).find(|&i| bits & (1 << i) != 0 && p.memory_types[i as usize].property_flags.contains(want))
}

unsafe fn host_buf(
    fns: &crate::gen::fns::DeviceFns,
    dev: vk::Device,
    props: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    cached: bool,
) -> Option<HostBuf> {
    let info = vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
    let mut buf = vk::Buffer::null();
    if (fns.vkCreateBuffer?)(dev, &info, std::ptr::null(), &mut buf) != vk::Result::SUCCESS {
        return None;
    }
    let mut req = vk::MemoryRequirements::default();
    (fns.vkGetBufferMemoryRequirements?)(dev, buf, &mut req);
    let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let ty = if cached { find_type(props, req.memory_type_bits, coherent | vk::MemoryPropertyFlags::HOST_CACHED) } else { None }
        .or_else(|| find_type(props, req.memory_type_bits, coherent))?;
    let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty);
    let mut mem = vk::DeviceMemory::null();
    if (fns.vkAllocateMemory?)(dev, &ai, std::ptr::null(), &mut mem) != vk::Result::SUCCESS {
        return None;
    }
    (fns.vkBindBufferMemory?)(dev, buf, mem, 0);
    let mut ptr = std::ptr::null_mut();
    if (fns.vkMapMemory?)(dev, mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty(), &mut ptr) != vk::Result::SUCCESS {
        return None;
    }
    Some(HostBuf { buf, mem, ptr: ptr as *mut u8 })
}

unsafe fn one_cb(fns: &crate::gen::fns::DeviceFns, dev: vk::Device, family: u32) -> Option<(vk::CommandPool, vk::CommandBuffer, vk::Fence)> {
    let pi = vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    let mut pool = vk::CommandPool::null();
    if (fns.vkCreateCommandPool?)(dev, &pi, std::ptr::null(), &mut pool) != vk::Result::SUCCESS {
        return None;
    }
    let ai = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
    let mut cb = vk::CommandBuffer::null();
    if (fns.vkAllocateCommandBuffers?)(dev, &ai, &mut cb) != vk::Result::SUCCESS {
        return None;
    }
    // Created below the loader: it needs the device's dispatch pointer.
    *(cb.as_raw() as *mut usize) = *(dev.as_raw() as *const usize);
    let mut fence = vk::Fence::null();
    (fns.vkCreateFence?)(dev, &vk::FenceCreateInfo::default(), std::ptr::null(), &mut fence);
    Some((pool, cb, fence))
}

unsafe fn setup(tw: &Twin, game: &crate::gen::fns::DeviceFns, q: vk::Queue, fraction: f32) -> Option<Split> {
    let (dev, sc, images, format, extent) = pending().lock().unwrap().get(&tw.device.as_raw()).cloned()?;
    let family = *families().lock().unwrap().get(&q.as_raw())?;
    let st = twin::state(tw);
    let strip = ((extent.height as f32 * fraction).round() as u32).clamp(1, extent.height);
    let size = extent.width as u64 * strip as u64 * 4;
    let (pool, cb, fence) = one_cb(game, dev, family)?;
    let upload = host_buf(game, dev, &st.game_mem_props, size, vk::BufferUsageFlags::TRANSFER_SRC, false)?;
    let readback = host_buf(game, dev, &st.game_mem_props, size, vk::BufferUsageFlags::TRANSFER_DST, true)?;
    let qf_b = tw.map.lock().unwrap().qf_b;
    let (t_pool, t_cb, t_fence) = one_cb(&tw.fns, tw.device, qf_b)?;
    let t_buf = host_buf(&tw.fns, tw.device, &st.mem_props, size, vk::BufferUsageFlags::TRANSFER_DST, true)?;
    crate::log_line(format!(
        "Split on: {} renders the bottom {strip} of {} rows ({:.0} %), stitched into the frame",
        st.name,
        extent.height,
        strip as f32 / extent.height as f32 * 100.0
    ));
    Some(Split {
        game_dev: dev,
        swapchain: sc,
        images,
        format,
        extent,
        strip,
        family,
        pool,
        cb,
        fence,
        upload,
        readback,
        t_pool,
        t_cb,
        t_fence,
        t_buf,
        frames: 0,
        psnr: None,
        cost_ms: 0.0,
    })
}

fn barrier(img: vk::Image, old: vk::ImageLayout, new: vk::ImageLayout, src: vk::AccessFlags, dst: vk::AccessFlags) -> vk::ImageMemoryBarrier<'static> {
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
        image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
        image_offset: vk::Offset3D { x: 0, y: (s.extent.height - s.strip) as i32, z: 0 },
        image_extent: vk::Extent3D { width: s.extent.width, height: s.strip, depth: 1 },
    }
}

/// PSNR of the colour channels (alpha ignored) of two RGBA8 strips.
fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let mut se = 0u64;
    let mut n = 0u64;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for c in 0..3 {
            let d = pa[c] as i64 - pb[c] as i64;
            se += (d * d) as u64;
        }
        n += 3;
    }
    if se == 0 {
        return f64::INFINITY;
    }
    let mse = se as f64 / n as f64;
    10.0 * (255.0f64 * 255.0 / mse).log10()
}

/// Status line for the Live page.
pub fn status(tw: &Twin) -> Option<String> {
    let g = splits().lock().unwrap();
    let s = g.get(&tw.device.as_raw())?;
    let quality = match s.psnr {
        Some(p) if p.is_infinite() => "identical to the 5080's pixels".to_string(),
        Some(p) => format!("PSNR {p:.1} dB vs the game GPU"),
        None => "measuring".to_string(),
    };
    Some(format!(
        "{} draws the bottom {} rows ({:.0} %), stitched in: {}; exchange {:.2} ms",
        twin::state(tw).name,
        s.strip,
        s.strip as f32 / s.extent.height as f32 * 100.0,
        quality,
        s.cost_ms
    ))
}

/// Before the game's present: stitch the twin's strip into the image.
/// Returns true when it submitted work that already waited on the present's
/// wait semaphores (the present must then wait on nothing).
pub unsafe fn before_present(tw: &Twin, game: &crate::gen::fns::DeviceFns, q: vk::Queue, info: &vk::PresentInfoKHR, fraction: f32, marker: bool) -> bool {
    if info.swapchain_count != 1 || fraction <= 0.0 {
        return false;
    }
    let t0 = Instant::now();
    let mut all = splits().lock().unwrap();
    let key = tw.device.as_raw();
    let sc = *info.p_swapchains;
    let stale = all.get(&key).map(|s| s.swapchain != sc).unwrap_or(true);
    if stale {
        all.remove(&key);
        match setup(tw, game, q, fraction) {
            Some(s) if s.swapchain == sc => {
                all.insert(key, s);
            }
            _ => return false,
        }
    }
    let s = all.get_mut(&key).unwrap();
    if !matches!(s.format, vk::Format::R8G8B8A8_UNORM | vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB | vk::Format::A2B10G10R10_UNORM_PACK32) {
        return false;
    }
    let idx = *info.p_image_indices as usize;
    let Some(&img) = s.images.get(idx) else { return false };
    let t_img = tw.map.lock().unwrap().get(img);
    if t_img.as_raw() == 0 {
        return false;
    }
    let size = s.extent.width as usize * s.strip as usize * 4;
    let reg = region(s);

    // 1. Twin: its frame is complete once its queue is idle; copy the strip out.
    let tf = &tw.fns;
    twin::wait_twin(tw, "split: twin frame");
    (tf.vkResetCommandBuffer.unwrap())(s.t_cb, vk::CommandBufferResetFlags::empty());
    (tf.vkBeginCommandBuffer.unwrap())(s.t_cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT));
    let to_src = barrier(t_img, vk::ImageLayout::PRESENT_SRC_KHR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::AccessFlags::MEMORY_WRITE, vk::AccessFlags::TRANSFER_READ);
    (tf.vkCmdPipelineBarrier.unwrap())(s.t_cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), 0, std::ptr::null(), 0, std::ptr::null(), 1, &to_src);
    if crate::split_test() {
        // Test: paint the twin's image magenta first (proves the read-back).
        let b = barrier(t_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags::TRANSFER_READ, vk::AccessFlags::TRANSFER_WRITE);
        (tf.vkCmdPipelineBarrier.unwrap())(s.t_cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), 0, std::ptr::null(), 0, std::ptr::null(), 1, &b);
        let colour = vk::ClearColorValue { float32: [1.0, 0.0, 1.0, 1.0] };
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        (tf.vkCmdClearColorImage.unwrap())(s.t_cb, t_img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &colour, 1, &range);
        let b = barrier(t_img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ);
        (tf.vkCmdPipelineBarrier.unwrap())(s.t_cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), 0, std::ptr::null(), 0, std::ptr::null(), 1, &b);
    }
    (tf.vkCmdCopyImageToBuffer.unwrap())(s.t_cb, t_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, s.t_buf.buf, 1, &reg);
    let back = barrier(t_img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR, vk::AccessFlags::TRANSFER_READ, vk::AccessFlags::MEMORY_READ);
    let host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
    (tf.vkCmdPipelineBarrier.unwrap())(s.t_cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::BOTTOM_OF_PIPE, vk::DependencyFlags::empty(), 1, &host, 0, std::ptr::null(), 1, &back);
    (tf.vkEndCommandBuffer.unwrap())(s.t_cb);
    let tsub = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&s.t_cb));
    (tf.vkResetFences.unwrap())(tw.device, 1, &s.t_fence);
    {
        let _q = twin::queue_lock();
        (tf.vkQueueSubmit.unwrap())(tw.queue_b, 1, &tsub, s.t_fence);
    }
    twin::wait_fence(tw, s.t_fence, "split: strip copy");

    // 2. Host: twin strip -> game upload buffer (one CPU copy for now; the
    //    zero-copy shared-RAM path replaces it next).
    std::ptr::copy_nonoverlapping(s.t_buf.ptr, s.upload.ptr, size);
    if marker {
        // A 2-row line on the seam, to see where the twin's part starts.
        let row = s.extent.width as usize * 4;
        for i in 0..(2 * row).min(size) / 4 {
            let p = s.upload.ptr.add(i * 4);
            *p = 255;
            *p.add(1) = 0;
            *p.add(2) = 255;
        }
    }

    // 3. Game GPU: (read back its own strip,) then write the twin's strip.
    s.frames += 1;
    let measure = s.frames % MEASURE_EVERY == 1;
    let cb = s.cb;
    (game.vkResetCommandBuffer.unwrap())(cb, vk::CommandBufferResetFlags::empty());
    (game.vkBeginCommandBuffer.unwrap())(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT));
    if measure {
        let b = barrier(img, vk::ImageLayout::PRESENT_SRC_KHR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::AccessFlags::MEMORY_WRITE, vk::AccessFlags::TRANSFER_READ);
        (game.vkCmdPipelineBarrier.unwrap())(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), 0, std::ptr::null(), 0, std::ptr::null(), 1, &b);
        (game.vkCmdCopyImageToBuffer.unwrap())(cb, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, s.readback.buf, 1, &reg);
        let b = barrier(img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags::TRANSFER_READ, vk::AccessFlags::TRANSFER_WRITE);
        (game.vkCmdPipelineBarrier.unwrap())(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), 0, std::ptr::null(), 0, std::ptr::null(), 1, &b);
    } else {
        let b = barrier(img, vk::ImageLayout::PRESENT_SRC_KHR, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags::MEMORY_WRITE, vk::AccessFlags::TRANSFER_WRITE);
        (game.vkCmdPipelineBarrier.unwrap())(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), 0, std::ptr::null(), 0, std::ptr::null(), 1, &b);
    }
    (game.vkCmdCopyBufferToImage.unwrap())(cb, s.upload.buf, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, 1, &reg);
    let b = barrier(img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR, vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::MEMORY_READ);
    let host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
    (game.vkCmdPipelineBarrier.unwrap())(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::BOTTOM_OF_PIPE, vk::DependencyFlags::empty(), 1, &host, 0, std::ptr::null(), 1, &b);
    (game.vkEndCommandBuffer.unwrap())(cb);
    let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; info.wait_semaphore_count as usize];
    let mut sub = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb));
    if info.wait_semaphore_count > 0 {
        sub.wait_semaphore_count = info.wait_semaphore_count;
        sub.p_wait_semaphores = info.p_wait_semaphores;
        sub.p_wait_dst_stage_mask = stages.as_ptr();
    }
    (game.vkResetFences.unwrap())(s.game_dev, 1, &s.fence);
    if (game.vkQueueSubmit.unwrap())(q, 1, &sub, s.fence) != vk::Result::SUCCESS {
        return false;
    }
    (game.vkWaitForFences.unwrap())(s.game_dev, 1, &s.fence, vk::TRUE, u64::MAX);

    if measure {
        let a = std::slice::from_raw_parts(s.readback.ptr, size);
        let b = std::slice::from_raw_parts(s.t_buf.ptr, size);
        s.psnr = Some(psnr(a, b));
        // Diagnostics: brightness of both strips, and both written as PPM
        // pictures next to the live status (overwritten each measurement).
        let mean = |v: &[u8]| v.chunks_exact(4).map(|p| p[0] as u64 + p[1] as u64 + p[2] as u64).sum::<u64>() as f64 / (v.len() / 4 * 3).max(1) as f64;
        if s.frames < MEASURE_EVERY * 4 {
            crate::log_line(format!(
                "Twin commands so far: {} recorded, {} dropped (no twin command buffer); CPU-written data synced: {:.1} MB",
                twin::CMDS.load(std::sync::atomic::Ordering::Relaxed),
                twin::NO_CB.load(std::sync::atomic::Ordering::Relaxed),
                twin::SYNC_BYTES.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6
            ));
            let alpha = |v: &[u8]| v.chunks_exact(4).map(|p| p[3] as u64).sum::<u64>() as f64 / (v.len() / 4).max(1) as f64;
            crate::log_line(format!(
                "Split check: game strip mean {:.1} (alpha {:.0}), twin strip mean {:.1} (alpha {:.0}), PSNR {:.1} dB",
                mean(a),
                alpha(a),
                mean(b),
                alpha(b),
                s.psnr.unwrap()
            ));
        }
        if let Some(dir) = std::env::var_os("UNISON_LIVE").map(std::path::PathBuf::from).and_then(|p| p.parent().map(|d| d.to_path_buf())) {
            let bgr = matches!(s.format, vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB);
            for (name, v) in [("split-game.ppm", a), ("split-twin.ppm", b)] {
                let mut out = format!("P6\n{} {}\n255\n", s.extent.width, s.strip).into_bytes();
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
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    s.cost_ms = if s.cost_ms == 0.0 { ms } else { s.cost_ms * 0.9 + ms * 0.1 };
    let _ = (s.family, s.pool, s.t_pool);
    true
}
