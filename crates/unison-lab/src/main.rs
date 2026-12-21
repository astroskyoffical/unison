//! Unison lab: multi-GPU rendering experiments on real hardware.
//!
//! Vulkan devices of any vendors render a synthetic frame in two steps: a
//! heavy "render" step and a light "resolve" step that blends with the
//! previous frame's history (what a TAA pass carries between frames). Data
//! moves between GPUs through blocks of system RAM imported into every
//! device (VK_EXT_external_memory_host): each GPU's copy engine reads and
//! writes the same memory and the CPU copies nothing.
//!
//! Shaders use integer maths only, so every vendor must produce the same
//! bits: each mode is checked frame by frame against a single-GPU reference
//! before it is timed.
//!
//! Experiments:
//! - `modes`: split-frame (row split chosen by measurement), AFR with
//!   history kept on the display GPU, AFR with history moving.
//! - `scaling`: extra busy work ("ballast") makes the display GPU exactly as
//!   slow as the helper, then 2x, 4x... faster: measures how much of the
//!   ideal gain survives at each speed ratio, so pairs of GPUs that are not
//!   in this machine (two iGPUs, a 5080 + 5070) can be extrapolated.
//! - `stream`: the display GPU renders the game, a second GPU compresses
//!   frames for streaming straight from system RAM, with the GPU port of
//!   unison-core's lossless tile codec; sizes must match the Rust encoder
//!   byte for byte.

use anyhow::{anyhow, bail, Context, Result};
use ash::vk;
use serde::Serialize;
use std::time::Instant;
use unison_core::codec::{med_pack_encode, ImageView};

mod analyze;

const RENDER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/render.spv"));
const RESOLVE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/resolve.spv"));
const BALLAST_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ballast.spv"));
const MEDSIZE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/medsize.spv"));
/// Motion-compensated history codec passes, in this order:
/// encode = size, scan, offsets, pack, upload; decode = download, doffsets, unpack.
const MC_SPV: [&[u8]; 8] = [
    include_bytes!(concat!(env!("OUT_DIR"), "/mc_size.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/mc_scan.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/mc_offsets.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/mc_pack.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/mc_upload.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/mc_download.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/mc_doffsets.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/mc_unpack.spv")),
];
/// Camera motion of the lab scene per frame: history content moves by
/// (+3, +1) pixels; games supply this as motion vectors.
const MOTION: (u32, u32) = (3, 1);

#[derive(Clone, Copy)]
struct Buf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

/// A block of ordinary system RAM imported into every GPU.
struct HostShared {
    ptr: *mut u8,
    layout: std::alloc::Layout,
    per_gpu: Vec<Buf>,
}

impl HostShared {
    fn bytes(&self, len: usize) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, len) }
    }
    fn words(&self, n: usize) -> &[u32] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u32, n) }
    }
}

struct Gpu {
    name: String,
    vendor: u32,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    mem: vk::PhysicalDeviceMemoryProperties,
    host_align: u64,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    render: vk::Pipeline,
    resolve: vk::Pipeline,
    ballast: vk::Pipeline,
    desc_pool: vk::DescriptorPool,
    /// One descriptor set per frame slot: cur[slot], hist, out, scratch.
    sets: Vec<vk::DescriptorSet>,
    cur: Vec<Buf>,
    hist: Buf,
    out: Buf,
    display: Buf,
    scratch: Buf,
    /// Codec pipeline: binding 0 frame, binding 1 bit counts.
    ms_set_layout: vk::DescriptorSetLayout,
    ms_layout: vk::PipelineLayout,
    medsize: vk::Pipeline,
    ms_pool: vk::DescriptorPool,
    ms_sets: Vec<vk::DescriptorSet>,
    sizes_dev: Buf,
    /// Motion-compensated history codec: hist, base, meta, GPU stream, shared stream.
    mc_set_layout: vk::DescriptorSetLayout,
    mc_layout: vk::PipelineLayout,
    mc_pipes: Vec<vk::Pipeline>,
    mc_pool: vk::DescriptorPool,
    mc_set: vk::DescriptorSet,
    /// The last history both GPUs hold identically (the codec's reference).
    hist_prev: Buf,
    meta: Buf,
    dev_stream: Buf,
    /// Ballast iterations per pixel added to every render task (0 = none).
    ballast_iters: u32,
    busy: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    frame: u32,
    width: u32,
    height: u32,
    row0: u32,
    row1: u32,
    iters: u32,
    /// 0 = noisy test image, 1 = smooth scene like a rendered game frame.
    scene: u32,
}

const H_HIST: usize = 0;
const H_OUT: usize = 1;
const H_READ: usize = 2;
const H_SIZES: usize = 3;
const H_STREAM: usize = 4; // 3 blocks
const STREAM_SLOTS: usize = 3;
const H_MC: usize = H_STREAM + STREAM_SLOTS;
const H_FIXED: usize = H_MC + 1;

struct Lab {
    _entry: ash::Entry,
    instance: ash::Instance,
    gpus: Vec<Gpu>,
    width: u32,
    height: u32,
    iters: u32,
    slots: usize,
    batch: usize,
    scene: u32,
    /// Send history between GPUs with the motion-compensated codec.
    compress_history: bool,
    /// Compressed history transfers and their total bytes.
    mc_transfers: u64,
    mc_bytes: u64,
    /// Frame whose history is the shared codec base (None = zeros), and the
    /// shift the last encode used.
    mc_base: Option<u32>,
    mc_shift: (u32, u32),
    hosts: Vec<HostShared>,
}

fn frame_bytes(w: u32, h: u32) -> u64 {
    w as u64 * h as u64 * 4
}

fn tile_channels(w: u32, h: u32) -> u32 {
    w.div_ceil(8) * h.div_ceil(8) * 4
}

fn find_memory(
    mem: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    want: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..mem.memory_type_count).find(|&i| {
        bits & (1 << i) != 0 && mem.memory_types[i as usize].property_flags.contains(want)
    })
}

unsafe fn make_buffer(
    device: &ash::Device,
    mem: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    flags: vk::MemoryPropertyFlags,
) -> Result<Buf> {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST;
    let buffer = device.create_buffer(
        &vk::BufferCreateInfo::default().size(size).usage(usage),
        None,
    )?;
    let req = device.get_buffer_memory_requirements(buffer);
    let ty = find_memory(mem, req.memory_type_bits, flags)
        .ok_or_else(|| anyhow!("no memory type with {flags:?}"))?;
    let memory = device.allocate_memory(
        &vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty),
        None,
    )?;
    device.bind_buffer_memory(buffer, memory, 0)?;
    Ok(Buf { buffer, memory })
}

unsafe fn storage_layout(device: &ash::Device, n: u32) -> Result<vk::DescriptorSetLayout> {
    let bindings: Vec<_> = (0..n)
        .map(|b| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    Ok(device.create_descriptor_set_layout(
        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
        None,
    )?)
}

unsafe fn write_set(device: &ash::Device, set: vk::DescriptorSet, bufs: &[Buf]) {
    let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs
        .iter()
        .map(|b| {
            [vk::DescriptorBufferInfo::default()
                .buffer(b.buffer)
                .range(vk::WHOLE_SIZE)]
        })
        .collect();
    let writes: Vec<_> = infos
        .iter()
        .enumerate()
        .map(|(i, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(info)
        })
        .collect();
    device.update_descriptor_sets(&writes, &[]);
}

impl Gpu {
    unsafe fn new(
        instance: &ash::Instance,
        pd: vk::PhysicalDevice,
        width: u32,
        height: u32,
        slots: usize,
    ) -> Result<Gpu> {
        let props = instance.get_physical_device_properties(pd);
        let name = props
            .device_name_as_c_str()
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_default();
        let exts = instance.enumerate_device_extension_properties(pd)?;
        let host_ext = ash::ext::external_memory_host::NAME;
        if !exts
            .iter()
            .any(|e| e.extension_name_as_c_str().ok() == Some(host_ext))
        {
            bail!("{name} has no {host_ext:?}; the lab needs it to share system RAM between GPUs");
        }
        let mut host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host_props);
        instance.get_physical_device_properties2(pd, &mut props2);
        let host_align = host_props.min_imported_host_pointer_alignment;

        let family = instance
            .get_physical_device_queue_family_properties(pd)
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| anyhow!("{name}: no compute queue"))? as u32;
        let prio = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&prio)];
        let ext_names = [host_ext.as_ptr()];
        let device = instance.create_device(
            pd,
            &vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_info)
                .enabled_extension_names(&ext_names),
            None,
        )?;
        let queue = device.get_device_queue(family, 0);
        let pool = device.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )?;
        let cb = device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )?[0];
        let fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
        let mem = instance.get_physical_device_memory_properties(pd);

        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(std::mem::size_of::<Push>() as u32)];
        let set_layout = storage_layout(&device, 4)?;
        let layout = device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&[set_layout])
                .push_constant_ranges(&ranges),
            None,
        )?;
        let ms_set_layout = storage_layout(&device, 2)?;
        let ms_layout = device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&[ms_set_layout])
                .push_constant_ranges(&ranges),
            None,
        )?;
        let pipeline = |spv: &[u8], layout: vk::PipelineLayout| -> Result<vk::Pipeline> {
            let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
            let module = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout);
            let p = device
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
                .map_err(|(_, e)| e)?[0];
            device.destroy_shader_module(module, None);
            Ok(p)
        };
        let render = pipeline(RENDER_SPV, layout)?;
        let resolve = pipeline(RESOLVE_SPV, layout)?;
        let ballast = pipeline(BALLAST_SPV, layout)?;
        let medsize = pipeline(MEDSIZE_SPV, ms_layout)?;
        let mc_set_layout = storage_layout(&device, 5)?;
        let mc_layout = device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&[mc_set_layout])
                .push_constant_ranges(&ranges),
            None,
        )?;
        let mc_pipes = MC_SPV
            .iter()
            .map(|spv| pipeline(spv, mc_layout))
            .collect::<Result<Vec<_>>>()?;

        let size = frame_bytes(width, height);
        let local = |n: u64| make_buffer(&device, &mem, n, vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let cur = (0..slots)
            .map(|_| local(size))
            .collect::<Result<Vec<_>>>()?;
        let hist = local(size)?;
        let out = local(size)?;
        let display = local(size)?;
        let scratch = local(4096)?;
        let sizes_dev = local(tile_channels(width, height) as u64 * 4)?;
        let hist_prev = local(size)?;
        let meta = local(tile_channels(width, height) as u64 * 8)?;
        let dev_stream = local(size * 2)?;
        let mc_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(5)];
        let mc_pool = device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&mc_sizes),
            None,
        )?;

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(4 * slots as u32)];
        let desc_pool = device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(slots as u32)
                .pool_sizes(&pool_sizes),
            None,
        )?;
        let layouts = vec![set_layout; slots];
        let sets = device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(desc_pool)
                .set_layouts(&layouts),
        )?;
        for (slot, &set) in sets.iter().enumerate() {
            write_set(&device, set, &[cur[slot], hist, out, scratch]);
        }
        let ms_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(16)];
        let ms_pool = device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(8)
                .pool_sizes(&ms_sizes),
            None,
        )?;

        Ok(Gpu {
            name,
            vendor: props.vendor_id,
            device,
            queue,
            pool,
            cb,
            fence,
            mem,
            host_align,
            set_layout,
            layout,
            render,
            resolve,
            ballast,
            desc_pool,
            sets,
            cur,
            hist,
            out,
            display,
            scratch,
            ms_set_layout,
            ms_layout,
            medsize,
            ms_pool,
            ms_sets: Vec::new(),
            sizes_dev,
            mc_set_layout,
            mc_layout,
            mc_pipes,
            mc_pool,
            mc_set: vk::DescriptorSet::null(),
            hist_prev,
            meta,
            dev_stream,
            ballast_iters: 0,
            busy: false,
        })
    }

    unsafe fn add_ms_set(&mut self, frame: Buf, sizes: Buf) -> Result<()> {
        let set = self.device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.ms_pool)
                .set_layouts(&[self.ms_set_layout]),
        )?[0];
        write_set(&self.device, set, &[frame, sizes]);
        self.ms_sets.push(set);
        Ok(())
    }

    unsafe fn begin(&self) -> Result<()> {
        self.device
            .reset_command_buffer(self.cb, vk::CommandBufferResetFlags::empty())?;
        self.device.begin_command_buffer(
            self.cb,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        Ok(())
    }

    unsafe fn barrier(&self) {
        let all = vk::AccessFlags::SHADER_READ
            | vk::AccessFlags::SHADER_WRITE
            | vk::AccessFlags::TRANSFER_READ
            | vk::AccessFlags::TRANSFER_WRITE;
        let b = [vk::MemoryBarrier::default()
            .src_access_mask(all)
            .dst_access_mask(all | vk::AccessFlags::HOST_READ)];
        self.device.cmd_pipeline_barrier(
            self.cb,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &b,
            &[],
            &[],
        );
    }

    unsafe fn push_bytes(push: &Push) -> &[u8] {
        std::slice::from_raw_parts(
            push as *const Push as *const u8,
            std::mem::size_of::<Push>(),
        )
    }

    /// Render (`resolve` = false) rows `row0..row1`, plus ballast if set; or
    /// resolve the whole frame.
    unsafe fn dispatch(&self, resolve: bool, slot: usize, push: Push) {
        let pipe = if resolve { self.resolve } else { self.render };
        self.device
            .cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, pipe);
        self.device.cmd_bind_descriptor_sets(
            self.cb,
            vk::PipelineBindPoint::COMPUTE,
            self.layout,
            0,
            &[self.sets[slot]],
            &[],
        );
        self.device.cmd_push_constants(
            self.cb,
            self.layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            Self::push_bytes(&push),
        );
        let rows = if resolve {
            push.height
        } else {
            push.row1 - push.row0
        };
        self.device
            .cmd_dispatch(self.cb, push.width.div_ceil(8), rows.div_ceil(8), 1);
        self.barrier();
        if !resolve && self.ballast_iters > 0 {
            let b = Push {
                iters: self.ballast_iters,
                ..push
            };
            self.device
                .cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, self.ballast);
            self.device.cmd_push_constants(
                self.cb,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                Self::push_bytes(&b),
            );
            self.device
                .cmd_dispatch(self.cb, push.width.div_ceil(8), rows.div_ceil(8), 1);
            self.barrier();
        }
    }

    /// Motion-compensated history codec. `encode`: hist vs hist_prev ->
    /// stream in shared RAM; otherwise rebuild hist from stream + hist_prev.
    unsafe fn mc(&self, encode: bool, frame: u32, width: u32, height: u32, shift: (u32, u32)) {
        let tc = tile_channels(width, height);
        let groups = tc / 64;
        let words = (frame_bytes(width, height) * 2 / 4) as u32;
        let push = Push {
            frame,
            width,
            height,
            row0: shift.0,
            row1: shift.1,
            iters: groups,
            scene: 0,
        };
        let steps: Vec<(usize, u32)> = if encode {
            self.device
                .cmd_fill_buffer(self.cb, self.dev_stream.buffer, 0, vk::WHOLE_SIZE, 0);
            self.barrier();
            vec![
                (0, tc.div_ceil(64)),
                (1, 1),
                (2, groups.div_ceil(64)),
                (3, tc.div_ceil(64)),
                (4, words.div_ceil(256)),
            ]
        } else {
            vec![
                (5, words.div_ceil(256)),
                (6, groups.div_ceil(64)),
                (7, tc.div_ceil(64)),
            ]
        };
        for (pi, n) in steps {
            self.device.cmd_bind_pipeline(
                self.cb,
                vk::PipelineBindPoint::COMPUTE,
                self.mc_pipes[pi],
            );
            self.device.cmd_bind_descriptor_sets(
                self.cb,
                vk::PipelineBindPoint::COMPUTE,
                self.mc_layout,
                0,
                &[self.mc_set],
                &[],
            );
            self.device.cmd_push_constants(
                self.cb,
                self.mc_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                Self::push_bytes(&push),
            );
            self.device.cmd_dispatch(self.cb, n, 1, 1);
            self.barrier();
        }
    }

    /// Bit counts of the lossless tile codec for the frame bound in `ms_sets[set]`.
    unsafe fn codec_size(&self, set: usize, push: Push) {
        self.device
            .cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, self.medsize);
        self.device.cmd_bind_descriptor_sets(
            self.cb,
            vk::PipelineBindPoint::COMPUTE,
            self.ms_layout,
            0,
            &[self.ms_sets[set]],
            &[],
        );
        self.device.cmd_push_constants(
            self.cb,
            self.ms_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            Self::push_bytes(&push),
        );
        self.device.cmd_dispatch(
            self.cb,
            tile_channels(push.width, push.height).div_ceil(64),
            1,
            1,
        );
        self.barrier();
    }

    unsafe fn copy(&self, src: Buf, dst: Buf, offset: u64, size: u64) {
        if size == 0 {
            return;
        }
        let region = [vk::BufferCopy::default()
            .src_offset(offset)
            .dst_offset(offset)
            .size(size)];
        self.device
            .cmd_copy_buffer(self.cb, src.buffer, dst.buffer, &region);
        self.barrier();
    }

    unsafe fn submit(&mut self) -> Result<()> {
        self.device.end_command_buffer(self.cb)?;
        let cbs = [self.cb];
        self.device.queue_submit(
            self.queue,
            &[vk::SubmitInfo::default().command_buffers(&cbs)],
            self.fence,
        )?;
        self.busy = true;
        Ok(())
    }

    /// True once the last submission has finished (and resets the fence).
    unsafe fn poll(&mut self) -> Result<bool> {
        if !self.busy {
            return Ok(true);
        }
        if self.device.get_fence_status(self.fence)? {
            self.device.reset_fences(&[self.fence])?;
            self.busy = false;
            return Ok(true);
        }
        Ok(false)
    }

    unsafe fn wait(&mut self) -> Result<()> {
        if self.busy {
            self.device.wait_for_fences(&[self.fence], true, u64::MAX)?;
            self.device.reset_fences(&[self.fence])?;
            self.busy = false;
        }
        Ok(())
    }
}

impl HostShared {
    /// Allocate `size` bytes of system RAM and import it into every GPU.
    unsafe fn new(instance: &ash::Instance, gpus: &[Gpu], size: u64) -> Result<HostShared> {
        let align = gpus
            .iter()
            .map(|g| g.host_align)
            .max()
            .unwrap_or(4096)
            .max(4096) as usize;
        let size = (size as usize).div_ceil(align) * align;
        let layout = std::alloc::Layout::from_size_align(size, align)?;
        let ptr = std::alloc::alloc_zeroed(layout);
        if ptr.is_null() {
            bail!("out of memory");
        }
        let mut per_gpu = Vec::new();
        for g in gpus {
            let ext = ash::ext::external_memory_host::Device::new(instance, &g.device);
            let handle = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
            let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
            (ext.fp().get_memory_host_pointer_properties_ext)(
                g.device.handle(),
                handle,
                ptr as *const _,
                &mut hp,
            )
            .result()
            .with_context(|| format!("{}: host pointer not importable", g.name))?;
            let mut ext_info = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let buffer = g.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size as u64)
                    .usage(usage)
                    .push_next(&mut ext_info),
                None,
            )?;
            let req = g.device.get_buffer_memory_requirements(buffer);
            let bits = req.memory_type_bits & hp.memory_type_bits;
            let ty = find_memory(
                &g.mem,
                bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .or_else(|| find_memory(&g.mem, bits, vk::MemoryPropertyFlags::HOST_VISIBLE))
            .or_else(|| find_memory(&g.mem, bits, vk::MemoryPropertyFlags::empty()))
            .ok_or_else(|| anyhow!("{}: no memory type accepts the host block", g.name))?;
            let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
                .handle_type(handle)
                .host_pointer(ptr as *mut _);
            let memory = g
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(size as u64)
                        .memory_type_index(ty)
                        .push_next(&mut import),
                    None,
                )
                .with_context(|| format!("{}: importing host memory failed", g.name))?;
            g.device.bind_buffer_memory(buffer, memory, 0)?;
            per_gpu.push(Buf { buffer, memory });
        }
        Ok(HostShared {
            ptr,
            layout,
            per_gpu,
        })
    }
}

/// What happens to one frame: which GPU renders which rows, who resolves.
#[derive(Clone, Debug)]
struct FramePlan {
    renders: Vec<(usize, u32, u32)>,
    resolve: usize,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Job {
    /// Render tasks `first..first + count` of this GPU, submitted together.
    Render(usize, usize),
    Resolve(usize),
    Present(usize),
}

fn fnv(data: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl Lab {
    unsafe fn new(width: u32, height: u32, iters: u32, slots: usize, batch: usize) -> Result<Lab> {
        let entry = ash::Entry::load()?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"unison-lab")
            .api_version(vk::make_api_version(0, 1, 2, 0));
        let instance = entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )?;
        let mut pds = instance.enumerate_physical_devices()?;
        // Display GPU first: discrete before integrated.
        pds.sort_by_key(|&pd| {
            (instance.get_physical_device_properties(pd).device_type
                != vk::PhysicalDeviceType::DISCRETE_GPU) as u8
        });
        let mut gpus = Vec::new();
        for pd in pds {
            gpus.push(Gpu::new(&instance, pd, width, height, slots)?);
        }
        if gpus.is_empty() {
            bail!("no Vulkan GPU");
        }
        let fb = frame_bytes(width, height);
        let mut hosts = Vec::new();
        for i in 0..(H_FIXED + slots) {
            let size = match i {
                H_SIZES => tile_channels(width, height) as u64 * 4,
                H_MC => fb * 2,
                _ => fb,
            };
            hosts.push(HostShared::new(&instance, &gpus, size)?);
        }
        // Codec sets: 0 = this GPU's output -> its own bit counts;
        // 1..=3 = shared stream frame j -> shared bit counts.
        for g in 0..gpus.len() {
            let (out, sizes) = (gpus[g].out, gpus[g].sizes_dev);
            gpus[g].add_ms_set(out, sizes)?;
            for j in 0..STREAM_SLOTS {
                gpus[g].add_ms_set(hosts[H_STREAM + j].per_gpu[g], hosts[H_SIZES].per_gpu[g])?;
            }
        }
        for g in 0..gpus.len() {
            let gpu = &mut gpus[g];
            let set = gpu.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(gpu.mc_pool)
                    .set_layouts(&[gpu.mc_set_layout]),
            )?[0];
            write_set(
                &gpu.device,
                set,
                &[
                    gpu.hist,
                    gpu.hist_prev,
                    gpu.meta,
                    gpu.dev_stream,
                    hosts[H_MC].per_gpu[g],
                ],
            );
            gpu.mc_set = set;
        }
        Ok(Lab {
            _entry: entry,
            instance,
            gpus,
            width,
            height,
            iters,
            slots,
            batch: batch.max(1),
            scene: 0,
            compress_history: false,
            mc_transfers: 0,
            mc_bytes: 0,
            mc_base: None,
            mc_shift: (0, 0),
            hosts,
        })
    }

    fn host(&self, i: usize, g: usize) -> Buf {
        self.hosts[i].per_gpu[g]
    }

    fn host_cur(&self, slot: usize, g: usize) -> Buf {
        self.hosts[H_FIXED + slot].per_gpu[g]
    }

    fn push(&self, frame: u32, row0: u32, row1: u32) -> Push {
        Push {
            frame,
            width: self.width,
            height: self.height,
            row0,
            row1,
            iters: self.iters,
            scene: self.scene,
        }
    }

    fn fb(&self) -> u64 {
        frame_bytes(self.width, self.height)
    }

    /// Run `frames` frames following `plan`. With `verify`, every presented
    /// frame is read back and hashed.
    unsafe fn run(
        &mut self,
        frames: u32,
        plan: &dyn Fn(u32) -> FramePlan,
        verify: bool,
    ) -> Result<(f64, Vec<u64>)> {
        let n = frames as usize;
        let plans: Vec<FramePlan> = (0..frames).map(plan).collect();
        let fb = self.fb();
        let row_bytes = self.width as u64 * 4;
        let ng = self.gpus.len();
        let gpu_renders: Vec<Vec<(usize, u32, u32)>> = (0..ng)
            .map(|g| {
                plans
                    .iter()
                    .enumerate()
                    .flat_map(|(k, p)| {
                        p.renders
                            .iter()
                            .filter(move |r| r.0 == g)
                            .map(move |r| (k, r.1, r.2))
                    })
                    .collect()
            })
            .collect();
        let mut render_next = vec![0usize; ng];
        let mut renders_left: Vec<usize> = plans.iter().map(|p| p.renders.len()).collect();
        let mut resolved = 0usize;
        let mut resolving = false;
        let mut presented: Vec<bool> = plans.iter().map(|p| p.resolve == 0).collect();
        let mut out_owner: Option<usize> = None;
        let mut hashes = vec![0u64; n];
        let mut job: Vec<Option<Job>> = vec![None; ng];
        if self.compress_history {
            // Both GPUs start from the same (all zero) codec base.
            for gpu in &mut self.gpus {
                gpu.begin()?;
                gpu.device
                    .cmd_fill_buffer(gpu.cb, gpu.hist_prev.buffer, 0, vk::WHOLE_SIZE, 0);
                gpu.submit()?;
                gpu.wait()?;
            }
            self.mc_base = None;
        }
        let start = Instant::now();

        loop {
            let mut progress = false;
            for g in 0..ng {
                if !self.gpus[g].poll()? {
                    continue;
                }
                if let Some(j) = job[g].take() {
                    progress = true;
                    match j {
                        Job::Render(first, count) => {
                            for &(k, _, _) in &gpu_renders[g][first..first + count] {
                                renders_left[k] -= 1;
                            }
                        }
                        Job::Resolve(k) => {
                            resolved += 1;
                            resolving = false;
                            if self.compress_history && k + 1 < n && plans[k + 1].resolve != g {
                                let words = self.hosts[H_MC].words(1)[0] as u64;
                                let groups = tile_channels(self.width, self.height) as u64 / 64;
                                self.mc_transfers += 1;
                                self.mc_bytes += (1 + groups + words) * 4;
                            }
                            if verify && plans[k].resolve == 0 {
                                hashes[k] = fnv(self.hosts[H_READ].bytes(fb as usize));
                            }
                        }
                        Job::Present(k) => {
                            presented[k] = true;
                            if verify {
                                hashes[k] = fnv(self.hosts[H_READ].bytes(fb as usize));
                            }
                        }
                    }
                }
            }
            if resolved == n && presented.iter().all(|&p| p) {
                break;
            }
            for g in 0..ng {
                if self.gpus[g].busy {
                    continue;
                }
                // 1. The display GPU shows frames another GPU resolved.
                if g == 0 {
                    if let Some(k) = out_owner.filter(|&k| k < resolved && !presented[k]) {
                        let (src, read) = (self.host(H_OUT, 0), self.host(H_READ, 0));
                        let gpu = &mut self.gpus[0];
                        gpu.begin()?;
                        gpu.copy(src, gpu.display, 0, fb);
                        if verify {
                            gpu.copy(gpu.display, read, 0, fb);
                        }
                        gpu.submit()?;
                        job[0] = Some(Job::Present(k));
                        progress = true;
                        continue;
                    }
                }
                // 2. Resolve the next frame, in order.
                if !resolving
                    && resolved < n
                    && plans[resolved].resolve == g
                    && renders_left[resolved] == 0
                {
                    let k = resolved;
                    let out_free = g == 0 || out_owner.map_or(true, |f| presented[f]);
                    if out_free {
                        let slot = k % self.slots;
                        let p = self.push(k as u32, 0, self.height);
                        let prev_other = k > 0 && plans[k - 1].resolve != g;
                        let next_other = k + 1 < n && plans[k + 1].resolve != g;
                        let host_cur = self.host_cur(slot, g);
                        let (hh, ho, hr) = (
                            self.host(H_HIST, g),
                            self.host(H_OUT, g),
                            self.host(H_READ, g),
                        );
                        let (compress, w, hgt) = (self.compress_history, self.width, self.height);
                        let recv_shift = self.mc_shift;
                        let send_shift = match self.mc_base {
                            Some(b) => (MOTION.0 * (k as u32 - b), MOTION.1 * (k as u32 - b)),
                            None => (0, 0),
                        };
                        let gpu = &mut self.gpus[g];
                        gpu.begin()?;
                        for &(rg, r0, r1) in &plans[k].renders {
                            if rg != g {
                                gpu.copy(
                                    host_cur,
                                    gpu.cur[slot],
                                    r0 as u64 * row_bytes,
                                    (r1 - r0) as u64 * row_bytes,
                                );
                            }
                        }
                        if prev_other {
                            if compress {
                                // History k-1 = shared base shifted by the motion since + the residual.
                                gpu.mc(false, k as u32, w, hgt, recv_shift);
                                gpu.copy(gpu.hist, gpu.hist_prev, 0, fb);
                            } else {
                                gpu.copy(hh, gpu.hist, 0, fb);
                            }
                        }
                        gpu.dispatch(true, slot, p);
                        if next_other {
                            if compress {
                                gpu.mc(true, k as u32, w, hgt, send_shift);
                                gpu.copy(gpu.hist, gpu.hist_prev, 0, fb);
                            } else {
                                gpu.copy(gpu.hist, hh, 0, fb);
                            }
                        }
                        if g != 0 {
                            gpu.copy(gpu.out, ho, 0, fb);
                            out_owner = Some(k);
                        } else if verify {
                            gpu.copy(gpu.out, hr, 0, fb);
                        }
                        gpu.submit()?;
                        if compress && next_other {
                            self.mc_base = Some(k as u32);
                            self.mc_shift = send_shift;
                        }
                        job[g] = Some(Job::Resolve(k));
                        resolving = true;
                        progress = true;
                        continue;
                    }
                }
                // 3. Render ahead, up to `slots` frames past the last resolved
                // one, `batch` frames' tasks per submission.
                let first = render_next[g];
                let count = gpu_renders[g][first..]
                    .iter()
                    .take(self.batch)
                    .take_while(|&&(k, _, _)| k < resolved + self.slots)
                    .count();
                if count > 0 {
                    let tasks: Vec<(usize, u32, u32)> =
                        gpu_renders[g][first..first + count].to_vec();
                    let extra: Vec<(Buf, bool, Push)> = tasks
                        .iter()
                        .map(|&(k, r0, r1)| {
                            (
                                self.host_cur(k % self.slots, g),
                                plans[k].resolve != g,
                                self.push(k as u32, r0, r1),
                            )
                        })
                        .collect();
                    let slots = self.slots;
                    let gpu = &mut self.gpus[g];
                    gpu.begin()?;
                    for (&(k, r0, r1), &(host_cur, to_host, p)) in tasks.iter().zip(&extra) {
                        let slot = k % slots;
                        gpu.dispatch(false, slot, p);
                        if to_host {
                            gpu.copy(
                                gpu.cur[slot],
                                host_cur,
                                r0 as u64 * row_bytes,
                                (r1 - r0) as u64 * row_bytes,
                            );
                        }
                    }
                    gpu.submit()?;
                    job[g] = Some(Job::Render(first, count));
                    render_next[g] += count;
                    progress = true;
                }
            }
            if !progress && self.gpus.iter().all(|g| !g.busy) {
                bail!("scheduler stalled at frame {resolved}");
            }
            if !progress {
                std::thread::yield_now();
            }
        }
        Ok((start.elapsed().as_secs_f64() * 1e3 / frames as f64, hashes))
    }

    /// Copy speed between each GPU's own memory and the shared system RAM.
    unsafe fn link_bench(&mut self) -> Result<Vec<LinkResult>> {
        let fb = self.fb();
        let reps = 20u64;
        let mut out = Vec::new();
        for g in 0..self.gpus.len() {
            let host = self.host(H_OUT, g);
            let mut gbps = [0.0; 2];
            for (dir, slot) in gbps.iter_mut().enumerate() {
                let gpu = &mut self.gpus[g];
                gpu.begin()?;
                for _ in 0..reps {
                    if dir == 0 {
                        gpu.copy(gpu.out, host, 0, fb);
                    } else {
                        gpu.copy(host, gpu.out, 0, fb);
                    }
                }
                let t = Instant::now();
                gpu.submit()?;
                gpu.wait()?;
                *slot = (fb * reps) as f64 / t.elapsed().as_secs_f64() / 1e9;
            }
            out.push(LinkResult {
                gpu: self.gpus[g].name.clone(),
                to_host_gbps: gbps[0],
                from_host_gbps: gbps[1],
            });
        }
        Ok(out)
    }

    /// Bytes the Rust reference encoder produces for an RGBA8 frame.
    fn rust_codec_bytes(&self, frame: &[u8]) -> usize {
        let view = ImageView {
            data: frame,
            width: self.width,
            height: self.height,
            word_bytes: 1,
            channels: 4,
            float: false,
        };
        med_pack_encode(&view).len()
    }

    /// Bytes implied by the GPU's per-tile bit counts (16-byte header + bitstream).
    fn gpu_codec_bytes(&self, bits: &[u32]) -> usize {
        16 + (bits.iter().map(|&b| b as u64).sum::<u64>().div_ceil(8)) as usize
    }

    unsafe fn destroy(self) {
        let Lab {
            instance,
            mut gpus,
            hosts,
            ..
        } = self;
        for g in &mut gpus {
            let _ = g.wait();
        }
        for h in &hosts {
            for (g, b) in h.per_gpu.iter().enumerate() {
                gpus[g].device.destroy_buffer(b.buffer, None);
                gpus[g].device.free_memory(b.memory, None);
            }
        }
        for g in &gpus {
            let d = &g.device;
            for b in g.cur.iter().chain([
                &g.hist,
                &g.out,
                &g.display,
                &g.scratch,
                &g.sizes_dev,
                &g.hist_prev,
                &g.meta,
                &g.dev_stream,
            ]) {
                d.destroy_buffer(b.buffer, None);
                d.free_memory(b.memory, None);
            }
            for p in [g.render, g.resolve, g.ballast, g.medsize]
                .iter()
                .chain(g.mc_pipes.iter())
            {
                d.destroy_pipeline(*p, None);
            }
            d.destroy_pipeline_layout(g.mc_layout, None);
            d.destroy_descriptor_pool(g.mc_pool, None);
            d.destroy_descriptor_set_layout(g.mc_set_layout, None);
            d.destroy_pipeline_layout(g.layout, None);
            d.destroy_pipeline_layout(g.ms_layout, None);
            d.destroy_descriptor_pool(g.desc_pool, None);
            d.destroy_descriptor_pool(g.ms_pool, None);
            d.destroy_descriptor_set_layout(g.set_layout, None);
            d.destroy_descriptor_set_layout(g.ms_set_layout, None);
            d.destroy_fence(g.fence, None);
            d.destroy_command_pool(g.pool, None);
            d.destroy_device(None);
        }
        instance.destroy_instance(None);
        for h in hosts {
            std::alloc::dealloc(h.ptr, h.layout);
        }
    }
}

#[derive(Serialize)]
struct LinkResult {
    gpu: String,
    to_host_gbps: f64,
    from_host_gbps: f64,
}

#[derive(Serialize, Clone, Debug)]
struct ModeResult {
    mode: String,
    ms_per_frame: f64,
    speedup: f64,
    ideal_speedup: f64,
    /// Share of the ideal extra speed actually reached: (speedup - 1) / (ideal - 1).
    efficiency: f64,
    exact_frames: u32,
    verified_frames: u32,
    note: String,
}

#[derive(Serialize)]
struct ScalingPoint {
    /// Display GPU speed / helper speed, as measured.
    ratio: f64,
    ballast_iters: u32,
    display_ms: f64,
    helper_ms: f64,
    modes: Vec<ModeResult>,
}

#[derive(Serialize)]
struct StreamResult {
    variant: String,
    stream_every: u32,
    display_ms_per_frame: f64,
    game_fps: f64,
    frames: u32,
    encoded: u32,
    dropped: u32,
    helper_ms_per_encode: Option<f64>,
    checked: u32,
    matches_rust_encoder: u32,
    compressed_ratio: Option<f64>,
}

#[derive(Serialize, Default)]
struct Report {
    width: u32,
    height: u32,
    iterations: u32,
    gpus: Vec<String>,
    links: Vec<LinkResult>,
    single_ms: Vec<f64>,
    single_exact: Vec<u32>,
    modes: Vec<ModeResult>,
    scaling: Vec<ScalingPoint>,
    stream: Vec<StreamResult>,
}

struct Args {
    width: u32,
    height: u32,
    iters: u32,
    frames: u32,
    verify_frames: u32,
    slots: usize,
    batch: usize,
    experiment: String,
    ratios: Vec<f64>,
    stream_iters: u32,
    scene: u32,
    dump_frames: u32,
    dump_dir: String,
    out: Option<String>,
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        width: 1920,
        height: 1080,
        iters: 1024,
        frames: 480,
        verify_frames: 24,
        slots: 128,
        batch: 16,
        experiment: "all".into(),
        ratios: vec![1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
        stream_iters: 4096,
        scene: 0,
        dump_frames: 24,
        dump_dir: "target/dumps".into(),
        out: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().ok_or_else(|| anyhow!("{k} needs a value"));
        match k.as_str() {
            "--width" => a.width = v()?.parse()?,
            "--height" => a.height = v()?.parse()?,
            "--iters" => a.iters = v()?.parse()?,
            "--frames" => a.frames = v()?.parse()?,
            "--verify-frames" => a.verify_frames = v()?.parse()?,
            "--slots" => a.slots = v()?.parse()?,
            "--batch" => a.batch = v()?.parse()?,
            "--experiment" => a.experiment = v()?,
            "--ratios" => {
                a.ratios = v()?
                    .split(',')
                    .map(|s| s.trim().parse())
                    .collect::<Result<_, _>>()?
            }
            "--stream-iters" => a.stream_iters = v()?.parse()?,
            "--scene" => {
                a.scene = match v()?.as_str() {
                    "noisy" => 0,
                    "smooth" => 1,
                    other => bail!("unknown scene {other} (noisy or smooth)"),
                }
            }
            "--dump-frames" => a.dump_frames = v()?.parse()?,
            "--dump-dir" => a.dump_dir = v()?,
            "--out" => a.out = Some(v()?),
            "--help" | "-h" => {
                println!(
                    "unison-lab [--experiment all|modes|scaling|stream|dump|analyze] [--scene noisy|smooth] [--dump-frames 24] [--dump-dir target/dumps] [--width 1920] [--height 1080] [--iters 1024] [--frames 480]\n           [--verify-frames 24] [--slots 128] [--batch 16] [--ratios 1,2,4,8,16,32] [--stream-iters 4096] [--out report.json]"
                );
                std::process::exit(0);
            }
            _ => bail!("unknown argument {k}"),
        }
    }
    if a.slots == 0 || a.frames == 0 || a.verify_frames == 0 {
        bail!("slots, frames and verify-frames must be at least 1");
    }
    Ok(a)
}

/// Weighted round robin: frame k goes to the GPU furthest behind its share.
fn assign(k: u32, speeds: &[f64]) -> usize {
    let total: f64 = speeds.iter().sum();
    let mut best = 0;
    let mut best_lag = f64::MIN;
    for (g, s) in speeds.iter().enumerate() {
        let share = s / total;
        let lag = (k as f64 + 1.0) * share - (k as f64 * share).floor();
        if lag > best_lag {
            best_lag = lag;
            best = g;
        }
    }
    best
}

/// Frames for about `budget_ms` of run time at `ms_per_frame`.
fn frames_for(ms_per_frame: f64, budget_ms: f64, max: u32) -> u32 {
    ((budget_ms / ms_per_frame.max(0.01)) as u32).clamp(16, max)
}

fn count_exact(hashes: &[u64], reference: &[u64]) -> u32 {
    hashes.iter().zip(reference).filter(|(x, y)| x == y).count() as u32
}

/// Measure split-frame candidates (helper takes the top `r` rows) and keep
/// the fastest. Candidates are near the speed-proportional split, also
/// snapped to multiples of 8 rows (the 8 x 8 workgroup size).
unsafe fn calibrate_split(
    lab: &mut Lab,
    speeds: &[f64],
    frames: u32,
    verbose: bool,
) -> Result<(u32, Vec<(u32, f64)>)> {
    let h = lab.height;
    let prop = h as f64 * speeds[1] / (speeds[0] + speeds[1]);
    let snap = |x: f64| ((x / 8.0).round() as u32 * 8).max(8);
    let mut cand: Vec<u32> = vec![
        prop.round() as u32,
        snap(prop * 0.6),
        snap(prop * 0.8),
        snap(prop),
        snap(prop * 1.2),
        snap(prop) + 8,
        snap(prop).saturating_sub(8),
        8,
        4,
        2,
    ];
    cand.retain(|&r| r >= 1 && r < h - 8);
    cand.sort();
    cand.dedup();
    let mut sweep = Vec::new();
    for &r in &cand {
        let plan = move |_k: u32| FramePlan {
            renders: vec![(1, 0, r), (0, r, h)],
            resolve: 0,
        };
        let (ms, _) = lab.run(frames, &plan, false)?;
        if verbose {
            println!("    helper rows {:>4}: {:>8.3} ms/frame", r, ms);
        }
        sweep.push((r, ms));
    }
    let best = sweep
        .iter()
        .min_by(|x, y| x.1.total_cmp(&y.1))
        .map(|x| x.0)
        .unwrap_or(8);
    Ok((best, sweep))
}

/// Time and verify split-frame (calibrated), AFR with history on the
/// display GPU, and AFR with history moving.
unsafe fn measure_modes(
    lab: &mut Lab,
    a: &Args,
    reference: &[u64],
    display_ms: f64,
    helper_ms: f64,
    verbose: bool,
) -> Result<Vec<ModeResult>> {
    let h = lab.height;
    let speeds = vec![1.0 / display_ms, 1.0 / helper_ms];
    let ideal = 1.0 + display_ms / helper_ms;
    let pair_ms = display_ms / ideal;
    let frames = frames_for(pair_ms, 3000.0, a.frames);
    let (rows, _) = calibrate_split(lab, &speeds, (frames / 2).max(16), verbose)?;
    let sp = speeds.clone();
    let sp2 = speeds.clone();
    let sp3 = speeds.clone();
    let cases: Vec<(String, Box<dyn Fn(u32) -> FramePlan>, String)> = vec![
        (
            "split-frame".into(),
            Box::new(move |_k| FramePlan {
                renders: vec![(1, 0, rows), (0, rows, h)],
                resolve: 0,
            }),
            format!(
                "helper renders the top {rows} rows (chosen by measurement); history never moves"
            ),
        ),
        (
            "afr, history on display GPU".into(),
            Box::new(move |k| FramePlan {
                renders: vec![(assign(k, &sp), 0, h)],
                resolve: 0,
            }),
            "whole frames shared by speed; every resolve on the display GPU".into(),
        ),
        (
            "afr, history moves".into(),
            Box::new(move |k| {
                let g = assign(k, &sp2);
                FramePlan {
                    renders: vec![(g, 0, h)],
                    resolve: g,
                }
            }),
            "whole frames shared by speed; history copied between GPUs".into(),
        ),
        (
            "afr, history moves, compressed".into(),
            Box::new(move |k| {
                let g = assign(k, &sp3);
                FramePlan {
                    renders: vec![(g, 0, h)],
                    resolve: g,
                }
            }),
            "as above; history sent as a motion-compensated lossless delta".into(),
        ),
    ];
    let mut out = Vec::new();
    for (name, plan, note) in cases {
        lab.compress_history = name.ends_with("compressed");
        lab.mc_transfers = 0;
        lab.mc_bytes = 0;
        let (_, hashes) = lab.run(a.verify_frames, plan.as_ref(), true)?;
        let exact = count_exact(&hashes, reference);
        let (ms, _) = lab.run(frames, plan.as_ref(), false)?;
        let note = if lab.compress_history && lab.mc_transfers > 0 {
            let avg = lab.mc_bytes as f64 / lab.mc_transfers as f64;
            format!(
                "{note}; {:.0} KB per transfer, {:.1}:1",
                avg / 1024.0,
                lab.fb() as f64 / avg
            )
        } else {
            note
        };
        lab.compress_history = false;
        let speedup = display_ms / ms;
        out.push(ModeResult {
            mode: name,
            ms_per_frame: ms,
            speedup,
            ideal_speedup: ideal,
            efficiency: (speedup - 1.0) / (ideal - 1.0),
            exact_frames: exact,
            verified_frames: a.verify_frames,
            note,
        });
    }
    Ok(out)
}

fn print_modes(modes: &[ModeResult]) {
    for r in modes {
        println!(
            "  {:<32} {:>8.3} ms/frame  x{:.3} of ideal x{:.3}  ({:>5.1} % of the possible gain)  same as reference {}/{}",
            r.mode,
            r.ms_per_frame,
            r.speedup,
            r.ideal_speedup,
            r.efficiency * 100.0,
            r.exact_frames,
            r.verified_frames
        );
        if r.note.contains("KB per transfer") {
            println!("      {}", r.note);
        }
    }
}

/// Single-GPU frame time on GPU `g` (with its current ballast) and its hashes.
unsafe fn single(
    lab: &mut Lab,
    g: usize,
    frames: u32,
    verify_frames: u32,
) -> Result<(f64, Vec<u64>)> {
    let h = lab.height;
    let plan = move |_k: u32| FramePlan {
        renders: vec![(g, 0, h)],
        resolve: g,
    };
    let (_, hashes) = lab.run(verify_frames, &plan, true)?;
    let (ms, _) = lab.run(frames, &plan, false)?;
    Ok((ms, hashes))
}

/// Ballast that makes GPU 0 take `target_ms` per frame (two corrections).
unsafe fn tune_ballast(lab: &mut Lab, base_ms: f64, target_ms: f64) -> Result<(u32, f64)> {
    let h = lab.height;
    let plan = move |_k: u32| FramePlan {
        renders: vec![(0, 0, h)],
        resolve: 0,
    };
    let mut b = ((target_ms / base_ms - 1.0) * lab.iters as f64).max(0.0);
    let mut ms = base_ms;
    for _ in 0..3 {
        lab.gpus[0].ballast_iters = b.round() as u32;
        ms = lab.run(frames_for(target_ms, 1500.0, 240), &plan, false)?.0;
        if ms <= base_ms * 1.001 || (ms / target_ms - 1.0).abs() < 0.03 {
            break;
        }
        // Ballast time is proportional to its iterations.
        let per_iter = (ms - base_ms) / b.max(1.0);
        b = ((target_ms - base_ms) / per_iter).max(0.0);
    }
    Ok((lab.gpus[0].ballast_iters, ms))
}

/// Display GPU renders the game; frames are compressed for streaming either
/// by the display GPU itself or by GPU 1 straight from system RAM.
unsafe fn stream_test(
    lab: &mut Lab,
    frames: u32,
    every: u32,
    variant: &str,
    check: u32,
) -> Result<StreamResult> {
    let h = lab.height;
    let fb = lab.fb() as usize;
    let tiles = tile_channels(lab.width, h) as usize;
    let mut encoded = 0u32;
    let mut dropped = 0u32;
    let mut checked = 0u32;
    let mut matches = 0u32;
    let mut ratio_sum = 0.0;
    let mut helper_ms = 0.0;
    let mut helper_slot: Option<(usize, Instant)> = None; // slot being encoded by GPU 1
    let mut next_slot = 0usize;
    let raw_bytes = fb as f64;
    // Time spent checking sizes against the Rust encoder on the CPU; taken
    // out of the frame time, since a real stream would not do it.
    let mut check_ms = 0.0;
    let start = Instant::now();
    for k in 0..frames {
        let p = lab.push(k, 0, h);
        let stream_frame = k % every == 0;
        let (sizes_host, read_host) = (lab.host(H_SIZES, 0), lab.host(H_READ, 0));
        let slot_buf = lab.host(H_STREAM + next_slot, 0);
        // GPU 1 finished? Check its result.
        if let Some((slot, t0)) = helper_slot {
            if lab.gpus[1].poll()? {
                helper_ms += t0.elapsed().as_secs_f64() * 1e3;
                encoded += 1;
                if checked < check {
                    let t = Instant::now();
                    let gpu_bytes = lab.gpu_codec_bytes(lab.hosts[H_SIZES].words(tiles));
                    let rust_bytes = lab.rust_codec_bytes(lab.hosts[H_STREAM + slot].bytes(fb));
                    checked += 1;
                    matches += (gpu_bytes == rust_bytes) as u32;
                    ratio_sum += raw_bytes / gpu_bytes as f64;
                    check_ms += t.elapsed().as_secs_f64() * 1e3;
                }
                helper_slot = None;
            }
        }
        let offload = variant == "helper encodes" && stream_frame;
        // Skip the copy if GPU 1 is still reading that slot.
        let slot_free = helper_slot.map_or(true, |(s, _)| s != next_slot);
        let gpu = &mut lab.gpus[0];
        gpu.begin()?;
        gpu.dispatch(false, 0, p);
        gpu.dispatch(true, 0, p);
        let mut self_encoded = false;
        match variant {
            "display GPU encodes" if stream_frame => {
                gpu.codec_size(0, p);
                gpu.copy(gpu.sizes_dev, sizes_host, 0, tiles as u64 * 4);
                if checked < check {
                    gpu.copy(gpu.out, read_host, 0, fb as u64);
                }
                self_encoded = true;
            }
            _ if offload && slot_free => gpu.copy(gpu.out, slot_buf, 0, fb as u64),
            _ => {}
        }
        gpu.submit()?;
        gpu.wait()?;
        if self_encoded {
            encoded += 1;
            if checked < check {
                let t = Instant::now();
                let gpu_bytes = lab.gpu_codec_bytes(lab.hosts[H_SIZES].words(tiles));
                let rust_bytes = lab.rust_codec_bytes(lab.hosts[H_READ].bytes(fb));
                checked += 1;
                matches += (gpu_bytes == rust_bytes) as u32;
                ratio_sum += raw_bytes / gpu_bytes as f64;
                check_ms += t.elapsed().as_secs_f64() * 1e3;
            }
        }
        if offload {
            if !slot_free || helper_slot.is_some() {
                dropped += 1;
            } else {
                let set = 1 + next_slot;
                let helper = &mut lab.gpus[1];
                helper.begin()?;
                helper.codec_size(set, p);
                helper.submit()?;
                helper_slot = Some((next_slot, Instant::now()));
                next_slot = (next_slot + 1) % STREAM_SLOTS;
            }
        }
    }
    let display_ms = (start.elapsed().as_secs_f64() * 1e3 - check_ms) / frames as f64;
    if let Some((slot, t0)) = helper_slot {
        lab.gpus[1].wait()?;
        helper_ms += t0.elapsed().as_secs_f64() * 1e3;
        encoded += 1;
        let _ = slot;
    }
    let offloaded = variant == "helper encodes";
    Ok(StreamResult {
        variant: variant.into(),
        stream_every: every,
        display_ms_per_frame: display_ms,
        game_fps: 1000.0 / display_ms,
        frames,
        encoded,
        dropped,
        helper_ms_per_encode: if offloaded && encoded > 0 {
            Some(helper_ms / encoded as f64)
        } else {
            None
        },
        checked,
        matches_rust_encoder: matches,
        compressed_ratio: if checked > 0 {
            Some(ratio_sum / checked as f64)
        } else {
            None
        },
    })
}

fn main() -> Result<()> {
    let a = parse_args()?;
    if a.experiment == "analyze" {
        let dirs: Vec<String> = ["noisy", "smooth"]
            .iter()
            .map(|s| format!("{}/{s}", a.dump_dir))
            .collect();
        return analyze::run(&dirs, &[50.0, 25.0, 12.0, 4.0, 1.0]);
    }
    let mut lab = unsafe { Lab::new(a.width, a.height, a.iters, a.slots, a.batch)? };
    lab.scene = a.scene;
    if a.experiment == "dump" {
        unsafe { dump(&mut lab, a.dump_frames, &a.dump_dir)? };
        unsafe { lab.destroy() };
        return Ok(());
    }
    let mut report = Report {
        width: a.width,
        height: a.height,
        iterations: a.iters,
        ..Default::default()
    };
    report.gpus = lab
        .gpus
        .iter()
        .map(|g| format!("{} ({:04x})", g.name, g.vendor))
        .collect();
    println!("GPUs: {}", report.gpus.join("  |  "));
    println!(
        "Frame {}x{}, {} iterations per pixel, up to {} frames ahead, {} per submission\n",
        a.width, a.height, a.iters, a.slots, a.batch
    );
    let ng = lab.gpus.len();
    let want = |e: &str| a.experiment == "all" || a.experiment == e;

    report.links = unsafe { lab.link_bench()? };
    for l in &report.links {
        println!(
            "link    {:<32} GPU->RAM {:>6.1} GB/s   RAM->GPU {:>6.1} GB/s",
            l.gpu, l.to_host_gbps, l.from_host_gbps
        );
    }

    let mut reference = Vec::new();
    for g in 0..ng {
        let frames = if g == 0 {
            a.frames
        } else {
            (a.frames / 8).max(12)
        };
        let (ms, hashes) = unsafe { single(&mut lab, g, frames, a.verify_frames)? };
        if g == 0 {
            reference = hashes.clone();
        }
        let exact = count_exact(&hashes, &reference);
        println!(
            "single  {:<32} {:>8.3} ms/frame {:>8.1} fps   same as reference {}/{}",
            lab.gpus[g].name,
            ms,
            1000.0 / ms,
            exact,
            a.verify_frames
        );
        report.single_ms.push(ms);
        report.single_exact.push(exact);
    }
    if ng < 2 {
        println!("\nOnly one GPU: nothing to combine.");
        return Ok(());
    }
    let (display_ms, helper_ms) = (report.single_ms[0], report.single_ms[1]);

    if want("modes") {
        println!(
            "\n== Modes at full speed (display GPU {:.0}x faster than the helper)",
            helper_ms / display_ms
        );
        report.modes =
            unsafe { measure_modes(&mut lab, &a, &reference, display_ms, helper_ms, true)? };
        print_modes(&report.modes);
    }

    if want("scaling") {
        println!("\n== Scaling: the display GPU slowed by ballast to r times the helper's speed");
        println!(
            "   (r = 1 is two equally fast GPUs: one real iGPU and a 5080 held to iGPU speed)"
        );
        for &r in &a.ratios {
            let target = helper_ms / r;
            if target <= display_ms * 1.05 {
                println!("  r = {r}: the display GPU is already slower than that target; skipped");
                continue;
            }
            let (ballast, slowed_ms) = unsafe { tune_ballast(&mut lab, display_ms, target)? };
            let (slowed_ms2, hashes) = unsafe {
                single(
                    &mut lab,
                    0,
                    frames_for(slowed_ms, 2500.0, a.frames),
                    a.verify_frames.min(12),
                )?
            };
            let exact = count_exact(&hashes, &reference);
            let measured_r = helper_ms / slowed_ms2;
            println!(
                "\n  r = {:.2} (target {r}): ballast {} iterations, display GPU {:.2} ms/frame alone (same as reference {}/{})",
                measured_r,
                ballast,
                slowed_ms2,
                exact,
                a.verify_frames.min(12)
            );
            let modes = unsafe {
                measure_modes(
                    &mut lab,
                    &Args {
                        verify_frames: a.verify_frames.min(12),
                        ..clone_args(&a)
                    },
                    &reference,
                    slowed_ms2,
                    helper_ms,
                    false,
                )?
            };
            print_modes(&modes);
            report.scaling.push(ScalingPoint {
                ratio: measured_r,
                ballast_iters: ballast,
                display_ms: slowed_ms2,
                helper_ms,
                modes,
            });
        }
        lab.gpus[0].ballast_iters = 0;
    }

    if want("stream") {
        println!("\n== Streaming: the game on the display GPU, lossless tile codec for a stream");
        lab.iters = a.stream_iters;
        lab.gpus[0].ballast_iters = 0;
        let frames = 240;
        for every in [1u32, 2] {
            for variant in ["no stream", "display GPU encodes", "helper encodes"] {
                if variant == "no stream" && every != 1 {
                    continue;
                }
                let r = unsafe { stream_test(&mut lab, frames, every, variant, 3)? };
                println!(
                    "  {:<20} every {} frame(s): {:>7.3} ms/frame {:>7.1} fps   encoded {:>3}, dropped {:>3}{}{}",
                    r.variant,
                    every,
                    r.display_ms_per_frame,
                    r.game_fps,
                    r.encoded,
                    r.dropped,
                    r.helper_ms_per_encode.map(|m| format!(", helper {m:.2} ms per encode")).unwrap_or_default(),
                    if r.checked > 0 {
                        format!(", sizes match Rust encoder {}/{}, ratio {:.2}:1", r.matches_rust_encoder, r.checked, r.compressed_ratio.unwrap_or(0.0))
                    } else {
                        String::new()
                    }
                );
                report.stream.push(r);
            }
        }
        lab.iters = a.iters;
    }

    if let Some(path) = &a.out {
        std::fs::write(path, serde_json::to_string_pretty(&report)?)?;
        println!("\nreport: {path}");
    }
    unsafe { lab.destroy() };
    Ok(())
}

/// Render `frames` frames on the display GPU and save each frame's history
/// and current image as raw RGBA8 files, for codec experiments.
unsafe fn dump(lab: &mut Lab, frames: u32, dir: &str) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let fb = lab.fb();
    let (hist_host, cur_host) = (lab.host(H_READ, 0), lab.host(H_STREAM, 0));
    for k in 0..frames {
        let p = lab.push(k, 0, lab.height);
        let gpu = &mut lab.gpus[0];
        gpu.begin()?;
        gpu.dispatch(false, 0, p);
        gpu.dispatch(true, 0, p);
        gpu.copy(gpu.hist, hist_host, 0, fb);
        gpu.copy(gpu.cur[0], cur_host, 0, fb);
        gpu.submit()?;
        gpu.wait()?;
        std::fs::write(
            format!("{dir}/hist_{k:03}.bin"),
            lab.hosts[H_READ].bytes(fb as usize),
        )?;
        std::fs::write(
            format!("{dir}/cur_{k:03}.bin"),
            lab.hosts[H_STREAM].bytes(fb as usize),
        )?;
    }
    std::fs::write(
        format!("{dir}/info.json"),
        format!(
            "{{\"width\":{},\"height\":{},\"frames\":{},\"scene\":{}}}",
            lab.width, lab.height, frames, lab.scene
        ),
    )?;
    println!("dumped {frames} frames of history and current image to {dir}");
    Ok(())
}

fn clone_args(a: &Args) -> Args {
    Args {
        width: a.width,
        height: a.height,
        iters: a.iters,
        frames: a.frames,
        verify_frames: a.verify_frames,
        slots: a.slots,
        batch: a.batch,
        experiment: a.experiment.clone(),
        ratios: a.ratios.clone(),
        stream_iters: a.stream_iters,
        scene: a.scene,
        dump_frames: a.dump_frames,
        dump_dir: a.dump_dir.clone(),
        out: a.out.clone(),
    }
}
