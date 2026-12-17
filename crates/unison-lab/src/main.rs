//! Unison AFR lab: proves multi-GPU rendering on real hardware.
//!
//! Two (or more) Vulkan devices, from any vendors, render a synthetic frame
//! in two steps: a heavy "render" step and a light "resolve" step that blends
//! with the previous frame's history (the data a TAA pass carries between
//! frames). Data moves between the GPUs through blocks of system RAM that are
//! imported into every device (VK_EXT_external_memory_host), so each GPU's
//! copy engine reads and writes the same memory and the CPU copies nothing.
//!
//! Every mode is compared frame by frame with a single-GPU reference: the
//! shaders use integer maths only, so the result must be bit-identical on
//! every vendor. Then each mode is timed.

use anyhow::{anyhow, bail, Context, Result};
use ash::vk;
use serde::Serialize;
use std::time::Instant;

const RENDER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/render.spv"));
const RESOLVE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/resolve.spv"));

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
    desc_pool: vk::DescriptorPool,
    /// One descriptor set per frame slot: cur[slot], hist, out.
    sets: Vec<vk::DescriptorSet>,
    cur: Vec<Buf>,
    hist: Buf,
    out: Buf,
    display: Buf,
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
}

struct Lab {
    _entry: ash::Entry,
    instance: ash::Instance,
    gpus: Vec<Gpu>,
    width: u32,
    height: u32,
    iters: u32,
    slots: usize,
    /// Most frames' render tasks per submission.
    batch: usize,
    hosts: Vec<HostShared>,
}

// Indices into Lab::hosts after the per-slot frame blocks.
const H_HIST: usize = 0;
const H_OUT: usize = 1;
const H_READ: usize = 2;
const H_FIXED: usize = 3;

fn frame_bytes(w: u32, h: u32) -> u64 {
    w as u64 * h as u64 * 4
}

fn find_memory(mem: &vk::PhysicalDeviceMemoryProperties, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
    (0..mem.memory_type_count).find(|&i| bits & (1 << i) != 0 && mem.memory_types[i as usize].property_flags.contains(want))
}

unsafe fn make_buffer(device: &ash::Device, mem: &vk::PhysicalDeviceMemoryProperties, size: u64, flags: vk::MemoryPropertyFlags) -> Result<Buf> {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let buffer = device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)?;
    let req = device.get_buffer_memory_requirements(buffer);
    let ty = find_memory(mem, req.memory_type_bits, flags).ok_or_else(|| anyhow!("no memory type with {flags:?}"))?;
    let memory = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None)?;
    device.bind_buffer_memory(buffer, memory, 0)?;
    Ok(Buf { buffer, memory })
}

impl Gpu {
    unsafe fn new(instance: &ash::Instance, pd: vk::PhysicalDevice, width: u32, height: u32, slots: usize) -> Result<Gpu> {
        let props = instance.get_physical_device_properties(pd);
        let name = props.device_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
        let exts = instance.enumerate_device_extension_properties(pd)?;
        let host_ext = ash::ext::external_memory_host::NAME;
        if !exts.iter().any(|e| e.extension_name_as_c_str().ok() == Some(host_ext)) {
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
        let queue_info = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
        let ext_names = [host_ext.as_ptr()];
        let device = instance.create_device(
            pd,
            &vk::DeviceCreateInfo::default().queue_create_infos(&queue_info).enabled_extension_names(&ext_names),
            None,
        )?;
        let queue = device.get_device_queue(family, 0);
        let pool = device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )?;
        let cb = device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1),
        )?[0];
        let fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
        let mem = instance.get_physical_device_memory_properties(pd);

        let bindings: Vec<_> = (0..3)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)?;
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(std::mem::size_of::<Push>() as u32)];
        let set_layouts = [set_layout];
        let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&ranges), None)?;
        let pipeline = |spv: &[u8]| -> Result<vk::Pipeline> {
            let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
            let module = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
            let p = device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None).map_err(|(_, e)| e)?[0];
            device.destroy_shader_module(module, None);
            Ok(p)
        };
        let render = pipeline(RENDER_SPV)?;
        let resolve = pipeline(RESOLVE_SPV)?;

        let size = frame_bytes(width, height);
        let local = || make_buffer(&device, &mem, size, vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let cur = (0..slots).map(|_| local()).collect::<Result<Vec<_>>>()?;
        let hist = local()?;
        let out = local()?;
        let display = local()?;

        let pool_sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(3 * slots as u32)];
        let desc_pool = device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(slots as u32).pool_sizes(&pool_sizes), None)?;
        let layouts = vec![set_layout; slots];
        let sets = device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(desc_pool).set_layouts(&layouts))?;
        for (slot, &set) in sets.iter().enumerate() {
            let infos = [cur[slot], hist, out].map(|b| [vk::DescriptorBufferInfo::default().buffer(b.buffer).range(vk::WHOLE_SIZE)]);
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(b, info)| {
                    vk::WriteDescriptorSet::default().dst_set(set).dst_binding(b as u32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(info)
                })
                .collect();
            device.update_descriptor_sets(&writes, &[]);
        }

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
            desc_pool,
            sets,
            cur,
            hist,
            out,
            display,
            busy: false,
        })
    }

    unsafe fn begin(&self) -> Result<()> {
        self.device.reset_command_buffer(self.cb, vk::CommandBufferResetFlags::empty())?;
        self.device.begin_command_buffer(self.cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        Ok(())
    }

    unsafe fn barrier(&self) {
        let all = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
        let b = [vk::MemoryBarrier::default().src_access_mask(all).dst_access_mask(all | vk::AccessFlags::HOST_READ)];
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

    unsafe fn dispatch(&self, resolve: bool, slot: usize, push: Push) {
        let pipe = if resolve { self.resolve } else { self.render };
        self.device.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, pipe);
        self.device.cmd_bind_descriptor_sets(self.cb, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[self.sets[slot]], &[]);
        let bytes = std::slice::from_raw_parts(&push as *const Push as *const u8, std::mem::size_of::<Push>());
        self.device.cmd_push_constants(self.cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
        let rows = if resolve { push.height } else { push.row1 - push.row0 };
        self.device.cmd_dispatch(self.cb, push.width.div_ceil(8), rows.div_ceil(8), 1);
        self.barrier();
    }

    unsafe fn copy(&self, src: Buf, dst: Buf, offset: u64, size: u64) {
        if size == 0 {
            return;
        }
        let region = [vk::BufferCopy::default().src_offset(offset).dst_offset(offset).size(size)];
        self.device.cmd_copy_buffer(self.cb, src.buffer, dst.buffer, &region);
        self.barrier();
    }

    unsafe fn submit(&mut self) -> Result<()> {
        self.device.end_command_buffer(self.cb)?;
        let cbs = [self.cb];
        self.device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], self.fence)?;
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
        let align = gpus.iter().map(|g| g.host_align).max().unwrap_or(4096).max(4096) as usize;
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
            (ext.fp().get_memory_host_pointer_properties_ext)(g.device.handle(), handle, ptr as *const _, &mut hp)
                .result()
                .with_context(|| format!("{}: host pointer not importable", g.name))?;
            let mut ext_info = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let buffer = g.device.create_buffer(&vk::BufferCreateInfo::default().size(size as u64).usage(usage).push_next(&mut ext_info), None)?;
            let req = g.device.get_buffer_memory_requirements(buffer);
            let bits = req.memory_type_bits & hp.memory_type_bits;
            let ty = find_memory(&g.mem, bits, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
                .or_else(|| find_memory(&g.mem, bits, vk::MemoryPropertyFlags::HOST_VISIBLE))
                .or_else(|| find_memory(&g.mem, bits, vk::MemoryPropertyFlags::empty()))
                .ok_or_else(|| anyhow!("{}: no memory type accepts the host block", g.name))?;
            let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(handle).host_pointer(ptr as *mut _);
            let memory = g
                .device
                .allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(size as u64).memory_type_index(ty).push_next(&mut import), None)
                .with_context(|| format!("{}: importing host memory failed", g.name))?;
            g.device.bind_buffer_memory(buffer, memory, 0)?;
            per_gpu.push(Buf { buffer, memory });
        }
        Ok(HostShared { ptr, layout, per_gpu })
    }

    fn bytes(&self, len: usize) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, len) }
    }
}

/// What happens to one frame: which GPU renders which rows, who resolves.
#[derive(Clone, Debug)]
struct FramePlan {
    renders: Vec<(usize, u32, u32)>,
    resolve: usize,
}

#[derive(Serialize, Clone, Debug)]
struct ModeResult {
    mode: String,
    frames: u32,
    ms_per_frame: f64,
    fps: f64,
    speedup_vs_display_gpu: f64,
    ideal_speedup: f64,
    verified_frames: u32,
    exact_frames: u32,
    note: String,
}

#[derive(Serialize)]
struct LinkResult {
    gpu: String,
    to_host_gbps: f64,
    from_host_gbps: f64,
}

#[derive(Serialize)]
struct Report {
    width: u32,
    height: u32,
    iterations: u32,
    slots: usize,
    batch: usize,
    gpus: Vec<String>,
    single_ms: Vec<f64>,
    single_exact: Vec<u32>,
    links: Vec<LinkResult>,
    modes: Vec<ModeResult>,
}

fn fnv(data: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Job {
    /// Render tasks of these frames, submitted together.
    Render(usize, usize),
    Resolve(usize),
    Present(usize),
}

impl Lab {
    unsafe fn new(width: u32, height: u32, iters: u32, slots: usize, batch: usize) -> Result<Lab> {
        let entry = ash::Entry::load()?;
        let app = vk::ApplicationInfo::default().application_name(c"unison-lab").api_version(vk::make_api_version(0, 1, 2, 0));
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
        let mut pds = instance.enumerate_physical_devices()?;
        // Display GPU first: discrete before integrated.
        pds.sort_by_key(|&pd| (instance.get_physical_device_properties(pd).device_type != vk::PhysicalDeviceType::DISCRETE_GPU) as u8);
        let mut gpus = Vec::new();
        for pd in pds {
            gpus.push(Gpu::new(&instance, pd, width, height, slots)?);
        }
        if gpus.is_empty() {
            bail!("no Vulkan GPU");
        }
        let fb = frame_bytes(width, height);
        let mut hosts = Vec::new();
        for _ in 0..(H_FIXED + slots) {
            hosts.push(HostShared::new(&instance, &gpus, fb)?);
        }
        Ok(Lab { _entry: entry, instance, gpus, width, height, iters, slots, batch: batch.max(1), hosts })
    }

    fn host(&self, i: usize, g: usize) -> Buf {
        self.hosts[i].per_gpu[g]
    }

    fn host_cur(&self, slot: usize, g: usize) -> Buf {
        self.hosts[H_FIXED + slot].per_gpu[g]
    }

    fn push(&self, frame: u32, row0: u32, row1: u32) -> Push {
        Push { frame, width: self.width, height: self.height, row0, row1, iters: self.iters }
    }

    /// Run `frames` frames following `plan`. With `verify`, every presented
    /// frame is read back and hashed.
    unsafe fn run(&mut self, frames: u32, plan: &dyn Fn(u32) -> FramePlan, verify: bool) -> Result<(f64, Vec<u64>)> {
        let n = frames as usize;
        let plans: Vec<FramePlan> = (0..frames).map(plan).collect();
        let fb = frame_bytes(self.width, self.height);
        let row_bytes = self.width as u64 * 4;
        let ng = self.gpus.len();
        let gpu_renders: Vec<Vec<(usize, u32, u32)>> = (0..ng)
            .map(|g| {
                plans
                    .iter()
                    .enumerate()
                    .flat_map(|(k, p)| p.renders.iter().filter(move |r| r.0 == g).map(move |r| (k, r.1, r.2)))
                    .collect()
            })
            .collect();
        let mut render_next = vec![0usize; ng];
        let mut renders_left: Vec<usize> = plans.iter().map(|p| p.renders.len()).collect();
        let mut resolved = 0usize;
        let mut resolving = false;
        // Frames resolved on the display GPU need no separate present.
        let mut presented: Vec<bool> = plans.iter().map(|p| p.resolve == 0).collect();
        let mut out_owner: Option<usize> = None; // frame whose output sits in the shared output block
        let mut hashes = vec![0u64; n];
        let mut job: Vec<Option<Job>> = vec![None; ng];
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
                if !resolving && resolved < n && plans[resolved].resolve == g && renders_left[resolved] == 0 {
                    let k = resolved;
                    let out_free = g == 0 || out_owner.map_or(true, |f| presented[f]);
                    if out_free {
                        let slot = k % self.slots;
                        let p = self.push(k as u32, 0, self.height);
                        let prev_other = k > 0 && plans[k - 1].resolve != g;
                        let next_other = k + 1 < n && plans[k + 1].resolve != g;
                        let host_cur = self.host_cur(slot, g);
                        let (hh, ho, hr) = (self.host(H_HIST, g), self.host(H_OUT, g), self.host(H_READ, g));
                        let gpu = &mut self.gpus[g];
                        gpu.begin()?;
                        for &(rg, r0, r1) in &plans[k].renders {
                            if rg != g {
                                gpu.copy(host_cur, gpu.cur[slot], r0 as u64 * row_bytes, (r1 - r0) as u64 * row_bytes);
                            }
                        }
                        if prev_other {
                            gpu.copy(hh, gpu.hist, 0, fb);
                        }
                        gpu.dispatch(true, slot, p);
                        if next_other {
                            gpu.copy(gpu.hist, hh, 0, fb);
                        }
                        if g != 0 {
                            gpu.copy(gpu.out, ho, 0, fb);
                            out_owner = Some(k);
                        } else if verify {
                            gpu.copy(gpu.out, hr, 0, fb);
                        }
                        gpu.submit()?;
                        job[g] = Some(Job::Resolve(k));
                        resolving = true;
                        progress = true;
                        continue;
                    }
                }
                // 3. Render ahead, up to `slots` frames past the last resolved
                // one; up to `batch` frames' render tasks go in one submission,
                // so the fixed cost of a submission is shared.
                let first = render_next[g];
                let count = gpu_renders[g][first..]
                    .iter()
                    .take(self.batch)
                    .take_while(|&&(k, _, _)| k < resolved + self.slots)
                    .count();
                if count > 0 {
                    let tasks: Vec<(usize, u32, u32)> = gpu_renders[g][first..first + count].to_vec();
                    let copies: Vec<(usize, Buf, bool)> = tasks.iter().map(|&(k, _, _)| (k % self.slots, self.host_cur(k % self.slots, g), plans[k].resolve != g)).collect();
                    let pushes: Vec<Push> = tasks.iter().map(|&(k, r0, r1)| self.push(k as u32, r0, r1)).collect();
                    let gpu = &mut self.gpus[g];
                    gpu.begin()?;
                    for ((&(_, r0, r1), &(slot, host_cur, to_host)), &p) in tasks.iter().zip(&copies).zip(&pushes) {
                        gpu.dispatch(false, slot, p);
                        if to_host {
                            gpu.copy(gpu.cur[slot], host_cur, r0 as u64 * row_bytes, (r1 - r0) as u64 * row_bytes);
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
        let ms = start.elapsed().as_secs_f64() * 1e3 / frames as f64;
        Ok((ms, hashes))
    }

    /// Copy speed between each GPU's own memory and the shared system RAM.
    unsafe fn link_bench(&mut self) -> Result<Vec<LinkResult>> {
        let fb = frame_bytes(self.width, self.height);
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
            out.push(LinkResult { gpu: self.gpus[g].name.clone(), to_host_gbps: gbps[0], from_host_gbps: gbps[1] });
        }
        Ok(out)
    }

    unsafe fn destroy(self) {
        let Lab { instance, mut gpus, hosts, .. } = self;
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
            for b in g.cur.iter().chain([&g.hist, &g.out, &g.display]) {
                d.destroy_buffer(b.buffer, None);
                d.free_memory(b.memory, None);
            }
            d.destroy_pipeline(g.render, None);
            d.destroy_pipeline(g.resolve, None);
            d.destroy_pipeline_layout(g.layout, None);
            d.destroy_descriptor_pool(g.desc_pool, None);
            d.destroy_descriptor_set_layout(g.set_layout, None);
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

struct Args {
    width: u32,
    height: u32,
    iters: u32,
    frames: u32,
    verify_frames: u32,
    slots: usize,
    batch: usize,
    out: Option<String>,
}

fn parse_args() -> Result<Args> {
    let mut a = Args { width: 1920, height: 1080, iters: 64, frames: 240, verify_frames: 24, slots: 4, batch: 8, out: None };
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
            "--out" => a.out = Some(v()?),
            "--help" | "-h" => {
                println!("unison-lab [--width 1920] [--height 1080] [--iters 64] [--frames 240] [--verify-frames 24] [--slots 4] [--batch 8] [--out report.json]");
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

fn main() -> Result<()> {
    let a = parse_args()?;
    let mut lab = unsafe { Lab::new(a.width, a.height, a.iters, a.slots, a.batch)? };
    let names: Vec<String> = lab.gpus.iter().map(|g| format!("{} ({:04x})", g.name, g.vendor)).collect();
    println!("GPUs: {}", names.join("  |  "));
    println!(
        "Frame {}x{}, {} iterations per pixel, {} frames timed, {} verified, {} frames ahead, {} per submission\n",
        a.width, a.height, a.iters, a.frames, a.verify_frames, a.slots, a.batch
    );
    let h = a.height;
    let ng = lab.gpus.len();

    let links = unsafe { lab.link_bench()? };
    for l in &links {
        println!("link    {:<32} GPU->RAM {:>6.1} GB/s   RAM->GPU {:>6.1} GB/s", l.gpu, l.to_host_gbps, l.from_host_gbps);
    }

    // Reference and per-GPU speed.
    let mut single_ms = Vec::new();
    let mut single_exact = Vec::new();
    let mut reference = Vec::new();
    for g in 0..ng {
        let frames = if g == 0 { a.frames } else { (a.frames / 8).max(12) };
        let plan = move |_k: u32| FramePlan { renders: vec![(g, 0, h)], resolve: g };
        let (_, hashes) = unsafe { lab.run(a.verify_frames, &plan, true)? };
        if g == 0 {
            reference = hashes.clone();
        }
        let exact = hashes.iter().zip(&reference).filter(|(x, y)| x == y).count() as u32;
        let (ms, _) = unsafe { lab.run(frames, &plan, false)? };
        println!("single  {:<32} {:>8.2} ms/frame {:>8.1} fps   same as reference {}/{}", lab.gpus[g].name, ms, 1000.0 / ms, exact, a.verify_frames);
        single_ms.push(ms);
        single_exact.push(exact);
    }
    let speeds: Vec<f64> = single_ms.iter().map(|ms| 1.0 / ms).collect();
    let ideal = speeds.iter().sum::<f64>() / speeds[0];

    let mut modes = Vec::new();
    if ng >= 2 {
        let total: f64 = speeds.iter().sum();
        // Rows in proportion to speed: helpers take the top, the display GPU the rest.
        let mut cuts = vec![0u32];
        let mut acc = 0.0;
        for s in speeds.iter().skip(1) {
            acc += s / total;
            cuts.push(((acc * h as f64).round() as u32).clamp(8, h - 8));
        }
        cuts.push(h);
        // Calibration: the speed-proportional split ignores each GPU's fixed
        // cost per frame, so with two GPUs try nearby splits and keep the
        // fastest measured one.
        let mut sweep = Vec::new();
        if ng == 2 {
            let proportional = cuts[1];
            let mut candidates: Vec<u32> = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48]
                .iter()
                .copied()
                .chain([proportional / 2, proportional, proportional * 3 / 2])
                .filter(|&r| r >= 1 && r < h / 2)
                .collect();
            candidates.sort();
            candidates.dedup();
            println!("calibrating split-frame: helper rows {candidates:?}");
            for &r in &candidates {
                let plan = move |_k: u32| FramePlan { renders: vec![(1, 0, r), (0, r, h)], resolve: 0 };
                let (ms, _) = unsafe { lab.run((a.frames / 2).max(60), &plan, false)? };
                println!("  helper rows {:>4}: {:>7.3} ms/frame  x{:.3}", r, ms, single_ms[0] / ms);
                sweep.push((r, ms));
            }
            let best = sweep.iter().min_by(|x, y| x.1.total_cmp(&y.1)).map(|x| x.0).unwrap_or(proportional);
            cuts[1] = best;
        }
        let c2 = cuts.clone();
        let sfr = move |_k: u32| {
            let n = c2.len() - 1;
            let mut renders: Vec<(usize, u32, u32)> = (1..n).map(|g| (g, c2[g - 1], c2[g])).collect();
            renders.push((0, c2[n - 1], c2[n]));
            FramePlan { renders, resolve: 0 }
        };
        let sp = speeds.clone();
        let afr_home = move |k: u32| FramePlan { renders: vec![(assign(k, &sp), 0, h)], resolve: 0 };
        let sp2 = speeds.clone();
        let afr = move |k: u32| {
            let g = assign(k, &sp2);
            FramePlan { renders: vec![(g, 0, h)], resolve: g }
        };
        let cases: Vec<(&str, Box<dyn Fn(u32) -> FramePlan>, String)> = vec![
            ("split-frame (calibrated)", Box::new(sfr), format!("helper rows end at {:?} (chosen by measurement); the display GPU resolves; history never moves", &cuts[1..cuts.len() - 1])),
            ("afr, history stays on display GPU", Box::new(afr_home), "whole frames shared by speed; every resolve on the display GPU".into()),
            ("afr, history moves", Box::new(afr), "whole frames shared by speed; history copied between GPUs".into()),
        ];
        for (name, plan, note) in cases {
            let (_, hashes) = unsafe { lab.run(a.verify_frames, plan.as_ref(), true)? };
            let exact = hashes.iter().zip(&reference).filter(|(x, y)| x == y).count() as u32;
            let (ms, _) = unsafe { lab.run(a.frames, plan.as_ref(), false)? };
            let r = ModeResult {
                mode: name.into(),
                frames: a.frames,
                ms_per_frame: ms,
                fps: 1000.0 / ms,
                speedup_vs_display_gpu: single_ms[0] / ms,
                ideal_speedup: ideal,
                verified_frames: a.verify_frames,
                exact_frames: exact,
                note,
            };
            println!(
                "{:<40} {:>8.2} ms/frame {:>8.1} fps  x{:.3} (ideal x{:.3})  same as reference {}/{}",
                r.mode, r.ms_per_frame, r.fps, r.speedup_vs_display_gpu, r.ideal_speedup, r.exact_frames, r.verified_frames
            );
            modes.push(r);
        }
    }

    let report = Report { width: a.width, height: a.height, iterations: a.iters, slots: a.slots, batch: a.batch, gpus: names, single_ms, single_exact, links, modes };
    if let Some(path) = &a.out {
        std::fs::write(path, serde_json::to_string_pretty(&report)?)?;
        println!("\nreport: {path}");
    }
    unsafe { lab.destroy() };
    Ok(())
}
