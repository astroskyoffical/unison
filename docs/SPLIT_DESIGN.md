# Split rendering in the Unison layer (no game support needed)

See docs/CHARTER.md for the agreed goal and decisions. In particular the
mirroring code is generated from Khronos' vk.xml for every function and
structure; the Quake II RTX inventory below is only the first test list.

Owner's rule: the Unison layer does ALL of the multi-GPU work. A game's own
multi-GPU code (for example Quake II RTX's device-group SLI) is never used;
the game keeps seeing one GPU. First target: Quake II RTX (Vulkan, path
traced, GPU-bound at 4K load: 12.25 ms GPU vs 1.2 ms CPU per frame).

## Architecture

1. **Twin device.** In `vkCreateDevice` the layer also creates a device on
   the second GPU (first a second logical device on the RTX 5080 to prove
   correctness, then the Radeon iGPU). The game never sees it.
2. **Mirror every object** on the twin, with an A -> B handle map:
   memory, buffers, buffer views, images, image views, samplers, shader
   modules, descriptor set layouts, pipeline layouts, descriptor pools and
   sets, render passes, framebuffers, compute / graphics / ray-tracing
   pipelines, acceleration structures, query pools, command pools and
   buffers, fences, semaphores.
   - Memory types are matched by property flags. When B's size or
     alignment needs do not fit the game's sub-allocation offsets, the
     resource gets its own dedicated allocation on B.
   - Host-visible mapped memory: the game writes A's mapping; before each
     submit the layer copies the mapped ranges of resources used on B
     (flushed ranges when the game flushes; whole mapped ranges for coherent
     memory; write-watch later).
3. **Device addresses.** A map of buffer and acceleration-structure
   addresses A -> B (hook `vkGetBufferDeviceAddress`,
   `vkGetAccelerationStructureDeviceAddressKHR`). Addresses in acceleration
   structure build inputs are translated when the build is recorded on B.
   TLAS instance data (`VkAccelerationStructureInstanceKHR`, written by the
   game's CPU in Quake II RTX, `path_tracer.c:759`) has its 64-bit
   `accelerationStructureReference` rewritten while the mapped data is
   copied to B.
4. **Double recording.** Every `vkCmd*` the game records goes to its
   command buffer on A and to the twin command buffer on B, handles
   translated. Quake II RTX uses 29 command types (inventory below).
5. **Split.** Compute dispatches whose grid covers the render width are cut
   along X with `vkCmdDispatchBase` (pipelines created with
   `VK_PIPELINE_CREATE_DISPATCH_BASE_BIT`): A takes [0, s), B takes [s, W).
   Other dispatches, copies and builds run on both GPUs. After each split
   dispatch, the written storage images' halves are exchanged through shared
   system RAM so both GPUs hold full images for the next pass (correct
   first; later only what the next passes read, plus compression).
   Render passes (UI, debug lines) run on A only.
6. **Merge and present** on A. B's work is fenced with cross-device sync
   (CPU round trip first; cross-adapter fences later).

## Stages (each shown on the Live page)

1. Twin = second logical device on the 5080, renders the whole frame too;
   its final image must equal A's (proves mirroring + replay).
2. Twin = Radeon iGPU (cross-vendor mirror; compare by PSNR).
3. Split dispatches + exchange: live split rendering of Quake II RTX,
   checked against single-GPU frames.
4. Optimise: exchange only what is read next, compress (motion-compensated
   codec), live split ratio from timing.

## Quake II RTX inventory (from its source, third_party/Q2RTX)

Commands: BindPipeline, BindDescriptorSets, Dispatch, PushConstants,
CopyBuffer, PipelineBarrier, Draw, FillBuffer, Begin/EndRenderPass,
BindVertexBuffers, CopyImage, CopyBufferToImage, SetViewport, SetScissor,
SetDeviceMask (device groups only; unused here), BlitImage, WriteTimestamp,
WriteAccelerationStructuresPropertiesKHR, TraceRaysKHR, SetLineWidth,
ResetQueryPool, Begin/EndDebugUtilsLabelEXT, DrawIndexed,
CopyAccelerationStructureKHR, ClearColorImage,
BuildAccelerationStructuresKHR, BindIndexBuffer.

Objects: CommandBuffers, DescriptorSets, Memory, AccelerationStructureKHR,
Buffer, BufferView, CommandPool, ComputePipelines, DescriptorPool,
DescriptorSetLayout, Fence, Framebuffer, GraphicsPipelines, Image,
ImageView, PipelineLayout, QueryPool, RayTracingPipelinesKHR, RenderPass,
Sampler, Semaphore, ShaderModule, Swapchain (A only).

Run settings for the live test: native 3440x1440 fullscreen,
`drs_enable 1 drs_minscale 130 drs_maxscale 130` (about 8.4 Mpixel, the
4K load), `vid_vsync 0`, `cl_maxfps 1000`, `+map demo1`.
