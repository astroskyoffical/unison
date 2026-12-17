# Unison design

Goal: several GPUs, even from different vendors, presented to a game as one
GPU. The game sees, for example, a GeForce RTX 5080. Underneath, an RTX 5080,
an RTX 5070 and the processor's Radeon iGPU share the work. NVIDIA's driver
gives no help (no SLI profiles since 2021, no SLI/NVLink on RTX 40/50, no
GeForce peer-to-peer copies on Windows), so Unison does what SLI's driver did
one layer up, in the translation layer, which sees everything a driver sees.

## Layers

```
game (D3D9-11)       game (D3D12)        game (Vulkan)
   |                    |                   |
 DXVK (fork)         VKD3D-Proton (fork)    |
   \____________________|___________________/
                        |
          VkLayer_unison  (one Vulkan device to the game,
                        |   one real VkDevice per GPU below)
        +---------------+-----------------+
     RTX 5080        RTX 5070         Radeon iGPU
   (Display)         (Render)          (Helper)
```

- **Front end (this repo, Rust + Slint):** pick GPUs and roles, split mode,
  frame warp, pacing, identity; add games; launch with the right layer files
  and environment. Nothing is installed system-wide: files go next to the
  game or are loaded through environment variables, and are removed after.
- **Translation layers:** forks of DXVK and VKD3D-Proton. They already report
  configurable vendor and device IDs (identity spoofing comes almost free).
- **`VkLayer_unison`** (C++, to start from open2gpu's MIT layer): creates a
  VkDevice per physical GPU, mirrors objects, schedules work, moves data,
  paces and warps frames.

## The game thinks it is one GPU

| What the game asks | What Unison answers |
|---|---|
| Name, vendor ID, device ID | The Identity GPU's (default: Display GPU) |
| Memory size | The smallest rendering GPU's memory: every rendering GPU keeps a full copy |
| Is SLI / CrossFire on? (NVAPI, AGS) | Phase 2: yes, 2 AFR groups, so SLI-aware games turn on their own multi-GPU code |
| D3D12 `NodeCount` | Phase 2: 2 (a software "linked adapter"), so D3D12 games with native linked-node mGPU use it |
| Vulkan device groups | Phase 2: one group with all rendering GPUs |
| DLSS / Reflex (NVAPI, NGX) | Run on NVIDIA members only; identity must be NVIDIA for games to offer them |

## Split modes

| Mode | What moves between GPUs | Best for |
|---|---|---|
| Alternate Frame | finished frames + resources read before written in the next frame (history buffers) | GPU-heavy games, highest fps |
| Split Frame | border strips for screen-space effects, final tiles | lower time per frame, unequal cards |
| Pass Split | outputs of moved passes (shadow maps, post inputs) | iGPU as Helper, unequal cards |
| VR Per-Eye | one eye's image | VR, including the Crysis VR renderer |

### Automatic AFR (the hard core)

1. **Learning run:** first frames on one GPU, recording per resource whether
   frame N reads it before frame N writes it. Vulkan load ops (`CLEAR`,
   `DONT_CARE`), barriers from `UNDEFINED`, and D3D12 Discard tell us
   "contents thrown away". Bindless shaders get temporary instrumentation
   (as GPU-assisted validation does) to log what they really touch.
2. **Classify:** static (upload to every GPU once), frame-local (nothing to
   do), temporal (copy after each frame).
3. **Overlap inside the frame:** history readers (TAA, upscaler, motion blur)
   sit late in a frame, so GPU B starts frame N+1's early passes while GPU A
   finishes frame N; only the late passes wait for the copy.
4. **Validation mode:** both GPUs render the same frame and the image is
   compared with a single-GPU run. A difference means a missed dependency;
   that resource becomes temporal in the profile. Wrong pixels are a failure.
5. **Open profiles:** what learning and validation find is saved per game.

## Frame warp (Reflex 2 style) on top of AFR

AFR raises frames per second but each frame is still as old as one GPU's
whole frame. Frame warp fixes that on the Display GPU, just before present:

1. Take the newest finished frame (from whichever GPU) and its depth.
2. Read the newest mouse movement (raw input), turn it into a camera
   rotation (and, with depth, small translation).
3. Re-project the frame to that newer camera; fill the uncovered edges
   (render a slightly wider field of view as margin, then inpaint the rest).
4. Present.

It also removes AFR's uneven frame timing, because every frame is warped to
its exact display time. Cost: one compute pass on the Display GPU.

To know the camera: in games we control (Crysis fork) the engine hands it
over; elsewhere, find the view/projection matrices in constant buffers (the
way VR mods and 3Dmigoto do), or calibrate mouse-to-angle from motion
vectors. Mods already do this successfully in single-GPU games.

## Moving data between cards

4K RGBA16F history = 66 MB; a 4K 8-bit frame = 33 MB. At about 25 GB/s
(PCIe 4.0 x16) that is 2.6 ms and 1.3 ms, on copy engines in parallel with
rendering. Two cards often run x8/x8, which halves it; check slot wiring.

- Windows: D3D12 cross-adapter heaps (system memory), shared into Vulkan via
  Win32 handles; works across vendors; two hops.
- Linux: DMA-BUF; direct peer-to-peer where the driver allows it (tinygrad's
  patched open NVIDIA kernel module did this for RTX 4090).

## Phases

1. **Scaffold** (done): front end, GPU discovery, the virtual-GPU rules,
   game scanning, tests.
2. **Software linked adapter + NVAPI/AGS "SLI is on"**: D3D12 games with
   native multi-GPU code run it on two non-SLI cards. Exact rendering,
   decided by the game's own developers.
3. **SLI / CrossFire hints** for SLI-aware DX11 games (NvAPI resource hints,
   AMD CrossFire API transfer modes).
4. **Automatic AFR** with learning, overlap, validation and profiles.
5. **Frame warp** on the Display GPU.
6. **Split Frame and Pass Split**, with balancing for unequal GPUs and the iGPU.
7. **VR Per-Eye / foveated split** in the Crysis VR renderer.

## Limits worth knowing

- If the processor limits the game, two GPUs gain nothing.
- Memory is not pooled.
- Kernel anti-cheat blocks injected layers: single-player games first.
- Driver-level SLI patching (nvlddmkm) is not used: test-signing, anti-cheat,
  and it breaks with each driver.
