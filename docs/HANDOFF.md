# Handoff / progress

## State (2026-12-16)

- Scaffold built: `crates/unison-core` (GPU discovery via DXGI, virtual-GPU
  rules in `plan.rs`, executable scanning in `game.rs`, TOML settings) and
  `crates/unison-app` (Slint front end, dark, macOS-style).
- Reference sources shallow-cloned into `third_party/` (git-ignored):
  open2gpu, DualGPU-AFR, cf-probe, dxvk, vkd3d-proton, dxvk-nvapi,
  LatencyFleX, CrossfireAPI11, gamescope-eGPU, xr_multi_gpu,
  Neural-coprocessor.

## State (2026-12-17)

- Core modules added: `trace` (what the runtime layer records), `classify`
  (static / per-frame / carried-over), `codec` (tile-independent lossless
  codecs with verified round trips: squeeze, MED + patched frame of
  reference, XOR delta), `transport` (host staged / chunked / zero-copy /
  peer-to-peer methods with a cost model; detects nvdriver-windows),
  `synthetic` (typical 1440p->4K TAA trace). 25 tests pass.
- `crates/unison-lab`: real two-GPU Vulkan proof (see Lab results).
- Compression research: `docs/research/compression.md`.
- Third-party clones also include `nvdriver-windows` (open Rust WDDM
  driver that advertises GeForce P2P; unverified between two cards).

### Still to build (the calibrator)

1. `simulate.rs`: per-mode models (AFR, AFR with history on the display GPU,
   split-frame, pass split, foveated flat split, VR per-eye) from a trace
   + GPU speeds + `Link`; frame-warp plan from camera evidence.
2. `calibrate.rs` + `profile.rs`: classify -> measure codecs on samples ->
   plan each carried-over resource (copy / replay / broadcast / shared) ->
   simulate -> pick the best exact mode -> write the profile TOML;
   validation runs reclassify mismatched resources.
3. `unison-calibrate` CLI; profile status on the Games page; P2P row on
   Diagnostics.
4. `layer/include/unison_link.h`: the C ABI the runtime layer implements
   for each transport method.
5. Feed lab measurements in: per-GPU fixed cost per submission, link GB/s,
   8-row dispatch granularity.

## Lab results (2026-12-17, 1080p, 1024 iterations, RTX 5080 + Ryzen iGPU)

`target/release/unison-lab.exe --iters 1024 --frames 480 --verify-frames 24
--slots 128 --batch 16 --out lab-results/...` (files in `lab-results/`).

- Both GPUs import the same system-RAM blocks (VK_EXT_external_memory_host);
  no CPU copies. 5080 <-> RAM 48-50 GB/s (alone in the x16 slot), iGPU <->
  RAM 15-19 GB/s.
- Every mode bit-identical to the 5080-only reference (24/24 frames):
  split-frame, AFR with history on the 5080, AFR with history moving.
- Speed: 5080 1.20 ms/frame, iGPU 110 ms/frame (92x slower), so the best
  possible gain is +1.1 %. Measured: split-frame (calibrated) x0.995, AFR
  history-on-5080 x0.995 to x1.004 across runs, AFR history moving x0.98.
  Within noise of break-even; gains need a comparable second GPU (5070).
- Lessons: fixed cost per submission (~0.4 ms on the iGPU) decides small
  helpers; batching render tasks across frames fixes most of it; the iGPU's
  time grows in 0.8 ms steps per 8 rows (8x8 workgroups), so splits must be
  chosen by measurement (the lab sweeps them); AFR with a 90x slower GPU
  needs ~90 frames of lookahead (latency), so it is not useful there.

## Science test (2026-12-17), `unison-lab --experiment all|modes|scaling|stream`

Results in `lab-results/science-*.json`. Every run of every mode was
bit-identical to the 5080-only reference (NVIDIA + AMD).

Scaling (5080 slowed by ballast to r times the iGPU's speed, 1080p):

| r | split-frame | AFR, history on display GPU | AFR, history moves |
|---|---|---|---|
| 1 (two equal GPUs) | x2.015 (102 % of ideal) | x1.365 (37 %, batch artefact) | x1.871 (88 %) |
| 2 | x1.503 (102 %) | x1.473 (95 %) | x1.419 (85 %) |
| 4 | x1.250 (100 %) | x1.240 (96 %) | x1.199 (79 %) |
| 8 | x1.117 (93 %) | x1.122 (98 %) | x1.093 (74 %) |
| 16 | x1.058 (92 %) | x1.064 (102 %) | x1.048 (77 %) |
| 32 | x1.022 (70 %) | x1.035 (114 %) | x1.028 (89 %) |
| 93 (full speed) | x0.991 | x0.990 | x0.972 |

- Fixed cost per frame for splitting: about 0.02-0.1 ms.
- AFR with history on the display GPU at r = 1 is low because 16-frame
  batches of 110 ms frames block the display GPU for 1.8 s at a time:
  batches must be sized by time, not frame count.
- Windows' GPU watchdog (TDR, ~2 s) reset the iGPU when one submission held
  16 x 0.66 s of work: cap every submission well under 2 s.
- Heavy frames (~7 ms) at full speed: single-GPU time varied 6.8-7.2 ms
  between runs (clock / power), more than the iGPU's possible +1.1 %, so
  no gain can be claimed there without interleaved repeated A/B runs.

Streaming (game on the 5080 at ~4.6 ms/frame, lossless tile codec on GPU):

- GPU port of the MED codec matches the Rust encoder byte for byte on both
  vendors (3/3 checks every run); ratio about 1.5:1 on the synthetic frame.
- 5080 encoding every frame: 4.62 -> 5.82 ms/frame (172 fps).
- iGPU encoding from system RAM: 5080 at 4.82 ms/frame (207 fps, +21 % vs
  the 5080 encoding), iGPU 9.6 ms per 1080p encode, so it streams every
  third frame (about 100 encodes/s).
- Unexplained: the 5080's encode cost is 1.2 ms when every frame is encoded
  but about 0.1 ms per encode when every second frame is. Needs a GPU
  profiler (Nsight) before trusting the 1.2 ms.

## Real games (2026-12-17)

- SuperTuxKart 1.5 (Vulkan): layer works (identity shown in the game's own
  log), CPU-bound (GPU ~0.1 ms of a ~7 ms frame); verdict: no split.
- Quake II RTX 1.8.1 installed (per-user NSIS, unsigned, SHA-256
  9256910a...5018) into games/q2rtx. Layer with descriptor tracking + SPIR-V
  reflection captures ~40 passes/frame, 912 images (844 static, 27
  per-frame, 41 carried over = 258 MB/frame upper bound).
  GPU load at 3440x1440: 7.55 ms/frame at 100 % scale, 12.25 ms at 130 %
  (about 4K pixels), CPU ~1.0-1.2 ms: GPU-bound.
- Next: split rendering of Quake II RTX done entirely by the layer, see
  docs/SPLIT_DESIGN.md (owner: the game's own device-group SLI must NOT be
  used; the layer does everything).
- Layer now also measures CPU time per frame (time blocked on the GPU on the
  present thread is subtracted) and the frame rate during the capture.

## Hardware seen by Windows today

- NVIDIA GeForce RTX 5080 (10de:2c02)
- AMD Radeon(TM) Graphics iGPU (1002:13c0)
- No RTX 5070 detected yet.
- DXGI also lists a third adapter named "NVIDIA GeForce RTX 5080" with no
  PCI address and kernel type 0x0342 (indirect display device, cannot
  render): a virtual-monitor driver (Virtual Desktop / Meta). `gpu.rs`
  drops such adapters and merges entries with the same PCI address; the
  iGPU is recognised by the kernel's hybrid-integrated flag (type 0x2323).
  `cargo run -p unison-core --example list_gpus` prints the raw details.

## PCIe layout (checked 2026-12-16)

Board ASUS ROG Crosshair X870E Hero (BIOS 2402), Ryzen 9 9950X3D.

- RTX 5080 in PCIEX16(G5)_1: Gen5 x16 under load, 0 replays (clean
  link). Drops to Gen1 at idle (power saving, normal).
- Gen5 x4 NVMe on CPU lanes, in M.2_1 (the only CPU M.2 that leaves the
  GPU slot at x16).
- PCIEX16(G5)_2 empty.
- Manual (shared-bandwidth table, p. 15): both slots used = x8 / x8 Gen5.
  M.2_3 used = x8 / x4. M.2_2 and M.2_3 both used = slot 2 disabled.
  For two GPUs keep M.2_2 and M.2_3 empty; use M.2_1 (CPU) and M.2_4 /
  M.2_5 (chipset, Gen4).
- `tools/pcie-links.ps1` lists every device's current and max link.

## Decisions

- UI: Rust + Slint 1.19.1 (fluent-dark base style, custom components),
  font Segoe UI (SF Pro may not be used outside Apple platforms).
- Dependencies pinned exactly, each released at least two weeks before use.
- Reported memory = smallest rendering GPU.
- No driver patching; everything is user-mode layers.

## Next step

Phase 2: software linked adapter in a VKD3D-Proton fork (`NodeCount = 2`)
plus dxvk-nvapi / AGS answering "SLI on". First target: a D3D12 game with
native linked-node multi-GPU.

## Ruled out

- Patching nvlddmkm for SLI (test-signing, anti-cheat, per-driver breakage).

## Split-frame bench (2026-12-17)

Standard test: Metro: Last Light Redux, 1280x720 (r_res in Steam userdata
287390\remote\user.cfg), quality preset as the owner set it, DX11 via DXVK 3.2,
twin on the Radeon iGPU. Publisher logo video moved to
`_UNISON_backup_videos` in the game folder (RESTORE-videos.ps1 puts it back).
Close Metro with a window close, never a kill: it saves its settings then.

- `tools/bench/metro-launch.ps1` closes Metro normally, launches it through
  Steam, presses Enter through title and Continue, and prints READY when the
  level runs (new-pipeline count flat for 20 s and frames flowing).
- `tools/bench/metro-measure.ps1 -Plan tools/bench/plans/<plan>.json` runs each
  idea in the running level: writes the settings (the layer re-reads them
  live, no restart), settles, plays a fixed strafe/look pattern, and reports
  median fps, iGPU lateness (time the game waited for the twin per frame),
  band size, exchange cost and scene PSNR (DXVK overlay area left out).
- Layer stats: `target/live/split-stats.json` (twice a second);
  band pictures `split-game.ppm` / `split-twin.ppm` every 300 frames.
- Settings: split, auto (+ split_min/split_max), clip_twin, clip_game, top,
  split_marker, split_test, validate.

Constraint found: only the RTX 5080 has VK_EXT_discard_rectangles (8); the
Radeon iGPU has none, so the iGPU can be limited to one rectangle per pass.
Multi-slice / interleave / checkerboard / hex layouts on the iGPU would need
fragment-shader patching (and screen-space effects need neighbour pixels).

### Split results, Metro 720p kitchen (2026-12-17, commit c44980a + same-day)

| Config | fps |
|---|---|
| RTX 5080 alone | ~320 (GPU 22 %, CPU-bound) |
| Twin on the 5080 itself (overhead only) | 18 -> 81-86 after shadowing cached memory + precise read-back |
| iGPU twin, mirror 25 % | 17 -> 53 |
| iGPU clipped 25/10/5 % | 55.5 / 57.3 / 57.6 |
| Both clipped 25 % | 58.2 |
| Auto band | 58.4 (settles at the 2 % floor) |

iGPU profile, both clipped 25 %: 11.2 ms/frame = 853x480 scene passes 8.7 ms
(mostly vertex/geometry: scissor only removes pixels), shadow 1536^2 1.85 ms,
rest 0.5 ms. Metro renders the scene at 853x480 and upscales to 720p.
Scene PSNR 45.8-51 dB in every mode.

Conclusion: the chain works and clipping scales pixel work, but the iGPU's
fixed cost (geometry + shadows, ~10 ms) is ~3x the 5080's whole frame at
720p, so no band makes the pair faster. Next: (1) pass split: the 5080 renders
geometry passes once and shares G-buffer/shadow (~10 MB/frame via system RAM),
the iGPU does only lighting/post for its band; (2) pipelining (iGPU one frame
behind instead of lockstep); (3) measure where the 5080 is GPU-bound.
Mirroring CPU cost found and fixed: cached memory was copied whole per submit
(1.23 GB/frame); now shadowed with write-watch + exact GPU-write read-back.

### Quad view (inner view on the twin) - tried log (2026-12-17)

Mechanism (quad.rs): 3D vertex shaders (read constant data) get a SPIR-V zoom
patch (x' = kx + ox w, y' = ky + oy w); twin binds zoomed variants only in
scene passes. All zoomed shaders pass spirv-val.
- SuperTuxKart (forward, no pipeline libraries): WORKS. Full race, 2x inner
  view rendered by the iGPU, HUD unzoomed (target/live/quad-stk.png).
- Metro, pipeline libraries hidden: iGPU device lost even with zoom off
  (DXVK's monolithic path). Keep libraries (quad_keep_gpl).
- Metro, libraries kept: zoom 1.0 runs (49 fps); zoom 2.0 device lost.
- Fixed: stale pipeline re-bind across recordings (crashed AMD in STK).
- Zoomed libraries + re-linked pipelines: 441 variants (119 linked), still lost.
- twin_robust (robustBufferAccess/robustImageAccess): no change.
- VK_EXT_device_fault on the twin: READ_INVALID at 0xbeefdeadb000 (poison) and
  0x390a000 (null base + offset).
- No descriptor is nulled on the twin (template + plain writes checked).
- Zoom only 1280-wide passes: survives. Zoom only 853-wide (scene): lost.
  -> fault is in Metro's deferred scene passes (G-buffer/lighting at 853x480).
Next: zoom only the first N scene passes (binary search the culprit), log each
scene pass's attachments to tell G-buffer from lighting passes.
- Pass bisect (quad_max_pass): "0..0 ok, 0..1 lost" -> scene pass 1 = G-buffer
  (4 colour + depth clear). CAUTION: the per-frame pass counter resets at
  present, but DXVK records the next frame before presenting, so indices can
  run past the limit (a GPU-AV run with max 2 showed NO visible zoom). Number
  passes per recording frame instead before trusting the bisect.
- GPU-assisted validation (gpu_av): no invalid access reported, but zoom was
  not visibly active in that run (see above), so inconclusive.
- Bench: slow loads can leave the game on "PRESS ANY KEY" while commands per
  frame are already high; check for the loading screen before READY.
- SOLVED (2026-12-17 05:18): Metro quad view renders a correct 2x inner view
  on the iGPU (target/live/quad-metro.png), 100 % of scene binds zoomed, no
  device loss. Two root causes:
  1. The patch READ BACK the position output (OpLoad of an Output variable
     written component by component by DXVK) - the AMD driver faults on that
     (READ_INVALID 0xbeefdead...). Fix: scale the value at each STORE to the
     position (x, y components by k; whole-vector stores fully).
  2. Tessellated pipelines (Metro tessellates characters) write the final
     position in the tessellation evaluation stage: patch the LAST geometry
     stage (GS, else TES, else VS).
  Also needed: keep DXVK's pipeline libraries (quad_keep_gpl), zoom the
  pre-rasterization libraries and re-link, zoom only scene passes (853 wide
  in Metro: quad_only_w) so the 2D overlay/upscale stay unzoomed.
- Pass-index bisect results above were partly wrong (counter issue); the
  store-time patch made them moot.

## Overhead work, 2026-12-17 (making two GPUs faster than one)

Goal set by the owner: keep going until Unison measurably beats one GPU.
Reference: 5080 alone ~320 fps (720p kitchen, CPU-bound); twin on the 5080
itself, old code: ~92-103 fps.

Measured cost breakdown (twin "same", clipped 25 %, old synchronous present):
sync_ms 6.2-6.5 per frame (7.6 syncs, 9.5 MB dirty pages, copied twice),
read-back 33.5 MB/frame (image-to-buffer copies marked whole 32 MiB DXVK
buffers), plus both GPUs drained at every present.

Tried, in order:
1. Pipelined present with a GPU wait on a game timeline value that a helper
   thread signals from the CPU (wait-before-signal) -> Metro froze at once
   (not responding, no log lines). Removed. Exchange now waits on the CPU
   for the twin's band copy only; the game GPU is never drained; the twin
   may trail by `twin_lag` presents (default 2) instead of going idle.
   Settings: `sync` (old way), `twin_lag`.
2. Shared host memory (`shared_host`, launch): host-visible allocations are
   one RAM block both GPUs import (VK_EXT_external_memory_host). CPU cost
   fell to sync 0.00 ms, submit 0.13 ms - but fps fell to 44: profiler
   showed the twin at 22.8 ms/frame (scene 14.7 ms, shadow map 6.3 ms).
   - twin on HOST_CACHED type: suspected snooping; uncached type: no change.
   - write-combined pages (PAGE_WRITECOMBINE): no change.
   - Real cause: DXVK's type-4 (ReBAR, DEVICE_LOCAL|HOST_VISIBLE) allocations
     cannot import a RAM pointer, and the code fell back to type 2 (system
     RAM): Metro's buffers moved out of VRAM for both GPUs.
   Fix: full sharing only where the game asked for a system-RAM type (its
   type unchanged). VRAM-backed mappings keep the shadow; with an
   integrated twin the shadow itself is imported by the twin (it reads in
   place, no twin copy).
3. GPU writes into shared/imported memory are done by the game GPU only
   (twin skips copies/fills/updates/query copies there) and are still noted
   for read-back into shadows.
4. Image-to-buffer copies now mark their exact byte range (format table),
   not the whole destination buffer.

Results after the fixes (Metro kitchen):
| Setup | Before | After |
|---|---|---|
| 720p, twin on the 5080 itself, clipped 25 % | 91.7 fps | 158 fps |
| 720p, iGPU twin, auto band | 53-58 fps | 88.5 fps |
| 5080 alone, 720p (reference) | ~320 fps | - |
| 3440x1440 Very High SSAA 4x, 5080 alone | - | ~95 fps (GPU-bound) |
| same, iGPU twin auto band (settles at 1 %) | - | 21.9 fps |

Why the iGPU cannot win: the 9950X3D's Radeon has 2 compute units, about
1/100 of the 5080. At the GPU-bound setting the twin profile is 54.6 ms per
frame at a 1-3 % band (6880x2880 scene passes 34 ms, frame-size passes 9.6 ms,
shadow map 4.4 ms, small post passes 4.7 ms): replaying the shared work alone
is ~5x the 5080's whole frame. Split frame needs a second GPU that can do
the shared work (geometry, shadows) within the main GPU's frame time: a
discrete card. The iGPU's useful role is side jobs, not frame rendering.

Bench: the layer now writes game-stats.json (fps, shader modules, render
passes per frame) with or without a twin; the launcher and measure script
fall back to it, so a no-twin baseline runs unattended. DXVK passes shaders
inline, so the module count barely moves; the launcher's load detection
still fails without a twin (the level loads anyway; confirm by screenshot).
Metro's GPU-bound test config was a temporary user.cfg change, restored from
games/metro-appdata-user.cfg.before-gpubound-20261217-124154.

5080 per-pass times, Metro kitchen, 3440x1440 Very High SSAA 4x, no twin
(120 frames, target/live/trace-5080-gpubound.json): 10.05 ms/frame timed.
- 6880x2880 scene passes 6.20 ms (61.7 %), 3440x1440 frame passes 3.26 ms
  (32.5 %), 1720x720 0.41 ms, shadow map 3072x3072 0.09 ms (0.9 %).
- Shadow offload to the iGPU is not worth it: it saves at most 0.09 ms on
  the 5080 and costs 4.4 ms on the iGPU (49x).
- Estimated shared (replayed-on-every-GPU) share of the 5080 frame ~11 %:
  iGPU fixed costs at a 1-3 % band (geometry in scene passes 34 ms, frame
  passes 9.6 ms, small passes 4.7 ms, shadows 4.4 ms) divided by the
  measured 49x ratio. 94 % of the 5080's time is screen-sized passes, so
  split frame suits a capable second GPU.

## Metro's own multi-GPU code (investigated 2026-12-17, owner's request)

- metro.exe is SteamStub-wrapped (.bind section, .text entropy 8.00 on
  disk). tools/re/dump_module.py dumps the decrypted image of the running
  game (games/metro-mem.bin, git-ignored; .text entropy 6.45 in memory).
- The decrypted image contains NVAPI wrappers (found by function ID) for
  GetCurrentSLIState, SetResourceHint, Begin/EndResourceRendering and
  EnumPhysicalGPUs: the AFR hints an SLI-aware game gives NVIDIA's driver.
- Nothing references them: no direct or jump calls, no RIP-relative or
  absolute pointers to those functions. Only NvAPI_Initialize is called.
  They are dead code linked in from nvapi.lib. No AMD AGS (CrossFire) use.
- So Metro has no code that renders on two GPUs. Its multi-GPU support was
  NVIDIA's driver doing alternate-frame rendering (implicit SLI) with a
  profile, on identical bridged cards; the game at most hinted. Under DXVK
  the real nvapi64 cannot talk to DXVK's devices anyway.

## Async replay (2026-12-17)

Goal: the twin's command recording off the game's threads. Live setting
`async_replay` (default off). Code: crates/unison-layer/src/replay.rs, the
generator (tools/vkgen/gen.py: `defer_cmd`, `copy_expr`, `map.deep()`), and
hand-written twin calls through `replay::run`.

Design: command hooks make the game's call, deep-copy pointed-to data on the
game's thread (the generated translators run with an identity Map act as
deep copiers), queue a closure; one worker translates and calls the twin's
driver in order. Drains (wait for the worker) before submits, command pool
reset/destroy, command buffer allocate/free and on switching.

Measured first (twin on the 5080, 720p, clipped 25 %, windowed): twin side
of command hooks 1.19-1.33 ms/frame on the game's thread, of which only
0.40 ms in the twin driver: translation (map lock, hash lookups, allocs) is
two thirds, so translation moves to the worker too.

Tried, in order:
1. Plain worker: Metro froze at once. Watchdog in drain (2 s) + job names
   showed the worker inside one job (vkCmdCopyImage2) for good.
2. Debugger: cdb in Windows Kits is broken here (exits 0xC0000138 even for
   -version). Wrote tools/re/stacks.py (dbghelp StackWalk64 on a live
   process) and tools/re/minidump.py; release builds now keep line tables
   (Cargo.toml debug = "line-tables-only") so Rust backtraces name functions.
3. Stacks: the worker was running inside NVIDIA's vkCmdCopyImage2 (spinning
   on garbage) while holding the twin map lock; game and present threads
   waited for the lock. Cause: the translators only deep-copied members that
   carry handles; pRegions (no handles) still pointed into the game's
   memory, reused by the time the worker ran. Fix: translators deep-copy
   every pointer member when map.deep() (arrays with a length, structs with
   pNext chains, byte data, strings). The worker also releases the map lock
   before the driver call.
4. Logging no longer takes the global lock (file first, Live page copy only
   with try_lock): a logging worker job could deadlock against a thread
   holding it, and the watchdog itself could not report.
5. Working but slower: 244.8 -> 225.5 fps (twin side of hooks 1.32 -> 1.73
   ms on the game thread, drain 1.17 ms, worker 2.72 ms). Per-command channel
   sends and worker wake-ups (~5,500 per frame) cost more than they moved.
6. Batching per recording thread (256 commands, flushed at command buffer
   end and on drain; only sent batches count for drain), worker spins before
   sleeping: 208-214 fps (worse: the submit waited 1.9 ms for the worker,
   which received each command buffer only when it ended).
7. Twin submits deferred as worker jobs (game's thread waits only at
   lockstep waits and at present for the band): 206-210 fps; present drain
   1.7 ms, worker 2.9 ms/frame (twice the inline cost: per-copy mallocs on
   both threads, cross-thread frees).
8. Faster translation for both modes, measured (async off / on, fps):
   - handle maps with a multiply-shift hash: 245-248 / 215-222
   - Arena 4 KB bump chunks + per-thread pool: 253-261 / 230-234
   - per-command timers opt-in (live `timers`): 273-278 / 246-252
     (async on: worker 1.65 ms/frame, present drain 1.0 ms)

Result: async replay works (no hangs, same PSNR) but is ~10 % slower than
inline in this case, so it stays off. The inline path got 13 % faster.

Reference, same scene, windowed 720p: 5080 alone 326 fps (GPU 20 %).
Twin on the 5080 itself, clipped 25 %: 91.7 fps this morning (fullscreen,
old code) -> 273-278 fps now: overhead 72 % -> ~15 %.

Why async loses here, and what would make it win:
- The present waits for the worker (the band of this frame needs the
  twin's frame), so overlap exists only within a frame.
- Options: (a) several workers, one per command buffer (DXVK records
  several per frame; pools differ); (b) pipelined band (twin one frame
  behind, needs warp at the seam: an owner decision, it breaks "visually
  identical" without the warp); (c) cheaper copy pass (copy only what the
  hook reads, skip re-translation of copies).

Side finding: windowed Metro runs ~245 fps with the twin on the 5080
(fullscreen earlier: 158 fps) at the same settings.

### Async replay, part 2 (multi-worker, band lag)

9. Three recording workers (command -> worker of its command buffer's pool,
   so one pool is only used by one thread) + one submit thread (each submit
   waits for the recorders' work queued before it). First run: 2 workers
   lost the device - cause: switching the worker count moved a command
   buffer to another worker while its old worker still had queued commands
   (recorded out of order). Fix: drain when a buffer's route changes; routes
   carry a generation and are invalidated on pool/buffer churn.
   Result: 1w 240, 2w 248, 3w 251 vs off 276 fps.
10. Band lag (live `band_lag` 1): the 5080 stitches the band the twin
    finished for the previous frame; this frame's copy is only queued.
    No change (the wait was elsewhere).
11. Per-place drain stats (split-stats "drains"): ~15 drains a frame came
    from vkCmdSetDepthBias2EXT - DXVK chains VkDepthBiasRepresentationInfoEXT,
    and the deferral path took only null pNext. Fix: pNext-only structs are
    copied with their chain (tr_chain with the identity map).
12. Twin pool resets as worker jobs (live `pool_jobs`): crashes inside
    nvoglv64.dll (access violation, offset 0xda366c), also with one worker,
    so an ordering problem, not pool sharing. Worth only ~0.15 ms/frame;
    left off.

Result (twin on the 5080, 720p windowed, clipped 25 %):
async off 272-277 fps, async on 3 workers 272 (lag1 280), 1 worker 281;
drain 0.26-0.38 ms/frame. Async replay is now even with inline; kept off by
default. 5080 alone: 326 fps.

## Paused for the RTX 5070 install (2026-12-20)

Owner is shutting the PC down to fit the RTX 5070 as the second GPU. Repo
moved to GitHub the same day (private, PR-only, see CLAUDE.md and
docs/COLLAB_CONTEXT.md). Nothing is running and no work is half done.

When the PC is back, in this order:

1. Check the card is seen: `nvidia-smi` should list both GPUs, and
   `tools/pcie-links.ps1` should show each one's PCIe gen and width (the 5070
   in slot 2 may run x8 or x4, so note what it actually gets).
2. Run the Unison app once and check GPU discovery lists the 5080, the 5070
   and the iGPU (the virtual-monitor fake "RTX 5080" is still filtered).
3. Overhead first: twin mirroring with the twin on the 5070, Metro Last
   Light Redux windowed, against 5080 alone (last numbers: 275 vs 326 fps
   with the twin on the 5080 itself).
4. Then band split with the fps-seeking balancer, then AFR, both in Metro
   GPU-max (`tools/bench/metro-config.ps1 -Mode gpu-max`, 101 fps on the 5080
   alone). Forecast is about 1.3 to 1.4x. Image check against the single-GPU
   frame stays the bar.
5. Put the results here and in docs/SPLIT_LAB.md, and open issues for
   whatever breaks.

Open: issue #1 (clippy burn-down).
