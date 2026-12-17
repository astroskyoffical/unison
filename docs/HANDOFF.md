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
