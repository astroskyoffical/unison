# Handoff / progress

## State (2026-12-16)

- Scaffold built: `crates/unison-core` (GPU discovery via DXGI, virtual-GPU
  rules in `plan.rs`, executable scanning in `game.rs`, TOML settings) and
  `crates/unison-app` (Slint front end, dark, macOS-style).
- Reference sources shallow-cloned into `third_party/` (git-ignored):
  open2gpu, DualGPU-AFR, cf-probe, dxvk, vkd3d-proton, dxvk-nvapi,
  LatencyFleX, CrossfireAPI11, gamescope-eGPU, xr_multi_gpu,
  Neural-coprocessor.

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
