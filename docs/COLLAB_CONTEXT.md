# Collab context (shared memory for every agent)

Claude Code, Antigravity (agy CLI and desktop chat), Gemini and any reviewer
CLI we add later read this before working on Unison. Keep it short and
current. The owner's word wins over anything here; their comments on GitHub
Issues and PRs are the final call.

## What Unison is

A "bring your own second GPU" driver layer. A game sees one GPU (the strongest
one) while two or more GPUs share the rendering underneath. It rebuilds what
SLI used to do, in user-mode Vulkan layers, without NVIDIA's help. DX9 to 11
games come in through DXVK, DX12 later through VKD3D-Proton.

Full rules: [CHARTER.md](CHARTER.md). Design: [DESIGN.md](DESIGN.md),
[SPLIT_DESIGN.md](SPLIT_DESIGN.md). Day-by-day results and what was tried:
[HANDOFF.md](HANDOFF.md), [SPLIT_LAB.md](SPLIT_LAB.md).

## Non-negotiables

1. Unison does all multi-GPU work. Never use the game's own SLI, CrossFire
   or device-group code. The game always sees exactly one GPU.
2. The mirroring layer is generated from Khronos vk.xml (tools/vkgen). Only
   special cases are hand-written. Don't hand-edit `crates/unison-layer/src/gen/`,
   change the generator and regenerate.
3. Correctness bar: visually identical to the single-GPU frame (no seam, no
   flicker, PSNR around 45 dB or better). Measure it, don't eyeball it.
4. Never ship a slower game by default. No gain means one GPU at full speed.
5. Never stop at a blocker. Bisect, measure, fix. Every attempt goes in the
   tried log in HANDOFF.md so nobody repeats a dead end.

## Owner directives

- Bench games run windowed only, never fullscreen (Metro: `r_fullscreen off`
  in both user.cfg copies).
- Numbers come from real games (Metro Last Light Redux, SuperTuxKart,
  Quake II RTX), never synthetic-only.
- Report what was measured, with the command and the numbers. Say clearly
  what wasn't verified.
- Repo is private for now; open source later.

## Where things stand (2026-12-20)

- Twin mirroring runs Metro Last Light Redux in-level; mirroring overhead cut
  from 72 % to about 15 % (275 fps with the twin vs 326 alone on the 5080).
- Split modes working: band (split-frame) with an fps-seeking balancer, AFR
  (sync and deferred present), quad view (inner view on the twin).
- Only second GPU so far is the Ryzen iGPU. With the 5080 slowed to match it,
  nothing beats one GPU yet: the iGPU is the AFR limit (~21 ms a frame).
- Async replay (3 recording workers + submit thread) is even with inline, so
  it stays off by default.
- Heavy test case ready: Metro GPU-max (4x SSAA, Very High, 3440x1440
  windowed) at 101 fps, 99 % GPU on the 5080.
- Next: install the RTX 5070 as the second GPU and rerun overhead, band, AFR
  and the balancer in Metro GPU-max. Forecast about 1.3 to 1.4x.

## Machine

Windows 11, RTX 5080 (slot 1), AMD Radeon iGPU, RTX 5070 waiting to go in.
Rust stable, Vulkan SDK (needed for unison-lab shaders and tools/vkgen),
Python 3.11.

## How we work

See [../CLAUDE.md](../CLAUDE.md): branch, PR, green CI, `reviewer:approved`,
merge. Reviews land in [REVIEW_LOG.md](REVIEW_LOG.md).
