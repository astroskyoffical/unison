# Unison charter (agreed with the owner, 2026-12-17)

**Unison is a "bring your own second GPU" driver layer that gives any game
multi-GPU rendering, whether or not the game supports it.**

## Non-negotiables

1. **Unison does all of the multi-GPU work.** A game's own SLI / CrossFire /
   device-group code is never used, even when it exists (Fallout 4,
   Quake II RTX). The game always sees exactly one GPU.
2. **Universal by construction.** The mirroring layer covers every Vulkan
   function and structure, generated from Khronos' vk.xml; only the special
   cases (memory, device addresses, swapchain, splitting) are hand-written.
3. **Automatic.** Calibration captures, classifies, tests every split type and
   picks the best measured one per game. The transport is chosen from what
   the hardware offers: peer-to-peer when available, otherwise the best PCIe
   path through system RAM, compression only when the link is the
   bottleneck.
4. **Bring your own GPU.** Similar GPUs recommended; mixed vendors and iGPUs
   allowed (the iGPU proves the concept today).

## Decisions

| Topic | Decision |
|---|---|
| APIs | Vulkan engine first; DX9-11 via a DXVK fork and DX12 via a VKD3D-Proton fork route into the same engine. |
| Correctness bar | Visually identical, measured against the single-GPU frame (no seam, no flicker, PSNR threshold such as 45 dB). Bit-exact only for same-model GPUs. |
| No gain found | Render on one GPU at full speed; the helper does side jobs. Never ship a slower game by default. |
| Split types | Calibration tries split-frame, pass split and AFR (with frame warp) and picks the best measured result within a latency limit; the trade-off is shown in the app. |
| Install model | Driver-like: registered once as an implicit Vulkan layer, dormant unless the game is enabled in the Unison app; removable with one click. |
| Anti-cheat | Warn but allow; the user decides per game. |
| Profile hints | NVIDIA SLI profile bits from the driver; Unison's own calibration results; a shared open profile database; developer hints via NVAPI/AGS (answering SLI/CrossFire queries, never using the game's multi-GPU rendering). |
| Platforms | Windows first; Linux later (Proton games, P2P). |
| Controls | Automatic, with an expert panel that shows and can override split, transport, codec and timings. |
| Identity | Strongest GPU's name and IDs (keeps DLSS and similar available), smallest GPU's VRAM. |
| Side jobs | Frame generation, upscaling / neural post-processing, stream and capture encoding on the helper. |
| First targets | Quake II RTX (native Vulkan) and a DX11 game through DXVK, in parallel. |
| Release | Private now; open source later. |

## First milestone (proof of concept, RTX 5080 + Radeon iGPU)

A live, unmodified game renders each frame with part on the 5080 and part
on the iGPU through Unison alone; the merged image matches the single-GPU
frame by the correctness bar; it is shown live in the Unison app. Speed is
not judged until a comparable second GPU (RTX 5070) is installed.
