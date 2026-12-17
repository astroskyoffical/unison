# Split lab: a matched pair, every split idea, measured live

Owner's brief (2026-12-17): slow the RTX 5080 down to the Radeon iGPU's
speed, then try every way of splitting a frame between two GPUs, live in
SuperTuxKart, and *show* the split moving as it balances. From the scaling
of a matched pair, extrapolate what a strong second card (5070) would do.

## Matched pair

- `tools/gpu/lock-5080.ps1` (admin runner): graphics 180 MHz, memory
  810 MHz (floors: 180 / 405). `tools/gpu/unlock-5080.ps1` restores.
- Bit-for-bit identical is impossible (different chips); the target is
  time-matched. SuperTuxKart 1600x900 full frame, measured: 5080 locked
  3.45 ms, iGPU 3.16 ms. No software ballast needed so far.
- At 2560x1440 the locked 5080 alone runs ~165 fps at 99 % GPU: GPU-bound,
  as intended.

## Live view (`show`)

- The second GPU's pixels tinted cyan (fused into the band copy: the upload
  buffer is write-combined, a read-modify-write there cost 550 ms/frame).
- Seam line (`split_marker`), readout top right (hud.rs, 5x7 font): mode,
  5080 / second GPU share, fps, wait for the second GPU, image match (PSNR),
  and a two-colour load bar.
- Screenshot: shots/splitlab-band30.png.

## Balancers

- `auto`: moves the band by the game's wait for the twin. In SuperTuxKart
  the twin's fixed cost is always on the critical path (lockstep), so it
  slides to its floor.
- `auto_seek`: frame-rate seeking (every 0.6 s a step; reverse with a
  smaller step when fps drops). Model-free; the band hunts and settles.
- Planned: model balancer (per-GPU time = fixed + per-pixel, fitted online
  from GPU timestamps; choose the split that minimises the slower GPU).

## The ideas

| # | Idea | How | Needs | Status |
|---|---|---|---|---|
| 1 | Band (SFR) | second GPU renders the bottom rows | done | measured |
| 2 | Auto band | balance by measured load | done (wait / fps seek) | measuring |
| 3 | Band lag | 5080 shows the second GPU's band of the previous frame | done | no gain yet (lockstep) |
| 4 | Coarse stripes | interleave 32-64 row stripes (modern SLI) | 5080: discard rectangles (8); iGPU: fragment-shader discard patch | to build |
| 5 | Scanline interleave | literal 1-row alternation (demonstrates the 2x2-quad waste) | shader patch | to build |
| 6 | Checkerboard tiles | 64x64 tiles alternate between GPUs | shader patch, 2-D tile mask | to build |
| 7 | Hex / brick tiles | offset tile layout (load balance in both axes) | shader patch | to build |
| 8 | Foveated split | 5080 draws the centre at full rate; second GPU the periphery (coarse shading) | VRS on the iGPU, composite | to build |
| 9 | Quad view | second GPU renders a zoomed inner view, composited | quad.rs (proven), composite | composite to build |
| 10 | Scan-out ordered (beam chasing) | second GPU takes the bottom band and gets until the beam reaches it | tearing present + scanline query; fullscreen only | needs owner OK (windowed rule) |
| 11 | AFR | GPUs alternate frames | history transfer, pacing | to build |
| 12 | AFR + warp | AFR with a reprojection of the late frame | warp | to build |
| 13 | Pass split | second GPU renders a whole pass (shadows) | pass skip + transfer | 5080 shadow 0.09 ms in Metro: low value there; test in the matched pair |
| 14 | Post split | second GPU runs post-processing on the 5080's frame | frame transfer | to build |
| 15 | Sort-last (draw split) | each GPU draws half the draw calls full-screen; depth composite | depth transfer, composite; splits geometry, not pixels | to build |
| 16 | Tile cost map | per-tile cost from last frame, greedy assignment | timestamps per tile | to build |
| 17 | Temporal checkerboard | GPUs render alternating pixels per frame, reconstruct | shader patch + resolve | to build |
| 18 | Variable-rate split | second GPU's region at coarser shading rate | VRS (both GPUs support it) | to build |

## Results log

(see the end of this file; newest last)

### Results 2026-12-17 (SuperTuxKart lighthouse, 2-lap profile races, whole-race average fps)

5080 locked 180 / 810 MHz, 2560x1440 windowed:
| Config | avg fps |
|---|---|
| 5080 alone | 167.2 |
| pair band 15 % | 161.4 |
| pair band 25 % | 158.1 |
| pair seek | 156.9 |
| pair 25 % async + band lag | 159.6 |
(With the twin, the CPU side caps STK at ~160 fps: no GPU split can show.)

5080 locked 180 / 405 MHz, 3440x1400 windowed (alone GPU-bound):
| Config | avg fps |
|---|---|
| 5080 alone | 103.8 |
| pair band 25 / 35 / 45 % | 90.6 / 86.7 / 84.5 |
| pair seek | 92.4 |
| pair 25 % band lag (+async, +twin_lag 3) | 87.4-89.1 |

Diagnosis (same scene):
- 5080 render pass GPU time: alone 8.72 ms, pair with 25 % fewer pixels
  8.23 ms (-6 %): at 180 MHz STK is geometry-bound on the 5080, so pixel
  splits cannot lower its time.
- Pair: 5080 98-99 % busy, game waits 5.6 ms/frame for the iGPU's band,
  whose geometry replay dominates its frame too. CPU side negligible
  (replay 0.05 ms, sync 0.09 ms).
- Full frames at 2560x1440: 5080 (180/405) 7.26 ms, iGPU 9.76 ms.
Conclusion: every pixel split (band, stripes, checkerboard, hex, scanline,
foveated, scan-out) is bounded by duplicated geometry here. Splits that
divide geometry: AFR (whole frames) and sort-last (draw calls). Next: AFR
with deferred present (the iGPU's frames shown in order without the game
thread waiting), then sort-last.

### AFR and diagnostics (same day)

- AFR (`afr`): draws in frame-shaped scene passes alternate between GPUs;
  off-screen passes (STK's 674x674 minimap texture) draw on both (without
  that, the minimap vanished on alternate frames - the classic AFR
  dependency). `afr_defer`: the second GPU's frame is presented one present
  later so both GPUs work at once. Secondary command buffers that continue a
  render pass are treated as part of it (STK turned out to draw in
  primaries; kept for other games).
- Whole races, 3440x1400, 5080 180/405 MHz: alone 104.3; band 25 % 89.4,
  40 % 85.3, seek 89.2; AFR sync 95.4, AFR deferred 95.7.
- Counters: AFR skips ~42-55k draws per GPU over a sampling window,
  band clipping clips ~2 scissors a frame: both mechanisms work. Yet the 5080's
  render pass stays ~10 ms on frames where it skips every draw: its time is
  pass overhead (attachment load/clear/resolve/store at 405 MHz memory,
  ~26 GB/s), not draws. Next: confirm by raising only the memory clock;
  under AFR shrink the non-owner's render area to a sliver.

### Bandwidth and AFR sliver (same day)

- 5080 alone, 3440x1400, core 180 MHz: memory 810 MHz -> 164 fps,
  memory 405 MHz -> 104-105 fps. At 405 MHz the slowed 5080 is memory-
  bandwidth-bound.
- AFR with the non-owner's scene passes clipped to a 32-row sliver:
  sync 96.4, deferred 96.4 (alone 105.0).
- Capture under deferred AFR: each capture "frame" holds two game frames
  (deferred presents return before the capture counts them): one 7-13 ms
  pass (the 5080's own frame) and its skipped twin (0.02 ms). The 5080
  needs ~9 ms per two frames: it is no longer the limit. The pair runs at
  ~96 fps, so the iGPU delivers a frame every ~21 ms - slower than the
  ~13 ms estimated from 2560x1440. Next: profile the iGPU under AFR
  (profiler is tied to the band path) and time the 19 MB frame handoff.
- 5080 unlocked afterwards (tools/gpu/unlock-5080.ps1).

## Metro GPU-max workload (2026-12-17, 5080 at stock clocks)

- Metro accepts only its menu supersampling values (off, 0.25x, 0.5x, 2x,
  3x, 4x = r_supersample 4.0); 6.25 and 9.0 are saved but render at 1x.
- Heaviest windowed setup (games/metro-user.cfg.gpu-max, switch with
  tools/bench/metro-config.ps1 -Mode gpu-max|owner): 3440x1440 windowed
  (client 3424x1353), Very High, 4x SSAA, tessellation, SSGI, motion blur
  high, Advanced PhysX off (CPU). Kitchen: 101 fps, 5080 99 % busy, 344 W of
  a 360 W limit. GPU 9.72 ms/frame: supersampled scene 6848x2706 6.06 ms,
  full-resolution passes 3.09 ms, the rest <0.6 ms. CPU ~3.5 threads busy.
- V-Cache die = logical processors 0-15 (tools/cpu-l3.py). Process Lasso
  (owner's) re-pins metro.exe to 0xFFFF0000 at once; not changed.
- 60 fps in this game needs more pixels than a window allows: fullscreen
  with NVIDIA DSR (about 1.78x: 4587x1920 + 4x SSAA ~ 57-60 fps).
