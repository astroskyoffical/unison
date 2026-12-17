<!-- Web research compiled by a research helper on 2026-12-17. Numbers marked unverified were not confirmed against a primary source. -->
# Compression methods for cross-GPU frame transfer (Unison)

Scope: moving render-target data between an RTX 5080 and an RTX 5070 over PCIe 5.0 x8 (about 25 GB/s per direction, the figure given in the brief). Buffers: final display image (RGBA8 or RGBA16F), TAA/upscaler history (RGBA16F, lossless), depth (D32F, lossless), motion vectors (RG16F, lossless), small buffers.

Conventions:
- Ratio = original size / compressed size (higher is better), unless marked otherwise. The Falcon paper reports compressed / original; those values are converted here and labelled.
- "unverified" = the number appeared only in a search snippet or a secondary summary, or I could not find it in a readable primary source. The fetch tool could not read several PDFs (they returned as binary), so those papers' tables were not checked directly.
- Throughput definitions differ between papers (kernel-only vs. end-to-end including host or device copies). Each figure states which one the source used where the source said.

## 0. Key findings

1. General-purpose lossless GPU compressors reach only about 1.1 to 1.3x on scientific float data. FCBench (arXiv 2312.10301, Quadro RTX 6000) averages: MPC 1.32, nvCOMP LZ4 1.30, ndzip-GPU 1.21, nvCOMP Bitcomp 1.09, GFC 1.09. Falcon (arXiv 2511.04140, RTX 5080, 12 datasets, mostly double precision time series and sensor data) reports 3.34x for its own method, 1.73x for LZ4, 1.36x for GDeflate, 1.06x for Bitcomp and 1.00x for ndzip. Neither benchmark contains render-target data.
2. Throughput of 100 GB/s or more exists for some GPU lossless methods, but the two papers disagree by about 100x on the same codec. Bitcomp compresses at 240 GB/s in FCBench (RTX 6000, average) and at 2.81 GB/s in Falcon (RTX 5080, "original size / total processing time"). The likely cause is measurement scope (copies, batching, per-call overhead). This is my inference, not verified. Our own benchmark must report kernel-only and end-to-end times separately.
3. Link arithmetic (derived from the brief's 25 GB/s): a 4K RGBA16F frame is 66.4 MB and takes 2.66 ms uncompressed. A 4K RGBA8, D32F or RG16F frame is 33.2 MB and takes 1.33 ms. At a 1.2x ratio the RGBA16F frame takes 2.2 ms; at 2x, 1.33 ms; at 4x, 0.66 ms. A 1.1 to 1.3x lossless coder saves about 9 to 23% of link time.
4. If history, depth, motion vectors and an RGBA8 final frame all cross the link every frame at 4K, that is about 166 MB, or 6.6 ms uncompressed. The frame budget at 144 Hz is 6.9 ms and at 60 Hz is 16.7 ms. At 2x that becomes 3.3 ms; at 1.2x it stays at 5.5 ms (derived; assumes every listed buffer crosses every frame, which depends on the split design).
5. Memory bandwidth is not the constraint for codec throughput. RTX 5080 has 960 GB/s and RTX 5070 has 672 GB/s (TechSpot spec pages). One encode pass reading 66 MB and writing about 33 MB moves about 99 MB, or roughly 0.10 ms at 960 GB/s and 0.15 ms at 672 GB/s before compute cost (derived, ideal lower bound).
6. The quantified GPU lossless results I found are all for float datasets (time series, sensor, HPC simulation). None covers render targets, and I found no public quantified ratio for render-target delta colour compression (DCC) or depth plane coding on modern GPUs. AMD's DCC article gives no ratios. The per-tile ratios in the Hasselgren/Akenine-Moller depth work could not be retrieved (host unreachable).
7. Lossy low-latency codecs are fast at 4K. PyroWave encodes 4K in 0.25 ms on an RX 9070 XT (author's measurement). Its documented inputs are YCbCr 4:2:0 and 4:4:4 only, with no RGB or HDR support stated, and it publishes no numeric quality metrics in the text.
8. Portability: Vulkan compute (PyroWave), HLSL/D3D12 (GDeflate reference decoder) and Vulkan Video H.264/H.265 encode (NVIDIA, Intel, AMD) are portable. nvCOMP, ZFP's CUDA path, cuSZp, Falcon and NVENC are NVIDIA/CUDA-only.

## 1. Summary table: lossless GPU compressors (general and numeric)

| Method | Lossless / lossy | Data it suits | Ratio (source, dataset) | GPU throughput (source, GPU) | Latency at 4K | Portable? | License | Link |
|---|---|---|---|---|---|---|---|---|
| nvCOMP Bitcomp | Lossless; also an error-bounded lossy mode (divide by delta, convert to int, then lossless encode) | FP16/32/64 scientific arrays | 1.09x avg (FCBench, 4 domains). Falcon: 1/0.947 = 1.06x avg (RTX 5080) | FCBench (RTX 6000, Turing): 240.3 GB/s compress, 122.5 GB/s decompress, averages. Falcon (RTX 5080, total processing time): 2.81 / 1.94 GB/s | Not measured | No, CUDA / NVIDIA only | NVIDIA Software License Agreement, per the nvCOMP 2.4.1 download page; current version not checked | https://docs.nvidia.com/cuda/nvcomp/bitcomp.html |
| nvCOMP LZ4 | Lossless | Byte-oriented data with exact repeats; weak on raw float bit patterns | 1.296x avg (FCBench). Falcon: 1/0.579 = 1.73x. FCBench time series domain: 1.60x | FCBench (RTX 6000): 2.7 / 53.4 GB/s. Falcon (RTX 5080): 1.52 / 2.44 GB/s | Not measured | No, CUDA. The algorithm-selection page lists the Blackwell hardware decompress engine only on B200, B300, GB200 and GB300 | As nvCOMP above | https://docs.nvidia.com/cuda/nvcomp/algorithm_selection.html |
| nvCOMP Cascaded | Lossless | Integer and typed numeric data (run-length, delta, bit-pack cascade) | Not found | Release notes give relative gains only. The "500 GB/s" figure from a secondary source is unverified | Not measured | No, CUDA | As nvCOMP above | https://docs.nvidia.com/cuda/nvcomp/release_notes.html |
| nvCOMP ANS / gANS | Lossless | Entropy coding of typed data | Not found | ANS: relative gains only (release 2.4.0: "up to 7x"; release 5.3.0: "up to 2X"). gANS "530 GB/s on BF16" is from a secondary source, unverified | Not measured | No, CUDA | As nvCOMP above | https://docs.nvidia.com/cuda/nvcomp/release_notes.html |
| GDeflate (Microsoft DirectStorage) | Lossless. Output is a standard DEFLATE stream, reordered for 32-way parallel decode | Generic bytes; asset decompression | Same as DEFLATE by design (README). Falcon (RTX 5080): 1/0.736 = 1.36x | No GB/s figure in Microsoft's README. Microsoft's example (secondhand): 5.65 GB in 0.8 s with GPU vs 2.36 s on CPU, undisclosed PC. Falcon: 4.46 / 4.52 GB/s | Not measured | Partly. The repo includes an HLSL GPU decompressor (D3D12). Vulkan and CUDA are not named in the README | Apache-2.0 per Microsoft's Dec 2022 blog. A third-party index lists MIT. LICENSE file not checked | https://github.com/microsoft/DirectStorage/blob/main/GDeflate/README.md |
| ndzip-gpu (Knorr, Thoman, Fahringer; SC21) | Lossless | Scientific float grids (1D to 3D); predictor plus bit-level residual coding | FCBench (RTX 6000): 1.206x avg, HPC domain 1.42x. Falcon (RTX 5080): 1/0.996 = 1.00x | FCBench (RTX 6000): 142.6 / 159.3 GB/s. Falcon (RTX 5080): 1.91 / 1.69 GB/s. The SC21 slides' V100 figures (about 196 and 235 GB/s) appear only in a garbled extraction, so unverified | Not measured | No, CUDA | Not found; no GPU code repository located | https://zenodo.org/records/7274531 |
| GFC | Lossless | Double precision scientific data | 1.089x avg (FCBench) | 87.8 / 99.3 GB/s (FCBench, RTX 6000) | Not measured | CUDA | Not checked | Not checked |
| MPC | Lossless | Single and double precision float | 1.322x avg (FCBench), the highest among the GPU methods in that table | 29.6 / 28.5 GB/s (FCBench, RTX 6000) | Not measured | CUDA | Not checked | Not checked |
| Falcon (arXiv 2511.04140; v2 retitled "A High-Throughput GPU Framework for Adaptive Lossless Compression of Floating-Point Data") | Lossless | Float64 focus; 9 real and 3 synthetic datasets | 3.34x avg (0.299 compressed / original, 12 datasets). Authors claim 9.1% better than the best CPU method | 10.82 compress / 12.32 decompress GB/s avg, by the paper's metric (original size / total processing time). Paper reports RTX 5080, CUDA 12.9, driver 575.51.03 | Not measured | CUDA implied; "CUDA-only" not stated | Not stated in the paper. Repo URL from the arXiv page (github.com/Spatio-Temporal-Lab/Falcon) returned 404 on fetch | https://arxiv.org/html/2511.04140v1 |
| LC framework (Burtscher; generates SPratio, SPspeed, DPratio, DPspeed; ASPLOS 2025) | Lossless and guaranteed-error-bounded lossy | SP (float32) and DP (float64) variants | Not read: the ASPLOS PDF returned as binary | A secondary summary claims the fastest variants exceed 500 GB/s on RTX 4090. Unverified. Only the ASPLOS paper can confirm it | Not measured | CUDA; HIP via HIPIFY; CPU via OpenMP | BSD-3-Clause (README); 19 stars and 38 commits at fetch | https://github.com/burtscher/LC-framework/ |
| ZFP (LLNL) | Lossy (fixed-rate, fixed-precision, fixed-accuracy) and a reversible (bit-exact) mode | 2D and 3D smooth fields | Reversible-mode ratio not found. LLNL's page (secondary) quotes about 1.5x to 4x for lossless on suitable data | cuZFP fixed-rate: 197.6 GB/s on CESM at error 1e-2 (FZ-GPU paper, A100, secondary). Reversible-mode GPU throughput: not found | Not measured | CUDA and OpenMP for whole arrays. Reversible mode on CUDA not confirmed (the cuSZp2 authors say cuZFP is fixed-rate only) | BSD-3-Clause | https://github.com/LLNL/zfp |
| fpzip (LLNL) | Lossless and lossy | Spatially correlated 32- or 64-bit float grids | "Best lossless compressors" about 10% reduction on double precision (Lindstrom 2017, secondary snippet), unverified | CPU only | Not applicable | Not GPU | BSD (LLNL; BSD-3 per OSTI). Latest release 1.3.0 (Dec 2019) | https://github.com/LLNL/fpzip |
| Bitshuffle (Masui) | Lossless transform, used before LZ4 or ZSTD | Typed binary arrays | Not measured by me | About 1 byte per clock on x86 CPU (README); no GPU path | Not applicable | CPU SIMD only | Not checked | https://github.com/kiyo-masui/bitshuffle |

Lossy GPU error-bounded compressors. These cannot be used for history, depth or motion vectors. They are listed for the display path only.

| Method | Lossless / lossy | Data | Ratio | GPU throughput | Portable? | License | Link |
|---|---|---|---|---|---|---|---|
| cuSZp2 (SC24) | Lossy, error-bounded | HPC float arrays | Not extracted | A100: 332 GB/s compress, 513 GB/s decompress averages, self-reported on 9 HPC datasets | CUDA | Not checked | https://hyfshishen.github.io/publications/SC24a-paper.pdf |
| FZ-GPU (HPDC 2023) | Lossy | Scientific float arrays | Not extracted | A100: 4.2x cuSZ and 2.3x cuZFP speed on average, self-reported. CESM at 1e-2: 125.0 GB/s vs cuZFP 197.6 GB/s | CUDA | Not checked | https://arxiv.org/pdf/2304.12557 |

## 2. Image-specific lossless methods and render-target compression

| Method | Lossless / lossy | Data | Ratio | GPU throughput | Portable? | License / status | Link |
|---|---|---|---|---|---|---|---|
| MED predictor (LOCO-I, JPEG-LS) | Lossless | Natural and scanned 8-bit images | Secondary summary: "within a few percent of CALIC". Numeric bits per pixel not retrieved (HP tech report and SFU copy not readable in this session), so unverified | A CUDA JPEG-LS encoder for hyperspectral data (Duan, Fang, Huang; year listed as 2007 or 2012 in different indexes) reports 26.3x average speedup against an unstated baseline. No MB/s figure found. Bottleneck: bitstream concatenation | Predictor is simple integer arithmetic, portable in principle; no portable GPU implementation found | ISO/IEC 14495-1 (JPEG-LS). Original paper: Weinberger, Seroussi, Sapiro, IEEE TIP 2000 (HP Labs HPL-98-193R1) | https://www.hpl.hp.com/techreports/98/HPL-98-193R1.html |
| AMD Delta Colour Compression (DCC) | Lossless, fixed hardware | Colour render targets, GCN 1.2 and later | Not published. Shader-readable targets compress less; UAV-written targets are not compressed at all (per AMD) | Hardware; not measurable from outside | Not programmable, but the same design (one full-precision anchor per block, deltas for the rest) is reproducible in compute shaders | AMD GPUOpen article, Chris Brennan, March 2016 | https://gpuopen.com/dcc-overview/ |
| NVIDIA colour compression | Lossless, fixed hardware | Colour targets | No public documentation found | Not measurable | Not applicable | Not applicable | Not found |
| Depth plane-fit compression (Hasselgren and Akenine-Moller, Graphics Hardware 2006; Andersson, Munkberg, Akenine-Moller 2013; patent US 8,270,736) | Lossless per the summaries I read (the 2006 paper was not readable) | Depth and Z tiles | Paper claims "very high compression ratios"; numbers not retrieved (host unreachable). Patent: 8x8 tiles rarely fit one plane, so their ratio drops. A patent summary says the correction costs 1 bit per pixel versus 2 bits in earlier DDPCM schemes (secondary, unverified) | Not measured | Algorithm is portable compute | Not applicable | DOI 10.2312/EGGH/EGGH06/103-110; https://fileadmin.cs.lth.se/graphics/research/papers/depth2006/dbc.pdf (unreachable in this session) |
| FMT (Fixed-step Multiscale Tree; arXiv 2611.23108, single author) | Lossless | Kodak photos only | Relative only: "beats NVIDIA's HTJ2K on size and speed" without a network. No numeric ratio in the abstract | A100 named; no MB/s or Mpixels/s in the abstract. Decode is parallel rANS across GPU lanes | GPU code, not released as far as I found | Preprint, not peer reviewed; no code release found | https://arxiv.org/abs/2611.23108 |
| HTJ2K (OpenJPH; NVIDIA nvJPEG2000) | Lossless or lossy | Images and video frames, up to 8K HDR | Not extracted | nvJPEG2000 (NVIDIA claims, decode only): 4x lossless and 7x lossy vs Xeon Gold 6240; up to 8x vs CPU on RTX A6000, plus 3x with batching. UNSW GPU decoder slides: 8K 4:4:4 HDR at 120 fps on GTX 1080. No encode figure found | OpenJPH is CPU, portable C++; nvJPEG2000 is CUDA only | OpenJPH: BSD-2-Clause, 301 stars, 910 commits at fetch. nvJPEG2000: NVIDIA SLA | https://github.com/aous72/OpenJPH ; https://developer.nvidia.com/blog/accelerating-jpeg-2000-decoding-for-digital-pathology-and-satellite-images-using-the-nvjpeg2000-library/ |
| BC7 and BC6H (fixed-rate block texture formats) | Lossy | BC7: LDR RGBA. BC6H: HDR RGB (no alpha) | Fixed by format: BC7 is 4:1 against RGBA8 (8 bits per pixel against 32). BC6H is 6:1 against RGB16F (8 bits per pixel against 48) and 8:1 against RGBA16F (8 against 64; the format drops alpha). These are derived from block sizes. Quality on a 2018 LDR corpus: about 46.8 dB (ISPC) and 47.1 dB (NVTT BC7) PSNR | CPU ISPC (2018, Kodak-style corpus): 9 s with the fast profile, 53 s with the slow profile. NVTT 3 has a CUDA path for BC4 to BC7 and ASTC; GPU per-4K-frame time not found | Encoders: NVTT 3 is NVIDIA; ispc_texcomp is CPU. Decoding is native texture hardware on all three vendors (general knowledge, not checked against a source here) | NVTT 3 (NVIDIA); ispc_texcomp license not checked | https://developer.nvidia.com/gpu-accelerated-texture-compression ; https://richg42.blogspot.com/2018/05/basis-non-rdo-bc7-ispc-opaque-benchmark.html |

## 3. Low-latency lossy codecs for the final display frame

| Method | Lossless / lossy | Data | Ratio / quality | Speed | Latency | Portable? | License | Link |
|---|---|---|---|---|---|---|---|---|
| PyroWave (Themaister) | Lossy, intra-only, CDF 9/7 wavelet, 32x32 coefficient blocks | Final display frames. Input: YCbCr 4:2:0 and 4:4:4 (documented). RGB and HDR not documented | Author: target 100 to 200+ Mbit/s, about 1.5 bits per pixel at 1080p60 for "visually transparent" (author estimate). No numeric PSNR, SSIM or VMAF in the text (graphs only) | Measured by the author on RX 9070 XT (RADV): 1080p encode 0.13 ms, decode under 100 us; 4K (ParkJoy) encode 0.25 ms; 4K decode not given. Author claims about 10x faster than hardware codecs, without a measurement | Encode 0.13 ms at 1080p, 0.25 ms at 4K (encode only) | Yes, Vulkan compute | MIT (GitHub sidebar). 878 stars and 278 commits at fetch | https://github.com/Themaister/pyrowave ; https://themaister.net/blog/2025/06/16/i-designed-my-own-ridiculously-fast-game-streaming-video-codec-pyrowave/ |
| NVENC (H.264, HEVC, AV1) | Lossy | Video streams | 4K PSNR 36.0 to 36.6 dB, averaged over 10 to 50 Mbit/s targets, Quality preset, RTX 5070 Ti (arXiv 2511.18688) | No encoder-only ms at 4K found. Older benchmark (secondary, 2020): about 200 fps at 4K, about 5 ms per frame as throughput | End-to-end 7 frames at 60p (about 117 ms) for ULL or LL tuning, measured by photographing monitors. Includes capture and display, not encoder-only | No, NVIDIA only | Proprietary NVIDIA SDK | https://arxiv.org/html/2511.18688v2 |
| Vulkan Video encode (H.264, H.265) | Lossy | Video streams | Not measured by me | Not measured | Not measured | Yes in principle: NVIDIA (first driver with the extension in Dec 2023), Intel ANV and AMD RADV (2025 Igalia slides). AV1 encode status is inconsistent across sources | Khronos spec | https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_video_encode_h265.html ; https://www.vulkan.org/user/pages/09.events/vulkanised-2025/T31-Stephane-Cerveau-Igalia.pdf |

## 4. Auto-calibration and adaptive codec selection (existing systems)

| System | What it selects | How it chooses | Reported results | Runtime or offline | Link |
|---|---|---|---|---|---|
| BtrBlocks (Kuschewski et al., SIGMOD 2023; DOI 10.1145/3589263) | Per-column encoding scheme, cascaded (RLE, delta, bit-pack, and others) | Sampling-based choice among schemes. Vortex's implementation (BtrBlocks-inspired) tries each scheme on about 1% of the data and keeps the best measured ratio, with cascade depth capped at 3 | Paper reports the ratio gain over Parquet defaults (value not extracted) | Offline, at write time | https://www.cs.cit.tum.de:443/fileadmin/w00cfj/dis/papers/btrblocks.pdf |
| OpenZL (Meta; released Oct 2025; arXiv 2510.03203) | Compression graph (plan) per data format | Trains plans from data samples; a single universal decoder reads any plan | Vendor-reported on sao (Silesia): 2.06x vs zstd -3 at 1.31x and xz -9 at 1.64x; about 340 MB/s compression, CPU | Offline training, runtime decode | https://engineering.fb.com/2025/10/06/developer-tools/openzl-open-source-format-aware-compression-framework ; https://arxiv.org/abs/2510.03203 |
| Blosc2 Btune (commercial plugin) | Codec, filter, split mode, level, threads per chunk | Free tier: genetic search per chunk against ratio and speed targets. Paid tier: pre-trained neural network predicts the best setting per chunk | No published benchmark found in what I read. Pricing $750 per month or $7,500 per year | Runtime per chunk | https://btune.blosc.org/ |
| gZCCL, ghZCCL (ICS 2024, ICS 2025) | Error-bounded lossy compression inside GPU collectives | Overlaps compression, decompression and communication; the selection logic was not found | gZCCL: up to 4.5x over NCCL Allreduce, up to 28.7x over Cray MPI Scatter. ghZCCL: up to 2.29x over gZCCL, up to 5.81x over NCCL, on up to 512 A100s. Claims as stated in a search snippet | Runtime | https://arxiv.org/abs/2308.05199 |
| nvCOMP guidance | Algorithm and mode | Manual: "benchmark both modes on a representative sample" | No automatic selector in the library | Offline | https://docs.nvidia.com/cuda/nvcomp/algorithm_selection.html |

I found no published system that picks a codec per frame, per buffer, on GPU cross-device transfers. The closest analogues are the sampling approach of BtrBlocks and the overlap of compression with communication in gZCCL.

## 5. Recommendations for Unison

1. Do not expect a general-purpose lossless compressor to carry the history path. Its measured ratio on float data is 1.1 to 1.3x, which buys little link time. Use a custom block codec built from compute shaders, then measure it on captured frames. This is a design recommendation, and its ratio is unknown until measured. The baseline to beat is 1.1x.
2. Structure the custom codec as fixed tiles (8x8 for colour and motion vectors; 4x4 or 8x8 for depth). Each tile has a mode byte: constant, predictor with bit-packed residuals, or raw copy. The raw fallback caps every tile's size, so the output buffer can be allocated once. A tile-size prefix sum gives random access and a fully parallel decode.
3. Colour history (RGBA16F): use a MED or gradient predictor on the ordered integer form of the half-float bits, with per-tile bit-packing. Predicting on raw float bit patterns may give poor residuals. This ordering step and its effect are my design note; both are unverified.
4. Depth (D32F): use a per-tile plane fit (plane coefficients plus per-sample residual bits) with a raw fallback. This is the public method family from Hasselgren and Akenine-Moller. Measure its ratio on our own depth buffers before committing, since the paper's numbers were not retrieved.
5. Motion vectors (RG16F): predict each vector from its neighbours or from a reprojection, store the residual, and bit-pack. Nothing quantified was found; expect large gains only if the field is smooth.
6. Small buffers: send them raw. The codec overhead will exceed the saving.
7. Final display frame: a lossy codec is allowed only if every frame uses it. PyroWave is the reference for speed (0.25 ms at 4K encode), but its documented inputs are YCbCr 4:2:0 and 4:4:4 only. An RGBA16F HDR path needs a colour-conversion stage and new quality measurements, since the author published no numeric quality metrics. BC7 (4:1 against RGBA8) or BC6H (6:1 against RGB16F, 8:1 against RGBA16F) are fixed-rate alternatives whose sizes are known exactly; their per-frame encode cost on GPU is unmeasured.
8. Avoid NVENC as the transfer path. It is NVIDIA-only, and the only latency figure found is end-to-end (about 117 ms including capture and display). Vulkan Video H.264 or H.265 encode is the portable option, with unknown latency.
9. Auto-calibration: borrow the BtrBlocks pattern. Per buffer class (colour, depth, motion vectors, small), sample a few frames or about 1% of tiles, and run each candidate on the actual GPUs. Estimate per-frame time as max(T_encode, compressed_bytes / 25 GB/s, T_decode) when the three overlap, or the sum when they do not. Pick the lowest time among lossless candidates. Check every lossless candidate with a bitwise round trip on the calibration sample, and refuse any candidate that fails. Re-run calibration when resolution or format changes, with a hysteresis margin to avoid oscillation.
10. First measurements to take, in order: (a) raw 4K copy time between the two cards to confirm the 25 GB/s figure in each direction; (b) ratio and kernel time of the custom tile codec on captured history, depth and motion-vector buffers; (c) end-to-end time with copies included. Only (b) and (c) decide whether a codec pays for itself.
11. Keep one throughput definition per table in our own results: kernel-only and end-to-end, separately.

## 6. Items I could not verify (listed so they are not cited as fact)

- ndzip-gpu throughput on V100 (about 196 and 235 GB/s): slide extraction garbled.
- LC framework's "over 500 GB/s on RTX 4090": only from a secondary snippet. The ASPLOS 2025 PDF returned as binary, so I did not read its tables.
- Falcon code licence and repository: the URL returned 404 on fetch.
- GFC, MPC, bitshuffle and OpenZL licences (OpenZL's BSD claim comes from a third-party mirror). GDeflate: Apache-2.0 (Microsoft) vs MIT (third-party index); LICENSE file not checked.
- Hasselgren and Akenine-Moller 2006 compression ratios and the lossless claim: the PDF host timed out or returned 403 each time.
- LOCO-I bits per pixel and the CALIC comparison numbers: HP report timed out; SFU copy returned as binary.
- JPEG-LS CUDA paper year (2007 or 2012, conflicting listings).
- HTJ2K GPU encode speed and any MB/s figure for GPU decode.
- BC6H and BC7 encode time on GPU for a 4K frame.
- NVENC encoder-only latency at 4K (the 2020 "5 ms" figure is a throughput number from a secondary source).
- Whether the consumer RTX 50-series GPUs have the hardware decompress engine (the nvCOMP algorithm-selection page names only B200, B300, GB200 and GB300).
- Cascaded and gANS GB/s figures: from secondary sources only.
- Any quantified ratio for AMD DCC or NVIDIA colour compression on current hardware.

## 7. Sources

Lossless GPU compressors
- FCBench, arXiv 2312.10301 (HTML version used): https://arxiv.org/html/2312.10301
- Falcon, arXiv 2511.04140 (v1 HTML: experimental setup and table; v2 abstract): https://arxiv.org/html/2511.04140v1 ; https://arxiv.org/abs/2511.04140
- ndzip-gpu, SC21 (Zenodo record, DOI 10.1145/3458817.3476224): https://zenodo.org/records/7274531
- Azami, Fallin, Burtscher, ASPLOS 2025 (PDF not readable in this session): https://userweb.cs.txstate.edu/~mb92/papers/asplos25.pdf ; DOI https://dl.acm.org/doi/10.1145/3669940.3707280 ; secondary summary https://danglingpointers.substack.com/p/efficient-lossless-compression-of
- LC framework: https://github.com/burtscher/LC-framework/
- nvCOMP algorithm selection: https://docs.nvidia.com/cuda/nvcomp/algorithm_selection.html
- nvCOMP release notes: https://docs.nvidia.com/cuda/nvcomp/release_notes.html
- nvCOMP Bitcomp: https://docs.nvidia.com/cuda/nvcomp/bitcomp.html
- nvCOMP repository (archived): https://github.com/NVIDIA/nvcomp
- nvCOMP 2.4.1 download page (licence wording): https://developer.nvidia.com/nvcomp-2.4.1-download
- GDeflate README: https://github.com/microsoft/DirectStorage/blob/main/GDeflate/README.md
- DirectStorage 1.1 and GDeflate posts (Microsoft, Nov and Dec 2022): https://devblogs.microsoft.com/directx/directstorage-1-1-now-available/ ; https://devblogs.microsoft.com/directx/directstorage-gdeflate-reference-implementation-now-available/
- NVIDIA RTX IO (staging buffer guidance): https://developer.nvidia.com/rtx-io
- ZFP: https://github.com/LLNL/zfp
- fpzip: https://github.com/LLNL/fpzip ; https://computing.llnl.gov/projects/fpzip
- Bitshuffle: https://github.com/kiyo-masui/bitshuffle
- cuSZp2 (SC24): https://hyfshishen.github.io/publications/SC24a-paper.pdf
- FZ-GPU (HPDC 2023): https://arxiv.org/pdf/2304.12557

Image-specific and render-target compression
- AMD DCC, GPUOpen (Chris Brennan, 2016): https://gpuopen.com/dcc-overview/
- Hasselgren and Akenine-Moller, Efficient Depth Buffer Compression (Graphics Hardware 2006): https://fileadmin.cs.lth.se/graphics/research/papers/depth2006/dbc.pdf (unreachable) ; DOI 10.2312/EGGH/EGGH06/103-110 ; https://diglib.eg.org/items/7f4a8c3f-a672-45e9-9c12-35b99f98d746
- Andersson, Munkberg, Akenine-Moller (2013) depth compression: https://fileadmin.cs.lth.se/graphics/research/papers/2013/zcompress/zcompress.pdf (unreachable)
- Depth buffer compression patent: https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8270736
- LOCO-I, HP Labs report HPL-98-193R1: https://www.hpl.hp.com/techreports/98/HPL-98-193R1.html (unreachable) ; SFU copy https://www.sfu.ca/~jiel/courses/861/ref/LOCOI.pdf (binary)
- FMT, arXiv 2611.23108: https://arxiv.org/abs/2611.23108
- OpenJPH: https://github.com/aous72/OpenJPH
- NVIDIA nvJPEG2000 blog: https://developer.nvidia.com/blog/accelerating-jpeg-2000-decoding-for-digital-pathology-and-satellite-images-using-the-nvjpeg2000-library/
- nvJPEG2000 documentation: https://docs.nvidia.com/cuda/nvjpeg2000/index.html
- UNSW GPU HTJ2K decoder slides: https://sigport.org/sites/all/modules/pubdlcnt/pubdlcnt.php?fid=6233
- NVTT 3 (NVIDIA): https://developer.nvidia.com/gpu-accelerated-texture-compression
- NVTT Exporter release notes: https://forums.developer.nvidia.com/t/nvidia-texture-tools-exporter-2024-1-1-nvtt-3-2-5-1-released/303437
- BC encoder comparison, richg42 blog (2018): https://richg42.blogspot.com/2018/05/basis-non-rdo-bc7-ispc-opaque-benchmark.html

Low-latency lossy codecs
- PyroWave repository: https://github.com/Themaister/pyrowave
- PyroWave design and timing blog (Themaister, June 2025): https://themaister.net/blog/2025/06/16/i-designed-my-own-ridiculously-fast-game-streaming-video-codec-pyrowave/
- Evaluation of GPU video encoders for 4K low-latency encoding, arXiv 2511.18688: https://arxiv.org/html/2511.18688v2
- NVENC programming guide (Video Codec SDK): https://docs.nvidia.com/video-technologies/video-codec-sdk/12.0/nvenc-video-encoder-api-prog-guide
- Vulkan Video H.265 encode extension (Khronos): https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_video_encode_h265.html
- Vulkan Video status (Igalia, Vulkanised 2025 slides): https://www.vulkan.org/user/pages/09.events/vulkanised-2025/T31-Stephane-Cerveau-Igalia.pdf
- NVIDIA Vulkan Video H.264 and H.265 encode announcement (Dec 2023): https://wccftech.com/nvidia-first-to-offer-driver-support-new-vulkan-h-265-h-264-video-encode-extensions/

Auto-calibration and adaptive selection
- BtrBlocks (SIGMOD 2023): https://www.cs.cit.tum.de:443/fileadmin/w00cfj/dis/papers/btrblocks.pdf ; DOI 10.1145/3589263
- Vortex BtrBlocks implementation (sampling detail): https://docs.rs/vortex-btrblocks/latest/src/vortex_btrblocks/lib.rs.html
- OpenZL announcement (Meta): https://engineering.fb.com/2025/10/06/developer-tools/openzl-open-source-format-aware-compression-framework
- OpenZL paper, arXiv 2510.03203: https://arxiv.org/abs/2510.03203
- Blosc2 Btune: https://btune.blosc.org/ ; https://pypi.org/project/blosc2-btune/1.1.1
- gZCCL, arXiv 2308.05199: https://arxiv.org/abs/2308.05199
- ZCCL, arXiv 2502.18554: https://arxiv.org/pdf/2502.18554

Hardware specs
- RTX 5080 memory (960 GB/s, 30 Gbps GDDR7, 256-bit): https://www.techspot.com/specs/gpu/303555-nvidia-geforce-rtx-5080.html
- RTX 5070 memory (672 GB/s, 28 Gbps, 192-bit): https://www.techspot.com/news/106565-nvidia-reveals-complete-geforce-rtx-5070-rtx-5070.html
