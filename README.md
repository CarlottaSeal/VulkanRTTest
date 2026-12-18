# VulkanRTTest

Real-time **ReSTIR DI** and one-bounce **ReSTIR GI** on Vulkan KHR ray
tracing, denoised by a small **kernel-predicting network (KPCN)** that was
trained on captures from this renderer and runs as hand-written Vulkan
compute shaders, the middle layers on the tensor cores. Crytek Sponza,
16 colored point lights, ~215 FPS with GI at 1728×864 on an RTX 5070 Ti.

Built on the [Igloo Engine](https://github.com/CarlottaSeal/IglooEngine).
Sibling of [Tessera](https://github.com/CarlottaSeal/Tessera) (the
tile-deferred / TBR demo).

**Scope**: direct light plus one diffuse bounce. Glossy and multi-bounce
indirect are out of scope; see
[LuminaGI](https://github.com/CarlottaSeal/IglooEngine) (real-time
DX12, Lumen-style cards + SDF) or
[LuminaGI-CudaRef](https://github.com/CarlottaSeal/LuminaGI-CudaRef)
(CUDA ground-truth path tracer).

## Status

- **Done**: ReSTIR DI, ReSTIR GI (one bounce, temporal + spatial reuse),
  the GPU neural denoiser with tensor-core middle layers and one model per
  lighting mode, temporal stabilization, a reference renderer and a
  script that measures error and bias against it.
- **Trained, not yet integrated**: a three-stage à-trous kernel head
  (dilations 1 / 2 / 4, 29×29 reach) reached 30.08 dB validation PSNR vs
  28.30 dB for the single 5×5 kernel, on the DI-only data. The engine and
  shader side is written; it still needs a run in the app.
- **Open**: the root cause of the denoiser stalls (see *Known issues*).

Development paused in November 2026 because the RTX 4080 Laptop it ran on
kept dropping off the PCIe bus under sustained load, and resumed in
December 2026 on an RTX 5070 Ti desktop. Numbers are from the 5070 Ti
unless marked.

The first version of this project denoised with SVGF. It was removed in
November 2026 and is only in the git history.

## What's in here

**ReSTIR DI** (`Run/Data/Shaders/Vulkan/rt/closesthit.rchit`)
- Streaming RIS reservoir, 8 candidates per pixel
- Temporal (same pixel) + spatial (4 taps, 10 px disk) reuse, each
  reused sample reweighted to the current pixel's target function;
  M-normalized combine (the biased variant), gated on normal and depth
- Visibility-aware target function via inline ray queries:
  `pHat = NdL · intensity · V(x, light) / d²`. Reservoirs only keep
  visible samples, so no final shadow ray is needed
- ~13 shadow rays / pixel (8 RIS + 1 temporal + 4 spatial)

**ReSTIR GI** (same shader, after Ouyang et al. 2021)
- One cosine-sampled bounce ray per pixel. The hit point is shaded with
  the sky term plus one random light and its shadow ray; its albedo is
  the diffuse texture at a coarse mip (5), no normal map
- GI reservoir holds the bounce point, its normal and outgoing radiance;
  target `pHat = luminance(Lo) · cos`
- Temporal reuse from the same pixel (M capped at 10), gated by the DI
  reservoir's surface test. Spatial reuse: 3 taps in an 8 px disk, each
  checked for visibility from the current point and reweighted by the
  solid-angle Jacobian (clamped to [0.01, 100])
- The reservoir is stored before spatial reuse, as in the paper. Storing
  the spatial result let it feed the next frame's taps; the reference
  comparison below caught that loop running away on 2 of 20 poses
- `I` cycles GI off / two debug views / 1 sample / + temporal /
  + temporal and spatial

**Neural denoiser** (`kpcn_*.comp`, `Engine/.../VulkanRTPath.cpp`, `ml/`)
- Input: log1p of the albedo-demodulated noisy light + albedo. Four 3×3
  conv layers (32 channels), a 1×1 conv to 25 logits, softmax → a 5×5
  kernel per pixel applied to the linear noisy light. Untrained it is a
  box filter, which the exporter checks
- Training data from `denoise_capture` (console, or `RT_CAPTURE`
  unattended): 200 random poses per lighting mode, noisy frame vs the
  mean of 512 frames (~8 GB per set, not in git). L1 on log1p, AdamW,
  ~3 minutes
- Two models in one weights file: one trained with GI off, one on GI with
  temporal + spatial reuse. The GI model loses 0.9 dB on GI-off frames, so
  the frame picks the model by GI mode
- GPU path: fp16 activations ping-ponged between two buffers; one
  descriptor set layout for every pass. Middle layers as an implicit GEMM
  with `VK_KHR_cooperative_matrix` (16×16×16 fp16, fp32 accumulate):
  bias preloaded into the accumulator, results stored straight to memory,
  ReLU deferred to the next pass's load. Checked against the fp32 shader
  on a 64-row readback (max abs diff 2e-3)
- CPU path (ONNX Runtime, `G`) kept for comparison, GI-off model only
- Temporal pass: reprojection through the reservoir's hit position and
  last frame's camera, eye-distance disocclusion test, YCoCg clip (luma
  1.25σ, chroma 2.5σ), per-pixel history length; with the camera still,
  unclipped same-pixel history up to 64 frames. Then albedo
  remodulation and a luminance-preserving Reinhard

**Reference and bias measurement** (`ml/eval_bias.py`)
- A reference shading mode: every light with its own shadow ray, and with
  GI four cosine bounces per frame, each shaded by every light. No firefly
  clamp. `RT_CAPTURE_REF=<frames>` averages it after each captured pose
- Poses are drawn from a fixed sequence; `RT_CAPTURE_SKIP=200` moves past
  the ones the training sets used

**Scene** (`Code/Game/App.cpp`)
- Crytek Sponza (~270K tris, 25 mats), inline OBJ / MTL parse
- Bindless descriptor array, 64 textures (diffuse + normal maps)
- Mipmap chain generated on GPU via a `vkCmdBlitImage` chain; mip level
  in closesthit picked from hit distance (RT has no derivatives)
- 16 colored point lights from a 7-color saturated palette
- Geometry, UVs, material tables and lights in device-local memory

## Accuracy

20 poses not in any training set, 1728×864. The reference is averaged
over 1024 frames; the ReSTIR mean over 512. PSNR (dB, peak 1) on pixels
whose reference is ≤ 1, sky excluded; KPCN with the model the app uses
for that mode:

| mode | 1 frame | ReSTIR mean | KPCN | energy vs ref |
|---|---|---|---|---|
| GI off | 21.89 | 34.36 | 30.27 | 0.780 |
| GI, 1 sample | 10.38 | 29.38 | 22.28 | 0.658 |
| GI, temporal | 15.87 | 30.02 | 28.54 | 0.712 |
| GI, temporal + spatial | 17.58 | 33.90 | 28.75 | 0.720 |

- The missing energy is the firefly clamp (`min(color, 4)` in raygen):
  6–8% of pixels sit near a light with a reference above 4. With the clamp
  off, every mode's ReSTIR mean lands within 1% of the reference energy,
  so the biased (1/M) reuse itself costs little here. Without the clamp
  temporal reuse keeps fireflies alive for many frames, so it stays on
- Spatial GI reuse gains 3.9 dB in the 512-frame mean but only 0.2 dB
  after denoising, likely because the shared samples make the noise
  correlated across neighbors, which a 5×5 kernel can't average out

## Performance

RTX 5070 Ti, 1728×864, GPU timestamps, waiting for the GPU every frame
(`L`), medians over 3 × 600 frames:

| pass | GI off | GI 1 sample | GI temporal | GI temporal + spatial |
|---|---|---|---|---|
| TraceRays | 1.45 ms | 1.91 ms | 1.92 ms | 2.23 ms |
| denoiser | 2.67 ms | 2.67 ms | 2.67 ms | 2.68 ms |
| **frame** | **4.66 ms** | **5.17 ms** | **5.18 ms** | **5.53 ms** |

Denoiser passes: conv_in 0.46, conv_mid 3 × 0.59 (tensor cores), apply
0.31, temporal 0.12 ms. Without the per-frame wait, frames are 4.1–4.6 ms
(~215–245 FPS).

### Where the trace time goes

Measured by removing one piece of work at a time from the shader,
3456×1728, trace time GI off / GI temporal + spatial:

| removed | trace |
|---|---|
| nothing | 6.3 / 9.7 ms |
| DI visibility rays (13 per pixel) | 1.8 / 5.4 ms |
| GI spatial visibility rays (3) | – / 8.5 ms |
| the whole GI bounce ray | – / 8.5 ms |
| the shadow ray at the bounce point | – / 9.2 ms |
| texture fetch at the bounce point | – / 9.7 ms |
| texture and normal map at the primary hit | 6.3 / 9.7 ms |

The DI visibility rays are about 70% of the trace. The incoherent part
(the bounce ray and what hangs off it) is 1–2.5 ms, so shader execution
reordering has little to work with, and it can't reorder the inline ray
queries used here anyway. `PREFER_FAST_TRACE` is worth 9% over
`PREFER_FAST_BUILD` or no flag (6.3 vs 6.9 ms).

Cutting DI visibility rays doesn't pay off in this scene. The lights sit
among the colonnades, so from a given point many of them are blocked, and
a target without visibility keeps picking those. At 1728×864, on the 20
held-out poses:

| DI variant | trace (3456×1728) | 1 frame | KPCN vs reference |
|---|---|---|---|
| 8 candidates, visibility in the target (shipped) | 6.3 ms | 21.9 dB | 30.3 dB |
| 4 candidates, visibility in the target | 4.6 ms | 19.5 dB | 24.3 dB (retrained) |
| 8 candidates, no visibility, one shadow ray on the chosen light | 1.8 ms | 13.9 dB | – |

The last variant zeroes `wsum` when the chosen light turns out occluded
but keeps the reservoir's M, so reuse still counts it; dropping M along
with the weight made the image 1.37× too bright.

The geometry and material buffers used to live in host-visible memory
(the first memory type that matched), which on this machine is system
RAM. Primary rays read them coherently and hid it; incoherent GI bounce
rays read them across PCIe, and GI tracing took 60–100 ms at 3456×1728.
In device-local memory it takes 8–10 ms there.

The denoiser went 13.7 → 7.0 → 3.1 → 3.0 ms on the RTX 4080 Laptop:
shared-memory tiles with 2×2 register blocking, then cooperative
matrices, then the same tiling for conv_in. The first
cooperative-matrix version was slower than the fp32 shader (2.25 vs
1.95 ms per layer: 47 KB of shared memory left two workgroups per SM, and
a 16-way bank conflict in the epilogue); the fixes above took it to
0.58 ms. Each middle layer moves ~190 MB, close to the memory bandwidth
limit.

## Known issues

- **Intermittent denoiser stalls.** Within the first ~30 s, bursts of
  about 5–15 frames where the denoiser passes take 10–20× longer
  (frames of 20–40 ms); the ray tracing pass in the same frames runs
  normally. Seen on both the 4080 Laptop and the 5070 Ti, so not the
  laptop's PCIe fault. The slowdown scales with activation-buffer
  traffic: writes drop to a few percent of normal bandwidth. Ruled out:
  stale timestamps, OS paging, host-visible inputs, power, memory clock.
  Waiting for the GPU every frame (`L`) avoided them in the benchmark
  runs.
- DI and GI temporal reuse read the same pixel, without reprojection, so
  they stop helping while the camera moves.

## Controls

| key | action |
|---|---|
| `I` | GI mode: off / bounce normals / bounce radiance / 1 sample / + temporal / + spatial |
| `B` | denoiser on / off |
| `G` | denoise on GPU (Vulkan compute) / CPU (ONNX Runtime) |
| `M` | GPU denoiser mid layers: tensor cores / fp32 shader |
| `L` | wait for the GPU every frame (default off; can avoid intermittent denoiser stalls) |
| `F` | freeze the camera |
| WASD + mouse | fly camera (Igloo: x-forward, y-left, z-up) |
| `ESC` | quit |
| ` ` ` (backtick) | dev console |

Unattended runs, by environment variable:

| variable | effect |
|---|---|
| `RT_WINDOW=1728x864` | client size |
| `RT_GI=<0-5>` | starting GI mode |
| `RT_BENCH=<csv>` | per-frame GPU times for each mode in `RT_BENCH_MODES` (`RT_BENCH_SYNC`, `_FRAMES`, `_POSE`), then quit |
| `RT_CAPTURE=<dir>` | training / evaluation capture (`RT_CAPTURE_POSES`, `_FRAMES`, `_REF`, `_SKIP`, `RT_NOCLAMP`), then quit |

## Build

Open `VulkanRTTest.sln` in Visual Studio 2022, Release x64.
Requires the Igloo engine repo at `..\Engine\` (sibling directory).

Vulkan extensions used:
`VK_KHR_acceleration_structure`,
`VK_KHR_ray_tracing_pipeline`,
`VK_KHR_ray_query`,
`VK_KHR_deferred_host_operations`,
`VK_KHR_buffer_device_address`,
`VK_EXT_descriptor_indexing`,
`VK_KHR_cooperative_matrix` (+ 16-bit storage and shaderFloat16).

Training and evaluation: `ml/train_kpcn.py`, `ml/export_kpcn.py`,
`ml/eval_bias.py` (PyTorch, CUDA).

## Sponza assets

Sponza OBJ from [jimmiebergmann/Sponza](https://github.com/jimmiebergmann/Sponza).
Place `sponza.obj` + `sponza.mtl` + the `textures/` directory under
`Run/Data/Models/Sponza/`.

## References

- Bitterli, Wyman, Pharr, Shirley, Lefohn, Jarosz. *Spatiotemporal
  Reservoir Resampling for Real-Time Ray Tracing with Dynamic Direct
  Lighting*. SIGGRAPH 2020.
- Ouyang, Liu, Kettunen, Pharr, Pantaleoni. *ReSTIR GI: Path Resampling
  for Real-Time Path Tracing*. HPG 2021.
- Bako et al. *Kernel-Predicting Convolutional Networks for Denoising
  Monte Carlo Renderings*. SIGGRAPH 2017.
- Schied et al. *Spatiotemporal Variance-Guided Filtering*. HPG 2017
  (the first denoiser, removed).
