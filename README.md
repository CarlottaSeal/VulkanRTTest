# VulkanRTTest

Real-time direct lighting with **ReSTIR DI** + **Neural Denoising (KPCN)** on
Vulkan KHR ray tracing. Renders Crytek Sponza at ~130 FPS on RTX 4080 Laptop
(1728×864). The neural denoiser is a custom-trained KPCN (Kernel-Predicting
Convolutional Network) with hand-written Vulkan compute shaders and Tensor Core
acceleration via `VK_KHR_cooperative_matrix`.

Built on the [Igloo Engine](https://github.com/CarlottaSeal/IglooEngine).
Sibling of [Tessera](https://github.com/CarlottaSeal/Tessera) (the
tile-deferred / TBR demo).

**Scope**: direct illumination only. Indirect / GI is out of scope —
unlit pixels get a small hemisphere ambient stand-in. For real
multi-bounce, see
[LuminaGI](https://github.com/CarlottaSeal/IglooEngine) (real-time
DX12, Lumen-style cards + SDF) or
[LuminaGI-CudaRef](https://github.com/CarlottaSeal/LuminaGI-CudaRef)
(CUDA ground-truth path tracer).

## Project Journey

This project went through three phases, and understanding them helps make sense
of the code and the trade-offs in it.

### Phase 1: ReSTIR DI + SVGF (May 2026)

The starting point was a classic ray tracing + hand-crafted filtering pipeline.
ReSTIR DI handles light selection — 16 colored point lights, streaming RIS with
temporal and spatial reuse, ~23 shadow rays per pixel via inline `rayQueryEXT`.
SVGF (Spatiotemporal Variance-Guided Filtering) denoised the result with a
5-pass à-trous wavelet filter using edge-stopping functions on normal, depth,
and luminance.

It worked, but ran into a problem specific to ReSTIR: each pixel picks one
colored light, so neighboring pixels often have wildly different hues. This
violates SVGF's core assumption that demodulated lighting is smooth — I had to
bolt on a non-standard chrominance edge-stop, and every new artifact meant
another hand-tuned parameter. At ~140 FPS the performance was fine, but the
denoiser was fragile and hard to extend.

### Phase 2: SVGF → Neural Denoiser (Nov 2026)

Deleted SVGF entirely and replaced it with a learned denoiser. The idea: instead
of hand-designing "which neighbors to average," let the network figure it out
from data.

**Training data collection**: built a `denoise_capture` console command that
automates the camera to 200 random poses in the atrium, captures one noisy frame
as input and a 512-frame average as the clean reference per pose. ~8 minutes,
7.8 GB of paired data.

**Network**: KPCN — 4 conv layers (6→32→32→32→32, 3×3 kernels, ReLU) followed
by a 1×1 conv that predicts 25 softmax weights forming a 5×5 filter kernel.
The kernel is applied to the noisy input, so the output is always a weighted
average of real pixel values — the network can blur but can never hallucinate
colors. ~30K parameters. Trained in PyTorch (~4 min on the same GPU), 
PSNR: 16.15 dB (noisy) → 24.18 dB (box filter baseline) → 28.30 dB (KPCN).

**First GPU version**: the network was initially verified on CPU via ONNX Runtime
(~1 s/frame — demo only), then rewritten as 5 Vulkan compute shader passes
(`conv_in`, 3× `conv_mid`, `apply`). No inference library — all hand-written.
First working GPU version: ~14 ms denoising, ~50 FPS total.

### Phase 3: Performance & Quality Polish

**Tensor Core optimization** (`VK_KHR_cooperative_matrix`): the three `conv_mid`
layers (32→32, 3×3) were the bottleneck at 4.15 ms each. Rewrote them as
implicit GEMM using 16×16×16 fp16 cooperative matrix multiply-add. The first
Tensor Core version (v1) was actually *slower* (4.15 → 2.25 ms with shared
memory, then back up to 2.25 ms with TC) — shared memory pressure capped
occupancy at 2 workgroups/SM, and the accumulator readback had 16-way bank
conflicts. Three fixes in v2: bias preloaded into the accumulator via
`coopMatLoad`, results written directly to global memory skipping shared memory
entirely, and ReLU deferred to the next pass's load (a few integer ops on fp16
sign bits). Result: **0.58 ms/layer** (~47 TFLOPS). Correctness verified by
running scalar and TC paths on the same frame and comparing ~3.5M output values
(max error: 0.002, fp16 rounding level).

**Temporal stability**: single-frame denoising flickers. Added `kpcn_temporal`
pass with motion reprojection (reuses the world-space hit position already stored
in the ReSTIR reservoir), YCoCg-space neighborhood clamping (wide chroma
tolerance to handle ReSTIR's colored-light noise), per-pixel adaptive history
length (n=0 on disocclusion, up to 64 frames when stationary), and a static-
camera fast path that skips clamping entirely. Reduced average inter-frame
brightness change from 1.10 to 0.17 (in 8-bit screen values).

**Multi-level à-trous kernels** (trained, not yet tested in program): the
single 5×5 kernel only covers a 5×5 neighborhood, leaving low-frequency color
patches from ReSTIR. Extended to 3 levels of 5×5 kernels at dilations 1/2/4
(coverage: 29×29). Warm-started from the existing model (center-tap bias = 12
so the extra levels start as identity transforms). PSNR: 28.30 → 30.08 dB
(+1.8 dB).

**Hardware trouble**: the development laptop's RTX 4080 started disconnecting
from the PCIe bus under sustained load — 3 disconnects in 36 hours, 67 PCIe
hardware errors (WHEA) in 60 days. Project paused pending hardware repair.
Before that, spent several days on a systematic stutter investigation (periodic
drops to 20 FPS) that turned out to be below the software level — anomalous
memory write bandwidth spikes (140× normal) with no code-level explanation.
Documented in detail as a debugging methodology case study.

## What's in here

**ReSTIR DI** (`Run/Data/Shaders/Vulkan/rt/closesthit.rchit`)
- Streaming-RIS reservoir, 16 candidates per pixel
- Temporal + spatial reuse with biased M-normalized reweighting
- Visibility-aware target density via inline ray queries —
  `pHat = NdL · intensity · V(x, light) / d²`
- ~23 shadow rays / pixel total (16 RIS + 1 temporal + 6 spatial)

**Neural Denoiser (KPCN)** (`Run/Data/Shaders/Vulkan/rt/kpcn_*.comp`)
- `conv_in`: 6→32 channels, 3×3 conv + ReLU, shared-memory tiling
- `conv_mid` ×3: 32→32, 3×3, Tensor Core implicit GEMM
  (`VK_KHR_cooperative_matrix`, fp16 multiply / fp32 accumulate)
- `apply`: 1×1 conv → 25 softmax weights → 5×5 kernel applied to noisy input
  (multi-level à-trous variant: 3 levels at dilation 1/2/4, trained but pending
  integration)
- `temporal`: reprojection via reservoir world coords, YCoCg clamping,
  adaptive history, albedo remodulation, hue-preserving Reinhard

**Training** (`ml/`)
- `train_kpcn.py`: PyTorch training (L1 in log1p space, AdamW, cosine anneal)
- `export_kpcn.py`: exports ONNX + flat `.weights` file with GPU-layout
  verification (numpy reimplements shader indexing and cross-checks)

**Scene** (`Code/Game/App.cpp`)
- Crytek Sponza (~270K tris, 25 mats), inline OBJ parse
- Bindless descriptor array, 64 textures (diffuse + normal maps)
- Mipmap chain generated on GPU via `vkCmdBlitImage` chain
- Hit-distance-based LOD in closesthit (`textureLod` with
  hand-computed mip — RT has no auto-derivative)
- 16 colored point lights from a 7-color saturated palette
- Albedo demodulation: denoiser works on lighting only, albedo
  multiplied back after temporal accumulation

## Performance

RTX 4080 Laptop, 1728×864, no vsync:

| stage | GPU time |
|---|---|
| TraceRays (ReSTIR DI, ~23 shadow rays/px) | 4.0–4.6 ms |
| conv_in | 0.57 ms |
| conv_mid ×3 (Tensor Core) | 3 × 0.58 ms |
| apply (single level) | 0.41 ms |
| temporal | 0.27 ms |
| **total** | **~7.6 ms (~130 FPS)** |

Denoising optimization history: 13.7 ms → 3.0 ms (conv_mid alone:
4.15 ms/layer → 0.58 ms/layer with Tensor Core v2).

## Code Map

| location | what |
|---|---|
| `Engine/Code/Engine/Renderer/VulkanRTPath.cpp/.h` | Accel structures, RT pipeline, SBT, denoise pass creation & dispatch, GPU timing |
| `Engine/Code/Engine/Renderer/VulkanRenderer.cpp` | Device creation, extensions & features (RT, fp16, cooperative matrix) |
| `VulkanRTTest/Code/Game/App.cpp` | Startup: parse Sponza OBJ/MTL, build BLAS/TLAS, place lights, load denoiser |
| `VulkanRTTest/Code/Game/Game.cpp` | Per-frame: camera, TraceRays, denoise, HUD, key bindings |
| `VulkanRTTest/Code/Game/DenoiseCapture.cpp` | Training data collection (`denoise_capture` console command) |
| `VulkanRTTest/Code/Game/NeuralDenoiser.cpp` | CPU inference path (ONNX Runtime), toggle with `G` key |
| `VulkanRTTest/Run/Data/Shaders/Vulkan/rt/` | `raygen.rgen`, `closesthit.rchit`, `kpcn_*.comp` |
| `VulkanRTTest/ml/` | `train_kpcn.py` (training), `export_kpcn.py` (export + GPU layout verification) |

Both repos are on the `remove-svgf` branch. The Engine repo is shared with
other projects (Tessera also uses it).

## Controls

| key | action |
|---|---|
| `V` | toggle RT path on / off (default: deferred path) |
| `G` | toggle CPU neural denoiser (ONNX Runtime, ~1 s/frame) |
| `L` | toggle per-frame GPU sync (stutter mitigation, default off) |
| WASD + mouse | fly camera (Igloo: x-forward, y-left, z-up) |
| `ESC` | quit |
| `` ` `` (backtick) | dev console (`denoise_capture` for training data) |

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
`VK_KHR_cooperative_matrix`.

## Sponza assets

Sponza OBJ from [jimmiebergmann/Sponza](https://github.com/jimmiebergmann/Sponza).
Place `sponza.obj` + `sponza.mtl` + the `textures/` directory under
`Run/Data/Models/Sponza/`.

## References

- Bitterli, Wyman, Pharr, Shirley, Lefohn, Jarosz. *Spatiotemporal
  Reservoir Resampling for Real-Time Ray Tracing with Dynamic Direct
  Lighting*. SIGGRAPH 2020.
- Bako et al. *Kernel-Predicting Convolutional Networks for Denoising
  Monte Carlo Renderings*. SIGGRAPH 2017.

## Status

Project paused due to GPU hardware issues (RTX 4080 Laptop PCIe disconnects
under sustained load). Committed: full RT pipeline, GPU neural denoiser with
Tensor Core inference, temporal stability. Pending: multi-level à-trous kernel
integration (trained and exported, not yet tested in program).
