# ReSTIR GI in VulkanRTTest

One-bounce diffuse GI via ReSTIR on top of ReSTIR DI and the KPCN
denoiser. Reference: Ouyang et al. 2021, *ReSTIR GI: Path Resampling for
Real-Time Path Tracing*. Pairs with `restir.md` (DI).

## Goal

ReSTIR DI converges the direct light, but surfaces no light reaches only
got a flat hemisphere ambient. ReSTIR GI replaces it with one bounce:
shoot a cosine-weighted ray from each visible point, shade the bounce hit
cheaply, and reuse the resulting sample paths over time and space so the
noise is something the denoiser can handle.

## Scope

- **One bounce, diffuse only.** Glossy and multi-bounce are left to
  LuminaGI / LuminaGI-CudaRef.
- **Bounce point shaded with one light sample** (random light + one
  shadow ray) plus the sky term. No nested ReSTIR DI at the bounce point,
  albedo there is the diffuse texture at mip 5, no normal map.
- **Added to DI** in the same closesthit, denoised by the same KPCN with
  its own model.

## Per frame, in closesthit (after DI)

```
wi = cosineHemisphere(shadingN)
trace bounce (inline rayQuery) → xs, ns, albedo_s      (miss → sky point)
Lo = shadeBouncePoint(xs, ns, albedo_s)                (miss → skyRadiance(wi))
initial GI reservoir: wsum = pHat / (cos/π), pHat = luminance(Lo) · cos
mode ≥ 4: temporal merge with last frame's reservoir, same pixel
          (M cap 10, gated by the DI reservoir's surface test)
store reservoir                                         ← before spatial
mode 5:   merge 3 neighbors (8 px disk), each with a visibility ray from
          our point and the Jacobian (cosC/cosO)·(dO²/dC²), clamped [0.01, 100]
indirect = Lo · cos · W / π,  W = wsum / (M · pHat)
```

Everything is albedo-demodulated; the visible-point albedo goes back on
after denoising (in raygen when the denoiser is off).

## GI reservoir: 48 B (12 ints)

```
struct GIReservoir {
    vec3  xs;          // bounce point
    float wsum;
    vec3  ns;          // bounce normal
    int   M;
    vec3  Lo;          // outgoing radiance at xs
    float pHatStored;  // target at the pixel that holds it
};
```

The visible point comes from this frame's primary hit, so it isn't
stored. Ping-pong SSBOs at bindings 19/20, same `floatBitsToInt` packing
as the DI reservoirs at 13/14.

## Steps

| # | What | State |
|---|---|---|
| G0 | Reservoir buffers, descriptors, GI mode in the camera UBO | done |
| G1 | Bounce ray, debug view of bounce normals | done |
| G2 | Bounce shading, debug view of bounce radiance | done |
| G3 | Single-sample GI reservoir into the image | done |
| G4 | Temporal reuse | done |
| G5 | Spatial reuse with Jacobian and visibility | done |
| G6 | KPCN recaptured and retrained on GI noise, model per mode | done |
| G7 | Reference renderer and bias measurement | done |
| G8 | Re-timing and docs | done |

## What the measurements showed

- **Geometry in system RAM.** Vertex, index, UV and material buffers were
  host-visible, which on the 5070 Ti machine means system RAM. Primary
  rays hid it; incoherent bounce rays read across PCIe and GI tracing
  took 60–100 ms at 3456×1728. Found by bisecting the shader's fetches;
  device-local buffers brought it to 8–10 ms.
- **Spatial reuse feedback.** The first version stored the reservoir
  after spatial reuse, so the next frame's taps read already-shared
  samples again. With Jacobians up to 100 this ran away on 2 of 20 test
  poses (energy 23× and 159× the reference with the firefly clamp off;
  with it on, only a few dozen pixels showed). Storing before spatial
  reuse brought the energy to 1.001 of the reference.
- **Bias.** With the clamp off, 1 sample / temporal / temporal + spatial
  are all within 1% of the reference energy. With it on (the default)
  they lose 28–34%, nearly all near the lights.
- **Denoising.** Spatial reuse raises the 512-frame mean from 30.0 to
  33.9 dB but the denoised result only from 28.5 to 28.75 dB; the GI
  model also loses ~1 dB on GI-off frames, hence one model per mode.
  Numbers in the README.

## Known issues / decisions

- **`pHat = luminance(Lo) · cos`**, chrominance left out so reservoirs
  don't favor one hue.
- **No reprojection** for GI temporal reuse; same pixel, surface-gated.
  Stops helping while the camera moves.
- **Surface gate shared with DI**: `dot(N, N') > 0.99` and depth within
  1%.
- **Firefly clamp** at 4 in raygen, on the sum of direct and indirect.
  It is the main source of bias; without it temporal reuse keeps
  fireflies alive for many frames.
- **Memory**: 48 B × W × H × 2 for GI reservoirs, the same again for DI.

## Files

- `Engine/Code/Engine/Renderer/VulkanRTPath.{h,cpp}`: bindings 19/20,
  allocation, GI and reference mode in the camera UBO.
- `Run/Data/Shaders/Vulkan/rt/closesthit.rchit`: GI block, reference
  shading, helpers.
- `Code/Game/DenoiseCapture.*`, `ml/eval_bias.py`: capture with
  reference phase, evaluation.

## Not done

- Glossy GI (GGX sampling, view-dependent Jacobian).
- Multi-bounce path reuse (GRIS).
- Motion-vector reprojection for temporal reuse.
- The à-trous KPCN head on GI data.
