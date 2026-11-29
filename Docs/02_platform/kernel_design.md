# SYCL kernel design and XMX specialization

This is the kernel engineering program, not production code. Relevant docs: [matrix extension](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_matrix/sycl_ext_oneapi_matrix.asciidoc), [ESIMD](https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2025-2/explicit-simd-sycl-extension.html), [GPU occupancy guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/thread-mapping-and-gpu-occupancy.html), [Level Zero compute samples](https://github.com/intel/compute-samples).

## Three backend levels

1. CPU FP64 or FP32 reference: simplest algorithm, tiny arrays, deterministic. Provides golden tests, not production speed.
2. Plain SYCL: portable nd_range, subgroup reductions, local memory, USM, explicit dependencies; reliable fallback on Arc.
3. Specialized A770 fast path: XMX `joint_matrix` for dense GEMM, ESIMD for block/gather memory operations, fused kernels, architecture-specific layouts, optional Level Zero tracing/graph APIs. Dispatch only after capability probe and conformance tests.

## XMX design

Use `joint_matrix` subgroup-cooperative tiles supported by the device/runtime; query supported combinations and test actual shapes rather than hardcoding a different Intel GPU's tile. Typical tasks: `[pixels, C_in] × [C_in, C_out]` projection; pair descriptor similarities; convolution lowered to implicit GEMM or oneDNN; attention QKᵀ and weighted sum; SDF MLP `N × F` by `F × H`; backward products `dX=dY Wᵀ`, `dW=Xᵀ dY`.

Pad channels to supported tile multiples (zero-pad and mask tails). Prepack weights when beneficial, keep data aligned, avoid layout conversions between layers, and use FP32 accumulation. Tile tuning must include backward paths and actual sizes, not just huge square GEMM. Small batch MLPs may underfill XMX; compact ray sample queues and group by region. Avoid separate global memory round trips for each tiny layer; test fused hidden activations and epilogues. oneDNN and tiny-dpcpp-nn provide reference performance comparisons.

## XVE/ESIMD design

Regular SYCL for divergent geometry and scans; ESIMD for predictable vector/gather work with explicit register and memory layout. ESIMD kernels use different execution semantics (subgroup size one per documentation); do not mechanically translate subgroup algorithms. Benchmark SoA vs AoSoA and image layouts. Use aligned block access where legal, padded borders and explicit tail masks. For sparse hash gradients: first implement correct global atomic adds, then subgroup/workgroup reduction, radix-sort + segmented sum for high-contention levels, and local cache; measure collisions and overhead before choosing. Ray queues: compact active rays periodically, bucket by sample count/submap, avoid excessive divergence; fused renderer may trade registers for fewer memory transactions.

## Kernel catalog and required tests

| Kernel | Likely mapping | Acceptance tests |
|---|---|---|
| Linear RGB pyramid / Sobel | vector/ESIMD | gamma, odd dimensions, border policy |
| Descriptor normalization / KNN | XMX GEMM + streamed top-k | compare brute force incl ties and duplicate descriptors |
| Essential matrix scoring | vector | degeneracy, cheirality, inlier exactness |
| Project/warp/sample | vector/ESIMD | integer center, out-of-bounds, analytic Jacobian vs finite diff |
| Plane hypothesis score | fused vector | correct plane reprojection and visibility masks |
| Cost reduction | subgroup/ESIMD | stable sum, min, top-k, online softmax parity |
| CNN and MLP | XMX/oneDNN | forward and gradients, odd shapes, precision stress |
| Ray march / transmittance | vector + compacted XMX queries | empty/opaque rays, early exit, gradient parity |
| Hash lookup | ESIMD or vector | boundaries, interpolation and collision gradients |
| TSDF integrate | sort/reduce or atomics | conflict resolution, weights, sign |
| Extraction | scan + gather | seam dedup, winding, ambiguous cells |
| Texture projection | vector/RT visibility | occlusion, texel center, color linearization |

## Queue and launch model

Use out-of-order queues with explicit events, copy/compute overlap where profiling proves it, small bounded dispatches; `wait_and_throw` at checkpoint/stage boundaries. Keep kernel lambdas simple/trivially copyable, no host pointers unless USM. Use pinned staging and double buffering. Test experimental SYCL command graphs only for fixed stable loops; if memory addresses/shapes change, rebuild or fall back. Do not require extension support for correctness.

### Bounded dispatch length (display sharing)

The A770 in this machine also drives the desktop, so **the length of a single dispatch is a system-level property, not just a performance detail**. [Windows preemption](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/gpu-preemption) depends on hardware and driver granularity; long packets can delay other clients even when they have higher priority.

Measured on the target with a probe that does what the shell does (a 1080p blit round trip) while a GPU test ran:

| Workload | blit p50 | blit worst | worst `DwmFlush` interval (proxy) |
|---|---|---|---|
| idle | 0.15 ms | 0.2 ms | 7 ms |
| Debug PatchMatch, unoptimised kernels, one dispatch per pass | 274 ms | 2.1 s | up to 1.5 s |
| Debug PatchMatch, after the three fixes below | 0.15 ms | 5.7 ms | 68 ms |

Three separate faults produced that middle row. Each was measured, not assumed:

1. **Monolithic dispatches.** Every pass was one kernel over the whole image, so a slow build produced single kernels of 1-26 s. Games and inference runtimes never behave like this because they submit millisecond-scale packets, and pure utilisation does not reproduce it either: a controlled load of 1000 ms kernels at 100% GPU left the desktop untouched, which is why the queued state below mattered as much as the kernel length.
2. **The pacer never retired the slice it handed out.** `LaunchPacer` advanced its cursor only when it drained a batch, so once the pacer was calibrated the loop re-submitted the same rows forever: passes never finished (`arcmesh_gpu_sweep_tests` in Release went from 14 s to over 280 s of continuous submission) and the GPU was monopolised indefinitely instead of for a bounded time. The API now retires a range when it is handed out, which makes the pass terminate by construction:

   ```cpp
   LaunchPacer pacer(height, options.pacing);
   while (const auto slice = pacer.next()) {
       pacer.complete(context, context.submit(command, slice->first, slice->count));
   }
   pacer.drain(context);
   ```

   `arcmesh_pacing` now drives that exact loop (every item covered exactly once, terminating with 1, 2, 4 and 8 launches in flight), which is the check that was missing when the bug shipped.
3. **Debug builds compiled the device code unoptimised.** One 768x576 64-plane sweep took 3.1 s in `windows-debug` against 94 ms in Release. A 33x slower kernel makes the launch floor 35 ms, so a pass needed 1531 launches of 35-113 ms instead of 765 of about 20 ms. The sweep, PatchMatch and fusion translation units are now compiled with `-O2` in every preset, which wins over the preset's `/Od` and leaves the rest of the project debuggable.

Result of the fixes on the same machine (`windows-debug`, same tests):

| Measurement | Before | After |
|---|---|---|
| `arcmesh_gpu_sweep_tests` total | 162.5 s | 14.8 s |
| longest dispatch in the 2048x1536 96-plane sweep | 113.5 ms | 22.3 ms |
| launches for that sweep | 1531 | 765 |
| device launch floor | 35.3 ms | 11.2 ms |
| `arcmesh_gpu_patchmatch_tests` high-res case | 416 s | 9.6 s |
| desktop blit worst case during Debug PatchMatch | 2.1 s | 5.7 ms |

`LaunchPacing` (`src/gpu/runtime.h`) defaults to a 20 ms device-time target, minimum slice 1, slice budget 8192, `maxInflight` 2 and `yieldPerBatch` 1.5 ms. Sweep, PatchMatch and fusion expose pacing options. A positive yield waits for the last event in the in-order batch before the host sleeps. Previously only the oldest event was retired in steady state, so the later dispatch could consume the entire intended pause. A zero yield still permits rolling submissions after calibration. The next slice size is adapted from profiling timestamps; the target is not a hard bound.

Slices only partition a pass. Sweeps, PatchMatch passes and TSDF integration are per-pixel/per-voxel independent, so results are bit-identical for any policy: `arcmesh_gpu_sweep`, `arcmesh_gpu_patchmatch` and `arcmesh_gpu_fusion` sweep several policies and require bit-equality, and their high-resolution cases assert that the longest dispatch stays under 400 ms (Release: 10.9 ms sweep, 13.3 ms PatchMatch; Debug: 22.3 ms).

Known limits:

- A drained launch still costs this driver about 5 ms of fixed device time whatever its size (0.005-0.01 ms while the queue stays busy), so the effective target never drops below twice that floor; asking for 1-4 ms slices was measured at 3200-4000 launches and a 4-16x slower pass.
- A historical 2048×1536, 96-plane sweep recorded a 226 ms blit outlier. A short maximum kernel duration does not establish that the desktop stayed responsive.
- `-O2` also optimises the host code in those three translation units, even in Debug.

### Device priority: the desktop first

Short dispatches bound how long any other GPU client can be made to wait, but they do not decide who the driver schedules first. `DeviceContext` used to create its queue with `in_order` and `enable_profiling` only, which is normal priority, the same priority as the compositor's own submissions; the two then compete on equal terms for the whole duration of a pass.

The queue also requests `sycl::ext::oneapi::property::queue::priority_low`, which the Level Zero backend maps to a low-priority command queue. Priority alone cannot guarantee progress for the desktop. Historical single-process test costs:

| Measurement (`windows-relwithdebinfo`) | Normal priority | Low priority |
|---|---|---|
| GPU-labelled tests, 9 tests | 58.3 s | 73.0 s |
| full suite, 25 tests | 118 s | 135 s |

The historical 18.1 ms `DwmFlush` maximum and 424 ms blit outlier came from sequential probe windows around a PatchMatch run; the 226 ms blit outlier came from a different sweep workload and preset. These do not isolate the effect of priority or measure input-to-display latency. Use the [concurrent desktop probe](profiling.md#desktop-responsiveness-on-the-shared-a770) for regression measurements. The behavior of the Parsec and Sunshine capture paths has not been isolated.

## Memory traffic estimates

For each candidate compute intensity = operations / bytes moved. A warp with four FP16 RGB reads plus coordinates and a score is often memory-bound; improve tile reuse and fusion. A dense MLP batched across many points is more likely compute-bound with XMX. Measure with real memory counters where available, not theoretical marketing TOPS. Record compiled kernel resource usage, register spills, occupancy, launch count, p50/p95 device time and end-to-end throughput.
