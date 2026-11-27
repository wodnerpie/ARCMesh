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

Use out-of-order queues with explicit events, copy/compute overlap where profiling proves it, small bounded dispatches; `wait_and_throw` at checkpoint/stage boundaries. Keep kernel lambdas simple/trivially copyable, no host pointers unless USM. Use pinned staging and double buffering; avoid a wait after each launch. Test experimental SYCL command graphs only for fixed stable loops; if memory addresses/shapes change, rebuild or fall back. Do not require extension support for correctness.

## Memory traffic estimates

For each candidate compute intensity = operations / bytes moved. A warp with four FP16 RGB reads plus coordinates and a score is often memory-bound; improve tile reuse and fusion. A dense MLP batched across many points is more likely compute-bound with XMX. Measure with real memory counters where available, not theoretical marketing TOPS. Record compiled kernel resource usage, register spills, occupancy, launch count, p50/p95 device time and end-to-end throughput.
