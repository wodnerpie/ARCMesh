# A770-specific specialization acceptance checklist

This is the hardware utilization target, not a requirement to use every silicon block at all times. A high-quality engine should saturate whichever unit limits its current operation and leave irrelevant blocks alone. [Intel Xe architecture guide (2025.2)](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/intel-xe-gpu-architecture.html) lists 64 KB maximum SLM per workgroup for A770; actual usable size and occupancy are queried and measured. [Arc API guide](https://www.intel.com/content/www/us/en/developer/articles/guide/arc-a-series-gaming-api-developer-optimization.html) gives architecture-specific graphics guidance, not a substitute for SYCL benchmarks.

Two policy limits apply when reading this matrix. Specialization is justified by measured end-to-end effect: a kernel that is faster in isolation but moves only about a percent of reconstruction wall time does not earn the complexity or the maintenance cost. And pinned third-party libraries plus CPU references or bootstrap paths are permitted where they are the right tool or where no native replacement has a meaningful benefit — this matrix is not a mandate to re-implement every primitive.

## Kernel acceptance matrix

| Path | Representative shape/test | Required evidence |
|---|---|---|
| XMX descriptor GEMM | 1024–8192 descriptors, 64/96/128 channels, tile top-k | supported tile and datatype, score parity, instructions/counters or verified XMX implementation, memory saved |
| XMX MLP | N=4k–256k samples, width=32/64, fwd/dX/dW | parity with CPU, FP32 accumulation, throughput for all three paths |
| XMX CNN | 1–4 views per microbatch, 32/64/96 channels, 64–256 feature map dimensions | actual GPU oneDNN/custom primitives including bwd, layout/reorder costs, no CPU fallback |
| ESIMD warp | 256/384/512px reference tiles, source ROI, 8–64 hypotheses | border parity, bytes moved, gather latency, p95 runtime |
| Sparse gradients | grid levels with varied collision rate, uniform/clustered samples | deterministic ref, atomic vs sorted reduction parity, contention stats |
| Ray queue | 4k–32k rays, 32–96 samples, highly variable occupancy | gradient parity, compact/fused vs unfused, peak memory |
| Mesh RT | 0.1–10M triangles if budget permits, coherent and incoherent rays | actual device hit results, build/refit time, ray throughput, stability, no CPU silent fallback |
| Copy/staging | pinned buffers, tile transfers concurrent with kernels | overlap shown by timeline; bandwidth vs serialized baseline |
| Media | supported video codecs from object datasets | decoded-frame checks, color/range conversion and wall time vs CPU; optional path only |

## Native tiny-dpcpp-nn build notes

[Core build docs](https://intel.github.io/tiny-dpcpp-nn/manual/build.html) describe `TARGET_DEVICE=ARC` or `PVC` for the native CMake build; [repository README](https://github.com/intel/tiny-dpcpp-nn) describes `ACM` for its newer Python binding architecture setting. These are separate build paths and may differ by revision. Do not copy a Python-binding `BMG` default into an A770 native build. Check the pinned CMakeLists and build docs, disable Python/Torch and MPI-dependent benchmark paths if unnecessary, and adapt Linux-oriented compiler/build scripts to native Windows as needed. Test direct C++ API and derivative coverage. The advertised performance figures are not photogrammetry benchmark results. If porting is harder than implementing the required small fused MLP and grid kernels, implement them; retain reference and verify all gradients.

## Advanced investigations (not assumed available)

- Prepack weight/layout for actual matrix hardware and fuse epilogues; compute `dW` via chunked reduction if small batches underfill hardware. Tune FP16 vs BF16; compare against oneDNN and reference. Do not assume B-series/Xe2 features are on Alchemist.
- Cache-aware hash encoding: reorder samples by brick and level, dense coarse levels, pack features and test collision-aware gradient reduction. Keep memory locality vs sorting cost trade-off explicit.
- Use supported subgroup widths and ESIMD block loads; compare register pressure and occupancy at actual shape. Local memory use is constrained by workgroup limits and co-residency; fewer workgroups can outweigh locality benefits.
- Verify SYCL command graph capture on pinned runtime; fixed microbatch training steps may reduce dispatch overhead. Dynamic sparse layouts may require recapture or direct dispatch. Use graph only with valid allocation lifetime and tested error propagation.
- Evaluate hardware ray tracing using [Embree GPU/Windows documentation](https://github.com/RenderKit/embree/blob/master/doc/src/overview.md) and [D3D12 ray tracing](https://learn.microsoft.com/en-us/windows/win32/direct3d12/direct3d-12-raytracing); software BVH reference. Interop data transfer and BVH update cost may outweigh benefit for small meshes.
- Optional [oneVPL](https://github.com/media-library/oneVPL) for dataset video decode, preserving actual frame geometry and timestamps. Do not use temporal compression or resizing that damages final photo evidence.
- Consider native Windows DirectStorage or memory mapping only if SSD I/O is measured bottleneck; no requirement to use every API. Use bounded prefetch and checksummed caches first.

A successful optimization must improve pipeline time or attainable quality at equal memory without numerical/geometric regressions. Report actual tests even when the vendor's profiling tools cannot expose a counter on A770. No invented hardware utilization percentages.
