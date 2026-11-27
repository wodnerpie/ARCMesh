# Architecture decision records (initial)

These are proposals, not irreversible mandates. Update each with status, date, alternatives, experiment IDs and measured results. A replacement must pass the same fixed validation protocol.

| ADR | Decision | Rationale | Reconsider if |
|---|---|---|---|
| 001 | Native Windows C++/SYCL, Arc-only optimized target | User constraint; no portability tax beyond reference tests | User changes constraints |
| 002 | Geometry-first, not giant feed-forward model | Strong multi-view priors reduce train-data and compute needs | Locally trained feed-forward model wins controlled geometry tests |
| 003 | CPU robust SfM/BA initially | FP64 and sparse irregular solving are CPU-friendly; libraries mature | GPU Schur/PCG is measurably faster at equal convergence |
| 004 | Native dense MVS required | Current COLMAP GPU dense backend is not an Arc SYCL path | A verified better native backend exists |
| 005 | Start with classical depth + sparse TSDF | Establishes end-to-end baseline and labels | Never remove baseline; add better refinement |
| 006 | Train compact matching and depth networks from scratch | Fits single-GPU constraints; multiple independently testable skills | Profiling and quality justify scaling |
| 007 | SDF primary neural geometry, splats optional | Explicit surface and free-space constraints | 2DGS/mesh-first alternative wins geometry and budget |
| 008 | Mixed precision, FP32 reductions and geometry | XMX speed without half-precision geometric collapse | Numerical tests show alternative is safe |
| 009 | No externally trained weights | User constraint; avoid accidental semantic priors | Explicit decision to relax constraint |
| 010 | Use live WDDM memory budget, not marketing VRAM | Display and OS compete for memory | Never bypass actual budget |
| 011 | Keep uncertainty/provenance through mesh | Distinguishes observed and extrapolated geometry | Never remove; improve encoding |
| 012 | Design for resumability | Long local training and Windows device-loss risk | None |

## Research risk register

| Risk | Mitigation | Stop condition |
|---|---|---|
| Unknown Windows library support | Test tiny-dpcpp-nn, oneDNN primitives, Embree before integration | Failing microtests → own SYCL implementation or simpler backend |
| Low data diversity | Curated multi-domain corpus and camera/object/site-level splits | Domain-generalization validation stalls |
| Self-supervised wrong geometry | Independent tracks, confidence filtering, GT-only test suite | Validation geometry worsens even as photometric loss improves |
| Training cost | Measure seconds/step; staged models; replay and hard examples | Scale only on positive quality-per-GPU-hour evidence |
| Hash collisions, weak detail | Sparse bricks, progressive encodings, collision telemetry | Comparison with TSDF or local grid shows no benefit |
| GPU resets / WDDM eviction | Memory leases, short kernels, atomic checkpoints | Repeated resets trigger reduced workload and driver regression investigation |
| Repeated textures / bad pose | Multi-hypothesis graph, robust estimators, report ambiguity | Do not produce unverified merged mesh |
| Texture/geometry compensation | Separate view-dependent appearance, validate withheld views/geometry | Reject refinements that increase geometry errors |
| Benchmark contamination | Scene/site hashes, separate assets, locked evaluations | Invalidate and rerun contaminated tests |
| Engineering overreach | Gates, keep working fallback and testable interfaces | No rewrite proceeds without reference and acceptance tests |

The user asked for maximum ambition. This means aggressive specialization and research, not rewriting mature components without evidence. Keep Ceres, image codecs and UV libraries when they are not bottlenecks; own every stage where specialization changes accuracy or resource scaling.
