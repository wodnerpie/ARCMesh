# Architecture decision records (initial)

These are proposals, not irreversible mandates. Update each with status, date, alternatives, experiment IDs and measured results. A replacement must pass the same fixed validation protocol.

| ADR | Decision | Rationale | Reconsider if |
|---|---|---|---|
| 001 | Native Windows C++/SYCL, Arc-only optimized target | User constraint; no portability tax beyond reference tests | User changes constraints |
| 002 | Geometry-first, not giant feed-forward model | Strong multi-view priors reduce train-data and compute needs | Locally trained feed-forward model wins controlled geometry tests |
| 003 | Native photos-only alignment: A770 feature/match/verification with an FP64 sparse CPU solve | Photos-only poses are a first-release requirement; feature extraction, matching, scoring and verification are the parallel parts, while sparse FP64 solving stays CPU-friendly | A GPU Schur/PCG solve is measurably faster at equal convergence |
| 004 | Native dense MVS required; COLMAP imported for baselines only | Stock COLMAP dense MVS is CUDA- or HIP-based depending on build, with no verified native Arc path; its sparse CPU registration runs without CUDA and remains a valid independent baseline | A verified better native backend exists |
| 005 | Start with classical depth + sparse TSDF | Establishes end-to-end baseline and labels | Never remove baseline; add better refinement |
| 006 | Learned matching and depth are experiment tracks, trained from scratch | Fits single-GPU constraints; each skill is independently testable; SIFT and classical stereo stay until a measured gain | A measured comparison justifies promoting one into the release path |
| 007 | Neural SDFs and hash fields are experiments and references, not the required algorithm | Explicit surface and free-space constraints are worth testing; T033 is a verified reference and no learned field has yet beaten the classical mesh pipeline on the object cohort | A measured object comparison favours a neural field over classical fusion and extraction |
| 008 | Mixed precision, FP32 reductions and geometry | XMX speed without half-precision geometric collapse | Numerical tests show alternative is safe |
| 009 | No externally trained weights | User constraint; avoid accidental semantic priors | Explicit decision to relax constraint |
| 010 | Use live WDDM memory budget, not marketing VRAM | Display and OS compete for memory | Never bypass actual budget |
| 011 | Keep uncertainty/provenance through mesh | Distinguishes observed and extrapolated geometry | Never remove; improve encoding |
| 012 | Design for resumability | Long local training and Windows device-loss risk | None |
| 013 | First release reconstructs small static objects | A concrete object bar is testable on one A770 and matches the owner's actual use; general scenes need more data and machinery | The object cohort and metrics show scene-level quality is reachable in the same release |
| 014 | Native photos-only alignment is a first-release requirement, independent of T034 | The product accepts unordered photographs; an external pose source cannot be the production path, and the paused renderer is not on that path | A measured alternative registers the object cohort better at lower cost |
| 015 | Desktop shell with an explicit gap/watertight export choice | The user must see what was measured and what was inferred; the choice is a policy over flagged regions, not a rebuild | A better interaction model is specified |
| 016 | Match or beat an established local reference on objects | The initial RealityScan pilot supplied camera comparisons but could not produce a Normal mesh on this A770. Metashape installation and export access could not be established. The CPU COLMAP + OpenMVS pipeline completed the same-photo Dragon pilot and is the active development reference. The reference is evaluation-only. | The held-out comparison is run and either supports or retires the claim |
| 017 | Desktop responsiveness is an acceptance condition for sustained jobs | The A770 is shared with the interactive Windows desktop; a fast reconstruction that freezes the machine is not shippable | Never relax silently; pacing changes are probed |
| 018 | Vibe owns whole milestones; the supervisor accepts and spot-checks | Routine micro-delegation costs more than it saves; the owner keeps scope control | A milestone needs a capability the agent lacks |

Decisions 013–018 record the settled object-first direction: native photos-only alignment, the desktop shell's gap/watertight choice, an external object quality target, desktop responsiveness and the agent/supervisor working model. Decision 016 was updated on 2 December 2026 to replace the reference engine. T030–T033 remain experiments.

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
| Reference parity assumed rather than measured | Locked object cohort, pinned versions and presets, hardware-explicit protocol reporting every final per-capture row | Do not claim parity until valid reference outputs exist |
| Engineering overreach | Gates, keep working fallback and testable interfaces | No rewrite proceeds without reference and acceptance tests |

The user asked for maximum ambition. This means aggressive specialization and research, not rewriting mature components without evidence. Keep Ceres, image codecs and UV libraries when they are not bottlenecks; own every stage where specialization changes accuracy or resource scaling.
