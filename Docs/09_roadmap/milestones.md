# Execution roadmap: ambitious but gated

This is a research engineering project, potentially years of iterative work for a single developer. Do not interpret that as a fixed schedule or a cap on ambition. Advance by evidence, not by arbitrary calendar. The vertical slice gives a functional engine early; frontier experiments then replace and improve stages without breaking it.

| Gate | Deliverable | Must pass before next |
|---|---|---|
| G0 | Native Windows Arc runtime, environment lock, diagnostics | SYCL Level Zero, XMX/ESIMD probes, memory, gradient and stability baseline |
| G1 | Image ingest, camera math, CPU sparse SfM import/reference | exact synthetic projection, real camera graph, consistent coordinates |
| G2 | Native SYCL classical stereo | accurate synthetic plane/occlusion, CPU parity, real depth maps, bounded memory |
| G3 | Sparse TSDF + extraction + texture/export | valid GLB/PLY, mesh metrics on real/analytic scenes, confidence, restart |
| G4 | Native neural op runtime | forward/backward conformance, XMX path, small training test, no external weights |
| G5 | Locally trained matcher and stereo pilot | held-out improvement vs classical, documented GPU hours, robustness |
| G6 | Hash SDF + differentiable renderer | gradient parity, scene fit, geometry improvement vs TSDF under actual budget |
| G7 | Adaptive residual field + native-res refinements | seam/topology tests, high-res detail, same-time comparison |
| G8 | Arc deep optimization | measured XMX/ESIMD usage where helpful, RT visibility if proven, throughput and stability |
| G9 | General-purpose scaling and robustness | diverse scene domains, submaps, failure handling, confidence calibration |
| G10 | Frontier evaluation | official protocols, locked final test, fair comparison, release scorecard |

G4 can begin alongside classical work conceptually but one GPU job at a time. G6 can be implemented before G5 if classical geometry is available and surface refinement is the primary quality bottleneck. Do not let architecture rewrites postpone G3. Keep a baseline working at each gate. For each stage document measured wall time, memory, failures and next blocker.

## G0 platform review

The initial platform baseline is verified and G1 can begin. The [environment lock](../../environment.lock.json) records the tested Windows compiler, runtime and driver. [GPU diagnostics](../02_platform/windows_toolchain.md#gpu-smoke-check) verified the physical A770 and Level Zero; the [kernel suite](../02_platform/profiling.md#t003-kernel-suite-and-xmx-evidence) verified ESIMD and native DPAS; the [library audit](../02_platform/library_probes.md) verified representative gradient paths; and the [soak and restart test](../08_engineering/recovery.md#t005-gpu-soak-and-restart) demonstrated bounded allocations and repeatable recovery.

Extended stability, cross-queue/pinned staging, production checkpointing and broader kernel/library coverage remain follow-up checks before long reconstruction or training runs.

## Frontier research backlog (after vertical slice)

Priority A: robust sparse SfM graph and learned descriptor, streamed multi-mode stereo, uncertainty calibration, adaptive SDF/mesh refinement, texture-aware high-res evidence, memory/compute scheduling. Priority B: global incremental hybrid SfM, sparse epipolar attention, locally learned recurrent depth updates, differentiable pose correction, adaptive extraction transitions, high-res submaps. Priority C: learned local field initialization, inverse reflectance with constrained illumination, dynamic/rolling shutter models, optional 2DGS/diffusion alternatives, GPU sparse BA. C research is valuable but not required for initial static-scene frontier target. Test each with [experiment plan](../07_validation/experiments.md).

## What counts as progress

A stage passes if it runs on target Windows machine, numerical tests pass, resource bounds hold, quality measured against meaningful reference, and all limitations recorded. Do not declare success because a demo photo renders nicely. A failed gate is actionable: keep simplest working backend, isolate missing extension/gradient/model/data issue, and decide whether to rewrite, port or change research method. No new architecture is automatically better.

## Resource reality

The card is capable of substantial per-scene optimization and compact neural training. Neither published training schedules nor GPU speedups transfer directly. Measure throughput before promising dataset size/model width or training duration. A larger model trained poorly is inferior to a small model with good geometric constraints and long test-time refinement. A770 specificity permits hard optimization for hardware, but cannot create new information about invisible surfaces or guarantee broad foundation-model generalization.
