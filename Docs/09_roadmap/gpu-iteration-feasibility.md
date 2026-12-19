# A770 feasibility for faster development — 2026-12-18

**Recommendation:** begin with timing the whole alignment search and testing the existing SYCL depth path behind an explicit opt-in. Keep the CPU reference. Accuracy development is paused. This review used existing timings and source inspection; no GPU workload was launched.

## What we wait for

In the completed headless desktop validation session `ses_d76512c88ffew5Lg7Vq7SBTtZn`, 4,136 seconds elapsed from request to final idle. The workbench workflow command occupied about 1,387 seconds and the full build/test command about 2,201 seconds, from shell launch through completion notification, including time after the foreground timeout. Together that is **87%**. These intervals include any overlapping agent work, process startup, I/O and scheduling; they measure elapsed time, not processor utilization or time blocked across all sessions.

Evidence root: `D:/ARCMesh/sfm-camera-export-release-headless-20261218-v1-evidence/`. In `logs/build-all-ctest-attempt1.log`, CPU CTest took 2,061 s: photos workflow 1,487 s, camera recovery 314 s, SfM 147 s, and the remaining 42 tests about 114 s. Those three tests account for 94.5% of the suite. A GPU path would still need separate CPU regression coverage. Use focused tests during iteration and keep the complete suite for integration.

## Reconstruction timing and potential savings

The 36-view data below comes from `workbench-photos/real-success/attempts/real-success-output/logs/{align,reconstruct}.stdout.log` under the evidence root. The [47-view comparison](../07_validation/cpu-acceleration/RESULT.md) used a different accelerated CPU build. Both are small synthetic examples.

| CPU run | Alignment | Reconstruction | Baseline denominator |
|---|---:|---:|---:|
| 36 views | 997.84 s | 373.04 s | 1,370.88 s, sum of the two stages |
| 47 views | 482.53 s | 200.66 s | 686.67 s, full workflow |

On 36 views, depth search took 178.10 s and refinement 190.90 s. All remaining reconstruction work together took about 4 s. For this workload, with `T = 997.84 / alignment_speedup + 369.00 / depth_and_refine_speedup + 4.04`, ignoring extra overhead:

| Hypothetical effective speedups | Two-stage elapsed | Savings |
|---|---:|---:|
| Current CPU | 22.85 min | — |
| Depth and refinement 5× | 17.93 min | 4.92 min |
| Alignment 2× | 14.53 min | 8.32 min |
| Both together | 9.61 min | 13.24 min |

These are sensitivity calculations, not predictions. Even instantaneous depth and refinement would cap the gain at 1.37× on this run. Alignment-only studies and early refusals receive no benefit from faster dense processing.

## Engineering decision

- **Measure alignment first.** [The focal loop](../../src/sfm/incremental.cpp#L2155) evaluates multiple hypotheses; [reported stage times](../../src/sfm/incremental.cpp#L2798) include winning-candidate fields. The 36-view run retried from 2 to 36 registrations. Its reported 5.69 s matching time is not a complete account of both attempts. Instrument elapsed time per attempt, candidate and seed, separating verification, registration, bundle adjustment and shared work. Avoid double-counting nested timers. Compare CPU concurrency and safe reuse before moving sparse double-precision solves to GPU. Preserve candidate ordering, solver decisions and deterministic outputs.
- **Pilot dense acceleration.** An [older 12-view geometry-only comparison](../07_validation/w2_object_baseline.md#L37) took 36.84 s on CPU and 9.38 s on GPU. It predates CPU threading and excludes the full product workflow. [Photos](../../src/app/photos.cpp#L863) needs first-pass occlusion in refinement. The [GPU kernel supports occlusion](../../src/gpu/patchmatch.cpp#L189), but [reconstruct passes null maps](../../src/app/reconstruct.cpp#L2736) and [rejects that combination](../../src/app/reconstruct.cpp#L679). Preserve occlusion, initially testing GPU depth search with CPU refinement if necessary. Check float precision and convergence differences. Keep refusal, resume and publication behavior, and explicitly record each stage's backend.
- **Use measured crossover for matching.** [Older A770 comparisons](w1_a770_alignment_spec.md#L189) saved 48% and 39% of alignment wall time on two matching-heavy cases, but just 2.6% on wide30 and slowed dense18 by 3.3% in one pair. This predates CPU matching acceleration. [GPU alignment disables the automatic retry](../../src/app/align.cpp#L1696), so a direct device substitution would change behavior.
- **Defer fusion, texture and export acceleration** for small test captures. Reassess at larger resolutions.

## Evidence needed before integration

The parent agent coordinates one bounded A770 workload at a time under the [desktop responsiveness rules](../02_platform/kernel_design.md). Stop the worker if either monitoring lane times out or loses coverage. Keep the tests headless and leave desktop input alone.

Compare alternating same-build arms on fresh, shuffled synthetic RGB only, including successful and rejected cases. Measure repeated cold/warm wall times, CPU time, queue waits, device execution, transfers, peak memory and responsiveness. Count useful completed jobs per hour when comparing one GPU with concurrent CPU runs. Check pose and track equivalence, geometry, texture, rejection decisions, cancellation and resume. Preserve CPU defaults until measured benefits survive the existing checks. No change to accuracy criteria.

Intel references: [SYCL kernel launch and profiling](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/kernel-launch.html), [host/device transfers](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/optimizing-data-transfers.html).
