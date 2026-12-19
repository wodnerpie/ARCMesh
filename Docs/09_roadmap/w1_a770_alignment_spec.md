# W1 specification: accelerate photos-only alignment on the A770

## Outcome and ownership

Deliver a measured, quality-preserving speedup on the physical Arc A770 through the normal
`arcmesh align` entry point. Own profiling, implementation, experiment design, replay, and
one consolidated report. Choose the fastest stage worth moving based on whole-job evidence,
and keep the existing CPU quality path runnable throughout.

## Starting evidence

Read [the verified alignment results](../03_geometry/sfm.md#w1-session-20-2026-12-01-automatic-rgb-only-focal-selection---rank-common-opt-in),
the [desktop monitoring procedure](../02_platform/profiling.md#desktop-responsiveness-on-the-shared-a770), and
[`kernel_design.md`](../02_platform/kernel_design.md) before touching queue code.
The frozen CPU candidate uses `--extractor opencv --verifier opencv --pnp-solver opencv
--deferred-triangulation --joint-calib --rank-common --focal-list 0.9,1.2,2.0`. Keep these
settings fixed when comparing backends. The production input is an image folder; reference
models are opened separately by `arcmesh_sfm_score`, never by alignment.

| Fixture | CPU wall / matching | Selected focal | Median rotation / max center | Evidence stem under `runs/` |
|---|---:|---:|---:|---|
| `w1-own-wide30` | 243 / 27 s | 0.9 | 0.916° / 0.644% | `w1-own-align-wide30-policy3g` and `w1-own-wide30-policy3g-score.log` |
| `w1-own-dense18` | 117 / 14 s | 0.9 | 0.754° / 0.931% | `w1-supervisor-dense18-rank-policy3g` |
| `w1-own-dtu-scan1-all12` | 526 / 179 s | 2.0 | 0.563° / 0.881% | `w1-supervisor-dtu12-rank-policy3g` |
| `data/dtu-mvs-scan6-rect-w2dev/images` | 545 / 172 s | 2.0 | 0.509° / 0.655% | `w1-supervisor-dtu6-rank-policy3g`; see `w1-supervisor-dtu6-rank-plan.md` |

These are historical single runs, not controlled timings. The phases reported today
do not sum to elapsed time; some fields overlap or omit work. `src/sfm/incremental.cpp`
calls `src/sfm/matching.cpp`; the current `src/gpu/matching.cpp` allocates and uploads per
direction, waits around each copy, and runs an entire candidate loop per query work item.
The hard12 legacy A770 run had matching parity but was **slower** (3.53 s GPU vs 2.07 s CPU,
`runs/w1-own-align-ocv15-gpu.log` and the session-2 report). Do not use a toy kernel result
as evidence that shipping alignment is accelerated.

## Work and safeguards

1. **Establish a measured baseline.** Fix the capture files and commands, keep the desktop
   and power configuration unchanged, and measure identical CPU and current A770 jobs with
   warm/cold state disclosed. Profile extraction, matching, per-focal verification, registration,
   bundle, ranking, setup/copies/waits, and other overhead without double counting. Reuse
   `tools/run_desktop_probe.ps1`; add a dedicated `Align` workload if needed so the owned process
   runs alongside both lanes. Validate the monitor without load and with a short bounded
   run before the long run. No sustained GPU execution, including test binaries, outside
   an owned, correctly monitored session.
2. **Implement and prove a material improvement.** Compare the cost of reusable device
   descriptors and workspace, bounded exact bidirectional scoring, transfer and dispatch,
   larger tiles or better layout, and any stage outside matching that limits real speedup.
   SYCL, ESIMD or XMX are options, not required implementations. Preserve squared-distance
   ratio, second-best semantics, mutual check, deterministic ties and content ordering;
   numeric changes need exact match-set and end-to-end pose/track checks, including near ties,
   odd lengths and GPU memory refusal. Keep the CPU FP64 solver and explain other CPU work by
   measurements. Budget GPU allocations, bound launches, propagate errors, and avoid silent
   CPU fallback when GPU is explicitly requested. Preserve legacy defaults unless quality
   and timings justify changing them.
3. **Prove the integrated result.** Use interleaved, non-concurrent runs on the same host and
   report at least three wall timings per decisive arm with dispersion and matching or
   other hot-stage timings. The milestone target is at least **15% lower median total
   alignment time on either DTU scan1 or scan6** and no more than **5% median slowdown**
   on the other DTU scan and wide30 on the supported policy. These are engineering targets
   for this assignment, separate from release criteria. Run frozen score on all final
   fixtures: wide30 ≥25/30, DTU ≥10/12 each, dense18 full coverage; one connected model,
   rotation median/max ≤1°/3°, center median/max ≤1%/3%, reprojection mean/p95 ≤2/5 px,
   ≥500 finite tracks of at least three views. Run a content-keyed rename control, native
   reimport, and scoped Debug and RelWithDebInfo tests, with actual exit markers. Preserve
   failures even if an alternate kernel passes.

Use one A770 workload at a time under overlapping taskbar and D3D11 probes. Stop the
owned worker on either lane's timeout, error or loss of coverage, and drain each bounded
in-order batch before a positive yield. Keep Windows protections, priority and streaming
settings intact. Always record both lane summaries and actual GPU device, process wall
time, peak owned bytes and run configuration. All compute is native Windows C++20/SYCL
and local; no cloud compute, CUDA, WSL, pretrained weights or runtime reference inputs.
No further delegation, background shells, interactive questions, commits, pushes or
external publication. Preserve W2–W4 and prior artifacts. T034 stays paused.

## Report

Return a single before/after result with exact build, run and score commands; binary
identities and real exit markers; model, timing and monitor artifacts; failed approaches;
and which acceptance bars passed. If you cannot meet the target within the assignment,
leave the stable path and show the measured bottleneck and what would change the result.
Neither CPU quality nor an isolated GPU benchmark establishes W1 release acceptance.

## Session 21 checkpoint: repair workspace sizing before performance comparisons

The first monitored `Align` attempts returned worker exit 1. One submitted multiple
actions in one command group; a later build reported Level Zero out of device memory.
The old parity log printed 512 queries, even though its source had already changed to
4,096. It did not exercise the rewritten matcher. Inspect the supervisor's subsequent
fixed-workspace check before assuming contention: the session-21 code allocated a float
per descriptor, then copied `count * dimension` floats. The supervisor corrected both
entry points and tested the fresh bidirectional matcher against the CPU at 4,096 × 128.
The two lane summaries in `runs/desktop-probe-20261201T112956Z-024cc468` are clean;
the exact filtered matches agree (153), with up to 4.77e-7 difference in dot scores.

**Next constraint:** both passing DTU fixtures contain 8,000–8,001 SIFT descriptors per
view, while the current GPU API rejects more than 4,096. A lower feature limit would
change the frozen quality policy. Support the full inputs through bounded matching
work (e.g. query slices and exact candidate reductions), with no full score matrix
and no GPU launch that depends on an unbounded descriptor count. Test the actual
8,001-row case and direct evidence from the existing frozen fixtures. Keep peak
memory accounting, overlap the monitor lanes, and maintain borrowed host memory
lifetime until queued copies complete even when submission or cancellation fails.
Make the timing comparison only after successful monitored baseline runs; those
requirements and thresholds above still apply.

The supervisor's corrected wide6 CLI attempt (`runs/desktop-probe-20261201T113048Z-e97be97b`)
was stopped after about 6 s with no exported model. The recorded stop reason was
`lane_coverage_lost:ui`; final raw samples show one graphics timeout and only 32.7%
graphics coverage, while UI had 61 samples, zero timeouts and 97.5% coverage. Preserve
both readings; check the live coverage decision and the final lane summaries against
the raw QPC samples rather than attributing the timeout to UI or changing probe bounds.
For the next run, first implement bounded paced matching using the existing `LaunchPacer`
pattern and instrument dispatch length, instead of repeating the same unpaced job.
Check the monitor's existing deterministic health control and idle lanes before any
GPU worker, then pass clean monitored wide6 and beyond-cap parity before long timing runs.
The last result is a genuine desktop gate failure, not evidence of physical VRAM exhaustion.

## Session 22 checkpoint: close the small-capture and repeatability gates

The paced bidirectional GPU matcher now accepts 8,001 × 128 inputs without truncation.
`runs/desktop-probe-20261201T121408Z-1a8d1add` has the fresh parity run (zero top-index
mismatches, max score difference 2.68e-7, both lanes healthy). The first paced wide6 run
still failed the graphics lane (`…T115423Z-0cb50fcc`); the revised matcher finished under
both lanes (`…T121432Z-035888c8`). Keep the failures and the different worker hashes visible.

| Fixture | CPU / A770 time | CPU / A770 matching | Raw probe stems under `runs/desktop-probe-20261201T` | Interpretation |
|---|---:|---:|---|---|
| DTU scan1 | 279.8 / 153.3 s | 151.0 / 22.3 s | `121942Z-300dee2d` / `122623Z-6d274fb7` | Same binary, −45.2% total in one pair |
| DTU scan6 | 315.5 / 191.3 s | 148.7 / 22.7 s | `123835Z-146d8850` / `124407Z-fe2c2c21` | Same binary, −39.4% total in one pair |
| wide30 | 188.8 / 213.8 s | 21.0 / 43.1 s | `120630Z-6bec617f` / `121501Z-b6bb71fa` | Different CPU/GPU binaries; suggests a small-pair cost, needs same-binary replay |

All three fixtures have byte-identical CPU/GPU camera, image and point records and
independently rescored passing outputs. All monitored pairs have sufficient taskbar/D3D11
coverage and zero lane timeouts/errors. Raw exports: `runs/w1-own-align-{dtu1,wide30}-{cpu,gpu}A`
and `runs/w1-supervisor-dtu6-session22-{cpu,gpu}`. The final binary SHA-256 begins
`c1c649dad58a`. The same-binary scan6 job recorded 0.509° median rotation and 0.655% max center
in `runs/w1-supervisor-dtu6-session22-score.log`; monitor-recorded spans were 317.1/193.0 s.
Replay commands use `build/w1-own-run-long.cmd` with the frozen settings.

**Remaining acceptance work.**

1. Compare small-pair dispatch, staging/readback and drained-yield cost before picking a
   solution. Reusing device descriptors, batching bounded work, or an explicitly named and
   logged automatic backend are candidates. Keep `--device cpu` as the oracle and an
   explicit GPU request honest. If only an automatic CPU/A770 policy avoids overhead, disclose
   the split per run and keep explicit GPU failure behavior; evaluate the supported policy
   against the original whole-job criteria. A count threshold requires a measured crossover,
   uses workload shape rather than fixture identity, and must be fixed before final runs.
2. Audit the shared `LaunchPacer` change: subtracting the smallest observed kernel duration
   alters slice sizing in W2 sweep/PatchMatch/fusion too. Scope calibration changes to matching
   if only validated there, or verify those callers with bounded parity and desktop evidence.
   At the matching seam, verify the exception path really drains **all** borrowed host copies
   before unwinding even if the first `DeviceContext::wait` throws. Preserve the original
   device/cancel error, in-order drain before yield, and both monitor lanes.
3. Use repeated same-binary CPU/target comparisons and the unchanged quality gates above.
   Include a measured proof of device use (dispatches, wall time and peak owned bytes), actual
   scan6 and wide30 timings, dense18, a content-keyed rename on the changed path, native import,
   and scoped native Debug/RelWithDebInfo tests. If the clean GPU gap cannot be closed within
   the assignment, return a documented failing arm and keep the verified DTU speedup; do not
   promote the backend or treat single timing samples as medians.

## Session 23 checkpoint: same-binary wide30 replay

The two alternating CPU/A770 pairs on the session-22 snapshot (`c1c649dad58a`)
both completed and produced byte-identical frozen models. CPU alignment took
186.14 and 180.66 s; GPU took 179.51 and 143.34 s. Both lane samples were healthy
on all four runs. Raw probe stems under `runs/desktop-probe-20261201T`: CPU
`131053Z-4702ebd2`, `131723Z-e4d606b1`; GPU `131411Z-783b747b`, `132601Z-0294bd28`.
The 12.0% difference of two-sample medians describes these runs; the 36.2 s
GPU spread and prior slower GPU sample make a general slowdown or speedup claim
premature. The prior +13% comparison used different hashes, which does not by itself
identify the cause of the timing difference.

The matching-only floor-subtraction option restores the pre-session-22 default to
other GPU stages. RelWithDebInfo SfM/pacing and the paired-probe PatchMatch suite passed
(`…T130304Z-abe33921`). The monitored matching test passed the host-side second-submit
failure case (`…T130239Z-3055a6eb`). Supervisor review also moved the checked waits into
the upload helper's failure guard: a thrown first wait when both copies are queued must
drain both returned events before the caller can release its descriptors.

## Repeated same-binary timing result

The supervisor ran three alternating CPU/A770 pairs each on wide30, DTU scan1, and
DTU scan6, plus one pair on dense18, all on `build/w1-own-snap2` (`465fef7d03a5`).
Wall time is the monitor's QPC load span; matching time is the CLI stage total.
Ranges are the observed min–max, not confidence intervals.

| Fixture | Median wall CPU → A770 (ranges), s | Change | Median matching CPU → A770, s |
|---|---:|---:|---:|
| wide30 | 148.4 → 144.5 (144.3–152.7 / 142.2–146.4) | −2.6% | 15.8 → 18.0 |
| DTU scan1 | 215.2 → 111.5 (195.5–217.2 / 109.6–113.6) | −48.2% | 106.3 → 17.2 |
| DTU scan6 | 216.0 → 131.9 (214.0–218.4 / 131.8–133.9) | −39.0% | 100.9 → 17.5 |
| dense18 (one pair) | 62.6 → 64.7 | +3.3% | 7.7 → 7.8 |

All 20 jobs had `PROBE_EXIT_0`, worker exit 0, sufficient coverage and zero
timeouts/errors in both lanes. Worst completed samples over the matrix were
11.8 ms taskbar and 76.4 ms D3D11; longest profiled matching dispatch was 31.825 ms.
Every camera, image and point file matched the frozen CPU model byte for byte and
every offline scorer reported `RUN_EXIT_0`. The repeated wall-time targets pass.
Wide30's matching stage remained slower on the GPU; its 2.6% end-to-end difference
does not establish a general small-capture speedup. See
`runs/w1-supervisor-final-{wide30,dtu1,dtu6,dense18}-{cpu,gpu}*-probe.log`
for commands and raw probe paths, adjacent `-score.log` files for all scores, and
`build/w1-supervisor-final-probe.cmd` for the frozen invocation. The snapshot includes
matching-only pacing and second-submit cleanup. The additional checked-wait guard
and peak-memory trace are subsequent changes and get separate verification.

The follow-up build passed the monitored matching suite on the A770
(`runs/desktop-probe-20261201T143545Z-78dee604`) and the RelWithDebInfo SfM and
pacing tests. Debug pacing also passed; the Debug matching binary was built.
The first follow-up CLI invocation passed the literal `runs${dir}` to `--images`
and exited without opening a capture (`…T143859Z-dfbd77e5`). The corrected replay
passes concrete paths as separate arguments and preserves that failed log.

The corrected follow-up (`19617e678761`) passed both monitored CLI replays.
Renamed wide30 reproduced the frozen model by photo hash and reimported with
9,371 valid observations; DTU scan1 reproduced the frozen records byte for byte,
passed the frozen scorer, and reimported with 15,172 valid observations.
Both imports had zero invalid projections. Peak owned GPU memory was 2,944,540
bytes and 8,385,048 bytes, respectively; this is ARC Mesh allocation accounting,
not total adapter usage. Raw runs: `runs/desktop-probe-20261201T143935Z-0804addd`
and `runs/desktop-probe-20261201T144218Z-857c9bda`. The repeated timings above
remain attributed to their original snapshot.
