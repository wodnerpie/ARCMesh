# W1 specification: accurate alignment on real object captures

## Outcome and ownership

Deliver an RGB-only native alignment path that meets the frozen camera and track criteria on a well-covered real object capture. Re-evaluate the original wide30 capture under its unchanged criteria. If the results differ, identify which part of the pipeline limits each capture and implement the strongest justified correction. A valid export or full registration alone does not establish pose accuracy.

Vibe owns fixture selection, the evaluation design, diagnosis, implementation, tests, and reproducible evidence. Choose and revise the approach autonomously. Save checkpoints as work progresses and report once on completion or an unresolved blocker, following the [agent handoff](agent_handoff.md#working-model).

## Starting state and evidence

The [alignment notes](../03_geometry/sfm.md) and `runs/w1-own-REPORT.md` contain sessions 2–15. `runs/w1-own-plan.md` records the frozen evaluation. Read the relevant entries before changing code.

| Evidence | What it establishes |
|---|---|
| `runs/w1-own-wide30-def78-score.json` | Default DLT baseline: 21/30 cameras, 1.749° median rotation error; camera-center and track gates pass. |
| `runs/w1-own-wide30-p3p-only{08,09,10}-score.json` | In-process OpenCV 4.10.0 P3P reaches 30/30 on the identical photos. Median rotation errors are 3.140°, 1.157°, and 5.443°. The 0.9 diagnostic has a 9.570% maximum center error. These are offline comparison results, not focal priors. |
| `runs/w1-own-colmap-map-wide30-score.json` | Offline COLMAP mapped 30/30 and passed the gates on the same RGB views, using trusted verified correspondences from a larger reference run. This demonstrates feasibility, not an identical end-to-end match graph. |
| `runs/w1-own-wide30-p3p09-{loo,cv}-score.json` | Per-camera retriangulation and post-bootstrap calibration refinement left the 0.9 result unchanged. The calibration split excludes observations from the refinement pass only; the bootstrap used them. Neither finding proves RGB calibration is unobservable. |
| `runs/w1-own-align-dense18-def94` and `runs/w1-own-align-dense18-shuf94` | Regression control: 18/18 and byte-identical exported camera and point records after renaming identical photos. Its rotation gate remains unmet. |

Other recorded probes: handcrafted descriptor alternatives, full track expansion, and multiview DLT did not improve the real baseline; seed-submap merging made no real merge; the narrow per-camera polish did not correct the recurring center outlier. Hard12, ring25, and sparse DTU attempts remain failures. Do not spend the assignment retesting those same variants without new distinguishing evidence.

## Work and safeguards

1. **Qualify a separate real capture first.** Pin a physically distinct object with substantial overlapping views at multiple elevations or other useful three-dimensional camera spread. Prefer an independently calibrated development fixture from the existing DTU evaluations or select the needed RGB members from `Z:\ARCMesh\datasets\DTU-MVS\evaluation-only\SampleSet.zip`. Stage the working set locally. Record bytes and hashes, source, camera convention, selection rationale, and frozen evaluation protocol before candidate runs. Reference cameras may help verify fixture conventions and characterize coverage for evaluation; they are never inference inputs. A wider subset of the same birdhouse is useful as an additional control and does not replace the distinct object.
2. **Discriminate before adding another solver mode.** Run the same stable alignment configuration on the new capture and compare with wide30. Use a matched, reproducible diagnostic that changes one factor at a time to separate correspondence/track bias, bundle adjustment and calibration observability. Examples: a known-camera evaluation-only counterfactual on the same observation graph; a calibrated synthetic control with genuinely perturbed camera poses and structure; or a matched native-versus-pinned FP64 optimizer comparison with the same gauge and robust objective. A score used to claim held-out performance must exclude those observations before the relevant fits, including bootstrap when claiming full-pipeline independence. Keep identities fixed and account for missing or invalid predictions. If a method is demonstrably tied to the failure, own a substantive implementation and verify it through `arcmesh align`. Keep unproven alternatives out of the default path.
3. **Prove the supported result.** Test the normal CLI, clean import through `arcmesh colmap`, and real rename invariance keyed by photo contents. Verify fail-closed behavior on insufficient, inconsistent or invalid input and preserve no-overwrite semantics. Run the existing tests plus regressions at the changed seam. Report exact native build and test commands and exit markers; use a scoped Debug test or a supported longer run and state which coverage was exercised. Run existing A770 geometry reconstruction on a qualifying model if useful to establish connectivity; the RGB-to-GLB demo already exists.

Preserve the accepted baseline, prior artifacts, source data and the user's sketch. W2/W3/W4 changes and T034 are outside this task. All reconstruction compute stays on native Windows C++20/SYCL on the local machine and A770. Use only approved pinned classical dependencies; imported calibration, masks, matches, poses and learned weights are outside runtime alignment. Keep one GPU worker, monitor both desktop probe lanes for potentially sustained runs, stop on either timeout/error/loss, and drain before positive yield. No background shells, further delegation, interactive questions, commits, pushes or external publication.

## Acceptance and report

- **New real capture:** freeze a minimum of 83.3% registered before running candidates. Score one connected model under one global Sim(3): rotation median/max ≤1°/3°, center median/max ≤1%/3% of reference diameter, track reprojection mean/p95 ≤2/5 px, and at least 500 finite tracks seen in at least three views. Use comparable gates and report the full registered set. A separate passing development capture does not reclassify wide30.
- **Original wide30:** ≥25/30 and the same frozen geometry gates. Keep both failures and passes, including exact commands, outputs and the score under the original protocol. **dense18:** preserve full registration, accuracy and real rename behavior. Keep the existing hard12/ring25/DTU failure history.
- **Evidence:** return one before/after report with matched baselines, artifact paths/hashes, actual phase timings, backend, resource limits, tests, and the measured reason for any unmet gate. If no qualifying capture or defensible correction is obtained, leave the stable baseline and a reproducible blocker with evidence that distinguishes input limitations from implementation faults. Do not label it a release pass or claim RealityCapture parity.

## Follow-up milestone: native calibration and the wide30 center outlier

Read [the supervisor's fixed-graph results](../03_geometry/sfm.md#supervisor-check-fixed-graph-bundle-adjustment) before implementing. The first run verified a distinct DTU control but delivered no native correction. The supervisor replayed the DTU P3P@1.8 model byte for byte and fixed fixture provenance (stage 3). The 1.8 hypothesis was reference-informed. In the matched CPU Ceres diagnostic, DTU passed at 0.935° median rotation and 2.573% max center when estimating focal, radial distortion and principal point together from native observations; principal point alone with the other parameters fixed did not pass. Fixing only the principal point to its independently calibrated value also passed, an eval-only counterfactual. On wide30 the same RGB-estimated adjustment improved median rotation from 1.112° to 0.815° relative to the fixed-camera Ceres arm but worsened worst center error from 9.630% to 11.840%, still frame-018; exact reference intrinsics made that center 14.712%. The native LOO repair and post-bootstrap focal/radial CV were inert on both captures. A blanket correspondence or calibration diagnosis does not explain both.

1. **Own a native, guarded calibration solution.** Reproduce the positive DTU result on the same initial poses and fixed observations through a usable Windows C++20 bundle-adjustment seam. Follow the evidence on shared principal point coupled with focal/radial (or justify a simpler camera model in a matched comparison). `src/sfm/solve.{h,cpp}` holds joint BA and `src/sfm/incremental.cpp` controls which result can be exported. Verify derivatives, gauge, scaling, valid projections and rollback; cover off-center synthetic cameras with perturbed poses and structure and a weak/centered control. Publish a candidate only if the signal supports it without loosening selection for a known fixture. Keep default behavior and artifact compatibility, including COLMAP pixel-center conversion. An approved pinned in-process optimizer needs a justification and separate dependency evidence; the COLMAP executable is offline only.
2. **Prove the gain through the normal CLI without a reference-derived focal.** Choose and record one fixture-neutral bootstrap policy before end-to-end trials. `arcmesh align` must use only RGB files and common settings across DTU scan1, wide30 and dense18. The historical DTU `--focal-list 1.8` and wide30 `.9` runs remain diagnostic comparisons, not evidence that automatic bootstrap works. Use the same frozen scorer and exact criteria above, in fresh directories. Show DTU passing as a substantive native improvement, preserve the default byte-stable dense18 model and verify rename/reimport and fail-closed behavior on the new path. If testing object-general robustness beyond the tuned controls, freeze a distinct DTU scan6 or other staged fixture before scoring and acknowledge that W2 has already used scan6 for development.
3. **Isolate wide30 frame-018 and own a correction if the evidence supports it.** Keep every registered camera in the score and no special case for frame-018. Use matched offline counterfactuals to distinguish weak/biased track geometry from a bad local optimum (for example: identical native observations with independently seeded poses and re-triangulated structure vs identical starting state with an alternate track graph). Frame-018 does have 117 associated native observations; count alone is not conditioning. The original COLMAP mapper on the same RGB views with a curated wider-run graph passed, so it is a useful diagnostic comparison. Implement the smallest general correction supported by a matched test and replay the unchanged gates. If still blocked, return the discriminating experiment and the exact missing lever, not a threshold sweep or a cohort-only rotation score.

Deliver one report with the unchanged native baseline, offline diagnostics labeled, CLI scores on all original cameras, tests and literal exit markers, fresh evidence paths, timing, rollback/rejection behavior, and remaining blockers. Keep T034 paused. Preserve the earlier assignment's scope and local-compute, desktop-probe, artifact and delegation safeguards. Use the unchanged release gates; neither a DTU-only improvement nor an external optimizer's result closes W1 or satisfies integrated A770 acceleration.

## Follow-up milestone: keep an uncertain camera from biasing its own tracks

**Outcome.** Own the native wide30 camera-center correction and verify it through `arcmesh align`. Keep the DTU and dense18 controls in the experiment, and preserve the original outputs and gates. A correction that clears the center gate but still misses rotation is measurable progress and remains experimental.

**Decisive starting evidence.** Read [the supervised pose-seed comparison](../03_geometry/sfm.md#supervisor-check-wide30-initialization-with-identical-observations) and the [fixed-graph calibration comparison](../03_geometry/sfm.md#supervisor-check-fixed-graph-bundle-adjustment), including their raw artifacts. On the exact native wide30 2D track graph, CPU Ceres with fixed independent calibration reaches 0.182° median rotation and 0.390% max center with independent pose/structure seeds. Put frame-018 at its native pose: only whether that pose participated in initializing its 117 associated points decides between the good solution and a 14.712% center error. The starting poses, intrinsics, and all 2D observations are identical across those two arms; all 2,786 other 3D initializers are unchanged. At native fixed calibration the independently seeded structure still fixes centers (0.788% max) but misses rotation (1.395° median). The original true-LOO check removed the target observation at point re-triangulation, but relied on poses/tracks already fitted in its presence; its 26/27 withheld inliers and failure to move the pose can coexist with the matched counterfactual. There is no need to change the correspondence graph merely to demonstrate a reachable alternative solution.

**Work.**

1. Reproduce the actual contamination in native registration. Trace when high-leverage cameras are proposed, which tracks have independent triangulation support, and when they can influence local/global BA. Work from `src/sfm/incremental.cpp`, `src/sfm/solve.cpp`, and `src/sfm/verify_opencv.cpp`; use the smallest seam that separates provisional observations from established geometric support. Use held evidence with fixed identities and penalties where comparing alternatives. If an independent bootstrap, deferred influence, or a fresh submap is stronger than one-camera repair, own that approach; the prior submap merge and full-track expansion variants did not improve real data and require new supporting evidence to revisit. No filename handling, trajectory order prior, hard-coded camera exclusion, or replacement of frozen global scores.
2. Implement and measure a general native correction supported by that trace. Examples: quarantine uncertain observations until a pose has support from 3D tracks built without its influence, fit more than one candidate against independently built structure, or rebuild disputed landmarks from an alternative native submap before allowing joint BA. Preserve determinism, rollback, connectivity, valid depths and no-overwrite. Include an adversarial test with the real failure pattern (a wrong but initially self-consistent pose and contaminated structure), plus a healthy case. Compare pose/structure treatments at the same focal and graph first rather than sweeping thresholds. Any retained fix must improve real evidence and work in the normal CLI.
3. Use a single predeclared RGB-only policy on wide30, DTU scan1 and dense18 to measure generality. DTU P3P@2.0 independently passes the frozen thresholds and rename/reimport before the OpenCV call fix; `--cv-refine` accepted no real change. Keep fixture-specific .9, 1.8 and 2.0 settings as development controls and disclose failures of automatic selection separately. The supervisor fixed an invalid `solvePnPGeneric` call in iterative P3P polish by switching to `solvePnP`; preserve that fix and independently check the post-fix models/logs in `runs/w1-supervisor-{dtu12,wide30}-pnp-fixed*` when they finish. Focused Debug P3P passes without OpenCV assertions; the pre-change full Debug suite exceeded its time cap. Prove the changes on both Windows configurations using a scoped Debug test if needed and perform end-to-end CLI/reimport/rename on the supported candidate. Do not spend the assignment re-testing frozen-geometry calibration without new evidence.

**Completion.** Use the frozen W1 table above; return one consolidated report with verified model paths, exact replay commands and exit markers, timings, stage where the measured improvement occurs, and what remains open. Prefer ≥25/30 and all wide30 gates, with the original reproducible failure retained. If full acceptance is blocked, report the best native result and a matched ablation identifying the blocker. Track quality and acceleration are separate; report CPU as CPU. Honor the existing local Windows/A770 safeguards and scope; T034 stays paused.

**Post-fix replay update.** `runs/w1-supervisor-wide30-pnp-fixed-score.log` confirms 30/30 and a passing 0.853° median rotation, with 8.841% max center error still at frame-018. `runs/w1-supervisor-dtu12-pnp-fixed-score.log` confirms 12/12 and 2.259% max center, but 1.101° median rotation now fails. Use these as the post-fix controls. Preserve the earlier DTU pass as historical evidence and distinguish changes to pose initialization, track selection, and the newly functioning refinement.

## Follow-up milestone: finish and validate native joint calibration

**Outcome.** Own a native wide30 pass across every frozen gate, with a single RGB-only alignment policy validated on DTU scan1, wide30 and dense18. Preserve and measure the experimental deferred-triangulation gain and release settings separately. Do not equate any result on these development fixtures with held-out release quality or A770 acceleration.

**Read first.** [The matched deferred-graph results](../03_geometry/sfm.md#supervisor-check-joint-calibration-after-deferred-triangulation) establish a narrower target than the earlier failing-graph experiments: start from `runs/w1-own-align-wide30-p3p09-quar` with 30/30, 1.077° median rotation, and 0.707% worst center. With the same RGB observations, starting calibration, poses and structure, offline Ceres holding intrinsics fixed still fails (1.067°); estimating focal and radial together passes (0.816°, 0.518% center). Adding principal-point freedom also passes at 0.899°, so it is not required by the wide30 result. Ceres's `RADIAL` includes k2; a native (f,k1) result is not the same experiment until that variable is isolated. The existing native solver already has a joint shared block, `BaOptions.refineSharedIntrinsics` in `src/sfm/solve.cpp`, and `align` already calls it once in `src/sfm/incremental.cpp`. Trace that actual optimization and model-selection seam before adding another mode. Post-bootstrap block-coordinate CV and camera polish did not move the real deferred output.

1. **Find the native gap on a fixed graph.** Compare native fixed K, native joint `(f,k1)`, and, if justified, `(f,k1,k2)` or principal point, and the pinned offline reference on the same poses/points/observations with gauges and costs made comparable. Record actual cost, steps and termination, calibration changes, invalid depth/count and frozen external scores. Isolate damping/Schur scaling, priors or parameterization, loss weighting, stopping and rollback as needed, instead of assuming they are equivalent; use the smallest substantive correction that explains and closes the gap. A pinned in-process classical library is permitted if justified; no offline executable or reference data in inference. Preserve the working default.
2. **Verify the normal CLI and the decision to accept.** A passing explicit `.9` wide30 replay isolates optimizer progress. Then declare and use one capture-neutral candidate policy (the supervisor independently started `0.9,1.2,1.8,2.0` as a development diagnostic; report its results if ready, and choose a policy with an evidence-based rationale). Compare all captures with the same settings, frozen scorer, support and connectivity criteria; preserve the corrected solver's failing DTU control. Test real rename, clean reimport, no-overwrite, and default byte parity. Show a nontrivial perturbed-structure/pose test as well as a weakly constrained rejection case, using a focused Debug test if necessary.
3. **Make any validation claim match its actual information flow.** The current CV incumbent already saw its probe observations during bootstrap. The experimental `--structure-quarantine` candidate additionally uses them when rebuilding landmarks. If retaining this option, exclude the scoring partition from triangulation, consistency gates and trial fits (and reject or explicitly document the otherwise silent `--structure-quarantine` without `--cv-refine` combination). Call the existing bootstrap-dependent split a post-bootstrap check; establishing whole-pipeline independence needs a split before bootstrap. Keep comparison identities and penalties fixed. Do not expand flags or retain experimental alternatives without a supported use and measured evidence.

**Return.** One consolidated report with fixed-graph and CLI before/after, exact build/test/score commands and exit markers, raw paths, timings, evidence for the accepted model, and any remaining blockers; do not promote defaults unless the evidence and gates support it. Maintain local Windows C++20/SYCL, sole A770 and existing desktop probe safeguards, no reference-derived settings in the common policy, no further delegation, background shells or publication. Preserve W2–W4 and the user's files; T034 stays paused.

**Common-grid replay update.** The supervisor's [common-policy diagnostic](../03_geometry/sfm.md#supervisor-check-one-focal-grid-across-all-three-captures) passed DTU (12/12, 0.612° median rotation, 0.183% max center) on the corrected solver but chose 1.2 and failed heavily on wide30 and dense18. The comparator favored marginally more triangulated points; both 1.2 outputs have worse fixed-set error than 0.9. Treat ranking and optimization as separate experiments. The result supports testing a general ranking rule and auditing evidence independence, not hardcoding 0.9 or promoting a rule on these data alone.

## Follow-up milestone: select a focal candidate automatically from RGB

**Outcome.** Own one native image-only policy that selects a passing solution on both independently evaluated real captures, wide30 and DTU scan1, and preserves or improves dense18 through the normal CLI. One frozen command configuration across captures is the deliverable; an individually selected focal hypothesis for each object does not meet it. Preserve the existing default behavior and make the new policy opt-in until evaluation supports promotion.

**Starting evidence.** The supervisor fixed three coupled Schur terms and the k2-aware focal derivative in the opt-in path (`src/sfm/solve.cpp`); `--joint-calib` plus deferred triangulation now passes wide30 at explicit P3P@0.9: 30/30, 0.916° median rotation, 0.644% max center, 1,227 tracks in 3+ views. Read [the matched fixed-graph and CLI evidence](../03_geometry/sfm.md#supervisor-check-coupled-schur-corrections). Keep that verified numerical path as a control; no new optimizer is necessary to reproduce that pass. The [common-grid diagnostic](../03_geometry/sfm.md#supervisor-check-one-focal-grid-across-all-three-captures) selected 1.2 on wide30 and dense18 because the comparator prioritizes point count, despite worse common-set residual, and selected a passing 1.8 on DTU. A new supervisor run on the corrected binary is under `runs/w1-supervisor-*-coupled-grid*`; use its completion evidence when present. Earlier same-object tests and the focal/prior ranking studies in `runs/w1-own-REPORT.md` are development only. No known required per-capture calibration is available at inference.

1. **Make ranking a checkable decision.** Reuse the fixed-identity match score in `src/sfm/incremental.cpp` if it supplies reliable evidence, or justify a better fixed-denominator comparison. Factor score/ranking only as needed for a unit-testable interface. Separate component coverage, usable track support, invalid or missing prediction penalties, and residual from point count; show a case where merely adding points cannot choose the bad solution. Freeze acceptance logic and tie-breakers before the comparison runs. Test deterministic rename and adversarial weak/no-connected-candidate behavior. If using a validation set, actually exclude its evidence from any trial fitting and explain what was still seen during bootstrap; do not treat an in-sample common-set score as independent validation.
2. **Prove one policy on the whole development set.** Run P3P, deferred and correct joint calibration through `arcmesh align` with a common bounded focal list, or the branch's default list if feasible, then score each against the original frozen criteria. Log the candidate chosen, the score that selected it, ambiguity/rollback, attempts and time. Retain the single-candidate and common-grid controls; interpret pass/fail for the entire model without dropping cameras. On dense18 require full registration, equivalent rename output, and no accuracy regression against the prior default; report its frozen rotation gate even if it still fails. Use new run directories, verify CLI import and literal markers, and run scoped native Debug and RelWithDebInfo tests. If the real captures pass, freeze the policy and add a distinct object-development confirmation (locally staged DTU scan6 is W2 development data; disclose that overlap). Keep any separate locked release set untouched.
3. **Return measured scope.** Report all arms and the limitations of selection by image evidence, especially if objectives choose an incorrect pose. If blocked, identify the head-to-head evidence that separates an inadequate candidate pool from an inadequate ranking signal, and leave the explicit passing wide30 path intact. CPU results do not satisfy integrated A770 acceleration; retain that as a separate gate.

Own design, implementation, replay and one consolidated acceptance report. Keep native Windows C++20/SYCL and the single-A770/desktop safeguards, local compute and all frozen criteria. No further delegation, background shells, commits, pushes or external publication. Preserve W2–W4 and prior artifacts. T034 stays paused.

## Follow-up milestone: improve joint calibration for dense reconstruction

Vibe owns one native, RGB-only correction from diagnosis through
`arcmesh align` and a matched `arcmesh reconstruct --geometry-only` check.
Start from the single passing W1 policy in the
[A770 specification](w1_a770_alignment_spec.md#starting-evidence). Preserve
that policy and its baseline outputs. Use new run directories.

**Evidence.** The [fixed-search stereo experiment](../../runs/w2-camera-depth-control/REPORT.md)
compared native/rig extrinsics crossed with native/rig intrinsics. On the exact
same in-bounds, in-window sample-view pairs, the
[supervisor calculation](../../runs/w2-camera-depth-control/supervisor-common-pairs.json)
found within-5-mm support of **34.3 / 37.8 / 26.6 / 63.6%** (scan1) and
**30.2 / 36.8 / 22.7 / 65.5%** (scan6) for native/native, native/rig,
rig/native, and rig/rig. This establishes a joint camera-set effect on
raw sweep at fixed search. The point-cloud score does not establish
visibility or rule out a separate depth-window or fusion problem.

1. **Find a viable image-only lever before implementing.** Inspect the current
   shared focal/radial bundle solve and its prior principal-point, fixed-graph,
   deferred-triangulation, and ranking experiments above. Use the same native
   track graph, initialization and gauge for an initial ablation. Distinguish
   camera-model freedom, residual or track weighting, conditioning and
   numerical stopping using matched evidence. Prior principal-point-only
   refinement and post-bootstrap focal expansion were insufficient; do not
   simply rerun them or fit separate knobs per object. Independent
   calibration is a scorer and diagnostic control only. Use an actual
   geometry/observability test for the claimed mechanism and label any
   in-sample reprojection as such.
2. **Own one correction through the normal entry point.** Keep it opt-in and
   guard weak support, ill-conditioned calibration and harmful updates.
   Preserve W1 flag-off behavior and artifact compatibility, including pixel
   center convention, rename invariance, no-overwrite and clean import.
   Use one frozen candidate policy for both DTU object captures, wide30 and
   dense18. Preserve all frozen W1 camera/registration/track gates and report
   per-camera residuals and end-to-end timings. Include scoped native Debug
   and RelWithDebInfo tests for the changed seam. If no candidate is supported,
   save the matched diagnostic and state the bottleneck.
3. **Prove any dense gain.** On each DTU set compare the baseline and candidate
   model at one frozen sweep profile and tally within-5-mm depth on shared
   sample-view identities. Label changed window or neighbor choices separately.
   Run photos-only W2 soft consistency at one common preset. Keep RGB and
   settings fixed; disclose derived scale and where it affects comparisons.
   Score using the existing independent DTU proxy,
   [coverage criteria](w2_photos_only_geometry_spec.md#acceptance-safeguards-and-report),
   and an evaluation-only camera-center Sim(3) per alignment. An improved
   camera score without better dense coverage is insufficient; report both
   scans and failures even when only one improves. No default promotion or
   release claim.

Record one report, exact commands, hashes, before/after score JSON, actual
exit markers and load-lane summaries under `runs/w1-dense-calibration/`.
Use one owned A770 job, both desktop probe lanes, immediate stop on either
lane's timeout/error/lost coverage, and drain before positive yields. Keep
reference data outside product commands, all compute local, and T034 paused.

### Guard shared principal-point refinement using RGB evidence

Vibe owns the next W1 checkpoint. Keep the existing centered-principal-point
policy as the incumbent. `--joint-calib-pp` is a development candidate:
it fails the frozen rotation gate on wide30 (**1.403°** median) and dense18
(**1.085°**), but the
[DTU photos-only soft runs](../../runs/w1-dense-calibration-soft/REPORT.md)
reach **95.1%/95.4%** recall@5 and **6.33/4.85 mm** p90. The recall headroom
is only 0.1/0.4 percentage points. Neither lower training reprojection error
nor this two-object gain justifies promotion.

1. **Establish a discriminating image-only signal offline first.** Reuse the
   fixed-graph solver and existing CV/ranking seams where they meet the
   information-flow requirements. Compare centered and free principal point
   at common initialization, gauge and observation identities. Check whether
   fit stability under track resampling, observability of the shared block, or
   genuine withheld-observation prediction can distinguish the useful update
   from the two rotation failures. Choose one supported strategy based on
   synthetic known-camera controls and freeze its decision rule before a
   cross-capture replay. Treat ambiguities as rollback. Track or edge
   observations used for scoring must be excluded from the fits being judged;
   disclose if bootstrap previously used them. Report missing predictions on
   a fixed denominator. Do not select by rig errors, dataset identity,
   filename, or scene-specific thresholds; use rig errors only after selection
   to evaluate results. The four captures are development evidence.
2. **Implement only if the signal survives replay.** Wire an opt-in guarded
   candidate through `arcmesh align`, preserving the existing opt-in modes and
   flag-off behavior. Verify fail-closed behavior on weak geometry, valid
   outputs, unchanged match/registration semantics, and real renamed-image
   invariance. Use the same candidate policy and original W1 gates on all
   four captures. No production policy should depend on external reference
   inputs. If no qualifying signal emerges, save the negative evidence and
   state what support is missing before changing the solver.
3. If a credible guard passes W1, use its actual outputs to repeat the soft
   preset on both DTU scans under the existing W2 gates, using the
   [same protocol](w2_photos_only_geometry_spec.md#test-joint-principal-point-calibration-with-the-frozen-soft-preset).
   Do not promote defaults or claim release readiness from these captures.

Use `D:/ARCMesh-w1-pp-guard/` for new run outputs, build trees if necessary,
and probes (`-RunRoot`); the repository volume `E:` is nearly full. Keep a
small report with exact evidence and replay paths in the repository when
space permits. Preserve all prior evidence and artifacts. One local A770
worker under both probe lanes; stop on either timeout, error or loss of
coverage. T034 stays paused.

**Supervisor review of the first guard replay.** The offline guard in
`tools/dense_calib_ablation.cpp` passes the shared `points` into a mutating
bundle adjustment while copying only `images`. Fold 1's baseline therefore
uses the original cameras with points fitted in fold 0's candidate gauge.
The centered model also skips the train-fold refit entirely. The reported
rejections cannot establish whether a symmetric guard discriminates.

Vibe should correct the offline harness before drawing a conclusion. Start
each fold and each arm from a fresh copy of the same incumbent. Both arms
must fit the same observations and enable the same optimization freedoms
apart from the shared principal point. Define the training subset exactly
and report train/evaluation counts and per-track constraints. Score on
identical observations with the same missing-prediction penalty, and prove
fold-order invariance before replaying. If using refitted structure, ensure
each scored point has sufficient independent training observations in the
fold. The previous +20 px offset on a real model is a perturbation
sanity check; use genuinely synthetic observable and weak geometry
before interpreting the replay. Use the original four accepted baseline
models and preserve `D:/ARCMesh-w1-pp-guard/` evidence. Save corrected outputs
separately. Do not equate this post-bootstrap test with independence from
the whole pipeline. Return the corrected decision and implications before
any product change.

**Matched replay result and next gate.** The offline repair in
`D:/ARCMesh-w1-pp-guard-v2/REPORT.md` accepted scan1 and scan6, and rolled
back on wide30 and dense18. The supervisor verified the four model triplets
byte for byte against the accepted baseline and recomputed all decisions
from the raw JSON. This establishes a candidate signal on development
data. The rejecting fold clears zero by only 0.00078 px (wide30) and
0.00224 px (dense18); 41–65% of evaluated observations in the real folds
had insufficient training support. Earlier unmatched results are invalid.

Own a bounded stability check and, only if supported, an opt-in CLI
integration. Freeze the original split and rule; check a small, predeclared
set of disjoint seeds and modest input perturbations as sensitivity tests.
Do not choose a seed or threshold by known outcomes. Record train support
by distinct registered view, capped and supported-only errors, finite
prediction and solve-failure counts, and fold timing. An invalid fit, empty
or uninformative support, or ambiguous score must never accept. The
offline prototype can accept a failed centered fit because it substitutes
the residual cap; correct that before treating a decision as eligible.

If the evidence remains credible, make the CLI guard compare the actual
centered incumbent and opt-in free-principal-point refinement from
matched state; document how the full-data export corresponds to the
guarded fit. Keep fold-order recomputation in tests rather than routinely
doubling production compute. On rollback verify byte-identical exports to
the original incumbent. On acceptance run frozen W1 and DTU W2 soft gates
as above. Use one global policy, real content-keyed rename invariance and
existing test seams. Record runtime overhead. If the check is unstable,
return the sensitivity evidence without wiring it in. Even a development
pass does not justify promotion until distinct captures are locked and
evaluated. Save new evidence under `D:/ARCMesh-w1-pp-guard-cli/`.

**Integrated development result.** The supervisor verified that the
experimental `--joint-calib-pp --joint-calib-pp-guard` CLI policy selected
byte-identical passing centered outputs for wide30 and dense18, and
byte-identical principal-point outputs for the two DTU scans. The guarded
DTU meshes match the independently rescored soft meshes byte for byte
(95.10%/95.43% recall; 6.33/4.85 mm p90), with clean two-lane probe evidence.
See `D:/ARCMesh-w1-pp-guard-cli/REPORT.md` for replay and timing. Both
alternate audit seeds accepted the problematic free-principal-point choice
on wide30 and dense18. The primary split is a development result with
demonstrated sensitivity, not a basis for promotion. The offline audit
JSONL path labels contain unescaped Windows backslashes; the supervisor
normalized path separators for parsing without editing the raw records.
