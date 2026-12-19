# W2 specification: dense geometry from native RGB-only alignment

## Outcome and ownership

Deliver independently scored object meshes from the verified native W1 photo models
through `arcmesh reconstruct --geometry-only --device gpu`. Measure what the original
RGB can support, close the largest justified quality gap, and leave one reproducible
comparison for the next export milestone. Own the native implementation, diagnostic
design, fixture replays, and one consolidated acceptance report or genuine blocker.

## Frozen inputs and starting evidence

Read [W2 object baseline](../07_validation/w2_object_baseline.md) for calibrated
controls, exact commands, proxy limitations and previously rejected experiments.
Use these native W1 model artifacts as outputs of the photo-only pipeline. Verify
hashes against the listed baseline before running, and keep the calibrated model
trees outside all native reconstruction commands.

| Object | Original RGB | Native W1 model | Calibrated W2 candidate (evaluation control) |
|---|---|---|---|
| DTU scan1 | `runs/w1-own-dtu-scan1-all12` | `runs/w1-supervisor-wait-guard-dtu1` (matches `runs/w1-supervisor-dtu12-rank-policy3g`) | `runs/w2-dtu-gref-1905`; accuracy p90 5.34 mm, recall@5 mm 98.3% |
| DTU scan6 | `data/dtu-mvs-scan6-rect-w2dev/images` | `runs/w1-supervisor-final-dtu6-gpu1` (matches `runs/w1-supervisor-dtu6-rank-policy3g`) | `runs/w2-dtu6-r3c-1925`; p90 3.60 mm, recall@5 mm 97.8% |
| Birdhouse | `runs/w1-own-wide30` | `runs/w1-supervisor-final-wide30-gpu1` (matches `runs/w1-own-align-wide30-policy3g`) | Development-only background and coverage checks; no scan truth |

W1 passes the frozen camera/track gates under one RGB-only policy on these objects.
Its bundle adjustment estimates radial distortion and exports in a dimensionless
world frame. Calibrated W2 baselines do not supply native depth or voxel priors: the previous
DTU depth bounds in mm came from the rig, and the previous metric-scoring alignment
was identity. Do not copy those bounds, calibrated poses, masks or scale into the
native dense result. `src/app/reconstruct.cpp` already has automatic depth and voxel
paths and stage checkpoints. Previously, background points widened depth ranges on
the birdhouse; stricter consistency traded away coverage and failed the wide-baseline
synthetic sphere. Keep those negative results and `--geometry-only` behaviour.

## Implementation and verification

1. **Freeze fair evaluation before comparing candidates.** Extend the offline evaluation
   seam to apply one positive-scale, orientation-preserving camera-center Sim(3) from
   the full native registered set into the DTU truth frame. Reuse the W1 scorer fit or
   verify equality to it; test a known nonidentity transform, camera matching and
   invalid/ill-conditioned cases. Transform the mesh only after inference; no mesh ICP,
   per-arm truth cropping, dropped cameras, or relabelled native scale. Keep the existing
   DTU proxy's 3,000/3,000 samples, seed 12345, 60 mm censor, Plane1/Plane6 convention
   and ObsMask omission explicit. Preserve the existing identity-mode scores.
2. **Measure and isolate the failure.** On each DTU fixture run the unmodified automatic
   native geometry path and the existing refine/consistency composition with the same
   RGB and native poses. Start with the documented `.25` working scale, 64 planes,
   patch 2, two sources and the no-override automatic depth/voxel rules; the surface
   candidate adds `--refine 8 --consistency 2 --consistency-local-tol`. Use fixed,
   comparable resolution between matched alternatives or state the effect separately.
   Record depth bounds/retained support, voxel scale after evaluation, textureless/
   occluded failures and mesh components. Compare to the calibrated reconstruction as
   an evaluation control; where needed, separate pose/scale convention, depth search,
   consistency and fusion without fitting to the scanner truth. Add a low-cost
   birdhouse check for support, fragmentation and background, clearly labelled proxy.
3. **Own the strongest correction.** Fix the demonstrated bottleneck in the normal
   RGB-only path, including any needed robust range clipping, camera convention,
   view choice or fusion change. Prefer the smallest coherent improvement over flag
   sweeps. Keep incompatible geometry and inferred fill explicit; W3's watertight/gap
   policy and appearance acceptance are separate. Verify bounded resource failure,
   empty-surface handling, resume/fingerprint semantics, and existing CPU compatibility
   in native Debug and RelWithDebInfo tests. Keep defaults unchanged unless the tested
   results support promotion.

## Acceptance, safeguards, and report

- Both native DTU objects must export a nonempty finite audited mesh with no
  reference inputs to inference. Report median and p90 accuracy, precision/recall/F@5 mm,
  completeness median, censoring, topology and timing for every arm. For a useful
  development result, target p90 ≤10 mm and recall@5 mm ≥95% on both native objects.
  When proposing a new correction, also require a lower p90 than the native automatic
  baseline on both, no more than 1 percentage point recall loss and no more than
  0.2 mm completeness-median degradation; report any missed thresholds without changing
  them. These are development targets, separate from W5 and official DTU benchmarks.
- Preserve RGB, W1 models and prior evidence. Use fresh run directories, exact commands,
  hashes, literal native exit markers, actual A770 resource/worker timings and both
  monitor summaries. Report one supported candidate or a measured blocker that shows
  where quality is lost. No claim of RealityCapture parity or W3 Blender-ready acceptance.
- Use one local A770 worker at a time under overlapping taskbar and D3D11 probes. Stop the
  worker on timeout, error or loss of either lane; drain each in-order batch before positive
  yield. No driver, desktop-protection or streaming changes. Native Windows C++20/SYCL,
  CPU references permitted, no CUDA/WSL/cloud compute, pretrained weights or runtime
  reference models. No further delegation, background shells, commits, pushes or external
   publication. Preserve W1, W3–W5 and the user's files. T034 stays paused.

## Follow-up: locate the photos-only coverage loss

Vibe owns the next W2 checkpoint end to end. Use the same frozen RGB sets,
native W1 models and scoring gates above. Read the
[independently scored COLMAP + OpenMVS results](../07_validation/w2_object_baseline.md#independently-scored-cpu-reference)
for the new controls. Both toolchains registered 12/12 on both scans. COLMAP's
camera centers are closer to the rig, but its median rotation residual is
larger; its full pipeline also uses approximately twice the linear depth-map
resolution and a different mesher. Neither the engine comparison nor the
existing rig-camera controls isolate a single cause.

1. **Build a stage-level diagnostic on existing artifacts.** Compare automatic,
   refined/consistent, and fused results using the same sample identities.
   Record visibility and support rules, excluded/ambiguous points, depth-range
   misses, near-surface hits before and after consistency, and final mesh
   coverage. Where feasible, quantify projected pixel and camera-z differences
   from the rig for the same scan points under the one established Sim(3) per
   model. Keep scanner data, rig calibration and COLMAP results in offline
   evaluation only. Disclose visibility approximations.
2. **Discriminate before changing inference.** Camera estimates are implicated
   if projected inter-view disagreement on the measured surface approaches or
   exceeds the actual consistency tolerance. Stereo sampling/search is
   implicated if coverage is already low in raw/refined maps and moves with a
   single resolution or range change at equal voxel size. Fusion/extraction
   is implicated where the observations still support the surface after
   consistency but it disappears from the mesh. Verify the highest-value
   prediction with a same-input control on both scans. Disclose coupled changes
   (including changes in selected source views or the derived voxel size).
3. **Implement one justified opt-in correction if the diagnostics support it.**
   Reuse existing inference stages and keep the frozen W1 alignment policy.
   No rig or other external reconstruction enters an inference command. Do
   not sweep thresholds or fill gaps to raise the score. Compare against both
   original native arms and the external reference, under the gates above.
   If the dominant limitation requires a W1 change or no correction clears the
   gates, report the measured blocker and preserve the best evidence.

Write a single checkpoint report and replay commands under
`runs/w2-coverage-diagnostic/` and link them from the W2 baseline. Include hashed
fixtures, settings, per-stage metrics and score JSON for both scans, changed
files and any negative run. Follow the build and one-worker dual-probe
requirements above. Keep default settings and all prior outputs intact.

### Supervisor review: verify the attribution before selecting a correction

The half-scale runs passed both desktop probes and produced evidence at nearly
identical voxel size: recall@5 mm moved from 60.6% to 58.9% on scan1 and from
73.6% to 75.8% on scan6. This one resolution change did not close the gap.
The first pass did not establish that W1 is the dominant cause.

Vibe owns a corrected, replayable offline diagnosis in a fresh directory
(`runs/w2-coverage-diagnostic-v2/`). Preserve the v1 evidence and link its
limitations from the W2 baseline. In `runs/w2-coverage-diagnostic/diagnostic.py`:

- The reported native-vs-rig pixel shift compares two projections of a point in
  the **same view**. `src/app/reconstruct.cpp` classifies consistency using
  **neighbor camera-z**, so `f·Δz/z` is not a generally valid pixel threshold.
  The reported vote proxy compares a reprojection backed by an estimated raw
  depth against the true point under the same native cameras. It includes
  stereo error and does not sample the neighbor depth map as the real vote does.
- The D2 scan starts at the top-left of a 5×5 window and treats the first valid
  depth as a hit. It does not show that the recovered depth is near the scan,
  even on nominally visible points. Match pixel scaling to the artifact
  intrinsics, and report ambiguity and near-surface support separately from
  validity. Do not infer visibility from validity.
- D4 selects its mesh samples after advancing the RNG for another sample set;
  it does not reproduce the frozen scorer sample identities. In the support
  loop `project(..., P)` also uses a stale point from a preceding loop instead
  of the current sample `Pn`. Compare the stages on actual shared identities
  and reconcile final coverage against the established independent scorer.

First prove the diagnostic on small known examples with a healthy camera,
an isolated camera perturbation, and a depth error with fixed cameras. Check
the extrapolation from sparse point-cloud visibility; treat ambiguous samples
as such. Measure camera-only inter-view effects with observations held fixed,
actual vote counts and depth discrepancies with the production vote semantics,
and per-sample support loss after fusion. Compare neighboring depths and
tolerances in the same frame and units. Separate the calibrated automatic
controls from the earlier calibrated refined controls; calibration, voxel and
depth-range policy differ from the photos-only arms. If a cause cannot be
isolated, report what the evidence can and cannot distinguish, then specify
the smallest discriminating follow-up. No new GPU experiment is needed for
this correction; do not touch W1 or production defaults in this checkpoint.

### Controlled camera and depth search experiment

Vibe owns a CPU-only evaluation of what causes the early depth-support gap.
Use one local offline harness around the existing native sweep cost, or reuse
an existing evaluation seam that runs the same implementation. Keep the rig
and scan data out of `arcmesh align`, `arcmesh reconstruct`, and product
configuration. Use a fresh `runs/w2-camera-depth-control/` for the
predeclared experiment, artifact hashes, results, commands and report.

1. Freeze identical RGB, view and neighbor identities, evaluation pixels,
   plane count, depth hypotheses in a common metric gauge, scale, support,
   and scorer denominator across arms. Use the existing native photos-only
   depth intervals mapped by the evaluation Sim(3), not scan geometry, to
   set the common search windows. Count and disclose misses outside the
   window and missing predictions. Derive visibility from independent
   scan evidence, label its uncertainty, and do not tune against it.
2. Cross native/rig extrinsics with native/rig intrinsics. Bring both camera
   sets into one gauge. Apply the same gauge conversion to every native
   arm; a global Sim(3) applied to native cameras is only a coordinate
   change and is not the rig extrinsics arm. Verify that with a known
   geometry case, and check that changing one camera's relative pose
   changes a measurable prediction. Keep production defaults and W1
   outputs intact. Isolate ROI results as such.
3. Measure paired depth error and within-5-mm support on shared sample
   identities, with coverage and local timing on both DTU objects, adding a
   controlled search-window arm only if misses indicate it matters.
   Report when factors interact or results differ across objects. Recommend
   a single next native correction only if a measured result supports it.
   Do not assume the mesh-level correction or release acceptance follows
   from a depth-only result. Keep T034 paused.

### Test joint principal-point calibration with the frozen soft preset

The [W1 principal-point experiment](../../runs/w1-dense-calibration/REPORT.md)
registered both DTU photo sets and raised automatic-mesh recall@5 from
82.1% to 99.2% and 88.8% to 98.7%. Accuracy p90 worsened to 82.9 and 63.1 mm.
Both wide30 and dense18 failed their frozen rotation gate with the same
opt-in flag. The native outputs are development evidence only.

Vibe owns the remaining W2 check: run the existing
`--refine 8 --consistency 2 --consistency-local-tol --consistency-soft` arm
on `runs/w1-dense-calibration/align-scan1-pp` and `align-scan6-pp` in fresh
directories. Use the same image sets and frozen scale 0.25, 64 planes, patch
radius 2, min-support 1 and two sources. Compare with
`runs/w2p-dtu1-soft-1533` and `runs/w2p-dtu6-soft-1535`; verify their model and
configuration. Use the same automatic depth-window and voxel policy first.
Record per-view search and source changes and the voxel size in the evaluation
frame. If a substantial voxel disparity obscures the result, add a separate
matched-voxel diagnostic with a clear rationale; do not make a truth-scale
override part of the photos-only acceptance arm.

Score both candidates using the frozen DTU proxy, compare all four soft-arm
rows as well as the automatic arms, and report which original gates pass.
Use one monitored A770 worker, with stop-on-loss and both probe summaries.
Save a standalone report, scorer JSON, artifact hashes and exact replay
commands in `runs/w1-dense-calibration-soft/`. No changes to W1/W2 code,
rankings or defaults; T034 stays paused. A DTU gain cannot override the
wide30/dense18 regression. If a candidate helps, identify what the two
comparisons establish separately: benefit for dense reconstruction versus
whether a capture-neutral alignment guard is worth pursuing.

### Diagnose raw mesh topology for object export

The [W3 export trials](../../runs/w3-object-export/FOLLOWUP4.md) correctly
refuse real development meshes with non-manifold edges. Diagnose where the
invalid topology arises using existing CPU-read artifacts, independently of
the W3 exporter. Use the full 12-view DTU pp-soft meshes under
`D:/ARCMesh-w2-w1pp-soft/` (both automatic and matched-voxel runs),
the frozen dense8 example, and the same-photo Dragon arms. Keep every
source mesh immutable.

1. Audit raw and welded topology, with the weld convention explicit. Report
   invalid/duplicate/degenerate faces, edge incidence, vertex-link failures,
   components, area and confidence distributions. Identify measurable
   differences between automatic and soft arms. Do not count simple loops
   on a branching boundary graph.
2. Locate a reproducible extraction/fusion defect or characterize what is
   actually missing in the observed geometry. Use local neighborhoods or a
   compact synthetic field case before proposing a correction. If testing
   cleanup offline, distinguish removing unsupported pieces from filling
   or moving measured surface. Quantify the geometric consequence under
   the unchanged W2 scores on both DTU dev sets; do not introduce a
   heuristic based on truth or tune on the locked W5 cohort.
3. Return a decision-ready report and exact replay under
   `D:/ARCMesh-w2-topology/`, with either a small justified next change or
   the evidence that a different extraction policy is needed. This is a
   CPU-only diagnostic; no production edits, GUI, A770, or W3 path changes.
   Keep T034 paused.

### Fix shared-face chords at extraction

The [topology diagnosis](D:/ARCMesh-w2-topology/REPORT.md) traced one
four-face edge on each full DTU pp-soft mesh to two neighboring TSDF cells:
both cells insert the same internal fan chord on their shared face, each
with two incident triangles. The supervisor checked the trace and verified
that pure reindexing keeps the geometric scores and recreates the defects
on exact-position weld. Pinched vertices, open coverage, and component
fragmentation are separate issues.

Vibe owns a topology-preserving correction in the native extraction
module. Reproduce the two-cell case through `extractSurface` before the
fix, pinning the actual corner samples/weights or an equivalent compact
fixture. Retain the deterministic contour arcs chosen on shared faces.
Triangulate the resulting cell loop without non-contour diagonals lying
in a shared cell face. An ownership rule that merely suppresses duplicate
triangles can leave holes or change face incidence; do not use it as a
substitute for a valid patch. For loops that cannot be triangulated with
valid diagonals, justify and test a bounded cell-interior construction
or an explicit failure. Do not mask the defect by duplicating coincident
vertices. Preserve confidence and orientation conventions, supported
space policy, determinism and memory limits.

Use the frozen fields for matched CPU extraction before/after. Recheck
both source cells and straddling block boundaries; include the analytic
controls, finite normals, raw and welded topology, and fixed DTU mesh
scores on both scans. Report remaining defects; reducing four-face edges
does not certify closure or improve unobserved coverage by itself.
Prototype in an opt-in seam if the geometry may change materially, keep
flag-off outputs, and version the affected stage if a candidate is
compiled into the normal pipeline. Do not touch W3/W4 modules or W5 test
data. Use fresh `D:/ARCMesh-w2-extract-fix/` paths, local CPU only, and keep
T034 paused.

**Measured prototype and next gate.** The opt-in CPU prototype
(`D:/ARCMesh-w2-extract-fix/REPORT.md`) removed all four-face edges in the
two frozen pp-soft meshes (8→0 and 4→0) with unchanged boundary counts.
Recall@5 stayed 95.1%/95.4%; p90 was 6.36/4.68 mm. The option currently
prefers legal diagonals but emits an unchecked same-face diagonal if a
greedy choice runs out (18/22 fallback clips on the two fields). It
does not yet implement the literal no-shared-face-diagonal guarantee.

Vibe owns one bounded follow-up in the evaluation seam. Use exhaustive
bounded triangulation search or interval dynamic programming on the
maximum 12-crossing loop to distinguish a greedy dead end from a genuinely
infeasible loop. Compare with the real fallback cells first. Ensure shared
contour arcs and independent loop boundaries are preserved; never publish
an unchecked forbidden diagonal in the guarded arm. If a legal diagonal
partition does not exist, prove a bounded valid cell-interior fallback on
the actual case or fail the experimental extraction with a precise count
and geometry reason. Check that replacement triangles stay finite,
nondegenerate and nonoverlapping on the fixture. Re-run both frozen fields,
scores, and analytic controls on any candidate. Keep the existing default
and earlier evidence. Do not change W3/W4 wiring or W5 test inputs.

**Strict gate result.** Complete interval search identified four genuinely
infeasible loops on scan1 and ten on scan6. The supervisor independently
enumerated every triangulation of six captured loop orders (132 or 429
per loop); none obeyed the shared-face rule. Strict extraction returned
exit 1 for both full fields with cell/edge telemetry and no new PLY. The
non-strict experiment still emits fallback faces in those cells; its
PLYs have zero four-face edges, unchanged boundary counts, and p90
6.41/4.73 mm at recall@5 of 95.1%/95.4%. This leaves the experiment out of
the production and W5 candidate profiles. Evidence:
`D:/ARCMesh-w2-extract-fix/strict/REPORT.md`.
