# W5 specification: prepare the locked object comparison

## Outcome

Prepare a read-only held-out object cohort and replay plan for the
[comparison protocol](../07_validation/metrics.md#object-release-comparison-against-the-local-reference).
This checkpoint stages data and verifies evaluation readiness. Do not run
either engine on the held-out RGB until the final profiles, release gates,
and binary identities have been frozen separately. W3 export work can
continue without touching these captures.

## Scope and evidence

- Read [dataset policy](../06_data/datasets.md), the
  [reference execution profile](metashape_object_baseline_spec.md), and the
  [W2 development results](../07_validation/w2_object_baseline.md#independently-scored-cpu-reference).
  Budget native Windows CPU COLMAP 4.2.1 + OpenMVS 2.4.0 as the comparator;
  no Metashape or RealityScan dependency.
- DTU scan1/scan6, both birdhouse subsets, the analytic sphere, and Chocolate
  Dragon are development cases. Treat other scans/objects already used in
  runs or training as ineligible. Identify physically distinct, independently
  scanned small objects from the staged locally accessible archives first.
  Expand beyond one dataset if a lawful scan-backed object is readily
  available. If only one dataset qualifies, retain that coverage limit.
  Do not recast scenes, views of a development object, or mesh-to-mesh
  comparisons as independent held-out objects.
- Storage Box is data only. Keep all execution local and new staged bytes
  under `D:/ARCMesh-w5-benchmark/`. The repository volume is nearly full.
  Extract only needed members; preserve archives, earlier runs and inputs.

## Deliver

1. **Freeze the capture list and input protocol.** Identify at least two
   qualifying independent scans if available. Choose captures and a common
   view/light selection rule without looking at either engine's performance.
   Record physical identity, source/version/terms, development exclusions,
   rationale, pose convention, and exact file sizes and SHA-256 for RGB and
   separated evaluation data. Keep all input sets within the native 64-photo
   cap. Keep scanner geometry, rig intrinsics/poses, masks and optional target
   views out of solver directories. Document how RGB identity and no-leakage
   checks are reproduced.
2. **Make the evaluation replayable.** Choose the independent-geometry
   scorer per source and label official vs project proxy. Verify evaluation
   coordinate conventions, metric units and applicable masks or documented
   omissions on existing development evidence. Define failure rows, texture
   evaluation only where genuinely held-out views and an alignment
   convention are available, and separate geometry and appearance. Do not
   estimate release gates from hold-out outputs or infer truth from agreement.
3. **Return a runnable plan and the remaining freeze decisions.** Pin the
   known reference versions and document native/reference commands, settings
   and expected artifacts with placeholders for the final native build and
   release tolerances. Report storage, source and tooling blockers if any, plus
   an evidence path for every selected object and a frozen manifest. No
   candidate optimization or held-out solver execution in this checkpoint.

Use lightweight offline checks on the host. Report once with exact paths;
keep T034 paused and do not touch W1–W4 implementation or the user's sketch.

## Readiness follow-up: prove the evaluation replay on development data

The [cohort](w5_object_benchmark_checkpoint.md) is staged. The supervisor
rehashed all 94 entries and checked the three RGB-only folders against the
12-view manifest. Keep that manifest and all cohort inputs unchanged.
Do not invoke either engine on the cohort yet.

The staged plan has two concrete replay issues: its reference scorer command
omits camera alignment and would evaluate a unitless mesh as if it were in
the rig's millimeter frame; its ARC Mesh example omits `align` and treats
DTU camera position numbers as export image IDs. Vibe owns a development-only
rehearsal and corrected replay:

- Reuse the verified rectified DTU calibration conversion. Generate the
  evaluation-only camera TXT with exact photo names and a separate empty
  point list; verify each pose and projection convention against the pinned
  calibration. Score both engines via one camera-center Sim(3) per model.
  Supply a deterministic reference-component choice and use the registered
  model in the exported mesh frame. If required minimum support or frame
  verification fails, emit a failure row instead of an identity score.
- Provide PowerShell commands that actually invoke the pinned binaries,
  produce both sparse models from RGB, and use the exported view IDs
  (or all registered views). Pin the existing reference profile including
  thread counts, versions and hashes. Verify the scorer and scorecard on
  existing DTU scan1/scan6 outputs or a bounded CPU development replay; do
  not run GPU work. Cover no registration, partial registration and missing
  mesh explicitly. Avoid an undefined “censored-heavy” criterion.
- Keep geometry readiness separate from texture/export acceptance. State
  what is needed to score independent held-out appearance and whether the
  qualified reference can be textured under the pinned settings. Record a
  proposed decision table for final profiles, tolerances and failures, with
  a development rationale. Leave release gates and native binary identity
  unlocked until the real export path and final settings are verified.

Preserve the staged plan as history if replacing it. Use a fresh D: evidence
directory, no source changes beyond evaluation tooling and documentation,
and report exact replay and evidence, plus any remaining blockers.

## Readiness follow-up: qualify reference texturing on development data

The Dragon reference produced textured output, but the existing DTU
reference runs stopped after meshing. The DeepSeek reference operator owns
the texture-only development replay on DTU scan1 and scan6, using the
existing COLMAP + OpenMVS CPU artifacts and the pinned Dragon texturing
profile. Keep original dense files unchanged. Verify textured material
and image payloads, unsimplified geometry identity or any changes, texture
coverage statistics where available, and camera and mesh frame continuity.
Record exact settings, version/hash, phase time, output and failure logs.
Work CLI-first, under fresh D: directories. No held-out scans or images,
GPU, foreground app use, installation, or release claims.

Use the results to establish whether the same CPU reference profile can
supply appearance artifacts for W5. A texture-only replay does not
establish held-out image fidelity. That still needs frozen target RGB and
a common calibrated evaluation render.

## Readiness follow-up: rehearse an appearance comparison

The [development reference artifacts](w5_object_benchmark_checkpoint.md)
have OpenMVS face-corner UVs and one external sRGB PNG per scanned object.
Vibe owns a development-only appearance rehearsal using one of these
DTU objects and a real native ARC Mesh textured export of the same RGB
capture. Prefer existing development artifacts. If additional native
texture output is needed, use CPU over existing native geometry with
provenance and explicitly retain any profile difference. Coordinate with
W4; its owner needs the workbench, not the appearance scripts.

1. Choose one or more calibrated light-3 targets that did not enter the
   alignment, dense geometry or bake of either arm. Use distinct rig
   positions from the actual source lists. Stage only development target
   bytes, verify original member/pose identity and freeze masks, scale and
   color policy before looking at render metrics. Use a scanner-derived
   mask if justified; do not score unrelated background or let an engine
   pick its own denominator. Report full independent-mask coverage,
   joint-support photometric error and missing pixels separately.
2. Verify texture-coordinate orientation and color with a known asymmetric
   fixture. Render both meshes with the same calibrated projection, each
   transformed by the single existing camera-center Sim(3), with no
   optimizations based on target images. Compute PSNR/SSIM with the same
   convention and finite samples; report preview sampling or topology
   effects rather than inventing comparable detail.
3. If matching inputs, texture outputs, or evaluation targets cannot be
   established, deliver the tested rendering/metrics seam and a precise
   blocker rather than a misleading appearance comparison. Document
   exactly what must be frozen before appearance can count in W5.

All work is offline evaluation or CPU development work under
`D:/ARCMesh-w5-appearance-dev/`. Leave the W5 cohort untouched and keep
calibration and target photos away from solver input folders. No product
edits, W3/W4 changes, or release claim.

## Geometry release preflight — candidate only

The supervisor rehashed all 36 RGB files against the unchanged cohort
manifest (`456d0aeb48de16ab52bd10870dbad726d17c38ed5e08db23829d8422d0cd6057`),
with exactly 12 files and no extra files in each solver folder. The DTU
scorer's Sim(3) self-test and the monitor's nine health controls passed.
This preflight starts neither engine on held-out input.

- Use the W1 passing alignment profile with the **opt-in** principal-point
  guard and A770 matching. The common flags are `--device gpu --extractor
  opencv --verifier opencv --pnp-solver opencv --deferred-triangulation
  --joint-calib --rank-common --focal-list 0.9,1.2,2.0 --joint-calib-pp
  --joint-calib-pp-guard --max-images 64 --json`. Require all 12 exact RGB
  names before starting dense reconstruction. Do not select candidates
  using the evaluation rig.
- Use the qualified W2 soft geometry profile: `--device gpu --planes 64
  --patch 2 --min-support 1 --scale 0.25 --sources-per-view 2 --refine 8
  --consistency 2 --consistency-local-tol --consistency-soft --geometry-only
  --budget-seconds 1200 --budget-memory-mib 12288 --json`. Use all registered
  views, sparse-estimated depth ranges and automatic voxel sizing, in a
  fresh run without resume. Exclude the experimental extraction change
  unless it is separately accepted and requalified before this freeze.
- The W3 revision-3 CLI (`d3f5efe8887ff775aa59b14e8481b83f0ab507170d1fb938349121d288d27e11`)
  accepts the candidate arguments in parser-only checks. This does not
  establish replay on that build. The copied worker, OpenCV DLL, and
  sampler passed copy verification under
  `D:/ARCMesh-w5-native-preflight-candidate/candidate-20261202T100859Z/`
  (`preflight-identities.json`). Complete runtime/source provenance and
  rehearse the exact command sequence against a development capture under
  the two-lane monitor before naming the final binary. Use finite per-worker
  bounds; require the worker and sampler to finish, both load lanes to
  have sufficient coverage and zero errors/timeouts, and verified output
  status. Stop on lost coverage or a timeout/error. Run the CPU reference
  separately and retain its full stage receipts and deterministic sparse
  component choice from the readiness plan.
- Proposed geometry gate per scan: require the native F@5 mm to meet or
  exceed the reference, with native recall@5 mm ≥95% and accuracy p90
  ≤10 mm as the absolute W2 development floors. Require both arms to have
  scored rows; an absent reference does not count as a native win. Record
  failed and unattempted rows separately; no reruns, threshold changes or
  reference input to either solver. Score with one camera-center Sim(3)
  after inference and the non-official DTU proxy from the readiness plan.
  Its 60 mm censor is on completeness; accuracy follows the grid search
  termination rule. Report counts and the provided distributions on both
  arms, plus topology and timing. Appearance is separate and still lacks
  a qualified renderer and photos-only development control.

Before any scored held-out run, replace this draft with the exact launcher,
locked build/dependency identities, verified development replay artifacts,
and final failure/release decisions. One run of the geometry cohort can
answer the frozen geometry question; it cannot establish complete object
release readiness while appearance and workbench export remain open.

## Recovery after a failed development probe

The [development failure and monitor repair](w5_object_benchmark_checkpoint.md)
do not change either the responsiveness gate or the held-out protocol.
Stop the affected worker and retain the failing row. A new development
attempt may exercise a measured correction or isolate a competing
explanation; do not rerun an unchanged failing configuration until it
happens to pass. In particular, distinguish idle graphics failures,
first-use runtime/device initialization, and dispatch-time contention.
No A770 worker may start without a healthy dual-lane idle sample.
Preserve the 200 ms measurement bounds, independent coverage and
stop-on-failure behavior.

Prepare the held-out execution machinery in parallel using existing
development receipts and synthetic failure/restart tests. A released
lock needs exact worker, monitor, reference runtime, scorer, cohort and
profile identities, and an append-only record of each arm and scan.
Keep an unattempted row distinct from a failed row. Only a new
development qualification under the real monitor can unlock the
native hold-out. No use of the held-out results to change gates, pick
a different native preset, or rerun a failed capture.
