# Next-capture release path (successor, disabled by default)

Status: **implemented and rehearsed; no real capture is admitted or executed.**
The historical Martine `surgery_scissors` path in
`tools/real_benchmark_release.py` remains read-only as evidence. This successor
path does not read the historical release root, W5, the scissors payload or any
candidate pin that does not exist. Historical plans and result documents keep
their sealed schemas and bytes; only new plans are prepared with the current
parser and with the ordered CPU-camera admission described below.

## What the successor path accepts

`tools/next_capture_release.py` consumes one sealed intake JSON plus its
bundle. The intake is sealed with `intake_sha256` and binds:

| Field | Requirement |
|---|---|
| `identity` | exact registry-eligible `dataset`, `scene`, `kind`, `license` |
| `admission` | relative admission record, its file hash and `record_sha256` |
| `frames` | 24..64 unique frame names in exact order, per-frame bytes/SHA-256, list hash |
| `input` | inference root containing only `images/`, `frames.json` and `align.json` |
| `evaluation` | evaluation-only `reference-cameras.json` and full-truth `truth.ply` |
| `input/evaluation` tree hashes | immutable split identity |
| `profile` | absolute path, profile ID and SHA-256 |
| `runner` / `parser` / `launcher` / `cpu_executor` | exact `real_benchmark_release.py`, `next_capture_release.py`, `win_job.py` and `cpu_stage_executor.py` paths plus SHA-256 |
| `supervisor` | lease name, receipt schema and timeout |
| `camera_gates` | fixed project policy: 5 mm centre RMS, 10% focal, 80 px principal point, 2° rotation p90, and `registered_images_min` equal to the frame count |
| `surface_gates` | fixed `tau_mm=5.0`, reference-CPU F@5, recall 0.95, p90 10 mm, both arms |

The intake identity must agree with a fresh `dataset_admission.verify_record`
against the named registry. Capture intakes require `kind=real_measured`;
rehearsal intakes must not claim `real_measured`.

The camera gates are fixed project constants for both intakes, not a value the
profile and intake may negotiate. A profile and intake that agree on a relaxed
500 mm centre gate are refused.

For a real capture, the successor path also mandates the canonical
`Global\ARCMeshW4MonitoredJobLease`, the approved
`arcmesh-supervisor-launch-v1` receipt schema, the 1800 s native worker ceiling
(outer envelope at most 2160 s), zero error/timeout health limits,
`require_assigned_before_resume`, `require_owned_zero`,
`require_benchmark_disabled`, and the fixed `idle/load/recovery` phases with
`ui/graphics` lanes. A rehearsal fixture may not use the canonical real lease.
Capture profiles must pin the approved `arcmesh_supervisor_launch.exe`,
`run_desktop_probe.ps1`, `arcmesh.exe` and `arcmesh_desktop_probe.exe`, bind the
desktop probe beside the native CLI, place OpenCV on the declared runtime PATH
prefix and keep the oneAPI DLLs in an approved oneAPI tree.

The plan is checked against the tools actually used: the native phases must
invoke the pinned supervisor with the pinned monitor and build directory, the
CPU phases must invoke the pinned `cpu_stage_executor` with the sealed profile,
and the post-score Preserve/Blender commands must use the pinned launchers.

CPU stage argv is also checked for RGB-only policy. Options that fix focal,
principal point, intrinsics or calibration, or that point at evaluation data,
are refused. Ordinary auto-derived choices such as
`--ImageReader.camera_model OPENCV` and `--ImageReader.single_camera 1` remain
allowed.

## CPU RGB-only capture screen (preflight refusal only)

`prepare` seals a `capture_screen` policy in the plan. Before any attempt claim,
`preflight` runs `tools/capture_screen.py` in-process on the exact frozen
`input/images` frame list:

- bounded to 64 images, 1000 SIFT features per image, 640 px long side, all
  unordered pairs (2016 at 64 views) and 300 s elapsed;
- CPU SIFT + the native-reference ratio (0.80) and mutual-best rule;
- bounded 2D homography/fundamental RANSAC pair consistency, connected-support,
  overlap and second-consistent-model ambiguity evidence;
- no COLMAP, native mapper, camera solve, intrinsics, pose, triangulation,
  3D point, mesh, dense readiness, evaluation mask/camera/truth, GPU or
  algorithm feedback.

The decision is `matchable`, `refuse` (`texture_poor`,
`insufficient_overlap` or `ambiguous`) or `abstain` (`inconclusive`). A gate is
only passed or failed with a relative margin of at least 0.25; a value inside
that band makes the screen abstain instead of guessing. `preflight` accepts
only `matchable`; a refusal or abstention blocks the plan before the claim.
A `matchable` decision adds no relaxation to the camera, native, surface or
publication gates.

The screen evidence is sealed under `evidence/capture-screen.json` and binds
the plan, intake, input tree, tool hash, policy hash, exact frame list and
per-image SHA-256. The screen is not a release phase and is not in the release
timeout hierarchy. Its elapsed time is measured and reported separately; it is
excluded from the measured one-shot claim budget, and a refused or abstained
screen creates zero claims, zero children and no run root.

### Source-scale/multiscale policy v2

`arcmesh-capture-screen-policy-v2` is an opt-in, prospectively frozen successor
to the canonical-640 policy. The v1 policy and every v1 report remain readable
and are still the default. v2 changes the sampling scale, not the numeric
texture floor:

- decode the full source frame at native scale, bounded to 3200 px long side
  and 6,000,000 pixels; never crop, mask or silently sample down;
- scale the SIFT feature budget with source area above the v1 480x360
  calibration size, capped at 4000 features and by a fixed
  `pairs * features^2` work bound;
- keep the v1 ratio/mutual matching, RANSAC, margin band, 180-keypoint texture
  floor, overlap floors and ambiguity floor;
- add a strong-edge connectivity floor (a pair needs at least 25 inliers, the
  same value as the overlap median floor, to join the connected support) and a
  fundamental-model support floor (at least 0.70 of verified pairs must prefer
  the fundamental model over a homography);
- compute the ambiguity floor on both the source scale and a canonical 640 px
  copy and take the larger second-model support;
- refuse oversized sources and mixed source image sizes fail-closed.

The v2 controls are in `tools/capture_screen_source_fixtures.py`: the same
physically projected small object at 480/960/1920 px and at several object
occupancies, a clean positive, appearance-poor, repetitive, textured
background takeover, disjoint overlap and empty magnification. The policy is
qualified only after those controls are compared with the actual normal CPU
alignment outcome; the qualification evidence is sealed in its own root.

## Why both arms use the same RGB

`prepare` compares the rendered CPU align image option, the native align
`--images` value and the native dense `--images` value. All must resolve to the
one sealed `input/images` directory. The camera reference and truth live only
under `evaluation/`; the input root may not contain masks, cameras, truth,
calibration or extra files. `workflow.validate_split` and the dense gate are
also re-applied.

## Execution lifecycle

```
prepare   -> verify every byte, plan, dispatch and gate; no child, no claim
preflight -> run/verify the sealed CPU RGB-only capture screen, then rehash
             intake/profile/tools/frames/admission/claim and dispatch
dry-run   -> render the sealed commands without starting a child
enable    -> requires --enable-real-execution and --reviewed-intake-sha256
             equal to the sealed intake hash; still creates no claim
run       -> atomically claims one attempt, then launches the existing
             ReleaseRunner through the verified win_job Windows Job adapter
verify    -> rehash the intake, plan, lock, gate, result and artifacts
```

The first child starts only after the sealed one-shot enablement, the fresh
preflight (including the capture screen), the admission verification, the
canonical claim identity check and the full dispatch validation. Deterministic
refusals therefore leave zero children and zero claims. A claim is created only
after those checks pass, and it is never deleted on failure.

The new executable order is:

```
cpu_align -> camera_cpu -> native_align -> camera_native
          -> cpu_dense_gate -> native_dense_gate -> cpu_dense -> native_dense
          -> comparison -> preserve -> blender
```

CPU camera admission therefore runs immediately after the CPU align and before
the native supervisor workload. If the CPU report fails the unchanged camera
gate, the run refuses with `camera_admission_failed` before `native_align`, and
zero native or dense work starts.

## Reused mechanics (not reimplemented)

- `ReleaseRunner.execute` for phase order, one-shot claim, dispatch, timeout
  hierarchy, lease/owned-zero checks, camera and dense gates, truth score and
  post-score Preserve/Blender ordering.
- `win_job.run_bounded` for `CREATE_SUSPENDED -> Job Object ->
  AssignProcessToJobObject -> IsProcessInJob -> ResumeThread` and owned-zero
  proof.
- `cpu_stage_executor.py`, `camera_report.py`, `benchmark_compare.py`,
  `surface_score.py` and `profiles.validate_supervisor_receipt`.

The successor path replaces only the hard-coded identity, frame count, source
package, W6 reuse and plan schema. Old plans are refused by the old reader as
well as by the successor reader; neither reader reinterprets the other schema.

## Rehearsal evidence

`tools/rehearse_next_capture.py` builds a disposable 24-view synthetic bundle
under a fresh evidence root and runs the full lifecycle non-injected. The
fixtures are harmless pinned Python/PS1 files under
`tests/tools/fixtures/next_capture/`; the 24 RGB frames are rendered by
`tools/capture_screen_fixtures.py` as a clearly matchable textured-sphere
orbit. Every stage is a real subprocess launched through `win_job`, and the CPU
stage runs through the production `cpu_stage_executor`. The camera report,
comparison gate and GLB report are production parsers.

The rehearsal checks the exact stage order, each dispatch log header against
the sealed timeout hierarchy, owned-zero receipts, exact 24/24 camera
registration, the frozen surface gate, one claim, preserve-after-score and
`verify`. It also runs deterministic negative cases:

- denied/unknown registry identity;
- valid admission with a different intake identity (scope mismatch);
- tampered intake;
- stale profile hash;
- stale pinned fixture/tool hash;
- stale runner pin;
- changed frame bytes;
- profile and intake both edited to a relaxed 500 mm camera gate;
- actual CPU argv containing a fixed `--focal`;
- changed `win_job.py` launcher pin;
- changed `cpu_stage_executor.py` pin;
- missing native RGB guard;
- tampered plan (old/new reader refusal);
- stale input before run (no claim, no child);
- capture-screen refusal on a geometrically distributed but visually
  unconnected synthetic set (no claim, no child, no run root);
- tampered capture-screen evidence (preflight refusal, no claim);
- failed CPU camera immediately after CPU align (native align, native camera
  and both dense stages not started);
- terminal CPU stage failure;
- supervisor receipt with non-zero ownership (dense not started).

Latest non-injected Windows rehearsal evidence:
`D:/ARCMesh/next-capture-rehearsal-20261210T033555Z`.

- `rehearsal-report.json` internal `report_sha256` (the canonical seal over
  the JSON payload): `4009599a6fc8edba736d076faec8034b8d61f9915f80ac8312c6463350fd194d`.
- The file-byte SHA-256 is a different value:
  `5600d1cca0460ac6dbd555d3f62b69f5f23c6fc6b855d4fd2276636869cd603c`.
  It is recorded in `rehearsal-report.sha256` beside the report.

The earlier package `D:/ARCMesh/next-capture-rehearsal-20261210T031641Z`
had internal seal `26bac41bb0ab96d944f91b69a44d9bc92d0f6ac6bf1cd09328edfcd1d3539852`
and file-byte SHA-256
`b78468554c4b69d5c73887c12a1354efede4c84a3117af9378433c6914aad547`.
The new package is distinct; its report binds the exact intake, plan, lock,
gate, phase dispatch headers, used-tool identities and negative-case refusals
used by this rehearsal.

## Exact limits

- The capture screen is bounded to 64 images, 1000 SIFT features per image,
  640 px long side, 32 MiB per image, 512 MiB total, all unordered pairs (2016
  at the 64-view bound) and 300 s elapsed. These are exact fail-closed limits:
  a larger set or a slower run is refused, never truncated silently.
- The screen is pair-level 2D evidence only. It does not infer angular camera
  coverage from RGB, solve a camera, triangulate, produce geometry, read
  evaluation data or predict dense readiness. A `matchable` decision is a
  non-refusal, not a promise that the native matcher will register every view.
- A future capture still needs its own real fixed profile with real pinned
  tools, `--max-images <N>` and `registered_images_min = N`; this work does not
  create or imagine those pins.
- The camera gates, 1800 s native worker ceiling, canonical real-capture lease,
  receipt schema and owned-zero/health contract are fixed policy. A future
  profile must satisfy them; it cannot relax them by agreeing with the intake.
- The successor path does not reuse the historical W6 supervisor
  qualification. It validates the pinned profile tools and each live supervisor
  receipt it actually receives; the first real run remains a reviewed
  enablement decision.
- No real capture, GPU, download, install, historical payload read, attempt
  claim for a real identity, commit or push was performed.
- The rehearsal's synthetic identity (`rehearsal-24/...`) cannot satisfy a real
  capture gate and is rejected as a capture intake.
