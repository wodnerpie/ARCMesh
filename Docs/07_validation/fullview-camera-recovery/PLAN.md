# Full-view camera recovery for clean well-covered objects — frozen pre-registration

Date: 2026-12-15. This plan, the fresh confirmation specs (seeds 51001–51017), the
candidate and baseline executables, the pinned generator/evaluator/assessment tools and
all production source copies are hashed in `confirm/freeze.json` **before** any
confirmation capture is generated. Confirmation captures are consumed once per arm and
capture and are never used for tuning, retries or mechanism selection.

## Scope and allowed inputs

- Fresh synthetic `gen_realistic.py` captures only (new seeds 51001–51017). No historical,
  real, consumed, closed, blind, reserved or W5 data are opened.
- Inference sees only the unordered RGB files in `<scene>/capture/images` (shuffled hex
  PNG names, no EXIF, no order cues). No reference cameras, calibration, depth/bounds,
  masks, meshes, generator metadata or voxel truth enter inference or tuning.
- Evaluation reads the separate `<scene>/vault/truth.json` and `samples.npz` only after
  all confirmation arms have finished; alignment/ICP in `eval_only.py` is evaluation-side
  only.
- CPU only, native Windows C++20 build; `ctest -LE gpu`; no pretrained weights, downloads,
  installs, deletes, commits or background shells.

## Candidate mechanism (production changes under test)

`arcmesh photos` (`photos-v5`) keeps the shipped photos dense policy, preserve export,
full-view requirement, capture-envelope gate, surface-quality refusal/publication contract,
reuse/adopt semantics and all frozen quality gates unchanged. Camera recovery changes only
the alignment sub-step:

1. `align --feature-contrast --feature-contrast-threshold 400` — adaptive local-contrast
   SIFT (Gaussian 0.8 + CLAHE 16, contrastThreshold 0.01, cap 2000) is applied when the raw
   keypoint median is below 400, giving sparse-texture objects (quantised bands/hash
   patterns) enough repeatable support; clean dense-noise scenes (>400 keypoints) keep raw
   descriptors unchanged.
2. `align --two-view-min-inliers 12 --pnp-min-inliers 8` — measured recovery support floors
   inside the explicit `photos` workflow; all geometric/sampson/cheirality gates are
   unchanged and plain `align` defaults stay 24/12.
3. `align --rank-reproj` — at equal full registration coverage, focal-bootstrap candidates
   are ranked by fitted mean reprojection residual before the held-out/common tie-breaks.
   This prevents opportunistic short held-out tracks from selecting a grossly wrong focal
   branch (observed on sparse repeated-grid texture: focal 1.4 with 5° median rotation
   error), while leaving the legacy ranking unchanged when the flag is off.
4. Plain `align`/`reconstruct` defaults remain byte-compatible legacy behavior; the opt-in
   flags and JSON fields are only recorded when non-default.

## Confirmation scenes (fresh unseen seeds, frozen before generation)

Positives (4): three elevation bands, black plain background, diffuse light, 320×320 PNG.

| id | seed | object | texture | rig | true focal factor |
|---|---|---|---|---|---|
| c1 | 51001 | sphere r=1.0 | bands_rgb (quantised regions, sparse SIFT) | 3×12 = 36 views | 1.10 |
| c2 | 51002 | rotated ellipsoid (1.0,0.85,0.72) | noise_rgb multi-octave | 3×12 = 36 views | 1.05 |
| c3 | 51003 | superellipsoid cushion p=2.4 (0.92,0.82,0.71) | noise_rgb | 3×16 = 48 views | 1.15 |
| c4 | 51004 | gentle bumpy sphere (amp 0.04/0.02) | bands_rgb | 3×12 = 36 views | 1.08 |

Negatives (7): n1 low-contrast pastel ellipsoid (gradient background), n2 near-flat matte
sphere, n3 repeated polka-dot ellipsoid, n4 box, n5 torus, n6 two-band sphere leaving
unseen caps, n7 repeated checker ellipsoid. All were generated with distinct fresh seeds
51011–51017.

## Arms (one attempt per arm/capture, no retries)

- Candidate arm A: frozen `candidate-arcmesh.exe` (`arcmesh photos --device cpu --json`)
  on c1–c4 and n1–n7.
- Baseline arm B: frozen `baseline-arcmesh.exe` (pre-change photos-v2 CLI, identical lower
  level) on c1–c4 as comparator; recorded, not used to gate candidate qualification.

## Preregistered release conditions (all must hold)

1. **Positive full shipped-workflow qualification (c1–c4)**: candidate `photos` exits 0;
   every input view registered; capture envelope passes; `surface-quality` checked and
   passed; independent unchanged frozen gate (`Docs/07_validation/photos-surface-envelope/gate.json`)
   all clauses true: symmetric mean ≤ 0.05, symmetric p95 ≤ 0.10, largest component face
   fraction ≥ 0.90, components ≤ 20, |volume relative error| ≤ 0.07, colour MAE mean ≤ 0.20,
   textured recall@0.05/colour0.20 ≥ 0.40. Exported `run/model.glb` is one primitive with
   POSITION/NORMAL/TEXCOORD_0 and base-colour texture, `inferredFaces = 0`, `metric = false`,
   preserve policy; all five artifact SHA-256 hashes in `photos.json` match published bytes;
   `photos.json` records policy `photos-v5`, recovery fields (`feature_contrast=true`,
   threshold 400, `rank_reproj=true`, two-view 12, PnP 8), and provenance
   `inference_input=unordered RGB images only`, `truth_used=false`,
   `reference_calibration_used=false`, `masks_used=false`, `fixture_metadata_used=false`.
2. **Pose accuracy (evaluation-only camera comparison vs vault truth, all c1–c4)**: every
   view registered; rotation error median ≤ 2.0°; centre error median ≤ 0.05 scene units
   (object bounding radius 1.0); focal ratio median ∈ [0.90, 1.10]. No wrong model may be
   published (a published mesh failing any task gate fails qualification; a refusal is
   recorded as refusal, not a pass for positives).
3. **Negative refusal (n1–n7)**: candidate `photos` exits non-zero for every negative with
   a named `failed_stage` in {`align`, `capture-envelope`, `surface-quality`}; no
   `run/mesh.ply`, `run/model.glb`, or published `run/` mesh exists; the refusal reason is
   recorded. n6 must not publish a mesh (envelope or align refusal allowed).
4. **Preservation and native regressions**: full `ctest -LE gpu` passes on the frozen
   candidate build, including updated `arcmesh_photos_workflow_acceptance`, unchanged
   `arcmesh_camera_recovery_acceptance`, `arcmesh_photos_publication`,
   `arcmesh_reconstruct_reuse`, `arcmesh_sfm` (new `rankByReprojection` assertions),
   marching-cubes/reconstruct topology tests preserving the closed fan-triangulation
   verdict; production dense fan extraction and closed topology decision untouched.
5. **Accounting and hash-bound evidence**: freeze pins (plan, gate, tools, source copies,
   specs, candidate/baseline binaries) verify before generation and at handoff; capture and
   vault files match `capture-manifest.json`/`SHA256SUMS.captures`; per-arm provenance
   records argv/exe SHA-256/image hashes/rc/timings/stdout/stderr; vaults opened only after
   `arms-complete.json`; immutable tested binaries kept separate from rebuilds and their
   hashes revalidated at handoff.

## Reproduction outline

```
python tools/freeze_confirm.py            # pins all files, refuses existing freeze
python tools/gen_batch.py --specs confirm/specs --gen-root confirm/gen --workers 5
python tools/make_capture_manifest.py     # capture/vault SHA-256 manifest
python tools/run_photos.py ...            # candidate arms A once each, then baseline B
python tools/mark_arms_complete.py        # verifies provenance/image hashes, writes marker
python tools/evaluate_confirm.py          # reads vaults only after marker; applies criteria
ctest --test-dir build/candidate -LE gpu --output-on-failure
```
