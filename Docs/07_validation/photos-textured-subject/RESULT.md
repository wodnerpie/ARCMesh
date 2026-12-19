# RESULT — reliable textured-background subject reconstruction

## Verdict

**Joint qualification failed: do not promote the candidate `photos-v4` behavior.
Keep the shipped `photos-v2` workflow as the default and preserve the candidate as the
explicit experimental opt-in `photos --experimental-subject-isolation`.**

On the frozen unseen confirmation (fresh seeds 24001–24052, one attempt per arm and
capture, no retries or tuning), the candidate qualified clean c1 and textured-background
drift egg c3 every unchanged gate, completeness, audit and surface-detail clause, and
refused all three negatives with no published mesh. The core textured-background cushion
**c2** aligned 36/36, produced a rejected diagnostic that even passed the frozen gate and
detail diagnostics, but its fused preserve mesh had **8 non-manifold edges > the frozen
limit of 4** and was correctly refused at `surface-quality` (retained under
`rejected-run/`, no `run/` published). Pre-registered criterion 1 required all positives
to qualify, so the release verdict is to keep v2 and keep the promising candidate
experimental.

## Root failure mechanism established

The shipped v2 command fails camera-fixed textured-background captures because
screen-static background matches have zero image-space parallax and cannot seed two-view
geometry, while the subject has sparse raw SIFT support. The experimental v3 fixes were
insufficient because its adaptive contrast trigger used whole-image raw keypoint support
(dominated by the backdrop), and `cv::SIFT` applies its `nfeatures` cap over the whole
image before filtering by a detection mask. On fresh development e1 with a high-contrast
backdrop, v3-style flags registered 0/36 (219,876 raw background matches, 0 verified
pairs, `feature_contrast_applied=false`, 49 subject tracks/19 views, 0 selected pairs).

## Candidate engineering (preserved experimental; not promoted)

- `src/sfm/background_separation.{h,cpp}`: RGB-only temporal separation of a
  camera-fixed static backdrop from a moving subject. Per-channel linear-light
  exposure/white-balance gains are estimated from the mode of the log-ratio histogram
  against the temporal median, refined on first-pass static pixels, and applied for
  feature extraction only (source pixels in the handoff are unchanged). A per-pixel
  temporal colour mode (tolerance 2 sRGB8, at least `max(4, 20% views)` matching views),
  combined with temporal dispersion, 3x3/5x5 morphology, largest-component retention and
  enclosed-hole filling, produces per-view foreground masks. With no substantial static
  layer (world-fixed room) it reports `detected=false` and keeps the ordinary path.
  Images are combined only by order-independent statistics; gain/mask order invariance is
  unit-tested.
- `src/sfm/features.h`, `features.cpp`, `extract_opencv.cpp`: optional detection mask.
  Masked-out pixels are replaced by the foreground mean grayscale level before
  Gaussian/CLAHE/SIFT so the keypoint cap is spent on the subject; the native extractor
  refuses a mask rather than ignoring it.
- `src/app/align.cpp`: opt-in `--background-isolation`; adaptive masked local-contrast
  extraction with foreground raw-support trigger `< 500` keypoints/image (the legacy
  whole-image 250 trigger is unchanged when isolation is inactive); diagnostics in
  `background_isolation`; publishes a copied subject handoff with per-view dilated
  foreground masks when isolation applied, otherwise the existing hull handoff.
- `src/sfm/subject_handoff.{h,cpp}`: optional foreground-mask handoff with manifest
  `mask_source`; fail-closed on missing/mismatched/empty masks. Existing hull path
  unchanged.
- `src/app/photos.cpp`: default path restored to byte-for-byte **photos-v2** contract
  (align args, policy fields, dense inputs, strict `surface-quality-v1` staging and
  publication). `--experimental-subject-isolation` selects `photos-v4`: same v2 dense
  flags including `keep_largest_component=false`, plus masked alignment flags
  (`--subject-mode auto --feature-contrast --background-isolation
  --subject-handoff-if-selected --two-view-min-inliers 12 --pnp-min-inliers 8`), dense
  input from the published handoff model/images only, and fail-closed
  `subject-isolation` refusal before dense when no handoff was published.
- Native regressions: new `arcmesh_background_separation` (drift gains, static mask,
  order invariance, moving background not suppressed, too-few/mismatched inputs,
  dilation, masked SIFT budget and off-mask rejection, native refusal) and extended
  `arcmesh_subject_handoff` (foreground-mask happy path/margin/manifest and
  count/size/empty fail-closed). Shipped `tools/photos_workflow_acceptance.py` remains
  photos-v2 acceptance.
- `src/app/main.cpp`: help documents `--experimental-subject-isolation` as
  experimental/unqualified.

## Fresh confirmation outcomes (all attempts, seeds 24001–24052)

| scene | arm | outcome | align / envelope | frozen gate + detail | exported object |
|---|---|---|---|---|---|
| c1 clean sphere | A1 candidate photos-v4 | **qualified** | 36/36, 1,075.6 s; envelope pass | all gate clauses; sym 0.0105/0.0224, 1 comp, vol +0.14%, tex MAE 0.0294, recall 0.999; detail corr 0.812, amp 0.902, contrast 0.964 | published; 14,254 tris, 1 comp, boundary 22, non-manifold 0; welded GLB boundary 22/non-manifold 0; `inferredFaces=0`, `metric=false`; rendered gap 0.53% |
| c2 cushion screen backdrop | A1 candidate photos-v4 | **refused `surface-quality`** | 36/36, 1,032.3 s; envelope pass | rejected diagnostic passed frozen gate/detail (sym 0.0127/0.0285, vol +0.41%, tex MAE 0.0455, recall 0.999, detail corr 0.524) but **audit non-manifold 8 > 4** | no `run/`; rejected-run retained: 4 comps, largest 0.972, boundary 5, non-manifold 8, 13,053 tris; rendered gap 0% |
| c3 egg screen backdrop + drift | A1 candidate photos-v4 | **qualified** | 36/36, 975.5 s; envelope pass | all gate clauses; sym 0.0101/0.0210, 1 comp, vol +0.08%, tex MAE 0.0428, recall 0.998; detail corr 0.673, amp 0.970, contrast 0.980 | published; 11,261 tris, 1 comp, boundary 7, non-manifold 0; welded boundary 7/non-manifold 0; `inferredFaces=0`, `metric=false`; rendered gap 0% |
| n1 near-flat screen backdrop | A1 candidate photos-v4 | refused `align` | 78.5 s, no verified pair | no mesh | no `run/mesh.ply`, no `run/model.glb` |
| n2 pastel screen backdrop | A1 candidate photos-v4 | refused `align` | 17.1 s, no verified pair | no mesh | no `run/mesh.ply`, no `run/model.glb` |
| n3 world-room bumpy | A1 candidate photos-v4 | refused `subject-isolation` | 253.3 s, no handoff | no dense run | no `run/` or `run-candidate/` |
| c1 clean sphere | A0 shipped v2 comparator | qualified (comparator) | 985.4 s | all gate clauses; sym 0.0105/0.0217, vol +0.36%, tex MAE 0.0311, recall 0.999; detail corr 0.749 | published 13,655 tris, 1 comp, boundary 11, non-manifold 0; gap 0.43% |
| c2 cushion screen backdrop | A0 shipped v2 comparator | refused `align` | 44.1 s, no verified pair | no mesh | no `run/` |
| c3 egg screen backdrop + drift | A0 shipped v2 comparator | refused `capture-envelope` | 453.4 s, covering 179.75° > 35° | no mesh | no `run/` |

Pre-registered criteria (`confirm/summary.json`):

| criterion | result |
|---|---|
| 1. c1, c2, c3 A1 qualify frozen gate + audit + detail | **NOT met** — c1 and c3 pass every clause; c2 refused at `surface-quality` (non-manifold 8 > 4) |
| 2. n1, n2, n3 A1 refuse with no published mesh and named stage | **met** — all three refused, no `run/mesh.ply` or `run/model.glb`; n3 no dense directory |
| 3. A0 comparator + clean preservation | **met** — v2 c1 publishes and passes all gate clauses; v2 c2/c3 refuse (no qualify), candidate c1 matches clean gate/detail and is ~9% slower in this attempt |
| 4. full native `ctest -LE gpu` | **met** — 41/41 on frozen candidate build (`logs/ctest-full.log`, 1,371.43 s); final v2 build also 41/41 (`logs/ctest-final.log`, 1,283.87 s) |
| 5. accounting and visual evidence | **met** — all 37 pins verified at freeze/evaluation time, 228 capture/vault files hash-bound, 9 arm provenance rows, evaluation after `arms-complete.json`, assessments/renders/contact sheet under `confirm/` |

Note: in `confirm/summary.json` the criterion booleans are authoritative; the nested
`scenes` entries under criterion 2 display the photos report's own `ok=false` key (the
refusal itself is correct and `pass=true`).

## Development evidence (all attempts accounted)

Fresh dev root `D:/ARCMesh/photos-textured-subject-20261215-v1/` contains specs for
d/e/f/g/h/i/j/k series (seeds 22101–22851), generated captures `dev/`, and all runs under
`dev-runs/`. Early ring d/e captures used 3×12 elevations ±25/0 and were refused by the
frozen envelope's polar covering radius even when aligned; they remain accounted
align-stage attempts and were not used for qualification. Full-workflow dev uses 36-view
Fibonacci captures.

- Shipped v2 baseline dev outcomes: d1-d8/e1-e6 refused at `align` (0-31/36) or
  `capture-envelope`; k1 cushion screen backdrop refused `align` (no verified pair);
  k0 clean sphere published and passed all gate clauses (sym 0.0104/0.0222, tex MAE
  0.0336, detail corr 0.691, 14 boundary edges, 1,015.8 s).
- Candidate dev successes: k0 clean (sym 0.0102/0.0218, tex MAE 0.0296, detail corr
  0.832, boundary 9), k1 cushion (sym 0.0098/0.0211, tex MAE 0.0420, detail corr 0.550,
  boundary 0; final binary recheck boundary 3/non-manifold 4, detail corr 0.472),
  k3 egg + drift (sym 0.0103/0.0221, tex MAE 0.0400, detail corr 0.726, boundary 3,
  non-manifold 2).
- Candidate dev refusals: k4 near-flat and k5 pastel refused `align`; f8 world-room
  aligned 36/36 then refused `subject-isolation` in 779 s with no dense run.
- Unqualified dev boundaries (not claimed): hash-cell/high-frequency noise scenes
  f/g/h/i/j exposed focal ambiguity and surface-quality rejections (g0 boundary 368, j0
  520, g2 118, j1 111; all rejected under `rejected-run/`); soft-texture f2 published
  geometry/texture gate but failed surface-detail diagnostics (corr 0.04-0.07 due
  shading-dominated low-contrast albedo); k2 bands-background cushion registered 18/36
  and refused `align`.

## Exported object identity, geometry and texture

Published c1 and c3 independently show the object, not background: symmetric Chamfer
mean/p95 0.0105/0.0224 and 0.0101/0.0210 (limits 0.05/0.10), one component, largest
fraction 1.0, volume error +0.14%/+0.08% (limit 7%), textured recall 0.999/0.998 (limit
0.40), colour MAE 0.0294/0.0428 (limit 0.20), and surface-detail correlation
0.812/0.673, amplitude ratio 0.902/0.970, luminance contrast ratio 0.964/0.980
(non-gate thresholds 0.25/0.30/0.50). Flat-mean texture diagnostics
(`flat_mean_texture_mae` 0.185/0.192, flat recall would be far below textured recall)
confirm the detail is not a constant fill. Independent GLB parse finds one primitive
with POSITION/NORMAL/TEXCOORD_0 and base-colour texture material, `inferredFaces=0`,
`metric=false`; welded GLB topology matches the audit boundary counts (c1 22/0, c3 7/0).
Renders are under `confirm/render/` including `contact-sheet-confirmation.png`.

## Reproducibility and evidence note

Evidence root `D:/ARCMesh/photos-textured-subject-20261215-v1/`. Pins in
`confirm/freeze.json`: candidate exe hash at freeze
`85adc3ae48ae39b24a04497fd93afd6d4af68ba6569013c8ee545840f779d9d7` (recorded in every A1
provenance row), shipped v2 comparator
`8931c47df0aa2f5841be18db6e2d78d811e18eb2dc55912ce57f77328b1f1bc9`, gate
`Docs/07_validation/photos-surface-envelope/gate.json`, frozen source copies under
`confirm/source/`, 228 generated capture/vault files under `confirm/gen/` bound by
`confirm/SHA256SUMS.captures` and `confirm/freeze-manifest.json`. Evaluation outputs are
under `confirm/eval/`, assessments under `confirm/assessment/`, renders/contact sheet
under `confirm/render/`.

After the release decision, the build tree's `arcmesh.exe` was rebuilt to restore the v2
default (`final/bin/arcmesh.exe`, SHA-256
`2b454794b0ef3ca32e221d5f9d30a62b36a3d765d3c46462892972fbd5f1d167`), so the frozen
candidate binary path no longer holds the original bytes; the linker also produces
different PE hashes across relinks of the same source. The candidate source is preserved
in `confirm/source/` and a rebuilt experimental candidate binary is at
`experimental-candidate/bin/arcmesh.exe` (SHA-256
`9fddb80961a28f0a29d29b5e71b974f2aeedc79920de252c9b5303a828df3b77`). Re-running
`freeze_confirm.py` now will flag that single overwritten binary path; the freeze was
verified before confirmation, and all capture hashes, provenance rows, evaluations,
renders and the summary remain intact and are not retried or re-scored.

## Experimental usage and limits (unqualified)

`arcmesh photos --images <dir> --output <fresh-dir> --device cpu --json
--experimental-subject-isolation` runs photos-v4 and reports `policy=photos-v4`; without
the flag, `photos` is the shipped v2. The candidate is **not qualified** for promotion:
- c2 failed one strict completeness clause (non-manifold edges 8 > 4); the deterministic
  mechanism is a strict audit refusal of a fused surface, not a missing subject mesh.
- Clean performance is comparable (candidate c1 0.0105/0.0224, MAE 0.0294 vs v2
  0.0105/0.0217, MAE 0.0311; runtime 1,075.6 s vs 985.4 s) and the baseline gap on
  textured backgrounds is measured (v2 c2/c3 refused, candidate qualified c3 and aligned
  c2 36/36), but promotion requires all pre-registered positives.
- Working resolution remains 160 px from `--scale 0.5`; exports remain uncalibrated
  (`metric=false`), preserve-policy, `inferredFaces=0`.
- World-fixed moving backgrounds are not solved by the static-background separator; the
  candidate fails closed at `subject-isolation` rather than publishing room geometry.
