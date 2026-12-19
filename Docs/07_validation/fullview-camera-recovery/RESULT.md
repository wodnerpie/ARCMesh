# RESULT — reliable full-view camera recovery for clean well-covered objects (photos-v5)

## Verdict

**Promoted to the shipped `arcmesh photos` workflow as `photos-v5`.** On fresh, frozen,
unseen confirmation (seeds 51001–51017), the candidate registered **every view on all four
positives** and qualified the complete shipped workflow: all unchanged frozen gates,
capture envelope, `surface-quality`, actual exported GLB structure (`inferredFaces = 0`,
`metric = false`, one primitive, POSITION/NORMAL/TEXCOORD_0 + base-colour texture), and all
artifact SHA-256 bindings passed. All seven negatives refused with no published mesh.
Camera pose accuracy met the preregistered gates on every positive (median rotation
0.36–0.71°, median centre error 0.014–0.030 scene units, focal ratio 0.952–1.044). Full
native `ctest -LE gpu` on the frozen candidate build passed **41/41** (1,932.46 s).

The frozen pre-change baseline binary (`photos-v2`, same lower-level code) refused three of
the four fresh positives at `align` (c1 2/36, c2 31/36, c4 2/36) and qualified only c3
(48/48); the candidate qualified all four, including the sparse-band c1/c4 captures that
the baseline could not register fully.

Evidence root: `D:/ARCMesh/fullview-camera-recovery-20261215-v1/`. Frozen plan:
`confirm/PLAN.md` (repo copy `Docs/07_validation/fullview-camera-recovery/PLAN.md`).

## Shipped changes (working tree; uncommitted per constraints)

1. **`src/app/align.cpp`, `src/sfm/incremental.{h,cpp}`** — opt-in camera-recovery knobs,
   all default-off/legacy-preserving for plain `align`:
   - `--feature-contrast-threshold N` (default 250; new `photos` policy uses 400): raises
     the adaptive local-contrast SIFT trigger for sparse-texture captures; raw dense-noise
     scenes (>400 median keypoints) keep raw extraction unchanged.
   - `--rank-reproj`: at equal full coverage/publishability, focal-bootstrap candidates
     are ranked by fitted mean reprojection residual before the held-out/common
     tie-breaks. Prevents opportunistic short held-out tracks from selecting a wrong focal
     branch (dev sparse hash cushion: wrong 1.4 focal with 5.07° median rotation error
     replaced by true 1.1 focal with 1.12° median). New `candidateRankBetter` parameter is
     covered by unit assertions in `tests/sfm/sfm_tests.cpp`; default false keeps legacy
     ranking unchanged.
   - New JSON fields (`feature_contrast_threshold`, `rank_reproj`) are emitted only when
     non-default; default align JSON/model behavior stays byte-compatible.
2. **`src/app/photos.cpp`** — default `photos` policy becomes `photos-v5`; passes
   `--feature-contrast --feature-contrast-threshold 400 --two-view-min-inliers 12
   --pnp-min-inliers 8 --rank-reproj` alongside the existing `--auto-policy`. `photos.json`
   records actual alignment fields and the dense/surface policy remains identical to
   photos-v2 (`cloud-v1`, 128 planes, refine 8 occlusion-aware, consistency 2,
   extract min-weight 0.1, voxel-scale 1.75, debris cleanup, keep-largest false, preserve
   export, surface-quality-v1 publication). `--experimental-subject-isolation` (photos-v4)
   branch is unchanged/experimental.
3. **`src/app/main.cpp`**, **`tools/photos_workflow_acceptance.py`** — help/acceptance
   updated for photos-v5 policy fields; positive/negative workflow contract checks
   preserved and extended to assert the recovery fields. `camera_recovery_acceptance.py`
   and plain `--auto-policy` semantics are unchanged.
4. **Native regression**: `candidateRankBetter` reprojection-precedence matrix in
   `tests/sfm/sfm_tests.cpp` (lower mean residual wins despite worse held-out/common/points;
   disabled rule keeps legacy order; equal residual falls through; coverage and
   publishability still dominate).

Explicitly untouched: all frozen gates, full-view requirement, capture-envelope bounds,
publication/refusal/reuse contracts, dense fan triangulation and the closed measured
surface topology verdict (`Docs/07_validation/measured-surface-topology.md`), and all
historical evidence.

## Fresh frozen confirmation (seeds 51001–51017; frozen before capture generation)

- `confirm/freeze.json`: 38 pins (PLAN, gate, tools, 7 source copies, 11 specs,
  candidate/build binaries, OpenCV runtime) written before generation; candidate
  `candidate-arcmesh.exe` SHA-256
  `e2719acd8b8948106f87ef7097823b92cb2683ee044a953ac95698e7dd864eca`
  (equals the ctested `build/cand1/arcmesh.exe`). Baseline SHA-256
  `be3160e4c37a4d45be4b459df017684f8fe15140b8f22f7a591cf8c29020135a`.
- `confirm/capture-manifest.json` / `SHA256SUMS.captures`: 418 capture/vault files hashed;
  `confirm/arms-complete.json` verified all 15 arms' provenance/exe/image hashes before any
  vault was evaluated; one attempt per arm/capture, no retries/tuning.
- Final accounting: `confirm/handoff-validation.json`; evaluation summary
  `confirm/summary.json`; per-arm provenance `confirm/provenance/`; evaluator outputs
  `confirm/eval/`.

| scene (seed) | candidate `photos` | align | gate (sym mean / p95, vol, tex MAE, recall) | audit / welded | cameras (rot med / centre med / focal ratio) | baseline photos-v2 |
|---|---|---|---|---|---|---|
| c1 sphere bands 3×12, focal 1.10 (51001) | **qualified** 1463.9 s | 36/36 | True (0.0130 / 0.0305, +1.12%, 0.0293, 0.996) | 1 comp, bnd 7, nonman 0 | 0.454° / 0.0168 / 1.000 | refused `align` 2/36 (policy 12) |
| c2 ellipsoid noise 3×12, focal 1.05 (51002) | **qualified** 980.7 s | 36/36 | True (0.0127 / 0.0327, +0.87%, 0.0428, 0.997) | 1 comp, bnd 5, nonman 0 | 0.710° / 0.0295 / 0.952 | refused `align` 31/36 |
| c3 cushion noise 3×16, focal 1.15 (51003) | **qualified** 1829.3 s | 48/48 | True (0.0090 / 0.0202, +0.60%, 0.0341, 1.000) | 1 comp, bnd 0, nonman 0 | 0.361° / 0.0143 / 1.044 | qualified 48/48 (1525.6 s) |
| c4 bumpy bands 3×12, focal 1.08 (51004) | **qualified** 1264.6 s | 36/36 | True (0.0148 / 0.0333, +0.69%, 0.0338, 0.994) | 3 comp, largest 0.986, bnd 5, nonman 2 | 0.498° / 0.0198 / 1.019 | refused `align` 2/36 (policy 12) |

All four candidate GLBs: one primitive, POSITION/NORMAL/TEXCOORD_0, material 0,
`inferredFaces = 0`, `metric = false`, preserve policy, all five recorded artifact hashes
match; `photos.json` records `policy=photos-v5`, `feature_contrast=true`,
`feature_contrast_threshold=400`, `rank_reproj=true`, two-view 12, PnP 8 and
`truth_used=false` / unordered-RGB-only provenance.

Negatives (all candidate `photos` rc=1, no `run/` mesh or GLB):

| scene | failed_stage | reason |
|---|---|---|
| n1 low-contrast ellipsoid | align | partial 2/36 (policy 9) |
| n2 near-flat sphere | align | no verified pair (policy 2/36) |
| n3 polka ellipsoid | align | partial 2/36 (policy 5) |
| n4 box | align | partial 24/36 (full-view refusal) |
| n5 torus | align | partial 35/36 (full-view refusal) |
| n6 two-band sphere | capture-envelope | 24/24 aligned, covering 99.99° > 35° |
| n7 checker ellipsoid | align | partial 26/36 (full-view refusal) |

Preregistered criteria 1–5 all **true**: (1) four positives full-workflow qualified;
(2) pose accuracy gates met; (3) seven negatives refused without published mesh;
(4) full `ctest -LE gpu` 41/41 passed on frozen candidate build (log
`confirm/evidence/ctest-full-cand1.log`, 1,932.46 s, includes updated
`arcmesh_photos_workflow_acceptance` 1,374.60 s and unchanged
`arcmesh_camera_recovery_acceptance` 286.53 s); (5) accounting/hash pins revalidated in
`confirm/handoff-validation.json`.

## Fresh development findings (seeds 41001–42027; not used for confirmation)

- Fresh clean multi-band reproduction: candidate flags fixed baseline failures across
  noise/bands/focal factors: e1 16/36→36/36, e2 35/36 wrong focal 1.6→36/36 focal 1.0,
  e3 35/36→36/36, s6 33/36 focal 0.9→36/36 true focal, d5 wrong 1.27× focal / 4.7° median
  rotation→36/36 0.54° median with focal 1.0, d6/d9 bands 0/36→36/36 true focal; varied
  focal factors p5 (1.05), p6 (1.15), p7 (1.20) recovered within ~5% focal ratio and
  passed full `photos` workflow on dev with frozen gate usable (sym mean 0.0085–0.0142,
  vol ≤1.4%, texture MAE ≤0.040, camera rotation median 0.37–0.64°, centre rel
  0.0044–0.0063). `rank-reproj` fixed sparse hash cushion wrong-focal 1.4/5.07° to true
  1.1/1.12° median.
- Dev boundaries observed and not claimed: 3×16 egg fresh dev d4 aligned 48/48 but refused
  `capture-envelope` (35.44° > 35°); gradient-background sphere p9 recovered cameras
  36/36 but refused `surface-quality` (44 components); hash-cube egg p4 recovered
  (with octave/contrast enrichment threshold 400) but refused `surface-quality` (242
  boundary edges > 100); repeated-grid cubic/checker textures remain boundary/fail-closed
  (checker confirmation n7 partial 26/36); moving-light/exposure-drift, low-contrast and
  other prior boundaries remain refusal cases.

## Limits and precise boundary

- Synthetic 320×320 PNG, plain black background, diffuse lighting, static object,
  36/48-view three-band rigs (3×12/3×16) with varied shapes (sphere, ellipsoid, cushion,
  gentle bumpy), non-repeating noise and quantised-band textures, focal factors 1.05–1.20.
- Plain `align`/`reconstruct` defaults, thresholds and outputs remain legacy-compatible;
  photos-v4 experimental branch unchanged; uncalibrated (`metric=false`) preserve exports;
  no inferred fill; no retries on frozen confirmation. Coarse focal-candidate grid means a
  one-step focal choice can still leave up to ~5% focal error, within the frozen [0.90,1.10]
  camera gate; median centre error in scene units (object radius 1.0) and rotation gates
  are met.
- Repeated-grid cubic/hash and checker textures, non-plain backgrounds, real photos, JPEG,
  moving/strong specular lighting and under-covered rigs are outside the claimed
  qualification; failures are refusal/no-mesh where measured.

## Reproduction (frozen candidate; do not rerun consumed confirmation arms)

```
python tools/freeze_confirm.py
python tools/gen_batch.py --specs confirm/specs --gen-root confirm/gen --workers 5
python tools/make_capture_manifest.py
python tools/run_photos.py --exe confirm/evidence/bin/candidate-arcmesh.exe --jobs confirm/candidate-positive-jobs.json --out-root confirm/arms/candidate --log-root confirm/provenance/candidate --workers 3
python tools/run_photos.py --exe confirm/evidence/bin/candidate-arcmesh.exe --jobs confirm/candidate-negative-jobs.json --out-root confirm/arms/candidate --log-root confirm/provenance/candidate --workers 3
python tools/run_photos.py --exe confirm/evidence/bin/baseline-arcmesh.exe --jobs confirm/baseline-positive-jobs.json --out-root confirm/arms/baseline --log-root confirm/provenance/baseline --workers 3
python tools/mark_arms_complete.py
python tools/evaluate_confirm.py
python tools/finalize_confirm.py
ctest --test-dir build/cand1 -LE gpu --output-on-failure
```
(Use fresh output/log roots for any reproduction; consumed confirmation capture/vault trees
must not be re-run.)
