# RESULT — photos-only surface completeness beyond near-spheres

## Verdict

**The shipped `photos-v2` dense policy reduces visible gaps and boundary edges
on actual exported objects across sphere, flattened/rotated ellipsoid,
superellipsoid-cushion, egg and gentle-bumpy shapes while every qualified
confirmation capture passes every clause of the unchanged frozen gate with 0
inferred faces.** The pre-registered confirmation criterion requiring all six
fresh positive captures to qualify was **not** met: four of six qualified
(c1, c2, c3, c5) and two were refused before publishing a mesh — c4 egg at
`capture-envelope` (covering radius 35.21° > 35° after 48/48 views registered)
and c6 axis-aligned ellipsoid at `align` (partial 35/36 views). No retry or
tuning was performed on confirmation. All four fresh negative captures (box,
torus, two-band sphere, strongly flattened ellipsoid) were refused at `align`
or `capture-envelope` with no mesh published.

On the four qualified fresh positives, boundary edges dropped from the paired
legacy-dense arm's 993 / 3 / 35 / 1,248 to **15 / 0 / 0 / 0**, and the rendered
single-sided CPU transparent-pass enclosed background (visible gap) fraction
dropped from 4.06% / 0.007% / 0.20% / 4.72% to **0.012% / 0% / 0% / 0%**.
Every exported GLB is `preserve` with `inferredFaces = 0`, `metric = false`,
one primitive with POSITION/NORMAL/TEXCOORD_0 and a base-colour texture, and
all `photos.json` artifact hashes match the published bytes.

## Shipped changes (working tree; not committed per constraints)

1. **`photos-v2` policy** (`src/app/photos.cpp`): the explicit `photos`
   command now runs reconstruct with the existing CPU occlusion-aware refine
   plus the measured extraction/fusion values:
   `--scale 0.5 --planes 128 --refine 8 --refine-occ --consistency 2
   --depth-range cloud --extract-min-weight 0.1 --voxel-scale 1.75
   --extract-debris-cleanup --export-policy preserve`.
   `photos.json` reports `"policy":"photos-v2"`, `"refine_occ":true`,
   `"extract_min_weight":0.1`, `"voxel_scale":1.75`; export remains preserve
   with 0 inferred faces. No hole filling, watertight mode or inferred colour
   was introduced.
2. **`--voxel-scale F`** (`src/app/surface_stage.h`, `src/app/reconstruct.cpp`):
   opt-in multiplier (0.25–8, default 1.0) on the two-pixel derived voxel size.
   Default `planVoxelSize` behavior, fingerprints and `voxel.json` (no
   `derived_scale` key at 1.0) are byte-identical. The token is bound into
   consistency/fuse/extract fingerprints so a resume reruns consistency (vote
   tolerance is 2× voxel), fuse and extract while sweep/refine stay reusable.
3. **Native regression** (`tests/app/reconstruct_reuse_tests.cpp`): new
   `testVoxelScaleResume` covers derived×scale recording, resume reuse of depth
   stages, consistency/fuse/extract rerun at the changed scale, and named
   refusal of an out-of-range `--voxel-scale`.
4. **Acceptance** (`tools/photos_workflow_acceptance.py`): checks `photos-v2`
   measured policy fields (`refine_occ`, `extract_min_weight`, `voxel_scale`)
   in addition to the existing positive/negative contract.
5. **Documentation**: `Docs/05_surface/photos_cpu_workflow.md`, this directory's
   `PLAN.md` (frozen pre-registration) and `RESULT.md`.

Plain `align`/`reconstruct` defaults, camera-recovery policy, partial-publish
contract, refusal behavior, resume/adopt semantics and frozen gates are
unchanged. Only the explicit `photos` command opts into the new measured
dense policy; `--voxel-scale` is opt-in.

## Development findings (fresh synthetic seeds 9101–9501)

The copied development generator was found to evaluate local SDFs with a
transposed rotation on rotated shapes; fixed before clean dev scenes so
rendered surface and truth sample cloud agree to 1e-16. It also gains
`superellipsoid` and `egg` shapes. All clean dev scenes are 320 px, 36 or 48
views in three elevation bands, diffuse lighting, high-contrast procedural
noise texture, fresh seeds, unordered hex filenames.

The prior evaluation-side ICP (PCA multi-start only) converged to wrong poses
on near-symmetric open meshes; the frozen evaluator used here adds a
camera-centre Umeyama initialisation from the inferred model cameras and vault
cameras plus symmetric trimmed ICP refinement, with the frozen gate clauses
unchanged. This is evaluation-side similarity alignment only.

| dev | shape / rig | legacy photos-v1 dense | candidate photos-v2 dense |
|---|---|---|---|
| d0 | sphere, 3×12, seed 9101 | usable, sym 0.0109/0.0243, bnd 1014, nonman 4, vol −3.86%, tex .0428/.992 | usable, sym 0.0122/0.0292, bnd 16, nonman 0, vol +0.26%, tex .0421/.997 |
| f1 | ellipsoid (1.0,0.86,0.74), axis, 3×12, seed 9201 | usable, sym 0.0112/0.0251, bnd 686, comp 2, nonman 4, vol −2.76% | usable, sym 0.0125/0.0311, bnd 0, comp 1, nonman 0, vol +1.31% |
| g1 | flattened rotated ellipsoid (1.0,0.80,0.66, 20/35/10°), 3×16, seed 9301 | usable, sym 0.0098/0.0217, bnd 55, comp 2, nonman 2, vol −0.02% | usable, sym 0.0103/0.0266, bnd 0, comp 1, nonman 0, vol +0.67% |
| g2 | superellipsoid cushion (0.92,0.82,0.72, p 2.4, 12/20/8°), 3×16, seed 9302 | usable, sym 0.0093/0.0195, bnd 96, comp 2, vol +0.61% | usable, sym 0.0093/0.0217, bnd 0, comp 1, nonman 0, vol +0.80% |
| g3 | egg (0.88,0.95,0.90, taper 0.16, 10/15/5°), 3×16, seed 9303 | usable, sym 0.0092/0.0191, bnd 49, nonman 2, vol +0.12% | usable, sym 0.0100/0.0228, bnd 0, nonman 0, vol +0.73% |
| g4 | ellipsoid (1.0,0.84,0.70), axis, 3×12, seed 9304 | usable, sym 0.0103/0.0231, bnd 284, vol −0.28% | usable, sym 0.0121/0.0317, bnd 11, nonman 0, vol +1.69% |
| b1 | gentle bumpy sphere (0.04/0.02, 15/20/5°), 3×12, seed 9501 | usable, sym 0.0113/0.0261, bnd 925, nonman 2, vol −2.08% | usable, sym 0.0129/0.0308, bnd 13, nonman 0, vol +0.97% |

(tex = GLB colour MAE / textured recall in the frozen gate; candidate values
range MAE 0.038–0.046, recall 0.995–1.000; all candidate rows pass every
frozen gate clause and all component/largest-fraction clauses.)

Dev refusals and rejected approaches:

- Fresh dev `f2` flattened ellipsoid (1.0,0.72,0.52, 15/25/10°, 3×12, seed
  9202) registered 35/36 and was refused at `align` (one view PnP 11 inliers <
  12); `f3` superellipsoid p=2.8, 3×12 (22/36) and `f4` egg taper 0.22, 3×12
  (5/36) were also refused at `align`. Not retried.
- `--consistency-soft` (d0 bnd 4,253, vol −38%) and finer voxels (d0 0.018:
  bnd 7,793, 20 components) rejected.
- `--refine2` (second PatchMatch round) degraded the cushion; rejected.
- `--refine-normal-seed` (sweep-depth-slope PatchMatch seeding) helped one
  ellipsoid but hurt the cushion; reverted and not shipped.
- `--refine-occ` alone cut boundary edges on d0 1,014→526, f1 686→146, g1
  55→0, g3 49→0, g2 96→0; combining it with `--voxel-scale 1.75` and
  `--extract-min-weight 0.1` gave the 0–16 ranges above.

## Frozen confirmation protocol and provenance

- `confirm/freeze.json` (written before capture generation) pins SHA-256 of
  `Docs/07_validation/photos-surface-beyond-spheres/PLAN.md`, the unchanged
  prior `gate.json`, the candidate binary (`build/arcmesh.exe` sha256
  `7e4d6edac7b2a26c4ac3bf02236299c2e969b078dd0821c37038cd4ce8357e85`), the
  frozen generator/evaluator/assessor/renderer/runner/contact-sheet tools, a
  copy of the five changed/added source/test/tool files under `source/`, and
  all ten fresh specs. `freeze_confirm.py` verified every hash, generated
  `confirm/gen/<scene>/{capture/images,vault}`, and wrote
  `confirm/freeze-manifest.json` and `confirm/SHA256SUMS.captures`. The summary
  builder re-verified all capture hashes and the binary hash against the
  freeze.
- Inference input per attempt: only `confirm/gen/<scene>/capture/images`
  (shuffled hex PNGs, no EXIF/order cues). The runner hashed all images and
  the executable before running, recorded argv/rc/timings/stdout/stderr, and
  never read a vault. Evaluation read only the vault plus finished outputs
  after all attempts finished.
- Arms / one attempt per arm/capture, no retries or tuning: A1 `photos` on
  c1–c6 and n1–n4; A0 `legacy-dense` reconstruct (old photos-v1 dense flags)
  on each c1–c6 published A1 model (read-only) into a fresh run dir. c6-A0
  therefore ran on the partial 35-view model A1 refused to use for `photos`;
  it is recorded only as comparator, not a qualification result.
- All attempted captures are tabulated in `confirm/summary.json` and
  `confirm/runs/<tag>-<arm>/provenance.json`; every A1 `photos.json` records
  `inference_input: unordered RGB images only`, `truth_used: false`,
  `reference_calibration_used: false`, `masks_used: false`,
  `fixture_metadata_used: false`.

## Confirmation outcomes (every attempt)

| scene | arm | outcome | registered / views | time |
|---|---|---|---|---|
| c1 sphere | A1 | **qualified**, gate all true | 36/36, envelope 34.25° / NN 30.11° | 1150 s |
| c2 flat ellipsoid | A1 | **qualified**, gate all true | 48/48, envelope 33.51° / NN 22.88° | 1350 s |
| c3 cushion superellipsoid | A1 | **qualified**, gate all true | 48/48, envelope 34.03° / NN 22.98° | 1534 s |
| c4 egg | A1 | refused `capture-envelope`: covering radius 35.21° > 35° | 48/48 | 940 s |
| c5 gentle bumpy | A1 | **qualified**, gate all true | 36/36, envelope 34.38° / NN 30.28° | 1047 s |
| c6 axis ellipsoid | A1 | refused `align`: partial registration 35/36 | 35/36 | 437 s |
| n1 box | A1 | refused `align`: 2/36 | 2/36 | 140 s |
| n2 torus | A1 | refused `align`: 8/36 | 8/36 | 184 s |
| n3 two-band sphere | A1 | refused `capture-envelope`: covering radius 69.18° > 35° | 24/24 | 296 s |
| n4 strong-flat ellipsoid | A1 | refused `align`: 18/36 | 18/36 | 185 s |
| c1–c6 | A0 | reconstruct published all 6 (comparator; c6 on 35-view model) | — | 597–944 s |

Frozen gate evaluation (`confirm/eval/*.json`, `confirm/summary.json`):

| scene | arm | sym mean | sym p95 | prec/rec @0.1 | comp / largest | vol rel | tex MAE | tex rec | usable |
|---|---|---|---|---|---|---|---|---|---|
| c1 | A1 | 0.0123 | 0.0298 | 1.000 / 1.000 | 1 / 1.000 | +0.99% | 0.0402 | 0.998 | **True** |
| c1 | A0 | 0.0112 | 0.0255 | 1.000 / 1.000 | 1 / 1.000 | −3.54% | 0.0426 | 0.995 | True |
| c2 | A1 | 0.0096 | 0.0245 | 0.999 / 1.000 | 1 / 1.000 | +0.68% | 0.0399 | 1.000 | **True** |
| c2 | A0 | 0.0092 | 0.0201 | 1.000 / 1.000 | 1 / 1.000 | +0.36% | 0.0384 | 0.999 | True |
| c3 | A1 | 0.0099 | 0.0240 | 1.000 / 1.000 | 1 / 1.000 | +1.00% | 0.0401 | 1.000 | **True** |
| c3 | A0 | 0.0091 | 0.0195 | 1.000 / 1.000 | 1 / 1.000 | −0.32% | 0.0397 | 1.000 | True |
| c4 | A1 | — | — | — | — | — | — | — | no mesh (refused) |
| c4 | A0 | 0.0095 | 0.0204 | 0.998 / 1.000 | 2 / 0.997 | +0.08% | 0.0410 | 1.000 | True (comparator) |
| c5 | A1 | 0.0132 | 0.0323 | 0.999 / 1.000 | 1 / 1.000 | +1.57% | 0.0429 | 0.995 | **True** |
| c5 | A0 | 0.0126 | 0.0294 | 0.999 / 1.000 | 1 / 1.000 | −6.70% | 0.0450 | 0.989 | True |
| c6 | A1 | — | — | — | — | — | — | — | no mesh (refused) |
| c6 | A0 | 0.0121 | 0.0283 | 1.000 / 1.000 | 2 / 0.997 | −4.20% | 0.0462 | 0.989 | True (comparator, 35 views) |

## Actual exported object assessment and visual evidence

`confirm/assessment/*.json` (frozen independent `assess_export.py`: GLB parse,
welded-position topology, PNG texture samples, artifact hashes, enclosed alpha
holes from the frozen single-sided Cycles CPU renders) and
`confirm/render/`:

| scene | arm | GLB bytes | primitives | inferred faces | audit bnd | welded bnd | nonman | comp | black surface samples | max enclosed-gap fraction (3 views) |
|---|---|---|---|---|---|---|---|---|---|---|
| c1 | A1 | 669,892 | 1 | 0 | 15 | 15 | 2 | 1 | 0.015% | 0.012% |
| c1 | A0 | 1,548,272 | 1 | 0 | 993 | 993 | 4 | 1 | 0.085% | 4.057% |
| c2 | A1 | 378,280 | 1 | 0 | 0 | 0 | 0 | 1 | 0.080% | 0% |
| c2 | A0 | 875,016 | 1 | 0 | 3 | 3 | 0 | 1 | 0% | 0.007% |
| c3 | A1 | 454,672 | 1 | 0 | 0 | 0 | 0 | 1 | 0.015% | 0% |
| c3 | A0 | 1,028,004 | 1 | 0 | 35 | 35 | 0 | 1 | 0.040% | 0.197% |
| c4 | A0 | 1,096,984 | 1 | 0 | 238 | 238 | 0 | 2 | 0.210% | 1.319% |
| c5 | A1 | 628,468 | 1 | 0 | 0 | 0 | 0 | 1 | 0.165% | 0% |
| c5 | A0 | 1,475,608 | 1 | 0 | 1,248 | 1,248 | 4 | 1 | 0.125% | 4.718% |
| c6 | A0 | 1,163,496 | 1 | 0 | 772 | 772 | 2 | 2 | 0.325% | 3.652% |

- Every A1 qualified GLB: one mesh/primitive with POSITION/NORMAL/TEXCOORD_0
  and base-colour texture material, `asset.extras.inferredFaces = 0`,
  `metric = false`; all five artifact hashes recorded in `photos.json`
  (mesh.ply, model.glb, audit.json, export.json, extract-debris.json) match
  the published bytes, and `photos.json` itself is hash-recorded in the arm
  provenance.
- The independent welded-position GLB topology matches `audit.json` boundary
  edges exactly for all A1/A0 exports. Candidate exports remain measured open
  shells when evidence leaves a gap (c1 15 boundary edges, 2 non-manifold
  edges); c2/c3/c5 naturally closed at the measured extraction because the
  observed depth evidence supported all boundary cells — no fill was added
  (`export.json` policy preserve, 0 inferred faces).
- `confirm/render/contact-sheet-A1.png` (4 qualified A1 GLBs × 3 canonical
  view renders), `contact-sheet-A0.png` (6 A0 comparator GLBs × 3 views) and
  `contact-sheet-paired-view1.png` (paired view1 candidate vs legacy; c4/c6
  have only A0 renders because A1 refused them). Renders are Blender 5.2
  headless CPU (`--background --factory-startup`), imported from the exported
  GLB only; the transparent pass paints backfaces transparent so visible holes
  and enclosed background become measurable.

## Pre-registered criteria evaluation

| criterion | result |
|---|---|
| 1. A1 qualifies all six fresh positives (exit 0, all views, envelope, unchanged gate all clauses, policy/provenance, GLB) | **NOT met** — c1,c2,c3,c5 qualify; c4 refused at `capture-envelope` (35.21°>35°), c6 refused at `align` (35/36) |
| 2. Gap reduction on qualified positives (boundary ≤100, welded=audit, nonman≤4, legacy>100 → A1 ≤25%, visible gap ≤1% and lower than legacy when legacy>0.5%) | **met** on c1,c2,c3,c5 (c1 15 vs 993 = 1.5%; c5 0 vs 1248; visible gaps 0.012% vs 4.06%, 0% vs 4.72%) |
| 3. Refusals preserved on n1–n4 (no mesh, stage in align/capture-envelope) | **met** (n1 2/36 align, n2 8/36 align, n3 24/24 envelope 69.18°, n4 18/36 align) |
| 4. Accounting, hashes, frozen manifest, one attempt per arm/capture | **met** (binary and capture hashes verified; no retries) |

This is an honest partial qualification of the fresh positive set: the
supported improvement is on the four qualified fresh objects and the seven
clean development scenes; the two positive refusals establish that the capture
envelope/registration boundaries still reject marginal rigs/shapes before any
mesh is published. They are not gate failures because no mesh was published.

## Native regressions

- Frozen binary SHA-256:
  `7e4d6edac7b2a26c4ac3bf02236299c2e969b078dd0821c37038cd4ce8357e85`.
- `ctest --test-dir D:/ARCMesh/photos-surface-beyond-spheres-20261214-v1/build
  -LE gpu --output-on-failure`: **39/39 passed** in 1,754.65 s
  (`logs/ctest-final-1.log`), including `arcmesh_reconstruct_reuse` (new
  `--voxel-scale` regression), `arcmesh_photos_workflow_acceptance` (1,221.22 s,
  updated `photos-v2` policy checks) and `arcmesh_camera_recovery_acceptance`
  (camera policy preserved).
- Earlier filtered/fast logs (`logs/ctest-fast-1.log`,
  `logs/ctest-photos-acceptance-1.log`, `logs/ctest-camera-recovery-1.log`)
  are preserved as development evidence; the final log is the single full run.

## Limits and precise boundary

- Measured qualified shape/rig class (fresh confirmation): sphere 3×12,
  flattened rotated ellipsoid (1.0/0.78/0.63) 3×16, superellipsoid cushion
  (p 2.35) 3×16, gentle bumpy sphere 3×12; plus dev mild/moderate/axis
  ellipsoids, superellipsoid p 2.4, egg taper 0.16–0.18, gentle bumpy.
- Refusals measured in fresh confirmation: two-band ring sphere (24/24
  registered, covering 69.18° refused); box (2/36), torus (8/36) and strongly
  flattened ellipsoid (1.0/0.68/0.47, 18/36) partial registration; egg 3×16
  rig with 35.21° covering radius refused by 0.21°; axis-aligned ellipsoid
  3×12 partial 35/36 registration. Dev also refused stronger superellipsoid
  p 2.8 (22/36), strong-flat ellipsoid 1.0/0.72/0.52 (35/36) and egg taper
  0.22 (5/36) at registration.
- Working resolution remains 160 px from scale 0.5 on 320 px sources; finer
  voxels fragment noisy depth maps, coarser `voxel-scale 1.75` trades ~0.002–
  0.004 symmetric mean error for far fewer boundary edges and improved volume.
- Exports remain uncalibrated (`metric=false`), synthetic black-background
  diffuse-light captures only; real backgrounds, JPEG, off-centre framing,
  directional lighting, texture-poor or flat-faced objects are unmeasured.
- Prior workstream confirmation/dev captures were not opened or re-judged; the
  prior reports are untouched. Development used fresh seeds 9101–9501;
  confirmation used fresh frozen seeds 9601–9654.

## Reproduction

Evidence root: `D:/ARCMesh/photos-surface-beyond-spheres-20261214-v1/`.

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "C:\Program Files (x86)\Intel\oneAPI\2026.1\oneapi-vars.bat"
cmake --build D:\ARCMesh\photos-surface-beyond-spheres-20261214-v1\build --parallel 8
ctest --test-dir D:\ARCMesh\photos-surface-beyond-spheres-20261214-v1\build -LE gpu --output-on-failure
python D:\ARCMesh\photos-surface-beyond-spheres-20261214-v1\tools\freeze_confirm.py ^
  --specs D:\ARCMesh\photos-surface-beyond-spheres-20261214-v1\confirm-specs ^
  --out <fresh-confirm-gen> --freeze D:\ARCMesh\photos-surface-beyond-spheres-20261214-v1\confirm\freeze.json ^
  --manifest <fresh-manifest.json> ^
  --generator D:\ARCMesh\photos-surface-beyond-spheres-20261214-v1\tools\gen_capture.py
python D:\ARCMesh\photos-surface-beyond-spheres-20261214-v1\tools\run_confirm_arm.py ^
  --exe D:\ARCMesh\photos-surface-beyond-spheres-20261214-v1\build\arcmesh.exe ^
  --images <scene>\capture\images --output <fresh-run> --arm photos --tag c1-A1
python D:\ARCMesh\photos-surface-beyond-spheres-20261214-v1\tools\eval_only.py ^
  --truth <scene>\vault\truth.json --run <fresh-run>\photos\run ^
  --model <fresh-run>\photos\model --out <fresh-eval.json> ^
  --gate E:\AI\ARCMesh\Docs\07_validation\photos-surface-envelope\gate.json
```

Confirmation captures are consumed (one attempt per arm/capture); never re-run
arms on them. `confirm/freeze.json`, `confirm/freeze-manifest.json`,
`confirm/SHA256SUMS.captures`, `confirm/summary.json`, `confirm/eval/`,
`confirm/assessment/`, `confirm/render/` and `SHA256SUMS.lf` bind the evidence.
