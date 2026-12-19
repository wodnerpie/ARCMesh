# RESULT — photos-only reliability under realistic capture variation

## Verdict

**Joint qualification failed. Do not promote `photos-v3`.** The shipped
command retains photos-v2 reconstruction and adds staged surface admission.
See [the publication review](PUBLICATION.md) for final-build checks and limits.
The remainder describes the frozen experimental binary, which tested:

1. adaptive local-contrast SIFT preconditioning (`--feature-contrast`) when
   the raw extractor's capture median is sparse (<250 keypoints/image),
   bounded to 2000 keypoints/image;
2. measured lower two-view/PnP support floors used only by `photos`
   (`--two-view-min-inliers 12 --pnp-min-inliers 8`; all geometric/reprojection
   gates unchanged);
3. automatic subject-layer isolation (`--subject-mode auto`) with an
   RGB-derived subject handoff for the dense stage when a dominant textured
   background plane competes with the object, plus `--extract-keep-largest`
   (observed largest connected component retained; no inferred fill);
4. a fail-closed **`surface-quality`** refusal in `photos` when the fused
   preserve mesh (staged at `run-candidate/`) fails the frozen completeness
   clauses carried forward from prior validation: components ≤20, largest
   component face fraction ≥0.90, boundary edges ≤100, non-manifold edges ≤4.
   A rejected surface is retained under `rejected-run/`, never published at
   `run/`; `photos.json` records `surface_quality` and returns non-zero.

Plain `align`/`reconstruct` defaults, the camera-recovery auto policy,
reuse/adopt semantics, `--export-policy preserve`, `inferredFaces = 0`,
`metric = false`, and the unchanged frozen gate are preserved. `--voxel-scale`,
`--feature-contrast`, `--two-view-min-inliers`, `--pnp-min-inliers`,
`--subject-handoff-if-selected`, and `--extract-keep-largest` are opt-in;
the experimental binary bundled them into `photos`.

On the fresh frozen confirmation (seeds 9801–9834, one attempt per arm and
capture, no retries/tuning):

- **c1 clean control qualified every unchanged gate clause, completeness
  clause and new surface-detail clause**: 36/36 registered, sym mean/p95
  0.0121/0.0295, 1 component, volume +0.7%, texture MAE 0.0385, textured
  recall 0.998, 0 boundary edges, 0 non-manifold, `inferredFaces = 0`,
  detail correlation 0.424 / amplitude ratio 0.548 / luminance contrast
  ratio 0.916, rendered enclosed-gap fraction 0% in all 3 views (paired
  legacy-dense A0: 1,312 boundary edges, 5.92% gap, volume −5.6%).
- **c2 textured-background positive was refused at `align`** (0 verified
  pairs first run, policy 4/36; no mesh). The adaptive preconditioner was
  not applied because whole-image raw SIFT support was dominated by the
  textured background (raw median ≥250), while subject-only support was
  insufficient (153 tracks, 30 selected pairs, 0 verified first-run pairs).
  This positive was not retried or tuned on.
- **All four boundary/refusal scenes refused with no `run/mesh.ply` or
  `run/model.glb`**: n1 moving-light/exposure-drift cushion at
  `surface-quality` (36/36 aligned; staged mesh 630 boundary edges, 20
  non-manifold, 1 component after keep-largest; rejected diagnostic fails
  the frozen gate: sym 0.135/0.452, volume −53.9%, texture recall 0.160,
  max rendered gap 9.79%), n2 world-room bumpy at `capture-envelope`
  (36/36 aligned, covering radius 35.64° > 35°), n3 low-contrast ellipsoid
  at `align` (2/36; policy 6/36), n4 near-flat sphere at `align` (0 verified
  pairs first run; policy 2/36).
- **39/39 `ctest -LE gpu` passed** on the frozen build (`logs/ctest-full.log`,
  1,955.43 s), including `arcmesh_marching_cubes` (new keep-largest
  regression), `arcmesh_reconstruct_reuse`, `arcmesh_sfm`,
  `arcmesh_camera_recovery_acceptance` (288.61 s, plain align default
  unchanged, explicit arm bypass) and `arcmesh_photos_workflow_acceptance`
  (1,395.44 s, updated photos-v3 policy and surface-quality policy fields).
- **Accounting passed**: all freeze pins (plan, gate, binary, 11 tools, 12
  source copies, 6 specs) and all 228 generated capture/vault files match
  their SHA-256 manifest; every attempt carries provenance with
  `truth_used=false`, `inference_input` unordered RGB only, matching binary
  hash `d3c3d3630f48d77fda6343a5ce2c46617337126dc0fb49b00ecd88fcd0127839`,
  and model/artifact hashes.

**Release decision:** c1 compared against legacy dense settings on the
candidate's own alignment, not an end-to-end photos-v2 arm. It cannot
establish a gain over photos-v2. **Do not claim** fresh-confirmed textured
background subject handoff (c2 refused; only fresh *development* d3 sphere
qualified), and do not claim reconstruction under moving specular lighting
(n1 refused). The frozen pre-registered criterion requiring both positives
c1 and c2 to qualify was **not** met.

## Candidate production and tool changes (frozen experiment)

- `src/sfm/extract_opencv.cpp`, `src/sfm/features.h`,
  `src/sfm/features.cpp`: opt-in `FeatureOptions.localContrast` (Gaussian
  σ=0.8 + CLAHE clip 16, 6×6 tile before cv::SIFT); native extractor refuses
  the option instead of silently ignoring it.
- `src/app/align.cpp`: opt-in `--feature-contrast` (adaptive: extract raw
  first; apply normalized extraction to the capture only when raw keypoint
  median <250, cap 2000, contrast threshold 0.01; record
  `feature_contrast_applied`), `--two-view-min-inliers N` (default 24),
  `--pnp-min-inliers N` (default 12), `--subject-handoff-if-selected`
  (publishes handoff only when a subject was selected; `--subject-handoff`
  requiring a subject is unchanged). JSON records all applied fields.
- `src/app/photos.cpp`: `photos-v3` passes the new opt-in flags alongside
  `--auto-policy --subject-mode auto`; uses the inferred RGB subject handoff
  model/images for dense reconstruction only when published by alignment
  (`subject_handoff_used`, `masks_used=false` remains: no reference/input
  mask is read); reconstructs into `run-candidate/`; checks `audit.json`
  completeness clauses and publishes `run/` only on pass, else retains
  `rejected-run/` and returns non-zero at `surface-quality`; `photos.json`
  records policy, provenance, `surface_quality`, reconstruct fields and
  artifact hashes.
- `src/geometry/component_support.h/.cpp`: `DebrisCleanupOptions.keepLargestOnly`
  opt-in removal of every non-largest connected component (largest kept
  unchanged; removed geometry recorded, no inferred fill).
- `src/app/reconstruct.cpp`: opt-in `--extract-keep-largest`, bound into the
  extract fingerprint, recorded in `extract-debris.json` (`keep_largest_only`)
  and output detail; existing debris rule/default path unchanged.
- `src/app/main.cpp`: help text for the new flags and photos-v3 contract.
- `tests/geometry/marching_cubes_tests.cpp`: regression proving default
  debris keeps a material separate part while `keepLargestOnly` removes it
  and yields one component with removed-only vertices dropped.
- `tools/photos_workflow_acceptance.py`: checks photos-v3 policy fields,
  keep-largest field, alignment/subject/feature-contrast fields and
  `surface_quality.passed`.
- `Docs/05_surface/photos_cpu_workflow.md`, this directory's `PLAN.md`
  (frozen pre-registration) and `RESULT.md`.
- Evidence tools under `D:/ARCMesh/photos-realism-20261215-v1/tools/`:
  `gen_realistic.py` (fresh variation generator: moving/studio/headlight
  lights, specular, exposure/WB/vignette sensor response, JPEG/noise/blur,
  irregular angles, off-centre framing, camera-fixed textured and world-room
  backgrounds, polka-repeat; strictly separated capture/vault trees),
  extended `eval_only.py` (unchanged frozen gate plus non-gate surface-detail
  and flat-colour false-success diagnostics), `assess_export.py`,
  `render_glb_views.py`, contact-sheet/freeze/runner/summary scripts.

## Fresh development results (seeds 9701–9709; before confirmation)

All captures were generated fresh; inference saw only unordered RGB images.
Baseline `photos-v2` alignment screening (36 views, 320 px except d4 480×360)
and `photos-v3` development outcomes:

| dev | variation | baseline photos-v2 align | photos-v3 outcome |
|---|---|---|---|
| d0 | clean control sphere | 20/36 at `align` (refused) | **qualified**: 36/36, envelope 34.90°/30.60°, gate sym 0.0127/0.0314, 1 comp, vol +1.3%, tex MAE 0.0376/recall 0.997, boundary 30, gap n/a, all clauses true |
| d1 | moving key light, specular, exposure/WB drift, vignette, gradient bg, irregular angles | 0 verified pairs (refused) | 36/36 registered (feature contrast applied), surface rejected at `surface-quality`: 22 comps, largest 0.851, 625 boundary, 20 non-manifold; rejected-run gate sym 0.0986/0.261, vol −48.3%, texture recall 0.297 |
| d2 | low-contrast pastel matte ellipsoid | 0 verified pairs (refused) | refused `align` (first 0, policy 2); policy diagnostic verified 58 pairs/27 points but growth stalled at 2 views |
| d3 | camera-fixed textured backdrop sphere | 30/36 at `align` (refused) | **qualified** after subject handoff + keep-largest + surface-quality: 36/36, envelope 34.41°/30.54°, sym 0.0110/0.0258, 1 comp, vol +1.2%, tex MAE 0.0425/recall 0.998, boundary 0, non-manifold 2, all clauses true |
| d4 | JPEG q76 + noise + soft blur + 4:3 + off-centre framing | 0 verified pairs (refused) | refused `align` (policy 5/36); explicit diagnostic 36 verified pairs/5 views stalled growth |
| d5 | world-fixed textured room/table bumpy sphere | 36/36 align, envelope 34.74° passes (dense not run) | aligned 36/36, dense mesh rejected at `surface-quality`: 8 comps (pre-keep-largest), largest 0.576, 989 boundary; largest-only diagnostic still fails gate (boundary 925, sym 0.361/1.299, recall 0.227) |
| d6 | egg, low-contrast warm matte texture, two-light studio, exposure/WB drift | 0 verified pairs (refused) | refused `align` (first 0, policy 2) |
| d7 | repeated polka-dot pattern ellipsoid | 0 verified pairs (refused) | refused `align` (first 0, policy 5) |
| d8 | near-flat matte sphere (negative) | 0 verified pairs (refused) | refused `align` (first 0, policy 2) |

Development d3 used a sphere with raw SIFT support ≥250/image, so the adaptive
preconditioner was skipped and subject-mode raw tracks isolated the object;
confirmation c2 had abundant background support, so the trigger was off.
This does not prove that enabling it would recover c2. No confirmation data were used
to tune or retry it.

Rejected during development: random-noise fill of handoff-masked background
made d3 worse (36 components, largest 0.50) and was reverted to the constant
fill; `--consistency 1` on d1 did not fix geometry (sym 0.103, boundary 629);
`--global-init` on d0 stopped at `align`; explicit OpenCV PnP / subject mode
alone on d0 did not recover the missing top band; low-contrast pastel d2/d6
and polka d7 verify pairs under the measured floors but cannot form
consistent multi-view tracks for PnP growth (pairwise tracks disconnect).

## Frozen confirmation outcomes (all attempts)

| scene | arm | outcome | align / envelope | frozen gate / diagnostic | exported object |
|---|---|---|---|---|---|
| c1 sphere clean | A1 | **qualified** | 36/36, 34.49°/30.42°, 844.3 s | usable True; sym 0.0121/0.0295, 1 comp, vol +0.7%, tex MAE 0.0385, recall 0.998; detail corr 0.424, amp 0.548, contrast 0.916 | GLB 690,264 B, 1 primitive, inferred 0, audit/welded boundary 0, non-manifold 0, black samples 0.025%, gap 0% in 3 views, all 5 hashes match |
| c1 | A0 legacy-dense comparator | published (comparator) | same inferred A1 model, 329.9 s | usable True; sym 0.0111/0.0259, 3 comps, largest 0.995, vol −5.6%, tex MAE 0.0432, recall 0.992 | GLB 1,502,156 B, inferred 0, audit/welded boundary 1,312, gap 5.92%/2.44%/1.84% (max 5.92%) |
| c2 screen-bg cushion | A1 | refused `align`: no image pair passed geometric verification | first 0/36, policy 4/36, 16.4 s; feature_contrast_applied false, subject_selected (153 tracks, 30 selected pairs) | no mesh | no `run/mesh.ply`, no GLB |
| n1 moving-light cushion | A1 | refused `surface-quality` | 36/36, 32.78°/32.06°, 1,904.2 s; feature contrast applied; 1 comp, largest 1.0, boundary 630, non-manifold 20, 20,422 tris | rejected diagnostic: usable False; sym 0.1353/0.4519, vol −53.9%, tex MAE 0.2112, recall 0.160; detail corr −0.004, amp 2.137 | no `run/` mesh; rejected-run GLB 1,608,760 B retained, boundary 630, max rendered gap 9.79% |
| n2 world-room bumpy | A1 | refused `capture-envelope`: covering radius 35.64° > 35° | 36/36, NN 29.78°, 429.8 s; feature contrast skipped, single_scene | no mesh | no `run/mesh.ply`, no GLB |
| n3 low-contrast ellipsoid | A1 | refused `align`: partial 2/36 | first 2/36, policy 6/36, 110.7 s; feature contrast applied | no mesh | no `run/mesh.ply`, no GLB |
| n4 near-flat sphere | A1 | refused `align`: no image pair passed geometric verification | first 0/36, policy 2/36, 24.0 s; feature contrast applied | no mesh | no `run/mesh.ply`, no GLB |

Pre-registered criteria evaluation (`confirm/summary.json`):

| criterion | result |
|---|---|
| 1. c1 and c2 A1 qualify every unchanged gate + completeness + detail clause | **NOT met** — c1 passes every clause; c2 refused at `align` (no mesh) |
| 2. n1/n2 fail-closed refusal with no published mesh; rejected surface retained when `surface-quality` | **met** — n1 `surface-quality` with rejected-run retained; n2 `capture-envelope` |
| 3. n3/n4 boundary refusal with no mesh | **met** — both `align`, no mesh |
| 4. A0 paired comparator, preserved behavior, full `ctest -LE gpu` | **met** — A0 assessed/rendered; 39/39 CTest passed |
| 5. Hash-bound accounting and visual evidence | **met** — all freeze/capture hashes verified; provenance/argv/timings/log/artifact hashes present; renders/contact sheets stored |

## False-success distinction (measured, not inferred)

The unchanged frozen colour gate can be passed by a constant-mean texture on
these procedural objects: for c1 the mean-colour baseline has MAE 0.1124
(limit 0.20) and flat-colour textured recall 0.943 (limit 0.40). The added
non-gate surface-detail diagnostics distinguish real detail: c1 A1 yields
luminance contrast ratio 0.916, local detail correlation 0.424 and amplitude
ratio 0.548; a constant fill has ratio 0, amplitude 0 and correlation 0.
For n1 the rejected diagnostic surface has contrast ratio 1.54 and amplitude
ratio 2.14 but correlation −0.004 (detail is inconsistent shading/surface,
not the true albedo detail), and it fails the frozen gate on six clauses.
For development d5, largest-component retention alone is not enough (boundary 925 >
100) so the completeness refusal still fires. Thus an exit code 0 alone is
not treated as an accurate result: published outputs must pass the unchanged
frozen gate plus completeness/detail diagnostics, and `photos` itself
refuses incomplete surfaces before publishing `run/`.

## Visual evidence (`confirm/render/`)

- `contact-sheet-c1-paired.png`: input c1 photo, exported c1 A1 GLB from 3
  canonical CPU Blender views (closed sphere, 0% gap), and paired A0
  legacy-dense GLB views showing the open slit (5.92% max gap) and a
  transparent-pass view.
- `contact-sheet-boundaries.png`: input photos for c2/n1/n2/n3/n4 and the
  rejected-diagnostic n1 surface retained under `rejected-run/` from 3 views
  (fragmented shell around the cushion; not published).
- Individual `*-view{1,2,3}.png` and `*-transparent-view{1,2,3}.png` renders
  for c1-A1, c1-A0 and n1-A1-rejected; Blender 5.2 headless CPU logs in
  `confirm/render/*-blender.log`; enclosed-gap measurements in
  `confirm/assessment/c1-A1-rendered.json`, `c1-A0-rendered.json`,
  `n1-A1-rejected-diagnostic-rendered.json`.

## Experimental limits (candidate only)

- **Confirmed positive:** the clean 320 px sphere c1 qualifies
  with 0 gaps and strong detail; the photos workflow refuses incomplete fused
  surfaces instead of publishing them.
- **Confirmed fail-closed boundaries:** moving specular key light + exposure
  and white-balance drift (n1) → `surface-quality`; low-contrast matte pastel
  texture (n3) → `align`; nearly untextured surface (n4) → `align`; world-room
  background (n2) can register all views but can fall outside the strict
  35° covering-radius envelope (35.64° measured).
- **Not confirmed / do not claim:** textured camera-fixed background subject
  handoff on fresh confirmation (c2 refused at `align` because whole-image
  raw keypoint density masked sparse subject support and only 4/36 policy
  views registered); general lighting/exposure normalization (n1 surface is
  refused, not reconstructed); JPEG/noise/soft-blur 4:3 off-centre captures
  (d4 refused); repeated polka-dot patterns (d7 refused). These require a
  new pre-registered confirmation on fresh unseen captures before being
  claimed.
- Working resolution remains 160 px from scale 0.5 on 320 px sources; exports
  remain uncalibrated (`metric = false`), preserve-policy, `inferredFaces = 0`.
  `photos` runtime on this CPU was 14–32 min per 36-view 320 px capture
  (n1 longest at 31.7 min including dense rejection); c2/n3/n4 refusals are
  fast (16–111 s).

## Historical commands (consumed; do not rerun)

Evidence root: `D:/ARCMesh/photos-realism-20261215-v1/`.

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "C:\Program Files (x86)\Intel\oneAPI\2026.1\oneapi-vars.bat"
cmake --build D:\ARCMesh\photos-realism-20261215-v1\build --parallel 8
python D:\ARCMesh\photos-realism-20261215-v1\tools\run_env.py ctest ^
  --test-dir D:\ARCMesh\photos-realism-20261215-v1\build -LE gpu --output-on-failure
python D:\ARCMesh\photos-realism-20261215-v1\tools\make_freeze.py
python D:\ARCMesh\photos-realism-20261215-v1\tools\freeze_confirm.py ^
  --specs D:\ARCMesh\photos-realism-20261215-v1\confirm-specs ^
  --out <fresh-confirm-gen> ^
  --freeze D:\ARCMesh\photos-realism-20261215-v1\confirm\freeze.json ^
  --manifest <fresh-manifest.json> ^
  --generator D:\ARCMesh\photos-realism-20261215-v1\tools\gen_realistic.py
python D:\ARCMesh\photos-realism-20261215-v1\tools\run_photos_batch.py ^
  --exe D:\ARCMesh\photos-realism-20261215-v1\build\arcmesh.exe ^
  --gen-root <fresh-confirm-gen> --out-root <fresh-runs> ^
  --tags c1-A1=c1-clean-sphere-9801 c2-A1=c2-screenbg-cushion-9802 ^
    n1-A1=n1-light-cushion-9831 n2-A1=n2-worldroom-bumpy-9832 ^
    n3-A1=n3-lowtexture-ellipsoid-9833 n4-A1=n4-nearflat-sphere-9834 ^
  --workers 4 --timeout 5100
python D:\ARCMesh\photos-realism-20261215-v1\tools\eval_only.py ^
  --truth <scene>\vault\truth.json --run <run>\photos\run ^
  --model <run>\photos\model --out <eval.json> ^
  --gate E:\AI\ARCMesh\Docs\07_validation\photos-surface-envelope\gate.json
python D:\ARCMesh\photos-realism-20261215-v1\tools\summarize_confirm.py
```

Confirmation captures are consumed (one attempt per arm/capture); never re-run
arms on them. `confirm/freeze.json`, `confirm/freeze-manifest.json`,
`confirm/SHA256SUMS.captures`, `confirm/summary.json`, `confirm/eval/`,
`confirm/assessment/`, `confirm/render/`, `logs/ctest-full.log` and
`SHA256SUMS.lf` bind the evidence.
