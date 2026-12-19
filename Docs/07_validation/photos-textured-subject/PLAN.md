# PLAN — reliable textured-background subject reconstruction from unordered RGB

## Mission

The user needs the object, not the surrounding room, reconstructed from unordered RGB
photos. Prior `photos-realism` confirmed only a clean sphere (c1); its experimental
`photos-v3` bundle registered 4/36 on the textured-background cushion c2, and the release
review restored the shipped `photos-v2` workflow with strict audit/publication checks.
This workstream owns reliable **camera-fixed textured-background subject reconstruction**
end to end: subject identity, geometry and texture on exported objects, preserved clean
performance against the actual shipped v2 binary, and demonstrated refusal of wrong or
incomplete results. Only fully qualified behavior is promoted; promising but unqualified
work stays experimental. All development is fresh synthetic under
`D:/ARCMesh/photos-textured-subject-20261215-v1/`.

## Operating constraints

- CPU only; `ctest -LE gpu`; no GPU commands or GPU-labelled tests.
- Fresh synthetic development only. No historical, real, consumed, closed, reserved or
  prior blind captures and no W5 are opened or reused.
- Inference input is only a directory of unordered RGB images. No order cues, generator
  metadata, fixture shortcuts, reference cameras, calibration, depths, bounds, masks or
  meshes enter inference or tuning; evaluation vaults are read only after all arms finish.
- Native Windows C++20 production; no pretrained weights, installs, downloads, cloud
  compute, commits, pushes, deletes or `AGENTS.md` changes.
- Frozen gate (`Docs/07_validation/photos-surface-envelope/gate.json`) and the shipped
  publication guarantees (`publication_policy=surface-quality-v1`, strict audit,
  fail-closed staging/publication, `preserve`, `inferredFaces=0`, `metric=false`,
  `keep_largest_component=false`, bounded debris cleanup) are preserved.
- No background shells, nested subagents or direct user questions.

## Root cause established on fresh development

The shipped v2 `photos` fails textured background development scenes at `align` (0/36 or
partial registration) or `capture-envelope`; its clean control still qualifies. The
experimental v3 mechanism is insufficient for the core case because:

1. The adaptive local-contrast trigger measured raw SIFT support over the **whole image**.
   A high-contrast camera-fixed backdrop supplied hundreds of raw keypoints per view, so
   the trigger stayed off while the subject had sparse raw support. Even when the
   OpenCV extractor is given a foreground detection mask, `cv::SIFT` ranks keypoints and
   applies its `nfeatures` cap over the whole image **before** filtering by mask: the
   backdrop consumed the budget and left ~200-500 masked subject keypoints instead of
   ~1000+ when masked-out pixels are replaced by the foreground mean level before
   blur/CLAHE/SIFT.
2. Screen-static background matches have zero image-space parallax and are degenerate for
   two-view geometry; when residual backdrop pixels remain inside a union foreground
   mask they create a dominant plane and starve subject tracks/pairs.
3. Subject-motion handoff publishes a convex hull only when a dominant plane is selected;
   a static-background capture with a compact subject alone falls back to single-scene and
   would pass the original textured images to dense matching.

## Candidate production changes (opt-in flags; candidate `photos-v4`)

- `src/sfm/background_separation.{h,cpp}`: RGB-only temporal analysis of the unordered
  image set. Per-channel linear-light exposure/white-balance gain is estimated from the
  mode of the log-ratio histogram against the temporal median, refined on first-pass
  static pixels, and applied for feature extraction only. Per-pixel temporal colour mode
  (within tolerance 2 sRGB8, at least max(4, 20% of views)) identifies background-coloured
  pixels per view; static dispersion, morphology, largest-component retention and hole
  filling produce per-view foreground masks. No substantial static layer -> not detected
  and the ordinary path is kept. Exact order-independence tests cover masks and gains.
- `src/sfm/features.h`, `features.cpp`, `extract_opencv.cpp`: optional detection mask;
  masked-out pixels are filled with the foreground mean before Gaussian/CLAHE/SIFT so the
  keypoint cap is spent on the subject; native extractor refuses a mask rather than
  ignoring it.
- `src/app/align.cpp`: opt-in `--background-isolation`; foreground-masked adaptive
  local-contrast extraction with sparse threshold 500 keypoints/image measured on the
  foreground only (legacy whole-image 250 path unchanged when isolation is not active or
  not detected); JSON `background_isolation` diagnostics; publishes a copied handoff with
  per-view dilated foreground masks when isolation is active, otherwise unchanged
  subject-hull handoff.
- `src/sfm/subject_handoff.{h,cpp}`: optional foreground-mask handoff (dilated by margin,
  masked pixels set to black, manifest `mask_source`); existing hull validation unchanged.
- `src/app/photos.cpp`: candidate `photos-v4` uses v2's dense flags unchanged
  (`scale 0.5`, `planes 128`, `refine 8`, `refine_occ true`, `consistency 2`,
  `depth-range cloud-v1`, `extract-min-weight 0.1`, `voxel-scale 1.75`, bounded debris
  cleanup, `preserve`, `keep_largest_component=false`), alignment flags
  `--auto-policy --subject-mode auto --feature-contrast --background-isolation
  --subject-handoff-if-selected --two-view-min-inliers 12 --pnp-min-inliers 8`, dense
  input from the published handoff model/images only, and a fail-closed
  `subject-isolation` refusal before dense when no RGB-derived handoff was published.
  Strict `surface-quality-v1` staging/publication checks are unchanged.
- Native regressions: new `arcmesh_background_separation` tests (drift gains, static
  mask, order invariance, moving-background non-detection, degenerate inputs, dilation,
  masked SIFT budget/allocation, native refusal); extended `arcmesh_subject_handoff`
  tests (foreground-mask happy path, margin, manifest, fail-closed mask size/count/empty);
  `tools/photos_workflow_acceptance.py` updated for `photos-v4` fields while retaining
  published-hash, manifest/provenance, keep-largest=false and envelope checks.

## Fresh development evidence (seeds 22101-22851; all attempts accounted)

Fresh generators/specs under `tools/`, `specs/`, captures under `dev/`, runs under
`dev-runs/`. Initial ring dev scenes (d/e, 3x12 elevation +/-25/-0) failed only the frozen
capture-envelope polar cap even when all 36 views aligned; they are retained as accounted
align-stage attempts and the full-workflow dev captures use 36-view Fibonacci cameras
(f/g/h/i/j/k series) that satisfy the frozen envelope. Fresh v2 baseline runs on
textured-background scenes d1-d8/e1-e6 refused at `align` (0-31/36) or
`capture-envelope`; baseline k1-cushion-hibg refused at `align` (no verified pair), while
baseline k0-clean-sphere published and passed the frozen gate (sym 0.0104/0.0222,
texture MAE 0.0336, detail corr 0.691, 14 boundary edges).

Final candidate dev outcomes (seeds 22801-22851, floor-dev k0/k1/k3 plus final binary
k1-final):

| scene | outcome | evidence |
|---|---|---|
| k0 clean sphere | published | 36/36, 1 comp, boundary 9, sym 0.0102/0.0218, vol +0.2%, tex MAE 0.0296, recall 0.999, detail corr 0.832/amp 0.903/contrast 0.960 |
| k1 cushion + hi-noise screen backdrop | published | 36/36, 1 comp, boundary 0, sym 0.0098/0.0211, vol +0.8%, tex MAE 0.0420, recall 0.998, detail corr 0.550/1.029/1.017 (final binary: boundary 3, non-manifold 4, sym 0.0113/0.0273, tex MAE 0.0475, detail corr 0.472/1.091/1.049) |
| k3 egg + hi-noise screen backdrop + exposure/WB drift/vignette | published | 36/36, 1 comp, boundary 3, non-manifold 2, sym 0.0103/0.0221, vol +0.3%, tex MAE 0.0400, recall 0.999, detail corr 0.726/0.972/0.988 |
| k4 near-flat sphere + textured backdrop (negative) | refused `align` | 0/36 verified first run, no model/run |
| k5 pastel ellipsoid + textured backdrop (negative) | refused `align` | 0/36 first run, partial 2/36 policy, no model/run |
| f8 world-fixed textured room (negative boundary) | refused `subject-isolation` | aligned 36/36 but no RGB handoff published; dense refused before execution (779 s) |

Rejected/accounted unqualified dev work: early hash-cell and high-frequency noise texture
scenes (f/g/h/i/j) exposed focal ambiguity/surface-quality rejections and detail
correlation limits; they remain dev only and were not selected as confirmation textures.
Soft-texture f2/e2/h2 and bands-background k2 (partial 18/36) remain unqualified
boundaries, not claimed. Surface-quality rejections on fragmented/open dev surfaces
(g0/j0 boundary 368/520, g2/j1 boundary 118/111) are retained under `rejected-run/` and
show the unchanged completeness refusal still fires. Full native suite on the frozen
build passed 41/41 (`logs/ctest-full.log`, 1371.43 s).

## Frozen confirmation protocol

Fresh unseen specs in `confirm-specs/` (seeds 24001-24052, never used in development)
are generated by `tools/make_confirm_specs.py` and frozen by SHA-256 together with this
plan, the unchanged gate, candidate and shipped baseline binaries, tools, and copies of
changed production/test/tool sources. `freeze_confirm.py` verifies every pin before
generating `confirm/gen/<scene>/{capture/images,vault}`, then writes
`confirm/freeze-manifest.json` and `confirm/SHA256SUMS.captures`. No inference attempt
reads a vault or capture hash manifest; evaluation opens vaults only after all A1/A0
attempts finish.

| id | scene | rig / variation | pre-registered expectation |
|---|---|---|---|
| c1 | clean sphere, seed 24001 | 320 px, 36 Fibonacci views, diffuse ambient 0.94/0.06, sharp quantised-band albedo, black background | publish at `run/`; all frozen gate + surface-detail + audit clauses pass |
| c2 | rotated cushion, seed 24011 | 320 px, 36 Fibonacci views, camera-fixed high-contrast noise backdrop, sharp band albedo, diffuse ambient 0.93/0.07 | publish at `run/`; all frozen gate + surface-detail + audit clauses pass |
| c3 | egg, seed 24021 | 320 px, 36 Fibonacci views, camera-fixed high-contrast noise backdrop, band albedo, mild exposure/WB jitter 0.025, vignette 0.05 | publish at `run/`; all frozen gate + surface-detail + audit clauses pass |
| n1 | near-flat sphere, seed 24031 | 320 px, 36 Fibonacci views, camera-fixed textured backdrop, nearly untextured object (band range 0.50-0.54) | refuse, no `run/mesh.ply`/`run/model.glb`; failed stage in `{align, capture-envelope, surface-quality, subject-isolation}` |
| n2 | low-contrast pastel ellipsoid, seed 24041 | 320 px, 36 Fibonacci views, camera-fixed textured backdrop, nearly flat pastel noise (contrast 0.15) | refuse, no `run/mesh.ply`/`run/model.glb`; failed stage in `{align, capture-envelope, surface-quality, subject-isolation}` |
| n3 | bumpy sphere, seed 24051 | 320 px, 36 Fibonacci views, world-fixed textured room/table with parallax | refuse, no `run/mesh.ply`/`run/model.glb`; failed stage in `{align, capture-envelope, surface-quality, subject-isolation}` |

Arms, one attempt per arm/capture (no retries or tuning on confirmation):

- **A1 candidate `photos`**: frozen candidate binary
  `arcmesh photos --images <scene>/capture/images --output <out>/A1/<scene>
  --device cpu --json` on c1,c2,c3,n1,n2,n3.
- **A0 shipped comparator**: frozen shipped v2 binary (`SHA-256` pinned; same invocation)
  on c1,c2,c3 (one attempt each) to measure clean preservation and the baseline gap on
  textured backgrounds. A0 is not run on negatives.

Pre-registered release criteria (all must hold; otherwise keep v2 as shipped default and
preserve candidate as experimental opt-in):

1. **Qualification of c1, c2 and c3 (A1)**: exit 0, `ok=true`, registers every view,
   passes capture envelope, writes `photos.json` with `policy=photos-v4`,
   `publication_policy=surface-quality-v1`, booleans `inference_input=unordered RGB
   images only`, `truth_used=false`, `reference_calibration_used=false`,
   `masks_used=false`, `fixture_metadata_used=false`, `feature_contrast=true`,
   `subject_mode=auto`, `two_view_min_inliers=12`, `pnp_min_inliers=8`,
   `feature_contrast_applied` boolean consistent with the recorded foreground
   `raw_median_keypoints < 500`, `subject_handoff_used=true`,
   `handoff_mask_source=foreground_mask`, `background_isolation` object with
   `enabled/detected/applied=true` and finite static/foreground fractions and gains,
   reconstruct fields `scale=0.5`, `planes=128`, `refine=8`, `refine_occ=true`,
   `consistency=2`, `depth_range=cloud-v1`, `extract_min_weight=0.1`,
   `voxel_scale=1.75`, `debris_cleanup=debris-v1`, `keep_largest_component=false`,
   `export_policy=preserve`, `reconstruct.model_used` ending in `subject-handoff`,
   `surface_quality.checked=true` and `passed=true`; `run/mesh.ply`, `run/model.glb`,
   `audit.json`, `export.json`, `extract-debris.json` exist and every `photos.json`
   artifact SHA-256 matches the published bytes; independent GLB parse finds
   `asset.extras.inferredFaces == 0`, `metric == false`, one primitive with
   POSITION/NORMAL/TEXCOORD_0 and base-colour texture material; **every clause of the
   unchanged frozen gate passes**; audit components ≤20, largest component fraction
   ≥0.90, boundary edges ≤100, non-manifold edges ≤4; independent welded GLB topology
   has boundary edges ≤100, non-manifold edges ≤4; non-gate surface-detail diagnostics
   pass: `detail_correlation >= 0.25`, `detail_amplitude_ratio >= 0.30`,
   `luminance_contrast_ratio >= 0.50`. Camera metrics are diagnostics only.
2. **Refusal of wrong/incomplete captures (n1, n2, n3 A1)**: exit non-zero, `ok=false`,
   publishes no `run/mesh.ply` or `run/model.glb`, names `failed_stage` in
   `{align, capture-envelope, surface-quality, subject-isolation}` with a measured
   reason; if `surface-quality`, `rejected-run/` is retained and
   `surface_quality.checked=true, passed=false`; if `subject-isolation`, no dense run
   directory exists. An unexpected publish is recorded and evaluated with the frozen
   gate as a measured finding, never retried.
3. **Comparator and clean preservation**: A0 shipped v2 on c1 publishes and passes every
   frozen gate clause; A0 shipped v2 on c2 and c3 does not publish a qualifying object (so
   A1 provides a measured gain over v2 on textured backgrounds); A1 c1 passes every frozen
   gate + detail + audit clause (not worse than v2's material behavior) with runtime
   recorded (no hard wall-clock threshold, report ratio).
4. **Native regressions**: full `ctest -LE gpu` passes on the frozen candidate build,
   including new background-separation and foreground-handoff regressions, publication,
   reuse/refusal and camera-recovery acceptance.
5. **Accounting and visual evidence**: freeze pins verified; every attempt has a
   provenance row (argv, rc, timings, input/exe/artifact SHA-256, logs); evaluation opens
   vaults only after all A1/A0 attempts finish; assessments (`assess_export.py`), frozen
   gate evaluations (`eval_only.py`), CPU Blender 5.2 renders and contact sheets under
   `confirm/`; summary under `confirm/summary.json`.

Evidence root: `D:/ARCMesh/photos-textured-subject-20261215-v1/`.
