# PLAN — exposure and lighting robustness for the photos-only CPU workflow

Date: 2026-12-16. Fresh workstream building on the qualified `photos-v5`
camera-recovery workflow. Evidence root:
`D:/ARCMesh/photos-lighting-20261216-v1/`.

## Mission

`photos-v5` qualifies clean, evenly lit, plain-background synthetic captures,
but prior validation (`Docs/07_validation/photos-realism/`) measured severe
failures under moving lights, specular highlights, exposure/white-balance drift
and vignetting. This workstream makes the CPU `arcmesh photos` workflow
reliable under realistic lighting and exposure variation without sacrificing
faithful texture, camera accuracy or geometry. Inference sees only a directory
of unordered RGB images; no order cues, generator metadata, fixture shortcuts,
reference cameras, calibration, depths, bounds, masks or meshes enter inference
or tuning. Truth lives in a separate evaluation vault, read only after all
confirmation arms finish.

## Hard operating constraints

- CPU only; native Windows C++20; `ctest -LE gpu`; no GPU commands.
- Fresh synthetic development only (new seeds 71001–71103); confirmation uses
  fresh unseen seeds 63001–63013. No historical, real, consumed, closed, blind
  or reserved captures and no W5 were opened or reused.
- No pretrained weights, installs, downloads, cloud compute, deletes, commits,
  pushes, background shells, nested subagents, `AGENTS.md` edits or direct user
  questions.
- Frozen gates (`Docs/07_validation/photos-surface-envelope/gate.json`),
  full-view requirement, capture-envelope bounds, publication/refusal/reuse
  semantics, `metric=false`, `inferredFaces=0`, preserve export, dense fan
  extraction/closed topology verdict, plain `align`/`reconstruct` defaults,
  `photos-v5` default behavior and the experimental `photos-v4` subject
  isolation branch are preserved unchanged unless all preregistered criteria
  pass.

## Candidate engineering (opt-in `photos --experimental-lighting-robustness`, policy `photos-v6`)

1. **`src/sfm/photometric_normalization.{h,cpp}`** — RGB-only deterministic,
   order-independent preprocessing of decoded linear-light images:
   - temporal static-background analysis (`sfm/background_separation`) supplies
     a foreground mask when a camera-fixed background is present; the mask is
     dilated 3 px (same silhouette margin convention as the subject handoff);
   - per-image, per-channel 90th-percentile foreground gain equalisation against
     the capture median removes exposure and white-balance drift;
   - masked log-luminance flat-field (normalised convolution on a bounded
     downsampled grid, σ = 0.075 × min(W,H)) removes smooth directional shading
     and vignette while preserving local chromaticity detail; near-black
     mask-ring pixels are excluded from the log estimate so silhouettes are not
     over-brightened;
   - canonical local mean luminance 0.45 (unexposed mid-grey albedo convention);
     background outside the mask is written black;
   - report records applied flag, mask use, static/foreground fractions, gain
     range, sigma/grid, clamped count and per-image gains.
2. **`src/app/photos.cpp`** — opt-in branch writes normalised PNGs to
   `<output>/photometric/images/` with a hash-bound `photometric/manifest.json`,
   runs the same `photos-v5` camera-recovery flags on those normalised images
   with the measured local-contrast trigger forced (`--feature-contrast
   --feature-contrast-threshold 99999`, 2000-keypoint cap), runs the unchanged
   full-view/envelope checks, then reconstructs with the unchanged dense policy
   (cloud range, 128 planes, refine 8 occlusion-aware, consistency 2,
   min-weight 0.1, voxel-scale 1.75, debris cleanup, keep-largest false,
   preserve export) using the normalised images, stages at `run-candidate/`,
   applies the unchanged `surface-quality-v1` publication/refusal contract and
   records `photometric_normalization` provenance in `photos.json`.
   `photos-v5` default and `photos-v4` experimental branch are byte-behavior
   unchanged; the two experimental flags are mutually exclusive.
3. **`src/app/main.cpp`** — help text documents the experimental flag.
4. **`tests/sfm/photometric_normalization_tests.cpp`** (+ CMake target) — native
   regressions: order independence, exposure/WB equalisation, masked gradient
   background zeroing, log-luminance flat-field, black-background masking,
   canonical scale, determinism, small-input fallback and synthetic dark-ring
   robustness.

Rejected during development: global per-image percentile normalisation alone
(d1/d2 still fragmented); luminance flat-field alone without exposure/WB
gain/mask handling (dark-field bias and background/limb contamination); bake
single-view/tighter tolerance/forced atlas density experiments (no material
detail gain over the unchanged bake); CLAHE force on already CLAHE-triggered
scenes (neutral; retained as unified forced trigger).

## Fresh development evidence (seeds 71001–71103; not confirmation)

Candidate `photos --experimental-lighting-robustness` on six fresh development
scenes (all 320×320, 36 views 3×12 ring unless noted; `photos-v5` comparator):

| dev | variation | candidate outcome | camera median rot / centre / focal ratio |
|---|---|---|---|
| d0 clean sphere rich noise | diffuse, black bg | **qualifies** all gate/audit/detail (sym 0.0120/0.0286, 1 comp, bnd 18, nm 0, vol +0.1%, tex MAE 0.0554, recall 0.995; detail 0.400/0.587/0.686) | 0.299° / 0.0113 / 1.000 |
| d1 moving-key cushion n1-noise | moving key+specular, exposure/WB drift, vignette, gradient bg, irregular cameras | **qualifies** (0.0137/0.0382, 1 comp, bnd 8, nm 0, vol +2.5%, MAE 0.0494, recall 0.995; detail 0.121/0.908/1.092) | 0.594° / 0.0261 / 1.000 |
| d2 studio ellipsoid | world-fixed key+fill, strong exposure/WB drift, vignette, gradient bg | **qualifies** (0.0138/0.0390, 1 comp, bnd 4, nm 4, vol +2.8%, MAE 0.0436, recall 0.988; detail 0.115/0.760/1.213) | 0.943° / 0.0411 / 1.000 |
| d3 moving-key ellipsoid black bg | moving key+specular, drift, black bg | **qualifies** (0.0114/0.0278, 1 comp, bnd 0, nm 0, vol +1.2%, MAE 0.0405, recall 0.996; detail 0.273/0.670/0.798) | 0.567° / 0.0228 / 1.000 |
| d4 headlight cushion black bg | headlight, drift, black bg | **qualifies** (0.0126/0.0305, 1 comp, bnd 4, nm 2, vol +0.8%, MAE 0.0404, recall 0.997; detail 0.171/0.761/1.067) | 0.562° / 0.0232 / 1.000 |
| d5 moving-key rich cushion | moving key+specular, drift, gradient bg, rich 2–32 noise | **qualifies** (0.0135/0.0380, 1 comp, bnd 9, nm 4, vol +0.9%, MAE 0.0605, recall 0.994; detail 0.215/0.684/0.864) | 0.575° / 0.0211 / 1.000 |
| d6 studio bands ellipsoid | world-fixed key+fill, drift, gradient bg, quantised bands | **qualifies** (0.0144/0.0423, 3 comps largest 0.980, bnd 3, nm 2, vol +2.9%, MAE 0.0362, recall 0.989; detail 0.156/0.968/1.853) | 0.619° / 0.0226 / 1.000 |

Development negatives (candidate refused with no `run/` mesh/GLB): near-flat
matte sphere with moving light/exposure drift → `align` (0 verified pairs);
low-contrast pastel ellipsoid with studio drift → `align` (0 verified pairs);
two-band 24-view sphere with moving light/exposure drift → `capture-envelope`
(covering radius 71.76° > 35°). `photos-v5` on the same d6 refused
`surface-quality` (24 components, largest 0.464, boundary 607, non-manifold 18);
on dev d0 clean it qualified (sym 0.0121/0.0290, tex MAE 0.0372, recall
0.9976, detail 0.429/0.550/0.901); on dev n1 it refused at `align` (2/36).
Note: dev d1–d4 retained n1-noise textures and show lower GLB-vs-truth local
detail correlation (0.115–0.273) than the clean control (0.400), while frozen
colour MAE/recall, detail amplitude and contrast remain strong.

## Frozen confirmation scenes (fresh seeds 63001–63004, 63011–63013)

Written under `confirm-specs/` and frozen with the plan, unchanged gate,
tools, source copies and binaries before any capture is generated. All use
320×320 PNG, 36 views 3×12 rings unless noted, random hex filenames and no EXIF.

| id | seed | scene / variation |
|---|---|---|
| c1 | 63001 | clean control: sphere, rich multi-octave noise texture (2–32/unit, contrast 3.0), black bg, diffuse ambient 0.9, regular cameras, focal factor 1.10 |
| c2 | 63002 | rotated cushion, rich noise texture, moving camera-relative key + specular 0.10, exposure jitter 0.10/trend 0.08, WB jitter 0.06, vignette 0.15, gradient bg, irregular cameras (4°/2°), focal 1.08 |
| c3 | 63003 | rotated ellipsoid, quantised bands_rgb texture, world-fixed studio key+fill, exposure jitter 0.12/trend 0.22, WB jitter 0.09, vignette 0.18, gradient bg, camera jitter 3°/1.5°, focal 1.10 |
| c4 | 63004 | gentle bumpy sphere, rich noise texture, headlight shading, exposure jitter 0.10/trend −0.12, WB jitter 0.06, vignette 0.12, black bg, camera jitter 2°/1°, focal 1.05 |
| n1 | 63011 | near-flat matte sphere, moving key + specular, exposure/WB drift, vignette, gradient bg; expected refusal (no mesh) |
| n2 | 63012 | low-contrast pastel ellipsoid, studio two-light, exposure/WB drift, vignette, gradient bg; expected refusal at align |
| n3 | 63013 | two-band 24-view sphere (elevations +25/−15), rich noise, moving key + exposure drift, black bg; expected refusal at align/capture-envelope |

Arms (one attempt per arm and capture; no retries, no tuning):

- **A1 candidate**: frozen `evidence/bin/candidate/arcmesh.exe photos
  --images <scene>/capture/images --output <out>/A1 --device cpu --json
  --experimental-lighting-robustness`.
- **A0 qualified baseline**: frozen `evidence/bin/v5/arcmesh.exe photos
  --images <scene>/capture/images --output <out>/A0 --device cpu --json`
  (hash `e2719acd…` verified as the promoted photos-v5 confirmation binary).

Vaults are opened only after all 14 arm attempts finish and
`confirm/arms-complete.json` verifies provenance and image hashes.

## Frozen preregistered release criteria (all must hold to promote)

1. **Qualification of A1 on c1–c4**: rc=0, `ok=true`, all views registered,
   envelope passed, `surface_quality.checked=true` and `passed=true`,
   `run/mesh.ply`, `run/model.glb`, `audit.json`, `export.json`,
   `extract-debris.json` exist with `photos.json` artifact SHA-256 hashes
   matching bytes; policy `photos-v6`, `publication_policy=surface-quality-v1`,
   provenance `inference_input="unordered RGB images only"`, `truth_used=false`,
   `reference_calibration_used=false`, `masks_used=false`,
   `fixture_metadata_used=false`, recovery fields (`feature_contrast=true`,
   `feature_contrast_threshold=99999`, `rank_reproj=true`,
   `two_view_min_inliers=12`, `pnp_min_inliers=8`, `subject_mode="off"`,
   `subject_handoff_used=false`), dense fields unchanged (`scale=0.5`,
   `planes=128`, `refine=8`, `refine_occ=true`, `consistency=2`,
   `depth_range=cloud-v1`, `extract_min_weight=0.1`, `voxel_scale=1.75`,
   `debris_cleanup=debris-v1`, `keep_largest_component=false`,
   `export_policy=preserve`), `photometric_normalization.enabled=true`,
   `applied=true`, finite gain range, `source_manifest` exists and every
   manifest source/normalized SHA-256 matches bytes; independent GLB parse:
   one primitive, POSITION/NORMAL/TEXCOORD_0, base-colour texture material,
   `extras.inferredFaces=0`, `extras.metric=false`; every clause of the
   unchanged frozen gate passes (symmetric mean ≤0.05, p95 ≤0.10, largest
   component fraction ≥0.90, components ≤20, |volume relative error| ≤0.07,
   colour MAE mean ≤0.20, textured recall ≥0.40); audit boundary ≤100,
   non-manifold ≤4; independent welded GLB boundary/non-manifold counts match
   audit; non-gate surface-detail: `detail_correlation ≥0.25` on c1 clean
   control, `detail_correlation ≥0.10` on c2–c4, and
   `detail_amplitude_ratio ≥0.30`, `luminance_contrast_ratio ≥0.50` on all
   c1–c4.
2. **Camera accuracy on c1–c4**: independent evaluation vs vault truth after
   similarity alignment: every view registered; rotation error median ≤2.0°;
   centre error median ≤0.05 scene units; focal ratio median ∈ [0.90, 1.10].
3. **Refusal of A1 on n1–n3**: rc≠0, `ok=false`, no `run/mesh.ply` or
   `run/model.glb`, `failed_stage` in {`align`, `capture-envelope`,
   `surface-quality`} with non-empty measured reason; if `surface-quality`,
   `rejected-run/` retained and `surface_quality` checked/passed=false with a
   named failed clause.
4. **Comparison with actual qualified photos-v5 on identical scenes**: A0 is
   run once on all seven fresh scenes; every published A0 GLB is evaluated with
   the same frozen gate/camera tools and recorded. Criterion: A0 qualifies c1
   (preserved qualified clean behavior), and A0 fails qualification on at least
   two of the three lighting positives c2–c4 (refusal or failed frozen gate /
   surface quality / detail evidence). If A0 unexpectedly publishes on a
   lighting scene, its actual GLB is accounted and evaluated (not assumed
   inaccurate); failure of this comparison criterion narrows/denies the
   improvement claim.
5. **Preservation, regressions and accounting**: full native
   `ctest --test-dir build -LE gpu --output-on-failure` passes on the frozen
   candidate build including the new `arcmesh_photometric_normalization`
   regression, existing `photos_workflow_acceptance` (`photos-v5` default),
   camera recovery, publication/reuse and marching-cubes/closed-topology
   suites; freeze pins verify at handoff; capture/vault SHA-256 manifest
   matches; every arm has provenance (argv, rc, timings, exe/input/artifact
   hashes, logs); immutable tested binaries retained separately and hashes
   revalidated; all artifacts/evaluations are under the evidence root.

Release decision: if all five criteria hold, promote the lighting-robustness
behavior as the default `photos` workflow (`photos-v6`) and update command
help/docs while keeping plain `align`/`reconstruct` defaults and the
experimental subject-isolation branch unchanged. If any criterion fails, keep
the qualified `photos-v5` default and report the bounded limitation honestly.
