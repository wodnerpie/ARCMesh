# PLAN — photos-only reliability under realistic capture variation

## Mission

The prior `photos-surface-beyond-spheres` workstream qualified four clean
320 px synthetic objects (black background, diffuse light, high-contrast
procedural texture) with 0–15 boundary edges, but two intended positives were
refused and every capture shared the same narrow imaging regime. This
workstream owns the next photos-only capability: make the shipped CPU
`arcmesh photos` workflow reliable under realistic variation in lighting,
surface texture and imaging, measure the actual exported objects (geometry,
surface detail, coverage and colour), distinguish accurate detail from
false successes, account for every refusal, and establish what ordinary users
can expect.

Inference input is only a directory of unordered RGB images. No order cues,
generator metadata, fixture shortcuts, reference cameras, calibration,
depths, bounds, masks or meshes enter inference or tuning. Evaluation truth
lives in a separate vault read only after all inference runs finish. All
development, builds and evidence live under the fresh evidence root
`D:/ARCMesh/photos-realism-20261215-v1/`.

## Hard operating constraints

- CPU only; `ctest -LE gpu`; no GPU commands or GPU-labelled tests.
- Fresh synthetic development only. No historical, real, consumed, closed,
  reserved or prior blind captures and no W5 are opened or reused.
- Native Windows C++20 production; no pretrained weights, installs, downloads,
  cloud compute, commits, pushes, deletes or `AGENTS.md` changes.
- Existing frozen gate clauses, qualified clean captures, camera-recovery
  policy, reuse/refusal semantics and measured-versus-inferred provenance
  (`preserve`, `inferredFaces = 0`, `metric = false`) are preserved.
- No background shells, nested subagents or direct user questions.

## Frozen gate (carried forward unchanged)

From `Docs/07_validation/photos-surface-envelope/gate.json`: symmetric
Chamfer mean ≤ 0.05, symmetric p95 ≤ 0.10, largest component face fraction
≥ 0.90, components ≤ 20, |signed-volume relative error| ≤ 0.07, GLB colour
MAE ≤ 0.20, textured recall (truth samples within 0.05 with colour error
≤ 0.20) ≥ 0.40. Camera metrics remain diagnostics. Evaluation-side similarity
alignment is not inference input.

Surface-detail diagnostics are added to the evaluator as non-gate evidence:
local luminance-detail correlation and amplitude ratio on the exported GLB
surface, luminance contrast ratio, and the score a constant-mean colour fill
would obtain on the same geometry. This separates an accurately detailed
texture from a flat average colour that could pass a low-contrast gate.

## Fresh development capture suite

Fresh generator `tools/gen_realistic.py` (fresh seeds 9701–9799) renders
strictly separated capture/vault trees with random hex filenames and no EXIF.
Development scenes vary one axis at a time against a fresh clean control:

| id | object | variation under test |
|---|---|---|
| d0 | sphere | clean control: black background, diffuse ambient 0.9, high-contrast noise |
| d1 | cushion superellipsoid | moving key light, specular highlights, exposure/white-balance drift, vignette, gray gradient, irregular camera angles |
| d2 | rotated ellipsoid | low-contrast pastel matte texture, diffuse light, gray studio gradient |
| d3 | sphere | high-contrast camera-fixed textured backdrop (turntable capture) |
| d4 | mild ellipsoid | JPEG q76, sensor noise, soft blur, 4:3 aspect, off-centre framing, irregular angles |
| d5 | gentle bumpy sphere | world-fixed textured room and table with parallax |
| d6 | egg | low-contrast warm matte texture, two-light studio shading, mild exposure/WB drift |
| d7 | rotated ellipsoid | repeated polka-dot pattern (feature-repetition ambiguity boundary) |
| d8 | sphere | nearly flat matte surface (expected refusal / no false mesh) |

Development results may change production code and the confirmation design.
Confirmation specs use fresh seeds, are frozen and hashed before capture
generation, and are evaluated once per arm/capture without retries or tuning.
The confirmation protocol and criteria will be recorded below before freezing.

## Development findings carried into confirmation (seeds 9701-9709)

Fresh development showed that the shipped `photos-v2` workflow fails at every
variation axis except the clean control: the clean fresh sphere registered
20/36 and was refused; moving light, low-contrast pastel, JPEG/noise/soft-blur
and polka-dot captures produced zero verified pairs under the default SIFT
extractor; a camera-fixed textured backdrop was solved as a static
background; and a world-fixed textured room registered 36/36 but dense
reconstruction produced detached background fragments. On development, the
candidate `photos-v3` policy (adaptive local-contrast feature
preconditioning when raw SIFT support is sparse; measured two-view 12 /
PnP 8 support floors with all geometric gates unchanged; automatic
subject-layer isolation with an RGB-derived subject handoff for the dense
stage; largest-connected-component retention; and a fail-closed
surface-quality refusal when the fused mesh fails the frozen completeness
clauses) changed the measured outcomes:

- clean control: 36/36 registered, envelope passes, all frozen gate clauses
  pass (sym 0.0127/0.0314, 1 component, vol +1.3%, texture MAE 0.0376,
  recall 0.997, 30 boundary edges, inferred faces 0);
- moving-key / exposure-WB drift cushion: 36/36 registered, dense mesh fails
  the frozen completeness clauses (22 components, largest 0.851, 625
  boundary edges) and is refused at `surface-quality` (retained under
  `rejected-run/`, no `run/` mesh);
- camera-fixed textured backdrop sphere: subject layer selected, RGB-derived
  handoff used, 36/36 registered, envelope passes, largest-component surface
  qualifies every frozen gate clause (sym 0.0110/0.0258, 1 component,
  vol +1.2%, texture MAE 0.0425, recall 0.998, 0 boundary edges, 2
  non-manifold edges, inferred faces 0);
- world-fixed room bumpy sphere: 36/36 registered, dense mesh retains
  detached background fragments (8 components, largest 0.576, 989 boundary
  edges) and is refused at `surface-quality`;
- low-contrast pastel (d2/d6), polka-dot (d7) and near-flat (d8) captures
  are refused at `align`; JPEG/noise/soft-blur (d4) verifies only a few
  pairs and is refused at `align` (2-5/36 views). These remain honest
  measured boundaries, not retried on confirmation.

## Frozen confirmation protocol

Fresh unseen confirmation specs (seeds 9801-9834, never used in development)
are written under `confirm-specs/` before capture generation and frozen by
SHA-256 together with this plan, the unchanged gate
(`Docs/07_validation/photos-surface-envelope/gate.json`), the candidate
binary, the frozen generator/evaluator/assessor/renderer/runner/summary
tools, a copy of the changed production/test/tool sources, and all six
specs. `freeze_confirm.py` verifies every pinned hash before generating
`confirm/gen/<scene>/{capture/images,vault}`, then writes
`confirm/freeze-manifest.json` and `confirm/SHA256SUMS.captures` before any
arm runs. No inference attempt reads a vault or a capture hash manifest.

| id | scene | rig / variation | pre-registered expectation |
|---|---|---|---|
| c1 | clean sphere, seed 9801 | 320 px, 36 views 3×12 ring, diffuse ambient 0.9, high-contrast noise, black background | publish at `run/`, envelope pass, all frozen gate clauses, completeness clauses and surface-detail clauses pass |
| c2 | rotated cushion, seed 9802 | 320 px, 36 views 3×12 ring, camera-fixed high-contrast textured backdrop, diffuse light | subject layer selected + handoff used; publish at `run/`, envelope pass, all frozen gate clauses, completeness clauses and surface-detail clauses pass |
| n1 | rotated cushion, seed 9831 | 320 px, 36 views 3×12 ring with irregular angles, moving camera-relative key light, specular, exposure/white-balance drift, vignette, gray gradient | refuse (no `run/mesh.ply` or `run/model.glb`), failed stage in `{align, capture-envelope, surface-quality}`; if `surface-quality`, `rejected-run/` retained |
| n2 | bumpy sphere, seed 9832 | 320 px, 36 views 3×12 ring, world-fixed textured room and table with parallax | refuse (no `run/mesh.ply` or `run/model.glb`), failed stage in `{align, capture-envelope, surface-quality}`; if `surface-quality`, `rejected-run/` retained |
| n3 | low-contrast pastel ellipsoid, seed 9833 | 320 px, 36 views 3×12 ring, low-contrast matte noise, gray studio gradient | refuse at `align`, no mesh/model published |
| n4 | near-flat matte sphere, seed 9834 | 320 px, 36 views 3×12 ring, nearly untextured surface | refuse at `align`, no mesh/model published |

All captures use fresh seeds, random hex filenames with no order/EXIF cues,
and a sorted image directory as the only inference input. Arms (one attempt
per arm/capture, no retries or tuning):

- **A1 candidate `photos`**: frozen candidate binary
  `arcmesh photos --images <scene>/capture/images --output <out>/A1/photos
  --device cpu --json` on c1, c2, n1-n4.
- **A0 paired dense comparator**: on c1/c2 only, when A1 publishes its model,
  one fresh read-only `arcmesh reconstruct` run using the A1 published model
  (original images) with the prior photos-v2 dense flags (`--scale 0.5
  --planes 128 --refine 8 --consistency 2 --depth-range cloud
  --extract-min-weight 1 --extract-debris-cleanup --export-policy preserve
  --device cpu --json`), producing a paired gap/coverage comparator. No A0
  run on refused A1 scenes.

Pre-registered confirmation criteria (all must hold for the release verdict
"evidence-backed improvement of the stated scope"):

1. **Qualification on c1 and c2** (unchanged frozen gate + measured hardening):
   A1 exits 0, `ok=true`, registers every view, passes the measured capture
   envelope, writes `photos.json` with policy `photos-v3`, all provenance
   booleans `inference_input=unordered RGB images only`, `truth_used=false`,
   `reference_calibration_used=false`, `masks_used=false`,
   `fixture_metadata_used=false`, `feature_contrast=true`, `subject_mode=auto`,
   `two_view_min_inliers=12`, `pnp_min_inliers=8`, `feature_contrast_applied`
   is boolean and equals whether sparse raw support triggered it,
   `subject_handoff_used=true` on c2 (false on c1), and reconstruct fields
   `scale=0.5`, `planes=128`, `refine=8`, `refine_occ=true`, `consistency=2`,
   `depth_range=cloud-v1`, `extract_min_weight=0.1`, `voxel_scale=1.75`,
   `debris_cleanup=debris-v1`, `keep_largest_component=true`,
   `export_policy=preserve`; `surface_quality.checked=true` and
   `passed=true`; `run/mesh.ply`, `run/model.glb`, `audit.json`,
   `export.json`, `extract-debris.json` exist and every `photos.json`
   artifact SHA-256 matches published bytes; independent GLB parse finds
   `asset.extras.inferredFaces == 0`, `metric == false`, one primitive with
   POSITION/NORMAL/TEXCOORD_0 and base-colour texture material; **every
   clause of the unchanged frozen gate passes** (symmetric mean ≤0.05,
   symmetric p95 ≤0.10, components ≤20, largest fraction ≥0.90, |volume
   relative error| ≤0.07, colour MAE ≤0.20, textured recall ≥0.40);
   independent welded GLB topology matches audit boundary count; audit
   boundary edges ≤100 and non-manifold edges ≤4; and the non-gate
   surface-detail diagnostics show real detail (not a flat average):
   `detail_correlation >= 0.25`, `detail_amplitude_ratio >= 0.30`,
   `luminance_contrast_ratio >= 0.50`.
2. **False-success refusal on n1 and n2**: A1 exits non-zero, `ok=false`,
   publishes no `run/mesh.ply` or `run/model.glb`, names `failed_stage` in
   `{align, capture-envelope, surface-quality}` with its measured reason; if
   `surface-quality`, `rejected-run/` is retained and `photos.json`
   `surface_quality.checked=true`, `passed=false` with boundary >100,
   non-manifold >4, components >20 or largest fraction <0.90. If an
   unexpected publish occurs it is recorded and evaluated with the frozen
   gate as a measured finding, never retried.
3. **Boundary refusals on n3 and n4**: A1 exits non-zero at `align` (or
   `capture-envelope` only if alignment somehow completes), publishes no
   `run/mesh.ply` or `run/model.glb`, with named measured reason; no mesh.
4. **Gap/comparator, preserved behavior and tests**: A0 paired dense runs on
   c1/c2 published A1 models are assessed and rendered for comparison (no
   pass claim); the full native CPU suite `ctest -LE gpu` passes on the
   frozen build, including the new keep-largest unit regression, existing
   reuse/refusal suites, camera-recovery acceptance (plain `align` default
   unchanged, explicit arm bypass) and photos acceptance.
5. **Accounting and visual evidence**: freeze manifest hashes verified;
   every attempted capture has a provenance row (argv, rc, timings,
   input/exe/model/artifact SHA-256, logs); evaluation opens vaults only
   after all A1/A0 attempts finish; independent actual-object assessments
   (`assess_export.py`), frozen-gate evaluations (`eval_only.py`), Blender
   5.2 CPU renders of published c1/c2 GLBs and rejected-diagnostic n1/n2
   outputs (`rejected-run/model.glb`) with contact sheets and paired
   views are stored under `confirm/`. Rejected-diagnostic evaluations are
   labelled diagnostic only and never counted as qualification.

Evaluation outputs go to `confirm/eval/*.json`, actual-object assessments to
`confirm/assessment/*.json`, renders to `confirm/render/`, summary to
`confirm/summary.json`. Evidence root:
`D:/ARCMesh/photos-realism-20261215-v1/`.
