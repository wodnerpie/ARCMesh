# PLAN — photos-only surface completeness beyond near-spheres

## Mission

The prior workstream proved three near-spherical captures passed the frozen
geometry and texture gates while the exported GLBs still had 402–1,220 boundary
edges and visible holes, and left mildly flattened objects unqualified. This
workstream owns the next photos-only surface capability: reduce visible gaps on
actual exported objects without inventing unobserved surface, extend the
qualified object class beyond near-spheres where measurable, account honestly
for refusals, and preserve the existing camera policy, refusal/resume
guarantees, measured-versus-inferred provenance and unchanged gates.

Inference input is only a directory of unordered RGB images. No order cues,
generator metadata, fixture shortcuts, reference cameras, calibration, depths,
bounds, masks or meshes enter inference or tuning. Evaluation is isolated in a
fresh vault and never fed back. All development, builds and evidence live under
`D:/ARCMesh/photos-surface-beyond-spheres-20261214-v1/`.

## Hard operating constraints

- CPU only; `ctest -LE gpu`; no GPU commands or GPU-labelled tests.
- Fresh synthetic development only. No historical, real, consumed, closed,
  reserved or prior blind captures and no W5.
- Native Windows C++20 production; no pretrained weights, installs, downloads,
  cloud compute, commits, pushes, deletes or `AGENTS.md` changes.
- No background shells, nested subagents or direct user questions.

## Frozen gate (carried forward unchanged)

From `Docs/07_validation/photos-surface-envelope/gate.json`:
symmetric Chamfer mean ≤ 0.05, symmetric p95 ≤ 0.10, largest component face
fraction ≥ 0.90, components ≤ 20, |signed-volume relative error| ≤ 0.07, GLB
colour MAE ≤ 0.20, textured recall (truth samples within 0.05 with colour error
≤ 0.20) ≥ 0.40. Camera metrics are diagnostics. Alignment is evaluation-side
similarity only.

## Development findings (fresh synthetic seeds 9101–9501)

A generator defect in the copied development tool was found and fixed before
the clean scenes: rotated shapes evaluated the local SDF with the transposed
rotation, so the rendered surface and truth sample cloud differed by a
rotation. The fixed generator maps both surfaces to the same world frame; the
truth sample cloud, rendered surface, normals and evaluator SDF now agree to
1e-16 on every dev shape. The fixed generator also adds `superellipsoid`
(rounded p-ball cushion) and `egg` (tapered ellipsoid) shapes and is frozen
before confirmation.

**Evaluation alignment was fragile on near-symmetric shapes.** The historical
ICP (PCA multi-start only) converged to wrong rotations on several open meshes
(for example a fresh cushion mesh scored symmetric mean 0.047 under the wrong
pose but 0.0093 after camera-centre-initialised refinement, with SDF precision
1.000 and texture recall 1.000). The evaluation-side similarity alignment used
for this workstream is frozen before confirmation: it adds a camera-centre
Umeyama initialisation from the inferred model cameras and vault cameras,
refines it with symmetric trimmed ICP over the dense truth sample cloud, and
takes the best symmetric-Chamfer pose (near-ties can be resolved by texture
colour). This changes only evaluation-side alignment, never inference or the
frozen gate clauses.

Clean development scenes (320 px, diffuse ambient lighting, high-contrast
procedural 3D noise texture, black background, fresh seeds 9101–9501) show:

| dev | shape (radii / params) | rig | legacy photos-v1 dense gate / boundary | candidate photos-v2 dense gate / boundary |
|---|---|---|---|---|
| d0 | sphere | 3×12, seed 9101 | usable, sym 0.0109/0.0243, bnd 1014, vol −3.86% | usable, sym 0.0122/0.0292, bnd 16, vol +0.26% |
| f1 | ellipsoid (1.0,0.86,0.74, axis-aligned) | 3×12, seed 9201 | usable, sym 0.0112/0.0251, bnd 686, vol −2.76% | usable, sym 0.0125/0.0311, bnd 0, vol +1.31% |
| g1 | flattened rotated ellipsoid (1.0,0.80,0.66, 20/35/10°) | 3×16, seed 9301 | usable, sym 0.0098/0.0217, bnd 55, vol −0.02% | usable, sym 0.0103/0.0266, bnd 0, vol +0.67% |
| g2 | superellipsoid cushion (0.92,0.82,0.72, p 2.4, 12/20/8°) | 3×16, seed 9302 | usable, sym 0.0093/0.0195, bnd 96, vol +0.61% | usable, sym 0.0093/0.0217, bnd 0, vol +0.80% |
| g3 | egg (0.88,0.95,0.90, taper 0.16, 10/15/5°) | 3×16, seed 9303 | usable, sym 0.0092/0.0191, bnd 49, vol +0.12% | usable, sym 0.0100/0.0228, bnd 0, vol +0.73% |
| g4 | ellipsoid (1.0,0.84,0.70, axis-aligned) | 3×12, seed 9304 | usable, sym 0.0103/0.0231, bnd 284, vol −0.28% | usable, sym 0.0121/0.0317, bnd 11, vol +1.69% |
| b1 | gentle bumpy sphere (0.04/0.02, 15/20/5°) | 3×12, seed 9501 | usable, sym 0.0113/0.0261, bnd 925, vol −2.08% | usable, sym 0.0129/0.0308, bnd 13, vol +0.97% |

Every candidate dev row passes every frozen gate clause with margin; texture
MAE stays 0.038–0.046 and textured recall 0.995–1.000. Legacy-run volumes are
systematically shrunk by the missing shell; candidate volumes are within 1.7%.

Development refusals / rejected approaches, accounted honestly:

- Fresh `f2` flattened ellipsoid (1.0,0.72,0.52, 15/25/10°, 3×12, seed 9202)
  registered 35/36 views and was refused at `align` (one view had 11 PnP
  inliers < 12); `f3` superellipsoid p=2.8 (22/36) and `f4` egg taper 0.22
  (5/36) were also refused at `align` in development. These are registration
  boundaries, not retried or tuned on confirmation.
- `--refine-normal-seed` (seeding PatchMatch from sweep depth slope) improved
  one ellipsoid but degraded the superellipsoid; it was reverted and not
  shipped.
- `--refine2` (second PatchMatch round) degraded the cushion in development;
  not shipped.
- `--consistency-soft` increased boundary edges to 4,253 and volume error to
  −38% on d0; rejected.
- Finer voxel sizes fragmented the noisy 160 px depth maps (d0 at 0.018:
  7,793 boundary edges, 20 components); rejected.
- Applying refinement without extraction/fusion changes halved boundary edges
  on some scenes (d0 1,014→526, f1 686→146) but still left visible gaps;
  combining refine-occ with the coarser derived voxel and lower extraction
  weight was the supported stack.

## Production changes shipped (reviewable working-tree changes)

1. **`--voxel-scale F`** (`src/app/surface_stage.h`, `src/app/reconstruct.cpp`):
   opt-in multiplier (0.25–8) on the two-pixel derived voxel size. Default 1.0
   leaves `planVoxelSize` and all fingerprints/records byte-identical. The
   scale token is bound into the consistency/fuse/extract fingerprints so
   resume recomputes from the consistency vote (whose tolerance is 2× voxel)
   through extract, while sweep/refine artifacts stay reusable. `voxel.json`
   records `derived_scale` only when it differs from 1.
2. **Refined occlusion in `photos`** (`src/app/photos.cpp`): the shipped
   command now passes `--refine-occ` (existing CPU refine option: source
   first-pass depth maps act as occlusion evidence during PatchMatch scoring;
   same iteration budget, CPU only) and uses the measured
   `--extract-min-weight 0.1` (single-view observed bands included instead of
   dropping every voxel with weight < 1) and `--voxel-scale 1.75` (fusion
   voxel coarser than the over-resolved two-pixel rule, within the measured
   depth accuracy). Export remains `preserve` with 0 inferred faces; no fill
   or watertight mode is introduced. `photos.json` policy becomes `photos-v2`
   and reports `refine_occ: true`, `extract_min_weight: 0.1`,
   `voxel_scale: 1.75`.
3. **Native regressions**: `arcmesh_reconstruct_reuse_tests` gains a
   `--voxel-scale` test (used = derived with recorded scale, resume reuses
   depth stages and reruns consistency/fuse/extract at changed scale, invalid
   scale refused by name); `tools/photos_workflow_acceptance.py` checks the new
   measured policy fields (`photos-v2`).
4. **Documentation**: `Docs/05_surface/photos_cpu_workflow.md`, this `PLAN.md`
   and the follow-up `RESULT.md`.

Plain `align`/`reconstruct` defaults, camera-recovery policy, all prior
refusals, reuse/adopt semantics, preserve/inferred provenance and frozen gates
are preserved. The only new reconstruct flag is opt-in; `photos` is the
explicit workflow that bundles the measured policy.

## Frozen confirmation protocol

Fresh unseen confirmation specs (seeds 9601–9654, never used in development)
are frozen by SHA-256 before capture generation together with this plan, the
gate, the candidate binary, generator, evaluator, exported-object assessor,
renderer and runner. `freeze_confirm.py` verifies every hash, generates each
scene into `confirm/gen/<scene>/capture/images` plus an isolated `vault/`
(never read by the runner), and writes `confirm/freeze-manifest.json` and
`confirm/SHA256SUMS.captures` before any arm runs.

Positive in-scope scenes (fresh seeds 9601–9606):

| id | object / rig | views | spec |
|---|---|---|---|
| c1 | sphere, 3×12 bands −55/0/+55°, focal 1.10, distance 3.2 | 36 | seed 9601 |
| c2 | flattened rotated ellipsoid (1.0,0.78,0.63), 14/24/9°, focal 1.12, distance 3.2 | 48 | seed 9602 |
| c3 | superellipsoid cushion (0.93,0.81,0.70), exponent 2.35, 12/22/7°, focal 1.10, distance 3.2 | 48 | seed 9603 |
| c4 | egg (0.90,0.95,0.89), taper 0.18, 8/18/6°, focal 1.08, distance 3.2 | 48 | seed 9604 |
| c5 | gentle bumpy sphere (0.04/0.02 relief), 10/16/4°, focal 1.10, distance 3.2 | 36 | seed 9605 |
| c6 | axis-aligned mild ellipsoid (1.0,0.84,0.69), 0/0/0°, focal 1.10, distance 3.2 | 36 | seed 9606 |

Negative / boundary scenes (fresh seeds 9651–9654):

| id | object / rig | expected outcome |
|---|---|---|
| n1 | box (half extents 0.80,0.65,0.50), 10/20/15°, 3×12 | partial-registration refusal (`align`) |
| n2 | torus (ring 0.65, tube 0.28), 15/25/10°, 3×12 | partial-registration refusal (`align`) |
| n3 | sphere, two bands −18°/+28° (24 views) | refusal at `align` or `capture-envelope` (covering radius > 35°) |
| n4 | strongly flattened rotated ellipsoid (1.0,0.68,0.47), 15/25/10°, 3×12 | refusal at `align` or `capture-envelope` (shape/registration boundary) |

All positive scenes use 320×320 PNGs, black background, diffuse lighting
ambient 0.9, high-contrast procedural noise texture with fresh seeds, 0.08
distance jitter, 3.2 distance factor and stated focal factor; seeds and full
specs are hashed in `confirm/freeze.json`.

Arms (one attempt per arm/capture; no retries or tuning):

- **A1 candidate `photos`**: `arcmesh photos --images <capture/images> --output
  <out>/A1/photos --device cpu --json` on all c1–c6 and n1–n4.
- **A0 legacy-dense comparator**: on c1–c6 only when A1 published its model,
  one `arcmesh reconstruct` run into a fresh `<out>/A0/run` using the A1
  published model read-only (same inferred cameras) with the legacy photos-v1
  dense flags (`--scale 0.5 --planes 128 --refine 8 --consistency 2
  --depth-range cloud --extract-min-weight 1 --extract-debris-cleanup
  --export-policy preserve --device cpu --json`). No new align input; A0 is a
  paired dense comparator on the candidate's inferred cameras. If A1 refused
  before publishing a model, A0 is not run and is recorded as not applicable.

Pre-registered confirmation criteria:

1. **Qualification (unchanged gate)**: on each c1–c6, A1 exits 0, `ok` true,
   registers every view, passes the measured capture envelope, publishes
   `mesh.ply` and `model.glb`, all `photos.json` artifact SHA-256 hashes match
   the published bytes, `photos.json` records unordered-RGB-only inference
   (truth/reference/masks/fixture metadata all false), policy `photos-v2`,
   `refine_occ: true`, `extract_min_weight: 0.1`, `voxel_scale: 1.75`,
   export policy `preserve` with 0 inferred faces; independent GLB parse has
   `asset.extras.inferredFaces == 0`, `metric == false`, one primitive with
   POSITION/NORMAL/TEXCOORD_0 and base-colour texture; and **every clause of
   the unchanged frozen gate passes** under the frozen evaluator.
2. **Gap reduction without fabrication**: on each c1–c6, `audit.json`
   boundary edges ≤ 100, independent welded GLB boundary edges equal the audit
   count, non-manifold edges ≤ 4, and where the paired A0 legacy boundary
   count exceeds 100, A1 boundary edges are ≤ 25% of A0's. Rendered
   single-sided CPU transparent-pass enclosed background (visible gap)
   fraction is ≤ 1% of object pixels on every A1 scene view-set, and lower
   than A0 on any scene where A0's fraction exceeds 0.5%.
3. **Preserve qualified behavior and refusals**: A0 legacy-dense results on
   c1–c6 are recorded and evaluated with the same frozen gate/evaluator (no
   pass claim required for A0; if A0 publishes it is assessed). On n1–n4, A1
   must exit non-zero, publish no `run/mesh.ply`, and name a refusal stage in
   `{align, capture-envelope}` with its measured reason; if a negative
   unexpectedly publishes, it is recorded and evaluated as a measured
   boundary finding, never retried. Camera-recovery and photos acceptance plus
   the native suites (`ctest -LE gpu`) must pass on the frozen binary.
4. **Accounting**: every attempted capture has a provenance row (argv, rc,
   timings, input/exe/artifact SHA-256, logs) and appears in the summary;
   evaluation opens the vault only after runs finish. Visual evidence: headless
   Blender 5.2 CPU renders of the actual exported c1–c6 A1 GLBs from three
   canonical views plus contact sheet and rendered gap fractions, alongside
   A0 renders for paired comparison.

Evaluation outputs go to `confirm/eval/<scene>-A1.json` and
`<scene>-A0.json`; actual-object assessments to
`confirm/assessment/*.json`; renders to `confirm/render/`; summary to
`confirm/summary.json`. Evidence root:
`D:/ARCMesh/photos-surface-beyond-spheres-20261214-v1/`.
