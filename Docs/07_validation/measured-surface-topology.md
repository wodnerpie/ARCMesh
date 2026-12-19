# Measured surface topology reliability (2026-12-15)

## Decision

**Do not ship conflict-local triangulation.** `confirm-specs/PLAN.md` lines 106–109
require all five criteria. Criteria 1 and 3 failed. This verdict is final for this
study; the successful surface arms do not override it. Production `arcmesh reconstruct`
retains fan triangulation, shared by `photos-v2` (default) and `photos-v4` (explicit
`--experimental-subject-isolation`, still experimental and unqualified).

The frozen confirmation bundle as a whole is **not qualified for a clean-workflow release**:
pre-registered criteria 1 and 3 failed because the fresh clean c1 arm (candidate default
`photos-v2`) and the pre-change baseline comparator both stopped at `align` with partial
registration 28/36. That is a camera/alignment failure, not a surface outcome; no dense
run or surface acceptance was possible on c1 and no retry or tuning was performed. The
surface-reaching fresh confirmation arms qualified every gate, audit, detail, topology and
actual exported GLB clause with zero non-manifold edges; all negatives refused with no
published mesh; legacy pre-change extraction on c2 showed 2 non-manifold edges in both the
raw audit and the welded exported GLB while the candidate had 0. Fresh clean-workflow
qualification was not established.

## Release correction verification

Fresh Windows RelWithDebInfo CPU evidence: `D:/ARCMesh/mst-release-20261215-r1/`.
`immutable/SHA256SUMS` pins the CLI and three test executables. Corrected `arcmesh.exe`
SHA-256: `cc652cf42b7f18765888dd97f2b4ca777d3f110f66457088a0a4802555d03746`.

- `check.py` exercised the frozen baseline, frozen candidate and corrected CLI on a
  newly generated eight-view synthetic sphere (calibrated reconstruction unit fixture,
  not photos qualification). Fresh production `mesh.ply` matched the baseline byte for
  byte (`5530a79445dbb308b6e3776afddb8d6f3d82d64bd50df78114872274c577e3bf`);
  candidate `bf318ef1b53508a418220e693cc30068ea41910448db76a404acaa06b0c92e3d`
  differed despite both audits reporting zero non-manifold edges. Baseline and
  corrected configuration strings matched (`baseline-baseline.log`, `release-fresh.log`).
- `release-baseline-copy.log`: all 12 stages skipped on a copied baseline run.
  `release-candidate-copy.log`: only extract and audit reran on a copied candidate
  run, restoring the baseline mesh. Production emits neither the candidate fingerprint
  suffix nor the candidate baseline configuration key.
- Targeted `ctest -LE gpu`: marching cubes, reconstruct reuse and photos publication
  passed (`mc.log`, `reuse.log`, `publication.log`). The reuse regression compares
  CLI output with both triangulations of its own field. It failed as intended against
  the frozen candidate (`red.log`: “production must emit the qualified fan mesh”).
- Separate RGB-only CLI policy checks (`default.log`, `experimental.log`) reported
  `photos-v2` and opt-in `photos-v4` respectively, both `surface-quality-v1`. Both
  refused at alignment on the tiny images; these checks establish policy selection
  only. No confirmation arm was repeated.

## Mechanism and fix

The non-manifold edges are extraction triangulation defects, not a fusion, audit, PLY or
export miscount. The historical fan-from-`loop[0]` triangulation emits a chord across a
cube face shared by two neighbouring cells; the neighbouring cell emits the same chord,
giving incidence 4 on the chord's edges (and duplicate planar triangles). The fix uses
conflict-local triangulation in `src/geometry/marching_cubes.{h,cpp}`:

- Feasible loops use the shared-face-diagonal-free bounded interval DP.
- Perfect feasible loops are emitted immediately (streaming) to keep memory bounded;
  only imperfect feasible and DP-infeasible loops are retained compactly.
- DP-infeasible loops are resolved jointly by bounded deterministic backtracking with no
  fan fallback; unresolved clusters throw with loop/cell/edge telemetry (fail closed).
- Exact dominance pruning for the joint search: candidates enter in deterministic
  cost/diagonal/triangle order; a candidate whose shared-face key set is a subset of a
  later candidate's and has no worse cost can never improve the additive lexicographic
  joint objective, so later dominated candidates are dropped from the search only. Full
  domains remain for neighbour-aware refinement. This keeps the bounded search tractable:
  the 33-view synthetic regression (`arcmesh_reconstruct_budget`) initially exhausted
  4,000,000 nodes on a 3-loop cluster; with exact dominance pruning it resolves 135
  conflict loops / 120 clusters in 7,846 nodes. A 48-field fresh synthetic stress battery
  (including 8 high-frequency fields with 136–336 legacy non-manifold edges) also resolves
  every field with 0 non-manifold edges while preserving vertices, triangle counts,
  boundary edges and components.

Frozen candidate wiring in `src/app/reconstruct.cpp` (removed from production):

- `mcOptions.conflictLocalTriangulation = true` in the measured extract stage.
- Extract stage fingerprint binds `;topology=conflict-local-v1`; baseline comparability
  config binds `extract_topology=conflict-local-v1`. Resuming a record written before
  this policy reruns extract/audit without disturbing depth/fuse (native regression).
- Extract stage detail records conflict/winding loop, cluster, shared-face-diagonal,
  search-node, changed-triangle, deferred/streamed loop telemetry.
- Adopted geometry (`--adopt-geometry`) is untouched (no extract stage); preserve export,
  strict `surface-quality-v1` gates/refusal, artifact hashes and `.glb` provenance
  (`inferredFaces=0`, `metric=false`) are unchanged. No vertices are dropped/moved, no
  faces are added/deleted, and no fill is introduced: triangle count, vertex positions,
  boundary edges and support/compatibility are preserved; only interior cell diagonals
  change where needed (plus winding/refinement choices within deferred loops).

## Native regressions

- New `tests/geometry/marching_cubes_tests.cpp` cases: shared-face chord in all 48
  orthogonal orientations; adjacent DP-infeasible pair joint resolution; single
  infeasible loop; block-size invariance and determinism; no-fallback / no-degenerate /
  preserved vertex-triangle-boundary checks; budget-0 fail-closed telemetry; smooth and
  two-sphere controls preserving components and gaps.
- Frozen candidate `tests/app/reconstruct_reuse_tests.cpp` case: extract fingerprint/detail bind the
  topology policy, audit is manifold, stripping the token reruns only extract/audit and
  restores byte-identical mesh.
- Full `ctest -LE gpu` on the frozen candidate build: **41/41 passed**, 1,776.03 s
  (`D:/ARCMesh/measured-surface-topology-20261215-v1/logs/ctest-full-candidate3.log`,
  SHA-256 `7b897dfb2f79193b1be34043be74c4cbca812665bd9e46d6feee4fbe680e994e`), including
  the photos workflow acceptance, reuse/publication, fusion budget (which exposed the
  search-budget regression and now passes), and marching-cubes suite.

## Fresh development evidence (MST root, D:/ARCMesh/measured-surface-topology-20261215-v1/)

- Fresh synthetic field probe (`tools/field_topology_probe.cpp`, 48 fields: sphere,
  superellipsoid, egg, dumbbell, torus with measurement-like noise plus 8 high-frequency
  stress cushions): legacy fan produced non-manifold edges on 8/8 stress fields (136–336);
  conflict-local produced 0 on all 48, 0 preservation failures (vertices identical,
  triangle/boundary/component counts preserved), 0 search failures after dominance
  pruning.
- Candidate CPU workflow development:
  - d2 clean sphere candidate default `photos-v2`: published 36/36, all gate clauses +
    detail diagnostics pass, audit non-manifold 0, welded GLB non-manifold 0, boundary 31.
  - d1 textured-background cushion candidate experimental `photos-v4`: published 36/36,
    all gate + detail pass, audit non-manifold 0 (3 conflict loops resolved), welded GLB
    non-manifold 0. Pre-change baseline experimental on d1 published with 2 raw and 2
    welded GLB non-manifold edges; shipped v2 default on d1 refused at `align` (camera
    failure).
  - d3 textured-background drift egg candidate experimental: published 36/36, all gate +
    detail pass, audit non-manifold 0, welded GLB 0.
- All dev attempts (including a runner DLL-PATH startup failure before any inference and
  all baseline defaults) are recorded under `dev-runs/prov/` and `logs/`.

## Fresh unseen confirmation (seeds 35001–35051; frozen before capture generation)

Protocol and criteria: `confirm-specs/PLAN.md`; pins: `confirm/freeze.json`
(24 pins verified at freeze and handoff); capture/vault hashes:
`confirm/freeze-manifest.json`, `confirm/SHA256SUMS.captures` (228 files), verified in
`confirm/handoff-validation.json`. Exact immutable tested binaries:
`evidence/bin/candidate-build3-arcmesh.exe` SHA-256
`d887eac4b2155c54eb6fe50fad1404c5d349e70276333192a69cebaeb30d9b57` and
`evidence/bin/baseline-arcmesh.exe` SHA-256
`4bb57bd299105c48dbbf5ef3f452a9fe1423df128314ffc2d20afa8feeb8e873`; the ctested
`build/arcmesh.exe` hash equals the immutable candidate. All 9 arms completed one attempt
per arm/capture; vaults were opened only after `confirm/arms-complete.json` was written.

| arm | scene | outcome | surface / camera classification |
|---|---|---|---|
| A1 candidate default | c1 clean sphere | **refused `align`** (28/36 partial registration, 146.2 s) | camera failure; no surface outcome |
| B1 baseline default | c1 clean sphere | **refused `align`** (identical 28/36 partial registration, 137.7 s) | camera failure, not a candidate regression |
| A2 candidate experimental | c2 cushion textured bg | **qualified** 36/36, 510.8 s; gate 7/7, sym 0.0127/0.0278, 3 comp, largest 0.986, vol −0.50%, tex MAE 0.0534, recall 0.998, detail corr 0.434 / amp 1.120 / contrast 1.189; audit boundary 56, **non-manifold 0**; welded GLB boundary 56, **non-manifold 0**, 3 comp; preserve, `inferredFaces=0`, `metric=false`; hashes match | surface qualified |
| A2 candidate experimental | c3 drift egg textured bg | **qualified** 36/36, 912.6 s; gate 7/7, sym 0.0105/0.0228, 1 comp, largest 1.0, vol +1.13%, tex MAE 0.0378, recall 0.998, detail corr 0.739 / amp 0.963 / contrast 0.975; audit boundary 9, **non-manifold 0**; welded GLB boundary 9, **non-manifold 0**, 1 comp; preserve, `inferredFaces=0`, `metric=false`; hashes match | surface qualified |
| A2 candidate experimental | n1 near-flat | refused `align` (no verified pair, 65.4 s) | camera/geometry refusal, no mesh |
| A2 candidate experimental | n2 pastel | refused `align` (no verified pair, 15.0 s) | camera/geometry refusal, no mesh |
| A2 candidate experimental | n3 world room | refused `subject-isolation` (221.9 s, no dense run) | subject-isolation refusal, no mesh |
| B1 baseline default | c2 cushion textured bg | refused `align` (no verified pair, 37.6 s) | shipped v2 camera failure baseline |
| B2 baseline experimental | c2 cushion textured bg | published 36/36, 507.3 s; gate 7/7; **audit non-manifold 2**, **welded GLB non-manifold 2** | legacy extraction defect comparator |

Frozen criteria: criterion 1 (candidate positives) **false** (c1 camera-blocked; c2/c3
true), criterion 2 (negatives refuse) **true**, criterion 3 (clean preservation/baseline
distinctions) **false** (c1 blocked in both candidate and baseline; baseline c2 refusal
true), criterion 4 (native regressions) **true** (41/41), criterion 5 (accounting/evidence)
**true**. Summary: `confirm/summary.json`; strict actual-GLB checks:
`confirm/assessment/glb/*.json`; independent assessments: `confirm/assessment/*.json`;
gate/detail evaluations: `confirm/eval/*.json`; per-arm provenance:
`confirm/provenance/*.json`.

## Remaining blocked / limits

- Production retains the known fan defect. On c2 the candidate removed both non-manifold
  edges with identical positions, 12,122 triangles and 56 boundary edges. This is
  research evidence only. The c1 failure was not retried or tuned.
- `photos-v4` remains experimental; promotion is not claimed.
- In the research implementation, extreme synthetic stress fields are handled by the
  bounded joint search with exact dominance pruning; if a cluster still exceeds the
  search budget, extraction fails closed at `extract` with loop/cell telemetry and no
  mesh is published rather than emitting a non-manifold or fanned surface.
- Raw extracted meshes may still carry misoriented edges (export's existing parity
  orientation pass repairs winding in the GLB); this work changes non-manifold topology,
  not the orientation policy or quality gates.
