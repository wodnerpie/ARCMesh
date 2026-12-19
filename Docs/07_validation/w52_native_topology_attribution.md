# W52 native topology attribution — W29 non-manifold edges and largest-face share

Evaluation-only attribution. No production code, gates, or defaults were
changed. Artifacts: `D:/ARCMesh/W52-topology-attribution-20261212/`
(preregistration, hashes, probe sources/logs, independent-audit results).
W29 source: `D:/ARCMesh/W29-topology-admission-20261211/REPORT.md` lines 92-105.

## Decision-relevant conclusion

1. **The 2 non-manifold edges on each of ordinary-ring24 and
   thin-gap-small-part-32 are caused by extraction, specifically the
   historical fan-from-`loop[0]` triangulation in
   `Extractor::extractCell` (`src/geometry/marching_cubes.cpp`).**
   Each defect is a pair of incidence-4 edges on one shared cube face,
   created by a planar triangle lying in that face being emitted by
   *both* neighbouring cells, plus one off-face fan triangle from each
   cell on each of two of its edges. Filtering removed 0 faces and PLY
   serialization is byte-faithful, so neither caused them (evidence
   below). The later `forbidSharedFaceDiagonals` guard (default off,
   current code) removes both edges on both retained fields with the
   same vertex set and triangle count — but see the infeasibility
   caveat: on thin-gap the upper cell's loop has *no*
   shared-face-diagonal-free triangulation, so non-strict guarded mode
   relies on one-sided avoidance plus a counted fan fallback.
2. **The largest-face-share failures are not caused by the fan chord,
   filtering, serialization, or an audit miscount.** Independent
   recomputation matches native `audit.json` exactly on every integer.
   The shortfall is many genuinely separate, supported components
   outside the largest vertex-component: ordinary 397 faces in 38
   components (largest outsider 72 faces, 31 components ≤ 8 faces);
   thin-gap 4810 faces in 198 components, of which the genuine
   separated small-sphere piece is 3266 faces / 2.2499 % of area
   (exactly the W29 qualitative figure) and 169 components are ≤ 8
   faces. Face share is lower than area share (ordinary 0.985945 vs
   0.989009; thin-gap 0.966265 vs 0.969913) because the outsiders are
   tiny in area.
3. **The audit's vertex-component definition masks pinches but makes
   the face-share gate *easier*, not harder.** Edge-connected
   components split vertex-touching fans: ordinary 39 →
   45 components, largest faces 27849 → 27838 (−11, 6 pinched
   vertices); thin-gap 199 → 230, largest 137773 → 137633 (−140,
   33 pinched vertices). Under edge-components the face shares would
   be 0.985555 and 0.965283 — still failing 0.99, by slightly more.
   The ≤ 8-face fragment count rises 31 → 37 and 169 → 198.
   `splitDiagonalEdgeFans` reproduces the edge-component counts
   exactly when its welded vertices are split (see probe table).
4. Misoriented edges (ordinary 139, thin-gap 267) are a separate
   incidence-2 same-direction census; independent direction counts
   match native exactly. They are not the non-manifold edges
   (incidence histogram is only {1, 2, 4} on both meshes: no
   incidence-3 edges at all).

## Frozen method

`PREREGISTRATION.md` in the W52 artifact directory was written before
any W52 metric code ran on the meshes, freezing hypotheses H1–H6,
parity criteria (every integer in native `audit.json` must match
exactly; fractions/volume within float tolerance), and input hashes
(`input_hashes.json`). Permitted inputs only: retained W29 synthetic
development-positive `eval-ordinary-ring24` and
`eval-thin-gap-small-part-32` mesh/field/audit artifacts (seals in W29
preregistration: `positive`, `positive, small part + gap`). The
closed-positive mesh was **not** read; its recorded numbers are used
only arithmetically. No reserved/comparison/negative/real/W5/blind
data was opened. W29 extraction config recovered from retained logs:
`--extract-min-weight 1.1 --extract-component-support`, removed 0
components/faces on both runs — so the probe uses `minWeight = 1.1`.

## Evidence

### Independent audit vs native (parity)

Independent stdlib Python PLY reader/auditor
(`probe/w52_audit.py`, no production code imported) vs each run's
`native/dense/audit.json`: **all integers match exactly** on both
meshes — V, F, E, boundary, non-manifold, misoriented, repeated-index,
Euler, vertex-components, largest-component faces/fraction,
≤ 8-face components. Float area shares reproduce W29 REPORT values
(ordinary area 0.989009, thin-gap 0.969913). Duplicate-triangle census:
exactly **1 extra duplicate triangle** on each mesh (the shared-face
planar triangle, counted twice). Zero-area degenerate triangles: 0.
Repeated-index triangles: 0 (so the audit's `F` denominator includes
no phantom faces here). Duplicate vertex records: 0.

| mesh | V | F | E | boundary | non-manifold | misoriented | vertex-comp | edge-comp | largest face (vertex) | largest face (edge) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ordinary | 14795 | 28246 | 43067 | 1400 | 2 | 139 | 39 | 45 | 27849 (0.985945) | 27838 (0.985555) |
| thin-gap | 75959 | 142583 | 218798 | 9851 | 2 | 267 | 199 | 230 | 137773 (0.966265) | 137633 (0.965283) |

### Exact incident faces and local configuration

Both meshes: the 2 non-manifold edges are incidence **4** (2 forward /
2 backward ordinary edge 1; thin-gap edges 4/0 and 1/3), both endpoints
on one axis-aligned grid plane, and the incident faces form two pairs
(one fan triangle from the cell below and one from the cell above on
each edge) straddling that plane, sharing one planar triangle that
was emitted twice, once by each cell.

Ordinary (voxel size 0.022593463968229411; shared sample plane z = 227,
cells (13,−37,226) below and (13,−37,227) above):

- Edge A: vertices 9137–9142, incidence 4, faces 17541, 17542, 17545,
  17546. Endpoints are x-edge crossings (13,−37,227) and (13,−36,227).
- Edge B: vertices 9137–9337, incidence 4, faces 17542, 17543, 17546,
  17547. Other endpoint is y-edge crossing (14,−37,227).
- Faces 17542 and 17546 are the *same* triangle (9137, 9337, 9142),
  entirely in the z = 227.5·voxel face plane (area 6.65e-5).
  Face 17541 (third vertex 9141, z-crossing below) and 17545 (third
  9144, above) share edge A; faces 17543 (third 9336, below) and
  17547 (third 9338, above) share edge B. The third edge of the
  duplicated planar triangle (9142–9337) has incidence 2, so only
  two edges are counted non-manifold.

Thin-gap (voxel size 0.0092179060602920592; shared sample plane
z = 267, cells (−4,−46,266) below and (−4,−46,267) above):

- Edge A: vertices 35543–35547, incidence 4 (all forward), faces
  67383, 67384, 67390, 67391. x-edge crossings (−4,−46,267),
  (−4,−45,267).
- Edge B: vertices 35543–36089, incidence 4, faces 67384, 67385,
  67391, 67392. Other endpoint y-edge crossing (−3,−46,267).
- Faces 67384 and 67391 are the same planar triangle
  (35543, 35547, 36089) in the z = 267.5·voxel plane (area 7.84e-6);
  dropped/raised third vertices 35546/36088 (below) and 36094/36090
  (above) supply the other incident faces.

This is exactly the configuration described in the guard's own code
comment (`marching_cubes.cpp` lines 530–533): a loop diagonal joining
two crossings of the same cube face lies on the shared face; the
neighbouring cell emits the same chord, giving incidence 4. Here the
fan from loop[0] (vertex 9137 / 35543 is loop[0] for both cells)
emits diagonals 9137–9142 and 9137–9337, forming the planar face
triangle in both cells.

### Native-seam probe (actual extractor, retained fields, CPU-only)

`probe/w52_native_probe.cpp` loads the retained `field.tsdf`
(replica reader with FNV checksum verification; block counts and
voxel sizes match `voxel.json`) and calls the real
`extractSurface`/`auditMesh`/`writePly` compiled from current
sources. Legacy arm (defaults + `minWeight = 1.1`) reproduces both
retained `mesh.ply` files **byte-for-byte** (ordinary SHA-256
`de942eea…`, thin-gap `2bef736d…` — see `input_hashes.json`). This
single fact refutes serialization (H4) and filtering (H3: the probe
does no pruning, yet matches a mesh whose recorded pruning removed
0) as causes, and pins the defect to extraction defaults.

| field | arm | V | F | non-manifold | misoriented | vertex-comp | largest faces | fallbacks / infeasible | fan splits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ordinary | legacy | 14795 | 28246 | 2 | 139 | 39 | 27849 | 0 / 0 | 0 |
| ordinary | guarded | 14795 | 28246 | **0** | 140 | 39 | 27849 | 2 / 2 | 0 |
| ordinary | split | 14806 | 28246 | 2 | 139 | 45 | 27838 | 0 / 0 | 11 |
| ordinary | both | 14806 | 28246 | 0 | 140 | 45 | 27838 | 2 / 2 | 11 |
| thin-gap | legacy | 75959 | 142583 | 2 | 267 | 199 | 137773 | 0 / 0 | 0 |
| thin-gap | guarded | 75959 | 142583 | **0** | 244 | 199 | 137773 | 1 / 1 | 0 |
| thin-gap | split | 76023 | 142583 | 2 | 267 | 230 | 137633 | 0 / 0 | 64 |
| thin-gap | both | 76023 | 142583 | 0 | 244 | 230 | 137633 | 1 / 1 | 64 |

Independent Python audit of the probe PLYs agrees with native
`auditMesh` on the guarded/split outputs (boundary, misoriented,
components, non-manifold). Split-arm vertex-components equal the
independent edge-components (45 / 230) and largest faces equal the
edge-component largest (27838 / 137633), cross-validating both
definitions. No degenerate triangles in any arm.

Infeasibility detail (strict arm throws per-loop telemetry):

- Ordinary: first infeasible loop is cell **(8,−35,226)**, loop
  length 8 — *not* the non-manifold site. At the non-manifold site
  the guarded output contains the shared-face planar triangle
  **0 times** (legacy: 2), proving both site loops were
  DP-triangulated without shared-face diagonals. The second
  infeasible loop is elsewhere; its fallback creates no
  non-manifold edge in the measured output.
- Thin-gap: first infeasible loop is cell **(−4,−46,267)** — exactly
  the upper non-manifold cell, loop length 9, edges
  `0 4 10 3 7 11 1 5 9`. Guarded output contains the planar triangle
  **once** (legacy: twice): the infeasible cell falls back to the
  fan, the feasible lower cell avoids the chord. Strict mode on
  this field therefore throws; non-strict guarded mode is
  manifold here by one-sided avoidance, not by a legal
  triangulation of that loop (none exists).

### Largest-face-share decomposition

Ordinary — outside largest vertex-component: 397 faces / 28246
(1.4055 %). Components outside: 38; ≤ 8 faces: 31 components /
152 faces; > 8 faces: 7 components / 245 faces; largest outsider
72 faces (0.2549 % face, 0.2452 % area). Reaching 0.99 would need
115 of those 397 faces inside the largest component. There is no
single floater; `extract-support.json` agrees component-for-component
(top faces/areas 27849/4.643275, 72/0.011510, 42/0.007313) and records
all 38 non-largest components retained by weight.

Thin-gap — outside: 4810 faces (3.3735 %). Rank-2 component:
3266 faces (2.2906 % face), area 0.088595 = **2.2499 % of total area**
—the W29 small-sphere piece, centroid (0.015, −0.436, 2.491). It is
67.9 % of outside faces and 74.8 % of outside area. Remaining
1544 faces sit in 197 components (169 ≤ 8 faces, 667 faces total in
≤ 8-face components). Reaching 0.99 would need 3385 more faces in
the largest component — impossible without deleting the genuine
small piece and most fragments. Face-share gate failure here is
dominated by *correctly preserved* separated geometry.

Closed-positive comparator (recorded W29 numbers only, mesh not
read): largest 51827 / 52351 = 0.989991; 0.99 × 52351 = 51827.49, so
it misses the frozen face-share gate by **one face** while its area
share is 0.996200. Recorded misoriented = 267, boundary = 385.

## Analytic regressions (all pass)

Native seam (`probe/w52_analytic_tests.cpp`, exit 0, 11 checks):
closed analytic sphere (boundary 0, 1 component, guarded
non-manifold 0, same V/F); open slab quad (4 boundary edges,
0 non-manifold); diagonal-fan pinch (legacy vertex-audit merges to
1 component with 0 edge-non-manifold; split gives 2, one split);
two-cell shared-face chord (legacy reproduces 2 non-manifold edges;
guarded 0 at identical V/F); two separated spheres including a
small piece (exactly 2 components legacy and guarded+split,
boundary 0, no vertices in the axial gap band — genuine separated
thin pieces preserved).

Independent auditor definitions (`probe/w52_definition_tests.py`,
8 checks): closed tetrahedron manifold/Euler 2; open quad boundary;
three-triangles-on-one-edge incidence-3 non-manifold;
vertex-touching tetrahedra (vertex-comp 1, edge-comp 2, one pinched
vertex, 0 non-manifold — the audit-masking case);
disconnected big+small tetrahedra (2 components under both
definitions, small piece separate); duplicated face (1 extra
duplicate, its 3 edges incidence 3 — deduplication alone does not
make it manifold); repeated-index triangle (skipped by edge census
but retained in the face-share denominator, a pure definition
effect worth 4/5 vs 1 in the fixture, zero effect on the W29 meshes
where repeated = 0); flipped face (3 misoriented, 0 non-manifold).

## Attribution by stage

| stage | verdict | evidence |
|---|---|---|
| Extraction (fan triangulation) | **cause of both non-manifold pairs** | planar shared-face triangle emitted by both cells; legacy probe byte-identical; guarded arm 0 at same V/F; analytic chord fixture |
| Extraction (vertex welding at support boundary) | cause of pinches (not counted non-manifold) | 6 / 33 pinched vertices; split arm separates them, reproducing edge-component counts |
| Component filtering | **not a cause** | removed 0/0 in both retained runs; no-pruning probe is byte-identical to retained mesh |
| PLY serialization | **not a cause** | probe `writePly` output byte-identical to retained files; independent parse matches audit exactly |
| Audit counting | **not a miscount**; definition choice affects components | all integers reproduced independently; vertex- vs edge-components differ by pinches and *raise* largest face share (11 / 140 faces) |
| Largest-face-share gate failures | definitional consequence of many supported separate components (+ genuine small piece on thin-gap) | decomposition above; guarded/split arms leave shares essentially unchanged (split lowers them to the edge-component values) |

## Hypotheses disposition

H1 confirmed (fan shared-face chord, incidence 4, common grid plane,
guarded counterfactual removes). H2 confirmed as a separate
phenomenon (pinches merge under vertex-components; they produce no
edge-non-manifold). H3 refuted (removed 0; pruning-identity probe).
H4 refuted (byte-identical PLY; exact independent parity).
H5 confirmed with direction corrected: vertex-component definition
inflates largest face share slightly, so it cannot explain failing
0.99. H6 confirmed (misoriented census independent and exact;
non-manifold edges have incidence 4, not 2).

## Limitations

- The probe compiles current extraction sources (post-W29 guard
  options added, still default-off). Legacy-default output is
  byte-identical to the W29 meshes, so the W29-relevant path is
  unchanged in effect; guarded/split arms are counterfactuals on
  the identical retained fields, not production reconstructions.
- Guarded non-strict mode is not a proof of manifoldness: thin-gap's
  upper site loop is DP-infeasible and falls back (counted); strict
  mode throws there. A universally safe fix needs neighbour-
  coordinated triangulation for infeasible loops, which does not
  exist in the current code.
- PLY positions are float32; topology is index-based and unaffected.
  Signed volume of these open meshes (ordinary ≈ −0.798 in both
  arms) is reported for parity only, not interpreted as a closed-
  surface orientation claim.
- Edge-component definition here joins faces sharing a mesh edge;
  faces meeting only at a vertex are separate — the standard
  distinction the split arm implements geometrically.
- Compiler builds dropped `.obj` byproducts in the repo root
  (visible in `git status`); no source file was edited by W52 and
  nothing was deleted, per instructions. The repo tree was already
  heavily dirty before W52.

## Commands and timings

Every shell command was timed (subprocess wall clock). Slowest
single commands were compiler invocations (~9.7–10.4 s each; six
builds total ≈ 60 s of the ≈ 80 s measured shell time). Extraction
probe arms: ordinary legacy 0.14 s, ordinary arms 0.45 s total,
thin-gap arms 2.83 s total (extraction itself ≤ 0.46 s/arm).
Independent audits: 0.24 s (ordinary), 1.24 s (thin-gap).
Analytic tests build 8.3 s + run 0.16 s; definition tests 0.05 s.
Exact commands are in `logs/` and section form below; artifacts in
`probe/` are reusable as-is.

```text
python probe/w52_audit.py <mesh.ply> --native-audit <audit.json> --voxel-size <v> --out results/<name>_independent.json
probe/build_probe.bat   (cl /std:c++20, current src/geometry/*.cpp)
w52_native_probe.exe <field.tsdf> <legacy|guarded|split|both|strict> 1.1 [out.ply]
probe/build_analytic_tests.bat && w52_analytic_tests.exe
python probe/w52_definition_tests.py
```

## Decisive next step

Do not tune the 0.99 face-share gate to make W29 pass: on thin-gap
the shortfall is mostly the genuine 6 mm-gap small piece plus 169
supported ≤ 8-face fragments, and on closed-positive it is one face.
The actionable defect is the fan chord. Next engineering step
(separate authorized workstream, not done here): enable
`forbidSharedFaceDiagonals` (non-strict) by default in the extract
stage **and** add neighbour-coordinated handling or an explicit
fallback budget for DP-infeasible loops (thin-gap proves they occur
on sought-after positives; strict mode currently throws), then
re-measure the same two retained fields plus the analytic chord/
pinch fixtures. In parallel, report topology with **both**
vertex- and edge-component largest shares (or adopt the split-fan
output as the component definition) so pinches stop masquerading as
main-shell faces — W29's 27849/137773 largest counts include
11/140 pinched faces that are not part of the main sheet.
