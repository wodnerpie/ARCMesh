# W53 conflict-local native CPU extraction candidate

Evaluation-only candidate in an isolated overlay. No production code,
defaults, `AGENTS.md`, W29 gates, or prior artifacts were changed. Artifacts:
`D:/ARCMesh/W53-conflict-local-20261212/` (preregistration, overlay sources,
probe/test/evaluator sources, logs, results, patch). Reusable repo copies:
`tools/w53_conflict_local/` (overlay sources, diagnostic tools, build bats,
`patches/w53_overlay.patch`). W29 source: W52 report
`Docs/07_validation/w52_native_topology_attribution.md`.

## Decision-relevant conclusion

1. **The candidate removes the shared-face non-manifold edges without the
   guarded mode's fan fallback and without its ordinary misorientation
   regression.** On the two retained W29 fields (independent Python audit):
   ordinary non-manifold 2 (legacy) -> 0, duplicates 1 -> 0, misoriented
   139 (legacy) / 140 (guarded) -> **110**; thin-gap non-manifold 2 -> 0,
   duplicates 1 -> 0, misoriented 267 / 244 -> **183**. Boundary edges,
   V/F, vertex- and edge-component counts, pinched vertices, and largest
   component faces (both definitions) are exactly preserved on both fields
   (ordinary 39/45 components, 6 pinches, largest 27849 vertex / 27838 edge;
   thin-gap 199/230, 33 pinches, 137773 / 137633 — the separated small
   piece is preserved, not merged or deleted).
2. **Infeasible loops are resolved jointly, never fanned.** Ordinary: 2
   conflict loops in 2 clusters (max cluster 1) resolved with 2
   shared-face diagonals total. Thin-gap: 1 conflict loop (the upper
   non-manifold cell, length 9) resolved with 1 shared-face diagonal that
   its feasible lower neighbour does not use. `sharedFaceFallbacks == 0`
   on every evaluated field. When no joint assignment exists within budget,
   extraction throws with per-loop cell/edge/key telemetry (fail closed;
   exercised by the budget-0 tests).
3. **Locality is measurable and small.** Candidate vs guarded differs in
   72 triangles (ordinary, 0.25 % of F) and 120 triangles (thin-gap,
   0.08 % of F), exactly matching extractor telemetry; all other triangles
   are the guarded DP triangles byte-for-byte (candidate-off parity is
   byte-identical to production legacy/guarded, §Evidence). Total mesh
   area changes vs guarded by +0.003 % (ordinary) / +0.0004 % (thin-gap);
   vertex positions are unchanged (same crossings, same canonical order).
4. **148/148 frozen gates pass** on the single prospective evaluation
   (fresh analytic fields p1–p6 + scaling series, run once after the
   freeze in `PREREGISTRATION.md`; no tuning afterward). On smooth
   prospective fields the candidate is identical to guarded (0 changed
   triangles, 0 misoriented in all arms); the transformed adjacent-
   infeasible fixture (p6) exercises the joint path: 2 conflict loops in
   one cluster of 2, misoriented 5 -> 0.
5. **Known limitation (reported, not gated as frozen):** in a minority of
   winding-incoherent loops no triangulation is sign-coherent, so a
   minimum-defect triangulation can relocate a misoriented diagonal to a
   different vertex pair. Edge-identity counts vs guarded are 11 (ordinary)
   / 18 (thin-gap) new misoriented edges, while the *count* in the changed
   locality falls (24 vs 54 guarded; 34 vs 95) and the global count falls
   below legacy on both fields. The frozen gate is count-based (see
   preregistration); an edge-identity-subset guarantee would need
   neighbour-global flip coordination and is the next step, not claimed.

## Frozen method

Overlay `marching_cubes.{h,cpp}` (identical copy in
`tools/w53_conflict_local/overlay/`; diff in `patches/w53_overlay.patch`),
new opt-in `conflictLocalTriangulation` (default off). Candidate-off output
is unchanged. Candidate-on:

1. Loops are recorded deferred (cell, cube edges, canonical `EdgeKey`s,
   vertex ids) and first triangulated exactly as the guarded baseline
   (shared-face-diagonal-free interval DP, smallest feasible split).
2. Feasible loops keep that triangulation unless it is degenerate or
   sign-incoherent and a strictly better shared-face-free triangulation
   exists under (degenerate, SF diagonals, sign-boundary, minority flips,
   minority weighted alignment). Perfect loops are preserved exactly.
3. DP-infeasible loops are clustered when they can contend for the same
   shared-face diagonal key and solved jointly by deterministic
   backtracking minimising the summed cost tuple subject to no SF diagonal
   being used by two loops. No fan fallback; unresolved clusters throw
   with cell/loop/key telemetry (default budget 4,000,000 search nodes).
4. Neighbour-aware refinement (<= 4 canonical passes) re-chooses only
   domain-carrying loops (non-perfect feasible + conflict) minimising
   incident misoriented edges (internal sign-boundaries + shared loop
   edges vs neighbours' current flips), preserving SF exclusivity.
   Preserved loops are never touched; emission itself
   (`emitTriangle`) is unchanged.

No face deletion, welding/bridging, support-policy change, or truth input.
Full frozen text, gates, hashes and commands:
`D:/ARCMesh/W53-conflict-local-20261212/PREREGISTRATION.md`.

## Evidence

### Dev tests (pre-freeze, `w53_tests.exe`, 21/21 pass)

Chord fixture in all 48 cube orientations (legacy reproduces non-manifold
in 8; candidate 0 in all, same V/F/boundary, misoriented <= legacy);
adjacent infeasible pair (two length-9 loops sharing a face, each
DP-infeasible; guarded fallbacks 2; candidate cluster of 2, SF total 2,
0 non-manifold) in all 6 axis permutations; single length-8 infeasible
loop resolved (SF = 1, 6 triangles); slab/pinch/sphere/two-sphere controls
including edge-components and pinch counts (candidate pinch fixture:
vertex 1 / edge 2 / pinches 1; candidate+split: 2/2/0) and gap
preservation (no vertices in the gap band); block-size 3/4/8 and
reversed-block-order byte identity; budget-0 fail-closed throws with
`cell (0,0,0)` telemetry on both infeasible fixtures and success on a
feasible-only field; candidate+strict rejected. An exhaustive two-cell
sign-pattern search (1852 adjacent both-infeasible combinations, 116 s)
found no pairwise joint impossibility under SF constraints alone, which
is why fail-closed is exercised through the bounded-search path.

### Prospective evaluation (single frozen run, 10.4 s wall, exit 0)

Independent Python audit (`w53_audit.py`, copied from W52) of every PLY;
legacy byte-parity vs stored W29 meshes verified by SHA-256.

| field | arm | V | F | boundary | nonman | misoriented | dup | vcomp/ecomp (pinch) | largest V/E faces |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| ordinary | legacy | 14795 | 28246 | 1400 | 2 | 139 | 1 | 39/45 (6) | 27849/27838 |
| ordinary | guarded | 14795 | 28246 | 1400 | 0 | 140 | 0 | 39/45 (6) | 27849/27838 |
| ordinary | **candidate** | 14795 | 28246 | 1400 | **0** | **110** | **0** | 39/45 (6) | 27849/27838 |
| thin-gap | legacy | 75959 | 142583 | 9851 | 2 | 267 | 1 | 199/230 (33) | 137773/137633 |
| thin-gap | guarded | 75959 | 142583 | 9851 | 0 | 244 | 0 | 199/230 (33) | 137773/137633 |
| thin-gap | **candidate** | 75959 | 142583 | 9851 | **0** | **183** | **0** | 199/230 (33) | 137773/137633 |

Candidate telemetry: ordinary conflict 2/2 resolved, clusters 2 (max 1),
SF diagonals 2, winding loops 18, changed loops 20, changed triangles 72,
search nodes 266; thin-gap conflict 1/1, clusters 1, SF 1, winding loops
33, changed loops 34, changed triangles 120, nodes 430. Local misoriented
counts (incident to changed vs removed triangles): ordinary 24 vs guarded
54; thin-gap 34 vs 95. Total area: ordinary 4.698538 (legacy 4.694877,
guarded 4.698401); thin-gap 3.938396 (legacy 3.937807, guarded 3.938380).
Degenerate/repeated: 0 in all candidate arms.

Prospective analytic fields p1 sphere, p2 torus, p3 box, p4 two spheres,
p5 ellipsoid: candidate identical to guarded (0 changed, 0 misoriented,
0 non-manifold, boundary 0, components/pinches preserved; p4 exactly 2
components under both definitions, largest 4652/5132 faces). p6
transformed adjacent-infeasible pair: conflict 2/2 in one cluster of 2,
SF 2, changed 6 triangles, misoriented 5 -> 0, boundary 14 preserved.

Runtime/memory (extractor-internal seconds; process peak working set):
ordinary legacy 0.056 s / 17.4 MB, candidate 0.103 s / 28.5 MB; thin-gap
legacy 0.357 s / 60.2 MB, guarded 0.368 s, candidate 0.455 s / 118 MB.
Candidate stores all loop records and domains for non-perfect loops, so
peak memory roughly doubles at thin-gap scale while time grows <= ~1.3x
vs guarded. Scaling series (sphere, candidate): voxel .09/.06/.04/.03 ->
cells visited 32,768 / 110,592 / 512,000 / 884,736; extract 0.010 / 0.034 /
0.064 / 0.173 s; peak working set 14.3 / 14.3 / 24.5 / 38.9 MB; candidate
non-manifold 0 at every resolution, 0 conflict loops (smooth field).

## Gates disposition

148/148 frozen gates pass (`results/w53_evaluation.json`): per-field
non-manifold/duplicate/repeated zero, boundary and V/F preserved, global
misoriented <= legacy, local misoriented count <= guarded locality,
vertex/edge components, pinches and largest faces (both definitions)
preserved, no fan fallback, stats/PLY changed-triangle agreement,
determinism (byte-identical reruns), W29 legacy byte parity, and scaling
non-manifold zero. No W29 gate was modified and no release qualification
is claimed; largest-face-share shortfalls from W52 (many genuine separate
components, incl. the thin-gap small piece) are unchanged by design —
the candidate neither deletes nor merges components.

## Limitations

- Edge-identity relocation of misoriented diagonals persists where no
  sign-coherent triangulation exists (counts above). A subset guarantee
  vs legacy/guarded would require coordinating flip decisions across
  neighbouring loops globally; candidate refinement is local and
  count-minimising only.
- Candidate-on stores every loop record: peak memory ~2x legacy on
  thin-gap (118 MB vs 60 MB process peak). A production version should
  store records only for loops that are non-perfect or conflict-adjacent
  (streaming the rest), which the locality analysis permits but this
  overlay does not implement.
- Smooth prospective fields have no conflict loops and no winding defects
  in any arm, so they verify preservation, not resolution strength; the
  resolution evidence is p6, the dev adjacent-pair/chord suites, and the
  two W29 fields.
- Signed volume of these open meshes is not interpreted (W52 caveat);
  PLY positions are float32 as in W52.

## Commands and timings

Every shell command was wall-timed. Slowest single command: the exhaustive
two-cell pattern search, 116.2 s (dev only). Compiler builds ~9.8–11.8 s
each (nine builds total across probe/tests/prospective, D and repo copies,
objects confined to `D:/ARCMesh/W53-conflict-local-20261212/build/`; repo-root
`.obj` files retain their pre-W53 timestamps and were not touched).
Evaluation runner: 10.4 s. Dev tests run: 0.27–0.29 s. Independent audits
are inside the evaluation wall time. Exact commands:

```text
tools/w53_conflict_local/build_probe.bat && tools/w53_conflict_local/build_tests.bat && tools/w53_conflict_local/build_prospective.bat
build/w53_tests.exe
python probe/w53_evaluate.py
build/w53_native_probe.exe <field.tsdf> <legacy|guarded|candidate> 1.1 [out.ply]
```

## Decisive next step

Adopt the overlay behind the existing opt-in flag only after a production
hardening pass (separate authorised workstream): (1) stream loop records so
only non-perfect/conflict-adjacent loops are retained (removes the ~2x peak
memory), (2) decide the edge-identity winding policy with neighbour-global
flip coordination if a subset guarantee vs legacy is required, and
(3) re-run this frozen evaluation unchanged. Do not enable by default on
this evidence alone, and do not tune the W29 face-share gate: the
candidate's component preservation is the correct behaviour there.
