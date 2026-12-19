# W54 orientation-only repair of the W53 candidate (evaluation only)

Isolated native C++20 candidate in `tools/w54_orientation_fix/`. No
production code, defaults, `AGENTS.md`, W29/W53 gates, or prior artifacts
changed; nothing deleted. Build/evidence artifacts:
`D:/ARCMesh/W54-orientation-20261212/` (preregistration, build, logs,
fixtures, results). Inputs were read-only: the W53 prospective candidate
PLYs plus legacy/guarded PLYs as baseline references. No TSDF extraction
was rerun. Frozen record: `PREREGISTRATION.md` in that directory (gates,
inputs, code/command hashes frozen before the single prospective run).

## Decision-relevant conclusion

1. **The orientation-only fix takes both W53 candidates to zero
   misoriented edges, flipping only 64 (ordinary) / 104 (thin-gap) faces.**
   Ordinary: 110 -> **0** misoriented; thin-gap: 183 -> **0**. Newly
   misoriented edge identities vs legacy **and** vs guarded separately:
   **0 / 0** on both fields (the output misoriented set is empty, so no
   relocation of the kind W53's count gates masked: 12/19 new edges vs
   legacy, 11/18 vs guarded, are all gone). Independent Python audit of
   every PLY confirms: 0 non-manifold, 0 duplicates, 0 repeated, boundary
   edge *set* identical to the candidate input (counts 1400 / 9851 also
   equal legacy), V/F, vertex/edge components, pinches and largest-component
   faces exactly preserved (ordinary 39/45, 6 pinches, 27849/27838;
   thin-gap 199/230, 33 pinches, 137773/137633). Header and vertex-block
   bytes are byte-identical to the inputs; only flipped faces swap two
   indices. Output SHA-256: ordinary
   `617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d`,
   thin-gap `abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4`
   (reruns byte-identical).
2. **185/186 frozen gates pass** on the single prospective run (6.3 s
   wall). The one failure is bookkeeping, not mesh quality:
   `global:manifest_matches_frozen` — the frozen fixture generator writes
   the token `success` for success fixtures while the frozen evaluator
   expectation is `W54_OK`. Every substantive gate (all 56 W29 gates, all
   119 success-fixture gates, all 9 fail-closed gates except this manifest
   string comparison) passes; the three fail fixtures fail closed with the
   frozen codes and create no output. Per the frozen protocol there was
   no retry or tuning after the run, so the recorded disposition is
   **185/186 with this named failure**, not 186/186.
3. **Winding consistency does not repair geometry (reported separately).**
   After the fix, 64 (ordinary) / 104 (thin-gap) faces disagree with their
   stored vertex normals — exactly the flipped faces: W53 emission had
   oriented every face toward the stored (field-gradient) normals
   individually, so parity consistency necessarily flips the minority side
   of each defective patch away from its local stored-normal agreement.
   Sharp-fold interior edges (adjacent geometric normals dot < 0) are
   unchanged at 133 / 276, and zero-area degenerate faces are 0 before and
   after. These are local geometry/evidence conflicts the flip cannot fix;
   they are quantified in the tool reports, not hidden by the winding gates.

## Frozen method

`w54_orient.hpp` + `w54_tool.cpp` (byte-copy PLY output). Per edge-connected
patch (faces joined by shared edges; vertex sharing alone does not join
patches, so pinches stay independent): solve the directed-edge parity system
`x_f xor x_g = d_f xor d_g xor 1` for each interior (incidence-2) edge by
canonical-order BFS (unique up to one global flip); choose the global sign
only from supported stored-normal evidence `sum dot(geometricNormal_f,
storedFaceNormal_f)` (Kahan sum in canonical face order; negative flips the
patch). Fail-closed with named codes and no output PLY on: empty / bad-index /
non-finite / repeated-index / duplicate-triangle inputs, incidence > 2,
parity conflict (nonorientable), and zero/tied patch evidence. Boundaries
impose no constraint. Positions, normals, attributes and unoriented triangle
identities are preserved exactly; no bridges, deletion or geometry edits.
Canonical (position-sorted) ordering makes the result invariant under
vertex/face permutation and cyclic index rotation.

## Evidence

### Dev tests (pre-freeze, `w54_tests.exe`, 26/26 pass)

Closed octahedron; inner cavity (outer outward + inner inward restored
independently, analytic-gradient sign verified on every face); disconnected
pieces with opposite base assignments; open sheet (exact boundary-set
preservation); mixed local normals (majority sign kept, disagreement
reported); pinch (vertex=1 / edge=2 / pinches=1, both pieces restored);
Möbius strip fail-closed `W54_FAIL_NONORIENTABLE_CONFLICT`; incidence>2
fail-closed; all-zero and missing normals fail-closed `W54_FAIL_ZERO_EVIDENCE`;
permutation determinism (identical orientation map); degenerate face counted
while winding still solved; bent-strip sharp-fold diagnostic > 0 with winding
consistent; duplicate/repeated-index fail-closed. A dev PLY pass over copies
in `dev_fixtures/` (never the W53 inputs) repaired all success fixtures with
analytic sign correct everywhere.

### Prospective evaluation (single frozen run, 6.288 s wall, exit 3 from the one manifest gate)

Independent audit `w54_audit.py` of every input/output PLY; input hashes
verified against the freeze (all six arms).

| field | arm | V | F | boundary | nonman | misoriented | dup | vcomp/ecomp (pinch) | largest V/E faces |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| ordinary | legacy | 14795 | 28246 | 1400 | 2 | 139 | 1 | 39/45 (6) | 27849/27838 |
| ordinary | guarded | 14795 | 28246 | 1400 | 0 | 140 | 0 | 39/45 (6) | 27849/27838 |
| ordinary | candidate (W53) | 14795 | 28246 | 1400 | 0 | 110 | 0 | 39/45 (6) | 27849/27838 |
| ordinary | **W54 fixed** | 14795 | 28246 | 1400 | **0** | **0** | **0** | 39/45 (6) | 27849/27838 |
| thin-gap | legacy | 75959 | 142583 | 9851 | 2 | 267 | 1 | 199/230 (33) | 137773/137633 |
| thin-gap | guarded | 75959 | 142583 | 9851 | 0 | 244 | 0 | 199/230 (33) | 137773/137633 |
| thin-gap | candidate (W53) | 75959 | 142583 | 9851 | 0 | 183 | 0 | 199/230 (33) | 137773/137633 |
| thin-gap | **W54 fixed** | 75959 | 142583 | 9851 | **0** | **0** | **0** | 199/230 (33) | 137773/137633 |

Tool telemetry: ordinary 45 patches, 64 flips, solve 24.3 ms, peak working
set 15.5 MB, extra-bytes estimate 4,677,636 (165.6 B/face), stored-disagree
64, sharp-fold edges 133, degenerate 0, area 4.698538 (unchanged). Thin-gap:
230 patches, 104 flips, solve 153.6 ms, peak 59.0 MB, extra 23,589,970
(165.4 B/face), stored-disagree 104, sharp-fold 276, degenerate 0, area
3.938396 (unchanged). Every one of the 45/230 patches had supported
(nonzero) stored-normal evidence — no zero-evidence patch occurred in the
W53 inputs, and no patch was nonorientable (parity system consistent
everywhere). Determinism reruns byte-identical on both fields.

Fresh analytic fixtures (generated during the run; independent analytic
gradient sign on every face):

| fixture | outcome | analytic sign | notes |
|---|---|---|---|
| f1_sphere | repaired, 0 misoriented | all correct | 113 flips of 320 |
| f2_two_spheres | repaired | all correct | 2 patches, per-piece signs |
| f3_cavity | repaired | all correct | outer outward, inner inward |
| f4_open_sheet | repaired | all correct | boundary set preserved |
| f5_torus | repaired | all correct | genus-1 closed, 0 misoriented |
| f6_mobius_fail | exit 3, no output | — | `W54_FAIL_NONORIENTABLE_CONFLICT` |
| f7_incidence_fail | exit 3, no output | — | `W54_FAIL_INCIDENCE_GT2` |
| f8_zero_fail | exit 3, no output | — | `W54_FAIL_ZERO_EVIDENCE` |
| f9_mixed_sphere | repaired | all correct | majority sign; 44 stored-disagree faces reported |
| f10_pinch | repaired | all correct | vertex 1 / edge 2 / pinches 1 preserved |

Fixture input/output SHA-256 (full list also in
`results/w54_evaluation.json`): f1 `6ac53813…`/`a563ad4f…`,
f2 `d37e458b…`/`ba8d17a1…`, f3 `a9240d9e…`/`2e8f773c…`,
f4 `562ef864…`/`7559beca…`, f5 `673dddbf…`/`6a9857d9…`,
f6 `ff515638…`/none (fail-closed), f7 `45fa1635…`/none,
f8 `f1a2953b…`/none, f9 `7655e0a2…`/`3a8921f2…`, f10 `11c50dfb…`/`6dd231a2…`.

## Gates disposition

**185/186 frozen gates pass** (`results/w54_evaluation.json`). Failed:
`global:manifest_matches_frozen` (generator token `success` vs frozen
expectation `W54_OK`; see conclusion 2 — recorded as-is, no retry). All
W29 gates pass, including misoriented-zero, zero newly misoriented edge
identities vs legacy and vs guarded separately, exact topology/byte
preservation, determinism, and the extra-bytes (<=512 B/face; actual ~165)
and peak-working-set (<=1 GB; actual <=59 MB) bounds. All analytic-sign,
fail-closed (exit 3 / no output / frozen code), and preservation fixture
gates pass. No W29/W53 gate was modified and no release qualification is
claimed.

## Limitations

- Flipped faces (64/104) disagree with stored normals after the fix, and
  sharp-fold edges (133/276) are untouched: the mesh is winding-consistent
  but locally folded geometry remains. Stored-normal disagreement is the
  right separate diagnostic; repairing foldovers needs geometry work, not flips.
- The global sign evidence is the mesh's stored vertex normals (field
  gradient from extraction). Where those normals are themselves locally
  wrong (f9-style corruption), the solver follows the patch majority and
  reports the disagreement count; it cannot detect a majority-wrong normal
  field. Analytic verification here is against the fixtures' known fields.
- Fail-closed is whole-mesh: one nonorientable patch, one incidence>2 edge,
  or one zero-evidence patch rejects the entire input (with telemetry). A
  production integration should decide whether to quarantine per-patch
  instead; that policy is not tested here. Neither case occurred in the
  W53 candidate inputs.
- PLY support is the frozen subset (binary_little_endian, float32 vertex
  properties, uchar/uint triangle lists, exact file size); other PLY
  variants are rejected rather than approximated.
- Signed volume of these open meshes is not interpreted (W52/W53 caveat).

## Commands and timings

Every shell command was wall-timed; total timed shell time ~29.4 s.
Slowest single command: the prospective evaluation, 6.288 s. Compiler
builds (objects only under `D:/ARCMesh/W54-orientation-20261212/build/`):
tool 5.225 s, tests 5.146 s (+4.466 s rebuild after dev fixes), fixtures
3.411 s (+2.849 s rebuild). Dev tests 0.083 s per run; dev fixture/tool/audit
pass 0.481 s; all other probes/audits <= 0.2 s each. Exact commands:

```text
tools/w54_orientation_fix/build_tool.bat && tools/w54_orientation_fix/build_tests.bat && tools/w54_orientation_fix/build_fixtures.bat
build/w54_tests.exe
python tools/w54_orientation_fix/w54_evaluate.py    (THE single prospective run)
build/w54_tool.exe <in.ply> <out.ply> <report.json> (called by the runner)
build/w54_fixtures.exe <fixturesDir>                (called by the runner)
```

Frozen source hashes are recorded in the preregistration (w54_orient.hpp
`45c1639e…`, w54_tool.cpp `d748b3d4…`, w54_evaluate.py `aa8ca17b…`,
w54_tool.exe `4edc4947…`, w54_fixtures.exe `590b72b8…`).

## Decisive next step

Orientation repair is proven on the W53 candidates with zero edge-identity
relocation, so the remaining decision is integration policy, in a separate
authorised workstream: (1) adopt the solver as an opt-in post-extraction
pass (fail-closed whole-mesh behaviour, or per-patch quarantine — decide
explicitly), (2) fix the fixture-manifest token (`success` vs `W54_OK`) and
rerun the frozen evaluation under a fresh freeze if an exact 186/186
bookkeeping record is required, and (3) treat the 64/104 stored-disagree
faces and 133/276 sharp-fold edges as the next geometry-quality target in
the extractor itself. Do not enable by default on this evidence alone.
