# W55 combined extraction+orientation adapter (evaluation only)

Isolated native C++20 candidate in `tools/w55_combined/`. No production
code, defaults, `AGENTS.md`, W29/W53/W54 gates or prior artifacts changed
(W54 frozen **185/186 stands**; its evidence was preserved, not rerun);
nothing deleted. Build/evidence artifacts:
`D:/ARCMesh/W55-combined-20261212/` (preregistration with frozen code/input/
gate hashes, build, logs, fixtures, results incl. `SHA256SUMS`, LF, 59
entries). Inputs: fresh synthetic scalar fields only; no retained, real,
closed, reserved, negative, W5, blind or GPU data was accessed.

## Decision-relevant conclusion

1. **The combined in-memory path works as specified on every field it
   actually processed.** Opt-in adapter (`w55_adapter.hpp`): W53
   conflict-local extraction -> float32 view (no PLY between stages) ->
   W54 parity solver -> flips applied to Mesh triangles only, then atomic
   serialisation (`writeMeshAtomic`: sibling temp + `MoveFileExW`
   replace/write-through). Disabled parity is byte-identical to direct
   `extractSurface` (gate-pass on all 7 fields, empty q7 included);
   enabled output is exactly equal to the independent staged comparator
   (directed triangles + vertex block) on q1–q6. All produced outputs:
   0 non-manifold, 0 duplicates, 0 repeated, 0 misoriented; boundary edge
   sets, vertex/edge components, pinches, largest-component faces, V/F,
   header bytes, vertex blocks and unoriented multisets preserved exactly
   across orientation; deterministic reruns byte-identical.
2. **155/180 frozen gates pass** on the single prospective run (1.94 s
   wall, exit 3). Preflight passed (the W54 `success` vs `W54_OK` failure
   mode is structurally excluded: generator and consumer share one
   canonical `W55_*` vocabulary, strictly preflighted before measurement).
   The 25 failures are dispositioned below; per protocol there was **no
   tuning or retry**, so the record is **155/180 with named failures**,
   not a pass. No W29 gate was modified and no release qualification is
   claimed.
3. **Fail-closed behaved correctly everywhere it was exercised**,
   including catching a bad prospective field (q7): extraction conflict
   budget-0 -> `W55_FAIL_EXTRACTION`, 1-byte orient budget ->
   `W55_FAIL_BUDGET_BEFORE_ALLOC` (pre-solve, checked 286 B/face upper
   bound), Mobius/incidence/zero-evidence ->
   `W55_FAIL_ORIENTATION_*`; all 5 controls exit with canonical codes and
   create no output PLY (10/10 gates). Dev tests additionally prove a
   pre-existing destination sentinel survives a failed orientation
   untouched and is atomically replaced only on success.

## Frozen method

Adapter `combine(field, options)`: disabled = extraction pass-through.
Enabled requires `conflictLocalTriangulation=true` (else
`W55_FAIL_INVALID_CONFIG`), extracts, budget-preflights orientation
allocation (checked arithmetic, E <= 3F worst case = 286 B/face; overflow
or over-budget refuses before the solver runs), solves parity from the
float32 view, verifies the solver's logical estimate against the bound,
and flips triangles only. `orientInMemory` exposes the same seam for
analytic controls. Any failure returns an empty mesh + canonical code.

Fixture contract (`w55_contract.py`): strict JSON manifest
(`version` + `fixtures[{name,expected}]`); duplicate JSON keys, duplicate/
missing/unexpected fixtures, malformed names/tokens and unexpected fields
all reject with named `CONTRACT_*` errors. Canonical tokens mirror
`w55_adapter.hpp` exactly (parity-tested). Both historical W54 tokens
(`success`, `W54_OK`) are rejected as malformed — regression-covered.

## Evidence

### Dev tests (pre-freeze)

`w55_tests.exe` **30/30 PASS**: disabled parity (sphere + adjacent pair);
enabled == staged in-memory and == staged PLY-roundtrip comparator;
vertex attributes and unoriented faces unchanged across orientation;
adjacent pair 0 non-manifold / 0 misoriented after orientation (2 conflict
loops resolved pre-orientation); analytic sign on smooth sphere; cavity
(2 closed components, outer outward / inner inward analytic sign);
open sheet (exact boundary set preserved); separated small piece (exactly
2 components, no bridging); tiny-budget refusal pre-solve; upper-bound
formula (286 B/face) and overflow refusal; extraction budget-0 fail-closed;
invalid-config refusal; Mobius fail-closed; atomic sentinel survival +
replacement; permutation invariance of the orientation map; determinism.
`w55_contract_tests.py` **21/21 PASS**: valid manifest accepted; both
historical tokens rejected; missing/duplicate/unexpected/malformed cases
detected; C++<->Python vocabulary parity; real generator binary manifest
consumed exactly by the preflight.

### Prospective evaluation (single frozen run, 155/180)

Independent Python audit (`w55_audit.py`) of every PLY; staged comparator
runs inside the prospective binary as an independent path.

| field | V | F | boundary | mis before -> after | flips | sharp folds (reported) | outcome |
|---|---:|---:|---:|---|---:|---:|---|
| q1_sphere | 4192 | 8380 | 0 | 0 -> 0 | 0 | 0 | all gates pass |
| q2_torus | 3208 | 6416 | 0 | 0 -> 0 | 0 | 0 | **2 gates fail** (below) |
| q3_cavity | 8854 | 17700 | 0 | 0 -> 0 | 0 | 0 | all gates pass |
| q4_open_sheet | 768 | 1426 | 108 | 0 -> 0 | 0 | 0 | all gates pass |
| q5_small_piece | 3808 | 7608 | 0 | 0 -> 0 | 0 | 0 | all gates pass |
| q6_adjacent_conflict | 14 | 14 | 14 | 0 -> 0 | 0 | 3 | all gates pass; 2 conflict loops resolved |
| q7_blockperm | 0 | 0 | 0 | — | — | — | **23 gates fail** (below) |

Memory/time (reported separately): solver extra-bytes estimate 165–166
B/face on every success arm (<= 512 B/face gate; preflight upper bound
286 B/face: q1 1,391,080 / 2,396,680); process peak working set
15.5 MB (q1/q2) to 22.8 MB (q3–q7), all <= 1 GB gate; combined
extract+solve 5.7–65.5 ms per field. Stored-normal disagreement after
orientation: 0 on all success arms (no flips were needed: candidate
extraction was already misorientation-free on these fresh fields, so the
prospective run proves preservation/equivalence; flip *repair* at scale
remains evidenced by W54 on the retained W53 fields and by the dev
scrambled-mesh/adversarial tests, including a PLY-roundtrip comparator).

### The 25 failed gates (recorded as-is, no retry)

- **q7_blockperm (23 gates).** The field was built with reversed block
  order. `FusionResult` documents blocks as key-sorted and the extractor
  binary-searches them (`voxelAtCoord`), so reversed order makes every
  voxel lookup miss: extraction legitimately returned an **empty mesh**,
  and the adapter fail-closed with `W55_FAIL_ORIENTATION_EMPTY` and created
  no output — the safety behaviour worked; the prospective field violated
  the input precondition (the W53 dev reversal test used a single-block
  field, where reversal is a no-op). Disabled parity still passed (both
  arms empty, identical bytes). This is a test-construction defect, not a
  combined-path defect, but the frozen record stands at 155/180.
- **q2_torus `analytic_sign_all_correct`.** Auditor bug found post-freeze:
  the frozen Python gradient assumed a Z-axis torus while production
  `torusField` is Y-axis (1975/6416 faces flagged). A post-freeze
  diagnostic audit of the existing PLY with the correct Y-axis gradient
  (`results/q2_analytic_axis_diagnostic.json`, gates unchanged) shows
  exactly 8 bad faces — precisely the degenerate faces below — i.e. winding
  agrees with the independent analytic gradient on all 6408
  non-degenerate faces (stored-disagree 0, flips 0 corroborate).
- **q2_torus `degenerate_zero`.** Real upstream finding: extraction
  produced 8 zero-area triangles on this torus at voxel 0.048
  (`meshDegenerateStats=8`, solver diag `degenerateFaces=8`). Orientation
  correctly preserved and reported them; it cannot repair geometry.

## Gates disposition

**155/180 frozen gates pass** (`results/w55_evaluation.json`): all 3 global
(preflight included), all 10 control, and all field gates except q2 (2)
and q7 (23) above. No W29/W53/W54 gate was modified; no release
qualification is claimed. Sharp folds (q6: 3), stored-normal disagreement
(0 everywhere here), flips, area, time and peak memory are reported
separately in the results JSON.

## Limitations

- Inherited W53 limitation stands and is now on the combined path too:
  candidate-on extraction stores deferred loop records for every loop
  (vs the legacy streamed path), roughly doubling peak memory at
  thin-gap scale (W53: 118 MB vs 60 MB). W55 adds the bounded orientation
  structures (~166 B/face logical) on top and does not stream.
- The extractor silently returns an empty mesh for unsorted block input
  instead of rejecting it (q7 mechanism). The adapter fail-closes on the
  empty result, but a precondition check at the extraction seam would be
  the production fix.
- Prospective success fields needed 0 flips (candidate extraction already
  consistent), so end-to-end flip repair on scalar fields is evidenced by
  dev tests + W54, not by a prospective flip count. The q6 fresh transform
  exercised joint conflict resolution (2/2) with 0 misoriented before
  orientation; a future freeze should pre-verify a field with
  misoriented-before > 0 through the combined path.
- Whole-mesh fail-closed policy is inherited from W54 (one bad patch
  rejects everything); per-patch quarantine remains an open policy choice.
- Signed volume of open meshes is not interpreted (W52–W54 caveat).

## Commands and timings

Every shell command was wall-timed (bash `date +%s%N` around each;
total timed shell ≈ 45 s). Slowest single command: tests rebuild,
13.838 s. Builds (compiler cwd/OBJ/TMP under
`D:/ARCMesh/W55-combined-20261212/build/`): tests 13.276 s (+13.838 s
rebuild after a dev-test fix), prospective 12.975 s. Dev tests 0.796 s
(first run 0.818 s exposed one test-harness bug — an open ifstream
blocking the atomic replace — fixed pre-freeze); contract tests 0.234 s
(first run exposed a token-regex digit bug, fixed pre-freeze) then
0.118 s. Prospective evaluation (the single frozen run): 1.936 s wall.
All other probes/audits <= 0.2 s each. Exact commands:

```text
tools\w55_combined\build_tests.bat && tools\w55_combined\build_prospective.bat
build\w55_tests.exe <build>\test_work2
python tools/w55_combined/w55_contract_tests.py <build>\contract_tmp2
python tools/w55_combined/w55_evaluate.py    (THE single prospective run)
```

Frozen hashes: see `PREREGISTRATION.md` in the evidence directory
(sources, W53 overlay + W54 header dependencies — the latter still
`45c1639e…` as frozen in W54 — and both binaries; outputs in
`results/SHA256SUMS`, LF). Evaluation JSON SHA-256 `7693a349…`;
q1 combined PLY SHA-256 `4f73f5b9…`.

## Decisive next step

The combination mechanism is proven (parity, staged equivalence,
fail-closed atomicity, budget preflight, strict contract with preflight
before measurement). Do not enable by default on this evidence. In a
separate authorised workstream under a **fresh freeze**: (1) rebuild q7
respecting the sorted-blocks precondition (block-size permutation only)
and add an unsorted-input rejection check at the extraction seam;
(2) fix the auditor torus axis (Y) and decide the degenerate-triangle
policy for q2-class fields (gate at extraction, or report-only with the
8-face evidence above); (3) include one pre-verified
misoriented-before > 0 scalar field so the prospective run exercises
actual flips; then rerun the frozen evaluation unchanged. Treat the
W53 deferred-loop memory (~2x peak) as the hardening item carried into
that integration, per the W53 next step.
