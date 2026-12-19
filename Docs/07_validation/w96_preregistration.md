# W96 preregistration (FROZEN before the single W96 prospective run)

W96 is targeted production GLB completeness hardening on top of the
W95-confirmed production export (parent-verified 380/380; that verdict
is preserved historical evidence and is not re-judged here). Three
related gaps are fixed, in minimal scope
(`src/app/surface_export.cpp`, `src/geometry/glb.cpp`/`.h` and their
tests only):

1. `exportGlbChecked` normal repair: the old per-append `uint32`
   break could publish a partial repair. A subtraction-safe preflight
   of the total appended count against both mesh and atlas vertex
   spaces now runs before any split copy; exceeding the limit refuses
   through the existing `ExportResult.ok == false` sentinel before any
   write, so no partial repair and no truncated file can be published.
   The pure helper is `detail::splitCapacityFits` in
   `surface_export.cpp` (no public header knob); native tests pin its
   boundary arithmetic with no large allocation.
2. `validateGlb` summed winding now covers **every** nondegenerate
   primary triangle (was first 64), in the W95 packed arithmetic
   (float32 positions widened to double, unit geometric normal in
   double, dots against `double(float32 normals)`). The first
   summed-failure slot keeps the original precise error
   `triangle N winds against its vertex normals`. Majority-only
   triangles (fewer than 2 positive dots, sum > 0) are **not** errors:
   they are counted over the whole scan in the new diagnostic field
   `GlbValidation::majorityOnlyTriangles`, so a structurally valid
   legacy GLB still validates. Degenerate triangles are skipped by
   both predicates; the inferred-fill primitive keeps its existing
   contract and is not winding-checked. Repair scope and shading are
   unchanged.
3. The nonempty/multiple-of-3 primary triangle-list checks move from
   `validateGlb` into the common `resolveMesh`, with the same messages
   and the same precedence (count errors before per-element
   index-value errors; W94 reserved/range scans unchanged), so
   `readGlbGeometry` can no longer accept trailing 1/2 indices or an
   empty primitive.

No release claim is made.

Preserved pre-edit bytes, hashes and diffs (exact bytes, taken before
any W96 edit, including the untracked W95 files):
`D:/ARCMesh/W96-20261213-012554/preserved/`
(`SHA256SUMS.before`: `surface_export.cpp` `322eebee…`,
`glb.cpp` `511aaae0…`, `glb.h` `02ab6e05…`,
`surface_export_tests.cpp` `0f373795…`, `glb_tests.cpp` `88e000f7…`;
tracked-file git diff vs HEAD in `git-diff-vs-HEAD-tracked.patch`).

## Baseline and candidate (production path, no overlay)

One probe source (`tools/w96_integration/w96_probe.cpp`) is linked
twice against the same current production geometry/image libraries:
`w96_probe_base` links the preserved pre-W96 `surface_export.cpp`;
`w96_probe_cand` links the current production `surface_export.cpp`.
Both call the real `exportGlbChecked` seam; raw fixtures call
`writeGlb` directly. `writeGlb` is unchanged by W96, so seam exports
from base and candidate must be byte-identical on every small
fixture (the only production difference reachable there is none: the
capacity preflight passes), which is the unchanged-file parity gate.
Because both binaries link the current `glb.cpp`, `validateGlb` in
the base binary is also the new validator; the pre-W96 (first-64)
expectation is computed independently by the python oracle
(`tools/w96_analyze.py`, parsers/scan reused by reference from
W91/W92, unedited), never from the base binary. Fixtures are fresh
W96 binary specs (`tools/w96_make_controls.py`; component builders
reused by reference from W93/W92/W91, unedited; parameter sets for
dev and prospective are disjoint from each other and from
W92/W93/W94/W95 sets). No PLY, bake, camera, reconstruction, Blender,
GPU, real/closed/reserved/W5/blind or past prospective input is used.

Seam fixtures (9; 7 preserve + 2 watertight): `flat_pass`,
`fold_bothfail` (slot 2 both-fail, 2 splits), `pinch_majority`
(slot 0 majority-only, 2), `pinch_sumonly` (slot 0 sum-only, 1),
`place_after64` (slot 92 both-fail, 2), `sliver_mix` (0),
`split_cross_65536` (fold + pad to 65534, 2 splits crossing to
UINT32), `wt_noop_fill` (watertight, 0 splits, 2 inferred faces),
`wt_split_fill` (watertight, slot 12 sum-fail, 1 split, fill intact).
Raw fixtures (9, disjoint-triangle strips via `writeGlb`):
`raw_pass`, `raw_slot63_sum`, `raw_slot64_sum`, `raw_last_sum`
(slot 92 of 93), `raw_majority_slot1`, `raw_majority_late` (slot 70),
`raw_degenerate_late` (slot 69, collinear, opposed normals),
`raw_passing_negative` (one negative corner, majority+sum pass),
`raw_sum_and_majority` (slot 0 sum-fail + slot 2 majority-only).
Frozen raw expectations (new ok / error slot / majority-only count /
old-validator ok): pass (T,-,0,T); slot63 (F,63,0,F); slot64
(F,64,0,T); last (F,92,0,T); majority slot1 (T,-,1,T); majority late
(T,-,1,T); degenerate late (T,-,0,T); passing negative (T,-,0,T);
sum+majority (F,0,1,F). Raw fixtures have no sensitive-tier slots
(packed margins all clear), recorded by a gate.
Malformed cases (4) are deterministic byte patches of the frozen
candidate `raw_slot64_sum` GLB produced during the run (counts patched
down from 210: 34 = 11 triangles + one trailing index, 35 = two
trailing, 0 = empty, 34 with first element also out-of-range for
precedence), via `w96_analyze.patch_primary_count`;
the patch transform and expectations are frozen code, applied before
any validation launch on that case.
Capacity cases (14) are the frozen `detail::splitCapacityFits`
boundary table evaluated by the candidate probe (base probe reports
absent by construction and is not gated).

## Prospective gates (frozen; expected total 140)

Per seam fixture (9 x 7 = 63): `sanity_run` (both variants rc 0, no
throw/refusal, files exist), `parity_bytes_identical` (base/candidate
SHA-256 equal), `validation_candidate_oracle` and
`validation_baseline_oracle` (probe validation ok/errors/
majorityOnlyTriangles/vertices/triangles vs the independent new-
validator oracle on that file), `integrity_fullscan_and_splits`
(candidate and baseline full-scan majority/sum counts 0, candidate
vertex delta over the spec atlas == frozen splitsExpected),
`integrity_caller_unchanged`, `integrity_pair_equality` (per-corner
position/UV byte equality, PNG equality, welded triples and edge
audits equal). Watertight surplus (2 x 1 = 2): `fill_data_equal`
(fill position/normal bytes, indices, counts, materials JSON and
`extras.inferredFaces` equal, 2 triangles both sides).
Per raw fixture (9 x 5 = 45): `sanity_raw_run`,
`raw_validation_oracle` (new-validator oracle match),
`raw_reader_oracle` (reader accepts every well-formed raw file —
winding is a validator verdict, not a reader rejection — with the
stored index/vertex counts), `blindspot_old_new` (oracle old vs new
vs the frozen table above), `raw_margins_clear` (no sensitive slots).
Per malformed case (4 x 4 = 16): `patch_oracle` (patched JSON/flat
count == intended), `validator_count_error` (exactly the frozen
count message), `reader_count_error` (reader throws that message),
`count_precedence` (count message in both paths, no index-value
message). Capacity (14 x 1 = 14): `capacity_case_<i>` per frozen
table row. Total 63 + 2 + 45 + 16 + 14 = **140 gates**; the evaluator
forces `PROSPECTIVE_INSUFFICIENT` on any other count.

Verdict (prospective only; descriptive, no release claim): gate-count
mismatch or any `sanity` failure -> `PROSPECTIVE_INSUFFICIENT`; else
all pass -> `GLB_COMPLETENESS_CONFIRMED`; else
`GLB_COMPLETENESS_NOT_CONFIRMED`.

Finalization: W88 strict (`tools/w88_verdict.py` by reference):
stages `preflight -> run -> finalize`, LF `SHA256SUMS` written
exclusively and re-verified in-process, then independent post-exit
verification with `tools/w96_verify.py` in a fresh process. Freeze
(`tools/w96_freeze.py`, after the prospective build, before any
prospective launch): W96 tools/integration, by-reference
W91/W92/W93/W65/W88 modules, production sources/headers compiled
into the probes, the preserved baseline TU, both probe executables
and libraries, the generated-tests log and this preregistration.
Preflight mismatch aborts with zero probe launches; the prospective
controls are generated by the frozen generator after the preflight
stage and spec-preflighted before any probe launch; no post-freeze
tuning or retries.

Known disclosed limitations carried into the gates: the reader does
not winding-check (by design, unchanged); majority-only faces in a
legacy file validate ok and are visible only through
`majorityOnlyTriangles`; packed margins in the <=1e-6 sensitive tier
can still disagree under other consumers' normal storage (no new
disagreement is introduced; raw fixtures avoid the tier by design);
the capacity refusal is reachable only near 4 billion vertices in
production and is therefore gated by pure-arithmetic unit tests plus
the frozen probe table, not by a hostile-scale fixture.

## Commands (prospective)

```text
cmake -S tools/w96_integration -B D:/ARCMesh/W96-prospective-<date>/build -A x64
cmake --build D:/ARCMesh/W96-prospective-<date>/build --config Release --target w96_probe_base w96_probe_cand
python tools/w96_freeze.py --root D:/ARCMesh/W96-prospective-<date> --build-dir D:/ARCMesh/W96-prospective-<date>/build
python tools/w96_evaluate.py prospective --root D:/ARCMesh/W96-prospective-<date> --base-exe D:/ARCMesh/W96-prospective-<date>/build/Release/w96_probe_base.exe --cand-exe D:/ARCMesh/W96-prospective-<date>/build/Release/w96_probe_cand.exe --preflight-only
python tools/w96_evaluate.py prospective --root D:/ARCMesh/W96-prospective-<date> --base-exe D:/ARCMesh/W96-prospective-<date>/build/Release/w96_probe_base.exe --cand-exe D:/ARCMesh/W96-prospective-<date>/build/Release/w96_probe_cand.exe
python tools/w96_verify.py --root D:/ARCMesh/W96-prospective-<date>
```
