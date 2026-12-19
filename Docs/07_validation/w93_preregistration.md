# W93 preregistration (FROZEN before the single W93 prospective run)

W93 is a CPU-only isolated qualification of the unchanged W92 packed-
precision split overlay (494/495, `Docs/07_validation/w92_evaluation.md`)
against fresh fixtures that include actual UINT16/UINT32 index-width
transitions, plus ONE isolated generated overlay for the GLB writer
width and validator reserved-value rejection. It changes no production
source, no prior tool, no threshold and no prior verdict. New files
only: `tools/w93_*` (including `tools/w93_integration/`) and
`Docs/07_validation/w93_*.md`. Evidence/scratch/builds/compiler working
directories/`TMP`/`TEMP`/Blender user config only under fresh
`D:/ARCMesh/W93-diag-20261213/` (dev) and
`D:/ARCMesh/W93-prospective-20261213/` (prospective). No edits to prior
tools/production/`AGENTS.md`; nothing deleted anywhere; no
installs/downloads/commits/pushes; CPU only; no GPU, reconstruction,
bake or Blender rendering/saving (factory headless import only); no
real/closed/reserved/W5/blind inputs; no W72 images or outputs; no
background shells, subagents or user questions from the implementing
agent. Non-trivial shells are wall-timed; slowest and total are
reported in the evaluation.

## The production issue (reproduced in dev before the overlay)

`src/geometry/glb.cpp:1596` chooses UINT16 indices when
`vertexCount <= 65536`, so at exactly 65536 atlas vertices the index
65535 (`0xFFFF`) can be emitted. `src/geometry/glb.cpp:1889` mirrors it
in the validator (`vertexCount > 65536` rejected). The official glTF
2.0 specification (Khronos glTF 2.0, section 3.7.2, verified via
native webfetch during dev) states: "indices accessor MUST NOT contain
the maximum possible value for the component type used (i.e. 255 for
unsigned bytes, 65535 for unsigned shorts, 4294967295 for unsigned
ints)" because those values trigger primitive restart. Dev
reproduction (deterministic, red-capable): fixture
`bnd_65536_65535_reserved` through production `exportGlbChecked` emits
a UINT16 index accessor containing 65535 (reservedCount 1) and
production `validateGlb` returns ok; the dense-strip variant contains
it twice. Handcrafted copies with a single patched 65535 (slot 0, and
slot 89 beyond the validator's first-64 winding check) also validate
ok in production when the value is within the accessor range.

Ranked hypotheses settled in dev: (H1) the writer emits the reserved
value exactly at capacity 65536 -- confirmed; (H2) the validator's
capacity test masks it because 65535 < 65536 passes the range check --
confirmed; (H3) a referenced-maximum rule (not capacity) is the safe
and spec-exact width -- confirmed on the boundary table below,
including the unused-capacity case; (H4) the W92 split overlay never
rewrites fill topology when applied to the fill mesh -- confirmed
(dev watertight cases byte-equal fill accessor data).

## The one generated overlay (frozen design)

`tools/w93_make_overlay.py` generates, at CMake configure time, a copy
of `src/geometry/glb.cpp` in the build scratch with exactly three
asserted single-occurrence replacements (verified by line diff in dev:
+28 net lines, no other byte changes):

1. Writer: UINT16 iff the maximum index actually referenced by
   `layout.triangles` is `< 65535` (was `vertexCount <= 65536`).
   Trailing unreferenced atlas vertices do not force UINT32; a
   referenced 65535 (or 65536, which cannot fit UINT16) always
   selects UINT32.
2. Validator: the early `UINT16 && vertexCount > 65536` capacity
   rejection is removed; capacity is judged by the index values
   present plus the existing index-range check.
3. Validator: inside the existing all-elements index loop, the first
   UINT16 value 65535 (resp. UINT32 4294967295) is rejected with a
   dedicated reserved-value error. This scan covers every element,
   unlike the first-64 winding check, which is unchanged in both
   validators (its blind spot, including for winding failures, is
   gated explicitly and remains disclosed).

The candidate path is otherwise the frozen W92 path, reused by
reference and unedited: production `orientMeshConsistent`, the exact
`surface_export.cpp:27-35` slot swap, the W92 overlay
(`tools/w92_integration/w92_overlay.cpp`, compiled directly) applied
on copies, then the generated-overlay `writeGlb`. For `watertight`
the replication additionally calls production `fillBoundaryLoops` and
applies the overlay on the fill mesh with the original inferred
flags: the overlay appends split vertices and repoints only observed
atlas slots, never rewrites a fill triangle, fill index, fill
material or count, and never touches the caller's mesh/layout/texture
(checksummed). Watertight refusals replicate production's exact
strings and produce no file. Baseline exports always use the actual
production `exportGlbChecked` in the production-linked probe. All
W92 gates are kept at their frozen strength (matched-denominator
full scan, per-corner position/UV/PNG byte equality, unaffected
normals byte-exact, split geometry float32-exact, welded topology,
caller unchanged, size slack core -64/+256 with core =
32*vertexDelta + indexWidthDeltaBytes, conditional no-op parity
extended only by the explicit index-width correction).

## Fixtures (25 labels; dev and prospective parameters disjoint)

Binary specs (`tools/w93_make_controls.py`, reused W92/W91 component
builders by reference; identity atlas; procedural texture; no PLY,
atlas building, bake or cameras). Preserve small: `flat_pass` (no-op),
`fold_bothfail` (2 splits), `pinch_majority` (2), `pinch_sumonly` (1),
`nearzero` (tiny-dot sensitive tier; packed outcome reported, not
pre-judged), `place_after64` (sum+maj fail at slot 92, winding blind
spot), `sliver_mix` (representable origin + far-visible slivers and
deliberately collapsed original + far slivers; float32 pattern
[nondegenerate, degenerate, degenerate, nondegenerate] asserted).
Boundary no-op: `bnd_65535_65534`, `bnd_65536_65534_unused` (last vertex
unused, duplicates slot-0 corner for the patch case),
`bnd_65536_65535_reserved` (production red), `bnd_65537_65535`,
`bnd_65537_65536`, `bnd_unusedbig` (count 65540 dev / 65548 prospective,
maxRef 65534), `bnd_patch_post64` (strip base, last vertex duplicates
slot 89 corner 0), `dense_strip_65536` (65534 sequential triangles,
maxRef 65535). Split crossings: `split_stay_65535` (65533 +2 -> count
65535, maxRef 65534, stays UINT16), `split_cross_65536` (65534 +2 ->
65536, maxRef 65535, crosses to UINT32), `split_single_cross` (65535
+1 -> 65536/UINT32), `split_from_unused636` (65536 +2 -> 65538),
`split_at_65537` (65537 +2 -> 65539, UINT32 both sides). Watertight:
`wt_noop_fill` (open cube, 2 inferred faces, byte parity),
`wt_split_fill` (open cube + closed embedded bipyramid whose one
sum-failing face splits 1; fill geometry/data unchanged),
`wt_split_fill_cross` (same at baseline count 65535 -> candidate
65536/maxRef 65535/UINT32 with fill intact), `wt_refuse_nonmanifold`
and `wt_refuse_degenerate` (identical refusal strings, no files).
Dev watertight split originally used W92's fan-closed pinch, whose cap
faces cross the book pages; `fillBoundaryLoops` correctly refused it
in dev, so the component was redesigned (in `tools/w93_*` only) as the
embedded bipyramid above, mini-orient-asserted to exactly one
sum-failing face / one split in both parameter sets. Prospective
parameters (fold/pinch angles and scales, nearzero signs, sliver
offsets/heights, cube scale/rotation, bipyramid geometry, dense-strip
scale/offset, unusedbig total) are disjoint from dev; structural
counts at the 65535/65536 boundary are the subject of the test.

Preflight: the generator asserts component design patterns (mini-
orient) and writes float32 denominators per spec; the prospective
evaluator re-verifies freeze hashes (zero probe launches on mismatch),
generates specs, then re-asserts float32 denominators, counts and
referenced maxima from the spec binaries BEFORE any probe launch
(exit 2 on mismatch). No post-freeze tuning or retries.

## Prospective gates (frozen; expected total 485)

Per successful fixture (23 labels x 19 = 437): `sanity:run`,
`sanity:variant_records` (prod/cand variant + caller checksums),
`sanity:baseline_prod_validation_precise`,
`sanity:candidate_cand_validation_precise`,
`sanity:cross_prod_on_candidate_precise`,
`sanity:cross_cand_on_baseline_precise` (each validator's ok/errors
exactly equal to the independent expectation in `w93_analyze`),
`candidate:fullscan_both_predicates_zero`,
`candidate:cand_validation_ok`,
`integrity:per_corner_pos_uv_png_exact`,
`integrity:welded_topology_identical`,
`integrity:unaffected_normals_exact`, `integrity:splits_exact_expected`,
`integrity:split_geo_bytes`, `integrity:size_formula`,
`integrity:index_widths_expected` (production rule on baseline count;
candidate rule on candidate referenced maximum),
`integrity:candidate_no_reserved`, `noop:conditional_parity`
(parity required iff splits=0 and width unchanged),
`baseline-pattern:failing_set` (frozen slot list per label; nearzero:
failing slots subset of the sensitive tier),
`denominators:float32_spec_match`.
Watertight success labels (3 x 2 = 6): `fill:present_both_nonzero`
(2 inferred faces/triangles both sides), `fill:data_equal` (fill
position/normal bytes, indices, counts, material-1 JSON and mode
identical).
Refusal labels (2 x 2 = 4): `sanity:run`, `refusal:identical_no_file`.
Blender representatives (the `dense_strip_65536`, `fold_bothfail`,
`bnd_unusedbig`, `wt_split_fill` labels; 4 x 3 = 12 + 1 = 13):
`blender:<label>:baseline_import`, `blender:<label>:candidate_import`
(factory headless CPU import; prim0 cases via the W92 Blender-side
axis-fit/matching/majority analysis, the watertight case via combined
polygon-count/finite-loop checks),
`blender:<label>:candidate_no_new_majority` (candidate majority-fail
slots subset of baseline's and of the candidate sensitive tier; for
the watertight case the import-pass form), and
`blender:fold_bothfail:baseline_majority_fires` (baseline >= 1,
candidate 0).
Blind spot (3): `blindspot:place_after64:winding_blindspot_both_validators`
(both validators ok on the baseline despite full-scan failures at
slots >= 64 -- the winding blind spot is NOT fixed by this overlay),
`blindspot:bnd_65536_65535_reserved:production_issue_reproduced`
(baseline UINT16 with reserved values, production validator ok,
candidate validator rejects), `:candidate_uint32_no_reserved`.
Handcrafted validator patches (3 x 2 = 6): `reserved_exact_slot0`
(element 0 -> 65535 in `bnd_65536_65534_unused`), `reserved_exact_post64`
(element 267 in `bnd_patch_post64`), `reserved_exact_unusedbig`
(element 1 in the candidate `bnd_unusedbig`) -- `patch:<case>:prod_precise`
and `:cand_precise_reserved` against independently computed
expectations.
Corruption (1 + 15 = 16): `corrupt:run` and per-case `corrupt:<case>:precise`
over the W92 in-memory writer cases plus `inferred_valid` (fill flag
honoured, byte-identical) and `inferred_size_mismatch` (identical
refusal) -- refusal messages byte-identical, no output file, candidate
phase `writeGlb`; valid cases as in W92.
Total: 437 + 6 + 4 + 13 + 3 + 6 + 16 = **485 gates**. The evaluator
forces `PROSPECTIVE_INSUFFICIENT` if the produced gate count differs.

Verdict (descriptive, this qualification only; it cannot overturn any
prior verdict and claims no production change or release): any
`sanity:` failure -> `PROSPECTIVE_INSUFFICIENT`; else all pass ->
`INDEX_OVERLAY_CONFIRMED`; else any `candidate:`/`integrity:`/
`blindspot:`/`corrupt:`/`noop:`/`fill:`/`refusal:`/`patch:`/`blender:`
failure -> `INDEX_OVERLAY_NOT_CONFIRMED`; else (only baseline-pattern
or denominators failures) -> `INDEX_OVERLAY_MIXED`.

Finalization: W88 strict (`tools/w88_verdict.py` by reference):
stages `preflight -> run -> finalize`, LF `SHA256SUMS` written
exclusively and re-verified in-process, then independent post-exit
verification with `tools/w93_verify.py` in a fresh process. Generated
prospective specs are copied into the results root before the run
stage so the manifest covers them. Freeze (`tools/w93_freeze.py`,
after the prospective build, before any prospective launch): W93
tools/integration, by-reference W91/W92 modules and the W92 overlay
TU, production sources/headers compiled into the probes, both probe
executables and libraries, the generated glb overlay and its log, the
build-generated-tests log, the Blender executable and this
preregistration.

Synthetic validation frozen with the code (`tools/w93_test.py`): W91
attribution tests and W92 overlay/validator cases by reference, plus
width-rule boundary tables, validator-mirror cases (reserved at slot 0
and beyond slot 64 accepted by production / rejected by candidate,
capacity behaviour at 65537, UINT32 reserved, out-of-range), float32
sliver patterns for both parameter sets, and generated-overlay
transform checks (three hunks only, mutated source refused).

## Dev evidence (before freeze; not a prospective verdict)

Dev suite (single run, `D:/ARCMesh/W93-diag-20261213/results-dev/`):
485/485 gates under the same gate function, including the production
red reproduction (`bnd_65536_65535_reserved` and `dense_strip_65536`
baselines UINT16 with reserved 65535 values and production validation
ok; candidates UINT32, no reserved values, validation ok), all split
crossings (`split_stay_65535` UINT16->UINT16 at +64 B core,
`split_cross_65536`/`split_single_cross`/`wt_split_fill_cross` to
UINT32 at exactly candidate count 65536/maxRef 65535, dense index cost
+393,204 B = 2 B x 196,602 indices), unused-capacity parity at count
65536/maxRef 65534 and the candidate UINT32->UINT16 shrink at count
65540/maxRef 65534 (-16 B observed, core -18), watertight fill data
identical with 1 split (`wt_split_fill`, `wt_split_fill_cross`),
identical watertight refusals, identical writer corruption refusals
(15/15), handcrafted reserved patches accepted by production and
rejected by the candidate (slot 0 and element 267; the unusedbig patch
is capacity-rejected by production and reserved-rejected by the
candidate), nearzero dev baseline failing slot 3 inside the sensitive
tier and fixed by 2 splits, and Blender representative imports passing
(dense baseline/candidate majority 0; fold baseline majority slot 2 ->
candidate 0; unusedbig candidate UINT16-over-65540 imported and matched;
watertight combined polygons 22 = 20 observed + 2 fill on both sides).
Dev-phase harness fixes disclosed (tools/w93_* only, no production
semantics, thresholds or populations changed): spec atlas-vertex
stride reading; the watertight split component redesign above; the
frozen gate-count arithmetic corrected 488 -> 485 (fill contributes
2 gates per watertight label, not 3); unit-test synthetic array shapes.
Known disclosed limitations carried into the prospective gates: the
first-64 winding blind spot remains in BOTH validators; production
`readGlbGeometry` is outside the overlay scope and still accepts a
within-range 65535; the production (unpatched) validator
capacity-rejects the candidate's value-safe UINT16 output when the
vertex count exceeds 65536 with trailing unused vertices
(`bnd_unusedbig` cross-validation expects exactly that rejection) --
adopting the referenced-maximum writer therefore requires adopting
the matching value-based validator; tiny-dot (~1e-6) faces remain
inside Blender's INT16 quantization sensitive tier; split corners
introduce the W92 shading discontinuity by construction (dev split
angles up to ~180 degrees on opposed corners).

## Commands (dev rehearsal; prospective in the evaluation)

```text
python tools/w93_test.py
python tools/w93_make_controls.py --out D:/ARCMesh/W93-diag-20261213/controls-dev --set dev --assert-design
cmake -S tools/w93_integration -B D:/ARCMesh/W93-diag-20261213/build -A x64
cmake --build D:/ARCMesh/W93-diag-20261213/build --config Release --target w93_probe_prod w93_probe_cand
python tools/w93_evaluate.py dev --root D:/ARCMesh/W93-diag-20261213 --prod-exe D:/ARCMesh/W93-diag-20261213/build/Release/w93_probe_prod.exe --cand-exe D:/ARCMesh/W93-diag-20261213/build/Release/w93_probe_cand.exe
```
