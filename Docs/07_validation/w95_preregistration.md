# W95 preregistration (FROZEN before the single W95 prospective run)

W95 applies the W92/W93-qualified localized packed-normal split at the
production application seam only. `src/app/surface_export.cpp` runs the
repair after `orientMeshConsistent`, the atlas UV slot swap and (for
`watertight`) a successful `fillBoundaryLoops`, immediately before
`writeGlb`. `src/geometry/glb.cpp` (`writeGlb`/`validateGlb`/
`readGlbGeometry`) is unchanged, as are topology, winding, thresholds and
the inferred-fill primitive. `src/app/reconstruct.cpp` bumps only the
export fingerprint (`;normalrepair=v1` appended after the retained W94
tokens `;v3;pixelcentre=v2;indexwidth=v2`; `export_revision:3`, the `;v3`
pair-verification key and the bake fingerprint unchanged). No release
claim is made.

Preserved pre-edit bytes, hashes and diffs:
`D:/ARCMesh/W95-20261213-010238/preserved/` (`SHA256SUMS.before`:
surface_export.cpp `9870c70b…`, surface_export.h `60fd201e…`,
reconstruct.cpp `725bd770…`, CMakeLists.txt `1c0ee3a8…`).

## Baseline and candidate (production path, no overlay)

One probe source (`tools/w95_integration/w95_probe.cpp`) is linked twice
against the same current production geometry/image libraries:
`w95_probe_base` links the preserved pre-W95 `surface_export.cpp`;
`w95_probe_cand` links the current production `surface_export.cpp`. Both
call the real `exportGlbChecked` seam. Fixtures are fresh W95 binary
specs (`tools/w95_make_controls.py`, component builders reused by
reference from W92/W93 tools, unedited; parameter sets disjoint from
W92/W93/W94 dev and prospective sets; structural 65535/65536 counts are
the subject of the test) with identity atlases and procedural textures
(no PLY atlas building, bake, cameras or reconstruction). Dev rehearsal
additionally uses only the two hash-verified retained W66-diag synthetic
PLYs (`617cf2fa…` ordinary, `abdf296e…` thingap) and is not part of the
prospective gates.

The repair predicates are the frozen W92 packed-precision definitions,
corrected gate included: positions float32-rounded first, geometric unit
in double from those positions, corner dots `double(gu) ·
double(float32 unit normal)`; a slot fails iff agreement (strictly
positive corners) `< 2` OR dot sum `not > 0`; only nonpositive corners of
failing nondegenerate slots split (appended vertex: same position/UV,
normal = packed geometric unit). Invalid packed faces (out-of-range
atlas/source index, UV outside `[0,1]`, non-finite or zero-length normal)
never split, and a global index/source guard prevents appended vertices
from laundering an originally out-of-range index; `writeGlb` refusals
therefore fire verbatim. Sliver denominators are derived from the
float32-rounded spec (the W92 prospective sliver expectation defect is
not repeated): the `sliver_mix` packed pattern must be exactly
[nondegenerate, degenerate, degenerate, nondegenerate].

## Fixtures (22 labels; 20 successful + 2 refusals)

Preserve: `flat_pass`, `fold_bothfail` (slot 2 both-fail),
`pinch_majority` (slot 0 majority-only), `pinch_sumonly` (slot 0
sum-only), `nearzero` (tiny-dot sensitive tier; packed outcome derived,
gate = baseline failures subset of sensitive slots), `place_after64`
(slot 92 both-fail), `sliver_mix` (representable + collapsed slivers,
0 splits), no-op boundaries `bnd_65535_65534`,
`bnd_65536_65534_unused`, `bnd_65536_65535_reserved` (post-W94 writer:
UINT32, parity), `bnd_65537_65536`, `bnd_unusedbig`,
`dense_strip_65536`. Split width crossings: `split_stay_65535`
(65533+2, UINT16 both), `split_cross_65536` (65534+2 -> maxRef 65535,
UINT32), `split_single_cross` (65535+1, UINT32),
`split_at_65537` (UINT32 both). Watertight: `wt_noop_fill` (2 inferred
faces, parity), `wt_split_fill` (slot 12 sum-fail, 1 split, fill intact),
`wt_split_fill_cross` (baseline count 65535 -> candidate 65536/UINT32,
fill intact). Refusals: `wt_refuse_nonmanifold`,
`wt_refuse_degenerate` (identical messages, no file).

## Prospective gates (frozen; expected total 380)

Per successful fixture (20 x 17 = 340): `sanity:run`,
`sanity:variant_records`, `sanity:baseline_validation_precise`,
`sanity:candidate_validation_precise` (production validator expectation
recomputed independently: reserved/range over every element, then
first-64 sum winding), `candidate:fullscan_both_predicates_zero`
(matched-denominator full scan), `integrity:per_corner_pos_uv_png_exact`,
`integrity:welded_topology_identical`,
`integrity:unaffected_normals_exact`, `integrity:splits_exact_expected`
(actual appended-index set == independently computed baseline failing
corners), `integrity:split_geo_bytes`, `integrity:size_formula`
(core = 32*vertexDelta + indexByteDelta, slack -64/+256),
`integrity:index_widths_expected` (referenced-maximum rule on both
files), `integrity:candidate_no_reserved`,
`integrity:baseline_no_reserved`, `noop:conditional_parity` (parity iff
0 splits), `baseline-pattern:failing_set` (frozen slot lists above;
nearzero sensitive-only form), `denominators:float32_spec_match`.
Watertight successes (3 x 2 = 6): `fill:present_both_nonzero`,
`fill:data_equal`. Refusals (2 x 2 = 4): `sanity:run`,
`refusal:identical_no_file`. Blender representatives
(`fold_bothfail`, `place_after64`, `dense_strip_65536`, `wt_split_fill`;
factory headless CPU import, isolated config, no render/save):
per label `baseline_import`, `candidate_import`,
`candidate_no_new_majority` (12) plus
`blender:fold_bothfail:baseline_majority_fires` and
`blender:place_after64:baseline_majority_fires` (2). Blind spots (2):
`blindspot:place_after64:winding_blindspot` (baseline validator ok
despite slot-92 failures), `blindspot:pinch_majority:majority_invisible_to_validator`.
Corruption through the production seam (1 + 13 = 14): `corrupt:run` and
per-case `corrupt:<case>:precise` over valid_control, valid_failing,
degenerate_opposed and 10 writer-refusal cases (zero/non-finite normals,
source/triangle-index laundering attempts, UV bounds, texture mismatch,
empty atlas) -- refusal messages byte-identical between variants, no
output file. Total 340 + 6 + 4 + 14 + 2 + 14 = **380 gates**; the
evaluator forces `PROSPECTIVE_INSUFFICIENT` on any other count.

Verdict (prospective only; descriptive, no release claim): any
`sanity:` failure or gate-count mismatch -> `PROSPECTIVE_INSUFFICIENT`;
else all pass -> `NORMAL_REPAIR_PRODUCTION_CONFIRMED`; else any
`candidate:`/`integrity:`/`blindspot:`/`corrupt:`/`noop:`/`fill:`/
`refusal:`/`blender:` failure -> `NORMAL_REPAIR_PRODUCTION_NOT_CONFIRMED`;
else `NORMAL_REPAIR_PRODUCTION_MIXED`.

Finalization: W88 strict (`tools/w88_verdict.py` by reference): stages
`preflight -> run -> finalize`, LF `SHA256SUMS` written exclusively and
re-verified in-process, then independent post-exit verification with
`tools/w95_verify.py` in a fresh process (correct `strict_loads` hook).
Freeze (`tools/w95_freeze.py`, after the prospective build, before any
prospective launch): W95 tools/integration, by-reference W91/W92/W93
modules, production sources/headers compiled into the probes, the
preserved baseline TU, both probe executables and libraries, the
generated-tests log, the Blender executable and this preregistration.
Preflight mismatch aborts with zero probe launches; no post-freeze
tuning or retries.

Known disclosed limitations carried into the gates: `validateGlb` still
checks winding only in the first 64 slots and only the sum predicate
(consumers relying on it alone remain blind to slot>=64 and
majority-only failures even though production export now repairs them);
tiny (~1e-6) packed dots remain in Blender's INT16 sensitive tier;
split corners introduce hard shading facets exactly where the smooth
normal opposed its face by >= 90 degrees.

## Commands (prospective)

```text
cmake -S tools/w95_integration -B D:/ARCMesh/W95-prospective-20261213/build -A x64
cmake --build D:/ARCMesh/W95-prospective-20261213/build --config Release --target w95_probe_base w95_probe_cand
python tools/w95_freeze.py --root D:/ARCMesh/W95-prospective-20261213 --build-dir D:/ARCMesh/W95-prospective-20261213/build
python tools/w95_evaluate.py prospective --root D:/ARCMesh/W95-prospective-20261213 --base-exe D:/ARCMesh/W95-prospective-20261213/build/Release/w95_probe_base.exe --cand-exe D:/ARCMesh/W95-prospective-20261213/build/Release/w95_probe_cand.exe --preflight-only
python tools/w95_evaluate.py prospective --root D:/ARCMesh/W95-prospective-20261213 --base-exe D:/ARCMesh/W95-prospective-20261213/build/Release/w95_probe_base.exe --cand-exe D:/ARCMesh/W95-prospective-20261213/build/Release/w95_probe_cand.exe
python tools/w95_verify.py --root D:/ARCMesh/W95-prospective-20261213
```
