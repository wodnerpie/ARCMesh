# W94 preregistration (FROZEN before the single W94 prospective run)

W94 is the focused production fix for the issue confirmed by W93
(485/485, `Docs/07_validation/w93_evaluation.md`): at atlas count 65536 the
production writer emitted the reserved UINT16 index value 65535 and the
production validator accepted it. W94 changes production code only in
`src/geometry/glb.cpp`, `tests/geometry/glb_tests.cpp` and one export-stage
fingerprint token in `src/app/reconstruct.cpp`. No normal-repair (W92
split) overlay and no winding-predicate change are in scope: the first-64
winding window is explicitly unchanged and remains a disclosed blind spot.

New files only beyond those three production files: `tools/w94_*`
(including `tools/w94_integration/`) and `Docs/07_validation/w94_*.md`.
Evidence, builds, compiler/TMP/TEMP working directories and Blender config
live only under the preserved originals at
`D:/ARCMesh/W94-20261213-004647/preserved` (exact pre-edit bytes, SHA-256
and git diffs of the three files) and fresh `D:/ARCMesh/W94-*` roots.
Exact pre-edit hashes: `src/geometry/glb.cpp`
`800334830fd5e7eebefffc28056f893c53e71b6f1e48740ca83178002a58fe51` (LF),
`tests/geometry/glb_tests.cpp`
`10ce0f39cd3c3916e9c608cd951cd2ecbfe6e56552948d24c4775d0490040bba` (CRLF),
`src/app/reconstruct.cpp`
`530314c3430c3efcc738d9cd0f3f93a55eb50ad7a1e1f35926b2cab977789670` (CRLF).
No edits to prior tools/evidence or `AGENTS.md`; nothing deleted; no
installs/downloads/commits/pushes; no GPU execution, reconstruction, or
real/closed/reserved/W5/blind/past-prospective inputs; no background
shells, subagents or user questions from the implementing agent.

## The production change (frozen design)

1. **Writer width by referenced maximum** (`writeGlb`): the maximum index
   referenced by `layout.triangles` is tracked in the existing
   gutter/hole traversal (which already range-checks every corner), and
   UINT16 is chosen iff that maximum is `< 65535`. Trailing unreferenced
   vertices do not force UINT32; a referenced 65535 (or larger) always
   selects UINT32. The inferred-fill primitive is unchanged: it always
   emits cap-local uint32 indices over its own vertices (verified in the
   native tests and the prospective fill gates).
2. **Shared validator/reader index check**: one helper
   (`primaryIndexValueError`) implements, in order, the reserved-value
   rejection (UINT16 65535 / UINT32 4294967295, glTF 2.0 §3.7.2) and the
   existing range check (same message shape as before), and is called
   inside the existing all-elements index scans of both `validateGlb`
   and `readGlbGeometry`, so reserved values beyond slot 64 are rejected
   by both. The permitted-component-type check (`neither UINT16 nor
   UINT32`, same message as the validator already used) moves into
   `resolveMesh`, which both paths share, so a float index accessor is
   rejected identically instead of being read as integers by the reader.
   The validator's early `vertexCount > 65536` capacity rejection is
   removed: capacity is now judged by the index values present, so a
   value-safe UINT16 accessor over a larger vertex array (unused-large)
   is valid in both paths. The fill primitive's all-elements scan in
   `resolveMesh` additionally rejects a reserved UINT32 fill index with a
   dedicated message (its existing range aggregation and uint32-only
   contract, shared by both paths, are unchanged).
3. **Export-only fingerprint invalidation** (`reconstruct.cpp`): the
   export stage fingerprint becomes
   `...;v3;pixelcentre=v2;indexwidth=v2`. The `;v3` token and
   `export_revision:3` are retained verbatim (verifyExportPair keys on
   `;v3`), the bake stage fingerprint keeps `;pixelcentre=v2` unchanged,
   and only a resumed run's export stage is redone with the new writer.

## Native tests (added first; red before the fix)

Five new `glb_tests` cases, run red against the unfixed production writer
(failure at `count 65536 maxRef 65535: reported index width`, after the
two value-safe boundary cases passed), then green after the fix:

- referenced-maximum width table at (count, maxRef) = (65535,65534),
  (65536,65534 unused), (65536,65535), (65537,65535), (65537,65536),
  (70000,65534 unused-large), (70000,65535): report width, accessor
  componentType, validation, and exact index round-trip per case;
- reserved UINT16 65535 patched within range at element 0 and at element
  267 (slot 89, past the winding window): validator and reader both
  reject with the reserved-value message;
- reserved UINT32 4294967295 patched into a UINT32 accessor: both reject;
- component-type agreement: float (5126) primary index accessor and
  uint16 (5123) fill index accessor rejected by both paths;
- wide indices with inferred fill: maxRef 65535 crosses the main
  primitive to UINT32 (65535 legitimate there) while the cap-local fill
  stays uint32, and an unused-large UINT16 main primitive carries its
  fill unchanged.

## Prospective confirmation (single frozen run, production only)

Fresh disjoint fixtures (`tools/w94_make_controls.py`, prospective
parameter set: offsets/scales/rotation/heights/totals disjoint from both
W93 sets and from the W94 dev set), exported once through the actual
production `exportGlbChecked` (single production probe,
`tools/w94_integration/`, no overlay variant exists), checked by the
independent strict parser (`tools/w94_analyze.py`), native validator and
reader recorded per file, handcrafted patches, and factory headless
Blender CPU imports (isolated config, no renders/saves) of the two
representative cases `dense_strip_65536` and `bnd_unusedbig`.

Labels (10): `flat_small`, `bnd_65535_65534`,
`bnd_65536_65534_unused`, `bnd_65536_65535_reserved`,
`bnd_65537_65536`, `bnd_unusedbig` (65552 prospective),
`dense_strip_65536` (65534 triangles), `strip_patch60` (90 low triangles
+ high triangle, patch base for element 267), `wt_fill_padded65535`
(open cube padded to 65535, watertight fill), `wt_fill_unusedlarge`
(open cube padded to 70052, watertight fill).

Gates (frozen total **101**): `sanity:spec_preflight` (1; spec binaries
re-derived and compared to the manifest before any launch);
per fixture (10 x 8 = 80): `sanity:<label>:run`,
`width:<label>:referenced_max_rule`, `width:<label>:no_reserved`,
`integrity:<label>:indices_match_spec`,
`native:<label>:validator_ok`, `native:<label>:reader_agrees_ok`
(reader not threw, count/max and FNV index hash equal to the independent
parse), `integrity:<label>:vertex_counts`, and the fill gate
(`fill:<label>:present_uint32` for watertight: prim1 present, uint32,
2 triangles, material 1, validator/report agree on 2 inferred faces;
`fill:<label>:absent` otherwise). Blender representatives (2 x 3 = 6):
`blender:<label>:import` / `:polygons_match` / `:finite` for `dense`
and `unusedbig`. Handcrafted patches (7 x 2 = 14):
`reserved16_first` (element 0), `reserved16_late` (element 267),
`reserved32_max` (dense element 0 -> 4294967295), `float_component`
(primary 5125->5126), `fill_u32max` (fill element 0 -> 4294967295),
`fill_uint16_component` (fill 5125->5123), `out_of_range_small`
(element 0 -> 999 over 4 vertices); each gated as
`patch:<case>:validator_precise` and `patch:<case>:reader_precise`
(not-ok/threw plus the case's fixed substring). Total 1 + 80 + 6 + 14 =
**101 gates**; the evaluator forces `PROSPECTIVE_INSUFFICIENT` if the
produced gate count differs.

Verdict (descriptive, this confirmation only; no release claim): any
`sanity:` failure -> `PROSPECTIVE_INSUFFICIENT`; all 101 pass ->
`INDEX_PRODUCTION_CONFIRMED`; otherwise
`INDEX_PRODUCTION_NOT_CONFIRMED`.

Finalization: W88 strict (`tools/w88_verdict.py` by reference): stages
`preflight -> run -> finalize`, LF `SHA256SUMS` written exclusively and
re-verified in-process, then independent post-exit verification with the
new `tools/w94_verify.py` in a fresh process (correct duplicate-key
hook via `w88_verdict.strict_loads`; the defective
`tools/w93_verify.py` hook is not used). Freeze (`tools/w94_freeze.py`,
after the prospective build, before any prospective launch): W94
tools/integration, `w88_verdict`/`w91_blender_check`/
`w65_make_test_copies` by reference, the three production/test files,
production sources compiled into the probe, the probe executable, the
generated-tests log, the Blender executable and this preregistration.
Preflight mismatch means zero probe/Blender launches; no post-freeze
tuning or retries.

## Dev evidence (before freeze; not a prospective verdict)

Single dev rehearsal (`D:/ARCMesh/W94-diag-20261213/`, dev parameter set,
production probe only): **101/101 gates** under the same gate function
(internal wall 16.542 s; controls generation 2.128 s; slowest launch
Blender dense import 7.678 s). All ten fixtures exported through
production `exportGlbChecked` with the referenced-maximum widths
(65534-reference cases UINT16 including the 65544-vertex unused-large
case, 65535/65536-reference cases UINT32, dense strip UINT32 with zero
reserved values in the independent parse), native validator and reader
agreeing (index count/max/FNV hash equal to the independent parse) on
every file, both watertight fills present as uint32 second primitives,
all seven handcrafted patches rejected precisely by both paths
(reserved UINT16 at elements 0 and 267, reserved UINT32 maximum, float
primary component, fill UINT32 maximum, uint16 fill component,
out-of-range over 4 vertices), and both Blender representatives
(dense, unused-large) imported with matching polygon counts and finite
loop dots. No harness defect was found in the dev run; no gate,
threshold or fixture changed between dev and freeze.

## Commands (dev rehearsal; prospective in the evaluation)

```text
cmake -S tools/w94_integration -B <W94 dev root>/build -A x64
cmake --build <W94 dev root>/build --config Release --target w94_probe w94_glb_tests_copy w94_atlas_tests_copy w94_bake_tests_copy w94_raster_tests_copy
python tools/w94_evaluate.py dev --root <W94 dev root> --probe-exe <W94 dev root>/build/Release/w94_probe.exe
```
