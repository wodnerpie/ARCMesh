# W92 preregistration (FROZEN before the single W92 prospective run)

W92 is a CPU-only isolated diagnostic of ONE candidate export overlay. It
changes no production source, no prior tool, no threshold and no prior
verdict (W91's frozen 83/92 `PROSPECTIVE_INSUFFICIENT` stands verbatim).
New files only: `tools/w92_*` (including
`tools/w92_integration/{CMakeLists.txt,w92_probe.cpp,w92_overlay.h,w92_overlay.cpp}`)
and `Docs/07_validation/w92_*.md`. Evidence/scratch/builds/compiler working
directories/`TMP`/`TEMP`/Blender user config only under fresh
`D:/ARCMesh/W92-diag-20261212/` (dev) and
`D:/ARCMesh/W92-prospective-20261212/` (prospective). No edits to prior
tools/production/`AGENTS.md`; nothing deleted anywhere; no
installs/downloads/commits/pushes; CPU only; no GPU, reconstruction, bake,
or rendering/saving in Blender (factory headless import only); no
real/closed/reserved/W5/blind inputs; no W72 images or outputs; no
background shells, subagents or user questions from the implementing
agent. Every non-trivial shell is wall-timed; slowest and total are
reported in the evaluation.

## Question

Parent independently decoded the retained dev GLBs and confirmed, beyond
the native validator's first 64 slots, majority failures 3/7 (ordinary/
thin-gap) and sum failures 0/2 (GLB slots 76902 and 77121 in thin-gap).
Can a single isolated export overlay remove exactly those packed-precision
predicate failures (both predicates, every nondegenerate face) while
provably changing nothing else: positions, UVs, PNG, winding, welded
topology, caller mesh/atlas/texture, and every non-offending corner
normal byte-exact — and while preserving the low-level writer's own
corruption refusals verbatim?

## The one overlay (frozen design)

Application path under test is the real production one:
`readPly` -> production `buildAtlasCompact` (raw mesh, as charted) ->
procedural diagnostic texture sized to the atlas (no bake, no cameras) ->
`exportGlbChecked("preserve")` (`src/app/surface_export.cpp`, unmodified)
for baseline. The candidate inserts the overlay AFTER the two production
steps that already exist inside that call, replicated exactly:

1. `orientMeshConsistent(mesh)` (actual orient; area-weighted recomputed
   normals, per-face `flippedFaceMask`), then
2. the production UV remap: for each atlas slot whose source face is
   flipped, swap slot corners 1<->2 (`surface_export.cpp:27-35`), then
3. W92 overlay on COPIES (`tools/w92_integration/w92_overlay.cpp`, the
   only overlay TU; linked only into the evaluation probe), then the
   unchanged production `writeGlb` with the same options
   (generator `ARCMesh`, `metricScale=false`, sRGB, no inferred faces).

Packed-precision decision per exported slot (mirrors writer+validator):
positions cast to float32; geometric cross in double from float32
positions; if `|cross|` is not `> 0` the slot is degenerate and is never
touched. Vertex normals normalized in double then cast to float32;
corner dots `d_i = gu . float32(normal_i)` in double. A slot is handled
iff it is nondegenerate AND (sum predicate fails: `d0+d1+d2 <= 0` OR
majority predicate fails: fewer than 2 dots `> 0`). For a handled slot,
exactly the offending corners (`d_i <= 0`) are split: one mesh vertex is
appended to the copied mesh (identical position and confidence, normal =
packed geometric unit `gu`) and one atlas vertex is appended to the
copied layout (identical UV, source = the new mesh vertex), and only
that slot corner is repointed. Passing faces are untouched even when one
corner dot is negative; passing corners of handled faces keep their
original atlas vertex. No triangle is flipped as a normal fix, no
position/topology/winding/texture/caller object is modified, and the
layout statistic `duplicateVertices` is unchanged (each appended atlas
vertex carries a brand-new source vertex, so vertices-minus-distinct-
sources is invariant).

Refusal preservation: if any corner of a slot has invalid packed data
(atlas index out of range, source vertex out of range, UV outside
[0,1], non-finite position/normal, zero-length normal, non-finite packed
value), the slot is skipped entirely (counted `invalidSlots`, never
split), so the original references remain for the unchanged writer to
refuse with its original message. Genuine invalid geometry (non-manifold
edges, misoriented edges, degenerate faces) is never hidden: audits are
compared welded before/after, and degenerate slots stay degenerate.

## Corrected W91 gates (both dev and prospective)

1. Slot-swap-aware atlas byte comparison: expected slot corner order is
   the probe atlas triangle with corners 1<->2 swapped iff
   `flippedFaceMask[chartTriangles[slot]]` is set. (W91's naive comparison
   failed 9 sanity gates on exactly this; attribution itself was
   unaffected there.)
2. Precise native-validation expectation: from the independent full scan,
   `validateGlb` is expected ok iff no nondegenerate sum-failing slot
   exists among the first `min(64, slots)` slots, else errors ==
   `["triangle N winds against its vertex normals"]` for the first such
   `N`. Candidate validation is expected ok with no errors on every
   successful fixture. The first-64 blind spot is gated explicitly on the
   placed-after-64 fixtures (baseline validation ok despite full-scan
   failures, all failing slots >= 64).
3. Independent full-face scan of BOTH predicates on a matched
   denominator: slots nondegenerate in BOTH packed GLBs (baseline and
   candidate counts are reported on exactly this set), plus the W91
   common denominator (raw + oriented + baseline-GLB nondegenerate,
   baseline-Blender matched, Blender area > 1e-12) for preserved baseline
   attribution (raw/oriented/GLB/Blender counts and `classify_primary`
   from `tools/w91_analyze.py`, imported by reference).

## Inputs and sufficiency (dev phase, before freeze)

Retained allowlist (dev regression only; prospective provenance hashes
in `FREEZE.json`, never prospective inputs), both matching W54:

| capture | path | bytes | SHA-256 |
|---|---|---|---|
| ordinary | `D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/ordinary/whole512_cand.ply` | 781,762 | `617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d` |
| thin-gap | `D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/thingap/whole512_cand.ply` | 3,980,736 | `abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4` |

Dev results (retained under `D:/ARCMesh/W92-diag-20261212/results-dev/`,
full baseline+candidate Blender and analyzer): ordinary baseline
majority 3/28246, sum 0 -> candidate 0/0, 6 split corners on slots
18554/27933/28048, byte delta +192 (= 32*6 core); thin-gap baseline
majority 7/142583, sum 2 (both-fail slots include 76902 and 77121) ->
candidate 0/0, 14 split corners, byte delta +448 (= 32*14 core);
candidate Blender majority fails 0 on both; baseline native validation
ok on both retained captures despite the failures (all failing slots
>= 18554, i.e. beyond the first-64 blind spot) and candidate validation
ok. All 22 dev controls likewise reach candidate 0/0 on the matched
denominator with byte-parity no-ops exactly on the fixtures whose
baseline has zero failing faces. The prospective gate function rehearsed
on the dev results (including retained) passes 537/537; that rehearsal
is dev evidence, not a prospective verdict.

Prospective fixtures (disjoint parameter sets in
`tools/w92_make_controls.py`, generation frozen): flat_quad (no-op),
opposed_single + reversed_fan (orient repair, no-op), gentle_fold,
fold_both_fail / pinch_both_fail / pinch_majority_only / pinch_sum_only
(unequal-area folds/pinches), opposed_zero_sum (permuted/scaled),
seam_arc (curved smooth open), seam_sharp (chart-seam fold),
seam_dup (duplicated seam vertices), sphere_closed (closed curved
smooth, no-op), closed_pinch (closed topological surface, ridge face
fails both), sliver_mix (quantization/sliver denominators),
degenerate_mix, nearzero (sensitive tier, signs -/+), nonmanifold_spine,
place_before64_bothfail (target slot 2), place_after64_bothfail (target
slot 92 after a 90-face filler strip), place_before64_majority (slot 0),
place_after64_sumonly (slot 90). Target-face predicate patterns and
slot regions are frozen in the generator manifest table (DEV_TARGETS ==
PROSPECTIVE_TARGETS patterns) and design-checked arithmetically with the
W91 mini-orient during dev (prospective design-check generation in the
diag root only; no production/Blender run on prospective fixtures
before this freeze). Control atlas options (frozen): cap 512, gutter 4,
texelsPerUnit 0, minChartTriangles 0 (retained dev captures use their
W91/W72 parameters above). The filler strip's faces are production-
flipped (90 flips), so the corrected swap gate is exercised on every
placement fixture.

## Prospective gates (frozen; implemented in `tools/w92_evaluate.py`)

Expected total under a complete run: **495 gates**. Per fixture label
(22): `sanity:...:run`,
`sanity:...:baseline_validation_precise`, `sanity:...:candidate_validation`,
`sanity:...:baseline_atlas_bytes_corrected`, `sanity:...:candidate_atlas_bytes`,
`sanity:...:axis_fit_{baseline,candidate}` (fit exact and determinant +1),
`sanity:...:blender_matching_{baseline,candidate}` (matched = slots,
polygon order = slot order, analyzer errors empty) [9];
`orientation:...:zero_misoriented` for every label except
`nonmanifold_spine` [21]; `baseline-pattern:<label>:face<N>` per frozen
target (12: GLB majority/sum pass flags, Blender majority pass flag,
W91 primary classification where frozen, sensitive tier for nearzero,
slot region for placements);
`denominators:sliver_mix` (common 2, baseline-nondegenerate 3, matched 3),
`denominators:degenerate_mix` (common 1, baseline-nondegenerate 1);
`preservation:seam_sharp_duplicated_and_clean_baseline`,
`preservation:seam_dup_clean_baseline`,
`preservation:closed_topology_no_boundary` (sphere + closed_pinch welded
boundary 0),
`preservation:nonmanifold_spine_reported` (welded non-manifold >= 1 both
sides);
per label `candidate:...:fullscan_both_predicates_zero`,
`candidate:...:no_new_blender_disagreement` (candidate Blender majority-
fail slots subset of baseline's),
`candidate:...:blender_clean_outside_sensitive` (no candidate material
dot-sign flip outside the candidate <=1e-6 sensitive tier, and every
candidate Blender majority-fail slot is candidate-sensitive),
`integrity:...:per_corner_pos_uv_png_exact` (byte mismatches 0, PNG bytes
identical),
`integrity:...:welded_topology_identical` (welded slot triples equal,
edge-audit counts equal),
`integrity:...:unaffected_normals_exact` (0 byte mismatches on
non-split corners),
`integrity:...:splits_exact_expected` (probe split set == independently
computed expected set from the baseline packed scan, overlay stats
match, max probe-vs-independent dot difference <= 1e-9),
`integrity:...:split_geo_bytes` (split corner bytes == float32 of the
renormalized packed geometric unit recomputed independently),
`integrity:...:caller_unchanged` (probe mesh/layout/texture checksums
identical before/after candidate preparation; probe-vs-PLY diffs 0),
`integrity:...:size_formula` (vertex delta == split count;
`core - 64 <= byteDelta <= core + 256` where
`core = 32*vertexDelta + indexWidthDeltaBytes`; byteDelta != 0 when
splits > 0),
`noop:...:conditional_byte_parity` (whole-file byte parity iff the
baseline matched-denominator failing count is 0) [11 per label];
`blindspot:place_after64_bothfail:...`,
`blindspot:place_after64_sumonly:...` (baseline validation ok, all
baseline failing slots >= 64, candidate clean),
`blindspot:place_before64_bothfail:precise_validation_blames_target_slot`
(error list exactly the target slot);
`corrupt:<case>:precise` for 13 in-memory cases run once through raw
`writeGlb` vs overlay+`writeGlb`: 10 corruption cases (zero normal,
zero-normal failing face, non-finite position/normal, source OOB,
UV high/low OOB, triangle index OOB, texture size mismatch, empty
atlas) must throw with byte-identical messages, no output file, and
candidate failure phase `writeGlb`; `valid_control` must succeed with
identical bytes and 0 splits; `valid_failing` must succeed with baseline
validation error exactly `triangle 0 winds against its vertex normals`,
candidate validation ok, 2 splits, candidate scan 0/0, baseline failing
slots [0]; `degenerate_opposed` must succeed with the collinear slot
skipped (degenerateSlots 1), baseline error exactly triangle 1, 3 splits
on the opposed slot, candidate scan 0/0.

Verdict (descriptive label for this overlay experiment only; it cannot
overturn any prior verdict or threshold, and no production change or
release is claimed either way): any `sanity:` failure ->
`PROSPECTIVE_INSUFFICIENT`; else all gates pass -> `OVERLAY_CONFIRMED`;
else any `candidate:`/`integrity:`/`blindspot:`/`corrupt:`/`noop:`
failure -> `OVERLAY_NOT_CONFIRMED`; else `OVERLAY_MIXED`. Shading
discontinuity is assessed, not gated to a threshold: per split corner
the angle between baseline and candidate normals (>= 90 degrees by
construction) and the maximum angle between a split corner's new normal
and other candidate corners at the same welded position are recorded in
every analyze.json and summarized in the evaluation.

Finalization: W88 strict (`tools/w88_verdict.py`, imported unedited):
stage records `preflight -> run -> finalize` in order (final record
first, payload hashes only), then sorted LF `SHA256SUMS` over the
prospective results root written exclusively and re-verified in-process;
independent post-exit verification is `tools/w92_verify.py` in a fresh
process (manifest re-verification, strict summary reload, full freeze
re-hash). No file is written into the results root after the manifest.

Freeze (`tools/w92_freeze.py`, after the prospective build, before any
prospective launch): the w92 tools + integration sources, the
by-reference W91 modules (`w91_analyze`, `w91_make_controls`,
`w91_blender_check`, `w91_test`), `w88_verdict.py`, the exact unchanged
W66/W65 stack CMake entry points, every production source compiled into
the probe (geometry/image TUs + headers, `surface_export.cpp/h`), both
built libraries and the probe exe, the generated-tests log, the Blender
5.2 executable, this preregistration, and the two retained PLYs as
provenance only. The prospective evaluator re-verifies all hashes with
zero launches before generating anything (exit 2 on mismatch) and
refuses a non-empty results root (no rerun).

Synthetic validation frozen with the code (`tools/w92_test.py`): the
preserved W91 attribution tests by reference (both predicate definitions
incl. majority-only/sum-only hand cases, classification precedence,
edge audits, axis-fit recovery, W88 finalization protocol) plus W92
overlay-decision cases (majority-only splits 2, sum-only splits 1,
both-fail splits its negative corners, passing faces with a negative or
zero corner untouched, degenerate untouched, post-split predicates pass)
and validator-expectation cases (sum fail at slot 65 -> expected ok,
i.e. blind spot; at slot 3 -> exact error; degenerate skipped).
Dev-phase harness fixes disclosed in the evaluation: probe JSON comma
after the overlay `present` field; capturing lambdas in the corruption
case table (`std::function`); closed_pinch fixture redesigned from an
always-passing elongated octahedron to a fan-closed book whose ridge
face fails both predicates (target face corrected 4 -> 2); analyzer
unaffected/split normal masks indexed per corner (broadcast fix). No
production semantics, population or threshold changed in any fix.
