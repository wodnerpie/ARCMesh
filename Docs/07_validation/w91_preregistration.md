# W91 preregistration (FROZEN before the single W91 prospective run)

W91 is a CPU-only diagnostic attribution of the 3 (ordinary) and 7
(thin-gap) Blender normal-mismatch faces reported by W72
(`Docs/07_validation/w72_real_pipeline_handoff.md`: Blender 3/28246 and
7/142583, while the W72 strict sum-of-vertex-normals winding agreement was
1.0 / 0.999986). It changes no production source, no prior tool, no
threshold and no prior verdict. New files only: `tools/w91_*` (including
`tools/w91_integration/CMakeLists.txt` and `w91_probe.cpp`) and
`Docs/07_validation/w91_*.md`. Evidence/scratch only under fresh
`D:/ARCMesh/W91-diag-20261212/` and `D:/ARCMesh/W91-prospective-20261212/`
roots (builds, compiler working directories, `TMP`/`TEMP`, Blender user
config, outputs). No edits to prior tools/production/`AGENTS.md`; nothing
deleted anywhere (superseded dev results retained as `results-dev1/`);
no installs/downloads/commits/pushes; CPU only (production probe exe and
Blender headless factory startup, no rendering, no saving); no GPU, no
reconstruction, no bake; no real/closed/reserved/W5/blind inputs; no W72
images or outputs (W72 numbers are cited from its report only); no
background shells, subagents or user questions from the implementing
agent. Every non-trivial shell is wall-timed; the slowest and total are
reported in the evaluation.

## Question

For a face exported through the real production CPU path
(`readPly` -> production `buildAtlasCompact` -> procedural diagnostic
texture -> `exportGlbChecked("preserve")` in
`src/app/surface_export.cpp`, whose internal
`orientMeshConsistent` recomputes vertex normals as area-weighted sums of
oriented face geometric normals, `src/geometry/mesh_orient.cpp:913-930`,
and `writeGlb` renormalizes in double and casts to float32,
`src/geometry/glb.cpp:1500-1515`), which of the following causes the
W72 Blender majority-predicate mismatches: (a) the two predicates are
different definitions, (b) genuine smooth-vertex-normal disagreement on
folded / unequal-area / pinched geometry, (c) residual edge-orientation
conflicts, (d) float32 serialization, (e) Blender import (axis transform,
INT16 custom-split-normal storage, float polygon normals), (f) UV/atlas
vertex duplication, or (g) denominator differences (degenerate /
sub-threshold faces)?

## Definitions (frozen)

Face identity is tracked exactly: raw PLY face index -> production probe
chain (`rawTri`/`oriTri`/flipped mask, per-vertex raw and oriented-double
normals, `chartTriangles` slot per source face, atlas vertex
`sourceVertex`+UV per slot) -> packed GLB prim0 slot (verified slot-by-
slot against the probe atlas: float32 position bytes, UV bytes, and
normal bytes recomputed as `float32(normalize(oriented double))`) ->
Blender polygon (matched by ordered float32 position triple after
inverse axis transform; ambiguous keys counted and resolved only by
polygon-order == slot-order).

Per representation (raw PLY, oriented double, packed GLB, Blender
import) and face: geometric cross `g = (p1-p0) x (p2-p0)`, unit `gu`,
corner dots `d_i = gu . n_i` (Blender: `d_i` uses Blender's dumped
polygon normal, exactly the W72 Blender inputs; secondary analyzer-side
cross dots are also computed).

- Sum predicate (W72 strict, `tools/w72_glb_strict.py:267-277`):
  pass iff `d_0+d_1+d_2 > 0`. Legacy form counts `|g| == 0` as pass.
- Majority predicate (W72 Blender, `tools/w72_blender_check.py:99-107`):
  pass iff at least 2 of 3 corner dots are `> 0`, restricted to
  `polygon.area > 1e-12` (Blender). Legacy mismatch iff agree*2 <= 3.
- Common denominator (primary): faces nondegenerate (`|g| > 0`) in raw,
  oriented-double and packed-GLB data, matched in Blender, with Blender
  `polygon.area > 1e-12`. Both predicates are tracked on this same set;
  per-representation own denominators and the two legacy denominators are
  reported alongside.
- Sensitive margin tier: `min_i |d_i| <= 1e-6` or `|sum d_i| <= 1e-6` on
  packed-GLB data (above the float32 normal-cast perturbation bound).
- Material loop divergence (Blender vs GLB): any corner dot sign differs
  between Blender inputs and packed-GLB inputs for the same face.
  Component-wise loop-normal differences are reported in tiers
  (`>1e-4`, `>1e-3`, `>1e-2`): Blender 5.2 stores imported normals as an
  INT16_2D `custom_normal` corner attribute, so quantization-tier
  differences without a dot-sign flip are not attribution-grade
  divergence.
- Edge audits (raw / oriented / GLB-welded / Blender-welded, welded by
  exact float32 position bytes): boundary, non-manifold, W72-style and
  production-style (2-face edges only) misoriented counts; a face is
  edge-conflicted if incident to a production-misoriented edge.
- Axis transform: signed permutation `R` (glTF -> Blender local) fitted
  on sampled polygons (ordered position triples + loop normals); its
  determinant is reported. `R` with det +1 preserves dot signs between
  geometric and vertex normals; det -1 would flip them.
- Primary cause per Blender-majority-failing common-denominator face,
  precedence frozen: `float32_flip` if sensitive tier (any of float32
  serialization, Blender INT16 quantization or Blender float polygon
  normals is sufficient explanation inside the tier) > 
  `blender_import_divergence` if material loop divergence or geometric
  sign flip (`blenderGeoDotExpected <= 0`) with a majority outcome
  change vs GLB data > `float32_flip` if GLB majority differs from
  oriented-double majority > `definition_only` if majority fails and sum
  passes (oriented and GLB agree) > `both_fail_genuine` if majority and
  sum both fail (oriented and GLB agree). No retuning and no geometry
  modification is used to make any control pass.

## Hypotheses (ranked; each falsifiable on the prospective fixtures)

- H1 Definition discrepancy. If the majority-vs-sum definition gap is
  the main cause, the surgical `pinch_majority_only` target fails
  majority but passes sum in oriented, GLB and Blender data
  (`definition_only`), and `pinch_sum_only` passes majority but fails
  sum in all three. (Dev motivation, retained meshes: 8 of the 10
  reproduced W72 mismatches are `definition_only` with margins
  |sum| >= 0.07 and min |corner dot| >= 0.008, i.e. far outside every
  quantization tier.)
- H2 Genuine smooth-normal disagreement. If folded/unequal-area/pinched
  smooth normals genuinely oppose a face, `fold_both_fail`,
  `pinch_both_fail` and the zero-sum-retained `opposed_zero_sum` targets
  fail both predicates in oriented, GLB and Blender data with zero
  oriented edge conflicts (`both_fail_genuine`); `opposed_zero_sum`
  additionally retains the written opposed normals at its cancelling
  vertices (production zero-sum retention,
  `mesh_orient.cpp:923-930`).
- H3 Orientation residual. If residual edge conflicts caused the
  mismatches, H1/H2 targets would carry oriented edge conflicts.
  Prediction: oriented production-misoriented count is 0 on every
  prospective control except the deliberately non-manifold spine
  (reported, no direction gate), and `reversed_fan` (raw conflict = 1)
  is repaired by production orient (flip >= 1, then all pass), as is
  `opposed_single` (written normals opposed, flip = 1, then all pass).
- H4 Float32 serialization. If the float32 cast caused mismatches,
  oriented-double vs packed-GLB predicate flips would occur outside the
  sensitive tier. Prediction: none outside the tier; the engineered
  `nearzero` faces (corner-dot and sum targets within ~2e-7 of zero in
  double) land in the sensitive tier in GLB data (directions per
  representation are recorded, not gated, because their signs are
  rounding outcomes).
- H5 Blender import divergence. If Blender import caused mismatches,
  material dot-sign flips or a geometric sign flip would occur outside
  the sensitive tier, or the fitted axis transform would be improper.
  Prediction: fitted `R` has det +1, polygon order is preserved, and no
  material flip / geometric flip occurs outside the sensitive tier on
  prospective controls. (Dev retained meshes show INT16 quantization
  component tiers up to 0.0134 on 1 ordinary face with zero material
  flips on all 170,829 common faces and zero predicate-outcome changes.)
- H6 UV duplication. If atlas duplication changed Blender smoothing,
  seam faces would show material flips. Prediction: `seam_sharp` has
  duplicated source vertices (> 0) yet all faces pass both predicates
  with no material flips; `seam_arc` likewise.
- H7 Denominators. `sliver_mix` prospective: origins/far-visible faces
  pass everywhere; the below-threshold face (area 5e-13) is GLB-
  nondegenerate but excluded from the common denominator; the far-
  collapsed face is degenerate in every representation (common = 2,
  GLB-nondegenerate = 3). `degenerate_mix`: common = 1. Legacy W72
  denominators (Blender fraction over all polygons including skipped;
  strict degenerate-as-pass) are reported but not gated.

## Inputs and sufficiency (verified before the freeze)

Retained synthetic development PLYs (dev phase only; prospective
provenance hashes in `FREEZE.json`, never prospective inputs):

| capture | path | bytes | SHA-256 |
|---|---|---|---|
| ordinary | `D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/ordinary/whole512_cand.ply` | 781,762 | `617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d` |
| thin-gap | `D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/thingap/whole512_cand.ply` | 3,980,736 | `abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4` |

Both hashes match the W54 references (`617cf2fa...` / `abdf296e...`).
Dev sufficiency (already established in the dev phase, retained under
`W91-diag-20261212/results-dev1/` and `results-dev/`): probe-vs-independent
PLY max position/normal diffs are exactly 0, faces equal, atlas
reproduces the W72-reported layouts exactly (ordinary 395^2, 45 charts,
4,431 duplicate vertices at 88.82 tex/unit; thin-gap 949^2, 276 charts,
32,492 duplicates at 218.28 tex/unit, cap 2048, gutter 4,
minChartTriangles 32), GLB slot position/UV/normal byte mismatches vs
the probe atlas are 0, Blender matched polygons = GLB slots with
polygon order == slot order and 0 ambiguous keys on both captures, and
the W72 mismatch counts reproduce exactly (3 and 7).

Prospective fixtures (disjoint from dev): generated fresh in the
prospective root by the frozen `tools/w91_make_controls.py --set
prospective --assert-design` from the frozen parameter table in that
file (foldback angles 115/22/65 degrees for gentle/fold-both/seam-sharp,
pinch angles/target dots 112deg/-0.18, 158deg/-0.93 + 82deg/+0.22,
143deg/-0.82 with fan azimuth 63deg, zero-sum design under cyclic axis
permutation (x,y,z)->(y,z,x) at scale 4, nearzero signs (-1,-1), sliver
heights 2e-3 / 5e-13 / 2e-3 / 0.03 at the frozen offsets, spine wings
(20deg,2.5) (150deg,0.35) (285deg,0.5), seam_arc angles -75..75 step 15).
The recipes were design-checked arithmetically during dev (mini-orient
on float32-rounded inputs, no production/Blender run on prospective
fixtures before this freeze); the prospective production analysis runs
exactly once. Control atlas options (frozen): cap 512, gutter 4,
texelsPerUnit 0 (production compact derivation), minChartTriangles 0;
procedural diagnostic texture sized to the atlas, all texels valid.

Code frozen in `FREEZE.json` (hashes recorded there, produced by
`tools/w91_freeze.py` after the prospective build): the eight
`tools/w91_*` files + integration CMake/probe, `tools/w88_verdict.py`
(imported by reference for strict finalization), the exact unchanged
W66/W65 stack CMake entry points, every production source compiled into
the probe (geometry/image TUs + headers, `surface_export.cpp/h`), both
built binaries, the generated-tests log, the Blender 5.2 executable, and
this preregistration. The prospective evaluator re-verifies all hashes
with zero launches before generating anything (exit 2 on mismatch).

## Prospective gates (frozen; implemented in `tools/w91_evaluate.py`)

Per fixture (15 controls): `sanity:<label>:probe_validation`
(production `validateGlb` ok and probe orientation matches the export's
own orientation exactly), `sanity:<label>:glb_atlas_bytes` (0 position,
UV and normal byte mismatches vs the probe atlas), `sanity:<label>:axis_fit`
(sampled polygon-order fit exact), `sanity:<label>:blender_matching`
(matched polygons = min(polygons, slots), analyzer errors empty).
`orientation:<label>:zero_misoriented` for every control except
`nonmanifold_spine`. Attribution gates:
`baseline:{flat_quad,gentle_fold,seam_arc,seam_sharp}:all_pass`;
`repair:opposed_single` (raw majority fails >= 1, GLB+Blender pass);
`repair:reversed_fan` (raw production-misoriented >= 1, GLB+Blender pass);
`genuine:{fold_both_fail,pinch_both_fail}:both_fail` (target face
primary `both_fail_genuine`, not loop-divergent);
`definition:pinch_majority_only` (primary `definition_only`);
`definition:pinch_sum_only` (target GLB majority pass, GLB sum fail,
Blender majority pass);
`genuine:opposed_zero_sum_retained` (>= 2 retained-normal corners on
target, primary `both_fail_genuine`);
`seam:duplicated_and_no_loop_divergence` (`seam_sharp` duplicated source
vertices > 0 and 0 material-flip faces);
`float32:nearzero_sensitive_tier` (both nearzero target faces in the
sensitive tier);
`float32:no_flip_outside_sensitive_tier` (no oriented-vs-GLB predicate
flip outside the tier on any control);
`blender:no_material_divergence_outside_sensitive` (no material
dot-sign flip outside the tier on any control);
`denominators:sliver_mix` (common = 2, GLB-nondegenerate = 3);
`denominators:degenerate_mix` (common = 1);
`nonmanifold:spine_reported` (GLB welded non-manifold >= 1).

Verdict (descriptive label for this attribution only; it cannot overturn
any prior verdict or threshold): any `sanity:` failure ->
`PROSPECTIVE_INSUFFICIENT`; else any `blender:` failure ->
`BLENDER_DIVERGENCE_OBSERVED`; else all attribution gates pass ->
`ATTRIBUTION_CONFIRMED`; otherwise `ATTRIBUTION_MIXED`. The single
evidence-based next action in the evaluation is derived from the gate
outcomes and the dev retained-mesh attribution, not from the label alone.

Finalization: W88 strict finalization (`tools/w88_verdict.py`,
imported unedited): stage records `preflight -> run -> finalize` appended
in order (the final record first, payload hashes only), then the sorted
LF `SHA256SUMS` over the prospective results root written exclusively
and re-verified in-process; independent post-exit verification is
`tools/w91_verify.py` run as a separate process afterwards (manifest
re-verification, strict summary reload, full freeze re-hash). No file is
written into the results root after the manifest exists.

Synthetic validation frozen with the code (`tools/w91_test.py`, fresh
tiny arrays, scratch retained): both predicate definitions on hand
cases (flat pass, opposed fail, majority-only fail, sum-only fail, zero
dot not agreement, degenerate marking), primary classification incl.
sensitive-tier precedence, welded edge audits (consistent/reversed/
non-manifold), axis-fit recovery of a known signed permutation, and the
W88 finalization protocol (happy path verified from a fresh interpreter,
append-after-manifest refusal, stale-file detection). Dev-phase harness
fixes disclosed in the evaluation: probe JSON char-append compile fix;
material-divergence definition (INT16 quantization tiers are not
attribution-grade); sensitive-tier precedence in primary classification;
per-run unique test scratch. No production semantics, population or
threshold changed in any fix.
