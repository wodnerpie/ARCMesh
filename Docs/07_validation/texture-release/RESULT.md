# Texture-release result: leakage class eliminated in production; per-component coverage remains bounded by parked verdicts

Single fixed-binary measurement under `PLAN.md` (frozen, hash-bound
before the run; preregistration SHA-256
`a33e96c0b81e5d62d601b2f435527016b176726ef994842cb5ceaa69230ebe39`,
91 files, zero-launch preflight PASS). Decisive invocation:
`python tools/texture_release/evaluate.py run` (61.8 s, exit 1 =
gate failures reported, no launch errors) launching the probe on both
retained PLYs, the W72 strict parser (x2) and Blender 5.2 (x2).
Fresh-process `verify` after exit: PASS (preregistration + 17-entry LF
`SHA256SUMS`, file SHA-256
`d8f51467c4b01168dc8a20afd8f3825e2168d43fc8ec833e868f30452b8846f4`).

**Verdict: 11/13 frozen gates pass on each mesh. The W103/W104 leakage
class is eliminated in production (leaked 6+2 -> 0+0 texels, oracle
overlap pairs 134+240 -> 0+0, chosen-but-hidden 6+2 -> 0). Global
coverage, sharpness, seam, distortion, GLB validation, strict topology,
winding and Blender normal-mismatch all pass. Two gates fail, both
precisely bounded below: per-component unpainted (5 ordinary + 2
thin-gap eligible components) and Blender exact vertex count (importer
welds 3 / 9 vertices; triangles exact). No release qualification is
claimed.**

> 🧠 **From Hindsight memory (W67 mesh-to-textured-GLB qualification)** — the initiative context that this path is the auditable mesh-to-textured-GLB handoff; all decisive numbers below come from the frozen run, not memory.

## Decisive numbers (fixed binary, both meshes)

| quantity | ordinary | thin-gap | gate |
|---|---|---|---|
| atlas | 1024², 46 charts, 232.004 tex/unit, 1,881 merged / 5,716 merge-refused, overlapSplits 0 (rejections land in mergeRefusals, as in W104) | 1024², 273 charts, 222.511 tex/unit, 10,266 merged / 20,021 refused, overlapSplits 3 | validateAtlas ✓ |
| oracle within-chart overlap pairs | **0** (baseline 134) | **0** (baseline 240) | == 0 ✓ |
| leakage (evaluateTexture, depth maps present) | **0** (0 from occlusion; baseline 6) | **0** (0; baseline 2) | == 0 ✓ |
| chosen-but-hidden (measureViewVisibility stride 1) | 0 (baseline 6) | 0 (baseline 2) | corroborates ✓ |
| triangle coverage | 0.999254 (253,161 / 253,350) | 0.999736 (196,735 / 196,787) | >= 0.99 ✓ |
| per-component unpainted (eligible >= 16 covered) | **FAIL**: 5 of 22 (below) | **FAIL**: 2 of 25 (below) | <= 0.01 ✗ |
| sharpness | 0.9403 (482,647 pairs) | 0.9416 (330,907 pairs) | >= 0.80 ✓ |
| seam error mean | 0.0511 (5,930 samples) | 0.0461 (37,969 samples) | <= 0.08 ✓ |
| distortion max (layout = metrics) | 0.2249 | 0.2250 | <= 0.25 ✓ |
| GLB (exportGlbChecked preserve) | 1,519,608 B, 19,301 V / 28,246 T, validateGlb ok, max normal err 4.5e-08, majority-only 0 | 6,082,692 B, 108,468 V / 142,583 T, ok, 4.9e-08, 0 | ✓ |
| strict parser vs PLY | passed, winding 1.0, topology exact | passed, winding 1.0 | ✓ / >= 0.999 ✓ |
| Blender 5.2 import | passed, 28,246 T exact, UV-out 0, **19,298 V vs GLB 19,301**, normal-mismatch **0** | passed, 142,583 T exact, UV-out 0, **108,459 V vs 108,468**, mismatch **0** | counts exact ✗ (verts only) / mismatch ✓ |

Per-component failures (covered -> valid texels, unpainted fraction):
ordinary comp 1 (72 F, 612 -> 585, 4.41%), comp 4 (32 F, 319 -> 315,
1.25%), comp 5 (28 F, 162 -> 133, 17.9%), comp 10 (8 F, 17 -> 16,
5.88%), comp 11 (8 F, 20 -> 19, 5.00%); thin-gap comp 2 (185 F,
264 -> 260, 1.52%), comp 11 (21 F, 25 -> 24, 4.00%). Writer-replica
covered totals equal the evaluator's `triangleTexels` exactly on both
meshes (253,350 / 196,787), so the census denominator is not a
second-implementation artefact.

## Why per-component coverage cannot be met on this evidence

Every covered-but-unpainted texel was shadow-classified with the
bake's own `testVisibility` (depth + mesh ray, owner skipped),
substituting only the normal: ordinary 189 missing = **170 FN-normal
candidates** (geometric normal visible in some view, interpolated
normal in none) + **19 unsupported** (no view passes even the geometric
shadow test) + **0 other**; thin-gap 52 = **35 FN-normal + 17
unsupported + 0 other**. Degenerate-geometry texels: 0. The residual
is therefore exactly the W98-W102 population, re-measured at a fresh
phase on the fixed binary:

- Unsupported texels are occluded or back-facing in every one of 24
  full-sphere views. No baker may paint them without inventing colour
  (the bake correctly leaves interior texels invalid; gutter fill
  never crosses into covered triangles).
- FN-normal texels sit on fold/crease faces whose stored interpolated
  normals oppose the geometry (W100: median dot(interpolated,
  geometric) -0.456 / -0.245 on this class). The only proven paint
  route, the area-weighted normal fallback, was rejected by frozen
  verdict W101 (false paints 9-42% on sphere rigs; safety before
  efficacy) and W102 proved no truth-free reject-only guard flips any
  component (strict same-triangle footprint keeps 1/100 sphere
  additions; oracle-only guards need evaluation truth). Reopening
  either route was explicitly out of scope and their verdicts stand.

So COMP99-as-written (<= 1% unpainted on every >= 16-covered-texel
component, greedy per texel) is unreachable on these meshes by any
legitimate production change available under the parked verdicts.
Even painting every FN-normal candidate would leave 19 + 17
unsupported texels unpainted somewhere; several failing components
miss by one to four texels (ordinary comps 4/10/11, thin-gap comp 11),
so flipping them requires recovering exactly their missing texels —
which are either unsupported (unpaintable) or FN-normal (paintable
only by the rejected route, at the false-paint rates W101 measured).
The census recorded classes globally, not per component, so this
bounds the reachable set rather than naming each component's residue;
the bound is already decisive: no non-parked baker change paints
either class. What would unblock it is not a baker tweak: either
(a) a parent decision to re-scope the per-component gate against
capture support (exclude geometrically unsupported texels from the
denominator and report FN-normal separately), or (b) acquisition-side
support for the failing small components in a future capture plus a
newly preregistered, differently-questioned normal-repair diagnostic
(not the parked AW fallback/guard). Neither is done here.

The W72 ring-capture coverage failure (ordinary 0.96270) is likewise
unchanged by this fix and remains support-bound: this measurement
uses a full-support sphere rig by allowlist design (W72's retained
cameras/RGB are consumed evidence and were not opened), under which
global coverage passes at 0.99925 / 0.99974. The atlas change does not
paint unsupported texels on any rig; paired dev numbers move coverage
by < 0.002 pp.

## Blender vertex-count gate (exactness failure, importer welding)

Blender reports 19,298 / 108,459 vertices vs GLB storage 19,301 /
108,468, while triangles, UV range, material image, extents and
normal-mismatch (0 faces, improving on W72's 3 + 7) are exact. The
GLBs contain **zero** exact-duplicate vertices (position+normal+UV
bits, counted independently); Blender's glTF importer welds 3 / 9
vertices sharing position+UV (normal-repair split corners), which
become loop split normals. The frozen gate said counts == GLB
exactly (W72's run happened to have no such coincidences), so it is
reported failed as written rather than redefined after seeing the
numbers. The export itself is not losing geometry: strict-parser
topology vs the PLY is exact and Blender triangle counts are exact.

## Production changes (minimal, each with native tests)

1. `src/geometry/atlas.cpp` (+886 lines vs pre-change production,
   CRLF preserved): verbatim port of the proven W104 overlay detector
   (exact positive-area pair test with big-integer fallback,
   x-sweep candidates; acceptance in `refineCharts`, merge in
   `mergeSmallCharts`, post-pack float32 safety net, and the same
   test in `validateAtlas` naming chart/slots/source triangles).
   No policy change (same cone/distortion/merge/packing; rejections
   reuse existing split machinery; singletons always accepted; every
   source triangle keeps exactly one slot). The only semantic
   additions over the overlay: a dedicated `overlapSplits` counter
   (`src/geometry/atlas.h`, included in `describeCharting`) instead
   of sharing `inversionSplits`, and comment de-labelling.
2. `src/geometry/metrics.cpp` (+10/-1): `locateSurface` applies the
   bake's exact-zero-blend geometric-normal fallback (W103 latent
   C1). Census-zero on both retained meshes, so this is parity
   correctness, not the retained-leak fix; the all-zero-normal
   synthetic control leaked 2,304/2,304 before and 0 after.
3. Deliberately unchanged: evaluator owner selection (max-min-
   barycentric). With overlap eliminated by construction and rejected
   by `validateAtlas`, writer/evaluator owners coincide on interior
   texels; keeping the independent rule keeps the leakage gate strict
   (decisive 0 is measured against the *un-aligned* evaluator).

Native tests (all green in `build/windows-relwithdebinfo`, logs under
`dev-controls/native-tests/`): atlas 23 PASS (new: hand-layout
overlap validation — shared-edge/vertex-touch/repeated-vertex clean,
identical/nested/crossing/sub-texel/vertex-on-edge/partial-edge
rejected naming "overlap"; helicoid splits to 12 overlap-free charts
with overlapSplits 4, flat grid overlapSplits 0), atlas_compact 36,
bake 19 (new zero-normal fallback agreement: decode by the evaluator
must leak 0 where the bake painted 4,096), raster 24, glb 43,
surface_export 72 (0 failures). Probe controls agree: clean quad
leaks 0, corrupt-source controls leak on all 2,304 texels (the
evaluator's zero is sensitivity-backed), helicoid 1 chart -> 12.

## Costs (dev baseline -> decisive, identical rig/binary shape)

Atlas build: ordinary 559 -> 4,111 ms (x7.4; W104 measured x6.1 on
their rig), thin-gap 1,696 -> 11,258 ms (x6.6; W104 x6.1). Whole
probe pipeline: 3.4 -> 7.1 s / 5.5 -> 15.4 s (rig render, census and
export included; W104 bake+evaluate was x2.6-3.3). Peak RSS unchanged
(161.3 -> 159.8 MB / 214.6 -> 214.3 MB). Quality deltas are nil
within noise: charts 45 -> 46 / 276 -> 273, duplicate vertices
4,431 -> 4,500 / 32,492 -> 32,495 (identical to W104's candidate),
density identical (232.004 / 222.511 tex/unit, derived-density search
holds texelsPerUnit), coverage -0.002 pp, seam/sharpness within 1%.
The merge-stage rescans dominate the cost (W104: ~1,900 successful
merge attempts re-test the combined chart); an incremental
cross-pairs-only merge check is the obvious follow-up but is not
needed for correctness and was not done here.

## Cross-validation of every decisive number

- Leakage 0 is corroborated three ways: `evaluateTexture` (0),
  `measureViewVisibility` chosen-but-hidden (0), and the sensitivity
  controls (corruption leaks everywhere it should).
- Overlap 0 is counted by an independent exact-rational Python oracle
  (grid candidates + Fraction clipping; selftest: 6 analytic areas
  incl. the W104 vertex-on-edge 256 texel² case, 30 random
  grid-vs-brute trials, integer-shortcut vs clip consistency). The
  same oracle on the pre-change dev layouts reproduces W104's
  published pair counts exactly (134 / 240), and the baseline layouts
  match W104's published fingerprints (charts, duplicate vertices,
  coverage) — the candidate layouts move exactly as W104 predicted.
- Coverage denominators agree between production metrics and the
  probe's writer-replica census to the texel.
- GLB topology is checked by the production validator, the
  independent W72 strict parser, and Blender — three code paths.

## Defects found in dev (all pre-freeze, none after)

Probe: a `PlyReadResult.error` field misuse (compile error, first
build); hand-layout charting histogram omission (controls initially
rejected for report counts, fixed from the W104 builder); census
shadow test initially lacked the mesh-ray context, classifying all
missing texels as "other" — refined to the bake's context before the
baseline was recorded as evidence (both census versions retained).
Oracle: first selftest case placed the nested triangle outside the
outer one (oracle right, case wrong); the integer SAT shortcut
initially rejected on interior-side separation (contained pairs
missed: 5/4 instead of 134/240) — caught by comparing against pure
rational clipping and W104's published counts, fixed with the
orientation-aware test and folded into the selftest as
shortcut-vs-clip consistency checks; candidate generation was also
sped up (4-texel integer grid + shared-edge/SAT shortcuts confirmed
by clipping) after the first version ran > 6 min on one layout.
Native test: the zero-normal scene initially flipped mesh winding
instead of atlas slot order (bake reads slots) — corrected. No gate,
threshold, rig parameter or decision rule changed at any point; the
fixture (wallpaper frequency 70, sphere phase 197°) was qualified in
dev (sharpness 0.93-0.94, seam 0.046-0.054) before the freeze and not
adjusted after.

## Files

| file | SHA-256 |
|---|---|
| `src/geometry/atlas.cpp` (production port, CRLF) | `d82ed4ee74d7f0afd96c3e7040823585fc62a17e00572f1b9bee42f2421d0e07` |
| `src/geometry/atlas.h` (overlapSplits + validate doc) | `035445798817c8243361d4761fba573b793426eabb1f2ed1a0c99a3f2d427619` |
| `src/geometry/metrics.cpp` (zero-blend parity) | `36d7889b81590a72836e462a2974f72b03e32ee9ee2a0cbdacce813de2ffc04b` |
| `tests/geometry/atlas_tests.cpp` (+2 tests) | `335fabbf49853065d6ce7a8747db905cfa30f3c0ef3a4bf4e8ee93fdc9f3e16f` |
| `tests/geometry/bake_tests.cpp` (+1 test) | `f9f061eaf3f776bf69efcdbd9bc8334c23fe2a98afeabdcf7b587005549a7e87` |
| `tools/texture_release/texture_release_probe.cpp` | `7c22704fe42a2aacf18723fa1abe002caa3f33a99c9ff098c174603658abae62` |
| `tools/texture_release/evaluate.py` | `ce5038c948028458b048ef7947db3e56332f19e2902532ae96ec610dcf2a2471` |
| `tools/texture_release/CMakeLists.txt` | `67c1af25992d2142817594391f2759a6e029d9532261957807b916b9c9386b0f` |
| `Docs/07_validation/texture-release/PLAN.md` | `68702464216d651bc9a8c52574e25969b19f93e26d62e4eac9fcaaaf9456d80c` |
| probe exe (frozen) | `6558f4c82028325731d05d7b9800e0701f5be4e3443f62f55825a1807837e8cf` |
| decisive summary.json | `0a66edd3a78a4afb9fb81e8b40e2e779e9737bfdc65f16857fd448029c0c5eeb` |
| preregistration.json (91 files) | `a33e96c0b81e5d62d601b2f435527016b176726ef994842cb5ceaa69230ebe39` |

Evidence under `D:/ARCMesh/texture-release-20261213/`: `dev-baseline/`
+ `dev-baseline2/` (pre-change paired runs + census refinement,
retained), `dev-candidate/` (candidate dev runs, controls, strict/
Blender qualification), `dev-controls/native-tests/` (6 suite logs),
`freeze/preregistration.json`, `results/` (decisive run.json/layout/
GLB/strict/blender per mesh + summary + LF SHA256SUMS verified
post-exit). Nothing deleted; no commits/pushes; the `arcmesh`
application was never executed (native test exes and the isolated
probe only); no GPU work; no reconstruction; no consumed/real/W5/
blind input opened — only the two allowlisted PLYs and this
workstream's synthetic fixtures.

## Limitations

- Synthetic sphere rig with BVH-rendered colour/depth, not retained
  capture cameras: coverage here is baker-under-full-support. The
  W72 ring-capture numbers (coverage 0.96270 ordinary, held-out
  PSNR ~15 dB vs >= 30) are untouched by this change and by this
  measurement; held-out fidelity remains blocked on pose/geometry
  registration, which needs reconstruction-side work outside this
  allowlist.
- Depth maps are exact mesh renders; real SfM depth noise (W72)
  could reintroduce depth-driven disagreement the owner-overlap fix
  does not address (W103 P2 shows the evaluator attributes it).
- Near-zero (non-exact-zero) normal blends remain a precision
  footnote (W103 C4): census-zero on these meshes at this density,
  not proven impossible in general.
- Atlas build cost x6-7 is the price of the merge rescans; the
  post-pack float32 net still has no end-to-end firing control
  (inherited W104 limitation; validateAtlas covers emitted UVs).
- Synthetic development evidence only. No production default beyond
  the two changes above, nothing promoted, no release gate claimed
  as met overall: 11/13 gates pass per mesh, with the two failures
  bounded above.

## The one next action

Parent decision on the per-component gate: either re-scope COMP99
against capture support (denominator excludes geometrically
unsupported texels; FN-normal reported as its own line, gated only
when a non-parked repair exists) or commission a newly preregistered
diagnostic on a *different* normal-repair mechanism with
footprint-level false-paint gating from the start — the evidence
here (170 + 35 FN-normal texels, 0 other, W101/W102 bounds) says no
further baker tuning on current routes can pass COMP99 as written.
Everything else in the textured-GLB path measured here is green.
