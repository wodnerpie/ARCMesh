# W102 evaluation: an oracle reject-only guard could flip two sphere components, but no truth-free strict-footprint guard flips any — decision W102_ORACLE_ONLY_NO_BAKER_SIDE_GUARD (no production change; W101 rejection stands)

Bounded probe-only feasibility diagnostic under
`w102_preregistration.md`. W101's frozen rejection
`AW_FALLBACK_REJECTED_FALSE_PAINT_OR_HARM` is retained verbatim;
W102 asked whether any reject-only guard on the W101 additions
(drop-or-keep per recovered texel, nothing repainted or reweighted)
could rescue components while retaining zero false paints, and
whether W101's post-seam gutter "spill" proxy measured real
cross-chart transfers. Evaluated at fresh phase 211 (sphere24 and
12+12 doublecone) on the two permitted W66-diag-20261212/dev-eval1
PLYs (hash-verified, below), reusing the production bake and the
frozen W101 overlay unchanged (by reference/identity), plus two
instrumentation-only copies proven byte-identical in output.
Truth, components and error were used only by the evaluator.
Nothing was promoted, tuned or changed in production.

## Frozen main result: labels, pairing, verification, parity

Single main run after miniature controls (below) and freeze:
16 launches (2 meshes x sphere/doublecone x base/overlay/
base_instr/overlay_instr), all exit 0. Decision (frozen rule,
mechanically applied): **`W102_ORACLE_ONLY_NO_BAKER_SIDE_GUARD`**
(integrity gates pass; oracle flips sphere components; the
truth-free strict-expanded same-triangle subset flips nothing).

Pairing is exact: covered denominators identical across rigs and
variants per mesh (ordinary 131,317; thin-gap 131,784 — the same
fixed atlases as W99/W100/W101 by the unchanged formula) and
atlas fingerprints identical (ordinary 707x707/45 charts,
texelsPerUnit 167.022; thin-gap 809x809/276 charts, 182.430).
Key mismatches 0 and census mismatches (including the 32 strict
counters) 0 on all four pairs. Replica parity 0 and brute-force
mismatches 0 on every launch. Zero loss and zero pre-seam change
on every variant (lost 0; original-valid pre-seam colour/source/
sample changes 0). Instrument parity exact: seam texture dumps
byte-identical texel-by-texel between instrumented and
uninstrumented variants of both bakes (0 differing texels), CSV
variant parity 0, instrumented valid sets equal uninstrumented.
W88 strict finalization verified post-exit from a fresh process:
58 entries, stages preflight -> 16 runs -> analyze -> finalize,
`SHA256SUMS`
`c597593fc371d2c0f2dffb2011503e4c58a41e03655c1168786ecf35d1c9b166`.
Freeze: 17 files, 16 commands, SHA-256 of FREEZE.json
`cb9241e2e86683bfe0be5ba52f67b9e05ed0e3d9e904d4af9e1bdc1c6df43183`;
preflight PASS with zero launches before the run. Probe exes
scanned: zero SYCL/sycl/DirectX/d3d11/dxgi/oneAPI/ze_loader/OpenCL
markers. Inputs verified: ordinary PLY 781,762 B
`617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d`;
thin-gap PLY 3,980,736 B
`abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4`.

## A. Additions, false paints, oracle bound, strict footprint mass

Baseline-valid sets are the production bake's pre-seam valid sets;
additions are overlay-valid minus baseline-valid (76 / 1,405
ordinary sphere/doublecone; 24 / 862 thin-gap). False paints use
the frozen W101 definition verbatim (replica mismatch, aggregated
or best foreign+none > 0.5, aggregated or best backside <0.15
> 0.5, or pre-seam error above the per-pair harm threshold) —
W101's rejection is reproduced at the fresh phase, not restated:

| mesh-rig | covered | baseline valid | additions | false (rate) | harm thr | oracle kept | strictExpandedTri | strictLevelTri | strictExpandedComp | strictLevelComp |
|---|---|---|---|---|---|---|---|---|---|---|
| ordinary-sphere | 131,317 | 131,213 (99.921%) | 76 | 9 (11.8%) | 0.300 | 67 | 1 | 1 | 36 | 36 |
| thin-gap-sphere | 131,784 | 131,737 (99.964%) | 24 | 11 (45.8%) | 0.347 | 13 | 0 | 0 | 5 | 6 |
| ordinary-doublecone | 131,317 | 103,297 (78.662%) | 1,405 | 314 (22.3%) | 0.354 | 1,091 | 0 | 0 | 324 | 324 |
| thin-gap-doublecone | 131,784 | 121,527 (92.217%) | 862 | 230 (26.7%) | 0.371 | 632 | 0 | 0 | 201 | 209 |

Oracle kept = additions with zero false-paint reasons and known
support (original accepted weights/colours unchanged). Unknown
support dropped 0 texels on every pair (no sentinel rows, no
unknown-incidence taps, no invalid views among additions; the
fail-closed rule was exercised by the synthetic controls). The
`strictExpandedTri` subset contains zero false paints on every
pair, but it is essentially empty: 1 of 100 sphere additions and
0 of 2,267 doublecone additions have *every* active
positive-weight tap in *every* contributing view landing on the
same triangle front-facing. Same-component (own_tri or own_comp,
all front) keeps more (36/76 and 5/24 sphere), still flips
nothing under actual pyramid support (below).

Why strict same-triangle mass is near zero (additions carrying at
least one bad tap; overlapping flags, expanded support):
ordinary-sphere own_comp 69/76, none 29, grazing [0,0.15) 16,
foreign 9, neg (<0) 0. Thin-gap-sphere: own_comp 21/24, none 14,
foreign 11, neg 6, grazing 1. Ordinary-doublecone: own_comp
1,372/1,405, grazing 903, none 266, foreign 8, neg 5. Thin-gap-
doublecone: own_comp 834/862, grazing 447, none 247, foreign 89,
neg 88. W101's `backside` (<0.15) conflates the last two: on
doublecone limbs the dominant bad tap is *grazing* (positive but
<0.15 incidence neighbour taps), with neg taps a minority (5 and
82 level / 88 expanded thin-gap). No addition on any pair carried
a zero-weight tap or zero-weight view (presence 0), so the
active-weight rule changed no main count; it is demonstrated by
the synthetic controls. Maximum pyramid level actually used by
additions: 0 on ordinary (expanded == level exactly), 1 on
thin-gap (expanded strictly smaller: doublecone comp 209 -> 201;
sphere comp 6 -> 5, flip-critical below).

## A. Gate decomposition (GLOBAL99 / COMP99, integer-exact count rule)

Sphere baseline passes GLOBAL99 (count and area) on both meshes;
every subset retains it there. Doublecone stays far below
GLOBAL99 under every subset (best case thin-gap oracle 92.696%
count). COMP99 (eligible = covered >= 16):

| mesh-rig | eligible | baseline pass | all-additions flips | oracle flips | strictExpandedTri flips | impossible (all failing) | possible-but-oracle-insufficient |
|---|---|---|---|---|---|---|---|
| ordinary-sphere | 16 | 12 | 3, 7 | 3 | none | 2 of 4 failing | 1 (comp 7) |
| thin-gap-sphere | 18 | 17 | 53 | 53 | none | 0 of 1 failing | 0 |
| ordinary-doublecone | 16 | 6 | none | none | none | 10 of 10 failing | 0 |
| thin-gap-doublecone | 18 | 8 | none | none | none | 10 of 10 failing | 0 |

Sphere component detail (baseline-failing components;
valid counts vs needed = ceil(0.99*covered)):

- ordinary comp 3 (covered 46, needed 46): baseline 45, all 46,
  oracle 46 — the one missing texel is oracle-clean, so the
  oracle bound flips it; every strict subset keeps 45 (that
  texel's taps are not all-same-triangle-front), so no
  truth-free strict guard flips it.
- ordinary comp 7 (327, needed 324): baseline 311, all 324
  (exactly enough, including false paints), oracle 321 — even
  the oracle upper bound cannot flip it; possible under
  all-additions, insufficient under zero-false-paint.
- ordinary comp 14 (78/78: base 68, all 75) and comp 6 (85/85:
  base 82, all 82): impossible under the additions at all.
- thin-gap comp 53 (173, needed 172): baseline 171, all 173,
  oracle 173 (both additions clean) — oracle flips.
  `strictLevelComp` also reaches 172 (level-centre taps), but
  `strictExpandedComp` stays at 171: under the *actual* level-1
  pyramid blocks one of its taps is mixed. `strictTri` (level
  or expanded) keeps 0. The only non-oracle flip anywhere in
  this run therefore needs component labels (evaluation-only by
  preregistration), level-centre taps instead of actual pyramid
  support, and still is same-component, not same-triangle.

Doublecone: every baseline-failing eligible component on both
meshes is impossible under the additions (baseline + all
additions < needed), so no reject-only guard of any kind —
oracle included — flips a doublecone component. No subset flips
any component from pass to fail anywhere.

Answer to section A's question: a reject-only guard retaining
zero false paints *can* flip sphere components only if it may
use truth/error (oracle kept set: ordinary comp 3, thin-gap
comp 53). The strict footprint support that a baker could decide
without truth — every active tap, over the actual pyramid
blocks, same triangle and front-facing — retains 1/100 sphere
additions and flips nothing. Gate-flip feasibility on strict
footprint support without truth: **none on this evidence**.

## B. Instrumented seam gains and gutter ownership (actual, not proxy)

Instrument parity and mass conservation are exact everywhere:
gain application (seam == pre * gain[chart], M1) 0 mismatches
(max diff <= 6.2e-08, CSV round-trip scale), gutter source
colour equality (M2) 0 mismatches, fill sets == dump gutter sets
(M4) 0, no duplicate fills. Seam pairs: only-in-overlay pairs
(4 ordinary-sphere, 11 ordinary-doublecone, 10 thin-gap-sphere,
45 thin-gap-doublecone) are exactly the pairs involving a changed
texel; only-in-base pairs 0. Gains changed on 3/45 (ordinary-
sphere), 5/45 (ordinary-doublecone), 14/276 (thin-gap-sphere)
and 58/276 (thin-gap-doublecone) charts — in each case some
changed charts are untouched by any changed texel (1, 1, 7, 18),
i.e. gain changes do propagate through the seam graph beyond
touched charts. Every covered original-valid texel whose seam
colour changed (2,338 / 1,929 / 1,381 / 14,768) is explained
exactly by its chart's gain ratio (unexplained 0): chart
gain-only change on covered texels is real and fully accounted.
Pair-weighted mean log gain per seam component (diagnostic only,
production recentres the fit then coordinate-refines) stays
within 0.0061 of zero.

Gutter partition (overlay seam gutter texels; sums exact on
every pair, base accounting exact, lost gutter 0):

| mesh-rig | overlay gutter | unchanged same-source | gain-only same-source | of which covered-source-both | changed source within chart | cross-chart | ambiguous | new gutter (all from changed) |
|---|---|---|---|---|---|---|---|---|
| ordinary-sphere | 108,598 | 99,764 | 8,534 | 2,537 | 261 | 0 | 0 | 39 |
| ordinary-doublecone | 102,943 | 93,074 | 7,377 | 1,930 | 1,098 | 0 | 0 | 1,394 |
| thin-gap-sphere | 295,209 | 283,815 | 11,232 | 4,137 | 158 | 0 | 0 | 4 |
| thin-gap-doublecone | 281,374 | 230,356 | 46,725 | 14,455 | 2,523 | 0 | 0 | 1,770 |

`gain_only_same_source` keeps the frozen definition (same source
texel and chart in both variants, colour differs, M2 exact both
sides). Its printed subcount is operational as implemented:
`gain_only_covered_source_both` = immediate source texel
covered-valid in both seam bakes (2,537 / 1,930 / 4,137 / 14,455 —
the pure chart-gain route); the remainder are same-source
propagations whose immediate source is a filled texel in at
least one variant (chain/role effects), still colour-exact via
M2. Disclosure: the preregistration words the second subcount as
"covered-valid in only one variant"; the frozen implementation
counts "not covered-valid in both" (which also catches
filled-in-both chains). The partition categories and every gate
are unaffected; the subcount is reported here under its
operational meaning. True cross-chart transfers are exactly 0
on every pair — the production invariant (gutter source chart ==
owner chart, neighbours same-chart) is confirmed by direct
instrumentation, as are ambiguous claims (0) and lost gutter (0).
Changed-source-within-chart is real but confined (158–2,523 per
pair, mostly colour-differing). New gutter texels trace
ultimately to changed texels in every case (new_from_changed ==
new_gutter; new_from_original 0).

Frozen W101 proxy, recomputed and cross-tabulated: proxy spill
counts are 977 (ordinary-sphere), 783 (ordinary-doublecone),
3,280 (thin-gap-sphere), 8,403 (thin-gap-doublecone) — and
**every proxy-spill texel is actually `gain_only_same_source`**,
in charts the recovered texels never touched. Proxy candidates
otherwise split into gain-only (non-spill), changed-source-
within-chart (all non-spill) and new gutter (all non-spill).
W101's thin-gap S5 failure was therefore a proxy artefact:
seam-gain refits (plus same-source chain propagation) recolour
gutter in untouched charts; no colour ever crosses a chart
boundary in the gutter fill. (W101's frozen gate is still
reported as failed there; W102's instrumentation explains its
mechanism, it does not retroactively pass it.)

## Dev controls (miniature, before freeze; attempts retained)

Probe selftests PASS on all four executables (48 checks each:
W101 tables at phase 211 plus incidence-category, strict
aggregation — foreign/grazing/neg/none/unknown-incidence
detected, grazing distinguished from neg, zero-weight tap
ignored and counted, own_comp counted apart, empty aggregation
refused — and pyramid block ranges). Python red tests PASS
(strict-flag rows, integer 0.99 gate arithmetic at covered
16/100/101/200, gutter partition on synthetic instrument records
incl. gain-only subcount, decision table, instrumentation diff
audits vs production and vs the W101 overlay with identical
added lines in both copies and no texture writes, 16 frozen
commands at phase 211 with no prior-phase strings, fixture
manifest, W88 round-trip).

Fixture controls (all four variants; generic integrity gates —
parity, M1–M4, ambiguous/cross/lost == 0, no loss — pass on
every fixture in the passing attempt):

- front_plate (single): 100% (>=0.98), additions 0.
- closed_sphere (doublecone, full 131,072 target): baseline
  119,739, overlay 119,749, additions 10, false 2; 5 additions
  carry grazing level taps (limb neighbour taps), 0 neg, 0
  foreign/none; strictExpandedTri keeps 4, all clean.
- inverted_plate (single): baseline 0, overlay 100%; 360
  additions carry none (empty) level taps (plate edge).
- occluded_inverted_plate (single): occluder unchanged >0.98;
  516 additions, 16 carrying foreign level taps (silhouette
  band); covered patch stays invalid.
- bent_sheet (single, new): 2 charts, baseline 4,399, overlay
  8,300, additions 3,901; seam pairs 13 in both variants;
  gutter gain_only_same_source 22 detected on a real bake.
- close_surfaces (single): front unchanged >=0.98; 3,968
  additions all outside the front footprint (0 inside);
  strictExpandedTri keeps 1,026, all clean.

## Defects found and fixed (all pre-freeze, disclosed)

Dev attempt 1 (`D:/ARCMesh/W102-diag-20261213/`, retained): the
preregistered closed_sphere expectations (additions > 0, grazing
tap, gain-only propagation at the 8192 miniature target) proved
geometrically impossible there: covered 8,172, baseline ==
overlay (additions 0), atlas a single chart (production seam
levelling is skipped for one chart, so no pairs/gains exist),
and the only invalid texels are facing-geom (no FN to recover).
Restated from that geometry before freeze: closed_sphere runs
at full target (limb FN texels exist at density; attempt 3
shows 10 additions, 5 grazing), gain-only detection is assigned
to the deterministic synthetic instrument-record control plus
the multi-chart bent_sheet/main bakes, and both are reported as
such. Dev attempt 2 (`D:/ARCMesh/W102-diag2-20261213/`, retained):
bent_sheet seam pairs were 13 in *both* variants (spine boundary
texels are baseline-valid through the shared spine normal), not
overlay-only as first expected; expectation restated from that
geometry (pairs > 0 both sides + same-source propagation), and
the gain-only subcount split (covered-source-both vs rest) was
added to the classifier. Attempt 3 (`W102-diag3-20261213/`)
passes fully. Earlier construction defects, all before any main
result existed: a 31-vs-32-field sentinel in the probe's strict
CSV output, caught by an explicit field count and fixed before
the first build; two Python-test expectation errors (the two
superseded Fill push_back lines in the diff audit; gutter
synthetic-record colour values) corrected from the constructions.
No main-run gate, threshold, subset definition or decision rule
was loosened or changed after freeze; the subcount wording
nuance in section B is disclosed above and changes no verdict.

## Decision and the one next action

**Decision: `W102_ORACLE_ONLY_NO_BAKER_SIDE_GUARD`.** A
reject-only guard exists on paper that flips two sphere
components while retaining zero false paints (ordinary comp 3
and thin-gap comp 53, via the oracle kept set) — but reaching it
requires the evaluation's truth/error knowledge to identify the
false paints. Every truth-free strict-footprint subset fails to
flip any component: same-triangle strict (level or expanded)
keeps 1 of 100 sphere additions and 0 doublecone additions;
same-component expanded keeps 36/76 and 5/24 sphere additions
and still flips nothing (the single level-centre same-component
flip, thin-gap comp 53, disappears under actual pyramid
support and needs component labels besides). Doublecone
components are mostly impossible under the additions outright.
Section B additionally resolves W101's spill mechanism: zero
true cross-chart gutter transfers; all proxy spill is seam-gain
propagation through unchanged sources.

**Next action (one): park the normal (AW interpolated-normal)
fallback; do not implement a strict guard and do not tune this
candidate.** The evidence now bounds what any reject-only guard
can do: without truth it recovers essentially nothing on sphere
and nothing flip-worthy anywhere. Further work would need a
differently questioned, newly preregistered diagnostic (not a
guard tuned to these runs); W102 neither implements nor
evaluates any new bake policy, and no production default changes.

## Limitations

Fresh phase-211 development rigs, not captures; only same-atlas
paired contrasts are comparable. Sphere addition counts are
small (76 / 24), so oracle/strict kept counts are coarse —
reported per mesh-rig, never averaged away. Strict expanded
support samples base pixel centres inside each level tap's
block, not pixel areas (a base pixel can itself mix surfaces
its centre ray misses), so strictExpandedTri is sufficient at
pixel-centre resolution, not a sub-pixel proof. Incidence uses
hit-face geometric normals from stored winding (no stored array
declared true); grazing is [0, 0.15) and neg is <0 by the frozen
W101 floor split, reported but not re-gated. The oracle bound
is exact for reject-only guards of these additions on these
runs only; it says nothing about other phases/meshes or about
repainting/reweighting guards (out of scope, not implemented).
The B subcount nuance is disclosed in section B. Synthetic
development evidence only — no production default changed,
nothing promoted, no release gate claimed, and prior
W72/W95/W99/W100/W101 verdicts are preserved verbatim.

## Files

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w102_make_fixtures.py` | 6,054 | `23209ef60909533efd162198089f0b0c08757ddef148f2f2711506db85db099a` |
| `tools/w102_freeze.py` | 3,788 | `ed4841411c36004661fcddb133df50a5a4dc1b85c2858c364100d663ee22d313` |
| `tools/w102_evaluate.py` | 62,771 | `c9b9337742e28e3394cfecd28d61e87ed1ab26b12a304193698b38ac7d8b8f1f` |
| `tools/w102_test.py` | 19,092 | `29fd460fa6fe6fea9852e44100d8d6c1cf27ea6a56c96138c38fb4e7436ed863` |
| `tools/w102_integration/CMakeLists.txt` | 6,014 | `650fd780e06127e46dff29109b0411ccd6d54009eb6306438ac4b97ef50b3df9` |
| `tools/w102_integration/w102_probe.cpp` | 114,113 | `f3f99e24245d753a028b2fe05e8d3ee06431cc0de95632167a665469500e87fb` |
| `tools/w102_integration/README.md` | 2,961 | `c3ebe8c94bcd3497fe1fb79f26e82c24ddc1be2bb1891a01ad62807eec8522d5` |
| `tools/w102_integration/instr_base/geometry/bake.cpp` | 73,639 | `a85481ee2226d72500a5b4d33e7a539ee79b014a9fda5c1dd9c7c5befea71684` (production CRLF retained uniformly, as in `src/geometry/bake.cpp`) |
| `tools/w102_integration/instr_overlay/geometry/bake.cpp` | 82,397 | `191c98b1ce0abca8f3f854cb4d526d14c9251ce44aaff90193ffc48f678f788a` (W101 overlay CRLF retained uniformly) |
| `Docs/07_validation/w102_preregistration.md` | 28,335 | `4157ef2d2a502368483526035b54ae11d551d9ccac96b134ecb0d170d507f307` |
| `Docs/07_validation/w102_evaluation.md` | (this report) | — |
| `D:/ARCMesh/W102-diag3-20261213/evidence/dev-controls.json` | 56,764 | `726d5bc9cc85c6dccd9e8675c85cdfe0297cb745716e11d103bb9357ed8b7f5e` |
| `D:/ARCMesh/W102-prospective-20261213/FREEZE.json` | 20,664 | `cb9241e2e86683bfe0be5ba52f67b9e05ed0e3d9e904d4af9e1bdc1c6df43183` |
| `D:/ARCMesh/W102-prospective-20261213/results/summary.json` | 80,629 | `5367968ba12aca4347e1c5c0d8cd652eaeff0bceb2c5fb5ef326f503d5cc1a60` |
| `D:/ARCMesh/W102-prospective-20261213/results/SHA256SUMS` | 6,434 | `c597593fc371d2c0f2dffb2011503e4c58a41e03655c1168786ecf35d1c9b166` (58 entries, LF, verified post-exit) |
| `D:/ARCMesh/W102-prospective-20261213/build/Release/w102_probe_base.exe` | 379,392 | `f40b139fa8aa13c4046838f23503ccba5e680da236132c8fd25c982b26d00ccd` |
| `D:/ARCMesh/W102-prospective-20261213/build/Release/w102_probe_overlay.exe` | 382,976 | `b5dbec8b37971f84ae910405d0d465ee47dbccccc4fa4d8d1304f429e38e797b` |
| `D:/ARCMesh/W102-prospective-20261213/build/Release/w102_probe_base_instr.exe` | 383,488 | `a338ff6d008bb156f67fb99fc7c9676ba9b077a432279f39ff5939ffed1b181f` |
| `D:/ARCMesh/W102-prospective-20261213/build/Release/w102_probe_overlay_instr.exe` | 386,560 | `1a82f5b5a530f7073f7a42169ceb57470e93a4e47d7a7d2bcc6984b867a0c2ee` |

All new tool/doc files are LF (0 CR bytes) except the two
instrumented bake copies, which retain their source files'
uniform CRLF by construction (byte copies plus recording hunks).
Dev attempts 1–2, all builds and scratch are retained under the
W102 diag/diag2/diag3/prospective roots; nothing was deleted.

## Commands and timings

Wall-timed foreground shells (`time`); short JSON/hash
inspections untimed. **Slowest single shell command: the main
evaluator shell, 370.773 s** (internal launch total 271.852 s
over 16 launches, slowest `thingap-sphere-base` 22.318 s;
analysis + finalization inside the same shell). Dev controls
attempts 1/2/3 shells: 113.167 s / 173.201 s / 167.738 s
(internal totals 103.635 s / 133.455 s / 130.609 s; slowest
single dev launch 28.830 s, `closed_sphere-doublecone-base`).
Build: configure 2.925 s, build 77.121 s (all four variants in
one build, reused for dev and main — no dev/main rebuild).
Standalone selftests (4 exes): 12.134 s. Freeze 0.426 s;
preflight 0.466 s (zero launches); post-exit verify 1.383 s.
Fixtures/tests/py-compile shells each < 1 s.
**Total timed shell time ≈ 925 s** plus certainly-short
inspections.

```text
cmake -S E:/AI/ARCMesh/tools/w102_integration -B D:/ARCMesh/W102-prospective-20261213/build
cmake --build D:/ARCMesh/W102-prospective-20261213/build --config Release --target w102_probe_base w102_probe_overlay w102_probe_base_instr w102_probe_overlay_instr
python tools/w102_make_fixtures.py --out D:/ARCMesh/W102-diag3-20261213/controls
python tools/w102_test.py --scratch D:/ARCMesh/W102-diag3-20261213/evidence --fixtures-dir D:/ARCMesh/W102-diag3-20261213/controls
python tools/w102_evaluate.py --dev-controls --probe-base <prospective base exe> --probe-overlay <prospective overlay exe> --probe-base-instr <prospective base_instr exe> --probe-overlay-instr <prospective overlay_instr exe> --fixtures-dir D:/ARCMesh/W102-diag3-20261213/controls --dev-summary D:/ARCMesh/W102-diag3-20261213/evidence/dev-controls.json --work-root D:/ARCMesh/W102-diag3-20261213 --results-dir D:/ARCMesh/W102-diag3-20261213/results-unused
python tools/w102_freeze.py --evidence-root D:/ARCMesh/W102-prospective-20261213 --probe-base <prospective base exe> --probe-overlay <prospective overlay exe> --probe-base-instr <prospective base_instr exe> --probe-overlay-instr <prospective overlay_instr exe> --results-dir D:/ARCMesh/W102-prospective-20261213/results
python tools/w102_evaluate.py --preflight-only --probe-base <...> --probe-overlay <...> --probe-base-instr <...> --probe-overlay-instr <...> --freeze D:/ARCMesh/W102-prospective-20261213/FREEZE.json --results-dir D:/ARCMesh/W102-prospective-20261213/results
python tools/w102_evaluate.py --probe-base <...> --probe-overlay <...> --probe-base-instr <...> --probe-overlay-instr <...> --freeze D:/ARCMesh/W102-prospective-20261213/FREEZE.json --results-dir D:/ARCMesh/W102-prospective-20261213/results --work-root D:/ARCMesh/W102-prospective-20261213
python tools/w102_evaluate.py --verify-only --results-dir D:/ARCMesh/W102-prospective-20261213/results
```

Compliance: new files only (`tools/w102_*`,
`tools/w102_integration/`, `Docs/07_validation/w102_*`); W101
overlay/probe and all prior tools/evidence/production/`AGENTS.md`
unedited (W101 overlay linked by reference; W101 evaluator
imported by reference); no deletes; no installs/downloads/
commits/pushes; CPU only (probe exe GPU-marker scan zero hits);
no application execution beyond the isolated probe binaries; no
reconstruction; no real/closed/reserved/W5/blind inputs; no
W72/W99/W100/W101 images, cameras, outputs or prospective
evidence (code/docs/fixtures reused by reference only); no
held-out views or scorer; all builds/TEMP/TMP/cwds/evidence under
fresh `D:/ARCMesh/W102-*` roots; no background shells, subagents
or user questions (parent-owned brief only).
