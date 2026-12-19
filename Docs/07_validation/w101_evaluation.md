# W101 evaluation: the AW fallback recovers exactly the predicted texels and flips COMP99 components on sphere, but paints false-texel colours at rates the frozen zero gate rejects — decision AW_FALLBACK_REJECTED_FALSE_PAINT_OR_HARM (no production change)

Bounded probe-only diagnostic under `w101_preregistration.md`: the
one frozen candidate — at the production bake's original
`candidates.empty()` site only, retry with the oriented
area-weighted (AW) interpolated normal, retaining the geometric
front-facing floor and every production visibility/depth/mesh/
sampling/weight/disagreement/blend/seam rule, failing closed on
zero/undefined/opposed AW or geometric normals — evaluated as an
isolated overlay of production `src/geometry/bake.cpp` against the
unmodified production bake, paired on the identical fixed W99-formula
atlas, on the two permitted W66-diag-20261212/dev-eval1 PLYs
(hash-verified, below), with fresh phase-149 sphere24 and
12+12 doublecone rigs and independently ray-rendered procedural RGB
sources (truth evaluated only, never handed to either baker). All
W72/W95/W99/W100 verdicts are retained; W100's
`BOUNDED_NORMAL_DIAGNOSTIC_CANDIDATE_WARRANTED` warranted exactly
this diagnostic, and this diagnostic's answer is rejection of the
candidate as-is (below). Nothing was promoted, tuned, or changed in
production.

## Frozen main result: labels, pairing, verification, parity

Single main run after miniature controls (below) and freeze:
8 launches, all exit 0. Decision (frozen rule, mechanically
applied): **`AW_FALLBACK_REJECTED_FALSE_PAINT_OR_HARM`**
(safety categories: `falsepaint` on all four mesh-rig pairs;
`postseam` on thin-gap pairs). The efficacy conditions the safety
gate overrode are real and reported in full below: sphere flips
COMP99 components on both meshes (ordinary 10/16 -> 13/16,
thin-gap 16/18 -> 18/18) with zero prediction-bound violations.

Pairing is exact: covered denominators are identical across rigs
and variants per mesh (ordinary 131,317; thin-gap 131,784 — the
same fixed atlases as W99/W100 by the unchanged formula) and atlas
fingerprints are identical (ordinary 707x707/45 charts,
texelsPerUnit 167.022; thin-gap 809x809/276 charts, 182.430).
Key mismatches 0 and census mismatches 0 on all four pairs.
Replica stage parity is exact: 0 mismatches on every launch
(baseline replica vs baseline bake on all covered texels;
combined replica vs overlay bake, including all changed texels).
Independent BVH brute-force validation: 0 mismatches on all
launches (997 rays each). Zero loss and zero pre-seam change hold
everywhere: lost texels 0, original-valid pre-seam colour/source/
sample changes 0 (max diff 0.0) on all pairs. W88 strict
finalization verified post-exit from a fresh process: 26 entries,
stages preflight -> 8 runs -> analyze -> finalize, `SHA256SUMS`
`e4df722107fd9c570e4c104473a35c75546bcf28119fce3fb954adf1d336ec72`.
Freeze (attempt 2, below): 13 files, SHA-256
`a6495906c6cf01fb9e081486645fc0941c6cbb203b23c07e58a6cf6d8b0bfe0b`;
preflight PASS with zero launches before the run. Probe exes
scanned: zero SYCL/sycl/DirectX/d3d11/dxgi/oneAPI/ze_loader/
OpenCL markers.

Inputs verified before use: ordinary PLY 781,762 B
`617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d`;
thin-gap PLY 3,980,736 B
`abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4`.
Zero raw AW-cancelled vertices on both meshes.

## Coverage: baseline vs overlay (GLOBAL99 preserved thresholds)

| run | covered | baseline valid frac (count/area) | overlay valid frac (count/area) | changed | lost |
|---|---|---|---|---|---|
| ordinary-sphere24 | 131,317 | 0.999383 / 0.999379 | 0.999794 / 0.999792 | 54 | 0 |
| ordinary-doublecone24 | 131,317 | 0.787583 / 0.788203 | 0.798952 / 0.799732 | 1,493 | 0 |
| thin-gap-sphere24 | 131,784 | 0.999659 / 0.999660 | 0.999856 / 0.999855 | 26 | 0 |
| thin-gap-doublecone24 | 131,784 | 0.921796 / 0.921979 | 0.928383 / 0.928577 | 868 | 0 |

Sphere baseline passes GLOBAL99 on both meshes (H1 supported);
overlay retains it. Doublecone remains far below GLOBAL99 in both
variants (H5 supported: the fallback is a facing repair, not an
acquisition substitute). Baseline not-valid census: ordinary-sphere
71 FN_normal + 10 G_occluded; thin-gap-sphere 32 FN_normal + 13
G_occluded; ordinary-doublecone 3,227 FN_normal + 22,993
G_facing + 1,674 G_occluded; thin-gap-doublecone 1,627 FN_normal +
4 FN_other + 7,207 G_facing + 1,468 G_occluded. Every changed texel
except one is baseline-classified FN_normal (the exception: one
thingap-doublecone FN_other recovery, measured identically and
included in every gate count below). AW-unusable FN texels
(fail-closed): ordinary 2 per rig, thin-gap 0.

## Tier predictions vs achieved (same new baseline, frozen W100 definitions)

| mesh-rig | FN | T_loose (achieved) | T_best (ach.) | T_defensible (ach.) | T_strict (ach.) | T_aw (ach.) | achieved FN | outside T_loose |
|---|---|---|---|---|---|---|---|---|
| ordinary-sphere | 71 | 71 (54) | 71 (54) | 59 (48) | 32 (29) | 56 (54) | 54 | 0 |
| thin-gap-sphere | 32 | 31 (26) | 31 (25) | 16 (12) | 3 (3) | 26 (26) | 26 | 0 |
| ordinary-doublecone | 3,227 | 3,224 (1,492) | 3,223 (1,492) | 2,098 (1,140) | 458 (262) | 1,499 (1,493) | 1,493 | 0 |
| thin-gap-doublecone | 1,627 | 1,608 (867) | 1,603 (865) | 1,078 (646) | 42 (28) | 885 (867) | 867 | 0 |

The W100 counterfactual tiers predict the actual AW-fallback
painting closely: achieved FN is always inside T_loose (S6 holds,
0 violations), T_aw counts match achieved within 2-18 texels
(the gap is paintableAW-by-independent-ray texels the real
depth/mesh/sample/weight path then rejects), and achieved-in-
defensible is 81% / 75% on sphere (48/59, 12/16), 54% / 60% on
doublecone. H2 is supported. What the tiers could not predict —
and what rejects the candidate — is the sampled colour at those
texels, measured next.

## False paints on ALL changed texels (frozen definition; zero gate)

A changed texel is a false paint iff replica/actual mismatch, or
aggregated/best level foreign+none weight > 0.5, or aggregated/
best backside (<0.15 incidence) weight > 0.5, or pre-seam RGB
error above the frozen per-pair harm threshold
`max(0.30, 2*median + p99 + 0.10)` over baseline-valid errors.

| mesh-rig | changed | false | false % | any foreign/none | any backside | any colour harm | agg foreign mean | agg backside mean | changed err mean/max | harm thr |
|---|---|---|---|---|---|---|---|---|---|---|
| ordinary-sphere | 54 | 5 | 9.3% | 2 | 1 | 2 | 0.018 | 0.033 | 0.097 / 0.377 | 0.300 |
| thin-gap-sphere | 26 | 11 | 42.3% | 10 | 2 | 7 | 0.156 | 0.061 | 0.188 / 0.664 | 0.347 |
| ordinary-doublecone | 1,493 | 362 | 24.2% | 43 | 308 | 28 | 0.001 | 0.241 | 0.120 / 0.607 | 0.358 |
| thin-gap-doublecone | 868 | 220 | 25.3% | 74 | 146 | 34 | 0.039 | 0.202 | 0.127 / 0.685 | 0.371 |

Reason counts (agg/best counted separately): ordinary-sphere
{colour_harm 2, agg_foreign_none 2, best_foreign_none 2,
agg_backside 1, best_backside 1} — five disjoint texels.
Thin-gap-sphere {agg/best foreign_none 10 each, colour_harm 7,
best_backside 2, agg_backside 1} — 10 of 26 recoveries on the small
components sample predominantly foreign/empty taps at their actual
best view, with mean aggregated foreign weight 0.156 (baseline-valid
median error 0.025, p99 0.197, max 0.839 for scale). Doublecone
false paints are dominated by backside-flagged (<0.15) grazing taps
at limb texels (308 / 146 texels) plus foreign/harm subsets.
Accepted-view independent ray clearance was complete on every
changed texel (rayclear incomplete = 0): the production mesh/depth
tests pass at the texel centre; the failures are footprint-level —
the bilinear taps around that centre land on foreign, empty, or
grazing surfaces, and the sampled colour is correspondingly wrong
(changed mean errors 0.10-0.19 vs baseline-valid medians
0.017-0.029). S4 fails on every pair; this alone forces the
rejected decision. H3 is falsified.

## Component gates (eligible = covered >= 16; GLOBAL99/COMP99 thresholds preserved)

Sphere (primary): ordinary eligible 16, baseline pass 10 ->
overlay 13 (flips to pass: comp 1 (81 covered, 79->81), comp 3
(46, 42->46), comp 7 (327, 323->324); near misses comp 14
(78, 68->76), comp 5 (155, 150->152), comp 6 (85, 83->84).
Thin-gap eligible 18, baseline 16 -> overlay 18/18 (comp 53
(173, 171->173), comp 137 (31, 30->31)). No component flips to
fail anywhere; H4's flip condition holds on both meshes — but the
flipping texels include the false paints above (e.g. thin-gap
sphere reaches 18/18 while 11 of its 26 recoveries are false
paints), so the frozen precedence (safety before efficacy) rejects.

Doublecone (stress): ordinary 6/16 -> 6/16, thin-gap 8/18 -> 8/18;
no flips despite +1,493/+868 valid (gains land mostly in the large
component 0 and ineligible/small components).

## Post-seam changes and gutter spill (S5)

Seam validity is per-variant consistent and cross-variant seam
diffs equal the changed sets exactly (both 4/4). Original-valid
texels keep source view/sample count everywhere; pre-seam changes
are 0 (above). Post-seam recolouring of original-valid texels
(seam-gain refit including recovered texels as seam observations):
ordinary-sphere 1,783 texels (mean abs diff 2.3e-05), ordinary-
doublecone 9,670 (1.7e-04), thin-gap-sphere 1,612 (7.4e-05),
thin-gap-doublecone 6,517 (2.7e-04); mean RGB-error change on
original-valid texels is within ±5e-05 on every pair (gate
+0.002 passes). Gutter: new gutter texels 70 / 1,277 (ordinary
sphere/doublecone) and 10 / 1,869 (thin-gap), lost gutter 0.
Changed gutter colours: 7,884 / 8,880 (ordinary), 12,919 / 34,697
(thin-gap). Under the frozen spill proxy (nearest chart rect not
among changed texels' charts), spill is 0 on ordinary but
4,747 (thin-gap-sphere) and 2,114 (thin-gap-doublecone) — thin-gap
fails S5 as frozen, hence the additional `postseam` category.
Mechanism, stated transparently: recovered texels enter the seam
pair set (thin-gap sphere seam pairs 5,149 -> 5,164), the refit
gains propagate through the 276-chart seam graph and recolour
gutter in charts containing no recovered texel (the production
gutter fill itself only ever copies same-chart colours in both
variants, unchanged code; the proxy cannot distinguish gain
propagation from cross-chart copying). The gate is reported as
frozen and failed; it is not restated after the main run. H6 is
supported on ordinary, falsified on thin-gap under the frozen
proxy; the mean-error bound holds everywhere.

## Hypotheses

H1 supported (sphere GLOBAL99 both meshes). H2 supported
(achieved-in-defensible >= half on both sphere meshes; 0 outside
T_loose). H3 falsified (false paints > 0 on all pairs; spill proxy
> 0 on thin-gap). H4 supported as an efficacy statement (flips on
both sphere meshes, no pass lost) but overridden by S4/S5 in the
frozen decision precedence. H5 supported (doublecone recovers
limb FN texels, remains below GLOBAL99). H6 split as above.
Doubt is reported per mesh-rig, not averaged away: ordinary-sphere
is the cleanest pair (5/54 false, spill 0) and still fails the
zero gate.

## Dev controls (miniature, before freeze; attempt 2 of 2, all pass)

Selftests PASS on both executables (tap table, AW gate table, fold
cancellation, BVH vs brute, RGB, blend, rig equality at phase 149).
Python red tests PASS (overlay diff audit: only the two frozen
hunks vs production, no forbidden decision inputs in added lines;
8-cell conservation; key/census mismatch detection; tier nesting;
false-paint/harm-threshold table; decision table; frozen commands;
fixture manifest; W88 round-trip). Fixtures (attempt 2; changed /
main-definition false paints, all confined as preregistered):

- front_plate (paired): both variants 100% (>=0.98 gate), changed 0,
  brute mismatches 0 (attempt 1: 50-64, BVH boundary defect below).
- closed_sphere (paired): sphere 100%, changed 0; doublecone
  changed 11, false paints 1 (limb backside-flagged tap, no
  foreign/harm) — within the preregistered limb allowance.
- inverted_plate (single): baseline 0, overlay 100%; 304 false
  paints, all in the plate-edge band, 0 interior.
- orthogonal_plate (single): baseline 23,209 (17.6%, the oblique
  -X region), overlay 100%; 79 false, all edge-band.
- zero_normal_plate: baseline 100% (production geometric fallback),
  changed 0.
- reversed_winding_plate: 0 / 0. reversed_goodnormals_plate:
  baseline 100%, changed 0, no loss.
- shared_reversed_patch: dot_aw_geom < -0.5 texels painted by
  neither variant (orientation fail-closed works end-to-end);
  overlay recovers the 44,100 +Z-layer texels; 182 edge-band false.
- occluded_inverted_plate: occluder unchanged >0.98 both variants;
  8,463 uncovered patch texels recovered; 128 false paints all
  inside the occluder silhouette band; covered patch stays invalid.
- close_surfaces: front unchanged >=0.98; exposed back ring
  recovered (61,752 changed, all FN_normal); 0 changed under the
  front footprint; 0 false paints.
- fold_flap: baseline 60,088, overlay 60,278; FN texels include
  AW-unusable fail-closed cases; 0 false paints.

## Defects found and fixed (all pre-freeze, disclosed)

Dev attempt 1 (`D:/ARCMesh/W101-diag-20261213/`, retained): (i) two
Python test arithmetic/import defects (stage-sequence length 12 vs
actual 11; W88 mini entry count; missing Counter import) — test
expectations corrected from the constructions. (ii) A genuine
probe BVH defect: rays through a node-boundary x=0 grid line of the
zero-thickness plate have a single-point slab interval that
floating rounding empties, so the BVH pruned real hits (50-64
brute mismatches on front_plate paired controls; centre-column
pixels affected). Fixed by padding node bounds 1e-9 and resolving
nearest-hit ties to the best-facing triangle (also removes
duplicate-layer backside artefacts on shared_reversed_patch:
14,381 -> boundary-only false paints); verified 0 mismatches at
stride 17 and stride 1 thereafter. (iii) The preregistered S5
clause "valid sets identical between variants in the seam bake"
was logically impossible by construction (recovered texels *are*
seam-valid in overlay only); restated from the seam algorithm
(levelling changes colours, never validity) as per-variant
seam=pre consistency plus cross-variant diff = changed set, before
any main result. (iv) Orthogonal-plate expectation corrected from
geometry (stored +X normals face the front camera obliquely on
the -X region; baseline paints 17.6%, not 0). (v) Whole-plate /
occluder / limb fixture false-paint expectations restated as
geometry-derived confinement (plate-edge band, occluder silhouette
band, limb grazing taps) with zero interior false paints required;
the main-run zero gate was NOT changed. Freeze attempt 1
(`D:/ARCMesh/W101-prospective-20261213/`, retained): preflight
correctly refused with zero launches on a frozen-command string
mismatch (path-separator form of exe paths); freeze/verify command
comparison was normalized and the suite refrozen as attempt 2.
Attempt 2 dev controls pass fully; no main-suite result existed
before these corrections, and no main gate threshold was loosened
(S5 correction is a consistency restatement; spill proxy, harm
formula, tap dominance and decision precedence unchanged).

## Decision and the one next action

**Decision: `AW_FALLBACK_REJECTED_FALSE_PAINT_OR_HARM`.** The
candidate does exactly what W100 predicted mechanically — it
paints AW-paintable FN texels (achieved inside T_loose everywhere,
T_aw counts matched within 2-18 texels), flips five COMP99
components across the two sphere meshes, and loses/changes
nothing pre-seam (parity exact, 0 loss, 0 pre-seam change). It
fails because painting is not the same as usable colour: on
sphere, 5/54 (ordinary) and 11/26 (thin-gap) recovered texels
sample predominantly foreign/empty/grazing taps or exceed the
colour-harm threshold at their actual best views; on doublecone
the false rate is ~25%. The production centre-ray/depth/mesh tests
the retry retains cannot see footprint-level tap mixing on these
small/folded components, and the frozen zero-leakage/zero-harm
bar (S4, plus the thin-gap S5 spill proxy) rejects it.

**Next action (one): stop work on this candidate; do not promote
or tune it.** Further work is warranted only as a differently
questioned, newly preregistered diagnostic — e.g. whether a
tap-support-aware retry (baker-side footprint tap verification
before painting a recovered texel) can recover the defensible
subset (48 ordinary / 12 thin-gap sphere texels) without the
false paints. W101 neither implements nor evaluates that policy;
no production default is changed by this result.

## Limitations

Fresh phase-149 development rigs, not captures; only same-atlas
paired contrasts are comparable. Independent ray source/depth
(probe BVH, brute-validated) rather than production rasterising —
absolute fractions are rig-relative. Tap support samples tap
centres, not pixel areas; backside flag is incidence < 0.15
(grazing limb taps count, as in W100 tiers). Procedural colours
are a world-space function: surfaces closer than ~0.005 units in
every channel phase are colour-indistinguishable (tap classes
still separate them). Sphere FN counts are small (71 / 32), so
rates are coarse. The S5 spill proxy conflates seam-gain
propagation with cross-chart gutter copying on many-chart atlases
(reported as frozen). Synthetic development evidence only — no
production default changed, nothing promoted, no release gate
claimed.

## Files

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w101_make_fixtures.py` | 9,243 | `7857f39b8303977e49076efb650b84df152de9b367885a2cb162a2462b2c8df9` |
| `tools/w101_freeze.py` | 3,306 | `dadf83338f613f140240dcfadaf38423ec85bfd322da325802d67d2db573642d` |
| `tools/w101_evaluate.py` | 49,252 | `679b24cfdf721cae31a0e292d7c189517b2117f0c85bfbb9000c6728569b9c98` |
| `tools/w101_test.py` | 13,895 | `07c85c60b2109bbb0af411eaca41cc6bb91b0a95648085df363e67da28ebf755` |
| `tools/w101_integration/CMakeLists.txt` | 4,576 | `6013974d185fb82a72a5a14aa776a684021ff42fce4533e93d0714e2d6051ee0` |
| `tools/w101_integration/w101_probe.cpp` | 99,740 | `82cfd91778ac93715a22e5ad3db6159ad83b20cadee37384c2de3fd8f9cd47d8` |
| `tools/w101_integration/README.md` | 2,199 | `5d513f02da4ce2f0b44483774b166c6d10854483c00a9f6070d75993e8d9e70e` |
| `tools/w101_integration/overlay/geometry/bake.cpp` | 78,190 | `9c2877a847055712471d436d90455a7cb0cb3d92df291d75c9f87a0dae065a6a` (production CRLF retained uniformly, as in `src/geometry/bake.cpp` itself) |
| `Docs/07_validation/w101_preregistration.md` | 26,152 | `94386434d85f881e17543ff77a5319d3eb404bd84759beeff8a4e38c100aee5f` |
| `Docs/07_validation/w101_evaluation.md` | (this report) | — |
| `D:/ARCMesh/W101-diag2-20261213/evidence/dev-controls.json` | 44,692 | `d46106fa5f43397579642dbe41b313fb4c5b71522e0a97d00a2528e7fc947ea9` |
| `D:/ARCMesh/W101-prospective2-20261213/FREEZE.json` | 10,677 | `a6495906c6cf01fb9e081486645fc0941c6cbb203b23c07e58a6cf6d8b0bfe0b` |
| `D:/ARCMesh/W101-prospective2-20261213/results/summary.json` | 147,540 | `bad4d4f5a9ff962b6d1c2acc4a5d88cc7617bb86f44e53f00aba7449a2d44cd6` |
| `D:/ARCMesh/W101-prospective2-20261213/results/SHA256SUMS` | 2,746 | `e4df722107fd9c570e4c104473a35c75546bcf28119fce3fb954adf1d336ec72` (26 entries, LF, verified post-exit) |
| `D:/ARCMesh/W101-prospective-20261213/build/Release/w101_probe_base.exe` | 371,712 | `0848502fb4d048df57312619f0dd447974f61bda3f11823436b3715eb6466569` |
| `D:/ARCMesh/W101-prospective-20261213/build/Release/w101_probe_overlay.exe` | 375,296 | `f70c83ea9d9d744bb1c34dff168ef4fc618ff91a4e190beba4344b429838f524` |

All new tool/doc files are LF (0 CR bytes) except the overlay,
which retains production `bake.cpp`'s uniform CRLF by construction
(byte copy of the production file plus the two hunks). Dev
attempts, freeze attempt 1, test scratch and all builds are
retained under the W101 diag/diag2/prospective/prospective2 roots;
nothing was deleted.

## Commands and timings

Wall-timed foreground shells (`time`); short JSON/hash inspections
untimed. **Slowest single shell command: dev controls attempt 2,
334.810 s** (attempt 1: 286.773 s — paired-fixture launches at
brute-stride 1 plus evaluator recount overhead). Diag builds:
47.713 s, incremental rebuilds 12.726 s / 12.995 s, BVH diagnostic
run 7.173 s. Prospective build 82.026 s (configure 3.692 s);
freeze attempts 1.297 s / 0.473 s; preflight 2.738 s (attempt 1,
failed closed, zero launches) / 0.410 s (attempt 2 PASS). Main
evaluator shell 175.067 s: internal launch total 138.911 s over
8 launches (slowest `thingap-sphere-base` 21.525 s, then
thingap-sphere-overlay 21.419 s, thingap-doublecone-base 19.890 s,
ordinary-sphere-overlay 16.096 s); post-exit verify 1.081 s.
**Total timed shell time ≈ 980 s** plus certainly-short
inspections.

```text
cmake -S tools/w101_integration -B D:/ARCMesh/W101-diag-20261213/build   (both dev attempts; attempt 2 rebuilt incrementally here, work root moved to W101-diag2-20261213)
cmake --build <diag build> --config Release --target w101_probe_base w101_probe_overlay
python tools/w101_make_fixtures.py --out D:/ARCMesh/W101-diag2-20261213/controls
python tools/w101_test.py --scratch D:/ARCMesh/W101-diag2-20261213/evidence --fixtures-dir D:/ARCMesh/W101-diag2-20261213/controls
python tools/w101_evaluate.py --dev-controls --probe-base <diag base exe> --probe-overlay <diag overlay exe> --fixtures-dir D:/ARCMesh/W101-diag2-20261213/controls --dev-summary D:/ARCMesh/W101-diag2-20261213/evidence/dev-controls.json --work-root D:/ARCMesh/W101-diag2-20261213 --results-dir D:/ARCMesh/W101-diag2-20261213/results-unused
cmake -S tools/w101_integration -B D:/ARCMesh/W101-prospective-20261213/build
cmake --build D:/ARCMesh/W101-prospective-20261213/build --config Release --target w101_probe_base w101_probe_overlay
python tools/w101_freeze.py --evidence-root D:/ARCMesh/W101-prospective2-20261213 --probe-base D:/ARCMesh/W101-prospective-20261213/build/Release/w101_probe_base.exe --probe-overlay D:/ARCMesh/W101-prospective-20261213/build/Release/w101_probe_overlay.exe --results-dir D:/ARCMesh/W101-prospective2-20261213/results
python tools/w101_evaluate.py --preflight-only --probe-base <prospective base exe> --probe-overlay <prospective overlay exe> --freeze D:/ARCMesh/W101-prospective2-20261213/FREEZE.json --results-dir D:/ARCMesh/W101-prospective2-20261213/results
python tools/w101_evaluate.py --probe-base <prospective base exe> --probe-overlay <prospective overlay exe> --freeze D:/ARCMesh/W101-prospective2-20261213/FREEZE.json --results-dir D:/ARCMesh/W101-prospective2-20261213/results --work-root D:/ARCMesh/W101-prospective2-20261213
python tools/w101_evaluate.py --verify-only --results-dir D:/ARCMesh/W101-prospective2-20261213/results
```

Compliance: new files only (`tools/w101_*`, `tools/w101_integration/`,
`Docs/07_validation/w101_*`); no prior tool/evidence/production/
`AGENTS.md` edits; no deletes; no installs/downloads/commits/
pushes; CPU only (probe exe GPU-marker scan zero hits); no
application execution beyond the isolated probe binaries; no
reconstruction; no real/closed/reserved/W5/blind inputs; no
W72/W99/W100 images, cameras, outputs or prospective evidence
(code/docs/fixtures reused by reference only); no held-out views
or scorer; all builds/TEMP/TMP/cwds/evidence under fresh
`D:/ARCMesh/W101-*` roots; no background shells, subagents or user
questions (parent-owned brief only).
