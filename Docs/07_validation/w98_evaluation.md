# W98 CPU development texture-coverage diagnosis (unsupported geometry dominates the fresh ring; under full sphere support coverage is 99.9%+ and the residual is interpolated-normal false negatives; depth/mesh/sampling contribute ~0; ring labels frozen as RECORDS_INSUFFICIENT by an evaluator-ceiling-identity defect affecting 15/18 texels, corrected arithmetically below from retained evidence; no production change, no release claim)

Diagnosis only, under `w98_preregistration.md`: current production
CPU atlas + rendered depth + bake on the two permitted
W66-diag-20261212/dev-eval1 PLYs (hash-verified, below) with fresh
procedural colours and fresh development rigs, plus fresh analytic
fixtures. No held-out views, no scorer, no new policy/threshold/
kernel change, no hole painting. W72 retained facts (ordinary
36,206/37,609 = 0.96270 vs >=0.99; thin-gap 189,536/189,603 =
0.99965) are comparators only; nothing here re-gates them.

## Frozen main result: labels, verification, parity

Single main run after miniature controls (below) and freeze:
4 launches, exit 1 (`fatal=true` from the ring conservation label,
see Defects). Frozen labels: ordinary-sphere and thin-gap-sphere
`FALSE_NEGATIVE_DOMINANT`; ordinary-ring and thin-gap-ring
`RECORDS_INSUFFICIENT` (evaluator defect, quantified below; the
frozen label is preserved verbatim, not repaired). Instrumented
parity is exact on all 4 runs (predicted-painted == valid on every
covered texel; 0 mismatches both directions; bake source view always
production-visible). Independent-ray brute-force validation: 0
mismatches (137-329 sampled texels/run, 712-3,033 comparisons/run).
W88 strict finalization verified post-exit from a fresh process:
10 entries, stages preflight -> run:ordinary-ring ->
run:ordinary-sphere -> run:thin-gap-sphere -> run:thingap-ring ->
analyze -> finalize, `SHA256SUMS`
`4db8b755adf90a1c1c65a366c486cebefbfafaf266badef684cbf16216162f85`.
Freeze: 14 files, SHA-256
`f530d7615c2de9c49d3187d42092064650ae1dd8b7aad8cc9b97bde7f88a4b61`;
preflight PASS with zero launches before the run. Probe exe scanned:
zero SYCL/sycl/DirectX/d3d11/dxgi/oneAPI/ze_loader markers.

Inputs verified before use: ordinary PLY 781,762 B
`617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d`
(14,795 V / 28,246 F, 39 components, largest 27,849 F; bounds
x[-1.073,0.922] y[-0.870,0.685] z[4.529,5.863]); thin-gap PLY
3,980,736 B `abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4`
(75,959 V / 142,583 F, 199 components, largest 137,773 F; bounds
x[-0.609,0.614] y[-0.580,0.977] z[1.976,3.213]).

## Per-run coverage and attribution (frozen definitions)

Denominators conserve on every run: dedup covered == production
`metrics.triangleTexels` exactly; status (valid+gutter-only+neither)
and per-component sums exact; gutter-only *covered* texels = 0 on all
runs; bake `noViewTexels` == covered not-valid on all runs.

| run | covered (dedup=metrics) | valid | valid frac | paintableGeom ceil | paintableInterp ceil |
|---|---|---|---|---|---|
| ordinary-ring (24 @ elev40, Y-cone) | 136,918 | 81,820 | 0.597584 | 0.598877 | 0.597708 |
| ordinary-sphere24 | 131,575 | 131,466 | 0.999172 | 0.999871 | 0.999172 |
| thin-gap-sphere32 | 288,477 | 288,435 | 0.999854 | 0.999910 | 0.999861 |
| thin-gap-ring (24 @ elev40, Y-cone) | 328,645 | 221,349 | 0.673520 | 0.674500 | 0.673663 |

Attribution of not-valid texels (counts; G_* = no paintableGeom view
under this rig, FN_* = paintableGeom exists but production did not
paint):

| run | not-valid | G_facing_geom_all | G_occluded_all_facing | FN_normal | FN_depth | FN_meshray/sampling/other |
|---|---|---|---|---|---|---|
| ordinary-ring | 55,098 | 47,978 (87.1%) | 3,237 (5.9%) | 3,881 (7.0%) | 2 | 0 |
| ordinary-sphere | 109 | 0 | 12 (11.0%) | 97 (89.0%) | 0 | 0 |
| thin-gap-sphere | 42 | 0 | 10 (23.8%) | 30 (71.4%) | 2 | 0 |
| thin-gap-ring | 107,296 | 95,937 (89.4%) | 6,010 (5.6%) | 5,320 (5.0%) | 29 | 0 |

G_behind_all and G_frustum_all are 0 on every run (all rig cameras
front-project the meshes; framing contains the bounding sphere).
Per-view production first-reasons over not-valid texels agree:
ring runs are backface-dominated (ordinary-ring 1,309,112 backface /
5,680 depth / 7,560 mesh / 0 visible per-view evaluations;
thin-gap-ring 2,511,154 / 49,822 / 14,128 / 0) — `visible` = 0 is
exactly FN_sampling = 0. Depth-map false occlusion is negligible
(FN_depth <= 29 texels everywhere) and mesh-ray/sampling/later
rejection is exactly 0, matching `bake.cpp` structure (a surviving
best candidate is always accepted; disagreement only drops non-best
views: 36,432 / 55,936 / 127,389 / 91,221 such drops in bake stats).

Ceilings: under sphere rigs the geometric ceiling is 99.9871%
(ordinary) / 99.9910% (thin-gap) and actual valid is within
0.07 / 0.006 percentage points of it; the interp ceiling equals
actual paintable supply essentially exactly (ordinary-sphere
interp ceiling == actual fraction; thin-gap gap = the 2 FN_depth
texels). Under ring rigs the geometric ceiling (59.89% / 67.45%)
tracks actual valid (59.76% / 67.35%) within 0.13 / 0.10 pp *net*,
but gross flows offset: FN_normal 3,881 / 5,320 unpainted despite a
paintableGeom view, compensated by painted-but-not-geom 3,706 /
5,027 texels painted through interp-facing geometric-backfacing
views. Both directions are interpolated-vs-geometric normal
disagreement: dot(interpolated, geometric) < 0 on 324-341 (ordinary)
/ 241-247 (thin-gap) covered texels and < 0.5 on ~1,039-1,255;
zero geometric/interpolated normals = 0. Best-case statement: if
genuinely invisible surface cannot be painted, sphere-rig coverage
cannot exceed 99.9871% / 99.9910% on these atlases, and the
remaining closable gap to that ceiling is FN_normal (97 / 30 texels)
plus FN_depth (0 / 2).

Area weighting changes nothing material (uniform texelsPerUnit):
area-weighted not-valid fraction vs texel-count — ordinary-ring
0.401978 vs 0.402416; ordinary-sphere 0.000821 vs 0.000828;
thin-gap-ring 0.326709 vs 0.326480; thin-gap-sphere 0.000146 vs
0.000146. Geometric-ceiling area fractions (ordinary-ring /
ordinary-sphere / thin-gap-sphere / thin-gap-ring): 0.599583 /
0.999865 / 0.999909 / 0.674207.

Concentration: ring unpainted is overwhelmingly the largest
component (ordinary 54,561 of 55,098 = 99.0%, top-3 99.4%;
thin-gap largest 100,288 of 107,296 = 93.5%, with the separated
3,266-face part additionally contributing 5,868 neither of its 7,618
covered texels under ring).
Under sphere: ordinary largest component carries 62 of 109 unpainted
(56.9%; second component 14), thin-gap largest carries 0 of 42
(the 3,266-face part carries 34). Components with >=16 covered and
unpainted fraction > 0.01 (retained W72 comparator count only):
ordinary-ring 10/19, ordinary-sphere 6/16, thin-gap-ring 19/36,
thin-gap-sphere 1/34.

Hypotheses: H1 (rig-unsupported dominates ring) supported —
G_* is 93.0% / 95.0% of ring not-valid and sphere on the same meshes
paints 99.9%+. H2 (FN_normal material) supported in absolute ring
counts and as the sphere residual, but small under full support.
H3 (FN_depth) rejected (<=29 texels). H4 (meshray/sampling/later ~0,
parity exact) supported exactly. H5 (accounting/gutter) supported
(metrics == dedup, gutter-covered 0, noView == neither). H6:
area ≈ count; concentration high under ring, diffuse-except-small-
parts under sphere.

## Comparability (read before quoting ring numbers)

The fresh ring is a Y-axis cone at elevation 40 degrees (production
synthetic polar axis, preregistered assumption). It does **not**
reproduce W72's SfM ring (ordinary 0.96270 under the original
capture): fresh ring coverage is 0.597584 / 0.673520. The permitted
inputs do not state the original ring axis, and the PLY bounds
(z-extent is the smallest ordinary extent) suggest the original
capture ring was plausibly about a different axis. Absolute ring
fractions are therefore rig-relative artefacts; the comparable
quantities are (a) the same-mesh sphere-vs-ring contrast, (b) the
category shares and ceilings within each rig, and (c) the sphere
absolute coverage/ceilings vs production defaults. Qualitatively
the ring result corroborates W72's own attribution (its ordinary
unpainted texels were ascribed to interior/hole surfaces under a
single ring, concentrated 93% in the largest component there too):
under any single-cone support, geometric-facing failure dominates;
under full support the same bake reaches 99.9%+.

## Dev controls (miniature, before freeze; attempt 3 of 3, all pass)

Selftest (classifier tables incl. FN_depth/FN_meshray/FN_sampling/
G_behind/G_frustum/G_facing + own-BVH vs brute occluder) PASS.
Fixtures (brute-stride 1; metrics == dedup on all):

- front_plate (sphere24): covered 61,009, valid 61,009 (100%),
  FN_* = 0, label NO_UNPAINTED.
- closed_sphere (icosphere, sphere24): covered 672,802, valid
  672,802 (100%), FN_* = 0, label NO_UNPAINTED.
- occluded_plate (single front): covered 79,589, valid 33,793;
  all 45,796 not-valid are G_occluded_all_facing (occluder component
  neither = 0), label UNSUPPORTED_GEOMETRY_DOMINANT.
- flipped_normal_plate (single front, normals -Z): covered 57,121,
  valid 0, FN_normal = 57,121 (all), geometric ceiling 1.0.
- closed_sphere_flipped_normals (sphere24): covered 672,802, valid 9
  (0.0013%), FN_normal 672,629 + FN_depth 164.

## Defects found and fixed (all pre-freeze except the last, disclosed)

Dev attempt 1 (retained, `D:/ARCMesh/W98-diag-20261212/`): control
failures — occluded_plate under a sphere rig painted everything
(finite occluder seen around obliquely; fixture rig changed to a
single front view, expectation unchanged) and a JSON-precision vs
tolerance area mismatch (probe JSON precision 9 -> 15 digits,
evaluator area tolerance 1e-9 -> 1e-6 relative; count conservation
was and remains exact). Attempt 2 (retained,
`D:/ARCMesh/W98-diag2-20261212/`) exposed a summary-layer key mismatch
(`triangleTexels` vs probe `triangle_texels`); fixed in
`tools/w98_*` only. Attempt 3 (retained,
`D:/ARCMesh/W98-diag3-20261212/`) passes fully and is the dev run
matching the frozen code. Two test-fixture arithmetic slips in
`w98_test.py` were fixed the same way. No control expectation was
loosened after seeing results (the flipped-sphere expectation was
restated pre-freeze from "painted ~0 / FN_normal = all" to the
geometry-derived <=2% / >=95% form recorded in the preregistration).

Post-main defect (frozen, reported not repaired): the evaluator's
interp-ceiling conservation identity assumed not-valid texels with a
paintableInterp view are exactly the FN_depth/meshray/sampling/
other buckets. The frozen classifier also places texels with
paintableInterp but no paintableGeom view in G_* buckets; there are
15 (ordinary-ring) / 18 (thin-gap-ring) such texels (verified from
the retained texel CSVs: ordinary-ring G_facing_geom_all with
paintable_interp=1: 15; thin-gap-ring: G_facing 5 +
G_occluded 13). The identity therefore failed by exactly those
counts, labelling both ring captures RECORDS_INSUFFICIENT. Under
the corrected identity
(paintableInterp = valid-paintedNotInterp + interp-FN + G-with-
paintInterp) every count in both ring runs conserves exactly
(81,837 = 81,820 + 2 + 15; 221,396 = 221,349 + 29 + 18), and the
descriptive shares above are unaffected at the reported precision
(the 15/18 texels sit inside G_facing/G_occluded, changing no
bucket by more than 0.03%). Sphere runs needed no correction.
No result file was modified; the manifest still verifies.

## Decision and the one next action

Descriptive outcome: texture coverage loss in the current production
bake is **support-dominated, not bake-dominated**: with full sphere
support the unmodified production atlas/bake paints 99.917% /
99.985% of covered texels (ceilings 99.987% / 99.991%), parity is
exact, and depth/mesh/sampling false negatives total <= 2 texels per
capture; the only material bake-side residual is FN_normal from
stored-normal vs winding disagreement. W72's ordinary shortfall
(1,403 texels at its density) is consistent with ring-support
geometry (its own attribution agrees) plus a small FN_normal
component — it cannot be reproduced or refuted quantitatively from
the fresh Y-cone ring, whose axis does not match the SfM capture.

**Next action (one):** fresh-freeze a single rerun of this census on
the same two hash-verified PLYs that (a) fixes the evaluator
interp-ceiling identity / reports paintInterp-without-paintGeom
G-bucket texels explicitly, and (b) replaces the Y-cone ring mimic
with a Z-axis elevation-40 ring (the bounds-plausible capture axis),
keeping the sphere rigs as controls — to test whether ring
unpainted collapses to W72-scale residuals with FN_normal binding,
before any production normal/winding change is considered.

## Limitations

Ring axis/elevation mimic is approximate (above); texel-centre
census with per-texel area weights (sub-texel surface only via area);
geometric-facing ceiling treats stored winding as truth (globally
inward-wound-but-visible surface would land in G_facing — quantified
here by paintedNotGeom and the dot histogram instead); independent
ray shares the segment/tolerance convention with production by
design (own traversal, brute-validated); sphere-rig colours are
procedural world-space albedo (colour affects only non-best
disagreement drops, which never unpaint a texel); synthetic
development evidence only — no production default changed, nothing
promoted, no release gate claimed.

## Files

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w98_integration/CMakeLists.txt` | 1,318 | `4c7246a714d84a58c205f3bff7e8870e7ca376eb00b58728edd07698561e64e0` |
| `tools/w98_integration/w98_probe.cpp` | 76,275 | `d0a43ad87cf215c65d9abf75fb7eed325625cd485361bc78fae55d03b7940cbb` |
| `tools/w98_integration/README.md` | 1,154 | `b40ce9832f7794778a56ce719da0ac8394087faddcfdd9c867e9716259b7da1c` |
| `tools/w98_make_fixtures.py` | 6,783 | `44b5e1e5e7544dbe1628d4bab824fde8f971f440ae8d97da072a364e7ea9e7ba` |
| `tools/w98_freeze.py` | 2,779 | `866970e19574e7d784086baeb95743b00a57f84543cb1246ede9b4657e8def47` |
| `tools/w98_evaluate.py` | 26,279 | `afe6844e0e4924fed5cb5a8ba2a9d657e43ae93e880a052a53ae3c0fcec4d3e8` |
| `tools/w98_test.py` | 6,635 | `0630c1b79f8dd79ff16be763aade7f55833e7a555be40d687ab5d203d9f96bbd` |
| `Docs/07_validation/w98_preregistration.md` | 14,168 | `929b30122c280f39b1ca11a94a531b972e72d69b0a4b3b95645f772c54012e7e` |
| `Docs/07_validation/w98_evaluation.md` | (this report) | — |
| `D:/ARCMesh/W98-diag3-20261212/evidence/dev-controls.json` | — | `b9341b88b78d381d1b1dc12a61abd2d73a4d925d616e2bca3654abf6207bb15f` |
| `D:/ARCMesh/W98-prospective-20261212/FREEZE.json` | — | `f530d7615c2de9c49d3187d42092064650ae1dd8b7aad8cc9b97bde7f88a4b61` |
| `D:/ARCMesh/W98-prospective-20261212/results/summary.json` | — | `7719a30ff570d054de8ddb0707bcb92096cf5b5fdbb374ceec4f5da585aee1c7` |
| `D:/ARCMesh/W98-prospective-20261212/results/SHA256SUMS` | — | `4db8b755adf90a1c1c65a366c486cebefbfafaf266badef684cbf16216162f85` (10 entries, LF, verified post-exit) |
| `D:/ARCMesh/W98-prospective-20261212/build/Release/w98_probe_cand.exe` | 407,040 | `cef754c03f4d2b069c71baff8a29070f0541b5546c993a24865762f2463b90c5` |

All new tool/doc files are LF (0 CR bytes, verified). Dev attempts
1-2, test scratch and all builds are retained under the W98 diag/
prospective roots; nothing was deleted. The pre-existing untracked
`tools/__pycache__/` is retained untouched.

## Commands and timings

Wall-timed foreground shells (`time`); hash/listing/JSON inspections
certainly short and untimed. **Slowest single shell command: dev
controls attempt 2, 50.279 s** (attempt 3: 49.956 s; attempts are
50 s because the two closed-sphere fixtures derive ~672k covered
texels at 512px/radius-3 framing with brute-stride 1). First dev
build 39.159 s; prospective build 34.441 s (configure 2.726 s);
main evaluator internal wall 31.267 s over 4 launches (slowest
`run:thin-gap-sphere` 13.62 s, then thingap-ring 10.89 s,
ordinary-sphere 3.59 s, ordinary-ring 3.08 s). **Total timed shell
time ≈ 267 s** plus certainly-short inspections.

```text
python tools/w98_make_fixtures.py --out D:/ARCMesh/W98-diag3-20261212/controls
python tools/w98_test.py --scratch D:/ARCMesh/W98-diag3-20261212/evidence
cmake -S tools/w98_integration -B D:/ARCMesh/W98-diag-20261212/build
cmake --build D:/ARCMesh/W98-diag-20261212/build --config Release --target w98_probe_cand
D:/ARCMesh/W98-diag-20261212/build/Release/w98_probe_cand.exe selftest
python tools/w98_evaluate.py --dev-controls --probe <diag exe> --fixtures-dir <diag3 controls> --dev-summary <diag3 evidence/dev-controls.json> --work-root D:/ARCMesh/W98-diag3-20261212
cmake -S tools/w98_integration -B D:/ARCMesh/W98-prospective-20261212/build
cmake --build D:/ARCMesh/W98-prospective-20261212/build --config Release --target w98_probe_cand
python tools/w98_freeze.py --evidence-root D:/ARCMesh/W98-prospective-20261212 --probe <prospective exe> --results-dir D:/ARCMesh/W98-prospective-20261212/results
python tools/w98_evaluate.py --preflight-only --probe <prospective exe> --freeze D:/ARCMesh/W98-prospective-20261212/FREEZE.json --results-dir D:/ARCMesh/W98-prospective-20261212/results
python tools/w98_evaluate.py --probe <prospective exe> --freeze D:/ARCMesh/W98-prospective-20261212/FREEZE.json --results-dir D:/ARCMesh/W98-prospective-20261212/results --work-root D:/ARCMesh/W98-prospective-20261212
python tools/w98_evaluate.py --verify-only --probe <prospective exe> --results-dir D:/ARCMesh/W98-prospective-20261212/results
sha256sum -c SHA256SUMS (in results; W88 verify above is authoritative)
```

Compliance: new files only (`tools/w98_*`, `tools/w98_integration/`,
`Docs/07_validation/w98_*`); no prior tool/evidence/production/
`AGENTS.md` edits (the many pre-existing worktree modifications are
untouched parent state); nothing deleted anywhere; no
installs/downloads/commits/pushes; CPU only (probe exe GPU-marker
scan zero hits); no application execution beyond the isolated probe;
no reconstruction; no real/closed/reserved/W5/blind inputs; no W72
images/cameras/outputs; no held-out views or scorer; all builds/
TEMP/TMP/cwds/evidence under fresh `D:/ARCMesh/W98-*` roots; no
background shells, subagents or user questions (parent-owned
brief only).
