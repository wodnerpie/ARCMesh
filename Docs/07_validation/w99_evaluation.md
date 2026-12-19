# W99 paired synthetic CPU camera-support attribution (one fixed geometry-only atlas per mesh; sphere support closes the global >=99% comparator on both meshes and the per-component gate on thin-gap but not ordinary; single-cone losses vs sphere are overwhelmingly geometric facing/orientation, with FN_normal second and FN_depth tiny but mechanistically explained; no production change, no release claim)

Paired attribution only, under `w99_preregistration.md`: the current
production CPU atlas + rendered depth + bake on the two permitted
W66-diag-20261212/dev-eval1 PLYs (hash-verified, below), with one
fixed atlas per mesh and three equal-budget fresh rigs (Y-ring +40deg,
Z-ring +40deg, sphere; 24 views, identical intrinsics/radius,
common azimuth phase 37deg), plus fresh analytic controls. No
held-out views, no scorer, no new policy/threshold/kernel change, no
hole painting, no fitting to W72 and no claim about its rig. Both W98
ring labels `RECORDS_INSUFFICIENT` and all W72 facts are retained
verbatim; W99 corrects the W98 omission only in its own new code.

## Frozen main result: labels, pairing, verification, parity

Single main run after miniature controls (below) and freeze:
6 launches, exit 0 (`fatal=false`). Labels: ordinary-yring,
ordinary-zring, thingap-yring, thingap-zring
`UNSUPPORTED_GEOMETRY_DOMINANT`; ordinary-sphere, thingap-sphere
`FALSE_NEGATIVE_DOMINANT` (their few not-valid texels are mostly
FN_normal). Mesh support outcomes (pre-registered rule, sphere rig):
ordinary `SUPPORT_CLOSES_GLOBAL_NOT_PER_COMPONENT`, thin-gap
`SUPPORT_CLOSES_GLOBAL_AND_PER_COMPONENT`.

Pairing is exact: per mesh all three rigs report the identical
covered denominator, identical atlas fingerprint (width/height/
charts/texelsPerUnit/coverage/max-distortion), identical
dot-normal histograms, and the evaluator's CSV key-sequence check
(x, y, slot, source triangle, chart, component, area, world
position) found 0 mismatches for every rig pair. The full
valid x paintableGeom x paintableInterp cross-tab was recounted
independently from every texel CSV (counts exact, areas agree) and
conserves on all six runs, including the W98-omitted
`notvalid_not_geom_interp` cell (ordinary-yring 2; thin-gap-yring 4;
thin-gap-zring 5; 0 elsewhere). Instrumented parity is exact on all
runs (0 mismatches both directions, bake source view always
production-visible). Independent-ray brute-force validation:
0 mismatches (131-132 sampled texels/run). W88 strict finalization
verified post-exit from a fresh process: 14 entries, stages
preflight -> run:ordinary-yring -> run:ordinary-zring ->
run:ordinary-sphere -> run:thingap-yring -> run:thingap-zring ->
run:thingap-sphere -> analyze -> finalize, `SHA256SUMS`
`001a93fcebacd78f89c944e0229e2be060c3c519b4cc73df763496e85734ba90`.
Freeze: 14 files, SHA-256
`1a7540c8ef98074966654e5902bf2af99806b203dbeb86a20c146cdac1180ad3`;
preflight PASS with zero launches before the run. Probe exe scanned:
zero SYCL/sycl/DirectX/d3d11/dxgi/oneAPI/ze_loader markers.

Inputs verified before use: ordinary PLY 781,762 B
`617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d`
(14,795 V / 28,246 F, 39 components, largest 27,849 F; bounds
x[-1.073,0.922] y[-0.870,0.685] z[4.529,5.863]); thin-gap PLY
3,980,736 B `abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4`
(75,959 V / 142,583 F, 199 components, largest 137,773 F; bounds
x[-0.609,0.614] y[-0.580,0.977] z[1.976,3.213]).

Fixed atlases (geometry-only, identical across rigs): ordinary
world area 4.6985, texelsPerUnit = sqrt(131072/4.6985) = 167.022,
atlas 707x707, 45 charts, covered 131,317; thin-gap world area
3.9384, texelsPerUnit = 182.430, atlas 809x809, 276 charts, covered
131,784. For scale, the (unused, reference-only) depth-derived
densities on these rigs were 160.4-170.6 (ordinary) and 270.0-288.4
(thingap) texels/unit — the W98 per-rig confound in miniature.

## Per-run coverage, cross-tab and attribution (frozen definitions)

| run | covered | valid | valid frac (count) | valid frac (area) | paintableGeom frac | paintableInterp frac |
|---|---|---|---|---|---|---|
| ordinary-yring24 | 131,317 | 78,565 | 0.598285 | 0.598733 | 0.598140 | 0.598254 |
| ordinary-zring24 | 131,317 | 58,041 | 0.441992 | 0.442360 | 0.450250 | 0.441992 |
| ordinary-sphere24 | 131,317 | 131,257 | 0.999543 | 0.999543 | 0.999855 | 0.999543 |
| thingap-yring24 | 131,784 | 88,597 | 0.672290 | 0.672021 | 0.672742 | 0.672386 |
| thingap-zring24 | 131,784 | 92,508 | 0.701967 | 0.702085 | 0.706030 | 0.701982 |
| thingap-sphere24 | 131,784 | 131,733 | 0.999613 | 0.999613 | 0.999772 | 0.999623 |

Denominators conserve on every run: dedup covered ==
`metrics.triangleTexels` exactly; status, cross-tab, attribution and
per-component sums exact; gutter-only covered texels = 0; bake
`noViewTexels` == covered not-valid.

Attribution of not-valid texels (counts):

| run | not-valid | G_facing | G_occluded | FN_normal | FN_depth | FN_meshray/sampling/other |
|---|---|---|---|---|---|---|
| ordinary-yring | 52,752 | 46,075 | 3,094 | 3,582 | 1 | 0 |
| ordinary-zring | 73,276 | 70,068 | 1,245 | 1,963 | 0 | 0 |
| ordinary-sphere | 60 | 0 | 7 | 53 | 0 | 0 |
| thingap-yring | 43,187 | 38,418 | 2,645 | 2,109 | 15 | 0 |
| thingap-zring | 39,276 | 35,825 | 1,245 | 2,206 | 0 | 0 |
| thingap-sphere | 51 | 0 | 19 | 31 | 1 | 0 |

G_behind_all and G_frustum_all are 0 everywhere. Per-view production
first-reasons over not-valid texels are backface-dominated under
rings (e.g. ordinary-zring 1,752,328 backface evaluations) with
`visible` = 0 everywhere, matching FN_sampling = 0 exactly.

Cross-tab gross flows (the reason geometric fractions must not be
read as bounds on paint): painted-but-not-geometric texels
(`valid_not_geom_interp`) are 3,595 / 879 / 12 (ordinary y/z/sphere)
and 2,058 / 1,680 / 11 (thin-gap), largely offsetting FN_normal in
net terms — e.g. ordinary-yring valid (78,565) exceeds
paintableGeom-covered (78,553) by 12 despite 3,582 FN_normal
texels, because 3,595 texels were painted through
interp-facing/geometric-backfacing views. `valid_not_geom_not_interp`
and `valid_*_not_interp` cells are 0 on every run.
dot(interpolated, geometric) < 0 on 321 (ordinary) / 147 (thin-gap)
covered texels and < 0.5 on 1,038 / 626, identical across rigs per
mesh (same fixed atlas); zero normals = 0.

## Paired losses/recoveries vs sphere, by cause

Losses = sphere valid AND ring not-valid (by ring attribution);
recoveries = ring valid AND sphere not-valid (by sphere attribution).

| mesh-ring | losses | of which G_facing / G_occluded / FN_normal / FN_depth | recoveries | net sphere-ring (pp) |
|---|---|---|---|---|
| ordinary-yring | 52,708 | 46,073 / 3,065 / 3,569 / 1 | 16 (15 FN_normal, 1 G_occluded) | +40.13 |
| ordinary-zring | 73,237 | 70,051 / 1,232 / 1,954 / 0 | 21 (20 FN_normal, 1 G_occluded) | +55.76 |
| thingap-yring | 43,142 | 38,407 / 2,616 / 2,104 / 15 | 6 (FN_normal) | +32.73 |
| thingap-zring | 39,240 | 35,821 / 1,230 / 2,189 / 0 | 15 (10 FN_normal, 5 G_occluded) | +29.76 |

G_* causes are 93.2% / 97.3% / 95.1% / 94.4% of losses respectively;
recoveries are <= 21 texels per pair. Loss mass concentrates in the
largest component (ordinary-yring 52,208 of 52,708 losses in
component 0; thin-gap-yring 40,051 in component 0 plus 2,513 in the
3,127-texel component 47). Cone placement matters and its direction
is mesh-dependent: on ordinary the Y-cone beats the Z-cone by
15.63 pp, on thin-gap the Z-cone beats the Y-cone by 2.97 pp. Both
cones are reported symmetrically; neither is selected, and no
statement about any prior capture's axis is made or implied.

## Gates: global, per-component, area — does support alone plausibly address a gap?

GLOBAL99 (>= 0.99, count and area): sphere passes on both meshes
(0.999543 / 0.999613); every ring fails by 30-56 pp. COMP99
(components with >= 16 covered texels passing at >= 0.99 valid):

| mesh-rig | eligible | pass | largest component (covered, area frac, valid frac) |
|---|---|---|---|
| ordinary-sphere | 16 | 14 | comp 0: 129,806, 98.84%, 0.999692 |
| ordinary-yring | 16 | 6 | comp 0: 0.597553 |
| ordinary-zring | 16 | 6 | comp 0: 0.436521 |
| thingap-sphere | 18 | 18 | comp 0: 127,248, 96.56%, 1.000000 |
| thingap-yring | 18 | 7 | comp 0: 0.685252 |
| thingap-zring | 18 | 3 | comp 0: 0.706644 |

Ordinary-sphere's two COMP99 failures are tiny fragments:
component 3 (46 covered, 0.9783 valid, 0.035% of covered area) and
component 14 (78 covered, 0.8205 valid, 0.060% of covered area) —
immaterial to the global fraction, blocking under the strict
any-eligible-component rule. Area-weighted and count fractions
differ by < 0.05 pp on every run (uniform fixed density; H7).

Assessment: sphere-class support plausibly addresses a *global*
coverage gap of the retained comparator's size — the paired
sphere-vs-single-cone differences (29.8-55.8 pp) dwarf the W72
ordinary shortfall below 0.99 (2.73 pp), and sphere reaches
>= 99.95% count and area on both meshes on the fixed atlas. It does
not follow that any single cone, or any particular capture, closes
anything: both cones sit at 44-70%. Per-component, sphere support
closes the gate on thin-gap (18/18) but not ordinary (14/16, two
tiny fragments), so "support alone" is sufficient globally here and
insufficient strictly per-component on ordinary without addressing
those fragments' residual (under sphere they are part of the
53 FN_normal / 7 G_occluded texels, still to be attributed
per-component in any follow-up).

## Thin-gap FN_depth: ring 15 / 0 vs sphere 1 (and the W98 29 vs 2)

W98 reported thin-gap ring (Y-cone, 24 views) FN_depth = 29 on a
328,645-texel atlas vs sphere32 FN_depth = 2 on 288,477 texels
(rates 0.0088% vs 0.0007% of covered). Under W99's paired conditions
(131,784 covered for every rig, 24 views each) the counts are
yring 15, zring 0, sphere 1 (rates 0.0114% / 0 / 0.0008%) — the
Y-cone asymmetry persists at a similar rate, the Z-cone shows none,
and ordinary is 1 / 0 / 0. The pre-registered depth diagnostic
explains the yring cases mechanistically:

- All 15 thingap-yring FN_depth texels have exactly one
  paintableInterp view (prod_depth_views = 1, prod_visible = 0 on
  that view): many views face them interpolately, but only one view
  is simultaneously interp-facing and exact-ray-clear. That single
  qualifying view is depth-rejected, which is therefore fatal.
- The depth excess (sampleDepth / farthestValidDepth within 1.5 px)
  is > 1.25 for 14 of 15 (median 1.599, max 1.643; the remaining
  texel is marginal at 1.023). These are not threshold grazes: the
  rasterised depth neighbourhood is foreground at roughly
  1/1.6 of the sample depth, while the exact independent ray clears
  and the no-depth production variant passes (the FN_depth
  definition). I.e. the exact ray threads a sub-pixel gap between
  foreground fragments, but at 512px the texel's depth neighbourhood
  contains no own-surface pixel — only nearer foreground — so the
  production depth test rejects. The 15 texels scatter over
  11 components (largest component 0: 1; components 105: 3, 47: 2,
  133: 2, eight singletons) in one world band
  (x -0.33..0.16, y -0.16..-0.56, z 2.46..2.68).
- Sphere paints all 15 (paired overlap: ring-FN_depth AND
  sphere-valid = 15): among 24 diverse directions at least one
  qualifying view projects the gap wide enough that own-surface
  depth enters the 1.5 px neighbourhood. Sphere's own single
  FN_depth texel (component 4, excess 1.438) is the analogous
  one-view case with no rescuing direction; both rings miss it.
- Ordinary-yring's single FN_depth texel is the marginal kind
  (excess 1.020, component 0) and sphere paints it.

So the W98 29-vs-2 asymmetry was real but small and cone-specific,
not a generic ring or bake defect: depth-map false occlusion at
512px through thin gaps, fatal only when the cone offers exactly
one ray-clear view of the texel.

## Hypotheses

H1 (support dominates single-cone loss) supported: G_* is
93-97% of paired losses, recoveries <= 21, sphere paints
99.95%+ on the same atlas. H2 (cone placement matters) supported:
ordinary Y-Z = +15.63 pp, thin-gap Y-Z = -2.97 pp; no direction
predicted or selected. H3 (two-way normal residual) supported:
sphere FN_normal = 53 / 31 texels under full support;
painted-but-not-geom = 879-3,595 texels under rings.
H4 (depth/mesh/sampling ~0; FN_depth small, mechanism testable)
supported: FN_meshray/sampling/other = 0 on all six runs;
FN_depth total 17 texels, with excess bins separating the marginal
(1.020) from deep raster-gap (median 1.60) cases. H5 (orientation
vs occlusion separable) supported on controls (below). H6
(per-component harder than global) supported on ordinary
(14/16 under sphere), falsified on thin-gap (18/18) — reported
per mesh, not averaged away. H7 (area ≈ count) supported
(< 0.05 pp everywhere).

## Dev controls (miniature, before freeze; attempt 3 of 3, all pass)

Selftest PASS (all classifier buckets incl. the
paintInterp-without-paintGeom G_* cells, own-BVH vs brute,
geometry-density, farthest-depth, rig equality/phase). Python red
tests PASS (W98 omission = exactly 15 in the synthetic case;
mismatched paired area/position/length/duplicates detected;
parity -> PARITY_FAIL; out-of-sequence and post-manifest stage
appends refused; mini W88 round-trip). Fixtures (brute-stride 1,
paired keys identical, metrics == dedup):

- front_plate (paired): all rigs 100% painted, FN_* = 0.
- closed_sphere (paired): sphere 100%, FN_* = 0; ring losses vs
  sphere 40,679 / 40,755, of which G_facing_geom_all 96.8% / 96.9%
  and G_occluded = 0 (convex: orientation, not occlusion).
- open_cup (paired): sphere 100% painted; Z-ring back-wall losses
  vs sphere = 1,624 texels, 100% G_occluded_all_facing (true ray
  occlusion of a facing wall).
- occluded_plate (single front): all 75,625 not-valid are
  G_occluded_all_facing; occluder component neither = 0.
- flipped_normal_plate (single front): painted 0, FN_normal = all.
- closed_sphere_flipped_normals (paired): painted <= 11 texels per
  rig; sphere FN_normal 99.99% of not-valid; rings FN_normal
  89,936 / 89,821 with the far side G_facing (see Defects).

## Defects found and fixed (all pre-freeze, disclosed)

Dev attempt 1 (`D:/ARCMesh/W99-diag-20261212/`, retained): a JSON
statement-chain syntax error in the new cross-tab block (build
failure, 37.7 s), then a Python test-fixture error (empty-run
texture counts) and a missing scratch directory in `w99_test.py`;
the first dev-controls launch series then crashed in the evaluator
(`not_valid` NameError in the flipped-sphere expectation) after its
probe launches, writing no summary. Attempt 2
(`D:/ARCMesh/W99-diag2-20261212/`, retained): all controls pass
except the flipped-normals ring expectation — the preregistered
"FN_normal >= 95% of not-valid per rig" is geometrically wrong for
a ring (the far side has no paintableGeom view and correctly lands
in G_facing_geom_all; FN_normal share there is the cone's geometric
ceiling share, ~69%). The expectation was restated pre-freeze from
the geometry (sphere >= 95%; rings >= 60% and > G_facing) in the
preregistration, fixture metadata and evaluator, and attempt 3
(`D:/ARCMesh/W99-diag3-20261212/`) passes fully. No main-suite
result was seen before this correction, and no expectation was
loosened for any passing margin (all other controls passed attempts
2-3 unchanged, most exactly). No result file was modified after
finalization; the manifest verifies.

## Decision and the one next action

Descriptive outcome: on a fixed atlas, camera support class — not
the bake's depth/mesh/sampling path — is the binding term for
coverage. Full sphere support paints >= 99.95% (count and area) on
both meshes with exact parity; either single +40deg cone paints
only 44-70%, its losses are 93-97% genuine geometric facing/
occlusion of that cone, and the bake-side residuals are FN_normal
(53 / 31 texels under sphere; thousands gross under rings but
largely offset by painted-but-not-geom) and a mechanistically
explained handful of thin-gap FN_depth texels. Cone axis changes
coverage by up to 15.6 pp with mesh-dependent direction, so no
single-cone conclusion transfers across meshes or captures.

**Next action (one):** fresh-freeze a single paired diagnostic on
the same two hash-verified PLYs and the same fixed-atlas formula
adding one combined rig — Y-cone +40deg and Z-cone +40deg together
at the same total budget (12 + 12 views, same phase/intrinsics/
radius) — against the sphere24 control, with the GLOBAL99/COMP99
gates above pre-registered, to test whether two-cone directional
diversity (rather than full-sphere support) closes the global and
per-component gaps before any capture-guidance or production
normal/depth change is considered.

## Limitations

Both cones and the phase-shifted sphere are fresh development rigs,
not reproductions of any prior capture; absolute ring fractions are
rig-relative and only same-atlas paired contrasts are comparable.
Texel-centre census with per-texel area weights (sub-texel surface
only via area); geometric-facing definitions treat stored winding
as truth, additionally quantified via painted-not-geom cells and
the dot histogram; the independent ray shares the
segment/tolerance convention with production by design (own
traversal, brute-force validated); procedural world-space colours
(colour affects only non-best disagreement drops, which never
unpaint a texel); synthetic development evidence only — no
production default changed, nothing promoted, no release gate
claimed.

## Files

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w99_integration/CMakeLists.txt` | 1,368 | `543cc7e41abbeb4769520e3b2a55eed9df43fc56ef661577e677442e09d3d25f` |
| `tools/w99_integration/w99_probe.cpp` | 94,119 | `8764d627a4ea4e4d9934dc57fb1f26a53b241b0ed2c9d0f7c67d09fcf7c71025` |
| `tools/w99_integration/README.md` | 1,582 | `f27d3e693d6a56ce7d469778b3a0118991f02f4bc4295e81140a09fcd871a9e1` |
| `tools/w99_make_fixtures.py` | 9,596 | `f8c82f1fa75abf6ae643547af5a0a31e87ff807a2c94a29889fc54cf687aa693` |
| `tools/w99_freeze.py` | 2,779 | `28c6f969b26b86b82dad635ec864cd4760f1c48a0340597e97cb25e05ec1a7d4` |
| `tools/w99_evaluate.py` | 53,386 | `220ef27b2d2851b836e5340fa4ed65667abc887f9c0a51262b61bb0fbebc5d7d` |
| `tools/w99_test.py` | 14,299 | `7ad4070af293d81214ea3318b9a881e3fdbb7f5fd9bf6f31b041de2d205ad953` |
| `Docs/07_validation/w99_preregistration.md` | 19,648 | `263d9e6744c5f73539931e681118e226b29b5ca373df4d1c032a96f0f222e473` |
| `Docs/07_validation/w99_evaluation.md` | (this report) | — |
| `D:/ARCMesh/W99-diag3-20261212/evidence/dev-controls.json` | 198,162 | `274003292924510df7ace0280bacaa985de432282edc077335e888c149c1f449` |
| `D:/ARCMesh/W99-prospective-20261212/FREEZE.json` | 8,721 | `1a7540c8ef98074966654e5902bf2af99806b203dbeb86a20c146cdac1180ad3` |
| `D:/ARCMesh/W99-prospective-20261212/results/summary.json` | 230,606 | `ea63b06888d499f704f04a83ae7b63276944160ac8ae1988ea3eb36454b4bae0` |
| `D:/ARCMesh/W99-prospective-20261212/results/SHA256SUMS` | 1,326 | `001a93fcebacd78f89c944e0229e2be060c3c519b4cc73df763496e85734ba90` (14 entries, LF, verified post-exit) |
| `D:/ARCMesh/W99-prospective-20261212/build/Release/w99_probe_cand.exe` | 417,280 | `c6f460731644bc09a4c8ac22629b2bd095f865207459e0ce710489b4f82327c2` |

All new tool/doc files are LF (0 CR bytes, verified). Dev attempts
1-2, test scratch and all builds are retained under the W99 diag/
prospective roots; nothing was deleted. The pre-existing untracked
`tools/__pycache__/` is retained untouched.

## Commands and timings

Wall-timed foreground shells (`time`); short JSON/hash inspections
untimed. **Slowest single shell command: dev controls attempt 2,
73.384 s** (attempts 1/3: 72.909 s crash after launches, 72.661 s
pass; each runs 14 probe launches over ~131k-texel fixed atlases).
First diag build attempt 37.703 s (failed on the JSON chain, fixed
pre-freeze) + successful rebuild 4.936 s (configure 2.763 s);
prospective build 38.043 s (configure 2.857 s); main evaluator
internal wall 41.332 s over 6 launches (slowest `run:thingap-sphere`
8.752 s, then thingap-zring 8.115 s, thingap-yring 7.762 s,
ordinary-sphere 4.271 s, ordinary-zring 3.832 s, ordinary-yring
3.736 s). **Total timed shell time ≈ 350.8 s** plus certainly-short
inspections.

```text
python tools/w99_make_fixtures.py --out D:/ARCMesh/W99-diag3-20261212/controls
python tools/w99_test.py --scratch D:/ARCMesh/W99-diag3-20261212/evidence
cmake -S tools/w99_integration -B D:/ARCMesh/W99-diag-20261212/build
cmake --build D:/ARCMesh/W99-diag-20261212/build --config Release --target w99_probe_cand
D:/ARCMesh/W99-diag-20261212/build/Release/w99_probe_cand.exe selftest
python tools/w99_evaluate.py --dev-controls --probe <diag exe> --fixtures-dir <diag3 controls> --dev-summary <diag3 evidence/dev-controls.json> --work-root D:/ARCMesh/W99-diag3-20261212
cmake -S tools/w99_integration -B D:/ARCMesh/W99-prospective-20261212/build
cmake --build D:/ARCMesh/W99-prospective-20261212/build --config Release --target w99_probe_cand
python tools/w99_freeze.py --evidence-root D:/ARCMesh/W99-prospective-20261212 --probe <prospective exe> --results-dir D:/ARCMesh/W99-prospective-20261212/results
python tools/w99_evaluate.py --preflight-only --probe <prospective exe> --freeze D:/ARCMesh/W99-prospective-20261212/FREEZE.json --results-dir D:/ARCMesh/W99-prospective-20261212/results
python tools/w99_evaluate.py --probe <prospective exe> --freeze D:/ARCMesh/W99-prospective-20261212/FREEZE.json --results-dir D:/ARCMesh/W99-prospective-20261212/results --work-root D:/ARCMesh/W99-prospective-20261212
python tools/w99_evaluate.py --verify-only --probe <prospective exe> --results-dir D:/ARCMesh/W99-prospective-20261212/results
sha256sum -c SHA256SUMS (in results; W88 verify above is authoritative)
```

Compliance: new files only (`tools/w99_*`, `tools/w99_integration/`,
`Docs/07_validation/w99_*`); no prior tool/evidence/production/
`AGENTS.md` edits (the many pre-existing worktree modifications are
untouched parent state); no installs/downloads/commits/pushes; CPU
only (probe exe GPU-marker scan zero hits); no application execution
beyond the isolated probe; no reconstruction; no
real/closed/reserved/W5/blind inputs; no W72 images/cameras/outputs;
no held-out views or scorer; all builds/TEMP/TMP/cwds/evidence under
fresh `D:/ARCMesh/W99-*` roots; no background shells, subagents or
user questions (parent-owned brief only).
