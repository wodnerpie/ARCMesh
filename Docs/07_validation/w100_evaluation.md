# W100 evaluation: fresh-phase sphere still passes GLOBAL99 but not COMP99 on either mesh; the 12+12 double cone recovers much of the single-cone loss yet remains 7.8-21.0 pp below sphere; sphere FN_normal texels are shadow-eligible with own-surface taps and AW-aligned, W95-enriched, fold-associated disagreement — a bounded normal diagnostic candidate is warranted by the frozen rule (no painting, no policy change)

Paired diagnosis only, under `w100_preregistration.md`: the current
production CPU atlas + rendered depth + bake on the two permitted
W66-diag-20261212/dev-eval1 PLYs (hash-verified, below), with the
same fixed geometry-only atlas formula as W99, one fresh 24-view
Fibonacci sphere rig at azimuth phase 83deg, and one paired
equal-budget double-cone rig (12 Y-cone + 12 Z-cone views at +40deg,
same phase/intrinsics/radius), plus minimized analytic controls.
W99's classification of its sphere misses as `FN_normal` is treated
as a hypothesis to diagnose, not as recoverability: W100 tests the
downstream depth/mesh/sample path in a geometric-normal shadow
calculation and the actually-sampled taps, and quantifies tiered
counterfactual headroom. Nothing was painted by the diagnostic, no
view selection was changed, no normal was modified, and no bake
policy is proposed. All W72/W95/W99 verdicts are retained; no
component id or miss from W99 was assumed to repeat — and at the
fresh phase the small-component picture is materially different.

## Frozen main result: labels, pairing, verification, parity

Single main run after miniature controls (below) and freeze:
4 launches, exit 0 (`fatal=false`). Labels: ordinary-sphere and
thingap-sphere `FALSE_NEGATIVE_DOMINANT`; ordinary-doublecone and
thingap-doublecone `UNSUPPORTED_GEOMETRY_DOMINANT`. Mesh support
outcomes (pre-registered rule): sphere on both meshes
`SUPPORT_CLOSES_GLOBAL_NOT_PER_COMPONENT`; double cone on both
meshes `DOUBLECONE_DOES_NOT_CLOSE_GLOBAL`. Normal-diagnostic
decision (frozen rule): `BOUNDED_NORMAL_DIAGNOSTIC_CANDIDATE_WARRANTED`
(both meshes satisfy it independently; detail below).

Pairing is exact: per mesh both rigs report the identical covered
denominator (ordinary 131,317; thin-gap 131,784 — the same fixed
atlases as W99 by the unchanged formula) and identical atlas
fingerprint (707x707/45 charts and 809x809/276 charts,
texelsPerUnit 167.022 / 182.430, coverage and max-distortion
identical), and the by-reference CSV key-sequence check
(x, y, slot, source triangle, chart, component, area, world
position) found 0 mismatches. The full 8-cell cross-tab was
recounted independently from every texel CSV and conserves on all
four runs. Instrumented parity is exact on all runs (0 mismatches
both directions, bake source view always production-visible).
Independent-ray brute-force validation: 0 mismatches (901-1,166
comparisons/run). Atlas `flipped_triangles` = 0 on both meshes, so
the slot geometric normal and the source-triangle winding coincide
in sign here. W88 strict finalization verified post-exit from a
fresh process: 10 entries, stages preflight ->
run:ordinary-sphere -> run:ordinary-doublecone ->
run:thingap-sphere -> run:thingap-doublecone -> analyze ->
finalize, `SHA256SUMS`
`bb36a6e5a67877e9a8b3afd107ec554306476e74748150b9e6dbdc2641f4d0d7`.
Freeze: 16 files, SHA-256
`29455ab64c59e29d3b6ac7e259a9a2029cf89d1aaa6d251f3e8cdbb90d9aef7b`;
preflight PASS with zero launches before the run. Probe exe
scanned: zero SYCL/sycl/DirectX/d3d11/dxgi/oneAPI/ze_loader markers.

Inputs verified before use: ordinary PLY 781,762 B
`617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d`
(14,795 V / 28,246 F); thin-gap PLY 3,980,736 B
`abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4`
(75,959 V / 142,583 F). Zero raw PLY normals and zero AW-cancelled
vertices on both meshes.

## Per-run coverage, cross-tab and attribution

| run | covered | valid | valid frac (count) | valid frac (area) | paintableGeom frac | paintableInterp frac |
|---|---|---|---|---|---|---|
| ordinary-sphere24 | 131,317 | 131,222 | 0.999277 | 0.999271 | 0.999726 | 0.999277 |
| ordinary-doublecone24 | 131,317 | 103,634 | 0.789190 | 0.789809 | 0.803811 | 0.789190 |
| thin-gap-sphere24 | 131,784 | 131,739 | 0.999659 | 0.999660 | 0.999772 | 0.999674 |
| thin-gap-doublecone24 | 131,784 | 121,434 | 0.921462 | 0.921652 | 0.923299 | 0.921561 |

Attribution of not-valid texels (counts):

| run | not-valid | G_facing | G_occluded | FN_normal | FN_depth | FN_meshray/sampling/other |
|---|---|---|---|---|---|---|
| ordinary-sphere | 95 | 0 | 15 | 80 | 0 | 0 |
| ordinary-doublecone | 27,683 | 22,739 | 1,645 | 3,299 | 0 | 0 |
| thin-gap-sphere | 45 | 0 | 14 | 29 | 2 | 0 |
| thin-gap-doublecone | 10,350 | 7,206 | 1,504 | 1,631 | 9 | 0 |

G_behind_all and G_frustum_all are 0 everywhere. Painted-but-not-geom
texels are 21 / 16 under sphere and 1,379 / 1,398 under the double
cone. `FN_meshray`, `FN_sampling`, `FN_other` are 0 on every run:
the bake-side residuals are facing (FN_normal) and a handful of
depth rejections, never mesh-ray or sampling failures.

## Acquisition question (W99 next action): paired doublecone vs sphere

Losses = sphere valid AND doublecone not-valid (by doublecone
attribution); recoveries = doublecone valid AND sphere not-valid
(by sphere attribution).

| mesh | losses | of which G_facing / G_occluded / FN_normal / FN_depth | recoveries | net sphere-doublecone (pp) |
|---|---|---|---|---|
| ordinary | 27,655 | 22,739 / 1,627 / 3,289 / 0 | 67 (59 FN_normal, 8 G_occluded) | +21.01 |
| thin-gap | 10,322 | 7,205 / 1,495 / 1,613 / 9 | 17 (9 FN_normal, 1 FN_depth, 7 G_occluded) | +7.82 |

G_* is 88.1% (ordinary) / 84.3% (thin-gap) of losses; the remainder
is mostly doublecone FN_normal at the cone limbs (see below —
mechanistically unlike the sphere FN_normal population). Two-cone
diversity recovers most of what a single cone loses (absolute
doublecone coverage 78.9% / 92.1% on the identical fixed atlases,
against W99's single-cone 44-70% at its own phase — a retained
comparator only, not a paired contrast), but it does not close the
global gap on either mesh: closing would need +20.1 / +6.8 pp, and
the entire doublecone FN_normal population is only 2.51% / 1.24%
of covered (even the T0 tier reaches only 0.814 / 0.934). Directional
diversity from two cones is therefore not a substitute for
full-direction support on this evidence; no statement about any
prior capture's rig is made.

## Gates (frozen): GLOBAL99 / COMP99 at the fresh phase

GLOBAL99 (count and area >= 0.99): sphere passes on both meshes
(0.999277 / 0.999659); doublecone fails on both by 20.08 / 6.85 pp.
COMP99 (components with >= 16 covered texels):

| mesh-rig | eligible | pass | failing components (covered, valid) |
|---|---|---|---|
| ordinary-sphere | 16 | 11 | 3 (46, 44), 6 (85, 80), 7 (327, 322), 11 (38, 37), 14 (78, 70) |
| ordinary-doublecone | 16 | 6 | 0, 1, 3, 4, 5, 6, 7, 10, 11, 14 |
| thin-gap-sphere | 18 | 16 | 53 (173, 169), 105 (17, 14) |
| thin-gap-doublecone | 18 | 7 | 0, 41, 47, 53, 62, 104, 105, 133, 137, 144, 150 |

At phase 83 the sphere per-component picture differs from W99 on
both meshes (ordinary now fails five components, thin-gap now
fails two — component 105 misses by FN_normal texels plus a
non-FN texel that no normal tier can reach). This is why no
component identity was assumed a priori.

## FN_normal diagnosis (sphere rig, primary)

Sphere FN_normal counts are small (ordinary 80 on 40 distinct
source triangles; thin-gap 29 on 27), so fractions are coarse
(1 texel ≈ 1.3-3.4% of the FN population). All quantities below are
descriptive traces over those texels; none asserts that any stored
array is "true".

Raw vs AW normals. Median dot(interpolated raw, geometric) is
-0.456 (ordinary) / -0.245 (thin-gap): the raw interpolated normal
typically opposes the face. Corner traces straddle the geometry
(median min corner dot -0.53 / -0.63, median max +0.15 / +0.46;
88.8% / 72.4% of FN texels have opposing corner normals,
`vertex_spread_min_dot < 0`). The oriented area-weighted
interpolated normal aligns instead: median dot(AW, geometric)
0.787 / 0.735, > 0.5 on 83.8% / 75.9% of FN texels, median
max AW incidence 0.96 on both meshes, and no AW-zero texels
(`aw_len` median 0.81 / 0.82 — partial cancellation, usable
direction). `paintable_aw` (AW facing passes somewhere) holds for
68/80 ordinary and 24/29 thin-gap FN texels. Per-component traces
agree: every failing component above carries "flip-candidate"
faces (mean raw dot < 0, mean AW dot > 0) — ordinary comps
3/6/7/11/14: 1/1/5/2/4 such faces; thin-gap comp 53: 2, comp 105: 1
— with area-weighted mean corner dots shifting from raw
0.34-0.63 to AW 0.55-0.91 on those components.

Fold association. 68.8% (ordinary) / 48.3% (thin-gap) of sphere FN
texels sit on faces with a fold-back edge neighbour
(`neigh_min_dot_geom < 0`: adjacent face normals > 90deg apart;
244 / 507 such faces mesh-wide). So on ordinary the FN_normal
population is majority fold-associated and on thin-gap just under
half — a local crease/fold geometry is a major correlate of the
stored-normal disagreement, but 31% / 52% of FN texels have no
fold-back neighbour, and the AW direction still aligns on median,
so "fold" alone does not explain the population (this falsifies
H6 as frozen; see Hypotheses).

W95 overlap (descriptive). Sphere FN texels sit on W95-failing
slots at rates 78.8% (ordinary) / 48.3% (thin-gap) vs 0.266% /
0.099% of all covered texels (rate ratios 296x / 489x; distinct
source triangles 40 / 27). Nonpositive-corner counts among FN
texels: ordinary {0:3, 1:17, 2:35, 3:25}, thin-gap {0:2, 1:13, 2:4,
3:10}. Mesh-wide W95-failing faces: 78/28,246 (ordinary), 137/142,583
(thin-gap). The W95 repair lives at the GLB export seam, downstream
of the bake facing test; this overlap is reported as overlap only
and no repair efficacy for painting is claimed or tested.

Shadow path (ignoring only facing). Every sphere FN texel has at
least one shadow candidate (T_loose = 80/80 and 29/29): over the
212 (ordinary) / 89 (thin-gap) geometric-paintable views of FN
texels, the production test with the geometric normal passes
211 / 88 times (1 depth rejection each mesh, 0 mesh rejections;
median depth excess 0.999 / 0.992, i.e. own-surface depth). The
designated best-geometric view is a shadow candidate for 79/80
and 29/29 texels. Interpolated-only clear views among FN texels:
0 on both meshes (geom-only views 212 / 89, both-facing 0) — by
construction there is no view where interpolated facing succeeds
while geometric fails for these texels.

Tap support at the designated view. Median level-tap weights:
own-triangle 0.578 / 0.000, own-component 0.214 / 0.500, foreign
0.000 / 0.000, none 0.000 / 0.000, backside 0.000 / 0.000 (base
taps: own-tri median 1/4, own-comp median 2/4, foreign/none/
backside medians 0). The thin-gap small components sit below tap
footprint scale (level taps land on neighbouring same-component
faces, hence own-tri weight ~0 but own-surface weight ~0.5), which
is exactly why the strict tier collapses there while the
own-component defensible tier does not. Foreign/background/backside
taps are not the binding term for sphere FN texels on median;
centre-ray sampling of tap footprints remains an uncertainty
(below).

Doublecone FN_normal is a different population: median raw dot
0.996 / 0.989 (aligned, not opposed), fold-back neighbours
3.2% / 4.2%, W95-fail rates 1.3% / 2.3%. These are limb-incidence
threshold cases (geometric incidence clears 0.15 somewhere,
interpolated falls just short everywhere clear), not the
opposed-normal sphere population; shadow tiers there
(defensible 2,205 / 1,117) do not bear on the GLOBAL99 gap.

## Headroom tiers, gate arithmetic, uncertainty, decision

Counterfactual accounting only (valid + tier texels, per component
and global); no texel was painted. Sphere rig:

| mesh | T0 | T_loose | T_best | T_defensible | T_strict | T_aw |
|---|---|---|---|---|---|---|
| ordinary (FN=80) | 80 | 80 | 79 | 67 | 33 | 68 |
| thin-gap (FN=29) | 29 | 29 | 29 | 17 | 3 | 24 |

Hypothetical COMP99 passes (of 16 / 18 eligible; now 11 / 16):
ordinary T0/T_loose/T_best 16/16, T_defensible 14/16, T_strict
13/16, T_aw 15/16. Thin-gap: T0/T_loose/T_best/T_defensible/T_aw
17/18, T_strict 16/18. GLOBAL99 already passes under sphere, so
no tier "flips" it; hypothetical global fractions move from
0.999277 to 0.999787 (defensible) / 0.999886 (T0) ordinary and
0.999659 to 0.999788 / 0.999879 thin-gap.

Per failing component (sphere): ordinary comp 3 needs its 2 FN
texels (defensible 2 — flips), comp 7 needs 2 of 4 (defensible 4 —
flips), comp 11 needs 1 of 1 (flips), comp 6 needs all 5
(defensible 2 — does not flip), comp 14 needs all 8 (defensible 7
— misses by one texel). Thin-gap comp 53 needs 3 of 4 FN
(defensible 3 — flips); comp 105 needs all 3 missing texels but
only 2 are FN (defensible 0 there — unreachable by any normal
tier). So even the defensible tier leaves ordinary at 14/16 and
thin-gap at 17/18: warranted is not sufficient.

Uncertainty interval per mesh is [T_strict, T_loose] with
T_defensible as the point tier and T0 (== T_loose here) as the
classification bound: ordinary [33, 80] around 67; thin-gap
[3, 29] around 17. The spread is driven by (i) own-triangle vs
own-component tap credit (thin-gap small faces), (ii) tap-centre
rays vs pixel-area surface mixing, (iii) best-view designation,
and (iv) the unmodelled colour-disagreement path (production
always accepts the best candidate, which the shadow candidate
mirrors, but a real facing change would alter candidate weights
and ordering). Counts are small; treat tier fractions as coarse.

Decision (frozen rule, mechanically applied): both meshes satisfy
(a) a defensible-tier COMP99 flip (ordinary comps 3/7/11;
thin-gap comp 53), (b) T_defensible >= 0.5 * T_loose (67 >= 40;
17 >= 14.5), and (c) T_strict >= 1 (33; 3). Decision:
`BOUNDED_NORMAL_DIAGNOSTIC_CANDIDATE_WARRANTED`. This warrants
only a further bounded diagnostic on synthetic evidence (next
action); W100 implements no candidate and changes no policy.

## Hypotheses

H1 (fresh sphere GLOBAL99) supported on both meshes. H2 split:
doublecone below sphere by > 1 pp on both meshes (+21.01 / +7.82 pp)
supported; losses >= 90% G_* falsified (88.1% / 84.3%, the balance
mostly limb FN_normal). H3 (AW majority alignment) supported
(83.8% / 75.9% with dot_aw_geom > 0.5). H4 (W95 enrichment)
supported on both meshes (296x / 489x; descriptive overlap only).
H5 (defensible headroom >= half of FN) supported on both meshes
(83.8% / 58.6%). H6 (fold-back minority) falsified on ordinary
(68.8% >= half), supported on thin-gap (48.3%) — as frozen
("either mesh") it is falsified. H7 (area ≈ count < 0.05 pp every
run) falsified strictly on ordinary-doublecone (0.062 pp);
<= 0.019 pp on the other three runs. Doubt is reported per mesh,
not averaged away.

## Dev controls (miniature, before freeze; attempt 3 of 3, all pass)

Selftest PASS (all W99 classifier buckets, own-BVH nearest vs
brute, tap classification table, W95 predicate table, AW fold
cancellation, geometry density, farthest-depth replica, sphere vs
doublecone rig equality at phase 83 incl. view-12 Z-cone direction
and odd-view refusal). Python red tests PASS (W98 omission exactly
15 via by-reference W99 helpers; paired-key mismatch; tier nesting
T_strict <= T_defensible <= T_best <= T_loose <= T0 with exact
synthetic counts; decision-rule table warranted/tap-limited/
no-flip; W95 mirror; frozen commands deterministic with phase 83
and sphere/doublecone rigs; mini W88 round-trip). Fixtures
(brute-stride 1, paired keys identical, metrics == dedup):

- front_plate (paired): both rigs 100% painted, FN_* = 0.
- closed_sphere (paired): sphere 100%, FN_* = 0; doublecone losses
  vs sphere 11,386 (8.7% of covered), 92.0% G_facing_geom_all,
  G_occluded losses 0; its 916 FN_normal are limb-threshold cases
  (median raw dot ~0.99), consistent with the main doublecone
  population.
- inverted_plate (single front): painted 0, FN_normal = all
  131,769 not-valid; median aw_len 1.0, dot_aw_geom 1.0;
  T_loose = all FN, T_defensible = 131,765 (4 edge texels lose
  majority tap support).
- fold_flap (single front): painted 60,088, FN_normal 5,624,
  G_facing 65,712 (flap segment); 100% of FN texels have opposing
  corner normals and median aw_len 0.28 (fold-line AW cancellation:
  incident +Z/-Z face area vectors cancel at shared fold vertices),
  vs 1.0 for pure inversion — the diagnostic separates the two.
- occluded_inverted_plate (single front): occluder component
  painted > 0.98, FN_normal 8,463 (uncovered inverted patch),
  G_occluded_all_facing 39,204 (covered patch), back painted > 0.

## Defects found and fixed (all pre-freeze, disclosed)

Dev attempt 1 (`D:/ARCMesh/W100-diag-20261213/`, retained): the
probe JSON normals extension was inserted inside the `dot_hist_10`
array, producing malformed JSON and an evaluator crash on the
first dev launch (4.708 s, no summary written); fixed in the probe
only (fields moved after the array). A Python red-test synthetic
"no-flip" case was also arithmetically wrong (90 valid + 3 FN of
93 covered flips at T0 by construction); the test now includes
genuine G texels. Dev attempt 2 (`D:/ARCMesh/W100-diag2-20261213/`,
retained): three expectation/geometry defects, all resolved from
geometry before any main result existed — (i) the `fold_flap`
builder's flap winding double-reversed the x-decrease, giving the
flap geometric +Z instead of a fold-back -Z (builder corrected to
the intended pattern; attempt-2 fold numbers are invalid for the
intended control and retained as such); (ii) the closed-sphere
doublecone expectation copied the W99 single-cone >10%/>95%
figures, which do not transfer to the 12+12 union (restated
>1%/>90% from the convex limb geometry; actual 8.7% losses, 92.0%
facing, 0 occluded); (iii) the inverted-plate defensible tier
equality ignored plate-edge tap support (restated >= 99%; actual
131,765/131,769). Attempt 3 passes fully. No main-suite result
was seen before these corrections, and no passing margin was
loosened: the restated bounds are the conservative geometric
ones, and the fold/inversion separation margins are exact or
near-exact. No result file was modified after finalization; the
manifest verifies.

## Decision and the one next action

Descriptive outcome: at a fresh phase on the identical fixed
atlases, full sphere support again passes GLOBAL99 on both meshes
but fails COMP99 on both (ordinary 11/16, thin-gap 16/18); the
12+12 double cone, while far better than either single cone,
remains 21.0 / 7.8 pp below sphere with losses dominated by
genuine geometric facing/occlusion, so two-cone diversity does not
close the acquisition gap. The sphere FN_normal residue is
mechanistically specific: raw interpolated normals oppose the
geometry on creased/fold-associated faces with straddling corner
normals, the slots are overwhelmingly W95-failing, yet the
geometric-paintable views pass the real depth/mesh/sample tests
in shadow (211/212 and 88/89 views) with own-surface taps on
median. The defensible headroom (67 ordinary / 17 thin-gap
texels) would arithmetically flip at least one COMP99 component
per mesh, with a wide strict-to-loose uncertainty interval
([33,80] / [3,29]).

**Next action (one):** a bounded probe-only shadow bake on the
same two hash-verified PLYs and fixed atlases (sphere rig, fresh
phase pre-registered anew): re-run the production bake path in the
probe with the facing normal taken from the oriented
area-weighted normal (only that substitution), and test whether
the T_defensible/T_strict/T_loose tiers predict actual painting
and gate flips, before any production normal-path change is
considered. W100 itself makes no such change.

## Limitations

Both rigs are fresh development rigs, not reproductions of any
prior capture; absolute fractions are rig-relative and only
same-atlas paired contrasts are comparable (W99 single-cone
numbers are retained comparators at a different phase). Texel-
centre census with area weights; tap support samples tap centres,
not pixel areas; geometric-facing definitions use the slot
geometric normal (source winding coincides here: atlas flipped
triangles = 0), additionally traced via raw/AW/W95/fold fields —
no stored array is declared true, and signed volume is
origin-dependent for open components. The independent ray shares
the segment/tolerance convention with production by design (own
traversal, brute-force validated). Shadow eligibility does not
model colour-disagreement drops of non-best views or weight
reordering under a hypothetical facing change. Sphere FN counts
are small (80 / 29), so tier fractions are coarse. Procedural
world-space colours. Synthetic development evidence only — no
production default changed, nothing promoted, no release gate
claimed.

## Files

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w100_integration/CMakeLists.txt` | 1,484 | `3844d85bc0f9d24b1c2c31662d2f8157d0b09905439b98d9c4c85cd7124f138c` |
| `tools/w100_integration/w100_probe.cpp` | 143,441 | `aeac8014bca470fd204647fcd35d055d1bba01c4986787d28a335e655a223524` |
| `tools/w100_integration/README.md` | 2,032 | `d83379c669569b399596c989a89881bad582109880c35dbdd06504e2c335b836` |
| `tools/w100_make_fixtures.py` | 6,506 | `4d14746097619609b3f0843ac6d9ba6433c688e38658f6101dc5bd017f05bae1` |
| `tools/w100_freeze.py` | 2,783 | `37eaa6bdde788cb54769945859fbcd56064956da63c3af310936630a8e4502b4` |
| `tools/w100_evaluate.py` | 41,550 | `242379b9b5a5f7be1a6097019dab3b4ad884ca8a246d82a26b805cd9cc997e0e` |
| `tools/w100_test.py` | 14,563 | `4e6fa14c9543041727805d511eef3a7149800baf9b283a526b734c71a6469cb0` |
| `Docs/07_validation/w100_preregistration.md` | 22,385 | `390d69396328eb96e464c6076a1f9c2743936553e9b1a25f4b030bf74d40d165` |
| `Docs/07_validation/w100_evaluation.md` | (this report) | — |
| `D:/ARCMesh/W100-diag3-20261213/evidence/dev-controls.json` | 111,198 | `599026ac6564962232eee725e67648f4f90d9bf76f820e3c79290dd57a47240f` |
| `D:/ARCMesh/W100-prospective-20261213/FREEZE.json` | 7,483 | `29455ab64c59e29d3b6ac7e259a9a2029cf89d1aaa6d251f3e8cdbb90d9aef7b` |
| `D:/ARCMesh/W100-prospective-20261213/results/summary.json` | 328,023 | `a36aacce742506cc8cdfe1b77728dd742a4ee9bbdb96a0ccd479cf0cca050004` |
| `D:/ARCMesh/W100-prospective-20261213/results/SHA256SUMS` | 958 | `bb36a6e5a67877e9a8b3afd107ec554306476e74748150b9e6dbdc2641f4d0d7` (10 entries, LF, verified post-exit) |
| `D:/ARCMesh/W100-prospective-20261213/build/Release/w100_probe_cand.exe` | 443,392 | `146956fe1e29e2b73af841ec342d555ff6fe0067b2319e2e668d817d3b9c5617` |

All new tool/doc files are LF (0 CR bytes, verified). Dev attempts
1-2, test scratch and all builds are retained under the W100
diag/diag2/diag3/prospective roots; nothing was deleted.

## Commands and timings

Wall-timed foreground shells (`time`); short JSON/hash inspections
untimed. **Slowest single shell command: dev controls attempt 3,
46.617 s** (attempt 2: 44.901 s; attempt 1 crashed after 4.708 s on
the malformed-JSON defect). Builds: diag attempt-1 build 42.869 s
(configure 2.707 s), diag2 build 41.106 s (configure 3.026 s),
diag3 build 43.262 s (configure 3.155 s), prospective build
42.238 s (configure 2.911 s); selftest 0.098 s. Main evaluator
internal wall 42.089 s over 4 launches (slowest `run:thingap-sphere`
11.014 s, then thingap-doublecone 10.362 s, ordinary-sphere
6.339 s, ordinary-doublecone 6.110 s); freeze 0.292 s;
preflight-only 0.257 s; post-exit verify 0.452 s. **Total timed
shell time ≈ 323 s** plus certainly-short inspections.

```text
cmake -S tools/w100_integration -B D:/ARCMesh/W100-diag3-20261213/build
cmake --build D:/ARCMesh/W100-diag3-20261213/build --config Release --target w100_probe_cand
python tools/w100_make_fixtures.py --out D:/ARCMesh/W100-diag3-20261213/controls
python tools/w100_test.py --scratch D:/ARCMesh/W100-diag3-20261213/evidence
python tools/w100_evaluate.py --dev-controls --probe <diag3 exe> --fixtures-dir <diag3 controls> --dev-summary <diag3 evidence/dev-controls.json> --work-root D:/ARCMesh/W100-diag3-20261213
cmake -S tools/w100_integration -B D:/ARCMesh/W100-prospective-20261213/build
cmake --build D:/ARCMesh/W100-prospective-20261213/build --config Release --target w100_probe_cand
python tools/w100_freeze.py --evidence-root D:/ARCMesh/W100-prospective-20261213 --probe <prospective exe> --results-dir D:/ARCMesh/W100-prospective-20261213/results
python tools/w100_evaluate.py --preflight-only --probe <prospective exe> --freeze D:/ARCMesh/W100-prospective-20261213/FREEZE.json --results-dir D:/ARCMesh/W100-prospective-20261213/results
python tools/w100_evaluate.py --probe <prospective exe> --freeze D:/ARCMesh/W100-prospective-20261213/FREEZE.json --results-dir D:/ARCMesh/W100-prospective-20261213/results --work-root D:/ARCMesh/W100-prospective-20261213
python tools/w100_evaluate.py --verify-only --probe <prospective exe> --results-dir D:/ARCMesh/W100-prospective-20261213/results
```

Compliance: new files only (`tools/w100_*`, `tools/w100_integration/`,
`Docs/07_validation/w100_*`); no prior tool/evidence/production/
`AGENTS.md` edits; no installs/downloads/commits/pushes; CPU only
(probe exe GPU-marker scan zero hits); no application execution
beyond the isolated probe; no reconstruction; no
real/closed/reserved/W5/blind inputs; no W72/W99 images, cameras,
outputs or prospective evidence (W99 code/docs reused by reference
only); no held-out views or scorer; all builds/TEMP/TMP/cwds/
evidence under fresh `D:/ARCMesh/W100-*` roots; no background
shells, subagents or user questions (parent-owned brief only).
