# W84 preregistration (FROZEN before the single prospective measurement)

W83 rejected the frozen W82 six-hop connectivity guard
(`CONN-STRESS-REJECTED`): its bounded mesh BFS does not constrain the
walk to the projected 4×4 footprint, so slit/curl shortcuts accept
cross-part taps through long triangles (accepted-cross 26–30% on slit
bands, oracle segment-cross 84%, path-leaves 99%), while on subpixel
tessellations footprint taps sit more than six dual hops away and
acceptance collapses (0–13%) at identical surface. W84 qualifies a
successor mechanism — a **conservative screen-space barrier guard**
(projected footprint) — against production bilinear and the frozen W82
control, on fixtures that isolate tessellation and diagonal effects at
identical geometry. Evaluation only: no production edit, no release
claim either way.

## Compliance (frozen)

- New files only: `tools/w84_probe.cpp`, `tools/w84_evaluate.py`,
  `tools/w84_freeze.py`, `tools/w84_gen_overlay.py`, this
  preregistration and `Docs/07_validation/w84_evaluation.md`. Reused by
  reference, unchanged and hash-bound: `tools/w82_gen_overlay.py` (the
  frozen control; regenerated overlay must equal the frozen W82
  prospective overlay SHA-256
  `334f9693422cff2f68af8e567c2b81fc7625fb1d04325a9dc4d03a64cd85fbe1`),
  `tools/w82_evaluate.py` (raster-check stage),
  `tools/w82_raster_check.cpp`, `tools/w81_evaluate.py` (GLB decode,
  matched masks, metrics, stage receipts, W72 thresholds) and
  `tools/w79_gen_overlay.py` (anchors + Catmull-Rom insert reused by
  both overlay generators).
- All TEMP/TMP, OBJ, compiler cwd, builds and evidence under fresh
  roots `D:/ARCMesh/W84-dev-20261212/` (prior session's retained
  partial dev evidence), `D:/ARCMesh/W84-devfix-20261212/` and
  `D:/ARCMesh/W84-devfix2-20261212/` (dev dress rehearsals, retained)
  and `D:/ARCMesh/W84-prospective-20261212/` (the single prospective
  suite).
- No edits to prior tools, production sources or `AGENTS.md`; nothing
  deleted (including temp/test evidence; generated `__pycache__`
  bytecode from imports is disclosed rather than deleted); no
  installs/downloads, commits or pushes; CPU only; no reconstruction;
  no real, closed, reserved, W5 or blind inputs; no W72/W76–W83
  retained-capture or fixture inputs (W72 thresholds reused as
  absolute gates only; all scenes are fresh synthetic definitions in
  the probe). No GPU.
- One prospective suite after freeze: stages refuse to rerun; freeze
  and preflight abort before any launch on any hash/mask/minima
  mismatch; the raster-check stage must pass before any probe build
  launches. No post-freeze tuning or retries. Dev rehearsals before
  the freeze may fix harness/fixture defects only (recorded below);
  no kernel semantic, constant or gate bound changes in response to
  dev outcomes.
- No background shells, subagents or user questions (parent-owned).
  Every non-trivial shell command is wall-timed; slowest and total are
  reported in the evaluation.
- No analytic truth, alpha, masks, component or part labels feed the
  bake or the footprint decision: the candidate reads only the mesh
  triangles already in `bakeTexture`, the view cameras, and the
  production depth map's tap validity entries. It does not read
  winner-triangle IDs (the W82 raster overlay is linked in all three
  probe builds for evaluation diagnostics only, depth/coverage proven
  byte-identical by the raster-check stage). Labels (component, part,
  analytic frames) are evaluation stratification and oracle inputs
  only. Source alpha is opaque everywhere (asserted in the probe JSON).

## Candidate (frozen)

Three arms, identical inputs, level 0 only (levels ≥1 always
production bilinear), CR kernel `a = −0.5` verbatim unclamped
(exporter clamp01 only):

- `bil` — production `src/geometry/bake.cpp`, kernelId 0.
- `conn` — the frozen W82 overlay from `tools/w82_gen_overlay.py`
  (generated into `<root>/overlay/bake_conn.cpp`, asserted
  byte-identical to the W82 prospective overlay at freeze), kernelId 3.
  Frozen constants: `kConnMaxHops = 6`, `kConnMinNormalDot = cos(40°) =
  0.7660444431189780364`, `kConnMinSinTriangle = 1e-3`. Control only;
  its gates are recorded, not part of the fp verdict conjunction.
- `fp` (candidate) — the W84 overlay from `tools/w84_gen_overlay.py`
  (generated into `<root>/overlay/bake_fp.cpp`; SHA-256 recorded at
  freeze and hash-bound, distinct from conn/raster), kernelId 4.

Both non-bilinear builds link the W82 additive raster overlay (winner
IDs beside depth; raster overlay SHA-256
`5f089556337a8ba03280e955bca495a4239ed50ef2945857c03d42e58c7921dd`),
proven depth/coverage byte-identical to production by the
raster-check stage. Production `bake.cpp` SHA-256
`4e4554ff77659de7ef498f8c6be53279f4df80fae607f11b3110568771a5a16c`,
`raster.cpp` `557c617bf5f9aa5acd79deadace78f684b214c91cadc326efee77e6ebb532caf`
(asserted at freeze and preflight).

### W84 guard definition (frozen constants)

Level-0 Catmull-Rom is used **iff** (a) every tap of the 4×4
neighbourhood carries a valid, finite, positive entry in the source
view's production depth map, and (b) no projected barrier segment
intersects the footprint rectangle (union of the sixteen tap pixel
areas, expanded by `kFpRectMarginPx = 0.25` px). Any other outcome —
border neighbourhood, null depth map, camera-grid mismatch,
invalid/bad tap depth, uncertain view, barrier crossing — falls back
to exact production bilinear. There is no graph-hop limit and no
depth-margin comparison anywhere in the guard.

Barrier edges are derived from the actual mesh and the actual source
camera (no labels/truth/alpha/masks/winner IDs):

- static (view-independent): boundary edges (one incident triangle),
  non-manifold edges (≥3), edges incident to a degenerate triangle
  (`sin` of corner angle < `kFpMinSinTriangle = 1e-3`), repeated-
  triangle edges, and sharp manifold edges whose two geometric unit
  normals turn by more than 30° (`dot < kFpSharpDot = cos30° =
  0.8660254037844386`);
- view-dependent: manifold smooth edges whose two triangles are on
  opposite sides of the view horizon (facing signs differ or are
  zero: a silhouette edge), or whose projected signed areas have
  opposite signs or vanish (a fold/overlap edge in this view), or that
  cannot be projected at all.

Each barrier edge is clipped to the camera slab `z ≥ kFpClipZ = 0.01`,
split into subsegments of at most `kFpSubdivPx = 1.0` projected px by
interpolating in 3D and projecting every subpoint through the
production camera (distortion is applied to the true projected
curve), and inserted into a per-view uniform pixel grid (CSR) by the
cell range of each subsegment's stored float32 bounding box. An edge
whose visible projection exceeds `kFpMaxSubdiv = 1024` subsegments, or
whose visible portion cannot be projected finitely, marks the whole
view uncertain and every level-0 read in that view falls back to
bilinear. The context (edges + per-view grids) is built once per
`bakeTexture` call from the mesh and view cameras; its build time is
timed preprocessing (counted in the paired bake timing and gated
explicitly, see H4) and its resident bytes are reported by the probe
(`fpContextBytes`). Complexity is bounded by
O(edges log edges + views·(barrier subsegments + grid cells + inserted
entries)).

Distortion/clipping accounting: barrier visibility/facing/area tests
use the production `project()` (radial-tangential distortion applied
forward); the 3D clip to `z ≥ 0.01` precedes projection so segments
behind/astride the camera never wrap; taps are judged in the
integer-pixel-centre convention of the production rasteriser.

## Fixtures (frozen; one prospective table, dev dress rehearsals on a disjoint table)

Nine **variants** are separate scenes in one probe process. Each
scene places ONE tessellation of the panel at the identical centre
(1.50×0.85 world), size, camera set and atlas density (texelsPerUnit
64, gutter 4), with every other component byte-identical. Variants
are exact 1-to-4 subdivisions (edge midpoints on the base triangle
planes, so the geometric surface is identical at every level) of one
planar grid (`plane_sub0..3_diagA`, base 6×3; level 2 also
`plane_sub2_diagB` with flipped base diagonals before subdivision)
and of one curved piecewise-planar patch (`curved_sub0..3`, same base
grid, 0.38·xn² bend + 0.10 wave). Tessellation and diagonal effects
are therefore isolated at matched surface, cameras, analytic source
frames, atlas density and held masks (mask hashes are recomputed per
variant GLB and hash-frozen; they are geometrically the same
silhouettes within each surface group, asserted in the evaluator).
Frontal projected panel triangle edges span ≈5.8 px (sub0) → ≈2.9 px
(sub1) → ≈1.4 px (sub2) → ≈0.7 px (sub3) (dev-measured medians over
bake views; prospective values measured in the evaluation).

Seventeen components per scene (probe build order = component
indices; part labels group curl facets 12/13 with `curl_lower` 11,
everything else its own part; component 0 is the variant panel):

- **0 panel** — the variant under test (co-located across variants).
- **1 cont_curved / 2 cont_planar** — continuous controls (exact
  subdivision level 1), identical in every variant scene.
- **3–5 slit_sub / 6–8 slit_wide** — band pairs (3 long quads × 1 row)
  separated by gaps of 0.018 world (subpixel, ≈0.36 px frontal) and
  0.14 world (wide, ≈2.8 px), joined only at the west end by one
  bridge quad sharing real vertices/edges with both bands. The bridge
  is continuous coplanar mesh (z = 0.30): screen segments that pass
  *through the bridge surface* are continuous-surface segments, while
  segments crossing the uncovered gap are shortcuts (oracle
  definition below). Bands are long in x, so the W82 dual path from a
  mid-band anchor to the other band runs through the projected-distant
  bridge in ≤6 hops.
- **9 close_back / 10 close_front** — close parallel pair (front plate
  offset +x/+y and `closeDz = 0.07` toward the cameras, overlapping
  the back plate): a small-depth-step discontinuity control with no
  shared vertices.
- **11–14 curl** — smooth curl self-occlusion: one ribbon strip;
  lower segment +x, two facets turning `curlStepDeg = 35°` each toward
  the cameras, flap at 105° folding back over the lower layer in
  projection. Every junction normal dot is cos35° > cos40° (walk-
  eligible for conn) and < cos30° is false — i.e. 35° turns are sharp
  edges for the footprint guard (`dot < cos30°` ⇒ static barrier), so
  the flap/lower junction itself is a barrier.
- **15 disc_back / 16 disc_front** — disconnected overlapping pair
  (no shared vertices), contrasting flat colours: the disconnected
  control.

Fields: `sine` (prospective tones, channel magnitudes ≈1.53/2.23/2.76
cyc/unit, all below the frozen 0.75-Nyquist bound — asserted per
variant), `smooth`, `fine`, `edge`, `flat` (one constant per component
from the probe table; slit pairs, close pair, curl lower/upper and
disc pair strongly contrasting). Source: `point` only. Uncovered
pixels carry the contrasting textured background; alpha forced
opaque. 6 bake views (front, west-steep, east-steep radial, up
radial, low, closeup exercising level ≥1) + 3 held views (front,
radial, left), IDs disjoint. Atlas target 704 (compact packing),
texelsPerUnit 64, gutter 4, seam levelling on; production path
`renderUntextured` depth → pyramids → `bakeTexture` → preserve export
→ `validateGlb`. Held sizes 168×126, 160×120, 172×128. Dev config is
disjoint (shifted fixtures/cameras/tones, same table shape).

Metrics: decoded-GLB held metrics per variant × kernel × pattern
(pooled/strata PSNR/MAE/holes), sine tone regression and paired L0
trimmed MSE over the panel, per-component fp/conn exercise (probe
`fpByComponent`/`connByComponent` incl. accepted-cross audits),
overshoot, timing, production `evaluateTexture` metrics, per-variant
projected panel edge medians, and the independent segment/graph
oracle (below). All GLB evidence is decoded from the actual
production bake/export path per kernel arm (bil/conn/fp binaries link
their respective bake overlays; ideal-point GLBs are kernel-independent
and hash-checked identical across arms).

## Hypotheses (frozen)

- H1 (tessellation structure): on one continuous surface, fp
  acceptance is invariant to tessellation/diagonal (the guard reads
  projected barrier segments, not dual hops), while conn acceptance
  collapses at subpixel subdivisions. Gate: fp panel acceptance ≥35%
  on every variant (retained W83 tessellation bound) and ≥5% pooled;
  sine panel gains must meet the retained W82/W83 attribution gates
  (amp gain ≥ +0.02 and floor ≥ 0.93, PSNR gain ≥ +1.0 dB, paired L0
  trimmed-MSE ratio ≤ 0.60); per-variant sine/flat deltas reported
  against projected edge size.
- H2 (no off-footprint shortcut): fp refuses every tap set whose
  footprint is crossed by a barrier — subpixel and wide slit gaps
  (boundary edges), curl junctions (sharp edges), close-pair and
  disc-pair boundaries — accepting cross-part taps only where the
  screen segment stays on continuous surface (through the slit
  bridge). Gates: probe accepted-cross ≤2% on every gated
  non-slit component; oracle — fp accepted slit_sub taps segment-cross
  fraction ≤2% (bridge-continuity classification), fp accepted
  slit_wide/curl/disc/close foreign-tap candidates == 0, fp accepted
  clean-category taps segment-cross ≤2%; conn accepted-cross exposure
  on the same fixtures is recorded as the positive baseline (no
  vacuous oracle: denominators below).
- H3 (retained nonregression/crossing/ringing): per-stratum
  fp-vs-bilinear −0.50 dB / MAE / holes gates (W83 form) on every
  pattern/view/component/zone in every variant (bridges 4/7 and curl
  facets 12/13 recorded but excluded — topological/transition
  devices, see minima table; a stratum with count 0 and minimum 0 is
  recorded vacuous and not gated); pooled fp-vs-bilinear
  nonregression per variant/pattern/zone; overshoot within retained
  bounds (outside01 fraction ≤5%, max ≤0.30).
- H4 (cost incl. preparation): fp bake ≤2.0× bilinear median/minimum
  time and ≤+25% peak working set (+32 MiB), 1 warmup + 7 reps,
  sine/point, per variant pooled by median-of-medians; the same ≤2.0×
  bound applies to (fp median + fp context build) vs bilinear median
  (preparation-inclusive). Context bytes and grid pieces/entries are
  reported per variant.
- H5 (identity): raster overlay depth/coverage byte-identical to
  production; winner IDs true (plane-consistency); stored fp reads
  exactly CR when accepted and exactly bilinear otherwise (including
  the missing-depth control); stored conn likewise (missing-ID
  control); Python-oracle BFS distances agree with the probe conn
  categorisation on every oracle candidate; synthetic fp controls
  exact (accept smooth and many-hop smooth = CR with >6-hop evidence;
  reject subpixel-slit/sharp/silhouette/non-manifold/uncertain/
  border/invalid-tap/NaN/no-depth = bilinear).

## Masks, metrics and eligibility (frozen)

Matched masks from each variant's canonical GLB (`compute_masks`,
W81) hash-frozen per variant at freeze; per-held-view minima
(below-minimum = sanity failure; freeze aborts if unmet):

| comps | interior min | band min |
|---|---|---|
| 0 panel | 75 | 40 |
| 1 cont_curved, 2 cont_planar | 75 | 40 |
| 3,5 slit_sub bands; 6,8 slit_wide bands | 60 | 40 |
| 4,7 slit bridges | 0 (excluded) | 0 (excluded) |
| 9 close_back | 10 | 30 |
| 10 close_front | 75 | 40 |
| 11 curl_lower | 30 | 30 |
| 12,13 curl facets | 0 (excluded) | 0 (excluded) |
| 14 curl_upper | 0 (recorded; flap is edge-on in one held view class) | 10 |
| 15,16 disc pair | 80 | 40 |

Oracle (frozen): bake views 0/1/2 × variants
`plane_sub0_diagA`, `plane_sub2_diagA`, `curved_sub3` (coarse / mid /
fine extremes); cap 24 accepted candidates per (kernel, category,
view) selected in diag-record order; segment = 17 samples per
tap-to-anchor screen segment, independent Möller–Trumbore cast.
Categories by anchor component and foreign winner part in the 4×4
taps: `slit_sub_cross` (anchor 3↔5, bridge part 4), `slit_wide_cross`
(anchor 6↔8 or sentinel tap, bridge part 7), `curl_cross` (part 11 ↔
14), `disc_cross` (15↔16), `close_cross` (9↔10), `clean_smooth`
(components 1/2 all-same-part), `clean_panel` (component 0
all-same-part). Segment-cross = any interior sample uncovered, or in
a part outside {anchor part, winner part, bridge part (slit pairs
only)}, or (slit pairs) a direct anchor↔other part transition in the
compressed hit sequence without the bridge part between. Required
denominators (sanity, no vacuous passes): every category tapped ≥16
pooled and ≥8 in a single view; conn-accepted `slit_sub_cross` ≥16
(baseline exposure); fp-accepted `clean_smooth`/`clean_panel` ≥16
each; fp-accepted `slit_sub_cross` segment taps ≥16 (diagnostic gate
denominator).

## Gates (frozen)

Sanity (evidence validity; ALL must pass or no kernel verdict):
preflight hashes (W84 tools + referenced W82/W81/W79 tools +
production sources + this preregistration), frozen overlay/header
hashes, the byte-verified W82 conn/raster overlay SHAs, fp sampler
isolation (no winner IDs/depth margin in the decision region, no hop
walk in the overlay), frozen per-variant masks/minima (zero launches
on mismatch), raster-check pass, kernel fields/IDs on all three arms,
conn/fp spec constants exact, mesh/atlas/cameras/params equal across
kernels per variant, panel common-component geometry identical
across variants (components 1–16 triangle-position multisets, panel
xy bbox all variants, panel z bbox + area + mask hash within
plane/curved groups), opaque alpha + textured background (probe),
bake/held disjoint, field formula ≤1e-6 (all patterns), production
depth vs analytic non-band maxRel ≤1e-5, raster-ID diagnostics exact,
replication blend/single ≤1e-6 with zero valid-mask diffs (all
patterns), sine below Nyquist, GLB geometry/material/PNG/UV +
validateGlb (all variants/kernels/patterns), quantization byte
prediction from texbin (all), ideal GLBs identical across kernels,
diag records identical across kernels, denominators positive per
component per variant (l0 and accepted+fallback categories; fp
accepted >0 on every gated component), conn + fp synthetic controls
exact (H5), stored-binary exactness for both guards (fallback ==
bilinear, accepted == CR, missing-depth/ID == bilinear), fp grids
certain on every bake view (no uncertainGlobal), oracle denominators
(above) and Python/probe BFS agreement (zero mismatches on oracle
candidates), timing records present with correct kernel IDs and 9
variants each.

Diagnostic (fp candidate verdict; FAIL if sanity fails): H1 gates
(panel acceptance per variant ≥0.35, pooled ≥0.05; sine amp/PSNR/L0-
trimmed gains); H2 gates (probe accepted-cross ≤2% on gated
non-slit components; oracle fp gates above); H3 gates (per-stratum +
pooled nonregression, overshoot); H4 gates (timing median/min/
preparation-inclusive ≤2.0×, working set bound).

W72 absolute gates (separate verdicts per kernel, thresholds
unchanged; per variant × 5 patterns × 10 checks = 450 per kernel;
seam assessed only when seamSamples > 0, vacuous otherwise):
coverage ≥0.99, leaked == 0, sharpness ≥0.80, seam mean ≤0.08,
distortion ≤0.25, external PSNR ≥30, SSIM ≥0.95, MAE ≤0.03,
holes ==0, winding ≥0.999.

Verdicts: sanity PASS/FAIL; diagnostic PASS iff sanity and all
diagnostic checks pass. Kernel verdict: FAIL-SANITY (no claim),
FP-STRESS-PASS (all diagnostic pass), else FP-STRESS-REJECTED. No
production change either way, no release claim.

## Dev rehearsals (recorded before prospective freeze)

Dev dress rehearsals (all retained; harness/fixture defects only —
no kernel semantic, constant or gate-bound changes in response to
dev outcomes):

- Prior session (`D:/ARCMesh/W84-dev-20261212`, retained): three
  kernel builds, dev geometry, and a dev fp run whose stdout carried
  a doubled-quote JSON defect at `w84_probe.cpp` (`",\"\"conn\"` —
  45 occurrences). The parent-verified in-memory correction parsed
  all nine variants; the source defect was fixed afterward
  (single-character patch, raw evidence preserved untouched) and is
  taken out by the fresh dev runs below (doubled-quote count 0,
  stdout JSON parses per kernel).
- devfix (`D:/ARCMesh/W84-devfix-20261212`, retained): full chain
  with `--config dev`. Two evaluator harness defects were found and
  fixed pre-freeze (recorded here; rerun in devfix2): (a) probe-JSON
  extraction took only the first stdout line, but each variant
  fragment ends with a newline so the root JSON spans multiple
  lines — extraction now takes the whole stdout payload and
  validates the parse (dev probe JSONs regenerated from the
  preserved stdout files; no probe rerun); (b) an fpByComponent JSON
  key-name defect (`border` vs `fallbackBorder`) aborted external
  before any stage receipt. devfix external (first attempt, before
  the bbox/selection fixes below): sanity 3014/3015, diagnostic
  3665/3669.
- devfix2 (`D:/ARCMesh/W84-devfix2-20261212`, retained): same chain
  after two further harness-only fixes: (c) the panel-bbox co-location
  check wrongly required one bbox across plane+curved groups (now xy
  bbox across all variants, z bbox/area/mask-hash within groups);
  (d) oracle candidate selection capped first-in-atlas-order tapped
  candidates regardless of acceptance, which is edge-biased and
  yielded zero accepted segment taps (now capped per (kernel,
  category, view) over candidates accepted by that kernel; BFS
  agreement over the union). Final devfix2: **sanity PASS 3017/3017;
  diagnostic FAIL 3668/3669** — the sole diagnostic failure is the
  retained paired-L0 trimmed-MSE gate (fp ratio 0.897 > 0.60;
  conn 0.904). Diagnosis recorded pre-freeze: on fp-accepted panel
  candidates the CR L0 MSE ratio vs bilinear is 0.02–0.06 (CR itself
  is excellent there); the pooled trimmed ratio is acceptance-
  limited (panel fp acceptance ≈55% plane / ≈50% curved invariant
  to subdivision, losses from invalid taps outside the panel in view
  and boundary-barrier fallbacks). Amp gain (+0.034, floor 0.989),
  panel PSNR gain (+1.09 dB), all oracle segment gates (fp slit_sub
  segment-cross 0/405 taps vs conn 78/375 = 20.8%; fp zero accepted
  on slit_wide/curl/disc/close with tapped pools 33,060/2,586/5,655/
  14,058 over oracle variants×views 0–2), nonregression, overshoot
  and timing (median ratio 1.45×, prep-inclusive 1.48×, WS within
  bound) pass. W72 absolute (separate): 362/450 for all three
  kernels (identical counts; representation-cap fail sets). The
  trimmed-ratio gate is preserved unchanged for the prospective
  suite; its dev failure is a genuine mechanism finding, not a
  harness defect. No kernel constant (margin, sharp dot, clip,
  subdivision budget) and no gate bound was changed.

Final dev numbers for the record (devfix2): fp panel acceptance
plane 55.1% at every subdivision incl. diagonal flip, curved 49.7%
(sub0 50.8%, atlas 519² vs 476²); conn panel acceptance 68.9% →
3.8% (plane sub3) and 65.4% → 6.1% (curved sub3). Mask hashes
identical within groups (plane `3c4ffaf4…`, curved `30ba55a5…`).

## Commands (frozen)

```text
python tools/w82_gen_overlay.py --outdir <root>/overlay
python tools/w84_gen_overlay.py --outdir <root>/overlay
python tools/w84_evaluate.py --root <root> --stage build-probe-raw
<root>/build-probe-raw/w84_probe_bil.exe --config prospective --geometry-only --outdir <root>/geometry
sha256sum tools/w84_probe.cpp > <root>/geometry/probe_source.sha256
python tools/w84_freeze.py --root <root>
python tools/w84_evaluate.py --root <root> --stage preflight
python tools/w84_evaluate.py --root <root> --stage raster-check
python tools/w84_evaluate.py --root <root> --stage build-probe
python tools/w84_evaluate.py --root <root> --stage run-probe
python tools/w84_evaluate.py --root <root> --stage run-timing
python tools/w84_evaluate.py --root <root> --stage external
python tools/w84_evaluate.py --root <root> --stage finalize
sha256sum -c SHA256SUMS   (in results)
```

Builds: MSVC `cl` via `vcvars64.bat`, `/nologo /std:c++20 /EHsc /O2
/MD /fp:precise` (+ `/D W84_KERNEL=0|3|4`; overlay include dir
first), objects and response files under the W84 root, fresh TEMP
per launch, compiler cwd under the W84 root. The dev rehearsals use
the same stages under the dev roots with `--probe-config dev`
before the prospective freeze; only harness/fixture defects are
fixed from dev, and any such fix is recorded in this document before
the prospective freeze. No kernel semantic, constant, fixture
parameter or gate threshold is changed after the prospective freeze.
