# W79 preregistration (FROZEN before the single prospective measurement)

Follow-up to W78 (`w78_evaluation.md`, CR-REJECTED: unconditional level-0
Catmull-Rom recovered the sine interior, +8.89 dB, but lost 0.53-0.71 dB on
every occlusion band against the frozen -0.50 dB bound). W79 tests exactly
one candidate, predeclared here: the same W78 separable Catmull-Rom 4x4
level-0 kernel, used **only when every tap of its 4x4 neighbourhood carries
production depth consistent with the projected sample**, and exact
production bilinear otherwise. The unconditional CR kernel runs as a paired
control on identical inputs; production bilinear is the reference. Nothing
else changes.

## Compliance (frozen)

- New files only: `tools/w79_probe.cpp`, `tools/w79_evaluate.py`,
  `tools/w79_freeze.py`, `tools/w79_gen_overlay.py`, this preregistration
  and `Docs/07_validation/w79_evaluation.md`.
- All TEMP/TMP, OBJ, compiler cwd, builds and evidence under fresh roots
  `D:/ARCMesh/W79-prospective-20261212/` (prospective) and
  `D:/ARCMesh/W79-dev*/` (dev rehearsals, retained).
- No edits to prior tools, production sources or `AGENTS.md`; nothing
  deleted (including temp/test evidence); no installs/downloads, commits
  or pushes; CPU only; no reconstruction; no real, closed, reserved, W5 or
  blind inputs; no W72/W76/W77/W78 retained-capture or fixture inputs
  (W72 thresholds reused as absolute gates only; fresh disjoint synthetic
  scenes defined in the probe).
- No background shells, subagents or user questions. Every non-trivial
  shell command is wall-timed; slowest and total are reported.
- Both CR bakes are isolated generated overlays: `w79_gen_overlay.py`
  derives `overlay/bake_cr.cpp` (unconditional control) and
  `overlay/bake_guard.cpp` (candidate) from the current production
  `src/geometry/bake.cpp` by anchored hunks. Freeze binds both overlays,
  both diffs and the production bake SHA-256; preflight fails closed
  (zero launches) on any mismatch.
- No analytic truth enters the production bake or the guard decision:
  oracle fields/depths feed only the analytic source images (as in
  W77/W78) and evaluation intermediates. Ground truth is used only for
  evaluation.
- Dev fixtures are disjoint from prospective fixtures (separate parameter
  tables in the probe, both disjoint from W78). The prospective suite
  runs once after `w79_freeze.py`; stages refuse to rerun; no tuning or
  retry after freeze.

## Candidate kernel semantics (frozen)

Catmull-Rom kernel a=-0.5, separable, identical to W78 (weights
w0=-0.5t^3+t^2-0.5t, w1=1.5t^3-2.5t^2+1, w2=-1.5t^3+2t^2+0.5t,
w3=0.5t^3-0.5t^2; domain/clamp rules are production `sampleBilinear`'s,
inclusive pixel-centre range plus 1e-4 edge epsilon; value returned
UNCLAMPED, overshoot preserved in the float texture).

Guard (candidate only): at level 0, before the Catmull-Rom value is used,
every integer tap (x0-1..x0+2, y0-1..y0+2 around the clamped floor cell of
the level-0 sample coordinates) must satisfy, in the source view's
**production mesh-rendered depth map** (`renderUntextured` swept into
`SweepPixel` entries exactly as `View::finalise` in
`src/app/surface_stage.cpp` does; the `BakeSourceView::depthMap` the bake
already carries):

- entry `valid` is true;
- entry depth is finite and strictly positive;
- depth is consistent with the projected sample's own camera-z depth
  `dProj` within the existing production relative occlusion margin
  `BakeOptions::occlusionMarginRelative` (0.02): two-sided,
  `|tapDepth - dProj| <= 0.02 * dProj` (no tap nearer than the margin and
  no tap farther than the margin; a farther covered background tap rejects
  exactly like a nearer occluder tap).

Any failure falls back to exact production `sampleBilinear`: a 4x4
neighbourhood leaving the image (border), a null depth map, a camera grid
not matching the level-0 image grid, a non-finite/non-positive projected
depth or margin, or the first failing tap in row-major tap order. Levels
>= 1 always use production bilinear, as does every fallback. The guard
reads nothing else: never analytic depth, alpha, masks, component ids or
truth to decide. Category precedence (probe reporting): border, then
no-depth, then guard-input (grid/projection/margin), then per tap in
row-major order invalid -> bad depth -> near -> far.

## Fixture changes vs W78 (frozen)

Same probe architecture, fields (sine/fine/smooth/edge), point and
integrated source controls, 7 bake + 3 held cameras, and independent
held-out GLB evaluator as W78, with W78's harness precision controls
retained verbatim (float64 texel worlds; exact float32 PNG quantization
oracle with scalar/Decimal controls and one-byte mutation proof;
cell-boundary control). Fresh disjoint parameter tables (below). Four
deliberate fixture additions:

1. **Source alpha forced opaque everywhere** (alpha = 1 on every pixel,
   covered or not; asserted over every generated source image). The guard
   therefore cannot be an alpha test in disguise — with alpha opaque
   everywhere it must be the depth test that fires.
2. **Original generated RGB with a contrasting textured background**:
   uncovered source pixels are no longer black; they carry a deterministic
   checker/stripes texture (on the world plane z = bgPlaneZ) with values
   in [0.03, 0.97]. Cross-silhouette leakage is thus measured against a
   realistic contrasting background, not tuned to black.
3. **Fully covered foreground/background depth step** (as W78): the thin
   occluder stands in front of the bent main plate, so in source views a
   strip of main plate is fully covered by occluder, with a sharp depth
   step at its edges. Main-plate texels near the step have farther
   (occluder) and nearer/background taps on the two sides; both must
   reject.
4. **Mesh-vs-image edge mismatch stress control**: bake source RGB is
   generated by ray-casting an *image mesh* in which component 2
   (`separated_small`) is translated by a frozen sub-pixel delta
   (prospective +0.024/-0.015 world units, dev -0.020/+0.016; roughly half
   a source pixel at that plate). The bake mesh, its production depth
   maps, atlas, seam pairs and held truth keep the nominal geometry, so
   the guard's depth evidence and the source image's edge disagree by
   design on that component: the stress measures what the guard cannot
   see. The delta is part of the equal-inputs hash.

Scene (probe-built, deterministic): `main` curved plate bent
cylindrically (normal sweep >80 degrees; production atlas splits it into
multiple charts sharing vertices — measured seams), `thin_occluder`
tilted bar in front (covered depth step, silhouette, inverted in
fine/edge fields), `separated_small` (stress component; silhouette
against the textured background). All front-hemisphere plates with
analytic normals; the main plate is the sloped continuous surface.
Films fields: `sine` (below source/atlas Nyquist, frozen factor 0.75 of
min Nyquist from probe-measured densities), `smooth`, `fine` (3D cell
hash), `edge` (sharp within-surface colour step). Source controls:
`point` (field at pixel-centre hit) and `int` (3x3 tangent-plane footprint
average, same component only; uncovered pixels take the background
texture). One closeup bake view exercises pyramid level >= 1 and
frame-border projections. Production path per kernel: `renderUntextured`
depth -> pyramids -> `bakeTexture` (production defaults, gutter 4, seam
levelling on) from the kernel's linked bake.cpp -> actual
`surface_export.cpp` preserve export -> `validateGlb`. Held cameras are
excluded from every bake, export source list and depth map.

Prospective parameters: main 27x19 over x[-2.85,2.45] y[-1.55,1.85]
(z0 0.36, curve 0.22, bend R 2.6, wave 0.11 sin(1.25x)cos(1.35y));
occluder 2x24 over x[-0.35,-0.11] y[-2.15,1.95] at z=-1.25+0.17y-0.05x;
small 7x6 over x[2.60,3.18] y[0.62,1.30]; sine (fx,fy) R(1.25,1.05)
G(2.05,1.35) B(2.65,1.75), phases -0.6/1.3/0.5, A=0.32; smooth
(0.33,0.24)/(0.27,0.41)/(0.45,0.19), phases 1.2/-0.8/2.0, A=0.30; edge
tilt -0.38 offset 0.32; fine 20.5/16.5 cells/unit; atlas target 512,
texelsPerUnit 68; stress (+0.024,-0.015,0); bgPlaneZ 2.6.

Dev parameters (disjoint): main 21x14 over x[-2.35,2.05] y[-1.25,1.55]
(z0 0.52, curve 0.26, bend R 2.15, wave 0.16 sin(1.55x)cos(1.0y));
occluder 2x18 over x[0.55,0.79] y[-1.7,1.5] at z=-0.85+0.12y+0.06x; small
6x7 over x[-2.95,-2.42] y[-1.15,-0.55]; sine R(1.05,0.85) G(1.70,1.15)
B(2.35,1.55), phases 1.7/-1.4/0.2; smooth (0.24,0.36)/(0.44,0.22)/
(0.31,0.29), phases -1.0/0.4/1.1; edge tilt 0.36 offset -0.28; fine
15.5/13.0; atlas target 384, texelsPerUnit 52; stress (-0.020,+0.016,0);
bgPlaneZ 2.2. Held sizes: prospective 132x100, 128x96, 140x102; dev
112x86, 108x84, 118x88 (denominators as W78).

## Hypotheses (frozen)

- H1 (attribution): on sine, guarded CR recovers the bilinear source
  attenuation like unconditional CR did in W78 (interior samples on the
  continuous main surface pass the 2% tap test), so guarded interior
  PSNR/amplitude gains are within 1.0 dB / 0.02 amplitude of the CR
  control's gains over bilinear.
- H2 (band repair): silhouette/depth-step reads that sank the W78 band
  (-0.53..-0.71 dB) become bilinear under the guard, so the guarded band
  loss vs bilinear is within the retained -0.50 dB bound on every pattern,
  including on the stress component's mismatched edge band (reported
  separately per component).
- H3 (no free lunch): interior sharp-edge overshoot (within-surface
  edges, depth-consistent taps) is unchanged by the guard and stays
  inside the W78 overshoot bounds; the fine pattern remains at its
  representation cap in all kernels.

## Masks and metrics (frozen definitions; as W78)

Matched masks computed once from the canonical GLB (independent raycast):
hit = ray hits a welded GLB triangle mapped to a probe component;
interior = 4-neighbours all hit same component; band = hit pixels failing
interior or with >5% camera-z neighbour depth change. Mask SHA-256 over
packed both/comp/interior/band bytes frozen at `w79_freeze.py`, recomputed
at preflight and external. Metrics: PSNR (pooled MSE, sRGB Rec.709
luminance), MAE, SSIM (global pooled, production convention), holes,
amplitude (least-squares tone regression, linear), contrast (std ratio),
texel-stage MSE/MAE stratified by footprint/level, paired source L0 MSE
(bilinear vs CR vs guarded vs analytic from float64 texel worlds;
bilinear-defined 95% trim), pre-clip overshoot aggregates (unconditional
CR reads and accepted guarded reads), edge-pattern truth-edge-band PSNR,
production `evaluateTexture` metrics (coverage/leakage/sharpness/seams/
distortion) per kernel. Per-component interior MAE (probe-reported)
separates the stress component (2) from main/occluder.

## Gates (frozen)

Sanity (evidence validity; ALL must pass or no kernel verdict): preflight
hashes (tools incl. generator, production sources, this preregistration,
both overlays+diffs+bake hashes) + frozen masks, zero launches on
mismatch; kernel fields correct (bilinear-prod / catmullrom-overlay /
guarded-catmullrom-overlay, ids 0/1/2); guardSpec margin equals the
production `occlusionMarginRelative` 0.02 in every probe; equal inputs
across all three kernels (inputHash incl. image mesh, per-view source
hashes, mesh/atlas/camera JSON, shared texel binaries byte-equal, ideal
GLBs byte-identical); source alpha opaque on every checked pixel;
background textured (>= 8 distinct quantized colours over uncovered
pixels of the first source frame, all in [0,1]); stress delta nonzero on
component 2; bake/held disjoint; field formula <= 1e-6; production depth
vs analytic oracle pooled maxRel <= 1e-5; replication blend + single-view
max abs <= 1e-6 with zero valid-mask diffs (all kernels/combos — this is
what binds the probe-side guard replication to the actual guarded bake);
sine below Nyquist; every GLB geometry-equal canonical + material/PNG/UV
checks + native validateGlb ok; quantization oracle controls + mutation
proof + exact byte prediction (0 diffs) all kernels; cell-boundary
control; texel ideal vs analytic <= 1e-6; visibility/level choice
identical across all three kernels (bestview/level/footprint/viewlevel/
viewvalid binaries byte-equal; candidate counts and level histograms
equal; disagreement counts reported but not gated — blend acceptance
compares kernel-sampled luminance, so it moves with the kernel by
construction, as in W78); non-level-zero control exercised and
byte-identical bil vs CR and bil vs guard (max diff exactly 0); seam
pairs > 0 every pattern/kernel; chain identity residuals ~0;
denominators positive.

Guard exercise / exactness (sanity): (a) synthetic fabricated-array
controls in the probe — all eight scenarios (accept, tap-invalid,
tap-bad-depth negative, tap-bad-depth NaN, tap-near, tap-far, no-depth,
border) return the frozen category and equal CR (accept) or bilinear
(fallback) with max diff exactly 0.0; (b) on real candidates (guarded run,
every pattern/source): accepted > 0, fallback border > 0, tap-invalid > 0,
tap-near > 0, tap-far > 0, fallback-vs-bilinear max diff exactly 0.0,
accepted-vs-CR max diff exactly 0.0, and the missing-depth control
(guard re-run with a null depth map on the same real candidates — the
production bake always carries a depth map, so this is the exercised
no-depth path) checks > 0 candidates with max diff exactly 0.0;
(c) stored-binary exactness: guarded L0 samples equal unconditional CR
samples exactly on accepted candidates and production bilinear samples
exactly on every fallback category, read back from the texel binaries.
Tap-bad-depth does not occur in real raster depth (valid entries are
finite positive by construction); that category is proven by (a).

Diagnostic (candidate attribution + nonregression; thresholds in
evaluator `DIAGNOSTIC`, bound by hash). Candidate = guarded kernel vs
production bilinear, thresholds identical to W78's frozen CR gates:

- attribution: sine guarded amplitude gain >= +0.02 (min channel) and
  >= 0.93 absolute; sine guarded PSNR gain >= +1.0 dB; sine guarded paired
  L0 trimmed MSE ratio <= 0.60; sine ideal representation sanity
  (min amp >= 0.95, PSNR >= 40 dB).
- nonregression per pattern (smooth/sine/fine/edge): guarded interior
  PSNR >= bilinear - 0.50 dB, OR guarded MSE <= bilinear MSE + 2e-5 AND
  guarded PSNR >= 40 dB (W78 perfect-clause); MAE <= 1.25x bilinear +
  0.002; band PSNR >= bilinear - 0.50 dB (the bound W78 CR failed);
  holes equal; seam mean <= bilinear + 0.02; guarded leaked texels == 0.
  Fine contrast drop <= 0.05; edge edge-band PSNR loss <= 0.50 dB.
- quantization negligible: quant increment MSE <= max(1% of total
  interior MSE, 1e-6) per kernel/pattern incl. guarded.
- overshoot bounded on accepted guarded reads: outside-[0,1] fraction
  <= 5%, max outside-[0,1] excess <= 0.30, max neighbourhood overshoot
  <= 0.30 (point sources, all patterns).
- The unconditional CR control's band/interior deltas vs bilinear are
  computed and reported (expected to reproduce the W78 band failure on
  fresh fixtures) but are not part of the candidate verdict.

W72 absolute gates (retained separately, per kernel, thresholds unchanged
from `w72_real_pipeline_handoff.md`): coverage >= 0.99, leaked == 0,
sharpness >= 0.80, seam mean <= 0.08 (assessed only when seamSamples > 0),
distortion <= 0.25, external PSNR >= 30 dB, SSIM >= 0.95, MAE <= 0.03,
holes == 0, winding >= 0.999. Reported for bilinear, CR control and
guarded independently; no promotion claim.

Verdicts: sanity PASS/FAIL; diagnostic PASS iff sanity and all diagnostic
checks pass. Kernel verdict: FAIL-SANITY (no claim),
GUARD-CANDIDATE-PASS (all diagnostic pass), else GUARD-REJECTED. No
production change either way, no release claim.

## Dev rehearsals (harness defects only; recorded before prospective freeze)

dev1 (`D:/ARCMesh/W79-dev1-20261212`, retained): raw build first failed on
a duplicate closing brace introduced by the dev parameter-table span
replacement (probe-only syntax defect, fixed; no other change). The full
dev chain then ran: sanity 336/349, candidate diagnostic 44/44, W72
37/40 per kernel (fine representation cap, as W78). Two sanity defect
classes, both harness-side: (1) the new top-level JSON segment
(background/sourceAlpha/stress/guardSpec/guardControls) was emitted
inside the `patterns` object — probe JSON nesting fixed so the keys are
root-level as the evaluator reads them; (2) `visibility_level_equal_*`
failed only on disagreement counts, which this preregistration had
wrongly frozen as gated — blend acceptance compares kernel-sampled
luminance against the best view, so disagreement counts are
kernel-dependent by construction (W78 never gated them); gate removed,
counts still reported. No fixture parameter, kernel semantic or threshold
changed. Dev1 guard measurements (context only, not prospective evidence):
sine interior bil/CR/guard 39.57/43.35/42.55 dB, band 26.22/26.10/26.24 dB;
accepted 105,414 of 235,776 level-0 candidates (sine/point), fallbacks
border 206 / tap-invalid 36,247 / tap-near 44,311 / tap-far 49,598, all
exactness diffs 0.0.

dev2 (`D:/ARCMesh/W79-dev2-20261212`, retained): the two dev1 harness
fixes only. Full chain green: preflight PASS (66 files), sanity PASS
(all checks), candidate diagnostic PASS 44/44 on dev fixtures, W72
absolute 37/40 for bil/CR/guard (fine PSNR/SSIM/MAE cap in all kernels,
seams assessable), finalize verified 668/668 SHA256SUMS. CR control on
dev reproduced the W78 failure mode (band deltas vs bilinear: edge
-0.85 dB, smooth -0.53 dB, sine -0.12 dB, fine -0.07 dB). No prospective
parameter was measured before the prospective freeze except from the
frozen prospective geometry (atlas/seams/Nyquist).

## Commands (frozen)

```text
python tools/w79_gen_overlay.py --bake src/geometry/bake.cpp --out-cr <root>/overlay/bake_cr.cpp --out-guard <root>/overlay/bake_guard.cpp
python tools/w79_evaluate.py --root <root> --stage build-probe-raw
<root>/build-probe-raw/w79_probe_bil.exe --config prospective --geometry-only --outdir <root>/geometry
sha256sum tools/w79_probe.cpp > <root>/geometry/probe_source.sha256
python tools/w79_freeze.py --root <root> --probe-config prospective
python tools/w79_evaluate.py --root ... --stage preflight
python tools/w79_evaluate.py --root ... --stage build-probe
python tools/w79_evaluate.py --root ... --stage run-probe
python tools/w79_evaluate.py --root ... --stage external
python tools/w79_evaluate.py --root ... --stage finalize
sha256sum -c SHA256SUMS   (in results)
```

Builds: MSVC `cl` via `vcvars64.bat`, `/nologo /std:c++20 /EHsc /O2 /MD
/fp:precise` (+ `/D W79_KERNEL=1` CR, `/D W79_KERNEL=2` guarded), response
files and objects under the W79 root, fresh TEMP per launch, compiler cwd
under the W79 root. Dev rehearsals use the same stages with
`--probe-config dev` under separate `D:/ARCMesh/W79-dev*/` roots before
the prospective freeze; only harness/fixture defects are fixed from dev,
any such fix and any gate-threshold change is recorded in this document
before the prospective freeze.
