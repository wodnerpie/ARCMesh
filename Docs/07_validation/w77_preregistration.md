# W77 preregistration (FROZEN before the single prospective measurement)

Where is fine detail lost? W76 (fresh synthetic, real production seam,
independent external GLB renderer) found the exported fine GLB stuck at
20.096 dB interior PSNR external while smooth scored 49.180 dB, unchanged
by the raster-centre fix. W77 decomposes that loss on fresh disjoint
synthetic fixtures into matched stage increments: continuous field ->
ideal atlas representation/interpolation -> quantization -> source
projection/pyramid/single-view bilinear -> multi-view blend -> production
GLB, plus pixel-footprint-integrated source and texel-footprint-integrated
controls. Oracle (analytic) inputs are evaluation-only intermediates; the
production bake/export path never sees them.

## Compliance (frozen)

- New files only: `tools/w77_probe.cpp`, `tools/w77_evaluate.py`,
  `tools/w77_freeze.py`, this preregistration and
  `Docs/07_validation/w77_evaluation.md`.
- All TEMP/TMP, OBJ, builds and evidence under fresh roots
  `D:/ARCMesh/W77-fineloss-20261212/` (prospective) and
  `D:/ARCMesh/W77-dev*/` (dev rehearsals, retained).
- No edits to prior tools, production sources or `AGENTS.md`; nothing
  deleted (including temp/test evidence); no installs/downloads, commits
  or pushes; CPU only; no reconstruction; no real, closed, reserved, W5 or
  blind inputs; no W72 retained capture inputs (W72 thresholds reused as
  absolute gates only); parent instruction bars W76 *inputs* as fixtures —
  W77 uses fresh disjoint scenes defined in the probe.
- No background shells, subagents or user questions. Every non-trivial
  shell command is wall-timed; slowest and total are reported.
- Dev fixtures are disjoint from prospective fixtures (separate parameter
  tables in the probe). The prospective suite runs once after
  `w77_freeze.py` binds tool/production/preregistration hashes, thresholds,
  denominators, commands and matched-mask hashes; preflight rejects any
  mismatch with zero launches (it recomputes mask hashes from the
  hash-bound canonical GLB in-process, no subprocess); stages refuse to
  rerun; no tuning or retry after freeze.

## Hypotheses (frozen, falsifiable)

Chain (point branch, float atlases, sRGB luminance at held pixels):
cont -> idealF -> bestF_point -> prodF_point. Increments:
I1 representation (`idealF-cont`), I2 source (`bestF-idealF`),
I3 blend (`prodF-bestF`). MSE(total) = sum MSE(I) + 2*sum Cov(Ii,Ij);
all terms and the identity residual are reported (no naive additive-PSNR
attribution; cancellation is the covariance terms).

- **H1 representation is not the sine limit.** If the band-limited sine is
  genuinely below source/atlas Nyquist, an ideal atlas (analytic texel
  centres, bilinear) recovers it: min-channel amplitude ratio >= 0.95 and
  idealF interior PSNR >= 40 dB. Failure would put the loss in
  texel sampling/interpolation itself.
- **H2 source sampling attenuates the sine.** Single-view bilinear reads
  of the source reconstructions lose amplitude vs the ideal atlas by
  >= 0.03 (min channel). If bestF matches idealF, source projection is
  not the mechanism.
- **H3 fine loss is source-dominated.** For discontinuous fine cells the
  source increment MSE is >= 1.5x the representation increment. The
  dominant increment (all patterns) must beat the second by >= 1.5x in MSE
  for a single-stage localisation; otherwise the verdict reports MIXED
  with the increment table as the evidence. (Factors set from the dev
  rehearsal mechanism: dev fine source/representation = 2.09x, sine
  dominant/second = 17.9x.)
- **H4 pyramid filtering is negligible here.** Texel footprints are
  mostly < 1 source px, so chosen-level samples should match level-0:
  MSE(chosen-best - L0-best) <= 1% of MSE(L0-best - analytic) at matched
  texels, and level>=1 fraction among best candidates <= 5%.
- **H5 quantization is negligible.** 8-bit sRGB quantization increment
  MSE <= 1% of total production interior MSE for both patterns
  (ideal PNG bytes are also predicted byte-exactly from float texels).
- **H6 texel-footprint integration is negligible for the sine**
  (texel << wavelength): texintF min-channel amplitude within 0.02 of
  idealF.
- **H7 blending is not a major extra loss at texels:** matched-texel
  prod MSE <= 1.25x best-view MSE (dev ratios 0.89 fine / 0.94 sine, i.e.
  blending slightly improves texels; a ratio above the gate localises
  extra loss to agreement/blend/seam stages).
- **H8 production GLB loses >= 3 dB to the ideal GLB** on both patterns
  (the gap W77 must explain stage by stage).
- **H9 footprint-integrated sources attenuate fine contrast** vs point
  sources by >= 0.02 (std ratio), and do not gain sine amplitude
  (<= +0.01).

## Scene and views (frozen parameters)

Mesh (probe-built, deterministic): three separated components, all
front-facing plates with analytic normals `(dz/dx, dz/dy, -1)`:
`main` curved plate, `thin_occluder` tilted bar in front, `separated_small`.

Prospective: main 24x16 over x[-2.4,2.4] y[-1.6,1.6] (z0 0.50, curve 0.30,
wave 0.16 sin(1.1x)cos(0.8y)); occluder 2x20 over x[-0.55,-0.35]
y[-1.9,1.9] at z=-1.05+0.18y-0.06x; small 7x7 over x[-3.1,-2.5]
y[0.7,1.3]. Atlas: production `buildAtlasCompact`, target 512, gutter 4,
fixed texelsPerUnit 80.

Dev (disjoint): main 18x12 over x[-2.0,2.0] y[-1.35,1.35] (z0 0.50, curve
0.22, wave 0.12 sin(1.5x)cos(1.0y)); occluder 2x16 over x[0.15,0.33]
y[-1.5,1.5] at z=-0.80+0.16y+0.05x; small 6x6 at x[2.3,2.85] y[-1.1,-0.6];
atlas target 384, texelsPerUnit 58.

Fields (analytic, linear light):
- `sine`: per channel `0.5 + A sin(2 pi (fx x + fy y) + phase_c)`,
  A=0.32. Prospective (fx,fy) cycles/unit: R(1.5,1.0) G(2.4,1.6)
  B(3.0,2.0), phases 0.4/1.1/-0.7. Dev: R(1.2,0.8) G(1.9,1.3) B(2.6,1.8).
  (Prospective B was lowered 3.2/2.2 -> 3.0/2.0 pre-freeze after the
  geometry-only density check showed magnitude 3.883 vs bound 3.873 on
  attempt 1, retained under the prospective root as `geometry_attempt1/`.)
  Gate: every channel magnitude < 0.75 * min(source, atlas Nyquist) with
  Nyquist from probe-measured px/texels per world unit (checked at freeze
  from the geometry run and again in the external stage).
- `fine`: W76-style 3D cell hash, prospective 21/17 cells/unit, dev
  16/13.5; thin occluder inverted (component 1 only, fine only).

Source controls (bake RGB, analytic ray caster at integer pixel centres,
own Newton undistortion < 1e-9, own Moller-Trumbore):
- `point`: field at the pixel-centre hit world point.
- `int`: field averaged over a 3x3 grid spanning the surface-mapped pixel
  footprint (steps from neighbour centre rays, same component only).

Cameras: 6 bake views (non-identity look-at; two radial prospective:
k1=-0.07,+0.05) and 3 held-out views (one radial), IDs disjoint. Held-out
views are excluded from every bake, export source ids and depth map; used
only by downstream evaluation (external raycast scoring, truth images for
production `evaluateTexture` metrics). Prospective held sizes 130x98,
126x94, 138x100; dev 110x84, 106x82, 116x86 (denominators frozen in the
evaluator config, pixel counts per view).

Production path per combo: `renderUntextured` depth (`View::finalise` seam)
-> pyramids (production `buildPyramid`) -> `bakeTexture` (production
`BakeOptions` defaults, gutter dilation 4) -> actual
`src/app/surface_export.cpp` `exportGlbChecked` preserve -> `validateGlb`.
Intermediates (best-view, level-0, replicated blend, ideal, texel-integrated)
are constructed in the probe, gutter-completed with the same 4-texel rule,
and exported through the same preserve exporter where GLB-sampled; float
variants are the same texels unquantized, sampled with identical UV/bilinear
weights from the canonical raycast.

## Masks and metrics (frozen definitions)

Matched masks are computed once by the evaluator from the canonical GLB
(one raycast per held view, integer centres): hit pixels with a component
(welded GLB triangle -> probe component), interior = hit pixels whose
4-neighbours are all hit with the same component, band = hit pixels failing
that or with camera-z neighbour depth differing > 5%. `w77_freeze.py`
embeds the mask SHA-256 (over packed both/comp/interior/band bytes per view)
and per-view counts; preflight and external recompute and require equality.
Every variant is sampled at the same UVs on these masks.

Metrics: PSNR (pooled MSE, sRGB luminance Rec.709 on sRGB values, L=1),
MAE (sRGB channels), SSIM (single global window, pooled interior, production
convention; absolute gates only), holes (interior pixels whose nearest texel
is pure black). Sine transfer per channel: least-squares amplitude ratio
and phase error of sampled-linear vs the known tone over pooled interior
pixels; contrast = std ratio sampled/truth (linear). Texel stage: MSE/MAE
in linear RGB and sRGB-luminance PSNR over covered texels intersect variant
validity, stratified by component, texel edge/interior, footprint bins
(<0.5, 0.5-1, 1-2, >2 source px/texel, best candidate) and pyramid level.
Pyramid isolation is matched: chosen-level best vs level-0 best at the same
texels. Replication of the bake sampling/blend (public `testVisibility`,
replicated footprint/level/bilinear/agreement rules) is validated against
actual `bakeTexture` (no-seam twin for the blend; per-view single bakes).

## Gates (frozen)

Sanity (evidence validity): preflight hashes + frozen masks; probe mesh and
atlas hash equal geometry run; bake/held disjoint; evaluator field formula
reproduces probe truth samples <= 1e-6 (both patterns); production depth vs
analytic oracle pooled maxRel <= 1e-5; replication blend/single-view max abs
diff <= 1e-6 with zero valid-mask diffs (all combos); sine below Nyquist
(all channels); every exported GLB: geometry arrays equal canonical,
material/PNG/UV checks, native `validateGlb` ok; ideal PNG bytes predicted
exactly by production rounding; chain identity residual ~0; texel ideal
equals analytic; denominators positive.

Diagnostic (H1-H9 above, thresholds in evaluator `DIAGNOSTIC`, frozen here
by hash). W72 absolute gates (retained separately, prod point branch, from
`w72_real_pipeline_handoff.md`): coverage >= 0.99, leaked == 0, sharpness
>= 0.80, seam mean <= 0.08 (assessed only when seamSamples > 0; with zero
seam pairs it is serialized as vacuous and excluded from the assessable
count — no vacuous pass claim), distortion <= 0.25, external PSNR >= 30 dB,
SSIM >= 0.95, MAE <= 0.03, holes == 0 (per pattern), winding >= 0.999.
All counts (diagnostic and absolute) are computed from the serialized
check dictionaries in `summary.json`, assessable excluding vacuous.

## Commands (frozen)

```text
python tools/w77_evaluate.py --root D:/ARCMesh/W77-fineloss-20261212 --stage build-probe-raw
D:/ARCMesh/W77-fineloss-20261212/build-probe-raw/w77_probe.exe --config prospective --geometry-only --outdir D:/ARCMesh/W77-fineloss-20261212/geometry
sha256sum tools/w77_probe.cpp > D:/ARCMesh/W77-fineloss-20261212/geometry/probe_source.sha256
python tools/w77_freeze.py --root D:/ARCMesh/W77-fineloss-20261212 --probe-config prospective
python tools/w77_evaluate.py --root ... --stage preflight
python tools/w77_evaluate.py --root ... --stage build-probe
python tools/w77_evaluate.py --root ... --stage run-probe
python tools/w77_evaluate.py --root ... --stage external
python tools/w77_evaluate.py --root ... --stage finalize
sha256sum -c SHA256SUMS   (in results)
```

Builds: MSVC `cl` via `vcvars64.bat`, `/nologo /std:c++20 /EHsc /O2 /MD
/fp:precise`, response files and objects under the W77 root, fresh TEMP per
launch. Dev rehearsals use the same stages with `--probe-config dev` under
separate `D:/ARCMesh/W77-dev*/` roots before the prospective freeze.
