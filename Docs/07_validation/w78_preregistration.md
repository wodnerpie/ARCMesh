# W78 preregistration (FROZEN before the single prospective measurement)

Paired source-kernel experiment following W77 (`w77_evaluation.md`): W77
localised the sine loss to single-view bilinear source sampling (amplitude
0.971/0.934/0.900 vs ideal 0.998/0.996/0.994, source increment MSE 9.49e-05
dominant) while its formal verdict stayed FAIL 50/52 on two harness
precision defects (float32 texel-world serialisation flipping one fine cell;
float64-vs-float32 rounding tie in PNG byte prediction). W78 first fixes the
harness, then tests, on fresh disjoint synthetic fixtures, whether replacing
ONLY level-0 source sampling with a separable Catmull-Rom 4x4 reconstruction
recovers the sine amplitude/PSNR through the real production bake + exporter
without regressing fine/edge/smooth patterns, seams, band pixels or leakage.

## Compliance (frozen)

- New files only: `tools/w78_probe.cpp`, `tools/w78_evaluate.py`,
  `tools/w78_freeze.py`, `tools/w78_gen_overlay.py`, this preregistration
  and `Docs/07_validation/w78_evaluation.md`.
- All TEMP/TMP, OBJ, builds and evidence under fresh roots
  `D:/ARCMesh/W78-prospective-20261212/` (prospective) and
  `D:/ARCMesh/W78-dev*/` (dev rehearsals, retained).
- No edits to prior tools, production sources or `AGENTS.md`; nothing
  deleted (including temp/test evidence); no installs/downloads, commits
  or pushes; CPU only; no reconstruction; no real, closed, reserved, W5 or
  blind inputs; no W72 retained-capture inputs (W72 thresholds reused as
  absolute gates only); parent instruction bars W72/W76/W77 inputs as
  fixtures — W78 uses fresh disjoint scenes defined in the probe.
- No background shells, subagents or user questions. Every non-trivial
  shell command is wall-timed; slowest and total are reported.
- The CR bake is an isolated generated overlay: `w78_gen_overlay.py`
  derives `overlay/bake_cr.cpp` from the current production
  `src/geometry/bake.cpp` by three anchored hunks (insert
  `sampleCatmullRom`, capture the chosen level index, route the sample call
  through Catmull-Rom iff level==0). Freeze binds overlay + diff + production
  bake SHA-256; preflight fails closed (zero launches) on any mismatch.
- No analytic truth enters the production bake: oracle fields/depths feed
  only the analytic source images (as in W77) and evaluation intermediates.
- Dev fixtures are disjoint from prospective fixtures (separate parameter
  tables in the probe). The prospective suite runs once after
  `w78_freeze.py`; stages refuse to rerun; no tuning or retry after freeze.

## Kernel semantics (frozen)

Catmull-Rom kernel a=-0.5, separable: weights for interval fraction t are
w0=-0.5t^3+t^2-0.5t, w1=1.5t^3-2.5t^2+1, w2=-1.5t^3+2t^2+0.5t,
w3=0.5t^3-0.5t^2, applied first along x over p0..p3 then along y.
Domain/clamp rules are production `sampleBilinear`'s (inclusive pixel-centre
range plus 1e-4 edge epsilon, coordinates clamped). Near borders — when the
4x4 neighbourhood (x0-1..x0+2, y0-1..y0+2) would leave the image — the
sampler falls back to production bilinear (fixed safe fallback). The CR
value is returned UNCLAMPED: overshoot outside the neighbourhood range or
outside [0,1] is preserved in the float texture; the only later clamp is
the exporter's clamp01 inside `linearToSrgb8`. Overshoot is quantified
pre-packing from raw replication samples (counts/fractions outside the
neighbourhood range and outside [0,1], max excesses) and from stored float
production texels. Levels >= 1 always use production bilinear.

## Harness precision fixes (frozen, must pass before any kernel claim)

1. Texel worlds are serialised as float64 (`texel_world.f64`, bit-exact
   doubles from the probe's texel map). The evaluator recomputes the
   analytic ideal from those doubles; gate `texel_ideal_matches_analytic`
   <= 1e-6 over all patterns (W77 failed this on one float32-flipped cell).
2. PNG byte oracle is writer-equivalent in float32: clamp01(double(fmt32
   input)), sRGB transfer in double, cast to float32 (production
   `linearToSrgb` returns float), then `lround(255*s)` in double. Gate:
   byte-exact (0 diffs) for every GLB with a float texbin source, over its
   valid|gutter mask (best-variant GLBs over valid only; their gutter is
   evaluation dilation, not written by the probe as a mask).
3. Independent controls, all in sanity:
   - scalar oracle (struct float32 round-trips + libm pow) and Decimal
     50-digit oracle (ln/exp transfer, then the same float32 cast) must
     agree with the vectorised oracle on synthetic controls (0, 1, 0.5,
     the 0.0031308 knee +/- epsilon, negatives/>1 clamps, constructed
     near-tie values for bytes {0,1,64,127,128,215,254,255}) and on 2048
     seeded random float32 values in [-0.05, 1.05];
   - one-byte mutation proof: flipping one PNG byte of the sine ideal GLB
     in memory must raise the diff count by exactly 1 (base 0);
   - cell-boundary control: the evaluator's fine-cell value must match an
     independent scalar splitmix implementation (pure-Python integers) at
     points exactly on cell boundaries and at +/-1 ulp neighbours for every
     channel, and at the covered texel nearest a boundary; the nearest
     boundary fractional distance is reported.

## Scene, fields, views (frozen parameters)

Mesh (probe-built, deterministic): `main` curved plate bent cylindrically
(normal sweep >80 degrees) so the production atlas splits it into multiple
charts sharing vertices (meaningful seam pairs), `thin_occluder` tilted bar
in front (sharp contrasted occlusion edge; inverted in fine/edge fields),
`separated_small`. All front-hemisphere plates with analytic normals.

Prospective: main 26x18 over x[-2.6,2.6] y[-1.7,1.7] (z0 0.42, curve 0.18,
bend R 2.3, wave 0.13 sin(1.4x)cos(1.1y)); occluder 2x22 over x[0.42,0.64]
y[-2.0,2.0] at z=-1.15+0.20y+0.08x; small 8x6 over x[2.75,3.35]
y[-1.25,-0.55]. Atlas: production `buildAtlasCompact`, target 512, gutter
4, texelsPerUnit 76 fixed.

Dev (disjoint): main 20x13 over x[-2.1,2.1] y[-1.4,1.4] (z0 0.48, curve
0.15, bend R 2.0, wave 0.10 sin(1.7x)cos(1.2y)); occluder 2x17 over
x[-0.72,-0.52] y[-1.6,1.6] at z=-0.90+0.14y-0.07x; small 6x7 over
x[-3.0,-2.45] y[0.55,1.15]; atlas target 384, texelsPerUnit 56.

Fields (analytic, linear light):
- `sine`: per channel `0.5 + A sin(2 pi (fx x + fy y) + phase_c)`, A=0.32.
  Prospective (fx,fy): R(1.4,0.9) G(2.2,1.5) B(2.8,1.9), phases 0.9/-0.3/1.8.
  Dev: R(1.15,0.75) G(1.85,1.25) B(2.5,1.7). Gate: every channel magnitude
  < 0.75 * min(source, atlas Nyquist) from probe-measured densities.
- `smooth`: same form, A=0.30, prospective (0.28,0.20)/(0.40,0.30)/(0.34,0.24),
  dev (0.35,0.25)/(0.25,0.38)/(0.45,0.20).
- `fine`: 3D cell hash, prospective 23/18.5 cells/unit, dev 17/14;
  occluder inverted (component 1 only).
- `edge`: sharp step, R/G complementary across x+tilt*y=offset, B across
  y-0.30x+0.10; prospective tilt 0.42 offset -0.10, dev tilt 0.30 offset
  0.25; occluder inverted.

Source controls (bake RGB, analytic ray caster at integer pixel centres):
`point` = field at pixel-centre hit; `int` = field averaged over a 3x3 grid
spanning the surface-mapped pixel footprint (same component only).

Cameras: 7 bake views (two radial prospective; view 6 is a closeup with
footprint > sqrt(2) source px over its covered area so pyramid level >= 1
is exercised as the non-level-zero control) and 3 held-out views (one
radial), IDs disjoint. Held-out views are excluded from every bake, export
source id list and depth map. Prospective held sizes 132x100, 128x96,
140x102; dev 112x86, 108x84, 118x88.

Production path per kernel: `renderUntextured` depth -> pyramids
(production `buildPyramid`) -> `bakeTexture` (production defaults, gutter
4; horizon seam levelling on) from the kernel's linked bake.cpp -> actual
`src/app/surface_export.cpp` `exportGlbChecked` preserve -> `validateGlb`.
The probe separately replicates the bake (public `testVisibility`, same
footprint/level/agreement rules) with the kernel's sampling rule, recording
per-view chosen-level samples, per-view level-0 samples under BOTH kernels
(paired source isolation), chosen levels, best view/level/footprint,
raw CR overshoot aggregates, and replication validation vs actual bakes.

## Masks and metrics (frozen definitions)

Matched masks computed once by the evaluator from the canonical GLB
(independent raycast): hit = ray hits a welded GLB triangle mapped to a
probe component; interior = 4-neighbours all hit same component; band =
hit pixels failing interior or with >5% camera-z neighbour depth change.
Mask SHA-256 over packed both/comp/interior/band bytes is frozen at
`w78_freeze.py` and recomputed at preflight and external. Every variant is
sampled at the same UVs on these masks (identical denominators per kernel).

Metrics: PSNR (pooled MSE, sRGB Rec.709 luminance, L=1), MAE (sRGB
channels), SSIM (single global window, pooled interior, production
convention), holes (interior pixels whose nearest texel is pure black).
Amplitude: least-squares tone regression in linear space per channel
(sine/smooth). Contrast: std ratio sampled/truth (linear). Texel stage:
linear-RGB MSE/MAE over covered texels intersect variant validity,
stratified by footprint/level; paired source L0 MSE (best-view bilinear vs
CR vs analytic from float64 texel worlds). Overshoot: raw CR sample
outside its 4x4 neighbourhood range / outside [0,1] (probe aggregates +
stored float texels). Edge ringing proxy: PSNR/MAE on interior pixels whose
analytic truth changes by >0.30 across a 4-neighbour (edge pattern).
Seams/leakage/coverage/sharpness/distortion: production `evaluateTexture`
metrics per kernel from the probe.

## Gates (frozen)

Sanity (evidence validity; ALL must pass or no kernel verdict): preflight
hashes (tools incl. generator, production sources, this preregistration,
overlay+diff+bake hashes) + frozen masks with zero launches on mismatch;
kernel fields correct; equal inputs across kernels (inputHash over mesh/
atlas/cameras, per-view source image hashes, mesh/atlas/camera JSON,
shared texel binaries byte-equal, ideal GLB byte-identical); bake/held
disjoint; field formula <= 1e-6 (both kernels, all patterns); production
depth vs analytic oracle pooled maxRel <= 1e-5 (both kernels); replication
blend + single-view max abs <= 1e-6 with zero valid-mask diffs (both
kernels, all combos); sine below Nyquist; every GLB geometry-equal
canonical + material/PNG/UV checks + native validateGlb ok; quantization
oracle controls + mutation proof + exact byte prediction (0 diffs);
cell-boundary control; texel ideal vs analytic <= 1e-6 (float64 worlds);
visibility/level choice identical across kernels (bestview/level/footprint/
viewlevel/viewvalid binaries byte-equal, candidate counts and level
histograms equal); non-level-zero control exercised (level>=1 chosen
samples exist >0 per combo and are byte-identical across kernels, max diff
exactly 0); seam pairs > 0 for every pattern/kernel (non-vacuous seams);
chain identity residuals ~0; denominators positive.

Diagnostic (kernel attribution + nonregression; thresholds in evaluator
`DIAGNOSTIC`, bound by hash):
- attribution: sine CR prodF min-channel amplitude >= bilinear + 0.02 and
  >= 0.93 absolute; sine CR prod GLB interior PSNR >= bilinear + 1.0 dB;
  sine paired source L0 MSE ratio CR/bilinear <= 0.60 on the bilinear-
  trimmed set (point sources; trim = lowest 95% by bilinear per-texel
  squared error, defined by bilinear only and applied symmetrically —
  dev2 showed raw MSE is dominated by silhouette texels tapping black
  source background, where both kernels fail);
  sine ideal representation sanity (idealF min amp >= 0.95, PSNR >= 40 dB).
- nonregression per pattern (smooth/sine/fine/edge): CR GLB interior PSNR
  >= bilinear - 0.50 dB, OR (CR interior MSE <= bilinear MSE + 2e-5 AND CR
  PSNR >= 40 dB — at near-perfect levels dB swings on ~1e-6 absolute MSE are
  not regressions; dev3 smooth measured 54.71 -> 51.31 dB with ΔMSE 4e-6,
  dev3 edge -0.41 dB at 35 dB sets the 0.50 bound); MAE <= 1.25x bilinear + 0.002; band (occlusion)
  PSNR >= bilinear - 0.50 dB; holes equal; seam mean <= bilinear + 0.02
  (dev2: 14 seam pairs, one pair shifts the mean by ~0.007);
  CR leaked texels == 0. Fine contrast drop <= 0.05. Edge-pattern
  edge-band PSNR loss <= 0.50 dB.
- quantization negligible: quant increment MSE <= max(1% of total interior
  MSE, 1e-6 absolute) per kernel/pattern (both kernels; the absolute floor
  covers near-perfect patterns whose total MSE approaches the 8-bit floor).
- overshoot bounded: raw CR samples outside [0,1] fraction <= 5% and max
  outside-[0,1] excess <= 0.30 and max neighbourhood overshoot <= 0.30
  (point sources, all patterns).

W72 absolute gates (retained separately, per kernel, thresholds unchanged
from `w72_real_pipeline_handoff.md`): coverage >= 0.99, leaked == 0,
sharpness >= 0.80, seam mean <= 0.08 (assessed only when seamSamples > 0;
vacuous excluded from assessable count), distortion <= 0.25, external
PSNR >= 30 dB, SSIM >= 0.95, MAE <= 0.03, holes == 0, winding >= 0.999.
Reported for bilinear (production) and CR independently; neither is a
promotion claim.

Verdicts: sanity PASS/FAIL; diagnostic PASS iff sanity and all diagnostic
checks pass. Kernel verdict: FAIL-SANITY (no claim), CR-CANDIDATE-PASS
(all diagnostic pass), else CR-REJECTED. No production change either way.

## Commands (frozen)

```text
python tools/w78_gen_overlay.py --bake src/geometry/bake.cpp --out <root>/overlay/bake_cr.cpp
python tools/w78_evaluate.py --root <root> --stage build-probe-raw
<root>/build-probe-raw/w78_probe_bil.exe --config prospective --geometry-only --outdir <root>/geometry
sha256sum tools/w78_probe.cpp > <root>/geometry/probe_source.sha256
python tools/w78_freeze.py --root <root> --probe-config prospective
python tools/w78_evaluate.py --root ... --stage preflight
python tools/w78_evaluate.py --root ... --stage build-probe
python tools/w78_evaluate.py --root ... --stage run-probe
python tools/w78_evaluate.py --root ... --stage external
python tools/w78_evaluate.py --root ... --stage finalize
sha256sum -c SHA256SUMS   (in results)
```

Builds: MSVC `cl` via `vcvars64.bat`, `/nologo /std:c++20 /EHsc /O2 /MD
/fp:precise` (+ `/D W78_CR=1` for the CR binary), response files and
objects under the W78 root, fresh TEMP per launch. Dev rehearsals use the
same stages with `--probe-config dev` under separate `D:/ARCMesh/W78-dev*/`
roots before the prospective freeze; only harness/fixture defects are
fixed from dev, and any gate-threshold change is recorded here before the
prospective freeze.
