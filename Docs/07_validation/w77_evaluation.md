# W77 fine-detail localisation: source sampling is the loss; representation caps fine at 25.5 dB

On fresh disjoint synthetic surfaces (shared mesh/atlas/cameras, one
production seam run), with a band-limited sine below source/atlas Nyquist
and W76-style discontinuous fine cells, the frozen stage decomposition
localises the W76 fine-pattern loss (20.096 dB external) as follows.
**Sine:** representation/interpolation is essentially lossless (ideal
atlas 64.98 dB float / 61.73 dB through the GLB, amplitude ratios
0.998/0.996/0.994); the loss appears at the source stage — single-view
bilinear reads of the source grids already drop to 39.84 dB with
amplitude ratios 0.971/0.934/0.900 — and blending/quantization/pyramid
add almost nothing (production GLB 39.61 dB).
**Fine:** even an ideal point-sampled atlas caps at 25.45 dB (bilinear
reconstruction across cell edges at ~3.8 texels/cell: representation
increment MSE 0.00285), the source stage is the largest increment
(MSE 0.00687, 2.41x representation; best-view 20.34 dB), and blending
slightly *repairs* source error through negative covariance
(prod 20.51 dB). Quantization (<= 0.3% of total MSE), pyramid level
selection (level 0 for 609,871/609,871 candidates), and seam levelling
(0 pairs) are all exonerated with direct measurements.

Formal verdicts from the serialized checks in `summary.json`
(counts computed in the evaluator, not by hand): **sanity FAIL
50/52** (two harness-precision checks, root-caused below to one texel
and one rounding tie; no retry per protocol), **diagnostic checks
16/16 pass** (formal diagnostic verdict FAIL by the frozen conjunction
sanity∧diagnostic), **W72 absolute assessable 15/18 pass, FAIL on fine
PSNR/SSIM/MAE only** (sine passes every assessable gate; the 2 seam
gates are vacuous with 0 seam pairs and excluded from the assessable
count — no vacuous seam claim). No promotion or release claim.

## Where the detail is lost (matched increments, point branch)

Chain at held pixels (sRGB luminance, frozen interior denominator
13,655 px): cont -> idealF (representation) -> bestF_point (source:
projection + chosen-level bilinear, best view) -> prodF_point (blend).
MSE(total) = sum MSE(increments) + 2*sum Cov; identity residuals
1.4e-20 (sine) / 1.7e-18 (fine) verify the decomposition exactly.
Cancellation is real and reported, not assumed away: naive addition
of increment MSEs would overstate the fine total (0.01009 naive vs
0.00889 actual) because Cov(source,blend) = -0.000378 and
Cov(repr,source) = -0.000235 partially cancel.

| pattern | representation MSE | source MSE | blend MSE | total prodF MSE | dominant |
|---|---|---|---|---|---|
| sine | 3.17e-07 | 9.49e-05 | 9.45e-06 | 1.09e-04 | source (10.0x second) |
| fine | 0.002849 | 0.006869 | 0.000370 | 0.008893 | source (2.41x second) |

Held interior PSNR/MAE by variant (same UVs, same masks):

| variant | sine PSNR | sine MAE | fine PSNR | fine MAE |
|---|---|---|---|---|
| idealF (float texels) | 64.98 | 0.00061 | 25.45 | 0.03139 |
| idealPNG (ideal via GLB) | 61.73 | 0.00090 | 25.45 | 0.03194 |
| texintF (texel-integrated) | 61.76 | 0.00090 | 26.25 | 0.03658 |
| bestF_point (single-view) | 39.84 | 0.01011 | 20.34 | 0.09543 |
| prodF_point (blend, float) | 39.62 | 0.01098 | 20.51 | 0.09575 |
| prodPNG_point (actual GLB) | 39.61 | 0.01099 | 20.51 | 0.09575 |
| prodPNG_int (integrated src) | 37.05 | 0.01507 | 20.20 | 0.10356 |

Frequency/contrast transfer (held, linear space): sine amplitude
ratios per channel R/G/B — idealF 0.998/0.996/0.994, bestF_point
0.971/0.934/0.900, prodF_point 0.969/0.928/0.890, prodF_int
0.958/0.900/0.848 (phase errors < 0.001 rad throughout: the loss is
pure attenuation, no shift). The attenuation grows with frequency —
the bilinear source-reconstruction signature. Fine contrast ratios
(std, mean over channels): idealF 0.922, texintF 0.869, bestF_point
0.686, prodF_point 0.610, prodF_int 0.502.

Stage isolations, each on matched denominators:

- **Quantization:** MSE(idealPNG-idealF) = 3.3e-07 (sine) / 6.0e-07
  (fine); fractions of total prod MSE 0.30% / 0.007%. PNG bytes are
  predicted by production rounding on 114,898/114,899 checked channels
  (one tie, below). Not the cause.
- **Pyramid:** all 609,871 replicated candidates chose level 0
  (mean texel footprint 0.279 source px/texel, every best-candidate
  footprint < 0.5); MSE(chosen-best − L0-best) = 0 exactly at 107,712
  matched texels, both patterns. The pyramid path is never taken at
  this density — neither help nor harm.
- **Blend:** matched-texel prod/best MSE ratios 0.93 (sine) / 0.91
  (fine): blending slightly improves texels (agreement filter drops
  15,080 sine / 134,715 fine candidate views). At held pixels the
  blend increment is small and negatively covaries with the source
  increment. Seam levelling: 0 seam pairs, production vs no-seam bake
  byte-identical on valid texels (all combos).
- **Texel-footprint integration (ideal branch):** sine amplitude cost
  negligible (min ratio 0.994 -> 0.991). For fine it *improves* held
  PSNR vs point texels (26.25 vs 25.45 dB) despite lower contrast —
  area-averaged texels are better bilinear-reconstruction targets for
  discontinuous cells — while its texel-point MSE vs analytic is
  0.0053 (it is not trying to match point values).
- **Pixel-footprint-integrated sources:** sine loses more amplitude
  (0.848 min channel, 37.05 dB) and fine loses contrast (0.610 ->
  0.502) with slightly worse PSNR (20.20 vs 20.51 dB): source-pixel
  integration is a further low-pass, confirming the source grid —
  not the atlas — is the resolution bottleneck for fine cells
  (~1 source px per cell). Disagreement rejections drop 134,715 ->
  37,949 under integration (smoother sources disagree less), but the
  retained signal is blurred.
- **Edge/interior, footprint, coverage, holes:** texel edge set
  (2,124 of 107,712 covered texels) prod PSNR 14.75 dB (sine) / 13.89
  dB (fine) vs interior texels 35.63 / 20.35 dB — edge loss is a
  small texel fraction and does not drive the interior numbers.
  Footprint bins: 100% of best candidates < 0.5 px/texel. Coverage:
  107,712/107,712 covered texels valid in every combo, 0 no-view,
  0 leaked (production metrics). Holes: 0 interior holes in every
  variant/pattern. Occlusion band (1,762 px): prod fine 18.52 dB vs
  interior 20.51 dB; ideal fine band 25.23 dB — band loss tracks the
  same stages, plus chart-edge sampling.

Replication validity (the instrumentation behind the source/blend
split): replicated blend vs actual no-seam `bakeTexture` — 0 valid-mask
diffs, max abs diff 0.0 over 107,712 texels per combo; per-view samples
vs actual single-view bakes — 0 diffs over 609,871 checked texels per
combo. Production depth vs analytic oracle: max rel 5.9e-08, 0 coverage
diffs. Sine vs Nyquist: source Nyquist 5.164 cycles/unit (min over
views 10.33 px/unit), atlas Nyquist 37.28; channel magnitudes
1.80/2.88/3.61 all below the frozen 0.75 factor bound (3.873).

## The two sanity failures (post-hoc root cause, no retry)

`quant_prediction_sine` (1 of 344,694 checked channels) and
`texel_ideal_matches_analytic` for fine (max abs 0.0577) fail on
exactly one element each, verified by direct inspection of the
retained binaries:

- Quantization tie: texel 11586 channel 1, linear 0.68310845,
  sRGB*255 = 215.50000055 in float64 (evaluator prediction rounds to
  216); production `linearToSrgb` returns float32 and `lround` lands
  at 215. A float32/float64 rounding-tie difference, not an encode
  path difference (fine pattern: 0 diffs on the same check).
- Cell-boundary flip: exactly 1 of 107,712 covered fine texels differs
  by > 1e-6 (the max). Its float32-stored world coordinate sits
  4.5e-08 world units from a fine cell boundary (median over covered
  texels 0.0119), so the evaluator's analytic recomputation from the
  float32 texel_world binary flips that texel's cell hash vs the
  probe's double-precision value. Effect on any reported MSE is
  < 1e-6 relative; held-pixel references do not use texel_world.

Per protocol the prospective run was not retried and no bound file was
edited after freeze; both checks are recorded FAIL above. The
localisation numbers do not depend on either element at measurable
magnitude (quantization MSEs ~1e-7, one texel in 107,712), but the
formal sanity/diagnostic verdicts remain FAIL as frozen. A future run
should store texel worlds in float64 and make the byte-prediction gate
tie-tolerant (±1 within float epsilon of the .5 boundary).

## W72 absolute gates (separate verdict: assessable 15/18, fine-only FAIL)

Per pattern (prod point branch): coverage 1.000, leaked 0, sharpness
0.967/0.878, distortion 0.081 — pass; sine external 39.61 dB / SSIM
0.9962 / MAE 0.01099 / holes 0 / winding 1.0 — pass; fine external
20.51 dB / 0.6508 / 0.09575 / holes 0 — PSNR/SSIM/MAE fail. Seam:
0 seam samples in both patterns (3 disconnected charts), serialized
vacuous and excluded — assessable denominator 18, pass 15. (Contrast
W76's headline: same 3 fine failures; W77 additionally shows the sine
at this density passes the absolute gates while still losing 22.1 dB
to its own ideal atlas at the source stage.)

## Prospective scene and masks (as frozen)

Mesh 552 vertices / 946 triangles (main 24x16 curved plate, thin
occluder, separated small). Atlas 396x396 (production compact search),
texelsPerUnit 80 fixed, coverage 0.688, max distortion 0.081, 3 charts.
Mask hash `5e5a99b24b5c…` (frozen at `w77_freeze.py`, recomputed at
preflight and external — all equal). Denominators per held view
(hit/interior/band): 5230/4626/604, 4813/4243/570, 5374/4786/588
(pooled interior 13,655). Bake views 6 (2 radial), held views 3
(1 radial), IDs disjoint; held cameras excluded from every bake,
export source id list and depth map. Oracle inputs (analytic frames,
ideal textures, replicated intermediates) never enter the production
bake or its GLB export; exports use bake-view source ids only.

Selected GLBs (full hashes/sizes in `summary.json` `glb`):

| variant | bytes | SHA-256 |
|---|---|---|
| sine prod point | 147,412 | `7cd8ee17bbd5e04c20d096ac7967ba62b505df64723ec0655d0cf22c949de1f5` |
| sine ideal point | 91,300 | `aa0eea04dd6729f2111e7245462c3b2897df10d05dc49975b866f0f2be61215a` |
| fine prod point | 240,008 | `3243eaa8c5021209065bcad65db4b900e1de1f05ba7c82a71cb0eb6d9a529e67` |
| fine ideal point | 105,400 | `4648fffc019f1fe2595dab1577577dc536dd4c2e6536fabd6ed9e919db6a8bf9` |

Compliance: new files only `tools/w77_probe.cpp`,
`tools/w77_evaluate.py`, `tools/w77_freeze.py`, this report and the
preregistration; W76 tool hashes verified unchanged
(`7fc150d9…`, `4f0c1f37…`, `c16743a1…`); no production/source edits by
W77; all TEMP/builds/evidence under `D:/ARCMesh/W77-fineloss-20261212/`
(prospective) and `D:/ARCMesh/W77-dev*/` (retained); nothing deleted;
no installs/downloads/commits/pushes; CPU only; no reconstruction; no
real/closed/reserved/W5/blind or W72 retained-capture inputs. Protocol
frozen in `Docs/07_validation/w77_preregistration.md`; preflight
65/65 files + mask recomputation, zero launches on the mismatch path;
single prospective pass, no retries or tuning after freeze (the
pre-freeze channel-B frequency correction 3.2/2.2 -> 3.0/2.0 after the
geometry-only Nyquist check is documented in the preregistration and
in `geometry_attempt1/`).

## Dev rehearsals (disjoint, harness defects only)

dev1: build failed on unqualified `Pyramid` in the new replication code
(fixed). dev2: external stage raised on a gradient-mask broadcast and
a leftover stack line (fixed; found by direct call). dev3: clean full
chain — sanity 52/52, diagnostic 16/16 under the prospective-freeze
thresholds (fine source/repr dev = 2.09 set the 1.5x factors; blend
ratio gate 1.25 from dev 0.89/0.94), W72 assessable 15/18 fine-only.
No prospective parameter was measured or changed from dev scores; the
only prospective pre-freeze change was the geometry-density Nyquist
correction above.

## Limitations

Front-hemisphere plates only; seam gate vacuous (0 pairs, 3 charts);
integrated-source control integrates over the tangent-plane pixel
footprint (3x3 neighbour-step grid), not full sub-ray camera
integration; texel-integrated ideal uses the triangle-plane texel
parallelogram. The two sanity precision failures bound the formal
verdict, as detailed above. Synthetic evidence only — nothing about
real captures follows.

## Next step (one, evidence-based)

Parent-owned frozen paired test of the source reconstruction kernel:
production bake with bilinear source sampling (current) vs a sharper
Catmull-Rom bicubic reconstruction of the same level-0 source grids
(identical everything else; float64 texel-world storage and
tie-tolerant quantization prediction in the harness). Prediction from
W77: sine amplitude ratios recover from 0.90 toward the ideal 0.99 at
the highest tone and the source increment (9.49e-05) shrinks
materially, while fine PSNR moves by at most the representation cap
(25.45 dB) — if bicubic overshoot hurts fine held MSE, the kernel
question is settled for bilinear and the remaining fine loss is
source resolution itself (cells ≈ 1 source px), i.e. denser source
sampling, not filtering.

## Files and verification

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w77_probe.cpp` | 94,680 | `b18b74e971d6835875fb5c6e4643fe2523977a7df1e8575b6b960a46c34b880d` |
| `tools/w77_evaluate.py` | 76,686 | `d6b0fd103ad7e0f410af782f0d9a90e1ad8bcfbcd0de21ce72a21cc867eccd06` |
| `tools/w77_freeze.py` | 4,413 | `af876ac147e7e0ce5c2c81e457765917bb79e2c16276316777403bb9d1ad5030` |
| `Docs/07_validation/w77_preregistration.md` | 11,710 | `4837ba210ea7d01efce033fc62a87c213a346e26532520ae8fa291406090ac7a` |
| `Docs/07_validation/w77_evaluation.md` | (this report) | — |

All new tool/doc files LF (0 CR bytes, verified). Results under
`D:/ARCMesh/W77-fineloss-20261212/results/` with LF `SHA256SUMS`
(88 entries, file SHA-256
`216ddd1ca2844731c03dcfe41d02ebd67101a977f9ad40ee9060f53b8297d7c1`;
`sha256sum -c` rc 0, 88/88 OK after finalize; summary SHA-256
`0ea8aab34a2f19df83d1ebd676f8422a9c231831f161c72bf77d6e227512ccd0`).
Mask hash `5e5a99b24b5c4c24e51e01d23ade817b4dbb076d0b857d7b77cfce226c0a0a6b`.
Dev roots `W77-dev1/2/3-20261212` retained; nothing deleted.

## Commands and timings

Every non-trivial shell command was wall-timed (stage launches are
recorded in `STAGES.jsonl`/`summary.json` timing). Prospective stage
launches: **43.142 s total** (3 launches: build 32.732 s, probe run
5.142 s, external 5.268 s); slowest single launch
`build:w77_probe` **32.732 s**. Pre-freeze geometry builds (raw) took
32.224 s + 34.591 s (attempt 1 + corrected channel B); geometry runs,
freeze, preflight and finalize each < 2 s. Dev3 representative chain:
36.517 s of launches, slowest build 32.287 s.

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
sha256sum -c SHA256SUMS           (in results)   rc 0, 88 OK
```
