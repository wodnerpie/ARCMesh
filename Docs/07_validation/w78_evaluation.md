# W78 source kernel: Catmull-Rom recovers the sine interior (+8.89 dB) but fails the frozen occlusion-band bound — rejected as-is

Paired experiment on fresh disjoint synthetic fixtures (shared mesh/atlas/
cameras/source images, production bake + preserve exporter, independent
decoded-GLB evaluation on identical matched masks): production bilinear
level sampling vs an isolated generated overlay changing **only** level-0
source sampling to separable Catmull-Rom 4x4 (bilinear fallback within one
pixel of the image border; unclamped overshoot preserved in float texels).

**Formal verdicts (serialized in `summary.json`): sanity PASS 236/236**
(the two W77 harness-precision defects are fixed and proven below),
**diagnostic FAIL 37/40** — the only failures are the three predeclared
occlusion-band nonregression gates (smooth -0.64 dB, sine -0.71 dB,
edge -0.53 dB vs the -0.50 dB bound; fine -0.35 dB passes) — so the kernel
verdict is **CR-REJECTED** under the frozen conjunction, with no retry.
**W72 absolute gates: bilinear 37/40, CR 37/40**, failing only fine
PSNR/SSIM/MAE in both kernels (seams now assessable: 23 pairs, pass).
No production change, no promotion or release claim.

## Kernel effect at held interior pixels (prod GLB, point sources)

| pattern | bilinear PSNR/MAE | CR PSNR/MAE | ΔPSNR | band Δ |
|---|---|---|---|---|
| smooth | 57.09 dB / 0.00080 | 53.54 dB / 0.00106 | -3.55 (ΔMSE 4e-6, perfect-clause pass) | -0.64 FAIL |
| sine | 39.73 dB / 0.01045 | 48.62 dB / 0.00260 | **+8.89** | -0.71 FAIL |
| fine | 19.76 dB / 0.10527 | 19.68 dB / 0.10027 | -0.08 | -0.35 pass |
| edge | 35.76 dB / 0.00399 | 35.49 dB / 0.00474 | -0.27 | -0.53 FAIL |

Frequency gains survive export: sine amplitude ratios (R/G/B, linear,
identical for float and PNG variants to 0.001) go from bilinear
0.977/0.936/0.897 to CR **1.001/0.995/0.985** — the W77 source attenuation
is removed, not merely moved. The matched chain agrees: sine source
increment MSE falls 5.93e-05 -> 7.13e-06 (8.3x), representation unchanged
3.53e-07, blend increment also improves (1.99e-05 -> 7.74e-06; CR samples
agree across views: disagreements 32,767 -> 32,440). Paired source-level
isolation (same best-view texels, level-0 bilinear vs CR reads vs analytic
from float64 worlds): sine trimmed-MSE ratio 0.276 (bilinear-defined 95%
trim; raw ratio 0.932 — raw MSE is dominated by silhouette texels whose
source neighbourhood taps black background, where both kernels fail).
Fine contrast rises 0.585 -> 0.709 and fine SSIM 0.578 -> 0.620 at equal
PSNR; edge-pattern truth-edge-band PSNR is unchanged (23.81 -> 23.73 dB);
integrated-source controls behave as in W77 (CR sine int-source 43.86 dB
vs bilinear int-source 37.20 dB — CR helps there too, by less).

## Why it still fails: the occlusion band

Band pixels (held pixels adjacent to silhouettes/depth jumps, 556-622 per
view) lose 0.35-0.71 dB under CR on every pattern. Mechanism, measured at
the source: CR's 4x4 support reaches two source pixels away, so texels
whose projection sits near a source-view silhouette (occluder edge, mesh
border) reconstruct from pixels on the wrong side of the discontinuity —
including black uncovered background (paired-L0 raw ratios >1 on
smooth/fine/edge are entirely this tail; trimmed ratios isolate it).
Pre-clip overshoot of raw CR level-0 samples (682,087 candidates/pattern,
590 border fallbacks) quantifies the same reach: outside the 4x4
neighbourhood range on 2.5% (sine) to 46% (edge below-range alone: 314,567
samples) of reads, max neighbourhood overshoot 0.13 (sine) to 0.20 (edge),
max outside-[0,1] excess 0.05-0.12, fraction outside [0,1] 0.03%-0.89%.
Overshoot is therefore bounded and mostly harmless in the interior, but at
silhouettes it is cross-surface leakage, and the frozen band bound caught
it. Seam means (23 pairs, production metrics): smooth 0.0087->0.0083,
sine 0.0251->0.0279, fine 0.0490->0.0549, edge 0.0042->0.0045 (all within
the +0.02 nonregression bound and the W72 0.08 gate); leakage 0 in both
kernels on every pattern; holes 0; coverage 1.0000.

## Harness precision: the W77 defects, fixed and proven (sanity 236/236)

- **Float64 texel worlds.** `texel_world.f64` now serialises the probe's
  doubles bit-exactly. Ideal-vs-analytic max abs over covered texels:
  2.4e-08..3.0e-08 (float32 storage of the texture values) on all four
  patterns — W77's 0.0577 single-texel failure is gone. The cell-boundary
  control (independent scalar splitmix vs the vectorised evaluator at
  points exactly on boundaries and at +/-1 ulp, plus the covered texel
  nearest a boundary, fractional distance 5.2e-07 — the W77 failure
  geometry) matches with max diff exactly 0.0 over 48 points.
- **Exact float32 quantization oracle.** The predictor replicates
  production `linearToSrgb8(float)` step for step (double transfer on the
  float32 input, cast to float32, `lround(255*)` in double). Results:
  byte-exact (0 diffs) on all 40 GLB checks (ideal/texint/prod/best x
  patterns x kernels over valid|gutter masks). Independent controls:
  a scalar struct/libm oracle and a 50-digit Decimal oracle agree with the
  vectorised oracle on 2,067 values (synthetic controls incl. near-tie
  constructions for bytes {0,1,64,127,128,215,254,255}, clamps, knee
  neighbourhood, 2,048 seeded randoms) with 0 diffs; flipping one PNG byte
  raises the diff count by exactly 1 (mutation proof). W77's single tie
  channel (texel 11586) class is covered by construction and by the
  near-tie controls.
- **Equal inputs / visibility / levels.** Cross-kernel inputHash, per-view
  source-image hashes, mesh/atlas/camera JSON and shared texel binaries
  are byte-identical; replication vs actual bakeTexture is exact
  (<= 1e-6, 0 valid-mask diffs) in both kernels; candidate counts, level
  histograms, bestview/level/footprint/viewlevel/viewvalid binaries are
  byte-identical across kernels. Non-level-zero control exercised:
  5,233 level>=1 chosen candidates (sine/point; closeup view) are
  byte-identical across kernels (max diff exactly 0.0) — the overlay
  touches level 0 only, as constructed. Ideal GLBs are byte-identical
  across kernels; every GLB's geometry arrays equal the canonical GLB.

## W72 absolute gates (separate verdicts: bil 37/40, CR 37/40)

Per pattern (prod point branch): coverage 1.000, leaked 0, sharpness
0.895-0.977, distortion <= 0.156, holes 0, winding 1.0, seam (23 pairs,
assessable) 0.004-0.055 — pass for smooth/sine/edge on both kernels.
Sine external: bilinear 39.73 dB / SSIM 0.9967 / MAE 0.01045 (passes);
CR 48.62 / 0.9996 / 0.00260 (passes with margin). Fine fails PSNR
(19.76/19.68 < 30), SSIM (0.578/0.620 < 0.95) and MAE (0.105/0.100 > 0.03)
in both kernels — the known representation/resolution cap (W77), not a
kernel effect. No vacuous passes: seam denominator is 23 real pairs.

## Prospective scene and masks (as frozen)

Mesh 668 vertices / 1,120 triangles (bent main 26x18, thin occluder,
separated small). Atlas 506x506, texelsPerUnit 76, coverage 0.537,
max distortion 0.156, 4 charts, 22 seam edges / 23 seam vertices.
Mask hash `abe8367c0eab…` (recomputed equal at freeze, preflight and
external). Interior denominators per held view: 4273/3891/4329
(band 556/622/577). Bake views 7 (closeup for the level>=1 control),
held views 3, IDs disjoint; held cameras excluded from every bake, export
source list and depth map. Recorded CR export clipping: 525 base-colour
channel values outside [0,1] clamped by the exporter on the sine prod GLB
(matching the pre-clip overshoot measurement above).

Selected GLBs (`results/run-bil/`, `results/run-cr/`):

| variant | bytes | SHA-256 |
|---|---|---|
| sine prod bilinear | 175,824 | `78cb4079667a419f66b09619cde48a26f2b758bdb725914eb91363d652bd0341` |
| sine prod CR | 169,620 | `b58eab9aba7c3738e38b1a13d72946da3737b4943c5d12d5e25dbfd4f60d858e` |
| sine ideal (both) | 151,580 | `21a071c3575f4ac37ce01c08ed44cc2205d599849004789118c8417c91ea1add` |
| smooth prod bilinear | 119,892 | `6c29d413450a3f36f33c4061db34fc32c3d5197f388467414b4959057dd2aae5` |
| smooth prod CR | 121,852 | `fc1a6f11f7706c94aa5956a0cff6a635ba02ed8b5aee3d98f2ed2e1e19feb112` |
| fine prod bilinear | 297,468 | `e92d6bca3fa90b2a5522cfb210be84fe12118a8ab5b8596a690546376c823ef8` |
| fine prod CR | 316,552 | `ea4b04511b99bc66230cc2fdd88495a07fe32c65ffc99916e90569722e0bd61f` |
| edge prod bilinear | 61,324 | `95d80ef909bc60aa6c57662a49491da3b9598cf23119b430c67fcb85e4f0018b` |
| edge prod CR | 73,984 | `d8a10157abf235a7f315f1eeadb4e0d0133aab2edc687bb9c3184dc805a3f3ee` |

Compliance: new files only `tools/w78_probe.cpp`, `tools/w78_evaluate.py`,
`tools/w78_freeze.py`, `tools/w78_gen_overlay.py`, the preregistration and
this report; no production/source edits by W78; all TEMP/builds/evidence
under `D:/ARCMesh/W78-prospective-20261212/` and `D:/ARCMesh/W78-dev{1,2,3}-20261212/`
(retained); nothing deleted; no installs/downloads/commits/pushes; CPU
only; no reconstruction; no real/closed/reserved/W5/blind or W72/W76/W77
fixture inputs. Overlay: 3 hunks, generated from the frozen production
`bake.cpp` (SHA-256 bound at freeze; diff in results/overlay/).

## Dev rehearsals (disjoint, harness defects only)

dev1: camera-hash lambda placed before the camera vectors (compile error,
fixed) and a missing comma after the inserted `sourceViewHashes` JSON
field (external JSONDecodeError, fixed). dev2: sanity pass except held
denominators — root-caused to the evaluator's component mapping keying
GLB triangles by welded vertex ids, which breaks when the atlas exporter
emits vertices chart-by-chart (W78's bent main is split into two charts;
W77's single-chart main hid it). Fixed to exact float32 position keys
(both mask components and winding agreement). dev3 (fixed masks): sanity
236/236, diagnostic 38/40 — smooth/edge interior PSNR "losses" at
near-perfect levels (54.71->51.31 dB at ΔMSE 4e-6) recalibrated the
nonregression gate pre-freeze (0.50 dB bound + absolute-MSE perfect
clause, documented in the preregistration); sine dev gain was +8.06 dB.
No prospective parameter was measured before the prospective freeze from
anything but the frozen prospective geometry (atlas/seams/Nyquist).

## Limitations

Front-hemisphere plates only. Band definition is the W77-style
4-neighbour interior complement (silhouette/depth-jump adjacency), which
is exactly where source silhouettes also live — the band failure is a
real measured effect on those pixels, not a mask artefact, but its
magnitude at 18-24 dB band PSNR is partially masked by the same
silhouette geometry in both kernels. Seam pairs are only 23 (one chart
split line). Integrated-source control integrates over the tangent-plane
pixel footprint (3x3 neighbour-step grid), not full sub-ray integration.
Synthetic evidence only — nothing about real captures follows.

## Next step (one, evidence-based)

Parent-owned frozen paired retest of a **coverage-aware Catmull-Rom**:
same overlay, plus fallback to bilinear whenever any tap of the 4x4
neighbourhood is uncovered (alpha < 1) in the level-0 source image —
the silhouette-crossing reads that dominate the paired-L0 tails and the
band loss. Everything else identical (same fixtures protocol, fresh
prospective scene, gates unchanged incl. the 0.50 dB band bound).
Prediction from W78 measurements: interior sine gain is retained
(only 590/682,087 reads are border fallbacks today, and fully-covered
interior reads carry the +8.89 dB), while band losses collapse toward
bilinear's because every silhouette-crossing read becomes bilinear.

## Files and verification

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w78_probe.cpp` | 109,940 | `44936a55d9fd868eecbbf4fc1b7749b6d71ed92caf9434eaeca9ca7c910271ce` |
| `tools/w78_evaluate.py` | 100,545 | `98d2639866e5995bc93dec0ea13181cf6da3b22d5166f810e0e8aedf0c74397f` |
| `tools/w78_freeze.py` | 5,298 | `508907b77580178a4df57c4c939105fd45cc60547d7bd2f71d7ee6a3c0c1b89e` |
| `tools/w78_gen_overlay.py` | 7,475 | `87c48493f8dcd63d7452b83b397d763d616bf8fa20024b454ea31cacc703754d` |
| `Docs/07_validation/w78_preregistration.md` | 14,607 | `af6e238a06bc8c4da5b0585fd306a0d8f631b84b8a607c6767beefb572ff5760` |
| `Docs/07_validation/w78_evaluation.md` | (this report) | — |

All new tool/doc files LF (0 CR bytes, verified). Results under
`D:/ARCMesh/W78-prospective-20261212/results/` with LF `SHA256SUMS`
(414 entries, file SHA-256
`4ce0dfe0b1162eb6e5fc0d80a14bdff8f1da110535fb4f0a4a54cbeff7463f58`;
`sha256sum -c` rc 0, 414/414 OK after finalize; summary SHA-256
`4d3dce0452b376c72d3624c3120e438169a4f11b83f07a8101a324ac0978be2a`).
Mask hash `abe8367c0eab0b9e84c0357e26a7a0b2ec7f457d5926b78fce007ad8e7e61e17`.
Dev roots `W78-dev1/2/3-20261212` retained; nothing deleted.

## Commands and timings

Every non-trivial shell command was wall-timed (stage launches are
recorded in `STAGES.jsonl`/`summary.json` timing). Prospective stage
launches: **111.871 s total** (5 launches: build bil 32.575 s, build CR
34.751 s, probe bil 13.287 s, probe CR 13.919 s, external 17.339 s);
slowest single launch `build:w78_probe_cr` **34.751 s**. Pre-freeze
geometry build 33.172 s; freeze+preflight 5 s combined; finalize 3 s.
Dev3 representative chain: builds 33.5+33.2+32.8 s (raw + pair), probes
5.4+5.2 s, external 6.6 s.

```text
python tools/w78_gen_overlay.py --bake src/geometry/bake.cpp --out <root>/overlay/bake_cr.cpp
python tools/w78_evaluate.py --root ... --stage build-probe-raw
<root>/build-probe-raw/w78_probe_bil.exe --config prospective --geometry-only --outdir <root>/geometry
sha256sum tools/w78_probe.cpp > <root>/geometry/probe_source.sha256
python tools/w78_freeze.py --root ... --probe-config prospective
python tools/w78_evaluate.py --root ... --stage preflight
python tools/w78_evaluate.py --root ... --stage build-probe
python tools/w78_evaluate.py --root ... --stage run-probe
python tools/w78_evaluate.py --root ... --stage external
python tools/w78_evaluate.py --root ... --stage finalize
sha256sum -c SHA256SUMS           (in results)   rc 0, 414 OK
```
