# W79 depth-guarded Catmull-Rom: candidate passes every frozen gate on the prospective scene (+3.86 dB sine interior, band repaired to ≤0.06 dB loss) — GUARD-CANDIDATE-PASS, synthetic evidence only

Paired experiment on fresh disjoint synthetic fixtures (shared mesh/atlas/
cameras/source images incl. the stress image mesh, production bake +
preserve exporter, independent decoded-GLB evaluation on identical matched
masks): three kernels on identical inputs — production bilinear, the W78
unconditional Catmull-Rom control, and the W79 candidate: W78 Catmull-Rom
at level 0 **only when every 4x4 tap has finite positive valid production
depth** (`renderUntextured` via `View::finalise`) **consistent with the
projected sample within the production relative occlusion margin**
(two-sided, `|tapDepth - dProj| <= 0.02 * dProj`), else exact production
bilinear (border, missing/invalid/bad tap depth, nearer/farther tap, and
all levels > 0). Source alpha is opaque on every pixel (794,272 checked,
0 non-opaque) and uncovered source pixels carry a contrasting textured
background (9,378 uncovered pixels in the first frame, 488 distinct
quantized colours), so the guard cannot be acting as an alpha test and
leakage is measured against a real background, not black.

**Formal verdicts (serialized in `summary.json`): sanity PASS 349/349,
diagnostic PASS 44/44 — kernel verdict GUARD-CANDIDATE-PASS** under the
frozen conjunction. **W72 absolute gates: 37/40 for bilinear, CR control
and guarded alike**, failing only fine PSNR/SSIM/MAE (the known
representation cap, unchanged by any kernel). No production change made
by W79, no promotion or release claim.

## Kernel effect at held pixels (prod GLB, point sources)

| pattern | bilinear int/band PSNR | CR control int/band (Δband vs bil) | guarded int/band (Δ vs bil) |
|---|---|---|---|
| smooth | 51.91 / 27.66 dB | 50.37 / 27.13 (**-0.53 FAIL**) | 51.91 / 27.66 (**0.00 / 0.00**) |
| sine | 39.60 / 27.22 | 40.94 / 26.94 (-0.27) | **43.46 / 27.28 (+3.86 / +0.06)** |
| fine | 19.62 / 19.44 | 19.54 / 19.30 (-0.13) | 19.58 / 19.44 (-0.04 / 0.00) |
| edge | 34.91 / 21.97 | 34.87 / 21.96 (-0.01) | 35.04 / 21.99 (**+0.13 / +0.02**) |

Interior MAE (bil/CR/guard): smooth 0.00233/0.00282/0.00230; sine
0.01082/0.00752/0.00468; fine 0.10384/0.09899/0.09952;
edge 0.00793/0.00780/0.00790. Holes 0 and leaked texels 0 in every
kernel/pattern; coverage 1.0000.

The band failure that rejected W78 is repaired: guarded band deltas are
0.00, +0.06, 0.00 and +0.02 dB against the retained -0.50 dB bound, while
the unconditional CR control again fails it where the mechanism bites
(smooth -0.53 dB prospective; edge -0.85 dB on dev). Sine attribution
survives the guard with margin: min-channel amplitude (linear, prodF)
bilinear 0.967/0.932/0.894 -> CR 1.003/0.996/0.986 -> **guarded
0.987/0.978/0.966** (min-channel gain +0.072 over bilinear, floor 0.966);
guarded interior PSNR gain +3.86 dB exceeds even the CR control's +1.34 dB
on this scene, and the matched chain explains why: sine source-increment
MSE falls 8.02e-05 (bil) -> 2.92e-05 (CR) -> **2.66e-05 (guarded)**, while
CR's blend increment rises to 5.98e-05 (cross-view silhouette leakage
disagreeing between views) against bilinear 2.34e-05 and guarded
**2.20e-05**; representation is unchanged (9.58e-07). Paired source-level
L0 trimmed-MSE ratios vs bilinear: CR 0.179, **guarded 0.100** (both
≤ 0.60 gate). Integrated-source sine: bil 37.53 / CR 39.47 / guarded
**41.62 dB** interior. Fine contrast 0.591 -> 0.709 (CR) -> 0.691
(guarded); edge-pattern truth-edge-band PSNR 24.15 -> 24.41 -> 24.46 dB.
Hypothesis H1 as frozen (guarded gains within 1 dB/0.02 amplitude of the
CR control) holds on amplitude (≤0.020 per channel) and is exceeded on
PSNR, because the guard also repairs source-silhouette reads inside
held-interior texels, which the control still leaks.

## Guard exercise, exactness and fallback prevalence (measured)

Per pattern/source combo (counts are geometry-determined and identical
across combos): 555,150 level-0 candidates; **accepted 308,660 (55.6%)**;
fallbacks: border 419 (0.08%), tap-invalid 68,304 (12.3%), tap-near
109,532 (19.7%), tap-far 68,235 (12.3%), tap-bad-depth 0, no-depth 0,
guard-input 0. Real raster depth never produces valid-but-bad entries, so
bad-depth and no-depth are proven two other ways, both frozen: (a) eight
synthetic fabricated-array controls (accept, tap-invalid, bad-depth
negative, bad-depth NaN, tap-near, tap-far, no-depth, border) return the
frozen category with max diff vs CR/bilinear exactly 0.0; (b) a
missing-depth control re-running the guard with a null depth map on all
555,150 real candidates per combo matches bilinear with max diff exactly
0.0. Stored-binary exactness (read back from texel binaries, all combos):
guarded samples equal unconditional CR samples **exactly** on accepted
candidates and production bilinear **exactly** on every fallback category
(e.g. sine/point: 308,660 accepted, 246,490 fallback, array-equal).
Non-level-zero control: 5,718 level>=1 chosen candidates (sine/point;
histogram L0 549,432 / L1 5,106 / L2 726) are byte-identical bil vs CR
and bil vs guarded (max diff exactly 0.0). Visibility is unchanged:
bestview/level/footprint/viewlevel/viewvalid binaries byte-identical
across all three kernels, candidate counts and level histograms equal;
blend disagreement counts (sine/point: bil 24,078 / CR 23,936 / guard
25,482) are reported but not gated — acceptance compares
kernel-sampled luminance (dev1 defect, preregistration record).

## Overshoot (pre-clip, accepted guarded reads, point sources)

Outside-[0,1] fraction / max excess / max neighbourhood overshoot:
smooth 0% / 0 / 0.039; sine 0% / 0 / 0.035; fine 0.057% / 0.090 / 0.177;
edge 0.256% / 0.035 / 0.115 — all inside the retained W78 bounds (5%,
0.30, 0.30). The guard does not (and is not meant to) suppress
within-surface-edge overshoot on depth-consistent taps; the CR control's
edge outside-[0,1] fraction on the same reads is 0.555% (max 0.078),
since it also overshoots across silhouettes.

## Harness precision (sanity 349/349; W78 controls retained)

Float64 texel worlds (ideal-vs-analytic max abs ≤ 1e-6 all patterns);
exact float32 PNG quantization oracle (scalar + 50-digit Decimal controls
and one-byte mutation proof pass; byte-exact 0 diffs on every GLB incl.
guarded); cell-boundary control max diff 0.0; replication vs actual
`bakeTexture` ≤ 1e-6 with zero valid-mask diffs in **all three kernels**
(this binds the probe-side guard replication to the linked guarded
overlay bake). Equal inputs: inputHash (incl. stress image mesh),
mesh/atlas/camera JSON, per-view source hashes and shared texel binaries
byte-identical across kernels; ideal GLBs byte-identical; every GLB
geometry-equal to canonical + validateGlb ok. Quantization increment is
negligible per kernel (guarded sine quant MSE 3.27e-07, 0.73% of total).

## W72 absolute gates (separate verdicts: 37/40 each kernel)

Per pattern (prod point): coverage 1.000, leaked 0, sharpness 0.88-1.09,
distortion 0.160, holes 0, winding 1.0, seam (24 pairs, assessable)
0.010-0.065 — pass for smooth/sine/edge on all kernels. Sine external:
bilinear 39.60 dB / SSIM 0.9960 / MAE 0.01082; CR 40.94 / 0.9973 /
0.00752; guarded 43.46 / 0.9985 / 0.00468 (all pass). Fine fails PSNR
(19.62/19.54/19.58 < 30), SSIM (guarded 0.612 < 0.95) and MAE
(0.100-0.104 > 0.03) in every kernel — the representation/resolution cap,
not a kernel effect. Seam means bil/CR/guard: smooth
0.0101/0.0110/0.0100, sine 0.0309/0.0389/0.0321, fine 0.0539/0.0647/0.0628,
edge 0.0198/0.0166/0.0208 (all within +0.02 of bilinear and the W72 0.08
gate; no vacuous passes).

## Prospective scene and masks (as frozen)

Mesh 691 vertices / 1,206 triangles (bent main 27x19, thin occluder,
separated small = stress component 2, translated (+0.024,-0.015) in the
image mesh only). Atlas 468x468, texelsPerUnit 68, coverage 0.520, max
distortion 0.160, 4 charts, 23 seam edges / 24 seam vertices. Mask hash
`a5ac765a5def…` (recomputed equal at freeze, preflight and external).
Interior denominators per held view: 3641/3446/3634 (band 549/530/512;
component-2 hits 155/59/85 — the stress plate's pixels are inside these
pooled denominators). Bake views 7 (closeup for the level>=1 and border
controls), held views 3, IDs disjoint; held cameras excluded from every
bake, export source list and depth map.

Selected GLBs (`results/run-<kernel>/`):

| variant | bytes | SHA-256 |
|---|---|---|
| sine prod bilinear | 152,276 | `397304bfc750d7d43168dae120e3ed185747e439b42dfc8900e3aff3bdce8551` |
| sine prod CR control | 148,292 | `75869edf8c6714663da593454a479e57763cfccba1c84cf2a73fb77c468dcdfd` |
| sine prod guarded | 147,960 | `550a03f2d73b79da6ff4493358232dfbdc915453b42996baf77279dc2726c872` |
| smooth prod guarded | 112,996 | `8338765196aedf835049d68e61ff8dc542ea2d354a8dd95fb7f9ce3a50f8d91b` |
| fine prod guarded | 262,388 | `ffb354b6f6cfac96c8dd5436412175540f44e78bb0043b2a5b374715aa1b6e09` |
| edge prod guarded | 66,396 | `1bf5a704aaf560cc35bc19c47a168980a0df472c3b7b6b70754c58b4428b9ad1` |
| sine ideal (all kernels) | 136,316 | `820fa266d15dba9df176dc7d05ca5d48310ce006e8df1e055cb31b71602078c5` |

Compliance: new files only `tools/w79_probe.cpp`, `tools/w79_evaluate.py`,
`tools/w79_freeze.py`, `tools/w79_gen_overlay.py`, the preregistration and
this report; no production/source edits by W79; all TEMP/builds/evidence
under `D:/ARCMesh/W79-prospective-20261212/`, `D:/ARCMesh/W79-dev1-20261212/`
and `D:/ARCMesh/W79-dev2-20261212/` (retained); nothing deleted; no
installs/downloads/commits/pushes; CPU only; no reconstruction; no
real/closed/reserved/W5/blind or W72/W76/W77/W78 fixture inputs.
Overlays: 3 hunks each, generated from the frozen production `bake.cpp`
(SHA-256 bound at freeze; diffs in `overlay/`).

## Dev rehearsals (disjoint, harness defects only)

dev1: duplicate closing brace from the parameter-table span replacement
(syntax, fixed); JSON segment emitted inside `patterns` instead of at
root (nesting fixed); disagreement counts wrongly frozen as gated
(removed, reported — see preregistration record). dev2 (fixed): sanity
PASS, diagnostic PASS 44/44, W72 37/40 per kernel, finalize 668/668.
No fixture parameter, kernel semantic or threshold changed after dev1;
no prospective parameter was measured before the prospective freeze from
anything but the frozen prospective geometry (atlas/seams/Nyquist).

## Limitations

Front-hemisphere plates only; synthetic evidence only — nothing about
real captures follows. The two-sided 2% tap test is a frozen design
choice (production visibility is one-sided; two-sided is what rejects
farther covered-background taps, and 44.4% of level-0 reads fall back,
including steep-slope taps — the measured cost of the guard on this
scene). The stress component's pixels sit inside the pooled
interior/band denominators above; per-component MAE is not serialised by
the frozen outputs (the probe computes it internally but does not emit
it — a wording deviation from the preregistration, noted here), so the
stress effect is bounded only through those pooled deltas (≤0.06 dB).
No-depth and bad-depth taps cannot occur in a real production bake
(depth maps are always present and raster-valid); those categories are
proven by synthetic controls and the null-depth replication control, not
by a null-depth bake (which would also change visibility). Integrated
source control integrates over a 3x3 tangent-plane footprint grid, not
full sub-ray integration (as W77/W78).

## Next step (one, evidence-based)

Parent-owned production integration of the **guarded** sampler only:
land `sampleGuardedCatmullRom` semantics in the production bake exactly
as frozen here (two-sided 0.02 production-margin tap test over the
`View::finalise` depth map, exact bilinear fallback, level>0 untouched),
then re-qualify under a separate frozen real-capture protocol before any
release claim. Do not integrate the unconditional CR control: it failed
the retained -0.50 dB band bound again prospectively (smooth) and on dev
(edge).

## Files and verification

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w79_probe.cpp` | 132,866 | `c770cd4a33985cceef10a2ef62e61a28a19ba5ffd27c3f23f0b7ecd434d9ed7b` |
| `tools/w79_evaluate.py` | 110,966 | `ab3cb72bfc0372819fb065145cf250c14ad540e473e401b4e0c96210633be3fb` |
| `tools/w79_freeze.py` | 5,574 | `0494acfbf57cf176646d0db3ccd4bcd7898e5907fbcb20e650fe0a2e7877fb08` |
| `tools/w79_gen_overlay.py` | 13,316 | `e1898ee69379403b1867b2c680fb8f4daabf585d7af7a6a3c5690ba9eddb0f26` |
| `Docs/07_validation/w79_preregistration.md` | 19,053 | `aade78ae1ad14e996bc141c51fa3261a8dd1c8750f7129f73691c544311f311d` |
| `Docs/07_validation/w79_evaluation.md` | (this report) | — |

All new tool/doc files LF (0 CR bytes, verified). Results under
`D:/ARCMesh/W79-prospective-20261212/results/` with LF `SHA256SUMS`
(668 entries, file SHA-256
`d37c277f7917a7530ce234d2c757630f0e63c9b05d5bd0959abdc384581cf5bf`;
`sha256sum -c` rc 0, 668/668 OK after finalize; summary SHA-256
`e5af2e78b0a5bc6ed4283019a6f28f248203ce6ecf2a3a5fd6179a4aee7e8e66`).
Mask hash `a5ac765a5def28a864b036537ca59c1b6ea0952ede866e766a38f55ccc1b9aa5`.
Dev roots `W79-dev1-20261212`/`W79-dev2-20261212` retained; nothing deleted.

## Commands and timings

Every non-trivial shell command was wall-timed (stage launches recorded
in `STAGES.jsonl`/`summary.json`). Prospective stage launches:
**160.279 s total** (7 launches: builds bil/cr/guard 33.022/32.540/33.322 s,
probes 13.028/13.732/14.597 s, external 20.038 s); slowest single launch
`build:w79_probe_guard` **33.322 s**. Pre-freeze geometry build 33.786 s;
freeze+preflight ~5.5 s combined; finalize+verify ~10 s. Dev chains:
dev1 builds 30.9 s (failed raw) + 33.5 s (raw) + 99.4 s (three builds),
probes 17.2 s, external 10.8 s; dev2 builds 33.2 + 99.3 s, probes 17.1 s,
external 10.8 s, finalize 2.3 s.

```text
python tools/w79_gen_overlay.py --bake src/geometry/bake.cpp --out-cr <root>/overlay/bake_cr.cpp --out-guard <root>/overlay/bake_guard.cpp
python tools/w79_evaluate.py --root ... --stage build-probe-raw
<root>/build-probe-raw/w79_probe_bil.exe --config prospective --geometry-only --outdir <root>/geometry
sha256sum tools/w79_probe.cpp > <root>/geometry/probe_source.sha256
python tools/w79_freeze.py --root <root> --probe-config prospective
python tools/w79_evaluate.py --root ... --stage preflight
python tools/w79_evaluate.py --root ... --stage build-probe
python tools/w79_evaluate.py --root ... --stage run-probe
python tools/w79_evaluate.py --root ... --stage external
python tools/w79_evaluate.py --root ... --stage finalize
sha256sum -c SHA256SUMS           (in results)   rc 0, 668 OK
```
