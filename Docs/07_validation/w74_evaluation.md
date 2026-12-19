# W74 isolated pixel-convention A/B: integer centres win analytically

Baseline production raster (`PixelCentres` at `x + 0.5`) versus a generated
candidate identical except for integer camera-space ray centres, on
independent analytic rays only (fresh synthetic fixtures; no W72 retained
image opened, no W72 score recomputed). Protocol frozen in
`Docs/07_validation/w74_preregistration.md` (SHA-256
`089434d14efe5ddafe00a3a1bfaf981503196fd7d15f9dd80d49f1f5c8734c21`), bound in
`D:/ARCMesh/W74-pixel-20261212/PREREGISTRATION.json` (SHA-256
`83df4b4ede6196bd75cce2015fb769d336b96fc2b52a642f677addd673f80c7a`, 30 files)
before the single prospective pass. Verdict serialized in
`results/summary.json`: **RECOMMEND_FIX**, no gate reasons.

**The candidate is analytically exact and the baseline is shifted by
half a pixel on every ray.** Candidate interior UV error ≤ 3e-8 and depth
relative error ≤ 6e-8 in every scene (pinhole, non-square off-axis,
resized x0.5/x2, distorted, COLMAP-reloaded), with zero arm-only and zero
analytic-only coverage pixels. Baseline UV max error is 0.03–0.11,
depth relative error 0.5–2.5%, world MAE 0.05–0.23 units. Held-out
texture on a fixed bake improves on the eroded interior by +18.5/+18.2 dB
(smooth) and +0.25/+0.30 dB (fine) with strictly lower RGB MAE; the bake
depth/visibility path contributes nothing measurable on these fixtures
(separated 2x2, below), so the gain is a render-centre effect, not a
bake change mistaken for a better GLB.

Compliance: new files only (`tools/w74_*`, this report, preregistration);
no prior/production file edited (the worktree already carried unrelated
uncommitted changes before W74, e.g. the nonrepeating-texture block in
`raster.cpp`; hashes bind the worktree state at freeze); nothing deleted;
no commits/pushes/installs/downloads; CPU only (MSVC `cl`, no SYCL/GPU);
no reconstruction; no real/closed/reserved inputs; no background shells,
subagents or user questions. All storage under
`D:/ARCMesh/W74-pixel-20261212/` (dev rehearsals in `devroot*/`, prospective
results in `results/`). The candidate differs from production
`raster.cpp` by exactly five lines (distorted X/Y centres, pinhole centre,
bounding-box early-out `width/height -> width-1/height-1`,
`syntheticViewImage` unproject) plus a banner; atlas texel centres and
the top-left rule are unchanged (`gen/candidate.diff.log`, candidate
SHA-256 `c56fe51c947013ae12dc56f1c9f6ff363e7be66e63fc0db7f91b0a4acd4b951d`).

## Analytic ray agreement (independent oracle, integer centres)

Oracle: probe-local Brown-Conrady forward/Newton inverse (residual
≤ 9e-16), Moller-Trumbore traversal, closed-form plane self-check
(≤ 9e-16). Denominators are preregistered pixel counts; UV over the
preregistered interior subset (barycentric ≥ 0.02, UV in [0.01, 0.99]).

| scene | arm | both / arm-only / analytic-only | UV max (interior) | depth max rel | world MAE |
|---|---|---|---|---|---|
| S1 slanted 64² | base | 306 / 27 / 26 | 5.58e-2 | 1.28e-2 | 0.114 |
| | cand | 332 / 0 / 0 | 2.94e-8 | 5.34e-8 | 0 |
| S1 untextured | base | 306 / 27 / 26 | — | 1.28e-2 | 0.114 |
| | cand | 332 / 0 / 0 | — | 5.34e-8 | 0 |
| S2 nonsquare 96×64 off-axis | base | 1479 / 32 / 51 | 3.07e-2 | 5.06e-3 | 0.054 |
| | cand | 1530 / 0 / 0 | 2.98e-8 | 5.84e-8 | 0 |
| S3 resized x0.5 | base | 71 / 11 / 13 | 1.07e-1 | 2.50e-2 | 0.227 |
| | cand | 84 / 0 / 0 | 2.93e-8 | 5.22e-8 | 0 |
| S3 resized x2 | base | 1275 / 55 / 33 | 2.88e-2 | 6.49e-3 | 0.057 |
| | cand | 1308 / 0 / 0 | 2.97e-8 | 5.77e-8 | 0 |
| S4 distorted k1=-0.18 | base | 283 / 11 / 13 | 6.00e-2 | 1.43e-2 | 0.121 |
| | cand | 296 / 0 / 0 | 2.96e-8 | 5.90e-8 | 0 |
| S6 occlusion unit | base | 64 / 0 / 0 | — | 0 | 0.707 |
| | cand | 64 / 0 / 0 | — | 0 | 0 |

Textured and untextured arms share the shift (same `PixelCentres` core),
so the fix must cover both — the candidate does, by construction.
Zero-distortion control equals pinhole exactly in both arms (0 mismatches).
Shared edge (S5): 64/64 covered in both arms, order-reversal mismatches
0/0/0 in both arms (top-left rule holds at integer centres; 7 integer
centres lie on the diagonal). Occlusion (S6): deepest visible depth 1.0
in both arms (near quad wins); baseline world error 0.7071 is exactly
the (+0.5,+0.5) ray offset at unit focal/depth. Candidate world error is
0 by construction (arm ray = integer ray in the oracle); depth/UV carry
the raster-numeric proof (float32 depth/texel storage floor ~5e-8).

## Held-out texture (fixed bake primary; eroded matched mask)

Bake texture from production `bakeTexture` over independently ray-cast
integer-centre sources; held-out truth ray-cast at integer centres.
Primary endpoint: truth-eroded interior pixels covered by both arms
(smooth h0/h1 n=1704/1669; fine same). Per-arm masked metrics and
full-mask matched metrics are secondary (full-mask deltas: smooth
+0.34/+1.62 dB, fine +0.29/+0.44 dB — same sign, diluted by silhouette
edge texels contaminated by analytic miss-fill).

| pattern/view | base PSNR / MAE / SSIM | cand PSNR / MAE / SSIM | delta |
|---|---|---|---|
| smooth h0 | 36.81 / 0.01914 / 0.9853 | 55.35 / 0.00168 / 0.9998 | +18.54 dB |
| smooth h1 | 36.36 / 0.02004 / 0.9834 | 54.54 / 0.00173 / 0.9997 | +18.18 dB |
| fine h0 | 20.65 / 0.12014 / 0.2148 | 20.90 / 0.11149 / 0.2647 | +0.25 dB |
| fine h1 | 20.56 / 0.12176 / 0.2547 | 20.86 / 0.11329 / 0.2995 | +0.30 dB |

Holes (per-arm, fine h0): baseline 44 truth-only + 46 render-only pixels
per view; candidate 0/0. Smooth centre error was essentially all of the
baseline error; fine-pattern error remains aliasing-dominated (candidate
still only 20.9 dB) — the centre fix does not by itself reach high PSNR
on high-frequency content, consistent with W73's residual term.

## Bake / evaluate seam separation (2x2)

Fixed analytic-depth bake bytes are identical across arms (FNV equal,
smooth `17230567707383512958`, fine `6109650230803653449`). Baking with
per-arm raster depth maps (production `View::finalise` path:
`renderUntextured` depth -> `SweepPixel`) instead of analytic depth
changes 0 valid texels, 0.0 texel MAE, 0 occlusion rejections in both
patterns/arms on these fixtures: the 1.5 px occlusion slack absorbs the
half-pixel depth shift in the interior, and no silhouette texel flips.
Prod-path held-out deltas equal fixed-bake deltas exactly. Metric gains
above are therefore render-centre effects on a fixed texture; any GLB
change from the fix would come only through future bake depth maps at
production silhouettes (expected small, slack-bounded), not through the
bake sampler (already integer-centre). Production `evaluateTexture` on
the fixed texture: non-held-out fields (coverage, leakage 0, seam,
sharpness) identical across arms; probe pooled replication matches
production held-out PSNR/SSIM/MAE to ≤7e-15, confirming the probe metrics
and isolating the arm difference to the held-out render inside
`evaluateTexture` (which calls `renderTextured`).

## COLMAP roundtrip

Write RADIAL (f=412.75, raw cx=256, cy=192, k1=0.0235, k2=-0.0041) and
PINHOLE (fx=388.5, fy=401.25, raw cx=243.75, cy=180.25) models, reload via
production `loadColmapTextModel`: intrinsics error 0, pose error 3.3e-16
in both arms. Through the reloaded cameras the baseline UV max error is
6.8e-3/6.8e-3 (RADIAL/PINHOLE, 512×384) versus candidate 3.0e-8/3.0e-8 —
the roundtrip preserves the convention exactly; the rasteriser is the
sole outlier. Resized cameras (production `scaledIntrinsics`, S3) show
the same pattern, confirming the half-pixel resize map is correct for
integer centres and unchanged.

## Regression suites (actual repo tests, both arms, cleanup-disabled copies)

Built from generated copies disabling only cleanup calls (1 line in
`colmap/model_tests.cpp` `remove_all`; 0 in the five geometry suites),
run with cwd under the W74 root. Baseline: all six suites pass
(camera/raster/bake/atlas/glb/colmap). Candidate: camera, bake, atlas,
glb, colmap pass; raster fails as the single expected failure at
`testPerspectiveCorrectUv` depth assertion ("Depth on the tilted plane
must be the analytic camera z", actual 3.5556 vs expected 3.6571 at the
(+0.5) oracle sample), aborting the monolithic suite. Analytically
masked behind that abort (inventoried, not run — running them would
require editing the test main beyond cleanup disabling): perspective UV
colour, distorted-ray fixed point, hole-magenta count (all encode +0.5
oracles and are expected to fail unmodified); quad coverage, shared-edge
(passed before the abort), z-buffer, backface, quadrants, untextured
shading, metrics-on-bakes, psnrMasked, visibility accounting, synthetic
rig, gutter, distortion floor, real-pipeline (expected pass — constant
textures, loose thresholds, or self-consistent synthetic rig).
`testAnalyticJsonReportParses` skips without a full `arcmesh.exe` in both
arms. No test was modified; expected failures are the test oracles'
(+0.5) assumption, i.e. the fix's intended blast radius. A production fix
must update those oracles to integer centres (see recommendation).

## Cache / fingerprint consequences

`reconstruct` stage fingerprints (`bake:` digest+atlasConfig+scale,
`export:` ... `;v3`, `audit:` `;v1`) contain no raster-code version, and
the atlas cache key (mesh digest + record hash) is raster-independent.
After a production fix, resumed runs would therefore skip bake/export/
audit as fingerprint-identical and keep stale GLBs and `texture.json`
metrics. `calibrationVersion` must not change (cameras are unchanged).
The fix must bump the bake and export fingerprint tags (and audit if it
records held-out metrics). W74 itself is immune: fresh build/run dirs,
hash-bound generated candidate, single-shot stages.

## Recommendation (evidence-based, parent-owned production change)

1. Apply the candidate diff to `src/geometry/raster.cpp` (5 sites;
   candidate file at `gen/raster_candidate.cpp` is the exact patched
   source): integer centres in `PixelCentres` (pinhole identity +
   distorted undistortion lookup), bounding-box early-out `width-1`/
   `height-1`, `syntheticViewImage` unproject at `(x, y)`. Preserve
   atlas texel centres and the top-left rule byte-for-byte.
2. Update `tests/geometry/raster_tests.cpp` oracles to integer centres:
   perspective sample coordinates/depth, distorted fixed-point ray,
   hole-pixel count (recompute under integer centres; shared-edge setup
   count is raster-independent and stays). Expect bake/camera/atlas/glb/
   colmap suites unchanged.
3. Bump bake + export stage fingerprint tags in `reconstruct.cpp` so
   cached textures/GLBs/metrics invalidate; leave `calibrationVersion`.
4. Separately review synthetic-rig principal points (`cx = W/2` in
   `raster.cpp`/`synthetic.cpp`/`global_sfm.cpp` vs COLMAP-symmetric
   `(W-1)/2`): a definition choice, not changed here; after the fix
   `W/2` lands exactly on a pixel centre for even widths.
5. Re-run the W72 retained-synthetic held-out protocol once (parent
   owned) to measure the production gain; W74 predicts the smooth/
   low-frequency component improves materially (interior +18 dB here)
   while fine content stays aliasing-limited (~+0.3 dB). Do not tune
   poses/mesh/atlas before that single-variable check.

## Limitations

Held-out fixture is a single slanted quad (no self-occlusion beyond S6);
bake-depth effect is nil there by slack design and may be nonzero only
at production silhouettes. Analytic value functions are world-space
fields evaluated at exact hits (no sensor noise/PSF). Regression
coverage is the CPU geometry/colmap suites; full-binary app suites need
the SYCL build (out of scope, GPU forbidden) and are not exercised.
Dev rehearsal (disjoint parameters, `devroot*/`) fixed only harness
defects in `tools/w74_*` pre-freeze (SSIM denominator, interior UV
definition, COLMAP distortion fixture, eroded matched endpoint,
expected-failure substring, response-file quoting); no prospective
parameter changed after freeze, and the prospective pass ran once.

## Files and verification

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w74_probe.cpp` | 57,210 | `e105de40189d01a6ddde161d8bda5dddaf0b17e584fba2f41e050ed308562151` |
| `tools/w74_make_candidate.py` | 5,665 | `4cb079aa2cd9b69aee87f81896d30ae262d0313b3d27a0b2d78835dfc07b0b42` |
| `tools/w74_make_test_copies.py` | 3,853 | `974224f5797f707477445933cdc047ac9731bd03e91fb096a08c57d22dae7a52` |
| `tools/w74_freeze.py` | 1,406 | `9a03b6a6bd6113b87318757b21bb8d3097189ee045153f16b387347b7127f590` |
| `tools/w74_evaluate.py` | 32,794 | `9a193d410650ab27985fa52874a9e056a922786590c701fa7e29d114fdeee64b` |
| `Docs/07_validation/w74_preregistration.md` | 12,427 | `089434d14efe5ddafe00a3a1bfaf981503196fd7d15f9dd80d49f1f5c8734c21` |
| `Docs/07_validation/w74_evaluation.md` | (this report) | — |

All LF (0 CR bytes in tools/preregistration). Results under
`D:/ARCMesh/W74-pixel-20261212/results/` with LF `SHA256SUMS` (20 entries,
1,864 B, file SHA-256 `200fbc3af736eae9694d240451dc47cfe8e40efb1376337f0476d8fac968fe02`;
`sha256sum -c` rc 0, 20/20 OK re-verified after regenerating the sums once
for the finalize receipt appended after first generation — bookkeeping
only, no measurement repeated). Generated candidate:
`gen/raster_candidate.cpp` (33,799 B,
`c56fe51c947013ae12dc56f1c9f6ff363e7be66e63fc0db7f91b0a4acd4b951d`) with
`gen/candidate.diff.log`. Nothing was deleted; all dev roots retained.

## Commands and timings

Every non-trivial shell command was wall-timed (`time` + per-launch
receipts; short greps/listings/hash checks < 0.5 s untimed individually).
Prospective launch total **457.289 s**; slowest single launch
`build:base:bake_tests_base` **35.579 s**; slowest prospective shell
(stage build-regressions-base) 196.4 s real. All-roots (dev + prospective)
launch total 1792.8 s.

```text
python tools/w74_freeze.py --root D:/ARCMesh/W74-pixel-20261212        (0.199 s, 30 files)
python tools/w74_evaluate.py --stage preflight|gen|build-probes|run-probes|
  build-regressions-base|build-regressions-cand|run-regressions|finalize  (457.289 s launches)
sha256sum -c SHA256SUMS  (in results)                                   (rc 0, 20 OK)
```
