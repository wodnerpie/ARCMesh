# W76 preregistration (FROZEN before the single prospective measurement)

Paired native-CPU GLB quality evaluation of the W75 integer pixel-centre
fix on fresh disjoint synthetic textured 3D surfaces. W75 confirmed the
rasterizer on analytic ray/depth fixtures and on a *fixed analytic bake*
scored through both rasterizers; it did not show whether the exported
GLB texture itself changes. W76 answers exactly that, through the real
production seam and an independent external GLB renderer.

Arms (otherwise identical native CPU code, same mesh, same fixed
production atlas, same RGB views):

- `base`: preserved pre-fix `src/geometry/raster.cpp` from
  `D:/ARCMesh/W75-pixelcentre-20261212/preserved/src/geometry/raster.cpp`
  (SHA-256 `f4670cc8d62aa0e64b8550393ae9aae94ec216594a8bc62ee014ffadd24fc041`,
  verified at freeze and at preflight);
- `prod`: current production `src/geometry/raster.cpp`.

Path per arm: `renderUntextured` mesh depth (the `View::finalise` seam,
`src/app/surface_stage.cpp:103-110`, mirrored line-for-line in the probe)
-> `bakeTexture` (production `BakeOptions` defaults, gutter dilation 4)
-> actual `src/app/surface_export.cpp` `exportGlbChecked` with
`exportPolicy="preserve"` -> native `validateGlb`. No other production
file differs between arms; no production file is edited by W76.

## Compliance (frozen)

- New files only: `tools/w76_probe.cpp`, `tools/w76_evaluate.py`,
  `tools/w76_freeze.py`, this preregistration and
  `Docs/07_validation/w76_evaluation.md`.
- All TEMP/TMP, objects, builds and evidence under fresh roots
  `D:/ARCMesh/W76-pairedglb-20261212/` (prospective) and
  `D:/ARCMesh/W76-dev*/` (dev rehearsals, retained).
- No edits to prior tools, production sources or `AGENTS.md`; nothing
  deleted (including temp/test evidence); no installs/downloads,
  commits or pushes; no GPU; no reconstruction; no real, closed,
  reserved, W5 or blind inputs; no W72 retained capture inputs (the W72
  *gates* are reused as thresholds only, reported separately below).
- No background shells, subagents or user questions. Every non-trivial
  shell command is wall-timed; slowest and total are reported.
- Dev fixtures are disjoint from prospective fixtures (separate
  parameter tables in the probe). The prospective suite runs once after
  the freeze (`w76_freeze.py` binds tool/production/preregistration
  hashes, thresholds, denominators and commands); preflight rejects any
  mismatch with zero launches; stages refuse to rerun; no tuning or
  retry after freeze.

## Hypotheses (frozen)

- **H1 score-only.** If the exported GLB texture is identical between
  arms, the external (arm-independent) scores must be identical, while
  the fixed-texture native cross-evaluation (one analytic-depth bake
  rendered through both native rasterizers) still moves. That split is
  a pure metric/rasterizer shift, not a texture improvement.
- **H2 visibility.** Raster-depth differences can only change the bake
  through the depth-map occlusion test (the BVH mesh-ray test in
  `bakeTexture` is arm-independent). Near the thin occluder's boundary
  the shifted base depth samples may reject/accept different texels,
  which would show as `ownVsAnalytic` texture differences (raster-depth
  bake vs analytic-depth bake) and occlusion-band error differences in
  the exported GLBs. The production arm's depth is the analytic
  integer-centre depth, so its own-vs-analytic difference is predicted
  to be zero and no worse than base.
- **H3 fine persistence.** Fine-frequency content stays
  sampling/aliasing-limited in the exported GLB regardless of the
  centre fix: external fine PSNR remains far below smooth, and the
  native fixed-texture fine gain does not close that gap.

## Scene and views (frozen parameters)

Mesh (probe-built, deterministic): three separated components, all
front-facing plates with analytic normals `(dz/dx, dz/dy, -1)`:

- `main`: subdivided curved plate (`z` quadratic + sinusoidal wave);
- `thin_occluder`: narrow tilted bar in front of main (opposite /
  inverted albedo, so a leak against the contrasting background behind
  it is measurable);
- `separated_small`: small plate separated from main by a gap.

Prospective: main 22x15 cells over x[-2.2,2.2] y[-1.5,1.5]
(z0 0.55, curve 0.34, wave 0.18 sin(1.3x)cos(0.9y)); occluder 2x18 over
x[-0.10,0.10] y[-1.75,1.75] at z=-0.95+0.22y+0.10x; small 7x7 over
x[2.48,3.02] y[-0.38,0.38]. Atlas: production `buildAtlasCompact`,
target 512, gutter 4, fixed texelsPerUnit 85 (fixed density is what
makes the atlas genuinely shared: a depth-derived density could differ
between arms; 85 is the `--texels-per-unit` production path).

Dev (disjoint): main 16x11 over x[-1.9,1.9] y[-1.3,1.3] (z0 0.45, curve
0.25, wave 0.14 sin(1.7x+..)cos(1.1y)); occluder 2x14 over x[0.28,0.44]
at z=-0.75+0.18y-0.08x; small 6x6 at x[-2.75,-2.25] y[0.55,1.05]; atlas
target 384, texelsPerUnit 62; smooth freqScale 0.72 (vs 1.0), fine
15/12.5 cells/unit (vs 23/19).

Cameras: 6 bake views with non-identity look-at poses (front hemisphere,
varied azimuth/elevation, two radial-distortion models prospective:
k1=-0.08 and +0.06) and 3 held-out views (one radial). Held-out views
are excluded from every bake, from the export source ids and from any
depth map; they are used only by the downstream evaluation (native
cross-evaluation and external truth rendering). RGB for bake views and
truth for held views are generated by the probe's independent
integer-centre analytic ray caster (own Newton undistortion with
residual < 1e-9, own Moller-Trumbore over the mesh) at integer pixel
centres; the analytic ray caster is the only source of RGB/truth and is
identical in both arms. Fields: smooth RGB sinusoids in world (x,y,z),
fine 3D cell-hash (per-channel offsets); occluder component inverted
(`1 - field`). Prospective held-out sizes 128x96, 124x92, 136x98; dev
108x82, 104x80, 114x84 (denominators frozen in the evaluator config).

## Masks and metrics (frozen definitions)

External renderer (evaluator, one shared NumPy implementation for both
GLBs): strict GLB parse, accessor decode, self-contained PNG decode
(zlib + all five filters), integer-centre ray cast (own Newton
undistortion) against the GLB's own triangles, barycentric UV, bilinear
sampling of the packed PNG in sRGB space. Component per pixel comes
from the GLB triangle welded (exact float32 position tuples) back to
the probe mesh triangle's component.

- Matched denominator (primary): pixels hit by BOTH arms' ray casts
  with the same component. Truth colour is the analytic field at the
  base-arm hit world, converted linear->sRGB.
- Interior: matched pixels whose 4-neighbours are all matched with the
  same component. Occlusion band: matched pixels with any neighbour
  missing, of another component, out of bounds, or with camera-z depth
  differing by >5%. Component masks: matched pixels of each component.
- PSNR: pooled MSE over sRGB luminance (Rec.709 weights on sRGB values,
  L=1). SSIM: single global window over the pooled interior luminance
  samples (production convention). MAE: mean absolute error over
  interior pixels, averaged over channels, in sRGB space. External
  holes: interior pixels whose nearest PNG texel (floor(x+0.5)
  convention) is pure black.
- Native cross-evaluation (probe): `renderTextured` of the fixed
  analytic-depth texture and of each arm's own raster-depth texture
  from the held views, scored against the same analytic truth on the
  probe's eroded interior (PSNR sRGB luminance, MAE linear). Pooled
  across held views by matched-pixel-weighted MSE.
- Texture identity: FNV hash over float bits + valid/gutter flags
  (probe), packed-PNG SHA-256 and GLB SHA-256 (evaluator), byte counts.

Verification of both GLBs (external): welded topology multiset equals
the probe mesh and is equal between arms; directed winding agreement
against the probe mesh; UV range in [0,1]; PNG dimensions equal the
atlas; material has exactly the base-colour texture at index 0 with
TEXCOORD_0 present; unit normals; native `validateGlb` ok (probe).

## Gates (frozen)

Sanity/discrimination (evidence validity): atlas hash and mesh counts
equal across arms; bake/held ids disjoint; field formula in the
evaluator reproduces the probe's exported truth samples to <=1e-6;
production depth vs analytic oracle `maxRelBothCovered <= 1e-5` per
arm-pooled; base depth exceeds that by >100x on the same fixtures;
GLB topology/material/PNG/UV checks pass; geometry equal across arms.

Directional (hypotheses; thresholds from the dev rehearsal mechanism,
not from any prospective data):

- H1: if a pattern's packed PNGs are identical, external interior/all/
  band PSNR and MAE and hole counts are *exactly* equal between arms.
  Native fixed-texture pooled gain (prod-base): smooth >= +1.0 dB,
  fine >= -0.05 dB.
- H2: production own-vs-analytic texture difference is zero valid-texel
  and zero exact-RGB-channel differences (both patterns), no worse
  than base; external occlusion-band MAE for prod <= base (+1e-12).
  `BakeStats` rejection counters and the per-reason
  `testVisibility` diagnostic (arm depth vs analytic depth, with the
  BVH context) are reported regardless of outcome.
- H3: external prod fine interior PSNR <= smooth - 5 dB, and native
  fixed-texture prod fine PSNR <= smooth - 5 dB.

W72 absolute gates (retained separately, prod arm, from
`w72_real_pipeline_handoff.md`): coverage-of-triangle-texels >= 0.99
(production `evaluateTexture`), leaked texels == 0, sharpness >= 0.80,
seam mean <= 0.08, distortion (metrics and atlas) <= 0.25, external
interior PSNR >= 30 dB, SSIM >= 0.95, MAE <= 0.03, holes == 0 (per
pattern), winding agreement >= 0.999. These are reported as their own
verdict; failure here does not change the directional verdict and vice
versa. No promotion or release claim follows from either verdict.

## Commands (frozen)

```text
python tools/w76_freeze.py --root D:/ARCMesh/W76-pairedglb-20261212
python tools/w76_evaluate.py --root ... --stage preflight
python tools/w76_evaluate.py --root ... --stage build-probes
python tools/w76_evaluate.py --root ... --stage run-probes
python tools/w76_evaluate.py --root ... --stage external
python tools/w76_evaluate.py --root ... --stage finalize
```

Builds: MSVC `cl` via `vcvars64.bat`, `/nologo /std:c++20 /EHsc /O2
/MD /fp:precise`, response files and objects under the W76 root, fresh
TEMP per launch; base arm swaps in the preserved raster.cpp only.
Dev rehearsal uses the same stages with `--probe-config dev` under a
separate `D:/ARCMesh/W76-dev*/` root before the freeze.
