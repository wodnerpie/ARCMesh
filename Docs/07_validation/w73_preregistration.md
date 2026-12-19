# W73 preregistration (FROZEN before prospective retained analysis)

CPU-only evaluation diagnostic discriminating why the W72 retained synthetic
captures score ~15 dB texture-only holdout PSNR (ordinary 14.98 dB, thin-gap
15.32 dB vs the frozen W70 30 dB gate) despite exact plumbing. No pose error
is inferred without discrimination. This file is written and hash-bound by
`tools/w73_freeze.py` into `D:/ARCMesh/W73-diag-20261212/PREREGISTRATION.json`
before any retained RGB scoring. No held-out image is opened at any point;
no new bake is run on retained inputs; no W72 held-out rescoring.

## Compliance (frozen)

- Fresh files only: `tools/w73_*`, this file and
  `Docs/07_validation/w73_evaluation.md`; all storage, synthetic bundles and
  results under new `D:/ARCMesh/W73-diag-20261212/` (`work/tmp` is `TEMP`/`TMP`;
  evaluator launches run with cwd = W73 root). No edits to prior files,
  `AGENTS.md` or production sources; nothing deleted (including temp/test
  evidence); no commits/pushes/installs/downloads; no GPU work; no
  reconstruction; no real/closed/reserved/W5/blind inputs; no background
  shells; no subagents; no direct user questions. Every non-trivial shell
  command is wall-timed; slowest and total are reported.
- Single prospective run after freeze (`tools/w73_evaluate.py`): fail-closed
  hash preflight with zero launches, then parity/unit tests, fresh synthetic
  cases, then both retained captures. No parameter sweep, no tuning or retry
  after freeze. A harness failure aborts and is reported as-is.

## Allowlist (only these retained inputs are opened)

- Bake-only RGBs: W29 control images excluding the six held-out names
  (ordinary `view-005/013/021.png`, thin-gap `view-006/017/027.png`):
  ordinary 21 views, thin-gap 29 views, 512x512 PNG.
- Native solved camera records: W29 `native/align/cameras.txt` + `images.txt`
  per capture (one RADIAL camera each: ordinary f=409.531808, raw cx=cy=256,
  k1=0.0239250, k2=0; thin-gap f=460.577086, raw cx=cy=256, k1=0.0203754).
- W66 verified candidate PLYs: ordinary `whole512_cand.ply`
  (SHA-256 `617cf2fa...`, 14,795 V / 28,246 F, signed volume -0.816125,
  inward winding) and thin-gap `whole512_cand.ply` (`abdf296e...`,
  75,959 V / 142,583 F, signed volume +0.722455, outward) — expected hashes
  re-verified in preflight against the W72 report values.
- W72 published GLBs only: ordinary `ordinary.glb` (`d69671df...`) and
  thin-gap `thin-gap.glb` (`32af5e02...`), expected hashes re-verified.

No reference geometry, calibration files, masks, `points3D.txt`, dense
`model.json`, audits, frames lists or other captures are read by the W73
tools. Bake membership = model image names minus the six frozen held-out
names above (intersected with the images directory listing at freeze time).

## Production conventions (replicated, with parity tests)

- Camera/projection (`src/geometry/camera.cpp`): Brown-Conrady distortion on
  normalised coordinates; `project`/`unproject` exact inverses via 20-step
  Newton undistortion; production pixel centres are integer coordinates,
  inclusive extent `[0, W-1] x [0, H-1]`.
- COLMAP conversion (`src/colmap/model.cpp`): `cx_prod = cx_colmap - 0.5`,
  `RADIAL (f, cx, cy, k1, k2)` -> prod `fx=fy=f, k1, k2`, tangential zero;
  quaternion `(qw,qx,qy,qz)` via the production matrix.
- Bake sampling (`src/geometry/bake.cpp` `sampleBilinear`): bilinear on
  pixel-centre coordinates, clamped domain with 1e-4 edge epsilon. Disclosed
  simplification: W73 direct sampling uses pyramid level 0 only (production
  bake selects a footprint level); constant across compared paths.
  Bake visibility defaults (`bake.h`): `minIncidenceCos=0.15`,
  `occlusionMarginRelative=0.02`, `occlusionMarginPixels=1.5`.
- Raster (`src/geometry/raster.cpp`): pixel centres tested in undistorted
  pinhole space at prod coordinate `(x+0.5, y+0.5)` ("raster centre"),
  backface cull keeps signed screen area `< 0` (v downwards),
  perspective-correct interpolation, depth = winning camera-z. The bake
  centre is `(x, y)`. The +0.5 centre difference is a measured variable.
- Atlas (`raster.cpp` `sampleAtlas`, `texture.h`): texel centre
  `((x+0.5)/W, (y+0.5)/H)`, v downwards; GLB PNG rows are texture rows
  top-to-bottom (`glb.cpp` `encodePngRgb` on row-major texture), matching
  glTF (0,0) top-left. W73 samples the exported PNG with `x = u*W - 0.5`.
- Colour: encoded sRGB floats (byte/255) on both sides. Production bake is
  linear-light; sRGB bilinear is identical for identity sampling and
  constant across paths (disclosed). Errors are per-channel RGB MAE/PSNR
  and encoded-luminance MAE — diagnostic quantities, not W72 metrics.
- Near-plane-straddling triangles and edge pixels are excluded from the
  interior set; the top-left fill rule cannot affect interior samples
  (barycentric margin) and is not replicated. Winding orientation sign per
  capture comes from the PLY signed volume (ordinary inward, thin-gap
  outward); geometric outward face normals flip accordingly. Production
  bake incidence uses interpolated PLY vertex normals as stored (ordinary
  normals follow its inward winding).

Analytic parity (`tools/w73_test.py`, `w73_diag.py parity`, run in the
prospective run): project/unproject round-trip, distortion inversion,
COLMAP conversion, planted 1 px shift recovery, planted depth error,
bilinear-at-integer exactness, atlas texel-centre sampling, rasterizer vs
analytic sphere hits, centre-shift hit movement.

## Comparisons on deterministic interior visible pixels

Sampling (frozen): stride-4 grid offset 2 px (128x128 candidates per
512x512 view). Interior = geometric nearest hit (no cull) at the bake centre
with every screen barycentric coordinate >= 0.10, all four stride neighbours
hit in the same vertex component with depth within 2% and face-normal dot
>= 0.94. Denominators below are counts on this set (or stated subsets);
identity/direct/exported are compared on matched subsets where stated.

1. Identity self-projection: hit world point projected into its own view,
   bilinear-sampled from the same image vs the target pixel (plumbing check;
   exact by construction, not evidence of pose correctness).
2. Direct source->other reprojection through the PLY mesh (no atlas): for
   each target, the 4 nearest other bake views by centre-direction angle
   about the mesh centroid (ties by name), plus identity. Source projection
   must clear a 4 px margin and pass geometric occlusion (source-view
   nearest depth at the rounded pixel +-1 px cross, farthest; occluded if
   sample depth > farthest x 1.02). Pooled "direct" uses all geometrically
   usable pairs; "direct_bakevis" further requires production incidence
   (interpolated vertex normal vs source camera) >= 0.15.
3. Exported texture sampling from the W72 GLBs: rasterise GLB positions/UVs
   from the target view and bilinear-sample the PNG atlas. Primary
   `exported_prod` = production raster semantics (centre +0.5, cull on);
   variants `exported_culloff` (+0.5, cull off) and `exported_centre0`
   (bake centre 0, cull on) isolate culling and centre effects.
   Same-surface fraction = exported hit depth within 0.5% of the PLY
   geometric hit depth (GLB triangle order differs from PLY order).

Stratification (matched denominators per stratum): source gradient magnitude
(at rounded source pixel; bins 0.01/0.03/0.08), footprint
`sqrt(source/target triangle screen-area ratio)` (bins 0.5/1/2), geometric
incidence in source and target (bins 0.15/0.4/0.7), source radius from
principal point (100/180 px), component (largest/second/other), per-view,
per-pair baseline angle, and W72 texel densities (ordinary 88.82,
thin-gap 218.28 texels/unit) as reported context. All strata present in the
output JSONs are reported with counts; no stratum is dropped silently.

## Offset evidence (fixed patches, CV, controls; nothing applied)

Direct pairs: 32 px patches (8x8 grid samples) with >= 12 usable samples;
integer source-space offsets in [-3,3]^2 minimising patch MAE. Split-half
cross-validation by patch order parity: median offset of half A applied to
half B (and vice versa) vs zero offset; matched-magnitude random offsets
(frozen RNG seed 73001) and shuffled offsets as controls. Samples shifted
outside the source image count at their zero-offset error (offsets never
invent pixels; no correction is applied to any retained product or score —
CV numbers are evidence only). Exported sampling: centre-delta search over
{-1,-0.5,0,0.5,1}^2 in target space with the same patch/CV design
(production delta is (+0.5,+0.5), bake centre (0,0)).

## Fresh synthetic roundtrips (same code paths)

Generator `tools/w73_make_synthetic.py` (prospective seed 73123, hash cells
18/unit, 512x512, 12 views, RADIAL k1=0.02): two-component UV spheres with a
known continuous world-space albedo (smooth RGB field + deterministic 3D
hash cells), ray-cast at bake centres, analytic-atlas GLB. Cases run through
the identical evaluator: `exact` (true mesh/cameras), `pose` (per-view
deterministic pose residuals: rotation amplitudes
(0.0012,-0.0009,0.0006) rad and translation (0.002,-0.0015,0.003) units
scaled by frozen trig functions of view index, ~1 px), `mesh` (vertices
displaced along normals by `0.006*sin(4x+3y)*cos(3z-1)+0.003`). The raster
centre effect is read from exact-case exported variants. Dev rehearsal used
a different seed/cell frequency on synthetic only to debug the harness
(defects fixed in `tools/w73_*` only: quaternion inverse branches, barycentric
sign, sampler tuple, patch geometry; this file binds the final tools).

## Hypotheses (ranked, falsifiable) and frozen decision rules

- H1 Sampling/aliasing only: exact-synthetic direct MAE in matched
  gradient/footprint bins matches retained direct MAE (ratio in [0.67, 1.5]
  over >= 80% of retained samples) and retained offsets are incoherent.
- H2 Coherent pose misregistration: per-pair source offsets are consistent
  across split halves (median agreement <= 1.0 px), CV offset cuts held-out
  patch MAE >= 15% and beats matched random offsets by >= 10 points, in
  >= 50% of pairs with >= 8 patches.
- H3 Mesh geometry error: as H2 but offsets vary within pairs with
  depth/normal (patch dispersion high, baseline correlation weak); direct
  error persists at small baselines. Pose vs mesh separability is reported
  from patch dispersion + baseline dependence; if synthetic pose/mesh cases
  do not separate on those statistics, identifiability is declared limited.
- H4 Atlas/export bottleneck: on matched pixels, exported MAE >= 1.5x direct
  MAE while direct MAE itself is low.
- H5 Raster centre convention: exported centre0 -> +0.5 MAE grows >= 25% on
  retained and the same-direction growth >= 25% reproduces on synthetic
  exact (planted +0.5).
- H6 Analytic/distortion convention error: identity fails systematically
  with image radius (parity checks gate this; identity MAE > 0.004 on
  synthetic exact invalidates the diagnostic).

Flags are computed by `tools/w73_evaluate.py` exactly as above
(`sampling_sufficient`, coherent fraction, `atlas_bottleneck`,
`centre_material`) and reported per capture with denominators, effect sizes
and controls. Flags are diagnostic conclusions, not product gates.

## Limitations (predeclared)

Bake-view self-inclusion: retained mesh and cameras were reconstructed from
these same bake RGBs, so direct consistency is optimistic relative to any
held-out view and cannot bound absolute pose error. No ground-truth geometry
or poses exist for retained captures; "pose vs mesh" attribution is therefore
limited to the synthetic-calibrated signatures above. Level-0 sRGB sampling
differs from production linear pyramid bake. Exported sampling reads the
GLB PNG (8-bit sRGB) rather than the linear float texture, including its
black neither-texel export.

## Commands (frozen)

```text
python tools/w73_test.py
python tools/w73_diag.py parity --out <results>/parity.json
python tools/w73_make_synthetic.py --out <root>/synth-prospective --seed 73123 --cells-per-unit 18 --size 512
python tools/w73_diag.py synthetic --ply ... --glb ... --model ... --images ... --capture synth-{exact,pose,mesh} --out ...
python tools/w73_diag.py retained --capture ordinary|thin-gap --ply ... --glb ... --model ... --images ... --out ...
python tools/w73_evaluate.py --root <W73 root> --out-root <results> [--preflight-only]
python tools/w73_freeze.py --root <W73 root>   (before preflight/prospective only)
```
