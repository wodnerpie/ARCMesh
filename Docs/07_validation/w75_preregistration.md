# W75 preregistration (FROZEN before the single prospective measurement)

Targeted production fix of the integer pixel-centre convention in
`src/geometry/raster.cpp`, per the W74 recommendation
(`Docs/07_validation/w74_evaluation.md`): every camera-space ray centre is the
integer pixel coordinate (camera.h:91-93, extent `[0, W-1] x [0, H-1]`),
while normalized atlas texel centres (`(x+0.5)/W`) and the top-left fill rule
are preserved byte-for-byte. The candidate/analytic evidence is W74's; this
run confirms the *production* implementation on fresh disjoint fixtures
before/after arms and freezes before the prospective pass. No claim about
any real GLB follows from these metrics alone.

## Compliance (frozen)

- Existing files edited, preserved byte-exact first under
  `D:/ARCMesh/W75-pixelcentre-20261212/preserved/` (hashes + pre-W75 diffs in
  `preserved/PRESERVED.json`): `src/geometry/raster.cpp`,
  `src/geometry/raster.h`, `src/app/reconstruct.cpp` (dirty unrelated WIP
  preserved; only the two fingerprint lines below are W75's),
  `tests/geometry/raster_tests.cpp`. Edits are minimal `patch`-style
  replacements; all four files remain CRLF with zero LF-only lines.
- New files only besides those edits: `tools/w75_probe.cpp`,
  `tools/w75_evaluate.py`, `tools/w75_freeze.py`, this preregistration and
  `Docs/07_validation/w75_evaluation.md`.
- All TEMP/TMP, objects, builds and run artifacts under the fresh root
  `D:/ARCMesh/W75-pixelcentre-20261212/` (a fresh TEMP subdir per build/run).
- No edits to prior `tools/w74_*`/evidence, `AGENTS.md` or unrelated files;
  nothing deleted (regression copies disable only the colmap `remove_all`
  cleanup so outputs are preserved); no commits/pushes/installs/downloads;
  no GPU workloads; no reconstruction; no real/closed/reserved/W5/blind
  inputs; no W72 retained images; no background shells, subagents or user
  questions. Every non-trivial shell command is wall-timed; slowest and
  total launches are reported in the evaluation.
- The actual Windows app (`arcmesh` target) was compiled and linked with the
  local oneAPI `icx-cl` 2026.1 toolchain (Ninja, RelWithDebInfo) under the
  W75 root *before* freeze, from the same production bytes this freeze
  binds; it was not executed. The evaluator's finalize re-checks the built
  exe's presence/hash and that all bound sources still hash to the freeze.

## Production change (scoped diff vs preserved)

`src/geometry/raster.cpp`:

1. `PixelCentres` pinhole identity: `(x + 0.5, y + 0.5)` -> `(x, y)`.
2. `PixelCentres` distorted lookup: `((x + 0.5 - cx)/fx, (y + 0.5 - cy)/fy)`
   -> `((x - cx)/fx, (y - cy)/fy)` before `undistortNormalized`.
3. Bounding box (see below): early-out and candidate pixel box derived from
   the measured finite centre range and centre-displacement ranges of the
   actual table, with a per-row tightening for distorted cameras. For a
   pinhole camera this reduces exactly to the integer extent
   `[0, W-1] x [0, H-1]` (the W74 candidate early-out) with zero offsets.
4. `syntheticViewImage` unproject: `(x + 0.5, y + 0.5)` -> `(x, y)`, matching
   the depth render's centres.

Unchanged in `raster.cpp`: `sampleAtlas` texel centres
(`x = u*W - 0.5`, `floor(value + 0.5)` clamp), the top-left edge rule, the
synthetic-rig principal point definition `cx = W/2` (a definition choice,
flagged separately in W74; not changed here), and all retained `+ 0.5`
markers that are not camera-space centres (rig golden-angle fraction).

`src/geometry/raster.h`: one comment sentence recording the integer-centre
convention and that only atlas texel centres keep the half-texel offset.

`src/app/reconstruct.cpp` fingerprints (detail below):
`bake:` gains `;pixelcentre=v2`; `export:` gains `;pixelcentre=v2` after the
retained `;v3` token.

## Bounding-box safety (distorted edge-of-frame)

A distorted pixel's pinhole-space centre `q` can lie outside
`[0, W-1] x [0, H-1]` and far from its pixel index (barrel edge rays beyond
the frame; pincushion edge rays well inside it). The pre-fix box tested
`minX <= width && maxX >= 0` and iterated pixel indices in
`[floor(minX), ceil(maxX)]` clamped to the image, which *already* clipped
such rays (a subpixel triangle wholly beyond `width` in pinhole space, or
whose only covering pixel index lay outside the clamped index box, was
never visited). The fix introduces no new clipping:

- Early-out: skip only when the triangle box does not intersect the measured
  finite centre range `[minCentre, maxCentre]` of the whole table.
- Candidate box: pixel `(x, y)` can hit only if `x` lies in the triangle box
  shifted by the measured displacement range `q - (x, y)` over all finite
  centres (globally for `y`, per-row for `x` when a row range exists; a row
  is also skipped when its centre-y range misses the box). This is a proven
  superset: `q in box` and displacement inside the measured range imply the
  pixel index is inside the shifted box.
- Quantified in tests/probe: barrel `k1=-0.35, f=64` edge pixel (63,31) has
  `q.x = 66.74` (displacement +3.74 px; converged-frame displacement range
  about +/-123 px because the fold region's far Newton branch is included in
  the measured range); pincushion `k1=+0.45, f=32` pixel (0,31) has
  `qx = 6.70` (displacement +6.70 px; range +/-9.44 px). Cost: distorted
  cameras pay a candidate box widened by their measured displacement
  (per-row tightening keeps centre rows tight); pinhole cameras pay nothing.

## Test-oracle updates (`tests/geometry/raster_tests.cpp`)

No assertion is dropped. Oracles move from `+0.5` to integer centres:
perspective samples `{30,31} {32,33} {28,32}` (depth/UV analytic at integer
rays), distorted fixed-point ray at `((x-cx)/fx, (y-cy)/fy)`, and the
shared-edge on-edge count. The shared-edge fixture's true shared diagonal
is `y = x` (triangles a-b-c / a-c-d share a-c; the old count used
`x + y = 8`, the anti-diagonal, which is not the shared edge): integer
centres `(0,0)..(7,7)` lie exactly on it (8 centres), so the setup is now
both meaningful and counted correctly. The hole-magenta count stays 16
nearest-texel-(0,0) pixels under integer centres (re-verified; assertions
unchanged). New regression tests (all independent analytic rays):
non-square 96x48 off-axis pinhole plus `scaledIntrinsics` x0.5/x2 children
(textured UV + depth + coverage-by-margin over every pixel); the two
edge-of-frame distorted subpixel triangles above; `syntheticViewImage`
albedo on integer rays of the tilted plane (away from checker boundaries).
Suite order/count: 24 tests. Dev evidence before freeze: updated suites are
red against the preserved raster (perspective depth actual-3.6571 vs
analytic-3.5556; distorted and non-square oracles fail) and green against
production.

## Fingerprint / resume inventory (exact invalidation)

Raster-dependent stage outputs in `src/app/reconstruct.cpp`:

- `bake:` **bumped** (`;pixelcentre=v2`). The bake stage's
  `surface_stage::View::finalise` builds each source view's mesh-depth map
  with `renderUntextured`, and `evaluateAtlas` writes held-out metrics into
  `texture.json` via `renderTextured`; both change under integer centres.
- `export:` **bumped** (`;v3;pixelcentre=v2`). The GLB writer itself uses no
  raster, but a cached GLB was necessarily baked from the pre-fix texture;
  the `;v3` token and `export_revision:3` are retained because
  `verifyExportPair` keys on `find(";v3")`. The pipeline's dependency
  cascade (a fresh dependency forces dependents to rerun) is a second,
  independent forcing path.
- `atlas:` `;record=v2` **unchanged**. The layout depends on the mesh and,
  when texels-per-unit is derived, on *sweep* depth artifacts
  (`readDepthSet`/`derivedTexelsPerUnit`), not on rasterised mesh depth;
  the per-invocation atlas cache key (mesh digest + record hash) is likewise
  raster-independent.
- `audit:` `;v1` **unchanged**. It records mesh-geometry numbers from
  `mesh.ply` only; no raster, no held-out metrics.
- Depth/calibration keys **unchanged**, including `calibrationVersion = 1`
  (cameras are defined in integer coordinates already; the raster was the
  outlier) and every sweep/refine/fuse/extract fingerprint.
- Texture-only (`arcmesh texture`) has no stage fingerprint or resume: it
  always recomputes, so no key exists to bump; its outputs change through
  the raster fix itself.

Resume consequence: a pre-W75 run resumed with the fixed binary reruns
`bake` (fingerprint mismatch), then `export` (fingerprint mismatch and
fresh-dependency cascade); `atlas`, `audit` and all geometry stages keep
their recorded artifacts. Verified in finalize by direct inspection of the
actual fingerprint strings and the pipeline cascade seam.

## Prospective fixtures (disjoint from W74 prospective and dev)

Probe (`tools/w75_probe.cpp`, `--config prospective`), oracle = independent
Brown-Conrady Newton (numeric Jacobian, residual < 1e-9) + closed-form
ray/plane on quad A(-2.2,-1.3,3.4) B(2.4,-1.5,5.1) D(-2.5,1.4,3.2):

- P1 pinhole slanted, 80x52, fx=44.5 fy=31.75 cx=33.25 cy=21.75 (4160 px);
- P2 resized x0.5 (40x26, 1040 px) and x2 (160x104, 16640 px) via production
  `scaledIntrinsics`;
- P3 distorted (same camera, k1=-0.14 k2=0.03 p1=0.0012 p2=-0.0008) plus a
  zero-coefficient control that must equal P1 exactly;
- P4 edge subpixel triangles: barrel k1=-0.30 f=56 pixel (71,27) of 72x56,
  pincushion k1=+0.38 f=36 pixel (0,27) (4032 px each);
- P5 shared edge 12x12 unit quad (144 px, 12 centres on the diagonal);
- P6 occlusion near/far slanted quads, 56x40 (2240 px);
- P7 `syntheticViewImage` on the slanted quad, 72x48 f=40 cx=36 cy=24;
- P8 held-out texture: analytic-depth bake (atlas 192; sources 88x64
  f=52/48, 80x80 distorted f=61, 96x56 f=44/57, identity poses), held-out
  views 76x60 f=49.5/43.25 cx=34.75 cy=27.25 and 84x52 distorted
  f=39.75/51.5 k1=0.05. Patterns: smooth sinusoid (freqScale 1.0) and fine
  cell-hash (21/17 per unit). Primary mask: truth-eroded interior pixels
  (4-neighbours truth-covered) covered by the arm; holes reported per arm.

Dev rehearsal (pre-freeze, disjoint parameters, separate dev roots/config):
64x44 f=29/24.5, edge barrel f=48 k1=-0.25 / pincushion f=28 k1=+0.30,
shared 9x9, occlusion 44x32, synthetic 56x40, bake atlas 128, held-out
64x48 + 68x44, smooth freqScale 0.63, fine 13/11. Dev fixed only harness
defects (include path, ternary array initialization, fixture-define
quoting in the response file, colmap link sources); no prospective
parameter was measured in rehearsal.

## Gates (frozen; W74 thresholds preserved)

Production arm must satisfy, on P1/P2(x0.5)/P2(x2)/P3 interior subsets
(plane-local u,v in [0.02, 0.98]): `uvMax <= 0.003` (W74),
`depthMaxRel <= 1e-5`, `worldMAE <= 1e-5`; zero analytic-only-interior and
arm-only-exterior (0.02 band) pixels; zero-control equals P1 exactly.
Base arm must fail the P1 UV gate (discrimination). P4 production: exactly
the target pixel covered at depth 2; base: target uncovered. P5: full
coverage, 0 order-reversal mismatches both arms. P6 production: near depth
everywhere interior, `depthMaxRel <= 1e-5`. P7 production worst albedo
error `<= 1e-5`; base `> 1e-3`. P8: fixed-bake hash equal across arms;
production fine PSNR strictly improves and MAE strictly falls on both
held-out views; smooth regresses by at most 0.05 dB; production eroded
holes <= base per view. Regressions: camera/raster/bake/atlas/glb/colmap
suites (cleanup-disabled generated copies, fresh cwd/TEMP per suite) all
pass on production. Any gate failure = FAIL verdict with reasons; no
tuning or retry after freeze.

## Commands (frozen)

```text
python tools/w75_freeze.py --root D:/ARCMesh/W75-pixelcentre-20261212
python tools/w75_evaluate.py --root ... --stage preflight
python tools/w75_evaluate.py --root ... --stage gen
python tools/w75_evaluate.py --root ... --stage build-probes
python tools/w75_evaluate.py --root ... --stage run-probes
python tools/w75_evaluate.py --root ... --stage build-regressions
python tools/w75_evaluate.py --root ... --stage run-regressions
python tools/w75_evaluate.py --root ... --stage finalize
```

Preflight failure aborts with zero launches. Builds: MSVC `cl` via
`vcvars64.bat`, `/nologo /std:c++20 /EHsc /O2 /MD /fp:precise`, response
files under the W75 root; base arm swaps in the preserved raster.cpp only.
