# W75 production integer pixel-centre fix: confirmed on fresh disjoint fixtures

Production raster (`src/geometry/raster.cpp`) now samples camera-space rays
at integer pixel centres, as `camera.h` specifies. Verdict of the frozen
prospective pass (`results/summary.json` under
`D:/ARCMesh/W75-pixelcentre-20261212/`): **PASS**, no gate reasons (53
checks). Production interior UV error <= 3.7e-8, depth relative error
<= 5.9e-8 and world MAE <= 4.5e-8 on every analytic scene (pinhole,
non-square/off-axis, resized x0.5/x2, distorted), against W74's preserved
gates (0.003 / 1e-5 / 1e-5); the preserved pre-fix raster fails the same
gates by four to five orders of magnitude on identical fixtures. Both
edge-of-frame distorted subpixel triangles that the pre-fix bounding box
clipped are now covered exactly once, at the analytic depth. Held-out
texture on a fixed analytic bake improves on the eroded interior by
+1.55/+13.85 dB (smooth) and +1.07/+1.40 dB (fine) with strictly lower MAE.
This confirms the production implementation; it makes **no claim about any
real GLB** — the retained-set production measurement remains a separate,
parent-owned single run (W74 recommendation 5).

Compliance: the four touched existing files were preserved byte-exact
(hashes/diffs) under `D:/ARCMesh/W75-pixelcentre-20261212/preserved/`
before any edit; edits are minimal replacements (all four files still
CRLF, zero LF-only lines); new files only `tools/w75_*` and
`Docs/07_validation/w75_*.md`; all TEMP/builds/artifacts under the W75
root (fresh TEMP per launch); nothing deleted; no commits/pushes/
installs/downloads; CPU only for measurement (MSVC `cl`), plus the local
oneAPI compile/link of the actual app (not executed); no reconstruction;
no real/closed/reserved/W5/blind inputs; no W72 retained images; no
background shells, subagents or user questions. Protocol frozen in
`Docs/07_validation/w75_preregistration.md` before the single prospective
pass; preflight passed (17/17 bound files), so launches followed; no
tuning or retry after freeze. Dev rehearsals used disjoint parameters in
separate dev roots (`--config dev`) and fixed only harness defects
(include path, ternary initialization, fixture-define quoting, colmap
link sources, one inspection string).

## Code change (scoped diff vs preserved)

Diffs (git `--no-index`, preserved -> production) under
`D:/ARCMesh/W75-pixelcentre-20261212/diffs/`:

| file | adds/dels | diff SHA-256 | new bytes | new SHA-256 |
|---|---|---|---|---|
| `src/geometry/raster.cpp` | 120/12 | `2d3cfb8d…` | 39,057 | `557c617b…` |
| `src/geometry/raster.h` | 3/1 | `29d9bec1…` | 6,259 | `0b31c4d9…` |
| `src/app/reconstruct.cpp` | 9/3 | `4b8e7157…` | 222,148 | `530314c3…` |
| `tests/geometry/raster_tests.cpp` | 278/6 | `d9aac2fc…` | 89,322 | `7fd873c4…` |

(full hashes in the receipt table below; preserved hashes:
raster.cpp `f4670cc8…`, raster.h `9a6b8405…`, reconstruct.cpp `fcb0baf2…`,
raster_tests.cpp `dc36feed…`).

`raster.cpp` (5 sites): pinhole identity centre `(x, y)`; distorted lookup
at `((x-cx)/fx, (y-cy)/fy)`; `syntheticViewImage` unproject at `(x, y)`;
bounding-box early-out and candidate box from the measured centre table
(next section); plus the `PixelCentres` range bookkeeping that feeds it.
Unchanged byte-for-byte: `sampleAtlas` normalized texel centres
(`u*W - 0.5`), the top-left rule, synthetic-rig `cx = W/2`. `raster.h`
gains one comment sentence. `reconstruct.cpp` gains only the two
fingerprint tokens below (its unrelated dirty WIP is otherwise untouched).

## Bounding-box safety (no new clipping)

Distorted centres can lie outside the pinhole extent and far from their
pixel index. Instead of W74's candidate `width-1` early-out (correct only
for pinhole), the production box uses the actual centre table:

- Early-out intersects the triangle box with the measured finite centre
  range of all pixels. For pinhole that range is exactly
  `[0, W-1] x [0, H-1]`, reproducing the W74 candidate box.
- Candidate pixel box = triangle box shifted by the measured displacement
  range `q - (x, y)` (globally in y; per-row in x, with rows whose
  centre-y range misses the box skipped). `q in box` plus displacement in
  the measured range implies the pixel is in the shifted box: a proven
  superset, so nothing previously reachable is clipped, and edge rays the
  old box clipped are now reached.

Quantified (independent solves in the test/probe): barrel k1=-0.35, f=64,
pixel (63,31): `qx = 66.74`, displacement +3.74 px, converged-frame range
about +/-123 px (the non-injective fold region's far Newton branch is
included in the measured range, so the candidate box widens to the full
64 px width there — correct, at a bounded cost). Pincushion k1=+0.45,
f=32, pixel (0,31): `qx = 6.70`, displacement +6.70 px, range +/-9.44 px.
Prospective probe edges: barrel k1=-0.30 f=56 pixel (71,27) `qx = 78.73`
(displacement +7.73 px), pincushion k1=+0.38 f=36 pixel (0,27)
`qx = 6.88` (+6.88 px). Production covers exactly those pixels (count 1,
depth 2.0); the preserved raster covers 0 (clipped). Cost note: distorted
cameras pay a candidate box widened by their measured displacement
(per-row ranges keep centre rows tight); pinhole cameras pay nothing.

## Analytic confirmation (prospective, independent oracle)

Oracle: probe-local Brown-Conrady Newton (residual < 1e-9), closed-form
ray/plane on a slanted parallelogram, world-space fields at exact hits —
never either raster arm. Interior = plane-local u,v in [0.02, 0.98].

| scene | arm | both / interior | UV max | depth max rel | world MAE |
|---|---|---|---|---|---|
| P1 pinhole 80x52 off-axis | base | 3140 / 3017 | 1.43e-2 | 2.22e-2 | 2.50e-2 |
| | prod | 3140 / 3017 | 3.51e-8 | 5.91e-8 | 4.42e-8 |
| P2 resized x0.5 | base | 785 / 754 | 2.91e-2 | 4.41e-2 | 4.93e-2 |
| | prod | 785 / 754 | 2.27e-8 | 5.76e-8 | 4.36e-8 |
| P2 resized x2 | base | 12557 / 12070 | 7.70e-3 | 1.15e-2 | 1.26e-2 |
| | prod | 12557 / 12070 | 3.70e-8 | 5.88e-8 | 4.41e-8 |
| P3 distorted k1=-0.14 | base | 3027 / 2882 | 1.74e-2 | 2.62e-2 | 2.71e-2 |
| | prod | 3027 / 2882 | 3.47e-8 | 5.84e-8 | 4.49e-8 |
| P3 zero control | prod = P1 exactly (both, interior, uvMax identical) |

Production analytic-only-interior and arm-only-exterior counts are 0 in
every scene. Shared edge (12x12, 12 integer centres on the a-c diagonal):
144/144 covered, 0 order-reversal mismatches in both arms (top-left rule
preserved). Occlusion: production depth is the near quad's analytic depth
(max rel 5.8e-8 over 2240 interior pixels; base 1.3e-2). Synthetic
unprojection: production worst albedo error 6.7e-8 over 1598 sampled
pixels (base 0.85). Held-out texture (fixed analytic bake, hash identical
across arms `6833361275199234785`; truth-eroded interior):

| pattern/view | base PSNR / MAE | prod PSNR / MAE | delta |
|---|---|---|---|
| smooth h0 | 23.57 / 0.03461 | 25.12 / 0.02026 | +1.55 dB |
| smooth h1 | 42.06 / 0.00822 | 55.91 / 0.00128 | +13.85 dB |
| fine h0 | 15.63 / 0.18587 | 16.70 / 0.16029 | +1.07 dB |
| fine h1 | 16.56 / 0.16793 | 17.96 / 0.13959 | +1.40 dB |

Eroded holes 0 in both arms on these fixtures. Fine content remains
aliasing-limited (~17-18 dB), as in W74.

## Regression suites

Updated `raster_tests.cpp` (24 tests): oracles moved to integer centres
without dropping assertions — perspective samples, distorted fixed-point
ray, hole count (still 16; re-verified unchanged), and the shared-edge
on-edge count. The old shared-edge count measured the anti-diagonal
(`x + y = 8`), which is not the shared edge; it now counts `(x, y)` with
`x == y` on the a-c diagonal (8 centres), a meaningful setup. Added:
non-square/off-axis + x0.5/x2 resized analytic UV/depth/coverage, both
edge-of-frame distorted triangles, and synthetic-image integer rays.

Dev (pre-freeze): updated suite is red on the preserved raster
(perspective depth actual 3.657143 vs analytic 3.555556; distorted and
non-square oracles also fail) and green on production (worst UV errors
~3e-8; edge displacements +3.74/+6.70 px as quantified above).

Prospective (cleanup-disabled generated copies, fresh cwd/TEMP per
suite): camera, raster, bake, atlas, glb and colmap suites all pass on
production (rc 0; raster suite output preserved under
`results/regressions/raster/`). No other suite's test file was modified.

## Cache / fingerprint consequences (exact invalidation)

Verified by direct inspection of the production strings in finalize
(8/8 seam checks):

- `bake:` gains `;pixelcentre=v2` — its mesh-depth maps
  (`View::finalise` -> `renderUntextured`) and `texture.json` held-out
  metrics (`evaluateTexture` -> `renderTextured`) are rasterised.
- `export:` gains `;pixelcentre=v2` after the retained `;v3`
  (`verifyExportPair` keys on `find(";v3")`; `export_revision:3` kept) —
  a cached GLB was baked from the pre-fix texture.
- Unchanged: `atlas:` `;record=v2` (layout uses mesh + sweep depth
  artifacts, not raster depth; atlas cache key is mesh-digest + record
  hash), `audit:` `;v1` (mesh.ply numbers only, no raster/metrics),
  all sweep/refine/fuse/extract keys, and `calibrationVersion = 1`.
- Texture-only mode has no fingerprint/resume (always recomputes): no key
  to bump; its outputs change through the raster fix itself.

Resume effect: a pre-W75 run resumed under the fixed binary reruns
`bake` (fingerprint mismatch), then `export` (mismatch, plus the
pipeline's fresh-dependency cascade); atlas/audit/geometry artifacts are
reused. Stale GLBs/`texture.json` metrics can no longer be skipped as
fingerprint-identical.

## App build

`arcmesh` target compiled and linked (never executed) with the local
oneAPI `icx-cl` 2026.1 + Ninja under the W75 root
(`dev/build-app/arcmesh.exe`, 23,716,352 B, SHA-256
`c20a96b5beff40f3e9ece1675e5ced851c8ec968508320a1a66c03b8a3fd7beb`;
64.166 s; pre-existing SYCL deprecation warnings only). Because the app
was not executed, the binary-driving app suites were not run; the
raster seams they would exercise are covered by the native suites and
the probe above.

## Limitations

Probe cameras are identity-pose (held-out sources vary intrinsics, not
pose), and the analytic scenes are one slanted quad plus edge triangles —
posed-camera occlusion and curved-silhouette bake effects are bounded by
the regression suites and W74, not re-measured here. The distorted
candidate box widens by the measured displacement range (full width in
the fold-branch barrel fixture); that is the conservative cost of never
clipping a distorted edge ray. Fine-pattern PSNR stays aliasing-limited.
No COLMAP roundtrip was rerun (camera code untouched; W74 evidence and
the camera suite stand). No real GLB was produced or measured.

## Next step

Parent-owned: run the W72 retained-synthetic held-out protocol once
against the fixed production binary to measure the production gain
(W74 predicts low-frequency improvement, fine content aliasing-limited).
No pose/mesh/atlas tuning before that single-variable check. A resumed
pre-W75 run will invalidate bake/export automatically per above.

## Files and verification

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w75_probe.cpp` | 37,719 | `2e86f9588d1ae0b51e4231bbb160146318f961dcee72c71c3ac29d032a53af1f` |
| `tools/w75_evaluate.py` | 26,003 | `899ba07ea762a9786b609cf349c67eabfc62d08fdcba444ecf73dd8451edfbcb` |
| `tools/w75_freeze.py` | 3,792 | `0799952482ed2849f50b75c69214dbfac3e931d05e1384d945461cb4dd2f6b8c` |
| `Docs/07_validation/w75_preregistration.md` | 12,313 | `67cc100f7f5a493ae9c019f20488c38fde58b40caeefa1001dbd5309c3111ce8` |
| `Docs/07_validation/w75_evaluation.md` | (this report) | — |
| `src/geometry/raster.cpp` | 39,057 | `557c617bf5f9aa5acd79deadace78f684b214c91cadc326efee77e6ebb532caf` |
| `src/geometry/raster.h` | 6,259 | `0b31c4d9df308b14c9d6b8c9eaf6c17f5f20530f6a69fb77f96b6cf99e4a1ed3` |
| `src/app/reconstruct.cpp` | 222,148 | `530314c3430c3efcc738d9cd0f3f93a55eb50ad7a1e1f35926b2cab977789670` |
| `tests/geometry/raster_tests.cpp` | 89,322 | `7fd873c435ccc91ba567484a20611baf133aa8c43032a936efd1aceb5b68a7c8` |

All new tool/doc files LF (0 CR bytes in tools/preregistration).
Preserved originals (pre-edit SHA-256): raster.cpp
`f4670cc8d62aa0e64b8550393ae9aae94ec216594a8bc62ee014ffadd24fc041`,
raster.h `9a6b84057dbee2418fbf30e147ef6761f103b3ce659d27b39e0a2b6a522ddaa7`,
reconstruct.cpp `fcb0baf20e5a79cc943b450f830014ff7a7cedd163a774ba420bc9676f5bf2c1`,
raster_tests.cpp `dc36feedab617b7b184ed35c438eff01296d3029a45057d218381c24d81b6fe3`.
Results under `D:/ARCMesh/W75-pixelcentre-20261212/results/` with LF
`SHA256SUMS` (108 entries, file SHA-256
`9dceb06c38ddfbd9fd5701c0df169f9cf3e1c7df60ff92afff27177e27b920bb`;
`sha256sum -c` rc 0, 108/108 OK, re-verified after finalize). Scoped
diffs vs preserved under `…/diffs/` (SHA-256: raster.cpp
`2d3cfb8de9af099774e9015d6df3c82036c958b7a11483389972836ace726942`,
raster.h `29d9bec1f9e78af1069ea2e131d762b2c7033587c7ec1d1c188c41364dc33006`,
reconstruct.cpp `4b8e71579b6826d0b6973ccfe10544dd0e9e57187496024434872d17a9cfe2bb`,
raster_tests.cpp `d9aac2fc0fb25277af2b5f99d6c48c173755b5dedaf969407b75827c691c424d`).
Dev roots retained under `D:/ARCMesh/W75-devroot*/`; nothing deleted.

## Commands and timings

Every non-trivial shell command was wall-timed. Prospective evaluator
launches: **263.590 s total** (16 launches); slowest single launch
`build:base:w75_probe_base` **33.272 s**; slowest prospective stage
shell `build-regressions` 194.4 s of launches (3m14.6 s wall). App build
64.166 s (oneAPI, not executed). Dev raster-suite builds ~29-30 s each
(base red x3, production green x1, all under the W75 root); dev probe
builds ~29-33 s per arm; full dev evaluator rehearsal 265.679 s of
launches. Individual short greps/hashes < 0.5 s were not separately
timed beyond shell `time` where shown.

```text
python tools/w75_freeze.py --root D:/ARCMesh/W75-pixelcentre-20261212
python tools/w75_evaluate.py --root ... --stage preflight|gen|
  build-probes|run-probes|build-regressions|run-regressions|finalize
python dev/build_app.py            (oneAPI arcmesh target, no execution)  64.166 s
sha256sum -c SHA256SUMS           (in results)                            rc 0, 108 OK
```
