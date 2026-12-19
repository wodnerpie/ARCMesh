# W76 paired GLB evaluation: the fix moves scores, not the exported texture

On fresh disjoint synthetic 3D surfaces, through the real production
seam (`renderUntextured` depth -> `bakeTexture` -> actual
`src/app/surface_export.cpp` preserve export -> `validateGlb`), with
one shared mesh/atlas/RGB set, the pre-fix and production rasterizers
produce **the same smooth GLB byte-for-byte** and fine GLBs differing
in **17 of 149,769 packed texels** — with **exactly equal external
scores** on a matched 12,277-pixel interior denominator. The frozen
directional verdict is **PASS** (all sanity, H1 score-only, H2
visibility and H3 fine-persistence checks); the retained W72 absolute
verdict is **FAIL on fine content only** (PSNR 20.10 dB / SSIM 0.607 /
MAE 0.101 vs 30 / 0.95 / 0.03). No promotion or release claim.

Answers to the three frozen questions:

1. **Score-only change when the texture is identical: yes, and that is
   the whole smooth effect.** Rendering one fixed analytic-depth bake
   through both native rasterizers moves held-out interior PSNR by
   +11.17 dB (smooth, 38.26 -> 49.43 pooled) and +2.49 dB (fine,
   17.59 -> 20.08). But the exported smooth GLBs are byte-identical
   (SHA-256 `b62325bc…`), so an arm-independent external renderer
   scores them identically to the last bit (49.180 dB, MAE 0.000949,
   SSIM 0.99935 interior, both arms). The W75-style native score
   gain on a fixed texture is a metric/rasterizer shift, not an
   exported-texture improvement.
2. **Visibility change near occlusion boundaries: real but tiny, and
   it does not reach held-out pixels here.** Base depth differs from
   the analytic oracle by up to 0.685 relative (coverage differs on
   1,120 bake pixels, 504 of them in occlusion bands); production
   depth is analytic-exact (max rel 5.9e-8). Per-reason
   `testVisibility` over 640,626 texel-view evaluations: base changes
   the rejection reason on 9,877 evaluations (mostly
   occludedByDepth <-> occludedByMesh swaps; bake rejectedOccluded
   43,445 base vs 43,500 prod/analytic) and accepts 55 evaluations the
   analytic depth rejects. Final texture effect: valid texels are
   identical (106,771 both arms, both patterns, 0 leaks); the smooth
   texture is bit-identical; on fine, the base bake differs from its
   analytic bake on 51 linear-light channels (17 packed PNG texels,
   50 PNG channels, max byte delta 36) because the changed candidate
   set lands in the disagreement/blending filter on high-contrast
   cells, while the production bake equals the analytic bake exactly.
   Those 17 texels enter no matched held-out pixel: external fine
   scores are exactly equal between arms (20.096 dB interior).
3. **Persistent fine-frequency loss: yes.** External fine interior
   PSNR 20.10 dB vs smooth 49.18 dB (gap 29.1 dB), and even the
   production native fixed-texture fine score (20.08 dB) stays
   aliasing-limited ~29 dB below smooth. The centre fix does not
   rescue fine content at this source/atlas sampling density; fine
   is the only W72-absolute failure.

Compliance: new files only `tools/w76_probe.cpp`,
`tools/w76_evaluate.py`, `tools/w76_freeze.py`, this report and the
preregistration; no production, prior-tool or `AGENTS.md` edits
(production `raster.cpp` hash `557c617b…` unchanged from W75);
preserved pre-fix raster verified by hash
(`f4670cc8…`, `D:/ARCMesh/W75-pixelcentre-20261212/preserved/src/geometry/raster.cpp`)
at freeze and preflight; all TEMP/builds/evidence under
`D:/ARCMesh/W76-pairedglb-20261212/` (dev rehearsals retained under
`W76-dev*/`); nothing deleted; no installs/downloads/commits/pushes;
CPU only; no reconstruction; no real/closed/reserved/W5/blind inputs
and no W72 retained capture inputs (W72 thresholds reused as gates
only); RGB/truth from the probe's independent integer-centre analytic
ray caster, held-out cameras excluded from every bake; no background
shells, subagents or user questions. Protocol frozen in
`Docs/07_validation/w76_preregistration.md`; preflight passed
(65/65 bound files) with zero launches on mismatch path; single
prospective pass, no retries or tuning after freeze.

## Prospective scene (as frozen)

Mesh 489 vertices / 830 triangles in three components (main curved
plate 660 tris, thin occluder 72, separated small part 98). Fixed
production atlas (`buildAtlasCompact`, texelsPerUnit 85 fixed so the
arm cannot change it): 387x387 after the compact canvas search, 3
charts (one per component), coverage 0.714, max distortion 0.131,
0 flipped, `validateAtlas` ok, layout hash identical across arms.
Six bake views (non-identity look-at poses, bake2 radial k1=-0.08,
bake4 radial k1=+0.06), three held-out views (held1 radial) never
baked from. Bake: 106,771 valid texels, 7,209 gutter, 0 no-view;
mean footprint 0.266 source px/texel; rejected disagreement 17,668
(smooth) / 145,787 (prod fine). Export warnings identical both arms
(6 of 489 vertices sample gutter texels; uncalibrated metric false).

## GLBs and verification (external, same implementation both arms)

| pattern | arm | bytes | SHA-256 |
|---|---|---|---|
| smooth | base | 99,104 | `b62325bc3e724d03cd37ad1b83ca3888e7bc7bf8cb97187312267361f420c5fa` |
| smooth | prod | 99,104 | `b62325bc3e724d03cd37ad1b83ca3888e7bc7bf8cb97187312267361f420c5fa` |
| fine | base | 235,480 | `6005c0eb6bce22370fc97be42dde24957f7aa37c2265c424fb990fc56333c9b3` |
| fine | prod | 235,480 | `aca39f3c6a478f41a7ed471a4f86dfc977a43d8b0e20ea65c026e1225e39671f` |

Paths: `D:/ARCMesh/W76-pairedglb-20261212/results/glb/{base,prod}/w76_{smooth,fine}_{base,prod}.glb`.
Verified per GLB by the evaluator's own parser/PNG decoder (checked
byte-exact against Pillow during dev, not used at runtime): welded
topology multiset (489 welded vertices, 830 triangles) equals the
probe mesh and is equal across arms; directed winding agreement 1.0;
UVs in [0,1] (0 out of range); packed PNG 387x387 = atlas;
material = one baseColorTexture (index 0), metallic 0, roughness 1,
TEXCOORD_0 present; unit normals (max err 3.3e-8); native
`validateGlb` ok with no errors, orientation flips 0, 0 inferred
faces. Byte parity: smooth GLB and PNG identical; fine GLB/PNG differ
only in the 17 texels above.

## External held-out scores (matched denominator)

Denominator per view (pixels hit by both arms with the same component):
4,621 / 4,472 / 4,894 = 13,987 all-truth; interior (4-neighbour
same-component erosion) 4,053 / 3,904 / 4,320 = 12,277; occlusion
band 1,710 pooled. Holes: 0 interior pixels in both arms/patterns
(nearest PNG texel never pure black on the interior).

| pattern | arm | interior PSNR | SSIM | MAE | band PSNR/MAE | comp MAE main/occ/small |
|---|---|---|---|---|---|---|
| smooth | base | 49.180 | 0.99935 | 0.000949 | 21.287 / 0.03906 | 0.00438 / 0.01455 / 0.01412 |
| smooth | prod | 49.180 | 0.99935 | 0.000949 | 21.287 / 0.03906 | identical |
| fine | base | 20.096 | 0.60701 | 0.10096 | 17.638 / 0.11652 | 0.10325 / 0.10115 / 0.09678 |
| fine | prod | 20.096 | 0.60701 | 0.10096 | 17.638 / 0.11652 | identical |

Component counts (all-truth): main 12,279, thin occluder 1,297,
separated small 411 (overlapping the band; interior is the primary
denominator). Band error is silhouette/chart-edge bilinear bleed,
identical across arms — it is not a visibility leak (leaked texels 0,
leaked-from-occlusion 0 in production `evaluateTexture`).

## Native fixed-texture cross-evaluation (isolates the metric shift)

One analytic-depth texture per pattern, rendered by each arm's
`renderTextured` from the held views, eroded-interior pooled:

| pattern | base PSNR / MAE | prod PSNR / MAE | delta |
|---|---|---|---|
| smooth | 38.26 / 0.0143 | 49.43 / 0.0008 | +11.17 dB |
| fine | 17.59 / 0.1937 | 20.08 / 0.1402 | +2.49 dB |

Base also misses 22 interior pixels in held1 (radial) that production
covers. Each arm's own raster-depth texture scores under its own
rasterizer exactly as the fixed texture does for production (its bake
equals the analytic bake); for base-fine they differ, tracking the 17
texels. Production `evaluateTexture` heldOut* (all-covered native
denominator, which itself changes with the arm: 13,683 base vs 13,987
prod covered pixels) moves smooth 30.28 -> 30.54 dB and fine
17.80 -> 20.16 dB — a denominator-plus-rasterizer effect, reported
here only as context; no gate uses it.

## Depth and visibility attribution

Production depth vs analytic oracle: max relative error 5.9e-8 pooled
(both-covered), coverage identical per pixel. Base: max rel 0.42-0.68
per view, 1,120 coverage-difference pixels (504 in occlusion bands of
3,334 band pixels). `testVisibility` reasons over covered texels
(640,626 texel-views; visible / frustum / behind / backface /
occludedByDepth / occludedByMesh): analytic = prod =
[591,767, 5,359, 0, 0, 23,364, 20,136]; base mesh-depth =
[591,822, 5,359, 0, 0, 23,655, 19,790] (reasonDiff 9,877). So the base
depth map does change visibility *decisions*, concentrated in the
reason split and 55 net acceptances, but the BVH mesh test plus
multi-view blending absorb them: no valid-texel change, no smooth
colour change, 17 fine texels changed without touching any held-out
matched pixel. H2 as frozen (prod own-vs-analytic exactly zero, no
worse than base; external band MAE prod <= base) passes.

## W72 absolute gates (separate verdict: FAIL, fine only)

Per pattern, prod arm: coverage-of-triangle-texels 1.000 (>=0.99 ok),
leaked texels 0 (ok), sharpness smooth 0.966 / fine 0.882 (>=0.80 ok),
seam mean 0.0 (<=0.08 ok but vacuous — 0 seam pairs: the 3 charts are
disconnected components sharing no vertices, so this gate measures
nothing here), distortion 0.131 (<=0.25 ok), winding 1.0 (ok); smooth
external PSNR/SSIM/MAE/holes pass (49.18 / 0.99935 / 0.00095 / 0);
fine external fails PSNR (20.10 < 30), SSIM (0.607 < 0.95) and MAE
(0.101 > 0.03), holes 0 ok. 37 of 40 absolute checks pass; the 3 fine
failures are the H3 sampling limit, not export defects. The
directional verdict does not depend on these gates.

## Dev rehearsals (disjoint fixtures, harness defects only)

Four retained dev roots (`W76-dev*`, disjoint mesh/camera/field
parameters, atlas 247 after compact search): dev1 build failed on a
probe compile error (`path.as_posix`, fixed in `tools/w76_probe.cpp`);
dev2 external smooth scored 8.6 dB exposing a PNG-unfilter bug
(Average/Paeth left predictors must use masked reconstructed bytes —
fixed, then verified byte-exact against Pillow in dev only); dev3
confirmed the mechanism; dev4 clean pass of the full stage chain
(direction PASS, W72 fine-only fail, same pattern as prospective).
No prospective parameter or threshold was measured or changed from
dev results; thresholds were frozen from mechanism margins.

## Limitations

Front-hemisphere plates only (no backface/silhouette-heavy geometry
beyond the thin occluder); the seam gate is vacuous (0 pairs); the
external SSIM is the frozen global-window definition, not a windowed
implementation. The 17-texel fine visibility effect is bounded by
this scene's geometry (occluder edge texels that held views sample
would be needed to observe it externally); the bound measured here —
55 changed (texel,view) acceptances of 640,626, 0 valid-texel changes
— is the evidence, not a proof for all meshes. Synthetic evidence
only; nothing about real captures follows without the retained-set
check below.

## Next step (one, evidence-based)

Parent-owned, single frozen paired run on the W72 retained synthetic
meshes (base vs prod depth seam only, external parity + byte parity
as in W76): expect score-only movement with at most texel-level
texture differences. If parity holds there, close the raster-fix
quality question and treat fine-frequency sampling (source footprint
vs atlas density) as the remaining blocker; if retained textures
differ materially, attribute the difference by occlusion band and
component before any further change.

## Files and verification

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w76_probe.cpp` | 59,930 | `7fc150d97df711630e3c0ab3fc098add34346e9083fda59f6b07b4f9d213d901` |
| `tools/w76_evaluate.py` | 54,885 | `4f0c1f379fec6bc9f4a4f5a7816b55c637f155868e176b906ded7da2522970ad` |
| `tools/w76_freeze.py` | 2,198 | `c16743a122dd40fb51033d3bafbede125feded35f9c5369a8ce042ca9151fefe` |
| `Docs/07_validation/w76_preregistration.md` | 10,577 | `02c550779914cffdd7c9bea54fcd532f36543c2214a7884def133c37b565b36a` |
| `Docs/07_validation/w76_evaluation.md` | (this report) | — |

All new tool/doc files LF (0 CR bytes). Results under
`D:/ARCMesh/W76-pairedglb-20261212/results/` with LF `SHA256SUMS`
(10 entries, file SHA-256
`5cd58f53310416608c65fb4ebac1c3f4c7d52acd712fd5707a66ec6642aa6451`;
`sha256sum -c` rc 0, 10/10 OK, re-verified after finalize; summary
SHA-256 `0ebc6c5080e1b32102b3451a99f992e22bdae05615dddbdd0ddd1a1362a1f78`).
Preserved raster (pre-fix) SHA-256
`f4670cc8d62aa0e64b8550393ae9aae94ec216594a8bc62ee014ffadd24fc041`;
production raster SHA-256
`557c617bf5f9aa5acd79deadace78f684b214c91cadc326efee77e6ebb532caf`
(unchanged by W76). Dev roots retained under `D:/ARCMesh/W76-dev*/`;
nothing deleted.

## Commands and timings

Every non-trivial shell command was wall-timed. Prospective evaluator
launches: **75.994 s total** (5 launches: 2 builds, 2 probe runs,
1 external); slowest single launch `build:prod:w76_probe_prod`
**33.771 s**. Stage shells: build-probes 65.808 s, run-probes 3.831 s,
external 6.980 s, freeze/preflight/finalize ~0.2 s each. Dev chain
(dev4, representative): 68.481 s of launches, slowest build 32.177 s;
dev1 failed build 60.945 s (harness compile defect, above).

```text
python tools/w76_freeze.py --root D:/ARCMesh/W76-pairedglb-20261212
python tools/w76_evaluate.py --root ... --stage preflight
python tools/w76_evaluate.py --root ... --stage build-probes
python tools/w76_evaluate.py --root ... --stage run-probes
python tools/w76_evaluate.py --root ... --stage external
python tools/w76_evaluate.py --root ... --stage finalize
sha256sum -c SHA256SUMS           (in results)   rc 0, 10 OK
```
