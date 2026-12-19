# W72 isolated CPU qualification of the real pipeline handoff (retained synthetic positives)

Actual application preserve export on **already reconstructed** synthetic
meshes: retained PLY → production atlas → production bake from the
original RGBs through the native solved sparse cameras → actual
`arcmesh::app::surface::exportGlbChecked("preserve")`
(`src/app/surface_export.cpp`). No rerendered input textures, no ideal
cameras, no reconstruction rerun.

**Verdict: the handoff plumbing is proven exact on both retained meshes,
and held-out texture fidelity fails the frozen W70 gates by a wide margin.**
62/80 primary gates pass on the single prospective run. Topology, native
GLB validation, round-trip multisets, independent strict parsing and
Blender import are exact on both captures; coverage passes on thin-gap
(0.99965) and fails on ordinary (0.96270 vs ≥0.99); held-out PSNR is
14.98 dB (ordinary) / 15.32 dB (thin-gap) vs the frozen ≥30 dB gate
(SSIM 0.775/0.768 vs ≥0.95, MAE 0.115/0.104 vs ≤0.03). No promotion.

Compliance: new files only under `tools/w72_*`, `tools/w72_integration/`
and this report; no prior file, `AGENTS.md` or production file edited;
nothing deleted (including temp/test evidence); no
commits/pushes/installs/downloads; no GPU work (probe exe scanned: zero
`SYCL`/`sycl`/`DirectX`/`d3d11`/`dxgi`/`oneAPI`/`ur::`/`ze_loader`
markers; Blender headless CPU-only, factory startup, no render/save);
no reconstruction and no inference/dense/geometry scoring rerun. All
builds, compiler working directories, `TEMP`/`TMP`, Blender config and
outputs are under fresh `D:/ARCMesh/W72-*` roots. No background shells,
no subagents, no user questions. No W29 gate change (separate below).

## Allowlist validation (before any use)

Only the two synthetic development positives were touched:

| capture | mesh (W66 prospective candidate = W54 reference) | sparse model (W29 eval run) | original RGBs |
|---|---|---|---|
| ordinary | `D:/ARCMesh/W66-prospective-20261212/results/arms/ordinary/whole512_cand.ply`, 781,762 B, SHA-256 `617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d` | `W29…/runs/eval-ordinary-ring24/native/align` | `W29…/controls/ordinary-ring24/input/images` (RGB PNG, 512²) |
| thin-gap | `…/arms/thingap/whole512_cand.ply`, 3,980,736 B, `abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4` | `W29…/runs/eval-thin-gap-small-part-32/native/align` | `W29…/controls/thin-gap-small-part-32/input/images` (RGB PNG, 512²) |

Verified before use (all re-gated in the evaluation): PLY bytes equal the
W54 outputs exactly; align image names = `frames.json` = the images
directory listing (24 / 32); the dense `model.json` provenance points at
exactly these model/images directories and its per-view SHA-256 values
and `model_files` hashes (cameras/images/points3D.txt) match the files
used; the W66 audit JSONs match the probe census (ordinary 14,795 V /
28,246 F, 39 vertex components, largest 27,849; thin-gap 75,959 V /
142,583 F, 199 components, largest 137,773). Evaluation
references/truth/calibration/masks were never read.

Coordinate frames: one RADIAL camera per capture (ordinary f=409.532,
cx=cy=256, k1=0.0239250, k2=0; thin-gap f=460.577, k1=0.0203754), poses in
the sparse SfM world. The W29 dense runs consumed that same model
(`dense/model.json` provenance), fused depth in that world, and extracted
the PLY in that world — so sparse poses, RGBs and PLY share one frame,
in unitless sparse units (export `metric:false`, as production does).
Working scale 1.0 is the resolved `--scale auto` of the W29 dense argv
for 512² sources (`supportedResolutionScale(512,512)=1.0`; dense model
views are 512²), frozen in the preregistration; distortion enters only
through the production COLMAP conversion (`RADIAL` → radialTangential)
and production projection in bake/raster/metrics. Native consistent
(fusion) depth was not consumed: production bake occlusion is the
mesh-rendered depth from `View::finalise`, and the derived density below
follows the production `texture.cpp` path on those same depth maps
(disclosed deviation from the reconstruct stage's fusion-depth density
measurement; the density value itself is reported).

## Method (frozen before the single retained run)

Probe `tools/w72_integration/w72_probe.cpp` (W70 target pattern: exact
W66/W65 stack via `add_subdirectory`, candidate geometry library,
production COLMAP loader TU compiled in, actual `surface_export.cpp`
linked; `src/app/surface_stage.cpp` is not linked because it also holds
the GPU sweep/fusion paths — the thin wrappers `finalise`,
`derivedTexelsPerUnit`, atlas-request and bake-options are mirrored with
identical option settings and call the same production geometry APIs,
exactly as in W70). Per capture: `readPly` → `loadLevelView` at scale 1.0
for every model image (ordered by name) → finalise (pyramid +
mesh-rendered depth) → derived density from **bake views only** →
`buildAtlasCompact` (cap 2048, gutter 4, production clamp) →
`bakeTexture` → `evaluateTexture` + `measureViewVisibility` →
per-component texel-paint census → `exportGlbChecked("preserve")` with
bake-view ids as texture source ids, `metricScale=false` → native
`validateGlb` + `readGlbGeometry` round-trip multiset checks.

**Texture-only holdout (disclosed, never a release claim):** geometry,
cameras and mesh-rendered depth are reused from the retained
reconstruction; only RGB colour is held out. Held-out views are a
deterministic function of the frozen `frames.json` order —
ordinary indices [4,12,20] (`view-005/013/021.png`), thin-gap [5,16,26]
(`view-006/017/027.png`) — disjoint from the 21 / 29 bake views, excluded
from bake, density and GLB source ids, and used only for held-out
evaluation. They are finalised identically to bake views (production
`texture.cpp` convention: the held-out image is pyramid level 0 with
alpha forced opaque), so the production held-out denominator is the
render-covered pixel count; covered-on-black pixels are reported per
view as a diagnostic.

Denominators were frozen before measurement by a geometry-only probe
mode (mesh/component census + `renderUntextured` covered pixels per
held-out camera; no image decoded, no bake): ordinary
13,630 + 10,178 + 11,187 = **34,995**; thin-gap
36,093 + 30,859 + 30,145 = **97,097**. The evaluator re-ran that mode and
compared against the frozen summary before any bake launch (abort,
exit 2, on mismatch — did not trigger), and the pooled held-out pixel
counts in the run equal the frozen sums exactly. Preregistration:
153 hashes (W72 tools, reused W66/W65 stack sources, production sources
compiled in, both built binaries, generated-test log, Blender exe, all
retained inputs incl. every PNG, dense `model.json`, W66 audits and both
denominators files), file SHA-256
`23d648e7606e5244cad2d84668c679f06ea7ab395c78a8cbe8515eb2aa779583`;
zero-subprocess preflight PASS (`checked=153 expected=153`). Thresholds
are the W68/W70 frozen values (coverage ≥0.99, leakage 0, sharpness
≥0.80, seam mean ≤0.08, distortion ≤0.25, held-out PSNR ≥30 dB / SSIM
≥0.95 / MAE ≤0.03 / holes 0, winding ≥0.999) plus the W72 per-component
0.99-coverage equivalents (unpainted ≤0.01 for components with ≥16
covered texels / vertex samples; PNG-black vs neither-texel ≤0.005).
Single prospective run after the freeze; no tuning, no retries.

Dev rehearsal (fresh synthetic fixture only, before the prospective
freeze): `tools/w72_make_fixture.py` built fixture4 (two-sphere mesh,
RADIAL COLMAP model, ray-cast RGBs) under `D:/ARCMesh/W72-diag-20261212/`;
dev evaluator (same frozen gates, dev preregistration, 100 hashes) ran
**29/34** — plumbing gates all pass; the 5 failures are fixture-quality
gates (PSNR 23.31 dB, SSIM 0.782, holes 9, main-component unpainted
1.04%, vertex-black 1.02%), recorded not retuned. Harness defects found
and fixed in `tools/w72_*` only during dev: enum streaming compile
error, numpy-repr tokens in the fixture's images.txt, an einsum bug in
the fixture ray caster, and a dead alias-scan loop removed from the
evaluator after dev1 (behaviour-identical; the prospective freeze binds
the final files). A per-held-view covered-on-black diagnostic was added
to the probe during dev after the fixture showed silhouette-on-black
pixels dominate its PSNR gap.

## Prospective result: 62/80 primary gates pass, exit 1 (failures reported)

Results under `D:/ARCMesh/W72-prospective-20261212/results/` with LF
`SHA256SUMS` (19 entries, 0 CR bytes, `sha256sum -c` rc 0 re-verified,
file SHA-256 `d1a0b6d8aa96a2ea6b5b1b0d0bb681919d14db29faea2b752d620820198b40ba`).
Evaluator internal wall 19.63 s over 8 launches (slowest `run:thin-gap`
6.903 s); denominators phase passed both captures before any bake.

Working GLB paths:

- `D:/ARCMesh/W72-prospective-20261212/results/ordinary/ordinary.glb`
  (943,820 B, SHA-256 `d69671df4e4220f004d8491a382eb54a54793b27b4b8b8d3a2040208c2262047`)
- `D:/ARCMesh/W72-prospective-20261212/results/thin-gap/thin-gap.glb`
  (6,102,464 B, SHA-256 `32af5e029ea0ee76078ce6bf671b4f620e8fc437c7b8a50a27c225b0601f3fae`)

### Ordinary (30/40 pass)

| quantity | value | gate |
|---|---|---|
| atlas | 395², 45 charts, 4,431 dup verts, 88.82 tex/unit (15,124 samples), coverage 0.657, distortion max 0.2247, sub-texel triangles 11,470/28,246 | valid ✓ / ≤0.25 ✓ |
| bake | valid 36,206 texels, gutter-only 49,398, neither 70,421 of 156,025; rejected frustum 0, backface 353,515, occluded 16,301, disagreement 49,331; mean samples 2.98, footprint 0.994 px; seam colour error 0.3746 → 0.3669 after levelling (680 pairs) | — |
| metrics | triangle coverage **0.96270** (36,206/37,609), leakage **1 texel** (0 from occlusion), sharpness 0.9487 (65,108 pairs), seam mean 0.0645 (4,694 pairs) | ≥0.99 ✗ / 0 ✗ / ≥0.80 ✓ / ≤0.08 ✓ |
| held-out (3 views, 34,995 px = frozen) | PSNR **14.98 dB**, SSIM **0.7751**, MAE **0.11503**, holes **34** (22+7+5); per-view PSNR 14.26/15.10/15.94, covered-on-black 356/518/220 | ≥30 ✗ / ≥0.95 ✗ / ≤0.03 ✗ / 0 ✗ |
| per-component unpainted (texel centres) | largest (27,849 F): 1,311/37,121 = **3.53%**; second (72 F): 27/95 = 28.4%; worst gated (≥16 covered): 36.4% (32 F, 44 covered) | ≤0.01 ✗ |
| export (actual `exportGlbChecked` preserve) | 943,820 B, 19,226 V / 28,246 T, PNG 157,524 B 395², uint16 indices, 0 inferred; orientation flips 0, misoriented 0→0, non-manifold 0; raw mesh hash unchanged; warnings: 4,354 verts sample gutter texels, 741 verts sample neither-filled texels exported black (1,091 tris), `metric:false` | ✓ |
| native validation | ok, errors `[]`, no fill primitive, max normal err 4.5e-08; round-trip pos+UV and triangle multisets exact (0 mismatches) | ✓ |
| strict parser | welded 14,795 = PLY positions; unordered+directed triangle sets equal; boundary 1,400, non-manifold 0, misoriented 0, components equal; winding agreement 1.0; signed volume −0.816125; PNG 395², 9,705 colours, black fraction 0.46829 vs neither-texel fraction 0.45134 (**diff 0.0169 > 0.005** ✗ — 2,654 valid/gutter texels quantized to pure black in the sRGB PNG, inferred; no per-flag texture dump was retained to recount); vertex-black largest 4.80% (889/18,533), second 42.4% (42/99), worst gated 0.5 ✗ | topology ✓ / png-black ✗ |
| Blender 5.2 import | passed: 1 object, **19,226 V / 28,246 T = GLB exactly**, 0 UV-out, image `baseColor` 395² packed sRGB; normal-mismatch **3 faces** (gate bundled into counts ✗, fraction 1.06e-04); sorted extents exact, signed volume −0.816125 (rel err ~2e-08), \|det\|=1 | counts ✓ / mismatch ✗ |

### Thin-gap (32/40 pass)

| quantity | value | gate |
|---|---|---|
| atlas | 949², 276 charts, 32,492 dup verts, 218.28 tex/unit (61,133 samples), coverage 0.778, distortion max 0.2250, sub-texel triangles 58,446/142,583 | valid ✓ / ≤0.25 ✓ |
| bake | valid 189,536 texels, gutter-only 371,074, neither 339,991 of 900,601; no-view texels 67; rejected frustum 0, backface 3,680,423, occluded 72,976, disagreement 178,104; mean samples 2.99, footprint 1.036 px; seam colour error 0.3027 → 0.2999 (5,596 pairs) | — |
| metrics | triangle coverage **0.99965** (189,536/189,603), leakage **4 texels** (0 from occlusion), sharpness 0.9427 (317,983 pairs), seam mean 0.0515 (37,938 pairs) | ≥0.99 ✓ / 0 ✗ / ≥0.80 ✓ / ≤0.08 ✓ |
| held-out (3 views, 97,097 px = frozen) | PSNR **15.32 dB**, SSIM **0.7682**, MAE **0.10432**, holes **18** (6+6+6); per-view PSNR 16.04/13.90/16.36, covered-on-black 87/196/156 | ≥30 ✗ / ≥0.95 ✗ / ≤0.03 ✗ / 0 ✗ |
| per-component unpainted | largest (137,773 F): 2/183,132 ≈ 0.00001 ✓; **separated small part** (second-largest, 3,266 F): 49/4,554 = **1.076%** ✗ (gate 0.01, by 0.076 pp); worst gated: 1.172% (185 F, 3/256); 16 tiny components have 0 covered texels (reported, below the ≥16 gate floor) | ✗ |
| export (actual preserve) | 6,102,464 B, 108,451 V / 142,583 T, PNG 919,396 B 949², uint32 indices, 0 inferred; orientation flips 0, misoriented 0→0, non-manifold 0; warnings: **137 base-colour channel values outside [0,1] clamped** (seam-levelling gains), 35,204 verts gutter-sampled (52,729 tris), 81 verts neither-black (78 tris), `metric:false` | ✓ (with clamp finding) |
| native validation | ok, errors `[]`, no fill primitive, max normal err 4.9e-08; round-trip multisets exact | ✓ |
| strict parser | welded 75,959 = PLY; triangle sets equal (directed too); boundary 9,851, non-manifold 0, misoriented 0, components [137,773, 3,266, …] equal incl. separated small part; winding agreement 0.999986; signed volume +0.722455; PNG 949², 18,547 colours, black 0.37798 vs neither 0.37753 ✓; vertex-black largest 0.023%, small part 0.864% ✓ individually, worst gated (≥16 prim verts) 36.4% ✗ (tiny fragments) | ✓ except vertex-black gate |
| Blender 5.2 import | passed: 1 object, **108,451 V / 142,583 T = GLB exactly**, 0 UV-out, image 949² packed sRGB; normal-mismatch **7 faces** (4.9e-05) ✗ bundled gate; extents exact, volume +0.722456 (rel err ~1e-06), \|det\|=1 | counts ✓ / mismatch ✗ |

Gate accounting (both captures): all provenance, denominators, atlas,
sharpness, seam, export, native-validation, strict-topology, winding,
UV, source-id, extras and Blender image/extents/volume gates pass.
Failures (18): coverage ordinary; leakage 1+4 texels; held-out
PSNR/SSIM/MAE/holes ×2 captures (8); per-component unpainted ×2;
vertex-black ×2; PNG-black ordinary; Blender normal-mismatch 3+7 faces
(bundled into the counts gate — the counts themselves are exact).

**W29 gate separately, unchanged:** largest-component face share
ordinary 0.985945, thin-gap 0.966265 vs gate 0.99 — below, exactly as
recorded since W52; not loosened, not in the 80 primary gates, not
retried. W29 topology itself is unchanged in both GLBs (strict census
above).

## Files

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w72_integration/CMakeLists.txt` | 3,323 | `005a7019b0ac72efd804f1acd064043e792473f673c67b21c39d31d7d71f2ff5` |
| `tools/w72_integration/README.md` | 1,805 | `a946b02ef3bc5338da74e5709836977a08777e0631815727922904f8b0409829` |
| `tools/w72_integration/w72_probe.cpp` | 50,806 | `1e5f69e8ccbab13b4505bc799e236115030e2d9520cb106a2f35a1e1f28dd114` |
| `tools/w72_make_fixture.py` | 11,382 | `1320224f25111aaaecb5e895563d80e934e711ed0e2b1c8c3bcb5a7c5ad2b6b6` |
| `tools/w72_freeze.py` | 11,305 | `aa0df2602915414966a76d0a7a86d2915b79336a66b846bdec08a022746b51ab` |
| `tools/w72_evaluate.py` | 39,305 | `c714eaf9ef1781f83a711b368df0680815dc7e5cc7dc24d5d37c0e94c49779e9` |
| `tools/w72_glb_strict.py` | 14,614 | `6ef1f7571c4b112de992deb2f323ee0dfab77815c1094812bfcbeb1e0bb96dd1` |
| `tools/w72_blender_check.py` | 6,996 | `1a93d082e08e915af96ba795eccae6457ead4064299e2d466854d0094809fec1` |
| `Docs/07_validation/w72_real_pipeline_handoff.md` | (this report) | — |

All LF, 0 CR bytes. The pre-existing untracked `tools/__pycache__/`
holds W72 bytecode from a `py_compile` check (not evidence, not deleted
per the no-deletion rule). No other repo file was created or edited by
W72. The probe exe was scanned post-hoc for GPU markers (zero hits,
above).

## Commands and timings

Every non-trivial shell command was wall-timed; short
grep/hash/listing/JSON inspections were certainly short and untimed.
Slowest single shell command: the **prospective build 33.199 s**
(first diag build 31.427 s, failed on the enum-streaming compile error,
then fixed in `tools/w72_*` only). Total timed shell time ≈ **113 s**
(plus certainly-short inspections). Evaluator-internal: prospective run
wall 19.63 s, slowest launch `run:thin-gap` 6.903 s, `blender:thin-gap`
3.577 s, `strict:thin-gap` 2.865 s.

```text
python tools/w72_make_fixture.py --out …/fixture1                              (1.434 s; defect: numpy repr in images.txt)
cmake -S tools/w72_integration -B …/W72-diag-20261212/build                     (1.952 s)
cmake --build … --target w72_probe_cand                                         (31.427 s rc≠0 enum compile; rebuild 3.421 s)
fixture2 gen + probe denominators + run (manual dev)                            (~2.05 s)
python tools/w72_glb_strict.py … fixture2.glb                                   (0.414 s) + blender manual (2.282 s)
fixture4 gen (exact ray-cast renderer, after einsum fix ~0.2 s) + probe run     (~2.9 s)
probe diagnostic rebuild 3.966 s + fixture4 run 0.537 s                         (covered-on-black added, dev only)
w72_probe denominators fixture4 (0.036 s) + w72_freeze --dev (0.242 s, 100 hashes)
w72_evaluate --dev --preflight-only                                             (0.26 s, PASS, zero launches)
w72_evaluate --dev …/results-dev1                                               (3.47 s, 29/34)
cmake -S tools/w72_integration -B …/W72-prospective-20261212/build               (1.992 s)
cmake --build … --target w72_probe_cand                                         (33.199 s)
w72_probe denominators ordinary (0.178 s) + thin-gap (0.348 s)  [freeze prep]
python tools/w72_freeze.py …                                                    (0.484 s, 153 hashes, prereg 23d648e7…)
python tools/w72_evaluate.py … --preflight-only                                 (0.316 s, PASS, zero launches)
python tools/w72_evaluate.py …/results                                          (19.758 s shell / 19.63 s internal, 62/80, exit 1)
sha256sum -c SHA256SUMS (in results)                                            (rc 0, 19 OK)
```

## Limitations and next significant blocker

- **Held-out fidelity is the decisive blocker, not the export.** The
  same production bake that scored PSNR 35.3 dB on W70's exact synthetic
  rig scores ~15 dB here, with MAE ~0.10–0.12 on both captures despite
  near-complete thin-gap coverage and exact denominators/topology.
  Covered-on-black silhouette pixels are only 1,094/34,995 (3.1%) and
  439/97,097 (0.45%) of the denominators, so they explain at most ~1 dB;
  the bulk is texture misregistration through the retained SfM poses
  and reconstructed geometry at the fine synthetic texture frequency
  (bake disagreement rejections 49k/178k per-view evaluations and
  pre-levelling seam colour errors 0.37/0.30 are the visible symptoms).
  The next significant step is a parent-owned diagnosis of pose/
  geometry registration residuals for texture sampling (e.g. per-view
  reprojection/residual attribution on these same retained inputs under
  a new freeze) — not retuning gates, atlas size or scale here.
- **Ordinary coverage 0.9627** fails ≥0.99: 1,403 triangle texels (3.5%
  of the largest component) are accepted by no bake view (single-ring
  40° capture; interior/hole surfaces). Thin-gap coverage is 0.99965
  under the same protocol, so this is capture-geometry-specific.
- Leakage is nonzero but tiny (1 and 4 texels, none from occlusion) —
  chosen-but-hidden disagreements between bake choice and the
  visibility re-test; the frozen zero gate fails as recorded.
- Seam levelling clamped 137 channel values on thin-gap (export
  warning); per-chart gains are large because chart-to-chart colour
  agreement before levelling is poor (seam error 0.30).
- Blender reports 3 + 7 normal-mismatch faces (of 28k/143k) where its
  smoothing disagrees with GLB normals — consistent with pinch/fragment
  vertices in the retained meshes; counts, UVs, extents and volumes are
  otherwise exact in Blender.
- Ordinary's signed volume is negative (−0.816125) in the PLY audit, the
  strict parser and Blender alike (consistent inward winding of the
  retained mesh); reported, not repaired — preserve export does not
  rewrite the source mesh, and orientation flips inside the export were
  0 on both captures.
- Density follows the `texture.cpp` convention (mesh-rendered depths of
  bake views), not the reconstruct stage's fusion-depth measurement;
  41% of triangles are sub-texel at the derived density on both
  captures, which bounds achievable texel-centre coverage resolution.
- Texture-only holdout only: geometry/cameras/depth are reused from the
  retained reconstruction, so held-out numbers measure colour transfer,
  never end-to-end release fidelity. Synthetic evidence only; no
  production default changed, nothing promoted, no release gate claimed.
