# W71 isolated CPU verification of actual application watertight GLB export

Paired verification of the **actual** application export
`arcmesh::app::surface::exportGlbChecked` (`src/app/surface_export.cpp`,
the CPU-only module W70 split out and proved on the preserve path)
under both policies — `preserve` and the optional `watertight` —
on identical caller inputs. W70 exercised preserve only; the
watertight body moved verbatim in W70 and is exercised here for the
first time through the application function.

Compliance: new files only under `tools/w71_*` and this report; no
prior file, `AGENTS.md`, or production file edited; nothing deleted
(including temp/test evidence); no commits/pushes/installs/downloads;
no GPU code executed (the probe exe was scanned for GPU markers and
contains none; Blender ran headless CPU-only, factory startup, no
render, no save); no reconstruction and no
real/closed/reserved/W5/blind inputs — every surface is a fresh
deterministic synthetic ORIGINAL textured mesh built in the probe.
All builds, compiler working directories, `TEMP`/`TMP`, Blender
config, and outputs are under fresh `D:/ARCMesh/W71-*` roots. No
background shells, no subagents, no user questions were used. No W29
gate change and no release claim (W29 below, separate).

## What was inspected first

- `src/app/surface_export.cpp::exportGlbChecked`: validates the
  policy string, runs `orientMeshConsistent` on a copy for **every**
  export (raw mesh never rewritten), swaps atlas slots whose source
  face was flipped, and for `watertight` refuses before any write
  when the oriented mesh is non-manifold/misoriented, then calls
  `fillBoundaryLoops` and only writes on `fill.ok`.
- `src/geometry/glb.cpp` provenance semantics: inferred faces are
  written as a **second primitive** of the same mesh — POSITION and
  NORMAL only (no UVs, no atlas slot), cap-local uint32 indices
  (3 vertices per fill triangle), material 1
  `ARCMeshInferredFill` (`baseColorFactor [1,0.35,0,1]`, no
  base-colour texture); `asset.extras` records `vertices`,
  `triangles` (observed/prim0 counts), `inferredFaces` (the fill
  triangle count), texture dimensions, `metric:false`, and source
  ids. The native validator (`validateGlb`) checks that fill
  primitive first-class (types, bounds, index range) and reports
  `hasFillPrimitive`/`fillTriangles`/`fillVertices`.
- `src/geometry/mesh_orient.cpp` refusal taxonomy, cross-checked
  against `tests/geometry/mesh_orient_tests.cpp` (open-box fill,
  non-manifold fan, 100-edge loop bound, pinched boundary,
  cap-crossing, observed-crossing, two-shell close). The W71
  controls target, respectively: inferred-area bound, the
  orientation-pass non-manifold gate in `surface_export.cpp`, and
  the observed-observed intersection audit — each expected to
  refuse **before any file is written**.
- `tests/geometry/glb_tests.cpp` inferred-fill tests (two-primitive
  labelling, cap-local indices, corrupt-fill rejection).
- The W70 harness (`tools/w70_integration`, `w70_evaluate.py`,
  `w70_glb_strict.py`, `w70_blender_check.py`,
  `Docs/07_validation/w70_cpu_export_split.md`): W71 reuses the same
  build pattern (W66/W65 stack via `add_subdirectory`, candidate
  geometry library `w65_geom_cand` + `w65_image`, the W61 overlay
  header so the `Mesh` layout matches) and the W70 strict parser's
  low-level decoding; no export implementation is duplicated.

## Method (frozen before the prospective run)

Probe `tools/w71_integration/w71_probe.cpp` builds six cases from
subdivided icospheres (level 3, 1,280 faces/sphere, radial normals),
charts each with the production `buildAtlasCompact` (512 target,
gutter 4, 150 texels/unit, 54° cone), fills a deterministic
UV-space texture (`w71-uv-smooth-v1`, all texels observed; dev and
prospective phases disjoint), and exports **both policies through
the actual `exportGlbChecked` on the same mesh/layout/texture**.
Cases (prospective `w71p1` parameters; dev `w71d1` disjoint):

| case | construction | watertight expectation |
|---|---|---|
| `closed` | closed icosphere | accept, **0 inferred** |
| `hole_small` | faces incident to one vertex removed (6-edge loop); 8 observed faces deliberately reversed; 2 of 6 loop vertices seam-duplicated in the atlas | accept, fill the loop |
| `separated` | holed sphere + disjoint closed sphere (gap ≈1.1) | accept, fill only the hole; **no bridge** |
| `large_hole_refuse` | hemisphere removed (54-edge loop) | refuse: inferred area > 25% of observed |
| `nonmanifold_refuse` | closed sphere + fin triangle on a manifold edge (1 non-manifold edge) | refuse at the orientation gate |
| `intersecting_refuse` | two closed spheres whose surfaces cross | refuse: observed crossings |

Per case the probe hashes the caller mesh (positions/normals/
triangles), atlas layout, and texture before/after **every** export;
refusal cases are aimed at a pre-written sentinel file (byte-exact
text `W71-SENTINEL-<case>-<spec>`) and, for the non-manifold
case, a second absent path. The independent oracle
(`tools/w71_oracle.py`) re-parses both primitives from the GLB
container up, welds by exact float32 position, and re-derives
topology, per-component volumes, cross-component triangles, areas,
layout correspondence, flipped-face winding/texture, and material/
extras provenance. Blender 5.2 factory headless import runs on the
filled `hole_small` watertight GLB.

Freeze: 119 files hashed (W71 tools, reused W70 parser, W66/W65
stack sources, production sources compiled into the linked
libraries, the four built binaries, `generated-tests.diff.log`,
`tasklist.exe`, Blender exe) with the full case/threshold config.
Prospective preregistration SHA-256
`ed2899b4c3953f7bfa098c213697c4fbb7f4c1a4b80919325fbc11d0733b1e29`;
zero-subprocess preflight PASS (`checked=119 expected=119`).
Single prospective run after the freeze; no tuning, no retries.

Dev rehearsal (before the prospective freeze, same frozen gates):
manual probe/oracle/Blender checks, then evaluator dev1
104/105 — one W71-harness defect (the `exportGlbChecked` symbol
scan looked in the stripped exe; the mangled symbol lives in the
linked `w71_surface_export.lib`, fixed evaluator-only), re-frozen
as dev2 (preregistration
`76999e82ecab2ac78e2464ec39f46d26c15e3bb84f3f36ad759d88f496f6c3cf`)
→ **105/105**. Unrelated W70/extraction/repo-test suites were not
rerun, per the assignment.

## Prospective result (`w71p1`): 105/105 primary gates pass, exit 0

Results under `D:/ARCMesh/W71-prospective-20261212/results/` with LF
`SHA256SUMS` (31 entries, 0 CR bytes, `sha256sum -c` rc 0, file
SHA-256 `3c101102ccc14b0b414eb93f435a0cccb315068de489c82510f50b9d7e1240d9`).

| case | preserve (actual export) | watertight (actual export) | independent oracle |
|---|---|---|---|
| `closed` 642×1280, atlas 430²/14 charts | 112,872 B, 879 V / 1,280 T, native ok | ok, 0 loops, **0 inferred**; file byte-identical to preserve | combined = prim0: boundary/nonmanifold/misoriented 0, Euler 2, volume 0.519093 |
| `hole_small` 642×1274 (6 removed), atlas 493²/15, 8 flips, loop seam verts 2/6 | 132,120 B, 905 V / 1,274 T, boundary 6 kept | ok, 1 loop filled, **4 inferred**, area 0.0197001 vs observed 4.04358 (0.49%); file 133,040 B | combined 1,278 T: boundary/nonmanifold/misoriented/duplicate 0, Euler 2, volume 0.769015; prim1 = ARCMeshInferredFill, loop-vertex violations 0 |
| `separated` 1284×2554, atlas 473²/28 | 161,152 B, 1,757 V / 2,554 T, boundary 6, 2 components | ok, 1 loop, **4 inferred**, area 0.0112112 vs 4.01333; file 162,072 B | combined 2 components [1280, 1278], Euler 4, per-component volumes 0.330154 / 0.210349 (both > 0), **cross-component triangles 0** |
| `large_hole_refuse` 642×640 (hemisphere), loop 54 | 73,104 B published, boundary 54 kept | **refused**: `inferred fill area 1.236436 exceeds 0.250000 of the observed area 1.756537` — sentinel byte-unchanged | preserve welded boundary 54 = raw; no watertight GLB |
| `nonmanifold_refuse` 643×1281, 1 fin | 108,920 B published, non-manifold 1 kept | **refused**: `the oriented mesh is not a valid orientable surface (non-manifold 1, misoriented 0 edges)` — sentinel unchanged, absent path still absent | preserve welded non-manifold 1 = raw |
| `intersecting_refuse` 1284×2560 | 172,820 B published, 2 components | **refused**: `40 observed face pairs are invalid (40 crossings, deepest penetration 0.0364949; …)` — sentinel byte-unchanged | preserve topology = raw per component |

Cross-policy/cross-check facts gated for every case: caller
mesh/layout/texture hashes identical before/after both exports;
preserve `inferredFaces` 0 and exactly one primitive; GLB prim0
vertices exactly the layout (position+UV float32 multiset, 0
mismatches) and prim0 triangles exactly the oriented observed
triangles; prim0 decoded data SHA-256 and embedded PNG SHA-256
**identical between preserve and watertight** on accepted cases
(observed geometry, UVs, and baked texture preserved bit-for-bit);
flipped faces repaired 8/8 with texture max error 0.00294 (gate
0.03; all faces ≤ 0.00415); extras (`vertices`, `triangles`,
`inferredFaces`, texture size, `metric:false`, source ids
`["7101","7102"]`) and materials match the decoded GLB; fill/observed
areas from independent decoding match the exporter's
`FillResult` areas to <1e-6 relative (gate 1e-4); combined winding
agreement 1.0 on every accepted watertight output (zero winding
failures); native `validateGlb` ok with empty errors on every
published GLB (max normal error ≤ 4.2e-8).

Blender 5.2.0 LTS headless factory import of the filled
`hole_small` watertight GLB (isolated config, no render/save):
1 object, 917 vertices, 1,278 polygons = 1,274 observed +
**4 `ARCMeshInferredFill`** (per-material polygon counts exact),
packed sRGB `baseColor` image 493², 0 UV-out, 0 non-finite, normal
mismatch 0, sorted extents error 0, signed volume 0.769015
(relative error 0.0 vs oracle), |det| = 1.

Working GLB paths (all under
`D:/ARCMesh/W71-prospective-20261212/results/cases/`):

- `closed_preserve.glb` / `closed_watertight.glb` — 112,872 B each,
  SHA-256 `ea472a796df2b44f913874606300ab7d88e6f5921fe0c205eba239ca65cec674`
  (byte-identical: watertight adds nothing on a closed input)
- `hole_small_preserve.glb` — 132,120 B,
  `640e9b7ccaf4545fe475ce3cd3c1ec0b915c1f346ae785ae3b400e1c2759f2f9`
- `hole_small_watertight.glb` — 133,040 B,
  `f3d69829adbdd6fc4e1f65926b94256c55a82823de53a3acbc7ba4e6f4b6751b`
- `separated_preserve.glb` — 161,152 B,
  `4a02aea3d8bc2907fc967d615b704e7b20f9b5db68f4cc705b049bb4e75c6109`
- `separated_watertight.glb` — 162,072 B,
  `9df195a755fcdd56d28db2aeae53e27d5059ebab6a225e16fa9ec0780026ecb6`
- `large_hole_refuse_preserve.glb` — 73,104 B,
  `656a8da0ee717edb3a6219bfb99a0ee590a10128a68313a8800637c41a6e186d`
- `nonmanifold_refuse_preserve.glb` — 108,920 B,
  `13cdb27adeb18cb83042fac0b97f8eaac46feb357f994a064467632d57cdcaac`
- `intersecting_refuse_preserve.glb` — 172,820 B,
  `bb15a501a5742c94f7e007fed9c9cfe1d557bd7609f7aabce4368c2db330b206`

Refusal-case watertight paths hold only the unchanged sentinels
(37/38/39 B). Dev (`w71d1`) rehearsal: 105/105, same verdicts
(hole 4 inferred/0.0233078, large-hole refusal 1.652032 > 0.25×2.103592,
intersecting 80 crossings), results in
`D:/ARCMesh/W71-dev-20261212/results-dev2/`.

**W29 gate separately, unchanged:** prospective separated-case
largest-component face share 1280/2558 = 0.500391 vs gate 0.99 —
below by design (two intentional components), not loosened, not
among the 105 primary gates, not retried.

## Files

New diagnostic files (LF, 0 CR bytes):

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w71_integration/CMakeLists.txt` | 2,188 | `b7ebbbf920c2d1321a6504631b614880966612d3a15782bc377382df190e764e` |
| `tools/w71_integration/README.md` | 1,843 | `eb89be9b4e5d4d989b6a83e92110fc29224a77eead71d4c48baff9c828e323ea` |
| `tools/w71_integration/w71_probe.cpp` | 49,838 | `2533edc9fbb35263af17b2ecae492ff1c4ff2595d17398f13097a4dcf0865666` |
| `tools/w71_freeze.py` | 14,089 | `12297794afd0a05c593bb5b21622dc31d7611f98e3fc01d78f83ecf774c1a37c` |
| `tools/w71_evaluate.py` | 53,270 | `da0ce12b03476a62a46692a5b42ba208b852f1a0fcbb6282c292a0f1545d8ec0` |
| `tools/w71_oracle.py` | 20,254 | `93b20d5e5ab8277b6b35cb730ee3381597813a86d43fe789d92c782ad609cef7` |
| `tools/w71_blender_check.py` | 7,812 | `ecd7d3ad0f0533a979863b56377239a035a3a72ef76def63b32fd6e02d1539df` |
| `Docs/07_validation/w71_watertight_export.md` | (this report) | — |

No other repo file was created or edited by W71 (the pre-existing
untracked `tools/__pycache__/` contains no W71 entries; all W71
Python ran with `PYTHONDONTWRITEBYTECODE=1`).

## Commands and timings

Every non-trivial shell command was wall-timed (bash `time`);
short grep/hash/listing/JSON-summary inspections were certainly
short and untimed. Slowest single shell command: the **dev build
31.713 s** (prospective build 31.426 s). Total timed shell time
≈ **89.4 s**.

```text
cmake -S tools/w71_integration -B D:/ARCMesh/W71-dev-20261212/build -G "Visual Studio 17 2022" -A x64        (2.231 s)
cmake --build <dev build> --config Release --parallel --target w71_probe_cand                                (31.713 s)
w71_probe_cand run w71d1 <manual1> <manual1.json>                                                              (0.692 s)
python tools/w71_oracle.py --spec w71d1 … manual1                                                            (1.024 s)
blender --background --factory-startup --python tools/w71_blender_check.py … (manual, dev filled GLB)         (2.394 s)
python tools/w71_freeze.py --root <dev freeze1> …                                                            (0.565 s)
python tools/w71_evaluate.py --preflight-only … dev freeze1                                                  (0.503 s, zero launches)
python tools/w71_evaluate.py --dev … dev freeze1 → results-dev1                                              (4.788 s, rc 1: 104/105, symbol-scan harness defect above)
python tools/w71_freeze.py --root <dev freeze2> …                                                            (0.495 s)
python tools/w71_evaluate.py --preflight-only … dev freeze2                                                  (0.516 s, zero launches)
python tools/w71_evaluate.py --dev … dev freeze2 → results-dev2                                              (4.683 s, rc 0: 105/105)
cmake -S tools/w71_integration -B D:/ARCMesh/W71-prospective-20261212/build …                                 (2.299 s)
cmake --build <prospective build> --config Release --parallel --target w71_probe_cand                         (31.426 s)
python tools/w71_freeze.py --root D:/ARCMesh/W71-prospective-20261212 …                                       (0.531 s, 119 hashes, prereg ed2899b4…)
python tools/w71_evaluate.py --preflight-only … prospective                                                  (0.516 s, PASS, zero launches)
python tools/w71_evaluate.py … prospective → D:/ARCMesh/W71-prospective-20261212/results                     (4.959 s, rc 0: 105/105; internal evaluator wall 4.386 s, slowest internal launch blender:hole_small 2.499 s)
sha256sum -c SHA256SUMS (in prospective results)                                                             (0.037 s, rc 0)
```

## Limitations

Synthetic evidence only: hand-built icosphere surfaces, production
atlas charting, an original UV pattern; no photographs, COLMAP
model, reconstruction, or real/closed/reserved/W5/blind input. The
filled caps here are small flat ear-clipped vertex-star holes (no
lifted/tent caps were needed: `liftedLoops` 0 on every accepted
case), so tent-cap, pinch, and cap-crossing refusal branches of
`mesh_orient.cpp` are covered by the existing repo tests cited
above, not re-proven by W71. The intersecting control's 40 crossing
pairs are geometric (components remain index-disjoint); Blender
was run only on the filled sample, per the assignment. The app
target was not built or run — W70 already proved that linkage; W71
links and calls the same production TU in the CPU probe. No
production default changed, nothing is promoted, and no release
gate is claimed.
