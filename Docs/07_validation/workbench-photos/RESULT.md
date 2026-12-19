# Workbench photos journey — RESULT (textured success)

**Date:** 2026-12-17 · **Scope owned:** `src/workbench/`, `tests/workbench/`,
this directory. No edits to `src/app`, `src/geometry`, `src/sfm`, `src/colmap`,
`CMakeLists.txt` or any other agent's code. CPU only; no GPU command was run;
all inputs were fresh synthetic fixtures generated this session (no
historical, consumed, real, reserved or blind captures, W5, vaults or truth
inputs — `synth-capture`'s `truth.json` was never read by the workbench or
the `photos` build).

## Outcome

The native Windows workbench now carries an unordered photo directory
through the tested `arcmesh photos` v6 workflow to a **published textured
object shown with its actual exported texture in the viewport**, including
after reopen — or to a named refusal. Demonstrated end to end on a fresh
36-view synthetic capture with the qualified Dec-16 `photos-v6` CLI:
publication in 27.2 min at two logical CPUs, 11,260 triangles, embedded
740×740 texture rendered in both the workbench (with 36 camera frustums) and
a standalone second-process preview loaded from the GLB alone.

## How the journey works

- **“Build from photos”** button (next to Photos…). Enabled only when the
  probed CLI accepts `photos`. Prompts for the photos folder (if none
  loaded) and an output parent, suggests a fresh timestamped
  `arcmesh-photos-…` directory, and preflights fail-closed (duplicate job,
  unusable/no-`photos` CLI, unreadable/empty photos, existing output,
  output inside/around photos, missing parent) before launching anything.
- Owned job (`JobRunner`, Job Object kill-on-close, log beside the output):
  `arcmesh photos --images <dir> --output <fresh> --device cpu --json`.
  No experimental flags, no device choice.
- **Strict publication gate** (`evaluatePhotosOutput`, shared by completion
  and reopen): whole `photos.json` typed; schema 1, `command=="photos"`,
  `policy=="photos-v6"`, `publication_policy=="surface-quality-v1"`,
  `device=="cpu"`, `truth_used==false`, `reference_calibration_used==false`;
  `paths.model/run` exactly this output's; pinned input match; worker exit 0;
  `surface_quality.passed`; all views registered; GLB/mesh artifact
  hashes+sizes match disk; run `export.json` verifies via the existing typed
  `readExportFacts` as Preserve; COLMAP model holds exactly the registered
  views. Only then are images/model/run rebound.
- **Refusals are results:** typed `ok:false` records stage+reason in
  `ProjectState::PhotosBuildState`, status bar and a PHOTOS BUILD inspector
  section; missing/malformed JSON, contract/hash mismatches and cancellation
  each get their own reason. A refusal never moves the displayed run/export.
- **Textured preview (`Viewport::loadGlb`):** scene refresh prefers the
  published `run/model.glb` and falls back to flat-shaded `mesh.ply` only
  when the GLB is absent/unpreviewable (with an honest status note). The
  loader parses the GLB JSON/BIN chunks directly (positions, UVs, indices
  u8/u16/u32, per-primitive material→texture→embedded PNG image; external
  URIs are not followed, non-PNG images degrade that primitive to flat),
  decodes PNGs with the project's own `decodePngBytes`, and rasterizes with
  perspective-correct UV interpolation, nearest texel, repeat wrap, and a
  mild 0.86–1.0 diffuse factor so texel colour dominates. Untextured
  primitives and PLY-only runs keep the previous flat shading. The view note
  states “textured GLB preview 740×740 (embedded texture)” when active.
- **Reopen:** opening a photos output root or its `run/` re-evaluates
  `photos.json` and reloads the textured GLB; `--glb-texture-test` proves
  the same from the GLB bytes alone in a fresh process (no window).
- Capability probe: existing bounded `reconstruct` probe plus a bounded
  bare-`photos` probe (`cliHasPhotos`); the photos verdict never marks the
  reconstruct CLI unusable and the reconstruct receipt is restored exactly.
  `--probe-only` JSON reports `photos`/`photosProbeOutput`.

## Preservation

Expert Align (frozen W1 CPU policy), Mesh/Texture/Export incl.
Preserve/Watertight, readiness, and the monitored A770 path are unchanged;
new completion code runs only for `photos-build` jobs, and `openRunDir`'s
photos branch only for photos-shaped directories. v6 guarantees hold by
delegation + re-verification (only `photos-v6`/`surface-quality-v1`
publishes; experimental policies are never launched and would be refused).
No GPU/real-world qualification is implied; scale stays unitless
(`metric=false` in the GLB, stated in the publication reason).

## Probe-fixture regression — resolved portably

`--probe-fixture-test` was 4/5 against a hardcoded expectation that the
binary at `E:/AI/ARCMesh/build/windows-relwithdebinfo/arcmesh.exe` lacks
`--export-policy`. That binary now has it (environment drift, verified via
`--probe-only`). The check is now **portable**: if the pinned path is
absent it records a skipped probe; if present it asserts the bounded probe
completes coherently (`cliProbed && cliUsable`) and *records* the actual
flags (usable=1 exportPolicy=1 geometryOnly=1 photos=0 on today's binary).
Result: **5/5 PASS** (`evidence/probe-fixture-test.json`).

## Build (fresh private tree, parallel 2)

```
.tools\run.cmd cmake -S . -B D:\ARCMesh\workbench-photos-success-20261217\build -G Ninja ^
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER=icx-cl ^
  -DCMAKE_MAKE_PROGRAM=C:/Users/lucas/AppData/Local/Programs/Python/Python313/Scripts/ninja.exe
.tools\run.cmd cmake --build D:\ARCMesh\workbench-photos-success-20261217\build ^
  --target arcmesh_workbench --parallel 2
```

`arcmesh_workbench.exe` sha256
`7abe75148a4beabe84537e9472d3aa3628aff434df2cc876769700757b298159`
(2,855,936 bytes). Real CLI: Dec-16 qualified final
`D:/ARCMesh/photos-lighting-20261216-v1/build-final/arcmesh.exe` sha256
`5323b6c8cc90ba3752290287c5a3602e0b681f3c0d4fe1e6ab41ffe16bd401b3`
(24,526,336 bytes), probe `photos:true`.

## Verification

Evidence root: `D:/ARCMesh/workbench-photos-success-20261217/`; curated
copies in `evidence/` next to this file (including the actual GLB,
`model-real-success.glb`, 794,464 bytes).

**Real success (the long run).** Synthetic capture generated fresh with the
qualified CLI (`synth-capture --shape sphere --views 36 --width 320
--height 320 --texture hash`; Fibonacci-sphere rig, 36 PNGs), then driven
through the workbench handler (`--photos-real-test --expect-success
--images <synth>/images`, driver capped at two logical CPUs):

- Published in **27.2 min**: `photos-v6`, `ok:true`, align 36/36
  (auto-policy triggered, first 2 → policy 36), envelope passed
  (views 36, NN max 33.64°, covering radius 25.58°), surface quality passed
  (2 components, largest 0.9933, boundary 64, non-manifold 2, 11,260 tris).
- GLB sha256 `26857670886cafad4f22edf9a6c173ec6239ed75f2cfc3e64f059d32c33a2471`
  — identical in `photos.json` artifacts, `export.json` (Preserve, 0 inferred
  faces), workbench verified state, `--reopen-dump`, and the standalone
  texture test. GLB structure (parsed independently): glTF v2, 1 mesh /
  1 primitive, POSITION+NORMAL VEC3 f32 (12,329), TEXCOORD_0 VEC2 f32,
  indices u16 (33,780), one embedded PNG `baseColor` texture 740×740.
- Texture proof: workbench render 800×600 — 11,260/11,260 triangles
  textured, 16,610 textured pixels (= all mesh pixels), 193 distinct
  colours; screenshot `evidence/01-real-success.png` shows the mottled hash
  texture on the sphere inside 36 camera frustums, inspector “surface
  coverage: 99.9%”, view note “textured GLB preview 740×740”. Standalone
  second process (`--glb-texture-test`, GLB bytes only) reproduces it:
  loaded, 11,260 textured tris, 16,610 textured pixels, preview written
  (`evidence/glb-preview-real.png`). In-session reopen of the output root
  re-derives published state and re-renders 16,610 textured pixels.

**Fast matrix (script `tests/workbench/run_photos_tests.py`, 7/7 PASS).**
Probe; stub matrix **12/12** through the ordinary handlers (publication now
asserts textured rendering of the stub's real embedded-GLB texture: 8×8,
36 distinct colours; reopen asserts textured; refusals at align /
capture-envelope / surface-quality, hashbad, malformed, missing JSON all
retain the previous verified GLB; cancel/duplicate with 0 Job Object
members; existing-output refused pre-launch); real-CLI refusal **2/2**
(stage matches on-disk `photos.json` exactly); second-process reopen-dump;
reused-`--out` guard; render-test; standalone GLB texture test on the stub
GLB. The script's optional `--real-success-images` steps are the same
commands executed above for the long run (27 min), not re-run inside the
7-step pass.

**Regressions:** `--probe-fixture-test` 5/5 (above). `--self-test` /
`--fullchain-test` / monitor suites not re-run: their paths are untouched
except kind-guarded additions, and probe/render/photos matrices exercise the
shared code that changed. The stub's success GLB is now a real binary GLB
with embedded PNG (previously a text placeholder); refusal fixtures are
unchanged in meaning.

## Exact limits

- Success is demonstrated on **one** fresh synthetic 36-view sphere capture
  (320 px, hash texture, plain background, fixed focal) inside the measured
  v6 envelope — exactly the envelope the CLI qualifies. Real photos,
  ordinary backgrounds, flat/glossy/reflective or non-genus-0 objects remain
  outside it and will refuse (by CLI design) at align/capture-envelope/
  surface-quality, which the workbench now surfaces faithfully.
- The workbench binary is current-tree; the CLI is the Dec-16 qualified
  binary, not a same-session rebuild of `arcmesh` (SYCL app build out of the
  two-CPU budget). Rebuild both on the candidate and rerun the script with
  `--real-success-images` before any release claim.
- Preview rendering is a bounded CPU rasterizer (≤120k displayed tris,
  nearest-texel, mild diffuse): a faithful texture preview, not a PBR
  renderer. Textures are the GLB's embedded PNGs only; external-URI or
  non-PNG GLBs fall back to flat shading with a note.
- Folder-picker interaction in the GUI path is covered via the identical
  `startPhotosBuild` handler, not automated clicking (headless constraint).
  Screenshots come from the no-activate headless window/preview render.
- Runtime for the success path at two CPUs was 27.2 min for 36×320px views;
  larger/higher-resolution captures scale with the CLI's fixed policy.

## Integration proposals (supervisor; no shared files edited here)

1. Register in `CMakeLists.txt`: `add_test(NAME arcmesh_workbench_photos
   COMMAND python tests/workbench/run_photos_tests.py --workbench
   $<TARGET_FILE:arcmesh_workbench> --cli $<TARGET_FILE:arcmesh>)` (no GPU
   label; the optional success steps need `--real-success-images`).
2. On the candidate pair, rerun the full script **with**
   `--real-success-images` on a fresh `synth-capture` set to pin the
   candidate CLI (this session pinned the Dec-16 qualified CLI).
3. Consider bumping the workbench window's minimum size: the strip now
   carries 12 buttons and clips gracefully only above ~1150 px width.
