# W72 integration probe (evaluation only)

Isolated native CPU probe for the W72 real-pipeline handoff qualification.
It pulls the exact unchanged W66/W65 stack via `add_subdirectory`, links the
actual production export TU `src/app/surface_export.cpp` (target
`w72_surface_export`, same pattern as W70) and drives, on a frozen retained
PLY: production COLMAP loading (`loadColmapTextModel`, compiled into the
probe) + production `loadLevelView` (decode, pyramid-level selection,
scaled intrinsics incl. RADIAL distortion) → `View::finalise` convention
(pyramid + mesh-rendered occlusion depth) → derived texel density →
`buildAtlasCompact` → `bakeTexture` → `evaluateTexture` with held-out views
→ actual `exportGlbChecked("preserve")` → native `validateGlb` /
`readGlbGeometry` round-trip checks.

Modes: `denominators` (geometry-only freeze support: census + held-out
covered-pixel denominators; no image decode, no bake) and `run` (the single
retained evaluation path; bake and held-out view sets are disjoint by image
name). The thin stage wrappers finalised in `src/app/surface_stage.cpp`
cannot be linked here because that TU also contains the GPU sweep/fusion
paths (see W70); the probe mirrors their option settings exactly and calls
the same production geometry APIs. Nothing in production is modified.

Build (choose a fresh W72 build dir; VS2022, x64):

```text
cmake -S tools/w72_integration -B D:/ARCMesh/W72-diag-20261212/build -G "Visual Studio 17 2022" -A x64
cmake --build D:/ARCMesh/W72-diag-20261212/build --config Release --parallel --target w72_probe_cand
```

Outputs land under `<build>/Release/w72_probe_cand.exe`. All compiler
working directories, `TEMP`/`TMP`, Blender config and evaluation outputs
stay under fresh `D:/ARCMesh/W72-*` roots (set by the evaluator).
