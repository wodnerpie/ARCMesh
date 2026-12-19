# W68 isolated mesh-to-textured-GLB qualification (evaluation only)

Standalone CMake project. It does not include or modify the production
build and does not copy or fork any runner: it pulls in the exact
unchanged `tools/w66_integration` project (which pulls in
`tools/w65_integration` — candidate/baseline workers, the exact W60
supervised Job-zero launcher `tools/w60_runner.cpp`, per-variant
production geometry libraries and repo regression tests).

The only new native code is `w68_probe.cpp`, built twice
(`w68_probe_cand`, `w68_probe_base`) against the two geometry-library
variants:

- `genfield <spec> --gen-out <path>` — writes a fresh AMTS v1 field: the
  union (min) of a main sphere and a separated smaller sphere SDF,
  sampled in observed-band mode with the production analytic sampler.
  Specs `w68d1` (dev) and `w68p1` (prospective) are disjoint from every
  W65/W66 spec.
- `texture <ply> <glb-out> <json-out>` — drives a published PLY through
  the production seam in the order of `src/app/texture.cpp` using the
  geometry APIs of `tests/geometry`: `readPly` → `auditMesh` →
  `buildAtlasCompact`/`validateAtlas` → `bakeTexture` from explicit
  synthetic test cameras (production `syntheticCameras` rig; 12 bake
  views, the 13th held out for evaluation only) coloured by an original
  world-space RGB pattern (`w68-smooth-sin-checker-v1`, defined in the
  probe) → `evaluateTexture` → preserve-policy export
  (`orientMeshConsistent` + layout winding swap, mirroring
  `surface_stage.cpp` `exportGlbChecked`) → `writeGlb`, then the native
  `validateGlb`/`readGlbGeometry` round trip compared exactly. No
  reconstruction, photograph, COLMAP model or reference truth is used.

Build (choose a fresh binary dir under `D:/ARCMesh/W68-...`):

```text
cmake -S tools/w68_integration -B <W68_BUILD> -G "Visual Studio 17 2022" -A x64
cmake --build <W68_BUILD> --config Release --parallel
```

No GPU/SYCL/DirectX linkage: psapi plus `windowscodecs`/`ole32`/`bcrypt`
via the production image library (CPU PNG encoding). The evaluator is
`tools/w68_evaluate.py` (freeze: `tools/w68_freeze.py`); independent
strict GLB parsing is `tools/w68_glb_strict.py` and the optional Blender
import check is `tools/w68_blender_check.py`. See
`Docs/07_validation/w68_native_glb_qualification.md`.
