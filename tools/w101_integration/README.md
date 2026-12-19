# W101 probe (evaluation only)

`w101_probe_base` links production `src/geometry/bake.cpp`;
`w101_probe_overlay` links `overlay/geometry/bake.cpp` (a copy of
production `bake.cpp` plus exactly the two frozen AW-fallback hunks:
per-vertex oriented area-weighted normal precomputation, and the
retry loop at the original `candidates.empty()` site requiring the
geometric front-facing floor plus every production visibility,
depth, mesh, sampling, weight, disagreement, blend and seam rule).
All other production TUs are unchanged. One probe source serves both
executables; `W101_VARIANT` (0/1, set by CMake) only selects the
linked bake and the recorded variant name. The probe decision code
never reads component labels, truth, masks, other runs' misses or
W100 tiers; those exist only in its measurement/census output.

## Modes

- `run --ply P --rig sphere|doublecone|single --views N
  [--elevation-deg D] [--azimuth-phase-deg D] [--dir x,y,z]
  [--target-covered-texels N] [--image-size 512]
  [--coverage-fraction 0.7] [--distance-factor 3] [--atlas-cap 2048]
  [--gutter 4] [--brute-stride S] --out J [--texel-csv C]
  [--texture-dump B]`
  Fixed geometry-only atlas (`texelsPerUnit = sqrt(131072 /
  totalWorldArea)`, production `buildAtlasCompact`), independent
  own-BVH ray-rendered procedural RGB + depth views, production
  `buildPyramid`, this variant's `bakeTexture` with
  `levelSeams=false` (pre-seam) and defaults (seam), probe census
  with candidate-replication parity, W100-style shadow/tap tier
  inputs for `FN_normal` texels, and tap/RGB measurement fields for
  replica-predicted changed texels. `--texture-dump` writes the
  seam-bake texture binary: magic `W101TEX1\n`, u32 width, u32
  height, then per texel row-major: 3xf32 rgb, u8 valid, u8 gutter,
  i32 sourceView, u8 sampleCount (little-endian host layout).
- `selftest` — tap classification, AW gate table, AW fold
  cancellation, own-BVH vs brute nearest, procedural RGB
  determinism/range, blend replication, rig equality at the given
  phase constants. Exit 0 iff all checks pass.

See `Docs/07_validation/w101_preregistration.md` for the frozen
definitions, gates and decision rule. CPU only; no GPU markers.
