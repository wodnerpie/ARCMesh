# W102 probe (evaluation only)

`w102_probe_base` links production `src/geometry/bake.cpp`;
`w102_probe_overlay` links the W101 overlay
(`tools/w101_integration/overlay/geometry/bake.cpp`, by reference,
unedited). `w102_probe_base_instr` / `w102_probe_overlay_instr`
link the instrumentation-only copies in `instr_base/` /
`instr_overlay/` (the same two bakes plus recording hunks that
write seam gains, seam pairs and gutter fills to
`$W102_INSTRUMENT_PATH` on the seam bake; they change no colour,
validity, source view or sample count). All other production TUs
are unchanged. One probe source serves all four executables;
`W102_VARIANT` (0/1/2/3, set by CMake) selects the linked bake and
the recorded variant name. The probe decision code never reads
component labels, truth, masks or other runs' misses; those exist
only in its measurement/census output, and the strict-footprint
counters use mesh geometry, views and the replica accepted list
only.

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
  inputs for `FN_normal` texels, tap/RGB measurement fields for
  replica-predicted changed texels, and W102 strict-footprint
  counters (active level taps and expanded pyramid-block pixels,
  classified own_tri/own_comp/foreign/none by incidence
  neg/grazing/front/unknownInc; zero-weight taps/views counted
  and skipped) as trailing CSV columns
  (`strict_active_level` ... `strict_expanded_none`, 32 fields,
  `-1` sentinel when not replica-predicted-changed).
  `--texture-dump` writes the seam-bake texture binary: magic
  `W102TEX1\n`, u32 width, u32 height, then per texel row-major:
  3xf32 rgb, u8 valid, u8 gutter, i32 sourceView, u8 sampleCount
  (little-endian host layout).
- `selftest` — tap classification, incidence-category and strict
  aggregation tables, pyramid block ranges, AW gate table, own-BVH
  vs brute nearest, procedural RGB determinism/range, blend
  replication, rig equality at phase 211. Exit 0 iff all pass.

For instrumented variants the evaluator sets
`W102_INSTRUMENT_PATH` to a unique per-launch path; the linked
bake writes the binary instrument file described in
`Docs/07_validation/w102_preregistration.md` section B on its
seam bake.

See `Docs/07_validation/w102_preregistration.md` for the frozen
definitions, gates and decision rule. CPU only; no GPU markers.
