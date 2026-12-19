# W99 integration probe

Isolated CPU probe for the W99 paired synthetic camera-support
attribution (`Docs/07_validation/w99_preregistration.md`). It builds
against the exact unchanged W66/W65 stack and links the production
candidate geometry library (`w65_geom_cand`).

Modes:

- `run --ply P --rig sphere|yring|zring|single --views N
  [--elevation-deg D] [--azimuth-phase-deg D]
  [--target-covered-texels 131072] [--dir x,y,z] [--image-size 512]
  [--coverage-fraction 0.7] [--distance-factor 3] [--cells-per-unit 8]
  [--atlas-cap 2048] [--gutter 4] [--brute-stride 997] --out J
  [--texel-csv C]`
  Fresh development rig + procedural colours, production depth, ONE
  fixed geometry-only atlas (texelsPerUnit =
  sqrt(targetCoveredTexels / totalWorldArea), identical for every
  rig), production bake, then the W99 per-texel census for ALL covered
  texels (valid x geometric-paintable x interpolated-paintable
  cross-tab, independent ray/facing/frustum attribution, instrumented
  parity, per-component and area weighting, FN_depth depth-gap
  diagnostic). No held-out views.
- `selftest` — hand-built classifier tables for every attribution
  bucket (including the paintableInterp-without-paintableGeom G_*
  cells), own-BVH vs brute-force ray checks, geometry-density,
  farthest-depth and rig-equality/phase checks.

Build (Windows/MSVC, from a W99 scratch build dir):

```text
cmake -S tools/w99_integration -B <W99-scratch>/build
cmake --build <W99-scratch>/build --config Release --target w99_probe_cand
```

The binary lands at `<build>/Release/w99_probe_cand.exe`.
