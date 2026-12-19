# W98 integration probe

Isolated CPU probe for the W98 texture-coverage diagnosis
(`Docs/07_validation/w98_preregistration.md`). It builds against the
exact unchanged W66/W65 stack and links the production candidate
geometry library (`w65_geom_cand`).

Modes:

- `run --ply P --rig sphere|ring|single --views N [--elevation-deg D]
  [--dir x,y,z] [--image-size 512] [--coverage-fraction 0.7]
  [--distance-factor 3] [--cells-per-unit 8] [--atlas-cap 2048]
  [--gutter 4] [--brute-stride 997] --out J [--texel-csv C]`
  Fresh development rig + procedural colours, production depth,
  atlas and bake, then the W98 per-texel coverage census
  (independent ray/facing/frustum attribution, instrumented parity,
  per-component and area weighting). No held-out views.
- `selftest` — hand-built classifier tables for every attribution
  bucket plus own-BVH vs brute-force ray checks on a known occluder.

Build (Windows/MSVC, from a W98 scratch build dir):

```text
cmake -S tools/w98_integration -B <W98-scratch>/build
cmake --build <W98-scratch>/build --config Release --target w98_probe_cand
```

The binary lands at `<build>/Release/w98_probe_cand.exe`.
