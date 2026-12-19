# W100 integration probe

Isolated CPU probe for the W100 synthetic coverage diagnosis
(`Docs/07_validation/w100_preregistration.md`). It builds against the
exact unchanged W66/W65 stack and links the production candidate
geometry library (`w65_geom_cand`). The W99 census/classifier/rigs
are reused from `tools/w99_integration/w99_probe.cpp` by reference
and extended here with the FN_normal diagnostics; no production
source is changed and no GLB export is performed.

Modes:

- `run --ply P --rig sphere|doublecone|yring|zring|single --views N
  [--elevation-deg D] [--azimuth-phase-deg D]
  [--target-covered-texels 131072] [--dir x,y,z] [--image-size 512]
  [--coverage-fraction 0.7] [--distance-factor 3] [--cells-per-unit 8]
  [--atlas-cap 2048] [--gutter 4] [--brute-stride 997] --out J
  [--texel-csv C]`
  Fresh development rig (sphere at a fresh azimuth phase, or the
  12+12 Y/Z double cone) + procedural colours, production depth, ONE
  fixed geometry-only atlas (texelsPerUnit =
  sqrt(targetCoveredTexels / totalWorldArea), identical for every
  rig), production bake, then the W100 per-texel census: the W99
  valid x geometric-paintable x interpolated-paintable cross-tab and
  attribution, instrumented parity, independent-ray validation, plus
  per-texel raw/AW normal traces, W95 slot predicates, fold/neighbour
  measures, and — for FN_normal texels only — the geometric-normal
  shadow path (real depth/mesh/sample eligibility) and tap-centre
  source-surface support at the designated best geometric view. No
  held-out views; nothing is painted by the diagnostic.
- `selftest` — W99 classifier/geometry/rig tables plus nearest-hit
  BVH vs brute, tap classification, W95 predicates, AW cancellation
  and doublecone rig equality at phase 83.

Build (Windows/MSVC, from a W100 scratch build dir):

```text
cmake -S tools/w100_integration -B <W100-scratch>/build
cmake --build <W100-scratch>/build --config Release --target w100_probe_cand
```

The binary lands at `<build>/Release/w100_probe_cand.exe`.
