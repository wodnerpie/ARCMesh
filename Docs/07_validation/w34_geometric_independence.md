# W34 geometric-independence candidate — paired experiment

Opt-in `--consistency-geo-independent` (triangulation-conditioned
distinct-centre admissions on top of the unchanged legacy rule;
`surface::decideGeometricConsistencyVotes` in `src/app/surface_stage.h`,
wired in `src/app/reconstruct.cpp` with its own fingerprints/diagnostics;
separate from W33, never stacked; defaults and legacy flags intact).
Evidence under `D:/ARCMesh/W34-geometric-independence-20261212/` (METHOD,
PREREGISTRATION, REPORT, SUMMARY; frozen binary `3507cc27…`).

## Verdict: not supported, not promoted

Fresh paired CPU controls (one align each, W29 camera gates unchanged,
candidate resumed from a byte copy of the legacy run so sweep/refine are
shared; thin-gap legacy resumed in place after an infrastructure kill,
see evidence amendments):

- Thin-gap: candidate recall .9303→.9970 (main-pole .360→.997, small
  .866→.955, F@5 .9639→.9983) — but a **true gap bridge at 2×voxel**
  (none at 1×), gap vertices 77→270, crossings 94→544. Decisive
  diagnostic: `geo_rejected_not_conditioned = 0` — on this ring rig
  every agreeing neighbour is already well-conditioned
  (U=(0.5·D/focal)/sinθ ≤ 2·voxel), so the rule admits the same
  sub-tolerance protruding depths as W33. Angular independence does
  not bound the signed depth offset the local tolerance permits.
- Ordinary: candidate recall **1.0** (legacy .9963) and deterministic
  repeat byte-identical, but precision .9667→.9507 (−0.0160, beyond the
  −0.002 tolerance) and components 30→54. W29 dense gate fails both
  arms (non-manifold); thin-gap W29 fails both arms too (legacy F@5).
- Closed: inconclusive — W29 camera gate refused after align
  (32/32 registered, centre RMS 5.95mm > 5.0mm), no dense, no retry.
- Low-support negative: correctly refused, no model.

W30's original range refusal (`depth_range_missing` on both arms) and
the W31 visible-population diagnostic (occlusion near-factors 0.866
thin-gap, 0.895 ordinary) are reported separately in the evidence
REPORT and are unchanged. Next blocker: a separately preregistered
successor must bound the signed depth offset along the reference ray
(e.g. fixed-tolerance conditioned corroboration / explicit free-space
veto) with analytic protrusion fixtures across sightline angle —
angular conditioning alone is refuted as sufficient on ring rigs.

Reproduce tests: `arcmesh_pipeline_tests` (incl. "consistency geometric
independence"), `python -m pytest tests/tools/test_w34_geometric_runner.py tests/tools/test_w33_consistency_runner.py tests/tools/test_w31_geometry_audit.py tests/tools/test_w32_stage_attribution.py -q` (49 passed).
