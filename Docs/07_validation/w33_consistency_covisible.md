# W33 covisible consistency candidate — paired experiment

Opt-in `--consistency-covisible` (denominator-aware distinct-centre
admissions on top of the unchanged legacy rule; `surface::decideConsistencyVotes`
in `src/app/surface_stage.h`, wired in `src/app/reconstruct.cpp` with its
own fingerprints/diagnostics; defaults and legacy flags intact). Evidence
under `D:/ARCMesh/W33-consistency-covisible-20261212/` (METHOD,
PREREGISTRATION, REPORT, SUMMARY; frozen binary `a2168b7e…`).

## Verdict: not supported, not promoted

Fresh paired CPU controls (one align each, W29 camera gates unchanged,
candidate resumed from a byte copy of the legacy run so sweep/refine are
shared):

- Thin-gap: candidate recall .9563→.9910 (main-pole .741→1.000, small
  .687→.849, F@5 .978→.995) — but a **true gap bridge at 1×/2×voxel**,
  gap vertices 95→371, crossings 142→665, non-manifold 0→4 (frozen W29
  gate: legacy pass, candidate fail). Exactly the W32-warned trade.
- Ordinary: legacy recall .9977, candidate .9983 (neither 1.0);
  precision −0.0027; deterministic repeat byte-identical; W29 passes both.
- Closed: inconclusive — native align guard refused on the one frozen
  attempt (32/32 registered, 1 fold failed), no dense run, no retry.
- Low-support negative: correctly refused, no model.

W30's original range refusal and the W31 visible-population diagnostic
(visible/all near factors 1.155 thin-gap, 1.107 ordinary — the known
occlusion step) are reported separately in the evidence REPORT and are
unchanged. Next blocker: a separately preregistered successor must
address bridge admissions from scarce-unanimous pole depths without
tuning on these controls.

Reproduce tests: `arcmesh_pipeline_tests` (incl. "consistency
covisible"), `python -m pytest tests/tools/test_w33_consistency_runner.py tests/tools/test_w31_geometry_audit.py tests/tools/test_w32_stage_attribution.py -q`.
