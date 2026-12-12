# W38 boundary-aware patch scoring — mechanism test (FAIL)

Evaluation-only, fast selected-pixel test of one preregistered
boundary-aware RGB patch-scoring hypothesis for the native CPU plane
sweep. Diagnostic only; no production change. Evidence:
`D:/ARCMesh/W38-boundary-sweep-20261212/` (PREREGISTRATION.json,
AMENDMENT-v2.md, REPORT.md, audit.json). Tools:
`tools/w38_boundary_sweep_probe.cpp` (baseline = actual
`arcmesh::scoreDepthHypothesis`; candidate = masked ZNCC diagnostic),
`tools/w38_boundary_sweep_probe.py` (fresh synthetic fixtures +
gates), `tests/tools/test_w38_boundary_sweep_probe.py` (9 tests).

- Parity (G0): full-mask candidate == native scorer exactly
  (max diff 0.0, 936 checks × 2 fixtures); baseline replication ==
  `sweepPlanes` on every pixel (fronto/slanted/flat). Selftest 0
  failures.
- Candidate (v2, frozen before eval seeds): centre-connected RGB
  support in the 5×5 patch (4-connected; step ≤0.30 and distance to
  centre ≤0.30 in linear RGB), fallback to the full patch if
  <5 samples or component variance <1e-4. Tau unchanged from the
  a-priori derivation; no sweep.
- Fresh eval (analytic seed 38101 + realistic seed 38201, disjoint
  slabs/spheres with thin gap, slanted/planar interiors, checker
  texture edges, flat/no-truth negatives): 238 in-range straddle
  baseline mistakes, 688 baseline-correct controls.
  - Recovery to nearest plane: **81/238 = 34.0%** (gate >50%) — FAIL.
  - Control exact-plane preservation: 659/688 = 95.8% (gate ≥95%);
    0 new control errors (texture-edge shifts stay depth-accurate).
  - Negatives: 0 new invented surfaces (flat 90/90 invalid both).
  - Out-of-range truth (separate): candidate nearest rate 13.3%
    vs baseline 8.9%; cannot recover out-of-range planes by design.
- Exploratory: recovery 45.4% unoccluded-in-source vs 17.5%
  occluded-in-source; component cuts in 227/238 mistakes, so
  reference-side restriction alone is not the binding fix.

Verdict: **FAIL_MECHANISM** for centre-connected reference support as
the straddle fix. Next falsifiable step: per-sample source-side
occlusion support rejection within the masked scorer, preregistered
to recover >50% overall and >40% of the occluded subset at ≥95%
control preservation. Probe trace: 0.11 s for 1415 pixels (both
scorers); integrated candidate ≈0.7× baseline photometric work.
