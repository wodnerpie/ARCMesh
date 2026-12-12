# W42 bounded inverse-depth range extension — mechanism test (FAIL)

Evaluation-only, fast selected-pixel test isolating search range
from scoring. Diagnostic only; no production change. Evidence:
`D:/ARCMesh/W42-range-extension-20261212/` (PREREGISTRATION.json
with code hashes frozen before any dev/eval scoring,
AMENDMENT-v1.md serialization crash fix, AMENDMENT-v2.md fixture
visibility fix, REPORT.md, audit.json, audit_dev.json,
audit_dev_before_fixture_fix.json, SHA256SUMS.txt). Tools:
`tools/w42_range_extension_probe.cpp` (three arms: native
`arcmesh::scoreDepthHypothesis` over the original table, the same
native scorer over one extended table, frozen W38 masked ZNCC over
the extended table as paired diagnostic; reuses the W38 probe
translation unit by inclusion), `tools/w42_range_extension_probe.py`
(imports W39 templates helpers, W40 photometric transforms and W41
orbit cameras; fresh 42xxx seeds; new near/far excluded layouts),
`tests/tools/test_w42_range_extension_probe.py` (9 tests). C++
selftest: 16 checks (8 reused W38 + 8 W42), 0 failures.

- Candidate: `ceil(0.25*47) = 12` added planes per side at the
  original inverse-depth spacing (geometry-only derivation, no
  truth labels), 48 -> 72 planes, extended bounds
  [1.385344, 3.729303] m. Original planes preserved bit-identically
  (values/order; in-trace audit 0 mismatches over 89,280
  plane-pixels). Identical table for every pixel, no oracle gating.
  Tie priority: originals first, then near-added, then far-added
  edge-closest-first; strictly lower cost wins.
- Fresh eval (analytic 42101 + realistic 42201, disjoint from
  W38-W41 seeds): 640 excluded samples (320 near, 320 far;
  interior 360, boundary 280), 626 baseline-correct exact controls,
  180 negatives.
  - Recovery to true nearest extended plane over ALL excluded:
    **285/640 = 44.5%** (gate >50%) — FAIL. analytic 39.7%,
    realistic 49.4%. Covered-only 285/559 = 51.0%; remaining
    beyond-extension 81/640 = 12.7% counted as failures (near 65,
    far 16), never endpoint successes.
  - Near 130/320 = 40.6%, far 155/320 = 48.4%; interior
    224/360 = 62.2% (68.7% of covered) vs boundary
    61/280 = 21.8% (26.2% of covered). Photometric loss among
    covered non-recoveries (274): rank>1 cost 217, invalid 48,
    nearest-no-support 9, rank-1-not-recovered 0. Rank of true
    plane: median 1, p90 26.
  - Baseline winner position on excluded: edge plane only
    24/640, interior 551, invalid 65 — recovery does not depend
    on edge clamping (45.8% edge vs 49.7% interior).
  - Controls: **16 changed winners, all 16 new errors** (gate
    zero) — FAIL (planar 2, slanted 6, sphere 8). Added planes
    strictly beat originals on periodic texture; tie priority
    protects ties, not aliases.
  - Negatives: 0 invented (13 inherited valid all arms).
  - W38-over-extended (diagnostic): 306/640 recovered, 40 changed
    controls / 22 new errors.
  - Cost: ext scorer 0.100 s vs base 0.067 s pooled (1.489x,
    theory 1.5x); trace 0.35 s for 1,860 pixels.

Verdict: **FAIL_MECHANISM**. **Close blind table extension**:
coverage failure is only 12.7% at this budget; the binding term
is boundary photometric loss with the true plane in the table
(the W37 straddle ambiguity W38-W41 already failed to move),
and extension damages exact controls. Next falsifiable step is
upstream, not another scoring/extent tweak: audit whether the
production sparse-support range derivation covers the W37
outside-range truths at all (quantile+margin audit on retained
W36/W37 artifacts, no sweep rescoring). If sparse support covers
but the chosen range excludes, a range-policy fix is justified;
if support itself misses, close the sweep range front and report
out-of-range planes as unsupported. Probe trace: 0.35 s for
1,860 pixels (three arms, 72-plane table) vs W41's 0.26 s for
1,415 pixels (48-plane table).
