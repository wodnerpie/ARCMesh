# W39 source-side occlusion rejection — mechanism test (FAIL)

Evaluation-only, fast selected-pixel test of one preregistered
source-side occlusion hypothesis inside the frozen W38 masked
scorer. Diagnostic only; no production change. Evidence:
`D:/ARCMesh/W39-source-occlusion-20261212/` (PREREGISTRATION.json
with code hashes frozen before scoring, REPORT.md, audit.json).
Tools: `tools/w39_source_occlusion_probe.cpp` (three arms: native
`arcmesh::scoreDepthHypothesis`, frozen W38 masked ZNCC, W39 =
W38 + per-sample rejection), `tools/w39_source_occlusion_probe.py`
(fresh synthetic fixtures + gates), `tests/tools/test_w39_source_occlusion_probe.py`
(12 tests). C++ selftest: 13 checks, 0 failures.

- Candidate: unchanged W38 centre-connected mask; per source/sample,
  drop the sample iff an RGB-derived source depth — actual native
  sweep run at that required rounded source pixel (cached on
  demand, other views as native sources, identical plane table;
  never the candidate scorer, no evaluation-side input) — is known
  and closer than the hypothesis source-z by the production 2%
  margin. Unknown never drops; a source votes only with ≥5 kept
  samples (kept-reference variance ≥1e-4). With unknown depths W39
  reduces to W38 exactly (936 checks, max diff 0.0).
- Fresh eval (analytic 39101 + realistic 39201, disjoint from W38
  seeds): 229 in-range straddle baseline mistakes, 682
  baseline-correct controls, 91 occluded-subset mistakes.
  - Recovery to nearest plane: **85/229 = 37.1%** (gate >50%) — FAIL.
    W38 on same data: 80/229 = 34.9% (+5 net; 31 gained, 26 lost).
  - Occluded subset: **19/91 = 20.9%** (gate >40%) — FAIL, and worse
    than W38's 24/91 = 26.4% on identical pixels.
  - Control exact-plane preservation: 604/682 = 88.6% (gate ≥95%)
    with **38 new control errors** (sphere interior 16/90,
    texture-edge 10/175) — FAIL. Previously-correct straddle pixels:
    W39 retained 48/83 vs W38 54/83.
  - Negatives: 0 new invented surfaces (11 inherited valid on
    no-truth under all arms; flat 90/90 invalid).
  - Out-of-range (separate): nearest rate base 5.6%, W38 16.7%,
    W39 14.4%; median abs error 0.496 / 0.513 / 0.546.
- Votes removed: 712,873 of 1,934,640 examined samples (36.8%);
  4,372 source votes lost below min-kept. Drops are not concentrated
  on the occluded subset (41.7% there, 36.8% on controls).
- Why: demanded source-depth estimates are exact-plane on only
  67.9% of evaluable demanded pixels (median abs error 0.013,
  mean 0.098; within-1.5-steps 82.1%) — the native estimator's own
  edge errors transfer, fabricating drops on controls and missing
  true occlusions. Estimator cost dominated the trace: 4.11 s of
  4.37 s (120,290 demanded estimates, ~34 µs each); integrated
  full-map form ≈3× baseline sweep compute.

Verdict: **FAIL_MECHANISM** for per-sample source rejection fed by
native-sweep source depths. Next falsifiable step: corroborated
dropping (drop only when the estimator depth is closer *and* the
sample is photometrically inconsistent in that source at the
hypothesis), preregistered to recover >50% overall and >40%
occluded at ≥95% control preservation with 0 new errors; if that
still damages controls, move to hypothesis-side plane-warped patch
scoring. Probe trace: 4.37 s for 1,415 pixels (three arms +
estimator) vs W38's 0.11 s (two arms).
