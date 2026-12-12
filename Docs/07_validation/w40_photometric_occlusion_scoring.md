# W40 photometrically-corroborated source occlusion rejection — mechanism test (FAIL)

Evaluation-only, fast selected-pixel test of one preregistered
change inside the frozen W39 mechanism. Diagnostic only; no
production change. Evidence:
`D:/ARCMesh/W40-photometric-occlusion-20261212/` (PREREGISTRATION.json
with code hashes frozen before any dev/eval scoring, REPORT.md,
audit.json, audit_dev.json, SHA256SUMS.txt). Tools:
`tools/w40_photometric_occlusion_probe.cpp` (four arms: native
`arcmesh::scoreDepthHypothesis`, frozen W38 masked ZNCC, W39
depth-only source rejection, W40 = W39 + photometric corroboration;
reuses the W39 probe translation unit by inclusion, new code only
in the W40 file), `tools/w40_photometric_occlusion_probe.py`
(imports the W39 driver for fixtures/strata; fresh 40xxx seeds;
preregistered source-view brightness transforms), 
`tests/tools/test_w40_photometric_occlusion_probe.py` (14 tests).
C++ selftest: 23 checks (13 reused W39 + 10 W40), 0 failures.

- Candidate: a W39 depth candidate (native-sweep estimated source
  depth known and closer than hypothesis source-z by the 2% margin)
  is dropped only with independent local photometric evidence: an
  affine `ref = a*src + b` model fitted **only on depth-consistent
  anchor samples** of the same source/hypothesis (candidates
  excluded, so a sample cannot move its own expected value or
  delete its own residual to improve its fit) must be admissible
  (>=5 anchors, anchor variances, a>0, anchor RMS <= 0.5*std) and
  the sample residual must exceed max(4*anchor RMS, 0.04) — the
  floor derived before eval from the frozen noise model (~4.7x
  residual sigma), the RMS term scaling with anchor misfit. No
  admission model => no drop (fail closed to W38). Affine fitting
  makes it brightness-gain/offset invariant; eval source views
  additionally carry preregistered gain/offset/gradient transforms.
  Anti-circularity selftested explicitly: at a far wrong plane W39
  dropped 10 samples, W40 dropped 0; false-closer-for-all at the
  true plane: W39 dropped 25/25, W40 vetoed 25/25 (= W38 exactly).
  All four arms share one estimator cache (W39 drops = W40 depth
  candidates = 696,328 on eval, identical estimates).
- Fresh eval (analytic 40101 + realistic 40201, disjoint from
  W38/W39 seeds): 226 in-range straddle baseline mistakes, 687
  baseline-correct controls, 100 occluded-subset mistakes.
  - Recovery to nearest plane: **66/226 = 29.2%** (gate >50%) — FAIL.
    W38 on same data: 60/226 = 26.5%; W39: 81/226 = 35.8%.
  - Occluded subset: **13/100 = 13.0%** (gate >40%) — FAIL, below
    W38's 15/100 and W39's 29/100 on identical pixels.
  - Control exact-plane preservation: 649/687 = 94.5% (gate >=95%)
    with **9 new control errors** (sphere interior 5/89, planar 2,
    texture-edge 2) — FAIL, though far better than W39's 604/687
    with 38 new errors on the same sample. Previously-correct
    straddle pixels: W40 retained 31/51, same as W38 (W39 32/51).
  - Negatives: 0 new invented surfaces (8 inherited valid on
    no-truth under all arms; flat 90/90 invalid).
  - Out-of-range (separate): nearest rate base 10.0%, W38/W40 8.9%,
    W39 6.7%; median abs error 0.709 / 0.526 / 0.527.
- Corroboration barely binds: W40 dropped 1,986 of 696,328 depth
  candidates (0.29%); 97.7% were no-evidence (anchor model
  inadmissible), only 2.1% photo-tested. Protection does bind on
  correct hypotheses (at the base-winner plane on controls:
  461 vetoed vs 5 dropped of 466 candidates) — which cuts new
  control errors 38 -> 9 — but it vetoes true occlusions too
  (275/71,909 candidates dropped on the occluded subset, all planes).
  At straddle patches the anchors themselves carry fronto-warp
  error, so the anchor gate/threshold rules the model inadmissible
  or too loose exactly where rejection is needed. Estimator cost
  unchanged from W39: 3.97 s of the 4.33 s four-arm trace
  (115,957 demanded estimates, cache shared).

Verdict: **FAIL_MECHANISM**. **Close source-side per-sample
rejection** (W39 depth-only and W40 corroborated): the estimator
ceiling (70.6% exact-plane on demanded pixels) and anchor
contamination are family properties, not one constant. Next
falsifiable step (hypothesis-side, no source depths): plane-warped
patch scoring within the frozen W38 mask — per-sample projective
warp at the hypothesis plane, same masked ZNCC — preregistered on
fresh seeds against the identical gates (>50% overall, >40%
occluded, >=95% controls with 0 new errors, beats W38 same-sample);
if it fails any gate it is rejected in one test. Probe trace:
4.33 s for 1,415 pixels (four arms + shared estimator) vs W39's
4.37 s (three arms + estimator).
