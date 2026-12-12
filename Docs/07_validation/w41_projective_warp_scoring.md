# W41 projective-warp patch scoring — mechanism test (FAIL)

Evaluation-only, fast selected-pixel test of one preregistered
change inside the frozen W38 mechanism. Diagnostic only; no
production change. Evidence:
`D:/ARCMesh/W41-projective-warp-20261212/` (PREREGISTRATION.json
with code hashes frozen before any dev/eval scoring,
AMENDMENT-v1.md (serialization-only fix), REPORT.md, audit.json,
audit_dev.json, SHA256SUMS.txt). Tools:
`tools/w41_projective_warp_probe.cpp` (three arms: native
`arcmesh::scoreDepthHypothesis`, frozen W38 masked ZNCC, W41 =
W38 mask + per-sample projective warp through the constant
reference camera-z hypothesis plane; reuses the W38 probe
translation unit by inclusion, new code only in the W41 file),
`tools/w41_projective_warp_probe.py` (imports the W39 templates/
strata and W40 photometric transforms; orbit rendering; fresh
41xxx seeds), `tests/tools/test_w41_projective_warp_probe.py`
(13 tests). C++ selftest: 15 checks (8 reused W38 + 7 W41),
0 failures.

- Candidate: frozen W38 centre-connected mask and ZNCC, but each
  masked sample is unprojected at the hypothesis camera-z depth and
  projected into the source before sampling (no source-depth or
  oracle input). The existing native projective scorer
  `arcmesh::scorePlaneHypothesis` with n=(0,0,1) is its unmasked
  analogue: full-mask W41 matches it bit-exactly (936 checks, max
  diff 0.0) on parallel and nonparallel fixtures.
- Negative control: with equal intrinsics, parallel axes and
  coplanar centres the warp is exactly centre-projection-plus-offset
  (selftest max err 0.0 px; full-mask W41 == native exactly there).
  Eval fixtures therefore use converged orbit cameras (sources at
  azimuth +/-14 deg on a 2.20 m ring; reference render bit-identical
  to W39, unit-tested) where the measured warp is real: pooled
  RMS 0.280 px, mean 0.228 px, max 1.029 px over 2,197,567 warped
  samples; at the W41 winner, median mean-displacement 0.235 px.
- Fresh eval (analytic 41101 + realistic 41201, disjoint from
  W38/W39/W40 seeds): 230 in-range straddle baseline mistakes, 686
  baseline-correct controls, 132 occluded-subset mistakes.
  - Recovery to nearest plane: **60/230 = 26.1%** (gate >50%) — FAIL.
    W38 on same data: 61/230 = 26.5%.
  - Occluded subset: **22/132 = 16.7%** (gate >40%) — FAIL, below
    W38's 25/132 on identical pixels (paired flips gained 0, lost 3).
  - Control exact-plane preservation: 633/686 = 92.3% (gate >=95%)
    with **6 new control errors** (planar 1, slanted 1, texture 4) —
    FAIL. W41 churns 53 control planes vs W38's 44 (planar/slanted/
    sphere: W38 changes none, W41 changes 18/15/6). Previously-correct
    straddle pixels: W41 retained 66/105 vs W38 68/105.
  - Negatives: 0 new invented surfaces (13 inherited valid on
    no-truth under all arms; flat 90/90 invalid).
  - Out-of-range (separate): nearest rate base 12.2%, W38/W41 2.2%;
    median abs error 0.277 / 0.393 / 0.430.
- Paired flips on mistakes: gained 4, lost 5 (retained 56). Winner
  agreement: base-W38 same-plane 69.3%, base-W41 66.1%, W38-W41
  81.7% — the baseline did not match W41, so the null result is not
  a no-op artefact. Texture-edge accuracy improves in absolute terms
  (169/180 vs W38 130/180 correct sampled) but still yields 4 new
  control errors. Cost: W41 scorer 0.127 s vs W38 0.037 s pooled
  (per-sample projection ~3.4x), traces 0.26 s for 1,415 pixels.

Verdict: **FAIL_MECHANISM**. **Close hypothesis-side fronto warp
within the W38 mask**: translation error was not the binding term —
wrong-plane homographies align as well as the true plane, occluded
samples carry occluder colour at any sampling position, and warped
neighbouring planes churn exact control winners. Next falsifiable
step (separate failure, not another scoring tweak): preregister a
range test for the out-of-range stratum (extended inverse-depth
table or edge-plane out-of-range reporting, frozen native/W38
scorers, fresh seeds) gated on >50% out-of-range nearest recovery
at zero in-range denominator/control change. Probe trace: 0.26 s
for 1,415 pixels (three arms) vs W38's 0.11 s (two arms).
