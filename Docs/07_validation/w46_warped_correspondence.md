# W46 viewpoint-warped correspondence diagnostic — positives pass, repeated control fails the frozen gate

Evaluation-only. One mechanism tested on the preserved W45 corrected
matcher: fixed observed subpixel templates warped through an explicit
local plane (plane through the predicted point; normal by PCA of the
16 nearest reliable solved-track neighbours, self excluded; rays
undistorted, intersected with the plane, projected with distortion).
Target-only search, reverse cycle from the actual winner, all W45
downstream gates/thresholds unchanged. Retained W36 synthetic RGB +
solved geometry only; W45 paired read-only; W43 subset post hoc only.
No blind scoring: the frozen gate failed (below), so no eligible-pair
pass, no subset fraction and no bounds movement were produced, and no
unmatchability claim is made.

Evidence: `D:/ARCMesh/W46-warped-correspondence-20261212/`
(PREREGISTRATION.json, controls.json, controls_pairs.jsonl, REPORT.md,
audit.json blind refusal, SHA256SUMS.txt). Tools:
`tools/w46_warped_correspondence.py`,
`tests/tools/test_w46_warped_correspondence.py` (15 analytic tests;
55 passed with the W45/W44/W43 suites before the freeze).

## Analytic parity and discrimination (synthetic, pre-freeze)

- Identity cameras (pinhole and distorted): warped displacements equal
  integer offsets (<1e-3 px) and the warped forward surface equals the
  W45 surface (atol 1e-6) for a tilted plane; identity evaluation gives
  the same credible verdict and winner as W45.
- Rendered tilted plane (median source–target ray angle 66.8°, warp
  deviation max 1.69 px, min singular value median 0.465): warped cost
  at the true centre 0.214 vs unwarped 1.098; warped credible and
  localized (0.05 px) where W45 is neither. Rolled-target (35°) and
  distorted-translation scenes also localize under the warp.
- Negatives: shuffled wrong templates at the correct projected centre
  rejected; identity repeated twin rejected by uniqueness; flat
  sources rejected (`insufficient_templates`); no truth input in any
  matcher signature (asserted).

## Stage-1 controls (one frozen run, 25.6 s wall)

Gate inputs, denominator 2004 LOO positives (W45 parity verified,
matched 2004/2004, W45 localized count reproduced):

- Localized within 2 px: **1724/2004 = 86.0%** (gate ≥70% — pass).
  Geometry-only predicted centres: 1992/2004 = 99.4% within 2 px
  (median 0.35 px, unchanged from W45). Winner median distance
  0.56 px (W45: 5.82 px).
- Credible-and-localized: **1306/2004 = 65.2%** (gate ≥50% — pass;
  75.8% of localized). Credible total 1331; accepted-correct fraction
  of credible = 1306/1331 = 98.1%.
- Discrimination vs template shuffling: shuffled-template LOO
  negatives (every 4th context, 501) credible **0/501**; wrong-template
  (subset) 0/107 and shifted-centre 0/107 at the correct projected
  centre; occluded dense 6/200 = 3.0%; occluded in-memory 0/50. All
  ≤10% — pass. Discrimination 0.652 ≥ 0.30 — pass.
- **Repeated-pattern negative: 34/50 = 68% credible — FAILS the frozen
  ≤10% gate.** This single kind fails the stage-1 gate, so blind
  scoring was refused fail-closed (`audit.json`).

Paired vs W45 (read-only): localized both 595, W46-only 1129, W45-only
61 (net +1068); credible+localized both 208, gains 1098, losses 37
(net +1061). Positive failures now concentrate in uniqueness (450),
reciprocal asymmetry (170) and cost (21).

Strata (localized / credible+localized): by median viewing angle
20–40° (n=332) 92.5%/68.4%, 40–60° (857) 87.7%/66.6%, ≥60° (815)
81.6%/62.3%; by scale sv-min ≥0.8 (1195) 91.1%/69.5%, 0.5–0.8 (795)
79.6%/59.7%, <0.5 (10) 20%/0%; by warp deviation 3+ px (1045)
88.4%/69.0%, 1.5–3 px (819) 86.3%/63.1%. The gain is not confined to
small viewpoints.

## Why the repeated control fails — descriptive, gate unchanged

All 34 credible repeated-pattern records have their winner at the true
centre (within 2 px of the paired positive winner; 0 at the planted
twin), with median uniqueness margin 0.129. The W45 plant duplicates
the patch axis-aligned in the target image at +6 px; under the warp
that axis-aligned copy no longer matches the warped footprint, so its
cost rises and uniqueness at the true centre passes. A physically
repeated surface texture would repeat along the plane and would warp
consistently — this plant does not create that ambiguity for this
matcher. That explains the result but does **not**override the frozen
gate: post-hoc redefinition of a negative kind would be tuning on the
retained outcome, so the verdict stays failed and blind scoring stays
refused.

## Verdict and next step

**Inconclusive** (`CONTROLS_FAIL_INCONCLUSIVE`): the warped mechanism
passes every positive and template-shuffling criterion by wide margins
but fails the frozen repeated-pattern false-acceptance gate as
constructed. One falsifiable next step, separately preregistered
(new freeze, identical matcher hashes/gates/constants): replace the
axis-aligned repeated plant with a viewpoint-consistent repeat (twin
planted as the warped footprint at a +6 px target centre, or texture
repeated along the plane), keeping all other controls and thresholds
identical. Passing that gate would license the blind eligible pass
and the W43-subset/bounds decision under that preregistration;
failing it would be a genuine uniqueness failure of the warped
matcher. Neither outcome is claimed from the present run.
