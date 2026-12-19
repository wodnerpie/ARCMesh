# W45 corrected correspondence diagnostic — W44 seam flaws proven, controls fail

Evaluation-only. Retained W36 synthetic RGB + solved sparse geometry
only; W37/W43 post hoc, W44 outputs preserved read-only. No rerun/
rescore, blind scoring refused at the frozen controls gate, no model
writes or production edits. Evidence:
`D:/ARCMesh/W45-corrected-correspondence-20261212/`
(PREREGISTRATION.json, REPORT.md, controls.json, controls_pairs.jsonl,
audit.json refusal, SHA256SUMS.txt; synthetic probes retained).
Tools: `tools/w45_corrected_correspondence.py`,
`tests/tools/test_w45_corrected_correspondence.py` (11 analytic tests;
40 passed with W44/W43 suites). W44 verdict (inconclusive) preserved.

## W44 seam flaws (proven analytically, synthetic only)

- **Both patches slide.** W44 `evaluate_pair` (~620–694) samples each
  source patch around the reprojected candidate-centre world point;
  the observed `uv` never anchors the forward cost. Pixel-copy
  distractor: W44 wins the planted neighbour at `[7,0]` cost 0.0 while
  the fixed-template surface there is 1.075. Rendered occluder case:
  W44 minimum `0.027` at a >=5 px neighbour (fixed-template >=0.42).
  Scrambling sources outside the observed templates leaves the
  corrected surface identical but removes W44's win.
- **Reciprocal is not a cycle.** `_reciprocal_search` (~775–809) never
  receives the forward winner (signature has no winner/centre input).
  Planted case: forward winner `[6,0]`@0.0 yet `reciprocal_ok=True`
  from best `[0,0]` about P; reverse-from-actual-winner fails 0/3
  views, reverse-from-true passes 3/3.
- **Geometric gate omits the target.** W44 scores
  `reprojection_errors(P_new, obs_gn[:-1])` (~740). Constructed case:
  source median 1.079 px (passes) with target residual 4.922 px
  (ungated by W44, gated by W45).

W44's ~6.32 px median winner offset is therefore not registration
error; W45 infers none and widens no tolerance.

## Corrected matcher and frozen controls

Fixed 5x5 templates bilinearly sampled at observed subpixel `uv`;
target-only +-8 px search (parabolic subpixel winner); reverse cycle
from the actual selected target patch to independent observing views
(>=2 views within 3 px, >=50% of evaluated); re-triangulation gated
on median-over-all **and** target residual (<=3 px); W44 photometric
numerics unchanged. Stage-1 gate (frozen before retained scoring):
LOO positives (target withheld from templates and point estimate)
localized >=70% within 2 px of held-out coordinates, and <=10%
false acceptance per negative kind, before any blind scoring.

Result (13.1 s wall, slowest command): positives localized
**656/2004 = 32.7% — gate fails**; negatives pass (wrong 0/107,
shifted 0/107, occluded-dense 12/200, occluded-inmemory 2/50,
repeated 2/50). Blind stage refused fail-closed; no 14,556-pair or
107-subset fraction, no bounds movement, no unmatchability claim.

Key measurement: LOO predicted centres sit a median **0.35 px**
(p90 0.93 px) from held-out truth, yet corrected winners sit a
median **5.82 px** away (winner median cost 0.271; uniqueness is the
top failure, 900/2004). Anchoring restores precision but axis-aligned
5x5 templates do not survive wide-orbit appearance change on this
texture; search placement and registration are not the bottleneck.

## Verdict and next step

**Inconclusive** (`CONTROLS_FAIL_INCONCLUSIVE`). One justified,
separately preregistered next step: geometry-warped fixed-template
v2 (templates still anchored at observed `uv`, compared through the
local plane homography implied by the predicted point, same
cycle/geometric gates), synthetic rotated-plane fixtures first, then
the identical retained controls gate (>=70% localized, <=10% per
negative kind). Failure there still would not license an
unmatchability claim at 5x5 patch scale.
