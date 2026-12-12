# W44 guided track completion diagnostic — tolerance vs matchability

Evaluation-only, fast (successful run 76.1 s wall). Retained W36 synthetic
RGB + solved sparse geometry only; W37/W43 post hoc. No rerun/rescore,
model writes or production edits.
Evidence: `D:/ARCMesh/W44-guided-completion-20261212/` (PREREGISTRATION.json,
AMENDMENT-v1.md, REPORT.md, audit.json, audit_parityfail_v1.json,
pairs.jsonl, SHA256SUMS.txt). Tools: `tools/w44_guided_completion.py`,
`tests/tools/test_w44_guided_completion.py` (19 analytic tests).

- Blind enumeration first: all 14,556 reliable projected-not-observed
  (point, view) pairs in views 5/7/17/18 scored by a validated Python
  mirror of the production depth scorer (centre-warp 5x5 ZNCC; parity vs
  retained W37 costs max diff 3e-14, fail-closed gate). W43 subset
  (supporters of the 209 excluded pixels) labelled post hoc only:
  **107 unique pairs**. No truth enters candidate generation.
- Strict all-gates credible (cost + agreement + uniqueness + interior +
  reciprocal<=3px + re-triangulation<=2px): **12/107 = 11.2%** subset,
  840/14,556 eligible. Pooled wrong-template/shifted false matches
  1/214 (0.5%); repeats 50/50 identical. Pixel-weighted coverage of the
  209 excluded pixels is 84/209 (40%) — credible points cluster.
- Photometrics alone pass 104/107 (97%, median best cost 0.099);
  failures concentrate in uniqueness (42), reciprocal asymmetry (37)
  and window edge (13), with median best offsets ~6 px (registration
  scale). Known positives (target withheld, LOO triangulation) show the
  same profile and pass the strict stack at only 3.5%: the frozen
  2–3 px tolerances, not patch evidence, are binding. Cost-threshold
  sensitivities (0.35/0.65) both give 12/107; window-16 and 9x9 patch
  sensitivities are lower (5/107, 4/107).
- All 107 subset pairs are `behind_dense` by the refined-depth proxy
  (none front-occluded); only 3 fail photometric cost. Occlusion/low
  texture do not explain the strict failures.
- Bounds arithmetic (unchanged q05+margin, in memory): subset-only
  completions (12 depths) move minDepth erratically (view 7 covers
  41/41 truths from 4 depths; view 5 covers 1/50); all-credible
  completions would cover 138/209 truths but include 750 dense-proxy
  occluded pairs and still leave every truth below the new q05. Range
  inclusion is not sweep recovery (W37/W42).

Verdict: **inconclusive** (f=11.2% between the frozen 10%/50% lines;
precision high, strict-stack sensitivity low). Neither "missed matches"
nor "genuinely unmatchable" is decided. One falsifiable next step,
separately preregistered: registration-tolerant v2 diagnostic —
re-triangulation-consistent acceptance over ±16 px with tolerances
frozen from synthetic registration-noise fixtures at the measured ~6 px
scale (>=50% subset acceptance with positives >=70% and wrong-template
<=10% makes guided completion viable; <10% makes the surface genuinely
unmatchable at production patch scale from views 5/7/17/18).
