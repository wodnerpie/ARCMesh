# W50 paired true-cost decomposition — ACQUISITION_DEPENDENT_SELECTIVE_EFFECT: on point-sampled images the W49 area candidate is non-selective in the primary cell (rivals fall more than truth, 0/10 accepted either way), while on pixel-integrated images truth falls more than the baseline rival (+0.052 median cross-margin, reverse-at-true 8/10→10/10) yet primary acceptance stays 1/10 because the margin deficit is ~0.2–0.4; measurement itself is valid (640/640 native parity, 320/320 supported)

Evaluation-only diagnostic following W49 §7. No W49 rerun, no retained/
Stage-B/blind scoring, no gate changes, no new matcher, no tuning.
Frozen scorers imported unmodified: baseline `w46.forward_surface_warped`
+ `w46.evaluate_pair_warped`, candidate `w49.forward_surface_area` +
`w49.evaluate_pair_area`. Evidence:
`D:/ARCMesh/W50-truecost-decomposition-20261212/` (`PREREGISTRATION.json`
frozen before diagnostic scoring, `analytic.json`, `diagnostic.jsonl`
(320 paired records), `summary.json`, `REPORT.md`, `SHA256SUMS.txt`,
`sha256sum -c` OK after the same LF normalisation of `SHA256SUMS.txt`
alone that W49 used; listed evidence hashes unchanged). Code:
`tools/w50_truecost_decomposition.py`; tests:
`tests/tools/test_w50_truecost_decomposition.py` (17 tests; 101 passed
with the W49/W48/W47/W46 suites, 1.6 s wall).

Verdict (frozen precedence): **ACQUISITION_DEPENDENT_SELECTIVE_EFFECT**.
Subflags: selective on integrated, not on point; translates (trivially,
1 vs 0) in the pooled primary but not materially; not reverse-limited in
the primary; periodic not worsened; genuine-aliasing operational flag
true. No blind pass is licensed and area filtering is not revived as a
recovery mechanism (see §7 decision).

## 1. Design (frozen pre-scoring)

20 fresh geometries (seed 50050, disjoint from W47/W48/W49 seeds),
10 low angle (level 0, 12°) + 10 high (level 2, 62°); per geometry:
phase {int 0.05, half 0.50} × texture {unique, periodic} × freq
{smooth, fine} × renderer {point, integrated} = 320 planned paired
cases, each scored with both methods on identical pixels. Exact plane,
no distortion, W47 target brightness balanced. Eligibility
(geometry-only, pre-scoring): **0 exclusions** — all 320 planned cases
eligible, supported at the true cell under both methods, with defined
rival margin and both cross-scores (320/320 at every stage).

Diagnostics (truth post-scoring only): `cost_true` = median surface at
the nearest integer cell to exact subpixel truth; `rival` = argmin
finite cell >3 px (frozen exclusion) from that true integer cell;
`margin_true = rival − true`; cross-scores = baseline-rival cell scored
in the candidate surface and vice versa (absolute integer centres);
winner bins vs true integer cell (local ≤3, near (3,6], distant >6);
twin cost for periodic; native downstream category via
`w48.classify_failure`; reverse-at-true (existing frozen reverse
functions at the exact subpixel truth, unique cases only, diagnostic
only). Native parity: diagnostic winner (surface argmin + frozen
parabolic refinement) vs native `evaluate_pair_*` winner/cost/second —
**match 320/320 baseline and 320/320 candidate, 0 mismatches**, so the
extraction is not the measurement problem.

Acquisition pairing: identical continuous texture functions and poses
rendered (a) point-sampled exactly as W47/W49, and (b) pixel-integrated
independently of the matcher (S=4 midpoint subcells over the continuous
bilinear-tile field through undistort→ray→plane, block-averaged; ROI
halfwidth 24 px, point fill outside — analytic bound
8 + max|disp| 3.06 + max quad offset 1.41 + 1 = 13.5 px < 24, and
ROI-integrated ≡ full-integrated on ROI pixels, max diff 0.0).
Convergence (full images, analytic): S=1 integrated ≡ point (max diff
0.0, all 4 cases); high/fine patch RMS point-vs-S4 0.111 vs S4-vs-S8
0.0043 (4% residual); low/fine 0.068 vs 0.0024. Per-case target ROI
RMS(point, integrated) medians: high fine 0.105, high smooth 0.052,
low fine 0.073, low smooth 0.019 — the acquisition change is large
exactly where the matcher samples.

## 2. Primary decomposition (unique / fine / half / high)

| renderer | true cost med B→C | Δtrue | Δ rival@B-locus (cross) | Δ margin (cross-B) | Δ margin own | margin_true med B→C | accepted-correct B→C |
|---|---|---|---|---|---|---|---|
| point (n=10) | 0.917 → 0.865 | −0.084 | **−0.101** | **−0.021** (4/10 improve) | −0.036 | −0.444 → −0.542 | 0/10 → 0/10 |
| integrated (n=10) | 0.676 → 0.566 | −0.147 | −0.107 | **+0.052** (8/10 improve) | +0.043 | −0.214 → −0.208 | 0/10 → 1/10 |

Pooled-renderer primary (n=20): Δtrue −0.109, Δrival-cross-B −0.107,
Δmargin-cross-B +0.013 (12/20 improve — exactly at the frozen selective
boundary), Δmargin-own −0.021, accepted 0/20 → 1/20. So even where the
candidate is selective against the *baseline rival locus*, it creates/
leaves rivals elsewhere (own-margin pooled is negative), and the
absolute margin_true deficit (~0.2 integrated, ~0.4–0.5 point) is an
order of magnitude larger than the improvement. Winner churn confirms
the mechanisms differ: on point, winners churn 4/10 and in 6/10 the
candidate winner *is* the baseline rival cell (and vice versa 6/10) —
churn among distant wrong winners (10/10 distant both methods). On
integrated, churn is 9/10 but only 1/10 candidate winners sit at the
baseline rival.

Pooled unique (n=160): Δtrue −0.058, Δrival-cross-B −0.054,
Δmargin-cross-B +0.017 (95/160 improve), Δmargin-own −0.010,
accepted-correct 86 → 89 (both 79, candidate-only 10, baseline-only 7;
gains from uniqueness-correct 7, reciprocal-correct 2, uniqueness-wrong
1; losses to uniqueness-correct 4, reciprocal-correct 2, cost 1).
Unique fine (n=80): Δtrue −0.092, Δmargin-cross-B +0.028, accepted
34 → 37. The pooled selective signal is real but small and
locus-specific (cross-B positive, own negative).

## 3. Genuine aliasing vs bad measurement

Bad measurement is excluded as the explanation: parity 640/640 match,
support 320/320, renderer S=1 identity and ROI≡full exact, S4-vs-S8
residual 4% of the point-vs-integrated difference, ROI bound 13.5 < 24.

Genuine acquisition aliasing is supported operationally (frozen flag):
baseline cost_true point−integrated penalty for unique/fine/half/high
is **0.228 median** (geom-matched; 0.311 for unique fine/high overall)
vs **0.015** for unique smooth/int/high. Integrated rendering also
lifts baseline margin_true in the primary by +0.140 median. In other
words the W49 fixture's point sampling destroys fine/high-angle true
correlation before any matcher choice — and the W49 area candidate,
whose derivation assumes pixel-area observations, is therefore being
tested on observations that do not satisfy its assumption. On
integrated observations the candidate's behaviour changes qualitatively
(selective vs the baseline rival, reverse-at-true 8/10→10/10 vs
point 2/10→2/10), which is exactly the acquisition dependence in the
headline. But note the asymmetry this creates for transfer: the
selective-on-integrated effect says nothing about the retained
distribution until the retained renderer's acquisition is known (§7).

## 4. Downstream translation and reverse cycle

Improved discrimination mostly does **not** translate in the primary,
and the blocker is uniqueness/wrong-winner, not the reverse cycle.
Primary margin-improved (Δmargin-cross-B ≥ 0.05) but not accepted:
6 cases — candidate categories uniqueness-wrong 5, uniqueness-correct
1, reciprocal-rejection share **0/6** (frozen reverse-limited flag
false). Unique pooled margin-improved-not-accepted: 29 cases,
reciprocal share 4/29 (14%); mostly uniqueness rejections (24/29).
Reverse-at-true (diagnostic): unique pooled pass 133/160 baseline →
137/160 candidate; primary point 2/10 → 2/10, integrated 8/10 → 10/10.
Native reciprocal churn in unique pooled is symmetric (2 gains from
reciprocal-correct, 2 losses to it). Reverse support at the *exact*
subpixel centre is strong on integrated primary images (baseline
8/10) while forward integer-grid acceptance is 0/10 — the forward
integer search at half phase, not reverse support, is where the
integrated primary cases are lost.

Periodic negatives (physically periodic, twin ~6 px, n=160):
twin−true cost median +0.007 baseline → +0.012 candidate (near-zero as
construction requires); credible-any 15/160 (9.4%) → 12/160 (7.5%),
accepted-wrong 1 → 1 (the candidate's one credible-at-twin). Candidate
does not worsen genuine-repeat rejection (frozen periodic-worsened flag
false) and does not fix it either; most periodic credibles land at the
true centre (14 → 11), which under the any-credible ambiguous rule
still counts as a false accept.

## 5. Commands, timings, hashes

Slowest command: diagnostic (28.0 s wall, 27.7 s internal). Prescribed
commands total ≈35 s wall (diagnostic dominates). Candidate scoring
cost (diagnostic internal): forward 4.97 s + evaluate 8.34 s +
reverse-at-true 3.23 s = 16.5 s vs baseline 0.77 + 1.51 + 0.33 = 2.6 s
over the same 320 cases (**6.3×**); rendering 8.0 s.

```
python -m pytest tests/tools/test_w50_truecost_decomposition.py -q   # 17 passed, 0.7 s
python -m pytest tests/tools/test_w50_truecost_decomposition.py tests/tools/test_w49_area_filter.py tests/tools/test_w48_attribution.py tests/tools/test_w47_repeat_validity.py tests/tools/test_w46_warped_correspondence.py -q   # 101 passed, 1.6 s wall
python tools/w50_truecost_decomposition.py --mode analytic --out D:/ARCMesh/W50-truecost-decomposition-20261212      # 5.2 s wall (pre-freeze)
python tools/w50_truecost_decomposition.py --mode preregister --out D:/ARCMesh/W50-truecost-decomposition-20261212    # 0.2 s (before diagnostic scoring)
python tools/w50_truecost_decomposition.py --mode diagnostic --out D:/ARCMesh/W50-truecost-decomposition-20261212     # 28.0 s wall, 320 records -> ACQUISITION_DEPENDENT_SELECTIVE_EFFECT
python tools/w50_truecost_decomposition.py --mode report --out D:/ARCMesh/W50-truecost-decomposition-20261212         # 0.3 s
sha256sum -c SHA256SUMS.txt   # in D:/ARCMesh/W50-truecost-decomposition-20261212, 5 files OK
```

Frozen code hashes (PREREGISTRATION.json):
`tools/w50_truecost_decomposition.py` `82976331…`,
`tests/tools/test_w50_truecost_decomposition.py` `e388222b…`,
`tools/w49_area_filter.py` `1c3c2d55…`, `tools/w48_attribution.py`
`631f8222…`, `tools/w47_repeat_validity.py` `f3c622b5…`,
`tools/w46_warped_correspondence.py` `e15ab927…`,
`tools/w45_corrected_correspondence.py` `3e116067…`,
`tools/w44_guided_completion.py` `e507e830…`,
`tools/w43_range_source_audit.py` `67f4779c…`.
Evidence SHA-256 (`SHA256SUMS.txt`): analytic.json `f22b161a…`,
diagnostic.jsonl `a6a126a2…`, PREREGISTRATION.json `cd74814a…`,
REPORT.md `a784ac47…`, summary.json `356268cf…`.

## 6. Limitations

- n=10 per primary renderer stratum: medians are coarse; the pooled
  selective criterion is met exactly at its frozen boundary
  (prop 12/20 = 0.60, median cross-margin +0.013 vs 0.01 materiality).
- Exact-half phase tie: the four integer cells around an (x.5, y.5)
  truth are equidistant; `cost_true` uses the single Python-round cell
  (paired Δ at that cell is valid; absolute true cost carries tie
  choice). Native winner outcomes are unaffected.
- `margin_true` centres the exclusion on the true integer cell, the
  native uniqueness margin on the winner cell; they can differ (e.g.
  integrated primary geom 15: margin_true −0.011 candidate yet natively
  accepted-correct with native margin +0.101). Both are reported; the
  diagnostic margin is the frozen truth-centred comparison, not a
  restatement of the gate.
- Integrated rendering S=4 midpoint over the bilinear-tile field (the
  W47/W48 texture function is the "continuous" field); residual vs S=8
  is 4% of the point-vs-integrated patch difference in the worst
  analytic case. ROI outside-fill is point rendering, unreachable by
  any matcher sample under the measured bound (13.5 < 24 px).
- Fine = unsmoothed random tile: acquisition effects are deliberately
  near-Nyquist and likely exaggerated vs natural texture. Exact plane,
  no distortion; brightness target-only.
- Reverse-at-true is diagnostic-only and unique-only (frozen);
  periodic reverse behaviour is read from native outcomes only.
- No retained inference: whether retained images are point or
  pixel-integrated observations is not measured here.

## 7. Decision and next step

**Decision:** footprint-aware area filtering is falsified as a
*point-acquisition* recovery mechanism (primary point: rivals fall
more than truth, own margin worsens, 0/10 → 0/10 — replicating W49's
sensitivity with direct cross-scores), and on integrated acquisition
its selective effect (+0.052 median cross-margin) is an order of
magnitude smaller than the primary margin deficit, yielding 1/10
acceptance. The sampling explanation in its W49 form is therefore dead
as an acceptance recovery route on either acquisition model tested;
what remains is a genuine acquisition-aliasing effect on the *baseline*
(point penalty 0.228 fine/half/high vs 0.015 smooth/int), which
indicts the point-sampled fixture, not the diagnostic measurement
(parity/support/convergence all clean).

**Next step (one, falsifiable, diagnostic only):** audit the retained
W36 renderer's acquisition provenance read-only (renderer code/data
path: point-sampled vs supersampled/integrated), with no retained
scoring. Prediction fork: if retained images are point-sampled, the
integrated-only selective effect cannot transfer and the area-filter
route is closed for the retained endpoint; the next mechanism must
target forward subpixel sampling / competitor discrimination (the
integrated reverse-at-true 8/10 vs forward 0/10 contrast localises the
loss to the integer-grid forward search at half phase). If retained
images are pixel-integrated, a new preregistration may test whether
even the small integrated selective effect survives on retained-like
geometry — with the expectation, from W50 primary magnitudes, that it
still will not reach acceptance without a separate discrimination
change. Either branch is decided by the provenance audit alone.

No matcher/threshold/gate changes, no new matcher variant, no W49
rerun, no retained/Stage-B/blind scoring, no tuning, no production
edits, AGENTS.md changes, W5/real/reserved inputs, GPU, downloads,
installs, deletes, commits or pushes.
