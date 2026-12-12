# W49 area-filtered sampling — Stage A FAIL / STOP: footprint-aware area filtering does not recover fine/half high-angle acceptance and creates smooth-case uniqueness losses; Stage B not run

Evaluation-only fast diagnostic of exactly one change to the frozen W46
warped matcher, following the W48 next step. No blind row was opened
(W47 `pairs.jsonl` was never read; only the two allowlisted
`controls_pairs.jsonl` files were hash-verified/read in Stage B guards
that never got to scoring), no matcher/threshold/gate/search change
beyond the sampling operator, no parameter sweep, no retry after the
prospective run. Evidence:
`D:/ARCMesh/W49-area-filter-20261212/` (`PREREGISTRATION.json`,
`analytic.json`, `stage_a.jsonl`, `stage_a_summary.json`, `REPORT.md`,
`SHA256SUMS.txt`, verified `sha256sum -c` OK — the tool's
`write_text` produced CRLF in `SHA256SUMS.txt`, normalised to LF
post-report exactly as in W48's seal repair; evidence file hashes are
unchanged). Code: `tools/w49_area_filter.py`; tests:
`tests/tools/test_w49_area_filter.py` (17 tests; 84 passed with the
W48/W47/W46 suites, 1.6 s wall).

Verdict: **STAGE_A_FAIL_STOP**. Stage B was refused fail-closed
(verified: `--mode stage-b` exits 1 in 0.2 s, "Stage A did not pass;
Stage B refused fail-closed (STOP)", no Stage B files created). No
retained-control candidate evidence exists, and none may be collected
under this freeze.

## 1. The one change (single geometry-derived quadrature, frozen pre-scoring)

Per view, fit the W46 plane-warp Jacobian `J` (least squares over the
5×5 patch displacements — the same fit W46 uses for its singular-value
diagnostics), SVD `J = U diag(σ) Vᵀ`. Both observations in a comparison
are averaged over a **common footprint**: in the sampling image the
rectangle along `U` with halfwidths
`max(σᵢ/2, 0.5(|U₀ᵢ|+|U₁ᵢ|))` (mapped template pixel vs sampling-pixel
support); in the template image the rectangle along `V` with
halfwidths `max(pixel support along Vᵢ, sampling-pixel support/σᵢ)`.
When the sampling view is minified along an axis (σᵢ<1, e.g.
cos 62° foreshortening) the coarser sampling pixel governs both sides;
when magnified, the template pixel governs. The average of the bilinear
interpolant over that rectangle is taken by a tensor midpoint rule with
subcells ≤0.5 sampling px (`nᵢ=ceil(2hᵢ/0.5)`; identity `J` → 2×2
midpoint over the pixel square). Applied symmetrically to forward
templates, forward warped candidates, the reverse template (per source
view, since its common footprint depends on that view's Jacobian) and
reverse warped candidates. Validity = all quadrature points in bounds
(W46's rule extended); a purely geometric degeneracy guard invalidates
samples whose extreme corners cannot fit the image. Search (±8 px),
patch radius, median surface, parabolic refinement, thresholds
(cost/agree, uniqueness 0.05 beyond 3 px, reciprocal 3 px/0.60/2 views/
½, geometric 2 px/3 px), plane estimation and all geometric inputs are
W46's, imported read-only; no truth enters any sampler.

## 2. Analytic controls (pre-freeze, mode `analytic`)

- Identity-camera displacements match integer offsets to 2.6e-14 px.
- Constant images: area samples exact (max err 0.0) for identity and
  rotated-minified `J`, both roles. Ramps: exact to ≤1.1e-16.
- Sinusoid cross-grid phase disagreement (the matcher-relevant alias
  property: the same continuous field sampled on two grids shifted by
  half a pixel; RMS disagreement between the two grids' samples at a
  common position): identity footprint point 0.126 → area 0.025;
  rotated-minified (`R30°·diag(1,0.47)`) sample 0.126 → 0.014; template
  role at phase (0.37, 0.68) 0.102 → 0.005. Area filtering does what the
  sampling theory says for phase disagreement.
- Matcher fixture (one W48-geometry case): candidate accepts unique
  smooth at the true centre (winner 0.15 px from truth, vs baseline
  0.18 px) and rejects flat, shuffled and physically periodic targets,
  exactly as baseline does. Cycle/alias discrimination is intact in
  the small; the failure below is a population effect, not a bug
  (17 unit tests incl. identity-camera credible match, flat/shuffled
  rejection, footprint identities, gate logic on fabricated records).

## 3. Stage A (fresh disjoint seed 49049, same pixels baseline/candidate)

Design (frozen): 24 geometries, all 62° design offset; texture
{unique, periodic} × frequency {smooth, fine} × phase {int 0.05, half
0.50}; exact plane; target brightness = W47 levels balanced 8
geometries each. Eligibility was geometry-only and pre-scoring
(twin distance, border margins, footprint bounds): **0 exclusions** —
every denominator below is the full frozen denominator. 480 scorings
(192 main cases × 2 methods + shuffled/flat negatives on the 24
unique-fine-half cases × 2 methods). Negative rules: periodic = any
credible counts as false accept (ambiguous repeats); shuffled/flat =
any credible.

Candidate credible-correct (`accepted_correct`) by cell, of 24 each:

| cell | baseline | candidate |
|---|---|---|
| unique smooth/int | 24 | 21 |
| unique smooth/half | 6 | 5 |
| unique fine/int | 1 | 1 |
| **unique fine/half (primary)** | **1** | **2** |
| periodic (true-localised only; any-credible in gates) | 5 | 4 |

Frozen gates:

| gate | result |
|---|---|
| primary denominator ≥12 | **pass** (24) |
| primary candidate ≥50% credible-correct | **fail: 2/24 = 8.3%** |
| primary strict improvement over baseline | pass nominally (+1 case; discordants: both 1, candidate-only 1, baseline-only 0, neither 22) |
| no net unique acceptance-quality loss (pooled 96) | **fail: 29 vs baseline 32** |
| periodic false accepts ≤10% (any credible, /96) | **fail: 12/96 = 12.5%** (baseline 11/96 also fails this absolute bar) |
| shuffled false accepts ≤10% (/24) | pass (0/24) |
| flat false accepts ≤10% (/24) | pass (0/24) |

Sensitivity (post-hoc accounting of the scored records, no rescoring):
in the primary cell the candidate does improve position costs —
median best cost 0.464 → 0.316, median margin 0.027 → 0.043, cost
rejections 9 → 2, localised winners 3 → 4 — but the recovered cases
land on wrong winners (uniqueness-wrong 7 → 12): competitor costs fall
with true-position costs, so discrimination does not follow. Pooled
unique transitions: of 32 baseline accepted-correct, candidate retains
25, losing 6 to uniqueness-at-correct and 1 to reciprocal-wrong;
candidate gains 4 (2 from uniqueness-correct, 1 uniqueness-wrong,
1 window-edge) — net −3, driven by the smooth/int cell (24/24 → 21/24,
the 3 losses all uniqueness-at-correct): symmetric smoothing costs
margin exactly where baseline was already perfect.

Filtering cost (actual): candidate score time 6.61 s vs baseline
1.00 s over 240 scorings each (**6.6×**); bilinear points evaluated
105,742,645 vs 7,271,750 baseline-equivalent (**14.5×**; median
quadrature 9 points/sample for candidates, 18 for templates, plus
extreme-corner pre-checks and reverse-cycle evaluations). Render
2.47 s; Stage A internal total 10.57 s (slowest command of the task).

## 4. Stage B (retained W46 LOO + W47 cohort)

**Not run — STOP rule.** The Stage B machinery is implemented and
frozen in the tool (candidate-only W46 controls construction with only
the sampler substituted in-process; W47 cohort candidate scoring;
transition/gate logic for the 273 correct-localised uniqueness losses,
net accepted-correct, accepted-wrong, W46 positive/shuffled gates, and
per-kind false accepts with W47 physically consistent repeats replacing
the defective W46 plant), and its pure transition/gate logic is
unit-tested on fabricated maps. But no Stage B scoring was executed:
the fail-closed refusal was verified instead (above). Accordingly the
preregistered Stage B bars (≥20% relative reduction of the 273 without
wrong-winner/other-gate conversions, net accepted-correct gain, no
accepted-wrong increase, ≤10% per kind) are **untested, not passed**,
and this diagnostic licenses no blind pass and no claim about the
retained distribution.

## 5. Commands, timings, hashes

Slowest command: Stage A (10.8 s wall). Total wall across all shell
commands ≈19 s (Stage A dominates; everything else ≤1.6 s).

```
python -m pytest tests/tools/test_w49_area_filter.py tests/tools/test_w48_attribution.py tests/tools/test_w47_repeat_validity.py tests/tools/test_w46_warped_correspondence.py -q   # 84 passed, 1.6 s wall
python tools/w49_area_filter.py --mode analytic --out D:/ARCMesh/W49-area-filter-20261212      # 0.5 s wall (pre-freeze)
python tools/w49_area_filter.py --mode preregister --out D:/ARCMesh/W49-area-filter-20261212   # 0.2 s (before Stage A scoring)
python tools/w49_area_filter.py --mode stage-a --out D:/ARCMesh/W49-area-filter-20261212       # 10.8 s wall, 10.6 s internal, 480 records -> STAGE_A_FAIL_STOP
python tools/w49_area_filter.py --mode stage-b --out D:/ARCMesh/W49-area-filter-20261212       # 0.2 s, exit 1, refused fail-closed (no scoring)
python tools/w49_area_filter.py --mode report --out D:/ARCMesh/W49-area-filter-20261212        # 0.2 s
sha256sum -c SHA256SUMS.txt   # in D:/ARCMesh/W49-area-filter-20261212, 5 files OK
```

Frozen code/source hashes (PREREGISTRATION.json): `tools/w49_area_filter.py`
`1c3c2d55…`, `tests/tools/test_w49_area_filter.py` `0f23d3a8…`,
`tools/w48_attribution.py` `631f8222…`, `tools/w47_repeat_validity.py`
`f3c622b5…`, `tools/w46_warped_correspondence.py` `e15ab927…`,
`tools/w45_corrected_correspondence.py` `3e116067…`,
`tools/w44_guided_completion.py` `e507e830…`,
`tools/w43_range_source_audit.py` `67f4779c…`; retained controls
`w46`/`w47` `controls_pairs.jsonl` hashes in the preregistration and
re-verified by the Stage B guard. Evidence SHA-256 (`SHA256SUMS.txt`):
analytic.json `7f946720…`, PREREGISTRATION.json `ce60f068…`,
REPORT.md `ab2324e0…`, stage_a.jsonl `6ff8a11e…`,
stage_a_summary.json `2f32813f…`.

## 6. Limitations

- Stage A is high-angle only (62° design), exact plane, no distortion;
  brightness varies per geometry (balanced) rather than full factorial.
  Magnitudes are fixture-specific (W48's caveat applies): the synthetic
  renderer point-samples the texture field, while the common-footprint
  derivation assumes pixel-area observations — a model mismatch that may
  flatter or penalise area filtering relative to retained rendering.
- The periodic gate pools all four freq×phase cells; baseline itself
  (11/96) breaches the absolute 10% bar on this fixture, so the gate
  failure is partly fixture severity, though the candidate (12/96) does
  not improve it. Per-cell periodic credible: candidate smooth/half
  contributes 6 accepted-wrong.
- The reverse template is evaluated per source view (its common
  footprint is view-dependent), so reverse template validity is
  per-view where baseline had one global template gate — a documented
  consequence of the single symmetric change, frozen before scoring.
- Stage B code paths (W46 construction substitution, W47 candidate loop)
  were never executed end-to-end; only the refusal path, hash guards
  and pure gate/transition functions are exercised. Any future Stage B
  would need its own freeze after a passing Stage A under a new
  preregistration.
- One analytic matcher fixture case is sign-off evidence only; the
  population verdict rests on Stage A.

## 7. Decision and one falsifiable next step

**Decision:** footprint-aware common-area filtering, as derived, is
falsified as the recovery mechanism for fine/half high-angle acceptance
under the frozen gates: it reduces cross-grid phase disagreement
analytically (5×) and improves primary-cell costs/margins, yet
credible-correct rises only 1/24 → 2/24, pooled unique acceptance falls
(32 → 29), and periodic false accepts stay above the bar. The retained
273-loss slice therefore remains untested by this candidate and, per
the W48 logic, the endpoint stays inconclusive; no blind pass is
licensed and no further retained-control signal should be mined under
this freeze.

**Next step (one, falsifiable; diagnostic only, no new matcher variant
until it discriminates):** on this same Stage A fixture, decompose each
primary-cell surface change into Δcost-at-true-centre vs
Δcost-at-best-competitor (baseline → candidate, same pixels). Prediction
if sampling recovery is real but margin-limited: cost falls strictly
more at the true centre than at the best competitor in the localised-
but-rejected candidate cases. If competitor costs fall as much or more
(as the category transitions suggest), the sampling explanation is
dead for the retained distribution and the next mechanism must target
competitor discrimination (e.g. the reverse-support shortfall of
W48 §3), not template smoothing. Either outcome is decided by the
decomposition alone, under a new preregistration, with blind data
untouched.

No matcher/threshold/gate changes beyond the tested sampler, no blind
rows opened, no retained pair rescored (Stage B refused), no tuning or
retries, no reconstruction, production edits, AGENTS.md changes,
W5/real/reserved inputs, GPU, downloads, installs, deletes, commits
or pushes.
