# W51 half-pixel forward grid — FAIL_HALF_GRID_NO_RESCUE: densifying the W46 forward search to 0.5 px removes the grid-phase penalty exactly as hypothesised (fine/high/half: nearest-cell cost gap to exact truth 0.305→0.000, localised 6/24→20/24, credible-correct 2/24→10/24; pooled unique 184→225 with no accepted-wrong increase and negatives unchanged), but both frozen primaries stop at 10/24 = 41.7% (<50% required) because localised winners still fail the 0.05 uniqueness margin against distinct rivals ~7 px away (median margin 0.037 half / 0.010 off-grid at exact-centre cost), and densification actively hurts where truth is already on-grid (fine/high/int 10→6)

Evaluation-only experiment following W50 §7. One frozen change to the
baseline matcher; no tuning, no retries, no retained/blind scoring, no
reconstruction, no production edits.

Evidence: `D:/ARCMesh/W51-half-grid-20261212/` (`PREREGISTRATION.json`
frozen before any evaluation-cohort rendering/scoring, `analytic.json`,
`diagnostic.jsonl` (672 paired records), `summary.json`, `REPORT.md`,
`SHA256SUMS.txt`; `sha256sum -c` OK after the same LF normalisation of
`SHA256SUMS.txt` alone used by W49/W50 — listed hashes unchanged).
Code: `tools/w51_half_grid.py`; tests:
`tests/tools/test_w51_half_grid.py` (24 tests; 56 passed with the
W50/W46 suites, 1.0 s).

Verdict (frozen precedence): **FAIL_HALF_GRID_NO_RESCUE**. Parity is
valid (0 mismatches) and both primaries are supported (n=24 ≥ 20), so
the failure is substantive, in exactly two gates: primary fraction
≥0.50 in each primary stratum (10/24 in both). Every other frozen gate
passes, including strict improvement (+8 half, +2 off-grid), pooled
unique no-loss/no-accepted-wrong-increase (+41, 1 vs 1), and both
negative kinds ≤10% (periodic 9/192 = 4.7%, shuffled 0/192, candidate).

## 1. Method (the one change, frozen pre-scoring)

Baseline (imported unmodified): `w46.forward_surface_warped` +
`w46.evaluate_pair_warped` — fixed observed templates warped through the
exact plane, candidate centre on the integer ±8 px grid (289 cells).

Candidate (`w51.forward_surface_warped_half` / `evaluate_pair_half`):
identical templates, displacements, sampling and zncc costs; the
forward centre set is densified to 0.5 px spacing over the *same*
±8 px domain (33×33 = 1089 centres, every original integer cell
included). Scan order is dy-outer/dx-inner ascending at 0.5 px steps,
so the integer subsequence is exactly the baseline order (original tie
priority among integer cells preserved; first-minimum wins). Refinement
is the correct instance of the w45 parabola for that spacing:
neighbours ±0.5 px, vertex clamped to ±0.5 px/axis, missing neighbour
at the grid boundary → 0. Uniqueness exclusion (>3.0 px), interior gate
(|offset| < 8 px — so ±7.5 passes, ±8.0 fails), cost/agree gates, the
w46 warped reverse cycle and the w45 geometric gate are all unchanged
and in the original order. No W49 area filtering, no narrowing to
predicted matches. Truth never enters a scorer; the exact-subpixel
forward cost (`score_centre_exact`) is computed only after both
searches, for reporting.

Acquisition (W36-like, parent-verified provenance: retained renderer
`tools/w29_thin_gap_control.py` sha256 `3a3c5864…`, `_render`
supersample=2, 2×2 average before uint8): S=2 midpoint subcells
(centres ±0.25 px) over the continuous texture field through
undistort→ray→plane (reused w50 ROI renderer, ROI halfwidth 24 px),
then uint8 quantization `round(clip(v)·255)/255`; target W47
brightness applied to integrated values before target quantization.
Exact plane, no distortion.

## 2. Analytic proofs (pre-freeze, `analytic.json`)

- **Integer parity (exact).** Identity-warp fixture at half phase
  (32.5, 32.5): candidate surface restricted to its 289 integer cells
  equals the baseline surface with max abs diff **0.0**, identical
  finite mask, per-view costs and template validity; both methods
  `accepted_correct`, candidate winner grid centre exactly (32.5, 32.5).
  Per-record parity over the whole evaluation: **672/672 records,
  mismatch_n = 0, max diff overall 0.0**.
- **Half-grid correctness.** Fabricated quadratic surfaces: off-grid
  vertex (0.37, −0.13) recovered exactly as winner subpixel
  (50.37, 49.87); boundary vertex (8.4, 0) → winner (8.0, 0), step 0
  (no +neighbour), interior false; winner at ±7.5 → interior true;
  step-1.0 selection reproduces `w45.refine_winner_subpixel` exactly.
- **Twin control.** Equal minima at true (0,0) and twin (6,0): true
  wins by scan order, twin is the >3 px rival, margin exactly 0.0
  (ambiguous, correctly rejected by the gate).
- **Wrong-winner control.** Minimum at a rival 5 px away is selected;
  second cost is the true cell's cost. Image-level shuffled-template
  fixture: candidate category `uniqueness_rejection_wrong_winner`,
  not credible-correct.
- **Renderer/eligibility.** S=1 integrated ≡ point (max diff 0.0);
  ROI ≡ full S=2 on ROI pixels (0.0); ROI bound
  8 + max|disp| 6.55 + 1 = 15.55 px < 24. Eligibility scan (geometry
  only): **144/144 geom-phases eligible, 0 exclusions**, footprint
  transplant error max 0.190 px (frozen limits median ≤0.35, max ≤0.75).

## 3. Design (frozen; disjoint)

48 fresh geometries (seed 51051; disjoint from W47 47047 / W48 48048 /
W49 49049 / W50 50050), 24 low (12°) + 24 high (62°). Unique: freq
{fine, smooth} × phase {int 0.05, half 0.50, offgrid} = 288; periodic:
freq × {half, offgrid} = 192; shuffled (wrong-point templates at the
correct centre, matched to unique half/offgrid) = 192 scoring cases.
Off-grid phases are per-geometry randomised, both axes ≥0.12 px from
every half-grid line (median nearest-cell distance 0.264 px in the
fine/high/off-grid primary). 672 records, 0 exclusions (eligibility
was pre-verified over all 144 geom-phases in analytic mode).

## 4. Primary results: grid phase is real, acceptance rescue is not

Fine/high (n=24 per phase), candidate vs baseline credible-correct,
with post-hoc exact-truth cost (never searched):

| phase | cred-correct B→C | localised B→C | cost_nearest B→C | cost_exact | gap-to-exact B→C | margin_nearest B→C |
|---|---|---|---|---|---|---|
| int (0.05) | 10→**6** | 17→12 | — | 0.334 | — | — (C median −0.010) |
| half (0.50) | 2→**10** | 6→20 | 0.688→0.264 | 0.264 | 0.305→**0.000** | −0.285→**+0.037** |
| offgrid (rand) | 8→**10** | 12→16 | 0.424→0.356 | 0.301 | 0.119→0.043 | −0.080→**+0.010** |

(Credible-correct = accepted_correct: credible and winner ≤2 px of
exact truth. Integer-phase cost/margin medians are in `summary.json`
cells; the int row is the regression discussed in §6.)

At half phase the candidate cell *is* the exact truth (gap 0.000,
grid-phase distance 0) and localisation jumps 6→20/24 — the W50
forward-sampling hypothesis is confirmed directly. But credible-correct
stops at 10/24: of the 10 localised-but-not-accepted candidate cases,
7 are `uniqueness_rejection_correct_localised` (native margins
0.015–0.046, all below the 0.05 gate), 2 are cost rejections
(best costs 0.545/0.548), and 1 is reciprocal (native margin 0.109 —
it passed uniqueness and failed reverse). Median native margin among the localised losses sits
just under the 0.05 gate while the best distinct rival is a median
7.1 px from truth costing only ~0.04 more than truth at exact cost.
Reverse is not the blocker: reverse-at-true passes 20/24 (half) and
23/24 (off-grid) in these strata, and only 1 localised candidate case
per primary fails reciprocal natively.

Off-grid tells the same story weaker: exact cost is already low
(median 0.301, ≤0.50 in 19/24), grid gap shrinks 0.119→0.043, yet
credible-correct rises only 8→10, with 6 uniqueness-wrong-winner and
5 uniqueness-correct-localised candidate losses; native margins of
localised losses are 0.015–0.060. Pooled off-grid unique (all
angles/freqs) and pooled unique overall improve materially
(184→225 credible-correct, discordants 49 candidate-only vs 8
baseline-only; accepted-wrong 1 vs 1), and smooth/high/half reaches
18/24 candidate vs 5 baseline — the mechanism works wherever the
texture is not fine/near-Nyquist. Low-angle fine strata are at
ceiling (half 24/24 candidate vs 11 baseline).

Negatives (candidate, any credible counts as false accept): periodic
9/192 (4.7%; at true 4, at twin 2, elsewhere 3) — identical count to
baseline (9/192); shuffled 0/192 both methods. Densification does not
buy false accepts, but also does not improve genuine-repeat rejection.

Reverse acceptance (native, unique+periodic): passes among evaluated
239/269 candidate (88.8%) vs 201/244 baseline (82.4%);
reverse-at-true (unique diagnostic) 277/288 (96.2%).

Overhead: 1089 vs 289 cells (3.77×); measured forward+evaluate time
ratio candidate/baseline = **2.09×** (10.30 s vs 4.92 s summed over
672 records); rendering 11.8 s; evaluation internal total 31.4 s.
The reverse/geometric stages, unchanged and reached more often by the
candidate, dominate the extra cost growth beyond the cell ratio.

## 5. Commands, timings, hashes

Slowest command: evaluation (31.6 s wall). All other commands ≤1.2 s;
total prescribed wall ≈35 s.

```
python -m pytest tests/tools/test_w51_half_grid.py -q   # 24 passed, 0.6 s pytest / 1.1 s wall
python -m pytest tests/tools/test_w51_half_grid.py tests/tools/test_w50_truecost_decomposition.py tests/tools/test_w46_warped_correspondence.py -q   # 56 passed, 1.0 s / 1.5 s wall
python tools/w51_half_grid.py --mode analytic --out D:/ARCMesh/W51-half-grid-20261212      # 0.95 s (pre-freeze)
python tools/w51_half_grid.py --mode preregister --out D:/ARCMesh/W51-half-grid-20261212   # 0.01 s, before evaluation scoring
python tools/w51_half_grid.py --mode evaluation --out D:/ARCMesh/W51-half-grid-20261212    # 31.6 s wall, 672 records -> FAIL_HALF_GRID_NO_RESCUE
python tools/w51_half_grid.py --mode report --out D:/ARCMesh/W51-half-grid-20261212        # 0.3 s
sha256sum -c SHA256SUMS.txt   # in D:/ARCMesh/W51-half-grid-20261212, 5 files OK (LF-normalised sums file, W49/W50 precedent)
```

Frozen code hashes (PREREGISTRATION.json): `tools/w51_half_grid.py`
`5700a6da…`, `tests/tools/test_w51_half_grid.py` `4a6c7e42…`,
`tools/w29_thin_gap_control.py` `3a3c5864…`,
`tools/w50_truecost_decomposition.py` `82976331…`,
`tools/w48_attribution.py` `631f8222…`, `tools/w47_repeat_validity.py`
`f3c622b5…`, `tools/w46_warped_correspondence.py` `e15ab927…`,
`tools/w45_corrected_correspondence.py` `3e116067…`,
`tools/w44_guided_completion.py` `e507e830…`,
`tools/w43_range_source_audit.py` `67f4779c…`.
Evidence SHA-256 (`SHA256SUMS.txt`): PREREGISTRATION.json `d1da857d…`,
analytic.json `1b2c0e25…`, diagnostic.jsonl `f3ac6d76…`,
summary.json `be090c0c…`, REPORT.md `1dc91527…`.

## 6. Limitations and the int-phase regression

- Exact plane, no distortion, synthetic textures. Fine = unsmoothed
  random tile (deliberately near-Nyquist; acquisition effects likely
  exaggerated vs natural texture). n=24 per primary stratum.
- The candidate *loses* where truth is already on the integer grid:
  fine/high/int credible-correct 10→6, localised 17→12. With 800 extra
  rival cells, spurious half-cell minima beat the true integer cell in
  some cases (wrong-winner categories rise 4→7 uniqueness + 1→3
  reciprocal, and one new accepted-wrong appears in that cell). This
  is the multiple-comparisons cost of densification, and it is also
  present, milder, off-grid (uniqueness-wrong 5→6 despite +4
  localised). Any denser (quarter-pixel) variant would be expected to
  worsen this term, not improve it.
- ROI point-fill outside 24 px is unobservable by construction
  (analytic bound 15.55 < 24, §2); all matcher samples lie inside the
  S=2-integrated ROI.
- No retained inference: retained plane estimation error, real
  texture spectra and retained acquisition are not measured here.

## 7. Decision and next step

**Decision:** the grid-phase defect in the W46 forward search is real
and large (half-phase gap-to-exact 0.305, localisation 6/24), and the
half-pixel grid removes it exactly — but as an *acceptance rescue* the
change is falsified at the frozen ≥50% rule in both primary strata
(10/24 and 10/24). The residual blocker in the primary fine/high
strata is not sampling phase: at the exact true centre (cost 0.26–0.30
median, searched exactly at half phase) a distinct rival ~7 px away
costs within ~0.01–0.04, so localised winners fail the frozen 0.05
uniqueness margin (half-stratum uniqueness-loss margins 0.015–0.046),
while reverse
passes ≥20/24 at truth. Finer grids cannot raise the exact-centre
margin — at half phase the exact cost is already attained — and a
*sparse* completion that simply declines to evaluate the rival cells
would only be redefining the uniqueness gate, not rescuing matches.
The completion/densification direction (including sparse-subset
variants) is therefore **not worth continuing as the next step**; it
should be parked, with the half-grid retained only as a diagnostic
instrument (it proves where the forward cost at truth actually sits).

**Next step (one, falsifiable, diagnostic only):** decompose the
fine/high rival cost at exact centres — for the 14 candidate primary
half losses, measure rival-vs-true cost as a function of footprint
size/conditioning (patch radius and footprint area under the high-angle
warp), with images, plane and gates frozen, asking whether a larger
or area-integrated footprint selectively raises the ~7 px rival cost
by ≥0.05 while holding exact-true cost. Prediction fork: if rival
cost rises selectively with footprint, a new preregistration may test
that single footprint change on the ≥50% endpoint; if rival cost
tracks true cost (common-mode), fine/high acceptance is limited by
texture ambiguity in a 5×5 footprint and effort should shift to the
next release blocker (template conditioning / footprint choice at the
uniqueness gate) rather than to any further search-grid completion.
Either branch is decided by that decomposition alone.

No matcher/threshold/gate changes beyond the frozen half grid, no
W49 filtering or narrowing, no retained/Stage-B/blind scoring, no
tuning or retries, no production edits, AGENTS.md changes,
W5/real/reserved inputs, GPU, downloads, installs, deletes, commits
or pushes.
