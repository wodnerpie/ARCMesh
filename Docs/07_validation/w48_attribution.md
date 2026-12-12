# W48 attribution — high-angle unique positives are lost at the correct winner, mainly by uniqueness; sampling bandwidth is the isolated fresh-probe mechanism, plane-normal error is not

Evaluation-only. No blind row was opened, no retained pair was rescored,
no matcher/threshold/gate was changed, and W46/W47 were not rerun. Retained
evidence is exactly the two allowlisted controls files
(`D:/ARCMesh/W46-warped-correspondence-20261212/controls_pairs.jsonl`,
SHA-256 `c7b249a6…`; `D:/ARCMesh/W47-repeat-validity-20261212/controls_pairs.jsonl`,
SHA-256 `cb7ccd41…`, both verified against their `SHA256SUMS.txt`), plus
fresh deterministic synthetic probes (seed 48048) from
`tools/w48_attribution.py`. `PREREGISTRATION.json` (hashes of tool/tests and
hypotheses H1–H6 with decision rules) was written before any retained
aggregation or probe scoring and is hash-checked fail-closed by every mode.

Evidence: `D:/ARCMesh/W48-attribution-20261212/` (`PREREGISTRATION.json`,
`retained.json`, `probes.jsonl`, `probes_summary.json`, `analytic.json`,
`attribution.json`, `REPORT.md`, `SHA256SUMS.txt`, verified with
`sha256sum -c`). Tests: `tests/tools/test_w48_attribution.py` (16 tests;
64 passed together with the W47/W46 suites, 1.4 s wall).

## 1. Retained W46 positives: losses concentrate at the correct winner

Denominator 2004 LOO positives reaching the matcher (0 pre-matcher rows);
localised 1724/2004 = 86.0%; accepted-correct 1306/2004 = 65.2%
(75.8% of localised). Order-aware taxonomy (the frozen gate order
cost/agree → uniqueness → interior → reciprocal → geometric short-circuits;
496 records never evaluated reciprocal and 666 never evaluated geometric —
counted as not-evaluated, never inferred):

| category | n |
|---|---|
| accepted_correct | 1306 |
| accepted_wrong (credible, winner not localised) | 25 |
| uniqueness_rejection_correct_localised | 273 |
| uniqueness_rejection_wrong_winner | 177 |
| reciprocal_rejection_correct_localised | 129 |
| reciprocal_rejection_wrong_winner | 41 |
| agree_rejection / cost_rejection | 18 / 3 |
| geometric_rejection_wrong_winner | 7 |
| window_edge / insufficient_templates | 13 / 12 |

Of the 418 localised-but-not-accepted positives, 402 are lost at the
correct winner: 273 by uniqueness (median margin 0.029 vs the frozen 0.05;
184/273 margins in [0.02, 0.05)) and 129 by reciprocal (median reverse
pass-fraction 0.50, median n_pass 1 — i.e. pass-fraction at the gate edge
but fewer than the required 2 agreeing reverse views, a support shortfall
pattern). Wrong-winner ambiguity (177 uniqueness + 41 reciprocal) is the
minority. This is cleanly separated from genuine repeats in retained W47:
`repeat_exact`/`repeat_realistic` are rejected by uniqueness at
114/144 and 140/144 with twin-minus-true cost medians −0.002/−0.000
(the twin truly ties), `unique` loses only 25 localised cases to
uniqueness (twin-minus-true median +0.85), and `distractor_close` splits
44 correct-localised uniqueness / 16 accepted-correct / 5 accepted-wrong.
Wrong-winner *acceptance* is rare everywhere (25/2004 retained positives;
0/96 credible-at-twin in fresh periodic probes).

## 2. Stratification and confounding (retained W46)

Accepted-correct by median viewing angle: 68.4% (20–40°, n=332), 66.6%
(40–60°, 857), 62.3% (≥60°, 815) — marginal gradient −6.0pp. Within
`scale_sv_min ≥ 0.8` there is no angle gradient (68.6% / 69.4% / 70.8%,
high−low +2.2pp; attenuation 64%, H6 supported): angle, sv-min (Spearman
−0.60), anisotropy (+0.36) and warp deviation are mechanically collinear,
so "high-angle" loss in retained data is foreshortening/scale loss.
Uniqueness-at-correct losses do concentrate at high angle
(37 at 20–40° → 129 at ≥60°) while reciprocal-at-correct losses do not
(38 → 22). The retained W47 synthetic makes the same point without
confounding by construction quality: unique accepted-correct by sv-min is
75/82 (sv ≥ 0.8), 18/24 (0.5–0.8), 16/38 (sv < 0.5), with the high-angle
drop (21/48) carried by the compressed-scale cases.

Null/weak retained covariates: plane fit (accepted-correct 63.6% / 64.4% /
67.5% across plane-RMS tertiles — no gradient, mildly confounded the other
way), subpixel phase of the held-out point (66.4% / 64.7% / 65.5% across
phase-error bins — flat), warp-deviation (larger deviation slightly
*better*, confounded). Real gradients: predicted-centre error
(70.9% at <0.5px → 46.4% at 1–2px) and valid-template count
(63.8% at ≤3 → 69.2% at 4–5). Real (W46 retained rendered) vs synthetic
(W47) vs fresh: high-compression accepted-correct is 62% retained,
42% W47-synthetic sv<0.5, and 0–50% in fresh fine-texture cells — the
fresh fixture exaggerates bandwidth effects relative to the retained
rendering, so magnitudes do not transfer, only the isolated factor does.

## 3. Fresh paired probes (1152 scorings; images identical within pairs)

Design: 24 geometries (12 at 12°, 12 at 62° design offset) × texture
{unique, periodic} × frequency {smooth, fine} × phase {int, half}, with
plane {exact, +4° perturbed} and target photo {identity, affine, gamma,
blur} paired on identical images. Baseline unique cells
(exact plane, identity), credible@true of 12:

| angle | smooth/int | smooth/half | fine/int | fine/half |
|---|---|---|---|---|
| 12° | 12 | 8 | 6 | 0 |
| 62° | 12 | 2 | 0 | 0 |

Paired effects: fine−smooth = −58.3pp at *both* angles (discordants
14 base-only / 0 alt-only at each angle); half−int phase within fine
−25.0pp (6 cases accepted at int phase, 0 at half). H1 as preregistered
(pooled high-angle interaction) is **not supported as stated** — fine
texture destroys acceptance even at 12° — but the cell table shows the
sampling mechanism directly: acceptance collapses multiplicatively with
texture bandwidth × subpixel phase × foreshortening, exactly the
bilinear-sampling/aliasing signature, while smooth/int is perfect at
both angles. Plane perturbation (H2 **not supported**): −1.0pp
credible@true, 0.0pp correct-localised reciprocal rise, median footprint
RMS only 0.059px — a 4° normal error mechanically cannot move a 5×5
warped footprint enough to matter, and perturbed periodic negatives
still reject (0/96 credible-at-twin, same as exact). Photometric (H3):
affine gain/offset exactly invariant (0.0pp, no discordants — 1-NCC
invariance confirmed); gamma −3.1pp (not the ≥15pp preregistered bar);
blur −16.7pp credible@true but spread across uniqueness-wrong (8→11 in
smooth), reciprocal (0→5) and cost, with correct-localised uniqueness
rising only +1.0pp pooled — blur_ambiguity **not supported as stated**.

Matched periodic negatives (exact/identity, n=96): uniqueness rejection
57 (42 wrong-winner/twin-side + 15 correct-localised), cost 14,
reciprocal 18, credible@true 3, credible@twins 0/96; twin-minus-true
median −0.005 vs +0.51 for unique — the fixture is genuinely ambiguous
and the matcher rejects it, so retained correct-localised uniqueness
losses (273) are not genuine-repeat rejections misread: they are
near-ties (median margin 0.029) at the true centre on unique texture.

Retained reciprocal-at-correct losses (129) are *not* reproduced by the
fresh unique probes (0 in baseline unique cells; plane perturbation adds
none), so that slice is attributed only descriptively: median reverse
n_pass = 1 at pass-fraction 0.50 points to reverse-support shortfall
(few agreeing views) rather than reverse distance failure, with the
reverse template itself sampled at the subpixel winner — a sampling
exposure shared with the forward direction but not isolated by this
fixture. No stronger claim is made.

## 4. Analytic controls and the W46 seam

Identity-camera warped displacements match integer offsets to <1e-13px;
flat target rejected (`flat_no_support`); shuffled wrong templates
rejected (in this single analytic case by the reciprocal gate at a wrong
winner, margin 0.085 — retained shuffled controls are 0/501 credible).
W46 seam reproduced in the fresh fixture: an axis-aligned +6px plant
(the W46 construction) on unique smooth texture is accepted at the true
centre (margin falls 0.145 → 0.052, still above the frozen 0.05) — the
plant competes weakly but does not create matcher-visible ambiguity
under the warped footprint, consistent with W47's footprint diagnosis.
Single-case analytic evidence only; no population claim.

## 5. Hypothesis verdicts (frozen rules)

- **H1 sampling/aliasing: not supported as stated** (pooled interaction
  clause fails: −58.3pp at both angles); mechanism supported as main
  effect with cell-level angle×bandwidth×phase interaction (§3 table).
- **H2 plane error: not supported** (−1.0pp; footprint RMS 0.059px).
- **H3 photometric: affine invariance supported (0.0pp); gamma and
  blur-ambiguity not supported as stated** (gamma −3.1pp; blur harm is
  spread, uniqueness-correct rise +1.0pp pooled).
- **H4 correct-localised uniqueness: supported** (273/450 = 60.7%).
- **H5 reciprocal at correct winner: supported descriptively in
  retained data** (129/170 = 75.9%); fresh plane perturbation does not
  reproduce it (see §3 caveat).
- **H6 confounding by sv-min/anisotropy: supported** (within-stratum
  angle gradient +2.2pp vs marginal −6.0pp; 64% attenuation).

## 6. Commands, timings, hashes

Slowest command: fresh probes (`score_s` 8.5s of 11.9s internal;
render 3.1s). Total wall ≈14s across all commands below.

```
python -m pytest tests/tools/test_w48_attribution.py tests/tools/test_w47_repeat_validity.py tests/tools/test_w46_warped_correspondence.py -q   # 64 passed, 1.4 s
python tools/w48_attribution.py --mode preregister --out D:/ARCMesh/W48-attribution-20261212   # 0.2 s (before any aggregation/scoring)
python tools/w48_attribution.py --mode analyze  --out D:/ARCMesh/W48-attribution-20261212      # 0.6 s wall, 0.32 s internal
python tools/w48_attribution.py --mode analytic --out D:/ARCMesh/W48-attribution-20261212      # 0.3 s wall, 0.08 s internal
python tools/w48_attribution.py --mode probes   --out D:/ARCMesh/W48-attribution-20261212      # 12.2 s wall, 11.9 s internal, 1152 records
```

Two evidence-assembly defects were found and handled without touching the
frozen tool: the report mode reads paired key `half_minus_int_phase_fine`
while `summarise_probes` writes `half_minus_int_phase_unique_fine` (a
driver aliased the key and called the frozen verdict/report functions;
noted in `attribution.json`), and `SHA256SUMS.txt` was rewritten with LF
line endings so `sha256sum -c` verifies on this shell. Evidence SHA-256
(`SHA256SUMS.txt`): PREREGISTRATION.json `37d3109f…`, retained.json
`dd5d1389…`, probes.jsonl `5a4fb132…`, probes_summary.json `ba23c6a1…`,
analytic.json `21273ca8…`, attribution.json `dfb6461e…`, REPORT.md
`a48204ed…`.

## 7. Decision and one justified falsifiable next step

**Decision:** the blind shortfall's control-visible anatomy is now
attributed: on unique texture the frozen matcher localises well
(86.0% retained) but rejects its own correct winner — 273 uniqueness
near-ties (median margin 0.029) and 129 reciprocal support shortfalls —
concentrated by foreshortening (sv-min), not by plane fit, distortion,
phase, or affine photometrics. Fresh paired probes isolate image
sampling bandwidth (texture frequency × subpixel phase × foreshortening)
as a large causal factor and exclude plane-normal error and affine/gamma
photometrics at the tested magnitudes. Genuine repeats remain rejected
(0/96 credible-at-twin fresh; ≤2.1% W47), so no uniqueness relaxation is
licensed by this diagnostic.

**Next step (one, falsifiable; new preregistration, identical gates):**
change exactly one mechanism — forward/reverse template sampling from
single-point bilinear to area-filtered (supersampled) sampling, images
and all thresholds unchanged — and score it once on (a) the fresh
paired fixture above and (b) the retained W46/W47 LOO/synthetic controls
(new matcher variant, separately frozen; blind pairs untouched). Success
requires, under the new freeze: fine/half high-angle credible@true
recovering from 0/12 to ≥6/12, retained correct-localised uniqueness
losses falling by ≥20% relative, and every negative kind (including
genuine periodic) staying ≤10% credible. Meeting all three licenses one
new blind pass under that preregistration; failing the fresh-fixture
recovery falsifies the sampling explanation for the retained
distribution, in which case the retained controls carry no further
independent signal and the endpoint stays inconclusive.

No matcher/threshold/gate changes, no blind rows opened, no retained
pair rescored, no rerun of W46/W47, no reconstruction, production edits,
AGENTS.md changes, W5/real/reserved inputs, GPU, downloads, installs,
deletes, commits or pushes.

## 8. Report-mode repair (follow-up, original evidence preserved)

The §6 driver alias is now repaired properly in the tool. The frozen
bytes were preserved **before** any edit at
`D:/ARCMesh/W48-report-fix-20261212/preserved/w48_attribution.py`
(SHA-256 `28ad190a…`, matching the original preregistration's
`code_sha256` for `tools/w48_attribution.py`), together with the original
preregistration/attribution/REPORT copies. The original evidence
directory and its seals are unchanged (`sha256sum -c` OK before and
after; file hashes identical).

Defect: `summarise_probes` emits paired key
`half_minus_int_phase_unique_fine`; `hypothesis_verdicts` and
`build_report` read `half_minus_int_phase_fine` (KeyError in report
mode). Repair changes only the two consumer reads to the producer key —
producer, scoring, thresholds and gates untouched. A key-surface audit
of all other modes found no other mismatch (paired keys, retained
`uniqueness_rejections`/`reciprocal_rejections`/`strata`/
`angle_by_svmin_cross`, W47 `by_kind`, analytic `results.*` all match
their producers).

Regression coverage (3 new tests in
`tests/tools/test_w48_attribution.py`, 19 W48 tests; 67 passed with the
W47/W46 suites, 1.6s): fabricated records driven through the real
producers (`summarise_probes`, `analyse_w46`, `analyse_w47`) into
`hypothesis_verdicts`/`build_report`, an explicit producer→consumer key
compatibility test for analyze/analytic/probes surfaces, and an
end-to-end `run_report` in a tmp dir exercising
`check_preregistration` legitimately.

Report-only verification (no rescoring/reruns, copied summary inputs
only): `D:/ARCMesh/W48-report-fix-20261212/` holds `AMENDMENT.json`
(explicit amendment: changed files `tools/w48_attribution.py`
`28ad190a…→631f8222…` and `tests/tools/test_w48_attribution.py`
`3aaa2439…→6575cddb…`; the other four frozen files verified unchanged
against the original preregistration), an amended copy of the
preregistration differing only in those two `code_sha256` entries plus
the amendment pointer (hash check runs normally against it — nothing
bypassed), the copied inputs, newly generated `attribution.json`/
`REPORT.md`, `verification.json`, and LF `SHA256SUMS.txt` (12 entries,
all OK). Computed gate counts **match the original exactly**:
hypotheses deep-equal (H4/H5/H6 supported, H1/H2 not as stated, H3
affine supported). The only differences, flagged in
`verification.json`: attribution `created_utc`, the driver-only `note`
field, tool `timings_s.report_s`, and two REPORT.md lines differing only
by em-dash encoding (the original driver-written file contains U+FFFD
replacements; the repaired tool writes correct UTF-8). No numbers differ.

Corrected reproduction (report-only, against copied inputs):

```
python -m pytest tests/tools/test_w48_attribution.py tests/tools/test_w47_repeat_validity.py tests/tools/test_w46_warped_correspondence.py -q   # 67 passed, 1.6 s
python tools/w48_attribution.py --mode report --out D:/ARCMesh/W48-report-fix-20261212   # 0.2 s, hash check vs amended preregistration copy
```

Follow-up timings: preservation+hash verification 0.1s; key audit
(grep) <0.1s; tests 1.1s (W48) / 1.6s (67 with neighbours); amendment
write 0.1s; report run 0.2s; comparison 0.1s. Slowest ≈1.6s; total ≈2.5s.
