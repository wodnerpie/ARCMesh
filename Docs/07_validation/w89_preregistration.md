# W89 preregistration (FROZEN before the W89 DEV2 counterfactual computation)

W89 is a focused offline feasibility test only. It replays ONE
counterfactual blend policy on retained W87 DEV2 stored production
bilinear records. No production change, no re-bake, no reconstruction,
no sweep, no tuning. New files only: `tools/w89_policy.py`,
`tools/w89_analyze.py`, `tools/w89_freeze.py`, `tools/w89_test.py`,
`tools/w89_finalize.py`, this file and
`Docs/07_validation/w89_evaluation.md`. Evidence/scratch only under
fresh `D:/ARCMesh/W89-*/` roots. No edits to prior tools, production
sources or `AGENTS.md`; nothing deleted anywhere (scratch retained);
no installs/downloads/commits/pushes; CPU only; no GPU; no
real/closed/reserved/W5/blind inputs; no prospective content of any
kind; no background shells, subagents or user questions from the
implementing agent. Every non-trivial shell is wall-timed; the
slowest command and the timed total are reported in the evaluation.
All prior verdicts and thresholds stand verbatim (W85 PARK; W84/W86
verdicts; W87 kernel verdict `RENORM_REJECTED` under the preregistered
rule text with serialized label `RENORM_PARTIAL_BENEFIT_POOLED_FAIL`;
W88 Part A verdict `RENORM_REJECTED` and Part B descriptive class
`CLEAN_ALT_WEIGHTED_MAJORITY` as a comparator only). W89 introduces no
new production gate and re-earns no prior gate.

## Why this counterfactual (and what W88 did not show)

W88 Part B measured, on W87 DEV2, the share of accepted-partial
weighted bilinear error where a different view is clean-active-2x2
(depth-clean AND component-clean): definite share 0.660 trimmed /
0.349 untrimmed (bil, panel, sine/point), of which 72.3% of the
definite trimmed mass already contributes the clean view. That used
component truth (diag tap winners vs anchor component) and therefore
is an availability attribution, not an inference selector: at bake
time the sampler may not consult component labels. W88 also split the
definite mass into already-contributing (suppression + renormalize
among present views) vs unselected-only (needs an admission/selection
change). W89 tests only the first, inference-legal half, on stored
records:

> After normal production disagreement and cap (already reflected in
> the stored accepted stages), iff at least one other
> already-accepted, fully depth-supported, active level-0 bilinear
> view exists at the texel, drop the accepted partial-depth level-0
> views (anchor included) and renormalize the remaining actual
> positive weights. Otherwise reproduce the original blend exactly.

No new view is admitted, no kernel/sample changes, and the
unselected-only slice is out of scope by construction. Source
candidate samples and candidate error metrics are unchanged by
construction (the policy moves blend weights only); W89 measures the
actual pre-seam blend (`replblend` space), never exported/seamed/GLB
quality.

## Frozen policy semantics (exact)

Applied independently per (variant, combo, texel) in the stored
production bilinear run (`run-bil`) only. Per view `v` at texel `t`
the stored inputs are: valid (`viewvalid`), level (`viewlevel`),
depth-support category (`viewrenormcat`, codes below), accepted
stage (`viewaccepted`: 0 none / 1 anchor / 2 contributor /
3 disagreement-rejected / 4 cap-dropped), normalized weight `wn`
(`viewnormweight`, float32 stored, read as float64), chosen colour
(`viewchosen`). Definitions (float64 arithmetic, views summed in
index order):

- `contributing(v,t)` := valid AND stage in {1,2} AND finite(wn)
  AND wn > 0. (Accepted stage with wn == 0 is non-contributing.)
- `triggerClean(v,t)` := contributing AND level == 0 AND
  rcat == 2 (AllValidExact: every positive tap depth-valid, at
  least one positive valid).
- `partialAcc(v,t)` := contributing AND level == 0 AND rcat == 1
  (RenormPartial: >=1 valid and >=1 invalid positive tap).
- `hasTrigger(t)` := exists v with triggerClean(v,t). A partial view
  can never be its own trigger (rcat 1 != 2), so "other view" holds
  structurally; multiple triggers need no tie-break (existential).
- `drop(v,t)` := partialAcc(v,t) AND hasTrigger(t).
- `retain(v,t)` := contributing AND NOT drop.
- If no view is dropped at `t`: counterfactual weights equal the
  stored `wn` exactly (copied, no renormalization arithmetic) and
  the counterfactual blend equals the baseline reconstruction
  `sum_v wn * chosen` bit-for-bit in float64.
- If at least one view is dropped: `S(t) = sum_{retain} wn` (> 0
  because a trigger view is retained with wn > 0; asserted),
  `wcf = wn / S` on retained views, 0 elsewhere; counterfactual
  blend `sum_v wcf * chosen`. Retained colours are the stored
  chosen samples unchanged (level-0 and level>0 alike).

Decision-input allowlist: valid, level, rcat, stage, wn only.
Forbidden for the decision (evaluation-only where listed): component
labels / diag winners / anchor triangles, texel component id,
coverage masks, FP footprint category (`viewfpcat`), analytic truth,
candidate errors, held-view/prospective information, and the renorm
arm entirely (never read). Truth and component class are computed
after the weights are fixed and used only to score/report. Ties:
equal positive weights change nothing (existential trigger,
relative retained weights preserved). Zero weights: wn == 0 never
triggers and needs no dropping. Cap/disagreement (stages 3/4) views
are never admitted and never trigger, whatever their rcat/wn.

Conservative handling of every other stored category (never
trigger, never drop; retained at renormalized weight if contributing
and another view is dropped):

| stored case | trigger? | drop? | note |
|---|---|---|---|
| level > 0 (any rcat) | no | no | rcat 0 NotL0 expected; double-guarded by level==0 |
| rcat 0 NotL0 at level 0 | no | no | unknown support |
| rcat 3 ZeroSupportExact | no | no | zero positive-valid support: unknown, not "clean", not partial |
| rcat 4/5/6, any rcat > 6 | no | no | missing-depth / dim-mismatch / bad input: unknown |
| stage 0/3/4 or invalid | no | no | never contributing (wn>0 anomalies counted, flagged) |
| accepted but wn <= 0 / non-finite | no | no | non-contributing; non-finite is fatal (below) |

The anchor receives no protection: a partial anchor is dropped when
a clean contributor triggers, and a clean anchor is retained (and
upweighted) when a partial contributor is dropped. Anchor-vs-bestview
consistency is sufficiency-checked, never used by the policy.

## Hypotheses (falsifiable, stated before computation)

- H1 (isolated-silhouette benefit): on panel texels the depth-only
  trigger identifies genuinely clean replacements, so the
  counterfactual pre-seam net MSE falls vs the stored bilinear blend
  (panel ALL, panel TRIMMED_TEXEL and panel AFFECTED ratios < 1).
- H2 (depth-step false-clean harm): off-panel, some depth-valid
  (rcat 2) views carry foreign active taps; the depth-only trigger
  upweights them, so texels/components where retained trigger views
  are component-foreign/mixed (evaluation-only labels) regress
  (ratio > 1), concentrated in the covered depth-step components.
- H0 (null controls): texels with no drop reproduce the baseline
  reconstruction exactly; candidate-level source metrics are
  identical by construction; any ALL-population movement comes only
  through AFFECTED texels.

## Inputs, freeze and sufficiency (before any result)

Single offline analysis on W87 DEV2 (`D:/ARCMesh/W87-dev2-20261212`)
bilinear run only, hash-frozen in `FREEZE.json` (written by
`tools/w89_freeze.py` before analysis; analyzer refuses any freeze
mismatch, any non-DEV2 root, and any pre-existing output):

- per variant (9, W84 order): `geometry/<v>/geometry.json`;
  `results/summary.json` (trim reference + blend reproduction only);
- per variant bil texbin: `texel_component.i8`, `texel_world.f64`,
  `texel_covered.u8`, `diag_anchor.u32`, `diag_covered_index.u32`,
  `diag_uv.f32`, `diag_valid.u8`, `diag_winners.u32`;
- per combo (`sine_point`, `sine_int`) bil texbin:
  `viewvalid.u8`, `viewlevel.u8`, `viewfpcat.u8` (frozen for
  completeness, never read by the policy),
  `viewrenormcat.u8`, `viewaccepted.u8`, `viewnormweight.f32`,
  `viewl0bil.f32`, `viewchosen.f32`, `replblend.f32`,
  `replblend_valid.u8`, `bestview.i32`, `samplecount.u8`;
- code: the five `tools/w89_*.py`, this file, plus reused-by-reference
  `tools/w88_verdict.py`, `tools/w88_analyze.py` (class-code helper
  imported, never edited), `tools/w84_evaluate.py`,
  `tools/w81_evaluate.py`, `tools/w82_evaluate.py`.

Analytic sine truth (`field_rgb`, W84) scores stored samples after
selection only. Fatal sufficiency failures (receipt records
`RECORDS_INSUFFICIENT`, exit 2, no headline claimed): freeze
mismatch/missing input; trim reproduction not exact (per-combo panel
L0 candidate count and threshold vs DEV2 `summary.json`
`pooledTrimmed`, thr = pooled panel bil `eb` quantile 0.95,
keep = eb <= thr); baseline reconstruction `sum wn*chosen ==
replblend` max abs diff > 1e-5 on repl-valid texels (W88 tolerance;
W88 measured 7.91e-08); any non-finite stored wn; per-texel wn-sum
violations on repl-valid texels (|sum-1| > 1e-4); params differing
across variants; covered-index mismatch; any unchanged-texel
bitwise violation or counterfactual non-finite blend; summary
panel net/gross reproduction relative error > 1e-4 (gross mismatch
guard); partition conservation failure. Non-fatal anomalies are
counted in the receipt (negative/over-1 wn, stage/wn inconsistencies,
samplecount/anchor mismatches, diag-unknown counts, rcat/level/stage
inventories, L0 chosen-vs-bil differences, triggered non-repl-valid
texels). Unknowns are bounded, never assigned (below).

## Populations and metrics (frozen)

Truth per texel: sine field at `texel_world` (float64). Per-texel
errors are means over RGB: `mseBase` from stored `replblend`,
`mseCF` from the counterfactual blend, `mae*` likewise with absolute
error; gross per texel `sum_v w * eChosen(v,t)` with
`eChosen = mean((chosen-truth)^2)` (baseline w = wn, counterfactual
w = wcf); cancellation per population = net/gross of summed masses
(W87 definition; None when gross == 0). Populations per combo:

- scopes: panel = component 0; allcomp = component >= 0 (texels with
  component < 0 excluded everywhere, counted);
- texel sets (intersected with repl-valid): ALL (every repl-valid
  texel in scope), AFFECTED (policy drops >= 1 view), TRIMMED_TEXEL
  (texels with >= 1 trim-kept accepted-partial contributing
  candidate under the fixed original trim; blend still scored whole).
  UNAFFECTED = ALL minus AFFECTED (must be exactly unchanged).
- For every set: texel count, affected/dropped-candidate counts,
  dropped wn mass, shifted mass, NetBase/NetCF (+ratio, delta),
  MaeBase/MaeCF (+ratio), GrossBase/GrossCF, net/gross both arms.
- Candidate weighted masses (link to W88): accepted-partial
  `sum wn*eb` totals untrimmed and trimmed, dropped subset, split by
  anchor/contributor; source candidate errors themselves unchanged.
- Per-component (texel component 0..16, names per W84
  `COMPONENT_NAMES`): ALL and AFFECTED net/mae ratios + counts, both
  combos. Components with < 30 affected texels are reported but
  never gated (small-n unidentifiable).
- Evaluation-only separations (class codes from
  `tools/w88_analyze.py:compute_class_codes`, bil arm diag bank;
  never inputs to the policy):
  - dropped partials by class (clean/missing/foreign/mixed/unknown);
  - retained trigger-clean (rcat 2) views upweighted on affected
    texels by class; FALSE-CLEAN = class foreign or mixed
    (definite); unknown-class upweighted mass bounds the possible
    false-clean share above;
  - false-clean texel set F (affected texels gaining weight on any
    foreign/mixed rcat-2 view), disjoint splits: anchor-dropped vs
    contributor-dropped; anchor-already-clean trigger vs
    contributor-only trigger; all-clean-trigger texels;
  - depth-step-enriched set (any contributing candidate foreign/
    mixed) vs no-foreign set; panel reported separately as the
    isolated-silhouette population.

Primary slice (decision): bil arm, sine_point, panel. Sine_int and
allcomp are secondary/descriptive. Pre-seam development numbers are
never equated with exported, seamed or GLB quality.

## Decision rule (new descriptive label; cannot overturn priors)

If any fatal failure: `RECORDS_INSUFFICIENT`. Else on the primary
slice, with R = NetCF/NetBase:

- panelBenefit := R_panel_ALL < 1 AND R_panel_TRIMMED < 1 AND
  R_panel_AFFECTED < 1 (zero affected panel texels => no benefit);
- foreignHarm := R_F > 1 on the sine_point false-clean texel set F
  (empty F => false), OR any sine_point component with >= 30
  affected texels has AFFECTED-set ratio > 1.05;
- all simul-gates pass (benefit and no harm):
  `W89_WARRANT_FRESH_NATIVE` (a fresh native bake of exactly this
  depth-only suppression is warranted under its own future freeze);
- benefit but harm: `W89_BENEFIT_WITH_FOREIGN_HARM` (depth-only
  trigger not warranted as-is; any successor needs a stronger,
  inference-legal guard under a fresh freeze);
- otherwise: `W89_NO_PANEL_BENEFIT`.
All gate booleans and ratios are recorded in the receipt whichever
label fires; MAE discordance with MSE is reported narratively. The
1.05 component slack and 30-texel floor are new W89 descriptive
comparators fixed here, not retained W84/W87 gates.

## Unidentifiable records (reported, never guessed)

Non-repl-valid texels have no baseline blend (net effect
unidentifiable; counted). Class-unknown candidates bound every
foreign share as an interval [definite, definite+unknown].
Level > 0, rcat 3/4/5/6 and zero-support records are inventoried;
if a category has zero stored DEV2 records its semantics rest on the
synthetic controls only and are stated as such. Components below
the affected-count floor are ungated. No record is relabelled to
fill a gap.

## Synthetic validation (`tools/w89_test.py`, tiny arrays only)

Policy unit cases: partial-only unchanged; anchor-partial dropped by
clean contributor; clean anchor retained, partial contributor
dropped; clean-but-unselected (stage 3/4) never triggers (cap);
accepted zero-weight clean never triggers; multiple clean triggers
(ties) with relative weights preserved; equal-weight tie;
all-partial unchanged; clean-present/no-partial exact unchanged
(no renormalization arithmetic); level>0 and rcat 0/3/4/5/6 never
trigger/drop; hand renormalization fractions; unchanged-texel
bitwise equality; truth-independence (permuting truth/errors/
component labels/fpcat cannot change weights: the policy function
accepts only decision arrays, and rescoring with permuted truth
leaves wcf identical); false-clean quantification flags a
depth-clean foreign view upweighted by the blind policy; anchor
split flags; decision-label unit cases; strict-JSON/finalization
reuse checks including post-exit `verify_manifest` from a fresh
process. Scratch only under `D:/ARCMesh/W89-test-20261212/`,
retained, nothing deleted.

## Finalization (W88 strict protocol, reused by reference)

`tools/w89_finalize.py` imports `tools/w88_verdict.py` unchanged:
stage records appended first (payload hashes only; circular
manifest/stage-hash keys refused by construction), then the sorted
LF `SHA256SUMS` manifest written exclusively over the final results
root, then re-verified from disk; verification is repeated from a
fresh process after exit. A separate top-level LF manifest with
absolute paths (W88-audit style) then covers code, docs, freeze and
receipts; its own hash is reported at handoff and never written back
into a hashed file.

## Commands (frozen)

```text
$env:TEMP='D:/ARCMesh/W89-test-20261212/tmp'; $env:TMP=$env:TEMP   (test scratch)
python tools/w89_test.py
python tools/w89_freeze.py --evidence-root D:/ARCMesh/W89-analysis-20261212
python tools/w89_analyze.py --evidence-root D:/ARCMesh/W89-analysis-20261212
python tools/w89_finalize.py --evidence-root D:/ARCMesh/W89-analysis-20261212 --final-root D:/ARCMesh/W89-final-20261212
```

Analyzer and finalizer refuse every pre-existing output (single
offline analysis; immutable receipts). Timings are measured per
shell in the evaluation.

## Limitations (frozen expectations)

DEV2 synthetic plates only; bil arm only; pre-seam `replblend` space
only (seam/prod/GLB stages untouched and unclaimed). The depth-only
trigger cannot distinguish a depth-valid foreign tap from a clean
one — H2 is the expected failure mode off-panel, and the pooled
foreign leakage that sank W87 prospective lives in non-panel strata
this offline test can only bound, not re-earn. Unselected-only clean
views (18.3% of W88 trimmed definite mass) stay unadmitted: any gain
there needs a selection change tested natively, not offline.
