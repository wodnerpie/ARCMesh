# W86 preregistration (FROZEN before the W86 attribution computation)

W85 proved a candidate-level error floor on retained W84 dev
(`D:/ARCMesh/W84-devfix2-20261212`): under the frozen W84 paired-L0
trim, retained bilinear mass `B = 150.536…`, of which the mandatory
fraction (fp categories 2 Border + 4 TapInvalid; the only mandatory
codes present on dev) is `LB2 = 0.8326 > 0.60`. Kernel tuning was
parked. W86 asks the next, distinct question and changes nothing:

- **Q (offline attribution).** Does that mandatory bilinear error
  mass actually reach the real production bilinear blend/export
  (`src/geometry/bake.cpp:930-1014`), or is it mostly discarded
  before blending (view not the best view, colour-disagreement
  rejection, or the `maxViewsPerTexel` cap), diluted by normalised
  weights, cancelled between accepted views, or removed downstream
  (seam levelling / gutter / PNG quantisation)?

W85's verdict (PARK, gate precluded at candidate level), the W84
verdicts, every threshold and the production code are preserved
verbatim. W86 can only attribute and bound; it integrates nothing,
tunes nothing and claims no release.

## Compliance (frozen)

- New files only: `tools/w86_analyze.py`, `tools/w86_test.py`, this
  preregistration and `Docs/07_validation/w86_evaluation.md`.
  No edits to prior tools, production sources or `AGENTS.md`;
  nothing deleted anywhere.
- Evidence/scratch only under fresh
  `D:/ARCMesh/W86-attribution-20261212/` (`evidence/` results,
  `tmp/` TEMP/TMP, `FREEZE.json`, `SHA256SUMS`).
- Inputs **only** from the retained dev root above (hash-frozen
  before analysis) plus production-source hashes recorded for
  provenance. **No prospective root is accessed** (the analyzer
  refuses any dev root other than the path above); no
  real/closed/reserved/W5/blind inputs; no held-out-view scoring.
- No re-bakes, reconstruction, builds, parameter sweeps, installs,
  downloads, commits or pushes; CPU only. No analytic signal is
  used to select production samples: the analytic sine is used
  only to *score* stored candidates/texels after the fact, exactly
  as in W84/W85. Selection (best/disagreement/cap) is reproduced
  from stored production records only.
- No background shells, subagents or user questions. Every shell
  command is wall-timed; slowest and total are reported.

## Frozen inputs and freeze protocol

Per variant (frozen W84 order, 9 variants) from the dev root:
`geometry/<v>/geometry.json`;
`results/run-fp/<v>/texbin/{texel_world.f64, texel_component.i8,
sine_point_viewvalid.u8, sine_point_viewlevel.u8,
sine_point_viewl0bil.f32, sine_point_viewfpcat.u8}`;
`results/run-bil/<v>/texbin/{texel_component.i8, texel_covered.u8,
sine_point_viewvalid.u8, sine_point_viewlevel.u8,
sine_point_viewchosen.f32, sine_point_viewl0bil.f32,
sine_point_viewfpcat.u8, sine_point_bestview.i32,
sine_point_samplecount.u8, sine_point_replblend.f32,
sine_point_replblend_valid.u8, sine_point_prod.f32,
sine_point_prod_valid.u8, sine_point_prod_gutter.u8,
sine_point_prod_sourceview.i32, diag_covered_index.u32,
diag_anchor.u32, diag_uv.f32, diag_winners.u32, diag_valid.u8}`;
`results/run-bil/<v>/w84_<v>_sine_point_prod.glb`;
plus `results/probe-bil.json`, `results/probe-fp.json`,
`results/summary.json`. Code frozen: `tools/w86_analyze.py`,
`tools/w86_test.py`, this file. SHA-256 of every input and code
file is written to `<evidence-root>/FREEZE.json` **before** the
analysis run; the analyzer refuses any mismatch, any missing file
or any non-dev root. Current `src/geometry/bake.cpp`,
`src/geometry/bake.h` and `tools/w84_probe.cpp` hashes are recorded
in the freeze as provenance (the blend constants below are the
`BakeOptions` defaults in `bake.h` and the replication semantics in
`w84_probe.cpp:2503-3143`, mirrored by production
`bake.cpp:930-1014`); they are reported, and a drift from the
values recorded at freeze aborts the run.

## Frozen populations (matched samples)

The **matched candidate set** is the W85 population, reproduced
exactly: per variant texbin (`run-fp`), `viewvalid & (viewlevel==0)
& (component==0)`, analytic sine from `texel_world.f64` (W85 field
formula/params, asserted identical across variants), per-candidate
bilinear error `eb = mean_RGB (viewl0bil - truth)^2` in float64,
pooled in variant order, `thr = np.quantile(eb, 0.95)`,
`keep = eb <= thr`. The analyzer requires the reproduced
`thr`/candidate count to equal `results/summary.json`
(`sine_panel_l0_trimmed_ratio_fp.detail`) exactly, else aborts.
Every table is reported for the **trimmed** set (`keep`: the fixed
W85 paired trim) **and** the **untrimmed** matched set. Categories
are the stored fp codes (W85 grouping: accepted {1}, mandatory
{2,3,4,5,8}, barrier {6}, uncertain {7}, unknown otherwise).
**Matched texels** are panel texels (`component==0`) with at least
one matched candidate. Cross-run equality of
`viewvalid/viewlevel/viewfpcat/viewl0bil/component` between
`run-fp` and `run-bil` is counted and reported (candidate mass
always uses `run-fp`; production stages always use `run-bil`).

## Frozen production-stage reproduction (bake.cpp:930-1014)

Per texel, production candidates are the `run-bil` `viewvalid`
views (candidates whose chosen-level sample succeeded), in view
order, with stored chosen-level colours `viewchosen`:
1. **Best/anchor:** stored `bestview` (argmax weight; ties to the
   lowest view index because production keeps the incumbent on
   `>`). The anchor is always accepted when a blend exists.
2. **Disagreement:** a non-best candidate passes iff
   `|lum(c_i) - lum(c_best)| <= 0.12` (`colourTolerance`),
   `lum = 0.2126 R + 0.7152 G + 0.0722 B` on the *chosen-level*
   colour. Candidates within `1e-6` of the tolerance boundary on
   stored-float colours are counted (borderline), never adjusted.
3. **Cap:** if passers (incl. anchor) exceed `maxViewsPerTexel = 3`,
   production stable-sorts the non-anchor passers by weight
   descending and keeps the first 2 (+ anchor). Weights are **not
   stored** in the dev texbins (verified by inventory); see the
   weight reconstruction below — the cap outcome is never inferred
   from RGB alone without the fit/uniqueness checks frozen there.
4. **Blend:** `blended = sum(w_i c_i)/sum(w_i)` over accepted;
   stored as `replblend` (the probe's replication of the no-seam
   bake, validated in `probe-bil.json` against the actual
   `levelSeams=false` bake). `samplecount` is the post-cap
   accepted count; its agreement with the reproduced
   passer/cap counts is a reported validation metric.
Stage labels per matched candidate: `notProductionCandidate`,
`texelNoBlend`, `anchor`, `contributor` (cap-inactive passer),
`disagreementRejected`, `contributorFitUnique`, `capDroppedFitUnique`,
`capAmbiguous` (in some but not all fitting subsets; additionally
flagged in-all/in-none), `capDroppedAllFits` (passer in no fitting
subset on an ambiguous texel — dropped in every fit, hence
determined-discarded), `capUnresolved`.

### Weight reconstruction (frozen tolerances)

For a hypothesised accepted set `A` at a texel with valid
`replblend`, normalised weights `wn` solve
`sum wn_i c_i = replblend` (3 channels) with `sum wn = 1`, by
eliminating the last weight and least-squares on the colour
differences (closed form for |A|=2, 2x2 normal equations for
|A|=3; |A|=1 gives `wn=[1]`). A fit **passes** iff max channel
residual `<= 1e-5`, every `wn >= -1e-6`, and the anchor weight is
>= every other accepted weight `- 1e-6` (the anchor is the global
argmax). Passing weights are clipped at 0 and renormalised.
`weak` = smallest singular value of the colour-difference matrix
`< 1e-3` (weights weakly identified); weak fits still count as
determined, with a strong-only sensitivity subtotal reported.
Cap-inactive texels: `A` = passers exactly; the fit validates it.
Cap-active texels: one fit per subset `{anchor} + 2 of passers`;
exactly one passing subset ⇒ `FitUnique`; more than one ⇒
ambiguous (per-texel min/max bounds over passing subsets are
aggregated); none ⇒ unresolved. **Determined texels** = texels
whose accepted set and weights pass the above. Determined
coverage (share of mandatory candidate mass on determined texels,
trimmed and untrimmed) gates the decision rule below.

## Frozen bilinear-support classification

For mandatory matched candidates, the stored 4x4 tap winners
(`diag_winners`, `run-bil`) are mapped to components via the mesh
component table; sentinel winners (`>= ntri`, incl. `0xFFFFFFFF`)
are *missing*. The four bilinear taps are slots {5,6,9,10}
(cols/rows 1-2 of the 4x4 grid about `floor(uv)`), with bilinear
weights from `diag_uv` (`fx`, `fy`). A tap is *active* iff its
bilinear weight is `> 0`. Support class (active taps; the
any-tap variant is also reported): `clean` (all active taps have
the anchor component), `missing` (some active sentinel, no
foreign), `foreign` (some active other-component, no sentinel),
`mixed`. Subclasses: Border (code 2) × support class;
TapInvalid (code 4) × {bilinear-clean-active with outer-tap
missing (the 4x4 is invalid only outside the 2x2),
bilinear-clean-active otherwise, missing-active, foreign-active,
mixed-active}. *Occlusion crossing* = foreign active taps;
*missing coverage* = sentinel active taps (background beyond the
silhouette / outside the image in that view); the anchor view
itself is visible by construction (candidate set), so these
describe the taps, not the anchor. Anchor-vs-contributor is
cross-tabulated with stage and support class (counts + `eb`
mass, trimmed and untrimmed).

## Frozen texel-level attribution

On determined texels, with residuals `r_i = c_i(chosen) - truth`
and direct blended residual `R = replblend - truth`:
`vecM = sum_{mandatory L0 accepted} wn_i r_i`,
`vecO = sum_{other accepted} wn_i r_i`, `R = vecM + vecO` up to the
fit residual. Aggregates (per texel MSE = mean over channels):
`net = sum mse(R)`; `M2 = sum mse(vecM)`; `O2 = sum mse(vecO)`;
`X = sum mean_ch(vecM*vecO)` (exact: `net = M2 + O2 + 2X`);
`gross = sum_t sum_{i in A} wn_i mse(r_i)`;
`WMAND = sum_t sum_{i in M} wn_i eb_i` (mandatory L0 accepted
only; for L0 views chosen == L0 bilinear, verified and reported);
cancellation ratio `net/gross` (and mandatory-only analogue
`M2 / sum_t sum_{M} wn_i mse(r_i)`). Populations: texels with
>=1 trimmed mandatory candidate, and >=1 untrimmed mandatory
candidate. Ambiguous texels contribute interval bounds
(per-texel min/max over passing subsets summed); unresolved
texels are counted with their candidate mass (trivial bound
`WMAND_t <= max_i eb_i` over mandatory accepted candidates).
Coverage per matched texel: production candidate count,
accepted count (`samplecount`), any mandatory accepted
(determined), mandatory anchor present, and alternative views:
`altAccept` = another matched L0 view of the same texel with
fp-cat 1 (fully supported), `altAllValid` = cat in {1,6,7};
reported by count and by `WMAND` mass (avoidable share).

## Frozen downstream stages (seam/gutter/PNG)

`prod` is the actual production bake (seam levelling on, gutter
4). Per matched texel a scalar seam gain is fitted
(`prod ≈ g·replblend`, least squares over 3 channels; residual
reported); `g` quantiles and `sum mse(prod-truth) - sum
mse(repl-truth)` quantify the seam stage; texels with gain-fit
residual `> 1e-5` are excluded from the seam-attributed subtotal
(counted). `prod_gutter`/`prod_valid` counts and
`prod_sourceview == bestview` agreement are reported. PNG: the
`run-bil` sine GLB's embedded PNG is decoded (PIL, no installs);
colours are converted sRGB8→linear with the inverse of
`src/image/color.cpp`. Orientation is validated, not assumed:
predicted sRGB8 from `prod` (clamp01 + `linearToSrgb8`) is
compared with the decoded bytes at `(y,x)` and `(H-1-y,x)` over
valid non-gutter texels; the better orientation is used iff its
exact-match fraction is `>= 0.999`, else the PNG stage is
`unidentifiable` for that variant (counts only). PNG texel error
`mse(linear(PNG)-truth)` is then aggregated over the same
determined matched texels as the `prod` stage, with clamped-
channel counts. Hole-painted texels (`prod_valid==0`) are
excluded from orientation validation.

## Frozen decision rule (one decision, stated in advance)

Components (all from the frozen computations above):
`D1` trimmed mandatory `eb` mass share in
{disagreementRejected, capDroppedFitUnique, capDroppedAllFits}
(discarded by selection, determined only);
`D2` trimmed mandatory anchor mass share;
`D4` on trimmed-mandatory determined texels, `M2/net`;
`D5` untrimmed avoidable share: `WMAND` on determined texels with
a mandatory accepted view that also have `altAccept`, over all
determined mandatory-accepted `WMAND`;
`D6` determined coverage of mandatory mass (min of trimmed and
untrimmed fractions). Rule:
- if `D6 < 0.90`: **RECORDS_INSUFFICIENT** (report bounds; name
  the minimum instrumentation for a fresh test);
- elif `D5 >= 0.50` and `D4 >= 0.10`: **SELECTION_WORTH_PURSUING**
  (mandatory error reaches the blend and is mostly avoidable by
  view selection at the same texel);
- elif `D1 >= 0.50` and `D4 < 0.10`: **MOSTLY_DISCARDED** (the
  candidate-level floor does not materially reach production
  blend/export on dev; selection is not worth pursuing on this
  evidence);
- else: **MIXED_BOUNDED** (report every component and bound; no
  pursuit recommendation either way).
The rule cannot overturn W85's PARK or any W84 verdict; it only
decides whether a *successor selection* question is worth a fresh
freeze.

## Synthetic validation (frozen list)

`tools/w86_test.py` (fresh tiny hand-checkable arrays only):
weight-fit exact recovery for |A| = 1/2/3 and residual on a
perturbed target; disagreement boundary (`|Δlum| == 0.12` passes,
above fails) and passer-set construction for a given anchor;
cap enumeration count and unique-fit subset recovery on a
hand-built 5-passer texel; cancellation hand case (opposite
residuals, net 0, gross > 0, exact M2/O2/X decomposition);
stage-partition conservation (counts/masses sum to totals,
trimmed mask applied) on seeded random small tables; bilinear
tap slot/weight hand cases and support classification (clean,
missing-active, foreign-active, zero-weight foreign tap =
clean-active but foreign-any, mixed); seam-gain exact recovery;
sRGB8 forward/inverse hand values (formula copied from
`color.cpp`); zero-mass ratio guards (`inf`/0 without crash).

## Limitations (frozen expectations)

Dev synthetic plates only. Weights are not stored: they are
recovered from the stored replicated blend under the frozen
fit/uniqueness rules, so cap-active texels may remain ambiguous
(bounded, not invented) and weak fits carry identification
uncertainty (flagged). Disagreement uses stored-float colours
(production used pre-store doubles; borderline cases are
counted). Seam gain is fitted per texel, not per chart (chart
ids are not stored). Nothing here re-opens the W84 gate, the W85
PARK, or supports integration. Minimum instrumentation for a
fresh conclusive test, if records prove insufficient: store the
per-candidate weight `f32` (`views × texels`, one channel — with
it best/disagreement/cap/blend/Gaussian attribution reproduce
exactly offline), plus optionally an accepted-mask `u8` and the
per-chart seam gains (or the no-seam texture); no other change
is needed.
