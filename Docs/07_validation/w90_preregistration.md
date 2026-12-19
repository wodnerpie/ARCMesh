# W90 preregistration (FROZEN before the W90 DEV2 offline attribution computation)

W90 is a focused offline attribution only. It replays the frozen W89
depth-only counterfactual policy unchanged on retained W87 DEV2 stored
production bilinear records, and attributes the resulting per-texel
net squared-error change exactly. No production change, no re-bake, no
reconstruction, no new selection/bake policy, no threshold fitting, no
sweep. New files only: `tools/w90_attribution.py`, `tools/w90_analyze.py`,
`tools/w90_freeze.py`, `tools/w90_test.py`, `tools/w90_finalize.py`, this
file and `Docs/07_validation/w90_evaluation.md`. Evidence/scratch only
under fresh `D:/ARCMesh/W90-*/` roots. No edits to prior tools,
production sources or `AGENTS.md`; nothing deleted anywhere (scratch
retained); no installs/downloads/commits/pushes; CPU only; no GPU; no
real/closed/reserved/W5/blind inputs; no prospective heldout content of
any kind; no background shells, subagents or user questions from the
implementing agent. Every non-trivial shell is wall-timed; the slowest
command and the timed total are reported in the evaluation. All prior
verdicts stand verbatim (W85 PARK; W84/W86 verdicts; W87 kernel verdict
`RENORM_REJECTED` under the preregistered rule text; W88 Part A
`RENORM_REJECTED` / Part B descriptive comparator class; W89
`W89_BENEFIT_WITH_FOREIGN_HARM`). W90 re-earns no prior gate, introduces
no production gate, and changes no verdict.

## The W89 result being attributed (not re-litigated)

W89 (`tools/w89_policy.py`, `Docs/07_validation/w89_evaluation.md`)
applied, on W87 DEV2 bilinear records only: iff another
already-accepted fully depth-supported (rcat 2) active level-0 view
contributes at a texel, drop accepted partial-depth (rcat 1) level-0
views (anchor included) and renormalize the remaining actual positive
weights. Panel AFFECTED net ratio 0.038, but disc_front (component 16)
AFFECTED net ratio 1.134 (sine/point) / 1.150 (sine/int), MAE down,
aggregate false-clean set ratio 0.920 (`foreignHarm` false). The
mechanism of the disc_front regression was not identified by W89. W90
does not assume it: retained foreign/mixed views getting more weight,
loss of error cancellation when partials are dropped, and clean-only
outliers are competing, separately measured explanations, and the
stored projected-footprint codes are tested (not assumed) as a
separator. The W89 policy code is imported unchanged; W90 adds no policy.

## Frozen decomposition (exact, signed, cross terms explicit)

Per (variant, combo, texel). Combos are (sine, point) primary and
(sine, int) secondary; sources differ, the analytic sine truth is the
same field function. Stored inputs per view: valid, level, rcat,
stage, wn (float32 stored, read float64), chosen colour, replblend,
replblend_valid, bestview, samplecount, viewfpcat; static per variant:
texel_component, texel_world, texel_covered, diag bank (class codes
computed exactly as in `tools/w88_analyze.py:compute_class_codes`, bil
arm). The policy (`tools/w89_policy.py:counterfactual_weights`,
unchanged) yields contrib/triggerClean/partialAcc/drop/retain masks,
wcf, retainedSum S, affected. Truth and class codes score/report only,
after weights are fixed.

Contributing views partition exhaustively into four groups (by
evaluation-only class for retained views; dropped views are the policy
drop set regardless of class):

- `F` retained foreign/mixed: retain AND class in {foreign 2, mixed 3};
- `C` retained clean: retain AND class == clean 0;
- `O` retained other: retain AND class in {missing 1, unknown 4}
  (missing and unknown retained counts/mass are inventoried separately);
- `D` dropped partials: drop.

Per-view error vectors `e_v = chosen_v - truth` (RGB, float64). Group
baseline error vectors `g_G = sum_{v in G} wn_v * e_v` for
G in {F, C, O, D}. Baseline reconstruction error `E_b = g_F+g_C+g_O+g_D`;
counterfactual grouped error `E_c` uses scale `lamR = 1/S` on retained
groups and `lamD = 0` on D when affected, and lamR = lamD = 1 when
unaffected (W89 copies stored weights exactly there). Per-texel net
MSE is mean-over-RGB squared error, `(1/3)||E||^2`. The attribution
delta is `delta_recon = MSE(E_c) - MSE(E_b)` from grouped vectors; the
stored-blend delta (`mseCF - mseBase` against float32 `replblend`, W89
definition) is computed alongside only for W89 reproduction, and the
recon-vs-stored discrepancy is reported per population (expected
~1e-15 relative; it is rounding, never attributed).

Exact expansion (all terms mean-over-RGB, i.e. divided by 3):

```
3*delta = sum_G (lam_G^2 - 1)||g_G||^2
        + 2 * sum_{G<H} (lam_G*lam_H - 1)<g_G, g_H>
```

with lam_F = lam_C = lam_O = lamR, lam_D as above. All six cross terms
(FC, FO, CO, FD, CD, OD) and all four self terms are recorded per texel
and summed per population, so any reallocation of cross terms can be
rederived from the receipt. Primary signed mechanism buckets
(a stated allocation convention; the receipt's pair terms make other
allocations derivable):

- Mech1 (retained foreign/mixed upweighting): selfF + crossFC + crossFO.
  Every term involving F's retained-group rescaling; F-D cross is
  excluded (it is a dropping effect, below).
- Mech2 (dropping partials / losing cancellation): selfD + crossFD +
  crossCD + crossOD. The D-removal terms at baseline retained weights:
  `-||g_D||^2 - 2<g_D, g_F+g_C+g_O>`. Positive Mech2 means the dropped
  contribution was net cancelling what remains (removing it hurts more
  than its own gross removal helps); negative Mech2 means the dropped
  partials were net harmful additions.
- Mech3 (non-foreign retained upweighting): selfC + selfO + crossCO,
  with selfC reported separately. On affected texels lamR > 1 so the
  retained self terms are >= 0 gross amplification; cross terms carry
  the signs.

`Mech1 + Mech2 + Mech3 = delta_recon` exactly (float64 grouping error
reported, tolerance in Sufficiency). Positive harm vs benefit is
reported per mechanism and per texel delta: sum of positive parts and
sum of negative parts separately, never only nets. Cancellation
descriptors per population: summed `(1/3)<g_D, g_R>` (g_R = retained
vector sum; negative = dropped partials cancelled retained error),
`(1/3)||g_D||^2`, `(1/3)||g_R||^2`, plus W89 net/gross cancellation
(stored-based, reproduction tables).

Texel categories (evaluation-only, recorded per affected texel):

- foreign-present: F nonempty; no-foreign: F empty;
- clean-only-retained: F and O both empty (every retained view clean);
- anchor splits: anchorDropped (any dropped anchor), anchorCleanRetained
  (anchor retained and triggerClean), contributorTriggerOnly (affected
  and not anchorCleanRetained, W89 definition), droppedStageKind
  (anchor-only / contributor-only / both dropped stage sets), and
  retained-foreign-by-stage flags (F anchor present, F contributor present).

## Hypotheses (falsifiable, stated before computation)

- H0 (reproduction/null): W89 stored-based panel and disc_front ratios
  reproduce from DEV2 bil records; unaffected texels have delta exactly
  0 in the reconstruction; mechanism sums conserve delta; duplicate
  variant repeats with identical world geometry and view evidence have
  identical delta.
- H1 (foreign upweighting, Mech1): on disc_front AFFECTED texels Mech1
  is net positive and is the majority of the net harm
  (Mech1_net >= 0.5 * delta_net when delta_net > 0), concentrated on
  foreign-present texels. Falsified if Mech1_net <= 0, or foreign-present
  texels do not carry the harm.
- H2 (cancellation loss, Mech2): on disc_front, Mech2 is net positive
  because dropped partials cancelled retained error
  (`<g_D,g_R>` summed negative) while on panel Mech2 is net negative
  (dropped partials were harmful additions). Falsified by the opposite
  signs or by Mech2 being negligible next to Mech1 on disc_front.
- H3 (clean-only outliers): among disc_front no-foreign (and
  clean-only-retained) harm texels (delta > 0), positive delta is
  concentrated in few independent events and is carried by Mech3
  (notably selfC gross amplification) and/or positive Mech2, not by Mech1
  (zero there by construction). Quantified by concentration shares and
  deduplicated event counts; falsified if harm is diffuse across many
  independent events with no dominant mechanism.
- H-FP (footprint separation): the single preregistered fp-safe
  category (code below) separates harm from benefit: disc_front harm
  mass sits mostly on NOT-all-fp-safe texels while panel benefit sits
  mostly on all-fp-safe texels. No other code, threshold or combination
  is treated as safe; categories are all-retained-fp-safe / some / none
  (secondary: trigger-only retained views). Falsified if the shares in
  the decision gates are not met on DEV2.

## Stored footprint codes: geometry-only audit (before any inference-legal claim)

Stored `viewfpcat.u8` is `FpCat` from `tools/w87_probe.cpp`
(`footprintCategory`, written at stored line 3239
`rep.viewFpCat[vi*count+t] = (uint8)fpCat`, serialized at line 5069).
Codes: 0 NotL0, 1 Accept, 2 Border, 3 NoDepth, 4 TapInvalid,
5 TapBadDepth, 6 Barrier, 7 Uncertain, 8 FpInput. `fp-safe` in W90
means code == 1 (Accept) only, everywhere, with no exceptions fitted.

Audit checklist (verified by reading the frozen source before
computation; the analyzer re-checks it mechanically from the
hash-frozen file and fails sufficiency otherwise):

1. `footprintCategory(u, v, depthMap, camW, camH, viewIndex, context)`
   (lines 2398-2477) reads only: projected (u, v) finiteness/range;
   image dimensions camW/camH; the 4x4 depthMap tap validity and
   `depth > 0` finiteness (geometry depth raster, also used by the
   production renorm categories); and `FpContext` grids. It returns
   Accept (1) only when no barrier segment intersects the margin rect;
   Barrier (6) on intersection; Border/TapInvalid/TapBadDepth/NoDepth/
   Uncertain/FpInput otherwise. It reads no colour values, no image
   pixels, no component labels, no triangleIdMap/winner ids, no truth.
2. `FpContext` is built (lines 2080-2384) from mesh vertices/triangles
   (edge manifold pairing, unit normals and sin-triangle usability
   derived from vertex positions), cameras (projection, facing,
   projected signed areas), and constants. No component ids, colours,
   truth fields, diag records or source frames feed the grids; the
   `sourceFrames` cross-tap statistics at lines 2844-2874 run after
   fpCat is fixed and only fill `viewCrossFp`/statistics, never fpCat.
3. The sole caller computing the stored code (lines 2784-2786) passes
   `projected.u/v`, `view.depthMap`, camera dimensions, view index and
   the context. The stored code is therefore a function of mesh
   geometry, camera geometry and the view depth raster only —
   inference-legal inputs at bake time (the same class of inputs the
   stored renorm categories already use). It is not a component oracle.
4. Empirical cross-checks in the analysis (non-fatal inventories):
   fp codes identical across point/int combos for the same
   (variant, view, texel) expected (source colours differ, geometry
   does not); code histogram over retained contributors reported.

The analyzer's mechanical audit extracts the builder+category source
region and the caller/storage lines from the hash-frozen
`tools/w87_probe.cpp` and refuses (sufficiency failure) if forbidden
tokens (triangleIdMap, diag, component, truth, field, sourceFrames,
colour-valued reads in the category body) appear in the category body,
or if the caller/storage substrings are absent. Audit uncertainty is
retained in the report: a text audit of one frozen copy, not a proof
about any other build.

## Duplicate variants and independent events

The 9 variants share cameras/atlas and components 1..16 geometry
(W84 co-location checks); the panel (component 0) differs by
plane/curved group and subdivision. Pooled affected counts therefore
may repeat one physical texel up to 9 times. W90 records, per affected
texel, exact world coordinates (float64 `texel_world`), component,
variant, texel index, and a view-evidence signature (SHA-256 over the
per-view valid/level/rcat/stage/fpcat/class/wn/chosen bytes for that
texel and combo), then:

- Independent event key (primary): exact `(world bytes, component)`
  equality. Sensitivity key: world rounded to 9 decimal places
  (half-even via numpy round on float64, -0.0 normalised), plus
  component. No tolerance is fitted to outcomes.
- Per combo and population (panel, disc_front, allcomp, harm subsets):
  pooled texel count, distinct exact keys, distinct rounded keys,
  repeat-count histogram, and representative (earliest variant in W84
  order) deduplicated delta-positive mass and concentration.
- Evidence identity: fraction of multi-repeat exact-key groups whose
  repeats have identical view-evidence signatures, identical fp
  categories, and delta identical within 1e-12; pairwise per-variant
  Pearson correlation of delta over matched exact keys (panel and
  disc_front separately), using per-(key, variant) mean delta.
- Cross-combo (point vs int) matched by (variant, texel index):
  delta correlation and sign concordance on disc_front records present
  in both combos. Point/int are two samplings of the same texels, not
  independent experiments; both are reported and neither is pooled
  away.

Concentration (per combo, populations panel/disc/allcomp affected,
disc no-foreign and disc clean-only harm subsets): sorted positive
delta shares at top 1/5/10/25/50/100/250/500/1000 texels and top
1%/5%/10% counts, pooled and on exact-key representatives; most-negative
(benefit) top shares likewise at the same cut points where defined.

## Footprint-category tables (no threshold fitting)

Primary categories from retained contributors (`retain` mask):
`allSafe` (retained nonempty, every retained view fpcat == 1),
`someSafe` (at least one == 1 and at least one != 1), `noneSafe`
(retained nonempty, none == 1). Secondary categories identically from
retained triggerClean views only (`allTrigSafe/someTrigSafe/noneTrigSafe`).
For each combo x population (panel AFFECTED, disc_front AFFECTED,
allcomp AFFECTED, and per-component AFFECTED): texel counts (pooled and
exact-key distinct), delta_recon net/positive/negative, Mech1/2/3 nets,
foreign-present counts. Cross-table disc_front: fp category x
foreign-present. Headroom quantities (descriptive subset sums of the
existing W89 delta over the single preregistered category, not a new
bake and not tuned): panel benefit retained on allSafe texels
(`delta_allSafe / delta_panelAffected` when both negative), and disc
harm flagged on not-allSafe texels (positive-mass share and net delta
on allSafe), per combo. Retained-contributor fp code histograms
overall and for retained foreign vs retained clean views are reported.

## Inputs, freeze and sufficiency (before any result)

Single offline analysis on W87 DEV2 (`D:/ARCMesh/W87-dev2-20261212`)
bilinear run only, plus the W89 dev receipt
(`D:/ARCMesh/W89-analysis-20261212/evidence/w89_results.json`) as a
reproduction reference. Hash-frozen in `FREEZE.json` (written by
`tools/w90_freeze.py` before analysis; analyzer refuses any freeze
mismatch, any non-DEV2 root, and any pre-existing output):

- the 298 DEV2 bil inputs exactly as frozen for W89 (summary.json;
  per variant geometry.json; per variant bil texbin static files
  texel_component/texel_world/texel_covered/diag_anchor/
  diag_covered_index/diag_uv/diag_valid/diag_winners; per combo
  viewvalid/viewlevel/viewfpcat/viewrenormcat/viewaccepted/
  viewnormweight/viewl0bil/viewchosen/replblend/replblend_valid/
  bestview/samplecount);
- `D:/ARCMesh/W89-analysis-20261212/evidence/w89_results.json`;
- code: the five `tools/w90_*.py`, this file, plus reused-by-reference
  unchanged `tools/w89_policy.py`, `tools/w89_analyze.py` (combo file
  list and TexelAccum imported, never edited), `tools/w88_analyze.py`
  (class-code helper), `tools/w88_verdict.py`, `tools/w84_evaluate.py`,
  `tools/w81_evaluate.py`, `tools/w82_evaluate.py`, and
  `tools/w87_probe.cpp` (footprint audit text only; never compiled/run).

Fatal sufficiency failures (receipt `RECORDS_INSUFFICIENT`, exit 2, no
headline claimed): freeze mismatch/missing input; fp source audit
failure; trim reproduction not exact (per-combo panel L0 candidate
count and threshold vs DEV2 `summary.json` `pooledTrimmed`, as W89);
baseline reconstruction `sum wn*chosen == replblend` max abs diff
> 1e-5 on repl-valid texels; any non-finite stored wn; wn-sum
violations on repl-valid texels (|sum-1| > 1e-4); params differing
across variants; covered-index mismatch; any unchanged-texel bitwise
violation or counterfactual non-finite blend; DEV2 summary panel
net/gross reproduction relative error > 1e-4; W89 receipt reproduction
(panel ALL/AFFECTED stored net ratios and disc_front AFFECTED stored
net ratios, both combos) relative error > 1e-6; decomposition
conservation failure (per-texel |Mech1+Mech2+Mech3 - delta| max above
`1e-9 + 1e-9 * max|delta|`, or population-sum relative error > 1e-9);
grouped-vs-blend delta discrepancy reported (fatal only via the
conservation check above applied to grouped delta, which is the
attributed quantity). Non-fatal anomalies are counted in the receipt
(wn/stage/samplecount/anchor inventories, fp cross-combo mismatch
count, rcat/level inventories, retained missing/unknown counts). Every
population table is also conservation-checked (ALL = AFFECTED +
UNAFFECTED on stored-based accumulators, as W89).

## Populations and metrics (frozen)

Primary combo sine_point; sine_int secondary (same tables). Scopes:
panel (component 0), disc_front (component 16), allcomp (component
>= 0), and per-component 0..16 for AFFECTED records. Sets: AFFECTED
(primary attribution population; repl-valid texels where the policy
drops >= 1 view), ALL and TRIMMED_TEXEL stored-based (W89 reproduction
only). Per affected population: texel count, exact-key distinct count,
delta_recon net/positive/negative mass and harm/benefit texel counts,
Mech1/2/3 and self/cross term signed sums with positive/negative parts,
base/CF recon net and ratio, stored-delta net, foreign/no-foreign and
clean-only splits, anchor splits, fp-category splits (primary and
trigger-secondary), concentration shares (pooled and deduplicated).
MAE is not attributed in W90 (W89 reported it); stored-based MAE
reproduction is not gated here.

## Decision rule (new descriptive label; cannot overturn priors)

If any fatal failure: `W90_RECORDS_INSUFFICIENT`. Else per-combo guard
gates (all must hold in BOTH combos for justification; ratios use
delta_recon on AFFECTED sets; 0.5 is a preregistered majority
comparator, not a retained gate and not fitted):

- panelHeadroom: panel AFFECTED delta_net < 0 AND allSafe subset
  delta_net < 0 AND allSafe_delta <= 0.5 * panel_delta_net
  (both negative, i.e. >= 50% of panel affected benefit retained).
- discFlagged: disc_front AFFECTED delta_net > 0 AND allSafe subset
  delta_net <= 0 AND not-allSafe delta_net > 0 AND positive harm mass
  on not-allSafe texels >= 0.5 * disc_front positive harm mass.
- mechForeign_majority: disc_front delta_net > 0 AND
  Mech1_net >= 0.5 * disc_front delta_net.
- dedupEnough: disc_front harm exact keys >= 30 AND panel affected
  exact keys >= 30 (distinct `(world, component)` keys; harm keys are
  distinct keys with at least one affected record delta_recon > 0).
- fpAuditOk: mechanical audit passes on the frozen `w87_probe.cpp`.

Labels: all five gates pass in both combos ->
`W90_GUARD_JUSTIFIED` (a geometry/fp guard on the W89 trigger is
justified for a *fresh* preregistered native freeze; the depth-only
trigger as-is remains not warranted per W89, and no bake is authorised
by W90 itself). Otherwise (sufficient records, gates not all met) ->
`W90_PARK_SELECTION` (selection parked: depth-only stays rejected
as-is and the stored fp codes do not separate enough on DEV2 to justify
a guarded successor). Gate values for both combos are recorded
whichever label fires. If disc_front delta_net <= 0 in a combo, the
disc/mech gates fail by construction above (harm not reproduced in
recon space) and the label is PARK with that recorded.

## Synthetic validation (`tools/w90_test.py`, tiny arrays only)

Hand-checked cancellation case (dropped partials cancelling retained
error: Mech2 sign and exact value); foreign-upweight case (Mech1
isolated); clean-only amplification case (Mech3/selfC); seeded random
arrays: Mech1+Mech2+Mech3 == brute-force blend delta within 1e-12, and
the six-cross/four-self expansion equals the same delta; class-label
permutation leaves total delta invariant (only Mech1/Mech3 allocation
moves); fp categories under label/truth permutation unchanged (pure
function of retained fpcat); duplicate-key grouping: exact duplicates
across variants merge, 1e-12-apart worlds do not merge on the exact
key but do on the rounded-9 key, -0.0 normalises; concentration top-k
hand values; Pearson hand values; fp source audit passes a fabricated
geometry-only snippet and fails snippets containing winner-id/component/
truth tokens in the category body or missing caller/storage lines;
decision-label unit cases (both-combo pass, one-combo fail, audit fail,
insufficient precedence, disc-no-harm park); strict-JSON/finalization
reuse checks including post-exit `verify_manifest` from a fresh process.
Scratch only under `D:/ARCMesh/W90-test-20261212/`, retained, nothing
deleted.

## Finalization (W88 strict protocol, reused by reference)

`tools/w90_finalize.py` imports `tools/w88_verdict.py` unchanged:
stage records appended first (payload hashes only; circular
manifest/stage-hash keys refused by construction), then the sorted LF
`SHA256SUMS` manifest written exclusively over the final results root,
then re-verified from disk; verification is repeated from a fresh
process after exit. A separate top-level LF manifest with absolute
paths (W88/W89-audit style) then covers code, docs, freeze and receipt;
its own hash is reported at handoff and never written back into a
hashed file.

## Commands (frozen)

```text
$env:TEMP='D:/ARCMesh/W90-test-20261212/tmp'; $env:TMP=$env:TEMP   (test scratch)
$env:W90_TEST_SCRATCH='D:/ARCMesh/W90-test-20261212'
python tools/w90_test.py
python tools/w90_freeze.py --evidence-root D:/ARCMesh/W90-analysis-20261212
python tools/w90_analyze.py --evidence-root D:/ARCMesh/W90-analysis-20261212
python tools/w90_finalize.py --evidence-root D:/ARCMesh/W90-analysis-20261212 --final-root D:/ARCMesh/W90-final-20261212
```

Analyzer and finalizer refuse every pre-existing output (single
offline analysis; immutable receipts). Timings are measured per shell
in the evaluation.

## Limitations (frozen expectations)

DEV2 synthetic plates only; bil arm only; pre-seam `replblend` space
only. The mechanism allocation of retained-retained cross terms
(FC/FO to Mech1, CO to Mech3) is a stated convention; the receipt
records every pair term so the convention can be re-derived, and the
decision's Mech1-majority gate is read together with those raw terms.
Exact-key deduplication treats near-identical faceted panel worlds as
distinct events (rounded-9 sensitivity reported); either way pooled
counts overstate independent events by up to 9x. The fp audit is a
text audit of the frozen probe source plus cross-combo empirics, not a
formal proof. Point/int concordance is required by the decision rule,
but the two combos share texels/cameras; DEV2 evidence cannot re-earn
any prospective gate.
