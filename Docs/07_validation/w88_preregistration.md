# W88 preregistration (FROZEN before the W88 DEV2 analysis computation)

W88 is an offline audit and attribution only. It changes no production
source, no prior tool, no threshold and no prior verdict. New files
only: `tools/w88_verdict.py`, `tools/w88_audit.py`, `tools/w88_analyze.py`,
`tools/w88_freeze.py`, `tools/w88_test.py`, this file and
`Docs/07_validation/w88_evaluation.md`. Evidence/scratch only under
fresh `D:/ARCMesh/W88-*/` roots. No edits to prior tools/production or
`AGENTS.md`; nothing deleted anywhere (test scratch is retained);
no installs/downloads/commits/pushes; CPU only; no GPU, no
reconstruction, no bake/sweep; no real/closed/reserved/W5/blind inputs;
no background shells, subagents or user questions from the implementing
agent. Every non-trivial shell is wall-timed and the slowest/total are
reported in the evaluation.

## Part A — W87 frozen verdict audit (integrity/decision audit only)

Question: was the serialized W87 prospective kernel verdict the verdict
the frozen preregistration rule produces from the serialized gates, and
does the prospective `SHA256SUMS` verify against the final
`STAGES.jsonl`?

Allowlist for prospective content: ONLY
`D:/ARCMesh/W87-prospective-20261212/results/summary.json`,
`.../SHA256SUMS` and `.../STAGES.jsonl` are read (as content). No other
prospective file is read, hashed, reanalysed or rescored. The full
4,152-file re-verification is NOT redone in W88 (it would read beyond
the allowlist); the parent-reported 4,151/4,152 result is recorded as
parent-reported, and W88 independently checks only the entries for the
three allowlisted files plus the first-six-lines prefix of
`STAGES.jsonl` against the manifest. Repository sources/docs
(`Docs/07_validation/w87_preregistration.md`, `tools/w87_evaluate.py`)
are read by reference for the rule/defect proof; no W87 file is edited
or rerun, and no W87 patch is made.

Exact preregistered rule (w87_preregistration.md:202-214, thresholds at
:184-200, values in `tools/w87_evaluate.py:84-104`):

- any sanity FAIL -> `FAIL-SANITY`;
- all diagnostic gates pass -> `RENORM_PASS`;
- pooled gate fails (`pooled_trimmed_ratio_renorm > 0.60`) AND the
  partial gate passes (`partial_trimmed_ratio <= 0.90` with
  `>= 1000` pooled partial panel candidates) AND **every other
  diagnostic gate passes** (foreign-active, flat panel, proxy,
  sine-panel, all three timing gates, and every per-stratum
  nonregression gate, present and passing) ->
  `RENORM_PARTIAL_BENEFIT_POOLED_FAIL`;
- otherwise -> `RENORM_REJECTED`.

W72 absolute verdicts are separate and never part of this rule.
The known defects to prove from the allowlisted files plus the cited
code lines, preserving the frozen discrepancy verbatim in a separate
strict-JSON receipt (never repairing `summary.json`):

1. `tools/w87_evaluate.py:1062-1065` assigns the partial label from
   pooled/partial/candidates alone, without re-checking the other
   diagnostic gates (260 strata failures are thereby missed).
2. `tools/w87_evaluate.py:1244-1258` generates `SHA256SUMS` and then
   appends the finalize record to `STAGES.jsonl`, so the manifest entry
   for `STAGES.jsonl` is stale by construction.
3. The legacy evaluator serializes with Python's default
   `json.dumps` (`:1089-1090`, `:1242-1243`), so `_ratio` infinities
   (`:432-433`) appear as non-standard `Infinity` tokens.

Reusable successor harness (`tools/w88_verdict.py`, frozen semantics):

- Fail-closed verdict: structural defects raise `VerdictError` and no
  label is assigned — missing canonical diagnostic gates, no strata
  gates when strata are required, unknown diagnostic gates (not
  canonical and not `strata_*`), duplicate gate names, non-bool `ok`,
  non-finite or mismatched gate metrics (pooled/partial ratios and
  candidates must be finite, consistent with their `ok` flags and
  thresholds; candidates a non-negative integer), and missing expected
  sanity names when an expected set is supplied. Partial is assigned
  **iff** the diagnostic failure set is exactly
  `{pooled_trimmed_ratio_renorm}` (which by construction includes
  strata present-and-passing, partial passing with the candidate
  floor, and the pooled ratio actually above 0.60).
- Strict JSON: serialization with `allow_nan=False`; parsing rejects
  `Infinity`/`-Infinity`/`NaN` tokens, non-finite floats (incl.
  overflow literals), and duplicate object keys.
- Immutable finalization: the final stage record is appended FIRST
  (it may carry payload hashes such as `summarySha256` but never a
  manifest/stage-file hash — such keys are rejected, so no circular
  hash); then the LF `SHA256SUMS` manifest is written exclusively over
  every file except itself (sorted relative paths); then the manifest
  is re-verified from disk (entry set exact, hashes exact, LF only,
  no duplicates, stages strict-parse with unique stage names).
  Appending a stage, overwriting the manifest, or writing any
  finalized file after the manifest exists is refused (stale root);
  a modified, missing or extra file fails verification.

## Part B — W87 DEV2 weighted clean-active-2x2 alternative availability

W87 counted clean-active **candidates** (Q1); W86 D5 measured the
**weighted** avoidable share under the strict 4x4 proxy on W84 dev
(fp-cat 1 alternative, 0.0039) with weights recovered by fitting. W88
asks the W86-D5 question with the W87 active-2x2 support and the
W87 DEV2 evidence in which native weights and acceptance stages are
stored (no weight inference): on texels with accepted partial
(renormalized) support, how much weighted error sits where a
**different** view of the same texel is clean-active-2x2 — and how
does that compare with the strict 4x4 alternative?

Inputs (DEV2 ONLY, hash-frozen in `FREEZE.json` before any result
computation by `tools/w88_freeze.py`; `tools/w88_analyze.py` refuses
any freeze mismatch and any dev root other than
`D:/ARCMesh/W87-dev2-20261212`): per variant (9, W84 order)
`geometry/<v>/geometry.json`; `results/summary.json` (trim reference
only); per run (`run-bil`, `run-renorm`) `texbin/texel_component.i8`,
`texel_world.f64`, `texel_covered.u8`, `diag_anchor.u32`,
`diag_covered_index.u32`, `diag_uv.f32`, `diag_valid.u8`,
`diag_winners.u32`; per combo (`sine_point`, `sine_int`) per run
`{combo}_viewvalid.u8`, `_viewlevel.u8`, `_viewfpcat.u8`,
`_viewrenormcat.u8`, `_viewaccepted.u8`, `_viewnormweight.f32`,
`_viewl0bil.f32`, `_viewl0renorm.f32`, `_viewchosen.f32`,
`_replblend.f32`, `_replblend_valid.u8`, `_bestview.i32`,
`_samplecount.u8`. Code frozen: the five `tools/w88_*.py` named above
except this preregistration's own evaluation doc, this file, plus the
reused-by-reference `tools/w84_evaluate.py`, `tools/w81_evaluate.py`,
`tools/w82_evaluate.py` (field formula imported, never edited).
Analytic sine truth (`field_rgb`, W84) scores stored samples after
selection only; it never selects samples. No inference/tuning, no new
bake/sweep, all W84/W85/W86/W87 verdicts and thresholds preserved.

Populations and definitions (frozen):

- Candidates: `viewvalid & (viewlevel==0)` per combo/arm/run. Panel =
  texel component 0; all-component scope = component >= 0.
- Partial: `viewrenormcat==1` (RenormPartial). Accepted: stage
  (`viewaccepted`) 1 anchor / 2 contributor. Contributing: accepted
  with stored normalised weight `wn > 0`. Unselected partial:
  stage 3 disagreement / 4 cap-dropped.
- Errors per candidate (float64, mean over RGB vs sine truth at the
  texel world): `eb` from that run's `viewl0bil`, `er` from that run's
  `viewl0renorm`. Weighted error: `sum wn*eb` (bil arm) /
  `sum wn*er` (renorm arm) with that arm's stored native weights.
- Trim (preserved W87 definition): per combo, pooled panel L0
  candidate `eb` (bil run) quantile 0.95 (`np.quantile`), `keep =
  eb <= thr`; the analyzer requires exact equality with DEV2
  `summary.json` `pooledTrimmed[combo]` threshold and panel candidate
  count, else records insufficient and fails closed. Every table is
  reported untrimmed and trimmed (trim applied to the candidate's
  `eb` in both arms).
- Component-active class per candidate from that run's diag bank,
  replicating `tools/w87_evaluate.py:436-466` vectorized: slots
  {5,6,9,10}, weights from clamped `diag_uv`, active iff weight > 0;
  sentinel winner (`>= ntri`) = missing tap, winner on the anchor
  triangle's component = clean tap, else foreign; class clean /
  missing / foreign / mixed by bad-tap kinds; texel not covered,
  `diag_valid` false, or anchor invalid/<0 component = `unknown`.
- Clean-active-2x2 alternatives (a DIFFERENT view of the same texel,
  self excluded by subtracting the candidate's own view):
  depth-clean = `viewrenormcat==2`; component-clean = class clean;
  **primary clean = depth-clean AND component-clean**; sensitivities
  depth-only, component-only, union; **strict = `viewfpcat==1`**
  (the W86 D5 proxy). Possible-primary (bound) = depth-clean AND
  (component-clean OR class unknown).
- Primary tables (per arm bil/renorm, per combo, panel primary and
  all-component secondary, trimmed and untrimmed): accepted-partial
  candidates partitioned by alternative-primary state
  (`definite_contributing` = a different primary-clean view that is
  already accepted with `wn>0`; `definite_unselected_only` =
  definite primary-clean exists but none contributing;
  `possible_only` = no definite, a possible-primary different view
  exists; `none`), cross-tabulated with anchor/contributor and with
  foreign/missing/mixed/clean/unknown support class; strict-4x4
  alternative state partitioned the same way; unselected-partial
  candidates (unweighted `eb`/`er` masses, stored `wn` reported) on
  the same texels; texel-level variant (texels with >=1 accepted
  partial candidate, split by whether any such candidate has a
  definite primary-clean different view, weighted error summed over
  the texel's accepted partial candidates). Shares are of the total
  weighted accepted-partial error in the same arm/combo/scope/trim.
- Unknowns are bounded, never assigned: definite shares are lower
  bounds, definite+possible shares upper bounds; class-unknown
  weighted mass bounds every foreign/missing share interval.
- Independent stage verification (stored records only): per
  arm/combo/variant reconstruction `sum wn*chosen == replblend` on
  repl-valid texels (max abs diff vs the retained `1e-5`); `wn`
  finite/range, per-texel `wn` sums (1 on repl-valid, 0 otherwise,
  tol `1e-4`), stage/`wn` consistency counts, `samplecount` vs
  accepted-stage count per texel, anchor stage vs `bestview`,
  cross-run equality counts for shared arrays
  (valid/level/fpcat/renormcat/diag/texel arrays), diag-unknown
  candidate counts/masses, and identical `params` across variants.
- Partition conservation (asserted in the receipt): every partition
  sums to its population total (counts exact; weighted masses to
  `1e-9` relative). Any conservation, freeze, trim, reconstruction or
  non-finite-`wn` failure is fatal: the receipt records
  `RECORDS_INSUFFICIENT` with the precise failing check and no
  headline share is claimed.

Descriptive decision (new label for this attribution only; it cannot
overturn any prior verdict or threshold): if fatal sufficiency/
conservation failure -> `RECORDS_INSUFFICIENT`; else on the primary
slice (bil arm, sine/point, panel, trimmed) definite-primary share
`>= 0.50` (the retained W86 D5 reference value, used as a comparator
and reported as such, not redefined as a W86 gate) ->
`CLEAN_ALT_WEIGHTED_MAJORITY`, otherwise
`CLEAN_ALT_WEIGHTED_MINORITY`, with
`altMajorityAmbiguousDueUnknowns` set when definite `< 0.50 <=`
definite+possible. The strict-4x4 share, the clean-minus-strict
delta, and the already-contributing fraction of the definite clean
mass are reported alongside whichever label fires, and the single
evidence-based next action in the evaluation is derived from those
components (not from the label alone).

Synthetic validation (`tools/w88_test.py`, fresh tiny arrays only, no
fixture data): verdict PASS / PARTIAL-only-pooled-fails / REJECTED
(pooled+strata, pooled+foreign, pooled+timing, partial-ratio,
partial-floor cases) / FAIL-SANITY precedence; missing, duplicate,
unknown and non-finite gate rejection; ok-vs-metric mismatch
rejection; strict JSON round-trip and rejection of `Infinity`/`NaN`/
duplicate keys/non-finite literals; finalization happy path verified
after process exit, append-after-manifest refusal, duplicate-stage
refusal, circular-key refusal, stale modification / missing / extra
file detection, CR-line rejection; Part B hand cases for tap
classification (clean/missing/foreign/mixed/unknown, zero-weight tap
ignored), different-view alternative flags (self excluded,
contributing vs unselected-only vs possible-only), trim keep, and
partition conservation on seeded random small record tables.
