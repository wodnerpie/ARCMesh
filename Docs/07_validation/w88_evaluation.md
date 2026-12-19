# W88 offline audit: W87 serialized partial label does not survive its own preregistered rule (serialized RENORM_PARTIAL_BENEFIT_POOLED_FAIL, correct RENORM_REJECTED on 260 strata failures; manifest stale by the appended finalize record; 16 Infinity tokens), and on W87 DEV2 the weighted clean-active-2x2 alternative is a majority on the trimmed panel slice (definite share 0.660 of accepted-partial weighted bilinear error vs strict-4x4 0.018) but 72% of that definite mass already has the clean view contributing — the selection headroom is the unselected-only slice (0.183 trimmed) (no production change, no prior verdict changed)

Offline audit + attribution on (Part A) the frozen W87 prospective
allowlisted files and (Part B) retained W87 DEV2 evidence only, under
`w88_preregistration.md`. No production change, no re-bake, no
prospective reanalysis, no tuning. W85 PARK, W84/W86 verdicts and
every preserved threshold stand verbatim.

## Part A — W87 frozen verdict audit

Prospective content read: ONLY `summary.json`, `SHA256SUMS`,
`STAGES.jsonl` in `D:/ARCMesh/W87-prospective-20261212/results/`
(SHA-256 `f9f7dba9…cf0` / `df387026…bc9` / `eae94c69…dde`; all LF,
0 CR bytes). No other prospective file was read, hashed or rescored;
the full 4,152-file re-verification was not redone (allowlist) — the
parent-reported 4,151/4,152 result is recorded as parent-reported in
the receipt, and W88 independently verifies the allowlisted entries.

Manifest/stages integrity (independent, allowlist only): `SHA256SUMS`
parses to 4,152 entries, 0 malformed, 0 duplicates (its line order is
not sorted — a legacy property the successor harness refuses). The
`summary.json` entry matches the computed hash. The `STAGES.jsonl`
entry does **not** match the final 7-line file but **does** match the
SHA-256 of its first six lines (`e4025b63…eb37dc`): the manifest was
generated and verified (finalize record claims 4,152/4,152 at that
moment) before the finalize record was appended
(`tools/w87_evaluate.py:1244-1258`) — the sole mismatch, by
construction. `STAGES.jsonl` strict-parses line-wise, 7 records, stage
sequence exactly preflight → raster-check → build-probe → run-probe →
run-timing → external → finalize, no duplicates. The line-6 external
record's `extra.summarySha256` (`ea6374e0…`) is the pre-finalize
summary hash (finalize then injects `launchTiming` and rewrites it,
`:1238-1243`); the line-7 finalize record's hash matches the final
summary.

Strict JSON: the legacy `summary.json` **fails** strict parsing
(`Infinity` token). Tolerant audit parse finds exactly **16**
non-finite values (16 `Infinity` tokens, 0 duplicate keys) —
`pooledTrimmed.<combo>.zeroSupport.{ratio,trimmedRatio}` for the
8 combos (`_ratio` infinities at `w87_evaluate.py:432-433`, default
`json.dumps` at `:1089-1090`). A strict reader must reject this file;
the W88 successor loader does.

Decision audit (serialized gates only, no rescoring): sanity
724/724 PASS, 0 failures. Diagnostic 3,960/4,221 with **261 failures
= the pooled gate + 260 strata gates** (all 9 canonical diagnostic
gates present; the 4,212 diagnostic `strata_*` keys correspond
structurally exactly to the gated (non-excluded, count>0) entries of
the 5,508 serialized strata results — key-set equality checked, no
values recomputed). Serialized metrics: pooled trimmed ratio
`0.6698809606076599 > 0.60` FAIL; partial trimmed ratio
`0.41250875418527655 <= 0.90` PASS with 35,093 >= 1,000 candidates;
both ratios agree exactly with `sinePanel`. The preregistered rule
(`w87_preregistration.md:208-213`) grants `RENORM_PARTIAL_BENEFIT_…`
only when pooled fails **and every other diagnostic gate passes**;
260 strata failures therefore force **RENORM_REJECTED**. The frozen
evaluator branch (`w87_evaluate.py:1062-1065`) checks only
pooled/partial/candidates and serialized
`RENORM_PARTIAL_BENEFIT_POOLED_FAIL`. That discrepancy is preserved
verbatim in the separate strict receipt
(`D:/ARCMesh/W88-audit-20261212/evidence/w88_audit_receipt.json`,
SHA-256 below); W87 was not patched, rerun or rescored. W72 absolute
verdicts remain separate: bil 367/450, renorm 332/450, FAIL both.

Reusable successor (`tools/w88_verdict.py`, tests in
`tools/w88_test.py`): partial iff the diagnostic failure set is
exactly `{pooled_trimmed_ratio_renorm}`; missing/duplicated/unknown
gates, absent strata gates, non-bool `ok`, non-finite or
ok-inconsistent pooled/partial metrics, and non-integer candidate
floors all raise before any label (W87-mirror case pooled+1 strata
→ REJECTED is a regression test); strict JSON in both directions;
finalization appends the final stage record first (payload hashes
only — manifest/stage-hash keys refused, non-circular), then writes
the sorted LF manifest exclusively, then re-verifies from disk
(exact entry set, hashes, LF, unique stages); post-manifest appends,
overwrites, stale/missing/extra files are all refused/detected,
including verification from a fresh process after exit.

## Part B — W87 DEV2 weighted clean-active-2x2 alternatives

Frozen before any result computation (`FREEZE.json`, 630 files =
622 DEV2 inputs + 8 code/prereg files, analysis2 root below; the
first freeze attempt is retained and disclosed under Defects).
Native stored weights/stages used as-is; analytic sine truth scores
stored samples only. Sufficiency is exact on every frozen check:
trim reproduced exactly (sine/point thr `0.021194356088158936`,
259,328 panel candidates; sine/int thr `0.021870736894797432`,
259,328 — both equal DEV2 `summary.json`); params identical across
variants; `wn` non-finite/negative/>1 = 0/0/0; per-texel `wn`-sum,
stage/`wn`, samplecount, and anchor-vs-bestview violations = 0;
reconstruction `sum wn*chosen == replblend` max diff `7.91e-08`
(0 texels > 1e-5); cross-run bil/renorm shared arrays (valid/level/
fpcat/renormcat/bil/renorm samples + diag banks, 153 comparisons)
0 element mismatches; diag-unknown valid-L0 candidates 0 (the
possible-primary bound therefore collapses onto the definite share
everywhere, and every foreign/missing interval below is a point);
all 36 partition tables conserve (worst relative delta `3.5e-14`).

Headline (accepted partial candidates, definite different-view
clean-primary = depth-clean AND component-clean active 2x2, vs
strict fp-cat 1):

| slice | accepted-partial weighted error | definite clean share | strict share | Δ clean−strict | already-contributing share of definite |
|---|---|---|---|---|---|
| bil panel sine/point **trimmed** | 20.197 (eb) | **0.660** (13.336) | 0.018 | +0.642 | 0.723 |
| bil panel sine/point untrimmed | 160.716 (eb) | 0.349 (56.092) | 0.003 | +0.346 | 0.434 |
| renorm panel sine/point trimmed | 2.624 (er) | 0.563 (1.477) | 0.013 | +0.550 | 0.655 |
| renorm panel sine/point untrimmed | 11.112 (er) | 0.385 (4.282) | 0.004 | +0.382 | 0.621 |

Descriptive class (bil trimmed panel, retained W86 0.50 comparator):
`CLEAN_ALT_WEIGHTED_MAJORITY`, not ambiguous (possible = definite).
The untrimmed majority does not hold: the trimmed-out outliers sit
almost entirely where no clean alternative exists (`none` = 65.1%
of untrimmed weighted error). This does not overturn W86 D5 (strict
proxy, different population: strict here is 0.018 trimmed / 0.003
untrimmed) — it shows the 4x4 proxy understated weighted alternative
availability by ~64 points trimmed, while the candidate-count Q1
understatement (63%) and the weighted statement are different
quantities that happen to land close.

Primary splits (bil, panel, trimmed; total weighted eb 20.197 over
9,812 accepted-partial candidates): alternative state —
already-contributing clean 5,640 cand / 9.640 (47.7%),
unselected-only clean 1,535 / 3.696 (18.3%), none 2,637 / 6.861
(34.0%), possible-only 0. Strict alternative — contributing 65 /
0.112 (0.6%), unselected-only 325 / 0.253 (1.3%), none 98.2%.
Stage — anchor 3,257 / 8.272 (41.0%), contributor 6,555 / 11.926
(59.0%); definite-clean within anchor 5.008/8.272 (60.5%), within
contributor 8.328/11.926 (69.8%). Support class — **missing 100%**
(9,812 / 20.197); foreign, mixed, clean, unknown all exactly 0 on
the panel (foreign interval [0, 0]). Unselected partial candidates
(same slice): 10,669 discarded by disagreement/cap, stored `wn` all
exactly 0, unweighted eb 64.838 (definite-contributing-alt 41.991,
unselected-alt 5.379, none 17.468), all missing class — production
already discards most partial mass where a clean view contributes.
Texel level: 6,561 texels carry trimmed accepted-partial mass;
5,049 (13.336 weighted) have a definite clean different view, 1,512
(6.861) have none; anchor-only 1,141 texels, contributor-only 3,304,
both 2,116. (Candidate- and texel-level definite masses coincide
because alternative status is identical for every partial candidate
at a texel — partial candidates are never themselves clean.)

Secondary: all-component bil trimmed — total 265.151, definite
clean 131.581 (49.6%; contributing 110.270, unselected-only 21.311),
strict 2.380 (0.9%); support missing 254.690 (96.1%), **mixed
10.461 (3.9%)**, foreign/clean/unknown 0; anchor 122.677,
contributor 142.474. Sine/int panel bil trimmed matches the primary
(0.657 definite vs 0.019 strict). The foreign leakage that sank W87
prospective lives in non-panel strata support, not in panel
accepted-partial support classes; a clean-active panel alternative
never carries a foreign active tap by construction of the primary
definition.

## Decision and the one next action

Part A verdict (preregistered text): **RENORM_REJECTED** — the W87
support-renormalization candidate must not be integrated, unchanged.
Part B descriptive class: `CLEAN_ALT_WEIGHTED_MAJORITY` (trimmed,
comparator only). Substantively the weighted story splits the
majority in two: 72.3% of definite-clean mass already blends the
clean view alongside the partial one (suppression of the partial
candidate would renormalize toward already-present clean views),
and 27.7% of definite mass (18.3% of all trimmed accepted-partial
weighted error) has its clean view currently unselected
(disagreement/capped), so admission needs a selection change under
the existing cap rules.

**Next action (one):** fresh-freeze a single DEV successor bake that
suppresses accepted missing-active partial candidates at panel
texels having a definite clean-primary different view — dropping
the partial candidate and renormalizing the remaining accepted
weights (admitting an unselected-only clean view only through the
production cap path, in-bake, so this is not offline inference) —
with no support-kernel change and every preserved W87 gate/stratum
re-earned on that fresh freeze; the untrimmed no-alternative
outlier mass (65%) and the non-panel foreign strata remain the
expected binding constraints and are scored, not assumed away.

## Defects found and fixed pre-analysis (disclosed)

Two harness defects in the first test run (circular-key fragment
missing the plural "stages", test import missing a constant) were
fixed before the first freeze. A third, found when the first audit
receipt attempt hit a false-positive substring check in
`strict_dumps` (legitimate strings containing "Infinity" were
rejected; no receipt was written and no DEV2 result had been
computed), was fixed in `tools/w88_verdict.py` plus a regression
test, and Part B was re-frozen under the fresh analysis2 root
(the aborted first freeze `W88-analysis-20261212/FREEZE.json` is
retained untouched). No kernel semantics, population, or threshold
changed in any fix. One scope gap is disclosed rather than repaired
post-freeze: the preregistered depth-only / component-only / union
clean sensitivities were computed per record by the analyzer's
extraction but not aggregated into the frozen receipt tables; the
claimed comparisons are the primary intersection vs strict, with
the possible-bound collapsing (unknown = 0). Aggregating them would
require a new freeze and is not needed for the decision above.

## Limitations

DEV2 synthetic plates only (Part B); prospective used for integrity
only (Part A). Trimmed shares use the preserved panel quantile trim;
untrimmed shares are reported alongside and tell the outlier story.
Weights/stages are the probe's stored native records (verified
exact above), not a production re-bake. All-component scope is
component >= 0 texels; panel is the gated population. No level>0
candidate enters any population (level-0 only, as frozen).

## Files

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w88_verdict.py` | 21,974 | `5c42de5b4f34bdb76c37e10c1381f61bfab4f58f6cbc7615d18ceeeb4d059da6` |
| `tools/w88_audit.py` | 15,555 | `b2ea03a97af3013dc0cdfc1944e2bed6adbad22e854cbef2f028aeb3be1d5c12` |
| `tools/w88_analyze.py` | 37,661 | `3b8c79139cb99166e9a18905b08dd9c86edfb6422f057971059d8897c1238430` |
| `tools/w88_freeze.py` | 2,244 | `fddf649a8273434ad76f82a7f396f687002068b60ac8889663ef538fb961fbbd` |
| `tools/w88_test.py` | 21,649 | `69eb400597483e28e4c9a869d619b68c262e826ec937a05dbc41599989a57a5b` |
| `Docs/07_validation/w88_preregistration.md` | 12,855 | `36d39e6c7f5ac7f5abfea706064d760be3f4182a68a18a489364ec6f7f1b014d` |
| `Docs/07_validation/w88_evaluation.md` | (this report) | — |
| `D:/ARCMesh/W88-audit-20261212/evidence/w88_audit_receipt.json` | 37,590 | `cc8a7d3051a75994cdf8fc3597301b2b87d6d95293f156b8e486ff92c366a40d` |
| `D:/ARCMesh/W88-analysis2-20261212/FREEZE.json` | 143,658 | `bdb430aa65355dc2c1e6eb1dc111b4ca1140db5bcb6ed2357ef6af510455c41c` |
| `D:/ARCMesh/W88-analysis2-20261212/evidence/w88_results.json` | 257,470 | `9e2c6938d5a5c9e32d53e4d0b611973f23ce459f4d843eab2960d3ca797c523b` |
| `D:/ARCMesh/W88-analysis-20261212/FREEZE.json` (aborted freeze, retained) | 143,658 | `a3ec7c7d807fceb18c7da1a878fc44b8ebc1b9a4e0ab58e512de4c27f45c782b` |

LF `SHA256SUMS` under `D:/ARCMesh/W88-audit-20261212/` (absolute
paths) covers the code, docs, both freezes and both receipts; it is
generated after this report is final (its own hash is reported at
handoff, never written back into a hashed file). All new tool/doc
files are LF (0 CR bytes, verified).

## Commands and timings

Wall-timed foreground shells (`time`): synthetic tests 0.56–0.74 s
per run (5 runs incl. 1 failing first run; scratch retained under
the evidence roots); freeze attempts 5.590 s (aborted root) and
3.840 s (analysis2); audit attempt 0.496 s (failed, no receipt) and
audit 0.479 s; **analysis 51.183 s** (internal: trim 5.383 s, main
41.661 s, total 50.751 s) — the slowest command; receipt/result
extraction and strict-reload checks 0.12–0.19 s each. Timed total
for the shells above ≈ 65.6 s plus manifest packaging at handoff.
Directory creation was certainly short and is not timed.

```text
python tools/w88_test.py
python tools/w88_freeze.py --evidence-root D:/ARCMesh/W88-analysis2-20261212
python tools/w88_audit.py --evidence-root D:/ARCMesh/W88-audit-20261212
python tools/w88_analyze.py --evidence-root D:/ARCMesh/W88-analysis2-20261212
```

Compliance: new files only (`tools/w88_*`,
`Docs/07_validation/w88_*`) plus pre-existing unrelated worktree
state untouched (Python `__pycache__` byproducts of imports are
untracked and retained, never deleted); no prior-tool/production/
`AGENTS.md` edits; nothing deleted anywhere; no installs/downloads/
commits/pushes; CPU only; no GPU/reconstruction/bake; no
real/closed/reserved/W5/blind inputs; prospective content limited to
the three allowlisted files; analytic truth evaluation-only.
