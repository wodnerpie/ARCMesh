# W90 offline attribution: disc_front regression is Mech1 foreign-upweight amplification (+15.289) overwhelming beneficial partial removal (Mech2 -13.007), net +2.343 — but stored fp Accept codes are near-constant `noneSafe` on affected texels (panel allSafe benefit share 0.0011), so no geometry guard is justified and selection is parked — decision W90_PARK_SELECTION (no prior verdict changed)

Single offline attribution on W87 DEV2 stored production bilinear
records only (`run-bil`), reproducing the W89 depth-only policy
unchanged (`tools/w89_policy.py` imported; no new bake/selection
policy, no threshold fitting), under `w90_preregistration.md`. W85
PARK, W84/W86 verdicts, W87 `RENORM_REJECTED`, W88 Part A
`RENORM_REJECTED` / Part B comparator class, and W89
`W89_BENEFIT_WITH_FOREIGN_HARM` stand verbatim. Ground
truth/component classes score after weights are fixed; footprint
codes categorise afterwards and never feed the policy. Point and
integrated sine are reported throughout; both reproduce W89 exactly.

## Sufficiency (exact; no fatal failure)

Frozen before computation: `FREEZE.json` (313 files = 298 DEV2 bil
inputs + W89 receipt + 14 code/prereg files; SHA-256 below). Trim
reproduced exactly (sine/point thr `0.021194356088158936`, sine/int
`0.021870736894797432`; 259,328 panel candidates each). Baseline
reconstruction `sum wn*chosen == replblend` max diff `7.91e-08`, 0
texels > 1e-5; wn non-finite/negative/>1 = 0/0/0; wn-sum,
stage/`wn`, samplecount and anchor-vs-bestview violations all 0;
params identical; covered-index matches; unchanged texels bitwise
identical (0 violations); counterfactual non-finite 0; triggered
non-repl-valid 0. Decomposition conservation: max per-texel
|Mech1+Mech2+Mech3 - independent grouped delta| `2.78e-17`
(tolerance `1.09e-09`); grouped-vs-blend delta max diff `6.96e-09`
(rounding only, reported not attributed); stored-population
conservation worst relative delta `3.1e-16`. DEV2 summary panel
net/gross reproduction relative error 0.0 both combos; W89 receipt
reproduction (panel ALL/AFFECTED/TRIMMED net ratios and bases,
disc_front AFFECTED net ratios 1.1340137544 point / 1.1504928191 int)
relative error 0.0 everywhere. Group partition violations 0;
retained unknown-class candidates 0 (retained missing 178,706,
inventoried as group O; O contributes 0.000 to every headline
population below — retained views on affected texels are empirically
clean or foreign/mixed on DEV2). Level>0 valid candidates 0 (as W89).
1,360,509 component<0 texels excluded.

Footprint source audit: PASS on the hash-frozen `tools/w87_probe.cpp`
(13/13 mechanical checks: category body contains no winner-id /
component / truth / diag tokens, reads depth validity + `depth > 0`
+ barrier-segment test, returns Accept only past that test; builders
segment reads mesh vertices/triangles + cameras only; caller passes
`projected.u/v, view.depthMap, camera dims, view index, context`;
storage at line 3239 and serialization `_viewfpcat.u8` present;
Accept = 1). Empirically, fp codes are identical across point/int
combos: 0 mismatches in 11,553,288 checked (variant, view, texel)
cells — consistent with geometry-only (source colours differ,
geometry does not). The stored codes may therefore be called
inference-legal *inputs*; whether they *separate* is a different
question, answered below (they do not, on DEV2 affected texels).

## Headline decomposition (sine/point primary; sine/int concordant)

Delta = recon-space net MSE change (CF - baseline), summed over
affected repl-valid texels. Mech1 = retained foreign/mixed
upweighting terms; Mech2 = dropped-partial terms (negative = removal
benefits); Mech3 = non-foreign retained upweighting (selfC shown in
terms). Mech1+Mech2+Mech3 = delta exactly; all six cross terms are in
the receipt.

| population | texels | delta net (pos / neg mass) | Mech1 | Mech2 | Mech3 |
|---|---|---|---|---|---|
| panel AFFECTED | 4,685 | -10.392 (-10.411 ben / +0.019 harm) | 0.000 | **-10.672** | +0.280 |
| disc_front AFFECTED | 3,199 | **+2.343** (+7.367 / -5.023) | **+15.289** | **-13.007** | +0.061 |
| allcomp AFFECTED | 64,919 | -124.737 (+11.178 / -135.915) | +27.096 | -156.187 | +4.354 |

Panel terms: selfD -9.914 (dropped gross removal), crossCD -0.758,
selfC +0.280; `cancelDR` summed +0.379 (dropped errors *aligned* with
retained, so removing them also removes aligned cross error). Disc
terms: selfF +15.250, crossFC +0.040 (Mech1 +15.289, all positive on
937 foreign-present texels, 0 negative); selfD -8.477, crossFD
-4.280, crossCD -0.250 (Mech2 -13.007, benefit on 3,156/3,199
texels); selfC +0.061. `cancelDR` disc summed +2.265 (again aligned,
dominated by the foreign retained vector: crossFD = -2*<gF,gD>/3 is
the large term). Sine/int replicates every sign and ranking:
disc delta +2.693 = Mech1 +15.921 (selfF +15.858, crossFC +0.062)
+ Mech2 -13.332 + Mech3 +0.104; panel -10.635 = 0 -11.137 +0.502.

Mechanism verdicts against the preregistered hypotheses:

- **H1 (foreign upweighting) supported.** Disc harm is Mech1:
  foreign-present disc texels (937) carry delta +5.537 of the +2.343
  net (their Mech2 removal benefit is -9.754), while no-foreign disc
  texels (2,262) *gain* -3.194. Mech1_net is 6.52x disc delta_net
  (point) because Mech2 offsets most of it.
- **H2 (losing cancellation) falsified as the harm driver.** Mech2
  is strongly *negative* (beneficial) on panel, disc and allcomp:
  dropped partials did not cancel retained error on DEV2 — their
  summed inner product with retained error is positive (aligned)
  everywhere headlined, so dropping them removes aligned error.
  Positive Mech2 mass is negligible (disc +0.007 of 7.367 harm).
- **H3 (clean-only outliers) falsified as the disc explanation.**
  Clean-only-retained disc texels are exactly the no-foreign disc
  set on DEV2 (2,262 texels; O empty there): their total positive
  delta mass is 0.004365 (0.06% of disc harm), Mech3 there is
  +0.059 against Mech2 -3.253. Clean amplification (Mech3, always
  >= 0 gross self terms at lamR > 1) is a small tax everywhere
  (panel +0.280 on -10.392), never the disc driver.

Per-component (point; int same ordering): every component gains
except disc_front. Mech1 is also large on disc_back (+10.753) but
Mech2 there is -30.475 (net -18.770, ratio 0.434); close_front/slit/
curl components have Mech1 <= +0.44. Disc_front is the only component
where Mech1 exceeds the Mech2 removal benefit.

## Anchor/contributor and foreign splits (disc_front, sine/point)

| split | texels | delta | Mech1 | Mech2 |
|---|---|---|---|---|
| anchor dropped (= contributor-trigger-only) | 1,013 | +4.718 | +15.161 | -10.468 |
| anchor already clean retained | 2,186 | -2.375 | +0.128 | -2.539 |
| drop anchor only | 712 | +3.783 | +12.875 | -9.107 |
| drop both stages | 301 | +0.936 | +2.287 | -1.361 |
| drop contributor only | 2,186 | -2.375 | +0.128 | -2.539 |

99.2% of disc Mech1 sits on anchor-dropped texels. Foreign-present
anchor-clean texels (211) still net -0.593. The anchor-dropped ==
contributor-trigger-only coincidence is exact on DEV2 (as in W89):
every affected anchor is empirically clean-retained or
partial-dropped. Allcomp anchor splits (point): anchor-clean
-76.523 (Mech1 +2.102), anchor-dropped -48.214 (Mech1 +24.994) —
off-disc, Mech2 wins both ways.

## Independent events: variant duplication is real for disc, rare for panel

Pooled sine/point affected records: 64,919 records = 18,820 distinct
exact `(world, component)` keys (rounded-9 sensitivity: 18,268).
Group sizes: 1x11,528, 2x151, 3x506, 5x503, 8x6,132. The 8-repeat
groups are the eight variants other than `curved_sub0`, whose exact
world keys match *no* other variant (atlas/world shift for that
scene); pairwise disc correlations among the other eight are r = 1.0
on exactly 300 shared affected keys each pair, with identical delta.
Multi-repeat groups: view-evidence-signature identical 99.56%,
delta identical (<=1e-12) 99.56%, fp category identical 100% — the
repeats are duplicates, not independent draws, with the 0.44%
non-identical tail retained as uncertainty. Panel keys barely repeat
at all: pairwise matched exact keys median 0 (max 53), so panel
4528 distinct keys / 4685 records are near-independent events, while
disc harm is 737 harm records over **184 independent harm keys**
(point; int 181) — an average 4.0 repeats per harm key.

Repeat-weighting matters for the pooled disc net: exact-key
representative (earliest variant) disc delta is **-0.508** (pos
1.479 / neg 1.987) versus pooled +2.343, because harm keys repeat
more than benefit keys. This does not overturn the pooled W89
regression (the preregistered W89 population is pooled), but it
bounds its independent-event content: 184 harm events, top 10 = 44.4%
of representative harm mass, top 100 = 99.1%. Pooled concentration
(point): disc harm top-10 records 12.1%, top-100 60.8%, top-250
88.4% of 7.367; panel harm mass is trivial (0.019) and diffuse.
Cross-combo: disc records matched point/int (3,190) delta r = 0.963,
sign concordance 97.1% — the two combos are near-duplicates of the
same events, hence the both-combos gate is a consistency check, not
independent replication.

## Footprint codes: inference-legal, but near-constant on affected texels

Retained-contributor fp==Accept (code 1) candidate share (point):
all retained views overall 42.2%, but on *affected* texels only
panel 1.04% (77/7,402), disc 3.89% (207/5,342), allcomp 1.57%.
Dropped candidates are 0% Accept (89,842 TapInvalid-ish codes).
A texel is allSafe only if *every* retained view is Accept:

| population (point) | allSafe | someSafe | noneSafe |
|---|---|---|---|
| panel AFFECTED | 3 texels, delta -0.012 | 74, -0.081 | 4,608, -10.299 (+0.019 harm) |
| disc AFFECTED | **0 texels** | 207, -0.020 (all no-foreign) | 2,992, +2.363 (all 937 foreign-present here) |
| allcomp AFFECTED | 30 texels, delta -0.027 | 1,579, -0.721 | 63,310, -123.988 |

Trigger-only categories are numerically identical to
retained-contributor categories on every affected population in the
receipt (retained == triggerClean set on DEV2 affected texels,
empirically). Retained foreign views overall are 26.6% Accept, but
on disc foreign-present texels every retained view is noneSafe
(0 Accept candidates among their retained views' texel category) —
the code does not flag the damaging texels selectively; it flags
almost everything affected, beneficial panel texels included.
Descriptive headroom under the single preregistered Accept-only
category (subset sums of the existing W89 delta, no fitted
threshold): panel allSafe benefit retained = 0.012/10.392 = **0.11%**
(point; int 0.12%); even allSafe+someSafe retains 0.89%. Disc harm
"flagged" share is trivially 100% because disc has zero allSafe
texels — a degenerate flag that would also switch off the panel win.
The codes are geometry-only (audit above) but on DEV2 they separate
nothing usable: affected texels live at depth edges where the 4x4
footprint rect almost always contains an invalid tap or a barrier
segment.

## Decision (preregistered gates, both combos)

| gate | sine/point | sine/int |
|---|---|---|
| panelHeadroom (>=50% benefit on allSafe) | **fail** (share 0.0011) | **fail** (0.0012) |
| discFlagged (allSafe disc net <= 0, >=50% harm flagged) | pass (trivially; 0 allSafe texels, flag share 1.0) | pass (trivially) |
| mechForeignMajority (Mech1 >= 50% disc net) | pass (6.52x) | pass (5.91x) |
| dedupEnough (>=30 harm keys, >=30 panel keys) | pass (184 / 4,528) | pass (181 / 4,529) |
| fpAuditOk | pass | pass |

Label: **W90_PARK_SELECTION**. Answer to the warranted question:
**no geometry guard is justified on this evidence.** The mechanism
is identified — upweighted retained foreign/mixed views (Mech1,
99% anchor-dropped on disc) overwhelm a genuinely beneficial partial
removal — but the only stored inference-legal separator tested
(fp Accept-only, no fitting) is near-constant `noneSafe` exactly
where the policy fires, so guarding on it would park the panel win
along with the disc harm. Selection therefore stays parked: the
W89 depth-only trigger remains not warranted as-is, and a successor
would need a *different* inference-legal signal that separates
retained foreign taps at affected texels, under a fresh freeze
re-earning pooled and disc strata. Loosening the 0.5 headroom
comparator on this evidence would repeat the preserved W82-W87
pattern; the comparator was fixed before computation.

## Defects, unidentifiable records, limitations

One synthetic-test harness bug (array truth-value in a partition
check) failed the first test run pre-freeze; fixed before freeze, no
analysis affected (tests then passed first frozen run). Freeze
succeeded first attempt (313 files); the single analysis completed
first attempt with zero fatal failures and no post-freeze code
change. Unidentifiable/bounded items, reported not guessed:
`curved_sub0` exact-world uniqueness (its keys are singletons by
construction of the key; rounded-9 merges only 552 extra groups
overall and does not rescue cross-variant panel matching);
disc representative net sign flip (-0.508 vs pooled +2.343) is a
repeat-weighting bound, not a second pooled estimate; Mech1/Mech3
allocation of retained-retained cross terms (FC/FO to Mech1, CO to
Mech3) is a stated convention — raw pair terms in the receipt:
disc crossFC +0.040 / crossFD -4.280 / crossCD -0.250 (point), so no
reallocation overturns H1/H2; fp audit is a text audit of one frozen
source copy plus cross-combo empirics, not a formal proof; O-group
retained views are exactly 0 on headline populations (missing/
unknown retained mass exists only off-affected or in other
components' inventories); curl_upper has 0 affected texels (as W89).
DEV2 synthetic plates only; bil arm only; pre-seam space only;
point/int share texels (r = 0.963 disc delta) and are not independent
replication. Candidate-level metrics unchanged by construction.

## Files

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w90_attribution.py` | 15,285 | `92848034aea50112e23f3862915046982a9ae5f163287bbf6b2dfa470206c3ec` |
| `tools/w90_analyze.py` | 45,602 | `75dbf7238ce0ce324c64abfbe324e02ad559c49c10c4b435f154c74ba18e97ba` |
| `tools/w90_freeze.py` | 2,244 | `37452ca43d30a2e8290ff51c2489d314fc742b3044c3e7b8b38bc873e00b0414` |
| `tools/w90_test.py` | 19,120 | `c41ca4998a7a546eceee6bdd586fd7b5a8c86be119d5a96171d7f2a63514ab19` |
| `tools/w90_finalize.py` | 5,459 | `aa87a95218319720ee521a4eaab62b124e58cde1e1becdbe9146e5a52990a429` |
| `Docs/07_validation/w90_preregistration.md` | 23,515 | `84a94d173e0f6db6c56309a8aa45c17e85b987649e1624991d2465a1fce5ea68` |
| `Docs/07_validation/w90_evaluation.md` | (this report) | — |
| `D:/ARCMesh/W90-analysis-20261212/FREEZE.json` | — | `a2cc98e136cc12fdf65ee655430e651a6dbb57d9b7e6aa96adcbd9a8b425451b` |
| `D:/ARCMesh/W90-analysis-20261212/evidence/w90_results.json` | — | `4085ff3fbb92911cc3724e5838881ce7eb16613a298c7db17027424d2d345775` |

LF manifest: strict finalization (W88 protocol, reused by reference)
over `D:/ARCMesh/W90-final-20261212/results/` plus a top-level
absolute-path LF `SHA256SUMS` under `D:/ARCMesh/W90-final-20261212/`
covering code, docs, freeze and receipt. Both are generated after
this report is final; the top-level manifest hash is reported at
handoff and never written back into a hashed file. All new tool/doc
files are LF (0 CR bytes, verified for the six files above).

## Commands and timings

Wall-timed foreground shells (`time`): byte compilation 0.232 s;
synthetic tests 0.674 s (44 checks; an earlier pre-freeze test run
failed on a test-harness bug in 0.465 s, fixed before freeze);
freeze **2.012 s**; **analysis 23.220 s — slowest command** (internal
trim 4.446 s, main 14.914 s, total 22.699 s); receipt extractions
0.133-0.177 s each (4 shells). Timed total through analysis
(incl. the failed pre-freeze test run) ≈ 27.6 s. Finalization and
independent post-exit verification run at handoff after this report
froze (hashes above); their durations are reported in the handoff,
not written back. The hash listing for the table above was certainly
short and is not timed.

```text
python -m py_compile tools/w90_attribution.py tools/w90_analyze.py tools/w90_freeze.py tools/w90_test.py tools/w90_finalize.py
python tools/w90_test.py
python tools/w90_freeze.py --evidence-root D:/ARCMesh/W90-analysis-20261212
python tools/w90_analyze.py --evidence-root D:/ARCMesh/W90-analysis-20261212
python tools/w90_finalize.py --evidence-root D:/ARCMesh/W90-analysis-20261212 --final-root D:/ARCMesh/W90-final-20261212
```

Compliance: new files only (`tools/w90_*`,
`Docs/07_validation/w90_*`) plus pre-existing unrelated worktree
state untouched (Python `__pycache__` byproducts retained, never
deleted); no prior-tool/production/`AGENTS.md` edits; nothing
deleted anywhere; no installs/downloads/commits/pushes; CPU only;
no GPU/reconstruction/bake; no real/closed/reserved/W5/blind/
prospective inputs (DEV2 bil arm + W89 receipt only, hash-frozen);
analytic truth, component classes and fp codes evaluation-only
after weights fixed, except the fp source audit (text) which
precedes categorisation.
