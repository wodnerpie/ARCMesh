# W89 offline feasibility: depth-only already-contributing suppression is a large isolated-silhouette win (panel affected net ratio 0.038, panel ALL 0.905) but regresses disc_front net (affected 1.134, ALL 1.048) — decision W89_BENEFIT_WITH_FOREIGN_HARM, so a fresh native experiment of the depth-only trigger as-is is not warranted (no prior verdict changed)

Single counterfactual on W87 DEV2 stored production bilinear records
only (bil arm; no re-bake, no admission, no kernel change), under
`w89_preregistration.md`. After normal production disagreement/cap,
iff another already-accepted fully depth-supported (rcat 2) active
level-0 view contributes at a texel, accepted partial-depth (rcat 1)
level-0 views (anchor included) are dropped and remaining actual
positive weights renormalized; otherwise the stored weights are
reproduced exactly. The decision reads only valid/level/rcat/stage/wn
(`tools/w89_policy.py`); component labels, truth and errors score
afterwards. W85 PARK, W84/W86 verdicts, W87 `RENORM_REJECTED`
(preregistered-text verdict) and W88 Part A `RENORM_REJECTED` / Part B
comparator class stand verbatim. Source candidate samples and
candidate error metrics are unchanged by construction. Development
pre-seam (`replblend`) numbers are not exported quality.

## Sufficiency (exact; no fatal failure)

Frozen before computation: `FREEZE.json` (309 files = 298 DEV2 bil
inputs + 11 code/prereg files; SHA-256 below). Trim reproduced
exactly (sine/point thr `0.021194356088158936`, sine/int
`0.021870736894797432`; 259,328 panel candidates each — equal DEV2
`summary.json`). Baseline reconstruction `sum wn*chosen == replblend`
max diff `7.91e-08`, 0 texels > 1e-5 (W88 accuracy; equals DEV2
summary sine/point recon `7.905189391976819e-08`). Panel net/gross
reproduction vs DEV2 `blendAttribution` is bitwise (relative error
0.0 both combos; 50,851 panel texels). `wn` non-finite/negative/>1 =
0/0/0; wn-sum, stage/`wn`, samplecount and anchor-vs-bestview
violations all 0; params identical; covered-index matches; unchanged
texels bitwise identical to baseline reconstruction (0 violations);
counterfactual non-finite 0; positive-weight non-contributors 0;
conservation worst relative delta `3.1e-16` (4 tables). Inventories
(both combos pooled): valid level>0 candidates **0** (level>0
semantics rest on synthetic controls only); rcat valid-L0 counts
0/1/2/3/4/5/6 = 0 / 744,972 / 3,983,276 / 376 / 0 / 0 / 0 (376
zero-support candidates exist; 18 contributing, retained
conservatively, never trigger/drop); diag-unknown valid-L0
candidates 0 (every foreign interval below is a point); panel
foreign/mixed contributing candidates 0. Chosen == bilinear exactly
on level-0 candidates (max diff 0.0). 1,360,509 component<0 texels
excluded from all scopes.

## Headline blend results (pre-seam, sine truth)

Primary slice (bil, sine/point). Net = summed per-texel mean RGB
squared error; MAE summed likewise; cancellation = net/gross.

| population | texels | net base -> CF (ratio) | MAE ratio | gross base -> CF | cancel base -> CF |
|---|---|---|---|---|---|
| panel ALL | 50,851 | 109.743 -> 99.351 (**0.905**) | 0.871 | 165.962 -> 141.841 | 0.661 -> 0.700 |
| panel TRIMMED_TEXEL (fixed trim) | 6,561 | 38.579 -> 32.257 (**0.836**) | 0.725 | 74.059 -> 58.222 | 0.521 -> 0.554 |
| panel AFFECTED | 4,685 | 10.801 -> 0.410 (**0.038**) | 0.219 | 24.559 -> 0.438 | 0.440 -> 0.936 |
| allcomp ALL | 524,503 | 2911.621 -> 2786.885 (0.957) | 0.910 | 3495.728 -> 3164.424 | 0.833 -> 0.881 |
| allcomp AFFECTED | 64,919 | 165.588 -> 40.851 (0.247) | 0.317 | 377.949 -> 46.644 | 0.438 -> 0.876 |
| allcomp TRIMMED_TEXEL | 85,405 | 404.451 -> 324.552 (0.802) | 0.710 | 766.212 -> 548.631 | 0.528 -> 0.592 |

Sine/int is concordant (panel ALL 115.992 -> 105.357, ratio 0.908,
MAE 0.894; panel AFFECTED ratio 0.065; allcomp ALL ratio 0.955).
Unaffected texels are exactly unchanged against baseline
reconstruction; against stored float32 `replblend` their summed net
ratio is 1 + 7e-11 (panel sine/point), the reconstruction rounding
itself — no weight or colour changed there. Cancellation rises
because dropped partials carried most gross error: on affected
texels retained cleans nearly agree (net/gross 0.88–0.94), so the
blend stops relying on error cancellation between partial and clean
views.

Candidate weighted mass links exactly to W88 (bil, panel,
sine/point): accepted-partial `sum wn*eb` = 20.197 trimmed /
160.716 untrimmed (W88: 20.197 / 160.716); dropped subset = 9.640
trimmed (W88 already-contributing mass 9.640, 47.7%) / 24.322
untrimmed; dropped candidates 6,613 panel (89,862 allcomp). The
panel ALL gain (-10.392 net) is small next to the affected gain
(-10.392 on 9.2% of panel texels) because 90.8% of panel baseline
net sits on unaffected texels — overwhelmingly single-partial-view
texels with no clean alternative (the W88 untrimmed `none` outliers
remain the binding mass, now untouched by construction).

## False-clean replacements and anchors (evaluation-only labels)

Off-panel the depth-only trigger sometimes upweights depth-valid
foreign taps. Sine/point, allcomp affected (64,919 texels, 89,862
dropped candidates, dropped wn mass 28,726.860 summed over texels):
shifted mass onto component-clean trigger views 26,564.612 (92.5%),
onto definite false-clean (rcat 2 but class foreign/mixed) views
2,162.248 (7.5%), onto unknown-class views 0.000 — possible-only
texels 0, so the definite false-clean share is exact, not a bound
on DEV2.

| split (sine/point, allcomp affected) | texels | net base -> CF (ratio) |
|---|---|---|
| false-clean texels F | 6,403 | 37.296 -> 34.327 (**0.920**) |
| clean-trigger-only texels | 58,516 | 128.292 -> 6.524 (0.051) |
| depth-step set (any foreign/mixed contributor) | 8,547 | 43.004 -> 34.527 (0.803) |
| no-foreign-contributor texels | 56,372 | 122.585 -> 6.324 (0.052) |
| anchor already clean (retained trigger) | 45,629 | 84.403 -> 7.881 (0.093) |
| anchor dropped (contributor trigger only) | 19,290 | 81.185 -> 32.971 (0.406) |

The anchor splits coincide exactly on DEV2 (anchor-dropped ==
contributor-trigger-only: identical counts and sums — every affected
anchor is empirically either clean-retained or partial-dropped).
False-clean texels dominate what remains after the policy (34.327 of
40.851 affected residual net) although in aggregate they still
improve slightly (0.920): dropping their partial views helps more
than upweighting their foreign depth-clean views hurts, except on
one component (next section). Panel anchors are already clean by
construction of the panel population (0 foreign/mixed panel
contributors); the panel-only anchor split is not tabulated
separately in the receipt (splits are pooled allcomp; panel affected
total 4,685 given above).

## Depth steps vs isolated silhouettes (per-component regressions)

Affected-set net ratios, sine/point (sine/int in receipt; same
ordering): panel `<variant>` 0.038, cont_curved 0.029, cont_planar
0.038, slit_sub_upper 0.062, slit_sub_bridge 0.030, slit_sub_lower
0.074, slit_wide_upper 0.035, slit_wide_bridge 0.087,
slit_wide_lower 0.037, close_back 0.082, close_front 0.078,
curl_lower 0.095, curl_facet1 0.094, curl_facet2 0.046, curl_upper
**0 affected texels** (35,928 texels, ratio undefined — no-op,
unidentifiable), disc_back 0.434, **disc_front 1.134** (3,199
affected texels; ALL-set ratio 1.048 over 15,628 texels, net
17.486 -> 19.829 affected / 49.330 -> 51.673 all). Sine/int replicates
disc_front harm (affected 1.150, ALL 1.053) and improves everywhere
else. Disc_front MAE improves while MSE worsens (affected MAE ratio
0.842 sine/point): the policy removes typical error but concentrates
larger outliers on the front plate of the covered disc pair — the
depth-step geometry where a depth-valid foreign tap survives on the
back disc. Isolated silhouettes (panel and continuous plates) gain
almost everything available (affected ratios 0.03–0.04); slit/close/
curl depth steps still gain (0.03–0.10) because their dropped
partials were worse than their foreign retained taps; only the disc
pair's front plate crosses into net harm.

## Decision (preregistered gates, primary slice)

| gate | value | fires? |
|---|---|---|
| sufficient (no fatal failure) | true | yes |
| panel ALL / TRIMMED / AFFECTED ratios < 1 | 0.905 / 0.836 / 0.038 | benefit yes |
| false-clean set ratio > 1 | 0.920 (F non-empty) | no |
| component harm (affected >= 30, ratio > 1.05) | disc_front 1.134 | **yes (comp 16)** |

Label: **W89_BENEFIT_WITH_FOREIGN_HARM**. Answer to the warranted
question: **no** — a fresh native experiment baking exactly this
depth-only suppression is not warranted as-is, because the same
trigger that produces the panel gain regresses a whole depth-step
component on both combos. The next step, if pursued, must first
distinguish depth-valid foreign taps from clean taps with an
inference-legal signal (no component labels/truth), under a fresh
freeze that re-earns the pooled gate and the disc/close/slit strata;
loosening the 1.05/30-texel comparators on this evidence would repeat
the preserved W82–W87 pattern. The unselected-only clean slice (W88:
18.3% of trimmed definite mass) remains untouched and untested here.

## Defects, unidentifiable records, limitations

No harness defect was found: synthetic tests passed on first run
(43 checks), freeze succeeded first attempt (309 files), single
analysis completed first attempt with zero fatal failures and no
post-freeze code change. Unidentifiable/bounded items, reported not
guessed: level>0 (0 stored candidates — synthetic controls only);
rcat 4/5/6 (0 records); curl_upper affected behaviour (0 affected
texels); panel-only anchor split (not tabulated); non-repl-valid
texels (1,360,509 component<0 texels excluded; triggered
non-repl-valid texels 0). Class-unknown mass is exactly 0 on DEV2,
so false-clean shares are points, but that collapse is a DEV2
property, not a policy guarantee. DEV2 synthetic plates only; bil
arm only; pre-seam space only — seam gains, export quantization and
held-view strata (where W87 prospective failed) are untouched and
unclaimed. Candidate-level metrics are unchanged by construction
and were not used to select anything.

## Files

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w89_policy.py` | 8,139 | `7508e563a2f85309c725869d0e70abafbb3485991d8eab4887e8b6570ffa2a25` |
| `tools/w89_analyze.py` | 30,492 | `ac72bf9d5bfd2c12f09bb5aa3c29663e0a3fc163f48fa230b682df990f98b421` |
| `tools/w89_freeze.py` | 2,264 | `411bef86d16c69ef3eacb48c0b4a27850658016727e4b78755350ad43944e99a` |
| `tools/w89_test.py` | 14,430 | `cec5ad960b260d49fe30dd1f05de2f45d6571f318b4b838d5dbe35a8e3d0841d` |
| `tools/w89_finalize.py` | 5,577 | `6092eaf5c35b46ef9cf272d14d3917eb7b0e44ce551b66b82ff67772f6e5f61f` |
| `Docs/07_validation/w89_preregistration.md` | 16,734 | `e5408813a03097fcd6176c771d8f539f588f04f49482f14d29d26971b7e0ea1e` |
| `Docs/07_validation/w89_evaluation.md` | (this report) | — |
| `D:/ARCMesh/W89-analysis-20261212/FREEZE.json` | 69,772 | `7d880d31deb99c96f510dc6687708eca5ab34224c5170650c03101240549641b` |
| `D:/ARCMesh/W89-analysis-20261212/evidence/w89_results.json` | 69,934 | `ffc55dc93e7c536369e0e5c8bb47e672900b2d09ddf2db81cda6ef242936c505` |

LF manifest: strict finalization (W88 protocol, reused by reference)
over `D:/ARCMesh/W89-final-20261212/results/` plus a top-level
absolute-path LF `SHA256SUMS` under `D:/ARCMesh/W89-final-20261212/`
covering code, docs, freeze and receipt. Both are generated after
this report is final; the top-level manifest hash is reported at
handoff and never written back into a hashed file. All new tool/doc
files are LF (0 CR bytes, verified).

## Commands and timings

Wall-timed foreground shells (`time`): synthetic tests **0.563 s**;
freeze **1.894 s**; **analysis 15.272 s — slowest command** (internal
trim 3.567 s, main 9.736 s); receipt extractions 0.135–0.161 s each
(4 shells). Timed total through analysis ≈ 18.2 s. Finalization and
independent post-exit verification run at handoff after this report
froze (hashes above); their durations are reported in the handoff,
not written back. Byte compilation and directory creation were
certainly short and are not timed.

```text
python tools/w89_test.py
python tools/w89_freeze.py --evidence-root D:/ARCMesh/W89-analysis-20261212
python tools/w89_analyze.py --evidence-root D:/ARCMesh/W89-analysis-20261212
python tools/w89_finalize.py --evidence-root D:/ARCMesh/W89-analysis-20261212 --final-root D:/ARCMesh/W89-final-20261212
```

Compliance: new files only (`tools/w89_*`,
`Docs/07_validation/w89_*`) plus pre-existing unrelated worktree
state untouched (Python `__pycache__` byproducts retained, never
deleted); no prior-tool/production/`AGENTS.md` edits; nothing
deleted anywhere; no installs/downloads/commits/pushes; CPU only;
no GPU/reconstruction/bake; no real/closed/reserved/W5/blind/
prospective inputs (DEV2 bil arm only, hash-frozen); analytic truth
and component classes evaluation-only.
