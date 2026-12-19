# W86 offline attribution: mandatory bilinear floor mostly discarded at candidate level (62.8% of trimmed mass rejected by disagreement/cap) but the surviving accepted third dominates texel blend error where it lands (M2/net 0.995) — almost none of it avoidable by view selection (0.39% of weighted mandatory mass has a fully-supported alternative view); frozen decision MIXED_BOUNDED (dev evidence only, W85 PARK and all W84/W85 verdicts intact)

Offline attribution on retained development evidence
(`D:/ARCMesh/W84-devfix2-20261212`) under the frozen spec in
`w86_preregistration.md`. No production change, no re-bake, no
prospective access. **Decision (frozen rule): MIXED_BOUNDED** —
neither named branch fires: `SELECTION_WORTH_PURSUING` requires
avoidable share `D5 >= 0.50` (actual 0.0039) and `MOSTLY_DISCARDED`
requires mandatory net share `D4 < 0.10` (actual 0.9951). The
components, not the label alone, are the finding: selection
already discards most of the candidate-level floor, and what
survives lands almost exclusively where no fully-supported
alternative view exists on dev.

| component | value | meaning |
|---|---|---|
| D1 discarded share (trimmed mandatory mass in disagreement/cap-dropped) | 0.6275 | never enters the blend |
| D2 anchor share (trimmed mandatory mass that is the best view) | 0.1208 | always blended |
| D4 M2/net on trimmed-mandatory determined texels | 0.9951 | net blend error there is ~entirely the mandatory vector |
| D5 avoidable share of weighted mandatory mass (alt fully-supported view present) | 0.0039 | substitution headroom ≈ 0 |
| D6 determined coverage (trimmed / untrimmed mandatory mass) | 0.9412 / 0.9893 | records sufficient under the frozen 0.90 gate |

## Trim reproduction (exact)

Pooled matched candidates **264,964**, threshold
**0.01754391822277831**, retained **251,715** — identical to W85
and to `results/summary.json` (the run aborts on any mismatch;
none occurred). Trimmed mandatory mass 125.340 (74,347
candidates, codes 2+4 only, as in W85); untrimmed mandatory mass
915.987 (87,596 candidates). Cross-run stored arrays
(`viewvalid/viewlevel/viewfpcat/texel_component/viewl0bil`)
between `run-fp` and `run-bil` are byte-identical on all
9 variants (0 mismatches).

## Stage attribution (production replay, bake.cpp:930-1014)

Selection reproduced from stored `bestview`, chosen-level colours
(disagreement `<=0.12`) and the cap-3 rule; weights recovered
from the stored replicated blend under the frozen fit rules
(below). Counts/mass are per-candidate bilinear squared error
(`eb`, W85 definition) for mandatory candidates only:

| stage | trimmed n | trimmed mass | share | untrimmed n | untrimmed mass | share |
|---|---|---|---|---|---|---|
| anchor (best view) | 11,006 | 15.141 | 0.121 | 13,240 | 151.649 | 0.166 |
| contributor (cap-inactive) | 1,255 | 6.741 | 0.054 | 2,792 | 114.912 | 0.125 |
| contributor (cap fit-unique) | 21,421 | 20.996 | 0.167 | 23,144 | 97.401 | 0.106 |
| cap-dropped fit-unique | 29,937 | 53.942 | 0.430 | 32,230 | 147.035 | 0.160 |
| cap-dropped all-fits | 2,144 | 2.957 | 0.024 | 2,177 | 3.706 | 0.004 |
| disagreement-rejected | 4,531 | 21.755 | 0.174 | 9,949 | 397.220 | 0.434 |
| cap-ambiguous | 4,033 | 3.805 | 0.030 | 4,044 | 4.060 | 0.004 |
| cap-unresolved | 20 | 0.004 | 0.000 | 20 | 0.004 | 0.000 |

Accepted (anchor + both contributor rows) = **34.2%** of trimmed
mandatory mass (42.878) and 39.7% untrimmed (363.962);
determined-discarded = **62.8%** trimmed (D1) and 59.8%
untrimmed. The cap is the main trimmed-mass filter (43.0%
dropped fit-unique; the 3-view cap binds on ~97% of matched
texels — sample-count 3), disagreement the main untrimmed one
(43.4%, the large-error outliers disagree with the anchor).
Anchor-vs-contributor: mandatory anchors are only 12.1% of
trimmed mass, but contributors — views production happily
averages in — carry another 22.1%.

Validation of the replay is exact: reproduced passer/cap counts
match stored `samplecount` on every matched texel of every
variant (0 mismatches), `prod_sourceview == bestview` on
50,820/50,820 matched texels, zero luminance-borderline views,
zero best-invalid/no-blend texels, and the stored probe
replication counters (`blendMaxAbsDiff`, single-view max diff)
are 0 on all variants. Weight fits: cap-inactive fits pass
on every cap-inactive matched texel (**zero failures**); overall max fit
residual 8.1e-6 < the frozen 1e-5; 44,284/50,820 matched texels
determined (unique accepted set + weights), 6,502 cap-ambiguous,
34 unresolved (their trimmed mandatory mass is 0.0038). Of the
determined texels 28,654 are `weak` (colour-difference
smin < 1e-3); the strong-only sensitivity below is unchanged.

## Bilinear-support split (what "mandatory" is made of)

From stored tap winners, active bilinear (2x2) taps only:

| support (trimmed) | n | mass | share |
|---|---|---|---|
| code 4, missing-active (bilinear taps include sentinel/background) | 18,605 | 93.474 | 0.746 |
| code 4, clean-active, outer taps missing only | 54,731 | 31.788 | 0.254 |
| code 2 Border, clean-active | 1,002 | 0.0004 | 0.000 |
| code 2 Border, missing-active | 9 | 0.078 | 0.001 |
| foreign-active / mixed-active (any mandatory code) | 0 | 0 | 0 |

Untrimmed, missing-active dominates mass (878.6 of 916.0; the
trimmed-out outliers are almost all missing-active). So on dev
the mandatory slice is overwhelmingly *missing coverage in the
actual bilinear taps* (background beyond the panel silhouette
in that view), not occlusion by another surface (foreign taps:
none) and not image-border effects (code 2 is 0.06% of mass).
Crossed with stage (trimmed): clean-active candidates are
mostly cap-dropped (26.584 of 31.788 mass; only 1.650 accepted),
while missing-active candidates reach the blend at 41.194 mass
(anchor 14.745 + contributor 26.449; 44.1% of their mass) —
the genuinely silhouette-crossing bilinear taps are precisely
the ones that survive selection, as anchors and contributors.

## Weighted texel attribution (determined texels)

Residual decomposition `net = M2 + O2 + 2X` (mandatory vector
`vecM`, other accepted views `vecO`), pooled:

| bucket | texels | net | M2 (share) | O2 | 2X | gross | WMAND | net/gross |
|---|---|---|---|---|---|---|---|---|
| trimmed-mandatory | 23,387 | 115.944 | 115.374 (0.995) | 0.464 | 0.105 | 154.168 | 153.601 | 0.752 |
| untrimmed-mandatory | 23,753 | 123.241 | 122.655 (0.995) | 0.480 | 0.105 | 163.545 | 162.960 | 0.754 |
| strong-only (trimmed) | 9,726 | 114.937 | 114.845 (0.999) | 0.074 | 0.018 | 152.566 | 152.477 | 0.753 |

Identity residual ~1e-7. Weighted mandatory candidates are
99.6% of gross accepted error on these texels; cancellation/
dilution is modest (net is 75% of gross — averaging shrinks but
does not erase the mandatory vector; cross-term is ~0.1% of
net, i.e. other views neither rescue nor amplify it).
Ambiguous-texel bounds are negligible against these totals
(trimmed WMAND in [0.191, 0.263] over 3,408 texels; M2 in
[0.094, 0.107]); unresolved bound 0.0025. Net over *all*
repl-valid trimmed-mandatory texels (incl. ambiguous) is
116.165 vs 115.944 determined-only.

## Coverage and alternative views (the selection question)

All 50,820 panel texels are matched texels (every panel texel
has a production blend; none is gutter). A fully-supported
alternative (L0 fp-cat 1) exists at 73.6% of panel texels
(3,949/5,365 plane; similar curved), all-valid-taps at ~82%.
But among determined texels where a mandatory view is actually
accepted (16,165 untrimmed), only 4,465 have such an
alternative **and** the weighted mandatory mass on them is
0.632 of 162.960 (**D5 = 0.0039**). Production selection already
does the avoiding: where a supported view exists, mandatory
views are cap-/disagreement-dropped or carry negligible
normalised weight. The surviving mandatory weight sits where
*every* view of that texel is mandatory (panel-edge texels in
all views) — there is no view left to select.

## Downstream: seam, gutter, PNG

Seam gain fitted per matched texel (`prod ≈ g·replblend`, all
50,820 pass the frozen residual gate): plane variants
`g ≡ 1.0` exactly (prod == replblend). Curved variants carry
small chart gains (medians 1.0–1.008; `curved_sub0` up to
1.0945), and pooled matched-texel error rises 124.854 →
131.943 (+7.089), almost entirely `curved_sub0` (+7.079:
8.504 → 15.583; the gain there hurts this component's panel
texels). On determined texels the mandatory vector under the
fitted gain: M2 122.655 → 123.320 (+0.665). Gutter texels among
matched: 0. PNG: embedded GLB PNG identified in direct
orientation on all 9 variants (exact sRGB8 match fraction
>= 0.999983; flipped <= 0.0046); pooled determined-texel error
PNG 130.311 vs prod 130.149 (+0.162, +0.12% — quantisation
only); clamped channels 0. The mandatory error therefore
reaches the exported PNG essentially unattenuated *on the
texels/blend where it is accepted*.

## Decision and what it does (not) license

Frozen rule: **MIXED_BOUNDED**. Substantively, on dev:
(1) the candidate-level 0.8326 floor overstates what reaches
the blend — 62.8% of trimmed mandatory mass is discarded by
production disagreement/cap before weighting;
(2) the surviving third dominates blend error on its texels
(99.5% of net), with only modest cancellation (net/gross
0.75), and passes seam+PNG ~intact;
(3) it is **not avoidable by view selection** (D5 = 0.0039):
a successor that merely picks/substitutes another view per
texel has ~0.4% of weighted mandatory mass to work with.
Any successor must instead change the *support policy* (e.g.
masked/per-tap kernels for the clean-active outer-missing
slice, 25.4% of trimmed mass, or a relaxed support rule for
missing-active taps) under a fresh freeze — consistent with
the W85 park rationale. W86 recommends no integration and
re-scopes no gate; W85's PARK and the W84 verdicts stand.

Minimum instrumentation for a fresh conclusive test (records
were sufficient here — D6 = 0.941/0.989 — but a successor
qualification should not need weight recovery): store the
per-candidate weight as one `f32` plane per pattern
(`views × texels` — with it best/disagreement/cap/blend
attribution reproduces exactly offline), plus optionally an
accepted-mask `u8` and per-chart seam gains (or the no-seam
texture). Nothing else is needed.

## Limitations

Dev synthetic plates only; panel component only (matched
population). Weights are recovered, not stored: 12.8% of
matched texels are cap-ambiguous (bounded above, negligible)
and 64.7% of determined fits are weak-smin (strong-only
sensitivity unchanged). Stage label `contributorFitUnique`
includes in-all-fits contributors on ambiguous texels (their
weighted contribution is inside the quoted ambiguous bounds).
Disagreement replay uses stored-float colours (zero borderline
views observed). Seam gain is fitted per texel, not per chart
(chart ids not stored). PNG exact-match residual <= 1.8e-5 of
channels (rounding ties); orientation and quantisation effect
are otherwise exact. `WMAND` on trimmed-mandatory texels
includes untrimmed mandatory accepted views of the same texel
(texel-level population, by frozen definition).

## Files

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w86_analyze.py` | 53,241 | `8e74db045c9fc8894279162287b8bbd7c049cec7c45ad9b87c8023c9a7169245` |
| `tools/w86_test.py` | 8,290 | `bbc133b7ebdc2d7a332934f4a8ab1819740fa7fe09de0fd48ed311b0ff2d683f` |
| `Docs/07_validation/w86_preregistration.md` | 15,328 | `1a0f098be17ee1c264ac3918af59061671db02921d6e96f997c63811e6f628fe` |
| `Docs/07_validation/w86_evaluation.md` | (this report) | — |
| `D:/ARCMesh/W86-attribution-20261212/evidence/w86_results.json` | 124,855 | `93e5a0d09730e8a67a7275303be65b9a9154c959d36feeaee69b67a584f7a1da` |
| `D:/ARCMesh/W86-attribution-20261212/FREEZE.json` | 34,392 | `e4da39969dfdc792fa55dccccefac9d5e5c1796a5a12c26bb61f9cef12b5b7c0` |

255 dev inputs + 3 code files + 3 reference files hash-frozen
before analysis (`FREEZE.json`); the analyzer refuses freeze
mismatch or any non-dev root. LF `SHA256SUMS` under
`D:/ARCMesh/W86-attribution-20261212/` covers code, docs, freeze
and results (absolute paths).

## Commands and timings

Wall-timed shells (integer-second `date`): schema inspections
0 s each; synthetic tests <1 s each (pre- and post-freeze);
freeze 2 s; analysis (`w86_analyze.py`, incl. freeze
verification) **38 s** — internal total 37.37 s (trim phase
1.42 s, production replay 34.72 s; slowest variant
`curved_sub2` 4.36 s); result-extraction shells <1 s each;
SHA256SUMS generation + `sha256sum -c` verification <10 s.
Slowest shell: analysis run, 38 s. Timed total ≈ 40 s.

```text
python -c <schema: geometry keys / GLB chunks only>
python tools/w86_test.py
python -c <freeze: hash tools/w86_*.py + prereg + 255 dev inputs + 3 reference files>
python tools/w86_test.py
python tools/w86_analyze.py
python -c <report extractions from w86_results.json>
sha256sum -c D:/ARCMesh/W86-attribution-20261212/SHA256SUMS
```

Compliance: new files only as listed; all texbins/code/docs LF
(0 CR bytes, verified); no prior-tool/production edits; nothing
deleted; no installs/downloads/commits/pushes; CPU only; no
reconstruction or re-bakes; no prospective/real/closed/
reserved/W5/blind inputs; analytic signal used only to score
stored samples after selection, never to select them.
