# W47 repeat-test validity — W46 plant defect demonstrated, new genuine-repeat controls pass, blind endpoint not met

Evaluation-only. The frozen W46 verdict (`CONTROLS_FAIL_INCONCLUSIVE`,
1724/2004 localized, 1306/2004 credible+localized, 34/50 credible on
its repeated-pattern negative) is preserved unchanged: no matcher,
threshold or gate was altered, and no W46 pair was rescored. W47 asks
the narrower question W46 left open — was that repeated negative
genuinely ambiguous for the warped matcher? — with (a) a read-only
geometric diagnosis of the W46 plant, (b) one preregistered synthetic
diagnostic built on a physically periodic surface rendered across
views, and (c) only because (a) and (b) passed, one separately
preregistered blind pass over all eligible W36 pairs with the
identical W46 matcher.

Evidence: `D:/ARCMesh/W47-repeat-validity-20261212/`
(`PREREGISTRATION.json`, `BLIND_PREREGISTRATION.json`,
`reuse_verification.json`, `plant_diagnosis.json`, `controls.json`,
`controls_pairs.jsonl`, `audit.json`, `pairs.jsonl`, `REPORT.md`,
`SHA256SUMS.txt`); pre-freeze geometry audit (no matcher scoring) in
`D:/ARCMesh/W47-fixture-audit-20261212/fixture_audit.json`. Tools:
`tools/w47_repeat_validity.py`,
`tests/tools/test_w47_repeat_validity.py` (33 tests; 88 passed across
the W47/W46/W45/W44/W43 suites before the freeze).

## 1. W46 plant footprint diagnosis (read-only, geometry only)

The W46 plant (tools/w46_warped_correspondence.py, repeated kind)
copies the 5×5 target patch axis-aligned in the target image at
+6 px, while the warped matcher samples candidate + plane-warped
displacement. Recomputing the first 50 W46 repeated contexts exactly
as W46 built them (LOO points, 16-neighbour plane) and comparing the
warped footprint at the planted integer centre against the planted
axis-aligned footprint — matcher never run on the plant:

- 50/50 contexts have footprint RMS error >1.0 px (frozen criterion:
  ≥40/50 and median RMS >1.0 px); median per-record RMS **2.08 px**,
  median per-record median error **1.65 px** — comparable to the
  patch radius (2 px), so most warped samples at the twin read
  neighbouring texture, not the planted twin texels.
- Median fraction of samples landing anywhere inside the planted 5×5
  square is 0.66, but at the wrong offsets within it.
- Read-only confirmation of the parent finding: all 34 W46-credible
  repeated records win within 2 px of the true (held-out) centre,
  **0** within 2 px of the plant centre.

The axis-aligned plant therefore does **not** create matcher-visible
ambiguity under viewpoint warp: it is not a viewpoint-consistent
repeat. This explains the 34/50 result without overriding it — the
W46 verdict and gate failure stand exactly as frozen.

## 2. New diagnostic: physically periodic surface, matched controls

One frozen cohort (`PREREGISTRATION.json` written before any W47
scoring; code hashes verified fail-closed before both stages). A
textured plane is rendered into three source cameras and one target
camera by sampling one continuous texture function along each pixel
ray — the repeat is a property of the surface, not an injected cost
vector. The twin centre is the projection of the true point shifted
by exactly one texture period along the plane; its length is scaled
geometrically (two rescalings) so the twin sits 6.0 px from the true
centre in the target (measured range over all cases 5.99–6.00 px:
inside the ±8 px search, outside the 3 px uniqueness exclusion).

Kinds (denominators frozen, balanced margins over angle level
12°/36°/62° target offset, distortion on/off, 4 subpixel phases,
4 aim offsets, 4 repeat directions, 3 brightness settings):
`unique` (144, aperiodic texture, same rendering), `repeat_exact`
(144, exactly periodic random tile), `repeat_realistic` (144,
exactly periodic structured motif), `distractor_close` (144, twin
motif perturbed: tile correlation ≈0.7, RMS difference in the frozen
0.05–0.25 band), `shuffled_wrong` (72, templates from a wrong plane
point at the correct centre).

Prerequisites were evaluated for **all 648 cases before any scoring**
(geometry/texture only; any failure would have stopped the run):
both centres visible with margin, twin inside search and outside
exclusion, warped twin footprint vs the exact period-shifted
physical footprint — worst median error **0.109 px**, worst max
**0.199 px** over all 648 cases (vs the W46 plant's 2.08 px median
RMS) — exact-periodicity of the repeat texture functions
(max |Δ| ≤1e-6 at patch points), unique-texture RMS difference
0.132–0.414, distractor tile RMS/correlation in band, template
variance above the flat floor. No case was selected or filtered by
matcher cost or outcome.

## 3. Stage-1 results (one frozen run, 23.5 s wall)

| kind | n | localized@true | credible (any) | credible@true | credible@twin | credible@other | false accepts |
|---|---|---|---|---|---|---|---|
| unique | 144 | 134 (93.1%) | 109 (75.7%) | 109 | 0 | 0 | 0 |
| repeat_exact | 144 | 38 (26.4%) | **3 (2.1%)** | 0 | 1 | 2 | 3 |
| repeat_realistic | 144 | 43 (29.9%) | **1 (0.7%)** | 0 | 1 | 0 | 1 |
| distractor_close | 144 | 76 (52.8%) | 21 (14.6%) | 16 | 0 | 5 | 5 (3.5%) |
| shuffled_wrong | 72 | 2 (2.8%) | 1 (1.4%) | 0 | 0 | 1 | 1 |

Unchanged W46 gates, all pass: unique localized 93.1% ≥70%,
credible+localized 75.7% ≥50%, each genuinely ambiguous repeat kind
credible ≤10% (2.1%, 0.7%), false accepts ≤10% in every kind,
synthetic discrimination 0.757−0.014=0.743 ≥0.30. The hash-verified
reuse of the untouched W46 controls (SHA256SUMS and code hashes
re-verified; counts recomputed from the W46 pairs file:
1724/2004 localized, 1306/2004 credible+localized, every non-repeat
negative ≤3%, shuffled discrimination 0.652) passes the same gates
without any rescoring.

The fixture really was ambiguous where it claims: median
twin-minus-true integer-centre cost is −0.002 (exact) and −0.0003
(realistic) vs +0.85 on unique controls, and 114/144 exact plus
140/144 realistic cases are rejected specifically by
`ambiguous_uniqueness`. The 4 leaked credible repeats (3 exact at
the highest angle level, 1 realistic) are recorded as-is. The close
distractor is mostly rejected by uniqueness (84/144) rather than
accepted at the true centre (16/144), and never accepted at the twin
(0/144; its 5 false accepts are credible-other). By angle level,
unique credible+localized is 43/48, 45/48, 21/48 (low/medium/high);
distortion on/off gives identical localized counts (67/72 each),
and measured source–target median angles span up to 69.8°.

## 4. Blind diagnostic (separately preregistered, identical matcher)

Licensed only because the plant defect was demonstrated and every
control gate passed. `BLIND_PREREGISTRATION.json` was written after
the controls pass and before blind scoring; all 14,556 eligible W36
RGB+solved pairs were scored with the untouched W46 matcher with no
truth or subset knowledge during the loop (W43 subset labelled only
post hoc; parity verified: 209 excluded, 178 with ≥3 supporters,
107 subset pairs).

- **Primary endpoint: 42/107 = 39.3% credible on the W43 subset —
  below the unchanged ≥50% threshold. Decision: inconclusive**
  (`BLIND_COMPLETE`, supports_follow_on = false). No promotion and
  no bounds adoption follows from this pass.
- All-eligible credible: 1562/14556 = 10.7%. Per-view subset
  credible: view 5: 8/29 (27.6%), view 7: 9/27 (33.3%),
  view 17: 15/27 (55.6%), view 18: 10/24 (41.7%).
- Pixel-weighted coverage: 133/209 excluded pixels (63.6%) have at
  least one credible subset supporter.
- Visibility uncertainty: by the legacy dense-depth classification
  **all 107 subset pairs are `behind_dense`** (42 credible); there
  are zero `at_surface`/`front_occluder`/`no_dense_valid` subset
  pairs, so the endpoint cannot be re-expressed on a visible-only
  denominator — the stratification is uninformative here and the
  unstratified 39.3% stands.
- Subset failures: ambiguous_uniqueness 44, reciprocal_asymmetric
  14, geometric_inconsistent 4, descriptor_failure_cost 3.
- Unchanged q05+margin bounds movement (in memory only, descriptive
  given the missed endpoint), W43-subset credible depths variant:
  new minimum depth drops by 0.091–0.146 in all four views and
  excluded truths ≥ new q05 become 74/76 (view 17), 31/42 (18),
  24/50 (5), 40/41 (7); the all-eligible variant reaches
  51/76, 0/42, 3/50, 18/41 respectively (full table in `audit.json`).

## 5. Commands, timings, hashes

Final frozen sequence (wall times; slowest = blind pass, 80.5 s;
total ≈110 s including tests, audit, preregistration, hash checks):

```
python -m pytest tests/tools/test_w47_repeat_validity.py tests/tools/test_w46_warped_correspondence.py tests/tools/test_w45_corrected_correspondence.py tests/tools/test_w44_guided_completion.py tests/tools/test_w43_range_source_audit.py -q   # 88 passed, 1.7 s
python tools/w47_repeat_validity.py --mode audit-fixture --out D:/ARCMesh/W47-fixture-audit-20261212   # geometry only, 3.4 s
python tools/w47_repeat_validity.py --mode preregister --out D:/ARCMesh/W47-repeat-validity-20261212
python tools/w47_repeat_validity.py --mode controls --out D:/ARCMesh/W47-repeat-validity-20261212       # 23.5 s (scoring 19.7 s)
python tools/w47_repeat_validity.py --mode blind-preregister --out D:/ARCMesh/W47-repeat-validity-20261212
python tools/w47_repeat_validity.py --mode blind --out D:/ARCMesh/W47-repeat-validity-20261212          # 80.5 s (loop 78.7 s)
```

Evidence SHA-256 (`SHA256SUMS.txt` re-verified after the blind pass):
PREREGISTRATION.json `7f536053…`, BLIND_PREREGISTRATION.json
`6745dfa3…`, controls.json `92c08e79…`, controls_pairs.jsonl
`cb7ccd41…`, plant_diagnosis.json `a087083a…`, audit.json
`f8499b2c…`, pairs.jsonl `f1401733…`, reuse_verification.json
`dcbbfba4…`, REPORT.md `42d33e81…`. Frozen code hashes:
`tools/w47_repeat_validity.py` `f3c622b5…`, test file `26862ceb…`,
and the untouched matcher chain (w46 `e15ab927…`, w45 `3e116067…`,
w44 `e507e830…`, w43 `67f4779c…`, identical to the W46 freeze).

No matcher/threshold/gate changes, no retries or tuning after the
freeze, no reconstruction, production edits, AGENTS.md changes,
W5/real/reserved inputs, GPU, downloads, installs, deletes, commits
or pushes.

## 6. Decision and next justified step

**Decision: inconclusive for promotion.** W47 establishes two
things cleanly: the W46 repeated-pattern failure was a fixture
defect (axis-aligned plant under a warped footprint; median RMS
footprint error 2.08 px, 0/34 credible winners at the plant), and
under a genuinely viewpoint-consistent repeat the identical matcher
rejects ambiguity at 97.9–99.3% while passing every other unchanged
gate. But the separately preregistered blind pass reaches only
39.3% credible on the W43 subset against the unchanged 50%
endpoint, so the warped matcher is not promoted and the q05 bounds
movement is descriptive only.

Next justified step (new preregistration required): diagnose, on
synthetic/LOO controls rather than the blind pairs, the two dominant
blind failure modes — uniqueness rejection (44/107 subset) and
reciprocal asymmetry (14/107) — noting the synthetic high-angle
unique credible+localized drop (21/48). Any mechanism change must
re-pass the full stage-1 gate set used here (genuine-repeat controls
included) before any new blind pass; re-running or tuning against
these blind pairs under the W47 freeze would not be justified.
