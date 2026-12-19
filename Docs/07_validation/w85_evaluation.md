# W85 feasibility diagnosis: PARK kernel tuning — mandatory bilinear mass alone precludes the pooled 0.60 gate on dev (LB2 0.833 > 0.60; perfect-accepted LB1 0.894; achieved 0.897), and dev wide-slit opposite-band accepts are zero for both guards over all variants/views (0/153 candidates; 96,246 fp bridge taps all continuous at 17 samples) (dev evidence only, W84 failure intact, no production change or release claim)

Offline diagnosis on retained development evidence
(`D:/ARCMesh/W84-devfix2-20261212`) under the frozen spec in
`w85_preregistration.md`. No thresholds changed, no prospective data
accessed, no re-bakes or builds. **Decision (frozen rule): PARK.**
`LB2 = 0.8326 > 0.60`, so the pooled trimmed-MSE gate is
mathematically precluded on dev for any guard respecting the full
4x4-tap support requirement; further footprint-guard tuning would fit
an unreachable bound. Any successor must first re-scope the gate or
the support policy under a fresh freeze — W85 itself changes nothing.

## Q1: trim reproduction and mass decomposition

Exact reproduction of `tools/w84_evaluate.py:1094-1128` on dev
texbins: candidates **264,964**, threshold
**0.01754391822277831** (abs diff 0.0 vs `summary.json`), retained
**251,715** (94.9997%). Reproduced ratios: fp **0.897353856610477**
(summary 0.8973538566104771; sum-vs-mean last-ulp), conn
0.9040659824218527 (summary 0.9040659824218528). Retained bilinear
mass `B = 150.5362016194221`, retained fp mass `F = 135.08424108268073`.

Pooled retained decomposition (stored `sine_point_viewfpcat.u8`;
only codes 1/2/4/6 occur — NoDepth/TapBadDepth/Uncertain/FpInput/
NotL0/unknown are all zero, reported not assumed):

| group | codes | retained n | bilinear mass | share of B |
|---|---|---|---|---|
| accepted | 1 | 139,669 | 15.996 | 0.1063 |
| mandatory (border + tap-invalid) | 2, 4 | 74,347 (1,011 + 73,336) | 125.340 | **0.8326** |
| barrier (all taps valid) | 6 | 37,699 | 9.201 | 0.0611 |
| uncertain / unknown | 7 / other | 0 / 0 | 0 | 0 |

Proven from stored evidence: fallback exactness max |fp−bil| error
diff = **0.0** on every retained fallback; accepted max |fp−CR| diff
= **0.0**; untrimmed category counts match `probe-fp.json`
`fpByComponent[0]` on 9/9 variants. The trim discards only mandatory
candidates (13,249 = all trimmed; zero accepted/barrier candidates
trimmed). “Mandatory” means the frozen 4x4 CR support is unavailable
(tap outside the panel coverage in this view, or footprint outside
the image), so exact bilinear fallback is unavoidable under the
specified support policy. “Barrier” (6.1% of mass) is the only
optional slice — admitted here only as a hypothetical.

Per variant (mandatory share of retained bilinear mass): plane
variants 0.8038 each (ratio 0.8545), `curved_sub0` 0.8499 (0.9252),
other curved 0.8547 (0.9296). Per view, mandatory share ranges
0.718 (plane view 1) to 0.999 (plane view 5); every variant×view
cell exceeds 0.60 (full 9×6 table in `w85_results.json`).

Bounds (tight perfect-error limits; hypothetical, not forecasts):

| quantity | value | meaning |
|---|---|---|
| achieved R | 0.8974 | stored fp retained mass / B |
| LB1 perfect-accepted | **0.8937** | accepted error → 0, fallbacks stay bilinear |
| LB2 perfect-all-valid-tap | **0.8326** | accepted+barrier perfect; mandatory+unknown stay bilinear |
| R with stored CR on all-valid | 0.8430 | achievable only by removing the barrier rule (still fails) |
| unconditional CR (context) | 0.7245 | CR even where taps missing; still fails; not implementable under full support |

Accepted-only CR is excellent (mass ratio 0.0340 pooled), so the
failure is purely support-limited: 83% of retained bilinear mass sits
on candidates whose 4x4 taps are not all present. Even a perfect
barrier-free guard cannot reach 0.60 on dev.

## Q2: wide-slit audit (all dev, uncapped, independent raycast)

All diag records, 9 variants × 6 views, anchors 6/8: 280,440 eligible
candidates. Candidate multiplicities (distinct from tap
multiplicities): opposite-band present **153** (17/variant),
sentinel-only 167,427, bridge-or-clean 112,860. **Accepted
opposite-band candidates: fp 0/153, conn 0/153** (candidate and tap
level, over the whole dev suite — W84 oracle subset reproduced
exactly: tapped opp+sentinel 33,060/33,060). Hence zero opposite-band
segments exist in dev to classify; multi-density (17/65/257/1025)
stability is vacuous for opposite taps, stated rather than invented.

Bridge taps of fp-accepted candidates: 20,034 candidates, **96,246
taps**, each raycast anchor→tap on the actual mesh (Newton
undistortion; views 2–3 are model-1 distorted): **88,596
CONTINUOUS_BRIDGE + 7,650 CONTINUOUS_NO_BRIDGE_INTERIOR, 0 CROSS**
at 17 samples/view-segment. No dev evidence contradicts the
prospective via-bridge reading; equally, dev cannot confirm the
prospective 66 accepts (different fixture, not accessed here).
Limitation: bridge taps use single density (17); opposite taps would
have used 17/65/257(+1025 on flips). Screen-straight segments in
distorted pixel coordinates follow the W84 oracle convention.

## Synthetic validation (`tools/w85_test.py`, all PASS)

Trim ties at the threshold (kept by `<=`); zero-denominator/empty →
`inf` without crash; every category code 0–8 + unknown grouping;
partition conservation + LB1/LB2 vs brute-force perfect substitution
(20 seeded random arrays); segment-classifier hand cases
(via-bridge, direct, uncovered, third-part, endpoint-only);
distort/undistort round-trip <1e-9; single-triangle pinhole raycast.

## Limitations

Dev synthetic plates only. LB1/LB2 assume zero error on recoverable
candidates (unattainable in general; stored-CR reference 0.8430 shows
the gap). Stored CR on barrier candidates is unconditional CR, not a
per-tap policy output. Anchor `uv` is float32-rounded. Nothing here
re-scopes the W84 gate or supports integration.

## Files

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w85_analyze.py` | 30,474 | `e92eaf244f4c78fecf3c2df0d141fe2b66ab2373f35798b0592b5a5a6d46a6ed` |
| `tools/w85_test.py` | 6,323 | `2d1588fcc03d2902f6bf91852da1b015238a0312300a90eae4f0a1f378cf3ff2` |
| `Docs/07_validation/w85_preregistration.md` | 10,655 | `1689ad085957ed32fce3263bb2300ffb700ef03aa4d7f06266ce8cf52896a4bc` |
| `Docs/07_validation/w85_evaluation.md` | (this report) | — |
| `D:/ARCMesh/W85-feasibility-20261212/evidence/w85_results.json` | 85,741 | `647d5124d1d9175a49f288394394409e22450c06aa748c4c360e6818174a924e` |
| `D:/ARCMesh/W85-feasibility-20261212/FREEZE.json` | — | hash-bound in `SHA256SUMS` |

156 dev inputs hash-frozen before analysis (`FREEZE.json`); analyzer
refuses freeze mismatch or any non-dev root. LF `SHA256SUMS` under
`D:/ARCMesh/W85-feasibility-20261212/` covers code, docs, freeze and
results (absolute paths).

## Commands and timings

Wall-timed shells (integer-second `date`): freeze 3 s; test runs
<1 s each; analysis (`w85_analyze.py`, incl. freeze verification)
**13 s** — internal total 12.54 s (decompose 3.03 s, wide audit
8.35 s); SHA256SUMS generation + `sha256sum -c` verification <2 s.
Slowest shell: analysis run, 13 s. Timed total ≈ 18 s.

```text
python -c <freeze: hash tools/w85_*.py + prereg + 156 dev inputs>
python tools/w85_test.py
python tools/w85_analyze.py
sha256sum -c D:/ARCMesh/W85-feasibility-20261212/SHA256SUMS
```

Compliance: new files only as listed; no prior-tool/production edits;
nothing deleted; no installs/downloads/commits/pushes; CPU only; no
reconstruction; no prospective/real/closed/reserved/W5/blind inputs.
