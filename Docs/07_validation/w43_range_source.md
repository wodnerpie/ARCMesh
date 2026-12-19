# W43 range-source audit — upstream tracking, not range policy

Evaluation-only, fast (audit run 1.34 s wall). Retained W36 synthetic
evidence and W37 `audit.json` only; no rerun, rescore or tuning.
Evidence: `D:/ARCMesh/W43-range-source-20261212/` (PREREGISTRATION.json,
AMENDMENT-v1.md, REPORT.md, audit.json, audit_parityfail_v1.json,
diagnose_projected_3d.py/.json, SHA256SUMS.txt). Tools:
`tools/w43_range_source_audit.py`,
`tests/tools/test_w43_range_source_audit.py` (10 analytic tests).

- Parity (fail-closed gate): recomputing the actual W36 production
  path — per-view `points2D` observations (duplicates preserved) ->
  finite/valid/in-image filters -> 5/95 quantiles + 10% margin —
  from the exact align model reproduces every stored AMDP range
  (legacy == candidate), manifest ranges and W37 audit ranges on all
  8 traced views. (First run failed closed on two mirror bugs —
  COLMAP RADIAL is `f cx cy k1 k2`; two quaternion cross terms —
  fixed under AMENDMENT-v1, method unchanged.)
- Attribution of the 209 below-minDepth primaries (16 px local,
  2*voxel depth tolerance, reliable = track>=3, parallax>=5deg,
  error<=1px): **quantile_trimmed_reliable_local 0/209**;
  projected_not_observed_reliable_local 178 (exact beats winner
  55/178); thin_or_unreliable_global_only 15; absent_support 14;
  global_reliable_not_local 2. Observed reliable local support at
  truth: excluded 0/209, in-range 1/111, controls 132/320.
- The projected supporters are same-surface tracks (nearest reliable
  supporter median 2.4 mm from the truth point, none >10 mm): the
  small sphere is tracked from other views but never observed in the
  4 affected reference views (5/7/17/18, minDepth ~2.92; zero
  excluded primaries in the other traced views). Collection never
  sees those points at any quantile/margin, so range policy cannot
  recover them; W42 blind extension already failed and damaged
  controls.
- Sensitivity: +/-0.5% truth scaling flips 37% of categories, mostly
  among upstream labels/in-range (quantile-trimmed reaches only
  6/209); radius 32 px gives 11/209 quantile-trimmed. Decision inputs
  are nowhere near their thresholds.

Verdict: **upstream_tracking**. Close the range-policy account for
this fixture (report out-of-range planes as unsupported). One
falsifiable next step, separately preregistered: guided track
completion diagnostic on retained W36 — score native patch-match
evidence at projected locations of reliable projected-not-observed
supporters in views 5/7/17/18; >=50% matchable implicates missed
matches (guided matching is the fix to test), <10% implicates
genuinely unmatchable surface from those views.
