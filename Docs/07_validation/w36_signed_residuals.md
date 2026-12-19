# W36 signed-residual measurement — one fresh thin-gap fixture

Evaluation-only measurement (new tool `tools/w36_signed_residual_audit.py`,
11 analytic tests, 53 passed with W31/W32/W34 suites). One fresh seed
(object 20271501), one align with unchanged W29 camera gates passing
before dense (centre RMS 3.29 mm), one legacy dense upstream, W34
candidate resumed downstream-only (113,874 extra admissions, shared
sweep/refine verified; binary `3507cc27...`). Evidence:
`D:/ARCMesh/W36-signed-residuals-20261212/` (METHOD, PREREGISTRATION,
AMENDMENT-label, frozen + amended audits, REPORT, SUMMARY).
No rule was tested and nothing is promoted.

## Findings (tau=5mm amended label; frozen 2*voxel label collapsed below
the alignment noise floor and is retained as a sensitivity)

- Valid signed residuals are well below RAW spacing in scale: scarce
  (extra-admitted) s bias -0.087 mm, sigma 0.435 mm, robust 0.323 mm,
  q95 0.568 mm, median |s|/spacing 0.333 (legacy: sigma 0.352 mm,
  median ratio 0.221). Tails are heavy at the main pole
  (q95 |s|/spacing 2.3); the W35 budget passes 63% of scarce agreeing
  observations pooled (per-candidate rate not measured).
- Erroneous gap admissions are split, not purely correlated: of 342
  extra-admitted erroneous gap observations, 199 (58%) have a
  distinct-centre agreeing view whose depth is itself erroneous and
  143 (42%) have only accurate-shell agreeing views (legacy:
  198/313 = 63% vs 37%). Rejected gap observations are independent-led
  (207/352). Co-visible accurate views place admitted gap points a
  median ~52 mm off the shell.
- Earliest evidence is upstream: 91.8% of admitted erroneous gap
  depths are already erroneous in sweep maps (62.6% in-gap), only
  8.2% are created by refinement moving an accurate sweep.
- No bridge in either arm at 1x/2x voxel on this seed (candidate gap
  vertices 273, crossings 526, but no shell-touching crossing
  component). Nothing is attributed to a bridge; stage numbers are
  proximity in the retained chain only.
- Vote mirror vs actual legacy maps: 98.70% on all refined-valid
  pixels (< the frozen 99% trust line; mirror identical to the W32
  scalar mirror on checked pixels, agreement totals differ by 19
  votes). Vote-derived splits are downgraded accordingly; admission
  classes come from the actual maps.

## Next mechanism (one, justified)

Upstream sweep/PatchMatch gap-web suppression, separately
preregistered — most admitted false gap depths originate at sweep and
58% are corroborated by identically false depths in other views,
which depth consistency cannot separate from a real shared surface.
Any successor must first show analytic discrimination while preserving
the measured valid scarce support (sigma(s) 0.43 mm).
