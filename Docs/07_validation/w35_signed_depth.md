# W35 signed-depth corroboration — fast discrimination test

Frozen rule (`W35-signed-v1`, METHOD pre-registered before any fixture
run): extra admissions only on the unchanged legacy rule (W33-style
distinct-centre + mismatch-veto conditions, never stacked on W33/W34),
plus one signed condition — at least one agreeing view of a distinct
centre must satisfy |s_j| <= B_j, where s_j = (Q_j - P)·û_ref is the
signed along-reference-ray residual to the backprojected bilinear
neighbour depth Q_j, and B_j = (0.5·spacing_j + 0.5·R_j)·|cosθ_j|/|f_j·r̂_j|
with spacing_j the *raw* local plane spacing of view j and R_j the
production 2×2 neighbourhood depth range. Evidence under
`D:/ARCMesh/W35-signed-depth-20261212/` (METHOD, AMENDMENT-A1, REPORT,
SUMMARY; fixture script + both analytic result sets).

## Verdict: not supported, no native implementation

Fresh analytic rig-like depth fixtures (thin-gap 32-view rig + ordinary
ring-24, exact / sweep-quantized / refined-style error models, dense and
grazing-hole realism bounds), production voting mirrored exactly:

- Frozen gates fail under both bounds. Holes bound: valid preservation
  G1 fails (thin-gap refined 46/56 = 0.821; ordinary quantized 8/15 =
  0.533 of W34 extras preserved), although erroneous-extra rejection G2
  passes there (≤0.077 of W34 extras). Dense bound: G1 and ordinary G2
  both fail. Valid scarce residuals (p95 ≈ 1.2 mm refined) overlap the
  native budget (≈0.5·spacing + R/2); adding the reference half-spacing
  would make the budget ≈ the agreement tolerance and the test inert.
- Counterexample class: a correlated gap sheet (disc inserted in all
  depth maps) is extra-admitted identically by W33, W34 and W35 under
  every model (residuals ≈ 0) — not identifiable from depth consistency.
  32–38% of δ=tol_local protrusions are additionally legacy-kept, which
  no extra-admissions-only rule can strip.
- Hand candidates: searched valid sparse pole/small, ordinary/pole/
  narrow protrusion ladder, behind-surface, free-space mid-gap,
  contradictory in-front, independent vs correlated sheets, occlusion-
  sparse, repeat-centre cases all traced (see REPORT). The signed rule
  does reject the narrow-baseline protrusion that W34's conditioning
  also rejects and behind-surface admissions W34 makes, but not at the
  required valid-preservation rate.

Next blockers before any successor: (1) measure the real production
refined signed-residual scale on a fresh small RGB fixture (is σ_valid
≪ 0.5·spacing, or ~spacing as the local tolerance assumes?); (2)
attribute fresh gap admissions as correlated-web vs independent
protrusions — if correlated dominates, the fix is upstream
(sweep/PatchMatch gap propagation or the μ=3v fusion band vs the 6 mm
gap), not consistency voting. No W19–W34 reruns, no parameter sweep, no
gate changes; W29/W30/W31 reported unchanged in W34 and untouched here.

Reproduce: `python D:/ARCMesh/W35-signed-depth-20261212/analytic/w35_fixture.py`
(~14 s) then `python D:/ARCMesh/W35-signed-depth-20261212/analytic/evaluate_gates.py`.
No native code or tests changed (fail path taken at fixture stage).
