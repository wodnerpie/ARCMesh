# W37 selected-pixel native sweep diagnostic — retained W36 fixture

Evaluation-only, fast (trace 0.13 s for 694 pixels vs W36 runner
2011.7 s). New probe `tools/w37_selected_pixel_probe.cpp` calls the
actual `arcmesh::scoreDepthHypothesis` (src/geometry/sweep.cpp);
driver `tools/w37_selected_pixel_probe.py` (select / build-input /
attribute), 8 analytic tests. Evidence:
`D:/ARCMesh/W37-selected-pixel-20261212/` (PREREGISTRATION, three
amendments, REPORT, audit.json). No rerun, tuning or runtime change.

- Analytic parity: selected-pixel replication matches full
  `sweepPlanes` on every pixel (order, camera-z, border, flat-ref,
  flat-source, tie, no-support). W36 parity: 694/694 traced pixels
  match stored winners on status/plane/support/depth exactly;
  costs reproduce to <=1.25e-7 (min winner margin 8.8e-6).
- Populations reproduce W36 tau5 exactly (601 sweep-wrong admitted
  gap of 655; tau2vox sensitivity 1629).
- Why wrong planes win (320 traced primaries, frozen taxonomy):
  truth below per-view minDepth 209 (65%, all small-sphere,
  median 6.4 mm below bound, ~26 mm winner offset); patch-straddle
  competing 111 (35%, all in-range, median ref-patch truth range
  24 mm, both sources prefer winner 90/111). Straddle in some form
  in 301/320; support at truth equals winner support in ~all
  (support rules cannot separate); discretization 0 by the frozen
  exact-wins test (lower-bound caveat in REPORT).
- Range extension alone is counterfactually capped: exact truth
  beats the winner in only 58/209 outside-range pixels.

Next mechanism (one, falsifiable): patch-straddle-robust upstream
sweep scoring, separately preregistered — must flip a majority of
the 111 in-range straddle primaries to the truth plane while
leaving >=95% of matched controls unchanged, analytic fixtures
first, stratified by outside-range status.
