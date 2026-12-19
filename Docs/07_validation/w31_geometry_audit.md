# W31 geometry audit of the W30 robust depth range

Evaluation-only audit (`tools/w31_geometry_audit.py`, tests
`tests/tools/test_w31_geometry_audit.py`). It reads retained W30 synthetic
positive outputs only — it never reruns reconstruction, never rescores for
promotion, and changes no W30 gate, threshold or production code. Evidence
(frozen method, SUMMARY, per-control audits) lives under
`D:/ARCMesh/W31-geometry-audit-20261211/`.

## Why

W30's frozen range gate failed on all four positives
(`near_subject_extent_pruned`; thin-gap also far) while closed and ordinary
recall stayed 1.0. W30's truth extent projects **every** truth vertex
(including hidden back-surface vertices) and normalises by the pooled
all-vertex median, while the dense global bounds are normalised by the
median of per-view sparse-track q50s. W31 separates that construction from
genuine clipping.

## Method (frozen before attribution in the evidence root)

- Analytic fixtures first: hidden back surface, genuine near/far clipping,
  near-plane crossing, exact Sim3 scale/pose, shuffled view order,
  duplicate-pose views, fail-closed refusals, miss classification, and an
  end-to-end tiny run tree (16 tests).
- Camera protocol reused read-only: `camera_report` parsing/Umeyama and
  `surface_score.camera_alignment` (name-matched Sim3), cross-checked.
  Camera-z follows the existing conventions; native rasterisation uses the
  dense stage's imported PINHOLE frame. Dimensions (512x512) are established
  from agreeing retained sources, never defaulted. View ids are proven
  IMAGE_IDs via images.txt + dense/model.json (AMDP poses corroborate;
  closed-positive views 19/20 share one pose and are listed ambiguous).
- Measurements per control: exact W30 all-vertex replication; z-buffer
  first-hit visible surface in reference and native frames; native clipping
  fractions against actual per-view/global ranges (native units); sparse vs
  visible quantiles; normalization decomposition across populations and
  denominators; pose/focal ratio effects; deterministic truth samples
  (3000, tau 5 mm, scoring seed protocol) classified by multi-view
  visibility/range admissibility, with thin-gap small/main regions from the
  control's object fields.

## Findings (see evidence REPORT.md for tables)

- Visible-population near/far ratios pass at the frozen W30 factors on all
  four controls; the occlusion step (visible/all-vertex = 1.11–1.16) alone
  exceeds the 1.05 near factor. Observed global/sparse ratios sit *inside*
  the visible expectation (0.96–0.99×).
- Global clipping of native visible pixels is small (0.66–2.72%); per-view
  clipping is larger (6.8–23.2%) but compensated across views — closed,
  ordinary and depth-extent recall 1.0/1.0/0.999 through the same ranges.
- Pose/focal effects on depth ratios are ≤0.7% (q02/q98); not implicated.
- Thin-gap misses (239) are 90% downstream (visible inside a per-view range
  in at least one view), 8% global-only (19 small-part samples excluded by
  every per-view range but inside global), 1 range-clipped in all views.
  Small-part recall is 0.676. Aligned reconstruction vertices appear inside
  the geometric air gap (32, ring at radial 8–10 mm) where the W30 runner's
  verbatim band (61<y<65) finds none.
- W30 remains not promoted. Recommended next stage: fix the evaluation
  gate's population/denominator construction first (separately
  preregistered); the remaining real blockers are downstream
  fusion/extraction holes and the separate W29 topology failures.

Reproduce: `python -m pytest tests/tools/test_w31_geometry_audit.py -q` and
`python tools/w31_geometry_audit.py audit-w30 --w30-root D:/ARCMesh/W30-robust-depth-range-20261211 --out-dir D:/ARCMesh/W31-geometry-audit-20261211 --samples 3000 --seed 12345 --tau-mm 5.0`.
