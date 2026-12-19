# Photos texture-fidelity validation record (photos-v7 closed, photos-v8 not promoted)

Durable pointer record. Full hash-bound evidence lives in the workstream
evidence roots on D: (captures/vaults are never stored in the repo).

## Workstreams

- v7 (closed): `D:/ARCMesh/photos-texture-fidelity-20261216-v1/{PLAN,RESULT,PUBLICATION}.md`
  — verdict KEEP_QUALIFIED_PHOTOS_V6. Mean colour error improved
  (0.1103 → 0.0437) but clean fidelity missed (0.0546 vs required
  <= 0.045 and <= 0.75 × actual v6 = 0.0419).
- v8 (closed, this record): `D:/ARCMesh/photos-texture-fidelity-20261216-v2/{PLAN,RESULT,PUBLICATION}.md`
  — verdict **KEEP_QUALIFIED_PHOTOS_V6** (not promoted). Fresh confirmation
  seeds 87001–87013, one attempt per arm/capture, vault read only by the
  frozen assessor after all 16 arms completed.

## v8 outcome in brief

- Clean control c1 **passed** both clean bars vs actual qualified v6:
  A1 colour MAE 0.0352 (bound 0.045; A0 0.0589, relative bound 0.0442),
  detail correlation 0.918.
- Four pairs published in total including the clean control (three lit
  positives: c3, c4, c5; c2 refused in both arms). All four published pairs
  improved in colour vs actual v6 (mean A1 0.0545 vs available A0 mean
  0.1452), but not all met their fidelity bars: c3 also missed its colour
  bound (A1 0.1038 > 0.070, recall 0.0000), and c4 missed recall
  (0.5781 < 0.95) despite passing colour. Only c1 and c5 fully qualified.
- Promotion blocked by bundled criteria failing on shared-path scenes,
  identical under qualified v6: c2 moving-key `align` refusal (19/36, both
  arms), c3/c4 dense-geometry gate failures (identical geometry/cameras in
  both arms). Criteria 3 (refusals), 4 (actual-v6 comparison) and 6
  (regressions/pins) passed; 1, 2, 5 failed on those bundled items.
  Correction (2026-12-17): an earlier version of this record overstated
  the outcome as "all four published lit positives improved" and omitted
  the c3 colour miss; the published-seed facts above supersede it. The
  underlying meshes were identical between arms despite the internal
  surface-quality check passing, which is the motivation for the
  reliable-geometry workstream that follows this record.
- Native regressions on the frozen candidate build: 44/44 `ctest -LE gpu`.
- `arcmesh photos` default remains `photos-v6`; the candidate remains
  opt-in via `--experimental-texture-fidelity` (policy `photos-v8`).

## Key identities (v8)

- Freeze `confirm/freeze.json`:
  `d2e9b6fc050f9e57e7c410f05dc63a37d0c3b2edae6780b29d86a55f0fce1e96`
- Summary `confirm/summary.json`:
  `c3ae356f6323f77d3f10ed539ea058432b1f07c8300ece896ec444888973e45b`
- Candidate exe: `269b8577476bbb81c69e1633baae1ef9857f192170c0ef77cc217850c99911ed`
- v6 exe: `5323b6c8cc90ba3752290287c5a3602e0b681f3c0d4fe1e6ab41ffe16bd401b3`
- Handoff validation `confirm/handoff-validation.json`: ok=true (all checks).

Reproduce: `python tools/handoff_validate.py` in the v2 evidence root.
