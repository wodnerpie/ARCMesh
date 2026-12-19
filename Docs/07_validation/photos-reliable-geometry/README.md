# Photos reliable-geometry validation record (photos-v9 candidate not promoted)

Durable pointer record. Full hash-bound evidence lives in the workstream
evidence root on D: (captures/vaults are never stored in the repo).

## Workstream

- `D:/ARCMesh/photos-reliable-geometry-20261217-v1/{PLAN,RESULT,PUBLICATION}.md`
  — verdict **KEEP_QUALIFIED_PHOTOS_V6**. Fresh confirmation seeds
  92001–92012, one attempt per arm/capture, vault read only by the frozen
  evaluator after all 14 arms completed.
- Candidate `photos --experimental-reliable-geometry` (policy `photos-v9`):
  v8 albedo bake plus island-bridge/guided frontier registration attempt,
  fail-closed focal-profile admission, and a dense/sparse agreement
  publication clause. Opt-in only; default remains `photos-v6`.

## Outcome in brief

- No inaccurate candidate publishes: c1 (clean, MAE 0.0177) and c3 (studio
  dark, MAE 0.0369 vs v6 0.1728) publish accurately with geometry identical
  to qualified v6.
- Promotion blocked by coverage (2/5 positives): c2 accurate mesh refused by
  the frozen non-manifold clause (6 > 4, both arms); c4 headlight and c5
  bright-studio refuse at align in both arms. Negatives n1/n2 refuse
  correctly. Full native suite on the frozen candidate build: 44/44
  `ctest -LE gpu`.
- Release correction after confirmation (separate artifact, verdict
  unchanged): the guided frontier PnP fallback is now gated behind explicit
  `--guided-frontier-pnp` (default off; the auto-policy retry never sets it),
  isolating the qualified default path. Frozen candidate and confirmation
  artifacts are preserved byte-identical.

## Key identities

- Freeze `confirm/freeze.json`:
  `df3c3cb68d60b5e3c070541d756f9e5589fee8ceb589c16ce0731a883bdc6e96`
- Summary `confirm/summary.json`:
  `ebf5d5b94d51f75b8a225cc39640c723abad1b2d0a47692a95c0d65c21efa9ee`
- Frozen candidate exe:
  `10eadefff2b04942214a6e1e931d5f082adfd503097fdf1807ac4b1d00186a29`
- Corrected exe (separate correction):
  `7c2d89bf5860827112ca672bbb63b3ed16cc72fe85889e3c2c8fbac7c13d86d4`
- v6 exe: `5323b6c8cc90ba3752290287c5a3602e0b681f3c0d4fe1e6ab41ffe16bd401b3`
- Handoff validation `confirm/handoff-validation.json`: ok=true.

Reproduce: `python tools/handoff_validate.py` in the evidence root.
