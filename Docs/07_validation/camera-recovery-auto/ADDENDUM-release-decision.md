# ADDENDUM — release decision for CPU auto-policy (preserves original verdict)

The original record (`D:/ARCMesh/camera-recovery-auto-20261214-v1/RESULT.md`,
sha256 `02307fff…`) is preserved untouched, including its verdict that no arm
passed the frozen usable gate and that dispersed registration remained
blocked. This addendum records the review fixes, a second frozen
confirmation, and the release decision taken under its pre-registered rule.
K1–K4 captures were not opened, rerun, or tuned on in this work.

## Review findings → fixes

1. **Winner rule could prefer a failed result by count (K4 mismatch).**
   Fixed: adoption now goes through the pure, unit-tested
   `autoPolicyShouldAdopt` (`src/sfm/incremental.h/.cpp`) — a retry replaces
   the first result only if the retry is publishable (failure-free) and
   improves on it (first failed, or strictly more registered). A failed
   retry leaves the first run's model and failure diagnostics byte-for-byte
   intact in the report. Proof: dev s2 fib plain
   (`used=false`, policy 5/24 failed, report identical to explicit-native);
   L2/L4 confirmation invariants below; acceptance check E.
2. **Explicit solver compatibility was incomplete.** Measured matrix on a
   fresh dev ring (final-candidate binary): `--verifier opencv` (9/24 rc1),
   `--verifier opencv --pnp-local` (24/24 rc0), `--pnp-solver opencv`
   (24/24 rc0), `--focal-list` (2/24 rc1), `--global-init` (fail-closed rc1),
   `--auto-policy --verifier opencv` (triggered+used, 24/24 rc0) — every
   explicit arm `triggered=false` except the deliberate `--auto-policy` arm,
   and explicit `--verifier opencv --pnp-local` outputs are byte-identical
   between baseline and candidate binaries (cameras/points3D sha256 equal).
3. **No durable regression covered the user-facing decision.** Added:
   `autoPolicyAdoption` unit test in `arcmesh_sfm_tests` (10-case adoption
   matrix) and binary-level `tools/camera_recovery_acceptance.py`, registered
   as CTest `arcmesh_camera_recovery_acceptance` (guarded on Python3; runs
   the shipped binary on fresh generated ring/fibonacci captures and asserts
   adoption, explicit bypass, plain-default diagnostics equality, and the
   failed-retry invariant).
4. **Final differed from confirmed; K2 missed the ring criterion.**
   Addressed by a new frozen confirmation (below) on the winner-fixed build
   with a pre-registered promote/demote rule, executed once.

## Second frozen confirmation (L1–L4, `confirm/PLAN-confirm2.md`, 105-file freeze)

Candidate `build/cand4/arcmesh.exe` sha256 `e69277bd…`; baseline `e673aea2…`.
One attempt per arm (B0 baseline plain, B1 candidate plain, B2 explicit
policy, B3 candidate `--auto-policy`):

| scene | arms | result |
|---|---|---|
| L1 sphere ring | B1=B2=B3 | 17/24 rc0 adopted, rot 1.658°, centre 0.0746, focal 1.048 — **fails** ≥22 and centre ≤0.05 |
| L2 box ring | B1/B3 | policy retry 11/24 failed, **not adopted**; report = B0 default (3/24, same failure) rc1 |
| L3 ellipsoid fib | B1=B2=B3 | 22/24 rc0 adopted, rot 2.512°, centre 0.116, focal 1.281 (publishable, inaccurate) |
| L4 sphere fib | B1/B3 | policy retry 8/24 failed, not adopted; report = B0 (2/24, same failure) rc1 |

Diagnostics invariant (used=false ⇒ registered/failure equal B0): holds on
L2/L4. Adoption invariant (used=true ⇒ failure empty): holds on L1/L3.
Downstream usable gate (B1): L1 sym 0.0668/0.2662, prec 0.932, comp 202,
vol −0.409, texMAE 0.241 — False. L3 sym 0.0490/0.1158, prec 0.850, comp
570, vol −0.329, texMAE 0.290 — False.

## Release decision: DEMOTE plain-default auto to opt-in

Pre-registered rule required both rings ≥22/24 with centre ≤0.05; L1 (17/24,
0.075) and L2 fail, consistent with fresh dev box rings (8/13/17 of 24) and
K2. Therefore the shipping build disables plain-default eligibility:
`arcmesh align --device cpu` keeps legacy shipped-default behavior exactly;
the retry runs only under explicit `--auto-policy` (research gains preserved:
measured 24/24 on dev s1 ring, 17/24 L1, 22/24 L3 — all publishable adoptions
under the fixed rule). `--no-auto-policy` remains accepted. No other default
changed; the ≥50% partial-publish contract and all refusals are unchanged.

## Final build proof

- Final binary: `build/final/arcmesh.exe` sha256
  `937ff8551ca13ec1634693bf612054841a065fe2b2c9a2ca8b52330324a7de5e`
  (= demoted eligibility + winner rule + pooled island (opt-in path only) +
  per-candidate isolation + help text; source hashes in logs).
- `ctest -LE gpu`: **36/36 pass** incl. `arcmesh_sfm` (with
  `autoPolicyAdoption`) and `arcmesh_camera_recovery_acceptance` (307 s).
- Acceptance script direct run on final binary: 5/5 PASS (ring opt-in
  adopts 24/24; explicit native bypasses; fib plain == explicit-native
  diagnostics; failed fib retry 5/24 not adopted, default refusal intact).
- Demoted plain behavior equals baseline B0 behavior as measured in the L
  confirmation (used=false equality) and acceptance checks C/D; opt-in
  behavior equals B1/B3 behavior measured there.

## Production changes in this addendum round

- `src/sfm/incremental.h/.cpp`: `autoPolicyShouldAdopt` (pure rule).
- `src/app/align.cpp`: rule adoption; `--auto-policy`/`--no-auto-policy`
  flags; eligibility demoted to explicit opt-in with recorded rationale;
  duplicate-policy skip when explicit flags already constitute the policy.
- `src/app/main.cpp`: help text for the opt-in retry (default off).
- `tests/sfm/sfm_tests.cpp`: `autoPolicyAdoption` unit test.
- `tools/camera_recovery_acceptance.py` + CMakeLists CTest registration.
- (Prior round, preserved: pooled island estimate, per-candidate isolation,
  merge diagnostics — all fail-closed / opt-in-path only.)

## Limitations

- Box-ring and most dispersed registration remain unreliable (evidence
  starvation quantified in the original RESULT); the opt-in retry helps some
  scenes (L3, s1) and fails closed on others — it is a research opt-in, not a
  qualified default.
- K3-class Jacobian exception site remains unlocalized (not reproduced on
  dev seeds; no crash in L confirmation on cand4/final paths); per-candidate
  isolation bounds it to a failed focal hypothesis.
- Downstream usable gate still fails on every measured scene (completeness,
  shards, volume, texture) — unchanged next bottleneck.
- ≥50% partial publishes (e.g. L3 22/24 inaccurate cameras, focal 1.28) remain
  possible under the preserved contract; flagged, not changed here.
- Synthetic black-background centred-object scope only (320px, 24 views);
  real backgrounds/JPEG/off-centre unmeasured.

Evidence root: `D:/ARCMesh/camera-recovery-release-20261214-v1/`
(logs incl. explicit matrix runs under `dev/runs/s1-x-*`, confirmation
provenance/evaluations, acceptance logs, SHA256SUMS).
