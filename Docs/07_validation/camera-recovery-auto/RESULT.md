# RESULT — reliable camera recovery (CPU auto-policy), fresh synthetic confirmation

## Verdict

**Plain `arcmesh align --device cpu` now recovers cameras on ring captures
without any solver flags.** On frozen unseen confirmation scenes, the
candidate auto-policy (B1) registered the sphere ring 24/24 with median
rotation error 0.82°, centre error 0.036, focal ratio 0.952 — byte-identical
to the explicit measured policy (B2) — where the shipped default (B0)
registered 2/24. The box ring improved 3/24 → 13/24 (accurate subset:
0.97°, 0.022, 0.957) but does not meet the pre-registered ≥22/24 criterion.
Dispersed fibonacci scenes (K3 ellipsoid, K4 sphere) still fail registration
in every arm; the auto-policy fails closed there (rc=1, no model published)
instead of publishing a partial model. **No arm passes the frozen downstream
usable gate on any confirmation scene** — dense completeness/texture limits
from the prior workstream remain, now downstream of correct cameras.

Shipping decision: the CPU auto-policy and the supporting robustness changes
below are warranted by the evidence. Dispersed-view registration is **not**
claimed; it is demonstrated below to be evidence-starved for every mechanism
tried, and remains the measured boundary.

## What shipped (working tree, uncommitted per instructions)

1. **CPU auto-policy** (`src/app/align.cpp`, `src/sfm/incremental.h`):
   a plain `--device cpu` run with no deliberate solver flags first runs the
   legacy shipped defaults; only if that run is incomplete (registered <
   used, or failure recorded) are the same extracted features retried once
   internally with the measured policy — OpenCV verifier when available,
   LO-RANSAC PnP (`--pnp-local`), common-score focal ranking
   (`--rank-common`), island bridge — and the better RGB-only result kept
   (registered count, then failure state; exception-safe: a throwing retry
   preserves the default run's diagnostics and refusal). Reported as
   `auto_policy` in JSON/human output. Explicit-flag invocations and the GPU
   path are unchanged (verified: `--verifier native` on a dev ring still
   registers the legacy 2/24 with `auto_policy.triggered=false`).
2. **Pooled island frontier estimate** (`src/sfm/island_bridge.cpp`): pools
   live correspondences across all edges from a frontier view to accepted
   views (deduplicated by model point, fit/held-out split by point identity),
   hypothesizes scale per-edge on the pooled points plus a ray-intersection
   centre hypothesis, and passes the same held-out/consensus/parallax gates
   and transactional insertion as the per-edge path. Measured effect on
   dispersed dev/confirmation scenes: **zero insertions** — pooled live
   evidence per frontier view is 0–13 points, below the fit/held-out minima
   almost everywhere (trace in dev logs). Shipped fail-closed inside the
   opt-in/policy path only; not claimed as a dispersed-view fix.
3. **Per-candidate exception isolation** (`src/sfm/incremental.cpp`): a focal
   candidate that throws (observed on confirmation K3 under the explicit
   policy: `Projection Jacobian requires a finite point with positive z`)
   is recorded as a failed candidate and the remaining focals continue; if
   every candidate throws, the first exception is rethrown (legacy
   fail-closed abort preserved). All three Jacobian call sites appear
   guarded by identical depth checks; the exact site was not localized and
   did not reproduce on two fresh dev ellipsoid seeds — the isolation
   mitigates the whole-run abort regardless of site. Plus env-gated
   submap-merge diagnostics (shared-track counts and reject reasons).
4. Help text (`src/app/main.cpp`).

Explicitly **not** shipped (tried, no benefit, reverted): diversified seed
selection, submap-merge threshold 30→8. No change to the ≥50%
partial-registration publish contract, any refusal contract, or frozen gates.

## Confirmation (frozen protocol: `confirm/PLAN-confirm.md`, 105-file freeze manifest before any run; one attempt per arm/capture)

Binaries: B0 baseline `build/base/arcmesh.exe` sha256 `e673aea2…`;
B1/B2 candidate `build/cand2/arcmesh.exe` sha256 `25a551b2…`
(cand3 = cand2 + candidate isolation + help text, sha256 `fc4aa6d5…`;
byte-identical outputs to cand2 verified on dev; K3-class crash path
therefore not re-confirmed under the one-attempt rule — see Limits).

| scene | arm | align rc | registered | pairs | rot med ° | centre med | focal ratio | downstream usable |
|---|---|---|---|---|---|---|---|---|
| K1 sphere ring24 | B0 default | 1 | 2/24 | 5 | – | – | – | False |
| | B1 auto | 0 | **24/24** | 69 | 0.816 | 0.0363 | 0.952 | False |
| | B2 explicit policy | 0 | **24/24** | 69 | 0.816 | 0.0363 | 0.952 | False |
| K2 box ring24 | B0 default | 1 | 3/24 | 27 | – | – | – | False |
| | B1 auto | 0 | 13/24 | 53 | 0.973 | 0.0224 | 0.957 | False |
| | B2 explicit policy | 0 | 13/24 | 53 | 0.973 | 0.0224 | 0.957 | False |
| K3 ellipsoid fib24 | B0 default | 1 | 2/24 | 3 | – | – | – | False |
| | B1 auto | 1 | 2/24 (policy retry threw, caught) | 3 | – | – | – | False |
| | B2 explicit policy | 1 | 0/24 (whole-run exception abort) | 0 | – | – | – | False |
| K4 sphere fib24 | B0 default | 1 | 3/24 | 44 | – | – | – | False |
| | B1 auto | 1 | 3/24 | 44 | – | – | – | False |
| | B2 explicit policy | 1 | 3/24 | 44 | – | – | – | False |

B1 and B2 models/meshes are byte-identical on K1/K2 (sha256 verified): the
auto-policy reproduces the explicit policy exactly, with no flags guessed by
the user. Pre-registered camera criterion (≥22/24, rot ≤2°, centre ≤0.05,
focal ∈ [0.90,1.10]): **K1 pass, K2 fail on count only** (subset cameras
accurate), K3/K4 fail (measured boundary).

Downstream (all arms: `--exact-consensus --exact-chroma --exact-scale 0.5`;
frozen gate sym-mean ≤0.05, sym-p95 ≤0.10, largest ≥0.90, components ≤20,
|vol| ≤0.07, texture MAE ≤0.20, textured recall ≥0.40):

| scene (B1) | sym-mean | sym-p95 | prec@.1 | rec@.1 | comp | largest | vol err | tex MAE | texRec | usable |
|---|---|---|---|---|---|---|---|---|---|---|
| K1 | 0.0487 | 0.1476 | 0.980 | 0.900 | 653 | 0.817 | −0.353 | 0.245 | 0.317 | False |
| K2 (13/24 cams) | 0.2168 | 0.6944 | 0.916 | 0.417 | 126 | 0.795 | −0.632 | 0.217 | 0.174 | False |

K1's reconstructed surface is accurate where it exists (precision 0.98);
failures are completeness (ring-unseen caps, 653 shard components,
open-shell volume) and texture placement — the prior workstream's boundary,
unchanged by camera recovery being fixed.

Note on evaluation: `tools/eval_mesh.py` alignment was repaired to a
camera-anchored similarity init with a scale-collapse guard after the first
implementation diverged (scale → 9e-24) on K1; metric definitions unchanged,
dev-scene values reproduced (sym-mean 0.0367 vs 0.0359 exact-proximity).
Confirmation arm outcomes were never used for tuning; the repair is
evaluator-only and recorded here.

## Dev mechanisms (what was tested before the freeze)

- **Verifier (confirmed, largest gap):** native verifier verifies 1–7
  pairs/candidate on rings (registers 2–5/24); OpenCV verifier verifies
  21–101 pairs and registers rings fully with PnP-local + rank-common.
- **PnP solver choice (refuted):** `--pnp-solver opencv` gave identical
  results to DLT on the dispersed dev scene (11/24, same points).
- **Growth circularity (confirmed):** PnP correspondences require
  already-triangulated tracks (≥2 registered observers); on fibonacci
  (~50° spacing) most tracks are pairwise, so frontier support is 0–6 and
  growth stalls at 8–13/24 regardless of solver. Per-edge island bridge:
  frontier edges carry 30–70 pair matches but only 0–8 live points (needs
  ≥10). Pooled island (new): pooled live totals 0–13/view; the two attempts
  reaching pose stage failed held-out prediction (~250 px). Global init:
  rotation averaging fits only tree edges (23–25/54 inliers) at every focal
  including truth — about half the loop-closure relative rotations are
  grossly inconsistent. Pose-graph: operates only on the registered subset
  (`translation_average_failed`). Diversified seeds: island seeds grew only
  2–3 views; merges added none. Texture scale is non-monotonic (speckle
  12 → 2/24, 24 → 11/24, 36 → 13/24, 48 → 4/24 on fibonacci variants).
- **Focal:** policy winners on complete registrations land within ±5%
  (ratios 0.95–1.05); residual focal uncertainty still bounds dense/texture
  accuracy. No complete-registration scene was produced by the default
  ranking in this workstream, so a head-to-head focal-ranking comparison at
  full registration remains unmeasured here.

## Regression evidence

- Candidate builds: `ctest -LE gpu` **35/35 pass** on both cand2
  (confirmation binary) and cand3-final `fc4aa6d5…` (shipping binary).
- Explicit-arm preservation: dev `--verifier native` → legacy 2/24,
  auto-policy not triggered; GPU path untouched by construction.
- cand3 vs cand2: dev ring auto outputs byte-identical (cameras/images/
  points3D sha256 equal); isolation only changes throwing-candidate handling.
- No new native unit test was added: the pooled/isolation paths have no
  correct seam without fault-injection hooks (that absence is itself
  recorded here); existing island-bridge cases in `arcmesh_sfm_tests`
  pass within the 35/35 suite, and the pooled path's fail-closed
  abstentions are exercised in the dev/confirmation logs.

## Limits and what would unlock them

1. **Dispersed fibonacci registration** (~50° nearest-neighbour, 24 views):
   evidence-starved for classical SIFT tracks in this pipeline — every
   mechanism tried (per-edge/pooled island, global init, pose graph,
   diversified seeds + merge, PnP variants) either starves or fails
   validation. Unlock needs a materially different growth evidence source
   (e.g. guided matching against the partial model, learned matchers —
   out of scope/CPU-only/no-weights here — or pair-pose chaining with
   cycle-consistency validation), qualified on fresh dev scenes.
2. **K3-class candidate exception:** exact Jacobian site unlocalized (all
   call sites appear depth-guarded; not reproduced on 2 dev seeds).
   Isolation converts whole-run abort into per-candidate failure; cand3
   should get a fresh confirmation before K3-class behavior is claimed.
3. **Partial publishes:** the preserved ≥50% contract still publishes
   13/24-view models with rc=0 (K2; dev x2 12/24). Subset cameras are
   accurate, but downstream completeness is poor. Tightening this needs
   its own qualification; flagged, not changed here.
4. **Downstream gate:** completeness (caps/shards/volume) and texture MAE
   still fail everywhere — next bottlenecks per the prior RESULT
   (watertight export, component extraction, dense-photometric focal).
5. **Scope:** synthetic, black background, PNG, centred single object,
   320×320, 24 views. Real backgrounds, JPEG, off-centre framing, different
   view counts and larger images are unmeasured; auto double-run cost at
   24×320px is ~3–5 min when the default fails (fail-fast 10–25 s + policy
   50–200 s).
6. **Evaluator:** mesh texture/distance uses dense-sampled nearest-surface
   lookup (200k samples) rather than exact projection; deviation vs exact
   proximity measured ≤0.001 sym-mean on the dev control.

## Reproduction

Evidence root: `D:/ARCMesh/camera-recovery-auto-20261214-v1/`
(tools, builds `base`/`cand1`/`cand2`/`cand3`, logs, dev specs/runs,
confirmation freeze manifest + per-arm provenance/evaluations, SHA256SUMS).

```bat
call "C:\Program Files (x86)\Intel\oneAPI\2026.1\oneapi-vars.bat"
cmake --build D:\ARCMesh\camera-recovery-auto-20261214-v1\build\cand3 --parallel 8
ctest --test-dir D:\ARCMesh\camera-recovery-auto-20261214-v1\build\cand3 -LE gpu --output-on-failure
python D:\ARCMesh\camera-recovery-auto-20261214-v1\tools\run_arm.py --exe D:\ARCMesh\camera-recovery-auto-20261214-v1\build\cand3\arcmesh.exe --capture D:\ARCMesh\camera-recovery-auto-20261214-v1\confirm\gen\k1-sphere-ring24\capture --out <fresh-out> --arm k1-B1-check --reconstruct-extra="--exact-consensus --exact-chroma --exact-scale 0.5"
python D:\ARCMesh\camera-recovery-auto-20261214-v1\tools\eval_cameras.py --truth D:\ARCMesh\camera-recovery-auto-20261214-v1\confirm\gen\k1-sphere-ring24\vault\truth.json --model <fresh-out>\model --out <fresh-out>\eval-cameras.json
python D:\ARCMesh\camera-recovery-auto-20261214-v1\tools\eval_mesh.py --truth D:\ARCMesh\camera-recovery-auto-20261214-v1\confirm\gen\k1-sphere-ring24\vault\truth.json --run <fresh-out>\run --camera-model <fresh-out>\model --out <fresh-out>\eval-mesh.json
```

(Confirmation arms themselves were run once each against the frozen
captures; re-running them would be a second attempt and is not part of
reproduction — use dev captures or fresh scenes to exercise the binary.)
