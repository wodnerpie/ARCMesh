# CPU acceleration integration (integrated into live tree, not promoted)

Durable record of integrating the two verified CPU performance patches into
the corrected live tree. Full hash-bound evidence lives in the private
evidence root on D: (captures and binaries are never stored in the repo).

- `RESULT.md` — identities, application accounting, full CPU regression
  (44/44), matched default-photos equivalence and refusal equivalence
  against the actual qualified v6 binary on fresh synthetic inputs,
  quantified timings, and remaining limits.
- `source-manifest.sha256` — post-integration manifest of the live source
  scope (`src/`, `tests/`, `CMakeLists.txt`, `CMakePresets.json`,
  `environment.lock.json`; 411 files).
- Evidence root: `D:/ARCMesh/cpu-accel-integration-20261217-v1/`

Verdict in brief: both accepted patches are now in the live tree (exactly
10 files changed); the default `photos-v6` path is preserved with guided
frontier PnP gated off; fresh matched workflows against the qualified v6
binary produce a byte-identical GLB/mesh on success and an identical
capture-envelope refusal on the negative, at 1.34x whole-workflow wall on
the success pair (dense reconstruction 2.16x internally; alignment total
unchanged). This is **not a promotion**: the launcher default remains
pinned to the qualified v6 executable, and no confirmation study was run.
