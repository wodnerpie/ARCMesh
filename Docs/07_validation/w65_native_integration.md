# W65 isolated opt-in native integration qualification

Evaluation-only integration build. New files only: the standalone CMake
project in `tools/w65_integration/` (`CMakeLists.txt`, `README.md`,
`w65_probe.cpp`, `w65_abi_check.cpp`, `w65_audit_diff_tests.cpp`,
`audit_prod_wrapper.cpp`), `tools/w65_make_test_copies.py`,
`tools/w65_evaluate.py`, `tools/w65_freeze.py`, and this report. No
production code, defaults, `AGENTS.md`, or prior artifact was modified;
nothing was deleted (including temp/test evidence), installed,
downloaded, committed, pushed, reconstructed, or run on GPU. All
builds, `TEMP`/`TMP`, compiler working directories, and outputs are
under `D:/ARCMesh/W65-diag-20261212/` (dev) and
`D:/ARCMesh/W65-prospective-20261212/` (frozen prospective).

Inputs: the two W52 hash-allowlisted retained W29 synthetic
development-positive TSDFs (ordinary / thin-gap, `minWeight` 1.1,
regression only) and fresh synthetic fields generated inside the
evaluator (`w65dsparse`/`w65d1` dev, `w65psparse`/`w65p1`
prospective). No real/closed/reserved/W5/blind inputs.

## Decision-relevant conclusion

1. **The exact W61–W64 + W60 stack builds as one reproducible,
   opt-in CMake project and reproduces every prior result.** One
   configure (`cmake -S tools/w65_integration -B <fresh-build>`,
   VS2022 x64) builds: candidate worker (`tools/w63_runner.cpp` —
   W62 streaming load + W63 compact orient — with the W61
   `marching_cubes.cpp` TU and the W64 `w64_mesh_audit.cpp` TU),
   baseline worker (`tools/w62_runner.cpp` with the same W61 TU and
   the production `src/geometry/mesh_audit.cpp`), the exact W60
   launcher (`tools/w60_runner.cpp` + W53 TU as in W60), per-variant
   production geometry libraries, repo regression tests, and the
   prior w61/w62/w63 unit suites. No runner was copied or forked, no
   previous binary is used, and no historic build path is baked in.
2. **Substantive integration gates: 158/158 pass** (dev and
   prospective). Retained finals are byte-identical in both arms and
   equal the W54 reference hashes (`617cf2fa…` ordinary,
   `abdf296e…` thin-gap) with natural flips 64 / 104. The fresh
   same-scale sparse field (77,352 V / 154,700 F, voxel 0.010,
   sparse band — the W63 scale class) publishes byte-identical
   base-vs-candidate at the generous cap (medians: whole peak
   75,878,400 -> 38,117,376 B, wall 1.058 -> 0.849 s) and, at the
   unchanged **64 MiB** whole cap, the candidate publishes
   byte-identical to generous (peak 38,105,088 B) while the baseline
   refuses at orient (`W59_FAIL_MEMORY_CAP_ORIENT`, exit 10, Job
   zero, attempt preserved).
3. **The frozen prospective record as executed is 160/161 — a
   recorded harness failure, not a clean pass.** The single failed
   gate is `prereg:hashes`: the freeze script stored each retained
   field twice, once under a relative-style key
   (`retained:ordinary:field.tsdf`) that the evaluator tried to
   resolve under the repo root. The same files under their absolute
   keys hashed correctly (97/99 entries verified; both phantom keys
   mismatched as missing). This is a freeze-script bug found by the
   frozen run itself; per protocol there was no edit, retune, or
   retry, and the prospective results directory refuses reuse. The
   158 substantive gates above all passed in that same run; the
   frozen record nevertheless stands at 160/161 and must not be
   quoted as a clean prospective pass.
4. **Regression and downstream evidence.** Repo geometry tests
   (marching cubes incl. component support and PLY round trip,
   mesh orient, atlas, bake, GLB, raster) pass against **both**
   candidate and baseline libraries, from build-generated copies
   with only the 4 cleanup lines disabled (diff logged in the build
   dir; outputs preserved in unique fresh `TEMP` dirs). W64 matches
   the **actual** `src/geometry/mesh_audit.cpp` (compiled via a
   rename wrapper, no transcription) on 29 differential checks,
   bit-exact including `signedVolume`. Published PLYs are consumed
   through the production PLY reader (`readPly` + `auditMesh` +
   `orientMeshConsistent` probe, and `mesh_orient --census`).
   Failure paths (truncated field, hash mismatch, fault-inject,
   publish-inject) all refuse/preserve with affirmative Job zero;
   no GPU/SYCL/DirectX markers or linkage in any built target.

## Frozen method

Candidate and baseline differ only where W61–W64 differ from their
predecessors: extractor TU (W61 overlay in both workers; production
TU only in the baseline *geometry library*), load (W62 streaming in
both workers), orient (W63 compact in candidate, frozen W56/W54 in
baseline), audit (W64 in candidate, production in baseline). The
geometry-library variants differ only in `marching_cubes` (W61 vs
production) and `mesh_audit` (W64 vs production). Header/ABI
consistency is by construction: each library puts its variant's
include directory first for **every** TU, and the ABI probe proves
which header each variant saw (candidate `sizeof(MeshStats)=208`,
`sizeof(MarchingCubesOptions)=48`, marker on; baseline 88 / 32,
marker off; `FusionVoxel`/`MeshVertex`/`MeshAudit` sizes identical).
Mixing headers across variants would be an ODR violation and is
prevented by the separate-library CMake layout.

## Evidence

- Dev suite (pre-freeze, `w65dsparse`/`w65d1`): **158/158**, 25 s
  shell. Prospective suite (single frozen run): **160/161** (sole
  failure `prereg:hashes`, above), 25.4 s internal; results in
  `D:/ARCMesh/W65-prospective-20261212/results/` incl. LF
  `SHA256SUMS` (137 entries, 0 CR bytes, `sha256sum -c` re-verified
  137 OK; file SHA-256 `39684796…82501`). Preregistration:
  99 hashes, file SHA-256 `3ec3a695…4c55e8eb1`.
- Repo tests cand+base all pass (`All ... tests passed` markers);
  marching-cubes sections "ply round trip" and "component support"
  ran in both variants. Prior suites: w61 23/23, w62 56/56,
  w63 143/143. Audit differential vs actual production TU: 29/29.
- Retained topology (independent Python audit of candidate finals,
  matches W52 exactly): ordinary V 14,795 / F 28,246, boundary
  1,400, vertex-components 39, largest 27,849 (0.985945),
  ≤8-face components 31; thin-gap V 75,959 / F 142,583, boundary
  9,851, components 199, largest 137,773 (0.966265), ≤8 = 169;
  non-manifold 0, misoriented-after 0 in all audited finals.
- **W29 topology gates kept intact, reported separately:** the
  largest-component face-share gate (≥ 0.99) fails on ordinary
  (0.985945) and thin-gap (0.966265), exactly as recorded since
  W52. These two failures are listed under `w29GateFailures` in the
  evaluation JSON and do not change the primary disposition; the
  gate was not loosened.

## Commands and timings

Every shell command was wall-timed (bash `date +%s%N`). Slowest
single commands: dev build 43 s, prospective build 42 s, dev and
prospective evaluators ≈25 s each (slowest internal launch:
thin-gap baseline, 1.504 s). Configure ≈3 s / 1 s, freeze <1 s,
12 repo-test smoke runs ≤1 s each. Total timed shell ≈150 s.

```text
cmake -S tools/w65_integration -B D:/ARCMesh/W65-diag-20261212/build -G "Visual Studio 17 2022" -A x64
cmake --build D:/ARCMesh/W65-diag-20261212/build --config Release --parallel
python tools/w65_evaluate.py --dev --root D:/ARCMesh/W65-diag-20261212 --build-dir D:/ARCMesh/W65-diag-20261212/build --out-root D:/ARCMesh/W65-diag-20261212/dev-eval1/results   (158/158)
cmake -S tools/w65_integration -B D:/ARCMesh/W65-prospective-20261212/build -G "Visual Studio 17 2022" -A x64   (fresh prospective build)
cmake --build D:/ARCMesh/W65-prospective-20261212/build --config Release --parallel
python tools/w65_freeze.py --root D:/ARCMesh/W65-prospective-20261212 --build-dir D:/ARCMesh/W65-prospective-20261212/build   (99 hashes)
python tools/w65_evaluate.py --root D:/ARCMesh/W65-prospective-20261212 --build-dir D:/ARCMesh/W65-prospective-20261212/build   (THE single prospective run, 160/161, exit 1)
```

## Limitations

- **Frozen record is 160/161.** The `prereg:hashes` failure is a
  harness bug (retained-field duplicate relative keys in
  `w65_freeze.py`), isolated and preserved above; it is not an
  integration failure, but it means this run is not a clean frozen
  pass and must not be rerun into the same root or patched
  retroactively. A clean record needs a new preregistration.
- **Evaluation success ≠ production or release qualification.** No
  production promotion, default change, or gate change was made.
  Evidence is synthetic fields plus the two allowlisted retained
  synthetic TSDFs; no real/closed/reserved/W5/blind inputs.
- `mesh_orient_tests` exercises the production
  `orientMeshConsistent`, which is unchanged in both libraries; the
  W63 compact orient itself is evidenced by w63_tests (143),
  worker byte parity, and the 64 MiB endpoint — not by that repo
  test. Likewise the generated-copy transformation touches only
  cleanup lines (4, all in marching-cubes tests); all other repo
  test sources are byte-identical copies.
- Downstream texture/GLB evidence is the repo atlas/bake/glb/raster
  suites on synthetic scenes plus production-PLY consumption of
  published outputs; no camera-image bake from a published field
  was in scope (no image inputs in this qualification).
- Candidate/baseline headers are intentionally ABI-incompatible
  (`MeshStats`/`MarchingCubesOptions`/`Mesh` sizes differ); the
  integration is safe only as whole separate libraries/binaries,
  as built here.

## Decisive next step

Under a **new** preregistration (fresh prospective build, new
results root; do not rerun or patch this record): (1) fix the
`w65_freeze.py` retained-key duplication (store each retained field
once, under its absolute path) and rerun the single frozen suite if
a clean 161/161 record is required for the promotion decision;
(2) only then decide production promotion of the combined
W61+W62+W63+W64 stack (TU swaps / runner adoption in the production
build) on a broader gate set. The W29 largest-share failures remain
open by design (W52: genuine separated supported components) and
are not a reason to loosen that gate.
