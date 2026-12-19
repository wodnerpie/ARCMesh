# W66 fail-closed successor validation of the W65 integrated target

Evaluation-only integration qualification. New files only:
`tools/w66_integration/` (`CMakeLists.txt`, `README.md`, `w66_probe.cpp`),
`tools/w66_freeze.py`, `tools/w66_evaluate.py`,
`tools/w66_test_preflight.py`, and this report. No production code,
defaults, `AGENTS.md`, or prior artifact was modified; the W65 frozen
record (160/161 prospective) stands unpatched and unrerun; nothing was
deleted (including temp/test evidence), installed, downloaded,
committed, pushed, reconstructed, or run on GPU. All builds, `TEMP`/`TMP`,
compiler working directories, and outputs are under
`D:/ARCMesh/W66-diag-20261212/` (dev), `D:/ARCMesh/W66-prospective-20261212/`
(frozen prospective), and `D:/ARCMesh/W66-tripwire-20261212/` (preflight tests).

Inputs: the two W52 hash-allowlisted retained W29 synthetic
development-positive TSDFs (ordinary / thin-gap, `minWeight` 1.1,
regression only) and fresh synthetic fields generated inside the
evaluator (`w66dsparse`/`w66d1` dev, `w66psparse`/`w66p1` prospective —
centres/radii disjoint from every W65 spec, same scale class). No
real/closed/reserved/W5/blind inputs.

## Decision-relevant conclusion

1. **The two W65 harness defects are corrected by construction, and the
   corrected successor is proven fail-closed at the actual entry point.**
   (a) Phantom retained keys: `tools/w65_freeze.py:107-108` stored each
   retained field twice (`retained:<label>:field.tsdf` plus its absolute
   path). `tools/w66_freeze.py` stores exactly ONE canonical path per
   file (repo-relative POSIX for in-repo files, absolute POSIX
   otherwise); the prospective preregistration has 141 unique keys, 0
   `retained:` keys, exactly one entry per retained field.
   (b) Fail-open evaluation: `tools/w65_evaluate.py:149-185,402-410`
   recorded preregistration failures but launched the suite anyway.
   `tools/w66_evaluate.py` re-derives the exact required file set
   independently of the incoming manifest and fails closed (exit 2)
   BEFORE any subprocess or measurement on missing/malformed
   preregistration, duplicate JSON keys, aliased/non-canonical keys,
   omitted/extra entries, config mismatch, hash mismatch, missing bound
   files, or a non-fresh/invalid results root. Tripwire tests (below)
   prove zero launches for every bad class, including an exact
   reproduction of the W65 phantom-key defect.
2. **Under the NEW preregistration, the W65 integrated target passes
   cleanly: 161/161 primary gates, exit 0** (dev also 161/161).
   `D:/ARCMesh/W66-prospective-20261212/results/` incl. LF `SHA256SUMS`
   (137 entries, 0 CR bytes, `sha256sum -c` re-verified 137 OK; file
   SHA-256 `c7bf2b4c…8186`). Preregistration: 141 hashes (108 in-repo,
   33 absolute: 24 executables incl. the invoked `tasklist.exe`, 7
   generated-test files, 2 retained fields), file SHA-256
   `77d53f82…24e863`. The prospective run itself ran under the
   process-launch tripwire: 46 launches recorded (valid control).
3. **Substantive results reproduce W65 exactly.** Retained finals are
   byte-identical across arms and equal the W54 references
   (`617cf2fa…` ordinary, flips 64; `abdf296e…` thin-gap, flips 104).
   The fresh same-scale sparse field `w66psparse` (74,952 V / 149,900 F,
   voxel 0.010) publishes byte-identical base-vs-candidate at the
   generous cap (medians: whole peak 73,801,728 → 36,884,480 B, worker
   wall 1.002 → 0.824 s) and, at the unchanged **64 MiB** cap, the
   candidate publishes byte-identical to generous (peak 36,876,288 B)
   while the baseline refuses at orient
   (`W59_FAIL_MEMORY_CAP_ORIENT`, exit 10, Job zero, attempt preserved).
   Thresholds are unchanged (peak ≤1.05×, wall ≤1.25×, caps
   512 MiB / 64 MiB); nothing was retuned, waived, or retried.
4. **Harness record, stated plainly:** the tripwire battery
   (`tools/w66_test_preflight.py`, 14 cases) reports 12/14 — both
   mismatches are expectation bugs in the test harness, with evaluator
   behaviour verified correct by direct evidence (see Preflight
   tripwire tests). The evaluator exited 2 with zero launches in both.
   These flaws are recorded, not hidden, and listed as an outstanding
   gap; the harness expectations (not the evaluator) need a one-line
   fix in a future workstream, which would require its own freeze
   because the test script is hash-bound.

## Frozen method

The native stack is NOT duplicated: `tools/w66_integration/CMakeLists.txt`
pulls in the exact unchanged `tools/w65_integration` project via
`add_subdirectory` (binaries under `<build>/w65stack/Release/`, generated
repo-test copies under `<build>/generated-tests/` per the W65
`CMAKE_BINARY_DIR` convention) and adds one target, `w66_probe`
(`tools/w66_integration/w66_probe.cpp`, under `<build>/Release/`): the
W65 probe interface (AMTS genfield writer + downstream production-PLY
consumer) with W66-disjoint specs. Candidate/baseline differ only where
W61–W64 differ from their predecessors, exactly as in W65; ABI probe in
the prospective run: candidate `sizeof(MeshStats)=208`,
`sizeof(MarchingCubesOptions)=48`, marker on; baseline 88 / 32, marker
off; `FusionVoxel`/`MeshVertex`/`MeshAudit` sizes identical (12/56/128).

Preflight coverage is derived independently in BOTH `w66_freeze.py` and
`w66_evaluate.py` (explicit source lists duplicated by design, never
imported from the freeze or the manifest): explicit in-repo sources
(W66 files, W65 stack files, runner/header/TU provenance, production
geometry/image TUs, repo test sources, `AGENTS.md`), a glob of the exact
header include dirs the W65 CMake project uses (`src/geometry`,
`src/image`, `tests/testkit`, both overlay trees), both retained fields,
all 23 built executables, all 6 generated test copies plus the diff log
(4 cleanup lines disabled, all in marching-cubes tests — so generated
copies and every invoked file are hash-frozen), and the system
`tasklist.exe` the evaluator invokes. Freeze refuses to overwrite an
existing preregistration and writes nothing if any required file is
missing. `--dev` applies the identical fail-closed preflight against a
dev preregistration (stricter than W65's bypass); `--preflight-only`
runs preflight alone (zero launches by construction). On preflight
failure the evaluator writes `PREFLIGHT_FAILED.json` only into a
fresh/absent results root — it never touches a non-fresh directory.

## Preflight tripwire tests

`python tools/w66_test_preflight.py --root <prospective root>
--build-dir <build> --trip-root D:/ARCMesh/W66-tripwire-20261212`
(3.7 s shell). A `sitecustomize.py` tripwire records every
`subprocess.Popen` inside the evaluator process. Results
(`D:/ARCMesh/W66-tripwire-20261212/w66_preflight_test_results.json`):

| case | result | launches |
|---|---|---:|
| tripwire self-test (proves recording works) | PASS (1 recorded) | 1 |
| missing preregistration | PASS `prereg_missing` | 0 |
| malformed JSON | PASS `prereg_malformed` | 0 |
| **W65 phantom `retained:` keys (exact reproduction)** | evaluator correct, harness expectation too strict*: `hash_coverage_extra` naming both `retained:ordinary:field.tsdf`, `retained:thingap:field.tsdf`; `checkedFiles=141`, `subprocessesLaunchedBeforeFailure=0` | 0 |
| duplicate JSON key (raw text) | PASS `prereg_duplicate_json_keys` | 0 |
| alias: absolute key for a repo-relative entry | PASS `hash_key_noncanonical_or_alias` + `hash_key_duplicate_alias` + extra | 0 |
| omitted entry | PASS `hash_coverage_omitted` | 0 |
| extra unknown key | PASS `hash_coverage_extra` | 0 |
| hash mismatch | PASS `hash_mismatch` | 0 |
| malformed hash value | PASS `hash_value_malformed` | 0 |
| config mismatch (`peakFactor` tamper) | PASS `config_mismatch` | 0 |
| wrong/empty build dir (bound binaries missing) | PASS omitted+extra | 0 |
| non-fresh results root | evaluator correct, harness read the wrong channel*: exit 2, `PREFLIGHT-FAIL results_root_not_fresh` on stdout (captured separately in `manual-nonfresh/stdout.log`), sentinel file sole occupant and untouched, no tripwire log | 0 |
| valid control (`--preflight-only`, genuine prereg) | PASS, exit 0, proof JSON `ok=true` | 0 |

\* The two harness-expectation defects: (1) the phantom-key case also
expected `hash_key_noncanonical_or_alias`, but a `retained:…` key is in
canonical *form* for a hypothetical repo file — it is correctly rejected
as unrequired/extra instead; (2) the non-fresh case read failure
categories only from `PREFLIGHT_FAILED.json`, which the evaluator
deliberately does not write into a non-fresh root. In both cases the
evaluator failed closed with exit 2 and zero launches; only the test
harness's expectations were wrong. Fixing them post-freeze would break
the frozen hash of `tools/w66_test_preflight.py`, so they are left as a
recorded gap (below) rather than patched retroactively. The full
valid control is the prospective run under the same tripwire: 46
launches recorded, all planned.

## Evidence

- Dev suite (pre-freeze build, `w66dsparse`/`w66d1`): **161/161**, exit 0.
  Prospective suite (single frozen run): **161/161**, exit 0, 25.1 s
  internal / 25.7 s shell.
- Repo geometry tests (marching cubes incl. component support and PLY
  round trip, mesh orient, atlas, bake, GLB, raster) pass against
  **both** candidate and baseline libraries, from build-generated copies
  with only the 4 cleanup lines disabled (diff in
  `<build>/generated-tests.diff.log`; outputs preserved in unique fresh
  `TEMP` dirs). Prior suites: w61 23/23, w62 56/56, w63 143/143. W64
  matches the **actual** production `mesh_audit.cpp` on 29/29
  differential checks.
- Retained topology (independent Python audit, matches W52 exactly):
  ordinary V 14,795 / F 28,246, boundary 1,400, vertex-components 39,
  largest 27,849 (0.985945), ≤8-face components 31; thin-gap V 75,959 /
  F 142,583, boundary 9,851, components 199, largest 137,773
  (0.966265), ≤8 = 169; non-manifold 0, misoriented-after 0 throughout.
  Sparse `w66psparse`: V 74,952 / F 149,900, boundary 0, 1 component.
- Published PLYs are consumed through the production PLY reader
  (`w66_probe downstream`: `readPly` + `auditMesh` +
  `orientMeshConsistent`) and `mesh_orient --census`. Failure paths
  (truncated field, hash mismatch, fault-inject, publish-inject) all
  refuse/preserve with affirmative Job zero (`jobZeroVerifiedFinal` on
  every launch, global tally gate passes; only the injected fault arm
  has nonzero SEH). No GPU/SYCL/DirectX markers or linkage in any built
  target; no leftover processes.
- **W29 topology gates kept intact, reported separately:** the
  largest-component face-share gate (≥ 0.99) fails on ordinary
  (0.985945) and thin-gap (0.966265), exactly as recorded since W52.
  Listed under `w29GateFailures` in the evaluation JSON; the gate was
  not loosened, waived, or retried.

## Commands and timings

Every shell command was wall-timed (bash `date +%s%N`). Major timed
shell commands: diag build 43.389 s (slowest single command),
prospective build 41.831 s, dev evaluator 25.682 s, prospective
evaluator 25.694 s, tripwire battery 3.730 s, configures ≈2.0 s each,
freezes <1 s each, `sha256sum -c` 0.241 s. Total for these ≈146.5 s
(plus sub-second probes). Slowest internal launch in the prospective
run: `repo:bake:cand` 1.497 s; internal timed sum 24.902 s over 46
launches.

```text
cmake -S tools/w66_integration -B D:/ARCMesh/W66-diag-20261212/build -G "Visual Studio 17 2022" -A x64
cmake --build D:/ARCMesh/W66-diag-20261212/build --config Release --parallel
python tools/w66_freeze.py --root D:/ARCMesh/W66-diag-20261212 --build-dir D:/ARCMesh/W66-diag-20261212/build
python tools/w66_evaluate.py --dev --root D:/ARCMesh/W66-diag-20261212 --build-dir D:/ARCMesh/W66-diag-20261212/build --out-root D:/ARCMesh/W66-diag-20261212/dev-eval1/results   (161/161)
cmake -S tools/w66_integration -B D:/ARCMesh/W66-prospective-20261212/build -G "Visual Studio 17 2022" -A x64   (fresh prospective build)
cmake --build D:/ARCMesh/W66-prospective-20261212/build --config Release --parallel
python tools/w66_freeze.py --root D:/ARCMesh/W66-prospective-20261212 --build-dir D:/ARCMesh/W66-prospective-20261212/build   (141 hashes)
python tools/w66_test_preflight.py --root D:/ARCMesh/W66-prospective-20261212 --build-dir D:/ARCMesh/W66-prospective-20261212/build --trip-root D:/ARCMesh/W66-tripwire-20261212   (12/14 harness, see above)
python tools/w66_evaluate.py --root D:/ARCMesh/W66-prospective-20261212 --build-dir D:/ARCMesh/W66-prospective-20261212/build   (THE single prospective run, 161/161, exit 0, under tripwire)
```

## Limitations and outstanding gaps (exact)

- **Tripwire harness expectations: 2 defects recorded.** Phantom-key
  case should expect only `hash_coverage_extra`; non-fresh case should
  read categories from stdout (the evaluator intentionally writes no
  JSON into a non-fresh root). Evaluator behaviour is correct in both
  (exit 2, zero launches, evidence cited above). Fixing
  `tools/w66_test_preflight.py` requires a new freeze to re-bind its
  hash; not done here (no retroactive patching of a frozen record).
- **W29 largest-share failures remain open by design** (ordinary
  0.985945, thin-gap 0.966265 vs gate 0.99; W52: genuine separated
  supported components). Not a reason to loosen the gate.
- **Evaluation success ≠ production or release qualification.** No
  production promotion, default change, or gate change was made or is
  claimed. Evidence is synthetic fields plus the two allowlisted
  retained synthetic TSDFs; no real/closed/reserved/W5/blind inputs.
- Header coverage is glob-derived from the exact include dirs the W65
  CMake project uses plus an explicit list; a future TU including a
  header from a new directory must extend both lists (freeze and
  evaluator derive independently, so drift fails closed, but the lists
  must be updated together). `tasklist.exe` is frozen by absolute
  system path (OS-version specific).
- `mesh_orient_tests` exercises the production `orientMeshConsistent`,
  unchanged in both libraries; the W63 compact orient itself is
  evidenced by w63_tests (143), worker byte parity, and the 64 MiB
  endpoint — not by that repo test (same caveat as W65).
- Candidate/baseline headers are intentionally ABI-incompatible
  (`MeshStats`/`MarchingCubesOptions`/`Mesh` sizes differ); integration
  is safe only as whole separate libraries/binaries, as built here.

## Decisive next step

The harness defect that invalidated W65's clean record is fixed and
proven fail-closed, and the integrated target reproduces every W65
substantive result under a new preregistration (161/161). The remaining
decision is the parent's: production promotion of the combined
W61+W62+W63+W64 stack (TU swaps / runner adoption in the production
build) on a broader gate set — now with a reusable fail-closed
freeze/evaluate/tripwire harness (`tools/w66_freeze.py`,
`tools/w66_evaluate.py`, `tools/w66_test_preflight.py`) for future
prospective runs. Fix the two tripwire-harness expectations under a
future freeze if a 14/14 harness record is required. Do not rerun or
patch the W65 160/161 record, and do not loosen the W29 gates.
