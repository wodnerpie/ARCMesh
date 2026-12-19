# Measured before/after proof

All runs were fresh, CPU-only, `--max-cpu 2`, `ctest -LE gpu`, in the private
tree `D:/ARCMesh/vt-dev/build-fresh` with evidence under
`D:/ARCMesh/vt-dev/evidence/`. No production attempt, capture data, GPU test
or full matrix was run. Numbers below are copied from those evidence files
(`summary.json` / timed baseline), not estimated.

## Real CPU tests: serial vs sharded (same selection, same tree)

Selection: `arcmesh_image`, `arcmesh_geometry`, `arcmesh_sweep`,
`arcmesh_patchmatch` (targets built once, 35.87 s at `--parallel 2`,
evidence `build-002`).

| arm | wall | result |
| --- | --- | --- |
| serial `ctest -LE gpu` (baseline) | **101.973 s** | 4/4 passed (sweep 50.43 s, patchmatch 51.33 s, image 0.12 s, geometry 0.02 s) |
| `throughput.py ctest`, 2 shards, previous durations | **50.08 s** | verdict pass, 2/2 shard jobs passed, `owned_zero=true`, log hashes verify (`ctest-002`) |

Shard membership (LPT): `arcmesh_image|arcmesh_sweep` 50.04 s,
`arcmesh_geometry|arcmesh_patchmatch` 49.91 s. Speedup **2.04x** on this
selection, bounded by the longest single test (~51 s) as expected.

## Aggregate existing suite (analyzer, runs no tests)

Tree `build/windows-relwithdebinfo`, its `LastTest.log`, `--max-cpu 2`
(evidence `analysis-existing-tree.json`):

* non-GPU serial sum: **174.44 s** over 33 tests (log total 175.7 s incl. GPU)
* FIFO estimate: 137.99 s; LPT estimate: **114.31 s**
* floor = longest single test `arcmesh_sfm` **114.31 s** (labels: sfm
  114.31 s, geometry 48.96 s, texture 10.09 s) — the pole no scheduler at
  this granularity can beat
* all 4 presets in `CMakePresets.json`: `execution.jobs` unset

## Synthetic scheduling tests (scheduling proof only, not production speed)

`python -m unittest discover -s tools/validation_throughput/tests`:
9 tests passed in ~5.6 s, covering parallel speedup under a 2-CPU budget
(4 x 0.8 s sleeps: wall 1.85 s vs 3.2 s of serial sleep), dependency-failure
skip with the independent lane still completing, gpu-lease serialization,
exclusive jobs, fail-fast cancellation, one-attempt refusal (job executed
exactly once), preflight refusals (over-budget weight, gpu without
`--allow-gpu`), CTest property/log parsing, LPT simulation, and shard
balancing with and without known durations.

## Defects found by this proof and fixed

1. `build-001` (consumed, refused): bare `cmake` failed `CreateProcess`
   launch through `win_job` (no PATH search). Fixed by resolving argv0 to an
   absolute path; the resolved argv is receipted. The failed attempt's
   evidence stayed consumed — one-attempt semantics working as designed.
2. `ctest-001` (97.242 s, single shard, superseded by `ctest-002`):
   `ctest -N` discovery rewrites the tree's `LastTest.log`, so durations
   parsed after discovery were empty and zero-duration ties piled every test
   into shard 0. Fixed by parsing `--durations-log` before discovery and
   tie-breaking shards by size (round-robin when durations are unknown);
   regression test added.
3. Outside the oneAPI environment the fresh test exes exit `0xc0000135`
   (runtime DLLs not on PATH). Documented: invoke under `oneapi-vars`, same
   as existing build scripts.

## Hardening for longer suites (v1.1.0)

Review found the shard outer timeout was `max(member timeouts)+300`, which
can kill a sequential shard of individually-valid tests. Fixed and proven:

* **Summed outer bound.** Shard timeout = sum of member effective timeouts
  + 300 s. Unit: members 100/200/property-less at default 600 → 1200 s
  (610 s at `--default-test-timeout 10`); member timeouts receipted per job.
* **Live CTest semantics** on a synthetic script tree
  (`D:/ARCMesh/vt2-dev/fake-build`, evidence `D:/ARCMesh/vt2-dev/evidence/`):
  serial baseline and sharded run agree exactly — `vt_beta` (TIMEOUT 1,
  sleeps 3) is `***Timeout` at ~1.01 s in both, exit 8/fail; no `--timeout`
  is passed to CTest (receipted argv). Pass selection exits 0, timeout
  selection exits 1, refusals exit 2 (all captured directly).
* **Verification:** shard receipts carry `ctest_verification` (executed set
  vs members, bad statuses). A fake exit-0 shard missing a member fails in
  unit tests; live shards verify exact sets incl. the RUN_SERIAL member.
* **Refusals before any child (no evidence consumed):** empty selection,
  duplicate/merged discovery (`Total Tests:` mismatch), names absent from
  the parsed `add_test` universe, invalid/zero TIMEOUT, gpu-labelled tests
  without `--allow-gpu` (marker file proves the gpu script never ran),
  over-budget argv parallelism, unbounded `--parallel`/`-j`, thread env
  above weight, GPU selectors/`--device gpu` bypassing the lease.
* **Inherited env:** live run under `CTEST_PARALLEL_LEVEL=16`,
  `OMP_NUM_THREADS=32`, `ONEAPI_DEVICE_SELECTOR=level_zero:*` passed with
  receipts showing caps `CTEST_PARALLEL_LEVEL=1`, `OMP_NUM_THREADS=1` and
  the selector scrubbed (`ev-envcap-001`).
* **Fail-closed status:** exit-0 with `owned_zero=false` is `refused`.
* Unit suite: **19 tests OK** (~6.8 s), including the summed-timeout,
  discovery-integrity, run-log verification, env-cap/scrub, overbook-refusal
  and concurrent-evidence-integrity (6 parallel jobs, hashes verify) cases.
