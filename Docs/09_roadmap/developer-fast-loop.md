# Fast developer test loop — `tools/test_speed.py`

Lean CPU-only wrapper over native CTest: the inventory comes from
`ctest --show-only=json-v1`, selection and verified execution are added
here. It never builds anything and has no GPU path at all.

## TL;DR (exactly as the parser accepts them)

```text
# see the default focused selection (dry-run; nothing executes)
python tools/test_speed.py --build-dir <build>

# run it: CPU tests except the recorded-slow trio
python tools/test_speed.py --build-dir <build> --run

# complete CPU suite as configured in this build dir (== ctest -LE gpu)
python tools/test_speed.py --build-dir <build> --profile integration --run

# one area / one test
python tools/test_speed.py --build-dir <build> --labels geometry --run
python tools/test_speed.py --build-dir <build> --name arcmesh_sweep --run
```

There is no `quick` profile (v1/v2's silently equalled `focused` when no
timing log was given) and no `--include-gpu`/`--allow-stale` switches —
they do not exist. For a tighter loop use `--labels` or `--name`.

## Profiles and coverage claims

- `focused` (default): every CPU test except the recorded-slow tests
  (photos positive/negative acceptance, camera-recovery acceptance, and
  the two heavy sfm shards; legacy unsplit names are also recognised when
  an older build's inventory contains them). `--include-slow` or an
  explicit `--name` keeps them.
- `integration`: every CPU-labelled test in this build dir.

Coverage is printed on every run and is claimed relative to this build
dir's CTest inventory (the execution truth): `FULL CPU suite as configured
in this build dir` only when the selection is exactly that set; otherwise
`NOT the full CPU suite: selected X of Y`. A filtered
`--profile integration` is therefore always reported as a subset.
Keeping the build reconfigured after source changes is the build system's
job; this tool guarantees executed == selected-from-inventory, it does
not re-derive the inventory from CMakeLists.txt.

## CPU-only, fail-closed execution

- GPU-labelled tests are never run: every run carries ctest-side
  `-LE ^(gpu|…)$` in addition to the name regex, and naming a GPU-labelled
  test exits 2 before anything executes. Use native `ctest` under the
  existing A770 authorization for GPU suites. Host-only tests named
  `arcmesh_gpu_*` (labels `app`/`geometry`) are CPU tests and do run.
- Explicit `--name` requests are all-or-nothing: if any named test is
  GPU-labelled, unknown, or filtered out by `--labels`/`--match`/
  `--exclude-*`, the whole request is refused (exit 2, per-name reasons,
  dry-run and `--run` alike) — a mixed request never silently runs the
  fulfillable subset. All warnings are printed in run mode too.
- `--run` refuses (exit 3, nothing executes) on any known problem:
  unreadable/empty/duplicated inventory, json-v1 vs `ctest -N` mismatch,
  or a timing log naming tests outside this inventory. There is no bypass.
- Execution is verified twice: `ctest -N` under the run filters must list
  exactly the intended set (zero → exit 2), and after the run every
  intended test must show a `Passed` status line with the summary total
  matching. Note ctest exits 0 for Skipped/Not Run tests with a
  "100% passed" summary — this tool fails those closed (exit 3).
- A nonzero ctest exit code (e.g. 8 on test failure) propagates verbatim.
- Dry-run is the default. `--run` with problems exits 3; dry-run lists
  the same problems as warnings and still exits 0 (empty inventory: 3).

Exit codes: `0` ok · `2` empty/no CPU selection · `3` stale/malformed/
incomplete input or unverifiable execution · `4` usage/config error ·
otherwise ctest's code under `--run`.

## Complete-gate lanes (parallel wall time, `--lanes`)

Serial integration is dominated by three tests; the photos workflow alone
is most of the gate. Two registrations split that work at the CTest level
(no check changes, disjoint state, union verified):

- `arcmesh_photos_workflow_acceptance` → `arcmesh_photos_positive_acceptance`
  + `arcmesh_photos_negative_acceptance` (`--only` subcases of the same
  script; the script's default still runs both sequentially).
- `arcmesh_sfm` → `arcmesh_sfm_endtoend` (91 s) + `arcmesh_sfm_graph_growth`
  (71 s) + `arcmesh_sfm_fast_rest` (~7 s; exact-name env-filter shards of
  the same binary; union = every subtest).

`--lanes N` partitions the selection into N deterministic lanes (longest
recorded test first with `--schedule lpt`, the default; `--schedule
inventory` keeps inventory order), runs one serial `ctest -j1` per lane
concurrently, and then any `RUN_SERIAL` barrier tests alone. Tests sharing
a `RESOURCE_LOCK` are fused onto one lane; `PROCESSORS` weights lane load.
Every lane is pre-listed (`ctest -N`) before anything runs and verified
per-test Passed afterwards, exactly like the legacy path; `--lanes` and
`--jobs>1` are refused in combination (they are alternative parallel
modes). Recorded times used for balancing come from `--timing-log` when
given, else the dated `RECORDED_TIMES` table in the tool.

```text
# complete CPU gate, 4 dedicated cores, with a wall manifest
python tools/test_speed.py --build-dir <build> --profile integration --run \
    --lanes 4 --schedule lpt --cores 8-11 --priority below-normal \
    --wall-manifest <fresh-manifest.json>

# on an otherwise idle machine, lanes can exceed the pinned-core count:
# --lanes 8 without --cores
```

`--wall-manifest PATH` writes one JSON record of the run (per-test status
and seconds, per-lane wall, total wall, critical path, coverage, exit
code, pin) and refuses to overwrite an existing file. `--cores`/`--priority`
pin this process tree (children inherit on Windows) for reproducible
benchmarks; they need the same oneAPI environment as a native ctest run.

Measured on 4 affined cores at BelowNormal (integrated build, 44 CPU
tests): all-but-photos subset serial ≈630 s → 390 s lanes-4 (raw
`ctest -j4`: 383 s, a tie — lanes buy deterministic longest-first starts
and the manifest, not scheduler magic); focused 41: serial 119.0 s →
lanes-4 64.0 s = raw `-j4`, lanes-2 75.3 s. Heavy tests already run
internal teams of up to 4–8 threads, so concurrent lanes inflate each
other and total CPU work is the floor; the remaining full-gate critical
path is the single positive photos invocation. Camera-recovery arms were
measured before rejecting internal parallelism (serial 344 s, 4-arm
parallel 325 s, dominant arm inflated 235→323 s): the arms stay sequential
inside their test, and test-level lanes own all parallelism. See the
turnaround report for the full evidence table.

## Timing estimates (optional)

```text
ctest --test-dir <build> -LE gpu --output-on-failure > ctest-full.log 2>&1
python tools/test_speed.py --build-dir <build> --timing-log ctest-full.log
```

Estimates are serial sums of recorded times (build excluded; `-j>1`
changes wall clock). Incomplete logs are reported, not guessed:
`complete=False` with unknown-time counts, while the coverage claim
(which is about selection completeness) is unaffected. A timing log
naming tests outside this build is stale input and refuses `--run`.

## Rules of thumb

1. Iterate with the default focused run (or `--labels`/`--name`).
2. Before merge/handoff run `--profile integration` and report coverage
   exactly as printed; GPU suites are separate and excluded, not passed.
3. If the tool refuses, fix the input (reconfigure, refresh the log) —
   there is intentionally no override switch.

Self-tests (ctest stubbed; no native/GPU workload):
`python tests/tool/test_speed_tests.py`.
