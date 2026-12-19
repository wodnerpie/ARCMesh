# Validation throughput

Reusable scheduler that shortens *development* validation cycles by running
independent work concurrently, without weakening any gate. It does not replace
production attempt policy (supervisor / benchmark workflow / one-shot arms):
those still run exactly as before, with their own receipts. This tool only
changes how independent dev jobs overlap in wall-clock time, and makes every
lane's result visible as soon as that lane finishes instead of at the end of a
serial shell wait.

## Bottlenecks found (aggregate evidence)

* `CMakePresets.json`: no build or test preset sets `execution.jobs`, so
  `cmake --preset` / `ctest --preset` inherit generator defaults with no
  explicit parallelism budget — and ad-hoc scripts commonly run them serially.
* Existing tree `LastTest.log` (35 tests): 174.44 s of non-GPU test time ran
  serially. Labels: `sfm` 114.31 s, `geometry` 48.96 s, `texture` 10.09 s.
  FIFO scheduling at 2 CPUs estimates 137.99 s; longest-first (LPT) estimates
  114.31 s, which equals the single longest test (`arcmesh_sfm`, 114.31 s) —
  that test is the Amdahl pole for the whole suite.
* GPU tests are already `RUN_SERIAL` (correct: one A770 lease). CPU tests
  inherit the same serial wall-clock for no resource reason.
* Python runners commonly `subprocess.run(..., capture_output=True)` and wait:
  no output is visible until the child exits, and a failure in lane A is only
  learned after unrelated lane B has also run (or vice versa).
* One shared build tree serializes every workstream that touches it; separate
  private trees are what make build lanes independent.

Re-measure any tree (runs no tests):

```bat
python tools\validation_throughput\throughput.py analyze ^
  --build-dir <build-tree> ^
  --log <build-tree>\Testing\Temporary\LastTest.log ^
  --source-dir E:\AI\ARCMesh --max-cpu 2
```

## Invocation

Run inside the same oneAPI environment as normal builds (native test exes
need those runtime DLLs on `PATH`; exit `0xc0000135` otherwise).

### CTest selection, sharded over independent lanes

```bat
python tools\validation_throughput\throughput.py ctest ^
  --build-dir D:\ARCMesh\<your-fresh-tree> ^
  --evidence  D:\ARCMesh\<your-evidence>\ctest-001 ^
  --max-cpu 2 -LE gpu ^
  --durations-log D:\ARCMesh\<your-fresh-tree>\Testing\Temporary\LastTest.log
```

Selection flags (`-R`, `-L`, `-LE`) mean exactly what they mean to CTest;
gpu-labelled tests are refused unless `--allow-gpu` is passed, `RUN_SERIAL`
tests run as one exclusive job, gpu tests (if allowed) go behind the single
`gpu` lease, and the rest are LPT-sharded over `--max-cpu` lanes using the
previous run's durations. `--durations-log` is read *before* test discovery
(`ctest -N` rewrites that log). Tests labelled `supervisor` always join the
exclusive serial bucket (placement only: their short wall-clock fixture
deadlines should not compete with a parallel shard). Shards inherit this
launcher's priority class and affinity by default — an intentional
low-priority or affinity-restricted launch is preserved, never overridden.
Reserve logical processors for the serial bucket alone with e.g.
`--reserve-cpus 6,7` (count must not exceed `--max-cpu`; the bucket is
pinned to them and holds cross-process `cpu:<n>` leases; a reservation
with no serial test selected is refused, never silently ignored). Declare
a different child priority for every shard only explicitly, e.g.
`--priority normal`; the declaration is receipted per job.

Timeout/selection semantics are preserved exactly:

* No `--timeout` is passed to CTest, so per-test `TIMEOUT` properties remain
  CTest's own enforcement, identical to a plain serial run (a member that
  exceeds its property is `***Timeout` in both modes).
* The outer shard bound is the **sum** of member effective timeouts + 300 s
  grace — never the max — so it cannot kill a shard whose members each
  finish within their own timeout. Members without a `TIMEOUT` property
  contribute `--default-test-timeout` (default 600 s) to that sum and are
  otherwise unbounded by CTest, exactly as in a plain run; a hang there is
  killed by the outer bound and receipted `timed_out`, never a pass.
* Discovery is integrity-checked (`Total Tests:` count, duplicates, empty
  selection refuses) and every selected name must appear in the parsed
  `add_test` universe; unparseable declarations, invalid/zero `TIMEOUT`
  properties, and shard/member mismatches are refused before anything runs.
* After each shard, its log is verified against the exact member list:
  missing, unexpected or duplicated tests, or a failed/timed-out/exception/
  not-run member, fail the job even if `ctest` exited 0.

### Generic job spec (builds, Python tests, probes)

Each job: `id`, `argv`, optional `cwd`, `env`, `timeout_s`, `weight`
(logical CPUs, default 1), `resources` (capacity-1 leases, e.g. `gpu`,
`build:<tree>`), `deps` (job ids that must pass first), `lane`, `exclusive`,
`priority` (`low`/`below_normal`/`normal`, empty = inherit the launcher's
class — the default; above-normal is refused), `cpus` (explicit logical
processors reserved for this job alone; count must equal `weight`).
See `examples/jobs.example.json`.

```bat
python tools\validation_throughput\throughput.py run ^
  --spec my-jobs.json --evidence D:\ARCMesh\<your-evidence>\run-001 --max-cpu 2
```

Flags: `--fail-fast` (cancel pending on first failure; default keeps
independent lanes running so one cycle reports every lane), `--allow-gpu`,
`--lease-dir <dir>` (cross-process lease files; default `<evidence>\..\vt-leases`),
`--quiet` (logs still written to evidence, just not streamed).

Exit codes: `0` every job passed, `1` some job failed / timed out / was
skipped or cancelled (verdict in `summary.json`), `2` refusal before/at
claim (nothing ran silently).

## Semantics that are preserved

* **One attempt.** The evidence dir must be fresh; an `attempt.json` claim is
  written (O_EXCL) before the first child. Re-running into the same dir is
  refused (`attempt_exists`) — never resumed, never retried. Retry fields in
  a spec are refused.
* **No gate changes.** Dependencies are the caller's declaration of existing
  ordering (e.g. dense after camera gate stays a `deps` edge). A dependent of
  a failed job is `skipped_dependency_failed`: visible, verdict still fail.
* **Resource contention.** Running `weight`s sum to at most `--max-cpu`;
  named resources are capacity-1 both in-process and across processes via
  lease files (dead-holder leases are reclaimable). `exclusive` jobs run
  alone (RUN_SERIAL semantics). A job declaring `cpus` reserves exactly
  those logical processors among cooperating validation-throughput runs:
  no other running declared job may use them, a `cpu:<n>` lease per
  processor is held across processes, the child affinity is set to the
  reserved set before resume, and a declared `priority` is likewise
  applied before resume — both receipted. Undeclared priority/affinity is
  inherited unchanged (the runner's new parameters default to inherit, so
  existing `win_job` callers see no behaviour change), and a declared
  affinity that extends beyond the launcher's inherited mask is refused
  before user code runs: parent affinity is never broadened on a caller's
  behalf. Application failure refuses without running user code. Ambient shell state cannot silently overbook
  the budget: inherited thread vars (`OMP_NUM_THREADS`, `MKL_*`, ...) are
  capped to the job's weight, inherited `CTEST_PARALLEL_LEVEL` is forced to
  1 (no hidden intra-shard parallelism), `CMAKE_BUILD_PARALLEL_LEVEL` is
  capped likewise, inherited `MAKEFLAGS -j` is clamped, and GPU device
  selectors (`ONEAPI_DEVICE_SELECTOR`, ...) are scrubbed unless `--allow-gpu`
  was passed — all receipted (`env_caps`/`env_scrubbed`). Explicit per-job
  attempts to overbook (argv `--parallel`/`-j` beyond weight or unbounded,
  thread env above weight, GPU selectors or `--device gpu` without the gpu
  lease) are refused at preflight. `--max-cpu` must be a positive integer.
* **Exit-0 is not sufficient.** On Windows a job whose Job ownership was not
  verified (`owned_zero=false`) is `refused`, never passed; CTest jobs
  additionally require exact-set log verification (above).
* **Failure visibility.** Per-job logs stream live (line-prefixed) and are
  preserved in full under `jobs/<id>/log.txt`; each lane prints its
  pass/fail the moment it finishes. Jobs run through the repo's Windows Job
  runner (`tools/win_job.py`), so timeouts terminate the owned tree and
  receipts carry `owned_zero`.
* **Provenance.** `attempt.json` binds the canonical spec hash and this
  tool's own hash; each `receipt.json` binds argv (resolved), exe hash,
  timeout, resources, exit, timings and log SHA-256; `summary.json` plus
  `summary.sha256` close the attempt.

## Adoption guidance

1. Give each workstream a **private build tree** (e.g. under
   `D:\ARCMesh\<lane>-build`) so builds of different lanes are independent;
   declare `build:<tree>` as the job resource (same-tree builds serialize,
   which is correct for Ninja).
2. Keep the previous run's `LastTest.log` as `--durations-log` for sharding.
3. Split multi-command Python/dev checks into one job per independent command
   (distinct output dirs), with `deps` only where order truly matters.
4. Budget honestly: `--max-cpu 2` is the dev default used in the proof; raise
   it only when the machine is otherwise idle and no other lane owns the box.

## Measured limits

* Speedup is bounded by the longest single job (suite pole `arcmesh_sfm`
  114.31 s in the sampled log). Parallelism cannot beat that floor; splitting
  that test internally is its owner's work, not claimed here.
* `--max-cpu` is a logical-CPU admission budget. CPU affinity exists only
  where a job declares `cpus` (reserved set, receipted, and never wider
  than the launcher's own mask); undeclared jobs inherit ambient affinity
  and priority. A reservation coordinates cooperating
  validation-throughput runs with each other — it is **not** a guarantee of
  exclusive cores: unrelated processes on the machine may still use those
  processors, and sustained competing work there can still stretch a
  low-priority job's wall-clock past an internal deadline (a plausible
  mechanism for shared-host first-pass flakes, not a proven diagnosis of
  any specific run). The env caps cover the known thread/parallel
  variables listed in `throughput.py`; a child that spawns threads through
  some other mechanism is governed by its declared `weight` contract,
  which is receipted but not sandboxed.
* A property-less test that hangs is killed only when the shard's summed
  bound expires (later than `--default-test-timeout` alone if earlier
  members consumed little time) — deliberate: never premature, never a pass.
* `--max-cpu` lanes assume shard members are independent beyond the
  `RUN_SERIAL`/label information in the tree (same assumption `ctest -j`
  makes); tests sharing mutable fixtures must be marked `RUN_SERIAL`.
* CTest shards are separate `ctest` processes sharing one build dir — use a
  fresh/private tree; per-job logs/receipts in the evidence dir are
  authoritative, the tree's own `LastTest.log` may be rewritten.
* Synthetic sleep-job timings prove scheduling only, never production speed.

Tests (synthetic, CPU-only, ~7 s, 19 tests):

```bat
python -m unittest discover -s tools\validation_throughput\tests -v
```

Measured before/after proof: see `PROOF.md`.
