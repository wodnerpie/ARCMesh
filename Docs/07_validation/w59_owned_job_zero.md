# W59 owned-Job zero proof — the residual member was conhost.exe (evaluation only)

Isolated successor in `tools/w59_*` (fresh files only). Prior W53–W58
code, docs, `AGENTS.md` and production untouched (frozen dependency
hashes re-verified after the run, see below). Evidence:
`D:/ARCMesh/W59-prospective-20261212/` (frozen `PREREGISTRATION.md`
with 21 hashes, build binaries, logs, `results/` incl. LF
`SHA256SUMS`, 125 entries, all re-verified after the run) and
pre-freeze diagnostics/dev evidence in
`D:/ARCMesh/W59-diag-20261212/` (`build-probe/`, logs, `dev-eval2/`,
`dev-eval3/`). Inputs: only fresh synthetic in-worker sphere fields
(prospective u1–u3, dev e1–e3 — both disjoint from every prior
field). No retained, real, closed, reserved or blind inputs; no
reconstruction, GPU, downloads, commits or deletions by the agent;
the runner terminates/deletes only its own owned PIDs/files (below).

## Decision-relevant conclusion

1. **The W58 residual `ActiveProcesses=1` is identified, and it is
   not the creator.** Minimal native probes (below) show the
   launcher is never a Job member (`IsProcessInJob=false`, its PID
   never in `JobObjectBasicProcessIdList`). The extra member is
   `C:\Windows\System32\conhost.exe`, created by the OS as the child
   process's console host (parent PID == worker), which inherits the
   Job membership we assigned to the worker, lives exactly as long
   as the worker's console, and exits shortly afterwards — racing
   W58's immediate post-wait query into `1` in all nine arms.
2. **Zero owned members is now proven, not assumed, on every capped
   path.** W59 workers are created `DETACHED_PROCESS` (no console,
   hence no conhost joins the Job: probe and every gated arm show
   Active==Total==1 during, observed PIDs == [worker] only), every
   capped policy (whole *and* stage limits) is launcher-owned via an
   inherited Job handle, and publication requires affirmative
   accounting-zero **and** an empty PID list in consecutive samples
   while the launcher's Job handle is still open. The single frozen
   prospective suite passes **620/620** (42 executions, 12.2 s):
   warm/cold normal, cap refusals, fault distinction, and the
   cleanup controls all end at zero final members, with no
   unobserved successes and no terminations outside the two
   designated controls.
3. **Cleanup failure cannot publish.** The worker writes only a
   staging PLY; the launcher moves it to the final destination
   solely after the clean-exit zero proof. A child that outlives
   the worker, a launcher timeout, and an injected query failure
   all demonstrably leave the pre-existing sentinel byte-identical
   (prospective controls, below).

## Diagnosis (pre-freeze; `tools/w59_probe.cpp`, logs in `W59-diag-20261212/logs/`)

Tight loop first: a minimal parent/sleeper reproduction of the W58
shape (suspended child → assign → 512 MiB limit → resume) printing
accounting + the actual PID list + `IsProcessInJob` at every stage.
It went red immediately (`during: active=2 total=2
pids=[child,20696]`), then each stage below removed one variable.

| hypothesis | prediction | result |
|---|---|---|
| H1 creator membership (W58 assumption) | launcher PID in list / `IsProcessInJob(launcher)==true`; residual PID == launcher | **Rejected.** Launcher in-job=false at every stage of every variant; launcher PID never listed. |
| H2 extra helper/descendant | a second real PID in the list while the child runs, alone after child exit | **Supported decisively.** Second PID identified by image+parent: `conhost.exe`, parent == child worker PID, exit code STILL_ACTIVE during, exiting immediately after. Behaviour reproduced in `base`, `quiet` (child does zero console I/O), `redirect` (std handles to a file) and `nolimit` variants — console allocation at process creation, not I/O or the cap, creates it. |
| H3 delayed accounting | residual clears with time with no real process behind it | **Partially the race, not the cause.** The residual is a real member (conhost) that exits on its own ~0–90 ms after the worker: immediate post-wait queries catch it (W58's 9/9), a bounded drain sees 1→0. Accounting itself never lies in the probe. |
| H4 parent-held handles keep a zombie | closing thread/process/extra duplicated handles changes the count | **Rejected.** Count unchanged across close-thread / close-process / close-extra stages while conhost lives; unchanged by an extra duplicated process handle held across exit. |
| Prevention: detached child | `DETACHED_PROCESS` ⇒ no console ⇒ no conhost ⇒ 1/1 during, 0 after | **Supported decisively.** Active==Total==1, PID list == [child] only, 0 immediately after wait — including with the 512 MiB limit set. This is the W59 worker creation mode. |

Sensitivity controls: the grandchild variant (spawner child creates
a sleeper grandchild and exits; grandchild's own conhost also
appears) reached Total=4 with PID list
`[grandchild, spawner-conhost(exiting), grandchild-conhost]` and —
after the spawner-conhost drains — `[grandchild, its conhost]`
until the grandchild's sleep ends: the PID list identifies real
outliving descendants exactly, which is what the W59 drain/terminate
path acts on. Insufficient-buffer behaviour was exercised directly:
a deliberately capacity-2 first call against 3 assigned processes
returned ok=false, gle=234 (ERROR_MORE_DATA), assigned=3, inList=2;
the growing query (double past reported need, bounded at 4096,
treating a truncated "success" with inList<assigned as insufficient
and retrying) then returned the complete list. `nosuspend` creation
showed the same conhost pattern, confirming creation flags, not
suspension timing, are the lever.

## Fix design (`tools/w59_*`)

Retained from W58 unchanged: stack precommit before any cap, demand
preflight (`baseline + lowerBound + 2 MiB reserve > limit` refuses
before payload allocation), SEH classification (hardware faults are
the distinct `W59_FAIL_HARDWARE_FAULT`, exit 11), stage-limit and
whole-cap formulas, mesh parity semantics and codes (renamed
`W59_*`), atomic staging write, sampler, determinism.

New in W59:

- **No console helper.** The launcher creates the worker
  `DETACHED_PROCESS | CREATE_SUSPENDED` with explicitly inherited
  std handles (pipes/files from the evaluator). No conhost is
  created for the worker, so during-membership is exactly the
  worker. (The worker must not allocate a console; doing so would
  recreate the helper and fail the singleton gate.)
- **Parent-owned Job for every capped path.** The launcher creates
  the Job for whole *and* stage policies, assigns the suspended
  worker, sets the initial limit before resume (whole: capBytes;
  stage: 8 GiB placeholder), and passes an inheritable duplicate
  handle in a `PROC_THREAD_ATTRIBUTE_HANDLE_LIST`. The worker
  adopts it only after `IsProcessInJob(self)` and an extended-limit
  query succeed, and adjusts limits at stage boundaries on that
  same object. A capped worker invoked directly refuses with
  `W59_FAIL_JOB_UNAVAILABLE` — no self-owned fallback path exists
  in the runner (the in-process self-assign in `JobCap::init` is
  retained only as a `w59_tests` seam). No limit sets
  `JOB_OBJECT_LIMIT_BREAKAWAY_OK`/`SILENT_BREAKAWAY_OK`, so
  descendants inherit membership and cannot escape.
- **Affirmative-zero drain.** After exit (real elapsed-timeout
  handling, tick-based), while the launcher's Job handle is open:
  initial snapshot, then a bounded drain (2 s grace, 7 s max,
  10 ms polls) requiring 3 consecutive samples with accounting
  ok ∧ Active==0 ∧ list ok ∧ assigned==0 ∧ empty. Any query
  failure is recorded and never counts toward zero. Members
  persisting past grace (or after a timeout) are terminated only
  if they are PIDs from this Job's own list, re-verified with
  `IsProcessInJob` on an opened handle, excluding 0/System/the
  launcher; termination marks the exit unclean.
- **Deferred publication.** Worker writes `--stage-out`; the
  launcher publishes (MoveFileEx staging→final) iff
  `decidePublication`: worker exit 0 ∧ not timed out ∧ clean exit
  verified ∧ final zero verified ∧ final queries ok ∧ no injected
  failure ∧ counters ok. Otherwise the launcher removes only its
  own staging file and returns 3 (9 on timeout); the final
  destination is never touched by the worker under launch.
- **Controls in the shipped binary** (evaluator-gated, see below):
  worker-spawned detached sleeper that deliberately outlives the
  worker (`--spawn-outlive-child-ms`), worker sleep for the
  launcher timeout (`--worker-sleep-ms`), injected invalid-handle
  query at the publication decision point
  (`--inject-query-failure`, launch-only, stripped from the worker
  command; the real drain afterwards only records cleanup truth).

## Dev results (pre-freeze)

- `w59_tests` 34/34 (three runs: dev binary ×2, frozen prospective
  binary ×1): all W58 checks retained plus Job query helpers
  (accounting/list on a live job, list grown from capacity 1,
  `IsProcessInJob` self/foreign, `adoptInherited` refusals,
  invalid-handle failures never pass), the `decidePublication`
  truth table, and the owned-termination PID guard.
- Dev evaluator (disjoint e1–e3, same 620-gate plan): 620/620
  twice (`dev-eval2`, `dev-eval3`, 11.6–11.7 s each). An earlier
  dev run scored 619/620 solely on a dev-only repo-path bug
  (`parents[2]` for the shallower `tools/w59_evaluate.py` layout),
  fixed before freezing; no prospective field was touched by it.
- Smokes before the dev suite: whole-ok (maxDuring=1, observed
  [worker], final 0/[], published), stage-extract refusal
  (launcher-owned, adopted, zero/clean, sentinel intact),
  outlive (sleeper detected/terminated, unpublished, exit 3),
  timeout (exit 9), query-failure (decision false, unpublished,
  exit 3), direct capped worker (refused, exit 10). One timing
  bug found in smoke (nominal 5 ms poll accumulation vs the
  ~15.6 ms Windows quantum made a 2 s timeout take ~6 s wall) was
  fixed to tick-elapsed before freezing.

## Prospective results (single frozen run, 620/620, 12.2 s)

Frozen in `PREREGISTRATION.md` (21 hashes verified by the evaluator
before launch: `checked=21 all match`; execution gate list exactly
matches the frozen plan). 42 executions, 12 published (per field:
none×2 + whole + warm-whole, hash-identical to unbounded).

| field | V / F | none = whole-512MiB hash | peak private (whole) | LB extract / orient (B) |
|---|---|---|---|---|
| u1 | 2714 / 5424 | identical | 9.98 MB | 975,044 / 585,840 |
| u2 | 5778 / 11552 | identical | 17.0 MB | 2,075,020 / 1,247,664 |
| u3 | 8010 / 16016 | identical | 25.0 MB | 2,876,308 / 1,729,776 |

All success arms: misoriented-after 0, non-manifold 0, stage limits
all 536,870,912 incl. serialize, parent peak == worker peak, no
temps/staging left, `jobActiveProcessesMaxDuring==1` with observed
PIDs == [workerPid] exactly (none arms: no Job, max 0). Forced arms
refuse by preflight at the exact baseline+delta limits (extract
extractedVertices=0; orient after actual extraction; serialize
write not attempted), exit 10, sehCode=0, sentinel intact.
Whole-low (u3 ×2, cap 20,318,208): `CAP_EXTRACT` preflight, peak
within cap. Observations (u2): extract+4MiB refuses by allocation
under the stage cap; orient+256KiB refuses by preflight — both
unpublished with sentinel intact (disjunction gate). Fault-inject
(u1): `W59_FAIL_HARDWARE_FAULT`, sehCode 3221225477, exit 11,
zero/clean, unpublished.

Cleanup/failure controls (the point of W59):

| control | expected behaviour | prospective outcome |
|---|---|---|
| outlive (u1) | worker OK + sleeper outlives → detect, terminate owned PID only, final zero, unpublished, exit 3 | maxDuring=2, observed [worker 23256, sleeper 38988]; initial [38988]; outlived==[38988], terminated==[38988]; final 0/[]; worker report `W59_OK` but `published=false`, sentinel intact, launcher exit 3 |
| timeout (u2) | worker sleeps 30 s, launcher timeout 2 s → terminate owned worker, final zero, unpublished, exit 9 | timedOut, terminated==[workerPid], final 0/[], no report (killed pre-report — observed failure, not success), published=false, wall 2.02 s |
| query failure (u1) | invalid-handle query at the decision point → decision zero false, unpublished, exit 3; real drain records cleanup truth | worker `W59_OK`; `jobZeroVerifiedFinal=false`, `jobFinalRealZeroAfterCleanup=true`, staging removed, sentinel intact, exit 3 |
| direct worker (u1) | capped worker without launcher → refused before load | exit 10, `W59_FAIL_JOB_UNAVAILABLE`, jobOwner none, adopted=false, sentinel intact |

Globals: zero unexpected hardware faults; zero final members on
all 35 capped launch arms (decision zero on all but the query-failure
control, whose real final is also 0/[]); no unobserved successes
(worker-ok-but-unpublished occurs only in the two designated
controls); terminations subset of owned PIDs on every arm (only
the two controls terminated anything, exactly their owned PIDs).
After the suite: no `w59_runner` processes remain.

## Commands and timings

Every shell command was wall-timed unless certainly sub-second.
Slowest single command: a parallel-safety rebuild pair at 14.70 s
(runner; tests 14.68 s measured concurrently). Prospective suite:
12.35 s wall (12.18 s internal). Dev evaluator runs 11.7–11.9 s.
Total timed shell ≈ 156 s (sum of reported `time` values, dominated
by 6 large compiler builds at 11–15 s and 4 evaluator suites).

```text
tools\w59_build_probe.bat            (2.5 s; probe variants detached/quiet/redirect/nolimit/nosuspend/grandchild)
tools\w59_build_runner.bat && tools\w59_build_tests.bat   (W59_BUILD=<diag>/build-*, then frozen: W59-prospective-20261212\build)
build\w59_tests.exe <workDir>        (34/34, three runs)
python tools/w59_evaluate.py --dev --out-root D:\ARCMesh\W59-diag-20261212\dev-eval2   (620/620, pre-freeze)
python tools/w59_evaluate.py         (THE single prospective run, u1-u3: preregistration ok, 620/620, exit 0)
```

Frozen hashes: `PREREGISTRATION.md` in the evidence root (21
entries: all W59 sources/build bats/evaluator, W56 adapter,
marching-cubes overlay, 8 geometry sources, both prospective
binaries; runner exe `9be351d2…`); outputs in `results/SHA256SUMS`
(LF, 125 entries, re-verified after the run; no CR bytes). The
prospective run must not be repeated into this root (the evaluator
refuses); any future change needs a new preregistration.

## Limitations (decisive)

- The inherited Job handle is held by the worker (same frozen
  binary, hash-verified); the enforcement claim is about this
  binary's paths plus the parent's independent queries — a
  deliberately modified worker is out of scope (it could raise its
  own limit; the parent proof would still catch its processes).
  Breakaway is denied by flags, and any descendant — however
  created — appears in the parent Job's PID list.
- The query-failure control injects an invalid handle at the exact
  decision point rather than inducing an OS query failure; the
  real-failure path is the same `ok==false` handling (unit-tested
  on invalid handles, and any real failure in the drain retries to
  the bound and fails closed — never a pass).
- Grace semantics: a member that exits naturally within the 2 s
  grace counts as clean exit if nothing was terminated. With
  detached workers the only known helper class is eliminated at
  creation (and would fail the singleton-during gate if it
  appeared while running); the grace exists for OS teardown lag.
- Detached workers have no console: their std handles must be
  explicit pipes/files (the evaluator's capture model). A future
  interactive-console use would need a fresh design + preregistration.
- Drain bounds are policy constants (2 s grace / 7 s max, 3
  consecutive affirmative samples, 10 ms polls) frozen here; a
  member that ignores TerminateProcess (e.g. in uninterruptible
  kernel wait) would end in drain-timeout failure — fail-closed,
  but loud. None occurred.
- Cap/preflight semantics and their conservatism are unchanged
  from W58 (see `w58_bounded_runner.md` limitations); W59 changes
  ownership/proof/publication only, plus field names. Mesh parity
  is against the in-run unbounded arm on the same fields.

## Decisive next step

Adopt the W59 runner as the bounded execution seam: every capped
path is parent-owned, zero owned members is affirmatively proven
(accounting **and** PID list, handle open) before publication, and
the W58 `afterWait=1` artefact is root-caused to conhost.exe and
eliminated by detached creation — any future reading of W58-era
launch logs should interpret that residual as the console helper,
not the creator. Remaining work is unchanged from W58 (actually
lowering peak demand), under a separate authorization; do not
enable by default on this evidence alone, and do not rerun the
frozen prospective suite.
