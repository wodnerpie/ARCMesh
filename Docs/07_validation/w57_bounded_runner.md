# W57 bounded native CPU runner for the W56 candidate path (evaluation only)

Reusable bounded runner in `tools/w57_bounded/` (fresh files only;
prior W53/W54/W55/W56 code, docs, `AGENTS.md` and production untouched —
dependency hashes re-verified after the run, see PREREGISTRATION).
Build/evidence artifacts: `D:/ARCMesh/W57-bounded-20261212/`
(preregistration with frozen code/input/gate hashes and budgets, build
with all compiler cwd/OBJ/TEMP confined there, logs, results incl.
`SHA256SUMS`, LF, 64 entries). Inputs: only the two W52-allowlisted W29
synthetic development-positive TSDFs (ordinary-ring24,
thin-gap-small-part-32), hash-verified before any worker launch and
again inside the worker before decode, `minWeight 1.1`, read-only;
W53 candidate / W54 fixed PLYs as hash references; fresh synthetic
scalable fields (s1–s4) built in-worker. No reconstruction, parameter
changes, GPU, downloads, commits, pushes or deletions.

## Decision-relevant conclusion

1. **The whole W56 combined path now runs under a hard OS memory cap
   with graceful, stage-precise refusal — and byte-identical output when
   the budget suffices.** **95/95 frozen gates pass** on the single
   prospective run (14.1 s wall, exit 0; frozen in
   `PREREGISTRATION.md` before the run, no tuning/retries). On both
   retained fields the unbounded output, the 512 MiB whole-cap output,
   and the W54 fixed reference are byte-identical
   (ordinary `617cf2fa…`, thin-gap `abdf296e…`); natural
   preorientation defects reproduce exactly (misoriented **110 / 183**,
   flips **64 / 104**, zero after), with boundary sets, float vertex
   blocks, headers, unoriented multisets, vertex/edge component size
   multisets, pinches (6 / 33), largest faces (27849/27838,
   137773/137633) and the separated piece (rank-2 vertex faces 72 /
   3266) exactly preserved. No deviations to diagnose.
2. **Forced low budgets refuse at the intended stage, never touching
   the destination.** Extract-stage cap (+4 MiB over post-load live
   set): `W57_FAIL_MEMORY_CAP_EXTRACT` on both retained fields and on
   synthetic s2. Orient-stage cap (+256 KiB): `W57_FAIL_MEMORY_CAP_ORIENT`
   on both retained fields and s2. Whole-path 24 MiB absolute on s4:
   `W57_FAIL_MEMORY_CAP_EXTRACT`. Every refusal: exit 10, sentinel
   byte-identical, no `.w57tmp`, child reaped (no leaked job member),
   stage/limit/peak telemetry in the report. One honest wrinkle:
   exhausting the cap inside the orientation stage intermittently
   hardware-faults on this toolchain (contained by the worker's SEH
   shield as 0xC00000FD, recorded `sehCode`; ordinary retained +
   synthetic s2 orient arms; thin-gap orient refused via clean
   `bad_alloc`). Containment is graceful either way; the fault is a
   toolchain allocation-failure path, not a silent pass.
3. **Containment is not an algorithmic memory reduction (measured).**
   Peak private/commit (PeakPagefileUsage; parent-side == sampler-side
   on every arm): ordinary 26.5 MB private / 29.0 MB working set,
   thin-gap 125.4 MB / 118.9 MB — identical bounded vs unbounded
   (deliberate: same allocator behaviour, OS-enforced ceiling). The
   extract stage dominates the peak (thin-gap stage peak 125.4 MB —
   the inherited W53 deferred-loop retention, unchanged by design
   here); orient-stage current-private peaks are 81–88 MB; headroom
   under the 512 MiB normal budget: ordinary 510,402,560 B, thin-gap
   411,475,968 B. Synthetic scale series peaks grow 6.0 / 11.1 / 19.5 /
   41.0 MB private (s1–s4) with bounded==unbounded bytes at every scale.

## Frozen method

- `w57_runner.exe` (worker + launcher in one binary):
  worker stages load -> extract -> validate -> orient -> serialize over
  the unchanged W56 seam (`w56::validateBlocks`,
  `w56::validateGeometrySerialized`, `w56::orientInMemory`, same config
  checks/codes). A self-assigned Job Object
  (`JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_MEMORY`)
  enforces per-stage limits; failure paths allocate nothing (fixed
  exception buffers, messages formatted only after the limit is raised
  for reporting); the combine/write calls sit behind an SEH shield so a
  hardware fault under an exhausted cap becomes the same stage refusal
  instead of process death. Sampler thread records per-stage
  private/working-set peaks; child process-lifetime peaks and
  parent-side peaks are both reported. Relative caps snapshot live
  private after `_heapmin` (free-list pages otherwise mask the limit).
- Hash discipline: evaluator verifies field + W53/W54 reference
  SHA-256 before launching anything (exit 4 untouched on mismatch);
  worker re-verifies the field hash over its single read before decode.
- Atomic publication as in W56 (validate -> sibling `.w57tmp` ->
  `MoveFileExW`); nothing is deleted anywhere — a mid-write failure
  would leave its temp as evidence (none occurred prospectively).
- Budgets frozen pre-run: whole-ok 512 MiB, whole-low 24 MiB,
  extract delta 4 MiB, orient delta 256 KiB (see PREREGISTRATION for
  full hashes, gate list and commands).

## Evidence

### Dev tests (pre-freeze, `w57_tests.exe`, 22/22 PASS)

SHA-256 known-answer vectors; Job Object create/assign/limit/raise
(a 512 MiB allocation under a tiny cap throws, caught; succeeds after
raise); sampler peaks; forced extract (+4 MiB) and orient (+256 KiB)
cap refusals in-process; generous-cap parity vs unbounded and vs
`w56::combine`; preserved W56 codes (geometry zero-area, invalid
config, orient preflight budget); bounded atomic-write sentinel
behaviour; determinism. Synthetic CLI arms (s1–s4, s2 forced) and a
synthetic AMTS `--field` file (hash refusal + decode + whole-cap
parity) were verified in dev before the freeze; no retained field was
extracted before the freeze.

### Prospective evaluation (single frozen run, 95/95, 14.112 s)

| field | arm | V | F | misB | flips | peak priv / WS (MB) | outcome |
|---|---|---:|---:|---:|---:|---|---|
| ordinary | none | 14795 | 28246 | 110 | 64 | 26.5 / 29.0 | = W54 fixed hash |
| ordinary | whole 512 MiB | 14795 | 28246 | 110 | 64 | 26.5 / 29.1 | byte-parity, headroom 510.4 MB |
| ordinary | extract +4 MiB | — | — | — | — | 16.2 / 17.9 | CAP_EXTRACT, sentinel intact |
| ordinary | orient +256 KiB | — | — | — | — | 26.5 / 29.1 | CAP_ORIENT (SEH-contained) |
| thin-gap | none | 75959 | 142583 | 183 | 104 | 125.4 / 118.9 | = W54 fixed hash |
| thin-gap | whole 512 MiB | 75959 | 142583 | 183 | 104 | 125.4 / 118.9 | byte-parity, headroom 411.5 MB |
| thin-gap | extract +4 MiB | — | — | — | — | 57.1 / 60.2 | CAP_EXTRACT, sentinel intact |
| thin-gap | orient +256 KiB | — | — | — | — | 125.3 / 118.9 | CAP_ORIENT (bad_alloc), misB 183 recorded |

Independent Python audit (`w57_audit.py`, exact integer zero-area) of
every prospective PLY plus both W53 candidate references: 0
non-manifold/duplicates/repeated/degenerate/misoriented after
orientation on both fields; boundary counts 1400 / 9851 with sets,
vertex bytes and headers identical to the W53 candidates; directed
diff vs candidate exactly 64 / 104 (the flips); components 39/45 and
199/230, pinches 6 / 33, largest 27849/27838 and 137773/137633,
rank-2 72 / 3266 (separated piece preserved, not merged/deleted).

Synthetic scales (none vs whole-512 MiB byte-parity at every scale,
clean audits): s1 2292 V / 4580 F (peak 6.0 MB), s2 4052/8100
(11.1 MB), s3 7532/15060 (19.5 MB), s4 14166/28328 (41.0 MB).
Synthetic forced: s2 extract/orient refusals and s4 whole-24 MiB
refusal (CAP_EXTRACT), all sentinel-safe, no temps, no leaked
processes (parent-verified reaped PID on every launch).

## Gates disposition

**95/95 frozen gates pass** (`results/w57_evaluation.json`,
SHA-256 `5e1152b2f20e9a92203477068adcad7dc91c7856d0c32980fcba17bab879e2d3`):
3 global, 70 retained-field (35 x 2), 16 synthetic-scale, 6
synthetic-forced. No W29/W53/W54/W55/W56 gate was modified; no release
qualification is claimed.

## Limitations

- The cap contains; it does not shrink the working set. Thin-gap peak
  private (125 MB) is dominated by extraction (W53 deferred loops) and
  is identical bounded vs unbounded — streaming loop records remains
  the production memory-reduction item from W53.
- Orientation-stage exhaustion intermittently hardware-faults
  (0xC00000FD) inside STL allocation paths on this toolchain; the SEH
  shield converts it to the stage refusal, but in SEH-contained arms
  the in-flight `BoundedResult` (extract counts, mis-before) is lost —
  sampler/telemetry struct data (stage, limit, peaks) survives and is
  reported. Root-causing the fault inside the solver/validator under
  exhausted commit remains open; it never escapes the worker.
- `stageLimits[serialize]` is reported null (the snapshot is taken in
  combine stages only; the job limit in effect during serialization is
  the stage's prevailing limit — sampler stage peaks for serialize are
  recorded). Cosmetic telemetry gap, gated peaks unaffected.
- Relative-cap baselines are live-set snapshots after `_heapmin`;
  absolute whole-path caps are the portable contract. The +256 KiB
  orient delta is calibrated to fail deterministically with the shield
  as backstop, not as a sizing recommendation.
- Peak private is `PeakPagefileUsage` (no PeakPrivateUsage field
  exists); sampler `PrivateUsage` agrees with the parent on every arm.
- Signed volume of open meshes not interpreted (W52–W56 caveat).

## Commands and timings

Every shell command was wall-timed; total timed shell ≈ 190 s
(includes dev iterations). Slowest single command: the prospective
evaluation, 14.112 s (tied with the longest compiler builds,
≈13–14 s each; runner/tests built repeatedly during dev, all objects
under `D:/ARCMesh/W57-bounded-20261212/build/`). Dev tests 0.48–0.52 s
per run; synthetic CLI dev arms ≤0.5 s each. Exact commands:

```text
tools\w57_bounded\build_runner.bat && tools\w57_bounded\build_tests.bat
build\w57_tests.exe <build>\devtests\<dir>
python tools/w57_bounded/w57_evaluate.py    (THE single prospective run)
build\w57_runner.exe launch --name <arm> ... (called by the evaluator)
```

Frozen hashes: `PREREGISTRATION.md` in the evidence directory (all
W57 sources, W56/W54/W53-overlay/analytic dependencies, both
binaries); outputs in `results/SHA256SUMS` (LF, 64 entries).
Runner exe `fc6ca993…` (matches preregistration); dependency hashes
re-verified unchanged after the run.

## Decisive next step

The bounded runner is proven as containment infrastructure: whole-path
hard cap, stage-precise graceful refusal with destination safety,
byte/peak parity when the budget suffices, on both retained fields and
a fresh scale series. Do not enable by default on this evidence alone.
In a separate authorised workstream: (1) adopt the runner as the
opt-in execution seam with an explicit per-deployment budget (512 MiB
here is a test budget, not a recommendation), (2) root-cause the
0xC00000FD under exhausted commit inside the orientation allocation
paths so the SEH shield becomes dead code rather than load-bearing,
and (3) carry the W53 streaming reduction (records only for
non-perfect/conflict-adjacent loops) as the actual peak-memory fix —
the cap proves the ceiling; streaming is what lowers the peak under it.
