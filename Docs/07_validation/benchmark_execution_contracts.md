# CPU baseline executor, independent surface gate, and inert dress rehearsal

Status: implementation and inert acceptance complete. The installed CPU
COLMAP 4.2.1 + OpenMVS 2.4.0 sequence has one positive, predeclared synthetic
qualification with 24/24 camera registration and a nonempty dense mesh. Real
benchmark execution remains **disabled**. The CPU executor is closed to the
fixed profile's CPU stages; the native path binds the verified Windows
supervisor as a plan-only contract; physical scoring is an independent
truth-surface gate. The dress rehearsal runs the real adapters and receipts on
CPU fixtures only. No real capture, held-out/quarantined content, GPU workload,
live benchmark claim, download, install or delete is involved.

## Why this exists

The fixed profiles previously stopped at a command manifest:

- the CPU COLMAP/OpenMVS substeps had no executor and no per-stage receipts;
- the native path was bound to the historical `monitored_a770.py` wrapper,
  whose Job assignment happened after process start;
- the comparison stage was optional mesh agreement, because no independent
  truth scorer was bound;
- no single run exercised the CPU executor, native supervisor receipt and
  surface gate together.

This milestone closes those three gaps without enabling real execution.

## Files

- `tools/cpu_stage_executor.py` — closed CPU COLMAP/OpenMVS stage runner.
  CLI: `run --stage cpu_align|cpu_dense` (one explicit stage; no combined path).
- `tools/cpu_qualification.py` — the sole explicitly synthetic qualification
  entry that may run align and dense together.
- `tools/synthetic_cpu_fixture.py` — deterministic asymmetric-hull RGB fixture
  generator with a continuous bandlimited 3D albedo field.
- `tools/surface_score.py` — independent physical-truth surface scorer and
  frozen gate. CLI: `score`, `gate`, `self-check`.
- `tools/benchmark_compare.py` — evaluation-only two-arm truth gate used by
  the workflow comparison stage.
- `tools/native_supervisor_adapter.py` — inert supervisor-fixture adapter for
  the dress rehearsal. It has no monitor or real-execution mode.
- `tools/benchmark_dress_rehearsal.py` — inert end-to-end rehearsal.
- `tools/cpu_control_run.py` — fresh generated RGB control runner/report.
- `tools/benchmark_profiles/cpu-native-supervisor-v1.json` — current real
  profile; `cpu-native-monitored-v1.json` remains a historical plan-only
  baseline and is obsolete for future execution.
- `tools/benchmark_profiles/cpu-synthetic-qualification-v1.json` — the
  explicitly synthetic qualification profile (same CPU construction, correct
  pinhole prior and fixed synthetic BA).
- `tests/tools/test_cpu_stage_executor.py`, `tests/tools/test_surface_score.py`,
  `tests/tools/test_benchmark_supervisor_adapter.py`,
  `tests/tools/test_benchmark_dress_rehearsal.py` — focused tests.

## CPU executor contract

The executor is a closed runner, not a sandbox:

- `--stage` is required and must be exactly `cpu_align` or `cpu_dense`; there is
  no implicit combined stage and no default execution. A direct entry with no
  stage, or with `--stage all`, is refused before any child.
- `cpu_align` is the only ordinary single-stage entry. `cpu_dense` is refused
  unless a sealed `arcmesh-benchmark-dense-gate-v1` produced by the benchmark
  workflow is presented with `--gate-receipt`. The gate is single-use.
- the dense gate binds this exact attempt: claim file/key/attempt id, admission
  record, spec and lock, input tree and ordered frames, reference-camera file
  and frame names, **both** align trees and receipts, **both** camera reports
  and their gate metrics, the exact target dense output, the outer dense
  command and the fixed profile hash. The executor recomputes every identity
  and refuses before any dense child on a mismatch, replay or missing file.
- it loads a fixed profile and refuses unless every pinned tool hash matches
  before the first child;
- it derives each argv only from the profile's `cpu_align`/`cpu_dense`
  command arrays, the pinned tools and the fixed run/input/align/dense
  context; this tool adds no COLMAP/OpenMVS flags;
- it verifies the inference-side ordered frame list against the actual
  `images/` names before the first child;
- `prepare_dirs` creates the fixed output parents (COLMAP 4.2.1 refuses a
  mapper output directory that does not exist, and its `model_converter`
  aborts when the text output directory is absent);
- the optional `select` block chooses one deterministic COLMAP component
  (images desc, points desc, name asc; binary or text headers), writes the
  candidate/selection receipt, and rewrites only the declared model binding
  for later commands;
- one receipt per command records the exact argv, cwd, exit, timeout,
  duration, stdout/stderr hashes and log paths; a stage summary records the
  selected component, declared artifact hash, tree digest and full file
  inventory;
- a nonzero exit or timeout stops immediately and writes `failure.json`; no
  later command, retry, resume or deletion occurs; all prior receipts and
  outputs remain;
- the executor has no GPU, supervised or real-execution option.

The workflow owns the attempt claim, both camera gates, the pre-dense
revalidation and the dense-gate production. The real profile's CPU align order
is mapper -> image_undistorter -> model_converter (the raw mapper model cannot
be converted reliably; the verified comparator's order is used), and its BA is
explicitly CPU-only (`--Mapper.ba_use_gpu 0 --Mapper.ba_gpu_index -1`). The
COLMAP build itself reports `without GPU support`, its BA backend is CERES;
the pinned OpenMVS binaries have no CUDA/GPU option or imported CUDA DLLs.

## Explicit synthetic qualification entry

`cpu_qualification.py` is the only way to run both fixed CPU stages without a
workflow claim. It accepts only a sealed fixture manifest with
`kind: synthetic`, `real_execution_enabled: false`, a pinned generator, the
pinned qualification profile, identical camera gates and an unmodified input
tree. It runs align, applies the unchanged camera gates through the frozen
`camera_report.py`, writes a qualification gate after that handoff, runs
dense, verifies a nonempty PLY, and reports the independent truth score as
evaluation-only evidence. The truth/reference data are never given to the
executor.

The declared fixture is a deterministic asymmetric convex hull with a
continuous bandlimited 3D albedo field, rendered by exact camera-hull
intersection from 24 cameras over a 160-degree arc with overlapping baseline.
The fixture generator's ray grid uses image x/y order correctly; the earlier
generated control used a transposed grid and is retained only as a measured
negative. The qualification profile is a fixed copy of the CPU construction
with the correct pinhole prior and fixed synthetic intrinsics/BA; the real
profile remains plan-only and unchanged in execution policy.

Measured positive result (`D:/ARCMesh/W5-benchmark-qualification-20261208T173402Z/`):

- 24/24 registered; focal error 0%; principal-point error 0 px;
  centre RMS 1.125 mm; rotation p90 0.559 degrees;
- 5 align and 3 dense stage receipts; model/camera handoff normal;
- nonempty dense mesh 22,114 vertices / 44,192 triangles;
- evaluation-only truth score: F@5 0.833, precision 0.994, recall 0.717
  (the 160-degree arc intentionally observes only part of the truth surface).

## Independent surface scoring

`surface_score.py` reads one reconstructed mesh and an independent truth mesh.
It never reads the other arm's mesh. The only permitted alignment is one
positive-scale, orientation-preserving Sim(3) fitted on common registered
camera centres, applied to the reconstructed vertices after inference. A
camera-frame sanity check rejects gross name/pose mismatches instead of
silently scoring a wrong transform; it is not a quality gate.

Metrics are exact nearest-surface distances with explicit samples and seeds:

- accuracy: area-weighted reconstructed samples to the truth mesh; p90 in the
  truth frame's units;
- completeness: deterministic area-weighted truth-surface samples to the
  reconstructed mesh; recall@tau over the full sample count;
- F@tau: harmonic mean of the accuracy fraction within tau and recall@tau;
- samples beyond `--cap-mm` are censored: they stay in the denominator and
  count as failures, so a cap can never improve a score.

The frozen gate is:

| Gate | Rule |
|---|---|
| native F@5 | `native F@5 >= reference F@5` |
| native recall@5 | `>= 0.95` |
| native accuracy p90 | `<= 10 mm` |
| rows | both arms scored; a missing reference is not a native win |

These are release gates only when the truth, reference cameras and meshes are
the separately frozen real benchmark inputs. The scorer is verified on known
physical surfaces in `surface_self_check` (identical, translated with and
without the camera-only fit, incomplete, bad camera frame and comparator
independence) and in the unit tests.

`compare_object_meshes.py` remains an optional two-mesh agreement diagnostic.
It is separate from this gate and is never used as truth.

## Supervisor binding

The current profile binds:

- `arcmesh_supervisor_launch.exe` (pinned SHA-256);
- `run_desktop_probe.ps1` and the native build directory derived from the
  pinned `arcmesh.exe`;
- the named lease `Global\ARCMeshW4MonitoredJobLease`;
- the receipt schema `arcmesh-supervisor-launch-v1`.

`benchmark_profile.validate_supervisor_receipt` accepts a monitor receipt only
when all of the following hold:

- `decision == "pass"`, `test_seam == false` and
  `benchmark.real_execution_enabled == false`;
- lease acquired, released and released after owned zero, with the fixed lease
  name;
- `assigned_before_resume`, `is_process_in_job_before_resume` and
  `resume_thread_ok` are true;
- `owned_zero` is true and `active_processes_after == 0`;
- launch started, did not time out and exited zero;
- monitor parsed and ok, phases exactly `idle/load/recovery`, and both `ui`
  and `graphics` lanes present exactly once per phase with samples, zero
  timeouts/errors and sufficient coverage;
- the exact `-Workload`, `-<Workload>Args`, `-WorkerTimeoutSeconds`, `-File`
  and `-BuildDir` values match the fixed profile;
- the monitor script and build directory are the pinned tools.

Negative receipts are refused with distinct codes (`supervisor_refused`,
`supervisor_ownership_failed`, `supervisor_owned_nonzero`,
`supervisor_launch_failed`, `supervisor_lease_failed`,
`supervisor_monitor_failed`, `supervisor_lanes_failed`,
`supervisor_arguments_mismatch`, `supervisor_benchmark_enabled`,
`supervisor_test_seam`, ...). Fixture receipts are accepted only in
`mode="fixture"` for the inert rehearsal and are explicitly **not** a live
qualification. The historical reconstructed receipt schema remains diagnostic
only.

The real profile is still `execution: plan-only`. `benchmark_workflow.py`
continues to refuse real/GPU runs before a claim or child.

## Inert end-to-end dress rehearsal

`tools/benchmark_dress_rehearsal.py run --root <fresh D: directory>` runs:

- the happy path through freeze, plan, run and verify: the real supervisor
  fixture under the named lease, the real CPU executor on a pinned fixture
  profile, both camera reports, the independent truth gate, a sealed dense
  gate consumed exactly once, preserved per-stage and supervisor receipts, and
  exactly one attempt claim;
- dense-gate negatives: a resealed gate with a changed camera report hash is
  refused with no child, and the consumed gate is refused as replayed with no
  child or new dense call;
- restart refusal: same `--out` (`already_started`), fresh `--out`
  (`attempt_already_claimed`) and a re-frozen alias (`attempt_already_claimed`),
  with no new dense calls;
- a concurrent two-process claim race: one winner, one loser, one claim;
- admission bypass refusal: denied DTU scene, real label on a synthetic
  identity, alternate claim store for a real-like identity, and real run
  `real_execution_plan_only` with no claim in the authoritative store;
- zero-dense on either camera failure: CPU low registration, CPU permuted
  camera frame, native low registration and native permuted camera frame;
  each records `camera_admission_failed`, keeps the claim, writes no dense
  output/receipt and logs no dense call;
- supervisor negatives: assignment injection, resume injection, fixture fault,
  timeout, and tampered positive receipts (assignment, owned zero, benchmark,
  test seam, exit, lease, fixture, decision), plus recorded monitor receipts
  from the verified W4 evidence (positive and negative);
- the surface self-check on known physical surfaces.

The rehearsal writes `rehearsal-results.json`, `REPORT.md`, `SHA256SUMS.txt`
and the full preserved run trees. The checked-in test runs the same rehearsal
and requires all checks to pass.

## Earlier `arcmesh synth-capture` control (negative history)

`tools/cpu_control_run.py` generates a fresh non-held-out analytic RGB control
with `arcmesh synth-capture` and runs the fixed profile's installed CPU stages.
The truth surface and camera reference are built separately in the evaluation
root. The generated control's units are analytic (sphere radius 1), not a
physical-mm claim. A stage failure is reported with the exact stage, exit,
receipt and log; the executor stops and preserves the evidence.

On this host a fresh unit-sphere control (24 views at 512x512 in the recorded
evidence) fails honestly at `cpu_align`: COLMAP reports `Failed to create any
sparse model` / no good initial image pair. The executor reports exactly that
stage failure and does not start OpenMVS. This is a control-data
feature-matching limitation, not a hidden success and not a release claim. It
is retained as the measured negative that motivated the first-principles
qualification fixture above; it was not retried.

## Commands

```bat
python tools\benchmark_profile.py validate --profile tools\benchmark_profiles\cpu-native-supervisor-v1.json
python tools\benchmark_profile.py validate --profile tools\benchmark_profiles\cpu-synthetic-qualification-v1.json
python tools\synthetic_cpu_fixture.py generate --out D:\ARCMesh\W5-qualification-<fresh>\fixture ^
  --profile tools\benchmark_profiles\cpu-synthetic-qualification-v1.json
python tools\cpu_qualification.py run --fixture <fixture>\fixture\definition.json ^
  --root D:\ARCMesh\W5-qualification-<fresh>\qualification
python tools\surface_score.py self-check
python -m unittest discover -s tests\tools -p "test_*.py" -v
python tools\benchmark_dress_rehearsal.py run --root D:\ARCMesh\W5-benchmark-dress-<fresh>
python tools\cpu_control_run.py --root D:\ARCMesh\W5-cpu-control-<fresh>
```

## Limits

- Real execution is disabled; the real profile is plan-only and the workflow
  refuses real/GPU plus GPU argv. The synthetic qualification does not enable
  the real path.
- The dress rehearsal uses the supervisor's harmless CPU fixture. It validates
  the ownership, argument and receipt contract, not a live GPU compute
  qualification.
- The CPU executor stops at the first fault/timeout; it does not retry or
  resume. CPU child descendants are not independently Job-owned (the verified
  native supervisor is the ownership primitive).
- The synthetic qualification is one declared 160-degree arc; its truth score
  covers only the observed surface and is not a real/held-out release claim.
- The 60 mm censor and the 5 mm gate are meaningful only in the frozen truth
  frame; the earlier generated control is reported in analytic units.
- `compare_object_meshes.py` agreement is not a release score.
