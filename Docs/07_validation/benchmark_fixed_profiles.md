# Fixed-stage benchmark profiles and real-command adapters

Status: offline contract qualification complete. Real execution remains
**disabled** and plan-only. Physical/release scoring is **blocked** for the
historical profile below; the current supervisor-bound profile carries an
independent truth gate. No real capture, held-out/quarantined content, GPU
launch, download or release claim is involved.

> **Current execution contract:** `tools/benchmark_profiles/cpu-native-supervisor-v1.json`
> binds the verified `arcmesh_supervisor_launch.exe` and the
> `arcmesh-supervisor-launch-v1` receipt. The older
> `cpu-native-monitored-v1.json` documented on this page is retained as a
> historical plan-only baseline and is **obsolete for future execution**. See
> [CPU baseline executor, independent surface gate and inert dress rehearsal](benchmark_execution_contracts.md)
> for the executor, truth scorer, supervisor binding and inert rehearsal
> evidence.
>
> The current profile's CPU align order is mapper -> image_undistorter ->
> model_converter (the text output directory is pre-created), and its mapper
> BA is explicitly CPU-only. A separate
> `cpu-synthetic-qualification-v1.json` profile plus the sealed synthetic
> qualification entry documents the positive installed CPU result; real
> execution remains plan-only and disabled.

## Purpose

The workflow's free-form `align_command`/`dense_command` fields are not a safe
way to describe a real COLMAP/OpenMVS or monitored-native run. This profile
adapter replaces them with a closed stage manifest:

- approved pinned tools (path + SHA-256);
- fixed CPU align and dense commands derived from the accepted CPU comparator;
- fixed monitored-native align/reconstruct commands derived from the accepted
  Windows Job/lease wrapper;
- a frozen camera evaluator and an optional comparator-agreement check;
- an ordered same-photo frame list;
- a strict receipt policy for the native supervisor;
- a plan for real profiles and a runnable spec for inert synthetic profiles.

The adapter never executes a real child and never claims an attempt. Real
profiles are `execution: plan-only`; the existing `benchmark_workflow.py` also
refuses real/GPU execution. A future separately admitted real capture and live
supervisor verification are required before enabling execution.

## Files

- `tools/benchmark_profile.py` — profile validation, plan/spec derivation,
  monitor receipt validation. CLI: `validate`, `plan`, `spec`, `check-receipt`.
- `tools/benchmark_profiles/cpu-native-monitored-v1.json` — accepted real
  profile, plan-only.
- `tools/camera_report.py` — camera-only evaluator. It reuses the camera math
  of the accepted development evaluator but reads only a published COLMAP text
  model, the frozen reference and the model receipt; no mesh, topology, truth
  or image is read. It binds intrinsics to each registered image through its
  `CAMERA_ID` and supports the exact model layouts of `src/colmap/model.cpp`:
  `SIMPLE_PINHOLE` (f, cx, cy), `PINHOLE` (fx, fy, cx, cy), `SIMPLE_RADIAL`
  (f, cx, cy, k1), `RADIAL` (f, cx, cy, k1, k2) and `OPENCV`
  (fx, fy, cx, cy, k1, k2, p1, p2). Blank `POINTS2D` rows are preserved as
  image records, and malformed or degenerate models/references are refused.
- `tools/pair_graph_reference_diagnostic.py` — evaluation-only diagnostic for
  `ARCMESH_PAIR_DUMP` verified edges: per-edge relative-pose agreement against
  a reference and connected-component analysis. Not used by inference.
- `tools/compare_object_meshes.py` — optional two-mesh agreement comparator
  (native mesh versus CPU mesh). It reads no truth mesh and is **not** a
  physical/release scorer.
- `tests/tools/test_benchmark_profile.py` — 14 focused tests, including
  adversarial profile/receipt contracts.
- `tests/tools/test_camera_report.py` — independent camera-report fixtures:
  RADIAL/PINHOLE/SIMPLE_*/OPENCV layouts, mixed cameras, blank observation
  rows, malformed/degenerate refusals and alignment-to-dense admission.
- `tests/tools/fixtures/monitor-receipt-good.json` — synthetic recorded-schema
  wrapper receipt fixture (no real monitor data).

## Real profile: fixed stages

The accepted CPU comparator (`dataset-admission-recovery-.../tools/run_cpu_comparator.py`)
and the accepted monitored launcher (`tools/monitored_a770.py` /
`run_desktop_probe.ps1`) were the sources. The profile splits the CPU pipeline
so the workflow can enforce camera admission **before** dense:

- `cpu_align`: COLMAP feature extraction, exhaustive matching, mapper,
  model conversion to `sparse-txt-1`, image undistortion;
- `cpu_dense`: InterfaceCOLMAP, DensifyPointCloud (level 2, max 2560, fuse 2),
  ReconstructMesh;
- `native_align`: `monitored_a770.py --workload Align --args "align ..."`;
- `native_dense`: `monitored_a770.py --workload Reconstruct --args "reconstruct ..."`;
- `camera_cpu` / `camera_native`: frozen `camera_report.py`;
- `comparison`: optional `compare_object_meshes.py` agreement, no truth.

Pinned tools (full hashes in the profile):

| Tool | Role |
|---|---|
| COLMAP 4.2.1 | CPU sparse alignment |
| OpenMVS 2.4.0 InterfaceCOLMAP/DensifyPointCloud/ReconstructMesh | CPU dense |
| `monitored_a770.py` + `run_desktop_probe.ps1` + `arcmesh.exe` | native supervised launch |
| `camera_report.py` | camera/frame evaluator |
| `compare_object_meshes.py` | optional cross-arm agreement |

The native commands intentionally contain `--device gpu`; they exist only in
the plan document. No GPU child is launched. The profile's CPU substeps are a
command manifest; a trusted fixed-stage executor with stage receipts is listed
as a live prerequisite before real execution.

## Native output, publication and receipts

The pinned native CLI requires its `--output` directory to not exist. The
wrapper creates its `--run-root` and `--log` parent before starting the child.
Therefore the monitor roots must be separate from the align output:

- align work/output: `{run}/native/align` (must not exist before the child);
- monitor run root: `{run}/native-align-monitor`;
- monitor stdout log: `{run}/native-align-monitor.log`;
- wrapper receipt: `{run}/native-align-monitor.receipt.json`
  (the wrapper writes `--log` with the suffix replaced by `.receipt.json`).

Align publishes a COLMAP text model at `{align}` and prints its JSON report to
stdout. The stdout is captured in the wrapper log. There is **no**
`{align}/reconstruction.json`; the profile does not pretend there is one.

The profile binds:

| Binding | Value |
|---|---|
| `native_align.artifact` | `{align}` (published model) |
| `native_align.publication` | wrapper stdout log |
| `native_align.publication_format` | `align-json-stdout` |
| `native_align.receipt` | wrapper receipt at the log suffix |
| `native_align.evaluation_receipt` | `{align}/points3D.txt` |
| `native_align.output_must_not_exist` | `{align}` |
| `camera_native --model` | `{align}` |
| `camera_native --receipt` | `{align}/points3D.txt` |

`native_dense` follows the same separation with its mesh as the evaluation
receipt. The validation refuses a profile whose `--run-root` or `--log` lives
under `{align}` or `{dense}`, whose declared receipt is not the log suffix,
whose publication is not the captured stdout log, or whose camera stage does
not evaluate the published model with its model receipt.

## Plan and synthetic spec

```bat
python tools\benchmark_profile.py validate --profile tools\benchmark_profiles\cpu-native-monitored-v1.json
python tools\benchmark_profile.py plan --profile tools\benchmark_profiles\cpu-native-monitored-v1.json ^
  --dataset omniobject3d --scene drum_001 --run-root <hypothetical> --input-root <hypothetical> ^
  --evaluation-root <hypothetical> --out <plan.json>
python tools\benchmark_profile.py spec --profile <synthetic-profile.json> ^
  --dataset synthetic --scene dev-object-001 --input-root <fixtures\input> ^
  --evaluation-root <fixtures\evaluation> --frames <fixtures\frames.json> ^
  --reference <fixtures\reference-cameras.json> --out <spec.json>
python tools\benchmark_profile.py check-receipt --profile <real-profile.json> ^
  --receipt <receipt.json> --workload align --input-root <input> --run-root <run>
```

The adapter rejects unknown placeholders, tool names, stage sides, frame
orders, image-name mismatches and unsanctioned workflow commands. It reports
missing pinned tools and missing live inputs rather than executing.

## Same-photo ordering and evaluator split

- `frames.json` is an ordered list; it must equal the reference
  `selected_frames` in order, and the input image names must equal the frame
  set. The adapter records the canonical frame hash. Both arms use the same
  frozen input root; the camera report's frame hash is the same reference list.
- Stages carry `side: inference` or `side: evaluation`. Inference commands may
  not use `{reference}`/`{truth}`/`{frames}`/`{camera_report}`; evaluation
  commands may not use `{input}`/`{config}`. The same rule is applied to the
  synthetic workflow commands.
- The synthetic workflow spec goes through the existing durable claim, both-arm
  camera admission and comparison gates. The real plan creates no claim.

## Native receipt validation

`check-receipt` accepts only the wrapper receipt schema
(`arcmesh-monitored-a770-v1`) as live qualification. The historical
reconstructed schema (`arcmesh-native-align-receipt-v1`) is accepted **only**
with `--diagnostic`, returns `qualified: false` and
`live_qualification: false`, and is never equivalent to a live supervisor
verification.

For the wrapper schema the validator requires all of:

- `decision: "admit"`;
- named lease acquired and released;
- phases `idle`, `load`, `recovery` in order;
- both `ui` and `graphics` probe lanes for every phase, exactly once;
- integer `samples >= 1`, zero timeouts/errors, finite coverage in `[0, 1]`,
  and `sufficient_coverage: true` for every lane;
- `owned_zero: true` and `owned_job_active_processes_after: 0` present;
- integer `timeout_seconds` matching the fixed supervisor timeout;
- `monitor_exit_code: 0` present and an integer;
- `timed_out: false` present;
- a worker record with integer `exit_code: 0`, `timed_out: false`, and a
  matching timeout when recorded;
- matching non-empty workload strings, and workload matching the requested
  native stage;
- worker/monitor arguments exactly equal to the fixed Windows `--args` string.

Missing, false, non-finite, malformed or unknown lane/phase data fails closed.
Arguments are compared byte-for-byte after the fixed command is rendered; no
whitespace normalization is applied inside or outside quotes, so Windows
arguments that differ are not treated as equal.

`validate_monitor_receipt` and `check-receipt` do **not** claim that the
process was owned by the Job Object before execution. The pinned wrapper's
order is `create job -> start process -> AssignProcessToJobObject`; ownership
is established after start. The receipt proves the observed post-exit state
(lease, probes, owned-zero), not pre-execution containment. That remains a live
verification/blocker.

## Optional comparator agreement, no truth

`compare_object_meshes.py` measures agreement between two meshes (native and
CPU) after one camera-centre fit. It does not read a truth/scanner mesh and
does not produce a physical accuracy or release score. The profile labels it:

- `role: optional_comparator_agreement`;
- `truth: none`;
- `scoring: blocked_no_independent_truth_scorer`.

The plan carries `release_status: blocked_no_independent_truth_scorer` and a
`physical_scoring` record for this historical profile. No frozen workflow gate
is changed. The current `cpu-native-supervisor-v1.json` binds the independent
truth-surface gate; this historical profile remains agreement-only.

## Inert acceptance and adversarial contracts

`tests/tools/test_benchmark_profile.py` creates a synthetic profile pointing at
`tests/tools/fake_benchmark_tool.py`, derives a workflow spec, and runs
freeze/plan/run/verify with an isolated claim store. It also checks:

- frame-order and input-frame refusal;
- evaluator/inference split refusal;
- pinned-tool hash mismatch;
- real profile plan-only, pinned tool status, native supervised commands and
  live-prerequisite reporting;
- real profile cannot produce an executable spec;
- monitor `--run-root`/`--log` cannot live inside `{align}` or `{dense}`;
- duplicate critical options (`--log`, `--output`, camera `--receipt`) are
  refused rather than resolved by first/last occurrence;
- receipt producer/consumer agreement: log suffix receipt, published model,
  native `--args` and camera model/receipt binding;
- maliciously incomplete/malformed receipts: missing or nonzero exits,
  missing owned-zero, missing/duplicate lanes, missing/false coverage,
  non-finite coverage, phase recurrence, unknown/duplicate stats, workload and
  byte-exact argument mismatches;
- reconstructed receipts are diagnostic only;
- `camera_report.py` against a synthetic COLMAP text model and reference.

Run:

```bat
python -m unittest tests.tools.test_benchmark_profile -v
```

The evidence root
`D:/ARCMesh/W2-reconstruction/benchmark-fixed-profiles-contract-20261208T180000Z/`
contains the inert acceptance, real profile plan, receipt checks, camera report
and test log.

## Exact live blockers

The real plan reports these; none is satisfied by an offline plan:

1. A separately admitted real capture: a sealed admission record for the
   target dataset/scene (the synthetic fixture is not an admission).
2. Staged real input/reference/truth and an ordered same-photo frames list.
3. A live monitored supervisor verification: the pinned
   `arcmesh_supervisor_launch.exe` on the target host with the named lease,
   idle/load/recovery phases, both probe lanes, owned Job Object zero, and
   matching arguments. A recorded or fixture receipt is not sufficient.
4. Explicit native execution enablement: the current workflow refuses GPU argv
   and real execution; real execution remains plan-only until the live
   supervisor qualification and a separately admitted capture exist.

`cpu-native-supervisor-v1.json` proves assigned-before-resume in the receipt
contract and the inert fixture rehearsal validates the exact receipt. The
fixed CPU executor and independent truth gate exist and are exercised on
fixtures; the remaining blockers above are deliberately not waived.

## Limits

- Real execution is disabled; this is an offline contract qualification, not a
  benchmark run or release claim.
- For this historical profile, physical/release scoring is blocked and the
  comparator is agreement-only. The current supervisor profile binds the
  independent truth gate; see
  [execution contracts](benchmark_execution_contracts.md).
- The pinned hashes are machine-specific and must match at execution time.
- The CPU substeps assume COLMAP's `sparse/0` output; a future executor should
  select the largest registered model as the accepted comparator did, and
  record that choice.
- The argv policy is not a sandbox; it is a closed-profile contract.
- No real/held-out data, GPU, network, install, delete, commit or push is used.
