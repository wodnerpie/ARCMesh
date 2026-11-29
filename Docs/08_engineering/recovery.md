# Windows reliability, checkpointing and long runs

Reference: [Microsoft TDR](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery), [DXGI budgets](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info). Long local training/reconstruction cannot assume a GPU device context survives indefinitely. The A770 may also drive the display.

## Worker model

Supervisor process owns job manifest, run directory, checkpoint index, heartbeat and resource limits. Worker owns the SYCL context and GPU allocations. Worker logs structured events and periodically writes durable checkpoint at safe stage/optimizer boundary. On async error or device loss, mark worker failed and stop use of device; terminate/relaunch clean process, verify device again, reload last validated checkpoint. Do not reuse stale USM pointers or events. Retry bounded times with reduced microbatch/tile and log driver/OS event; repeated failures stop for debugging, not endless restart. User cancellation checked between bounded work units and waits; allow safe checkpoint if possible.

## Checkpoint format and consistency

Global model: weights, masters, optimizer moments, successful step counter, dynamic loss scale, LR scheduler, RNG/sampler position, architecture/version, dataset split and preprocessing hashes, exact config/env/commit. Per-scene: calibrated camera versions, depth/fusion artifact refs, active brick hierarchy, parameter/optimizer mapping, appearance and refinement state, sampling state, schedule, accepted checkpoint metrics. Stage checkpoint after all GPU events complete and data copies verified. Write temp file, flush/close, checksum, atomic rename, update index atomically, keep previous N backups. Never mark incomplete write current. On resume validate file size/hash/version/data dependencies; recover previous if corruption. Disk free space and write failures are explicit errors. Checkpoint intervals based on acceptable lost work (initial proposal every 5–15 min or N steps, whichever safe); measure overhead.

## Memory and TDR resilience

Do not change TDR registry by default; split very long kernels, bound launch size and loop counts, avoid deadlocks/barrier divergence. Monitor live WDDM budget, allocation high water, OS paging and GPU errors. If budget drops, trim caches, spill cold state, shrink tile/microbatch without changing effective batch semantics. Don't retry a GPU reset inside the same context. Use an intentional simulated fault for tests rather than causing real GPU hang. For driver updates run smoke tests, gradient parity, stress and representative scene before changing lockfile; preserve previous installer/version info where allowed. Avoid aggressive overclock; thermal/power stability matters for multi-hour work.

## T005 GPU soak and restart

From the configured Windows build prompt, with `build` already present and `build\soak-1200` a new directory:

```bat
build\windows-relwithdebinfo\arcmesh.exe soak --run build\soak-1200 --steps 1200 --checkpoint-every 32
ctest --preset windows-relwithdebinfo -V -R arcmesh_gpu_soak_restart
```

Each step runs six short kernels with two resized device buffers. The whole readback is compared with an exact CPU reference before the step can enter a checkpoint. The `--steps` argument bounds the workload; add `--stop-after N` for a clean pause after at most N new steps. Resume in a fresh process with the same `--run` and `--steps`, plus `--resume`. The JSON result includes the recovered step, corruption count, digest, elapsed time and allocation counters. WDDM usage is sampled after each completed step, so the reported maximum is not an in-flight residency peak.

The worker takes an exclusive Windows file handle for the run. It alternates two 48-byte checkpoints containing the protocol, target, completed step, digest and checksum. A write is flushed with `FlushFileBuffers` and published by a same-directory `MoveFileExW` replacement; a replacement blocked by a transient antivirus or indexing scan is retried briefly. Windows rejects that replacement while another process has the destination open, even with delete sharing, so readers should check slot metadata instead of holding the checkpoint file open. Resume chooses the newest valid slot, falls back to the older slot if needed, ignores temporary files, and rejects incompatible or unrecoverable runs. The restart test waits until both slots contain completed work, terminates the active worker, corrupts its newest committed slot, and verifies that the resumed digest matches an uninterrupted run. It also checks the exclusive lock, wrong target, a completed run and a run with both checkpoints damaged.

The [recorded A770 soak](../../benchmarks/kernels/t005-a770-soak.json) completed 1,200 steps in 35.0 seconds with exact CPU parity, 20 MiB peak tracked device allocation, and zero tracked bytes after every step. Two clean runs took 34.1 and 35.0 seconds with the same digest; an earlier run that overlapped builds took 93.0 seconds, so treat the figure as an idle-machine baseline rather than a bound. Checkpoint and restart verification applies to process interruption on local NTFS. Sudden power loss, a real driver reset, multi-hour runs and reconstruction/training checkpoint contents need separate validation.

## Diagnostics checklist

Capture build/driver/OS identifiers, failing kernel name, shape and bounds, memory allocation ledger, last completed event/step, async exception text, Windows event logs (user permission), latest valid checkpoint and deterministic repro input. Reduce reproducer to smallest failing kernel; distinguish OOM, illegal access, unsupported subgroup/matrix tile, stale pointer, mismatch runtime DLL, watchdog and actual driver fault. No blanket recommendation to reinstall OS or disable watchdog. Ensure no NaN state silently checkpointed as accepted.

## T023 reconstruction pipeline and stage checkpoints (verified)

`arcmesh reconstruct` runs a declared graph of stages from a COLMAP model and its images to a textured GLB. Code: `src/app/pipeline.{h,cpp}` (the runner), `src/app/reconstruct.cpp` (the stage definitions), `src/app/surface_stage.{h,cpp}` (the surface work shared with `arcmesh texture`), `tests/app/pipeline_tests.cpp` (15 scenarios). Evidence: [`benchmarks/pipeline`](../../benchmarks/pipeline).

### Stages

`load-model`, one `depth-<id>` per view, `fuse`, `extract` (PLY), `atlas`, `bake`, `export` (GLB), `audit`. Each stage declares the artifacts it will write, writes them into the run directory, and appends one record to `manifest.json`; the manifest is written atomically after every stage, so a killed process loses at most the stage it was in. Durations live in the manifest and the CLI report only — an artifact never contains a clock, because a checksum that changes every run is not evidence.

### Resume, budget and failure

- A stage is skipped only when its recorded fingerprint matches the options it reads, its declared artifact list is unchanged, every artifact is still a file, and no dependency ran in this process. A skipped record keeps the duration it measured the first time.
- The budget is checked *before* a stage starts, against the cost a previous run of that stage recorded rather than an estimate. A refused stage is recorded as not started with the predicted cost and the remaining budget, a measured memory overrun stops the run after the stage that broke it, and every later stage names the refusal as its reason.
- Declaration order is execution order; a duplicate name, a dependency on an undeclared stage, a dependency declared after its dependant and a cycle are rejected before anything runs and before the run directory is created.
- A failed stage stops the run, keeps every artifact already written, and reports the stage, the reason and the next actionable step. An exception escaping a stage body is caught and reported as a defect rather than as a stage failure.

### Voxel sizing

A derived voxel size is measured against the allocator, not estimated: the rule (two source pixels at the mean depth of the range) is bracketed and bisected until the block count fits the ceiling, which defaults to 350,000 blocks — about 2 GiB at 6,144 bytes a block. A derived size that would exceed it is coarsened and reported in `voxel.json`, the CLI text and the JSON report; an explicit `--voxel` is honoured as given and never measured. The ceiling is part of the fuse stage fingerprint, so changing it re-fuses instead of resuming an old field.

### Measured, south building (views 124-128, 32 planes, 0.25 image scale, 2 cm voxels, atlas 1024, RelWithDebInfo)

| run | wall | stages |
|---|---|---|
| cold | **78 s** | 12/12 ran, 74.4 s inside the pipeline |
| resume, nothing changed | **3 s** | 12/12 skipped, no artifact rewritten |

Per stage, cold: `depth-124` 11.2 s, `depth-125` 13.7 s, `depth-126` 13.6 s, `depth-127` 13.1 s, `depth-128` 9.7 s, `fuse` 5.0 s, `extract` 0.5 s, `atlas` 3.4 s, `bake` 8.3 s, `export` 5.3 s, `audit` 0.0 s.

Artifacts are byte-identical across a cold run, a second cold run with a different binary and both resumes (13 of 13: `mesh.ply`, `model.glb`, `field.tsdf`, `texture.amtex`, `atlas.json`, `texture.json`, `audit.json`, `model.json`, `voxel.json` and five depth files). Geometry: 16,807 vertices, 17,318 triangles, 2,425 components, 10,638 boundary edges, 2 non-manifold edges, Euler characteristic 2,831, signed volume 0.4016 — an open shell, not a watertight solid, because five views see a facade.

### Geometry baseline

`--freeze PATH` writes a `arcmesh_geometry_baseline` record: the configuration, the mesh artifact's SHA-256 and size, vertex and triangle counts, the mesh audit, and a `comparability` block holding the model digest, every source image's SHA-256, the option set, the compiler and the build type. The rule is stated in the file: with equal comparability fields an equal mesh hash means unchanged geometry and a different one means changed geometry; with unequal fields the difference cannot be attributed. A baseline frozen from a resume is comparable with one frozen from a cold run at no extra cost, because the voxel plan is read from `voxel.json` rather than recomputed.

### Limits recorded by this task

- Resume is proven after a failure, after deleting artifacts and after a fingerprint change, and the per-stage manifest is written atomically, but a genuine kill mid-stage has not been exercised.
- The coarsening path is unit-tested against the real allocator with small ceilings; the south-building data does not trip the 350,000-block ceiling (its derived size needs 135,322 blocks), so the branch is not demonstrated end to end on real data.
- The memory budget is unit-tested for both the predicted and the measured case; real stages declare no byte estimates yet, so on a first run only the measured-overrun rule applies.
- The mesh is an open facade shell from five views at 32 planes: geometry quality is not evaluated here, and 4,665 of 17,318 triangles sample texels no view observed, which the exporter reports rather than inventing colour.
