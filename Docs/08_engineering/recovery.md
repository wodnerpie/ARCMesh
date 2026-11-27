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
