# Windows reliability, checkpointing and long runs

Reference: [Microsoft TDR](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery), [DXGI budgets](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/ns-dxgi1_4-dxgi_query_video_memory_info). Long local training/reconstruction cannot assume a GPU device context survives indefinitely. The A770 may also drive the display.

## Worker model

Supervisor process owns job manifest, run directory, checkpoint index, heartbeat and resource limits. Worker owns the SYCL context and GPU allocations. Worker logs structured events and periodically writes durable checkpoint at safe stage/optimizer boundary. On async error or device loss, mark worker failed and stop use of device; terminate/relaunch clean process, verify device again, reload last validated checkpoint. Do not reuse stale USM pointers or events. Retry bounded times with reduced microbatch/tile and log driver/OS event; repeated failures stop for debugging, not endless restart. User cancellation checked between bounded work units and waits; allow safe checkpoint if possible.

## Checkpoint format and consistency

Global model: weights, masters, optimizer moments, successful step counter, dynamic loss scale, LR scheduler, RNG/sampler position, architecture/version, dataset split and preprocessing hashes, exact config/env/commit. Per-scene: calibrated camera versions, depth/fusion artifact refs, active brick hierarchy, parameter/optimizer mapping, appearance and refinement state, sampling state, schedule, accepted checkpoint metrics. Stage checkpoint after all GPU events complete and data copies verified. Write temp file, flush/close, checksum, atomic rename, update index atomically, keep previous N backups. Never mark incomplete write current. On resume validate file size/hash/version/data dependencies; recover previous if corruption. Disk free space and write failures are explicit errors. Checkpoint intervals based on acceptable lost work (initial proposal every 5–15 min or N steps, whichever safe); measure overhead.

## Memory and TDR resilience

Do not change TDR registry by default; split very long kernels, bound launch size and loop counts, avoid deadlocks/barrier divergence. Monitor live WDDM budget, allocation high water, OS paging and GPU errors. If budget drops, trim caches, spill cold state, shrink tile/microbatch without changing effective batch semantics. Don't retry a GPU reset inside the same context. Use an intentional simulated fault for tests rather than causing real GPU hang. For driver updates run smoke tests, gradient parity, stress and representative scene before changing lockfile; preserve previous installer/version info where allowed. Avoid aggressive overclock; thermal/power stability matters for multi-hour work.

## Diagnostics checklist

Capture build/driver/OS identifiers, failing kernel name, shape and bounds, memory allocation ledger, last completed event/step, async exception text, Windows event logs (user permission), latest valid checkpoint and deterministic repro input. Reduce reproducer to smallest failing kernel; distinguish OOM, illegal access, unsupported subgroup/matrix tile, stale pointer, mismatch runtime DLL, watchdog and actual driver fault. No blanket recommendation to reinstall OS or disable watchdog. Ensure no NaN state silently checkpointed as accepted.
