# Profiling, autotuning, and reliability

References: [oneAPI GPU optimization workflow](https://www.intel.com/content/www/us/en/developer/tools/oneapi/training/gpu-optimization-workflow.html), [GPU occupancy](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/thread-mapping-and-gpu-occupancy.html), [Intel PTI GPU](https://github.com/intel/pti-gpu), [Windows TDR](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery).

## Measure the real machine

1. Log driver/OS/toolkit/clock/power, temperature, actual memory budget, CPU and RAM. Keep desktop workload constant for repeatable experiments. Warm up JIT and library primitive caches, separate first-run time from steady state.
2. Synthetic microbenchmarks: H2D/D2H and device copy bandwidth, aligned/strided/gather latency, random hash throughput, FP16/BF16 GEMM at actual network shapes, sparse atomics, scans and launch overhead. Use device event profiling plus wall time (synchronization and transfers count). Report measured performance, not spec-based guesses.
3. Try Intel VTune GPU offload/hotspots if Windows driver/toolkit supports them; verify available metrics. PTI/unitrace platform support varies; use only supported Windows builds. Fall back to SYCL event profiling and instrumented counters. Windows Task Manager GPU engine views and DXGI can supplement but do not prove XMX/RT instructions. If hardware counter access is unavailable, label evidence accordingly.
4. Measure kernel correctness every time a tuning candidate changes. Use output checksums or error norms against reference, then speed. Capture numerical errors, memory and time jointly.

## Autotuning plan

Create a tuning cache keyed by device ID, driver, compiler, kernel hash, precision, shape bucket. Tune workgroup sizes (e.g. 64/128/256 if valid), supported subgroup sizes, XMX tile/padding, register vs local storage, cache tile size, ray batch, reduction strategy and fusion boundary. Hold out representative inputs; no tuning solely on toy GEMMs. Store raw measurements, p50/p95 and variance; reject unstable results. Tuning must not change quality parameters without separate evaluation.

For roofline analysis, plot achieved FLOP/s vs estimated measured memory bandwidth across kernels. Identify vector vs matrix paths separately. Use FP32 operations and matrix ops consistently, noting multiply-add counting convention. Measure whole-pipeline speedup: a 10× microkernel speedup is irrelevant if that stage is 1% of run time.

## Reliability as a performance feature

Keep dispatches short relative to TDR, bound iterations and memory, check cancellation between chunks. Long scene optimization runs in a worker process so a device reset can trigger clean process restart from a durable checkpoint. Log asynchronous errors, never continue using potentially invalid device pointers after `device lost`. Reproduce failures with smallest case, check allocation sizes and barriers, test last-known-good driver. Do not blindly disable watchdogs or overclock. See [recovery](../08_engineering/recovery.md).

## Energy and budget

If accessible, log board power/temperature and use wall-clock GPU hours as a reliable resource measure. Total training time = measured seconds per optimizer step × steps + validation/checkpoint overhead. Example: 0.5 s/step × 200k steps = 27.8 hours of compute; 2 s/step = 111.1 hours. These are scenarios, not measured A770 estimates. Do not promise model quality at a given step count. Report quality per GPU-hour and track plateau before scaling.
