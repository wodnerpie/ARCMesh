# Profiling, autotuning, and reliability

References: [oneAPI GPU optimization workflow](https://www.intel.com/content/www/us/en/developer/tools/oneapi/training/gpu-optimization-workflow.html), [GPU occupancy](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/thread-mapping-and-gpu-occupancy.html), [Intel PTI GPU](https://github.com/intel/pti-gpu), [Windows TDR](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery).

## Measure the real machine

1. Log driver/OS/toolkit/clock/power, temperature, actual memory budget, CPU and RAM. Keep desktop workload constant for repeatable experiments. Warm up JIT and library primitive caches, separate first-run time from steady state.
2. Synthetic microbenchmarks: H2D/D2H and device copy bandwidth, aligned/strided/gather latency, random hash throughput, FP16/BF16 GEMM at actual network shapes, sparse atomics, scans and launch overhead. Use device event profiling plus wall time (synchronization and transfers count). Report measured performance, not spec-based guesses.
3. Try Intel VTune GPU offload/hotspots if Windows driver/toolkit supports them; verify available metrics. PTI/unitrace platform support varies; use only supported Windows builds. Fall back to SYCL event profiling and instrumented counters. Windows Task Manager GPU engine views and DXGI can supplement but do not prove XMX/RT instructions. If hardware counter access is unavailable, label evidence accordingly.
4. Measure kernel correctness every time a tuning candidate changes. Use output checksums or error norms against reference, then speed. Capture numerical errors, memory and time jointly.

## T003 kernel suite and XMX evidence

From the configured Windows build prompt:

```bat
cmake --build --preset windows-relwithdebinfo
build\windows-relwithdebinfo\arcmesh.exe bench --suite gpu_kernels --json > build\gpu-kernels.json
ctest --preset windows-relwithdebinfo -R arcmesh_gpu_bench
powershell -NoProfile -File tools\verify-xmx.ps1
```

The suite checks nine cases against deterministic CPU results: 16 MiB H2D/D2H/D2D copies, integer reduction and inclusive scan with uneven sizes, scalar and 32-lane ESIMD transforms, and 256×256×128 GEMM with plain SYCL FP32 and FP16 XMX with FP32 accumulation. GEMM uses exactly representable inputs; this is a correctness probe, not a precision study. The report includes raw warmed samples, nearest-rank p50/p95 device and wall times, and tracked peak USM bytes. Wall time includes submission and completion wait for the measured commands; CPU setup and validation transfers are excluded. Scan device time spans all three dispatches. Reduction device time covers the event returned by SYCL, which may exclude internal passes; use its wall time for the whole submitted operation. Host copies use pageable memory.

On the verified A770 runtime the FP16 row reports separate fixed and maximum dimensions: `shape=[0,8,16]`, `max_shape=[8,0,0]` (M bounded, N and K fixed). The suite checks each dimension and the subgroup size before launching the 8×8×16 `joint_matrix` tile. The verifier runs the benchmark using a fresh persistent SYCL cache, extracts the actual Level Zero JIT binary for `BenchXmxGemm`, and uses `ocloc disasm` to check its instructions. It saves `results.json`, `xmx-evidence.json`, and the disassembly under a new `build/xmx-*` directory. The cache format is specific to the verified oneAPI version; the tool fails if it differs.

The [checked-in measurement](../../benchmarks/kernels/t003-a770-windows.json) recorded exact CPU parity for every case and 16 static `dpas.8x8` instructions in the XMX kernel. In that run the ESIMD transform's device p50 was 25.8 µs versus 46.3 µs for the scalar transform. XMX GEMM took 100.4 µs versus 33.3 µs for plain SYCL on this shape. This establishes the specialized path and a baseline for tuning.

## Autotuning plan

Create a tuning cache keyed by device ID, driver, compiler, kernel hash, precision, shape bucket. Tune workgroup sizes (e.g. 64/128/256 if valid), supported subgroup sizes, XMX tile/padding, register vs local storage, cache tile size, ray batch, reduction strategy and fusion boundary. Hold out representative inputs; no tuning solely on toy GEMMs. Store raw measurements, p50/p95 and variance; reject unstable results. Tuning must not change quality parameters without separate evaluation.

For roofline analysis, plot achieved FLOP/s vs estimated measured memory bandwidth across kernels. Identify vector vs matrix paths separately. Use FP32 operations and matrix ops consistently, noting multiply-add counting convention. Measure whole-pipeline speedup: a 10× microkernel speedup is irrelevant if that stage is 1% of run time.

## Reliability as a performance feature

Keep dispatches short relative to TDR, bound iterations and memory, check cancellation between chunks. Long scene optimization runs in a worker process so a device reset can trigger clean process restart from a durable checkpoint. Log asynchronous errors, never continue using potentially invalid device pointers after `device lost`. Reproduce failures with smallest case, check allocation sizes and barriers, test last-known-good driver. Do not blindly disable watchdogs or overclock. See [recovery](../08_engineering/recovery.md).

## Energy and budget

If accessible, log board power/temperature and use wall-clock GPU hours as a reliable resource measure. Total training time = measured seconds per optimizer step × steps + validation/checkpoint overhead. Example: 0.5 s/step × 200k steps = 27.8 hours of compute; 2 s/step = 111.1 hours. These are scenarios, not measured A770 estimates. Do not promise model quality at a given step count. Report quality per GPU-hour and track plateau before scaling.
