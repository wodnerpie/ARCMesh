# Profiling, autotuning, and reliability

References: [oneAPI GPU optimization workflow](https://www.intel.com/content/www/us/en/developer/tools/oneapi/training/gpu-optimization-workflow.html), [GPU occupancy](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/thread-mapping-and-gpu-occupancy.html), [Intel PTI GPU](https://github.com/intel/pti-gpu), [Windows TDR](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery).

## Measure the real machine

1. Log driver/OS/toolkit/clock/power, temperature, actual memory budget, CPU and RAM. Keep desktop workload constant for repeatable experiments. Warm up JIT and library primitive caches, separate first-run time from steady state.
2. Synthetic microbenchmarks: H2D/D2H and device copy bandwidth, aligned/strided/gather latency, random hash throughput, FP16/BF16 GEMM at actual network shapes, sparse atomics, scans and launch overhead. Use device event profiling plus wall time (synchronization and transfers count). Report measured performance, not spec-based guesses.
3. Use SYCL event profiling and instrumented counters as the baseline. VTune **2026.2.0 build 632324** is installed; `vtune -help collect` lists `xpu-offload` and `gpu-hotspots`. Start with a bounded `xpu-offload` trace to check which data this Windows driver exposes before relying on GPU hardware counters. The installed PTI 1.0 package contains a View DLL; no `unitrace.exe` was found in that package. Task Manager and DXGI can supplement the trace but do not prove XMX/RT instructions. T036 residency requires transfer accounting as well as profiling and both desktop probes.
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

The T036 convolution smoke confirmed that VTune `xpu-offload` can
attribute Level Zero kernels on this Windows/A770 driver. Its `summary`
report separated the 24 convolution launches from 16 device reorders.
Keep end-to-end wall time, host submission, and device events separate:
an event returned by oneDNN may time a completion marker instead of the
library's internal kernels. See the [T036 evidence](../04_learning/native_training.md#t036-gpu-residency-prerequisite-open).

Create a tuning cache keyed by device ID, driver, compiler, kernel hash, precision, shape bucket. Tune workgroup sizes (e.g. 64/128/256 if valid), supported subgroup sizes, XMX tile/padding, register vs local storage, cache tile size, ray batch, reduction strategy and fusion boundary. Hold out representative inputs; no tuning solely on toy GEMMs. Store raw measurements, p50/p95 and variance; reject unstable results. Tuning must not change quality parameters without separate evaluation.

For roofline analysis, plot achieved FLOP/s vs estimated measured memory bandwidth across kernels. Identify vector vs matrix paths separately. Use FP32 operations and matrix ops consistently, noting multiply-add counting convention. Measure whole-pipeline speedup: a 10× microkernel speedup is irrelevant if that stage is 1% of run time.

## Reliability as a performance feature

Keep dispatches short relative to TDR, bound iterations and memory, check cancellation between chunks. Long scene optimization runs in a worker process so a device reset can trigger clean process restart from a durable checkpoint. Log asynchronous errors, never continue using potentially invalid device pointers after `device lost`. Reproduce failures with smallest case, check allocation sizes and barriers, test last-known-good driver. Do not blindly disable watchdogs or overclock. See [recovery](../08_engineering/recovery.md).

### Desktop responsiveness on the shared A770

From the interactive Windows desktop, in the [configured native Windows shell](windows_toolchain.md), build the opt-in probe and one workload. Run one workload at a time:

```bat
cmake --build --preset windows-relwithdebinfo --target arcmesh_desktop_probe arcmesh_gpu_patchmatch_tests
powershell -NoProfile -NonInteractive -File tools\run_desktop_probe.ps1 -SelfTest
powershell -NoProfile -NonInteractive -File tools\run_desktop_probe.ps1

cmake --build --preset windows-debug --target arcmesh_desktop_probe arcmesh_gpu_sweep_tests
powershell -NoProfile -NonInteractive -File tools\run_desktop_probe.ps1 -BuildDir build\windows-debug -Workload Sweep -HighResOnly -WorkerTimeoutSeconds 45
```

The runner records a five-second idle window, the lifetime of the workload (60-second limit by default), and two seconds of recovery. The workload and both probe lanes run together. Each has its own log in a new `runs/desktop-probe-*` directory. `samples.csv` records raw QPC ticks before and after each operation; `summary.json` gives the phase boundaries, executable hashes, worst completed latency, successful round trips above 50/200 ms, and timeout counts. A sample belongs to the phase that issued it. The `-NoWorkload` option verifies both lanes without a workload. The positive control makes a hidden window owned by the probe deliberately slow and checks that the same message sampler detects the timeout.

- **Taskbar:** `WM_NULL` round trip to `Shell_TrayWnd`, bounded at 200 ms. No desktop input is injected. A timeout is direct evidence that this window did not service the message within the bound; the probe does not measure keyboard or pointer latency.
- **Graphics:** a paced 1080p D3D11 texture copy and completion query on the A770. This measures GPU queue progress, not displayed frames, DWM timing or remote encoder latency. The lane stops on an outstanding query timeout so it cannot pile up work.
- **Coverage:** the lanes sample independently about every 100 ms. Host wake delay is recorded separately. Missing or sparse coverage makes a negative result inconclusive. Report timeouts even when the rest of that lane is missing; a green test executable is not a desktop responsiveness pass.
- **Sweep isolation:** `-HighResOnly` selects the 2048×1536, 96-plane sweep test. `workload.log.stderr.txt` contains `sweep_begin_qpc` and `sweep_end_qpc` on the same clock, after the fixture images are rendered on the CPU. This separates the actual sweep from the process lifetime.

With low priority already enabled, the Debug sweep caused 51 taskbar timeouts in the full test and 46 in a single isolated sweep. The positive yield was sleeping with another dispatch still queued. Draining the entire batch before the same yield eliminated taskbar and graphics timeouts in both retests. The isolated sweep took 18.60 s instead of 16.05 s, with the same valid pixel count and 204 MiB peak tracked device memory. The full test still passed, although two graphics round trips exceeded 50 ms. See the [paired measurements](../../benchmarks/kernels/desktop-pacing-windows.json) for sample counts, scope and limits. Use the probe again when evaluating sustained GPU work; these short tests do not cover remote display or training.

Desktop responsiveness is a long-run verification and worker-stop rule, not a shipped scheduling dependency: for each quality mode whose job outlives the probe window, the same two lanes run alongside it, and the owned worker is stopped when either lane times out or either lane loses coverage, instead of continuing unattended. The existing probe bounds (200 ms taskbar round trip, 50/200 ms reporting bands) are measurement definitions, not a new product latency target, and a decision uses the measured distribution together with the job's own progress and completion. Desktop protections (watchdog, driver settings, priority behaviour) stay enabled, and remote streaming is not an accepted substitute for local responsiveness.

## Energy and budget

If accessible, log board power/temperature and use wall-clock GPU hours as a reliable resource measure. Total training time = measured seconds per optimizer step × steps + validation/checkpoint overhead. Example: 0.5 s/step × 200k steps = 27.8 hours of compute; 2 s/step = 111.1 hours. These are scenarios, not measured A770 estimates. Do not promise model quality at a given step count. Report quality per GPU-hour and track plateau before scaling.
