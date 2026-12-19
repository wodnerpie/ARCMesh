# Windows 11 native toolchain and bring-up

Primary references: [oneAPI 2026 toolkit requirements](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-toolkit/2026.html), [DPC++ release notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-dpcpp/2026.html), [DPC++ setup](https://intel.github.io/llvm/GetStartedGuide.html), [compiler documentation](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html).

## Installation and lockfile

Check existing installations first: a compatible Intel Arc Windows DCH driver, oneAPI DPC++/C++ compiler, Visual Studio 2022 Build Tools with Desktop development with C++, Windows SDK, CMake, and Ninja. Choose a oneAPI release compatible with the installed MSVC toolset and driver. The 2026 release notes are a starting point; keep a last-known-good combination and test updates before adopting them.

The owner authorizes installing development tools required by ARC Mesh, including oneAPI, compilers, and SDKs. Prefer vendor-supported isolated installs or portable distributions under the project's Git-ignored `.tools/` directory. Use an installer-managed location when project-local installation is unsupported, and record the version and activation steps. Prefer changing the build shell's environment over changing the machine-wide `PATH`. Driver and Windows system setting changes still require separate approval.

Use the x64 Visual Studio Developer Command Prompt and the environment setup script for the chosen oneAPI release. See the [root build instructions](../../README.md#build-on-windows) for the tested command sequence; installation paths and script names may differ.

The current build and GPU probe were verified on the configuration in [environment.lock.json](../../environment.lock.json).

Illustrative commands in **cmd.exe** (not a tested installation script):

```bat
where icx-cl
where icpx
where sycl-ls
sycl-ls
cmake --version
ninja --version
```

If the installed tools are missing from `PATH`, invoke the oneAPI setup script in the same `cmd.exe` session that will run the build. A child process started from PowerShell cannot change its parent's environment. Log `icx-cl --version`, `icpx --version` when available and `sycl-ls` output. Check Windows GPU driver, WDDM version, RAM and CPU, disk free space. Pin versions in `environment.lock.json` including exact DLL locations, compiler flags, dependency commit hashes, GPU PCI identity, OS build, driver and feature probe outputs.

## Installed toolkit inventory (read-only check, 2026-12-03)

Read-only directory/version inspection of `C:\Program Files (x86)\Intel\oneAPI`; no installs or environment changes. Status: **pinned** = verified in [environment.lock.json](../../environment.lock.json); **installed** = present on this host; **candidate** = present but not yet justified by measurement in this repo.

| Component | Installed versions | Status |
|---|---|---|
| DPC++/C++ compiler `icx-cl` | 2024.2, 2026.1 | **pinned** 2026.1.0 build 20260617; 2026.2 compiler improvements are not in the pinned 2026.1 |
| oneMKL (incl. `mkl_sycl_*` SYCL BLAS/DNN-adjacent libs) | 2024.2, 2026.1 (20260100) | pinned 2026.1; GPU paths candidate-only until per-op support is measured |
| oneDNN | 2024.2 (3.5.0), 2026.0 (3.11.2) | installed standalone; **not part of the 2026.1 unified kit on this host** (no `dnnl/2026.1`); T004-proven for audited shapes only |
| oneDPL | 2022.13, 2022.6 | installed; candidate for SYCL device-policy algorithms and host algorithms |
| Intel IPP | 2021.12, 2026.0 | installed; candidate for CPU image preprocessing |
| oneTBB | 2021.13, 2023.1 (tbb12) | installed; host threading |
| oneMath | — | not installed; do not assume |
| VTune Profiler | 2026.2.0 build 632324 | installed; Windows/Arc GPU metrics only where driver/toolkit support is verified, else SYCL events |
| Intel PTI / unitrace | PTI 1.0 | `pti_view-1.dll` present; no `unitrace.exe` found in this installation |
| Advisor | 2026.0.0 build 616522 | standalone since 2026.0 per the [official 2026 toolkit release notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-toolkit/2026.html); not required for the current gates |
| Debugger (GDB-oneapi) | 2024.2 | installed; debug aid only |
| ocloc | 2024.2, 2026.1 | pinned 2026.1; used for the T003 XMX disassembly evidence |
| dpcpp-ct | 2024.2 | installed; unused, code is native |
| 2026.1 unified kit metapackage | compiler, oneMKL, ocloc, deep-learning-essentials, oneapi-toolkit | pinned; note oneDNN/VTune/Advisor/PTI are separate installs on this host |

## GPU smoke check

From the configured `cmd.exe` prompt, build the `windows-relwithdebinfo` preset and run:

```bat
build\windows-relwithdebinfo-bf4\arcmesh.exe doctor
build\windows-relwithdebinfo-bf4\arcmesh.exe doctor --json > build\windows-relwithdebinfo-bf4\doctor.json
ctest --preset windows-relwithdebinfo -L gpu
```

`doctor` lists devices visible to SYCL and requires a unique Level Zero GPU with Intel PCI vendor/device ID `8086:56a0`, a PCI address, and at least 15 GiB of reported global memory to identify the 16 GiB SKU. The threshold allows for driver reservations; it is not an allocation budget. If more than one device matches, use `sycl-ls` and `ONEAPI_DEVICE_SELECTOR` to narrow visibility.

A successful probe exits `0`, reads `12345` back from device USM, and reports the kernel's event duration. Any selection or probe failure exits `1` and reports a status and error. In JSON, `selected_device` is a zero-based index into `devices` or `null` when selection failed. CTest also checks that exposing only OpenCL does not allow a fallback. The scalar probe establishes basic execution only; specialized hardware and long-run stability have separate checks below.

## Canonical optimized build directory (bf4)

The preset `binaryDir` `build\windows-relwithdebinfo` is **quarantined**: its cache carries present-but-empty `CMAKE_CXX_FLAGS_RELWITHDEBINFO` (blank-flags defect — unoptimized binaries), and the CMakeLists guard now fails closed on its reconfigure. Preserve it untouched for diagnosis; do not build or time from it. The `windows-relwithdebinfo` preset is repointed to the canonical optimized directory `build\windows-relwithdebinfo-bf4` (preset `binaryDir` override + pinned `/O2 /Ob1 /DNDEBUG` cache variables), so the default preset workflow lands on the verified directory; manual `-B` invocations must still name the bf4 dir explicitly (never the quarantined path):

```bat
cmake -S . -B build\windows-relwithdebinfo-bf4 -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER=icx-cl -DARCMESH_OPENCV_ROOT=E:/AI/ARCMesh/.tools/opencv-4.10.0
cmake --build build\windows-relwithdebinfo-bf4 --parallel 4
```

Verify the built directory with the build-provenance checker v2 (expect `OPTIMIZED`, representative preferred, `/O2 /Ob1 /DNDEBUG`) before quoting any timing from it.

## Gate matrix (save logs and output checksums)

1. Device enumerate, allocation, copy, scalar kernel, async exceptions, event timestamps; prove Level Zero backend and actual discrete GPU.
2. USM host/device/shared, pinned staging, allocation lifetime and cross-queue event dependencies.
3. `joint_matrix` supported combinations query + FP16/BF16 GEMM forward/backward vs CPU; verify matrix hardware use with supported profiler/instruction inspection. Build ordinary SYCL fallback.
4. ESIMD block load/store, gathers and SIMD reductions; compare regular kernel. [ESIMD reference](https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2025-2/explicit-simd-sycl-extension.html) documents Windows support.
5. oneDNN native C++ GPU stream, matmul, conv fwd/bwd-data/bwd-weights and supported datatypes/layouts. Treat unsupported primitives as planned replacements, not silent CPU fallbacks.
6. tiny-dpcpp-nn C++ build, no Python dependency in production binary, forward, weight and input gradient support, hash-grid gradient accumulation, numeric finite-difference tests, checkpoint restore. See the [native library audit](library_probes.md) for the pinned build, measured coverage and unsupported paths.
7. Optional Embree SYCL or D3D12/DXR ray visibility, verify feature level, runtime, memory and stability.
8. Large allocation stress with live budget and bounded chunks, repeated kernels for hours, cancellation, process restart, checksum verification. Never run one uninterruptible megakernel.

## Deployment

Build `RelWithDebInfo` for profiling and `Release` for final measurements; separate CPU reference library. Lock runtime DLLs and verify dependency resolution with `dumpbin /DEPENDENTS` and a clean test shell. Prefer a single SYCL context with shared queues and proper dependency handling. AOT compilation for Arc can be tested after confirming the supported `-Xs` / target syntax in the pinned compiler; retain SPIR-V/JIT development path. Use CTest and CMake presets, not hardcoded global paths.

Microsoft [TDR documentation](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery) matters: GPU recovery may invalidate every allocation and kernel state. Design restartable phases; do not disable TDR to hide a broken kernel.
