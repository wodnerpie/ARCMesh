# Windows 11 native toolchain and bring-up

Primary references: [oneAPI 2026 toolkit requirements](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-toolkit/2026.html), [DPC++ release notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-dpcpp/2026.html), [DPC++ setup](https://intel.github.io/llvm/GetStartedGuide.html), [compiler documentation](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html).

## Installation and lockfile

Install a compatible Intel Arc Windows DCH driver and oneAPI DPC++/C++ compiler, then Visual Studio 2022 Build Tools with Desktop development with C++, Windows SDK, CMake and Ninja. Choose a oneAPI release supported by the installed compiler/MSVC/driver. The 2026 release notes are a starting point, not a claim that the latest driver is best for this board. Keep a last-known-good tuple; test updates before adopting. Use native x64 Developer Command Prompt and Intel environment setup script (actual install path/version can differ).

Illustrative commands in **cmd.exe** (not a tested installation script):

```bat
where icx-cl
where icpx
where sycl-ls
sycl-ls
cmake --version
ninja --version
```

If tools are absent, open Intel oneAPI command prompt or invoke the installed `setvars.bat` / version-specific environment setup in that same cmd session. Calling a batch script from an unrelated PowerShell process will not necessarily persist its environment. Log `icx-cl --version`, `icpx --version` when available and `sycl-ls` output. Check Windows GPU driver, WDDM version, RAM and CPU, disk free space. Pin versions in `environment.lock.json` including exact DLL locations, compiler flags, dependency commit hashes, GPU PCI identity, OS build, driver and feature probe outputs.

## Minimal compile experiment

Use the Windows compiler frontend available in the chosen toolkit. For example `icx-cl /EHsc /std:c++20 -fsycl probe.cpp /Fe:probe.exe` from the configured prompt; or `icpx -fsycl -std=c++20 probe.cpp -o probe.exe` if installed. Exact spelling and link flags must be confirmed by local `--help`; do not commit a build preset until it works. Avoid mixing MSVC debug/release CRTs or SYCL runtime DLLs from different toolkits.

```cpp
#include <sycl/sycl.hpp>
#include <iostream>
#include <stdexcept>
int main() {
  for (const auto& p : sycl::platform::get_platforms()) {
    for (const auto& d : p.get_devices()) {
      std::cout << p.get_info<sycl::info::platform::name>() << " | "
                << d.get_info<sycl::info::device::name>() << " | "
                << d.get_info<sycl::info::device::global_mem_size>() << '\n';
    }
  }
  // Probe only: constrain ONEAPI_DEVICE_SELECTOR=level_zero:gpu externally,
  // and verify the selected device is the A770, not an iGPU.
  sycl::queue q(sycl::gpu_selector_v,
    [](sycl::exception_list l) { for (auto e:l) std::rethrow_exception(e); },
    sycl::property::queue::enable_profiling{});
  std::cout << q.get_device().get_info<sycl::info::device::name>() << '\n';
  int* x=sycl::malloc_device<int>(1,q);
  if (!x) throw std::runtime_error("allocation failed");
  auto k=q.single_task([=]{ *x=12345; });
  int out=0;
  q.submit([&](sycl::handler& h){h.depends_on(k); h.memcpy(&out,x,sizeof(out));}).wait_and_throw();
  sycl::free(x,q);
  return out==12345?0:1;
}
```

Production selector must explicitly match device identity and backend, not just `gpu_selector_v`. `ONEAPI_DEVICE_SELECTOR=level_zero:gpu` is useful to isolate the backend but may select multiple Intel GPUs. Use `sycl-ls` and device IDs to make the filter specific. A successful scalar test does not prove XMX, ESIMD, RT, graph capture, or oneDNN backward support.

## Gate matrix (save logs and output checksums)

1. Device enumerate, allocation, copy, scalar kernel, async exceptions, event timestamps; prove Level Zero backend and actual discrete GPU.
2. USM host/device/shared, pinned staging, allocation lifetime and cross-queue event dependencies.
3. `joint_matrix` supported combinations query + FP16/BF16 GEMM forward/backward vs CPU; verify matrix hardware use with supported profiler/instruction inspection. Build ordinary SYCL fallback.
4. ESIMD block load/store, gathers and SIMD reductions; compare regular kernel. [ESIMD reference](https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2025-2/explicit-simd-sycl-extension.html) documents Windows support.
5. oneDNN native C++ GPU stream, matmul, conv fwd/bwd-data/bwd-weights and supported datatypes/layouts. Treat unsupported primitives as planned replacements, not silent CPU fallbacks.
6. tiny-dpcpp-nn C++ build, no Python dependency in production binary, forward, weight and input gradient support, hash-grid gradient accumulation, numeric finite-difference tests, checkpoint restore. Read its build instructions and pin revision; Windows build is not confirmed by report.
7. Optional Embree SYCL or D3D12/DXR ray visibility, verify feature level, runtime, memory and stability.
8. Large allocation stress with live budget and bounded chunks, repeated kernels for hours, cancellation, process restart, checksum verification. Never run one uninterruptible megakernel.

## Deployment

Build `RelWithDebInfo` for profiling and `Release` for final measurements; separate CPU reference library. Lock runtime DLLs and verify dependency resolution with `dumpbin /DEPENDENTS` and a clean test shell. Prefer a single SYCL context with shared queues and proper dependency handling. AOT compilation for Arc can be tested after confirming the supported `-Xs` / target syntax in the pinned compiler; retain SPIR-V/JIT development path. Use CTest and CMake presets, not hardcoded global paths.

Microsoft [TDR documentation](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery) matters: GPU recovery may invalidate every allocation and kernel state. Design restartable phases; do not disable TDR to hide a broken kernel.
