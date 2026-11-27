# Suggested code repository layout and build discipline

The [initial build](../../README.md#build-on-windows) provides a native CLI and CTest smoke check. The proposed layout below shows where to add subsystems as they are implemented.

```
arcmesh/
  CMakeLists.txt
  CMakePresets.json
  cmake/                    # pinned compiler, feature probes, third-party
  Docs/                     # this library + maintained ADRs
  include/arcmesh/          # stable public C++ interfaces
  src/
    core/                   # types, logging, errors, checksums, config
    gpu/                    # device, allocator, queues, events, tuning
    kernels/{reference,sycl,arc}/
    io/                     # codecs, metadata, scene cache, checkpoints
    geometry/{camera,sfm,mvs,fusion}/
    learning/{tensor,ops,matcher,stereo,trainer}/
    surface/{field,render,optimizer,extract}/
    mesh/{topology,refine,texture,export}/
    app/                    # CLI, worker, supervisor
  tests/{unit,gpu,gradient,geometry,e2e,fixtures}/
  benchmarks/{kernels,scenes,protocols}/
  configs/{reference,preview,quality,maximum,strict_train}/
  third_party/              # pinned source or package manifests, licenses
  tools/                    # native dataset/experiment utilities
  runs/                     # ignored; immutable run artifacts
```

## Build and dependency policy

C++20, CMake targets with explicit `-fsycl` compile/link only where needed, MSVC-compatible ABI and CRT for external C++ libs. Verify actual Windows compiler invocation and runtime search path. CPU reference target builds without SYCL if useful; GPU app must explicitly choose A770. Avoid global compiler flags leaking into dependencies. Use vcpkg or pinned source builds for Eigen/Ceres/OpenCV/SQLite/codecs; confirm package options and versions. Do not enable CUDA/HIP inadvertently. DPC++ experimental extensions isolated behind feature-probed headers and build targets; provide plain SYCL fallbacks. Pinned oneDNN/oneMKL and candidate tiny-dpcpp-nn, Embree, xatlas, meshoptimizer. Keep third-party licenses and local patch records; do not transplant GPL/AGPL code into incompatible distribution. Review each license at pinned revision.

## API layers

Core types no heavy dependency. GPU runtime owns context and queue(s), allocations, events, profiling. Algorithms depend on abstract device/storage handles, not construct random contexts. Scene data products are immutable/versioned. Stage scheduler orchestrates artifacts and invalidation. Neural training modules depend on tensor/ops library and explicit graph, no global autograd magic. User CLI consumes job config and returns report. Keep GUI later; no need to block core development on desktop app.

## Configuration and CLI proposals

```
arcmesh.exe doctor --json > env.json
arcmesh.exe selftest --gpu --gradients
arcmesh.exe dataset index --config dataset.json
arcmesh.exe sfm --images input --out run
arcmesh.exe depth --run run --mode quality
arcmesh.exe fuse --run run
arcmesh.exe refine --run run --budget-minutes 180
arcmesh.exe mesh --run run --resolution adaptive
arcmesh.exe texture --run run --out result.glb
arcmesh.exe reconstruct --images input --out run --mode maximum
arcmesh.exe train --config strict_train.json --resume latest
arcmesh.exe evaluate --protocol locked_dev --run run
arcmesh.exe bench --suite gpu_kernels
```

`doctor` and `bench --suite gpu_kernels` are implemented; the remaining commands are proposals. Validate schema and print resolved config; fail on unknown keys and forbidden supervision. Each stage reports structured logs and machine-readable exit code, progress units, elapsed and resource counters. Support `--dry-run` memory/disk estimate and `--resume` with dependency hash checks. Never overwrite previous run without explicit user action. A C++ worker process performs GPU work; supervisor handles restart/checkpoint and user cancellation.

## Development rules

Every PR/commit includes relevant test, doc contract changes and reproducible benchmark if optimizing. No untested massive port. Keep a working vertical slice, then replace stages via stable interfaces. Use Git LFS or external immutable data store for large fixtures; never commit datasets or secrets. Native Windows path and Unicode tests. Keep all generated results separate from source. Use a local dependency lock and `THIRD_PARTY_NOTICES.md`. Document unsupported modes rather than silently accepting incompatible files.
