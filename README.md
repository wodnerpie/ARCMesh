# ARC Mesh

ARC Mesh is a native Windows photogrammetry tool for one Intel Arc A770 16 GB: unordered RGB photographs in, a Blender-ready textured triangle mesh out, with all reconstruction and model training on local hardware in C++20 and SYCL/oneAPI.

**Direction (settled 30 November 2026).** The first release reconstructs **small static objects** well; general-purpose scenes come later. Input is ordinary RGB photography — poses, intrinsics, masks, scale bars and capture metadata are optional, never required — and the product output is a textured GLB that opens in Blender. Object reconstruction quality is compared with RealityCapture under a protocol frozen on development captures before the held-out run; that is a target, not a claim yet. The desktop application comes after the reconstruction core and follows the workbench direction in [requirements](Docs/00_overview/requirements.md#product-and-release-scope), including an explicit choice between preserving measured gaps and exporting a watertight surface whose inferred triangles are flagged. See the [first-release workstreams](Docs/09_roadmap/milestones.md#first-release-object-reconstruction-workstreams).

Platform bring-up and the geometry/learning foundations are verified through T033: `arcmesh doctor`, the checked-in environment lock, the A770 kernel suite, the sparse-TSDF → Marching Cubes → texture → GLB pipeline, the native tensor/autodiff reference and hash-SDF CPU/A770 parity are measured facts with committed evidence. T031–T033 are verified experiments rather than promoted features, and T034 (differentiable renderer) is paused by the owner. Run `arcmesh doctor` to verify that the Arc A770 can execute a SYCL kernel on Level Zero.

## Build on Windows

Use CMake 3.25 or newer, Ninja, Visual Studio 2022 C++ Build Tools with an x64 Windows SDK, and Intel oneAPI DPC++. Open an **x64 Native Tools Command Prompt for VS 2022**, change to the repository root, and initialize the installed oneAPI version in that same prompt. For example, with oneAPI 2026.1 at its default location:

```bat
call "%ProgramFiles(x86)%\Intel\oneAPI\2026.1\oneapi-vars.bat"
cmake --preset windows-debug
cmake --build --preset windows-debug
ctest --preset windows-debug
build\windows-debug\arcmesh.exe doctor
```

Use `windows-relwithdebinfo` in the preset commands and executable path for an optimized build with debug symbols. Tests labeled `gpu` need the target environment; use `ctest --preset windows-debug -LE gpu` to skip them.

Pass `doctor --json` to write a machine-readable report to stdout, including the current WDDM memory budget and ARC Mesh allocation counters. See the [Windows toolchain guide](Docs/02_platform/windows_toolchain.md) for setup and diagnostics and [environment.lock.json](environment.lock.json) for the verified combination of toolchain, driver, and runtime.

Run `build\windows-relwithdebinfo\arcmesh.exe bench --suite gpu_kernels --json` to collect CPU-checked GPU timings. See the [benchmark guide](Docs/02_platform/profiling.md#t003-kernel-suite-and-xmx-evidence) for the baseline and XMX instruction check.

See the [native GPU library audit](Docs/02_platform/library_probes.md) to build and run the optional oneDNN and tiny-dpcpp-nn probes.

Use `arcmesh soak --run DIRECTORY --steps N` for a bounded GPU stability run with checkpoints. See the [restart verification](Docs/08_engineering/recovery.md#t005-gpu-soak-and-restart).

Inspect an image's hash, EXIF orientation and linear pyramid with `arcmesh image --input PATH --json`. See the [CPU ingestion milestone](Docs/03_geometry/ingest_and_capture.md#t010-cpu-ingestion-implementation) and the committed [image fixtures](tests/images/README.md).

Camera/pose math and the floating-point A770 project/unproject kernel run as the `arcmesh_geometry` and `arcmesh_gpu_camera` CTest cases. See the [camera and pose implementation](Docs/03_geometry/cameras.md#t011-camera-and-pose-implementation).

Load and diagnose a classic COLMAP text model with `arcmesh colmap --model DIRECTORY [--images DIRECTORY] [--json]`. See the [COLMAP import section](Docs/03_geometry/sfm.md#t012-colmap-text-model-import).

Extract a triangle mesh with `arcmesh extract --shape sphere|box|torus --resolution N [--block N] --output PATH.ply [--json]`. See the [streamed Marching Cubes section](Docs/05_surface/mesh_extraction.md#t021-streamed-marching-cubes-verified) and the [analytic mesh evidence](benchmarks/mesh/t021-analytic.json).

## Project docs

- [Research and engineering overview](Docs/README.md)
- [Documentation index](Docs/INDEX.md)
- [First implementation tasks](Docs/09_roadmap/first_tasks.md)
