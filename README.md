# ARC Mesh

ARC Mesh is a planned native Windows photogrammetry engine for the Intel Arc A770. Its goal is to reconstruct textured triangle meshes from RGB photos using C++20 and SYCL, with all computation and model training on local hardware.

The project is in platform bring-up. The initial executable provides `--help` and `--version`.

## Build on Windows

Use CMake 3.25 or newer, Ninja, Visual Studio 2022 C++ Build Tools with an x64 Windows SDK, and Intel oneAPI DPC++. Open an **x64 Native Tools Command Prompt for VS 2022**, change to the repository root, and initialize the installed oneAPI version in that same prompt. For example, with oneAPI 2026.1 at its default location:

```bat
call "%ProgramFiles(x86)%\Intel\oneAPI\2026.1\oneapi-vars.bat"
cmake --preset windows-debug
cmake --build --preset windows-debug
ctest --preset windows-debug
build\windows-debug\arcmesh.exe --version
```

Use `windows-relwithdebinfo` in all three preset commands for an optimized build with debug symbols. See the [Windows toolchain guide](Docs/02_platform/windows_toolchain.md#installation-and-lockfile) for installation and environment setup.

## Project docs

- [Research and engineering overview](Docs/README.md)
- [Documentation index](Docs/INDEX.md)
- [First implementation tasks](Docs/09_roadmap/first_tasks.md)
