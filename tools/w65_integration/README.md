# W65 isolated integration build (opt-in, evaluation only)

Standalone CMake project integrating the exact prior variants — W61
low-memory extractor, W62 streaming load (via the W63 runner), W63 compact
orientation, W64 compact audit, and the W60 exclusive launcher — with no
copied runner forks, no dependence on previous binaries, and no baked-in
build directory. Nothing here changes production code or defaults.

## Build (simple invocation)

Pick any fresh binary directory (the W65 qualification used
`D:/ARCMesh/W65-diag-20261212/build` for dev and
`D:/ARCMesh/W65-prospective-20261212/build` for the frozen run). Keep
`TEMP`/`TMP` and the compiler working directory inside that tree:

```bat
set "W65_BUILD=D:\ARCMesh\W65-diag-20261212\build"
set "TEMP=%W65_BUILD%\tmp"
set "TMP=%W65_BUILD%\tmp"
mkdir "%W65_BUILD%\tmp"
cmake -S tools/w65_integration -B "%W65_BUILD%" -G "Visual Studio 17 2022" -A x64
cmake --build "%W65_BUILD%" --config Release --parallel
```

Outputs (under `<build>/Release/` for the VS generator):

| executable | contents |
|---|---|
| `w65_worker_cand.exe` | `tools/w63_runner.cpp` + W61 `marching_cubes.cpp` + `tools/w64_mesh_audit.cpp` |
| `w65_worker_base.exe` | `tools/w62_runner.cpp` + W61 `marching_cubes.cpp` + production `src/geometry/mesh_audit.cpp` |
| `w60_runner.exe` | exact W60 launcher (`tools/w60_runner.cpp` + W53 TU, as in W60) |
| `w65_probe.exe` | W65 genfield specs + downstream published-PLY consumer |
| `w65_abi_cand.exe` / `w65_abi_base.exe` | header/ABI layout probe per variant |
| `w65_audit_diff_tests.exe` | W64 vs actual production `mesh_audit.cpp` |
| `w61_tests.exe`, `w62_tests.exe`, `w63_tests.exe` | prior unit suites (candidate) |
| `w65_<module>_tests_{cand,base}.exe` | repo `tests/geometry` sources (build-generated copies, cleanup disabled) vs candidate/baseline geometry libs |

## Run the integration suite

```bat
python tools/w65_freeze.py --root D:\ARCMesh\W65-prospective-20261212 --build-dir D:\ARCMesh\W65-prospective-20261212\build
python tools/w65_evaluate.py --root D:\ARCMesh\W65-prospective-20261212 --build-dir D:\ARCMesh\W65-prospective-20261212\build
```

The prospective evaluator verifies `PREREGISTRATION.json` first, refuses a
non-fresh results directory, and is a single frozen run (no retries). Dev
(pre-freeze) runs pass `--dev --root <diag-root> --build-dir <build>`.
See `Docs/07_validation/w65_native_integration.md` for gates and results.
