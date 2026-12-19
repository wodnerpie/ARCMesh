# W66 isolated integration build (opt-in, evaluation only)

Corrected successor to the W65 qualification
(`Docs/07_validation/w65_native_integration.md`). The W65 frozen record
(160/161 prospective, single harness failure `prereg:hashes` from two
phantom `retained:` keys) stands unpatched and unrerun. W66 revalidates
the same integrated target under a NEW preregistration with a fresh
build and W66-disjoint synthetic specs.

This project does NOT copy the W65 native stack: `CMakeLists.txt` pulls
in the exact unchanged `tools/w65_integration` project via
`add_subdirectory` and adds one target, `w66_probe` (the W65 probe
interface with `w66d*`/`w66p*` specs). Nothing here changes production
code or defaults.

## Build (simple invocation)

```bat
set "W66_BUILD=D:\ARCMesh\W66-prospective-20261212\build"
set "TEMP=%W66_BUILD%\tmp"
set "TMP=%W66_BUILD%\tmp"
mkdir "%W66_BUILD%\tmp"
cmake -S tools/w66_integration -B "%W66_BUILD%" -G "Visual Studio 17 2022" -A x64
cmake --build "%W66_BUILD%" --config Release --parallel
```

Outputs (VS2022 generator):

| location | contents |
|---|---|
| `<build>/w65stack/Release/*.exe` | entire unchanged W65 stack (workers, launcher, probes, ABI checks, audit differential, prior unit suites, repo tests cand+base) |
| `<build>/generated-tests/*.cpp` | build-generated repo test copies (cleanup calls disabled only; the W65 CMakeLists writes them under the top-level binary dir) |
| `<build>/generated-tests.diff.log` | diff log of the only transformation |
| `<build>/Release/w66_probe.exe` | W66 genfield specs (`w66dsparse`/`w66d1` dev, `w66psparse`/`w66p1` prospective) + downstream production-PLY consumer |

## Freeze and evaluate

```bat
python tools/w66_freeze.py --root D:\ARCMesh\W66-prospective-20261212 --build-dir D:\ARCMesh\W66-prospective-20261212\build
python tools/w66_evaluate.py --root D:\ARCMesh\W66-prospective-20261212 --build-dir D:\ARCMesh\W66-prospective-20261212\build
python tools/w66_evaluate.py --preflight-only --root <root> --build-dir <build> --out-root <fresh-dir>
python tools/w66_test_preflight.py --root <root> --build-dir <build> --trip-root D:\ARCMesh\W66-tripwire-20261212
```

`w66_freeze.py` stores exactly ONE canonical path per file (repo-relative
POSIX path for in-repo files, absolute POSIX path otherwise) and refuses
to write a preregistration if any required file is missing.
`w66_evaluate.py` derives the exact required file set independently of
the incoming manifest and fails closed — before ANY subprocess launch —
on missing/malformed preregistration, duplicate or aliased keys,
omitted/extra entries, config mismatch, hash mismatch, or a non-fresh
results root. `--dev` selects the `w66d*` specs but applies the identical
fail-closed preflight (a dev preregistration from `w66_freeze.py` is
required). `--preflight-only` runs only the preflight (zero subprocess
launches by construction) and exits 0 iff it passes.
