# Workbench / photos CLI launch (normal desktop, no oneAPI shell)

Reliable local startup for the two qualified builds, from an ordinary
Windows desktop — no `setvars.bat`, no PATH edits, no installs.

| Artifact | Path | SHA-256 |
|---|---|---|
| Workbench | `D:/ARCMesh/workbench-photos-success-20261217/build/arcmesh_workbench.exe` | `7abe75148a4beabe84537e9472d3aa3628aff434df2cc876769700757b298159` |
| Photos CLI | `D:/ARCMesh/photos-lighting-20261216-v1/build-final/arcmesh.exe` | `5323b6c8cc90ba3752290287c5a3602e0b681f3c0d4fe1e6ab41ffe16bd401b3` |

## Why direct launch fails

Both binaries statically import Intel runtime DLLs that live only inside
the pinned oneAPI 2026.1 toolkit. On a normal desktop PATH they do not
resolve, so Windows exits the process before `main` with `0xC0000135`
(STATUS_DLL_NOT_FOUND):

| Binary | Non-system imports (static PE closure) |
|---|---|
| `arcmesh_workbench.exe` | `libmmd.dll` |
| `arcmesh.exe` | `sycl9.dll`, `svml_dispmd.dll`, `libmmd.dll`, `opencv_world4100.dll` (beside the CLI) |
| `sycl9.dll` | `ur_win_proxy_loader.dll`, `libmmd.dll` |

Everything else is Windows/MSVC CRT in System32 (`api-ms-win-crt-*` are
OS API-set contracts resolved to `ucrtbase.dll`, not files on PATH).

The workbench already prepends the oneAPI bin dir for its *child* CLI
(`ensureCliRuntimeOnPath()` in `src/workbench/main.cpp`), but that runs
after the workbench itself has loaded — too late for its own `libmmd.dll`.
The fix must therefore be in the environment of the workbench process.
That is what this launcher does, child-process only.

## Daily use

Double-click, or from any terminal:

```bat
:: GUI workbench, qualified CLI wired in automatically (--cli)
tools\workbench_launch\LaunchWorkbench.cmd

:: Qualified CLI (forwards all arguments)
tools\workbench_launch\LaunchCLI.cmd --help
tools\workbench_launch\LaunchCLI.cmd photos --images DIR --output DIR --device cpu

:: Equivalent without the .cmd wrappers
py -3 tools\workbench_launch\arcmesh_launch.py gui
py -3 tools\workbench_launch\arcmesh_launch.py cli -- photos --images DIR --output DIR --device cpu
```

`LaunchWorkbench.cmd` / `LaunchCLI.cmd` find Python via `py -3`, then
`python`. Python 3 (stdlib only) is the only prerequisite besides the
pinned oneAPI 2026.1 install itself.

How the pair runs together: the launcher spawns the workbench with
`--cli <qualified arcmesh.exe>` (the workbench build dir contains no
`arcmesh.exe`, and its fallback repo path is not the qualified CLI). The
workbench then probes that CLI (`reconstruct`/`photos` usage) and runs
jobs through it; both processes inherit the child PATH whose head is:

```
C:\Program Files (x86)\Intel\oneAPI\2026.1\bin
<workbench exe dir> ; <CLI exe dir> ; <pinned OpenCV bin> ; <your PATH...>
```

## Safe resolution (what `check` proves before anything spawns)

`py -3 arcmesh_launch.py check` (add `--json` for machine-readable):

1. Both executables must exist and match their pinned SHA-256 **by role**
   (pointing `--workbench` at the CLI is a mismatch, not a silent pass).
   Deliberate dev builds: `--allow-unpinned-hash` (noted in output).
2. The Intel runtime dir must contain all of `libmmd.dll`, `sycl9.dll`,
   `svml_dispmd.dll`, `ur_win_proxy_loader.dll`. Resolution order:
   explicit `--oneapi-bin` / `ARCMESH_ONEAPI_BIN` (authoritative, no
   fallback), else `oneAPI\2026.1\bin`, `oneAPI\compiler\2026.1\bin`,
   `oneAPI\compiler\latest\bin` (identical copies on this install).
   `--strict-runtime` also pins the four DLL hashes to the observed
   2026.1 values.
3. The full PE import closure of both exes is recomputed and every DLL
   resolved against `[exe dir, Intel bin, OpenCV bin, System32]`
   (API-set names counted as OS-resolved). Any gap is reported by name
   instead of surfacing later as a bare `0xC0000135`.

Overrides: `--workbench`, `--cli`, `--oneapi-bin`, `--opencv-bin`
(flags win over `ARCMESH_WORKBENCH_EXE`, `ARCMESH_CLI_EXE`,
`ARCMESH_ONEAPI_BIN`, `ARCMESH_OPENCV_BIN`).

Other modes: `env` prints the child PATH; `wb -- <workbench args>`
passes headless workbench modes through; `gui|wb|cli --dry-run` prints
the exact argv/environment without spawning; `--clean` spawns with a
minimal reproducible environment (pinned dirs + stock Windows PATH);
`--self-affinity 0x3` pins launcher+children to two logical CPUs.

Exit codes: `0` success; `2` launcher refusal (diagnostics on stderr —
missing file, hash mismatch, missing DLLs, named unresolved imports);
otherwise the child's own exit code.

## If something still fails

Run `arcmesh_launch.py check` and read the first problem block — it names
the file/dir searched and the fix. Common cases:

- *“Intel oneAPI runtime directory not usable”* — oneAPI 2026.1 is not
  installed (or only partially). Install the pinned toolkit, or point
  `--oneapi-bin` / `ARCMESH_ONEAPI_BIN` at a bin dir that contains the
  four DLLs. (Running Intel's `setvars.bat` in your shell also works;
  this launcher's own resolution makes it unnecessary, and the launcher
  never modifies your PATH.)
- *“SHA-256 mismatch”* — you pointed a role at a different build. Use
  the qualified paths above, or `--allow-unpinned-hash` if deliberate.
- *Child exits `0xC0000135` despite `check` OK* — a DLL is being loaded
  dynamically from somewhere unexpected. Re-run `check --json` and
  compare the closure with `Docs/07_validation/workbench-launch/evidence/dependency-check.json`.

## Candidate preview (explicit opt-in, qualified stays default)

The corrected integrated CPU build can be selected explicitly — the
qualified default above is unchanged in every default path. (This
replaces the earlier acc17 experimental selection under the same
`candidate` preset name; the acc17 record remains as
`Docs/07_validation/workbench-launch/CANDIDATE_PREVIEW.md`.)

```bat
py -3 arcmesh_launch.py --preset candidate gui
py -3 arcmesh_launch.py --preset candidate cli -- --help
:: or double-click LaunchCandidateWorkbench.cmd / LaunchCandidateCLI.cmd
```

Candidate CLI: `D:/ARCMesh/cpu-accel-integration-20261217-v1/immutable/arcmesh.exe`
(read-only immutable copy), SHA-256
`bb6b53704ec8a596bd28feaff56e4d78b65ec9555ffad7750f706aab48f4be77`
(owner-verified: 411 source pins, exact binary identity, 44/44 CPU
tests, output/refusal equivalence vs qualified v6 — see
`Docs/07_validation/cpu-acceleration/RESULT.md`). The immutable dir has
**no adjacent OpenCV DLL**: `opencv_world4100.dll` is resolved from the
pinned OpenCV bin (hash-identical `e6e31e55…0198`), already prepended
by the launcher and included in its closure check — `check` proves this
before anything spawns. The workbench binary and strict runtime
validation are identical in both presets; only the CLI pin changes, by
preset+role — using the candidate under the qualified preset (or vice
versa) is a hard refusal that names the right `--preset`, never a
silent fallback. Desktop integration proof (clean launch → probe →
publication audit → textured preview → reopen):
`Docs/07_validation/workbench-launch/CORRECTED_CANDIDATE_PREVIEW.md`,
reproducible via `VerifyCandidate.cmd`.

## Verification

`VerifyLaunch.cmd` (or `py -3 verify_launch.py`) re-proves everything
headlessly from a clean environment, including the negative controls
(bare PATH → `0xC0000135`) and launcher refusals. **Outputs go to fresh
private scratch only** (`D:/ARCMesh/workbench-launch-scratch-20261217/verify-*/`,
report + `evidence/` there, exclusive-create writes). The archived repo
evidence in `Docs/07_validation/workbench-launch/evidence/` is never
written by default, and an explicit `--evidence-dir` pointing at it (or
at any dir already containing evidence filenames) is refused — repeat
verification cannot overwrite archived evidence; copy out of scratch by
hand to archive a run. Records:
`Docs/07_validation/workbench-launch/README.md` (qualified),
`CANDIDATE_PREVIEW.md` (superseded acc17 candidate), and
`CORRECTED_CANDIDATE_PREVIEW.md` (current candidate) in the same folder.
