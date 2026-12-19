# Workbench launch validation (2026-12-17)

Trustworthy local startup of the qualified workbench + photos CLI from a
normal desktop environment, without a oneAPI shell. Deliverables live in
`tools/workbench_launch/`; this record is the evidence. No existing
workbench/build/CLI/shared files were modified.

## Artifacts under test (pinned)

| Artifact | SHA-256 |
|---|---|
| `D:/ARCMesh/workbench-photos-success-20261217/build/arcmesh_workbench.exe` | `7abe75148a4beabe84537e9472d3aa3628aff434df2cc876769700757b298159` |
| `D:/ARCMesh/photos-lighting-20261216-v1/build-final/arcmesh.exe` | `5323b6c8cc90ba3752290287c5a3602e0b681f3c0d4fe1e6ab41ffe16bd401b3` |
| `Docs/07_validation/workbench-photos/evidence/model-real-success.glb` (published, read-only input) | `26857670886cafad4f22edf9a6c173ec6239ed75f2cfc3e64f059d32c33a2471` (794464 bytes) |

## Dependency establishment

Static PE import closure (recomputed by `arcmesh_launch.py check`, saved
as `evidence/dependency-check.json`):

- workbench → `libmmd.dll` (Intel) + Windows/MSVC system DLLs
- CLI → `sycl9.dll`, `svml_dispmd.dll`, `libmmd.dll` (Intel),
  `opencv_world4100.dll` (beside the CLI; byte-identical to the pinned
  `.tools` vc16 copy, `e6e31e55…0198`)
- `sycl9.dll` → `ur_win_proxy_loader.dll`, `libmmd.dll`
- `api-ms-win-crt-*` imports are OS API-set contracts (no physical DLL),
  resolved by Windows — correctly *not* treated as PATH requirements.

All four Intel DLLs are present in the single pinned directory
`C:\Program Files (x86)\Intel\oneAPI\2026.1\bin` (the layout both CMake
caches record; `compiler\2026.1\bin` carries identical copies).
Intel's `setvars.bat` prepends ~20 dirs including `compiler\latest\bin`;
the clean-environment runs below prove the one pinned dir is sufficient
for loading, capability probing, and the textured preview. Putting that
whole dir on the *child* PATH (not just the four named DLLs' dir — same
thing here) also covers DLLs the SYCL runtime loads dynamically from it.

Root cause of the original failure: the workbench's own
`ensureCliRuntimeOnPath()` (src/workbench/main.cpp) fixes the PATH only
for its child CLI, after the workbench image itself has loaded. On an
ordinary PATH `libmmd.dll` is unresolvable, hence `0xC0000135` before
`main`. The launcher fixes the environment *before* creating the
workbench process and wires `--cli` to the qualified CLI (the workbench
build dir has no `arcmesh.exe` beside it).

## Verification (reproducible, headless, CPU-only, 2 logical CPUs)

`tools/workbench_launch/verify_launch.py` — sequential, fresh scratch
under `D:/ARCMesh/workbench-launch-scratch-20261217/verify-<timestamp>/`,
harness affinity mask `0x3` (inherited by children; the GLB test also
sets mask 3 internally). No GPU commands, no reconstruction runs, no
desktop interaction. Run twice on 2026-12-17; both runs **15/15 PASS**
(the committed report is the second run):

| Step | Result |
|---|---|
| pinned-artifact-hashes | PASS — both exes match qualified pins |
| dependency-closure-clean | PASS — `check --strict-runtime` OK, 0 missing for both exes |
| negative-bare-path-workbench-0xc0000135 | PASS — direct launch, stock PATH only → rc 3221225781 (0xC0000135) |
| negative-bare-path-cli-0xc0000135 | PASS — same for CLI `--help` |
| refusal-empty-runtime-dir-diagnosed | PASS — `--oneapi-bin <empty>` → exit 2 naming searched dir + required DLLs + `ARCMESH_ONEAPI_BIN` fix |
| refusal-wrong-binary-hash-diagnosed | PASS — `--workbench <CLI exe>` → exit 2 SHA-256 mismatch (pins are by role) |
| refusal-missing-cli-diagnosed | PASS — nonexistent `--cli` → exit 2 with fix |
| glb-texture-test-clean-launcher | PASS — rc 0, 11260/11260 triangles textured (published GLB, clean env via launcher) |
| glb-preview-byte-identical-to-published-evidence | PASS — preview SHA-256 `598d920c…85ad` equals `workbench-photos/evidence/glb-preview-real.png` |
| probe-only-qualified-cli | PASS — `cliUsable`, `photos`, `exportPolicy`, `geometryOnly`, `device` all true |
| cli-help-clean / cli-version-clean | PASS — rc 0 |
| cli-reconstruct-bare-usage-exit1 / cli-photos-bare-usage-exit1 | PASS — rc 1 usage (the exact probe contract) |
| gui-dry-run-wires-qualified-cli | PASS — argv = workbench + `--cli <qualified CLI>`, pinned dirs prepended; nothing spawned |

Evidence in `evidence/`: `verify-report.json` (full machine record),
`dependency-check.json` (closure + DLL hashes), `probe-only.json`,
`glb-texture-test.json`, `glb-preview.png` (byte-identical to the
published preview). Reproduce with `tools\workbench_launch\VerifyLaunch.cmd`
or `py -3 tools\workbench_launch\verify_launch.py`.

## Practical invocation

See `tools/workbench_launch/README.md`. Short form: double-click
`LaunchWorkbench.cmd` for the GUI, `LaunchCLI.cmd <args>` for the CLI,
`arcmesh_launch.py check` for diagnostics. No global PATH/system
changes; the pinned PATH front is applied to the child only.

## Limitations

- The GUI window itself was not opened during verification (headless /
  no-desktop-interaction constraint). Proven instead: the identical
  binary image loads under the launcher-constructed environment
  (GLB test, probe), and the GUI argv/environment construction is
  asserted byte-for-byte by `--dry-run`. First interactive GUI launch
  remains a manual smoke step for the user.
- The qualified `photos` reconstruction pipeline was not executed (a
  compute run, out of scope for launch validation, and the mission
  forbids competing matrices). Loader-level startup and the
  workbench↔CLI capability probe — the exact handshake the GUI depends
  on — are proven from a clean environment.
- `arcmesh doctor` was deliberately not run: it probes a GPU device
  (kernel timing), outside this validation's CPU-only scope.
- Requires the pinned oneAPI 2026.1 install to be present (the launcher
  resolves and diagnoses it; it does not install or download anything)
  and Python 3 for the launcher scripts.
- Runtime DLL hash pins (`--strict-runtime`) reflect the observed
  2026.1 install; a future Intel patch changing those DLLs will
  (correctly) fail strict mode until pins are re-observed. Non-strict
  mode records hashes and warns.
