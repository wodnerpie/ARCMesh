# Candidate preview integration (2026-12-17)

Safe, explicitly selectable pinned preview of the acc17 combined CPU
candidate alongside the unchanged qualified default. No existing
evidence was modified; this is a new record next to the qualified one
(`README.md` + archived `evidence/`).

## Selection model

`tools/workbench_launch/arcmesh_launch.py --preset {qualified|candidate}`
(env: `ARCMESH_PRESET`). Default remains `qualified` everywhere.

| Preset | Workbench (unchanged in both) | CLI | CLI SHA-256 |
|---|---|---|---|
| `qualified` (default) | `D:/ARCMesh/workbench-photos-success-20261217/build/arcmesh_workbench.exe` `7abe7514…8159` | `D:/ARCMesh/photos-lighting-20261216-v1/build-final/arcmesh.exe` | `5323b6c8…01b3` |
| `candidate` (explicit) | same qualified workbench | `D:/ARCMesh/acc17/combined/arcmesh.exe` | `87e05826644f441c38af6c52cffbdde24c5860b0ba5b85e6ee00db6fabe81748` |

Pins are by preset+role with the same strict oneAPI 2026.1 runtime
validation as the qualified path. Cross-preset confusion (candidate
binary under `qualified`, or qualified under `candidate`) is a hard
refusal (exit 2) that names the correct `--preset` — no silent fallback.
Desktop entry points: `LaunchCandidateWorkbench.cmd`,
`LaunchCandidateCLI.cmd` (qualified equivalents unchanged).

## Headless cooperation proof (12/12 PASS)

`tools/workbench_launch/verify_candidate.py`, clean launcher env
(`--clean --preset candidate`), affinity 0x3, scratch-only exclusive
outputs under `D:/ARCMesh/workbench-launch-scratch-20261217/candidate-verify-20261217-090559/`
(report + evidence there). Read-only inputs: the candidate's published
synthetic output `D:/ARCMesh/acc17/combined47-out/run` (its `rgb47`
source was not opened; nothing in `acc17/` was written).

| Step | Result |
|---|---|
| pinned-hashes | PASS — candidate `87e05826…81748`, workbench qualified pin, OpenCV beside candidate `e6e31e55…0198` |
| candidate-strict-check-clean | PASS — strict runtime, 0 missing in both DLL closures (candidate CLI: 24 resolved) |
| negative-bare-path-candidate-0xc0000135 | PASS — candidate direct on stock PATH → 0xC0000135 (same desktop failure the launcher fixes) |
| refusal-candidate-under-qualified-preset | PASS — exit 2, hints `--preset candidate` |
| refusal-qualified-under-candidate-preset | PASS — exit 2, hints `--preset qualified` |
| probe-only-workbench-candidate-cooperation | PASS — workbench probes candidate: usable/photos/exportPolicy/geometryOnly/device all true |
| candidate-cli-version-clean | PASS — `ARC Mesh 0.1.0`, rc 0 |
| candidate-publication-audit-readonly | PASS — `photos.json` ok, device cpu, 47 views; all 5 artifact hashes/bytes re-verified on disk; `export.json` ok, GLB sha `42b7b58f…cf` matches |
| candidate-textured-preview-clean | PASS — GLB test rc 0, 5932/5932 textured, 195 distinct colors, preview `1a2ec686…65e0` |
| candidate-reopen-after-clean-launch | PASS — `--reopen-dump` rc 0: manifest_ok, export_known, verified_present, glb_matches_verified, not invalidated (the qualified workbench accepts the candidate's publication in a second process) |
| gui-dry-run-candidate-wiring | PASS — argv = qualified workbench + `--cli <candidate>`; pointer: manual GUI smoke still pending (below) |
| archived-evidence-unchanged | PASS — all 5 archived files hashed before/after, identical |

Reopen needed no blocker report: the candidate publication is accepted
by the qualified workbench's fail-closed reopen reader as-is.

## Evidence-overwrite protection (repeat-verification safety)

`verify_launch.py` previously defaulted its evidence dir to this repo's
archived `evidence/` and overwrote it on every run. Fixed:

- Default output is now fresh scratch only
  (`…/workbench-launch-scratch-20261217/verify-<ts>/evidence/`).
- An explicit `--evidence-dir` is refused up front (exit 2, before any
  run) if it is the archived repo evidence dir or already contains any
  evidence filename; all writes use exclusive create (`'x'`), so a
  repeat can never clobber archived (or any prior) evidence.
- Proven: pointing `--evidence-dir` at the archived dir refuses; a full
  qualified re-run afterwards still passes 15/15 into scratch, and the
  archived hashes are byte-identical before/after:
  `dependency-check.json 6a05d106…774f`, `glb-preview.png 598d920c…85ad`,
  `glb-texture-test.json 6f3ddcb9…3776`, `probe-only.json b5cb3dcd…5716f`,
  `verify-report.json c6c7d723…df0b9445`.
- Scratch dir naming is collision-proof (suffix retry) so a refused
  run's leftover dir cannot crash the next run.

## Invocation

```bat
:: candidate preview (explicit)
tools\workbench_launch\LaunchCandidateWorkbench.cmd
tools\workbench_launch\LaunchCandidateCLI.cmd photos --images DIR --output DIR --device cpu
py -3 tools\workbench_launch\arcmesh_launch.py --preset candidate check

:: qualified default (unchanged)
tools\workbench_launch\LaunchWorkbench.cmd
tools\workbench_launch\LaunchCLI.cmd --help

:: re-verify (scratch-only outputs)
tools\workbench_launch\VerifyCandidate.cmd
tools\workbench_launch\VerifyLaunch.cmd
```

## Limitations

- Candidate GUI window not opened (headless/no-desktop constraint);
  identical binary image + env construction proven, GUI dry-run argv
  asserted. First interactive candidate GUI launch is a manual smoke
  step.
- No new photos reconstruction was run: publication evidence is the
  candidate's own published synthetic output, audited read-only
  (hashes/bytes/export) and reopened by the qualified workbench. The
  1.87× speedup and GLB-identity claims are the owner's independent
  verification, not re-measured here; full CPU regression is separate.
- `arcmesh doctor` not run (GPU device probe, out of scope).
