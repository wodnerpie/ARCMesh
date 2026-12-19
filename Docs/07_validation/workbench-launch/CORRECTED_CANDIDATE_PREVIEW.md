# Corrected-build candidate preview (2026-12-17) — supersedes acc17 selection

The explicit `--preset candidate` preview now selects the **corrected
integrated CPU build** instead of the earlier acc17 experimental binary.
The qualified launcher default and all archived evidence are preserved
unchanged. The previous acc17 record (`CANDIDATE_PREVIEW.md`) is kept as
history; this record supersedes its selection.

## Identities

| Item | Value |
|---|---|
| Candidate CLI (read-only immutable copy) | `D:/ARCMesh/cpu-accel-integration-20261217-v1/immutable/arcmesh.exe` |
| Candidate SHA-256 | `bb6b53704ec8a596bd28feaff56e4d78b65ec9555ffad7750f706aab48f4be77` |
| Workbench (both presets) | qualified `arcmesh_workbench.exe` `7abe7514…8159` |
| Qualified CLI (default, unchanged) | `5323b6c8…01b3` |
| Owner verification (not re-measured here) | 411 source pins, exact binary identity, 44/44 CPU tests, output + refusal equivalence vs qualified v6 — `Docs/07_validation/cpu-acceleration/RESULT.md` |
| Published run used read-only | `D:/ARCMesh/cpu-accel-integration-20261217-v1/out-success-integrated/run` (`model.glb` `7a7c015b…c58`, 5380 triangles) |

**OpenCV note (load-bearing):** the immutable dir contains only
`arcmesh.exe` — no adjacent `opencv_world4100.dll`. The candidate imports
it statically, so resolution depends on the launcher's pinned OpenCV bin
(`E:/AI/ARCMesh/.tools/opencv-4.10.0/opencv/build/x64/vc16/bin`,
hash-identical `e6e31e55…0198` to the build-dir copy per RESULT.md),
which is prepended to the child PATH and included in the closure search.
`check` proves this resolution (beside-CLI = False, pinned-bin hit,
0 missing) before anything spawns; the old acc17 binary under the
candidate preset is now a hard mismatch refusal.

## Headless proof (12/12 PASS, clean env, affinity 0x3, scratch-only)

`tools/workbench_launch/verify_candidate.py` →
`D:/ARCMesh/workbench-launch-scratch-20261217/candidate-verify-20261217-112951/`
(report + evidence there; exclusive-create writes; nothing written to
the integration root, `acc17/`, or this repo).

| Step | Result |
|---|---|
| pinned-hashes | PASS — candidate `bb6b5370…be77`, workbench pin, pinned-bin OpenCV `e6e31e55…0198`, `opencv_beside_candidate=False` asserted |
| candidate-strict-check-clean | PASS — `check --strict-runtime` clean-env; OpenCV resolved from pinned bin path; 0 missing both closures |
| negative-bare-path-candidate-0xc0000135 | PASS — direct launch on stock PATH → 0xC0000135 |
| refusal-candidate-under-qualified-preset | PASS — exit 2 hinting `--preset candidate` |
| refusal-qualified-under-candidate-preset | PASS — exit 2 hinting `--preset qualified` |
| probe-only-workbench-candidate-cooperation | PASS — usable/photos/exportPolicy/geometryOnly/device all true |
| candidate-cli-version-clean | PASS — rc 0 |
| candidate-publication-audit-readonly | PASS — `photos.json` ok/cpu/47 views; all 5 artifact hashes+bytes re-verified on disk; export ok |
| candidate-textured-preview-clean | PASS — 5380/5380 textured, 188 distinct, preview `263a0914…1750` |
| candidate-reopen-after-clean-launch | PASS — reopen rc 0: manifest_ok, export_known, verified, glb_matches (`7a7c015b…c58`), not invalidated |
| gui-dry-run-candidate-wiring | PASS — qualified workbench + `--cli <immutable candidate>` |
| archived-evidence-unchanged | PASS — 5 archived files identical before/after |

Qualified default re-verified the same day: `verify_launch.py` **15/15
PASS** into fresh scratch, archived hashes still byte-identical
(`6a05d106…`, `598d920c…`, `6f3ddcb9…`, `b5cb3dcd…`, `c6c7d723…`).

## Invocation

```bat
:: corrected candidate (explicit)
tools\workbench_launch\LaunchCandidateWorkbench.cmd
tools\workbench_launch\LaunchCandidateCLI.cmd photos --images DIR --output DIR --device cpu
py -3 tools\workbench_launch\arcmesh_launch.py --preset candidate check

:: qualified default (unchanged)
tools\workbench_launch\LaunchWorkbench.cmd
tools\workbench_launch\VerifyLaunch.cmd / VerifyCandidate.cmd  (scratch-only outputs)
```

## Limitations

- No new reconstruction was run: publication/preview/reopen evidence is
  the integration's published synthetic output, audited read-only. The
  owner's equivalence/speedup results are not re-measured here; per
  RESULT.md the honest v6 comparison is 1.337× whole-workflow (dense
  2.16× internal), **not** the acc17-era 1.87×.
- Candidate GUI window not opened (headless constraint); dry-run argv
  asserted — first interactive launch is a manual smoke step. Because
  the immutable dir lacks adjacent OpenCV, always launch the candidate
  through these launchers (or with the pinned OpenCV bin on PATH);
  double-clicking the immutable exe directly will fail on
  `opencv_world4100.dll` even with oneAPI present.
- `arcmesh doctor` not run (GPU device probe, out of scope).
