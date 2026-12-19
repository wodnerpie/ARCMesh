# Workbench tests

## `run_photos_tests.py` — photos journey acceptance (CPU only)

Runs the headless workbench modes against a fresh `arcmesh_workbench.exe`
and a real `arcmesh.exe` that accepts the `photos` command:

1. `--probe-only` capability probe (`photos:true` required)
2. `--photos-test` stub-CLI matrix (12 checks: publication, reopen, all
   refusal shapes, cancel/duplicate, fresh-output guard)
3. `--photos-real-test` real CLI refusal understood exactly as recorded
4. `--reopen-dump` second-process reopen of the published run
5. Reused-`--out` refusal
6. `--render-test` on the published mesh/cameras
7. `--glb-texture-test` on the published GLB (fresh process, GLB bytes only)

With `--real-success-images <dir>` (a fresh synthetic photos folder, e.g.
from `arcmesh synth-capture --views 36 --texture hash`), it additionally
runs the long real-CLI success through the handler plus GLB texture and
reopen proofs on the real published GLB.

```bat
.tools\run.cmd python tests\workbench\run_photos_tests.py ^
  --workbench D:\ARCMesh\<build>\arcmesh_workbench.exe ^
  --cli <arcmesh.exe> [--root <fresh dir>]
```

All inputs are generated fresh by the test modes; no historical captures are
used. Evidence and limits: `Docs/07_validation/workbench-photos/RESULT.md`.
CMake registration is proposed there (integration step; this directory is
not wired into CTest yet).
