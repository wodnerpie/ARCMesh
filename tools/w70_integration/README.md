# W70 integration (evaluation only)

Isolated build for W70: verification of the **actual** application GLB
export (`arcmesh::app::surface::exportGlbChecked` in the production
CPU-only module `src/app/surface_export.cpp`, split verbatim out of
`surface_stage.cpp`) on synthetic CPU inputs. See
`Docs/07_validation/w70_cpu_export_split.md`.

```text
cmake -S tools/w70_integration -B <W70_BUILD> -G "Visual Studio 17 2022" -A x64
cmake --build <W70_BUILD> --config Release --parallel
```

`<W70_BUILD>` must be under a fresh `D:/ARCMesh/W70-*` root, with
`TEMP`/`TMP` and the compiler working directory there too.

Targets: the exact unchanged W66/W65 stack (via `add_subdirectory`),
`w70_surface_export` (the actual `surface_export.cpp`; CPU-only, no
SYCL shim, no stubs, no `surface_stage.cpp` link), and
`w70_probe_cand` linked against it. The evaluator scans the exe for
GPU markers and for the actual `exportGlbChecked` symbol.

Probe modes:

- `genfield <w70d1|w70p1> --gen-out <path>` — fresh two-sphere AMTS field.
- `texture <ply> <glb-out> <json-out>` — PLY → production atlas/bake/
  evaluation → actual `exportGlbChecked("preserve")` → native validation
  + exact multiset round-trip checks. Exits 0 iff structural checks pass.
- `controls <out-dir> <json-out>` — synthetic open sheet with deliberately
  flipped faces + invalid-policy refusal attempts, exported through the
  actual `exportGlbChecked`; dumps raw mesh/layout JSON for the
  independent Python oracle (`tools/w70_controls_check.py`).
- `validate <glb> <json-out>` — read-only native `validateGlb` acceptance.
