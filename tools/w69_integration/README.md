# W69 integration (evaluation only)

Isolated build for W69: verification of the **actual** application GLB
export (`arcmesh::app::surface::exportGlbChecked` in the unmodified
`src/app/surface_stage.cpp`) on synthetic CPU inputs. See
`Docs/07_validation/w69_actual_export_verification.md`.

```text
cmake -S tools/w69_integration -B <W69_BUILD> -G "Visual Studio 17 2022" -A x64
cmake --build <W69_BUILD> --config Release --parallel
```

`<W69_BUILD>` must be under a fresh `D:/ARCMesh/W69-*` root, with
`TEMP`/`TMP` and the compiler working directory there too.

Targets: the exact unchanged W66/W65 stack (via `add_subdirectory`),
`w69_surface_stage` (the actual `surface_stage.cpp`, compiled `/Gy`
against the compile-only SYCL type shim in `sycl_shim/`), and
`w69_probe_cand` (linked `/OPT:REF` so GPU-referencing functions in
`surface_stage.cpp` are dead-stripped and never executed; the evaluator
scans the exe for surviving GPU markers).

Probe modes:

- `genfield <w69d1|w69p1> --gen-out <path>` — fresh two-sphere AMTS field.
- `texture <ply> <glb-out> <json-out>` — PLY → production atlas/bake/
  evaluation → actual `exportGlbChecked("preserve")` → native validation
  + exact multiset round-trip checks. Exits 0 iff structural checks pass.
- `controls <out-dir> <json-out>` — synthetic open sheet with deliberately
  flipped faces + invalid-policy refusal attempts, exported through the
  actual `exportGlbChecked`; dumps raw mesh/layout JSON for the
  independent Python oracle (`tools/w69_controls_check.py`).
- `validate <glb> <json-out>` — read-only native `validateGlb` acceptance.
