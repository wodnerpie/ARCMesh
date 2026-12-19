# W71 integration (evaluation only)

Isolated build for W71: paired CPU verification of the **actual**
application GLB export (`arcmesh::app::surface::exportGlbChecked` in
the production CPU-only module `src/app/surface_export.cpp`, proven
for the preserve path in W70) under both the `preserve` policy and
the optional `watertight` policy, on fresh deterministic synthetic
ORIGINAL textured surfaces. See
`Docs/07_validation/w71_watertight_export.md`.

```text
cmake -S tools/w71_integration -B <W71_BUILD> -G "Visual Studio 17 2022" -A x64
cmake --build <W71_BUILD> --config Release --parallel --target w71_probe_cand
```

`<W71_BUILD>` must be under a fresh `D:/ARCMesh/W71-*` root, with
`TEMP`/`TMP` and the compiler working directory there too.

Targets: the exact unchanged W66/W65 stack (via `add_subdirectory`;
only `w65_geom_cand`/`w65_image` are linked), `w71_surface_export`
(the actual `surface_export.cpp`; CPU-only, no SYCL shim, no stubs,
no `surface_stage.cpp` link), and `w71_probe_cand`
linked against it. The evaluator scans the exe for GPU markers and
the linked library for the actual `exportGlbChecked` symbol.

Probe mode:

- `run <w71d1|w71p1> <out-dir> <json-out>` — builds six synthetic
  cases in C++ (closed icosphere; small vertex-star hole with some
  reversed observed faces; two separated spheres, one holed; a
  hemisphere-sized unsuitable hole; a non-manifold fin; two
  intersecting spheres), charts each with the production atlas,
  fills a deterministic UV-space texture, and exports every case
  through the actual `exportGlbChecked` under both policies.
  Watertight refusals are attempted onto a pre-written sentinel file
  (and, for the non-manifold case, a second absent path) which must
  not change. Raw mesh / layout dumps are written for the
  independent Python oracle (`tools/w71_oracle.py`).
