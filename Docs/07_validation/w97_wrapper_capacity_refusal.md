# W97 evaluation: GLB wrapper no longer swallows the capacity refusal

Focused bugfix on the parent-verified W96 production export. No release
claim.

## Bug and fix

`exportGlbChecked` (W96) refuses the normal-repair append preflight with
`ExportResult.ok == false` before any write. The unchecked wrapper
`exportGlb` forced `preserve` and then blindly returned
`exportGlbChecked(...).report`, so a capacity refusal produced a default
(zero) report and no file, while `src/app/texture.cpp:526` proceeded as if
the export had succeeded.

The wrapper now keeps its interface and forced `preserve`, but when the
checked result has `ok == false` it throws `std::runtime_error` carrying
the checked refusal verbatim. Writer exceptions already propagated and
still do. Implementation (`src/app/surface_export.cpp`): the former
checked body now lives in `detail::exportGlbCheckedWithLimit(..., vertexLimit)`,
and `detail::exportGlbWithLimit` is the wrapper (force preserve, throw on
`!ok`, else return the report). Production `exportGlbChecked`/`exportGlb`
delegate with the uint32 limit, so the tested propagation code is the
production code; the refusal message at the production limit is unchanged
(`limit 4294967295`). `detail::splitCapacityFits` keeps its W96 signature
and semantics, now delegating to `splitCapacityFitsWithin`. The detail
seam is declared only in the test TU (the W96 `splitCapacityFits`
precedent): no public header, runtime or request knob was added.
`surface_export.h` documents the throwing contract.

Caller handling was verified, not assumed: the only production caller of
`exportGlb` is `texture.cpp:526`, inside `execute()`, whose caller
`runTexture` catches `std::exception`, prints `Texture: <what>` and
returns 1 — so a refused export now fails the command with the original
capacity reason instead of printing a success report. `reconstruct.cpp`
already handles the checked seam correctly (catches exceptions, checks
`!ok`, records `export_attempt.json`, keeps the previous published GLB
pair) and is untouched.

## Red / green evidence

Preserved pre-edit bytes, hashes and tracked diffs of every existing file
touched (all three are untracked W95/W96 files) are at
`D:/ARCMesh/W97-20261213-014033/preserved/` (`preserve-meta.json`); scoped
diffs are under `.../diff-vs-preserved/`
(`src_app_surface_export.cpp.patch` 6,331 B,
`src_app_surface_export.h.patch` 1,761 B,
`tests_app_surface_export_tests.cpp.patch` 10,919 B; tests +182 lines,
insertions only).

- **Red (behavioural, actual wrapper symbol):** an isolated probe TU copy
  of the preserved `surface_export.cpp` with only the capacity limit
  reduced to 4 (3 base vertices + 2 splits = 5 > 4), linked against the
  current geometry/image libraries under the W97 root. Checked seam:
  `ok=false`, capacity refusal, output absent. Actual `exportGlb`:
  returned `bytes=0 vertices=0` with no throw (`FAILURES failures=3`,
  rc 1, `red-probe.log`). This is the reported swallow.
- **Green (committed suite):** `arcmesh_surface_export_tests` ALL PASS,
  failures=0, 72 assertions (incl. 17 new W97): checked seam at reduced
  limit 4 refuses with output absent; wrapper seam throws the checked
  refusal verbatim, sentinel byte-identical and absent output stays
  absent; limit 5 exactly fits and writes both splits; production
  `exportGlb` vs checked preserve are byte-identical with matching
  reports even with a bogus request policy (forced preserve), while
  checked still rejects a bogus policy; writer exception (zero-length
  normal) propagates through the production wrapper with sentinel intact.
- **Green (isolated actual symbol):** the same probe linked against a
  copy of the fixed production TU with only the two production delegation
  limits reduced to 4: checked refuses, actual `exportGlb` throws the
  original refusal, sentinel identical, absent stays absent
  (`ALL PASS`, rc 0, `green-probe.log`).
- **Existing suites:** `arcmesh_glb_tests` — "All GLB export tests
  passed" rc 0, run from a fresh W97 cwd (no cleanup).
- **Production app:** oneAPI `icx-cl` 2026.1.0, Ninja, RelWithDebInfo,
  workbench off: `arcmesh.exe` compiled and linked under
  `D:/ARCMesh/W97-20261213-014033/build-oneapi/`; binary not executed.
  Only pre-existing deprecation warnings; none from `surface_export.cpp`.

## Limitations

In production the capacity refusal is reachable only near 4 billion
vertices; it is exercised through the reduced-limit detail seam (committed
suite) and reduced-limit isolated TU copies (red and green probes), never
with a giant allocation. No new benchmark suite was added for this bug.

## Files

| file | bytes | SHA-256 | newlines |
|---|---|---|---|
| `src/app/surface_export.cpp` | 15,411 | `c541a56b2cd29f6c3bea861a19c538bf1258e2ff15aeff797fea58d05875e781` | CRLF (pure) |
| `src/app/surface_export.h` | 2,576 | `59e3635f4479ca2d80f301d375b9544dfed59bce78680f7d0904e66068b81e1c` | LF (pure) |
| `tests/app/surface_export_tests.cpp` | 34,652 | `2d2cc7e53ac7026a58b6610bb9e4ecdfc4d69db49b9f2de57c272463e67cb6b7` | LF (pure) |

Preserved originals: cpp 13,029 B
`dbcb43c1d850d8923433c8b548022087648d922f75f68701d1c52364e457785a` (CRLF);
h 2,024 B `60fd201e53ae46eea7bf1b6e19c262369cbe9b24b6f1a2b48e0b6d4959bcf3aa`
(LF); tests 25,268 B
`dcee0c039315994a6b57fe677db01d223bb26d67cc525ba85c28d77081e8de6b` (LF).

## Commands and timings

Wall-timed foreground shells (`TMP`/`TEMP`, build dirs and test cwds all
under `D:/ARCMesh/W97-20261213-014033/`): preserve 0.176 s; probe
configure 2.392 s; red probe build 36.064 s; red probe run 0.149 s (rc 1);
main configure 2.986 s; main build (surface + glb suites) 40.708 s;
surface run 0.288 s; glb run 1.334 s; fixed-probe configure+build 5.153 s;
fixed probe run 0.168 s; **oneAPI configure+build 78.224 s — slowest**;
diff/hash generation 0.710 s. Total of these timed shells approx. 168 s,
plus certainly-short inspections.

Compliance: edits only in `src/app/surface_export.cpp`,
`src/app/surface_export.h` (documentation), `tests/app/surface_export_tests.cpp`,
plus this new note. No edits to prior tools/evidence, `AGENTS.md` or
unrelated files; nothing deleted; no installs/downloads/commits/pushes;
CPU only (oneAPI build compile/link only, binary not executed, no GPU,
no reconstruction); no real/closed/reserved/W5/blind or past prospective
inputs (all fixtures are the in-memory synthetic ones from the existing
suite); no background shells, subagents or user questions.
