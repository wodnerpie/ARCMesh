# W96 evaluation: targeted production GLB completeness hardening (prospective 140/140)

CPU-only hardening on top of the parent-verified W95 production export
(380/380 `NORMAL_REPAIR_PRODUCTION_CONFIRMED`; that historical verdict
is preserved and not re-judged). W96 changes production code only in
`src/app/surface_export.cpp`, `src/geometry/glb.cpp`/`.h` and their
tests. No release claim.

## Answer in one paragraph

The three gaps are closed. (1) The normal-repair split append is now
preflighted for total mesh/atlas capacity with subtraction-safe
arithmetic before any copy; exceeding the uint32 limit refuses through
the existing `ExportResult.ok == false` sentinel before any write, so
the old silent per-append `break` can no longer publish a partial
repair (unit boundary arithmetic is pinned without large allocations).
(2) `validateGlb` summed winding now scans **every** nondegenerate
primary triangle in the W95 packed arithmetic and retains the exact
first-failure error `triangle N winds against its vertex normals`;
majority-only faces are counted over the whole scan in the new
`GlbValidation::majorityOnlyTriangles` diagnostic and are **not**
errors, so structurally valid legacy GLBs still validate. (3) The
primary triangle-list count checks (multiple of 3, non-empty) moved
into common `resolveMesh` with unchanged messages and precedence, so
`readGlbGeometry` now also rejects trailing 1/2 indices and an empty
primitive. On the single frozen prospective suite (9 seam exports
with byte parity against the preserved W95 exporter, 9 raw validator
fixtures checked against an independent python full-scan oracle, 4
derived malformed-count cases in both paths, 14 capacity cases) all
**140/140** gates pass (`GLB_COMPLETENESS_CONFIRMED`), finalized
W88-strict and independently post-exit verified.

## Production change (vs preserved pre-edit bytes)

Pre-edit originals (exact bytes, SHA-256 and the tracked git diff) are
preserved at `D:/ARCMesh/W96-20261213-012554/preserved/`, taken before
any W96 edit; scoped unified diffs vs preserved are at
`D:/ARCMesh/W96-20261213-012554/diff-vs-preserved/`
(`src_app_surface_export.cpp.patch` 3,013 B,
`src_geometry_glb.cpp.patch` 6,736 B, `src_geometry_glb.h.patch`
2,361 B, `tests_app_surface_export_tests.cpp.patch` 4,507 B,
`tests_geometry_glb_tests.cpp.patch` 14,490 B).

| file | change | preserved SHA-256 | current SHA-256 | newlines |
|---|---|---|---|---|
| `src/app/surface_export.cpp` | `detail::splitCapacityFits` + preflight refusal before split copies; silent break removed | `322eebee…cc4` | `dbcb43c1…5a` | CRLF (pure) |
| `src/geometry/glb.cpp` | count checks in `resolveMesh`; full-scan packed summed winding + majority-only counting in `validateGlb` | `511aaae0…d2` | `54c2f6d6…e8` | LF (pure) |
| `src/geometry/glb.h` | `majorityOnlyTriangles` field + full-scan/majority scope documented | `02ab6e05…8c7` | `c78bb39d…2e6` | CRLF (pure) |
| `tests/app/surface_export_tests.cpp` | capacity boundary table (14 cases) + repaired-file majority diagnostic asserts | `0f373795…dd` | `dcee0c03…6b` | LF (pure) |
| `tests/geometry/glb_tests.cpp` | slot 63/64/last summed winding, majority-only (early/late/passing/degenerate/sum+majority), malformed counts 34/35/0 + precedence; cube/sphere majority asserts | `88e000f7…a6` | `ee7e45a3…589f5` | CRLF (pure) |

Semantics, precisely:

- **Capacity.** `detail::splitCapacityFits(mesh, atlas, splits)` is
  false if either base count already exceeds `UINT32_MAX`, else
  `splits <= UINT32_MAX - base` on both sides (subtraction-safe; a
  final count of exactly `UINT32_MAX` fits, assigning last index
  `UINT32_MAX - 1`). `exportGlbChecked` evaluates it on the export
  (oriented/filled) mesh/layout before copying anything; on failure
  it returns `ok == false` with a refusal naming the split count and
  both base counts, and `writeGlb` is never reached — a pre-existing
  output file is untouched and the caller's raw mesh/atlas are
  unchanged (the reconstruct caller already keeps the previous
  published GLB pair on any `!ok`). No public testing knob was added:
  the helper stays in the `.cpp` under `detail`, and the test declares
  its prototype.
- **Full-scan winding.** For every nondegenerate primary triangle:
  positions are the stored float32 values widened to double, edges and
  the cross product are double, the geometric normal is normalized in
  double, and corner dots use `double(float32 normals)` — the W95
  packed repair arithmetic. The first triangle with dot sum not > 0
  produces the original error string (full scan completes first so
  the majority diagnostic is whole-file). Majority-only triangles
  (sum > 0, fewer than 2 positive dots) increment
  `majorityOnlyTriangles` and never affect `ok`. Degenerate triangles
  are skipped by both predicates, as before. The inferred-fill
  primitive is not winding-checked (unchanged contract), and
  `writeGlb`, topology, repair predicates and shading are unchanged:
  existing valid exports validate identically (cube and the
  140,800-triangle sphere assert `majorityOnlyTriangles == 0` under
  the full scan) and W95 seam exports are byte-identical (below).
- **Counts.** `resolveMesh` now ends with the primary count checks
  (`index count N is not a multiple of 3`, `the primitive has no
  triangles`, verbatim), after all structural/material/scene checks
  and therefore before both callers' index-value scans — exactly the
  precedence `validateGlb` had, now shared with `readGlbGeometry`.
  W94 reserved/range per-element checks and the fill-primitive count
  check are untouched.

## Native regression (red first, then green)

Red (pre-fix production, MSVC Release, isolated W96 build/cwd):
slot 63 already rejected; **slot 64 validated clean** ("a corrupted
GLB validated clean", rc 1); with the malformed-count case run first,
**`readGlbGeometry` accepted one trailing index** (rc 1); the capacity
table failed to link (`splitCapacityFits` unresolved, LNK2019) as the
new-API red for the helper/counter assertions.
Green: `arcmesh_glb_tests` **All passed** (1.559 s, incl. W96 slot
63/64/last, majority-only early/late with counter 1 and ok, passing
one-negative counter 0, slot-0 sum failure with a later majority-only
face still counted, degenerate late skipped counter 0, malformed
34/35/0 rejected by validator *and* reader with count-before-value
precedence, and all pre-existing PNG/GLB/W68/W94 suites);
`arcmesh_surface_export_tests` **ALL PASS failures=0** (0.336 s,
55 assertions incl. 14 capacity boundary cases and the W95
majority/sum/pass/sliver/65535/watertight/malformed cases, with
repaired files asserting `majorityOnlyTriangles == 0`).

Cleanup-disabled generated copies (unchanged
`tools/w65_make_test_copies.py`; 4 marching-cubes cleanup lines
disabled in generation, 0 in the selected modules) against the
rebuilt production libraries, run from a fresh W96 cwd: atlas, bake,
glb, raster, mesh_orient copies all pass (0.737 / 1.696 / 1.430 /
0.602 / 0.155 s).
Application build (oneAPI `icx-cl` 2026.1.0, Ninja, RelWithDebInfo,
workbench off, compile/link only, binary not executed):
`arcmesh.exe` linked under
`D:/ARCMesh/W96-20261213-012554/build-oneapi2/` (78.901 s for the
configure+build shell; only pre-existing deprecation warnings). A
first configure attempt without the oneAPI `setvars` environment
failed on `libircmt.lib` and a mis-invoked cmd exited immediately;
both are recorded in the timing list below, neither touched sources.

## Prospective run (single, frozen): 140/140, GLB_COMPLETENESS_CONFIRMED

Freeze `D:/ARCMesh/W96-prospective-20261213/FREEZE.json` (83 files,
SHA-256 `9ccf775c3bf64ce95600c274a595ec9987bca3d9bd51532a9c893c7a32430075`)
verified zero-launch (`--preflight-only` PASS, 0.385 s); prospective
controls generated by the frozen generator and spec-preflighted
before any probe launch; 9 seam + 9 raw fixtures, 4 derived
malformed files and the 14-case capacity table evaluated once.
Results finalized W88-strict (stages `preflight -> run -> finalize`,
93 manifest entries, manifest SHA-256
`956378391ac2c344eb3a58a5930f755989d731bff2cb6b4c31fe5ec2e84f3110`,
STAGES SHA-256
`cc5db163b6a47975ab1107559b4a9a485fe45b4233a69c351b434b9e25684fc4`,
summary SHA-256
`ce48827638f71f3bfa7c70bafd5d8f901573628fdd7c93a8c4d5c14644efd534`)
and independently post-exit verified (`tools/w96_verify.py` via
`w88_verdict.strict_loads`: manifest 93/93, freeze re-hash 83/83
problems 0, verdict `GLB_COMPLETENESS_CONFIRMED` 140/140). A dev
rehearsal on disjoint dev parameters reached the same 140/140
(`D:/ARCMesh/W96-20261213-012554/diag/results-dev/`; its first run
exposed a harness-only defect — malformed counts patched *up* from a
15-index source overflowed the bufferView — fixed by patching down
from the 210-index `raw_slot64_sum` file before freeze; no production
code changed between dev and prospective).

Seam parity (baseline = preserved W95 `surface_export.cpp`,
candidate = W96 production; common current `glb.cpp`): **byte-identical
SHA-256 on all 9 fixtures**, full-scan majority/sum 0 on both files,
expected splits (0/2/2/1/2/0/2 preserve+crossing, 0/1 watertight),
`majorityOnlyTriangles` 0 on every repaired/no-op file, caller
checksums unchanged, per-corner position/UV/PNG and welded topology
equal, watertight fill (both fixtures) present with 2 triangles and
identical fill data/materials/extras. `split_cross_65536` (65,534 +
2 splits -> UINT32) is likewise byte-identical: the capacity
preflight passes and changes no reachable small export.

Raw validator/reader (oracle = python full scan; old = first-64):

| label | new validator | majority-only | old validator | reader |
|---|---|---|---|---|
| raw_pass | ok | 0 | ok | accepts |
| raw_slot63_sum | `triangle 63 winds…` | 0 | same error | accepts geometry |
| raw_slot64_sum | `triangle 64 winds…` | 0 | **ok (blind spot closed)** | accepts geometry |
| raw_last_sum | `triangle 92 winds…` | 0 | **ok (blind spot closed)** | accepts geometry |
| raw_majority_slot1 | ok | 1 | ok (invisible) | accepts |
| raw_majority_late | ok | 1 | ok (invisible) | accepts |
| raw_degenerate_late | ok | 0 | ok | accepts |
| raw_passing_negative | ok | 0 | ok | accepts |
| raw_sum_and_majority | `triangle 0 winds…` | 1 | same error | accepts geometry |

All raw fixtures have clear packed margins (no sensitive slots).
Malformed (derived from `raw_slot64_sum`, counts patched down from
210): validator and reader both report exactly `index count 34/35 is
not a multiple of 3` / `the primitive has no triangles`; the
34-plus-bad-first-element case still reports the count in both paths
(no index-value message), i.e. count precedence and the W94 scans
behind it are intact. Capacity: all 14 frozen boundary cases match
the candidate probe (final `UINT32_MAX` fits; one past, either side
alone, and already-over-limit bases refuse).

## Limitations (explicit)

- `readGlbGeometry` still does not winding-check (by design,
  unchanged): a summed-failure GLB is rejected by `validateGlb` and
  accepted as geometry by the reader. W95-era blind spots are closed
  for validator consumers; reader consumers must call `validateGlb`
  for winding.
- Majority-only faces validate `ok` by design (legacy compatibility);
  they are observable only via `majorityOnlyTriangles`. A consumer
  that ignores the counter remains blind to that predicate, exactly
  as disclosed in `glb.h`.
- The capacity refusal is reachable in production only near
  4 billion vertices; it is gated by pure-arithmetic unit tests and
  the frozen probe table, not by a hostile-scale fixture (no huge
  allocation was made anywhere).
- Packed margins in the <=1e-6 sensitive tier can still disagree
  under other consumers' normal storage; the raw prospective fixtures
  avoid that tier by design and the candidate introduces no new
  disagreement.
- `arcmesh` was compile/link-verified only and not executed; suites
  that execute reconstruction were not run (per scope).
- `tools/__pycache__/w96_*.pyc` bytecode from harness imports is
  retained untouched; nothing was deleted anywhere.

## Files

| file | bytes | SHA-256 |
|---|---|---|
| `src/app/surface_export.cpp` | 13,029 | `dbcb43c1d850d8923433c8b548022087648d922f75f68701d1c52364e457785a` |
| `src/geometry/glb.cpp` | 96,687 | `54c2f6d63ef1bfbba07799347a264bcdb272d763350969a29868ec3b1c9e36e8` |
| `src/geometry/glb.h` | 5,795 | `c78bb39d6ae5dbd79071950399e0197f65065c15efdb5edf843e69a6c22e6a7e` |
| `tests/app/surface_export_tests.cpp` | 25,268 | `dcee0c039315994a6b57fe677db01d223bb26d67cc525ba85c28d77081e8de6b` |
| `tests/geometry/glb_tests.cpp` | 114,609 | `ee7e45a3d32aa4a100792dafb500bef54e1153f931e67032e3845dbb415589f5` |
| `tools/w96_make_controls.py` | 12,216 | `43b9daec8bf05f67b78a537685494cd984bbc00aa008f1a3f45902e97ca846c5` |
| `tools/w96_analyze.py` | 11,944 | `6287b349cb53b8f605397145e3e70706a00ddbfb7b4df10fb776bb8459bad4c9` |
| `tools/w96_evaluate.py` | 28,917 | `85527efb66d5beb31c5079b1ed4559d4b0c588a70014b418b5e659b2fb536b83` |
| `tools/w96_freeze.py` | 4,206 | `00e5d9ba342e645c128ae018e7a44bfca34c99741997b04b96ca4eb22176d655` |
| `tools/w96_verify.py` | 2,301 | `c4eb536205556092de9e9eb619a6e057a7054a752ce3c64c4b6f15427bcdb488` |
| `tools/w96_integration/CMakeLists.txt` | 6,665 | `c90fbea64325bf5278567a7be05f93adceedff351850b9ff309ac9e4b3dacbb2` |
| `tools/w96_integration/w96_probe.cpp` | 20,858 | `31d8b569aa6527cc50305a7408a5932e2a8aef10d344279d398e6de4bdb38d81` |
| `Docs/07_validation/w96_preregistration.md` | 9,908 | `ce156327fbc557a64e84012df3fd846dabb6602d04df415ead005799af1bded8` |
| `Docs/07_validation/w96_evaluation.md` | (this report) | — |
| `D:/ARCMesh/W96-prospective-20261213/FREEZE.json` | — | `9ccf775c3bf64ce95600c274a595ec9987bca3d9bd51532a9c893c7a32430075` |
| `D:/ARCMesh/W96-prospective-20261213/results/summary.json` | — | `ce48827638f71f3bfa7c70bafd5d8f901573628fdd7c93a8c4d5c14644efd534` |
| `D:/ARCMesh/W96-prospective-20261213/results/SHA256SUMS` | — | `956378391ac2c344eb3a58a5930f755989d731bff2cb6b4c31fe5ec2e84f3110` |

Existing edited files keep their original newline style (CRLF-pure
or LF-pure, verified per file); new `tools/w96_*`, test-section and
Docs files are LF. Prospective GLBs/specs are retained under
`D:/ARCMesh/W96-prospective-20261213/results/`; dev evidence,
preserved originals, logs and diff-vs-preserved patches under
`D:/ARCMesh/W96-20261213-012554/`.

## Commands and timings

Wall-timed foreground shells (`time.time()` around each shell;
`TMP`/`TEMP`, build dirs and test cwds all under the W96 roots):
preserve 0.714 s; main configure (red) 3.404 s; red glb build
37.070 s; red glb run 1.318 s (rc 1, slot-64 blind spot); red glb
rebuild 3.584 s; red glb run 2 (counts first) 1.353 s (rc 1, reader
accepted a trailing index); red surface build 4.769 s (rc 1,
`splitCapacityFits` link failure); green incremental build 11.728 s;
green glb run 1.559 s; green surface run 0.336 s; dev controls check
0.471 s; integration configure 3.147 s; **integration build (probes +
5 generated-copy suites) 53.314 s**; generated-copy runs atlas
0.737 s / bake 1.696 s / glb 1.430 s / raster 0.602 s / mesh_orient
0.155 s (total 4.620 s); dev evaluate (harness-defect run) 2.223 s;
dev evaluate (fixed source) 2.110 s, 140/140; prospective controls
design check 0.510 s; oneAPI configure without setvars 3.031 s (rc 1,
`libircmt.lib`) + mis-invoked cmd 0.142 s; **oneAPI configure+build
`arcmesh` 78.901 s — slowest single shell**; prospective configure
3.118 s; prospective build 45.484 s; freeze 0.362 s; preflight-only
0.385 s; single prospective run 2.659 s shell / 2.104 s internal;
post-exit verify 0.314 s; diff generation 0.179 s. Total timed shell
time for the major commands above approx. 267 s plus
certainly-short inspections.

```text
cmake -S . -B D:/ARCMesh/W96-20261213-012554/build-main -A x64
cmake --build D:/ARCMesh/W96-20261213-012554/build-main --config Release --target arcmesh_glb_tests arcmesh_surface_export_tests
cmake -S tools/w96_integration -B D:/ARCMesh/W96-20261213-012554/diag/build -A x64
cmake --build D:/ARCMesh/W96-20261213-012554/diag/build --config Release --target w96_probe_base w96_probe_cand w96_atlas_tests_copy w96_bake_tests_copy w96_glb_tests_copy w96_raster_tests_copy w96_mesh_orient_tests_copy
python tools/w96_evaluate.py dev --root D:/ARCMesh/W96-20261213-012554/diag --base-exe D:/ARCMesh/W96-20261213-012554/diag/build/Release/w96_probe_base.exe --cand-exe D:/ARCMesh/W96-20261213-012554/diag/build/Release/w96_probe_cand.exe
cmake -S tools/w96_integration -B D:/ARCMesh/W96-prospective-20261213/build -A x64
cmake --build D:/ARCMesh/W96-prospective-20261213/build --config Release --target w96_probe_base w96_probe_cand
python tools/w96_freeze.py --root D:/ARCMesh/W96-prospective-20261213 --build-dir D:/ARCMesh/W96-prospective-20261213/build
python tools/w96_evaluate.py prospective --root D:/ARCMesh/W96-prospective-20261213 --base-exe D:/ARCMesh/W96-prospective-20261213/build/Release/w96_probe_base.exe --cand-exe D:/ARCMesh/W96-prospective-20261213/build/Release/w96_probe_cand.exe --preflight-only
python tools/w96_evaluate.py prospective --root D:/ARCMesh/W96-prospective-20261213 --base-exe D:/ARCMesh/W96-prospective-20261213/build/Release/w96_probe_base.exe --cand-exe D:/ARCMesh/W96-prospective-20261213/build/Release/w96_probe_cand.exe
python tools/w96_verify.py --root D:/ARCMesh/W96-prospective-20261213
```

Compliance: edits only in `src/app/surface_export.cpp`,
`src/geometry/glb.cpp`/`.h`, `tests/app/surface_export_tests.cpp`,
`tests/geometry/glb_tests.cpp`, plus new `tools/w96_*` (including
`tools/w96_integration/`) and `Docs/07_validation/w96_*.md`; no prior
tool/evidence/`AGENTS.md` edits; nothing deleted (the failed
oneAPI configure directory `build-oneapi/` under the W96 root is
retained untouched alongside `build-oneapi2/`); no
installs/downloads/commits/pushes; CPU only (oneAPI build
compile/link only, binary not executed; no Blender, no GPU); no
reconstruction/bake (procedural textures only); no
real/closed/reserved/W5/blind or past prospective inputs (all
fixtures fresh W96 specs; baseline exporter is the preserved W95
production TU, prospective parameters disjoint from W92–W95); no
background shells, subagents or user questions. W95's
`NORMAL_REPAIR_PRODUCTION_CONFIRMED` (380/380) verdict and all
earlier verdicts are preserved historical evidence; the W96 verdict
above is descriptive of this suite only and makes no release claim.
