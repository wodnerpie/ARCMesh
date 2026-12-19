# W69 actual application export verification — precise blocker demonstrated

Evaluation record for the attempt to verify, in an isolated CPU target,
the **actual** application GLB export
(`arcmesh::app::surface::exportGlbChecked`, `src/app/surface_stage.cpp`)
instead of the W68 mirrored export.

Outcome: **infeasible as specified** (clean CPU-isolated link). The
actual translation unit compiles and links its CPU export path
correctly, but it cannot be linked into a CPU-only executable without
either GPU objects or fake stubs, both excluded by the task. The W69
probe/evaluator/freeze/controls files are written, compile-validated,
and ready — they cannot run until the production TU structure changes
(next step below). No GLB was produced in W69; the W68 90/90 mirrored
record stands unamended and was not rerun.

Compliance: new files only under `tools/w69_*` and this report; no prior
file, `AGENTS.md`, or production source edited; nothing deleted
(including temp/test evidence); no installs/downloads/commits/pushes;
no GPU code executed (no GPU TU was ever built or run); no
reconstruction and no real/closed/reserved/W5/blind inputs. All builds,
compiler working directories, `TEMP`/`TMP` and outputs are under
`D:/ARCMesh/W69-diag-20261212/` (CMake build + evidence) and
`D:/ARCMesh/W69-shimprobe-20261212/` (link experiments). No promotion.

## The precise blocker

`src/app/surface_stage.cpp` defines, in one translation unit, both the
CPU export (`exportGlbChecked`/`exportGlb`, lines 704–775) and the GPU
device paths (`sweepViewDepth` calling `sweepPlanesGpu`;
`fuseDepthMapsDevice` calling `fuseViewsGpu` and
`planGpuHostConversion`). Linking the actual TU into `w69_probe_cand`
fails with exactly six unresolved externals, all referenced from
never-called functions in that TU:

| symbol | referenced from | definition |
|---|---|---|
| `arcmesh::sweepPlanesGpu` | `surface::sweepViewDepth` | `src/gpu/sweep.cpp` (SYCL) |
| `arcmesh::fuseViewsGpu` | `surface::fuseDepthMapsDevice` | `src/gpu/fusion.cpp` (SYCL) |
| `arcmesh::planGpuHostConversion` (×2 overloads) | `surface::fuseDepthMapsDevice` | `src/gpu/fusion.cpp` (SYCL TU) |
| `arcmesh::cameraForImage` | `app::dense::loadLevelView` (inline, via `surface::loadView`) | `src/colmap/model.cpp` (CPU) |
| `arcmesh::resolveImagePath` | `app::dense::loadLevelView` | `src/colmap/model.cpp` (CPU) |

The two COLMAP symbols are CPU-resolvable (proven: adding the actual
production `src/colmap/model.cpp` object reduces the failure to exactly
the four GPU symbols — evidence `icxlink.log`). The four GPU symbols
have no CPU implementation; satisfying them requires building the SYCL
GPU translation units (rejected: GPU toolchain work and a GPU/SYCL
binary, failing the preserved W68 `binary:no_gpu_markers_in_exes` gate
and the CPU-isolated target requirement) or stub definitions
(rejected: fake stubs, explicitly forbidden).

Dead-stripping does not rescue the link. Exhaustive experiments
(below) show that neither MSVC `link /OPT:REF` (with `/Gy`,
`/INCREMENTAL:NO`, `/DEBUG:NONE`, optional EH/CFG variants, or `/GL` +
`/LTCG`) nor Intel `lld-link /OPT:REF` discards the unreferenced
external-linkage functions `sweepViewDepth` /
`fuseDepthMapsDevice` / `loadView` when they reference undefined
symbols: the linkers report the undefined references instead of
discarding the sections. A minimal reproduction (one used + one unused
function referencing an undefined external) fails identically under
every variant, while the same unused function *is* discarded when the
external is defined — confirming the retention is the
undefined-reference check on archive-member sections pulled in for
`exportGlbChecked`, not anything about this codebase's code.

## Experiments (all measured; see Timings)

1. **MSVC + compile-only SYCL shim compiles the actual TU.** A
   four-type shim (`tools/w69_integration/sycl_shim/sycl/sycl.hpp`: empty
   `sycl::device/queue/event/handler`) lets MSVC `cl /Gy` compile the
   unmodified `surface_stage.cpp` (0 errors, 3.318 s). The W61 overlay
   header must precede `src` (overlay `MeshStats` inside `Mesh` differs
   in size from production; mixing across the `ExportResult` boundary
   would corrupt copies).
2. **CMake candidate build fails at the probe link** with the six
   `LNK2019` errors above (`LNK1120: 6 externes non résolus`), 44.041 s.
   Everything else (full W66/W65 stack, `w69_surface_stage.lib`, and
   `w69_probe.cpp` itself) compiles.
3. **Direct object link** (MSVC obj + geometry libs, `/OPT:REF
   /OPT:ICF`, `/MAP`) fails identically; `/Zi-` is not a valid negation
   (warning D9002, no-op); `/GL`+`/LTCG` fails identically (LNK2001 ×6).
4. **Tiny reproduction** isolates the linker behaviour across variants:
   `/Gy`+`/EHsc`, `/EHs-c-`+`/GR-`, `/guard:cf-`, explicit `/Zi`,
   `/DEBUG:NONE`, direct-obj and via-lib, `/INCREMENTAL:NO` — all retain
   the unused function and error. `/IGNORE:2019` is invalid (LNK1147:
   not an ignorable warning). With the external *defined*, the unused
   function is discarded (absent from the link map), proving section
   discarding itself works.
5. **`lld-link` (Intel 2026.1) `/OPT:REF`** also refuses the undefined
   reference from `unused_function`, for both MSVC- and icx-cl-compiled
   objects.
6. **`icx-cl` (local toolchain)**: without the oneAPI environment it
   cannot find `sycl/sycl.hpp` (fatal error, exactly as a local-toolchain
   branch would predict); with `setvars.bat` it compiles the actual TU
   host-mode in 7.223 s. Linking that object (plus the real CPU
   `model.cpp` object) still fails with exactly the four GPU externals
   — retention is linker-side and compiler-independent.
7. **Freeze attempt aborts fail-closed**: `w69_freeze.py` exits 1
   writing nothing (`missing 1 required file(s):
   …/Release/w69_probe_cand.exe`, 1.161 s; the freeze-attempt
   directory was never created). No prospective run occurred; no
   threshold was tuned (there is no measurement to tune on) and nothing
   was retried after a freeze, because no freeze succeeded.

Rejected routes, with reasons: linking real SYCL GPU objects (GPU
toolchain build + GPU/SYCL binary; violates the CPU-isolated target
and the preserved no-GPU-markers gate); stub definitions for the four
GPU symbols (forbidden fake stubs, and they would be present-but-dead
GPU symbols in the binary); editing production to split the TU
(outside W69 scope — see next step).

## W69 files written (ready, compile-validated, not run)

- `tools/w69_integration/CMakeLists.txt` — pulls the exact W66/W65
  stack; builds the actual `surface_stage.cpp` as `w69_surface_stage`
  (`/Gy`, shim-first + W61-overlay-first includes) and links
  `w69_probe_cand` with `/OPT:REF`. Only the final probe link fails.
- `tools/w69_integration/w69_probe.cpp` — `genfield` (disjoint specs
  `w69d1`/`w69p1`), `texture` (PLY → production atlas/bake/evaluation →
  **actual `exportGlbChecked("preserve")`**; contains no
  `orientMeshConsistent(mesh)` call and no `writeGlb(` — the evaluator
  gates on this), `controls` (7×6 open sheet, every 4th face from 1
  flipped in the raw mesh; production atlas; deterministic UV texture;
  actual preserve export; invalid policies `bogus-policy` and `""`
  expecting clean `std::invalid_argument` refusal with no file; raw
  mesh hash before/after), `validate`. Compiles cleanly (build log).
- `tools/w69_integration/sycl_shim/sycl/sycl.hpp` — compile-only shim.
- `tools/w69_freeze.py`, `tools/w69_evaluate.py` — W68 fail-closed
  preflight pattern, adapted: single actual-export arm (no mirrored
  base/cand GLB parity; PLY byte parity retained), W68 fidelity
  thresholds unchanged plus control thresholds
  (`controlTextureFlippedMaxError`/`Unflipped` = 0.03), W29
  largest-fraction gate separate and unchanged, predeclared disjoint
  specs/pattern `w69-smooth-sin-checker-v1`, GPU-marker + actual-symbol
  binary gates. Preflight/freeze/evaluation were **not** executed
  beyond the aborting freeze attempt above.
- `tools/w69_glb_strict.py`, `tools/w69_blender_check.py` — W68
  independent strict parser / Blender CPU import check adapted to W69
  specs and pattern constants. Not executed in W69 (no GLB exists).
- `tools/w69_controls_check.py` — independent open-sheet oracle
  (exact position→UV correspondence, triangle bijection/no inferred
  faces, winding repair on flipped faces, boundary preservation,
  texture on flipped faces vs unflipped control group). Not executed.

GLB paths in W69: **none** — no GLB was produced, because the only
export path W69 permits (the actual `exportGlbChecked`) cannot link.
The W68 prospective GLB (`D:/ARCMesh/W68-prospective-20261212/results/…`)
remains the latest textured-GLB evidence, via the mirrored export; W69
does not amend it.

## Evidence and hashes

`D:/ARCMesh/W69-diag-20261212/evidence/` contains `icxlink.log` (the
4-external isolation), `cmake-build-link-fail.log` (6 externals,
incremental retry), `freeze-attempt.log`, and LF `SHA256SUMS`
(3 entries, 0 CR bytes, `sha256sum -c` re-verified rc 0, 3 OK; file
SHA-256 `37f0c5eddf03dcc9fb6f54665311d87e017db77f3f5b23f4def0ae3a2878ae1c`).
Link-experiment objects/maps/scripts are preserved under
`D:/ARCMesh/W69-shimprobe-20261212/` (not in that sums file).

## Timings

Every non-trivial shell command was wall-timed (bash `time`). Major
commands: full CMake build 44.041 s (slowest measured shell command),
icx-cl actual-TU compile with oneAPI env 7.223 s, MSVC shim compile
3.318 s, configure 2.190 s, icx link isolation 3.900 s (+3.871 s
evidence rerun), freeze attempt 1.161 s, incremental build retry
0.974 s, and 15 tiny-link experiment batches of 1.461–4.070 s each.
Total timed shell time ≈ **99.5 s** (plus certainly-short
grep/dumpbin/hash/ls commands, and excluding one initial misquoted
`cmd` probe that hung on shell quoting, produced no output, and was
terminated — it measured nothing).

## Decisive next step (parent decision; not executed here)

**Split the production TU.** Move `exportGlbChecked`/`exportGlb` (and
the `GlbRequest`/`ExportResult` declarations) from
`src/app/surface_stage.cpp` into a CPU-only translation unit (e.g.
`src/app/surface_export.cpp`) that includes only geometry headers, and
leave the GPU sweep/fusion functions in `surface_stage.cpp` (declarations
stay in `surface_stage.h` or move with their definitions). This is a
production edit, outside W69's no-production-edits scope, so W69 did
not make it. With that split, the W69 files as written should link
cleanly (the export TU then has no GPU references at all), and the
frozen prospective run — actual preserve export, strict parsing,
Blender import, open-sheet winding-repair controls, invalid-policy
refusal — can proceed unchanged. Until then, the next significant
remaining release blocker is exactly this TU structure: isolated CPU
verification of the actual application export is impossible without
GPU objects or stubs, and the mirrored W68 evidence is the strongest
GLB evidence available.
