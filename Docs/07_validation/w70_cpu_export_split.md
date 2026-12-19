# W70 targeted production module split + CPU verification of actual GLB export

Evaluation record for the production split that W69 identified as the
decisive next step, and the first successful CPU-isolated verification
of the **actual** application GLB export:
`arcmesh::app::surface::exportGlbChecked` / `exportGlb`. No policy or
logic changed; the moved declarations and definitions are verbatim.

Compliance: preservation first (below); production edits limited to
`CMakeLists.txt`, `src/app/surface_stage.{h,cpp}` plus the new
`src/app/surface_export.{h,cpp}`; new diagnostic files only under
`tools/w70_*` and this report; no prior file, `AGENTS.md`, or W69 tool
edited; nothing deleted (including temp/test evidence); no
installs/downloads/commits/pushes; no GPU code executed (the app build
compiles/links SYCL TUs with the local oneAPI toolchain but the built
`arcmesh.exe` was never run); no reconstruction and no
real/closed/reserved/W5/blind inputs. All builds, compiler working
directories, `TEMP`/`TMP` and outputs are under fresh
`D:/ARCMesh/W70-*` roots. No W29 gate change and no release claim.

## Preservation (before any edit)

Exact bytes, hashes and the git diff of the dirty-WIP files were
copied first to `D:/ARCMesh/W70-split-20261212/preserved/`:

| file | bytes | SHA-256 |
|---|---|---|
| `CMakeLists.txt` (CRLF) | 46,150 | `2dff61a75432e7998d2f81d2c4e868d0199312893998da94c4db10e5fc625d1c` |
| `src/app/surface_stage.cpp` (CRLF) | 37,261 | `5e9dd2dd410231c772988203692cc520e5147cfa37bb9d55a78a99137e936853` |
| `src/app/surface_stage.h` (LF) | 46,429 | `57b5fa0d4aafe192677f9ddb9dbd3b9b618c07bcbdbdb1ed7dbf57f408688d2a` |
| `git-diff.patch` | 98,616 | `c001af70dffc0617904d8677e2812425a6403456c14da49d1fb6c7b9c2bf0814` |

LF `SHA256SUMS` there (4 entries, 0 CR bytes, `sha256sum -c` rc 0,
file SHA-256
`7604d665303646152fd0bfbe455a6d24cf3a3c18684bef7b3d8af22dff42487f`);
copies verified hash-identical to the originals before editing.

## The split (scoped diff vs preserved)

Patches in `D:/ARCMesh/W70-split-20261212/diff-vs-preserved/`:

- `src/app/surface_stage.h`: +1/−38. One `#include "surface_export.h"`
  added with the app-local includes; the `GlbRequest`, `ExportResult`,
  `exportGlbChecked` and `exportGlb` declarations removed. Existing
  callers (`texture.cpp`, `reconstruct.cpp`, `atlas_record.h`) keep
  compiling unchanged through the compat include.
- `src/app/surface_stage.cpp`: −72/−0. The two definitions removed;
  the GPU sweep/fusion paths (`sweepViewDepth`, `fuseDepthMapsDevice`)
  stay, untouched.
- `CMakeLists.txt`: +1/−1. `src/app/surface_export.cpp` added to the
  `arcmesh` executable sources next to `surface_stage.cpp`.

New CPU-only module, narrow includes only
(`geometry/{atlas,glb,marching_cubes,mesh_orient,texture}.h` plus
`<cstdint> <filesystem> <string> <vector>` in the header;
`<stdexcept> <string> <utility>` in the TU):

- `src/app/surface_export.h` (2,024 B, LF) — SHA-256
  `60fd201e53ae46eea7bf1b6e19c262369cbe9b24b6f1a2b48e0b6d4959bcf3aa`.
- `src/app/surface_export.cpp` (4,094 B, CRLF like the source TU) —
  SHA-256 `9870c70bdf9b560c264bd19b9cff3fe74fe823316672411b2f793ebedd3da429`.

Verbatim proof (scripted, against the preserved copies): the original
header block (lines 928–960, sha256 of the LF text
`4242e18a020556270b54add09486f1e49456cb0c1db9e6b81f38164e086964bb`) is
present byte-for-byte in `surface_export.h`, and the original
definition block (lines 704–775; LF-normalised sha256
`c8fec4bccc4acde4d6469d2554625e702d4dca17c571232804c917750d307568`) is
present in `surface_export.cpp` in both LF-normalised and raw-CRLF
byte form. `GlbRequest` no longer appears in `surface_stage.h` and
`exportGlbChecked` no longer appears in `surface_stage.cpp`. Final
hashes: `CMakeLists.txt`
`1c0ee3a820501762f724d8479626ad4615cd28b409315508b5238620aa911018`
(46,177 B), `surface_stage.h`
`3427ce68f7c955232524253a3f5ec14d2c74e2d8bea348955e11d76831230b19`
(44,753 B), `surface_stage.cpp`
`15207c71b8bda69bfdd9e41bfeb329702532f58dda10cb8c04d8353e1f425fd0`
(33,336 B). (`git diff` vs HEAD is far larger because all three files
carried unrelated WIP at preservation time; the patches above are the
W70 delta.)

## Builds

- **CPU diagnostic target** (`tools/w70_integration`, fresh W70 files
  reusing the W69 harness adapted: no SYCL shim, no stubs, no
  `surface_stage.cpp` link, no copied export body — the probe includes
  `surface_export.h` and calls the real `exportGlbChecked`). Links
  cleanly, which is exactly what W69 could not do: the export TU has
  no GPU references. Diag and prospective builds both rc 0.
- **App target** (root CMake, local oneAPI 2026.1 `icx-cl`
  20260617 + Ninja, RelWithDebInfo, under
  `D:/ARCMesh/W70-appbuild-20261212/`): configure + build of target
  `arcmesh` rc 0 in 52.448 s; `surface_export.cpp.obj` compiled
  (`[69/101]`) and linked into `arcmesh.exe` (23 MB, SHA-256
  `98fb1847af46ba837d205b906c039fe6a0c0d173358470e9b3a0299f0d40d9d0`),
  proving existing callers through `surface_stage.h` still compile.
  The exe was not executed.

Dev-harness incidents before the prospective freeze (production files
unchanged; thresholds never touched): the first dev freeze failed
preflight on a freeze/evaluator `note` mismatch; the first dev run
then exposed three W70-harness defects — the strict parser's pattern
constants had not been updated to the disjoint W70 pattern, the
evaluator read `cj["audit"]` instead of the probe's
`cj["rawMesh"]["audit"]` (a latent W69 bug, W69 never ran), and the
cmake gate matched `surface_stage.cpp` inside a comment. All three
were fixed in `tools/w70_*` only, re-frozen under fresh dev roots,
and the dev rerun passed 74/74 before the prospective freeze. No
change of any kind was made after the prospective freeze.

## Frozen method and prospective result

`tools/w70_integration/CMakeLists.txt` pulls the exact unchanged
W66/W65 stack via `add_subdirectory` and links only
`w70_surface_export` (the actual production TU, compiled against the
W61 overlay header like the candidate geometry library). Fields are
disjoint `w70d1` (dev) / `w70p1` (prospective) two-sphere specs;
pattern `w70-smooth-sin-checker-v1` (disjoint frequencies/phases,
same amplitude/checker regime, replicated exactly in
`tools/w70_glb_strict.py`). Thresholds are the W68/W69 frozen values
unchanged, including the control thresholds 0.03/0.03 and the W29
largest-fraction gate 0.99 reported separately. Flow per run: fresh
W60-supervised candidate/baseline workers from the generated field
(PLY byte parity), then the actual preserve export on the candidate
PLY, native `validateGlb` round-trip, independent strict parsing,
headless CPU-only Blender 5.2 factory import with isolated config,
open-sheet flipped-face controls with the independent oracle, and
invalid-policy (`bogus-policy`, `""`) refusal checks.

**Prospective `w70p1`: 74/74 primary gates pass, exit 0** (single
frozen run, 161-hash preregistration SHA-256
`c620b34159dfebbd492e6673aea20113bb827601af8638aaa6ee54071d5f32a9`,
zero-subprocess preflight PASS). Results under
`D:/ARCMesh/W70-prospective-20261212/results/` with LF `SHA256SUMS`
(150 entries, 0 CR bytes, mismatches 0, file SHA-256
`539636b3c4d71e6e220ed6c1e9a1013b08a7539ca170c62700d8a82371153171`).

| quantity | prospective value | gate |
|---|---|---|
| field / PLY | field `fb076f7d…`, PLY `91c9862c…` both arms (25,998 V / 51,988 F) | byte parity |
| atlas | 579×579, 93 charts, 3,946 dup verts, 172.5 tex/unit, distortion max 0.218 | valid, ≤ 0.25 |
| bake/metrics | coverage 1.000, leakage 0, sharpness 0.855 (248,460 pairs), seam mean 0.0115 | ≥ 0.99 / 0 / ≥ 0.80 / ≤ 0.08 |
| held-out (view 13) | 25,871 px, PSNR 35.276 dB, SSIM 0.9785, MAE 0.00821, holes 0 | ≥ 30 / ≥ 0.95 / ≤ 0.03 |
| GLB (actual export) | 1,518,336 B, 29,944 verts / 51,988 tris, PNG 246,650 B 579², SHA-256 `2dcf8807…ef49` | native validation ok, errors `[]`, max normal err 4.9e-08 |
| strict parser | minmaxErr 4.4e-10, winding 1.000000, welded 25,998 = PLY, boundary/non-manifold/misoriented 0, Euler 4, components [46,536, 5,452], vertex-pattern mean/median/p95 0.0209/0.0128/0.0706, frac<0.15 0.9877, volume rel-err 0.0006, PNG black 0.4068, 120,085 colours | all pass (W68 thresholds) |
| Blender 5.2 import | 1 object, 29,944 verts / 51,988 tris, 0 UV-out, normal-mismatch 0, image `baseColor` 579² packed sRGB, extent/vol/det exact | all pass |
| controls (open sheet) | 15/15 flipped faces repaired, exact position→UV (0 mismatches), triangle bijection 60/60, boundary 22 preserved, texture flipped max err 0.0034 / unflipped 0.0037, raw mesh hash unchanged | ≤ 0.03 each |
| invalid policies | `bogus-policy` and `""` both refused with clean `std::invalid_argument`, no file created | refusal |

Working GLB paths:

- `D:/ARCMesh/W70-prospective-20261212/results/glb/w70p1_cand.glb`
  (1,518,336 B, SHA-256
  `2dcf880792ba3affbc0edc614c88870199611328589432b3e8a008104d22ef49`)
- `D:/ARCMesh/W70-prospective-20261212/results/controls/controls.glb`
  (34,808 B, SHA-256
  `c9b77bff38e941c076dc96db5e45fddd71cb55cc43bf49decfb4cbfd44c5e4ef`)

Dev (`w70d1`) rehearsal, same frozen gates: 74/74 (26,892×53,776 PLY;
594×594 atlas; GLB 1,569,756 B / 30,758 verts; sharpness 0.861;
held-out 34.367 dB / 0.979 / 0.00914; controls identical verdicts) in
`D:/ARCMesh/W70-diag-20261212/results-dev2/`.

**W29 gate separately, unchanged:** prospective largest-component
face share 0.895130 (dev 0.897129) vs gate 0.99 — below by design
(intentional separated small sphere), not loosened, not in the 74,
not retried. W66 retained W29 values stand unchanged.

## Files

Production: `src/app/surface_export.h`, `src/app/surface_export.cpp`
(new); `src/app/surface_stage.h`, `src/app/surface_stage.cpp`,
`CMakeLists.txt` (minimal patches above). Diagnostics (new):
`tools/w70_integration/{CMakeLists.txt,README.md,w70_probe.cpp}`,
`tools/w70_freeze.py`, `tools/w70_evaluate.py`,
`tools/w70_glb_strict.py`, `tools/w70_blender_check.py`,
`tools/w70_controls_check.py`, and this report. No other repo file
was edited (the pre-existing `tools/__pycache__` W70 bytecode from a
compile check is untracked scratch, not evidence).

## Commands and timings

Every non-trivial shell command was wall-timed (bash `time`).
Slowest single shell command: the app build
(`cmd` batch: oneAPI setvars + configure + `arcmesh` target build)
**52.448 s**. Major commands: prospective build 42.872 s (configure
2.107 s), diag build 42.815 s (configure 1.917 s), app build 52.448 s,
prospective evaluator 14.187 s (internal 13.238 s; slowest internal
launch `blender:cand` 2.638 s), dev evaluators 13.931 s (first, rc 1,
harness defects above) and 14.324 s (74/74), freezes 1.193 s
(prospective) / 0.656–1.241 s (dev), preflights 0.683–0.725 s each,
preservation + split + sums/diffs < 0.7 s total. Total timed shell
time ≈ **191 s** (plus certainly-short grep/hash/inspection commands).

```text
(copies + git diff to D:/ARCMesh/W70-split-20261212/preserved/)          (0.237 s)
python D:/ARCMesh/W70-split-20261212/apply_split.py                       (0.109 s)
cmake -S tools/w70_integration -B D:/ARCMesh/W70-diag-20261212/build -G "Visual Studio 17 2022" -A x64   (1.917 s)
cmake --build <diag build> --config Release --parallel                   (42.815 s)
python tools/w70_freeze.py --root <diag prereg-dev3> --build-dir <diag>  (0.656 s, 161 hashes)
python tools/w70_evaluate.py --preflight-only …                          (0.691 s, zero launches)
python tools/w70_evaluate.py --dev … --out-root …/results-dev2           (14.324 s, 74/74)
<oneAPI batch: configure + build --target arcmesh (Ninja/icx-cl)>        (52.448 s, arcmesh.exe linked, not run)
cmake -S tools/w70_integration -B D:/ARCMesh/W70-prospective-20261212/build -G "Visual Studio 17 2022" -A x64  (2.107 s)
cmake --build <prospective build> --config Release --parallel            (42.872 s)
python tools/w70_freeze.py --root D:/ARCMesh/W70-prospective-20261212 --build-dir <prospective>   (1.193 s, 161 hashes)
python tools/w70_evaluate.py --preflight-only …                          (0.694 s, zero launches)
python tools/w70_evaluate.py --root D:/ARCMesh/W70-prospective-20261212 … --out-root …/results    (14.187 s, 74/74, exit 0)
```

## Limitations

Synthetic evidence only (synthetic fields, synthetic test cameras,
original RGB pattern; no photographs, COLMAP model, reconstruction or
real/closed/reserved/W5/blind input). The app-target build proves
compile/link compatibility of existing callers; it does not execute
the application. The `watertight` policy body moved verbatim but was
not exercised in W70 (preserve path only, as in W68/W69); invalid
policies are refused before any work, as the controls pin. No
production default changed and nothing is promoted.
