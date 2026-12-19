# RESULT — shipped-binary acceptance (`arcmesh` executable, CPU only)

> 🧠 **From Hindsight memory (Textured-GLB release correctness on retained dev evidence)** — the production fixes at the export seam (GLB index widths/reserved values, localised normal repair, whole-primitive winding validation, capacity-refusal propagation) and the atlas reuse keying (atlas.json bytes + parsed-mesh digest) that this workstream set out to prove through the shipped binary rather than through probes. All of it was re-verified against the code and by execution below; nothing here rests on memory alone.

## Verdict

The shipped `arcmesh` binary, built fresh from this tree and driven only
from its own command line, **does produce correct, trustworthy GLB output
on every CPU path exercised**, with one crash-class defect and three
smaller integration defects found by the proof and fixed (below). The
acceptance harness
(`tools/app_binary_acceptance/run_acceptance.py`, run against the fixed
binary) passes **148 integration gates + 19 quality gates, 0 failures**,
identically on two clean runs (`runA`, `runB`): every decisive artifact
hash (extract PLYs, analytic GLBs, flagship reconstruct GLB, both W66
adoption GLBs) is byte-identical across the two runs. Native CPU suites:
**34/34 CTest tests pass** (GPU-labelled suites excluded by the CPU-only
constraint), including a new regression for one of the fixes.

What the binary provably does now (all numbers independently re-derived
in Python by the harness, not taken from the binary's own arithmetic):

- **Analytic extract** (`extract` sphere/box/torus at resolution 48):
  PLY topology, signed volume (relative errors 0.0015 / 0.00093 /
  0.0064 vs analytic volumes) and distance-to-surface errors all match
  the reported JSON exactly under independent recomputation.
- **Analytic texture** (`texture --shape`, CPU): GLBs pass a full
  independent audit — container lengths, accessor bounds, POSITION
  min/max exact in float32 round-trip terms, unit normals (max error
  ≈ 4.3e-8), UVs in range, **whole-primitive winding agreement 1.000000**
  (0 majority-only), index-width rule correct, embedded PNG CRCs valid
  and decodable at the reported dimensions. Sphere GLB: 17,296 vertices,
  29,660 triangles, uint16, signed volume within 0.08% of 4π/3. Coverage
  1.000, leakage 0, sharpness 1.02, distortion max 0.222, render holes 0.
- **Full reconstruct** (`synth-capture` sphere → `reconstruct --device
  cpu … --freeze`): all 15 stages succeed; every manifest artifact hash
  re-derives; `export.json` GLB hash/bytes/counts match the file;
  `audit.json` topology/volume/bounds match an independent audit of
  `mesh.ply`; every GLB vertex position exists in `mesh.ply`; the freeze
  baseline ties to mesh bytes, audit counts, view image hashes and both
  model digests. Deterministic: identical re-run skips all 15 stages and
  leaves the GLB byte-identical.
- **Cache behaviour**: a corrupted cached `model.glb` is invalidated by
  the export-pair preflight (stderr notice, marker written and cleared)
  and only the export stage re-runs, restoring the recorded hash; a
  corrupted `mesh.ply` re-runs extract and dependants and restores
  byte-identical mesh and GLB; switching to `--export-policy watertight`
  re-runs only export, refuses cleanly on this non-manifold mesh, and
  **preserves the prior GLB/`export.json` pair untouched** (refusal
  recorded only in `export_attempt.json`); restoring `preserve`
  re-exports to the original GLB hash.
- **W66 adoption through the shipped binary**: both retained PLYs
  (`617cf2fa…` ordinary, `abdf296e…` thin-gap) were packaged by the
  harness as synthetic producer runs (disclosed fixture: byte-copied
  mesh, independently computed audit, completed-stage manifest, baseline
  comparability from a genuine `--freeze`) and adopted via
  `reconstruct --adopt-geometry … --device cpu`. Destination `mesh.ply`
  is byte-identical to the W66 inputs; `geometry_source.json` hashes all
  match the producer evidence; component censuses reproduce the known
  W66/W72 values (39 and 199 components, largest-face fractions
  0.985945 / 0.966265). GLBs pass the full structural audit, including
  the index-width rule where it bites: thin-gap exports 108,468 atlas
  vertices with **uint32 indices, zero reserved values** (ordinary:
  19,301 vertices, uint16). A byte-tampered producer mesh is refused by
  hash before any destination directory is created.
- **Refusals**: corrupted (truncated) input image → exit 1, no GLB;
  truncated COLMAP model → exit 1 in preflight, no run directory;
  missing depth range → depth-1 stage failure (see fix F3); parse
  refusals for bad shapes/counts/modes exit 1 with named messages;
  `--device gpu` is refused at parse time on both `texture` and
  adopt-mode `reconstruct` without touching any device.
- **CPU diagnostics**: `image`, `colmap`, `focal-profile`, `readiness`
  JSON outputs match independently hashed/parsed capture contents;
  `readiness` correctly exits 0 with `inconclusive` on a sparse-empty
  synthetic model.

## Defects found by the proof and fixed

Each fix is minimal; the harness case (and for F3 a native test) fails
without it — the pre-fix harness run is retained at
`D:/ARCMesh/app-binary-acceptance-20261213/run-prefix/` (12 failures:
exactly the F1–F4 gates below plus three harness bugs, since fixed in
the harness and disclosed in the next section).

| # | Defect (reproduction) | Fix | Regression |
|---|---|---|---|
| F1 | `arcmesh focal-profile` with bad input (no `--model`, bogus option, missing model dir) **aborted the process** (exit `0xC0000409`, no message): the entry point had no try/catch, unlike every other `run*` command. | `src/app/focal_profile.cpp`: wrap the body (`runFocalProfileImpl`) in a catch returning `focal-profile: <reason>`, exit 1. | Harness `refuse-focal-*` (pre-fix rc=3221226505, empty stderr; post-fix rc=1 with message). |
| F2 | `extract --resolution abc` → `Extract: invalid stoul argument` (option unnamed); worse, `--resolution -1` parsed via raw `std::stoul` wraps to ≈4.29e9 and would be handed to the field sampler. Same unnamed pattern in `synth-capture` numeric options. | `src/app/extract.cpp`, `src/app/synth.cpp`: named `parseCount`/`parseNumber` helpers (the `texture.cpp` pattern) rejecting negatives, trailing junk and >uint32 values by flag name. (`-1` was not executed pre-fix — the wrap hazard is established by the `std::stoul` semantics and the absence of an upper bound in `extract`.) | Harness `refuse-extract-resolution-abc`, `refuse-synth-width-abc` (+ spot checks for `-1`, `--cells-per-unit abc`). |
| F3 | `reconstruct` on a sparse-empty model without `--depth-min/--depth-max` failed depth-1 with next_step *"an exception escaped it, so treat this as a defect"* — an expected user refusal escaping as a throw instead of a stage outcome. | `src/app/reconstruct.cpp`: depth stage catches `std::exception` from the sweep (GPU refusal path unchanged) and returns an actionable failure naming `--depth-min/--depth-max`. | Native `arcmesh_reconstruct_reuse` new case `testMissingDepthRangeIsActionableStageFailure` — **red before** (exact defect text), **green after**; also harness `refusal-norange`. |
| F4 | `--help` omitted the `focal-profile` command entirely and omitted `--device`, `--geometry-only`, `--adopt-geometry` (reconstruct) and `--block`/`--texels-per-unit`/`--device`/`--depth-*` (texture) that the parsers accept. | `src/app/main.cpp`: help text completed for those lines. | Harness `help_lists[focal-profile]`, `help_lists[--adopt-geometry SRC_RUN]`, `help_lists[[--device cpu|gpu]]`. |

Changed files: `src/app/focal_profile.cpp`, `src/app/extract.cpp`,
`src/app/synth.cpp`, `src/app/reconstruct.cpp`, `src/app/main.cpp`,
`tests/app/reconstruct_reuse_tests.cpp` (regression only),
`tools/app_binary_acceptance/run_acceptance.py` (new),
`Docs/07_validation/app-binary-acceptance/{PLAN,RESULT}.md` (new).
No frozen gate was changed; no parked verdict was reopened.

## Quality-gate cross-checks (frozen W67/W68 values, not weakened)

Applied as exit-determining gates on the exact-field analytic paths they
were frozen for — all pass: coverage ≥ 0.99 (1.000 / 1.000), leakage 0,
sharpness ≥ 0.80 (1.02 / 0.98), distortion ≤ 0.25 (0.222 / 0.219),
volume ≤ 0.07, normal error < 0.001, winding agreement ≥ 0.999 (1.0).

Recorded, **not** exit-determining, with reasons stated (the values are
failures against those numbers and are not hidden):

- Analytic sphere seam mean **0.0871 vs gate 0.08** (torus 0.0386
  passes): the frozen gate was set on the W68 smooth+checker pattern;
  the analytic rig pattern is a hard checkerboard, whose cell edges
  crossing chart seams dominate seam error. Pattern-scoped N/A.
- Flagship reconstruct texture coverage **0.687**, seam mean 0.218;
  mesh sphere-distance max 1.33 / mean 0.31 units, 562 components,
  signed volume −0.23: the CPU plane sweep on a hard checkerboard
  sphere produces a fragmented shell. The frozen gates were set on
  exact TSDF-field probes, not on CPU-sweep reconstruction; wiring is
  proven, CPU sweep quality on this fixture is a known limitation, not
  an integration defect found here.
- `texture --model` held-out on the single-view sweep fragment:
  PSNR **8.90 dB**, SSIM 0.134, MAE 0.285 over 45 pixels (gates
  ≥ 30 / ≥ 0.95 / ≤ 0.03): same scope note as above.
- W66 adoption texture coverage 0.565 (ordinary) / 0.416 (thin-gap):
  consumer cameras are the binary's unit-sphere rig, not the W66
  fields' cameras, so coverage measures fixture mismatch. Fidelity
  with matched cameras was already measured by the W72 probe (and
  failed the frozen gates there); this workstream neither re-measures
  nor reopens that verdict. Structural/winding/normal gates on these
  GLBs all pass.

## Ruled out during the proof (investigated, not defects)

- *Identical re-run re-ran everything* (first probe): my probe had
  changed `--atlas 2048→1024` between runs; the load-model fingerprint
  includes the atlas config, so the cascade was correct. Truly identical
  re-runs skip all stages.
- *Corrupted GLB restored silently after a skipped-status manifest*:
  the export-pair preflight keys on a `succeeded` export record; after
  an all-skipped resume the pipeline's own artifact-hash check catches
  the corruption and re-runs export (stage detail states why). Both
  paths verified; no silent trust.
- *Mid-IDAT byte flip in a capture PNG still texture-bakes (exit 0)*:
  the platform (WIC) decoder tolerates the flip with wrong pixels
  (PIL rejects the same file). Lenient platform decoding, not binary
  wiring; unambiguous corruption (truncation) is refused with no GLB.
  The harness fixture uses truncation.
- *Watertight refusals*: on the flagship mesh (16 non-manifold edges)
  and on the W66 ordinary mesh (7 self-contact face pairs at fill
  validation) the export seam refuses with the prior published pair
  preserved and no `model.glb` written. Correct fail-closed behaviour;
  the watertight *success* path remains covered only at library level
  (native suites), not end-to-end here.
- Three pre-fix harness failures were harness bugs, fixed in the
  harness: torus SDF axis convention (binary torus is about Y), the
  watertight gate expecting `audit` to skip rather than legitimately
  `not_started` after a failed export, and the mid-IDAT corruption
  fixture above. The retained `run-prefix/` evidence shows all three
  alongside the real F1–F4 reds.

## What is not proven (limitations)

- **GPU paths were not executed** (constraint): `doctor`, `bench`,
  `soak`, `--device gpu`/`both` execution, `align --device gpu`. Only
  their parse/preflight refusal boundaries were touched. The
  device-fingerprint invalidation (`;device=gpu`) and CPU↔GPU GLB
  parity are therefore still unproven at binary level.
- `align`, `sweep`, `patchmatch` success paths were not acceptance-run
  (their libraries are covered by the native suites run here); the
  binary-level proof covers the mesh→GLB product path plus the CPU
  diagnostics listed above.
- No Blender import check in this harness (independent Python audit
  instead); prior probes' Blender gates stand as they were.
- The binary is not standalone: it needs the oneAPI runtime on `PATH`
  (harness sets it explicitly) and the copied OpenCV DLLs beside the
  exe. Documented toolchain behaviour, recorded not fixed.

## Single most useful next action

Run this harness's reconstruct and adoption cases under the GPU lease
with `--device gpu`: assert the `;device=gpu` fingerprint invalidation
re-runs exactly the sweep/fuse stages, the GLB passes the same
independent audit, and CPU-vs-GPU GLB geometry agrees within the
existing tolerance — closing the last unproven wiring seam (device
sweep/fusion → shipped GLB) the way this workstream closed the CPU one.

## Reproduction

```bat
call "C:\Program Files (x86)\Intel\oneAPI\2026.1\oneapi-vars.bat"
cmake -S E:\AI\ARCMesh -B D:\ARCMesh\app-binary-acceptance-20261213\build -G Ninja ^
  -DCMAKE_CXX_COMPILER=icx-cl -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build D:\ARCMesh\app-binary-acceptance-20261213\build --target arcmesh
python tools/app_binary_acceptance/run_acceptance.py ^
  --exe D:\ARCMesh\app-binary-acceptance-20261213\build\arcmesh.exe ^
  --out D:\ARCMesh\app-binary-acceptance-20261213\runA
ctest --test-dir D:\ARCMesh\app-binary-acceptance-20261213\build -LE gpu --output-on-failure
```

Evidence: `D:/ARCMesh/app-binary-acceptance-20261213/` — `run-prefix/`
(pre-fix red), `runA/` + `runB/` (fixed-binary clean runs, 148 +
19 gates pass each, decisive hashes identical), `red-reuse/` /
`green-reuse/` (native regression red/green), `diag01/` (exploratory
probes, retained), build/configure/ctest logs at the root, and an LF
`SHA256SUMS` over the evidence trees (verify from the evidence root):
`sha256sum -c SHA256SUMS`.

Binary under test: `arcmesh.exe` SHA-256
`f1f90686dcdd5d969965acab4fb7420e1d1ee9914791516eb644cbfbf509c190`
(RelWithDebInfo, IntelLLVM 2026.1.0, built from this tree; the earlier
Dec-11 binary in `build/windows-relwithdebinfo-opt` predates the
current sources and was not used).
