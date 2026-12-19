# Integrated pair acceptance — fresh workbench + CLI from the live tree

**Date:** 2026-12-17 · **Scope:** this record only (`Docs/07_validation/workbench-photos/INTEGRATED_PAIR.md`).
All builds and evidence under fresh private `D:/ARCMesh/workbench-integrated-20261217/`.
Headless, CPU only, no GPU commands, no desktop interaction, no promotion or launcher changes.
Long-running commands were launched through a PowerShell affinity wrapper
(`run_affinity.ps1`, evidence root) holding logical CPUs 4–7 (mask `0xF0`) at
BelowNormal priority, re-asserted every 100 ms (the workbench test drivers set
their own affinity mask once at startup; the wrapper restores 4–7 and children
created afterwards inherit it). Builds used `--parallel 4`.

## Verdict

**The pinned candidate pair is functionally represented by a pair built
together from the current integrated tree. No blockers found for that
representation.** The fresh pair reproduces every behaviour the pinned pair
was verified for — capability probe, stub/refusal integrity matrix, textured
publication, standalone GLB texture preview, and reopen — and on the
**regenerated same synthetic scene** it produces a **byte-identical GLB** to
the previous qualified-CLI run (supervisor-verified, including all five
publication artifact hashes). Binary hashes differ from the pinned pair: the
workbench diff is confined to metadata clusters, but the CLI diff includes
**844 differing `.text` bytes**, so a metadata-only explanation for the CLI
hash difference is **not established** (see Binary identities). The runtime
difference vs the earlier run is confounded (allocation/settings and code
both differ) and is not attributed solely to core allocation. Same-scene
identity is reproducibility/equivalence evidence for that one synthetic
scene, **not independent generalization** to unseen scenes or real photos.

## Source identity (same tree as the 44/44 verification)

- Live tree verified file-by-file against
  `Docs/07_validation/cpu-acceleration/source-manifest.sha256`:
  **411/411 files match** (sha256 + size), manifest pre/post hash
  `835fd1cb…75b38` per that record — independently re-verified by the
  supervisor (411 live source pins). The fresh build therefore compiles
  exactly the source verified 44/44 CPU tests on.
- `ctest -N -LE gpu` in the fresh build tree lists **44 tests** — the same
  denominator as the parent's single-pass 44/44. The suite was **not re-run**
  here: no workbench tests are registered in CTest (known gap, see RESULT.md
  integration proposal), the other 44 test binaries were not built in this
  tree, and re-running them would duplicate the parent's verification on
  byte-identical source. Pair-level acceptance below is direct evidence.

## Build (fresh, both targets together)

```
cmake -S E:/AI/ARCMesh -B D:/ARCMesh/workbench-integrated-20261217/build -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER=icx-cl \
  -DARCMESH_OPENCV_ROOT=E:/AI/ARCMesh/.tools/opencv-4.10.0 \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_MAKE_PROGRAM=.../ninja.exe
cmake --build <builddir> --target arcmesh_workbench arcmesh --parallel 4   (via .tools/run.cmd env)
```

Flags match the integrated build recorded in
`Docs/07_validation/cpu-acceleration/RESULT.md`. One pre-existing
`-Wunused-result` warning in `main.cpp:589` (untouched code); no errors.

## Binary identities and differences vs the pinned pair

Pinned pair (per `Docs/07_validation/workbench-launch/CORRECTED_CANDIDATE_PREVIEW.md`):
workbench `7abe7514…8159` + corrected CLI `bb6b5370…be77`
(`D:/ARCMesh/cpu-accel-integration-20261217-v1/immutable/arcmesh.exe`).

| Binary | Fresh (this tree) | Pinned candidate | Size relation |
|---|---|---|---|
| `arcmesh_workbench.exe` | `1f8adfbb33a44a5258bfbf096d272abb81f9d3ed069615d5f7ca6b423cf71479` 2,855,936 B | `7abe75148a4beabe84537e9472d3aa3628aff434df2cc876769700757b298159` 2,855,936 B | identical size |
| `arcmesh.exe` | `b72146cff690d2121ebe69524338433deb20aa3ebd0008c8984db35d513d3f89` 24,971,776 B | `bb6b53704ec8a596bd28feaff56e4d78b65ec9555ffad7750f706aab48f4be77` 24,971,776 B | identical size |

(sizes/hashes recomputed this session and independently verified by the
supervisor; full detail in the evidence root build log)

Byte-level comparison (same PE section layout, identical section sizes/offsets
in both pairs):

- **Workbench:** only **81 bytes differ** (0.003%) in 4 clusters located in
  PE timestamp and debug-directory/RSDS/PDB-path metadata; code and data are
  otherwise byte-identical. Workbench source is unchanged between the two
  builds (both from the same 411-file manifest), consistent with a metadata
  explanation for this binary. Acceptance below does not depend on that
  attribution being exact.
- **CLI:** host `.text` differs by **844 bytes**; `.data`/`.idata` identical;
  further divergence is in `.rdata` and the `__CLANG_` SYCL device-image
  section. **Attribution boundary:** build-nondeterministic SYCL
  bitcode/module metadata and path/debug strings are a plausible explanation
  for *part* of the non-`.text` divergence, but because 844 `.text` bytes
  (host code) also differ, **attribution of the CLI hash difference solely
  to metadata is not established**, and the host code must not be called
  byte-identical. This does not affect the CPU `photos` path as run here
  (which refuses `--device gpu` by contract) and no GPU command was run.
  Consequence: **CLI hash pins are per-build**; byte identity with the pinned
  candidate must not be expected from a rebuild, even from identical source.
  Functional equivalence is therefore asserted behaviourally (identical
  CPU-published GLB on the same scene, below), not by hash equality.
- The older qualified CLI (`5323b6c8…`, 24,526,336 B) differs in size because
  it predates the integrated source; it is not part of this comparison.

## Functional representation (fresh pair, this session)

All runs headless via `.tools/run.cmd` environment (oneAPI + OpenCV bin on
PATH), evidence under `D:/ARCMesh/workbench-integrated-20261217/`:

| Check | Result |
|---|---|
| `--probe-only` fresh pair | usable/photos/exportPolicy/geometryOnly/device **all true** |
| Cross-probe fresh WB + pinned CLI | all true **with pinned OpenCV bin on PATH**; without it the pinned CLI fails 0xC0000135 (documented pinned-bin dependency — the launcher supplies it; bare launch is not a pair defect) |
| Cross-probe pinned WB + fresh CLI | all true |
| `--photos-test` stub matrix | **12/12** (publication+texture, reopen, align/capture-envelope/surface-quality refusals, hashbad/malformed/missing JSON, cancel+duplicate, fresh-output guard) |
| `--photos-real-test` (tiny synthetic) | **2/2** — refusal stage `align` matches on-disk `photos.json` exactly |
| `--probe-fixture-test` | **5/5** (portable pinned check) |
| `tests/workbench/run_photos_tests.py` | **7/7 PASS** (script-run-1) |
| **Real success** (`--photos-real-test --expect-success`) | **3/3 in 23.2 min** on a regenerated same synthetic scene (`synth-capture` 36-view set renamed to opaque shuffled filenames, seed 20261217; no order/metadata/truth available to inference — the copy holds PNGs only): photos-v6 published, 11,260 tris all textured, 740×740 texture, 99.9% surface coverage. Same-scene equivalence only — not independent generalization (see centrepiece). |

**Determinism / equivalence centrepiece:** the fresh integrated CLI produced
a GLB **byte-identical** to the Dec-16 qualified CLI's run on the same scene
previous session — sha256 `26857670886cafad…2471`, 794,464 bytes, same
11,260 triangles, same 16,610 textured pixels / 193 distinct colours in the
800×600 preview (supervisor-verified, with all five publication artifact
hashes matching the qualified same-scene output). **Boundaries:**
(1) *Runtime:* 23.2 min (CPUs 4–7, affinity wrapper, BelowNormal) vs 27.2 min
(2 CPUs, earlier session) is **not** attributed solely to core allocation —
allocation/settings **and** the integrated code both differ between the
runs, and machine contention was not isolated; no speedup figure is claimed
from this pair (the CPU-acceleration RESULT's matched 1.337× stands on its
own basis). (2) *Generalization:* the input was a **regenerated same
synthetic scene** (deterministic `synth-capture` sphere, renamed/shuffled
PNG copy) — identity here proves same-scene reproducibility/equivalence,
**not independent generalization** to unseen scenes, objects, or real
photos. The pinned candidate's own published output (`7a7c015b…`, 5,380
tris, different capture) is a different input, so identity is expected
exactly here and was observed.

**Texture + reopen (fresh pair):** standalone `--glb-texture-test` on the
fresh GLB (fresh process, GLB bytes only): loaded, 11,260/11,260 textured,
16,610 textured pixels, preview written. `--reopen-dump`: manifest_ok,
export_known, verified Preserve, sha matches. Screenshot
`real-success-1/shots/01-real-success.png` shows the textured sphere inside
36 camera frustums, inspector “surface coverage: 99.9%”, view note
“textured GLB preview 740×740 (embedded texture)”.

**Integrity:** one-byte tamper of a *copy* of the fresh run's `model.glb`
(under the evidence root) → `--reopen-dump` exit 1, `verified_present=false`,
`glb_matches_verified=false`. The original run is untouched and still verifies.

## Blockers / notes

- **No blockers** for representing the pinned pair with a same-tree fresh build.
- The fresh pair is **not wired into any launcher preset** (per instructions:
  no promotion/launcher changes). It needs the same runtime environment the
  launchers construct (`.tools/run.cmd` PATH: oneAPI 2026.1 + pinned OpenCV
  bin); a bare launch without it fails DLL resolution (exit 127 observed for
  the workbench directly) — identical in kind to the pinned candidate's
  documented OpenCV-bin dependency, not a fresh-pair defect.
- CLI bytes are not reproducible across build directories (SYCL device image
  dominates the diff). Harnesses must pin by hash per build, as the launcher
  already does; functional equivalence should be asserted behaviourally
  (as here: identical CPU-published GLB), not by hash equality with the
  pinned candidate.
- **Interactive GUI use remains unverified — separate from the tested
  headless journey.** Everything above was driven headlessly (test drivers,
  probes, reopen/preview in fresh processes, headless screenshots). No
  interactive desktop session (real window, clicks, folder picker) was
  exercised on the fresh pair or the pinned pair; the first interactive
  launch remains a manual user smoke step. Headless handler coverage must
  not be reported as interactive-use verification.
- **Attribution limits (do not over-claim):** CLI hash difference is not
  established as metadata-only (844 `.text` bytes differ); the 23.2 vs
  27.2 min runtime difference is not attributed solely to CPU allocation;
  GLB identity on the regenerated same synthetic scene is not independent
  generalization. Each is stated where it arises above and in the verdict.

## Evidence index (fresh private root)

`D:/ARCMesh/workbench-integrated-20261217/` — `build/` (binaries above),
`probe-fresh.json`, `probe-freshwb-pinnedcli.json` (0xC0000135 without
OpenCV bin), `probe-freshwb-pinnedcli2.json` (all-true with bin),
`probe-pinnedwb-freshcli.json`, `stub-run-1/`, `real-refusal-1/`,
`probe-fixture/`, `script-run-1/`, `synth36/` (generator output; only its
renamed PNG copy `unordered36/` entered inference), `real-success-1/`
(+ `shots/01-real-success.png`), `glb-real-1/`, `reopen-real.json`,
`tamper-run/` + `reopen-tamper.json`, `run_affinity.ps1`.
