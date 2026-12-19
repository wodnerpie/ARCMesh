# RESULT — is the CPU reconstruction path usable?

## Verdict

**The flagship failure is not a wiring defect and not checkerboard
periodicity. It is a compound algorithmic-envelope failure, and one
component of it was a genuine defect in our sweep scorer, now fixed.**

1. **Fixed defect:** `sweepPlanes` claimed to test fronto-parallel plane
   hypotheses but scored them with a *translated* source patch
   (`scoreDepthHypothesis` sampled `projected + (dx, dy)`). That is the
   image of the plane only for parallel-axis cameras. `scoreDepthHypothesis`
   now samples every patch offset on the hypothesis plane (warped
   fronto-parallel sampling, centre-occlusion semantics unchanged).
   Native regression `testRotatedSourceFrontoPlane`: **163/10000 → 10000/10000**
   pixels within 1.5 plane steps; all pre-existing sweep tests pass with
   identical counts (parallel-axis scenes are unchanged by construction).
2. **Still failing, documented:** the 8-view flagship scene still does not
   pass the frozen usable gate after the fix (depth ≤0.1 fraction
   0.123 → 0.190, mesh still a fragmented shell). The binding constraints
   at that geometry are occlusion-blind source aggregation (every source
   is scored against points it cannot see; `reconstruct` always passes
   `occlusionDepth = nullptr`) and per-pixel ambiguity of the fixture
   texture at the working scale (even an oracle tangent-plane +
   oracle-visibility argmin recovers only ~52% of pixels within 0.1).
   PatchMatch propagation does not rescue wide-baseline cases: with a
   rotated source at 50° on a slanted plane it recovers 12% even with
   oracle occlusion maps (vs 99% at 20°).
3. **Usable envelope (proven):** narrow-baseline captures work. A 24-view
   ring at 15° spacing reconstructs depth at 85% (before) / 88–90%
   (after, checker/hash) within 0.1, and with the existing
   `--refine 8 --consistency 2` the observed band meshes at mean
   surface error 0.052. The 32-view Fibonacci scene with
   `--patch 4 --scale 0.5 --refine 8 --consistency 2` reaches mean
   0.043 / largest-component 0.909 / volume −0.06 (fails only p95 and
   fragment count).

So: the CPU path is usable for dense narrow-baseline object captures
(its qualified envelope), materially improved by this fix, and still
not usable for sparse wide-baseline full-surround captures. The
acceptance report's phrase "known limitation" was directionally right
but for the wrong stated reason (see attribution below).

## Attribution — hypotheses disposition (frozen PLAN.md H1–H6)

Poses/images are consistent: at the true analytic depth, mutually-visible
point colours agree between views (full-res hash scene: median |diff|
0.0001 under the renderer's file convention, 0.0012 under the loader's
internal convention; transpose/negated-t conventions give no agreement).
The images, the COLMAP model, and the loader all describe the same
geometry. **H6 (camera/pose/pyramid error) ruled out** — the loader's
−0.5 px principal-point convention costs ~3% agreement vs the file
convention, immaterial. Scale 1.0 (B1) also fails, so the pyramid is not
the cause.

| Hypothesis | Verdict | Decisive evidence |
|---|---|---|
| H1 periodic checkerboard ambiguity | **Ruled out as primary** | Hash (non-periodic) ≈ checker everywhere: A2 ≈ A1 (depth ≤0.1: 0.126 vs 0.123 before), B6 (cells=2) also fails (0.120). |
| H2 translated-patch shortcut at wide baseline | **Confirmed; fixed** | ZNCC at true depth (8-view, scale 0.25): translated median 0.20, fronto-warped 0.38, tangent-warped 0.60. Native rotated-source test: 163/10000 before → 10000/10000 after. PM probe az20 sweep: 5.9% → 93.8% ≤0.05. |
| H3 sweep range/quantisation waste | **Ruled out** | B2 (256 planes): 0.113 ≤0.1; B5 (range [2,4]): 0.132. No material change. |
| H4 fusion/TSDF/extraction thresholds | **Ruled out** | D1 oracle depths through production fuse+extract at the flagship voxel: 1 component, mean err 0.010, p95 0.037, volume rel. err +0.003. |
| H5 bigger patch / more sources (existing scorer) | **Ruled out as rescue** | B3 patch4: 0.120; B4 sources7: 0.057 (worse — occluded sources dilute the mean); B8: 0.066. |
| H6 camera/pose or pyramid scaling | **Ruled out** | Point-agreement at true depth (above); B1 scale 1.0: 0.101 ≤0.1 before, 0.148 after. |

Two further mechanisms the frozen plan did not separate, isolated here:

- **Occlusion-blind aggregation.** At 67° nearest-source separation a
  large fraction of reference points are invisible in each source, yet
  `reconstruct` scores the mean over sources with no occlusion maps
  (the library's `occlusionDepth` machinery exists and is tested, but is
  never wired into the sweep/refine stages). Oracle visibility is the
  largest single factor in the Python argmin study: tangent-oracle
  recovery 0.27 → 0.52 (≤0.1) when occluded sources are excluded.
- **PatchMatch local minima at wide baseline.** `pm_probe` (slanted
  plane, smooth wallpaper, rotated source): az20 → 99% ≤0.05;
  az50/tilt30 → 12% even with oracle occlusion maps and 40 iterations;
  az67/fronto → 81% with oracle maps, 44% without. Propagation cannot
  escape wrong-plane basins when the cost margin at the true plane is
  diluted by occluded sources. Existing refine knobs on the flagship
  confirm: `--refine 16 --refine-sources 7 --refine-trim-worst` gives
  depth ≤0.1 = 0.090 (worse than the sweep prior it starts from).

Per-pixel ceiling at the flagship configuration (Python argmin study,
64 planes, patch 2, scale 0.25, hash): translated 0.125, fronto-warped
0.165, tangent-oracle 0.266, tangent+oracle-visibility 0.521 (0.606 of
the 63% retained at cost ≤0.3). At scale 1.0/patch 8 the oracle ceiling
is 0.62. No per-pixel scorer in this family passes the flagship gate;
spatial regularisation would have to supply the rest, and ours does not
at 50–67° (probe above).

## The fix

`src/geometry/sweep.cpp` — `scoreDepthHypothesis`: each patch offset is
now unprojected on the fronto-parallel hypothesis plane (camera-z =
`depth` along its own ray) and projected into the source at its own
warped position, instead of sampling `centre + (dx, dy)`. Occlusion
testing (centre), patch bounds, flat-source rejection, support and cost
definitions are unchanged. `src/geometry/sweep.h` documentation updated
to match. `tests/geometry/sweep_tests.cpp` — new
`testRotatedSourceFrontoPlane` (50° converging source, fronto-parallel
plane; **red before: 163/10000 within 1.5 plane steps; green after:
10000/10000**; all other sweep tests pass with identical counts).

Changed production files: `src/geometry/sweep.cpp`,
`src/geometry/sweep.h`, `tests/geometry/sweep_tests.cpp` (regression
test only). Tools/harness in `tools/cpu_reconstruction_usability/`.
No frozen gate was changed; no pre-existing dirty file was reverted
(the sweep files already carried other workstreams' changes; this fix
is layered on top).

### Before/after (same frozen scenes, same views; harness `results.json`)

Depth ≤0.1 fraction (median |err|), before → after:

| scene | before | after |
|---|---|---|
| A1 checker 8v | 0.123 (0.757) | 0.190 (0.650) |
| A2 hash 8v | 0.126 (0.890) | 0.178 (0.750) |
| A3 checker 32v | 0.355 (0.303) | 0.563 (0.042) |
| A4 hash 32v | 0.445 (0.198) | 0.629 (0.033) |
| B3 patch4 | 0.120 (0.592) | 0.239 (0.514) |
| B5 range [2,4] | 0.132 (0.654) | 0.201 (0.537) |
| C1 box checker | 0.155 (0.582) | 0.240 (0.592) |
| C2 box hash | 0.256 (0.497) | 0.413 (0.226) |
| ring24 hash (base) | 0.851 (0.022) | 0.883 (0.018) |
| ring24 checker (base) | 0.824 (0.021) | 0.896 (0.015) |

Mesh usable gate: still failing on A1–A4/C1–C2 (garbage depths from
occluded sources are still accepted and fused; see limitations). The
fix is nevertheless a strict correctness improvement: the scorer now
evaluates the hypothesis it claims to test, exactly, for any camera
geometry. Sweep cost at the flagship scale rises ~4× (0.09 s → 0.36 s
per view at 64×64) from per-offset projection.

### Regression checks on the after binary

- Native CPU CTest: **34/34 pass** (`ctest -LE gpu` in `build-after`),
  including the new rotated-source regression (red on the before code:
  163/10000, verified by building the test against the pre-fix library).
- Shipped-binary acceptance harness (`run_acceptance.py`, after binary,
  `acceptance-after/runA`): all gates pass except
  `refuse-corrupt-image` (2 gates, 1 reported-class failure). That
  failure is explained and is **not** a decode regression: both binaries
  decode the truncated PNG identically (`image` diagnostic rc=0,
  identical output — the platform WIC decoder is lenient, as the
  acceptance RESULT already documented); before, the run failed later
  with "Marching cubes produced no triangles", after, the improved
  sweep extracts 19 triangles from the partially-decoded corrupt image
  and exits 0. The gate's fixture relied on downstream emptiness, not
  on a decode refusal. All W66 retained-mesh adoption gates pass;
  destination meshes remain byte-identical to the W66 inputs.

## What the CPU path now achieves / does not

Achieves (measured): exact fronto-plane scoring under converging
cameras; depth recovery 0.63 ≤0.1-fraction at 32-view wide-baseline
hash, 0.88–0.91 on narrow-baseline ring captures; clean fusion/extraction
from good depths (D1); correct behaviour on the qualified
narrow-baseline envelope with existing refine+consistency stages.

Does not: reconstruct the 8-view full-sphere flagship (or any scene
whose nearest-source separation is ≳40–50° with sources scored
occlusion-blind) to the frozen usable gate. **Trigger property:** a
capture where (a) neighbouring cameras converge at ≳40° so most surface
points are occluded in at least one scored source, and (b) the texture
at the working scale is coarse/piecewise-constant relative to the patch
(cells ≲3 working px), making per-pixel matches ambiguous. Ring/arc
object captures with ≤20–30° neighbour separation do not trigger it.

Remaining limitations, in order of leverage:

1. **Occlusion-blind aggregation in `reconstruct`.** Both the sweep and
   PatchMatch refine stages pass `occlusionDepth = nullptr` for every
   source, so occluded sources vote with equal weight (mean, or
   drop-one-worst under `--refine-trim-worst`). Oracle maps are worth
   ~+25–35 points of correct-depth fraction in both diagnostics here.
2. PatchMatch propagation local minima at wide baseline + slant
   (probe: 12% at az50/tilt30 even with oracle maps).
3. GPU sweep kernel still uses translated sampling: CPU/GPU sweep
   results now diverge on rotated-camera rigs (identical on
   parallel-axis rigs). GPU-labelled parity tests were not run (CPU-only
   constraint); the GPU kernel should be brought to the same warped
   sampling when GPU work resumes.
4. Sweep runtime ~4× at flagship scale from per-offset projection.

## Single most useful next action

Wire first-pass depth maps into the existing occlusion machinery as a
second pass in `reconstruct`: after the per-view sweep stages, re-score
(or refine) each view with its sources' first-pass depth maps attached
as `occlusionDepth`, keeping the warped scorer fixed here. That is the
one change with measured headroom at the failing geometry (oracle
occlusion: +0.25 correct-depth fraction per-pixel, az67 PatchMatch
44% → 81%) and it reuses tested library code rather than new scoring
rules. Gate it on the frozen A1/A2/A4/C2 scenes in this workstream's
harness before considering any default change.

## Reproduction

```bat
call "C:\Program Files (x86)\Intel\oneAPI\2026.1\oneapi-vars.bat"
cmake -S E:\AI\ARCMesh -B D:\ARCMesh\cpu-reconstruction-usability-20261213\build-after -G Ninja -DCMAKE_CXX_COMPILER=icx-cl -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build D:\ARCMesh\cpu-reconstruction-usability-20261213\build-after --target arcmesh arcmesh_sweep_tests
python tools/cpu_reconstruction_usability/run_cpu_usability.py --exe D:\ARCMesh\cpu-reconstruction-usability-20261213\build-after\arcmesh.exe --out D:\ARCMesh\cpu-reconstruction-usability-20261213\after-rerun
ctest --test-dir D:\ARCMesh\cpu-reconstruction-usability-20261213\build-after -LE gpu --output-on-failure
python tools/cpu_reconstruction_usability/diag_truecost.py D:\ARCMesh\cpu-reconstruction-usability-20261213\scenes\sphere-hash8-v8 --scale 0.25
python tools/cpu_reconstruction_usability/diag_argmin.py D:\ARCMesh\cpu-reconstruction-usability-20261213\scenes\sphere-hash8-v8 --scale 0.25 --step 3
```

Evidence: `D:/ARCMesh/cpu-reconstruction-usability-20261213/` —
`scenes/` (hash-frozen captures + manifests), `before-full2/` (before
matrix), `after-full/` (after matrix), `knob-probes/`, `combo-probes/`,
`after-combos/`, `ring-probes[-after]/`, `oracle-rows/` (D1 depths,
fused mesh, pm_probe + outputs), `acceptance-after/runA/`, `bin-before|bin-after/`
(exact tested binaries), build/configure `.bat` files and logs at the
root, and an LF `SHA256SUMS` over the evidence trees excluding the two
build directories (verify from the evidence root: `sha256sum -c SHA256SUMS`).

Binaries under test: before `arcmesh.exe` SHA-256
`ad58765e5cc01f5b0b508ccb10e2d22fcea25f0871a27ea12c4a3ae441167c5f`
(copied to `bin-before/arcmesh.exe`); after `arcmesh.exe` SHA-256
`93abc46ccfffff7657db61b1967a2d3b029f571d9925b6149ecd2cd3d90339db`
(copied to `bin-after/arcmesh.exe`).
