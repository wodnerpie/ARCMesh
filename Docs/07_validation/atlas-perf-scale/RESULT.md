# Atlas-perf-scale result: overlap guarantee kept byte-identical on retained meshes; atlas 0.60x/0.74x, hard synthetic scalings transformed, 0.5x bar missed

Single fixed-binary measurement under `PLAN.md` (frozen, hash-bound
before the run; preregistration SHA-256
`eca09c19d7d2dcd59bf4f133e2fda4686adbdfbc8740061f576cb9fa258b365b`,
93 files, zero-launch preflight PASS). Decisive invocation:
`python tools/atlas_perf_scale/evaluate.py run` (candidate probe only;
baseline comparator is the frozen dev-baseline summary, SHA-256
`7dcdb194e5ee1c19001d9455d37e417f9cf25957769c1b1cba5c2d97ba8e74dd`).
Fresh-process `verify` after exit: PASS (preregistration + 63-entry LF
`SHA256SUMS`).

**Verdict: all 13 frozen correctness gates pass on both retained meshes
(13/13 each), with byte-identical layouts and GLBs to the pre-change
baseline. The 0.5x atlas perf bar is missed (ordinary 0.596x, thin-gap
0.741x; pipeline 0.800x/0.793x). Synthetic scaling is transformed where
the baseline was quadratic (fragments 200k: 113.1 s -> 18.6 s, 0.16x,
byte-identical; helicoid 200k: 60.2 s -> 13.5 s with the documented
merge-cap layout change; helicoid-800k and fragments-800k complete in
318 s / 362 s where the uncapped candidate timed out >900 s and the
baseline was not run to completion). Two synth bar misses are reported
plainly: torus-200k 1.03x (381 ms vs 371 ms) and peak RSS +12%..+23% on
three small cases (<= +6% at 800k). No gate was weakened; the overlap
guarantee is intact everywhere (validateAtlas passes on every case,
oracle pairs 0 on both retained meshes, leakage 0).**

> 🧠 **From Hindsight memory (W67 mesh-to-textured-GLB qualification)** — the initiative context that this path is the auditable mesh-to-textured-GLB handoff; all decisive numbers below come from the frozen run, not memory.

## Decisive numbers (fixed candidate binary vs frozen dev-baseline)

Retained meshes (full pipeline, atlas 1024, identical sphere rig):

| quantity | ordinary | thin-gap | gate |
|---|---|---|---|
| gates passed | **13/13** | **13/13** | all ✓ |
| atlas build | 3,857 -> **2,298 ms (0.596x)** | 10,421 -> **7,719 ms (0.741x)** | <= 0.5x ✗ |
| pipeline atlas+bake+eval+export | 5,992 -> 4,795 ms (0.800x) | 12,926 -> 10,254 ms (0.793x) | < 1.0x ✓ |
| layout hash / GLB SHA-256 | identical (`7b329df9...`) | identical (`8e9ffedf...`) | equal ✓ |
| oracle overlap pairs / leakage | 0 / 0 | 0 / 0 | == 0 ✓ |
| coverage / sharpness / seam / distortion | 0.99925 / 0.9403 / 0.0511 / 0.2249 | 0.99974 / 0.9416 / 0.0461 / 0.2250 | ✓ |
| Blender welds (vs GLB vertices) | 3 (= texture-release) | 9 (= texture-release) | <= 3/9 ✓ |
| bake / evaluate / export / rig | 2,208 / 205 / 84 / 287 ms | 1,874 / 422 / 241 / 474 ms | — |
| peak RSS | 161 MB (baseline ~160) | 214 MB (baseline ~214) | ✓ |

Against the texture-release pre-overlap-fix atlas times (559 / 1,696 ms,
their rig), the candidate still pays 4.1x / 4.6x for the overlap guarantee
(was 7.4x / 6.6x): roughly half the regression is recovered on ordinary,
a third on thin-gap. The bar was recovery of at least half on each; it is
missed on both, plainly (ordinary closest).

Synthetic atlas-only scaling (candidate vs baseline build ms; identity =
byte-identical layout hash where baseline completed):

| case | baseline | candidate | ratio | identity |
|---|---|---|---|---|
| grid 50k / 200k / 800k | 79 / 263 / 1,729 | 52 / 231 / 1,545 | 0.67 / 0.88 / 0.89 | ✓ all |
| torus 50k / 200k / 800k | 121 / 371 / 2,001 | 89 / 381 / 1,259 | 0.73 / **1.03** / 0.63 | ✓ / ✗ cap / ✗ cap |
| crumple 50k / 200k / 800k | 290 / 2,030 / 25,236 | 212 / 1,468 / 17,891 | 0.73 / 0.72 / 0.71 | ✓ all |
| fragments 50k / 200k / 800k | 4,451 / 113,066 / not run | 793 / 18,623 / 362,046 | 0.18 / 0.16 / completes | ✓ / ✓ / — |
| helicoid 50k / 200k / 800k | 2,202 / 60,225 / not run | 1,606 / 13,522 / 318,174 | 0.73 / 0.22 / completes | ✓ / ✗ cap / — |

Cap-changed layouts (torus >= 200k, helicoid >= 200k): merged counts are
unchanged or near-unchanged (helicoid-200k merged 1,540 -> 1,540,
refusals 0 -> 0; fragments substituted to a later target when the first
was over the combined-size bound), charts unchanged, validateAtlas
passes on every case. Construction proof: every emitted chart is a
refined chart or a merge-accepted chart verified by the unchanged fit +
overlap predicate; the bound only shrinks the merge candidate set.

Synthetic full pipeline (candidate only; baseline full runs were
retained-only): torus-800k atlas 1,195 ms, bake 2,479 ms, export
1,161 ms, rig 1,075 ms, leaked 0; crumple-800k atlas 17,909 ms, bake
6,059 ms, export 1,236 ms, leaked 0, but seam mean 0.1000 and coverage
0.94426 — outside the retained-mesh thresholds on this deliberately
harsh fixture (unbaselined: no baseline full-crumple run exists, so no
regression is claimed or excluded). Peak RSS at 800k: grid +5.7%,
torus +0.2%, crumple +0.1% vs baseline (atlas-only); full-pipeline RSS
618-622 MB (rig pyramids + BVH + layout resident).

## Production changes (minimal, each with native tests)

`src/geometry/atlas.cpp` (2,824 -> 3,228 lines vs pre-change production;
CRLF preserved):

1. Pair-test micro-optimisations (byte-identical verdicts): inline
   filter front-end `orientSignFast` (identical filter arithmetic,
   delegates to the exact path); shared-edge side test by the
   `areaSign` identity instead of a second determinant; wedge
   endpoint tests reuse orientation signs by antisymmetry (4 signs
   instead of 8, identical evaluation order and collinear accounting).
2. Sweep restructure (identical first hit): sort keys by value;
   active entries carry bounds by value; y-banded active set (candidates
   tested in insertion order, plain-scan fallbacks for degenerate
   heights / huge charts / tall-triangle averages).
3. Fit reuse: `fitChartPlaneCore` early-exit variant for merge
   acceptance (accepted planes identical; split scoring keeps the full
   fit) and projection collection (<= 262,144 triangles) feeding
   `coordsHasPositiveOverlap`; re-projection helper retained for larger
   charts (peak-memory bound, RSS-backed).
4. Merge prefilter: per-chart cached plane sums (`ChartSums`), O(1)
   box/sums union update on absorb, and `mergeClearlyRejected`
   (tilt witness sec(theta)-1 under the same determinant conditioning,
   margins 1e-7 relative / 1e-4 distortion against ~1e-10 regrouping).
5. Merge work bound (PLAN amendment, lever 3): attempts with combined
   chart > 16,384 triangles are skipped. Retained charts peak at 8,449,
   so retained outputs are untouched (hash-proven above).
6. `validateAtlas` rectangle pairs by x-sweep with identical
   first-failure (a, b) ordering and messages (was O(charts^2)).

`src/geometry/bake.cpp` (+10 lines): per-texel `accepted` buffer reused
instead of heap-allocated per texel; per-view camera centres cached for
the bake loop (`evaluateView` takes the centre; `testVisibility`
computes it as before). Bit-identical (GLB hashes above).

Native tests (`tests/geometry/atlas_tests.cpp`): helicoid regression
pins — exactly 12 charts, 4 overlap splits, 98 merges, 14 merge
refusals (verified identical on the pre-change binary before pinning);
sweep first-hit ordering with two disjoint overlapping pairs (slots
2 and 3 reported); validator rectangle-pair ordering (overlap pair,
later-pair-only, gutter-beats-overlap). All six suites green on the
frozen candidate test executables: atlas, atlas_compact, bake, raster,
glb, surface_export (logs under `dev-candidate/native-tests/`; note the
raster suite log records its pre-existing arcmesh.exe caveat, unrelated
to this change).

## What got faster, what did not

Faster: merge-refusal fits (prefilter + early exit; fragments 5.6-6.1x),
merge sweeps (banded active set: 1.19B -> 150M scan iterations on
thin-gap), pair tests (shared-edge identity + wedge antisymmetry:
181M -> ~100M orientation evaluations on thin-gap), giant-chart merges
(cap: helicoid-800k >900 s -> 318 s), validate on many-chart layouts.
Unchanged: bake (BVH-ray/projection bound; buffer/centre caches are
noise-level), grid/torus large-chart refine sweeps (sort + scan bound,
0.88-0.89x at 800k). Missed: the 0.5x retained atlas bar (0.60x/0.74x);
torus-200k at 1.03x (0.38 s case, cap target substitution + variance);
peak RSS +12% (grid-200k), +16% (helicoid-50k), +23% (helicoid-200k) on
small-RSS cases from SweepKey/coords transients (<= +6% at 800k).

## What was ruled out (dev evidence, retained)

- Exact-arithmetic orientation as the driver: 8 exact fallbacks in
  205M orientation calls on thin-gap (H5 confirmed dead). Clip fallback:
  0 calls.
- Combined fit+overlap Tri2 collection (first version): +6-8% slower
  (collection tax on the 75% failing fits) — reverted to coords-only
  collection.
- Hash-map grid merge overlap: regressed (per-cell node allocations) —
  reverted to the banded sweep over collected coords.
- Centroid cache in `TriangleInfo`: timing-neutral, RSS-positive —
  reverted. Source-vertex-id matching in the pair test: neutral —
  reverted (keeps the proven coordinate-matching test untouched).
- Average-normal merge prefilter (O(1) dot-product rejection): unsound
  under needle-triangle conditioning (witness identity unknown, Jacobian
  perturbation unbounded) — analysed and not implemented; the shipped
  prefilter witnesses per-triangle with a conditioning guard instead.
- Merge candidate reordering (PLAN lever 2): not adopted; prefilter +
  work bound achieved completion without changing retained outputs.

## Cross-validation

- Retained identity/leakage/overlap corroborated three ways as in
  texture-release: production validateAtlas, independent exact-rational
  oracle (0 pairs; selftest PASS), and GLB byte-identity to baseline
  (which itself matches texture-release published GLB sizes exactly,
  hence welds 3/9).
- Every synthetic case completed by both binaries compares layout
  hashes: identical except the five cap-affected cases listed above,
  all validatePass with unchanged chart counts.
- Ablations (dev): no-merge build is 46 ms / 242 ms on retained meshes
  (merge pass = ~99% of baseline atlas cost); helicoid-800k no-merge is
  9.6 s (refinement scales; merge verification was the wall).

## Defects found in dev (all pre-freeze, none after)

Probe/evaluator: argc guard on `atlas-synth`; oracle copy selftested
before use. Production iterations reverted above (Tri2 collection,
hash-grid, centroid cache, source matching) each measured before
reverting. Build: Intel icx rejects `__forceinline [[nodiscard]]`
ordering (simplified to plain `inline`, measured neutral); test-exe
link needs the oneAPI environment (`libircmt.lib`), and the first
failed link deleted pre-existing test executables (rebuilt from the
same sources before any measurement; noted for provenance). No gate,
threshold, or decision rule changed at any point.

## Files

| file | SHA-256 |
|---|---|
| `src/geometry/atlas.cpp` | `dfcc27b1a955bae21c33ad9750a2e4d200ab9d9a76e02aaccefceb28264ac4c2` |
| `src/geometry/bake.cpp` | `2bbb88647dd768e2612fb808a90e29681e9f031c34b0c83bbb08ff71732e206c` |
| `tests/geometry/atlas_tests.cpp` | `7f60295c5fdc43599b3ef21cdb3dda0d11716d0b46387bf8a1198e97294235cc` |
| `tools/atlas_perf_scale/atlas_perf_probe.cpp` | `aa264ac278bfc282b10a4cc6ecbb1ca84a5634857578aaae35ad018696868926` |
| `tools/atlas_perf_scale/evaluate.py` | `e2c4b343e2b1311220d2ffdb0c51ccf3cbb35f9abb564925409eb445a688e9de` |
| `tools/atlas_perf_scale/CMakeLists.txt` | `87073e7fce7a1260bc58f5a24603238f1c0285e05f1b8661413347c1053afaa3` |
| `Docs/07_validation/atlas-perf-scale/PLAN.md` | `67711f6c6fb4247f151814e8662740e199f66b7da8a97570f0008ab487283079` |
| candidate probe exe (frozen) | `2fc7ddb164e7698ef1802bce08e65a029227ba012fc9dabb333d956e10b573a7` |
| baseline probe exe (frozen) | `55af43587bc6726efe7962dd18ee5447b455ab10ae83932f6e3230bd36830144` |
| decisive summary.json | `4bbe07b20707a79c860c0c74da6d52b5dcc87370cb2d5f37e0ae319af683cd90` |
| preregistration.json (93 files) | `eca09c19d7d2dcd59bf4f133e2fda4686adbdfbc8740061f576cb9fa258b365b` |
| dev-baseline summary.json | `7dcdb194e5ee1c19001d9455d37e417f9cf25957769c1b1cba5c2d97ba8e74dd` |

Evidence under `D:/ARCMesh/atlas-perf-scale-20261213/`: `dev-baseline/`
(pre-change probe runs, ablations, instrumented-probe builds and logs,
scaling runs), `dev-candidate/` (candidate dev runs, native-test logs,
controls), `freeze/preregistration.json`, `results/` (decisive
per-case run.json/layout/GLB/strict/blender + summary + LF SHA256SUMS
verified post-exit), `results-run.log`, `build-baseline/` +
`build-candidate/` (frozen probe builds). Nothing deleted; no commits
or pushes; the `arcmesh` application was never executed (native test
executables and the isolated probes only); no GPU work; no
reconstruction; no consumed/real/W5/blind input opened — only the two
allowlisted PLYs and this workstream's synthetic fixtures.

## Limitations

- The 0.5x retained-atlas bar is missed (0.596x / 0.741x). The remaining
  retained cost is dominated by exact pair tests in merge sweeps over
  500-3,000-triangle combined charts; closing it needs incremental
  merge verification (below), not more micro-tuning.
- Baseline 800k fragments/helicoid were not run to completion in dev
  (recorded `not-run-dev` in the frozen comparator): candidate
  completion there (362 s / 318 s) stands alone, with trend estimates
  (>3,000 s / ~1,600 s from measured 50k->200k superlinearity) labelled
  as estimates, not measurements.
- The merge bound changes layouts on giant-chart synthetics (listed
  above). Retained meshes are hash-proven unaffected; large planar
  real-capture charts (facades) would see fewer merges into them —
  fragments there fall back to grouping, which shares rectangles.
- Peak RSS exceeds baseline by >10% on three small cases (SweepKey and
  coords transients); at 800k the overhead is <= 6%.
- Bake is essentially unchanged; the dense seam solve was exercised at
  3,071 charts in one component (crumple-800k, ~seconds within a 6.1 s
  bake) — larger single-component chart counts remain unmeasured.
- Crumple full-pipeline seam/coverage at 800k sit outside retained
  thresholds (0.1000 / 0.944) with no baseline full run to compare;
  reported as an unbaselined synthetic observation, not a regression.
- Synthetic development evidence only. No release qualification is
  claimed; per-component coverage and the Blender exact-vertex-count
  items remain exactly as texture-release left them (parked verdicts /
  importer welding), unchanged by this work.

## The one next action

Implement incremental merge verification: on the merged plane, test only
neighbour pairs (shared-edge/vertex topology inside the combined chart)
plus cross pairs with overlapping boxes, reusing the fit's collected
projections — same acceptance predicate, per-absorb work bounded by
fragment size instead of combined-chart size. That is the remaining
quadratic (fragments-800k already spends 362 s mostly in 109M prefilter
attempts; helicoid-800k spends 318 s in capped sweeps) and the only
identified route to the missed 0.5x bar on retained meshes without
touching any acceptance decision.
