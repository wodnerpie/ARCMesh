# W104 isolated CPU atlas correctness experiment: within-chart UV overlap

Question (parent-owned, after W103): W103 verified that all 15 leakage samples
on production-generated atlases map to different world points strictly inside
two UV triangles in the same chart (`Docs/07_validation/w103_leakage_owner_diagnostic.md`).
Fixing the metrics alone would conceal the overlap. Can one isolated
`atlas.cpp` overlay eliminate within-chart positive-area UV triangle overlap
by detection at chart acceptance, merge and validation — with production
bake/metrics unchanged, no epsilon tuning, no triangle removal, no policy
change — and where is the overlap introduced in the first place?

**Verdict: yes, viable, with measured costs.** The overlap on the dev ordinary
mesh is introduced by `mergeSmallCharts` (all 134 overlapping source-triangle
pairs cross a merge boundary and involve a <32-triangle fragment; with merging
disabled the production atlas is overlap-free; the pair set is identical at
512/1024/2048, so quantisation creates none of them; single-triangle charts
are clean, so packing creates none). The overlay detector — exact
positive-area intersection tests on the plane projection at acceptance and
merge, on the emitted float32 UVs after packing, and in `validateAtlas` —
produces atlases with **zero** oracle overlap pairs on both retained meshes,
and paired fresh-camera bakes leak **0** texels (baseline 10 ordinary, 5
thin-gap; all baseline leaks non-occlusion). Quality costs are small:
charts 45→46 (ordinary) and 276→273 (thin-gap), duplicate vertices
+1.6%/+0.01%, density and coverage unchanged within 0.6%, max distortion
unchanged at 0.225, seam/sharpness unchanged within 3%. The cost that matters
is build time: atlas build 6.1× slower (0.68→4.17 s ordinary, 1.78→10.81 s
thin-gap), whole bake+evaluate pipeline 2.6–3.3×, peak RSS within 2 MB. No
production file was changed; this is an experiment result for the parent to
integrate or reject, not a release claim.

Compliance: fresh files only — `tools/w104_overlay/geometry/atlas.cpp`,
`tools/w104_integration/CMakeLists.txt`, `tools/w104_integration/w104_probe.cpp`,
`tools/w104_evaluate.py`, this report. No prior tool/evidence, production
file or `AGENTS.md` edited by W104 (verified: production atlas.cpp SHA-256
unchanged from session start; the working tree's pre-existing modifications
are not W104's). Nothing deleted; no commits, pushes, installs or downloads;
no GPU; no reconstruction; no real/closed/reserved/W5/blind or past
prospective evidence touched (W72/W103 evidence read only as documents).
Only inputs read: the two W66-diag dev PLYs
(`W66-diag-20261212/dev-eval1/results/arms/{ordinary,thingap}/whole512_cand.ply`,
SHA-256 `617cf2fa…` / `abdf296e…`, re-verified before every use and frozen
into the preregistration) with fresh procedural RGB/cameras built into the
probe. All builds, compiler cwd, `TEMP`/`TMP` and outputs under fresh
`D:/ARCMesh/W104-diag-20261212/` (dev) and `D:/ARCMesh/W104-prospective-20261212/`
(confirmation). No background shells, no subagents launched, no user
questions. The zero leakage gate is preserved exactly; no epsilon was tuned,
no triangle removed (every source triangle keeps exactly one slot in both
variants — slot counts are identical in every paired run), and no charting
policy changed (same cone, distortion limit, merge and packing rules; the
overlay only adds rejection tests that feed the existing split machinery).

## Origin trace (dev ordinary, baseline atlas variants × independent oracle)

The oracle (below) was run on production `buildAtlasCompact` variants of the
ordinary mesh. Charting is size-independent in production, so size variation
isolates quantisation; merging/grouping are jointly gated by
`minChartTriangles`; grouping alone cannot create overlap (islands keep their
own planes and `packIslands` places them in disjoint sub-rectangles, and the
no-merge atlas proves each island is internally clean).

| variant | charts | oracle pairs | reading |
|---|---:|---:|---|
| default (1024, merge on) | 45 | 134 | the defect |
| minChartTriangles=0 (no merge, no grouping) | 2296 | 0 | clean before merge |
| target 512 | 45 | 134 (identical source-pair set) | quantisation flips none |
| target 2048 | 45 | 134 (identical source-pair set) | quantisation flips none |
| maxAngle=0, minChart=0 (single-triangle charts) | 28243 | 0 | packing alone creates none |

Pair-level attribution on the default atlas: all 134 pairs have their two
source triangles in **different** no-merge charts, and all 134 involve a
<32-triangle fragment chart — i.e. `mergeSmallCharts` absorbed a fragment
onto a target plane where the fragment's projection folds onto the target's
triangles (each side was clean on its own plane). Initial grow/refine
acceptance admitted no overlapping chart on this mesh (candidate no-merge
charting is byte-identical in summary to baseline no-merge). The overlay
therefore checks merge *and* acceptance: acceptance is where a differently
shaped mesh (the helicoid control below) folds, merge is where this mesh
folds. 84 of the 134 pairs overlap by <1 texel², yet together they contain
157 texel centres strictly inside two triangles — exactly W103's ordinary
census (157) — which is why the test is geometric positive area, not
texel-centre based: a sub-texel overlap can still contain a centre.

## The overlay detector

One generated copy of production `atlas.cpp` (LF-normalised; semantic diff
+895/−11 lines) with four additions, nothing else changed:

1. **Exact pair test.** Two closed triangles conflict iff their intersection
   has positive area. Orientation signs are computed by a double filter
   (|det| > 1e-12·scale decides; the rounding error of the filtered
   computation is ~1e-15·scale, three orders below the threshold) with an
   exact arbitrary-precision fallback (own big-integer arithmetic on the
   exact binary coordinates, MSVC `_umul128` limb products) for everything
   near-degenerate, including exact zeros from coincident points (fast
   path). No tolerance decides any case. Classification: identical/nested
   (all points in the closed other triangle), proper edge crossings, and
   separating-edge exclusions are read off one reused 3×3 orientation-sign
   matrix per triangle; shared full edges (the mesh-adjacency case) settle
   by one sign (same side = positive overlap, opposite = shared edge);
   exactly-one-shared-point pairs settle by wedge-direction overlap at the
   shared vertex; disjoint pairs may be proven separated by a double
   separating-axis filter only with a gap >1e-9× the projection error scale
   (everything else falls through to exact signs). The residual
   vertex-on-edge configurations (a vertex inside the other triangle with
   crossings only at vertices — no proper crossing, no separating edge)
   go to exact rational Sutherland–Hodgman clipping in homogeneous
   coordinates. Zero-area triangles can never enclose area and are skipped.
2. **Candidate search.** X-sweep over bounding boxes with an active set
   (deterministic order; one index per live triangle; no all-pairs scan):
   for a chart-sized tiling the active set is about one column, so cost is
   ~one bounding-box test per neighbouring pair.
3. **Integration.** `refineCharts` acceptance additionally requires the
   chart's own plane projection (same arithmetic as `fitChartPlane`) to be
   overlap-free; `mergeSmallCharts` additionally requires the merged chart
   to be overlap-free on the merged plane. Rejections reuse the existing
   machinery unchanged (narrower-cone regrowth, then median bisection;
   strictly smaller charts each time, singletons always accepted), counted
   with the inversion splits because the frozen header has no overlap
   counter. After packing, `packPreparedChecked` re-tests the emitted
   **float32** UV triangles of every chart (float32 widened to double is
   exact, ×side ≤8192 stays exact in double) and bisects any offending
   island into two same-plane islands placed disjointly — a safety net for
   quantisation-created overlaps; it fired zero times on both retained
   meshes (candidate inversion splits: ordinary 0 = baseline 0; thin-gap
   3 total across all stages). `validateAtlas` applies the same test to
   emitted layouts of any provenance and fails naming chart, slots and
   source triangles.
4. **Independent oracle** (`tools/w104_evaluate.py`, no shared code with the
   C++ detector): exact `Fraction` coordinates from the exported float32
   UVs, bounding-box grid candidate generation (verified against brute
   force in `oracle-selftest`: grid is a superset filtered by the exact
   test, 200 random sets, plus known analytic areas incl. the
   vertex-on-edge case area = 256 texels²), rational clipping areas, and
   texel-centre counts inside each overlap polygon.

## Synthetic controls (89/89 frozen checks PASS)

Hand layouts through `validateAtlas` in both executables (baseline must
pass the overlap cases under old rules, candidate must reject naming
"overlap"; oracle counts must agree): clean shared edge, vertex touch,
partial shared edge opposite sides, shared-base opposite sides,
separated charts, repeated-vertex zero-area triangle; identical, nested,
crossing, sub-texel nested (0.125 texel²), partial-edge same-side, and the
degenerate vertex-on-edge overlap (decided only by the clipping fallback);
malformed index / UV outside / flipped / rectangle-overlap layouts rejected
by both; 64 deterministic random layouts adjudicated purely by the oracle.
Meshes through `buildAtlas`: flat grid (exact no-op), wrapped cylinder
(exact no-op — it splits cleanly), **helicoid fold** (two turns projecting
onto each other: baseline 1 chart, 640 oracle pairs; candidate 12 charts,
0 pairs), closed sphere (exact no-op; ends as one grouped multi-island
chart in both), non-manifold 5-fan edge (candidate valid, 0 pairs),
degenerate/repeated-index mesh (exact no-op), 51,200-triangle planar grid
(exact no-op, one chart; candidate build 59.9 ms vs baseline 27.8 ms —
the sweep stays near-linear), two stacked patches (exact no-op).
Visibility-positive controls on a clean quad bake: uncorrupted leaks 0;
corrupting every chosen source to a back-facing view leaks on all 2,304
observed texels (0 from occlusion); corrupting to −1 likewise — in both
executables, so the evaluator's zero is sensitivity-backed. Determinism:
repeated candidate ordinary atlas is layout-identical (SHA-256 of the
sorted-key layout JSON `4e8488ef…`).

## Paired production runs (fresh 18 cameras, production bake/evaluate)

Same recipe as W103 (16 azimuth × 25° + 2 near-polar, 3.2× radius, 256²,
procedural gradient RGB, `depthMap=nullptr`, default `BakeOptions`), atlas
1024² derived density, gutter 4. `measureViewVisibility` at stride 1
corroborates leaked counts in every run.

| mesh | | oracle pairs | leaked (occ.) | observed | charts | dup. verts | coverage | maxDist |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ordinary (dev) | base | 134 | 10 (0) | 251,900 | 45 | 4,431 | 0.6187 | 0.2249 |
| ordinary (dev) | cand | 0 | 0 (0) | 252,096 | 46 | 4,500 | 0.6224 | 0.2249 |
| thin-gap (confirm) | base | 240 | 5 (0) | 194,315 | 276 | 32,492 | 0.6933 | 0.2250 |
| thin-gap (confirm) | cand | 0 | 0 (0) | 194,442 | 273 | 32,495 | 0.6940 | 0.2250 |

Baseline counts reproduce W103 exactly on both meshes (10/5 leaks, 251,900 /
194,315 observed, 157 / 27 strict-overlap texel centres from the oracle's
polygon census) — a consistency check, not a W72 reproduction claim. On
thin-gap, 238 of 240 baseline geometric pairs are sub-texel (max area 1.02
texels²) yet contain the 27 centres W103 found; the candidate removes every
pair, not just centre-containing ones. Seam error and sharpness are
unchanged within noise (thin-gap seam mean 0.00819→0.00824, sharpness
0.4464→0.4459; ordinary seam mean slightly improves). Candidate density
equals baseline on both meshes (derived-density search holds texelsPerUnit).

Costs: atlas build ordinary 680.8→4,170.7 ms (×6.13), thin-gap
1,776.4→10,805.3 ms (×6.08); total probe time ×2.61 / ×3.33; peak RSS
70.7→72.6 MB / 86.1→86.2 MB. The build overhead is the merge-stage rescans
(≈1,900 successful-plane merge attempts on ordinary re-test the combined
chart; measured counters during development: 18.2M pair tests, 558M sweep
visits, exact-oracle fallbacks down to 1,192 after the shared-edge/cone/SAT
fast paths). An incremental merge check (cross pairs only, with a sound
plane-change argument for target-internal pairs) is the obvious follow-up
if the parent integrates this; correctness does not depend on it.

## Freeze, confirmation, and one disclosed finalization defect

Dev controls and the dev ordinary paired run completed first. Gates were
then frozen from the dev ordinary ratios with ~2–2.5× headroom (charts ≤1.25×,
duplicates ≤1.25×, density ≥0.95×, coverage ≥0.90×, max distortion ≤0.25
absolute, atlas build ≤15×, total ≤6×, RSS delta ≤128 MB, candidate leaked
= 0 exactly, baseline oracle pairs ≥1 as positive control) in
`gates.json`, hashed with both prospective executables, all
`src/geometry`+`src/image` sources, the overlay, both probe sources and the
thin-gap PLY into a 67-file preregistration; zero-launch preflight PASSed.
The single paired confirmation (one bake launch per frozen executable on
thin-gap) PASSed all 16 checks including every gate (see table; ratios:
charts 0.989, duplicates 1.0001, density 1.0, coverage 1.001, atlas build
×6.08, total ×3.33, RSS +0.13 MB).

Defect disclosure: the frozen evaluator's finalization crashed **after**
the PASS verdict, summary and preregistration copy were written, on a
one-word member-name typo (`cand-bake.json` for `candidate-bake.json` in
the SHA256SUMS list). No relaunch was made. The typo was fixed in
`tools/w104_evaluate.py` (the only post-freeze change to any frozen file),
proven to be the sole difference by reverting that one line in memory and
matching the preregistered SHA-256 (`c72686fb…`) exactly; all other 66
preregistered files re-verify unchanged. Finalization was then completed
post-exit over the actual members and verified in-process and by external
`sha256sum -c` (6 entries OK, 0 CR bytes). The decision logic, gates and
oracle that produced the verdict are byte-identical to the frozen versions
by that hash proof.

## Residual disagreements and limitations

- Origin is traced on dev ordinary only (merge stage). The single
  confirmation launch deliberately does not re-trace thin-gap origins
  (no-merge/single variants would be extra thin-gap launches); the fix
  checks acceptance and merge both, and thin-gap candidate inversion splits
  total 3, so thin-gap overlaps were again overwhelmingly merge-stage —
  stated as inference from the counter, not a traced fact.
- The post-pack float32 safety net never fired on either retained mesh, and
  no builder control demonstrates a quantisation-created overlap being
  caught by it; float32 defence rests on (a) identical pair sets across
  512/1024/2048 on ordinary, (b) hand-layout validate tests on float32
  coordinates, and (c) the net's termination argument. A mesh engineered
  with sub-ulp projection gaps could still exercise it — untested end-to-end.
- Overlap-driven splits share the `inversionSplits` counter (frozen header);
  acceptance-stage, merge-stage and pack-stage firings are not separately
  observable from layout stats. Production integration should add a
  dedicated counter.
- Sweep worst case (many chart-spanning slivers sharing an x-range) degrades
  toward quadratic bbox visits; the 51,200-triangle grid and both production
  meshes stay near-linear, but an adversarial fan mesh was not timed.
- Production runs use `depthMap=nullptr` fresh cameras (as W103): occlusion
  leaks are impossible by construction there; leaked-from-occlusion is
  reported (0 everywhere) but depth-driven divergence is out of scope.
- Synthetic evidence only; no production default changed, nothing promoted,
  no release gate claimed. The overlay is a generated copy — integration
  means porting its semantic diff (+895/−11) into production `atlas.cpp`,
  adding an overlap counter to `atlas.h`, and re-running the repo atlas
  tests (not run here; the paired libraries differ only in this TU).

Decision: **the atlas fix is viable** — it eliminates the overlap class that
causes the W103 leaks on both meshes with small quality cost and a bounded,
measured build-time cost (~6× atlas build, ~3× total pipeline). Recommend
the parent integrate the detector (acceptance + merge + validate + post-pack
net), add the stats counter, promote the H/R/S controls into the repo test
suite, and consider the incremental merge-check optimisation separately.

## Files

| file | bytes | SHA-256 |
|---|---:|---|
| `tools/w104_overlay/geometry/atlas.cpp` | 128,334 | `9f75aff9fd92a4c8e49c97b08fd0b5ea127cb30e57c017ef4c7571d764471bf5` |
| `tools/w104_integration/CMakeLists.txt` | 4,234 | `8ed37b80de86c73722d7c8f306043035acf18d30318f28ca871520699fc507eb` |
| `tools/w104_integration/w104_probe.cpp` | 46,422 | `bf58982755f07a255242729ce8be11c7a91263acd0b6333e3f2bf48a059cf54c` |
| `tools/w104_evaluate.py` (post-fix; frozen `c72686fb…` differs by one line, proven above) | 46,345 | `84c3880a5d9e0b043ed9cf0566c39bf02d3c18a36caa891f8e624eda8734f815` |
| `Docs/07_validation/w104_atlas_overlap_experiment.md` (this report) | — | — |

Evidence: dev under `D:/ARCMesh/W104-diag-20261212/evidence-dev/`
(controls, atlas variants, trace, paired bake summary); confirmation under
`D:/ARCMesh/W104-prospective-20261212/results/` with LF `SHA256SUMS`
(6 entries, 0 CR bytes, `sha256sum -c` OK post-exit); preregistration
(67 files) at `D:/ARCMesh/W104-prospective-20261212/preregistration.json`
(copy in results/). All LF.

## Commands and timings (slowest + totals)

Every non-trivial shell command was wall-timed with `time`. Slowest single
shell command: the confirmation evaluator run, **133.0 s** (inside it:
baseline probe wall 4.153 s, candidate probe wall 13.078 s per
`confirm-probe.log`; the rest is the Python Fraction oracle over two
142k-triangle layouts). Slowest build: prospective build **61.9 s**
(dev builds: first attempts 33.1 s and 28.2 s ended in compile errors —
probe macro/string issues, then MSVC `__int128` — subsequent incremental
rebuilds 1.8–7.4 s each). Slowest dev probe run of a superseded design:
candidate ordinary atlas with the first (grid + unoptimised pair test)
detector, 156.3 s; after the sweep/shared-edge/cone/SAT optimisations the
same build is 4.39 s. Total timed shell time across the session ≈ 15 min,
dominated by the Python oracle (`check-controls` ≈24 s ×3, trace ≈63 s,
paired bake checks ≈26 s each, confirmation ≈133 s) and the builds above.

```text
cmake -S tools/w104_integration -B …/W104-diag-20261212/build -G "Visual Studio 17 2022" -A x64   (2.019 s)
cmake --build … --target w104_probe_base w104_probe_cand                                            (33.092 s fail; 28.247 s fail; 6.963 s OK; incremental rebuilds 1.8–7.4 s)
python tools/w104_evaluate.py oracle-selftest                                                       (2.042 s, PASS)
w104_probe_{base,cand} controls …                                                                   (0.8–1.3 s each; final cand 0.165 s)
python tools/w104_evaluate.py check-controls …                                                      (≈24 s, 89/89 PASS)
w104_probe_base atlas ordinary {default,nomerge,512,2048,single}                                     (0.12–2.08 s each)
w104_probe_cand atlas ordinary default                                                               (4.390 s final; 156.301 s first detector version)
w104_probe_{base,cand} bake ordinary 1024                                                            (2.386 s / 6.091 s)
python tools/w104_evaluate.py trace … ordinary variants                                              (63.110 s)
python tools/w104_evaluate.py check-bake-pair … ordinary                                             (26.103 s)
cmake … prospective configure + build                                                                (2.068 s + 61.873 s)
python tools/w104_evaluate.py freeze … (67 files)                                                    (0.233 s)
python tools/w104_evaluate.py preflight …                                                            (0.148 s, PASS, zero launches)
python tools/w104_evaluate.py confirm …                                                              (133.036 s shell; PASS; finalization typo crash post-verdict)
python finalize.py (one-line proof + post-exit SHA256SUMS)                                           (0.186 s)
sha256sum -c SHA256SUMS (in results)                                                                 (0.087 s, rc 0)
```
