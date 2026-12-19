# W103 focused CPU synthetic leakage diagnostic: bake writer vs evaluator owner disagreement

Question (parent-owned, after W72): `Docs/07_validation/w72_real_pipeline_handoff.md`
reports leakage ordinary 1 texel, thin-gap 4 texels, **zero attributed to
occlusion**, on retained synthetic meshes. `src/geometry/metrics.cpp:565`
(`locateSurface`) then `:578` (chosen `sourceView`) then `:606`
(`probeVisibility`) re-tests the texel the bake chose; the writer is
`src/geometry/bake.cpp:872-1020`. Can the **current unmodified production**
disagree on a chosen source under identical defaults, and why?

**Verdict: yes — deterministically, by three distinct mechanisms, and one of
them occurs naturally in the production atlas on both W66 synthetic meshes.**
The mechanism that fires on production atlases is competing-owner divergence
under within-chart UV fold overlap: the writer takes the *first slot in slot
order* whose barycentrics are `>= 0` (`covered[]`, bake.cpp:858-868), while
the evaluator takes the *max-min-barycentric* candidate with a `-1e-9`
tolerance (metrics.cpp:207-211). Where a chart parametrisation folds over
itself in UV, those are different triangles sampling different surface
points with different normals, and the re-test can flip to `backface` even
though the view the bake chose plainly sees the writer's point. All 10
ordinary (dev) and all 5 thin-gap (confirmation) production leaks are
exactly this class, all `backface`, zero from occlusion — the same signature
as W72's 1 + 4. This is **not** a W72 reproduction claim (different cameras,
atlas size, no depth maps here; see Limitations); it is an independent
incidence on the same two meshes showing the code path is reachable in
production atlases today.

Compliance: fresh files only — `tools/w103_integration/CMakeLists.txt`,
`tools/w103_integration/w103_probe.cpp`, `tools/w103_evaluate.py`, this
report. No prior tool/evidence, production file, or `AGENTS.md` edited by
W103 (the working tree was already dirty with pre-existing user changes;
W103 added only the untracked files above). Nothing deleted; no commits,
pushes, installs, downloads; no GPU (W65/W66 CPU stack, inherited);
no reconstruction; no real/closed/reserved/W5/blind or prior prospective
evidence touched. Only inputs read: the two W66-diag dev PLYs
(`W66-diag-20261212/dev-eval1/results/arms/{ordinary,thingap}/whole512_cand.ply`,
SHA-256 `617cf2fa…` / `abdf296e…`, re-verified before every use) with fresh
procedural RGB and new dev cameras. All builds, compiler working
directories, `TEMP`/`TMP` and outputs under fresh
`D:/ARCMesh/W103-diag-20261212/` (dev) and
`D:/ARCMesh/W103-prospective-20261212/` (confirmation). No background
shells, no subagents launched, no user questions. No production change, no
gate weakened, no tuning, no release claim.

## Why disagreement is possible at all (code reading)

Both paths share `evaluateView` (`testVisibility`): given identical
(world, normal, view, options) the verdicts are identical, except the bake
additionally applies the mesh-ray test (`VisibilityContext` with BVH and
`skipTriangle = owner`), which can only make the writer *stricter*. The
evaluator calls `testVisibility(..., nullptr)` (metrics.cpp:251), so it can
never report `occludedByMesh`; depth, incidence, frustum and behind-camera
verdicts are the same function. Therefore a leak (bake accepted, evaluator
rejects) requires the *inputs* to differ. The inputs that can differ are
exactly the owner selection and the sample derived from it:

| | writer (`bake.cpp`) | evaluator (`metrics.cpp`) |
|---|---|---|
| owner | first slot (slot order) with all barycentrics `>= 0`; `covered[]` first-wins (:858-868) | candidate with largest `min(bary)` (`-1e-9` tolerance), ties to first in grid cell (:207-211) |
| barycentric formula | `((cy-ay)(u-ax)-(cx-ax)(v-ay)) * (1/det)` (:853-857) | `((y1-y2)(u-x2)+(x2-x1)(v-y2)) / denom` (:202-206) |
| normal | blend normalised; **geometric fallback when blend length is exactly 0** (:874-879) | blend normalised; **zero vector kept when length is 0** (:217) |
| options | production: defaults, only `gutterDilation` set (`src/app/surface_stage.cpp:652-653`; W72 probe likewise) | `BakeOptions{}` defaults (metrics.cpp:26) |
| mesh ray | yes (BVH, skip owner) | no (`nullptr`) |

Options mismatch and source-index mismatch are therefore already excluded
for the production path (and for W72's harness, which mirrored both); the
probe confirms their sensitivity separately as labelled non-production
controls (C6/C6b below). Every genuine leak must come from owner/world/
normal divergence: (a) UV overlap/fold → different owner, different world;
(b) shared-edge tie broken differently by the two formulae, with
split-vertex normals → different normal on the same world point;
(c) exact zero blend → bake uses geometric normal, evaluator uses zero
normal → `backface`; (d) near-zero blend → rounding differences in the two
barycentric formulae produce materially different normalised directions
near the incidence floor.

## Method (frozen before the single confirmation)

Probe `tools/w103_integration/w103_probe.cpp` (W72 pattern: pulls the exact
W66→W65 stack via `add_subdirectory`, links `w65_geom_cand`/`w65_image`;
production `bakeTexture`/`evaluateTexture`/`testVisibility`/
`buildAtlasCompact`/`validateAtlas`/`readPly` called unmodified). Read-only
replicas of the writer owner/sample (`writerScan`) and evaluator lookup
(`buildGridReplica` + `evaluatorSample`) attribute each texel; they never
feed back into production calls, and the evaluated texture is the texture
`bakeTexture` returned, untouched except in the labelled corrupt controls.
Parity gates, checked for every case before any attribution is trusted:
(i) every valid texel's chosen view passes production `testVisibility` on
the writer replica sample *with* the production mesh context
(`parityWriterViolations == 0`); (ii) replica-predicted leak and
leak-from-occlusion counts equal `evaluateTexture`'s exactly
(`parityEval`). Both held on every case below.

Crafted miniature controls (hand-built layouts, one front camera unless
noted): C0 clean quad; C1 exact normal cancellation (normals `+2z,-2z,-2z`,
blend exactly 0 on texels `x+y=3`); C1b all-zero normals; C2 shared diagonal
with split-vertex opposite normals; C3 UV-overlap fold (slot1 homothetic
half-copy anchored at slot0's vertex, back-facing flap behind); C3b
centroid-shrink overlap control; C5 occluder mesh-ray asymmetry; C6 relaxed
bake incidence floor (non-production); C6b permuted evaluator sources
(non-production); P1 corrupt `sourceView`→back-facing view; P2 fake near
depth at evaluation only; P3 corrupt `sourceView`→-1; C4 near-zero-blend
precision search over a frozen grid (70,001 log points, t∈[1e-13,1e-6]).

Production runs: `readPly` → `buildAtlasCompact` (target 1024, gutter 4,
derived density) → `validateAtlas` → atlas census (replica over all texel
centres) → bake from 18 fresh procedural cameras (16 azimuth × 25°
elevation + 2 near-polar, distance 3.2× bounding radius, 256², procedural
gradient RGB, `depthMap=nullptr`) with default `BakeOptions` →
`evaluateTexture` + `measureViewVisibility` (stride 1) corroboration.

Freeze protocol (W88 pattern): dev miniature controls + dev ordinary run
first; then prospective build; freeze of 70 files (W103 tools, W66/W65
CMake, all `src/geometry`+`src/image` sources, overlay MC TU, audit TU,
prospective exe, thin-gap PLY) incl. decision rules v1 — first freeze
caught a typo in the expected thin-gap hash constant in the evaluator
(exit 1, zero launches; fixed in `tools/w103_*` only, re-frozen) — then
zero-launch preflight PASS, then exactly **one** disjoint confirmation
launch (thin-gap production), then strict finalization.

## Crafted results (dev, diag root; 26/26 frozen checks PASS)

| case | valid | leaked | occ | reading |
|---|---|---|---|---|
| C0 clean | 676 | 0 | 0 | negative control green |
| C1 zero-blend fallback | 10 | **4** | 0 | exactly the `x+y=3` texels; writer `geometricFallback=true`, evaluator raw normal `[0,0,0]` → backface |
| C1b all-zero normals | 36 | **36** | 0 | every valid texel leaks backface (bake geometric vs evaluator zero) |
| C2 shared-edge split normals | 21 | **1** | 0 | texel (1,1) on the diagonal: writer slot0 barycentric exactly 0; evaluator slot1 `least = 4.17e-17 > 0` wins max-least → normal flips 180°, world identical |
| C3 UV-overlap owner | 378 | **73** | 0 | strict overlap; evaluator owner = back flap → backface |
| C3b centroid-shrink overlap | 378 | 0 | 0 | overlap present (78 strict runner-up texels) but winner never changes → no leak |
| C5 mesh-ray asymmetry | 225 | 0 | 0 | bake rejects 153 occluder-shadowed evaluations; evaluator (no mesh test) cannot leak them — asymmetry is benign for leakage |
| C6 relaxed bake floor (non-prod) | 676 | 676 | 0 | options mismatch would leak everywhere it applies; production never does this |
| C6b permuted sources (non-prod) | 676 | 676 | 0 | index mismatch detected; production passes one array to both |
| P1 corrupt source→back view | 676 | 676 | 0 | positive control detected |
| P2 fake near depth at eval | 676 | 676 | 676 | positive occlusion control: evaluator **does** attribute occlusion when present |
| P3 corrupt source→-1 | 676 | 676 | 0 | positive control detected |
| C4 near-zero blend precision | 1100 | **1** | 0 | found at first grid point t=1e-13: texel (20,30), same owner, raw blend 4.7e-14, normal angle differs 0.60°, incWriter 0.15347 ≥ 0.15 > incEval 0.14304 |

So all four hypothesised mechanisms are real in the shipped code:
zero-normal fallback divergence (C1), shared-edge tie + split normals
amplified by formula rounding (C2), competing owner under UV overlap (C3),
and near-zero-blend precision at the incidence floor (C4). Positive
controls P1-P3 prove the evaluator detects truly invalid chosen sources
(including occlusion, P2), so a zero occlusion count is informative, not
blindness. C5 proves the mesh-ray asymmetry runs the other way (writer
stricter) and cannot create leaks.

## Production-atlas occurrence (crafted pathology separated from production)

Dev ordinary (`D:/ARCMesh/W103-diag-20261212/evidence-dev/production-ordinary.json`):
atlas 1024², 45 charts, 28,246 slots, `validateAtlas` **passes**; valid
251,900 texels; **leaked 10, from occlusion 0**, parity exact,
`measureViewVisibility` stride 1 corroborates (chosen-but-hidden = 10).
Census over chart-rect texels: 648,788 in-rect; 157 strict-overlap texels
(second candidate `least > 1e-9`); 67 valid texels where evaluator owner ≠
writer owner — **all 67** with different world point (>1e-6) and different
normal (>0.01°); zero zero-length or near-zero (<1e-6) writer blends.
Every leak: owner differs, `worldDist` 0.023–0.054, normal angle 21–94°,
incWriter 0.31–0.80 (plainly visible) vs incEval < 0.072 (backface),
writer/evaluator owners in the **same chart** (charts 0, 10, 13, 26;
source triangles far apart, e.g. 2289 vs 2892) — i.e. within-chart
parametrisation folds, at texels where both triangles are strictly
interior (second `least` 0.013–0.134, not edge ties).

Confirmation thin-gap (single frozen launch,
`D:/ARCMesh/W103-prospective-20261212/results/`): atlas 1024², 276 charts,
142,583 slots, valid 194,315; **leaked 5, occlusion 0**, parity exact,
corroborated (hidden = 5). Census: 726,942 in-rect; 27 strict-overlap;
11 owner-differ valid (9 with different world and normal, 2 benign edge
ties); zero zero/near-zero blends. All 5 leaks same-chart owner-overlap
(charts 77, 126, 134), backface, freeze-classified `owner-overlap-world`.

Production separation summary: on both production atlases the *only*
mechanism observed is competing owner under within-chart UV fold overlap.
The C1 zero-normal and C4 near-zero-blend mechanisms are latent in code
but occur **zero** times on these meshes (census raw-length zeros/tiny/
small all 0). The C2 edge-tie mechanism occurs only benignly here
(2 thin-gap owner-differ texels with identical world/normal, no leak);
C2's leak needed split-vertex opposite normals on a shared edge, which
these MC meshes do not have. `validateAtlas` passes on both atlases: its
"no texel claimed by two charts" rule is rectangle-level
(`src/geometry/atlas.h:191-195`); within-chart UV triangle overlap is not
checked anywhere in charting or validation.

Relation to W72 (explicitly not a reproduction): W72's leaks were 1 + 4
with zero from occlusion under real depth maps and retained cameras/RGB at
395²/949² atlases. P2 shows genuine occlusion would have been attributed,
so W72's five leaks were backface/frustum/behind flips — exactly the
verdict family owner/normal divergence produces, and exactly what both
W103 production runs show (5–10 texels, all backface, all owner-overlap).
The counts differ because the cameras, atlas sizes and depth inputs
differ; W103 makes no claim about which texels leaked in the W72 run.

Uninstrumented parity: production counts above come from unmodified
`bakeTexture`→`evaluateTexture` on untouched textures (replicas are
read-only post-hoc attribution, gated by exact count parity on every
case). No production file was edited; the probe exe was built from the
tree as-is at freeze.

## Root cause and recommendation (no production change made here)

Root cause (production-relevant): **the writer and the evaluator resolve
texel ownership by different rules** — first-slot-covered (bake) vs
max-min-barycentric (evaluator). They agree everywhere except where two
UV triangles both contain the texel centre with positive barycentrics
(within-chart folds; rarely, edge ties with split normals). There the
evaluator re-tests a *different surface point* than the one the bake
sampled, so a correctly baked texel counts as leakage. The zero gate
therefore fails on fold overlap even when the bake is visibility-correct
for the point it actually wrote.

Recommended fixes, parent-owned, in order:

1. **Align evaluator ownership with the writer** (`metrics.cpp`
   `locateSurface`): first slot in slot order with bake-formula
   barycentrics `>= 0` — the exact surface the bake sampled. Or,
   equivalently, have the bake record owner identity and let the evaluator
   use it. Keep max-least only as a reported overlap census, not as the
   leak test's surface. This makes the leakage metric measure the rule
   the baker applied, as its own header intends.
2. **Stop producing folded charts**: detect interior UV-triangle overlap
   within a chart in `buildAtlas*` (split/invert like the existing
   inversion splits) and check it in `validateAtlas`. Census (157
   ordinary / 27 thin-gap strict-overlap texels) is the regression seed.
3. **Align zero-blend normal handling** (latent, census-zero here):
   evaluator should apply the same geometric-normal fallback as the bake
   at exactly-zero blend, or both should reject; near-zero blends (C4)
   then remain a precision footnote measurable by the raw-length census.
4. **Do not weaken the zero gate.** After (1), remaining leaks are true
   visibility holes. Regression tests: promote C0–C5/P1–P3/C4 from this
   probe into the repo test suite as bake-vs-evaluate agreement tests
   (expected: agreement on C0/C3b/C5, classified disagreement with the
   documented mechanism on C1/C2/C3/C4 until fixes land).

## Files

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w103_integration/CMakeLists.txt` | 1,529 | `85ebd76bfb66493a371cf09ae413e5f4c4f702cd5efba5296bfe3f44dec8e42d` |
| `tools/w103_integration/w103_probe.cpp` | 62,697 | `01ff39b85149cfe6828c298ae9b956ef0b8ce23011c2772f3276d8fc16d32e96` |
| `tools/w103_evaluate.py` | 22,138 | `d37de2442b04cb78930d601f84cb1822867fd6a880a5d5303812adb7ff21382a` |
| `Docs/07_validation/w103_leakage_owner_diagnostic.md` | (this report) | — |

Evidence: dev under `D:/ARCMesh/W103-diag-20261212/evidence-dev/`
(`crafted.json`, `crafted-summary.json`, `production-ordinary.json`,
`production-ordinary-summary.json`); confirmation under
`D:/ARCMesh/W103-prospective-20261212/results/` with LF `SHA256SUMS`
(5 entries, 0 CR bytes, `sha256sum -c` rc 0 re-verified after exit;
file SHA-256 `db4503e9cb622a6fcb3ceba845d5a773035ca9fbcbb738da9e19a69b1c518352`).
Preregistration (70 files) SHA-256
`ded318ce5e12be535a14b34e15b94f27ba9cdf6ae2daa3a16a49a324887d6763` at
`D:/ARCMesh/W103-prospective-20261212/preregistration.json` (copy in
results/). All LF.

## Commands and timings

Every non-trivial shell command was wall-timed. Slowest single command:
the **prospective build, 34.885 s** (diag build 33.884 s). Total timed
shell time ≈ **93 s**. Slowest probe launch: thin-gap confirmation
5.495 s (inside evaluator wall 5.680 s); ordinary production 3.848 s;
crafted suite 0.463 s (incl. the 70,001-point C4 grid).

```text
cmake -S tools/w103_integration -B …/W103-diag-20261212/build -G "Visual Studio 17 2022" -A x64   (2.822 s)
cmake --build … --target w103_probe                                                                (33.884 s; rebuilds 3.835 s, 3.755 s after dev fixes)
w103_probe crafted …/evidence-dev/crafted.json                                                     (0.463 s)
w103_probe production …/ordinary/whole512_cand.ply …/production-ordinary.json 1024                  (3.848 s)
python tools/w103_evaluate.py check-crafted …   (0.132 s, 26/26 PASS)
python tools/w103_evaluate.py check-production … (0.100 s, PASS: 10 leaks, all owner-overlap-world)
cmake -S tools/w103_integration -B …/W103-prospective-20261212/build …                              (2.344 s)
cmake --build … --target w103_probe                                                                (34.885 s)
python tools/w103_evaluate.py freeze … (70 files)                                                    (0.157 s after typo fix; first attempt 0.864 s, exit 1 gate)
python tools/w103_evaluate.py preflight …/preregistration.json                                       (0.134 s, PASS, zero launches)
python tools/w103_evaluate.py confirm …                                                              (5.680 s shell; probe 5.495 s; PASS 5 leaks, all owner-overlap-world)
sha256sum -c SHA256SUMS  (in results)                                                                (0.034 s, rc 0)
```

## Limitations

- Production runs use `depthMap=nullptr` (fresh dev cameras, procedural
  RGB): depth-occlusion leaks are impossible by construction there, and
  the mesh-ray test (writer-only) still ran. With real depth maps,
  owner divergence could additionally flip `occludedByDepth`; P2 shows
  the evaluator attributes that correctly when inputs agree.
- No W72 reproduction: retained cameras/RGB/depth and 395²/949² atlases
  from the W72 prospective run were not used (only the two dev PLYs with
  new cameras). Consistency of signature is reported, identity is not
  claimed.
- Atlas target 1024² for both production runs (W72 used derived density
  at cap 2048); fold overlap is a charting property, but exact texel
  counts are atlas-size dependent.
- C4's search grid is finite (70,001 points); it found a straddle at the
  first point. The grid bounds are frozen in the probe source (hashed).
- Synthetic evidence only; no production default changed, nothing
  promoted, no release gate claimed. Fixes above are recommendations for
  the parent, not implemented here.
