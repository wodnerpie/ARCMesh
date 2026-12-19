# W80 preregistration (FROZEN before the single prospective measurement)

Follow-up to W79 (`w79_evaluation.md`, GUARD-CANDIDATE-PASS on pooled
synthetic gates). W79's own limitations record (lines 129-134, 178-183 of
that report) is the motivation: its stress plate's held pixels (155/59/85
per view) sat inside pooled interior/band denominators, per-component MAE
was not serialised, and whether accepted 4x4 taps cross surfaces despite
the guard was not measured per stratum. W80 therefore tests the **unchanged
hash-verified W79 guarded overlay against production bilinear only**, on
fresh disjoint multi-view fixtures, with **independent matched
per-view/component/band scores** for every stress stratum, paired
aligned-vs-misaligned controls, an accepted-tap surface-crossing audit, and
a paired native bake timing/memory measurement. No kernel tuning: the
guard semantics below are frozen exactly as W79 froze them.

## Compliance (frozen)

- New files only: `tools/w80_probe.cpp`, `tools/w80_evaluate.py`,
  `tools/w80_freeze.py`, this preregistration and
  `Docs/07_validation/w80_evaluation.md`. The W79 harness is reused by
  reference where practical: `tools/w79_gen_overlay.py` is invoked
  unchanged (hash-bound at freeze) to regenerate the guard overlay, and the
  W80 probe/evaluator derive from the W79 probe/evaluator (same production
  bake/export seam, same field/mask/metric definitions, same W72 gates).
- All TEMP/TMP, OBJ, compiler cwd, builds and evidence under fresh roots
  `D:/ARCMesh/W80-prospective-20261212/` (prospective) and
  `D:/ARCMesh/W80-dev*/` (dev rehearsals, retained).
- No edits to prior tools, production sources or `AGENTS.md`; nothing
  deleted (including temp/test evidence); no installs/downloads, commits
  or pushes; CPU only; no reconstruction; no real, closed, reserved, W5 or
  blind inputs; no W72/W76/W77/W78/W79 retained-capture or fixture inputs
  (W72 thresholds reused as absolute gates only; fresh disjoint synthetic
  scenes defined in the probe). Single prospective suite after freeze:
  stages refuse to rerun; no tuning or retry after freeze. Freeze and
  preflight abort before any launch on any hash/mask/minima mismatch.
- No background shells, subagents or user questions (parent-owned). Every
  non-trivial shell command is wall-timed; slowest and total are reported.
- No analytic truth, alpha, masks or component ids feed the bake or the
  guard decision: the guard reads only the production
  `renderUntextured` depth map (via `View::finalise`, as carried in
  `BakeSourceView::depthMap`). Source alpha is opaque on every pixel.
  Ground truth (analytic fields/depths/component labels) is used only to
  generate source RGB (as W77-W79) and for evaluation stratification.

## Candidate kernel semantics (frozen, identical to W79)

Separable Catmull-Rom (a=-0.5) at pyramid level 0 **only when every tap**
of the 4x4 neighbourhood (x0-1..x0+2, y0-1..y0+2 around the clamped floor
cell) in the source view's production depth map (`renderUntextured` swept
into `SweepPixel` entries exactly as `View::finalise` in
`src/app/surface_stage.cpp`; the `BakeSourceView::depthMap` the bake
already carries) is valid, finite, strictly positive, and consistent with
the projected sample's camera-z depth `dProj` within the production
relative occlusion margin `BakeOptions::occlusionMarginRelative` (0.02),
two-sided: `|tapDepth - dProj| <= 0.02 * dProj`. Any failure (border,
null depth map, camera-grid mismatch, non-finite/non-positive projected
depth or margin, or the first failing tap in row-major order:
invalid -> bad-depth -> near -> far) falls back to exact production
`sampleBilinear`. Levels >= 1 always use production bilinear. The value is
returned unclamped (overshoot preserved in the float texture; the
exporter's clamp01 is the only later clamp). Kernel arms: `bil`
(production `src/geometry/bake.cpp`, kernelId 0) vs `guard` (the
regenerated W79 overlay `overlay/bake_guard.cpp`, kernelId 1). The
unconditional CR arm is **not** run in W80; CR appears only inside the
probe replication as the accepted-read reference for guard exactness
(W79 mechanism retained).

Hash-verified overlay binding (freeze aborts on any mismatch):
production `src/geometry/bake.cpp` SHA-256
`4e4554ff77659de7ef498f8c6be53279f4df80fae607f11b3110568771a5a16c` (the
W79-frozen production bake), generator `tools/w79_gen_overlay.py` SHA-256
`e1898ee69379403b1867b2c680fb8f4daabf585d7af7a6a3c5690ba9eddb0f26`, and
regenerated `overlay/bake_guard.cpp` SHA-256
`28877a3b9a71005c50f16537c7a4dc860f18443c44c2778221c2a1c31f06cbda` (the
W79 prospective retained overlay, byte-identical). No production edits.

## Fixtures (frozen; fresh disjoint prospective/dev tables in the probe)

Seven components (probe build order = component indices):
0 `main_bent` (continuous curved plate, bend R~2.4/2.05 forcing >80 deg
normal sweep, atlas seam pairs), 1 `thin_occluder` (thin bar in front of
main, covered depth step >> 2%), 2 `stress_misaligned` (large separated
plate, translated in the **image mesh only** by the frozen stress delta),
3 `paired_aligned` (same-size separated plate, never translated — the
aligned control paired against component 2), 4 `near_bg_pair` +
5 `near_fg_pair` (**near-coplanar pair**: fg inset plate in front of bg by
`nearFgDz` = -0.05 prospective / -0.045 dev world units toward the
cameras, a camera-z step of ~1% at fixture depths, i.e. **within the 2%
guard margin**, so depth-consistent taps can legitimately cross between
the two surfaces), 6 `steep_ramp` (continuous steep slope, dz/dx = 1.35
prospective / -1.30 dev, so 4x4 tap depths legitimately straddle the 2%
margin). Compact layout: paired plates flank main top/bottom
(prospective: stress above, aligned below; dev mirrored), near pair
top-left over main's edge (prospective) / right (dev), steep bottom-left
(prospective) / bottom-right (dev) — every component inside every held
frustum in every view (verified at freeze against the minima below).

Fields (as W79/W78): `sine` (below source/atlas Nyquist, frozen factor
0.75 of min Nyquist from probe-measured densities), `smooth`, `fine`
(3D cell hash), `edge` (sharp within-surface step). Components 1 and 5 are
colour-inverted in `fine`/`edge` only (component 5 inclusion is new: it
makes near-pair tap crossing visible as foreign colour in those fields;
sine/smooth crossing is visible through the world-tone difference).
Source controls: `point` (field at pixel-centre hit) and `int` (3x3
tangent-plane footprint average, same component only). Uncovered source
pixels carry the contrasting textured background on plane z = bgPlaneZ
(never black); alpha forced opaque everywhere (asserted). Stress deltas:
prospective (+0.055,-0.038,0), dev (-0.048,+0.034,0) world units on
component 2 only (~1 source pixel at those plates). Masks, atlas (gutter
4, seam levelling on), production path (`renderUntextured` depth ->
pyramids -> `bakeTexture` -> `surface_export.cpp` preserve export ->
`validateGlb`), and held-camera exclusion are as W79, extended to 7
components. 7 bake views (one closeup exercising pyramid level >= 1 and
frame borders) + 3 held views per config, IDs disjoint. Held sizes:
prospective 148x116, 144x108, 156x116; dev 132x102, 128x96, 138x100.

Prospective parameters: main 28x20 over x[-1.95,1.75] y[-1.25,1.35]
(z0 0.38, curve 0.20, bend R 2.45, wave 0.13 sin(1.40x)cos(1.15y));
occluder 2x26 over x[-0.30,-0.05] y[-1.55,1.55] at z=-1.25+0.16y-0.05x;
stress 16x9 over x[0.40,2.05] y[1.40,2.45] (z0 0.16, slopes 0.12/-0.08);
aligned 16x9 over x[0.40,2.05] y[-2.45,-1.40] (z0 0.14, slopes -0.10/0.09);
near_bg 13x15 over x[-2.75,-1.42] y[0.50,1.95] (z0 -0.04, slopes
0.05/-0.03); near_fg 9x10 over x[-2.62,-1.74] y[0.74,1.72], dz -0.05;
steep 15x12 over x[-2.45,-1.05] y[-2.30,-1.20] (z0 0.05, slopes 1.35/0.22);
sine R(1.15,0.95) G(1.85,1.25) B(2.45,1.60), phases -0.9/0.7/1.9, A=0.32;
smooth (0.29,0.31)/(0.39,0.23)/(0.48,0.41), phases 0.9/-1.5/1.6; edge tilt
-0.44 offset 0.28; fine 19.0/15.5 cells/unit; atlas target 640,
texelsPerUnit 64; bgPlaneZ 2.8.

Dev parameters (disjoint): main 25x18 over x[-1.75,2.05] y[-1.15,1.25]
(z0 0.50, curve 0.30, bend R 2.05, wave 0.18 sin(1.65x)cos(0.95y));
occluder 2x23 over x[0.35,0.58] y[-1.45,1.45] at z=-0.92+0.13y+0.07x;
stress 15x8 over x[-1.95,-0.45] y[-2.20,-1.42] (z0 0.02, slopes
-0.13/0.15); aligned 15x8 over x[-1.95,-0.45] y[1.42,2.20] (z0 0.10,
slopes 0.11/-0.09); near_bg 12x14 over x[1.45,2.65] y[0.45,1.80] (z0
-0.02, slopes -0.05/0.04); near_fg 8x10 over x[1.48,2.32] y[0.64,1.66],
dz -0.045; steep 14x11 over x[1.05,2.45] y[-2.30,-1.20] (z0 0.05, slopes
-1.30/-0.18); sine R(0.95,0.75) G(1.55,1.05) B(2.15,1.40), phases
1.2/-0.5/2.2; smooth (0.26,0.38)/(0.41,0.24)/(0.34,0.30), phases
-1.3/0.6/1.4; edge tilt 0.42 offset -0.22; fine 17.5/14.0; atlas target
448, texelsPerUnit 56; bgPlaneZ 2.4. Camera tables are in the probe
(fresh positions/sizes per config; bake and held IDs disjoint, held
cameras excluded from every bake/export/depth map).

## Hypotheses (frozen)

- H1 (attribution, retained from W79): on sine, guarded CR recovers the
  bilinear source attenuation (pooled interior amplitude/PSNR gains and
  paired L0 trimmed-MSE ratio within the W79 frozen bounds).
- H2 (per-stratum band repair): the guard's W79 pooled band repair
  (-0.50 dB bound) holds **independently in every view/component/band
  stratum** — including the misaligned stress plate's band, the aligned
  control's band, the near-coplanar pair's bands/interiors, the steep
  ramp, and the thin occluder's band — with no recourse to pooled
  averages. Interior strata likewise (with the W79 perfect-clause).
- H3 (crossing mechanism): accepted 4x4 taps **do** cross surfaces on the
  near-coplanar pair (step within the 2% margin: accepted-cross candidates
  > 0 for component 5, quantified per pattern/source), while on components
  whose image mesh equals the bake mesh and whose surfaces are separated
  by more than the margin (0,1,3,6) the accepted-cross fraction stays
  <= 2%. Component 2 is exempt from that bound by design: its image mesh
  is translated, so nominal-depth-consistent accepted taps read the
  textured background where the image plate moved away (the misalignment
  mechanism under test); its crossing rate and contamination are
  quantified and judged downstream by the H2 strata gates. Foreign-colour
  contamination on crossing reads is quantified (guarded-vs-bilinear L0
  MSE on accepted-cross subsets) and its downstream cost is judged by the
  H2 strata gates, not hidden.
- H4 (cost): the uninstrumented bake path with the guard costs at most
  2.0x the bilinear median/minimum time and at most +25% peak working set
  (+32 MiB allowance) under the frozen repetition protocol.

## Masks, metrics and eligibility (frozen)

Matched masks from the canonical GLB (independent raycast, W79
definitions): hit = ray hits a welded GLB triangle mapped to a probe
component (now by exact float32 position keys to the 7-component order);
interior = 4-neighbours all hit same component; band = hit pixels failing
interior or with >5% camera-z neighbour depth change. Mask SHA-256 over
packed both/comp/interior/band bytes + per-view/component/zone counts,
frozen at `w80_freeze.py`, recomputed at preflight and external.
**Eligibility (preregistered minimum matched counts per held view)** —
a stratum below its minimum is a sanity failure and freeze aborts before
registration if any is unmet (no vacuous passes):

| comp | interior min | band min |
|---|---|---|
| 0 main_bent | 600 | 120 |
| 1 thin_occluder | 80 | 100 |
| 2 stress_misaligned | 150 | 60 |
| 3 paired_aligned | 150 | 60 |
| 4 near_bg_pair | 80 | 100 |
| 5 near_fg_pair | 120 | 50 |
| 6 steep_ramp | 120 | 60 |

Metrics: as W79 (pooled PSNR/MAE/SSIM on decoded GLBs, holes, amplitude,
contrast, texel-stage MSE/MAE, paired source L0 MSE with bilinear-defined
95% trim, pre-clip overshoot, edge-band PSNR, production
`evaluateTexture` metrics), **plus**: per-stratum (pattern x source x
view x component x zone) bil/guard PSNR/MAE/MSE/holes on decoded GLBs
for `prodPNG_point` and `prodPNG_int`; worst-per-view delta per
(pattern, source, component, zone); per-component guard exercise
(accepted/fallback category counts from probe replication JSON);
accepted-tap crossing audit (per candidate: accepted? any tap on a
foreign component / on uncovered background in the *image-mesh* source
frame — evaluation stratification only, never fed to the guard; emitted
as `viewcross.u8` bits 1/2/4 plus per-component aggregates); foreign
contamination (L0 MSE of bil/guard vs analytic texel truth on
accepted-cross and accepted-clean subsets per component, point analytic
for point sources, footprint-integrated ideal for int sources);
per-component accepted overshoot (outside-[0,1] fraction, max excess,
max neighbourhood overshoot).

## Gates (frozen)

Sanity (evidence validity; ALL must pass or no kernel verdict): W79
sanity retained (preflight hashes incl. `tools/w79_gen_overlay.py`, the
hash-verified overlay/production-bake SHAs above, and frozen masks with
zero launches on mismatch; kernel fields/IDs; guard margin 0.02; equal
inputs incl. image mesh; opaque alpha; textured background; stress delta
nonzero on component 2; near-pair |dz| in [0.02, 0.08] (within 2% at
fixture depths); bake/held disjoint; field formula <= 1e-6; production
depth vs analytic oracle pooled maxRel <= 1e-5; replication <= 1e-6 zero
valid-mask diffs all kernels/combos; sine below Nyquist; GLB
geometry/material/PNG/UV + validateGlb; quantization oracle controls +
mutation + exact byte prediction 0 diffs; cell-boundary control; texel
ideal vs analytic <= 1e-6; visibility/level binaries byte-equal bil vs
guard (disagreement counts reported, not gated); non-level-zero control
byte-identical bil vs guard; seam pairs > 0; chain identities ~0;
denominators positive) **plus**: per-view strata minima (table above);
guard synthetic category controls (8 fabricated scenarios exact);
real-candidate fallback prevalence pooled (accepted/border/tap-invalid/
tap-near/tap-far > 0, fallback-vs-bilinear and accepted-vs-CR max diff
exactly 0.0, missing-depth control exact) **and per component**
(accepted > 0 all 7; tap-invalid > 0 on components 2,3; tap-near > 0 and
tap-far > 0 on component 0; near-or-far > 0 on components 1 and 6);
stored-binary guard exactness; near_fg accepted-cross exercised (> 0
every pattern/source); timing reps recorded (1 warmup + 7 measured,
correct kernel names).

Diagnostic (candidate verdict; FAIL if sanity fails): W79 pooled gates
retained verbatim (sine attribution: amplitude gain >= +0.02 min-channel
and >= 0.93 absolute, PSNR gain >= +1.0 dB, paired L0 trimmed-MSE ratio
<= 0.60, ideal representation sanity; per-pattern interior PSNR
>= bilinear - 0.50 dB or perfect-clause (MSE <= bilinear + 2e-5 and
>= 40 dB), MAE <= 1.25x + 0.002, band PSNR >= bilinear - 0.50 dB, holes
equal, seam <= bilinear + 0.02, leaked == 0; fine contrast drop <= 0.05;
edge edge-band loss <= 0.50 dB; quantization negligible; pooled accepted
overshoot bounds 5% / 0.30 / 0.30) **plus W80 strata gates**: for every
pattern (4) x source (point, int) x held view (3) x component (7) x zone
(interior, band) stratum at or above its minimum: band PSNR
>= bilinear - 0.50 dB; interior PSNR >= bilinear - 0.50 dB or
perfect-clause; MAE <= 1.25x bilinear + 0.002 (or the perfect-clause twin:
guard PSNR >= 40 dB and guard MSE <= bilinear MSE + 2e-5); guarded holes
== bilinear holes (absolute hole counts remain in the separate W72 gates).
Plus per-component gates: accepted-cross fraction <= 0.02 on components
0,1,3,6 (every pattern/source; component 2 exempt per H3, components 4,5
within-margin by design); per-component accepted
overshoot (point+int): outside-[0,1] fraction <= 5%, max excess <= 0.30,
max neighbourhood overshoot <= 0.30 (accepted >= 50 required). Plus
timing: guard median <= 2.0x bilinear median, guard min <= 2.0x bilinear
min, peak working set guard <= 1.25x bilinear + 32 MiB.

Timing protocol (frozen): each built binary runs `--timing-only` **once**
(stage `run-timing`): builds sine/point sources + production raster depth
once, runs 1 warmup + 7 measured uninstrumented `bakeTexture` calls
(production options, gutter 4) inside that binary only, records per-rep
wall seconds around the bake call (steady_clock), median/min/mean, and
peak working set (`GetProcessMemoryInfo` PeakWorkingSetSize) after each
rep. No replication/export/scoring in the timed region; repetitions are
predeclared here (7) and not repeated; scoring stages run once.

W72 absolute gates (separate verdicts per kernel, thresholds unchanged):
coverage >= 0.99, leaked == 0, sharpness >= 0.80, seam mean <= 0.08
(assessed only when seamSamples > 0), distortion <= 0.25, external
PSNR >= 30 dB, SSIM >= 0.95, MAE <= 0.03, holes == 0, winding >= 0.999 —
reported for bilinear and guarded independently; no promotion claim.

Verdicts: sanity PASS/FAIL; diagnostic PASS iff sanity and all diagnostic
checks pass. Kernel verdict: FAIL-SANITY (no claim), GUARD-CANDIDATE-PASS
(all diagnostic pass), else GUARD-REJECTED. No production change either
way, no release claim.

## Dev rehearsals (recorded before prospective freeze; harness/fixture defects only)

dev1 (`D:/ARCMesh/W80-dev1-20261212`, retained): first compact-layout
attempt failed the preregistered minima in most views (corner plates
clipped/foreshortened in oblique held views; band counts scale with
perimeter, not area). dev2 (`D:/ARCMesh/W80-dev2-20261212`, retained):
compact layout (paired plates flanking main, near pair to one side,
steep opposite) brought all strata close to the minima; remaining
shortfalls were near_fg interior (132/147 vs 150) and one paired-plate
view. Fixes applied before dev3, all fixture/eligibility-side (no kernel
semantic or dB/MAE bound changed): near_fg plate enlarged on dev, and
per-view interior minima for components 2,3 set to 150 and component 5
to 120 (the values now frozen above). dev3 (`D:/ARCMesh/W80-dev3-20261212`,
retained): freeze+preflight PASS (66 files, guard overlay SHA-256
`28877a3b...` byte-identical to the W79 retained overlay), sanity PASS
318/318, diagnostic FAIL 446/473. The 27 dev3 diagnostic failures
decompose into (a) three gate-design defects corrected below and
(b) genuine mechanism measurements retained as gates: c4/c5 `edge`
interior/band strata lose 0.54-9.24 dB vs bilinear in view2 (guard
39.3 dB at c4 interior; c5 band -0.85 dB) via accepted cross-surface taps
(c4: 3,682/7,152 accepted reads cross to the fg plate; c5: 4,309/14,848),
and the pooled sine paired-L0 trimmed ratio 0.6095 vs the retained 0.60
bound (amplitude +0.050 and PSNR +1.19 dB pooled gates pass). Gate-design
corrections (applied before the prospective freeze, recorded here):
holes per stratum judged by bil==guard equality (one c4-band pixel is a
hole in both kernels — representation, separately covered by W72);
accepted-cross cleanliness bound applied to components 0,1,3,6 only
(component 2's 1,197/14,101 accepted-cross reads are all background taps
from the designed image shift — quantified and judged downstream);
MAE perfect-clause twin added (c5 edge interior at 55.1 dB guard PSNR,
MAE 0.0036 absolute, failed only the 1.25x+0.002 form). Timing on dev3:
guard median 0.1659 s vs bilinear 0.1489 s (ratio 1.11), peak working set
51.8 MB vs 51.7 MB — inside the frozen cost bounds. dev4
(`D:/ARCMesh/W80-dev4-20261212`, retained): clean rerun with the three
corrected gates — sanity PASS 318/318, diagnostic 456/465, W72 33/40 per
kernel; the 9 remaining diagnostic failures are exactly the genuine
mechanism entries (8 near-pair `edge` strata: c4 interior -0.54/-3.27 dB,
c5 band -0.82/-0.86 dB, point+int; pooled sine trimmed L0 ratio 0.6095 vs
0.60), values byte-identical to dev3's corresponding entries
(deterministic chain). No further gate or fixture changes after dev4;
the prospective suite runs once under the gates as frozen here.
Prospective geometry attempt 1 (pre-freeze, retained as
`geometry_attempt1_stdout.json` in the prospective root) missed two
minima by small margins (component 5 view0 band 49/50; component 3 view1
interior 141/150, band 52/60); the prospective paired plates and near_fg
plate were enlarged slightly (sizes above) before freeze — geometry-only
stage only, no bake/scoring, no gate change. Attempt 2 (retained as
`geometry_attempt2_stdout.json`) then missed component 4 view0 interior
79/80 and component 3 view1 band 59/60 by one pixel each; attempt 3
(current sizes above) passes every minimum in every view. Freeze follows
with no further fixture, gate or preregistration changes.

## Commands (frozen)

```text
python tools/w79_gen_overlay.py --bake src/geometry/bake.cpp --out-cr <root>/overlay/bake_cr.cpp --out-guard <root>/overlay/bake_guard.cpp
python tools/w80_evaluate.py --root <root> --stage build-probe-raw --probe-config <cfg>
<root>/build-probe-raw/w80_probe_bil.exe --config <cfg> --geometry-only --outdir <root>/geometry
sha256sum tools/w80_probe.cpp > <root>/geometry/probe_source.sha256
python tools/w80_freeze.py --root <root> --probe-config <cfg>
python tools/w80_evaluate.py --root ... --stage preflight
python tools/w80_evaluate.py --root ... --stage build-probe
python tools/w80_evaluate.py --root ... --stage run-probe
python tools/w80_evaluate.py --root ... --stage run-timing
python tools/w80_evaluate.py --root ... --stage external
python tools/w80_evaluate.py --root ... --stage finalize
sha256sum -c SHA256SUMS   (in results)
```

Builds: MSVC `cl` via `vcvars64.bat`, `/nologo /std:c++20 /EHsc /O2 /MD
/fp:precise` (+ `/D W80_KERNEL=1` guarded, 0 bilinear), `psapi.lib` for
the timing counters, response files and objects under the W80 root, fresh
TEMP per launch, compiler cwd under the W80 root. Dev rehearsals use the
same stages with `--probe-config dev` under separate
`D:/ARCMesh/W80-dev*/` roots before the prospective freeze; only
harness/fixture defects are fixed from dev, and any such fix is recorded
in this document before the prospective freeze. No fixture parameter,
kernel semantic or gate threshold (dB/MAE/overshoot/crossing/timing
bounds) is changed after the prospective freeze.
