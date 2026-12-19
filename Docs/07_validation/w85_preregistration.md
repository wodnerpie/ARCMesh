# W85 preregistration (FROZEN before the W85 feasibility computation)

W84 qualified the projected-footprint guard (`fp`) against production
bilinear (`bil`) and the W82 connectivity control (`conn`) and was
**rejected as frozen**: sanity PASS, diagnostic FAIL on exactly two
checks — `oracle_fp_slit_wide_cross_zero_accepted` (66 bridge-continuous
prospective accepts, segment-cross 0/33 taps) and
`sine_panel_l0_trimmed_ratio_fp` (0.851 > 0.60). The frozen verdict
stands; nothing in W84 is re-opened, re-thresholded or re-run here.

W85 is a targeted **offline feasibility diagnosis on retained
development evidence only**. It asks two questions, with no tuning:

- **Q1 (trimmed-ratio preclusion).** Under the frozen W84 paired-L0
  trimmed-MSE gate (pooled ratio <= 0.60, denominator = retained
  bilinear squared-error mass), does the unchanged bilinear fallback
  mathematically preclude passing on the dev suite — i.e. is the
  retained mass that *must* stay at bilinear error (full 4x4 support
  unavailable) already > 60% of retained bilinear mass, before any
  guard choice?
- **Q2 (wide-slit audit).** On dev, are there any `fp`-accepted
  wide-slit candidates with opposite-band taps, and are their
  anchor-to-tap screen segments continuously covered (via the bridge
  surface) or crossings, classified from the actual mesh geometry at
  multiple sampling densities?

## Compliance (frozen)

- New files only: `tools/w85_analyze.py`, `tools/w85_test.py`, this
  preregistration and `Docs/07_validation/w85_evaluation.md`. No edits
  to prior tools, production sources or `AGENTS.md`; nothing deleted.
- Evidence/scratch only under fresh `D:/ARCMesh/W85-feasibility-20261212/`
  (`evidence/` outputs, `tmp/` TEMP/TMP). No recomputation of W84
  probes, no re-bakes, no builds, no installs/downloads, no commits or
  pushes, CPU only, no reconstruction.
- Inputs **only** from retained dev root
  `D:/ARCMesh/W84-devfix2-20261212` (file list and SHA-256 frozen in
  `<evidence-root>/FREEZE.json` before analysis) plus fresh tiny
  synthetic arrays in `tools/w85_test.py`. **No W84 prospective data
  access** (the analyzer refuses any root other than the dev root
  above); no real/closed/reserved/W5/blind inputs.
- No background shells, subagents or user questions. Every shell
  command is wall-timed; slowest and total are reported. Foreground
  shells get generous timeouts.
- W84 failure, thresholds (0.60) and denominator (retained bilinear
  mass after the 95% trim) are preserved verbatim. W85 can only
  decompose and bound; it cannot pass, re-scope or integrate anything.

## Frozen method (no tuning)

### Trim reproduction (exact)

Replicates `tools/w84_evaluate.py` lines 1094–1128 verbatim on the dev
texbins in `results/run-fp/<variant>/texbin`: per variant in frozen
order (`plane_sub0_diagA`, `plane_sub1_diagA`, `plane_sub2_diagA`,
`plane_sub2_diagB`, `plane_sub3_diagA`, `curved_sub0`, `curved_sub1`,
`curved_sub2`, `curved_sub3`), analytic sine from `texel_world.f64` /
`texel_component.i8` (field formula copied from W84, params asserted
identical across variants), tiled over the 6 bake views;
per-candidate error = mean over RGB of squared error in float64 for
stored `sine_point_viewl0{bil,conn,fp,cr}.f32`;
candidate mask = `viewvalid & (viewlevel == 0) & (component == 0)`;
pooled concatenation in variant order; `thr = np.quantile(eb, 0.95)`
(NumPy default linear interpolation); `keep = eb <= thr` (ties kept);
ratio = `mean(ef[keep]) / mean(eb[keep])`, `inf` on empty/zero
denominator (W84 convention). Reproduced `candidates`, `thr` and
ratio are compared to `results/summary.json`
(`sine_panel_l0_trimmed_ratio_fp`: 264964 candidates, thr
0.01754391822277831, fp ratio 0.8973538566104771, conn 0.9040659824218528)
and any mismatch is reported, not adjusted.

### Decomposition (retained candidates only)

Per-candidate `fp` category from stored `sine_point_viewfpcat.u8`
(W84 `FpCat`: 0 NotL0, 1 Accept, 2 Border, 3 NoDepth, 4 TapInvalid,
5 TapBadDepth, 6 Barrier, 7 Uncertain, 8 FpInput; any other value is
Unknown). Frozen groups:

- `accepted` = {1};
- `mandatory` = {2, 3, 4, 5, 8} — the frozen 4x4 Catmull-Rom support is
  unavailable (footprint outside the image, no depth map, a tap with
  no valid depth, a tap with non-finite/non-positive depth, or a
  non-finite/out-of-range/grid-mismatched sample position), so exact
  bilinear fallback is unavoidable **under the specified support
  policy**;
- `barrier` = {6} — all 16 taps valid with good depth, refused solely
  because a barrier segment intersects the expanded footprint
  rectangle. Optional in the sense that a different support policy
  (e.g. per-tap masking) could admit a subset; **not** claimed
  achievable by any specific variant here;
- `uncertain` = {7} — guard cannot certify (uncertain view/budget);
- `unknown` = {0, >8, missing} — reported honestly; never silently
  grouped.

Masses are sums of per-candidate squared errors over retained
candidates (`keep`), pooled and per variant and per bake view.
Fallback exactness is verified per candidate (`ef == eb` on every
non-accepted retained candidate; `ef == ecr` on accepted), and
category counts are cross-checked against `probe-fp.json`
`fpByComponent[0]` (untrimmed L0 population). Shares are group mass /
retained bilinear mass.

### Bounds (hypothetical, tight under stated support)

Let `B` = retained bilinear mass, `F` = retained `fp` mass.

- Achieved ratio `R = F / B` (must reproduce 0.89735…).
- **LB1, perfect accepted:** `LB1 = (B - B_accepted) / B`, where
  `B_accepted` is bilinear mass on accepted retained candidates.
  This is the tight lower bound if every accepted candidate had zero
  error and fallbacks stayed exactly bilinear. It does **not** require
  changing acceptance.
- **LB2, perfect all-valid-tap:** `LB2 = (B_mandatory + B_unknown) / B`.
  Perfect error on accepted + barrier + uncertain (every candidate
  whose 4x4 taps are all present with good depth). If `LB2 > 0.60`
  the pooled gate is mathematically precluded on dev for **any**
  guard respecting the full-tap support requirement, with the trim
  fixed by bilinear errors alone. `LB2` is hypothetical: stored CR
  errors there are generally nonzero and barrier-admitted CR may
  cross discontinuities.
- Achieved-with-CR reference (not a bound): replace bilinear by stored
  CR on accepted + barrier + uncertain retained candidates, keep
  bilinear elsewhere; ratio reported separately as `R_cr_allvalid`.
  Unconditional-CR trimmed ratio is also reported for context and
  labelled non-implementable under full support (uses taps the policy
  declares missing).

### Wide-slit audit (all dev, uncapped)

Scope: **all** diag records in all 9 variants x 6 bake views
(`diag_valid` true), anchor components 6 (`slit_wide_upper`) and 8
(`slit_wide_lower`). Winner parts from stored `diag_winners.u32` via
the mesh triangle->component map and part table
`[0,1,2,3,4,5,6,7,8,9,10,11,11,11,14,15,16]`; sentinel winner
(>= triangle count, incl. `0xFFFFFFFF`) maps to part -9.
Candidate classes (candidate multiplicities) vs tap multiplicities
are reported separately: `WIDE_OPP` (opposite-band part present),
`WIDE_SENT` (sentinel present, opposite absent), bridge-only, clean.
Every opposite-band tap of every candidate accepted by `fp`
(`diag_catfp == 1`) or by `conn` (`diag_cat == 1`), and every
bridge-part tap of every `fp`-accepted candidate, is classified by an
independent Moller-Trumbore raycast over the actual mesh (code copied
from W84's oracle raycaster; bbox prefilter; two-sided; nearest hit;
Noether undistortion by the W81 Newton iteration for model-1 views).

Segments run from the stored anchor `uv` (float32) to integer tap
pixel centres `(x0-1+slot%4, y0-1+slot//4)`,
`x0 = floor(clamp(u))` (W84 oracle convention). Frozen classification
on the interior samples (endpoints excluded): uncovered (-1) or third
part (outside {anchor, opposite, bridge 7}) => CROSS; compressed
interior sequence with a direct anchor<->opposite transition =>
CROSS; otherwise CONTINUOUS, sub-classified by whether the bridge
part occurs in the interior. Opposite taps are sampled at
17/65/257 steps (flipped taps rechecked at 1025); a tap whose class
changes with density is reported as sampling-unstable, separately
from stable CROSS/CONTINUOUS. Bridge taps are sampled at 17 steps
only (disclosed limitation). Endpoint hit parts (float32 anchor
rounding) are reported as a diagnostic. If records are insufficient
to reconstruct a tap position or winner, that tap is counted
`unclassifiable` — never invented.

### Synthetic validation

`tools/w85_test.py` (fresh tiny hand-checkable arrays only):
quantile/trim with ties at the threshold; zero-denominator and empty
inputs (`inf` ratio, no crash); category grouping for every code
0–8 plus an unknown code; partition conservation (group counts and
masses sum to totals; LB1/LB2 vs brute-force perfect substitution) on
random small arrays with a fixed seed; segment-classifier hand cases
(via-bridge, direct transition, uncovered interior, third part,
endpoint-only interior); distort/undistort round-trip; single-triangle
raycast on a synthetic pinhole camera.

## Frozen decision rule (one decision, stated in advance)

**PARK kernel tuning iff `LB2 > 0.60`** (mandatory + unknown bilinear
mass alone precludes the pooled gate on dev, so no refinement of the
footprint guard constants or barrier rule respecting full-tap support
can pass it; further tuning would be fitting an unreachable bound).
Otherwise the decision is **DO NOT PARK on feasibility grounds**
(the gate is reachable in the perfect-error limit by admitting
barrier candidates; whether any principled guard attains it remains
unproven and would require a fresh re-frozen qualification — W85
itself integrates nothing and claims no release). The wide-slit audit
informs the report but does not alter this rule: any stable CROSS tap
accepted by `fp` is reported as a safety finding regardless of the
park decision.

## Limitations (frozen expectations)

Dev fixtures only; synthetic front-hemisphere plates; nothing about
real captures follows. `LB1`/`LB2` are perfect-error lower bounds,
not achievable forecasts. Stored CR on barrier candidates is the
unconditional CR value, not the value a hypothetical per-tap policy
would produce. Screen-space straight segments in distorted pixel
coordinates follow the W84 oracle convention; the guard's own barrier
pieces follow projected 3D curves — the two notions differ under
distortion and the audit reports density stability rather than
claiming exact continuum coverage. Anchor `uv` is float32-rounded.
