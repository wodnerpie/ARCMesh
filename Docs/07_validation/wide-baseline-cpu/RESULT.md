# RESULT — wide-baseline CPU reconstruction quality

## Verdict

**The frozen usable gate still fails on every decisive scene, and this
workstream's evidence now bounds why precisely enough to call it a
limit of the tested algorithm family at the flagship geometry — with
one strict, landed improvement set that moves the flagship from
fragmented to partially correct but not to usable.**

What was landed (all opt-in, CPU-only, defaults byte-identical):

1. **Hypothesis facing check** in both CPU scorers
   (`SweepOptions::planeFacingCheck`): a source is rejected when the
   hypothesis plane's outward normal faces away from the source centre.
   This is exact visibility discrimination on convex objects and costs
   no depth maps. It is the single largest measured lever:
   PatchMatch depth-correct (≤0.1) on A2 goes 0.178 (sweep) →
   0.600 (refine+facing, mean aggregation), 0.644 after a second
   PatchMatch round.
2. **Best-k source aggregation** (`bestSources`) in both scorers and
   PatchMatch, and **first-pass occlusion maps** in the refine stage
   (`--refine-occ`), plus a **second PatchMatch round** (`--refine2`)
   seeded by round-1 output. All are wired into `reconstruct` behind
   flags with fingerprint bindings and GPU refusals.
3. Regression tests (below), red-on-mutation verified.

What did *not* change: every default. The decisive locked argv
(`--planes 64 --patch 2 --min-support 1 --sources-per-view 2
--scale 0.25`, the shipped acceptance parameters) produces
**byte-identical** `mesh.ply` and `model.glb` before/after (hashes
below), the default stage graph is still the acceptance 15 stages,
and the RING guard scene is therefore untouched by construction.
Making the opt-in pipeline default would still fail the A1/A2 gate
(mesh mean 0.13–0.15 vs ≤0.05 required), would degrade RING at
scale 0.25 (mean 0.095 → 0.118, past the frozen +0.01 guard), would
break the acceptance stage-list and watertight fixtures, and would
impose 5–25× runtime — for output that still is not usable. That is
why the landing is opt-in.

## Decisive matrix (frozen PLAN.md criteria, locked argv)

Before binary: `build-before/arcmesh.exe` SHA-256
`7143272a8e74e3a563a9f9bf6f3b07321b6cda48030b0bb306eca14d7350a03c`
(current tree before this workstream; numbers reproduce the prior
workstream's warped-scorer matrix exactly). After binary (locked
matrix): `b156b9e5…` built from the same final sources; a rebuild
(`64720ecc…`, identical source, verified identical A2 mesh hash and
used for the final acceptance/integrity runs) — see Reproduction.

| scene | usable (before = after) | mean | p95 | comp | largest | vol rel | depth ≤0.1 |
|---|---|---|---|---|---|---|---|
| A1 checker 8v (full) | False | 0.2967 | 0.7632 | 528 | 0.466 | −0.9900 | 0.190 |
| A2 hash 8v | False | 0.2932 | 0.7019 | 485 | 0.328 | −0.9965 | 0.178 |
| A4 hash 32v | False | 0.2941 | 0.8106 | 469 | 0.606 | +0.1383 | 0.629 |
| C2 box hash 16v | False | 0.3770 | 0.9715 | 260 | 0.789 | +0.3315 | 0.413 |
| RING hash 24×15° | False | 0.0951 | 0.2687 | 77 | 0.868 | −0.1816 | 0.883 |

Mesh hashes before ≡ after on all five scenes (e.g. A2
`13f5cde7…`, A1 GLB identical) — the preservation proof.

### Best measured configurations per scene (exploratory probes, not the gate)

| scene | best config found | mean | p95 | comp | largest | vol rel | depth ≤0.1 |
|---|---|---|---|---|---|---|---|
| A1 | refine16+facing (X10) | 0.152 | 0.475 | 142 | 0.851 | −0.360 | 0.528 |
| A2 | refine16+refine2+facing (X18) | 0.132 | 0.365 | 100 | 0.928 | −0.235 | 0.600 (0.644 r2) |
| A2 | scale0.5 patch4 facing (X14) | 0.120 | 0.373 | 536 | 0.870 | −0.461 | 0.656 |
| A4 | scale0.5 patch4 refine8 cons2 mw2 (P4) | 0.032 | 0.105 | 181 | 0.962 | −0.257 | 0.738 |
| C2 | scale0.5 patch4 refine8 cons2 mw2 (P4) | 0.077 | 0.170 | 121 | 0.165 | −0.844 | 0.526 |
| RING | scale0.5 patch4 refine8 cons2 mw2 (P4) | 0.015 | 0.049 | 27 | 0.989 | −0.261 | 0.911 |

No probed configuration passes all five clauses on any scene. The
closest is A4/P4: passes mean and largest, misses p95 by 0.005,
components (181 ≤ 20) and volume (−0.257). P4's A2 line is degenerate
(4 vertices / 2 triangles — the consistency+min-weight funnel kept
almost nothing) and is reported as such wherever cited.

## Attribution — candidate mechanisms M1–M5 disposition

- **M1 (occlusion-aware second pass), measured precisely.** Python
  replication of the shipped fronto scorer on A2
  (`diag_occlusion.py`, sources 2, mean): 0.163 correct. Realistic
  first-pass occlusion maps (all valid, or confident-only subsets):
  0.184. Oracle visibility with 7 sources, fronto: 0.273. In the
  binary, PatchMatch+occ vs no-occ without facing: 0.376 vs 0.311
  (X3 vs X4, best-2) — occ helps there; *with* facing, occ hurts
  (X8 0.459 vs X9 0.486, best-2; X17 round-1 0.457 vs X10 0.600,
  mean). Conclusion: first-pass maps at 19% correctness are too
  wrong to trust per-offset, and facing already supplies the
  visibility discrimination exactly on these convex scenes.
- **M2 (robust aggregation).** Fronto best-2-of-7: 0.195 vs 0.163
  (python). In PatchMatch with facing, mean-over-visible beats
  best-2 and trim-worst (X10 0.600 > X11 0.543 > X9 0.486 on A2):
  once facing removes back-facing voters, best-k lets ghost planes
  cherry-pick two matching sources. Landed as an option; the
  measured-best combination uses mean.
- **Facing (new, landed).** The missing algorithmic piece the prior
  attribution did not separate: visibility was being approximated by
  nothing (mean over all sources) or by noisy maps. Geometric
  self-visibility from the hypothesis normal alone takes A2
  PatchMatch from 0.266 (prior refine8, p2) / 0.311 (best-3 no-occ)
  to 0.600. Tilt-binned diagnosis shows the gain is broad
  (20–50° tilt: 0.36→~0.9 of the way to centre-band accuracy), not a
  limb-only effect (`diag_tilt.py`).
- **M3 (PatchMatch propagation).** Plateaus: 16→32 iterations changes
  nothing (X15 ≈ X10); a second round seeded by round 1 adds ~+4
  points (0.600→0.644 A2, 0.528→0.566 A1) with diminishing returns;
  round-2 with round-1 occlusion still trails facing-no-occ.
  Propagation cannot climb out of majority-wrong basins when the
  per-pixel margin is thin — consistent with the prior pm_probe
  (az50/tilt30: 12% even with oracle maps).
- **SGM (tested, ruled out for fronto costs).** Semi-global matching
  over the fronto cost volume (4 paths, P1/P2 grid) on A2:
  0.199 vs 0.191 raw argmin (`diag_sgm.py`) — the fronto data term
  is biased by slant; smoothness over a biased term buys nothing.
  Tangent costs are essential (PatchMatch's 0.60 vs SGM's 0.20).
- **M4 (reject-then-fuse).** Every filtered variant trades volume
  for precision and fails the gate on volume ≈ −1.0 (open patches,
  signed volume ≈ 0): consistency (P1/X13), soft consistency
  (X19/X20: A2 mean 0.061 but largest-component 0.09). The
  consistency-kept subset after facing-PM is only 0.555–0.598
  precise at 5.6–6.4% coverage — not a clean seed set for completion
  (measured, `diag-cons2` in evidence). Seeded extraction at
  gate 2 / seed 6 finds no surface at all (X16): voxel weights from
  disagreeing depths never accumulate.
- **M5 (scale/patch).** Scale 0.5 + patch 4 is the best depth
  configuration (A2 0.656, X14) but fragments the mesh more
  (536 components); scale 1.0 + patch 4 is worse (0.465, X21) —
  patch sub-cell at full res. At the locked scale 0.25 the texture
  cell is ~2.6 px: the information starvation the prior workstream
  measured (oracle tangent+visibility ceiling 0.52 at this
  configuration) stands.

**Trigger property (updated):** nearest-source separation ≳40°
combined with texture cells ≲3 working pixels at the reconstruction
scale makes per-pixel matches ambiguous *and* propagation
majority-wrong. Facing removes the occlusion-vote dilution (worth
~+0.3 correct fraction) but the remaining ambiguity is geometric:
ghost planes offset by one texture cell score nearly as well as the
truth in every visible source. Spatial regularisation in the tested
families (PatchMatch propagation, SGM over fronto costs,
consistency filtering) cannot supply the missing ~30 points to the
≳0.9 correct-and-complete regime the volume/components clauses
require. A4 (32 views, ~35–40° nearest) at scale 0.5 comes within
p95 0.105 / volume −0.257 of the gate — the envelope boundary is
near there, not at 8 views.

## The landing (production changes)

Library (`src/geometry/sweep.{h,cpp}`, `patchmatch.{h,cpp}`):

- `SweepOptions::bestSources` — best-k aggregation in
  `scoreDepthHypothesis` and `scorePlaneHypothesis` (0 = legacy mean;
  takes precedence over trim-worst in the plane scorer).
- `SweepOptions::planeFacingCheck` — hypothesis self-visibility:
  centre test in the fronto scorer (matching its occlusion
  convention), per-offset test in the plane scorer. Default false.
- `PatchMatchOptions::bestSources`, `PatchMatchOptions::facingCheck`
  plumbed through.

App (`src/app/surface_stage.{h,cpp}`, `src/app/reconstruct.cpp`):

- `surface::SweepOptions::facing` → CPU sweep scorer only.
- New `reconstruct` flags (all CPU-only, refused with `--device gpu`):
  `--sweep-facing`, `--refine-facing`, `--refine-best-sources N`,
  `--refine-occ` (round-1 maps; `--refine2` round uses round-1 maps),
  `--refine2 N` (second PatchMatch round, `depth-refined2/` artifacts,
  fuse/consistency/atlas/extract feed from round 2 when present).
  Each binds a fingerprint token (`facing=fronto-v1`,
  `facing=normal-v1`, `best_sources=N`, `occ=pass1-v1`,
  `occ=refine1-v1`, `prior=refine1-v1`, `refine2=N` in the geometry
  config); refine stages depend on the depth stages whose artifacts
  they now read. Defaults off: every default fingerprint and the
  stage graph are unchanged.
- GPU kernels untouched; at defaults CPU/GPU behaviour is exactly as
  before (the pre-existing GPU translated-sampling divergence noted
  in the usability RESULT stands).

Tests: `testBestSourcesAggregation` (mean cost 0.346 → best-2 cost 0
on the synthetic outlier scene; best-3 reproduces the mean) and
`testFacingRejectsBackFacingSource` (support 2→1 in both scorers,
cost equals front-only) in `tests/geometry/sweep_tests.cpp`;
`testRefine2FacingReuse` in `tests/app/reconstruct_reuse_tests.cpp`
(fresh run writes round-2 artifacts, identical resume skips,
seeded-stale `;prior=refine1-v1` token reruns refine2-1 only and
restores a byte-identical mesh). Mutation check: disabling the
best-k aggregation and facing reject in `sweep.cpp` fails the suite
at the best-k test (`mutation-red.log`); restored source passes
(`restored-green.log`).

## Regression checks on the after binary

- Native CPU CTest: **34/34 pass** (`ctest -LE gpu`, `ctest-after.log`),
  including both new tests.
- App-binary acceptance (final binary, `acceptance-after/runFinal`):
  **0 failures** (1 reported-class informational line, as designed).
  Stage graph, refusal and adoption behaviour unchanged.
- Input-resume integrity (`integrity-after/runFinal`): **0 failures**;
  upgrade-resume, truncation/CRC/dimension refusals and seeded-token
  cascades all as before.
- Locked-argv decisive matrix byte-identical to before (above).

## Costs

Stage-seconds from run manifests (A2, 8 views, scale 0.25):
locked 3.1 s → refine16+facing 14.2 s (×4.6) → +refine2 26.0 s (×8.4).
At scale 0.5 (X14): 157 s. RING (24 views) refine16+refine2+facing:
254 s vs 9.9 s locked (×26). The Y3 probe (A4 scale 0.5, patch 4,
refine16+refine2, 32 views) exceeded the harness 1800 s per-run
timeout and is recorded as a timeout, not a result.

## Remaining failures (honest)

- A1/A2 at every tested configuration: mesh gate fails (best mean
  0.12–0.15, components ≥100, volume ≤ −0.23). Depth correctness
  ceilings at 8-view geometry: sweep 0.19, realistic-occ fronto
  0.18–0.27 (oracle), PatchMatch+facing 0.60, +round2 0.64,
  scale0.5 0.66 — all far from the ≳0.9 the volume clause needs.
- A4: near-miss only via scale-0.5 + consistency + min-weight
  (P4): p95 0.105, 181 components, volume −0.257.
- C2 (box): best mean 0.077 (P4) but largest-component 0.165 —
  faces/edges fragment; plane-dominated geometry gives propagation
  less to hold than the sphere.
- RING at locked argv still fails the gate (it only ever passed
  mean/largest under scale-0.5 refine+consistency, P4, and still
  failed volume/components there). The opt-in facing pipeline at
  scale 0.25 *degrades* RING mesh mean (0.095→0.118) despite better
  depth — PatchMatch plane bias at voxel scale. Do not use it
  narrow-baseline at 0.25; at 0.5 the P4-style config is strong
  except volume/components.
- GPU sweep/PM kernels do not implement facing/best-k/occ (parse
  refusals keep that honest); CPU/GPU divergence under the new
  opt-in flags is total by design, at defaults nil.

## Single most useful next action

Prototype tangent-plane cost volumes + global aggregation in Python:
estimate per-pixel normals from the facing-PatchMatch output,
re-score a tangent cost volume, and aggregate with SGM/graph-cut
over *tangent* costs. It is the one regulariser class not yet
measured at this geometry (SGM failed only over biased fronto
costs), and the python experiment bounds it before any production
commit. If it does not beat the 0.64 PatchMatch plateau decisively,
the practical answer for wide-baseline object capture is view
density (≤20° spacing at scale ≥0.5), stated as the qualified
envelope rather than a code change.

## Reproduction

```bat
call "C:\Program Files (x86)\Intel\oneAPI\2026.1\oneapi-vars.bat"
cmake -S E:\AI\ARCMesh -B D:\ARCMesh\wide-baseline-cpu-20261213\build-after -G Ninja -DCMAKE_CXX_COMPILER=icx-cl -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build D:\ARCMesh\wide-baseline-cpu-20261213\build-after
ctest --test-dir D:\ARCMesh\wide-baseline-cpu-20261213\build-after -LE gpu --output-on-failure
python tools/wide_baseline_cpu/run_wide.py --exe D:\ARCMesh\wide-baseline-cpu-20261213\build-after\arcmesh.exe --out D:\ARCMesh\wide-baseline-cpu-20261213\after-locked --scenes D:\ARCMesh\cpu-reconstruction-usability-20261213\scenes
python tools/wide_baseline_cpu/run_wide.py --exe D:\ARCMesh\wide-baseline-cpu-20261213\build-after\arcmesh.exe --out D:\ARCMesh\wide-baseline-cpu-20261213\probes\x18-refine2noocc --scenes D:\ARCMesh\cpu-reconstruction-usability-20261213\scenes --only A1,A2 --extra "--refine 16 --refine2 16 --refine-sources 7 --refine-facing"
python tools/app_binary_acceptance/run_acceptance.py --exe D:\ARCMesh\wide-baseline-cpu-20261213\build-after\arcmesh.exe --out D:\ARCMesh\wide-baseline-cpu-20261213\acceptance-after\runFinal
python tools/input_resume_integrity/run_integrity_acceptance.py --exe D:\ARCMesh\wide-baseline-cpu-20261213\build-after\arcmesh.exe --out D:\ARCMesh\wide-baseline-cpu-20261213\integrity-after\runFinal
python tools/wide_baseline_cpu/diag_occlusion.py D:\ARCMesh\cpu-reconstruction-usability-20261213\scenes\sphere-hash8-v8 --step 2
python tools/wide_baseline_cpu/diag_sgm.py D:\ARCMesh\cpu-reconstruction-usability-20261213\scenes\sphere-hash8-v8 --views 0,1,2
```

Evidence: `D:/ARCMesh/wide-baseline-cpu-20261213/` — `build-before/`,
`build-after/`, `before/`, `after-locked/`, `probes/` (all X/Y/Z/P
runs with logs, incl. the timed-out Y3), `acceptance-after/`,
`integrity-after/`, `ctest-after.log`, `mutation-red.log`,
`restored-green.log`, `source-before.json`, `source-after.json`,
`retained-scenes.json`, build `.bat`/logs at the root, and an LF
`SHA256SUMS` over the evidence trees excluding the build directories
(verify from the evidence root: `sha256sum -c SHA256SUMS`).

Binaries: before `7143272a…` (above); after (locked matrix and
probes) `b156b9e5749d9069df4a29bcbe778de570d83714650818f6d890bc866a51cc91`;
after final rebuild `64720ecc6ec3d1d89c2d59ba47723ee5df50011683122bbc696ff5b85d5ddbbd`
(acceptance/integrity `runFinal`, A2 locked mesh hash identical to
before `13f5cde7…`).
