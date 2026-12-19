# PLAN — photos-only CPU end-to-end (fresh confirmation)

## Mission and non-negotiables

A user starts with unordered RGB photos and needs a usable textured object
from the shipped app (`arcmesh align` + `arcmesh reconstruct`, CPU only).
Inference receives **only a directory of shuffled RGB PNGs**: no synthetic
cameras, no `truth.json` depth bounds, no calibration, masks, meshes, order
cues or generator metadata. Evaluation is isolated in a separate vault and
scores the final `mesh.ply`/`model.glb` independently (geometry after
evaluation-side similarity alignment, GLB texture vs true albedo, estimated
cameras vs true cameras).

Prior exact-consensus evidence (`Docs/07_validation/exact-consensus/`) is
historical only and does **not** qualify: its runner supplied synthetic
cameras and truth depth bounds, only U1 passed confirmation, U5 was
revisited after the fact, and the native test precision remeasured here is
0.941289 (coverage 0.9887), not the reported 0.992. Those artifacts are
preserved untouched; the experimental mode is not promoted by this work.

## What was learned on dev scenes (before this freeze)

Dev evidence (D:/ARCMesh/photos-only-endtoend-20261213-v1/dev/):
- Shipped-default align (native verifier) registers 2–6 of 24 views on every
  dev scene; `--verifier opencv --pnp-local --rank-common` registers 24/24
  on ring/fibonacci noise-textured scenes with focal ratios 0.91–1.05
  (D3/D6/D7/D8/D12), but focal selection remains the weakest link
  (D11 rank-common chose 2.0× true focal; box/fibonacci D5 never registers).
- Flat-cell textures (shipped synth checker/hash) are nearly unmatchable by
  SIFT (0–3 true inliers/pair); continuous multi-octave noise texture is
  matchable. Texture scale matters again at the dense stage (~3px speckle
  defeats texel-exact votes under ~5% focal error; ~6–10px survives better).
- Dense default sweep and luminance exact-consensus both fail the usable
  gate on lit colour texture (symmetric mean ~0.09, precision@0.1 ~0.6).
  A shading-invariant **chromaticity** agreement mode (new, default-off,
  `--exact-chroma`) improves precision@0.1 to ~0.68 on D3 but still fails:
  background votes, completion speckles and focal error dominate. Native
  test: on a lit sphere with per-view exposure, luminance precision 0.161
  vs chromaticity 0.963.

## Frozen confirmation protocol (this document, before generation)

Binary: fresh build `build/after/arcmesh.exe`
sha256 `f269e083547af0373a798de854b6f2d5727862957e3874154904c54b75cdc57a`
(source: current dirty tree + chromaticity mode, default-off).

Cases (specs hashed below, generated after this freeze into
`generation/confirm/<scene>/capture/images/` + isolated `vault/`; capture
and vault hashes recorded in `freeze-manifest.sha256` before any run):

| ID | Shape | Views / pattern | Focal ×max(W,H) | Jitter | Purpose |
|---|---|---|---|---|---|
| C1 | sphere | 24 ring2 (+28°/−18°) | 1.05 | dist ±25% | flagship ring, two elevations |
| C2 | ellipsoid rotated | 24 fibonacci | 1.25 | ±20% | non-spherical wide baseline |
| C3 | bumpy sphere | 24 fibonacci | 0.95 | ±20% | relief geometry |
| C4 | box rotated | 24 ring1 (+20°) | 1.15 | ±20% | sharp edges / planar faces |

All: 320×320, lit multi-octave noise texture (speckle 24/unit), black
background (abstaining; shipped-synth convention — background handling is a
stated limitation, not assessed here), noise σ≤0.01, no blur.

Spec sha256: c1 `b8b1dcf7…`, c2 `5ff734ea…`, c3 `dc042047…`, c4 `c58d6db8…`
(full hashes in the evidence freeze manifest).

Arms (one attempt per arm per capture; failures recorded, never retried
or retuned on confirmation):

- **A0 shipped default**: `align --device cpu` (all else default), then
  `reconstruct --device cpu` (all else default, textured GLB).
- **A1 policy align**: `align --device cpu --verifier opencv --pnp-local
  --rank-common`, then `reconstruct --device cpu` default.
- **A2 policy + chromaticity exact**: same align policy as A1 (separate
  invocation, deterministic), then `reconstruct --device cpu
  --exact-consensus --exact-chroma --exact-scale 0.5`.

No `--depth-min/--depth-max`, `--views`, masks or model inputs from truth
in any arm. Depth ranges come from each arm's own estimated sparse model.

Usable gate (all clauses, truth units after evaluation-side similarity
alignment of the final mesh): symmetric Chamfer mean ≤ 0.05,
symmetric p95 ≤ 0.10, largest-component face fraction ≥ 0.90,
components ≤ 20, |signed-volume relative error| ≤ 0.07,
GLB colour MAE ≤ 0.20, textured recall (truth samples covered within
0.05 with colour error ≤ 0.20) ≥ 0.40. Camera metrics (registered count,
rotation/centre/focal error) are reported as diagnostics per arm.

Success statement (pre-registered): the shipped-app photos-only path is
qualified on a scene class only for arms passing every clause on that
scene. No aggregate pass rate is claimed; per-scene/arm results and the
measured boundary are the deliverable.

Regression obligations: `ctest -LE gpu` on the fresh build (incl. the
chromaticity native test); default-mode exact-consensus metrics unchanged
(precision 0.941289 remeasured); app-binary acceptance and
input-resume-integrity harnesses re-run on the fresh binary; refusals
(`--exact-chroma` without `--exact-consensus`, `--exact-consensus
--device gpu`, corrupt/missing inputs) unchanged in kind.

Evidence: `D:/ARCMesh/photos-only-endtoend-20261213-v1/` (tools, builds,
logs, dev runs, confirmation captures + freeze manifest, arm runs +
provenance, evaluations, LF SHA256SUMS).
