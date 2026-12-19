# RESULT — exposure and lighting robustness for the photos-only CPU workflow (photos-v6)

## Verdict

**Promoted to the default `arcmesh photos` workflow as `photos-v6`.** On fresh,
frozen, unseen confirmation (seeds 63001–63004, 63011–63013), the candidate
registered every view on all four positives, passed every unchanged frozen gate
clause, capture envelope, `surface-quality` contract, actual GLB structure and
hash binding, camera accuracy gate and preregistered surface-detail criterion;
all three negatives refused with no published mesh; actual qualified
`photos-v5` on the identical fresh scenes preserved the clean control and failed
all three lighting positives (two staged `surface-quality` refusals and one
published inaccurate texture). Full native `ctest -LE gpu` passed **43/43** on the
frozen candidate build and again **43/43** on the final promoted build.

Evidence root: `D:/ARCMesh/photos-lighting-20261216-v1/`. Frozen plan:
`Docs/07_validation/photos-lighting-exposure/PLAN.md` (evidence copy
`PLAN.md`; freeze SHA-256 `8020724f…`).

## Shipped changes (working tree; uncommitted per constraints)

1. **`src/sfm/photometric_normalization.{h,cpp}`** (new, linked in
   `arcmesh_sfm`): RGB-only, deterministic, order-independent preprocessing of
   decoded unordered images:
   - `sfm::analyzeStaticBackground` supplies a per-view foreground mask for a
     camera-fixed background (black or gradient); the mask is dilated 3 px;
   - per-image per-channel foreground 90th-percentile gain equalisation against
     the capture median removes exposure and white-balance drift;
   - masked log-luminance flat-field (normalised convolution on a bounded
     downsampled grid, σ = 0.075·min(W,H)) removes smooth directional shading
     and vignette while preserving local chromaticity detail; near-black
     silhouette/mask-ring pixels are excluded from the local illumination
     estimate;
   - canonical local mean luminance 0.45 (unexposed mid-grey albedo convention),
     background outside the mask zeroed, report records applied/mask/static and
     foreground fractions/gain range/sigma/grid/clamped count/per-image gains.
2. **`src/app/photos.cpp`** — default `photos` policy is now `photos-v6`:
   normalised PNGs and a hash-bound `photometric/manifest.json` are written
   under `<output>/photometric/`; alignment runs on the normalised images with
   the existing camera-recovery flags plus the measured forced local-contrast
   SIFT trigger (`--feature-contrast --feature-contrast-threshold 99999`,
   two-view 12 / PnP 8 / rank-reproj); full-view/envelope checks are unchanged;
   dense reconstruction runs on the normalised images with the unchanged
   `photos-v5` dense policy (cloud-v1, 128 planes, refine 8 occlusion-aware,
   consistency 2, min-weight 0.1, voxel-scale 1.75, debris cleanup,
   keep-largest false, preserve export); `run-candidate/` staging and
   `surface-quality-v1` publication/refusal contract are unchanged.
   `--experimental-lighting-robustness` remains an accepted explicit alias.
   `--experimental-subject-isolation` (`photos-v4`) is unchanged and mutually
   exclusive with the lighting flag. Plain `align`/`reconstruct` defaults and
   the `photos-v5` historical behavior in the frozen binary remain untouched.
3. **`src/app/main.cpp`** — help documents default `photos-v6` and the retained
   explicit alias.
4. **`tests/sfm/photometric_normalization_tests.cpp`** + CMake target
   `arcmesh_photometric_normalization` — native regressions for order
   invariance, exposure/WB equalisation, masked gradient-background zeroing,
   log-luminance flat-field, black-background masking, canonical scale,
   deterministic repeat, small-input fallback and dark-silhouette robustness.
5. **`tools/photos_workflow_acceptance.py`** updated for default `photos-v6`
   policy/photometric fields; **`tools/photos_lighting_cli_test.py`** new fast
   CLI contract test (registered as `arcmesh_photos_lighting_cli`) for default
   `photos-v6` refusal contract, explicit alias parity and mutually exclusive
   experimental branches.
6. **`Docs/05_surface/photos_cpu_workflow.md`**, this directory's
   `PLAN.md`, `RESULT.md`, `PUBLICATION.md` and `Docs/INDEX.md` updated.

## Preregistered confirmation criteria (all true)

Frozen plan/tools/gate/specs/source copies/binaries: 49 pins, candidate
`evidence/bin/candidate/arcmesh.exe` SHA-256
`f14195bc87b76f40e163d4511e098b94de044e3fc2f8e733e90eced8c8cbaf41`;
baseline qualified `photos-v5` `evidence/bin/v5/arcmesh.exe` SHA-256
`e2719acd8b8948106f87ef7097823b92cb2683ee044a953ac95698e7dd864eca`;
254 generated capture/vault files hash-bound in `confirm/capture-manifest.json`
(`4f337fa0…`); 14 arm attempts (7 scenes × A1/A0) verified into
`confirm/arms-complete.json` (`272f806f…`) before evaluation opened any vault.

| criterion | result |
|---|---|
| 1. A1 qualifies c1–c4: full registration, envelope, surface-quality, preserved gate, actual GLB structure, hashes, policy/provenance/recovery/dense/photometric manifest fields and surface-detail gates | **true** |
| 2. Camera accuracy on c1–c4 (all registered; rotation median ≤2.0°; centre median ≤0.05; focal ratio median ∈[0.90,1.10]) | **true** (rot 0.553–0.763°, centre 0.0208–0.0323, focal 1.000–1.048) |
| 3. A1 refuses n1–n3 with named stage, no published mesh/GLB | **true** (n1 `align` 2/36, n2 `align` no verified pair, n3 `capture-envelope` covering 72.38° > 35°) |
| 4. Actual qualified v5 preserved on c1 and fails ≥2/3 lighting positives on identical fresh scenes | **true** (v5 c1 qualified; c2 refused `surface-quality`, c3 refused `surface-quality`, c4 published but failed frozen texture gate: MAE 0.2249 > 0.20, recall 0.275 < 0.40 — accounted inaccurate success) |
| 5. Full native `ctest -LE gpu` on frozen candidate build; freeze/capture/arm/accounting/hash pins | **true** (43/43, 2,177.08 s; pins revalidated; immutable binaries retained) |

## Frozen confirmation outcomes (all attempts, seeds 63001–63004 / 63011–63013)

| scene | A1 photos-v6 | A0 actual photos-v5 | A1 gate / audit / detail / cameras |
|---|---|---|---|
| c1 clean sphere, diffuse 0.9, black bg, focal 1.10 (63001) | **qualified**, 1,728.7 s, policy `photos-v6`, normalization applied (masked; gains 0.867–1.163) | **qualified** (1,317.2 s) | gate all true: sym 0.0118/0.0269, 1 comp, vol +0.51%, tex MAE 0.0654, recall 0.9858; audit bnd 10, nm 0; detail 0.452/0.593/0.628; 36/36, rot 0.553°, centre 0.0208, focal 1.000. A0: sym 0.0116/0.0268, MAE 0.0382, recall 0.9987, detail 0.451/0.554/0.900, rot 0.320°, centre 0.0132, focal 1.000. |
| c2 moving-key cushion + specular + exposure/WB drift + vignette + gradient bg + irregular cameras, focal 1.08 (63002) | **qualified**, 1,415.3 s, normalization applied (masked; gains 0.779–1.251) | refused `surface-quality` (19 comps, largest 0.829, bnd 787, nm 22) | gate all true: sym 0.0157/0.0485, 1 comp, vol +1.50%, MAE 0.0628, recall 0.9895; bnd 16, nm 0; detail 0.112/0.941/1.251; 36/36, rot 0.763°, centre 0.0314, focal 1.019. |
| c3 studio two-light ellipsoid, quantised bands, strong exposure/WB drift, vignette, gradient bg, focal 1.10 (63003) | **qualified**, 1,169.6 s, normalization applied (masked; gains 0.661–1.941) | refused `surface-quality` (25 comps, largest 0.459, bnd 948, nm 20) | gate all true: sym 0.0139/0.0432, 1 comp, vol +1.82%, MAE 0.0349, recall 0.9853; bnd 0, nm 0; detail 0.171/0.982/1.194; 36/36, rot 0.696°, centre 0.0286, focal 1.000. |
| c4 headlight bumpy sphere, rich noise, exposure drift, vignette, black bg, focal 1.05 (63004) | **qualified**, 1,253.4 s, normalization applied (masked; gains 0.800–1.284) | **published but not qualified** (1,235.5 s, rc 0): surface pass, but frozen texture clauses fail MAE 0.2249 > 0.20, recall 0.2752 < 0.40 | gate all true: sym 0.0129/0.0307, 1 comp, vol +0.55%, MAE 0.0572, recall 0.9938; bnd 0, nm 0; detail 0.315/0.615/0.733; 36/36, rot 0.661°, centre 0.0323, focal 1.048. A0: sym 0.0141/0.0351, vol +0.72%, 1 comp, bnd 0, nm 0, rot 0.605°, centre 0.0323, focal 1.048, detail 0.295/0.424/0.707. |
| n1 near-flat sphere + moving key/exposure drift (63011) | refused `align`: partial 2/36 (policy 4) | refused `align`: partial 29/36 | no `run/` mesh/GLB; normalization applied. |
| n2 low-contrast pastel ellipsoid + studio drift (63012) | refused `align`: no image pair passed geometric verification (0/36; policy 2) | refused `align`: partial 2/36 | no `run/` mesh/GLB; normalization applied. |
| n3 two-band 24-view sphere + moving key/exposure drift (63013) | refused `capture-envelope`: 24/24 registered but unseen-cap covering radius 72.38° > 35° | refused `capture-envelope`: covering radius 71.37° > 35° | no `run/` mesh/GLB; normalization applied. |

Every A1 published GLB: one primitive with POSITION/NORMAL/TEXCOORD_0 and a
base-colour PNG texture material, `asset.extras.inferredFaces = 0`,
`metric = false`, preserve export; five artifact hashes match `photos.json`;
independent welded GLB boundary/non-manifold counts match `audit.json`.
Surface-detail flat-fill diagnostics remain separated: for c1 a constant-mean
fill has colour MAE 0.1138 and recall 0.948 while measured local detail
amplitude/contrast/correlation are non-zero (0.593/0.628/0.452). Frozen gate
itself is unchanged: texture MAE ≤0.20 and recall ≥0.40 were the clauses that
caught the c4 v5 inaccurate success.

## Evaluation harness note (transparent accounting)

The first execution of the frozen `evaluate_confirm.py` invoked the frozen
`eval_only.py`/camera/`assess_export.py` subprocesses before the
`confirm/eval/` and `confirm/assessment/` parent directories had been created;
those subprocesses returned path errors and the evaluator wrote a summary with
null evaluation fields. That output is preserved as
`confirm/summary-first-attempt-harness-dirs-missing.json` and was not used for
any decision. No arm, capture, executable, criterion, tool hash or frozen file
was changed or retried; the two output directories were created and the same
frozen hash-pinned evaluator and evaluation tools were run to completion,
producing `confirm/summary.json` (SHA-256 `edae4336…`), which records every
preregistered criterion true. Confirmation arms were each executed once and
consumed; capture/vault trees were not re-run.

## Frozen development evidence (seeds 71001–71103; before confirmation)

Six fresh development scenes under `dev/` (d0 clean sphere rich noise; d1
moving-key cushion n1-noise with drift/vignette/gradient bg; d2 studio ellipsoid
with strong drift; d3 moving-key ellipsoid black bg; d4 headlight cushion black
bg; d5 moving-key rich-noise cushion; d6 studio-bands ellipsoid gradient bg)
all qualified under the candidate `photos-v6` branch with unchanged gate and
surface-quality clauses. Full numbers are in `PLAN.md`. Development negatives
refused: near-flat moving-light sphere and pastel ellipsoid at `align`;
two-band moving-light sphere at `capture-envelope` (71.76°); `photos-v5` on
dev d6 refused `surface-quality`; `photos-v5` on dev d0 qualified cleanly.
Rejected experiments: global percentile normalisation alone; flat-field without
gain/mask handling (dark background/limb contamination); bake single-view /
tighter tolerance / forced atlas density (no material detail gain; reverted to
keep production tight and unchanged).

## Limits and precise boundary

- Synthetic 320×320 PNG captures, unordered static objects on plain black or
  camera-fixed gradient backgrounds, 36-view 3×12 rings (48-view acceptance
  fixture also passes), focal factors 1.05–1.10 in confirmation, rich
  non-repeating noise or quantised bands textures, opaque genus-0-like shapes
  (sphere, rotated ellipsoid, cushion, gentle bumpy sphere). Real photos, JPEG/
  sensor noise/EXIF, textured camera-fixed backdrops, world-fixed rooms with
  parallax, polished/transparent/flat/low-contrast objects and focal factors
  far outside 1.05–1.10 remain outside the confirmed qualification (fail-closed
  where measured). Background separation falls back to unmasked normalisation
  when no static background is detected; that fallback is not qualified as
  lighting robustness.
- Photometric normalisation assumes multiplicative lighting/sensor response in
  sRGB-decoded linear light; clamped highlights are counted in the manifest
  report, and retained highlights/specular residuals are handled only by the
  unchanged aligned-view bake and colour tolerance. Strong lighting variation
  lowers the non-gate GLB-vs-truth local detail correlation (0.112–0.315 on
  c2–c4 versus 0.452 on clean c1) even though frozen colour MAE (0.035–0.065),
  recall (0.985–0.994), detail amplitude (0.593–0.982) and contrast
  (0.628–1.251) are strong; this is a measured residual boundary of baking
  under moving lights, not a claim of perfect intrinsic decomposition.
- Working resolution remains 160 px (scale 0.5 on 320 px inputs); exports remain
  uncalibrated (`metric = false`), preserve-policy, `inferredFaces = 0`. Runtime
  on the confirmation CPU was 1,169–1,729 s per 36-view positive plus arm
  overhead; refusal scenes took 51–402 s. Plain `align`/`reconstruct` defaults,
  resume/adopt semantics, closed dense fan topology verdict and experimental
  `photos-v4` subject isolation are untouched.

## Reproduction and hash-bound evidence

Evidence root `D:/ARCMesh/photos-lighting-20261216-v1/`; consumed confirmation
arms are not rerun. `confirm/freeze.json` pins 49 files; every `confirm/gen`
capture/vault file matches `confirm/capture-manifest.json` and
`SHA256SUMS.captures`; 14 provenance records under `confirm/provenance/` include
argv, cwd, rc, timings, exe/input/log/photos/artifact hashes; per-arm
evaluations are under `confirm/eval/`, assessments under
`confirm/assessment/`; `confirm/final-build.json` records final promoted build
source pins and CTest evidence; `confirm/handoff-validation.json` records the
handoff check (including intentional frozen-candidate vs promoted-source
divergence while immutable copies and binaries remain pinned).

| artifact | SHA-256 |
|---|---|
| frozen candidate `evidence/bin/candidate/arcmesh.exe` | `f14195bc87b76f40e163d4511e098b94de044e3fc2f8e733e90eced8c8cbaf41` |
| qualified v5 baseline `evidence/bin/v5/arcmesh.exe` | `e2719acd8b8948106f87ef7097823b92cb2683ee044a953ac95698e7dd864eca` |
| final promoted `evidence/bin/final/arcmesh.exe` (= `build-final/arcmesh.exe`) | `5323b6c8cc90ba3752290287c5a3602e0b681f3c0d4fe1e6ab41ffe16bd401b3` |
| `confirm/freeze.json` | `8020724f378e819db3658b92de702046abafd6deeebdab040fd96315c910fbc5` |
| `confirm/capture-manifest.json` | `4f337fa0c0278a31158fe09b9739d4c5aec90cacd3b9225cbb01b1b8baf21fab` |
| `confirm/arms-complete.json` | `272f806f6a4b525a9e2d0282cf0d307a9c60e9b4678fe90e96da79e13f7bb0df` |
| `confirm/summary.json` | `edae433612c93e482651a4918f3de7d5b81b77bf2406b5428055a6f01818b396` |
| frozen candidate `logs/ctest-full.log` | `aa598cd73791f4adfc6cc30c23d8e6b726a9993beda3e4a14f86c5ec1b401474` |
| final promoted `logs/ctest-final.log` | `88bfeeb1c4f59ab576cd30682c2b263be2cdd4a56f94161288262442c6ca4d61` |

Final CTest (`build-final`, 43/43, 2,401.54 s) passed default `photos-v6`
workflow acceptance, the new lighting CLI contract, photometric normalization
unit tests (18/43), camera-recovery acceptance, publication/reuse and
marching-cubes/closed-topology suites. An earlier final-suite invocation had
only `arcmesh_photos_lighting_cli` fail because the new test reused its work
directory on a second invocation; the test now creates a fresh temp directory
per run, the first log is preserved as
`logs/ctest-final-first-attempt-test-rerun-bug.log`, and the full frozen/final
re-run above passed 43/43. No production binary changed between the quick
two-test pass and final full run.
