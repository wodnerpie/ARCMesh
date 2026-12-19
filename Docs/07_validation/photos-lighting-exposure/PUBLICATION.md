# CPU photos release review — lighting and exposure robustness — 2026-12-16

**Promote `photos-v6` to the default `arcmesh photos` workflow.** All five
preregistered criteria passed on fresh frozen unseen confirmation
(seeds 63001–63004, 63011–63013): the candidate qualified all four positives
under the unchanged frozen gate, surface-quality contract, full-view
requirement, capture envelope, camera-accuracy gate and surface-detail
criteria; all three negatives refused without publishing a mesh; actual
qualified `photos-v5` on the identical fresh scenes preserved clean c1 and
failed all three lighting positives (c2/c3 refused `surface-quality`; c4
published an inaccurate texture with MAE 0.2249 > 0.20 and recall 0.275 < 0.40,
recorded and not counted as a success). See
[the frozen result](RESULT.md) and [the preregistered plan](PLAN.md).

## What changed for users

- `arcmesh photos` now runs the RGB-only photometric normalisation path by
  default (policy `photos-v6`): a temporal foreground mask for camera-fixed
  backgrounds, per-image exposure/white-balance gain equalisation, masked
  log-luminance flat-field shading removal, canonical mid-grey albedo scale and
  forced local-contrast SIFT recovery features. It writes the derived PNGs and
  a hash-bound manifest under `<output>/photometric/` and records
  `photometric_normalization` provenance in `photos.json`.
- The unchanged dense policy, preserve export, `metric=false`,
  `inferredFaces=0`, all-view requirement, capture-envelope bounds,
  `surface-quality-v1` staged publication/refusal, reuse/adopt semantics and
  plain `align`/`reconstruct` defaults are preserved. `--experimental-lighting-robustness`
  remains an accepted alias; `--experimental-subject-isolation` (`photos-v4`)
  is unchanged and mutually exclusive with the lighting flag.
- Inference still consumes only unordered RGB images from the given directory;
  no reference cameras, calibration, depths, bounds, masks, meshes or
  generator metadata enter inference.

## Final-build regression proof

Evidence: `D:/ARCMesh/photos-lighting-20261216-v1/`. Fresh RelWithDebInfo build
in `build-final` (native Windows C++20, Intel oneAPI 2026.1, OpenCV 4.10.0).
`ctest -LE gpu --output-on-failure` passed **43/43** in **2,401.54 s**
(`logs/ctest-final.log`, SHA-256 `88bfeeb1…`), including
`arcmesh_photometric_normalization`, `arcmesh_photos_lighting_cli` (default
`photos-v6` refusal contract, alias parity, mutually exclusive branches),
updated `arcmesh_photos_workflow_acceptance` (default `photos-v6` on the
fresh 48-view fixture), unchanged `arcmesh_camera_recovery_acceptance`,
`arcmesh_photos_publication`, `arcmesh_reconstruct_reuse`, `arcmesh_sfm` and
marching-cubes/closed-topology tests. The earlier full-suite invocation failed
only the new CLI test because it reused its scratch directory across
invocations; the test now creates a fresh temp directory per run and the full
suite was rerun on the same unchanged binary (first log preserved as
`logs/ctest-final-first-attempt-test-rerun-bug.log`).

The exact tested confirmation candidate executable is retained immutably at
`evidence/bin/candidate/arcmesh.exe` (SHA-256 `f14195bc…`); the qualified
`photos-v5` comparator is `evidence/bin/v5/arcmesh.exe` (`e2719acd…`); the
promoted final default build binary is `evidence/bin/final/arcmesh.exe`
(`5323b6c8…`, equal to `build-final/arcmesh.exe`). `confirm/final-build.json`
and `confirm/handoff-validation.json` bind final sources, binaries, freeze
pins, capture/vault hashes, arm provenance, summary and CTest logs. Frozen
candidate sources remain in `confirm/source/`; live repository sources differ
only by the reviewed promotion edits (default `photos-v6` wiring, help text,
acceptance test expectations and fresh-temp CLI test scratch directory), recorded
in `confirm/final-build.json`.

| SHA-256 | Value |
|---|---|
| frozen candidate `arcmesh.exe` | `f14195bc87b76f40e163d4511e098b94de044e3fc2f8e733e90eced8c8cbaf41` |
| qualified v5 comparator `arcmesh.exe` | `e2719acd8b8948106f87ef7097823b92cb2683ee044a953ac95698e7dd864eca` |
| final promoted `arcmesh.exe` | `5323b6c8cc90ba3752290287c5a3602e0b681f3c0d4fe1e6ab41ffe16bd401b3` |
| `confirm/freeze.json` | `8020724f378e819db3658b92de702046abafd6deeebdab040fd96315c910fbc5` |
| `confirm/capture-manifest.json` | `4f337fa0c0278a31158fe09b9739d4c5aec90cacd3b9225cbb01b1b8baf21fab` |
| `confirm/summary.json` | `edae433612c93e482651a4918f3de7d5b81b77bf2406b5428055a6f01818b396` |

## What users can expect — and what remains outside the claim

Qualified on fresh synthetic confirmation and development: static, textured,
opaque 320 px objects (sphere, rotated ellipsoid, cushion, gentle bumpy sphere)
with full 3×12 or better coverage against plain black or camera-fixed gradient
backgrounds under diffuse, moving camera-relative key with specular, studio
two-light or headlight shading, exposure/white-balance drift, vignette and
mildly irregular cameras, with workable texture contrast/pattern and focal
factors around 1.05–1.10. Clean captures remain qualified; outputs that would
fail the frozen completeness/texture gates are refused rather than published
(the c4 v5 inaccurate texture publication is why the frozen texture gate
exists).

Measured limits (fail-closed where tested, otherwise unclaimed): real photos,
JPEG/noise/EXIF, repeated grid/checker patterns, textured camera-fixed
backdrops, world-fixed rooms with parallax, transparent/glossy/uniform pastel
or near-flat objects, under-covered rigs, focal factors far outside 1.05–1.10,
and the unmasked fallback when no camera-fixed static background is detected.
Strong lighting variation leaves residual shading/bake detail loss (non-gate
local detail correlation 0.11–0.31 versus 0.45 clean), quantified in the
evaluation; this is not perfect intrinsic albedo recovery. Runtime was about
20–29 minutes per 36-view 320 px positive on the test CPU; exports remain
uncalibrated preserve meshes with `metric=false`, `inferredFaces=0`.

## Verification commands

From the evidence root (confirmation captures are consumed; do not re-run
arms):

```bat
python D:\ARCMesh\photos-lighting-20261216-v1\tools\handoff_validate.py
python D:\ARCMesh\photos-lighting-20261216-v1\tools\evaluate_confirm.py  # refuses: summary.json exists
sha256sum -c SHA256SUMS.evidence
```

The first verification checks immutable binary/source/tool pins, capture/vault
manifest, arm provenance/marker, frozen and final CTest logs, final build
identity and intentional promoted-source divergence; `SHA256SUMS.evidence`
covers the confirmation evidence, final-source copies and logs.
