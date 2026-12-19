# Photos-only CPU workflow and capture envelope

`arcmesh photos` is the shipped CPU path from an unordered directory of RGB
photos to a textured GLB. It is an explicit, named workflow: the plain
`arcmesh align` and `arcmesh reconstruct` commands keep their historical
defaults, and the camera-recovery auto policy remains an opt-in (here chosen
by the command itself, not by a defaulted flag).

**Current policy is `photos-v6` — exposure and lighting robustness** (qualified
2026-12-16 on fresh unseen synthetic confirmation seeds 63001–63004,
63011–63013; see `Docs/07_validation/photos-lighting-exposure/RESULT.md`). It
keeps the `photos-v5` camera-recovery flags, photos-v2 dense policy, preserve
export, full-view requirement, capture-envelope, surface-quality
publication/refusal contract and all frozen gates unchanged, and adds RGB-only
photometric normalisation before alignment and dense reconstruction: temporal
foreground masking for camera-fixed black or gradient backgrounds, per-image
exposure/white-balance gain equalisation, masked log-luminance flat-field
shading removal, canonical albedo mid-grey scale, and forced local-contrast
SIFT on the normalised images. It writes the derived PNGs and a hash-bound
manifest under `<output>/photometric/` and records
`photometric_normalization` fields in `photos.json`; background pixels outside
the inferred foreground mask are black. `--experimental-lighting-robustness`
remains an accepted explicit alias. The `photos-v5` camera-recovery workstream
(seeds 51001–51017; adaptive local-contrast SIFT trigger below 400 raw keypoints,
12 two-view / 8 PnP support floors, fitted-reprojection focal ranking) remains
the frozen historical qualification and is preserved in its frozen binary/docs;
plain `align` defaults/flags, the `--auto-policy` opt-in contract and the
experimental `photos-v4` subject-isolation branch are unchanged. Earlier
photos-v2/v3/v4/v5 results below remain historical records.

```bat
arcmesh photos --images D:\captures\object\photos --output D:\captures\object\arcmesh
```

The output directory must not exist: the command refuses to mix a new attempt
with existing artifacts. Use a fresh directory name per attempt; the lower
level `align`/`reconstruct` commands retain their resume and adopt options.

The output tree is:

```
<output>/
  photometric/           images/ normalised PNGs + manifest.json (policy v6)
  model/                 COLMAP text model solved from the normalised photos
  run/                   mesh.ply, model.glb, atlas/bake/export/audit records
  logs/                  captured align and reconstruct reports
  photos.json            run contract, envelope metrics, photometric fields and hashes
```

`run/model.glb` is the object to import. `run/mesh.ply` is the measured
surface; `run/audit.json` records components, boundary edges and signed
volume; `run/export.json` records the export policy and the inferred-face
count. The workflow uses `--export-policy preserve`: observed gaps stay gaps,
and no inferred fill is written. Removed tiny/detached extraction components
are recorded in `run/extract-debris.json`. Only non-largest pieces with both
fewer than 64 faces and less than 1% of the largest piece's area are removed.
All surviving pieces count. If required audit measurements are invalid or
the surface fails the completeness checks
(components >20, largest component fraction <0.90, boundary edges >100 or
non-manifold edges >4), `photos` refuses at `surface-quality` and returns
non-zero; the preserve artifacts are retained under `rejected-run/` and are
not published at `run/`. `photos.json` records the measured `surface_quality`
object and policy provenance fields. A failed reconstruction or missing
artifact also withholds `run/`. Topology checks cannot detect all missing
surfaces, wrong shapes or bad textures.

## What the command does

1. **Photometric normalisation (RGB-only, deterministic, order-independent):**
   decoded linear images are passed through temporal static-background analysis
   to obtain an inferred foreground mask for a camera-fixed background (mask
   dilated 3 px; near-black mask-ring pixels excluded from illumination
   estimates). Per-image foreground 90th-percentile per-channel gains are
   equalised to the capture median; masked log-luminance flat-field with
   σ = 0.075·min(W,H) removes smooth directional shading and vignetting while
   preserving local chromaticity; local luminance is scaled to the canonical
   unexposed mid-grey 0.45 and background outside the mask is zeroed. The PNGs
   and `manifest.json` (source/normalised hashes and gains) are written under
   `<output>/photometric/`. If fewer than three images or a shared grid is
   unavailable, normalisation records `applied=false` and the ordinary path is
   used (fail-closed for qualification).
2. `align --device cpu --auto-policy` on the normalised images with recovery
   flags (`--feature-contrast --feature-contrast-threshold 99999
   --two-view-min-inliers 12 --pnp-min-inliers 8 --rank-reproj`): OpenCV
   verifier when available, LO-RANSAC PnP, fitted-reprojection focal ranking,
   island bridge, subject isolation off, forced local-contrast SIFT (2000
   keypoints/image cap) and the measured 12/8 support floors. The retry is
   adopted only when publishable and better; plain `align --auto-policy`
   without these explicit flags keeps its historical 24/12 floors and 250
   threshold.
3. Requires **every** input view to register. A partial model is refused
   before any dense work.
4. Measures the capture envelope from the inferred camera directions and
   refuses when the covering radius or nearest-neighbour spacing is outside
   the measured bounds.
5. Reconstructs with the measured dense policy on the normalised images: cloud
   depth range, 128 inverse-depth planes, 8 occlusion-aware PatchMatch
   iterations (`--refine-occ`), 2-source cross-view consistency, extraction
   min-weight 0.1 (single-view observed bands are kept), derived voxel scaled
   by 1.75 (`--voxel-scale 1.75`), debris cleanup and preserve export. No fill,
   watertight mode or inferred faces are written.
6. Stages the dense output at `run-candidate/`, checks the frozen completeness
   clauses on `audit.json`, and only publishes `run/` when they pass; an
   incomplete surface is retained at `rejected-run/` and refused at
   `surface-quality`.
7. Writes `photos.json` (policy `photos-v6`, publication policy
   `surface-quality-v1`, alignment/subject/feature-contrast/recovery fields,
   `photometric_normalization`, `subject_handoff_used`, `surface_quality`,
   dense fields and artifact hashes) and returns non-zero on any refusal. A
   refusal is a result, not a crash: the named stage and measured reason are
   recorded.

## Capture envelope

The workflow is qualified for a **compact, opaque, genus-0 object whose
visible surface has enough curvature or relief and non-repeating texture** for
multi-view photometric agreement. Measured qualified shapes include spheres,
mild/moderately flattened ellipsoids (including rotated ones), soft
superellipsoid "cushion" shapes and tapered eggs, as well as gentle relief.
Within that object class:

- **Coverage**: 36 or more photos arranged in at least three elevation bands
  around the full object, with about 12 or more photos per band (roughly 30°
  or less between neighbours), or an equivalent uniform spherical
  distribution. The inferred camera directions must have a covering radius
  ≤ 35° and a nearest-neighbour angular spacing ≤ 35°. A two-band ring leaves
  an unseen polar cap and is refused; a 9-per-band 40° azimuth ring is a
  measured registration boundary even when its nearest-neighbour angle is
  34.5°. The covering radius is measured from the inferred cameras and sparse
  cloud centre and the bound is strict: a fresh 3×16 egg capture registered
  48/48 views but measured 35.21° and was refused at `capture-envelope` (do not
  treat 3×16 as automatically inside the bound; denser or differently offset
  coverage can be needed).
- **Registration**: every photo must register. Overlap must be generous
  (adjacent views roughly 20–30° apart at the same elevation), with no blank
  or texture-free frames.
- **Texture**: a non-repeating, high-contrast surface pattern, several pixels
  across at the working scale. Flat, glossy, transparent or uniformly
  coloured objects are outside the measured envelope.
- **Illumination**: `photos-v6` qualifies realistic variation with a static
  camera-fixed background: moving camera-relative key light with mild
  specular, world-fixed studio key+fill or headlight shading, exposure and
  white-balance jitter/trend, vignette and gradient or black plain backgrounds
  (confirmed seeds 63001–63004). Strictly flat/glossy/transparent/polished
  surfaces, severe saturation/clipping, textured backdrops and world-fixed
  rooms with parallax remain outside the measured envelope. The frozen texture
  gate still compares exported colour to unlit albedo, and residual
  shading/bake detail loss under strong lighting is measured (detail
  correlation 0.11–0.31 on lighting confirmation positives vs 0.45 clean).
- **Camera**: fixed focal length/zoom and focus, no motion blur, object
  occupying roughly 60–80% of the frame, images at least about 320 px on the
  long side. Larger images are processed at half resolution by the fixed
  policy.
- **Scene**: a static object against a plain, featureless background. The object
  must not move between frames.

### Measured boundaries (outside the envelope)

- Flat-faced boxes: camera registration stalled at 2/36 in fresh confirmation
  (18/36 and 33/60 in earlier development); frontier views fail the PnP
  support floor after a planar seed. The command refuses the partial model.
- Thin torus-like objects: registration stalled at 8/36 in fresh confirmation
  (8/36 and 12/36 in earlier development); the command refuses the partial
  model.
- Stronger superellipsoid/egg/flattened variants: in fresh development a
  superellipsoid with exponent 2.8 (22/36), an egg with taper 0.22 (5/36), and
  a flattened ellipsoid (1.0/0.72/0.52, 35/36) were refused at `align`; a
  fresh strongly flattened ellipsoid (1.0/0.68/0.47) registered 18/36 and was
  refused. Soft cushions (exponent ~2.35–2.4) and ellipsoids with radii down
  to about 0.63 passed when all views registered. The object-cell boundary is
  registration/capture coverage, not a fabricated-fill claim.
- Coverage/registration: a fresh 3×12 axis-aligned mild ellipsoid registered
  only 35/36 and was refused at `align`; a fresh 3×16 egg registered 48/48 but
  measured covering radius 35.21° and was refused at `capture-envelope`. A
  two-band 24-view ring sphere registered 24/24 and was refused at
  `capture-envelope` (69.18° > 35°). A 9-per-band 40° azimuth ring also
  registered only 18/36 in earlier development.
- Directional lighting: texture colour is measured against albedo and fails;
  even illumination is part of the envelope.

These limits are recorded with per-capture evidence in
`Docs/07_validation/photos-surface-envelope/` and
`Docs/07_validation/photos-surface-beyond-spheres/` plus their `D:/ARCMesh`
evidence roots. The workflow does not silently claim them.

## Confirmation status

**Current `photos-v6` exposure/lighting robustness qualified (2026-12-16).**
Fresh frozen unseen confirmation seeds 63001–63004 and 63011–63013 (evidence
root `D:/ARCMesh/photos-lighting-20261216-v1/`): `arcmesh photos` qualified all
four positives (clean sphere c1; moving-key cushion with specular/drift/
vignette/gradient-bg c2; studio two-light bands ellipsoid with drift c3;
headlight bumpy sphere with drift c4) with every view registered, all frozen
gate clauses, surface-quality, actual GLB structure and hash bindings,
capture envelope and camera accuracy (rotation median 0.553–0.763°, centre
median 0.0208–0.0323, focal ratio 1.000–1.048) passing; colour MAE 0.0349–
0.0654, textured recall 0.9853–0.9938; surface-detail amplitude 0.593–0.982,
contrast 0.628–1.251, correlation 0.452 clean / 0.112–0.315 lighting. All
three negatives refused with no published mesh (`align` for near-flat and
pastel, `capture-envelope` 72.38° for two-band). Actual qualified `photos-v5`
on the identical scenes preserved clean c1 and failed all three lighting
positives (c2/c3 `surface-quality`; c4 published inaccurate texture MAE 0.2249
> 0.20, recall 0.275 < 0.40, counted as inaccurate success). Native
`ctest -LE gpu` passed 43/43 on the frozen candidate build (2,177.08 s) and
43/43 on the final promoted build (2,401.54 s). Limits: synthetic 320×320 PNG
on plain black/gradient backgrounds, focal factors around 1.05–1.10,
camera-fixed static backgrounds only; unmasked fallback and other prior
boundaries remain unqualified. Full detail:
`Docs/07_validation/photos-lighting-exposure/RESULT.md`.

**Prior `photos-v5` camera recovery qualified (2026-12-16).** Fresh frozen unseen
confirmation seeds 51001–51017 (evidence root
`D:/ARCMesh/fullview-camera-recovery-20261215-v1/`): candidate `photos`
qualified all four positives (sphere bands 3×12, ellipsoid noise 3×12 focal
1.05, cushion noise 3×16 focal 1.15, bumpy sphere bands 3×12 focal 1.08) with
every view registered, all frozen gate clauses true (sym mean 0.0090–0.0148,
p95 0.0202–0.0333, volume error 0.60–1.12%, colour MAE 0.029–0.043, textured
recall 0.994–1.000), surface-quality/preserve GLB (`inferredFaces=0`,
`metric=false`, one primitive, hashes bound) and camera median rotation
0.36–0.71°, centre 0.014–0.030 scene units, focal ratio 0.952–1.044; all
seven negatives refused at align/capture-envelope with no published mesh;
`ctest -LE gpu` 41/41 passed on the frozen candidate build. The frozen
photos-v2 baseline refused three of four positives at align (2/36, 31/36,
2/36) and qualified only the cushion. Limits: synthetic black-background
320 px diffuse captures with non-repeating noise/quantised-band textures and
36/48-view three-band rigs; repeated-grid hash/checker textures, gradient
backgrounds, 3×16 egg covering boundary, moving-light/exposure cases and
real photos remain outside the claimed qualification (fail-closed where
measured). Full detail: `Docs/07_validation/fullview-camera-recovery/RESULT.md`.

**Experimental `photos-v3` failed joint qualification.** The `photos-realism`
candidate tested adaptive local-contrast SIFT
extraction for sparse raw support, measured two-view 12 / PnP 8 support floors
(plain align defaults remain 24/12), automatic subject-layer isolation with an
RGB-derived dense handoff, largest-component retention, and fail-closed
`surface-quality` refusal of incomplete surfaces. On fresh frozen confirmation
(seeds 9801–9834): the clean sphere c1 qualified every unchanged gate,
completeness and surface-detail clause (sym 0.0121/0.0295, 1 component,
volume +0.7%, texture MAE 0.0385, recall 0.998, 0 boundary edges, 0 inferred
faces, 0% rendered gap vs paired legacy-dense 1,312 boundary edges / 5.92%
gap); moving-light cushion n1 aligned 36/36 but was refused at
`surface-quality` (630 boundary edges, 20 non-manifold; rejected diagnostic
fails the frozen gate with volume −53.9% and texture recall 0.160);
world-room bumpy n2 registered 36/36 but was refused at `capture-envelope`
(covering 35.64° > 35°); low-contrast n3 and near-flat n4 were refused at
`align`. The textured-background positive c2 was refused at `align` (first
0/36, policy 4/36) because whole-image raw SIFT support was dominated by the
background so the adaptive preconditioner was not triggered; no retry or
tuning was performed. **Only the clean sphere qualified in that experiment.**
The comparator used legacy dense settings, not photos-v2;
the experiment establishes no gain over photos-v2. Only staged refusal is
retained in `photos`. Full tables, visual comparisons (`confirm/render/`),
hash-bound evidence and limits are in
`Docs/07_validation/photos-realism/RESULT.md`; evidence root
`D:/ARCMesh/photos-realism-20261215-v1/`.

**Current reconstruction policy `photos-v2`** (workstream
`photos-surface-beyond-spheres`): the dense policy adds occlusion-aware
refine, extraction min-weight 0.1 and `--voxel-scale 1.75` over preserve
export. Seven clean fresh development scenes spanning sphere, mild/moderate
and flattened rotated ellipsoids, a superellipsoid cushion, an egg and a
gentle-bumpy sphere all passed every frozen gate clause with boundary edges
reduced from 49–1,014 to 0–16 (volume error within 1.7%). On fresh unseen
confirmation, 4 of 6 positive captures qualified: sphere (3×12), flattened
rotated ellipsoid (1.0/0.78/0.63, 3×16), superellipsoid cushion (p 2.35,
3×16) and gentle bumpy (3×12) passed every gate clause (symmetric mean
0.0096–0.0132, p95 0.0240–0.0323, one component, volume error 0.7–1.6%,
colour MAE 0.0399–0.0429, textured recall 0.995–1.000) with boundary edges
15 / 0 / 0 / 0 vs paired legacy-dense 993 / 3 / 35 / 1,248, and visible
single-sided render gap fractions 0.012% / 0% / 0% / 0% vs 4.06% / 0.007% /
0.20% / 4.72%. The other two fresh positives were refused before publishing
(egg 48/48 registered, covering radius 35.21° > 35° at `capture-envelope`;
axis ellipsoid 35/36 at `align`); all four fresh negatives (box 2/36, torus
8/36, two-band sphere cover 69.18°, strong-flat ellipsoid 18/36) were refused
with no mesh. Exported qualified GLBs have one primitive, `inferredFaces = 0`,
`metric = false`, welded GLB boundary edges equal to `audit.json`
(non-manifold ≤ 2, black surface samples 0.015–0.165%), and all
`photos.json` hashes match. See
`Docs/07_validation/photos-surface-beyond-spheres/RESULT.md` for the full
tables, frozen hashes, visual renders and honest partial-qualification
verdict.

The prior `photos-surface-envelope` confirmation (three near-spherical
captures) remains recorded and untouched; its exported surfaces had
402–1,220 boundary edges and are superseded for gap behavior by the current
policy's results. The four qualifying photos-v2 confirmation runs took
roughly 17–26 minutes on the test CPU.

**Experimental textured-background candidate `photos-v4` is not promoted.**
The `photos-textured-subject` workstream added opt-in RGB-only camera-fixed
background separation (linear-light exposure/white-balance normalisation,
per-pixel temporal colour-mode foreground masks, foreground-masked adaptive
SIFT with the keypoint budget spent on the subject, and foreground-mask dense
handoff). On fresh frozen confirmation (seeds 24001–24052) the candidate
qualified clean c1 and drift egg c3, refused all three negatives with no
published mesh (near-flat/pastel at `align`; world-fixed room at
`subject-isolation`), but refused the textured-background cushion c2 at
`surface-quality` (8 non-manifold edges > 4) so pre-registered criterion 1
failed. The shipped `arcmesh photos` default remains **photos-v2** with
unchanged JSON fields and dense settings; the candidate is available only
with `--experimental-subject-isolation` (policy `photos-v4`) and lower-level
flags `align --background-isolation` / `--feature-contrast`. See
`Docs/07_validation/photos-textured-subject/RESULT.md` and
`PUBLICATION.md`; evidence root
`D:/ARCMesh/photos-textured-subject-20261215-v1/`.

## Relationship to the existing commands

- Plain `arcmesh align --device cpu` and `arcmesh reconstruct --device cpu`
  are unchanged; defaults and fingerprints stay byte-identical unless an
  opt-in flag is requested. All robustness flags are opt-in:
  align `--feature-contrast`, `--background-isolation`,
  `--two-view-min-inliers N` (default 24), `--pnp-min-inliers N` (default 12),
  `--subject-mode auto|require`, `--subject-handoff-if-selected`; reconstruct
  `--depth-range cloud`, `--extract-debris-cleanup`, `--extract-keep-largest`,
  `--voxel-scale`; photos `--experimental-subject-isolation` (photos-v4) and
  the retained explicit alias `--experimental-lighting-robustness` for the
  default `photos-v6` lighting path. Adaptive contrast, background isolation,
  lowered floors, subject handoff and largest-only cleanup remain experimental
  lower-level options; `photos --experimental-subject-isolation` is the
  unqualified combined experiment and is mutually exclusive with the lighting
  flag. `--extract-keep-largest` can discard material parts and make the
  surviving mesh appear complete.
- `--auto-policy` is still an explicit opt-in; `photos` is the explicit
  workflow that uses it.
- Resume and the verified geometry-to-texture handoff remain available on
  `reconstruct` (`--resume`, `--adopt-geometry`).
- The ≥50% partial-publish contract of `align`/`reconstruct` is preserved for
  their direct users; `photos` adds the stricter all-views requirement for
  its own outcome.
