# PLAN — photos-only surface completeness and capture envelope

## Mission

A user has a directory of unordered RGB photos of one object and needs a
complete, faithful textured object from the shipped CPU workflow. The prior
workstreams fixed camera recovery enough to register some ring captures, but
the downstream result was still 653 pieces with poor surface coverage even
with 24/24 cameras. This workstream owns the remaining outcome: establish a
practical capture envelope, make the shipped CPU workflow deliver the object
inside it, assess the actual exported GLB, and account for every attempted
capture including registration failures.

Inference input is only a directory of RGB images. No order cues, generator
metadata, reference calibration, cameras, bounds, masks or meshes enter
inference or tuning. Evaluation is isolated in a vault and is never fed back.
The opt-in camera-recovery decision is preserved: plain `align` keeps the
legacy default; the photos workflow is an explicit, named command that opts
into the measured auto policy. All prior refusals, supported reuse
(`--adopt-geometry`, resume) and measured-versus-inferred export provenance
are preserved. Frozen gates are not weakened.

## Hard operating constraints

- CPU only; `ctest -LE gpu`; no GPU commands, no GPU-labelled tests.
- Fresh synthetic development only. No historical, real, consumed, closed,
  reserved or prior blind captures and no W5.
- No installs, downloads, commits, pushes, privacy-setting changes or
  `AGENTS.md` changes. No deletes of unrelated work.
- All scratch, builds and evidence under
  `D:/ARCMesh/photos-surface-envelope-20261214-v1/`.
- No background shells, no nested subagents, no direct user questions.

## Frozen gate (carried forward unchanged from W17)

Symmetric Chamfer mean ≤ 0.05, symmetric p95 ≤ 0.10, largest component face
fraction ≥ 0.90, components ≤ 20, |signed-volume relative error| ≤ 0.07, GLB
colour MAE ≤ 0.20, textured recall (truth samples within 0.05 with colour
error ≤ 0.20) ≥ 0.40. Camera metrics are diagnostics. Evaluation-side
similarity alignment only.

## Dev findings that define the envelope

Dev scenes are fresh seeds 7001–7106, 320×320, noise texture, black
background, three elevation rings at −55°, 0°, +55° (12 views each, staggered
azimuth), or stated otherwise. The candidate dense policy at this point is
`--scale 0.5 --planes 128 --refine 8 --consistency 2 --depth-range cloud
--extract-min-weight 1 --extract-debris-cleanup --export-policy preserve`.

| dev | object / rig | align | candidate result | disposition |
|---|---|---|---|---|
| d3 | sphere, 3 rings × 12 | 36/36 | **usable**: sym 0.0102/0.0234, comp 1, vol −0.043, texMAE 0.101, texRec 0.966 | envelope reference |
| e9 | sphere, 3 rings × 12, end-to-end `photos` | 36/36 | **usable**: sym 0.0105/0.0242, comp 1, vol −0.051, texMAE 0.099, texRec 0.956 | command verified end-to-end |
| e2b | gentle bumpy (0.04/0.02), 3 rings × 12, `photos` | 36/36 | **usable**: sym 0.0198/0.0461, comp 1, vol −0.014, texMAE 0.103, texRec 0.931 | gentle relief in envelope |
| e10 | sphere, 3 rings × 16 (48 views), `photos` | 48/48 | **usable**: sym 0.0093/0.0192, comp 1, vol −0.011, texMAE 0.103, texRec 0.959 | denser-view rig in envelope |
| e2 | bumpy sphere (0.07/0.04 relief), 3 rings × 12 | 36/36 | sym 0.0404/**0.1037**, comp 1, vol −0.020, texMAE 0.104, texRec 0.648 | boundary: p95 misses by 0.0037 |
| e6 | mild ellipsoid (radii 1.0, 0.86, 0.74), 3 rings × 12 | 36/36 | sym 0.0561/0.1342, comp 1, vol −0.078, texMAE 0.097, texRec 0.490 | dense boundary |
| e4 | ellipsoid (radii 1.0, 0.70, 0.50), 3 rings × 12 | 36/36 | sym 0.1365/0.3805, rec 0.452 | dense boundary |
| e8 | sphere, 4 rings × 9 (40° azimuth) | 18/36 partial | refused by `photos` | azimuth-spacing boundary |
| e1 | box, 3 rings × 12 | 18/36 partial | not reconstructed (photos refuses) | registration boundary |
| e5 | box, 5 rings × 12 | 33/60 partial | not reconstructed | registration boundary |
| e3 | torus, 3 rings × 12 | 8/36 partial | not reconstructed | registration boundary |

### Mechanism evidence (development only, disclosed diagnostics)

- **Depth range is first-order.** The historical range uses only the
  reference image's own sparse track depths. Those tracks cluster on the
  central well-matched surface; on d2 (24-view two-ring sphere) the observed
  track quintiles were `[4.78, 5.71]` while the whole visible surface spanned
  `[4.96, 9.57]`, cutting the limb. The new `--depth-range cloud` projects
  every sparse model point into the view (2/98 quantiles, 12% margin). On d3
  this raised recall from 0.55 (narrow range, refine/consistency) to 1.00.
- **Debris is extraction, not a missing surface.** On d3 the first complete
  extraction had 368 components; 367 of them were 6–9-face islands with
  1,388 faces and 0.44 area against a largest component of ~14 area. The
  largest component held 96.7% of faces and recall was already 0.999. The new
  `--extract-debris-cleanup` rule removes a non-largest component only when
  it has fewer than 64 faces AND less than 1% of the largest component's
  area; the retained mesh is byte-identical except for the removed islands.
  Result: 1 component, largest 1.000, texture recall 0.966.
- **Dense estimator limitation on flattened/slanted surfaces.** With *oracle*
  cameras from the vault (evaluation-side diagnostic only, never inference),
  the 2:1 ellipsoid still reconstructed at sym 0.0896, recall 0.611 and 109
  components; exact-chroma with oracle cameras, scale 1.0, 192 planes and a
  narrower explicit range still gave sym 0.1188 and recall 0.468. The dense
  stages, not camera recovery or the range, are the binding limit there.
- **Registration limitation on flat-faced and thin objects.** Box rings
  published 18/36 (3-ring) and 33/60 (5-ring) partial models; the 5-ring trace
  is PnP inlier starvation (8–11 inliers against the 12 minimum) after a seed
  pair at −55° whose views see mostly one flat face. Torus rings stopped at
  8/36. These are measured boundaries, not shipped claims.

### Envelope (frozen definition)

The photos workflow is for a compact, opaque, genus-0 object whose visible
surface has enough curvature or relief and non-repeating texture for
multi-view photometric agreement, captured with:

- at least 24 registered views (the command requires every view to register);
- at least three elevation bands, with about 12 or more views per band
  (azimuth spacing ≤ ~30°), or an equivalent uniform spherical distribution,
  so the covering radius of the inferred camera directions is ≤ 35°;
- nearest-neighbour camera-direction spacing ≤ 35° (the command measures
  this; full registration is still required, and a 9-per-band 40° azimuth
  ring at 34.5° nearest-neighbour was a measured partial-registration
  boundary — reuse the three-band/12-per-band pattern or add views);
- even/diffuse illumination, stable exposure, a static object and a plain or
  static background (directional lighting is measured outside the texture
  gate: the gate compares to albedo);
- images large enough that the object's texture features are several pixels
  across at the working scale.

Flat-faced boxes, thin torus-like objects, and strongly flattened surfaces
are documented outside the measured envelope; the command fails closed on
them (partial registration or a capture-envelope refusal) rather than
publishing an unusable object.

## Production changes proposed (evidence-backed)

1. `--depth-range cloud` (opt-in; default historical range byte-identical).
2. `--extract-debris-cleanup` (`debris-v1`, opt-in; default path unchanged),
   with a recorded `extract-debris.json` and a native unit test.
3. `arcmesh photos` (explicit CPU workflow): align with `--auto-policy`,
   require full registration, measure the capture envelope from inferred
   cameras, refuse outside it, then reconstruct with the measured dense
   policy and preserve export. It writes `model/`, `run/`, `logs/` and
   `photos.json` with artifact hashes and inference provenance.
4. Native regressions: capture-envelope unit test, cloud-range unit test,
   debris-cleanup unit test, and a binary-level photos acceptance on fresh
   generated captures (positive + cap refusal).

## Confirmation protocol (frozen before generation)

Cases are fresh seeds not used in development, generated after the freeze
from hashed specs into `confirm/gen/<scene>/capture/images` plus an isolated
`vault/`. The freeze JSON pins the SHA-256 of the plan, gate, candidate
binary, tools and every spec; `freeze_confirm.py` refuses to generate on any
mismatch. The resulting freeze manifest hashes every capture and vault file
before any arm runs. One attempt per arm/capture; no retries or tuning.

In-envelope scenes (fresh seeds 8101–8103):

| id | object / rig | views |
|---|---|---|
| c1 | sphere, 3 rings × 12 (−55°, 0°, +55°), focal 1.10, distance 3.2 | 36 |
| c2 | gentle bumpy sphere (0.04/0.02), 3 rings × 12, focal 1.12, distance 3.3 | 36 |
| c3 | sphere, 3 rings × 16, focal 1.08, distance 3.2 | 48 |

Out-of-envelope negatives (fresh seeds 8201–8203):

| id | object / rig | expected outcome |
|---|---|---|
| n1 | box, 3 rings × 12 | partial registration refusal (`align`) |
| n2 | torus, 3 rings × 12 | partial registration refusal (`align`) |
| n3 | sphere, 2 rings × 12 (28°/−18°) | unseen-cap refusal (`capture-envelope`) |

Arms:

- **A0 shipped default**: plain `align --device cpu` (no solver flags), then
  plain `reconstruct --device cpu` if a model is published. Run on the three
  in-envelope scenes only.
- **A1 photos**: `arcmesh photos --images ... --output ... --device cpu
  --json`. Run once on all six scenes.

Criteria (pre-registered):

- A1 exits 0 on c1/c2/c3, registers every view, passes the measured capture
  envelope, publishes `mesh.ply` and `model.glb` with preserve/no inferred
  fill, and passes **every clause** of `gate.json` under the frozen
  evaluation (independent evaluation-side alignment).
- A0 on c1/c2/c3 is recorded; no pass claim is made for it (shipped default
  is expected to fail registration). If it publishes, it is evaluated and
  recorded.
- A1 must not publish `run/mesh.ply` on n1/n2/n3; the refusal must name
  `align` (partial registration) or `capture-envelope` (coverage). If a
  negative publishes anyway, it is recorded and evaluated as a measured
  boundary failure of the refusal expectation, not retried.
- Every attempted capture, including registration failures, has a
  provenance row, a named outcome and a hash-bound log.

Evidence root: `D:/ARCMesh/photos-surface-envelope-20261214-v1/`
(`build/`, `tools/`, `dev/`, `confirm/`, `docs/`, `logs/`, `source/`).
