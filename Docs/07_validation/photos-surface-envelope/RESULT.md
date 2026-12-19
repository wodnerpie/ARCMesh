# RESULT — photos-only surface completeness and capture envelope

## Verdict

**The shipped CPU photos workflow delivers a complete, faithful textured
object inside a measured capture envelope, on fresh unseen confirmation.**
On three frozen in-envelope captures, the explicit `arcmesh photos` arm (A1)
registered every view, passed the capture-envelope check, and passed every
clause of the frozen gate:

| scene | views | envelope NN / cover | sym mean | sym p95 | prec / rec @0.1 | comp | largest | vol rel | tex MAE | tex rec | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c1 sphere 3×12 | 36/36 | 30.41° / 34.65° | 0.0105 | 0.0248 | 0.9999 / 1.000 | 1 | 1.000 | −0.054 | 0.1062 | 0.956 | **True** |
| c2 gentle bumpy 3×12 | 36/36 | 30.82° / 34.08° | 0.0216 | 0.0552 | 0.9989 / 1.000 | 1 | 1.000 | −0.020 | 0.1009 | 0.891 | **True** |
| c3 sphere 3×16 | 48/48 | 22.49° / 34.68° | 0.0092 | 0.0193 | 1.000 / 1.000 | 1 | 1.000 | −0.015 | 0.1053 | 0.957 | **True** |

Gate (unchanged from W17): symmetric Chamfer mean ≤ 0.05, p95 ≤ 0.10,
largest component fraction ≥ 0.90, components ≤ 20, |signed-volume relative
error| ≤ 0.07, GLB colour MAE ≤ 0.20, textured recall ≥ 0.40. Every clause is
true on every in-envelope scene.

The shipped default arm (A0) failed registration on all three in-envelope
captures (2/36, 3/36, 3/48, rc 1, no model, no retry). All three
out-of-envelope negatives were refused by A1 before publishing a mesh: box
partial registration 18/36, torus partial registration 12/36 (policy retry
16/36, not published), and two-ring sphere 24/24 registered but refused at
the capture-envelope check (unseen-cap covering radius 67.83° > 35°). Every
attempted capture is accounted for below.

The prior workstreams' bounds remain true and are not re-judged: flat-faced
boxes, thin torus-like objects, ellipsoidal/flattened surfaces (including a
mild 1.0/0.86/0.74 ellipsoid), sparse wide-baseline captures and directional
lighting are outside the measured envelope. The scope is proved, not assumed
(mechanisms below).

## What shipped (working tree, not committed per instructions)

1. **`--depth-range cloud`** (`src/app/dense_common.h`,
   `src/app/surface_stage.{h,cpp}`, `src/app/reconstruct.cpp`): opt-in range
   policy. The historical automatic range used only the reference image's own
   sparse-track depths; those tracks cluster on the well-matched central
   surface and clip a full-surround object's limb. The cloud policy projects
   every sparse model point into the view (2/98 quantiles, 12% margin),
   inferred from RGB only. Default `sparse-quantile` behavior and
   fingerprints are unchanged.
2. **`--extract-debris-cleanup`** (`src/geometry/component_support.{h,cpp}`,
   `src/app/reconstruct.cpp`): opt-in `debris-v1` rule. A non-largest
   connected component is removed only when it has fewer than 64 faces AND
   less than 1% of the largest component's surface area; the largest is
   always kept, retained vertices are copied byte-for-byte, and the removed
   counts/area are recorded in `extract-debris.json`. Default extraction is
   unchanged. On confirmation this removed 231–397 tiny islands (629–1,434
   faces, 0.27–0.36 area against a largest component of 8–18 area) and left
   one connected measured surface with recall 1.000.
3. **`arcmesh photos`** (`src/app/photos.cpp`, `src/app/main.cpp`,
   `CMakeLists.txt`): the explicit CPU workflow. It runs `align --device cpu
   --auto-policy` (the camera-recovery retry remains explicit; plain `align`
   is untouched), requires **every** view to register, measures the capture
   envelope from the inferred camera directions and inferred sparse-cloud
   median, refuses outside the bounds, then runs `reconstruct` with the
   measured dense policy (`--scale 0.5 --planes 128 --refine 8 --consistency
   2 --depth-range cloud --extract-min-weight 1 --extract-debris-cleanup
   --export-policy preserve`). It writes `model/`, `run/`, `logs/` and
   `photos.json` with artifact hashes and inference provenance.
4. **Capture envelope** (`src/geometry/capture_envelope.{h,cpp}`): pure
   measurement of nearest-neighbour camera-direction angle and covering
   radius over a Fibonacci sphere grid, with frozen bounds (≥24 views,
   nearest-neighbour ≤35°, covering radius ≤35°). `photos` refuses before
   dense work when outside. The geometric check is necessary, not
   sufficient; every view must still register, and the documentation gives
   the practical rig (three elevation bands, ≥12 views per band / ~30°
   azimuth, or an equivalent uniform sphere).
5. **Native regressions and tools**: `arcmesh_geometry_tests` (capture
   envelope), `arcmesh_marching_cubes_tests` (debris cleanup),
   `arcmesh_depth_range_tests` (cloud vs historical range),
   `tools/photos_workflow_acceptance.py` registered as CTest
   `arcmesh_photos_workflow_acceptance`, plus the confirmation runner
   (`tools/run_confirm_arm.py`) and evidence tools.
6. **Documentation**: `Docs/05_surface/photos_cpu_workflow.md` (capture
   guide and command), this directory's `PLAN.md` and `RESULT.md`.

No default changed; the ≥50% partial-publish contract of `align`/`reconstruct`,
all prior refusals, `--adopt-geometry`, `--resume`, watertight-inferred export
provenance and frozen gates are preserved. The only new production flags are
opt-in and append their own fingerprint tags only when enabled.

## Confirmation protocol and provenance

- Freeze before generation: `confirm/freeze.json` pins SHA-256 of `PLAN.md`,
  `gate.json`, the candidate binary (`build/arcmesh.exe` sha256
  `b15308abaa2c89fc1c580131f72f5d54be4eea5afe1cf7decbcabc67dab7edcf`),
  `gen_capture.py`, `eval_only.py`, `run_confirm_arm.py`, and all six fresh
  specs. `freeze_confirm.py` aborts on any mismatch; it generated
  `confirm/gen/` and `confirm/freeze-manifest.json` (capture + vault hashes)
  after the freeze.
- Inference input per attempt: only `confirm/gen/<scene>/capture/images`
  (shuffled hex PNGs, no EXIF/order cues). The runner hashed every image and
  the executable before running, recorded argv/rc/timings/stdout/stderr, and
  never opened a vault.
- Evaluation read only the vault (`truth.json`, `samples.npz`) and the
  finished run outputs; `eval_only.py` is the W17 evaluator, frozen by hash.
  `eval_cameras.py` is not used for the gate.
- One attempt per arm/capture: A1 (`photos`) on c1, c2, c3, n1, n2, n3;
  A0 (plain `align`, then plain `reconstruct` if a model exists) on c1, c2,
  c3. No retries, no tuning on confirmation. Three initial evaluator
  invocations used a relative run path that resolved outside the run
  directory and reported `no mesh.ply`; they are preserved under
  `confirm/eval/not-used-relative-path/` and excluded. The corrected
  invocations used absolute paths and are `confirm/eval/c{1,2,3}-A1.json`.
- All attempted captures (confirmation and development) are tabulated in
  `confirm/summary.json` and `docs/dev-attempts.md`.

## Confirmation outcomes (every attempt)

| scene | arm | align | photos/envelope | mesh/GLB | evaluation |
|---|---|---|---|---|---|
| c1 | A0 default | 2/36 rc1, 13.3 s | – | none | – |
| c1 | A1 photos | 36/36 rc0, auto adopted (2→36) | ok; 30.41° / 34.65° | yes | **usable True** |
| c2 | A0 default | 3/36 rc1, 12.5 s | – | none | – |
| c2 | A1 photos | 36/36 rc0, auto adopted (3→36) | ok; 30.82° / 34.08° | yes | **usable True** |
| c3 | A0 default | 3/48 rc1, 22.6 s | – | none | – |
| c3 | A1 photos | 48/48 rc0, auto adopted (3→48) | ok; 22.49° / 34.68° | yes | **usable True** |
| n1 box | A1 photos | partial 18/36 rc0, auto adopted (3→18) | refused at `align` (all views required) | none | – |
| n2 torus | A1 photos | partial 12/36 rc1; policy retry 16/36 not adopted | refused at `align` | none | – |
| n3 ring2 | A1 photos | 24/24 rc0, auto adopted (2→24) | refused at `capture-envelope`: cover 67.83° > 35° | none | – |

Camera diagnostics on A1: rotation median 0.32–0.36°, relative centre
median 0.0042–0.0043, focal relative error 0.000013 (c1), 0.0183 (c2),
0.0190 (c3). A0 default did not trigger the auto policy (opt-in decision
preserved).

## Actual exported object assessment

`confirm/eval/exported-object-assessment.json` (independent GLB parse +
trimesh + PNG decode + run records):

| scene | GLB bytes | triangles | vertices | texture | inferred faces | export policy | export/audit components | boundary edges | signed volume | black surface samples |
|---|---|---|---|---|---|---|---|---|---|---|
| c1 | 1,515,756 | 31,508 | 29,239 | 682² PNG | 0 | preserve | 1 / 1 | 1,220 | 3.349 | 0.088% |
| c2 | 1,309,764 | 27,493 | 25,621 | 633² PNG | 0 | preserve | 1 / 1 | 729 | 1.834 | 0.068% |
| c3 | 1,321,092 | 30,048 | 25,333 | 620² PNG | 0 | preserve | 1 / 1 | 402 | 6.503 | 0.032% |

- Each GLB has one mesh, one primitive, POSITION/NORMAL/TEXCOORD_0, a
  base-colour texture material, `asset.extras.inferredFaces = 0`,
  `metric = false` and all `photos.json` artifact SHA-256 hashes match the
  published bytes.
- `export.json` reports 0 non-manifold edges, 0 misoriented edges after
  orientation, 1 component and 0 inferred faces. `audit.json` reports 1
  component, largest fraction 1.000, 402–1,220 boundary edges and signed
  volume within the gate. The surfaces are **open by design** (preserve
  export): no watertight/inferred fill was added, and the open-shell volume
  is reported as measured.
- The texture atlas has roughly 39–41% black/gutter texels; samples on the
  exported surface are black at 0.03–0.09% (unobserved texels preserved as
  black, not inferred colour). The independent Blender 5.2 headless CPU
  renders are `confirm/render/c{1,2,3}-A1.png` and
  `confirm/render/contact-sheet.png`. They show the three textured objects;
  the gentle-bumpy render shows the small preserved black specks on its
  relief.
- The trimesh raw component count is thousands because UV seams split
  vertices; the exporter's face-connectivity component count is 1. The
  gate's component count is the face-connectivity audit on `mesh.ply`
  (1).

## Capture envelope (measured)

Use `arcmesh photos --images <dir> --output <fresh-dir>` for a compact,
opaque, genus-0 object whose visible surface has enough curvature/relief and
non-repeating texture for multi-view photometric agreement:

- 36 or more photos in at least three elevation bands around the full
  object, about 12 or more per band (~30° azimuth), or an equivalent uniform
  spherical distribution; every view must register.
- Inferred camera directions: covering radius ≤ 35°, nearest-neighbour
  angular spacing ≤ 35°; the command measures and enforces these and refuses
  outside.
- Even/diffuse light, stable exposure and white balance, fixed focal/zoom,
  no motion blur, static object and plain/static background; images around
  320 px or larger (the fixed policy works at half resolution).
- Texture: non-repeating, high-contrast surface pattern; flat, glossy,
  transparent or uniformly coloured objects are outside the measured class.

Measured boundaries (development and confirmation): flat-faced boxes stall
at 18/36 (3 bands) and 33/60 (5 bands) partial registration; torus 8/36
(dev) and 12/36 (confirmation); 2:1 ellipsoid dense failure even with oracle
cameras (sym 0.0896–0.1365, recall 0.45–0.61); mild ellipsoid (1.0/0.86/0.74)
sym 0.0561/0.1342; bumpy relief 0.07/0.04 misses p95 by 0.0037 (0.1037) while
gentle 0.04/0.02 passes at 0.0552; 40°-azimuth 4×9 ring registered only
18/36 despite 34.5° nearest-neighbour; 48-view three-band and 36-view
three-band captures pass. Oracle-camera diagnostics are disclosed as
mechanism-only evidence in `docs/dev-attempts.md` and are never inference
inputs or candidate results.

## Regression evidence

- Fresh candidate binary `b15308abaa2c89fc1c580131f72f5d54be4eea5afe1cf7decbcabc67dab7edcf`;
  `ctest -LE gpu` **39/39 pass** (`logs/ctest-final-1.log`), including
  `arcmesh_geometry` (capture-envelope unit test),
  `arcmesh_marching_cubes` (debris-cleanup unit test),
  `arcmesh_depth_range` (cloud-range unit test),
  `arcmesh_camera_recovery_acceptance` (release decision preserved) and the
  new `arcmesh_photos_workflow_acceptance` (binary-level: 48-view three-band
  positive register/envelope/publish/hash-bound contract + 24-view two-band
  capture-envelope refusal; 1,380.66 s).
- Direct acceptance run: `logs/photos-acceptance-2.log` — 0 failures,
  48/48 registered, components 3 / largest 0.989, preserve / 0 inferred,
  negative refusal cover 66.82° > 35°. (An earlier 36-view 224 px fixture
  partial-registered 21/36 and was replaced by the denser 48-view fixture
  before the final run; `logs/photos-acceptance-1.log` preserves that
  attempt.)
- Existing replay/reuse/refusal suites (`arcmesh_reconstruct_reuse`,
  `arcmesh_reconstruct_budget`, `arcmesh_surface_export`, all geometry/SfM
  suites) pass unchanged in the same 39/39 run.

## Limits and honest scope

- Synthetic, black-background, centred single-object, flat/diffuse-lit
  captures only; real backgrounds, JPEG, off-centre framing and real lenses
  are unmeasured here. Directional lighting fails the albedo texture gate as
  before; even illumination is part of the envelope.
- Object-shape scope is the measured boundary: compact curved/gentle-relief
  objects pass; flat-faced, thin/hole, and materially flattened objects fail
  registration or the dense stages and are refused or outside the claim. The
  command's camera-coverage refusal cannot detect object-shape suitability;
  users must follow the capture guide.
- Surfaces are open measured shells (boundary edges 402–1,220); volumes are
  within the frozen gate but are not watertight. `--export-policy watertight`
  remains available on `reconstruct` for explicitly labelled inferred fill
  and is not used by `photos`.
- Small unobserved texture texels are preserved black (0.03–0.09% of
  exported surface samples); no texture inpainting is claimed.
- Cost: 320 px, 36-view captures took about 18 min; 48-view about 28 min on
  this CPU. `--scale 0.75` was tried on the mild ellipsoid and was stopped
  incomplete after ~1 h at 14/36 refined maps (recorded, not claimed).
- The 3D-noise texture is synthetic and high-contrast; texture-poor or
  repetitive real objects are outside the measured class.

## Reproduction

Evidence root: `D:/ARCMesh/photos-surface-envelope-20261214-v1/`.

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "C:\Program Files (x86)\Intel\oneAPI\2026.1\oneapi-vars.bat"
cmake --build D:\ARCMesh\photos-surface-envelope-20261214-v1\build --parallel 8
ctest --test-dir D:\ARCMesh\photos-surface-envelope-20261214-v1\build -LE gpu --output-on-failure
python D:\ARCMesh\photos-surface-envelope-20261214-v1\tools\eval_only.py ^
  --truth D:\ARCMesh\photos-surface-envelope-20261214-v1\confirm\gen\c1-sphere-ring3x12-flat-noise\vault\truth.json ^
  --run D:\ARCMesh\photos-surface-envelope-20261214-v1\confirm\runs\c1-A1\photos\run ^
  --model D:\ARCMesh\photos-surface-envelope-20261214-v1\confirm\runs\c1-A1\photos\model ^
  --out <fresh>\c1-A1.json ^
  --gate E:\AI\ARCMesh\Docs\07_validation\photos-surface-envelope\gate.json
```

Confirmation captures are consumed (one attempt each); re-running arms on them
would be a second attempt. Use fresh specs/captures for new qualification.
`confirm/freeze.json`, `confirm/freeze-manifest.json`,
`confirm/SHA256SUMS.captures` (paths relative to `confirm/gen`; verify with
`cd confirm/gen && sha256sum -c ../SHA256SUMS.captures`),
`confirm/summary.json`, `confirm/eval/exported-object-assessment.json` and
`SHA256SUMS.lf` bind the evidence.
