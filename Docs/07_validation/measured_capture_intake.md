# Local measured-capture intake and validation

This page defines the reusable intake contract for a future one-shot native
vs CPU qualification on a small real object. The validator is
`tools/capture_intake.py`; its inert fixture tests are
`tests/tools/test_capture_intake.py`. It never runs reconstruction, scoring or
a GPU child.

The first admitted package is `martine/surgery_scissors`; see
[Martine measured-capture admission](../06_data/martine_capture_admission.md).

## What the validator proves

A capture is admitted only when all of the following are true:

- `input/` and `evaluation/` are disjoint sibling roots. Inference images live
  only under `input/images/`; cameras, truth, masks and point clouds live only
  under `evaluation/`.
- At least 24 distinct ordinary RGB photographs (the default; the admitted
  Martine package has 84). Duplicate content, masks, depth images and renders
  are refused.
- `frames.json` exactly matches the image names, and
  `reference.selected_frames` matches the same order. This is the same-photo
  contract.
- Cameras are finite proper camera-to-world rotations with millimetre centres.
- The truth is a non-empty measured surface (laser, structured light or CT),
  declared `not_sfm_mvs`, with an accuracy in millimetres. A truth point cloud
  may be supplied for an independent mesh-vs-point cross-check.
- The camera/truth frame is verified. With evaluation masks the projected truth
  must fall inside at least 95% of the silhouettes; a separate full-resolution
  mask reference may be supplied when the inference images are a lower tier.
- Pose/frame uncertainty is at most 2.5 mm and surface uncertainty at most
  1 mm by default, leaving margin for the future 5 mm surface gate.
- View coverage and baseline are sufficient: at least 12 non-empty 10° azimuth
  bins, maximum azimuth gap at most 30°, median triangulation angle at least
  1°, and adjacent baseline/rotation ratio at least 0.05.
- A sealed `dataset_admission.py` record admits the canonical dataset/scene
  against the current registry and budget, with an official licence and
  provenance in the capture spec.
- The separate existing RGB-only `--camera-qualification` guard is always
  flagged as required. A near-pure-rotation capture can pass a centre/rotation
  camera report when the reference is equally degenerate; it is refused by
  this validator and must be rejected by the whole-camera guard.

The validator does **not** prove that a reconstruction will pass, that the
licence is sufficient for redistribution, or that unobserved truth was
captured. Those are explicit limits, not hidden assumptions.

## Required layout

```text
<root>/
├── capture-spec.json
├── input/
│   ├── images/            # ordinary RGB views only
│   ├── frames.json        # ordered same-photo names
│   └── align.json         # optional fixed-profile config
├── evaluation/
│   ├── reference-cameras.json
│   ├── truth.ply
│   ├── gt_pcd.npy         # optional evaluation point truth
│   ├── attributes/visibility_count.npy   # optional
│   ├── masks_eval/        # optional full-resolution evaluation masks
│   └── ...
├── admission/
│   ├── download-authorization.json
│   └── settlement.json
└── evidence/
```

The reference JSON is the same schema used by `camera_report.py` and
`surface_score.py`: `selected_frames`, `reference_focal_px`,
`reference_principal_point_px`, `camera_centers_mm` and
`camera_rotation_camera_to_world`. Extra provenance, uncertainty and coverage
fields are allowed.

## Capture spec

```json
{
  "schema": "arcmesh-local-capture-spec-v1",
  "dataset": "martine",
  "scene": "surgery_scissors",
  "license": "CC-BY-4.0",
  "license_evidence": "official licence snapshot",
  "provenance": "official source, version and object identity",
  "truth": {
    "kind": "measured",
    "method": "laser / structured light / CT",
    "accuracy_mm": 0.05,
    "not_sfm_mvs": true,
    "source": "..."
  },
  "pose": {"uncertainty_mm": 0.63, "source": "..."},
  "surface": {"uncertainty_mm": 0.05, "source": "..."},
  "frame": {"uncertainty_mm": 0.63, "source": "..."},
  "views": {
    "count": 84,
    "ordinary_rgb": true,
    "masks_in_inference": false
  }
}
```

Strict measured mode requires `truth.kind = measured` and
`truth.not_sfm_mvs = true`. `--allow-inert` is the test-only mode for
fixtures; it does not relax the structural, frame, coverage or duplicate-image
checks.

## Exact acquisition requirements

For a physical capture made for this project:

1. Use a static object on a turntable or a stable rig. Keep the object fixed
   during the capture; do not touch or deform it between views.
2. Take at least 24 distinct, sharp, ordinary RGB photographs around the
   object. A full 360° azimuth is required; include a spread of elevations and
   keep the object inside the frame. Avoid mirrors, transparent supports and
   textured backgrounds that dominate the object.
3. Measure the object surface independently of these photographs. A laser
   scanner, structured-light scanner or CT scan is required; an SfM/MVS mesh
   is not truth. Record the scanner, accuracy and the exact member/file hashes.
4. Establish one millimetre frame for the cameras and the measured surface.
   If the publisher supplies a transform (for example Martine's
   `diag(1,-1,-1)`), apply it exactly and verify it by projecting the measured
   surface into the evaluation masks. Identity and wrong reflections must
   score clearly worse.
5. Supply evaluation-only silhouette masks if available. They are never part
   of the inference root.
6. Declare pose, frame and surface uncertainty. The defaults are 2.5 mm,
   2.5 mm and 1 mm; anything larger is not suitable for a 5 mm gate without a
   new predeclared protocol.
7. Record the official identity, licence, provenance, archive/member hashes,
   byte accounting and a sealed admission record before downloading payload.

## Blocker table

| Code | Meaning | Required action |
|---|---|---|
| `spec_missing` / `spec_schema` | No capture spec or wrong schema | Write `arcmesh-local-capture-spec-v1` |
| `spec_license` / `spec_license_evidence` | Licence or evidence missing | Cite the official licence and snapshot |
| `spec_provenance` | Provenance missing | Cite DOI/URL, version and object identity |
| `truth_not_measured` | Truth is not independent measured data | Use a laser/structured-light/CT truth |
| `truth_not_independent` | Truth is not declared independent of SfM/MVS | Set `not_sfm_mvs=true` and supply measured truth |
| `truth_missing` / `truth_invalid` / `truth_empty` | Truth mesh absent or unreadable | Stage a readable measured PLY |
| `truth_scale` | Truth is not millimetre-scale | Fix the units or frame |
| `surface_uncertainty_too_high` | Truth accuracy exceeds the gate | Use a better truth or a new protocol |
| `pose_uncertainty_too_high` / `frame_uncertainty_too_high` | Pose/frame uncertainty exceeds 2.5 mm | Recalibrate or use a better reference |
| `too_few_views` | Fewer than the required distinct views | Add real-camera views |
| `duplicate_images` | Repeated image content | Use distinct photographs |
| `image_not_rgb` / `image_unreadable` | Not an ordinary RGB photo | Re-export a readable colour image |
| `frames_mismatch` / `reference_frames_mismatch` | Frame list and images/reference disagree | Rebuild the same-photo list |
| `reference_rotation_not_so3` | Camera rotation is not a proper rotation | Fix the camera-to-world rotation |
| `roots_overlap` | Input and evaluation roots overlap | Use disjoint sibling roots |
| `evaluation_leak` | Truth/camera/mask file in the inference root | Move it to `evaluation/` |
| `azimuth_coverage` / `azimuth_gap` | Views do not surround the object | Add views around the missing arc |
| `near_rotation` | Baseline too small for the rotation | Add parallax; use the RGB-only guard; do not trust the camera report alone |
| `frame_mask_mismatch` / `mask_missing` | Projected truth does not match the masks | Fix the frame transform or masks |
| `frame_unverified` | No masks and no explicit diagnostic allowance | Supply masks or pass `--allow-unverified-frame` |
| `truth_pcd_disagreement` | Mesh and point truth disagree beyond the tolerance | Use one truth source or declare the uncertainty |
| `admission_missing` / `admission_refused` | No valid sealed admission record | Run `dataset_admission.py check` against the current registry |

`--allow-inert` skips only the real admission and the measured-truth
declaration; every structural and geometric check still runs on the fixture.

## Commands

```bat
python tools\capture_intake.py --root D:\ARCMesh\W7-measured-capture-... ^
  --spec capture-spec.json ^
  --registry E:\AI\ARCMesh\tools\benchmark_registry.json ^
  --admission admission\settlement.json ^
  --mask-reference evaluation\reference-cameras-full.json ^
  --masks evaluation\masks_eval ^
  --out evidence\capture-intake-report.json
python -m unittest tests.tools.test_capture_intake -v
```

The admitted Martine package passes with 84/84 views, 0.9718 mask containment
(with identity at 0.1960), 36/36 azimuth bins, a 9.45° maximum gap, 64.8°
median triangulation at the truth centroid, 0.634 mm image-to-GT uncertainty,
0.05 mm scanner accuracy and a 97.11% visible-triangle fraction. The report
still sets `camera_qualification_guard_required = true`; the guard is not run
because no RGB-only align model exists while execution is disabled.

## Limits and next gate

The validator is a pre-flight gate, not a reconstruction result. The future
one-shot must still:

- use the frozen `cpu-native-supervisor-v1` plan and the settled admission
  record;
- evaluate both arms through the frozen camera report and the independent
  measured surface scorer;
- report the observed-truth fraction and never credit unobserved bottom
  geometry;
- run the separate RGB-only `--camera-qualification` guard on the align model;
- keep real execution and GPU disabled until the live supervisor qualification
  and a separate execution-enablement decision exist.
