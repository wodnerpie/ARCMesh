# RGB-only CPU camera initialisation: staged SIMPLE_PINHOLE

Status: the CPU COLMAP camera-initialisation candidate is qualified on fresh
measured-like positives (24/24, unchanged camera gates), but the additional
full-successor acceptance was **not** met on the disjoint evaluation: the
independent dense surface F@5 was below the predeclared floor and the CPU
capture screen abstained on the positive control. No release, real-capture or
GPU claim is made. The historical W16 profile, pins, readers and GPU/native
construction are unchanged.

## What was reproduced

The historical CPU comparator profile uses `--ImageReader.camera_model OPENCV`
with no camera parameters and default mapper refinement. On a fresh
measured-like control (24 views, 512x512, 360-degree orbit, 10 +/- 5 degree
elevation, rich texture, no support, true focal 420 px, no EXIF or camera
parameters supplied), the exact historical five-command CPU align produced:

- largest model: 2/24 images, 232 points;
- raw mapper camera: `OPENCV 512 512 678.5885 343.1215 256 256 -2.1403
  46.2831 -0.1629 -0.8648`;
- image undistortion cropped/rescaled the model to `PINHOLE 102 217` or
  `PINHOLE 159 241` depending on the seed;
- camera report: focal error 61.57-101.43%, principal-point error
  222.51-252.55 px, centre/rotation not finite.

This reproduces the W16 administrative signature (2/24 and a principal-point
error of about 225 px) without reading W16 mapper logs, photos, cameras, truth,
model or a rescore. The same images and matches are sufficient: forcing a fixed
SIMPLE_PINHOLE camera at the true focal in the mapper registers 24/24.

The failure is not a track/overlap shortage. It is an unconstrained
camera-model initialisation/refinement failure on this geometry:

| Mapper camera contract | Registered | Outcome |
|---|---:|---|
| Historical OPENCV, default refinement | 2/24 | distortion/focal over-fit; unusable camera |
| OPENCV, `ba_refine_extra_params 0` | 24/24 | camera gate passes, but `image_undistorter` keeps OPENCV and installed OpenMVS InterfaceCOLMAP refuses it (`no valid cameras (make sure they are in PINHOLE model)`) |
| PINHOLE, separate fx/fy refined | 24/24 on some controls | can diverge (one 360-degree audit: fx 401.15 / fy 3687.63, 778% max focal error) |
| SIMPLE_PINHOLE, one focal refined | 24/24 | stable (5/5 repeats on two controls), OpenMVS-compatible |

## Change

New plan-only normal-entry profile:
`tools/benchmark_profiles/cpu-rgb-init-staged-24-real-release-v1.json`.

Only the CPU align camera contract changes:

- `--ImageReader.camera_model OPENCV` -> `SIMPLE_PINHOLE`;
- mapper adds `--Mapper.ba_refine_focal_length 1`,
  `--Mapper.ba_refine_principal_point 0`,
  `--Mapper.ba_refine_extra_params 0`.

No focal value, principal point, distortion, EXIF prior, initial image id,
threshold, seed, frame, camera gate or truth value is supplied. The camera
gates remain 24/24, 10% focal, 80 px principal point, 5 mm centre RMS and
2 degree rotation p90. The dense/native commands, pinned tools, timeouts,
supervisor contract and surface gates are unchanged from the historical
profile.

## Fresh evaluation results

Frozen seed set `rgb-init-staged-eval-v1` (measured 20270104, ordinary
20270105) generated after the freeze; one run per control.

| Control | Registered | Focal | Principal | Centre RMS | Rot p90 | Dense | F@5 | Acc p90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `measured-clear` | 24/24 | 2.8606% | 0 px | 2.6857 mm | 0.7802 deg | 7,049 v / 14,094 t | 0.7743 | 8.0665 mm |
| `ordinary-rich` | 24/24 | 2.4411% | 0 px | 1.2667 mm | 0.7430 deg | 22,596 v / 45,137 t | 0.7862 | 2.6328 mm |
| `measured-ambiguous` | 10/24 | 11.7265% | 0 px | 3.9194 mm | 2.0777 deg | not run | n/a | n/a |

The CPU camera-initialisation goal is met on both positives: 24/24 and every
unchanged camera gate passes. The full-successor surface floor (F@5 >= 0.85)
is not met: recall is limited by dense completeness (0.713 and 0.648), while
precision is 0.847 and 1.000. This is a dense-coverage limitation of the
object-only truth check, not a camera-registration failure. The floor is not
lowered and no rescue run was made.

The negative is genuinely ambiguous: 10/24 and a 11.73% focal error, held as
`negative_held`; the CPU capture screen abstains (`inconclusive`, confidence
0.84). The evaluation positive's screen also abstains (confidence 0.04), while
the development positive was `matchable`; therefore the successor preflight
would refuse this particular positive even though the CPU mapper registers it
24/24. This is a screen-vs-mapper false abstention on the control, not a
relaxation request; no screen tuning was performed.

The same-image historical OPENCV control on the evaluation positive remained
at 2/24 (focal error 101.43%, principal 252.55 px, crop 102x217), so the
staged profile is what moves the camera initialisation, not a changed image
set.

## Successor and historical preservation

- `next-capture-rehearsal-final` (fresh disposable control) passed with the
  successor stage order `cpu_align -> camera_cpu -> native_align ->
  camera_native -> cpu_dense -> native_dense -> comparison -> preserve ->
  blender`; report `4bf53bf082dd229ee901d88bc75b0e2b2ec77ec1c8af6c3594c6214d308963c4`.
- The staged profile passes the successor profile contract
  (`tests/tools/test_cpu_rgb_init_profile.py`), including the fixed gates,
  native guard, `--max-images 24`, geometry-only dense and canonical
  supervisor policy.
- The historical W16 profile remains byte-identical
  (`8fb385b0a513d4d87efe37c3613cabbae5f750a986e90b5ff7dc69452fdd2c68`) and
  still uses OPENCV. The historical readers, pins and GPU/native commands are
  unchanged.
- `dress-rehearsal-final` passed 112 checks with zero GPU workloads.

## Reusable tooling

```bat
python tools\measured_like_control.py generate --root <fresh> ^
  --seed-set development --profile tools\benchmark_profiles\cpu-rgb-init-staged-24-real-release-v1.json
python tools\cpu_measured_control.py --control <fresh>\measured-clear ^
  --root <fresh>\measured-clear\run-1
python tools\cpu_measured_control.py --control <fresh>\measured-ambiguous ^
  --root <fresh>\measured-ambiguous\run-1
```

`cpu_measured_control.py` is a synthetic controlled-positive/negative entry,
not the real workflow. It verifies the inference/evaluation split, runs only
the fixed CPU stages, applies the unchanged camera gates, writes a gate after
camera admission, and runs dense plus the independent scorer only for a
positive. A negative that passes the camera gate is reported as a failed
negative, never as a success.

## Limits

- Controls are synthetic measured-like RGB controls in millimetres; they are
  not real, held-out or release evidence.
- The support-plane variant passes camera admission but the current dense
  comparator reconstructs the support as well as the object, so the
  object-only truth score falls. The formal positive is support-free; support
  masking/object cropping is out of scope and is not used to weaken a score.
- The full-successor surface floor and the screen abstention are reported as
  measured failures, not tuned away. No W16 retry is requested.
- No GPU workload, network, install, delete, commit or push was performed.
