# Martine measured-capture admission

Status: admission policy and provenance for the measured non-DTU capture
workstream. This page is the stable registry authority; measured validation
evidence lives in the milestone root under `D:/ARCMesh/`.

## Official source and licence

- Dataset: **Martine: Benchmarking Multi-View 3D Surface Reconstruction Across
  Viewpoint Coverage, Resolution, and Lighting**.
- DOI: <https://doi.org/10.7910/DVN/2BEPEH> (Harvard Dataverse, dataset
  `14202619`, version 4 / internal version 785569 at admission time).
- Official code and format documentation:
  <https://github.com/martine-benchmark/martine-dataset>.
- Data licence: **CC BY 4.0** (the repository `LICENSE` states the data and
  documentation are CC BY 4.0; code is MIT). Attribution: Bruneau, Brument,
  Giraud, Sigrist, Jecklin, Fürnstahl, Menze and Calvet, 2026.
- The publisher describes 28 controlled real objects, 84 MVS views on a
  spherical cap (20°–70° elevation), single-light acquisition, undistorted
  pinhole AliceVision cameras in millimetres, and measured ground truth from
  an Artec Spider optical scanner (0.05 mm accuracy) or NAEOTOM Alpha CT.
- Publisher calibration: 0.542 px mean reprojection error on held-out
  checkerboards; contour-ICP image-to-GT alignment 1.22 px mean
  leave-one-out at d1, below 2 px for all 26 GT objects.

## Admitted object

The admitted object is **`martine/surgery_scissors`** (Artec Spider GT; the
publisher lists it as specular and fine-structure, which is a reconstruction
challenge but not an admission defect).

Why this object:

- It is a real, non-DTU, small measured object with 84 distinct real-camera
  views and a measured scanner mesh.
- It is not in any prior ARC Mesh run. The earlier Martine work used `rock`
  (the 64-view calibrated control) and `sneakers` (the input-evidence pair
  refit); those objects, plus `wood`, `hammer_head`, `vase`, `grid`, `spine`,
  `paw_pad` and `plant`, are closed in the registry. `surgery_scissors`
  appears only in the publisher's file listing, never in a local run.
- Its GT tar is the smallest Martine object package, which makes selective
  member extraction possible under the remaining aggregate intake cap.

Closed/unavailable Martine objects:

- `rock`, `wood`, `sneakers`, `hammer_head`, `vase`, `grid`, `spine`,
  `paw_pad`, `plant`: closed development objects already used or selected in
  prior work.
- `coin`, `pillow`: no ground truth is published (images and cameras only).
- Every other Martine object is unknown and refused by the default policy.

## Exact payload plan

The remaining aggregate cap is **536,870,912 bytes**, of which
**461,690,182 bytes** are already retained (quarantined DTU plus the Omni
drum intake and its evaluation metadata). The maximum remaining is
**75,180,730 bytes**.

The admission reserves **60,000,000 bytes** for this object. The planned
upper bound was **41,364,422 bytes**; the measured selective download was
**41,287,788 bytes** (the 76,634-byte difference is tar padding/end blocks,
not member payload):

| Source | Members | Bytes |
|---|---|---:|
| `surgery_scissors_mvs_d8_part0001.tar` | 84 EXR views, masks, `sfm.json` | 9,902,080 |
| `surgery_scissors_gt_part0001.tar` | all GT members except `challenges_raw/fine_structure.ply` | 31,385,708 |
| **Total download** | | **41,287,788** |

The GT member selection is:

- `gt/gt.ply` (14,410,520 bytes): measured Artec Spider surface mesh, mm.
- `gt/gt_pcd.npy` (5,394,632 bytes): evaluation point sampling.
- `gt/gt_pcd_provenance.json` (461 bytes): sampling provenance.
- `gt/eval_cameras.sfm` (345,164 bytes): full-resolution evaluation cameras.
- `gt/masks_eval/*.png` (84 files): evaluation silhouettes.
- `gt/attributes/*.npy` (2 files): visibility count and curvature.
- `gt/challenges/*.npy` (2 files): published property masks.

The 55,977,018-byte `gt/challenges_raw/fine_structure.ply` is deliberately
not downloaded. It is a painted source for a property mask, not the primary
measured surface, and it alone would breach the remaining cap.

The MVS d8 archive is downloaded whole and its publisher MD5
(`04f9fce020cb93aff92552b375d06dc4`) is verified. The GT archive is
range-extracted; its publisher MD5
(`bd56bda1f226d19ac26fcea964dc9a69`) cannot be verified without the full
87,439,360-byte download, so every extracted member is pinned by its tar
header offset/size and its own SHA-256. The derivation and byte accounting are
recorded in the milestone manifest.

## Measured intake result

The selective intake and staging completed without any reconstruction:

- 84/84 real-camera views staged as 8-bit sRGB PNGs (2,377,209 bytes).
- `gt.ply`: 379,290 vertices / 758,372 triangles, bbox
  33.227 × 83.026 × 82.980 mm. `gt_pcd.npy` agrees with the mesh (nearest
  distance median 0.025 mm, p99 0.206 mm, max 0.745 mm).
- Cameras: focal 1389.667892 px, principal (595.313301, 390.586037) px.
  The d8 `sfm.json` and the full-resolution `eval_cameras.sfm` have identical
  centres and rotations and exactly the documented 1/8 focal/principal
  scaling.
- Frame check: projections of the measured truth with `W = diag(1,-1,-1)`
  fall inside 0.9718 of the evaluation silhouettes; identity gives 0.1960.
- Coverage: 36/36 non-empty 10° azimuth bins, maximum gap 9.45°, cap
  deviation 27.7°–69.6°, pairwise baseline 60.2–1350.4 mm, median
  triangulation 64.8° at the truth centroid; adjacent baseline/rotation ratio
  0.665. The near-rotation risk is not present, but the guard remains
  mandatory for future gates.
- Visible measured surface: 97.11% of triangles have all vertices visible in
  at least three views; the full-truth recall ceiling is therefore 0.9711, so
  future scoring must report the observed fraction and must not claim
  unobserved bottom completeness.
- Uncertainty: 0.634 mm image-to-GT estimate, 0.05 mm scanner accuracy,
  comfortably inside a 5 mm gate.
- Retained package intake (unique physical bytes, excluding local tooling):
  **54,054,482 bytes**. Aggregate spent becomes **515,744,664** and remaining
  **21,126,248** of the 512 MiB cap.

## Frame and truth convention

- MVS images: `mvs/d8/images/NNN.exr`, 1196 × 797, 16-bit half EXR, linear.
  They are real single-light photographs, not renders, and are staged as
  ordinary 8-bit sRGB PNGs with a documented transfer function.
- Cameras: `mvs/d8/sfm.json`, AliceVision pinhole, camera-to-world, centre in
  mm, centre of the top-left pixel at (0, 0). The evaluation camera file
  `gt/eval_cameras.sfm` is the same 84 views.
- Truth: `gt/gt.ply` is the measured scanner mesh in mm. It is in the
  `sfm.json` frame up to `W = diag(1, −1, −1)`; the evaluation moves the
  cameras with `C' = W C`, `R_c2w' = W R_c2w`, exactly as the publisher's
  evaluation does. The staged reference cameras and truth are therefore in
  one verified millimetre frame.
- The published `visibility_count.npy` and `excluded.npy`/challenge masks are
  evaluation-only. They are never placed in the inference root.

## Future one-shot admission gates

The package is for a future one-shot native vs CPU qualification. It is not a
reconstruction result and no inference, scoring or GPU run is performed by
the intake milestone.

A future qualification must use the frozen profile and:

1. 84 RGB input views; camera admission requires 84/84 registered, focal
   within 10% of the publisher focal, principal point within 80 px, camera
   centre RMS ≤ 5 mm and rotation p90 ≤ 2° after the one allowed
   camera-centre Sim(3) per arm.
2. A 5 mm surface gate on the measured truth. The frozen plan uses the full
   measured `truth.ply`; because 97.11% of its triangles are visible in at
   least three views, the full-truth recall ceiling is 0.9711. Future scoring
   must report the observed fraction and must not claim unobserved
   bottom/support completeness. An observed-truth subset may be introduced
   only by a new predeclared protocol, never silently. Accuracy is measured
   over the whole reconstructed surface.
3. Both arms must produce a scored row. The native arm must not be credited
   for a missing or failed reference row.
4. The camera-report gate alone is **not sufficient**. A near-pure-rotation
   capture can pass the centre/rotation report because the reference is
   equally degenerate. The separate existing RGB-only
   `--camera-qualification` / `--camera-qualification-guard` check must run on
   the RGB-only align model before any camera admission is trusted. This is a
   mandatory flag in the frozen plan.
5. No gate, threshold, view, crop or profile change is permitted from the
   qualification outcome. A failed qualification closes the object.

## No-payload rule

No payload is admitted if identity, provenance, licence, byte size or the
remaining budget cannot be verified. A refusal is a valid milestone outcome
and must be recorded as a decisive blocker, not worked around by lowering a
gate.
