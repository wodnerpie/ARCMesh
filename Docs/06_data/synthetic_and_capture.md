# Procedural test scenes and independent physical ground truth

Ground-truth 3D is not required for training, but it is indispensable for proving geometric accuracy beyond image consistency. Build cheap known-geometry validation independently of the strict RGB training path.

## Analytic C++ generator

Implement simple ray tracer/reference rasterizer for planes, tilted planes, spheres, boxes, cylinders, torus, steps, thin rods/plates and multi-object occlusion. Use CPU FP64 reference and GPU ray tracer as performance alternative; generate camera poses with known intrinsics/distortion, RGB via procedural textures, exact camera-z depth, normals, masks, mesh and pose truth. Textures: checkerboard, random band-limited patterns, repeated stripes, low-texture, varying albedo and lighting; avoid all benchmarks sharing same patterns. Use deterministic seeds, versioned scene generator and explicit coordinate conventions. Test lens distortion, exposure, noise, blur, occlusion, specular surfaces and moving distractors separately.

Generate images from known geometry but store truth in eval-only path. Use analytic formulas (sphere-ray, plane intersections) independent of reconstruction code, so a bug shared by generator and engine cannot pass tests. Use reference CPU projection rather than production warp in test generation. For more complex shapes optional Blender-generated scenes as independent development tool, not a production dependency; if strict all-C++ tools required, implement own procedural generator and use Embree for rays. [Embree](https://github.com/RenderKit/embree) supports CPU and Intel GPU APIs. Reserve procedural seeds/shapes not seen by training/tuning.

## Challenge matrix

| Scene | Failure stressed | Expected check |
|---|---|---|
| textured slanted plane | projective warp/depth conventions | depth RMSE, normal angle |
| textured sphere | curvature and extraction | radius/surface error, closed topology |
| thin rods and plates | resolution, topology and fusion | feature recall and thickness error |
| repeated window/grid | ambiguous correspondence | reject wrong registration or report ambiguity |
| low texture object | underconstrained matching | calibrated uncertainty, no invented geometry |
| glossy/transparent | violated photo model | failure flagged, no claim of exact surface |
| occlusion/moving foreground | visibility and static assumption | no ghost surfaces; report unsupported regions |
| mixed camera models | calibration correctness | pose/intrinsic error |
| sparse/zero baseline | identifiability | expected failure/scale ambiguity |

## Real physical checks

Capture matte objects with known dimensions from caliper/ruler, simple machined shapes, 3D-printed calibration artifacts (verify real printed dimensions; CAD is not perfect physical ground truth). Scale bars/AprilTag boards or known camera rig baseline can provide metric scale; avoid labels leaking into strict training. Compare measured distances, known planes, straightness, hole dimensions and surface deviations with measurement uncertainty. For stronger validation use independent high-quality scan or public benchmark LiDAR/structured light with provided masks; account for registration and scanner uncertainty. Photograph additional views separately for texture/novel view validation; do not train or optimize on them. A perfect-looking texture is not a measurement.

## Optional synthetic supervised track

If later explicitly allowed, train on procedurally rendered images/depth from scratch on the same A770 (still local, but no longer strict photos-only). Compare to strict track and report domain gap, source supervision and compute. Do not quietly include synthetic target depth in the default training configuration. Synthetic geometry is always permitted for unit and evaluation tests without influencing production gradients.
