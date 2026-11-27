# Camera geometry and coordinate conventions

A reconstruction engine cannot learn around inconsistent camera mathematics. Treat this document as a global contract; validate before any neural training. References: [COLMAP camera models](https://colmap.github.io/cameras.html), [Ceres nonlinear least squares](http://ceres-solver.org/nnls_tutorial.html), Hartley & Zisserman, *Multiple View Geometry*.

## Coordinate frames

Use right-handed internal world coordinates and OpenCV-style camera coordinates (x right, y down, z forward). A camera stores **world-to-camera** rotation R and translation t. `Xc = R Xw + t`; center `C = -Rᵀt`. For ideal pinhole camera, `u = fx Xc.x/Xc.z + cx`, `v = fy Xc.y/Xc.z + cy`; require positive z. Depth D is camera-z, not Euclidean ray length. `Xw = Rᵀ(D K^-1 [u,v,1]ᵀ - t)`. If a normalized ray direction is used for surface rendering, convert camera-z depth to ray distance consistently. Pixel centers are integer coordinates in our API; align-corners and half-pixel conventions in samplers are explicit. For resizing with half-pixel convention, `c' = s(c+0.5)-0.5`, `f'=sf`; crop offset subtracts from principal point. Never mix a texture sampler's normalized UV with pixel centers without conversion.

Global reconstruction from monocular RGB is determined only up to a similarity transform under normal conditions. Use a fixed gauge (one camera pose and a scale anchor), normalize scenes into a bounded local coordinate frame and persist `T_world_local` in double precision. Metric scale only if known calibrated baseline, measured length or other explicit external constraint; EXIF focal length is not metric scene scale. Apply global similarity once during export and state units; glTF expects meters if metric, otherwise disclose arbitrary units. Convert coordinates and winding explicitly for consumers.

## Intrinsics and distortion

Start with pinhole and radial-tangential distortion. In normalized coordinates `r²=x²+y²`; radial term `1+k1 r²+k2 r⁴+k3 r⁶`; tangential terms `2p1 xy+p2(r²+2x²)` and `p1(r²+2y²)+2p2 xy`. Add simple radial and fisheye models only with tested projection/inversion. Keep original calibration and rectified-image mappings; undistortion must not resample originals repeatedly. Group by physical device/lens/focal and resolution; do not tie zoomed lenses incorrectly. EXIF prior can be weak or wrong after crops. Correct orientation metadata before computing K. Treat rolling shutter as an explicit model only after evidence; otherwise reject motion-blurred frames or report residual patterns.

## View transforms

For a reference pixel p and inverse depth ρ: `X_r=K_r^-1 p / ρ`, `X_s=R_s R_rᵀ (X_r - t_r)+t_s`, `p_s = π_s(X_s)`. Reject invalid z, out-of-bounds, masks and occlusion. Use camera model projection for unrectified images. Rectified images simplify training and kernel fusion. For a plane `nᵀ X_r=d`, plane-induced homography `H=K_s(R_sr + t_sr nᵀ/d)K_r^-1` with this sign convention. Unit-test against explicit projection; most formula sign bugs come from a different plane definition.

For geometry uncertainty, disparity in rectified stereo approximately `d=fB/Z`; `σ_Z≈Z² σ_d/(fB)`. Distant surfaces or tiny baselines are poorly constrained. Use this in depth search range, fusion weights and confidence instead of constant thresholds. Triangulation angle should be reported, not just reprojection error. Pure rotation, planar homography degeneracies, repeated patterns, insufficient parallax, unobservable focal length and rolling-shutter motion cause valid-looking but wrong solutions.

## T011 camera and pose implementation

`src/geometry` now implements the double-precision contract; `src/gpu/camera.cpp` is the first float SYCL consumer.

- **Rigid transforms and SE(3).** `Rigid3` stores world-to-camera `R, t`; `apply`, `applyInverse`, `compose`, `inverse` and `center` follow `Xc = R Xw + t` and `C = -Rᵀt`. Twists use `[omega, upsilon]`. `se3Exp`/`se3Log` and `so3Exp`/`so3Log` use closed-form formulas with series expansions near zero and a symmetric-part axis recovery near π. `perturbLeft` is `exp(delta) * T` (camera-frame delta); `perturbRight` is `T * exp(delta)` (parent-frame delta). Jacobians in this milestone use the left convention.
- **Camera models.** `Pinhole` and `RadialTangential` (Brown-Conrady `k1,k2,p1,p2,k3`) are supported. Projection computes normalized coordinates, applies distortion, then `K`; it requires finite values and camera-space `z > 1e-6` but does not clip to image bounds. `inImage` uses the inclusive integer-center extent `[0,width-1]×[0,height-1]`. Unprojection removes distortion with a damped Newton solve (20 iterations, residual and determinant rejection), multiplies by camera-z depth, then applies `Rᵀ` and `-t`.
- **Jacobians.** `projectionJacobianCamera` is the analytic 2×3 derivative including distortion. `projectionJacobianWorld` multiplies by `R`. `projectionJacobianPoseLeft` is the 2×6 derivative for `exp(delta) * T`; it composes the camera-space derivative with `[-[Xc]×, I]`. Tests compare every column with central differences, including a pose near π.
- **Image-coordinate transforms.** `scaledIntrinsics` implements the half-pixel convention `c' = s(c+0.5)-0.5`, `f'=sf`; `croppedIntrinsics` subtracts the crop origin from the principal point. Projection of the same camera ray maps to the expected resized pixel.
- **Synthetic scenes.** `makeTwoCameraPlaneScene` and `makeTwoCameraSphereScene` place camera 0 at the origin and camera 1 at `+baseline` on X, both looking down `+Z`. The generator computes its own pinhole projections rather than calling `project()`. The plane is fronto-parallel; the sphere marks a point visible only when its radial normal faces that camera. Tests check generated pixels/depths, image validity and unprojection back to the exact 3D point.
- **GPU path.** `arcmesh_gpu` exposes batched float `projectPoints` and `unprojectPixels` over the shared `DeviceContext`. Projection applies the full world-to-camera pose, distortion and validity check on device. Unprojection runs the Newton distortion inversion and `Rᵀ` transform in float. The A770 test compares every result with the FP64 CPU path: valid flags must match, valid pixels stay within 0.02 px, camera depth within 1e-4, and unprojected world points within 1e-4 scene units. It covers pinhole, distorted, plane, sphere, invalid-depth, empty and odd batch cases.

Randomized CPU tests use a fixed seed over 120 poses/models, including rotations near zero and π, then require project→unproject roundtrips within 1e-8. A similarity test scales world points and camera translation together and checks identical pixels with camera depth scaled by the same factor.

Limits: no fisheye, rolling shutter, triangulation or bundle adjustment yet; `so3Log` near π is reconstructed to about 1e-7 in the current tests. T012 imports COLMAP text models and verifies reprojection parity; T013 adds the CPU scalar plane sweep with camera-z/inverse-depth conventions (see [dense stereo](dense_stereo.md#t013-cpu-scalar-plane-sweep)); triangulation and BA remain open.

## Required tests

- Project and unproject synthetic points across random camera poses and all supported distortion models; FP64 reference, float GPU tolerance set from normalized scene scale.
- Roundtrip EXIF orientation, resized/cropped images, corner pixels and half-pixel behavior. Test odd resolutions.
- Analytic projection Jacobians vs central difference, including SE(3) update convention; rotations near zero and near π.
- Known two-camera baseline triangulation, negative depth, zero baseline, near parallel rays, focal ambiguity.
- Similarity transform equivariance: multiply all scene coordinates by scale, transform poses, and verify identical projected points and correct depth change.
- CPU/GPU agreement and COLMAP model import/export roundtrip. Check quaternion component order and distortion model; reject unsupported models rather than reinterpret silently.
