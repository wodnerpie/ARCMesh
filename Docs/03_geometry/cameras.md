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

## Required tests

- Project and unproject synthetic points across random camera poses and all supported distortion models; FP64 reference, float GPU tolerance set from normalized scene scale.
- Roundtrip EXIF orientation, resized/cropped images, corner pixels and half-pixel behavior. Test odd resolutions.
- Analytic projection Jacobians vs central difference, including SE(3) update convention; rotations near zero and near π.
- Known two-camera baseline triangulation, negative depth, zero baseline, near parallel rays, focal ambiguity.
- Similarity transform equivariance: multiply all scene coordinates by scale, transform poses, and verify identical projected points and correct depth change.
- CPU/GPU agreement and COLMAP model import/export roundtrip. Check quaternion component order and distortion model; reject unsupported models rather than reinterpret silently.
