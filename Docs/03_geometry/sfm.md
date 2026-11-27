# Structure from Motion: strong baseline and native redesign

Reference: [COLMAP tutorial](https://colmap.github.io/tutorial.html), [FAQ](https://colmap.github.io/faq.html), [CLI](https://colmap.github.io/cli.html), [Ceres Solver](http://ceres-solver.org/). Native GPU dense stereo is not assumed to be available in COLMAP on Arc; use its sparse CPU pipeline as an independent benchmark and bootstrap only. Current docs mention CUDA/HIP for relevant GPU paths. Exact CLI flags depend on pinned release.

## Baseline first

For a pinned recent CPU-capable COLMAP build, inspect `colmap feature_extractor -h`, `exhaustive_matcher -h`, `mapper -h` in the installed environment. Example intended sequence:

```text
colmap feature_extractor --database_path scene.db --image_path images --FeatureExtraction.use_gpu 0
colmap exhaustive_matcher --database_path scene.db --FeatureMatching.use_gpu 0
colmap mapper --database_path scene.db --image_path images --output_path sparse
```

Older builds may use `SiftExtraction`/`SiftMatching`; use local help. Prefer CPU SIFT and CPU matching, no imported learned feature model. Read calibrated sparse model with documented format or export text. Preserve original image ID/name mapping and camera model. Verify camera reprojection in our implementation. Treat the independent reference as a permanent regression baseline.

## Native sparse system

1. GPU pyramids and Difference of Gaussians / Hessian response, keypoint detection, subpixel and scale refinement, orientation and normalized descriptors; deterministic spatial quotas prevent crowded textured regions dominating. CPU SIFT/OpenCV is the first reference. Learn a descriptor head later (see [matching](../04_learning/matching_network.md)).
2. Retrieval: initial global bag-of-visual-words from local descriptors (vocabulary built locally), EXIF/time hints when available, optional coarse image signatures. For small collections test exhaustive pairs. For large N use candidate graph with temporal/sequence neighbors if ordered, global retrieval, adaptive expansion, graph components and loop closure. Avoid all-pairs O(N²) by default but permit exhaustive for hard small sets.
3. GPU exact descriptor similarity using normalized dot products or L2, XMX tiled GEMM and streaming top-k (never full pair matrix). Ratio test, mutual nearest, spatial filtering; ensure close ties and repeated textures are handled. For 8k keypoints per image, dense pair scores are 64M; store only top candidates.
4. Geometric verification: RANSAC/LO-RANSAC or MAGSAC-like robust estimation for F/E/H using appropriate normalized coordinates; CPU minimal solvers first, GPU hypothesis scoring in batches. Cheirality and triangulation angle; compare homography against epipolar fit, avoid degenerate initial pairs. For uncalibrated cameras use F and estimate intrinsics with priors where feasible.
5. Track building with union-find, enforce at most one observation per image in track; conflicting merges must be resolved by geometry and descriptor evidence, not arbitrary order. Triangulate robustly with uncertainty, reject short baseline and high residual; keep track histories for diagnostics.
6. Register views via PnP RANSAC, local BA, new triangulation, global BA when stable. Try alternative seeds/components and adaptive pair expansion. Explore global rotation/translation averaging and incremental/global hybrid for large unordered sets; compare registration rates and drift. Do not merge unrelated components without robust constraints.

## BA and numerical implementation

Minimize `Σ ρ(||π(K,R,t,X)-u||² / σ²)` with robust Huber/Cauchy loss, optional focal/distortion priors and fixed similarity gauge. Use CPU Ceres Schur solver, double precision, manifold rotations, appropriate parameter blocks. Optimize intrinsics progressively: pose/points first, focal then distortion with evidence. Prune outliers and re-triangulate, don't simply tighten robust loss until bad observations disappear. Report pre/post residual distributions and per-camera registration. A low BA reprojection error does not guarantee scale, correct repeated pattern match, or accurate dense geometry.

Ambitious GPU BA: block-sparse Jacobian/residual computation on vector engines, accumulate normal equation blocks with sorted reductions, Schur complement and preconditioned CG; CPU FP64 solves remain reference. Arc lacks a reason to force all sparse FP64 into GPU. Evaluate mixed precision iterative refinement and conditioned solve against reference; hold out scenes with poor conditioning. GPU acceleration must not change accepted registration rate or pose accuracy beyond fixed tolerance.

## Contracts

Input `ImageManifest` and feature cache; output `CameraSet`, `TrackGraph`, verified pair graph, `SfMQuality`. Each edge includes inlier count, spatial distribution, baseline/degeneracy, covariance proxy and provenance. Cache by image hashes and algorithm parameters. Validate deterministic tiny synthetic scenes, zero-baseline/planar scenes, loop closure, mixed intrinsics, repeated windows, turntable masks, wrong EXIF. Compare with reference on same images and compute reprojection errors in original pixel units.
