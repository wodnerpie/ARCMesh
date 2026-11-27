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

## T012 COLMAP text model import

`src/colmap` imports the classic three-file COLMAP text model (`cameras.txt`, `images.txt`, `points3D.txt`) without a COLMAP or GPU dependency. `arcmesh colmap --model DIRECTORY [--images DIRECTORY] [--json]` prints a camera/track/reprojection diagnostic. No learned features or imported weights are involved.

- **Camera models.** `SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL` and `OPENCV` map to the T011 pinhole/radial-tangential intrinsics. `FULL_OPENCV`, fisheye, FOV, division, EUCM, skewed-pinhole and other unsupported models are rejected explicitly rather than reinterpreted. COLMAP stores the principal point in a corner-based convention where the top-left pixel center is `(0.5, 0.5)`; import subtracts `0.5` from `cx`/`cy` and from every 2D observation to match ARC Mesh's integer pixel-center convention.
- **Poses and tracks.** Images use Hamilton quaternions `(QW, QX, QY, QZ)` and translations for world-to-camera `Xc = R Xw + t`. The importer validates quaternion norm, finite values, positive IDs, duplicate cameras/images/points, camera references, track indices and bidirectional observation/track agreement. Image names must be relative and must not contain `..`. Tracks may contain more than one observation from the same image; COLMAP's south-building model does, so the importer preserves them and reports the count.
- **Diagnostics.** `diagnoseColmapModel` projects every 3D point into every track observation with the imported pose/intrinsics and reports mean, median, p95 and max reprojection error, plus the difference from COLMAP's stored per-point mean error. With `--images`, it probes each file through WIC, normalizes EXIF orientation, and compares dimensions with the camera record.
- **Real-data check.** The public COLMAP south-building model (128 images, one `SIMPLE_RADIAL` camera, 61,514 points) was imported from a local subset of 5 actual JPEGs; the [recorded diagnostic](../../benchmarks/colmap/t012-south-building.json) keeps the counts and error statistics. It had 1,420,660 stored keypoints, 326,515 associated track observations, and 1,875 duplicate-image track entries. Reprojection error was mean 0.5236 px, median 0.4219 px, p95 1.3089 px and max 3.9877 px. The difference from COLMAP's stored point errors was 0.0018 px mean, 0.0047 px p95 and 1.6638 px max; the max is an outlier likely caused by exported coordinate precision at a few far points. All 5 available images probed successfully and matched 3072x2304 camera dimensions; the other 123 files were intentionally not downloaded. The images are not committed (`data/` is git-ignored); attribution is to the COLMAP example dataset and the HuggingFace testing mirror used to obtain it.
- **Limits.** Text models only; binary models are rejected with an export instruction. `rigs.txt`/`frames.txt` and multi-sensor rigs are ignored/not modeled. There is no COLMAP feature extraction, matching, mapping or BA invocation yet; T012 imports an existing reconstruction and establishes the independent reprojection baseline. T013 will consume the imported cameras/points for multi-view depth.

## BA and numerical implementation

Minimize `Σ ρ(||π(K,R,t,X)-u||² / σ²)` with robust Huber/Cauchy loss, optional focal/distortion priors and fixed similarity gauge. Use CPU Ceres Schur solver, double precision, manifold rotations, appropriate parameter blocks. Optimize intrinsics progressively: pose/points first, focal then distortion with evidence. Prune outliers and re-triangulate, don't simply tighten robust loss until bad observations disappear. Report pre/post residual distributions and per-camera registration. A low BA reprojection error does not guarantee scale, correct repeated pattern match, or accurate dense geometry.

Ambitious GPU BA: block-sparse Jacobian/residual computation on vector engines, accumulate normal equation blocks with sorted reductions, Schur complement and preconditioned CG; CPU FP64 solves remain reference. Arc lacks a reason to force all sparse FP64 into GPU. Evaluate mixed precision iterative refinement and conditioned solve against reference; hold out scenes with poor conditioning. GPU acceleration must not change accepted registration rate or pose accuracy beyond fixed tolerance.

## Contracts

Input `ImageManifest` and feature cache; output `CameraSet`, `TrackGraph`, verified pair graph, `SfMQuality`. Each edge includes inlier count, spatial distribution, baseline/degeneracy, covariance proxy and provenance. Cache by image hashes and algorithm parameters. Validate deterministic tiny synthetic scenes, zero-baseline/planar scenes, loop closure, mixed intrinsics, repeated windows, turntable masks, wrong EXIF. Compare with reference on same images and compute reprojection errors in original pixel units.
