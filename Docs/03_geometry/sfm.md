# Structure from Motion: strong baseline and native redesign

Reference: [COLMAP tutorial](https://colmap.github.io/tutorial.html), [FAQ](https://colmap.github.io/faq.html), [CLI](https://colmap.github.io/cli.html), [Ceres Solver](http://ceres-solver.org/). Exact CLI flags depend on the pinned release.

The COLMAP FAQ section [available functionality without GPU/CUDA](https://colmap.github.io/faq.html#available-functionality-without-gpu-cuda) documents that sparse registration — feature extraction, matching and mapping — runs on the CPU, so a Windows machine with an Arc GPU and no CUDA can run the sparse pipeline. Do not repeat the claim that COLMAP cannot run on an Arc-equipped PC. What remains true is narrower: stock COLMAP dense MVS relies on CUDA or HIP depending on the build, with no verified native Arc path, so it is not ARC Mesh's compute path; COLMAP is imported for baselines and independent comparison rather than used as the production pose source, and no upstream poses are required.

**Native photos-only alignment is a first-release requirement**, independent of the paused T034 renderer (see [requirements](../00_overview/requirements.md#first-release-requirements-and-candidates) and the [release workstreams](../09_roadmap/milestones.md#first-release-object-reconstruction-workstreams)). The product accepts unordered object photographs and must produce its own poses. Feature detection, descriptor matching, candidate scoring and geometric verification are the parts to accelerate on the A770; the bundle-adjustment solve keeps an FP64 sparse CPU reference unless measurement shows a GPU solve is better at equal convergence, and any CPU stage left in the production path is justified explicitly rather than by habit.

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

## W1 native alignment checkpoint: bounded outcome (descriptor experiment closed)

The descriptor variants probed on the 12 RGB-only dev frames (`runs/w1-supervisor-uj8j2uff/original-names`, CPU, exhaustive 66 pairs) did not improve the release outcome, so the last experimental descriptor block in `src/sfm/features.cpp` was restored to the v0 baseline: the dominant-orientation histogram collects local peaks >= `orientationPeakRatio` of the global peak in ascending bin order, the first nonzero normalized descriptor wins, and the descriptor is a 16x16 fixed rotated window with nearest-bin spatial accumulation and the fmod angle wrap kept. The earlier orientation wrapping fix, the zero-sigma blur guard, the exact descriptor-row fix, the Lowe distance-ratio change and all verification fixes are preserved; nothing else was reverted.

Independent measured results, same CPU, same 12 RGB-only dev frames (`runs/w1-supervisor-uj8j2uff/probe-sift-desc-{v0-baseline,v1,v2}-cpu-original-names.log`):

| variant | cameras registered | pairs verified | raw matches | points | seed support |
|---|---|---|---|---|---|
| v0 baseline | 2/12 | 1/66 | 6459 | 105 | frame-025/frame-027, 105 usable |
| v1 | 0/12 | 0/66 | 7045 | 0 | none |
| v2 | 2/12 | 1/66 | 6845 | 35 | frame-025/frame-029, 35 usable (lost the v0 seed) |

The restored build reproduces the stored v0 counts exactly (`runs/w1-supervisor-uj8j2uff/probe-sift-desc-v0-restored-cpu-original-names.log`): 2/12 registered, 1/66 pairs verified, 6459 raw matches, 105 points, mean reprojection 0.468966 px, `RUN_EXIT_1` with `"failure":"partial registration: 2 of 12 images"` and no model export. The real-run baseline fails 2/12 with no export; both candidates also fail. This checkpoint is not a W1 pass.

Honest scope of the evidence: the synthetic `arcmesh_sfm` test uses known correspondences and separately exercises RGB extraction (rendered blob views through the real extractor); A770 matching parity was verified previously, but there is no integrated A770 alignment speedup — every run above is `--device cpu`. The supervisor independently queried the prior 72-frame CPU COLMAP DB comparison read-only: all 12 views registered, with 52–203 verified correspondences on each of 11 neighboring subset pairs. That pipeline had 72 images and different pair selection/settings, so it is not a like-for-like release benchmark and it was not used as solver input.

Next useful engineering experiment: use trusted SIFT reference correspondences as evaluation only at the native verifier seam, and separate descriptor vs calibration geometry causes before larger changes.

Checkpoint commands (Windows, foreground, from `E:\AI\ARCMesh`; helpers `build\w1-restore-build.cmd`, `build\w1-restore-test.cmd`, `build\w1-restore-smoke.cmd`):

```text
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "C:\Program Files (x86)\Intel\oneAPI\2026.1\oneapi-vars.bat"
cmake --build build\windows-relwithdebinfo --target arcmesh_sfm_tests --target arcmesh
ctest --test-dir build\windows-relwithdebinfo -R "sfm|image" --output-on-failure
build\windows-relwithdebinfo\arcmesh.exe align --images runs\w1-supervisor-uj8j2uff\original-names --output runs\w1-supervisor-uj8j2uff\probe-sift-desc-v0-restored-cpu-original-names --device cpu --json
```

Observed markers: `BUILD_EXIT_0`; ctest 3/3 passed (`arcmesh_image`, `arcmesh_image_cli`, `arcmesh_sfm` 5.40 s), `CTEST_EXIT_0`; smoke `RUN_EXIT_1` with the v0 JSON fields above. Limits: 12 RGB-only dev frames, CPU device only, `--max-images` bounded to 2..64, exhaustive pairs (66 for 12 images), verification requires 24 inliers per pair, partial registration publishes no model; no GPU jobs were run for this checkpoint.

## W1 follow-up session (2026-11-30, Vibe ACP): matched ablation and bounded corrections

An offline matched ablation separated the three candidate loss locations on the same 12
birdhouse dev frames, using trusted SIFT correspondences exported from the independent
72-frame CPU reference DB as **evaluation only** (`runs/w1-own-trusted-sift-fixture.bin`,
fixture hash in `runs/w1-own-fixture-hashes.txt`; tooling `tools/sfm_ablation.cpp`,
`tools/sfm_score.cpp`, both EXCLUDE_FROM_ALL diagnostics; production `align` never sees
reference data — the only production hook is the documented `AlignOptions::injectedMatches`
eval seam, which `arcmesh align` never sets):

- **Two-view verification is sound.** `verifyPair` on trusted inlier matches recovers
  relative poses at ~0.5 deg rotation / ~3 deg translation-direction error against the
  reference relative pose at the true focal (factor ~0.804 for these 676x1200 frames).
  (`runs/w1-own-ablation-verify.json`)
- **Extraction/matching is the dominant bottleneck.** The native extractor+matcher reaches
  only ~2-8% precision and ~10% recall against trusted 3D-id gold correspondences
  (6459-8661 raw matches over 66 pairs, of which ~60-210 correct), so RANSAC rarely reaches
  the 24-inlier verification bar (at the true focal only 2/66 pairs verify).
  (`runs/w1-own-ablation-match*.json`, `...-descdiag*.json`)
- **Focal self-calibration and the graph leg are secondary but real.** With trusted matches
  injected, the old candidate probe picked 0.9 vs true 0.804 and PnP then stalled at 3/12
  (a 12% focal error breaks PnP at the 3 px threshold); with trusted SIFT descriptors
  through the native matcher, 10/66 pairs verify but registration still stalls at 2-3/12.

Bounded corrections landed (all CPU-native, no new dependencies, baseline preserved in git
history and in `runs/w1-supervisor-uj8j2uff/`):

1. `src/sfm/features.cpp`: fixed the Gaussian pyramid (per-octave base sigma 0.5 in octave
   pixels, next octave downsampled from the sigma=1.0 layer — previously the base sigma
   grew as 0.5*2^o in octave pixels, over-blurring each octave by 2^o and inflating
   keypoint scales); added the classical 3D subpixel/subscale DoG refinement; the dominant
   orientation is now the global histogram maximum with parabolic interpolation (Lowe)
   instead of the first >=0.8 local peak in bin order; descriptor window scaled to the
   keypoint scale (half-width 8*sigma) with Lowe's weight (sigma = half window); orientation
   histogram weight sigma = 1.5*scale.
2. `src/sfm/matching.cpp`: the Lowe ratio test now runs in both directions, so
   `matchImagePair(a,b)` and `(b,a)` are identical — raw matches are bit-identical under
   renaming/reordering (3845 == 3845 on the dev set).
3. `src/sfm/incremental.cpp`: the focal probe now uses the pairs with the most raw matches
   (not the first K in loop order). On the dev set it now selects 0.8 (true 0.804).
4. `src/sfm/two_view.{h,cpp}`: split into a focal-free `estimateFundamentalRansac` +
   `verifyPairWithFundamental` (verifyPair semantics unchanged) and added
   `estimateSharedFocalFromFundamental` (essential equal-singular-value constraint). Measured
   worse than the candidate probe on real data (median factor 1.30 vs true 0.80), so the
   driver keeps the probe; the F-based estimator remains available as a seam.
5. `src/sfm/incremental.{h,cpp}`: `AlignOptions::injectedMatches` offline eval seam
   (production never sets it).

Measured results after the corrections (CPU, `--device cpu`): birdhouse dev set
2/12 registered, 2/66 pairs verified, 3845 raw matches, 82 points, focal 0.8, mean
reprojection 0.367 px, `RUN_EXIT_1` "partial registration: 2 of 12 images", no model
published (below the 0.5 fraction gate) — `runs/w1-own-align4-cpu.log`. Renamed/reordered
copy of the same bytes: identical raw matches, pairs, points, focal and reprojection to 6
decimals, same seed pair — `runs/w1-own-align4-shuffled.log` (with name-sorted features the
matching is bit-identical; residual name-order dependence remains only in RANSAC sample
tie-breaks, documented). Rectified DTU scan1, 12 views, images only, frozen config:
2/12 registered, 2/66 pairs, focal probe 0.9 (reference factor ~1.81 is outside the
candidate range), `RUN_EXIT_1` — `runs/w1-own-dtu1-align-cpu.log`. `ctest -R sfm`
CTEST_EXIT_0 after the changes; the full `arcmesh_sfm` synthetic suite passes.

**Honest status: W1 is still not passed on real captures.** The remaining blocker is the
native descriptor's discriminative power (precision ~2-8% vs trusted gold; true matches
rank below same-location false matches: trusted-correspondence dots p50 ~0.66 vs best-match
dots p50 ~0.90 on the dev pair), which starves two-view verification; secondarily, focal
self-calibration accuracy (~0.7-0.9 vs 0.804) limits PnP registration at the 3 px threshold
even when pairs verify. No A770 job was run in this session (all runs `--device cpu`); the
previously verified A770 matching parity is unchanged by these CPU-side edits. No model was
published, so `arcmesh colmap`/`reconstruct` were not exercised on a new W1 model; the W2
reconstruction path is untouched.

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


## W1 follow-through session 2 (2026-11-30): pinned OpenCV two-view verifier, dense-subset result

- `arcmesh align --verifier native|opencv` (default native). The opencv backend
  (`src/sfm/verify_opencv.cpp`, pinned OpenCV 4.10.0 pack, Apache-2.0, see
  environment.lock.json) runs `cv::findEssentialMat` (5-point RANSAC, 2 px) +
  `cv::recoverPose`, then the SAME native support gates (24-inlier bar, cheirality,
  reprojection, baseline ratio, triangulation angle). Measured on trusted matches at focal
  0.8: 18/38 pairs accepted vs 7/38 for the in-tree 8-point solver, which falsely rejected
  high-overlap pairs (reference baseline/depth ratios all >= 0.0255 > the 0.02 gate).
- Wide (ratio-only) retry now applies to any pair that fails strict verification, at the same
  gates; pair direction is content-keyed (FNV over the feature block) so renaming cannot flip
  match direction. Known limit: internal name-sort still drives tie-breaks, so a renamed
  failing capture can pick a different (equally valid) seed (3/12 vs 4/12 observed on the
  12-frame hard case; both fail acceptance).
- Measured focal refinement after the bootstrap winner: coordinate descent on the shared
  focal factor (BA at each trial, lowest reprojection residual wins, +/-0.05 around the
  winner). On dense20 it moved the factor 0.80 -> 0.988 and cut the reference rotation median
  1.69 -> 1.28 deg; the residual bias is the capture's radial distortion (reference
  SIMPLE_RADIAL k1 = -0.026) vs the pinhole-only W1 model.
- Dense-subset acceptance run: `runs/w1-own-dense20` (20 consecutive frames of the 72-frame
  birdhouse capture, hashes in `runs/w1-own-dense20-hashes.txt`) aligned RGB-only in 283 s CPU:
  18/20 registered (preregistered >= 17/20), 2311 points, single component, reproj mean
  0.49 px; Sim(3) vs the independent reference passes center (0.26%/0.96%), tracks
  (0.49/1.31 px, 948 tracks >= 3), single component; rotation median 1.69 deg vs the frozen
  1.0 bar (max 1.98 <= 3) — measured intrinsics bias, see above. The 12-view hard case stays
  mandatory failing evidence: 3/12 with both verifiers, RUN_EXIT_1, no output.
- A770: align --device gpu gives bit-identical metrics to CPU (parity; GPU matching 3.5 s vs
  CPU 2.1 s at 12 images — no speedup claimed); `reconstruct --geometry-only --device gpu`
  on the native model ran under the dual-lane probe (PROBE_EXIT_0, 0 timeouts/errors, fuse
  on A770, mesh.ply 142k vertices). Negative inputs exit 1 with reasons and publish nothing.


## W1 session 3 (2026-11-30/12-01): Sim(3) audit, intrinsics BA, content-key ordering, multi-seed

- `tools/sfm_score.cpp` audited with known-transform fixtures: identity and a known 30 deg
  rigid transform both score ~0 (convention correct: Umeyama scale + Horn rotation on common
  centers, per-camera rotation R_ours R_fit^T). Narrow-arc sensitivity measured and
  documented: on a 90 deg arc of the (nearly coplanar) birdhouse ring the center-only Sim(3)
  tilt is weakly constrained and inflates the per-camera rotation median by a constant
  ~1.8 deg; the gauge-invariant relative rotation (R_i R_j^T over all pairs) is the robust
  orientation metric there (median 0.757 deg on the dense18 run).
- Shared intrinsics (f, k1) are refined in bundleAdjust (analytic Jacobians,
  `BaOptions.refineSharedIntrinsics`) after the focal bootstrap, from a small k1 grid chosen
  by reprojection residual; the export writes COLMAP `RADIAL` when k1 != 0 (importer already
  supports it) so project/PnP/BA/export/reimport share one camera convention.
- Images are ordered by `featureContentKey` (FNV-1a over dimensions, all keypoints, all
  descriptors), and ids are assigned in that order, so renaming/reordering files cannot change
  seeds, pair direction, graph iteration, sampling or tie-breaks. Proven on real data:
  dense18 vs byte-identical zz-renamed copy give bit-identical poses (max 0.0 deg / 0.0),
  identical points/observations/cameras.txt and identical scorer metrics.
- Multi-seed: the top-4 verified pairs are tried as seeds and the best-registered result is
  kept (dense18: 12/18 -> 18/18).
- dense18 (18 consecutive birdhouse frames, preregistered >= 15/18): 18/18 registered, center
  0.267%/0.548%, tracks 0.501/1.370 px, 948 tracks >= 3, single component; per-camera rotation
  after Sim(3) median 1.834 deg (narrow-arc gauge artifact, see above), relative rotation
  median 0.757 deg. Hard12 remains 3/12 with both verifiers. DTU scan1 sub8: 4/8 (disclosed).
- Debug and RelWithDebInfo `arcmesh_sfm` tests pass (CTEST_EXIT_0 both); the OpenCV runtime
  DLLs (release and debug variants) are now copied next to every exe that links them.


## W1 session 4 (2026-12-01): wider coverage, parallel verification, latest-model reconstruct, GLB

- Scorer invocations now record the frozen bar explicitly per fixture (hard12 10/12, dense18
  15/18, dense20 17/20, wide30 25/30, ring25 21/25, DTU sub8 7/8); the earlier dense20-ocv4
  `registered:true` was a default-threshold artifact (14/20 < 17/20), corrected in evidence.
- Pair verification is parallelized over pairs (bounded pool, deterministic per-pair seeds,
  reassembled in order): dense18 224 s -> 80 s with byte-identical output. Verification phase
  time is now printed. Post-BA point culling (6 px) guards PnP against wrong-edge tracks.
- Wider captures measured: wide30 (150 deg arc) 18/30 registered - chain breaks at frame 19
  (neighbor edge verifies but PnP support fails); ring25 (full ring, 14.4 deg) 4/25 - angular
  spacing >= ~14 deg starves two-view verification. dense18 (90 deg) remains the widest passing
  set (18/18). Overlap is the binding constraint on this capture.
- Latest-model downstream: RADIAL dense18 model reimports cleanly (RUN_EXIT_0); monitored A770
  geometry-only reconstruct of dense18-ocv4 PROBE_EXIT_0 (probe desktop-probe-20261201T004204Z-
  40e31b6a, fuse on A770, mesh.ply 150k/238k); textured GLB from a bounded dense8 run
  (runs/w1-own-recon-dense8-glb/model.glb, sha256 55f87d66..., glTF 2.0 valid, 1 mesh + 1 PNG
  texture; uncalibrated, fragmented mesh - usability proven, quality not claimed).
- RelWithDebInfo sfm test CTEST_EXIT_0 on final code; Debug CTEST_EXIT_0 on the
  parallel-verification build (final-code Debug run exceeds the 300 s foreground cap -
  disclosed).


## W1 session 5 (2026-12-01): wide30 boundary trace and camera-growth repair

- The 018-019 boundary was traced with per-image 2D-3D support diagnostics: frame-019 had 97
  direct correspondences but PnP kept 0-4 inliers, and trusted-match verification of the
  018-023 region shows accepted edges with 5-26 deg translation-direction errors plus
  gate-borderline rejections (021-022 baseline, 022-023 angle). Failure cause: bad edge poses
  corrupting resection points, not lost tracks and not frame count alone.
- Repairs (no frozen threshold changed): best-conditioned triangulation over up to 8 ranked
  registered pairs (largest triangulation angle, same gates); PnP/support restricted to
  keypoints with a DIRECT verified edge to a registered view (no transitive-merge evidence);
  seeds 4 -> 8. A third-view edge-consistency gate was built and removed after it broke the
  synthetic test - disclosed, not shipped.
- wide30: 18/30 -> 21/30 registered (bar 25/30, still unmet; blocker quantified above).
  dense18: 18/18 held, rotation median 1.834 -> 1.365 deg; rename invariance re-proven bit-identical
  on the final build. hard12/ring25/DTU failures unchanged and visible.


## W1 session 6 (2026-12-01): seed-submap Sim(3) merge + wide30 frontier diagnosis

- New: `estimateSimilarity3` (Horn+Umeyama RANSAC, fail-closed) in `src/sfm/solve.{h,cpp}`;
  `alignFeatures` now keeps every seed's grown submap and merges those sharing >= 30 live
  triangulated tracks, aligning by the shared-observation Sim(3) only (never unit-baseline
  composition), validating each added view against the PnP gate after a full BA of the merged
  model; rejected merges leave the best single seed untouched. `mergedSubmaps` in the JSON report.
- wide30 ocv6 (frozen config): 21/30, mergedSubmaps 0, metrics identical to ocv5 - all 8 seeds
  grow the same frames 001-021 submap; the frontier 022/023 reaches PnP with 52/59 correspondences
  but 0-1 inliers, and the winning focal 0.8 matches the true lens (BA keeps f=960 px, k1~0), so
  the blocker is track/point consistency at the 019-023 seam, not focal or coverage.
- dense18 ocv6: 18/18, byte-identical rename invariance re-proven (content-hash identity, max pose
  diff 0.0). hard12 ocv6: 4/12 partial, no output published (safe refusal). Bars unchanged.


## W1 session 7 (2026-12-01): matched wide30 reference; solver-gap isolation

- Pinned COLMAP 4.2.1 no-CUDA mapper on a wide30-trimmed copy of the reference DB registers
  30/30 and passes every frozen gate under one Sim(3) (rot 0.176/0.455 deg) - the arc is
  attainable on the exact input. Our native solver with the SAME trusted matches injected
  (offline seam fixed to mirror the driver's content-key sort) registers only 13/30, and with
  native matches 21/30: the bottleneck is incremental camera growth (best-single-seed +
  direct-edge PnP), not data/focal/matcher.
- Sim(3) submap merge kept, fail-closed, now unit-tested (known Sim(3), outliers, wrong shared
  tracks, empty). A multiview re-triangulation remedy was tried and regressed wide30 21->19;
  reverted cleanly - final build reproduces the ocv6 baseline byte-identically.


## W1 session 8 (2026-12-01): full-track-graph growth measured and reverted

Full live-track-graph resection support + evidence-spread ranking was implemented and regressed
wide30 21 -> 19/30 (support volume is not the limiter; frontier track points are inconsistent),
and an adaptive RANSAC budget exceeded the 300 s command cap. Both reverted; final build is
byte-identical to the ocv6/ocv8 baseline. New permanent tests: `testGraphGrowthAdversarial`
(chain growth 8/8, corrupted view rejected, disconnected island rejected) plus `testSimilarity3`.
Next concrete fix: P3P minimal samples and per-track corroboration counts in the resection path.


## W1 session 9 (2026-12-01): opt-in P3P robust resection + transactional trial acceptance

- New opt-in `--pnp-solver opencv` (default stays the validated DLT direct-edge path):
  deterministic P3P RANSAC (pinned OpenCV solvePnPGeneric) with native RADIAL/pixel-center
  scoring, ITERATIVE refinement, fail-closed gate; unit-tested (clean/outlier/garbage/
  determinism/radial). Full wide30 with it exceeds the 300 s foreground cap (measured budget
  limit); 6-view CLI run registers 6/6.
- Robustness fixes retained: behind-camera observations (z<=minimumCameraDepth) are skipped in
  BA/refinePose instead of throwing; a BA-rejected trial registration rolls back transactionally.
- Default build is byte-identical to the ocv6/ocv8 baseline (wide30 21/30, dense18 18/18 +
  rename-identical). wide30 >=25/30 still unmet.


## W1 session 10 (2026-12-01): shared-intrinsics BA stall fixed; matched candidate metric recorded

- Root cause found via controlled regression: the (f, k1) LM step was applied to the
  iteration-start base, discarding accepted updates -> stall after 1 iteration. Now incremental
  (solve.cpp); mild-prior focal recovers within 3%, far prior moves halfway and stays sane.
- Radial multi-start clones the same start model per k1 init (no trial chaining).
- Candidates record a matched RGB-only validation surface (support-weighted Sampson over verified
  pair inliers) as a selection tiebreak; primary ranking unchanged to preserve the validated
  default. wide30 21/30 / 1.748 deg and dense18 18/18 + rename-identical hold on build 76.


## W1 session 11 (2026-12-01): matched candidate validation; full-coverage P3P discriminated

- New opt-in `--focal-list a,b,c`; per-candidate `common_residual_px` = fixed held-out raw-match
  subset (every 5th per pair) triangulated with the candidate's poses, Huber-capped symmetric
  reprojection - a genuinely matched RGB-only validation surface across focal candidates.
- Bounded single-hypothesis P3P runs (119 s) show 30/30 candidates at 0.8/1.0/1.2 all fail the 1 deg
  gate (5.4-10.6 deg): no qualifying full-coverage candidate exists; accuracy, not selection, is
  the blocker. Final intrinsics multi-start now fails closed (pre-BA model is the incumbent).
- Default path unchanged: wide30 21/30 / 1.749 deg, dense18 18/18 + rename-identical on build 78.


## W1 session 12 (2026-12-01): single-hypothesis P3P discrimination; fixed-identity validation score

- `--focal-list` is now an exact override. Predeclared P3P wide30 runs (0.8/0.9/1.0, each 30/30,
  ~120 s) score 3.14/1.16/5.44 deg median rotation under one Sim(3) - none passes the 1 deg gate;
  no qualifying full-coverage candidate exists.
- Common validation score reworked: fixed held-out match identities (every 5th raw match, built
  once), fixed denominator, cap-penalties for unregistered/degenerate/behind-camera (never
  skipped), median/p90/capped-mean reported and labeled in-sample; adversarial scorer test added.
- Default path unchanged (wide30 21/30 @ 1.749 deg, dense18 18/18 rename-identical).

## W1 session 13 (2026-12-01): LOO pose polish (opt-in) + intrinsics-BA equilibration

- New opt-in `--camera-polish-rounds N` (default 0, byte-reproducible baseline preserved):
  leave-one-camera-out resection per registered camera from tracks supported by >=2 other
  registered views; repair only on RGB-derived evidence with transactional round rollback;
  `--camera-polish-verbose` logs per-camera inliers/angle/shift. Synthetic recovery + adversarial
  fail-closed test in `testCameraPolish` (CTEST_EXIT_0, build 88).
- BA Schur solve equilibrated only when shared intrinsics are free; default BA numerics unchanged
  (dense18 def88 byte-identical to def78).
- wide30 P3P@0.9+polish: 30/30, rotation med/max 1.145/2.536 deg, center max 9.57% (frame-018) -
  still FAIL vs frozen 1 deg / 1%-3%. Measured blocker: shared-intrinsics BA never moves f/k1 off
  the bootstrap prior on real data (in-sample residual saturated; poses absorb radial signal);
  eval-only reference calibration (f=964.4, k1=-0.026 on 676x1200) marks where the signal is but
  is not usable at runtime. No gate changed; no release claim; T034 paused.

## W1 session 14 (2026-12-01): true LOO polish replaces the session-13 self-consistency version

- Session-13 polish scored cameras against globally fitted points (tested camera still
  contaminated the 3D estimate) - corrected. Session-14 (patch60) re-triangulates each tested point
  from OTHER registered views only (largest baseline, positive depth, <=6 px consensus in every
  other observer), fits the LOO pose on a deterministic fit half and scores both poses on the
  withheld half over a fixed denominator with cap penalties; thresholds are pixel/scale-invariant
  (shift relative to camera-center diameter). Opt-in `--camera-polish-rounds` (default 0),
  transactional round rollback; tests green (CTEST_EXIT_0 build 90).
- wide30 P3P@0.9+LOO: 30/30 but rotation med/max 1.157/2.542 deg and center max 9.570% (frame-018) -
  unchanged and still FAIL. This particular check did not flag frame-018: 26/27 withheld pixels
  agree with points rebuilt using the other cameras' existing poses. Those poses and tracks still
  come from the joint reconstruction, so the result does not rule out other image-based signals.
  Shared-intrinsics BA barely moves f/k1 from the bootstrap on this run. The tested polishing
  and focal settings did not meet the gates; calibration, track bias and global pose conditioning
  remain hypotheses to distinguish. dense18 def90/shuf90
  byte-identical to def78; dense18+polish 18/18 unchanged. No gate changed; no release claim.

## W1 session 15 (2026-12-01): cross-validated calibration refinement (opt-in `--cv-refine N`)

- `cvRefineCalibration`: fixed partition of tracks' observations (every fifth observation withheld
  from this refinement pass). The starting model has already seen these observations during
  alignment and bundle adjustment. Block-coordinate BA - shared (f,k1) with frozen geometry first (frozen points
  excluded from Schur elimination), then poses+points with frozen intrinsics - accepted only
  if the held-out capped-mean improves; fail-closed. New BaOptions refinePoses/refinePoints
  (default true; default numerics unchanged). Tests: broad synthetic recovers known focal
  exactly, idempotent on correct calibration, fail-closed on scrambled evidence (CTEST_EXIT_0
  build 94).
- wide30 P3P@0.9 + cv-refine: no trial was accepted, and the model was unchanged (rot
  1.157/2.542 deg, center max 9.570%). This initialized refinement did not improve its
  validation score; it does not establish a global optimum or calibration unobservability.
  The synthetic broad-view control recovered focal with initially correct geometry. Frozen gates still unmet;
  dense18 def94/shuf94 byte-identical to def78. No gate changed; no release claim; T034 paused.

## W1 session 16 (2026-12-01): distinct real capture per w1_real_capture_spec (DTU scan1, 12 views)

- Fixture/protocol frozen first: `runs/w1-own-dtu12-plan.md`, `runs/w1-own-dtu-scan1-all12` +
  hashes (all 12 match the SampleSet archive's rectified lighting-stage-3 members); eval-only
  reference `data/dtu-mvs-scan1-rect-w2dev/model`.
- P3P@1.8 on the 12 DTU views (build 94): 12/12, 1 component, 1494 tracks>=3, track 0.222/0.661 px,
  center 0.448%/2.611% PASS; rotation med/max 1.171/2.122 deg - median misses <=1 deg by 0.17 deg.
  The 1.8 focal hypothesis was chosen with knowledge of the reference focal, so this is a
  development diagnostic. The supervisor replayed it through `arcmesh align` with only the
  images directory and the recorded settings; `runs/w1-supervisor-dtu12-p3p18` matches all
  three model files byte for byte. cv-refine and LOO polish also left all three files unchanged.
  On rename, camera and point files match exactly, as does `images.txt` after replacing filenames
  with image hashes. Native reimport returned `RUN_EXIT_0` with 14,918 valid reprojections;
  single-image input returned `RUN_EXIT_1` with no output. Reusing the replay's output directory
  was refused (`RUN_EXIT_1`) and its model hashes did not change. The wide30 and dense18 baselines stand.

### Supervisor check: fixed-graph bundle adjustment

Replay `python -B runs/w1-supervisor-fixed-graph.py <new-output-dir>`. CPU COLMAP 4.2.1 / Ceres
starts each arm with the native poses and 3D points. The script checks that image identities,
observation pixel coordinates, and point links are unchanged after optimization, then runs the
original scorer with the frozen criteria. Raw commands are in the script; model files, solver
logs, score output, and exit markers are under `runs/w1-supervisor-fixed-graph-v2/`.

| Intrinsics treatment | DTU rotation median / max | DTU max center | wide30 rotation median / max | wide30 max center |
|---|---:|---:|---:|---:|
| Fixed native | 1.176° / 2.120° | 2.607% | 1.112° / 2.570° | 9.630% |
| Estimate focal and radial, keep principal point centered | 1.201° / 2.098° | 2.603% | 0.985° / 2.298° | 11.862% |
| Estimate principal point only | 1.113° / 1.821° | 2.555% | 2.867° / 3.963° | 10.277% |
| Estimate focal, radial, and principal point | **0.935° / 1.905°** | **2.573%** | 0.815° / 2.348° | 11.840% |
| Fix intrinsics to reference (diagnostic) | 0.965° / 1.932° | 2.517% | 0.623° / 2.239° | 14.712% |

On DTU, changing only the fixed principal point to its independently calibrated value gives
0.935° median rotation and 2.565% max center error. Estimating all intrinsics from the existing
observations gives a principal point of (821.94, 618.49) vs the reference (822.71, 618.57) in
COLMAP pixels. The two radial coefficients in that arm are not independently validated.
This shows an existing-track solution can clear the DTU gates and that the centered camera model
contributes to the failure. It does not show blind bootstrap or native CLI acceptance. On wide30
the failing camera is frame-018 in all listed arms; the next worst center error remains ≈1% or
less. An optimizer change on the existing graph does not resolve that camera. Diagnose track
support, conditioning and local minima separately before choosing a correction. T034 stays paused.

## W1 session 17 (2026-12-01): native coupled intrinsics BA (f,k1,cx,cy, opt-in) + DTU pass

- BA shared-intrinsics block extended to refine the shared principal point (opt-in
  `refineSharedPrincipalPoint`, wired into `--cv-refine`); analytic Jacobians, bounds bracket,
  equilibration, rollback; default numerics unchanged. Synthetic off-center control recovers
  (f, cx, cy) exactly (CTEST_EXIT_0 build 97).
- DTU scan1-12 with explicit P3P@2.0 passes all frozen gates: 12/12, one component,
  rotation 0.737°/1.574°, center 0.554%/1.708%, track 0.320/0.903 px, 1,414 tracks in 3+ views.
  The supervisor reproduced the same model on the renamed inputs with CV disabled
  (`runs/w1-supervisor-dtu12-p3p20-shuf`); native reimport of the original reports 14,553 valid
  reprojections and zero invalid. This single-hypothesis CPU development pass does not verify
  automatic focal selection or common settings across captures. Four-parameter refinement
  accepted no change on DTU or wide30. The original wide30 result is still 30/30,
  1.157° median rotation and 9.570% max center error; dense18 default is byte-identical to def78.

### Supervisor check: wide30 initialization with identical observations

The script `runs/w1-supervisor-wide30-pose-seeds.py` re-triangulates the native point track
graph, keeps each calibration fixed during a CPU Ceres solve, verifies all image observations
and track links are unchanged, and calls the frozen scorer. The reference seeds and camera
parameters in this diagnostic never enter `arcmesh align`.

- At reference calibration, native starting poses and re-triangulated structure still finish
  at 14.712% maximum center error. Reference starting poses and their structure finish at
  **0.182°** median rotation and **0.390%** maximum center error on the **native** tracks.
- To locate the bad initialization, keep all reference poses except frame-018 at the native
  pose in the aligned gauge. With structure triangulated using that mixed pose set, the solve
  returns the same 14.712% outlier. With the **identical poses, calibration, and 2D observations**
  but the 117 points observed by frame-018 initialized from the reference-seeded structure,
  the outlier disappears and the same model passes. The other 2,786 point initializers are
  byte-identical. These arms show that a bad starting pose can contaminate the 3D points that
  are then used to refine it; simply re-seeding the pose is not the whole experiment.
- At native fixed calibration, the reference-seeded structure likewise removes the large center
  outlier (0.788% worst center), but rotation median is 1.395°. Better initialization can fix
  the center even with the native intrinsics; meeting both gates still needs a better joint solve.

Replay: `python -B runs/w1-supervisor-wide30-pose-seeds.py <new-dir>` (reference calibration)
or append `native-camera` for the native calibration. The mixed-structure arm was recorded
before the exact pose-only comparison in `runs/w1-supervisor-wide30-pose-seeds/`; controlled
same-structure score/model folders are `runs/w1-supervisor-wide30-pose-seeds-{reference,native}-v2/`.

The extended pre-change Debug run also exposed an OpenCV 4.10.0 assertion in the iterative
P3P polish: `solvePnPGeneric` expects collections of solutions. A standalone pinned-OpenCV
repro returns 2 with single `cv::Mat` outputs and 0 with `solvePnP`; the native refinement now
uses the latter with the existing extrinsic estimate. The focused Debug P3P regression passed
without the assertion (`build/w1-supervisor-pnp-focused-test.log`). RelWithDebInfo `arcmesh_sfm`
passed in 122 s (`build/w1-supervisor-pnp-fixed-test-v2.log`). The full earlier Debug suite
did not finish within either its 600 s CTest limit or the longer 1,500 s direct run. T034 stays paused.

The post-fix CPU replays ran with the same explicit P3P starting hypotheses and no CV:

| Capture | Registered | Median / max rotation | Median / max center | Reprojection mean / p95 | Tracks in 3+ views | Frozen outcome |
|---|---:|---:|---:|---:|---:|---|
| wide30 @0.9 | 30/30 | 0.853° / 2.430° | 0.554% / 8.841% | 0.562 / 1.494 px | 1,206 | Center maximum fails (frame-018) |
| DTU scan1-12 @2.0 | 12/12 | 1.101° / 1.712° | 0.697% / 2.259% | 0.329 / 0.898 px | 1,545 | Rotation median fails |

Both `align` calls returned `RUN_EXIT_0`; both offline scorers returned `RUN_EXIT_1`.
Logs and raw models: `runs/w1-supervisor-{wide30,dtu12}-pnp-fixed*`. The previous DTU
pass is a pre-fix result; the supported iterative refinement helps wide30 rotation but
does not yield a common passing configuration.

## W1 session 18 (2026-12-01): deferred-influence triangulation (opt-in) removes the wide30 outlier

- Opt-in `--deferred-triangulation`: a freshly registered camera is excluded from initializing
  its new tracks when an established pair is available;
  `--structure-quarantine` re-triangulates tracks without their youngest observer inside the
  optional `--cv-refine` loop. That rebuild sees validation observations and the starting model
  has seen them at bootstrap; its score is not independent validation. The synthetic adversarial
  test passes in RelWithDebInfo (107.94 s); the real center improvement is from deferred
  triangulation alone. dense18 default matches def78; its rename matches once filenames are
  canonicalized by photo hash.
- wide30 P3P@0.9 + deferred: 30/30, 1 component, center med/max 0.377%/0.707% (frame-018 outlier
  8.841% -> 0.707% vs the corrected P3P control), track 0.561/1.479 px, rot med/max
  1.077°/1.446° (control 0.853°/2.430°): center now passes; rotation median misses by 0.077°.
  Native reimport reports 9,371 valid reprojections and zero invalid. LOO and block-coordinate
  CV outputs match all three deferred model files. Session 18 did not rerun DTU, whose
  latest post-P3P-fix control misses rotation at 1.101°. No gate changed; no release claim.
- Supervisor rename replay (`runs/w1-supervisor-wide30-defer-renamed`, `RUN_EXIT_0`):
  renaming and reversing the input filenames preserves `cameras.txt` and `points3D.txt`
  byte for byte and `images.txt` once filenames are replaced by photo SHA-256 hashes.

### Supervisor check: joint calibration after deferred triangulation

The offline CPU COLMAP 4.2.1 / Ceres comparison starts every arm from
`runs/w1-own-align-wide30-p3p09-quar` with its exact native poses, points, and camera.
No reference settings enter the solver; only the frozen scorer reads the reference. All arms
preserve the image observations and point associations, 30/30 cameras and one component.
Raw models, logs and exit markers are in `runs/w1-supervisor-wide30-defer-fixed-graph/`.

| Treatment | Median / max rotation | Max center | Reprojection mean / p95 | Frozen score |
|---|---:|---:|---:|---|
| Native, deferred only | 1.077° / 1.446° | 0.707% | 0.561 / 1.479 px | Fail |
| Ceres, intrinsics fixed | 1.067° / 1.427° | 0.705% | 0.560 / 1.479 px | Fail |
| Ceres, shared focal + radial (`k1,k2`), centered principal point | **0.816° / 1.229°** | **0.518%** | 0.532 / 1.455 px | Pass |
| Ceres, shared focal + radial + principal point | 0.899° / 1.253° | 0.515% | 0.532 / 1.454 px | Pass |

Replay the appropriate arm with `COLMAP.bat bundle_adjuster` using the above model,
`--BundleAdjustmentCeres.use_gpu 0 --BundleAdjustmentCeres.max_num_iterations 100`,
and `--BundleAdjustment.refine_{focal_length,principal_point,extra_params}` set respectively to
`0,0,0`, `1,0,1`, or `1,1,1`. Convert the binary output to TXT with `model_converter`;
run `arcmesh_sfm_score --min-registered 25 --total-images 30` against the pinned wide30 model.
This demonstrates a reachable solution from the improved native initialization. It does not
isolate the contribution of the second radial coefficient or validate an RGB-only selection
rule. T034 stays paused.

### Supervisor check: one focal grid across all three captures

The same CPU command on all three fixtures (`--extractor opencv --verifier opencv
--pnp-solver opencv --focal-list 0.9,1.2,1.8,2.0 --deferred-triangulation`) registered every
view in one component. The separate frozen scorer gave:

| Capture | Focal factor selected | Median / max rotation | Median / max center | Frozen score |
|---|---:|---:|---:|---|
| wide30 | 1.2 | 10.128° / 10.897° | 2.097% / 4.599% | Fail |
| DTU scan1-12 | 1.8 | 0.612° / 0.711° | 0.085% / 0.183% | Pass |
| dense18 | 1.2 | 7.769° / 10.067° | 1.463% / 2.546% | Fail |

Models and both literal exit markers: `runs/w1-supervisor-{wide30,dtu12,dense18}-defer-grid*`.
On wide30 and dense18, the selected 1.2 builds 19 and 39 more points than 0.9, respectively,
but 0.9 has lower error on the common fixed match set. The current comparator prioritizes
point count at equal coverage before reprojection; the fixed-set score is logged but not used
for this decision. That makes candidate selection a separate failure from joint refinement.
The common score sees bootstrap data and lower error alone is not proof of better camera poses.

## W1 session 19 (2026-12-01): native joint (f,k1,k2) block, opt-in `--joint-calib`

- Shared-intrinsics LM block extended with shared k2 (analytic Jacobian, bracket, equilibration);
  final intrinsics BA runs it joint at 400x4 when `--joint-calib` is set. Default off; dense18
  def102 byte-identical to def78. Tests: known k1/k2 recovered; narrow-arc no spurious recovery
  (CTEST_EXIT_0 build 102). `--structure-quarantine` without `--cv-refine` is an explicit error.
- wide30 p3p09+deferred+joint-calib: 30/30, rot 1.100/1.447 deg, center 0.380%/0.707% - k2 moves
  (f 1078.3, k1 0.021, k2 -0.037) but the native LM lands above the matched Ceres f+k1+k2 arm
  (0.816 deg). The CLI also restarts from different radial hypotheses, so its score alone does
  not isolate solver convergence. `ba_iters 0` came from the reprojection-stats object,
  not the solver's accepted step count.

### Supervisor check: coupled Schur corrections

The fixed-graph runner `runs/w1-supervisor-native-ba.cpp` calls native `bundleAdjust` with
joint `(f,k1,k2)` and a 100-iteration cap on the exported deferred wide30 model. Observations
and starting poses, structure and intrinsics are identical; no reference is loaded until
the offline scorer. The previous native Schur assembly accumulated each intrinsics/point
term inside the six-parameter pose loop, averaged the assembled pose/intrinsics block with
an empty transpose, and omitted the intrinsics step during point back-substitution.
The focal derivative also omitted the current k2 term.

| Native fixed-graph solve | Accepted steps | Huber cost | Median / max rotation | Max center | Frozen score |
|---|---:|---:|---:|---:|---|
| Before | 62 | 2529.91 → 2529.61 | 1.077° / 1.446° | 0.707% | Fail |
| Corrected assembly and focal derivative | 64 | 2529.91 → 2487.58 | 1.048° / 1.408° | 0.704% | Fail |
| Also correct back-substitution | 25 | 2529.91 → 2430.45 | **0.915° / 1.219°** | **0.644%** | Pass |

The corrected model, `runs/w1-supervisor-wide30-native-ba-corrected-v2`, has all 30 views,
1,227 tracks in 3+ views, 0.545/1.476 px mean/p95 reprojection, and an identical graph
(9,371 observations). The frozen scorer returned `RUN_EXIT_0`. The corrected coupling is
restricted to opt-in `--joint-calib` for byte reproducibility of the legacy path; the CLI
now reports `ba_accepted_steps` from actual bundle results. Automatic focal selection
remains separate from this fixed-initialization result. T034 stays paused.

The supervisor then replayed the normal RGB-only `arcmesh align` entry point on wide30:
`--device cpu --extractor opencv --verifier opencv --pnp-solver opencv --focal-list 0.9
--deferred-triangulation --joint-calib`. `runs/w1-supervisor-wide30-native-joint-cli`
registers 30/30 in one component, with **0.916°/1.219°** median/max rotation,
**0.225%/0.644%** center, 0.545/1.476 px reprojection, and 1,227 tracks spanning 3+ views.
Alignment and scorer both returned `RUN_EXIT_0` (95.57 s alignment); the reimport has
9,371 valid reprojections and zero invalid; existing output was refused without changes.
The explicit focal hypothesis makes this a development pass, not automatic selection.
The focused Debug joint test and the full RelWithDebInfo SfM suite (129.68 s) both passed,
including a synthetic setup with perturbed poses, 3D points and calibration
(`build/w1-supervisor-coupled-ba-{debug-test,test}.log`).

The corrected joint solver with the legacy ranking rule and common four-factor grid still
selected 1.2 on wide30 and dense18 (4.908° and 3.502° median rotation, respectively). It
selected 1.8 on DTU, which passed at 0.620° median rotation and 0.179% max center.
Artifacts are `runs/w1-supervisor-{wide30,dense18,dtu12}-coupled-grid*`. A separate
explicit-0.9 wide30 rename replay reproduced the model by image content, and the dense18
legacy replay reproduced all three model files byte for byte.

## W1 session 20 (2026-12-01): automatic RGB-only focal selection (`--rank-common`, opt-in)

- `candidateRankBetter` (unit-tested): with `--rank-common`, at equal coverage candidates rank
  by a capped reprojection mean on every fifth observation in each **candidate's own tracks**,
  after a refit on the remaining observations. The candidate bootstrap saw these observations,
  and neither the scored identities nor the denominator are shared across candidates. The
  fixed-identity common match score is secondary, then penalties and point count. Default
  comparator unchanged. The RelWithDebInfo SfM suite passed in 134.48 s, and the supervisor's
  focused Debug ranking test passed (`build/w1-supervisor-rank-debug-test.log`, `RUN_EXIT_0`).
- One frozen policy (`--pnp-solver opencv --deferred-triangulation --joint-calib --rank-common
  --focal-list 0.9,1.2,2.0`) on wide30 selects 0.9 automatically and PASSES all frozen gates:
  30/30, rot 0.9155/1.219 deg, center 0.225%/0.644%, track 0.545/1.476 px, 1227 tracks>=3,
  scorer RUN_EXIT_0. The supervisor independently rescored the model and verified all three
  records match the earlier explicit-0.9 run byte for byte. With a grid that also admits 0.8,
  the ranking rule can prefer 0.8 and fail wide30 (1.599° median rotation). It therefore depends
  on the tested grid and empirical validation.

The supervisor replayed that exact three-factor policy with the corrected native solver:

| Capture | Selected factor | Registered | Median / max rotation | Median / max center | Mean / p95 reprojection | Tracks in 3+ views | CPU time |
|---|---:|---:|---:|---:|---:|---:|---:|
| wide30 | 0.9 | 30/30 | 0.916° / 1.219° | 0.225% / 0.644% | 0.545 / 1.476 px | 1,227 | 243 s |
| DTU scan1 | 2.0 | 12/12 | 0.563° / 0.860° | 0.347% / 0.881% | 0.285 / 0.797 px | 1,608 | 526 s |
| dense18 | 0.9 | 18/18 | 0.754° / 0.877° | 0.170% / 0.931% | 0.506 / 1.361 px | 962 | 117 s |

All three connected models pass the frozen gates. DTU and dense18 models and score logs:
`runs/w1-supervisor-{dtu12,dense18}-rank-policy3g*`. On reversed/renamed wide30 inputs,
the rank scores and focal choice match; camera and point records are byte-identical and
image records are identical by photo SHA-256 (`runs/w1-supervisor-wide30-renamed-rank-policy3g`).
The ranked wide30 model reimports with zero invalid reprojections and existing output
is refused without changes. This remains an opt-in CPU development result; wide30 and
dense18 are from the same object. T034 stays paused.

The [frozen distinct-object confirmation](../../runs/w1-supervisor-dtu6-rank-plan.md)
used the same binary and policy on DTU scan6, previously used in W2 development and
captured with the same rig as scan1. It selected 2.0 and passed in **545 s CPU**:
12/12 in one component, **0.509°/0.915°** median/max rotation, **0.256%/0.655%**
median/max center, 0.311/0.860 px mean/p95 reprojection, and 1,869 tracks in 3+ views.
Alignment, score and native reimport returned `RUN_EXIT_0`; reimport checked 17,575
observations with zero invalid. Evidence: `runs/w1-supervisor-dtu6-rank-policy3g*`.
This confirms the policy on another object without retuning. It is development
evidence from the same DTU rig, separate from W5 and the integrated A770 gate.

## W1 session 21: A770 matching checkpoint

The `Align` desktop probe now owns the CLI worker. The initial `Align` replay failed
at a Level Zero enqueue, and its reported parity evidence used an older 512-row binary.
The supervisor found that the new workspace was sized in descriptors while the copy
was sized in floats. After fixing the allocation and routing the matcher through the
bidirectional path, the freshly built 4,096 × 128 test recovered the exact CPU-filtered
match set under both probe lanes. Raw dot scores agreed within 4.77e-7.

The next monitored wide6 CLI replay was stopped and wrote no model; the graphics lane
recorded a timeout and insufficient coverage. The GPU path also has a 4,096-row cap
below the 8,000–8,001 rows needed by the frozen DTU input. See the
[A770 spec](../09_roadmap/w1_a770_alignment_spec.md#session-21-checkpoint-repair-workspace-sizing-before-performance-comparisons)
for raw logs and the next pacing and capacity checks. Integrated acceleration remains open.

## W1 session 22 (2026-12-01): integrated A770 matching, measured

GPU top-1 matching now runs through `arcmesh align --device gpu` end to end under both desktop
probe lanes: 8,001 × 128 parity (zero index mismatches, up to 2.68e-7 score difference),
paced slices (longest 30.1 ms on wide6, 47.9 ms on wide30, 46.7 ms on DTU scan1),
5 ms host yields per drained batch, one sweep per pair feeding both the strict and the wide
ratio-only filter (`matchImagePairBoth`). Measured on the frozen policy
(`--extractor opencv --verifier opencv --pnp-solver opencv --deferred-triangulation --joint-calib
--rank-common --focal-list 0.9,1.2,2.0`): DTU scan1 12/12 total 153.3 s GPU vs 279.8 s CPU
(matching 22.3 vs 151.0 s, −45% total). wide30 30/30 took 213.8 s GPU vs 188.8 s CPU
on different binary hashes, so that comparison needs a same-binary replay. Its GPU trace
records 42.5 s of sweep wall time, of which 15.9 s is profiled kernel time; that trace
does not identify transfers as the primary overhead. wide6 6/6 took 9.05 s vs 9.89 s.
GPU and CPU models are byte-identical
on all three fixtures; frozen scores pass on the GPU models (wide30 0.916 deg/0.644%, DTU scan1
0.563 deg/0.88%, 12/12; dense18 policy bytes unchanged vs policy3g). See
`runs/w1-own-REPORT.md` session 22 for commands, probe runs, hashes and the remaining wide30
overhead analysis. T034 stays paused.

The supervisor replayed DTU scan6 using that same binary for both backends. Total alignment
time fell from **315.5 s to 191.3 s** (39.4%) and matching from 148.7 s to 22.7 s. Both
desktop lanes had sufficient coverage and zero timeouts or errors; the CPU/GPU camera,
image and point files match byte for byte. The independent score passed all gates
(12/12, 0.509° median rotation, 0.655% max center). These are single-run pairs, not
repeated medians. See the [A770 checkpoint](../09_roadmap/w1_a770_alignment_spec.md#session-22-checkpoint-close-the-small-capture-and-repeatability-gates)
for exact evidence and the remaining small-capture and repeatability checks.

## W1 session 23: repeated A770 timing on the frozen alignment policy

The [20-job same-binary matrix](../09_roadmap/w1_a770_alignment_spec.md#repeated-same-binary-timing-result)
passed the development performance targets. Median monitored wall time was 215.2→111.5 s
on DTU scan1, 216.0→131.9 s on DTU scan6, and 148.4→144.5 s on wide30. The GPU matching
stage itself was slower on wide30 (15.8→18.0 s). Dense18 was a one-pair quality control.
All model records match the frozen CPU outputs and both probe lanes stayed healthy.
These runs exercise A770 matching through native `align`; extraction, verification,
and bundle adjustment use CPU. The opt-in policy and the held-out release boundary stand.

## Publication admission under the whole-camera guard (W29)

`--camera-qualification-guard` and `--camera-qualified-select` are publication
admission policies, not only per-camera scores. When either is enabled, a model
that registered fewer images than were found is rejected before publication:
the report carries `"failure": "camera qualification guard: incomplete
registration: R of N images"`, `align` exits non-zero and no `cameras.txt`,
`images.txt` or `points3D.txt` is written. This closes the case where the
leave-one-camera-out folds pass on the registered subset while the model has
silently dropped part of the capture (for example 18 of 24 views). The
historical path without those flags keeps the `minimumRegisteredFraction`
rule (0.5) unchanged, so existing non-guard callers are not affected.

## W1 session 23 (2026-12-01): same-binary attribution + hardening

All decisive timings were re-run with one snapshotted executable (worker hash c1c649dad58a via
`run_desktop_probe.ps1 -BuildDir build\w1-own-snap1`): wide30 CPU median 183.4 s vs GPU median
161.4 s (-12%), DTU scan1 279.8 -> 153.3 s (-45%), scan6 315.5 -> 191.3 s (-39%, supervisor,
same hash). The session-22 wide30 "+13% GPU" was a cross-hash artifact and is corrected. GPU and
CPU models are byte-identical on wide6/wide30/DTU-scan1; frozen scores pass on the GPU models;
dense18 policy bytes unchanged with the final binary. LaunchPacer floor subtraction is now
opt-in (matching only; W2 pacing verified unchanged by a monitored PatchMatch probe). The
matchTop1GpuBoth upload failure path now drains every submitted copy with non-throwing waits
(covered by a fault-injection test, no device loss). See `runs/w1-own-REPORT.md` session 23.
T034 stays paused.
