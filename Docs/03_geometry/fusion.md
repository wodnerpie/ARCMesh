# Multi-view depth fusion, free space and sparse TSDF

Reference: [Curless and Levoy (1996)](https://graphics.stanford.edu/papers/volrange/), [OpenMVS modules](https://github.com/cdcseacave/openMVS/blob/develop/docs/wiki/Modules.md), [Voxel Hashing](https://www.graphics.stanford.edu/~niessner/niessner2013hashing.html).

## From independent depths to observations

For each accepted depth pixel, unproject to world; project into supporting views. Compare predicted source depth with its independent depth using relative and uncertainty-aware threshold, normals and pixel reprojection distance. If behind a nearer measured surface, mark occluded, not inconsistent; if in measured free space, penalize. Require sufficient independent viewpoints (not ten adjacent duplicate frames) and track support count. Reject fused points where calibration is unreliable. Use conservative confidence masks for thin surfaces; opposing normals may be legitimate for two-sided objects.

## Signed distance convention

Positive outside/free space, zero at surface, negative inside behind the observed first surface in the local band. For voxel X projected to camera, observation `s = D(u)-z(X)`; this is projective distance, not exact Euclidean SDF. Clamp normalized value `t=clip(s/μ,-1,1)` with truncation μ adapted to voxel size and depth uncertainty. Integrate near-surface voxels with weight w: `T'=(W T + w t)/(W+w)`, `W'=min(W+w,Wmax)`; ensure denominator and capped-weight semantics are consistent (cap effective history, not numerator separately). Preserve separate free-space evidence along rays and unknown masks; don't classify unseen regions as inside/outside solely from initialization.

Weight based on confidence, incidence angle, distance, photometric support and estimated depth σ; cap per-camera contribution. Never treat locally correlated frames as independent. TSDF averages can erase thin surfaces or combine incorrect depths: use multiple modes where disagreement is strong, finer bricks around thin edges, outlier-resistant integration and explicit free-space contradiction. Store observed counts, weighted variance and surface evidence.

## Sparse adaptive volume

Use voxel blocks (proposal 8³ or 16³) indexed by signed integer coordinates and resolution level. Allocate bricks along supported surface bands; maintain low-resolution coarse occupancy/free-space, not full fine dense volume. GPU keys via Morton or hashed coordinates; 64-bit overflow/range checked; CPU directory can orchestrate large cold submaps. Build candidate voxel update records in bounded buffers, sort by block/voxel key, reduce deterministically; compare atomic version for performance. Separate allocator and integration, never overflow fixed queues silently. Store ghost samples for shared boundaries; canonical global keys avoid duplicate faces. Set `unknown` sentinel, not NaN in fast math.

## Submaps and large scenes

Cluster cameras by covisibility, share anchors and overlap; pose graph plus global BA defines transforms. Fuse each submap at appropriate local resolution, re-integrate if scale/pose changes substantially. Merge in common frame by overlap-aware confidence and free-space checks. Blending misaligned fields hides doubled surfaces; re-register first. Preserve local origin in FP64 for large coordinate magnitude, FP32 GPU relative positions. If no reliable global alignment, export components.

## Baseline output

Extract TSDF mesh with supported cells only, normals from local field; optional oriented point cloud for Poisson reconstruction comparison. Assess completeness, duplicate geometry, thin structure survival, free-space violation, sensitivity to truncation. Log number of active blocks, bytes per block, sample counts, integration time and evidence coverage. This mesh is the minimum functional product and the initial state for neural residual refinement; always retain it as fallback.
