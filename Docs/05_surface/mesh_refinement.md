# Explicit mesh optimization: final geometric detail

The mesh is a first-class optimization target once topology is reasonably correct. Neural field smoothness and finite extraction resolution can erase high-frequency detail; high-res photo-consistency on actual surface patches may recover it. References [OpenMVS modules](https://github.com/cdcseacave/openMVS/blob/develop/docs/wiki/Modules.md), [Let There Be Color](https://github.com/nmoehrle/mvs-texturing) and [Embree SYCL](https://github.com/RenderKit/embree/blob/master/doc/src/api.md). Proposed design below.

## Surface-based objective

For vertex/triangle samples X, project into multiple visible images, use robust patch/photo residual across views after exposure correction. Penalize departure from trusted depth and normal observations, enforce free-space, smooth with edge-aware Laplacian or ARAP-like regularization, and optionally constrain to current SDF near zero. Optimize vertex positions primarily along normals initially; tangential degrees support remeshing but can destabilize geometry. Use independent view groups for validation and avoid optimizing textures jointly so they absorb errors. Sample surface uniformly by area plus edge/high-error emphasis.

## Differentiation and visibility

First implement alternating visibility and linearized photo-consistency: render depth or ray-trace mesh visibility, freeze correspondences/visibility for small updates, compute projection Jacobians and image gradients, solve trust-region or damped local least squares. Recompute visibility after accepted steps. Occlusion transitions are nondifferentiable; reject steps crossing visibility changes incorrectly. Full differentiable rasterization optional: screen-space barycentric interpolation derivatives, soft silhouette coverage, depth ordering approximations; validate gradients on stable interiors and silhouette-specific tests. No need to port a general differentiable renderer if alternating optimization wins.

Use native GPU BVH or test Intel Embree SYCL (docs explicitly include Windows GPU support, actual Arc/driver and performance untested); optional D3D12 raster depth buffer. RT units can accelerate triangle visibility and texture baking, not arbitrary vertex derivatives. Test update/refit vs rebuild after geometry changes; maintain triangle IDs. Use one runtime context where supported, explicit synchronization for any interop. CPU BVH for reference.

## Stability and remeshing

Use bounded displacement (relative to local edge length and uncertainty), line search/rollback, check flipped faces, degenerate triangles, self-intersections, normal discontinuities, free-space and boundary integrity. Refine topology by splitting edges where reprojection footprint/curvature justify, collapse where redundant under error tolerance, flip to improve triangle quality. Freeze low-support regions or export uncertainty. If topology is wrong (missing hole/component), return to field refinement instead of stretching existing faces. Keep before/after meshes, not only final.

## Research path

Compare native mesh refinement against more field training at equal GPU hours. Test multi-scale patches, local anisotropic regularization, mesh-field alternating consistency, coarse-to-fine displacement and robust view selection. For high-res geometry near repeated texture, enforce independent geometry to avoid wrong local minima. Evaluate Hausdorff percentile, thin structure recall, edge detail and normals as well as color. No geometry change accepted solely on improved training reprojection.
