# Adaptive mesh extraction, topology and cleanup

Output is a triangle mesh, not a point cloud or merely a visually good renderer. References [Marching Cubes](https://doi.org/10.1145/37401.37422), [Dual Contouring](https://doi.org/10.1145/566570.566586), [Transvoxel](https://transvoxel.org/), [meshoptimizer](https://github.com/zeux/meshoptimizer).

## Baseline streaming Marching Cubes

Evaluate SDF at grid vertices in active bricks including shared boundary samples. A cell is extractable only if support/unknown policy permits and corners bracket zero. Use consistent sign convention and iso=0; exact zero tie-break deterministic. Edge interpolation `t=f0/(f0-f1)` for opposite signs, clamp only for numerical tolerance. Refine edge root by bisection/secant on neural field if useful. Normal from normalized gradient, compare to geometric face normal for winding. For TSDF unknown regions, no automatic zero padding (creates fake boundary surfaces).

GPU pipeline: classify cells and count output triangles/edges, exclusive scan, generate vertices/faces in bounded buffers. Use canonical edge key `(level, global integer vertex, axis)` to deduplicate across bricks; sort/reduce keys, remap triangle indices; for large meshes stream chunks to disk and merge via stable IDs. Avoid allocating 3D grid globally. Ambiguous cases need asymptotic decider/MC33-style consistent topology; a naive lookup table can crack or choose wrong connectivity. Validate against analytic cases including saddle surfaces.

## Adaptive extraction

Uniform resolution in local active bricks first. For multiresolution cells use balanced octree and transition cells (Transvoxel-like) or adaptive dual contouring with consistent face ownership; never independently mesh adjacent levels then weld arbitrary nearest vertices. Dual contouring uses Hermite samples `(intersection p_i, normal n_i)` and minimizes QEF `Σ(n_i·(x-p_i))²`; solve small regularized least squares, constrain cell to avoid runaway vertices; handle rank deficiency. Good for sharp features, but nonmanifold cases and thin sheets require testing. Compare to MC at same triangle count and geometric error.

## Cleanup is not geometry invention

Remove zero-area/duplicate triangles, invalid indices, tiny disconnected fragments **only when low support**, repair inconsistent winding, report nonmanifold edges/vertices, boundaries and self-intersections. Preserve confidence through remesh, smoothing and simplification. Do not delete small legitimate structures just because component count is large. Use topology-aware local smoothing and feature-preserving simplification (quadric error metrics, lock boundaries/sharp edges/UV seams as appropriate). Report raw and cleaned geometry metrics; keep high-res archive and generate optional LODs. A watertight mode may fill holes with constrained triangulation or Poisson, but mark filled faces as inferred and produce separate measured-only export.

## Extraction confidence

Every face/vertex should store number of independent supporting views, angular diversity, positional σ or calibrated confidence, residual and provenance (TSDF, neural-supported, inferred). Interpolate continuous fields conservatively, not confidence averaging across unknown regions. For comparison, sample meshes uniformly by area, not vertices (density bias). Avoid inflating precision by exporting excessive triangles; resolution tied to pixel footprint and uncertainty.

## Tests

Analytic sphere (radius and surface normals), box sharp edges, torus/genus, saddle, thin plates, multiple disconnected components, open sheet, exact zero grid corner, equal-resolution brick seams, transition-level seams, huge coordinate offsets and unsigned integer overflow. Verify manifoldness and no cracks for analytic closed surfaces; open observed boundaries legitimate. Compare extraction error separately from learned field error. Validate glTF/PLY index ranges and winding with external viewer and validator. Native GPU scan and generation must match CPU reference on small grids.
