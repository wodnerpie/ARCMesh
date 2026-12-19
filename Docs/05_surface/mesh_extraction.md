# Adaptive mesh extraction, topology and cleanup

Output is a triangle mesh, not a point cloud or merely a visually good renderer. References [Marching Cubes](https://doi.org/10.1145/37401.37422), [Dual Contouring](https://doi.org/10.1145/566570.566586), [Transvoxel](https://transvoxel.org/), [meshoptimizer](https://github.com/zeux/meshoptimizer).

## Baseline streaming Marching Cubes

Evaluate SDF at grid vertices in active bricks including shared boundary samples. A cell is extractable only if support/unknown policy permits and corners bracket zero. Use consistent sign convention and iso=0; exact zero tie-break deterministic. Edge interpolation `t=f0/(f0-f1)` for opposite signs, clamp only for numerical tolerance. Refine edge root by bisection/secant on neural field if useful. Normal from normalized gradient, compare to geometric face normal for winding. For TSDF unknown regions, no automatic zero padding (creates fake boundary surfaces).

GPU pipeline: classify cells and count output triangles/edges, exclusive scan, generate vertices/faces in bounded buffers. Use canonical edge key `(level, global integer vertex, axis)` to deduplicate across bricks; sort/reduce keys, remap triangle indices; for large meshes stream chunks to disk and merge via stable IDs. Avoid allocating 3D grid globally. Ambiguous cases need asymptotic decider/MC33-style consistent topology; a naive lookup table can crack or choose wrong connectivity. Validate against analytic cases including saddle surfaces.

## T021 streamed Marching Cubes (verified)

`src/geometry/marching_cubes.{h,cpp}` extracts the iso surface from a `FusionResult` without ever
allocating a global volume. Progress is streamed over the sparse block grid: pass one visits the cells
owned by each block (blocks in `FusionBlockKey` order, cells by their local `z, y, x`) and keeps only the
cells that are fully supported and bracket the iso level; pass two turns those cells into geometry in a
canonical `(x, y, z)` cell order, so neither the vertex nor the triangle array depends on how the field
was blocked. Memory is O(cells that bracket zero + vertices); neighbour samples are reached through
`voxelAtCoord`, and an empty or non-positive-sized field returns an empty mesh.

- **Grid and ownership.** Samples are the T020 voxel centers `(index + 0.5) * voxelSize`; a cell spans the
  eight samples `(i, i + 1)` of its lower corner and belongs to the block containing that corner, so every
  cell is visited exactly once for any `blockSize`.
- **Edge keys.** A vertex is the zero crossing on a grid edge, identified by `EdgeKey`: the `std::int64_t`
  global voxel coordinates of the edge's lower endpoint plus `axis` (`0 = +x`, `1 = +y`, `2 = +z`), with the
  total order `(x, y, z, axis)`. Keys are deduplicated through an ordered map, so two bricks that share an
  edge produce one vertex; the vertices are then rebuilt in key order and the triangle indices remapped.
  Voxel indices past 2^31 are legal because every coordinate stays `int64` until the final conversion to
  world units.
- **Interpolation and tie-break.** `t = f0 / (f0 - f1)` with the signs bracketing the iso level, clamped to
  `[0, 1]` only to absorb rounding. A sample exactly at the iso level counts as **inside**, so a surface
  lying exactly on a sample plane resolves onto that plane (measured: deviation 0 from the analytic plane)
  instead of vanishing.
- **Support policy.** Only `weight > 0` (integrated evidence) yields a distance sample. Known free space
  (`freeCount >= minFreeCount`) may stand in as `+1`, which is exactly the value a saturated voxel holds
  anyway; with `freeSpaceAsOutside = false` those cells are dropped instead. A voxel with no evidence
  excludes every cell touching it, so unknown is never read as zero and no cap is invented over
  unsupported regions.
- **Ambiguity.** A face whose corners alternate in sign is resolved by the asymptotic decider
  (Nielson-Hamann 1991, `faceSaddleValue`): the value of the bilinear interpolant at the face saddle picks
  which pair of corners the surface cuts off. The pairing depends only on the four shared corner values, so
  both cells of a face agree and the mesh cannot crack. Each face contributes 0, 1 or 2 arcs, and every
  crossing lies on exactly two faces, so the arcs of a cell always close into loops; each loop is
  fan-triangulated. No body-diagonal (MC33 interior) vertex is created: a loop of `n` crossings is one
  patch, so the topology follows the loop length and the interior-ambiguous checkerboard cell becomes a
  single genus-1 patch of 10 triangles, with possible folded geometry inside that one cell (see limits).
- **Normals and winding.** Vertex normals come from central differences of the field over the sparse grid,
  with one-sided differences where a neighbour is missing or unsupported, interpolated with the same `t`
  and normalized; the fallback is the edge direction oriented outwards. Each triangle is then flipped when
  its geometric normal disagrees with the sum of its vertex normals, which is the
  gradient-versus-face-normal winding check. Confidence is the interpolated `w / (1 + w)`.
- **Export and audit.** `src/geometry/ply.{h,cpp}` writes binary little-endian PLY (float `x/y/z`,
  `nx/ny/nz`, `confidence`, `uint32` triangle indices) and reads it back strictly: a missing element, a
  non-float vertex property, an out-of-range or repeated index, a non-triangle face or a non-finite value
  throws, while winding is reported (boundary, non-manifold and misoriented edges) because an open mesh is
  legal. `src/geometry/mesh_audit.{h,cpp}` is the shared audit: edge/face incidence, boundary and
  non-manifold edges, misoriented edges, Euler characteristic, components and signed volume.
- **CLI.** `arcmesh extract --shape sphere|box|torus --resolution N [--block 8] --output PATH.ply [--json]`
  samples the analytic field over an `N`-voxel window with four voxels of padding, extracts, prints the
  counts, the extraction error against the analytic surface, watertight/manifold results and the topology,
  and writes the PLY.

Tests (`tests/geometry/marching_cubes_tests.cpp`, CTest `arcmesh_marching_cubes`, 14 tests, 8.5 s in Debug
and 0.74 s in RelWithDebInfo). Scenes come from `tests/testkit/mesh_scenes.h` and
`src/geometry/analytic_field.{h,cpp}`:

- **sphere** (h = 0.05, radius 1, 7,584 vertices): watertight, manifold, one component, chi 2, no duplicate
  vertices or triangles, no degenerate triangles, max radial error 0.0058 voxels (mean 0.0021), min dot of
  the vertex normal against the analytic normal 1.000, volume error 0.15 %, positive signed volume.
- **box** (h = 0.05, half extents 0.6): no vertex inside the box beyond tolerance, every vertex on the
  surface, watertight, chi 2, 6,908 triangles against 6,912 expected from `2 * area / h^2`, volume error
  0.26 %.
- **torus** (h = 0.035, R = 0.7, r = 0.25): genus 1 (chi 0), watertight, max radial error 0.017 voxels,
  volume error 0.40 %.
- **saddle**: the smooth sheet `z = x^2 - y^2` is crack free (every open edge has an endpoint on the window
  border), manifold, chi 1, no degenerate triangles; the crossing saddle `x*y + 0.01*(x + y)` produces 94
  alternating faces resolved by the decider and stays manifold and crack free; the same saddle intersected
  with a cube is watertight with one component.
- **ambiguous cell**: a hand-built 2x2x2 block with corner values `6, -2, -4, 1, 5, 5, 5, 5` whose z face
  has saddle value `-2/13`. The decider cuts off the positive corners and yields a six-crossing loop
  (4 triangles); the naive magnitude rule cuts off the negative corners and yields two 3-cycles
  (2 triangles) on the same six crossings.
- **thin plate** (h = 0.025, thickness 0.06): closed, chi 2, both sheets present with equal area
  (2,302 triangles each), and no vertex inside the footprint moves off `|z| = halfThickness`.
- **two components**: exactly 2 components, chi 4, volume error 0.44 %.
- **open sheet and unknown**: the supported disc has 156 legitimate boundary edges, all vertices on
  `z = 0`, no geometry outside the disc, chi 1; an unsupported box in free space next to a sphere leaves no
  vertex behind while the sphere stays watertight.
- **exact zero**: a plane exactly on a sample plane gives identical results on two runs, no duplicate or
  degenerate triangles, deviation 0 from the plane, chi 1.
- **brick seams**: the same sphere from one 48^3 block, from 8^3 blocks and from 7^3 blocks gives the same
  vertex and triangle count, bit-identical positions and normals (max difference 0), identical triangle
  indices and identical topology.
- **huge offsets**: a sphere 1e6 voxels from the origin matches the centered sphere within 5.2e-10, and a
  sphere 3e9 voxels out keeps max voxel index 3,000,000,020 (beyond int32) with 0.0058 voxels radial error.
- **PLY round trip**: 2,688 vertices / 5,372 triangles re-read with max position error 2.9e-8, normals
  3.9e-8, identical indices, still closed and consistently wound; an out-of-range index, a non-triangle
  face and a missing file are rejected.
- **free space policy**: free space that holds the saturated value +1 replaces it without changing the mesh
  (bit-identical); free space reaching into crossing cells keeps the mesh closed when accepted and leaves
  3,960 open edges when dropped; dropping it is never silent.
- **validation**: non-finite iso, `minFreeCount = 0`, zero voxel size, an empty window, a non-positive
  radius and an out-of-range PLY index are rejected; an empty field yields an empty mesh.

Measured on the analytic shapes
([benchmarks/mesh/t021-analytic.json](../../benchmarks/mesh/t021-analytic.json), RelWithDebInfo,
13th Gen Intel Core i5-13600K): all 12 runs (sphere, box, torus at resolution 48, 64, 96, 128) are
watertight, manifold, outward wound with 0 boundary and 0 non-manifold edges and the analytic Euler
characteristic, and the volume error halves with resolution (sphere 0.150 % / 0.076 % / 0.031 % / 0.017 %;
box 0.093 % / 0.048 % / 0.019 % / 0.010 %; torus 0.641 % / 0.329 % / 0.133 % / 0.071 %). At resolution 128
the sphere is 67,824 vertices / 135,644 triangles with 0.0020 voxels max extraction error in 0.36 s, the box
86,400 / 172,796 with 0 voxels error (planar faces are exact) in 0.35 s, and the torus 41,720 / 83,440 with
0.0072 voxels in 0.33 s. The analytic shape functions are graphs over the grid near their surfaces, so they
never produce an alternating face (`ambiguous_faces = 0`): the decider is exercised by the saddle and
single-cell tests instead.

**Limits.** One resolution level only: no balanced octree, transition cells or dual-contouring comparison
yet. Interior-ambiguous cells are resolved by fanning the crossing loop rather than by an MC33 body
decider, which is manifold, crack free and topologically a genus-1 patch for the checkerboard case, but the
fan can fold inside that single cell. The field is treated as a scalar with iso 0 (the T020 projective TSDF
convention); no bisection refinement of the crossing on a learned field and no multi-modal disagreement
handling. The PLY reader accepts only binary little-endian float32 positions with optional normals and
confidence and `uint32` triangles. There is no cleanup stage yet (duplicate/degenerate removal, winding
repair, hole filling, simplification), no GPU extraction and no chunked streaming to disk: `arcmesh extract`
writes the whole mesh in one pass.

## Adaptive extraction

Uniform resolution in local active bricks first. For multiresolution cells use balanced octree and transition cells (Transvoxel-like) or adaptive dual contouring with consistent face ownership; never independently mesh adjacent levels then weld arbitrary nearest vertices. Dual contouring uses Hermite samples `(intersection p_i, normal n_i)` and minimizes QEF `Σ(n_i·(x-p_i))²`; solve small regularized least squares, constrain cell to avoid runaway vertices; handle rank deficiency. Good for sharp features, but nonmanifold cases and thin sheets require testing. Compare to MC at same triangle count and geometric error.

## Cleanup is not geometry invention

Remove zero-area/duplicate triangles, invalid indices, tiny disconnected fragments **only when low support**, repair inconsistent winding, report nonmanifold edges/vertices, boundaries and self-intersections. Preserve confidence through remesh, smoothing and simplification. Do not delete small legitimate structures just because component count is large.

The W29 opt-in implementation is `--extract-component-support` (requires
`--extract-min-weight W`, or `--consistency-soft`). It keeps the largest
component by area unconditionally and measures every other component with two
independent evidence sources: the area-weighted median of each face's minimum
integrated voxel weight, and the area-weighted median of each face's minimum
number of independent depth maps that agree with the field within the
truncation. A disconnected component is kept when either median meets the
frozen floor (`W`, and at least 2 views respectively); it is removed only when
both are below. The pass never fills a gap, never moves a retained vertex and
records the before/after component count, removed faces/vertices/area, support
of every component and the retained support reason in `extract-support.json`.
Default extraction is unchanged when the flag is absent. Use topology-aware local smoothing and feature-preserving simplification (quadric error metrics, lock boundaries/sharp edges/UV seams as appropriate). Report raw and cleaned geometry metrics; keep high-res archive and generate optional LODs. A watertight mode may fill holes with constrained triangulation or Poisson, but mark filled faces as inferred and produce separate measured-only export.

## Extraction confidence

Every face/vertex should store number of independent supporting views, angular diversity, positional σ or calibrated confidence, residual and provenance (TSDF, neural-supported, inferred). Interpolate continuous fields conservatively, not confidence averaging across unknown regions. For comparison, sample meshes uniformly by area, not vertices (density bias). Avoid inflating precision by exporting excessive triangles; resolution tied to pixel footprint and uncertainty.

## Tests

Analytic sphere (radius and surface normals), box sharp edges, torus/genus, saddle, thin plates, multiple disconnected components, open sheet, exact zero grid corner, equal-resolution brick seams, transition-level seams, huge coordinate offsets and unsigned integer overflow. Verify manifoldness and no cracks for analytic closed surfaces; open observed boundaries legitimate. Compare extraction error separately from learned field error. Validate glTF/PLY index ranges and winding with external viewer and validator. Native GPU scan and generation must match CPU reference on small grids.
