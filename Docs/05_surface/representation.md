# Mesh-first surface representation: sparse residual SDF

## Baselines and research hypothesis

Keep three interchangeable surface backends: classical TSDF (always available); global multiresolution hash-encoded SDF (Neuralangelo-inspired); and proposed **sparse adaptive residual SDF** for high-resolution local reconstruction. Compare all on fixed geometry metrics. Do not assume the third is better merely because it is novel.

A signed distance function f(X) is zero on the surface, positive in free space and negative inside a closed solid. In an open or thin observed surface, global inside/outside may be undefined; use a locally oriented narrow band and a known/unknown mask. TSDF is projective distance, not necessarily a proper Euclidean SDF. Convert/initialize using near-surface oriented constraints or local re-distancing where valid.

References: [NeuS](https://github.com/Totoro97/NeuS), [Neuralangelo](https://research.nvidia.com/labs/cosmos-lab/neuralangelo/), [Instant-NGP](https://github.com/NVlabs/instant-ngp), [Voxel Hashing](https://www.graphics.stanford.edu/~niessner/niessner2013hashing.html).

## Global hash SDF reference

For each level l, scale normalized position to grid resolution N_l, fetch 8 vertex feature vectors, trilinearly interpolate, concatenate all levels with coordinates, and evaluate small MLP. Proposal: L=12–16, F=2–4 features/level, log2 table cap 17–19, base grid 16, finest resolution determined by sampling and scene evidence, 2–4 layers width 32–64, softplus or another tested smooth activation. Output scalar f and optional compact appearance features. Color head uses position/geometric features/normal and controlled view direction; geometry network itself must not depend on camera ID/direction. Start from coarse shape or TSDF rather than random empty volume.

Hash collisions are accepted approximation but can couple unrelated locations; at coarse levels use dense grid if small, fine levels hash; log collision statistics and test alternatives. Do not let table index integer overflow change CPU/GPU hash parity. Initialize weights and features deterministically, activate levels progressively. Optimize grid/MLP separate learning rates, retain FP32 masters. Hash interpolation derivatives must be tested at cell boundaries.

### T033: measured CPU/A770 reference (verified, not trained)

`src/nn/hash_grid.{h,cpp}` is the encoder: one trainable feature table per level, dense while the whole vertex lattice fits the slot cap and hashed above it, trilinear interpolation over the closed box, and an analytic backward pass. Its vertex address is one definition, so a device kernel copies it rather than re-deriving it. `src/nn/hash_sdf.{h,cpp}` is the field on top: a fixed 16-wide tanh residual over the concatenated features plus the raw position, added to an analytic coarse sphere centred at 0.5 with radius 0.25, `sqrt(|d|^2 + 1e-8)` inside the root. The sphere is a constant of the function and carries no parameters, so training would move only the residual; the initializer is analytic, not data, and an untrained field is not geometry. `spatialGradient` is a detached central difference of `evaluate` with a caller step, and a step that rounds back onto the same FP32 coordinate is refused instead of being returned as a zero derivative. `src/gpu/hash_sdf.{h,cpp}` evaluates and backpropagates the same field on the A770. Checks: `tests/nn/hash_grid_tests.cpp`, `tests/nn/hash_sdf_tests.cpp`, `tests/gpu/hash_sdf.cpp`.

Both Windows presets, targets `arcmesh_nn_tests` and `arcmesh_gpu_hash_sdf_tests`, tests `arcmesh_nn` and `arcmesh_gpu_hash_sdf`, literal `CMAKE_EXIT_0` and `RUN_EXIT_0`, on an Intel Arc A770:

- CPU spatial gradient against central differences: max component error `3.27587e-5`.
- Cold extraction of the analytic initializer, with the residual's output weight and bias zeroed and every leaf frozen: 24^3 voxel centres over `[0,1]^3`, one batched evaluation, an index bridge into `sampleField` whose rebuilt voxel centre is compared with every coordinate, then `extractSurface`. `672` vertices, `1,340` triangles, one component, Euler 2, no boundary, non-manifold or misoriented edges, max normalized radial error `0.000672417`, relative volume error `1.64342%`. This scores the initialization and the extractor, not a learned surface.
- A770 forward parity: max absolute difference `1.19209e-7` from the CPU field, both presets, up to 4096 positions, covering the strengthened residual and forced hash collisions.
- A770 backward parity: max absolute `9.53674e-7` across both presets and both fixtures, on all 8 default and 6 collided parameter `.grad()` blocks, with signed cotangents, repeated rows, an additive second call and zero tracked bytes. Elementwise bound `3e-5 + 3e-5*|cpu|`, absolute batch cap 512 points, FP32 atomic order may vary between runs.

```bat
.tools/build.cmd --build --preset windows-relwithdebinfo --target arcmesh_nn_tests
.tools/build.cmd --build --preset windows-relwithdebinfo --target arcmesh_gpu_hash_sdf_tests
.tools/build.cmd --build --preset windows-debug --target arcmesh_nn_tests
.tools/build.cmd --build --preset windows-debug --target arcmesh_gpu_hash_sdf_tests
.tools/run.cmd ctest --preset windows-relwithdebinfo -R "^arcmesh_nn$" -V
.tools/run.cmd ctest --preset windows-relwithdebinfo -R "^arcmesh_gpu_hash_sdf$" -V
.tools/run.cmd ctest --preset windows-debug -R "^arcmesh_nn$" -V
.tools/run.cmd ctest --preset windows-debug -R "^arcmesh_gpu_hash_sdf$" -V
```

Verified here means a bounded FP32 CPU/A770 reference and its tiny synthetic surface test. Not verified: sustained desktop behaviour under load (the runs are short and no timing in this result is a performance claim), integrated XMX, meshing or rendering of real reconstructions, training on real scenes, and any geometry-quality claim. No full-suite result is implied, and the exit gate below is unchanged and still unmet.

## Proposed adaptive residual field

```
f(X) = f_base(X) + b(X) * Δfθ(X, F_local(X), features(X))
```

`f_base`: sparse fused surface distance, optionally re-distanced; `b`: support gate based on observed bands, continuous taper at brick edges, fixed or tightly constrained; `F_local`: interpolated coarse shared features and fine brick features; `Δfθ`: small MLP residual bounded in early optimization (e.g. within a few local voxel widths, grow only on evidence). Far from supported geometry retain free-space and unknown semantics. Add a global coarse field or overlap residual to avoid disjoint bricks fitting independently. Gradually allocate high-res bricks using residual, uncertainty, sample density and thin-feature evidence. Do not remove low-confidence regions without testing support; allocate exploration budget for disconnected evidence or missing geometry.

### Brick and hierarchy contract

- Stable global key `(submap, level, ix,iy,iz)`, base origin/scale in FP64, local FP32. Store sample grid, feature vectors, trainable parameters, support mask, variance, free-space and overlap metadata.
- Balanced octree or sparse multilevel grid; neighboring levels differ by at most one where extracting mesh. Share canonical boundary features or blend continuous overlap with normalized weights. Require cross-brick continuity tests for value and normal; use continuity losses as needed.
- Stage active bricks and optimizer state into GPU arena; shared global MLP always resident. Eviction preserves master parameters and moments exactly; flush by events. Train overlapping bricks together periodically, not independently forever. Use block-aware sampling and sparse update semantics; checkpoint mapping from key to parameter offsets.
- Adaptive resolution based on projected pixel footprint and measured geometric uncertainty, not arbitrary 2048³ grid everywhere. Increase detail only where multi-view evidence supports it. Thin structures need fine resolution despite low support; targeted evidence search and visibility tests.

## Alternative representations

2D Gaussian disks can give rapid surface-like initialization, with rendered depth fusion as mesh path ([2DGS](https://github.com/hbb1/2d-gaussian-splatting)). Compare to SDF, especially memory and geometry, not only PSNR. Explicit mesh optimization is a strong final stage for high-frequency detail; topology changes are harder than SDF, so use SDF for initial topology. Unsigned distance field may help open surfaces but extraction, normals and sign ambiguity need separate research; never use ordinary Marching Cubes zero crossing for nonnegative UDF without an appropriate extraction method.

## Exit gate

On the same poses/depth initialization, show improvement in geometric F-score/accuracy/completeness and edge detail versus TSDF and global hash SDF under recorded memory/time. Test open surfaces, thin rods, brick seams, unknown regions, high curvature and scale changes. Compare equal time and equal quality curves. Do not ship adaptive field until simple reference is reliable.
