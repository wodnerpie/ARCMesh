# Mesh-first surface representation: sparse residual SDF

## Baselines and research hypothesis

Keep three interchangeable surface backends: classical TSDF (always available); global multiresolution hash-encoded SDF (Neuralangelo-inspired); and proposed **sparse adaptive residual SDF** for high-resolution local reconstruction. Compare all on fixed geometry metrics. Do not assume the third is better merely because it is novel.

A signed distance function f(X) is zero on the surface, positive in free space and negative inside a closed solid. In an open or thin observed surface, global inside/outside may be undefined; use a locally oriented narrow band and a known/unknown mask. TSDF is projective distance, not necessarily a proper Euclidean SDF. Convert/initialize using near-surface oriented constraints or local re-distancing where valid.

References: [NeuS](https://github.com/Totoro97/NeuS), [Neuralangelo](https://research.nvidia.com/labs/cosmos-lab/neuralangelo/), [Instant-NGP](https://github.com/NVlabs/instant-ngp), [Voxel Hashing](https://www.graphics.stanford.edu/~niessner/niessner2013hashing.html).

## Global hash SDF reference

For each level l, scale normalized position to grid resolution N_l, fetch 8 vertex feature vectors, trilinearly interpolate, concatenate all levels with coordinates, and evaluate small MLP. Proposal: L=12–16, F=2–4 features/level, log2 table cap 17–19, base grid 16, finest resolution determined by sampling and scene evidence, 2–4 layers width 32–64, softplus or another tested smooth activation. Output scalar f and optional compact appearance features. Color head uses position/geometric features/normal and controlled view direction; geometry network itself must not depend on camera ID/direction. Start from coarse shape or TSDF rather than random empty volume.

Hash collisions are accepted approximation but can couple unrelated locations; at coarse levels use dense grid if small, fine levels hash; log collision statistics and test alternatives. Do not let table index integer overflow change CPU/GPU hash parity. Initialize weights and features deterministically, activate levels progressively. Optimize grid/MLP separate learning rates, retain FP32 masters. Hash interpolation derivatives must be tested at cell boundaries.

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
