# Per-scene optimization and quality-driven compute allocation

All quantities in this page are **proposals**; run ablations to choose schedules. The scene optimizer starts from locally fused evidence, not pretrained scene weights. Its field/appearance parameters are distinct from globally learned stereo weights. Keep an immutable initial mesh/pose/depth checkpoint and a validation subset of images.

## Phase schedule

| Phase | Trainable state | Data and objective | Exit criterion |
|---|---|---|---|
| S0 | base TSDF and coarse field | trusted depths, normals, free-space; fit distance signs | initial field matches observed surface; ray tests |
| S1 | low-res hash/brick features + MLP | depth anchor, robust color, eikonal, silhouette if reliable | stable depth/opacity; no collapse |
| S2 | progressively finer features | native-resolution ray patches, targeted thin/edge details, normal agreement | geometry proxy improves and no validation degradation |
| S3 | small pose/exposure updates alternating field | anchored BA residual + photometric consistency | pose validation improves; re-fuse if needed |
| S4 | fine local residual and mesh | full-res support, explicit refinement, remesh | better geometric metrics, no topology damage |

Start with 2–8k rays/microbatch, 32–96 samples/ray as sweep seeds; accumulate to 8–32k effective rays only when memory and throughput allow. Numerical gradients add up to six extra field queries per sampled point; subsample Eikonal/curvature points and batch offsets. Coarse stages use low-res images; fine stages prefer native tiles. Reference Neuralangelo requires ≥24 GB by default; this design specifically reduces saved activations and global volumes, not a direct config port ([FAQ](https://github.com/nvlabs/neuralangelo)).

## Compute allocation

Maintain tile/brick quality statistics: camera angular support, uncertainty, depth disagreement, residual, thin-edge indicator, resolution footprint, stale update count, validation gap. Sample using bounded score mixing e.g. 50% uniform across eligible views/regions, 30% uncertainty or residual, 20% hard/edge exploration (initial heuristic). Normalize importance sampling if optimizing an unbiased fixed objective; otherwise explicitly treat as adaptive objective and evaluate separately. Use minimum allocation for every observed region; high confidence may be wrong. Prioritize camera registration or depth re-estimation when residual stems from pose, not more surface iterations.

Adaptive resolution: split bricks when surface evidence is consistent across views, residual remains structured, and voxel size exceeds resolvable footprint; avoid allocating fine detail to noise/texture-only residual. If uncertainty high due to missing views, report rather than refine indefinitely. Balance octree and keep overlap; refresh global coarse anchors. For very large scenes, solve overlapping submaps and global consistency periodically.

## Convergence and rollback

Record train losses, held-out view errors, independent depth/track checks, free-space violation, supported mesh area, predicted normals and geometry diagnostics. Save candidate state at safe intervals. Compare each new phase to previous accepted checkpoint; roll back if geometry proxies worsen, coverage collapses, pose shifts exceed trust region or numerical errors rise. On datasets with independent geometry in development validation, use those metrics to select schedule; final test remains untouched. For production real scene without true mesh, use proxy diagnostics and disclose uncertainty. Do not claim proxy score proves correctness.

## Advanced research

Local trust-region pose/geometry alternation, uncertainty-aware Hessian approximations, multigrid coarse-to-fine optimization, sparse region-specific embeddings, mesh-field consistency loop, learned update proposals from locally generated residuals. Test each independently. Keep scene optimization local and resumable; never silently update shared global weights on a test scene, which would contaminate future evaluation.
