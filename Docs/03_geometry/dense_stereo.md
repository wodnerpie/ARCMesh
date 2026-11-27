# Native dense multi-view stereo (MVS)

The first major native GPU subsystem. It must work without any trained weights, then expose a pluggable learned score/refinement model. Core references: [PatchmatchNet](https://github.com/FangjinhuaWang/PatchmatchNet), [OpenMVS](https://github.com/cdcseacave/openMVS), [IterMVS](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_IterMVS_Iterative_Probability_Estimation_for_Efficient_Multi-View_Stereo_CVPR_2022_paper.html).

## Classical baseline

For each registered reference view, select 3–8 useful source views (initial proposal, not fixed optimal): enough covisibility, reasonable baseline, compatible scale, viewing direction and image quality. Prefer diverse baseline angles and visibility; keep a few backups. Estimate depth range from sparse tracks and neighboring cameras, robust quantiles plus expansion; global fallback for uncertain regions. Use inverse depth to sample planes more uniformly in disparity. At coarse resolution run plane sweep or PatchMatch over depth + normal hypotheses. Refine coarse-to-fine, upsample edge-aware, maintain several hypotheses for ambiguous pixels.

For candidate depth/plane, project a small patch into source views, bilinear sample in linear RGB or luminance; evaluate robust ZNCC/census/gradient/color scores. Normalize patch variance with epsilon and reject flat patches rather than mark them perfect. Aggregate best-k or robust weighted views with minimum support, angle weights and visibility; too aggressive min aggregation rewards accidental matches. Use geometric consistency of depth predictions across views in second passes. Evaluate occlusion with z-depth and forward/backward checks. Keep separate confidence for texture, support, ambiguity, consistency and triangulation uncertainty.

### PatchMatch update schedule

- Random inverse-depth and normal seeds plus triangulated/planar priors. Deterministic counter RNG by scene/view/pixel/iteration.
- Propagate nearby best plane hypotheses (transform plane properly into destination pixel depth), alternate checkerboard and multi-scale neighborhoods with ping-pong state. Don't read and write the same neighbor data racefully.
- Sample local perturbations decreasing with iteration, occasional global proposals to escape local minima. Score with current view selection; update depth, normal, score, second-best and source support.
- Forward and reverse geometry-consistency passes; stop based on converged objective and iteration limit. Filter only with recorded reasons; output uncertain depth separately.

## Architecture for A770

GPU kernels: precompute relative camera matrices, ray directions and image tiles; fused hypothesis projection→sample→score→view reduce; source tiles cached where local geometry allows; vector/ESIMD block loads; XMX for learned correlation of feature blocks. Use SoA for depth/normal/cost; patch scores may need wide accumulations. For highly irregular reprojections, benchmark texture/image sampler vs explicit USM gather and avoid expensive format conversion. Native-resolution refinement on 256–512px tiles with sufficient halos and source-region prefetch, no giant per-image cost volume. Tiles share boundary hypotheses or overlap; solve seams explicitly.

### Streamed cost aggregation redesign

A full D×H×W×C volume is expensive. Instead use a coarse sweep with depth slices, maintain per-pixel best candidates, online logsumexp/softmax moments (`m=max(m,l)`, rescale previous sums when max increases), and top-k modes. At fine levels sample K local hypotheses per mode with per-pixel spacing linked to estimated σ and baseline. Recurrent refinement state stores depth distribution summary, uncertainty, feature state and sparse candidate logits. Use streaming over source views and hypotheses; if 3D conv across depth is tested, tile along depth with overlap or use separable/2D recurrent regularizer. Training recomputes warp/cost tiles for backward to avoid storing every intermediate. Compare accuracy to a full-volume reference on tiny images; streaming must not discard important modes.

### Learnable components

Learn features, view weights and update rules from RGB-derived signals. Enforce physical warp and explicit camera geometry; the network may propose but not override evidence arbitrarily. Train at coarse tiles and evaluate full-res fine stage. Use groupwise correlations (dot products over channel groups), compact features and confidence. Include classical score channels so learned module can fail gracefully. See [model](../04_learning/stereo_network.md).

## Output and quality gates

Each depth tile stores reference ID, depth definition (z), normals in named frame, valid mask, support count, confidence/uncertainty, source IDs/weights, image scale and camera version. Fuse only when camera version matches; invalidate after pose updates or reproject with tested transform. Test exact depth on synthetic planes/slanted planes/steps, thin bars, occluded planes, repeated texture, exposure changes, invalid depth and near/far ranges. Compare to CPU brute plane sweep and independent OpenMVS when compatible. Log completeness and depth error separately; no benefit from throwing away all difficult pixels.
