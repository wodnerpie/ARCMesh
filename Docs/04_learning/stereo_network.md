# Compact adaptive stereo network: proposed flagship learned module

Design to match or exceed classical depth at fixed local compute through geometry-aware learning, not to hallucinate shape from single images. Inspiration: [PatchmatchNet](https://github.com/FangjinhuaWang/PatchmatchNet), [IterMVS](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_IterMVS_Iterative_Probability_Estimation_for_Efficient_Multi-View_Stereo_CVPR_2022_paper.html), [DiffMVS](https://github.com/cvg/diffmvs), [unsupervised MVS](https://tejaskhot.github.io/unsup_mvs/). Proposed architecture not a published performance claim.

## Tensor contracts and model v0

A training batch carries one reference RGB tile with halo, M source ROIs, relative camera transforms, depth range and masks. Features at 1/4 and 1/8: channels 32/64, optional shared matching encoder. Store NHWC or packed blocked layout selected by actual oneDNN/XMX profile, not both indefinitely. Coarse stage: 32–64 inverse-depth planes, 4–8 groupwise correlation channels, 3–5 selected views; streaming aggregation yields top 2–4 modes, expected inverse depth, uncertainty and support. Fine stage: 8–16 hypotheses around modes with scale tied to uncertainty; include exploration hypotheses. Recurrent state e.g. 32 channels per reference pixel and 4–8 updates, shared weights. Native-resolution residual patch scoring and classical geometry update near edges. Parameter target 2–8M excluding optional matcher; actual count from implemented layers. These ranges are sweep seeds.

### Per-iteration update

```
features_ref, features_src = encoder(images)
state = init_from_coarse_sweep_or_classical_depth()
for iter in 0..T-1:
    hypotheses = generate(state.depth_modes, state.sigma, neighbors, global_proposals)
    cost = streamed_warp_correlate_reduce(hypotheses, features, cameras, masks)
    context = concatenate(cost_summary, image_features, classical_cost, state)
    state = recurrent_update(context)   # ConvGRU or simpler gated residual
    state = enforce_depth_range_and_keep_alternative_modes(state)
return depth, normals_or_gradients, uncertainty, support
```

Learned view weights require visibility priors and minimum support. Cost volume uses explicit calibrated projection, so learnable operations cannot choose arbitrary pixels. For high-res boundary detail, add a small refinement head conditioned on high-frequency image features, actual patch costs and confidence; reject texture-copy artifacts via geometry consistency. Predict normals from local depth gradients or a supervised-from-geometry head; maintain orientation convention. Confidence output calibrated on geometric held-out errors, not just softmax maximum.

## Differentiability and memory

Warp bilinear backward for features and depth, with analytic derivatives of projective transforms. Discrete top-k and neighbor proposal selection are not everywhere differentiable; train continuous scores/distributions before hard selection, stop-gradient selected indices, compare soft relaxations only if stable. Mask visibility changes near occlusion boundaries; use differentiable bilinear inside valid ROI and explicit nondifferentiable visibility gating. Recompute cost tiles during backward (activation checkpoint), checkpoint recurrent states every few steps and truncate recurrence only as explicit ablation. Online softmax stable recurrence tracks logsumexp and weighted moments; backward recompute probabilities. Do not assume a detached cached feature tensor gives encoder gradients.

## Training stages

Train using high-confidence classical depth and real-image multi-view losses, first coarse depth then recurrent local updates. Randomly perturb starting depth to teach recovery; sample plausible alternate modes, do not train only perfect teacher initialization. Gradually reduce teacher weight and test generalization; add consistency across photometric perturbation and source subset. No imported depth/semantic teacher. When pose error dominates, stop depth training and repair SfM; joint pose/depth learning without anchoring can collapse.

## Advanced research experiments

- Epipolar sparse attention: correlate bounded search bands at coarse level and transfer calibrated geometry; compare to groupwise correlation.
- Multi-hypothesis posterior: mixture logits and uncertainty, robust median/mode decisions; avoid averaging two surfaces into a false one.
- Conditional denoising refinement: tiny recurrent noise-conditioned depth update inspired by DiffMVS; always condition on observed costs and evaluate genuine geometry improvement.
- Hard-region scheduling: adaptive number of iterations/resolution based on uncertainty; explore random regions too to prevent overconfident errors.
- Shared image encoder with matching: may save memory and improve generalization, or cause conflicting gradients. Compare frozen independent modules and joint training.

## Success condition

On held-out scenes, reduce depth error and improve completeness at same evidence thresholds versus classical MVS. Verify no loss on thin structures or high-res edge alignment, report inference/training peak memory, GPU hours, and image registration impact. Keep classical fallback and choose learned/classical depth per pixel using independent cross-view agreement. A prettier rendered image is not the success metric.

## T032: calibrated warp reference

`warpCalibrated` in `src/nn/warp.{h,cpp}` pulls one source feature plane stack into a reference grid at per-pixel camera-z depth. It uses the existing camera models, relative pose and analytic Jacobian in double precision and returns FP32 values plus a detached in-frame mask. Backward scatters bilinear weights into the source features and differentiates projection through depth. Invalid pixels contribute exactly zero; the mask does not estimate occlusion.

`arcmesh_nn` verifies identity and collapsed edges, a known half-pixel translation and its depth gradient, zero masked gradients and the distorted-camera chain. The distorted fixture compared 105 feature/depth components to central differences at step `0.005` in both presets: worst relative error `2.50e-4`. This is the CPU numerical reference, before correlation, stereo training, and A770 warp verification.

### Stereo costs and classical pseudo-depth

`groupwiseCorrelation` scores a single depth hypothesis per group; use the warp mask to distinguish unsupported pixels from zero correlation. `maskedRgbCharbonnier` averages only valid pixels and refuses an empty mask. Invalid pixels are zeroed before residual arithmetic, and the robust loss is exactly zero for an exact match. A joint 48-component gradient check through warp and both costs had worst relative error `9.79e-4` in both Windows presets.

`filterStereoPrior` keeps native plane-sweep camera-z labels only when the sweep supports them with at least two views, the best cost is at most 0.35, and the runner-up costs at least 0.005 more. Two distinct source depth maps must also agree within 3% camera-z and a one-pixel geometric round trip. Source views are chosen from the same reconstruction; overlapping source sets make this pseudo evidence, not ground truth.

```bat
cmake --build --preset windows-relwithdebinfo --target arcmesh_stereo_prior
build\windows-relwithdebinfo\arcmesh_stereo_prior.exe RECONSTRUCT_DEPTH_DIR NEW_RUN_DIR 66 59 62 67 70
```

On five views of the [RGB-only T031 training capture](matching_network.md#t031-reference-and-pilot-data), native reconstruction (`--views 59,62,66,67,70 --sources-per-view 4 --planes 40 --patch 2 --min-support 2 --scale 0.125`) yielded 49,749 valid sweep pixels across 63,750 positions. The confidence gate retained 30,627, and cross-view checks retained 14,031 (22.0% of the grid). Per-view accepted counts for those IDs were 1,266, 2,194, 3,565, 3,473 and 3,533. Sparse counts describe supervision coverage; the filter has not improved the underlying depth values. The `prior.depth` format remains camera-z and the tool reports input and output hashes.
