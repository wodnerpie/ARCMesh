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

### T032 pilot: measured result (verified, not promoted)

`src/nn/stereo_refiner.{h,cpp}` is the whole network: two padded 3x3 convolutions (6->8 with tanh, 8->1 linear) over the `(6,H,W)` evidence, then two applications of one bounded log-depth update to the initial camera-z grid. `src/gpu/stereo_refiner.{h,cpp}` runs both convolutions on the A770 and keeps that recurrence on the host, differentiating the caller's objective through it; `tests/gpu/stereo_refiner.cpp` compares the two paths. Measured worst A770-vs-CPU difference in RelWithDebInfo: `2.38e-7` on the refined depth and `1.53e-5` on the parameter gradients, against bounds `2e-5` and `3e-5`. This is a parity result, not a quality result.

`nn/stereo_evidence.{h,cpp}` builds the three-hypothesis evidence (inverse-depth scales 0.92, 1.0, 1.08) with the calibrated warp, and `tools/stereo_pilot.cpp` is the bounded runner: a 24x24 core with a 2-pixel halo (28x28, the reach of two padded convolutions), only cores holding at least 16 filtered prior labels, proposal scales of the same three hypotheses so a correction is taught rather than a copy of the same depth, mean squared relative residual on the pseudo labels, AdamW at `1e-3`, a fixed seed, and hard caps of 400 steps and 90 s. Unsupported pixels reach the recurrence as a positive placeholder while the evidence keeps them at zero, and the emitted artifact keeps every baseline-invalid pixel unchanged. Reproduce (`arcmesh_stereo_pilot` and `arcmesh_desktop_probe` are opt-in targets):

```bat
cmake --build --preset windows-relwithdebinfo --target arcmesh_stereo_pilot arcmesh_desktop_probe
build\windows-relwithdebinfo\arcmesh_stereo_pilot.exe train runs/t031-uco3d-denser.GuJ0gH/train/text data/t031-uco3d-pilot/train/frames-dense72 runs/t032-classical-depth-20261129T213015/capture/depth/66.depth runs/t032-prior-check.rX50Fc/view-66/prior.depth 67 NEW_RUN_DIR 200 28
build\windows-relwithdebinfo\arcmesh_stereo_pilot.exe predict runs/t032-eth3d-baseline-20261129T213916/electro_1s/model data/t032-eth3d-eval/rgb/electro_1s runs/t032-eth3d-baseline-20261129T213916/electro_1s/capture/depth/1.depth 2 WEIGHTS NEW_RUN_DIR
python tools/evaluate_stereo_pilot.py --grid NEW_RUN_DIR\depth.csv --calib data/t032-eth3d-eval/rgb/electro_1s/calib.txt --gt data/t032-eth3d-eval/labels_eval_only/electro_1s/disp0GT.pfm --mask data/t032-eth3d-eval/labels_eval_only/electro_1s/mask0nocc.png --scale 0.251046025
```

One training pair, view 66 from view 67 of the UCO3D capture: 200 steps in `3.103 s` inside the 28 s cap, peak `64,104` tracked device bytes of the 64 MiB owned budget, 27 of 28 cores eligible, loss column first `3.85e-3`, median `5.74e-3`, last `1.53e-5`. Each step scores a different core and proposal scale, so that column is not a learning curve and is not quoted as convergence. A 5 s idle baseline plus monitoring over the worker recorded 122 UI and 121 graphics samples, worst completed `2.90 ms` and `16.19 ms` in the load window, no sample at or above 50 ms and no non-ok event.

Two held-out ETH3D scenes, prediction only with the single snapshot, scored by `tools/evaluate_stereo_pilot.py` on the identical nocc-masked GT-eligible cells (predictions `d = f_x * baseline / Z`, no clipping, nothing tuned on these scenes):

| scene | scored / GT-eligible | MAE px, baseline -> refined | median px | fraction > 1 px |
|---|---|---|---|---|
| electro_1s | 12,854 / 13,482 (95.34%) | 2.512565 -> 2.532861 | 0.553536 -> 0.543507 | 31.95% -> 30.48% |
| terrace_2s | 8,757 / 9,240 (94.77%) | 1.230564 -> 1.241848 | 0.407284 -> 0.426910 | 19.87% -> 19.84% |

Both predictions ran at the artifacts' own scales (`0.251046025` and `0.251051893`, grids 180x109 and 179x109 - the level does not sit at a nominal 0.25), kept every valid flag, refined 100% of the baseline-valid pixels in the core interior and preserved 196 and 219 holes with `0` filled. The median and the >1 px fraction improve on `electro_1s`, while the mean error rises on both scenes and every `terrace_2s` statistic except the >1 px count gets slightly worse: this is not a quality win, and two scenes and 200 steps could not establish one. **Keep the classical sweep/prior stack; do not promote this refiner and do not tune on the two scenes.** Open: G4 integrated XMX and G5 learned quality. The pilot regresses filtered pseudo labels from fixed RGB evidence; it is not a multi-view correlation network, and no number here is an official ETH3D or leaderboard result. Measurements, provenance and reproduce commands: `benchmarks/learning/t032-stereo-pilot-a770.json`. The training pair is UCO3D (CC BY 4.0, pinned revision), the GT disparity and mask are ETH3D evaluation-only and are read by the offline evaluator alone.
