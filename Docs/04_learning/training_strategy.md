# Training on one Arc A770 from scratch

The project has two distinct optimizers. The **global** optimizer trains reusable image matching and stereo networks on many scenes, initially random weights. The **scene** optimizer fits a surface representation to each incoming image set, initialized by geometry. Both run locally on the same card; do not conflate training curves with test-time reconstruction. A geometry-only pipeline is useful even before learned weights exist.

## Strict data policy

Allowed: raw RGB, EXIF/calibration metadata, camera poses and tracks computed locally from RGB, classical local MVS pseudo-depth, self-supervised cross-view image warping, locally trained EMA teacher derived only from prior local weights. Supplied ground-truth depth or meshes are **excluded from all strict training**, including model selection if using final test data. Synthetic geometry is reserved for unit tests and separate validation; optional labeled synthetic training is a distinct, clearly flagged experimental track, not a stealth relaxation. No externally trained descriptors, image backbones or semantics; audit all dependency defaults and weight loading. Dataset camera poses computed elsewhere from RGB may be used in a separate convenience track; strictest reproducible track recomputes them locally.

## Curriculum

| Phase | Local signal | Training objective | Exit gate |
|---|---|---|---|
| L0 | synthetic analytic test scenes, CPU references | test math/gradient only, no learned production weights | reliable native forward/backward |
| L1 | local SfM inlier tracks, classical descriptors, augmentations | compact feature/descriptor head; correspondence and invariance | matching improves registration on unseen scenes |
| L2 | confident classical MVS, calibrated RGB | compact depth/normal hypothesis scoring and updates | improves independent geometry and depth coverage |
| L3 | cross-view warp/cycle, independent held-out views, uncertainty | reduce pseudo-label bias; joint learned refinement | improves held-out geometry without confidence collapse |
| L4 | hard example replay across domains | robustness, calibration, sparse-view/weak texture | no domain regression beyond predefined limits |
| L5 | local surface residual optimization | per-scene fit, optionally learn small shared field initialization | geometry improves vs TSDF on locked validation |

Start on tens of scenes and tiny crops, overfit one training scene deliberately to verify gradients. Grow to hundreds/thousands of *distinct* scenes only if quality per GPU-hour continues improving. Avoid training on millions of near-identical adjacent video frames. Set step budget from measured throughput, not from arbitrary epochs. Save training/validation curve, effective batch, samples seen, GPU hours and peak allocation. Suggested exploratory steps: 1k smoke, 10k pilot, 50k–200k only after positive pilots, no promised performance.

## Batch composition and sampling

One sample is a scene, reference view and calibrated source views with overlapping support. Choose 3–5 views initially, diverse baselines and source selection. Crop reference at 256–512 pixels and project source ROI with range/halo; maintain correct K and pixel coordinates. Batch size may be 1 scene/microbatch; accumulate to 4–16 effective samples after measuring. Use deterministic counter RNG and scene-balanced sampling, not pixel-rich scenes dominating. Mix easy, medium and hard; include textureless, exposure, small baseline and repeated-pattern cases but don't overwhelm early training. Independent held-out images for training losses must be distinguished from final validation/test. For generalizable evaluation split by physical scene/object/site, not frames.

## Pseudo-label hygiene

A classical teacher can be wrong. Build target depth only when independent views agree, geometry is well-conditioned, free-space and reprojection checks pass. Store teacher version, support and estimated σ. Do not select labels with the student alone. Use teacher as soft prior, not an absolute target; keep an independent geometric signal and monitor bias toward smooth surfaces. EMA teacher may stabilize training; ramp consistency only after warmup, stop-gradient target, require coverage, and compare to no-EMA baseline. Do not self-train indefinitely on unchecked reconstructed output.

## Scaling strategy

For compact modules (1–10M parameters proposal) optimizer storage is modest; activation/cost volumes dominate. Train low-res features with XMX and checkpointed recurrent blocks; full-res patch refinement can be classical or small network. Increase width/depth and crop size only after ablations. Avoid expensive full-image cross-view transformer. Use sparse local attention and block-recurrent aggregation if gains justify implementation. An ambitious future locally learned field initializer could predict local SDF residuals from image feature projections; no full 3D transformer until strong baseline.

## Checkpoints and accounting

Save global weights, FP32 optimizer moments, scheduler, RNG/sample state, train split hash, data version, training config, compiler/device tuple, code hash and scaler state; atomic checkpoint. Resume exactly in deterministic mode. Separate per-scene checkpoints. Use time-budgeted experiments, early stopping on predefined validation criterion, multiple seeds for high-impact choices. Reference CPU math and tiny SYCL tests before long runs. See [losses](losses.md), [training runtime](native_training.md), [datasets](../06_data/datasets.md), [experiments](../07_validation/experiments.md).
