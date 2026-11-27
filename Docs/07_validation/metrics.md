# Evaluation: geometric accuracy first

A frontier claim must be demonstrated, not presumed. RGB image loss is a useful optimization objective, but the inverse problem is underdetermined. Independent geometry or known measurements are essential for proving improvements. See [ETH3D](https://eth3d.ethz.ch/), [Tanks and Temples](https://tanksandtemples.org/), [DTU dataset](https://roboimagedata.compute.dtu.dk/?page_id=36).

## Geometry metrics

For independently sampled reconstructed surface points P and ground truth Q (or exact reference surface), use nearest distances `d(p,Q)=min_q ||p-q||`. Accuracy = mean/median distance P→Q; completeness = Q→P. Report both plus percentiles (90/95), not just symmetric Chamfer. Specify whether Chamfer uses squared or unsquared distances and normalization. Sample triangles proportional to area at fixed density/seed, or use point-to-triangle distance where protocol permits; vertex-only sampling biases dense meshes. Apply official benchmark masks, observation volumes and outlier truncation exactly. Log both raw and protocol-filtered metrics.

At threshold τ, precision = fraction P within τ of Q; recall = fraction Q within τ of P; F-score = `2PR/(P+R)` with zero convention when denominator zero. Use multiple thresholds in physical units when scale known and normalized scene units otherwise; report curve rather than cherry-picked τ. Normal consistency via angular error on valid nearest surface correspondences; use signed vs unsigned orientation explicitly. Thickness/edge detail, connected components, boundary and nonmanifold edges, self-intersections, triangle quality and observed surface recall matter beyond F-score. A watertight mesh can be inaccurate; open measured mesh can be correct.

## Alignment and camera metrics

Use known calibration/benchmark alignment where provided. For scale-ambiguous reconstruction align with a single Sim(3) from camera correspondences or designated reference anchors; evaluate on independent surface points. If benchmark requires ICP, follow official protocol and report alignment method; do not optimize per component or per region to hide drift. Metric-scale input must not receive arbitrary scaling unless explicitly reported separately. Rotation error angle from relative rotation; translation direction and camera-center error after allowed global alignment; focal/distortion error on synthetic or calibrated data. Report registered views and failure rate. BA reprojection error in original pixel units with median/p90/p95, track count/length and angle. Low reprojection doesn't guarantee correct 3D.

## Without ground-truth geometry at inference

| Proxy | Useful signal | Limitation |
|---|---|---|
| Reprojection/track residual | camera and sparse consistency | repeated texture and wrong scale can pass |
| Independent depth cycle | multi-view agreement | common bias and shared teacher can pass |
| Free-space violations | contradictions to visible front surfaces | only observed rays constrain |
| Silhouette IoU | contour agreement | visual hull misses concavities |
| Hold-out PSNR, SSIM | view appearance consistency | flexible colors hide geometry |
| Angular coverage/support | evidence strength | not correctness probability by itself |
| Confidence calibration | measured risk on labeled dev sets | domain shift |

Hold-out views are never used in scene optimization or pose estimation dependent on their images if testing strict novel-view geometry; estimate their poses independently or use fixed calibrated camera truth, report method. For some public protocols poses are provided; record that. PSNR `10 log10(MAX²/MSE)` with defined range, masks and color space; SSIM implementation fixed. LPIPS uses pretrained weights in standard implementations; do not include it in strict native training. It may be an external evaluation-only comparison if explicitly permitted; use classical image metrics by default.

## Runtime and hardware

Report total time including preprocessing, CPU/GPU split, cold and warm runs, training GPU-hours separately from inference, peak tracked allocation and WDDM usage/budget, OOM/reset/failure rate, image/mesh resolution and texture size. Compare quality at equal time and equal quality at different times. For optimization tests log XMX evidence, compute/transfer overlap, GPU event times and end-to-end times. Never exclude failed scenes from aggregate without reporting them. Report median and distribution per scene/domain with bootstrap intervals or repeated runs where appropriate; avoid only pooled pixel averages.

## Scorecard schema

Every experiment records algorithm/commit, env/data/split/config hashes, seed, scenes attempted/succeeded, alignment protocol, thresholds and units, accuracy/completeness/F-score, depth/pose/normal metrics, coverage/confidence, topology, photo metrics, elapsed seconds, peak memory, GPU hours, artifacts and failure codes. Store JSON/CSV plus raw per-scene values. A release must have a locked test report and explicit comparison to prior version; no unverified 'state of the art' claim.
