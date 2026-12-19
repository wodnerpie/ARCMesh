# Evaluation: geometric accuracy first

A frontier claim must be demonstrated, not presumed. RGB image loss is a useful optimization objective, but the inverse problem is underdetermined. Independent geometry or known measurements are essential for proving improvements. See [ETH3D](https://eth3d.ethz.ch/), [Tanks and Temples](https://tanksandtemples.org/), [DTU dataset](https://roboimagedata.compute.dtu.dk/?page_id=36).

## Geometry metrics

For independently sampled reconstructed surface points P and ground truth Q (or exact reference surface), use nearest distances `d(p,Q)=min_q ||p-q||`. Accuracy = mean/median distance P→Q; completeness = Q→P. Report both plus percentiles (90/95), not just symmetric Chamfer. Specify whether Chamfer uses squared or unsquared distances and normalization. Sample triangles proportional to area at fixed density/seed, or use point-to-triangle distance where protocol permits; vertex-only sampling biases dense meshes. Apply official benchmark masks, observation volumes and outlier truncation exactly. Log both raw and protocol-filtered metrics.

At threshold τ, precision = fraction P within τ of Q; recall = fraction Q within τ of P; F-score = `2PR/(P+R)` with zero convention when denominator zero. Use multiple thresholds in physical units when scale known and normalized scene units otherwise; report curve rather than cherry-picked τ. Normal consistency via angular error on valid nearest surface correspondences; use signed vs unsigned orientation explicitly. Thickness/edge detail, connected components, boundary and nonmanifold edges, self-intersections, triangle quality and observed surface recall matter beyond F-score. A watertight mesh can be inaccurate; open measured mesh can be correct.

## Object release comparison against the local reference

The object release target is to match or beat the local photogrammetry reference on the same captures. The active development reference is CPU COLMAP 4.2.1 for alignment plus OpenMVS 2.4.0 for dense reconstruction, meshing, and texturing, qualified on the [Chocolate Dragon pilot](../09_roadmap/metashape_object_baseline_spec.md). Qualify the exact settings on independently measured development objects before locking the release cohort. ARC Mesh parity is unverified. Reference outputs are evaluation inputs only. The earlier RealityScan attempt remains [historical evidence](../09_roadmap/realitycapture_object_pilot_spec.md).

Fix the comparison on development data **before** the held-out run, then leave it alone:

- **Development phase.** Choose a typical object capture from development captures, and freeze the metric set, tolerances, settings and comparisons together with the ARC Mesh commit, environment lock, qualified reference version, backend and presets recorded verbatim. The held-out object cohort is separate from the captures used to set those numbers.
- **Inputs.** The identical RGB set per capture, with the same images and the same colour handling. Neither tool receives extra views, masks, poses or scale bars unless the other receives the same information.
- **Registration.** Report registered and attempted images, failure reasons and the camera graph, including runs that register nothing. A run is not re-run until it looks better.
- **Alignment.** Apply the same documented [alignment protocol](#alignment-and-camera-metrics) to both tools' outputs; never align per region or per component.
- **Geometry.** Score both tools against independent geometry where available, then compare accuracy and completeness (mean/median/p90/p95 and the frozen thresholds in physical units where scale is known). Report detail and topology separately: small-feature recall, thin-feature integrity, triangle count and density, connected components, boundary and non-manifold edges, self-intersections. Agreement between the two tools alone does not establish accuracy.
- **Appearance.** Texture sharpness, seam continuity, colour error and held-out view metrics at the frozen resolution, reported separately from geometry.
- **Time, memory and hardware.** Wall time per stage and end to end, peak VRAM and WDDM budget, CPU/RAM class, and the versions and hardware on both sides. The product plans for roughly ten minutes to four hours per capture depending on quality mode; that band is a planning figure and the measured per-stage times replace it.
- **Responsiveness.** The desktop probe result for the corresponding quality mode, reported with any timeout or probe loss in either lane.

Report every final row, including failures and captures where the reference wins, and score the frozen metric set once. After the held-out run, no new weights, thresholds, exclusions or per-metric aggregation may be introduced; the results are recorded in the repository's run and benchmark evidence, not promised for external publication. Local synthetic and analytic cases remain correctness tests, not quality evidence, and one object is never reported as object-class parity.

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
