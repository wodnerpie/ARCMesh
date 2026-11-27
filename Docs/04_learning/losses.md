# Self-supervised objectives and failure prevention

Use calibrated RGB and independent geometric checks as supervisory signals. References: [Unsup MVS](https://tejaskhot.github.io/unsup_mvs/), [U-MVSNet](https://openaccess.thecvf.com/content/ICCV2021/html/Xu_Digging_Into_Uncertainty_in_Self-Supervised_Multi-View_Stereo_ICCV_2021_paper.html), [NeuS](https://github.com/Totoro97/NeuS). Equations use positive free-space SDF, camera-z depth and valid masks defined in [camera conventions](../03_geometry/cameras.md).

## Depth losses

For target pixel p, predicted z-depth D and source camera s, `q_s=π_s(T_sr D K_r^-1 p)`. Sample source image at q. Robust photometric residual `ρ(I_r(p)-g_s I_s(q)-b_s)` where exposure gain/bias are constrained estimates. Mix linear RGB Charbonnier `sqrt(x²+ε²)` (minus ε optional), SSIM/ZNCC on patches, gradient differences or census/feature residual. Use fixed classical features or locally trained non-collapsing descriptors; a learned feature loss alone can converge to constants. Compute only valid, unoccluded, non-saturated observations; robust mean/top-k with minimum support. Normalize by number/weights of valid pixels; record coverage and penalize degenerate low-coverage outputs. Independent source selection prevents selecting only a convenient view.

Cross-view geometry: project `X_r` into s, compare `z_s(X_r)` with independent `D_s(q)` (relative/log depth or uncertainty-weighted), reproject back and compare pixel location and normals. Distinguish nearer occluder from free-space violation. Detach target depth in a teacher/student pass or symmetrize with care to avoid both predictions drifting. Sparse SfM track depth anchors robustly if visible and reliable. Pseudo-depth loss only on filtered labels, in inverse/log depth with scale-consistent normalization. Edge-aware smoothness `|∇D| exp(-k|∇I|)` can favor texture copying; use modest weights, robust normal/curvature and explicit cross-view checks. Preserve sharp discontinuities.

Uncertainty: for residual e and predicted log variance s, `0.5 exp(-s)e² + 0.5s` is Gaussian NLL under model assumptions; clamp s and calibrate on independent error bins. Use robust variants if outliers. Confidence cannot simply multiply loss without penalty or minimum coverage, else predict zero everywhere. Uncertainty is not proof of correctness; monitor reliability diagrams and coverage-risk curves.

## Surface losses

- Rendered color residual on calibrated images, using robust photo term and mask, with explicit view-dependent appearance regularization. Fit geometry with view-independent appearance first; expand specular model only after depth stabilizes.
- Surface depth anchor: compare rendered expected depth or first surface hit against high-confidence independently fused depths; camera-z vs ray-distance conversion. Reject multimodal expected-depth misuse; use first-hit consistency or opacity distribution where needed.
- SDF near measured points: `|f(X_surface)|`, free-space `max(0, margin - f(X_free))`; negative inside behind surface only locally if evidence supports oriented closed surface. Unknown regions not forced negative. Do not use projective TSDF as exact Euclidean distance everywhere.
- Eikonal: `(||∇f||₂-1)²` sampled near surface and in observed free regions; regularizes geometry scale, not a guarantee of correct topology. Numerical finite difference or analytic spatial gradients; training analytic gradient loss requires mixed derivatives. Test derivative and scale dependence.
- Normal/curvature: align `normalize(∇f)` with oriented trusted normals; smooth second derivatives with robust edge weighting. Overregularization rounds sharp details; schedule and ablate.
- Silhouette: if reliable mask, compare ray opacity or mesh projected coverage to foreground, enforce background free space. A silhouette alone produces visual hull and misses concavities. Erode uncertain boundaries or weight with mask confidence.
- Pose/intrinsics prior: penalize deviation from robust SfM and hold fixed gauge; allow refinement only where cross-view validation and BA improve.

## Composite objective and starting policy

```
L = λphoto Lphoto + λcycle Lcycle + λpseudo Lpseudo
  + λanchor Lanchor + λsmooth Lsmooth + λunc Lunc
```

Surface has its own objective with depth, free-space, SDF, normal, eikonal and appearance terms. Normalize each loss by eligible sample count and units (local normalized coordinates); log raw and weighted magnitudes plus gradient norms. Do not copy numerical λ from a different scene scale or image encoding. Initial ablations: photo=1; each auxiliary λ in log-spaced `{0.01,0.1,1}` only after normalizing magnitudes; activate one at a time; surface regularization coarse-to-fine. These are exploratory proposals, not validated optimal values.

## Detect objective gaming

Always report valid pixel/visibility percentage, gradient norms, depth distributions, predicted confidence, surface coverage and independent geometric error. Low photo loss with worse geometry, all transparent rays, collapsed depth, arbitrary exposure, all-invalid masks or oversmoothed shapes is failure. Keep hidden camera views separate from training and internal scene optimization; evaluate final geometry against independently captured/scanned targets where available. Non-Lambertian, moving, dark and textureless surfaces violate color constancy. Robust loss can reject evidence but cannot replace missing observations.
