# Differentiable rendering and gradients

Reference [NeuS](https://github.com/Totoro97/NeuS) and [NeRF](https://www.matthewtancik.com/nerf). Implement a CPU scalar differentiable reference before fused SYCL. Here f>0 is outside; for a ray entering a surface, f decreases. Ray r(t)=o+td with normalized d; depth labels are camera-z, so convert.

## Ray construction and sampling

Undistort pixel, build camera direction, rotate to world, normalize, intersect scene bounds. Sample using stratified bins (counter RNG) then occupancy-guided near-surface refinement. Include uncertain and free-space samples; occupancy derived from TSDF/support and updated cautiously to avoid permanently excluding new surfaces. Keep min samples and random exploration. Sort samples by t; variable-length ray queues with prefix offsets. A first pass compacts samples by brick and count for XMX MLP efficiency; maintain inverse permutation for compositing. Limit per-dispatch work; bound total samples per microbatch.

## SDF to opacity

NeuS-style surface opacity may be implemented using logistic CDF `Φ_s(f)=sigmoid(s f)`, sharpness s>0; segment endpoints `f_i,f_{i+1}`. For entering surfaces, `α_i=clamp((Φ_s(f_i)-Φ_s(f_{i+1}))/(Φ_s(f_i)+ε),0,1)` (simplified discrete form; original NeuS estimates endpoints using normals/cosine annealing and sample interval). Do not copy signs from another convention. At an exiting surface the formula gives zero opacity; model cameras inside/open surfaces with orientation policy or alternative density. Stable sigmoid, positive parameterization of sharpness, controlled schedule; exact paper reproduction as reference before approximating. Include tests for flat SDF, single plane, sphere, tangency, multiple hits, rays starting inside and missed surface.

For alpha/color samples: `T_i=∏_{j<i}(1-α_j)`, `w_i=T_i α_i`, `C=Σ_i w_i c_i + T_end c_bg`, opacity `A=Σ_i w_i`. Expected ray depth `Σ w_i t_i / max(A,ε)` only valid when opacity sufficient and distribution unimodal; prefer first-hit or median/quantile for surface anchors. Avoid supervising background as a false surface.

## Reverse compositing derivation

Define tail color `B_{n}=c_bg`, `B_i=α_i c_i + (1-α_i)B_{i+1}`. For incoming pixel gradient g, `dL/dc_i = T_i α_i g` and `dL/dα_i = T_i dot(g, c_i - B_{i+1})`. This handles background without dividing by `(1-α)` near 1. Extend vector outputs for depth/opacity and chain normalized-depth derivative separately. Test gradient against double scalar finite difference, including opacity close to zero/one, background and variable ray length. Propagate alpha derivatives through CDF, SDF endpoints, grid and MLP. Treat hard clamps/masks and sample selection as piecewise-differentiable; stop-gradient discrete sampling, never pretend gradients through selection are exact.

Numerical spatial gradient for normal/Eikonal: `∂f/∂x≈[f(X+ε e_x)-f(X-ε e_x)]/(2ε)`. Similar for y,z. Parameter derivative is difference of first-order parameter grads, no higher-order autodiff required. Use ε tied to active grid resolution and normalized scene scale, clamp to representable precision; progressively decrease with resolution. Batching six offsets together amortizes XMX. Forward differences cheaper but biased; compare. Analytic gradients can be more exact but Eikonal gradient through spatial derivative needs mixed derivatives; implement/test separately if used. Curvature via second differences with appropriate units.

## GPU implementation phases

1. Plain SYCL: generate rays, count samples, prefix scan, sample coordinates, evaluate field, alpha/composite, losses, backwards. FP32 transmittance and reductions. CPU reference on exact arrays.
2. Fused field path: batch hash lookup and MLP XMX, store minimal necessary activations, recompute on backward. Group by brick/level; avoid huge intermediate `rays × samples × channels` arrays. Keep enough state to reproduce RNG/sampling during checkpoint recompute.
3. Fused compositing: per-ray/subgroup reductions or sequential short ray recurrence; avoid excessive register pressure. Early termination only when remaining transmittance below tolerance; define gradient approximation and compare with reference. Maintain background tail for remaining contribution.
4. Compact and stream: overlap image tile transfer, field query and gradient reduction; microbatch gradients in FP32, normalize by valid sample count. Use separate memory leases for sample/tape/scratch. Fuse only after stage profiling.

## Pose and appearance

Initially fix poses, exposure from calibration; fit field and view-independent appearance. Later alternate small SE(3)/intrinsics refinements with field update, anchored to SfM; compare held-out reprojection and geometric validation. View-dependent appearance limited e.g. low-degree directional basis, regularize amplitude and separate diffuse texture. If colors explain geometry errors, disable direction terms temporarily. Unknown material/lighting prevents exact inverse reflectance; do not promise true albedo/PBR from arbitrary RGB.

## Test suite

Analytic ray-sphere and plane, numerical gradient, color/opacity adjoint, finite difference at non-boundary points, exact sample ordering, early exit error, near-zero transmittance, coordinate rescaling, tile edges, two opaque surfaces, noisy poses, exposure changes. Hold out entire viewpoints for validation. A surface refinement passes only if actual geometry improves, not just RGB loss.
