# Native C++ training runtime: no PyTorch dependency

## Approach

Build a small explicit reverse-mode runtime for only required operations. Do not implement a general PyTorch clone. C++ Tensor owns a typed storage handle, shape, strides, layout, device, readiness event, and optional gradient. Static graph for each module with explicit forward and backward functions, typed op contexts and checkpoint/recompute; layer parameters have stable IDs. Use oneDNN C++ GPU primitives when supported; oneMKL for dense/sparse math only after checking actual GPU support; handwrite SYCL for projection, correlation, reductions, hash grids, renderer and optimizer. [oneDNN](https://github.com/uxlfoundation/oneDNN), [API docs](https://uxlfoundation.github.io/oneDNN/), [tiny-dpcpp-nn](https://github.com/intel/tiny-dpcpp-nn), [encoding docs](https://intel.github.io/tiny-dpcpp-nn/manual/encodings.html).

## Minimal operator inventory

| Op | Backward contract | Backend candidate |
|---|---|---|
| matmul / linear | dX=dY Wᵀ; dW=XᵀdY; bias reduction | oneDNN / XMX |
| convolution | backward-data and backward-weights + bias | oneDNN; custom implicit GEMM fallback |
| activation / residual | elementwise derivative, fan-out accumulate | fused vector |
| norm | stable mean/var and parameter/input grads | custom / oneDNN |
| pooling / resize | scatter/reduce, correct pixel centers | vector |
| bilinear sample | input scatter and coordinate derivative | SYCL |
| dot/group correlation | both inputs gradients | XMX/vector |
| masked softmax/logsumexp | stable Jacobian-vector product | subgroup reductions |
| projection and warping | Jacobians wrt depth and optional pose | SYCL FP32 |
| hash interpolation | feature gradients + spatial derivative | custom / tiny-dpcpp-nn candidate |
| ray compositing | reverse recurrence wrt color/opacity/SDF | custom SYCL |
| robust losses | reductions by valid observations | vector |
| AdamW | in-place FP32 state update | fused SYCL |

For oneDNN use SYCL interop engine/stream with same context/device; validate USM memory wrappers, primitive descriptors, forward hint for backward primitive, scratchpad size, layout and reorder cost. Use explicit stream dependencies (interop semantics version-dependent); do not assume events from a different context are valid. Test per-shape primitive availability. oneDNN primitives are not automatic differentiation; own backward graph, optimizer and loss scaling.

## Tiny-dpcpp-nn integration audit

Library documents fused MLPs and hash encodings and lists Arc ACM support. Before relying on it, build a small native C++ executable under the pinned Windows toolchain. Inspect C++ API and implementation for weight gradient, input-coordinate gradient, hash parameter gradient, supported activations, data layout and constraints. Test each on small arrays against CPU double finite differences. Analytic Eikonal training may require higher-order gradients which fused library does not necessarily expose. Implement numerical spatial derivatives with first-order parameter grads or own derivative kernels. If Windows build or derivatives fail, port relevant ideas or create an independent specialized implementation; respect source license, log modifications. No assumption upstream build works untouched.

## Training loop contract

```
for optimizer_step:
    zero_grad()
    valid_total = compute_or_accumulate_valid_weight()
    for microbatch in effective_batch:
        outputs, tape = forward(microbatch)
        loss_sum, weight = objective(outputs)
        backward(scaled_loss_sum, tape)    # accumulate FP32 grads
    unscale_and_normalize(total_valid_weight)
    check_finite_and_clip_global_norm()
    if finite: adamw_update(); advance_schedule()
    else: skip_update_and_adjust_scaler()
    checkpoint_at_safe_boundary()
```

Use FP32 master parameters, gradient accumulation, moments, loss reductions and bias corrections. AdamW update separates weight decay from adaptive gradient: `m=β1 m+(1-β1)g`, `v=β2 v+(1-β2)g²`, `w←(1-ηλ)w-η mhat/(sqrt(vhat)+ε)`; bias correction uses count of successful updates. Mixed FP16 may need dynamic loss scaling; BF16 test precision and dynamic range. Log skipped steps and scale. Do not silently clamp NaNs into apparently valid values. Proposed starting AdamW lr 1e-4–3e-4 for global nets, warmup and cosine/plateau schedule; field parameters may need distinct learning rates. Tune through validation, not blindly reuse.

## Verification

Central differences `g≈(L(w+ε)-L(w-ε))/(2ε)` for random components, multiple ε, double CPU reference. Dot-product adjoint tests for linear ops; directional derivative checks for full graph. Avoid nondifferentiable points in checks; separately test boundary policies. Verify gradient accumulation matches a large batch and checkpoint recompute matches stored activations. Test deterministic optimizer steps, mixed precision against FP32, memory poisoning after release, gradient fanout, shape tails, no implicit detach. Train a tiny synthetic regression (test only) to known solution and overfit one RGB training patch; no long training until both succeed.

## Engineering upgrade plan

Static memory planner, activation lifetime analysis, reusable scratch, custom XMX epilogues and fused MLP kernels, graph capture where supported, sparse embedding updates with stable semantics, profiling-driven op fusion. A gradient hash table update cannot skip Adam moment decay arbitrarily; implement dense exact or mathematically defined lazy decay and compare. Keep CPU reference + plain SYCL path for every optimized op. No autograd runtime from Python; test harness can be CTest/C++ and JSON logs.
