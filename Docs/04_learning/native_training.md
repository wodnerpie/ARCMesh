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

## T030 native tensor and autograd (verified)

`src/nn` is the CPU reference every later learning module is written against: T031's descriptor encoder, T032's
warp/correlation stereo net and T033/T034's hash field all speak this tensor. It is deliberately a small runtime, not
a PyTorch clone. One CTest target, `arcmesh_nn_tests` (label `nn`, 1.9 s), covers it.

### The API that was settled on

| Piece | Decision | Why |
|---|---|---|
| Storage | one contiguous row-major (C order) `std::vector<float>` plus a shape; strides are exposed but derived from the shape | every op then reads a contiguous block with a shape, which is exactly a T035 kernel argument; a strided layout would have to be materialised before any device pass |
| Views | `reshape`, `transpose`, `slice` copy, and their backward closures scatter | no alias analysis, no hidden write hazard, and the copy cost is measured in a copy |
| dtype | float32 only | the contract above keeps FP32 master weights, gradients, moments and reductions; half/BF16 is a T035 storage question |
| Access | `at`/`atLinear` read on any node; `atMutable`/`atMutableLinear`/`data` require a leaf | an op result's values are what its backward closure saved, so writing them would silently corrupt the gradient; a separate name keeps a read independent of whether the handle is const |
| Graph | one node per op, recording its input nodes and a backward closure that *adds* into their gradients | fan-out accumulates, and `backward()` walks a reverse post-order so a tensor used twice is complete before its closure runs |
| Gradient memory | allocated on first accumulation | an inference graph costs nothing; a training graph pays only for nodes that need a gradient |
| Errors | `std::invalid_argument` shape, `std::out_of_range` axis/index, `std::domain_error` non-finite input, `std::logic_error` graph misuse | a NaN is reported at the op that received it, not at the optimizer step |

Broadcasting is the usual right-aligned rule and the backward reduces over the stretched axes. `matmul` takes 2-D
operands or a batched stack whose leading axes are *equal* - no batch broadcasting, because T031/T032 hold one weight
matrix against a batch of activations and a silent broadcast would hide a shape mistake a long training run cannot.
Axes accept a negative index; reductions take an axis list (empty means all), duplicate axes are rejected.

### Operations and their gradients

Elementwise `add`, `sub`, `mul`, `div` (tensor-tensor with broadcasting, and scalar forms), `neg`, `relu`, `sigmoid`
(stable on both branches), `tanh`, `exp`, `log`; `matmul` 2-D and batched; `sum`, `mean` over any axis set with
`keepDim`; `softmax` and `logSoftmax` over one axis (maximum subtracted, and `logSoftmax` recomputes its probability
in the backward so a -1000 logit keeps a usable gradient); `layerNorm` over the last axis with
`y = gamma * (x - mean) / sqrt(var + epsilon) + beta`, biased variance, epsilon inside the root; `reshape`,
`flatten`, `transpose`, `slice`; `conv2d` as cross-correlation with `stride`, `padding`, `dilation` and optional bias,
backward-data, backward-weight and bias reduction; and differentiable `im2col` (`(N, C, H, W)` to
`(N, C*KH*KW, OH*OW)`), which is the primitive a T032 correlation volume is built from. The kernel is not flipped:
a flipped kernel would change the sign of every learned filter.

### Optimizers

AdamW and SGD in `src/nn/optim.h`, with the forms written out there and in the header of the test: AdamW is decoupled
(`w *= 1 - lr * wd` before the bias-corrected step), epsilon outside the square root, bias correction from the count of
successful updates; SGD is coupled L2 on the gradient plus momentum. State is keyed by node, so a reordered parameter
list is safe; a parameter with no gradient is skipped entirely (no decay, no moment update); a non-finite parameter or
gradient throws before any weight is touched and does not advance the step counter.

### Measured evidence

`arcmesh_nn_tests` on this machine (Debug build, icx-cl 2026.1, 1.9 s under CTest, 2.4 s standalone):

- Finite differences for every differentiable op above, central differences with step h = 5e-3 and the symmetric
  relative metric `|a - n| / max(|a| + |n|, 1e-6)`. Worst observed relative error over all ops and components:
  2.53e-3 (`matmul`, 2-D), then 8.87e-4 (`conv2d`, stride 1 pad 1), 7.24e-4 (`softmax` on a cube), 4.8e-4
  (`layerNorm` with gamma only); the elementwise, activation, reduction and view ops stay between 4.7e-7 and 1.5e-4.
  The bound enforced by the test is 1e-2, chosen because differencing two float32 losses of magnitude about 1
  leaves an absolute error of order 6e-8 / h in the estimate - 1.2e-5 at h = 5e-3.
- `matmul` (2-D and batched) against a hand-written triple loop; `softmax`, `layerNorm`, `sum`, `mean` and `conv2d`
  against independent double-precision reference formulas; broadcasting shapes `(2,1,3)+(1,4,1)`, `(2,1)*(1,3)`,
  rank-0 operands and a trailing vector, with the gradient reduction over a broadcast operand checked separately.
- Fan-out: `sum(x*x)` gives exactly `2x`, `sum(x*x*x)` exactly `3x^2`, `sum(x*x + x*x)` exactly `4x`, a shared weight in
  two matmuls exactly twice one matmul's gradient, and a tensor used through `transpose` accumulates twice.
- Determinism: the same chain (matmul, conv2d, softmax, layerNorm, transpose, tanh) evaluated twice is bit-identical in
  value and in every leaf gradient (`memcmp`), and two training runs with the same seed end with bit-identical losses.
- AdamW: three steps against a hand-computed double reference, worst deviation 7.3e-8 (asserted bound 5e-6); the
  decoupled decay reproduces `w * (1 - lr * wd)^3` with a zero gradient; SGD with momentum 0.9 and coupled weight
  decay matches its reference to 7.3e-8 (bound 1e-6).
- Training regression: a 1-16-16-1 tanh MLP fitted to `0.5 sin(3x)` on 48 points reaches mean squared error
  1.12e-5 in 1500 AdamW steps (lr 5e-3, no weight decay); the printed curve falls 1.39e-1, 2.99e-2, 2.00e-3,
  5.07e-4, 1.12e-5 at steps 0, 100, 200, 600, 1499. A 2-16-16-2 MLP on 64 points of an analytic two-class circle
  reaches cross-entropy 7.81e-3 in 400 steps and classifies 64/64 training points correctly.
- Error paths: shape mismatch, non-broadcastable shapes, bad axis, slice past the end, writing an op result, reading a
  missing gradient, NaN and infinity at every op, gradient of a non-scalar output, optimizer refusal on a NaN gradient.

### Deliberately not implemented in T030

Strided views, in-place arithmetic, `gather`/`index_select`, pooling/resize, bilinear sampling, correlation, transposed
convolution, mixed precision, graph capture, activation checkpointing and any device path. T031-T034 add the ops they
need; T035 replaces loop bodies with SYCL kernels behind the same shape contracts, and the host graph stays host-only.
The finite-input scan at the head of every op is the one cost that a production kernel should fold away or gate behind a
build option, and that is recorded here rather than discovered later.
