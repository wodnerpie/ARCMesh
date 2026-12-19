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

## T036 GPU residency prerequisite (open)

Named prerequisite for any substantial learned training or architecture tuning (including the learned components of T035 ray tiling/recompute). `src/nn` remains the CPU reference. The resident training probes have passed bounded A770 smoke tests, and the multi-op resident graph slice has now passed a full monitored run (PTI control, graph soak and VTune) under the pinned desktop monitor; full qualification (bf16/XMX, wider on-device parity, held-out) is still open.

On 2026-12-03, the opt-in `arcmesh_resident_train_probe` ran eight synthetic FP32
64×64 matmul steps with a device residual and AdamW update. oneDNN logged 24
GPU matmuls on the A770 via Level Zero. Seven arrays, including input and
parameter gradients, updated weights and both AdamW moments, matched the
independent FP64 CPU reference with maximum absolute error below `8.0e-6`.
The probe counted 81,920 bytes uploaded before the loop and 114,688 bytes read
back after it, with no explicit transfers between steps and 147,520 peak
tracked device bytes. Both desktop probes stayed covered, with zero timeouts
or errors over the 2.07-second load window. That window includes host startup
and monitor observation, so it is not per-step timing. See
`D:/ARCMesh-t036-smoke-20261203T010607Z/SMOKE-REPORT.md`.

A second eight-step probe ran the T004 FP32 convolution shape (2×32×17×19,
3×3 filters) with a device residual and AdamW. All 11 CPU parity checks
passed, including input, weight and bias gradients and optimizer state.
The app counted no explicit host transfers between steps; tracked device
allocations peaked at 2,928,896 bytes and returned to zero. A requested stop
blocked further submission. Both desktop probes passed. The first step
took 441 ms wall time; subsequent steps took 0.8–1.8 ms. A separate bounded
VTune trace identified convolution kernels and 16 device reorders. That
trace had process ownership but no dual desktop-probe receipt; it does not
qualify desktop responsiveness or rule out hidden transfers. See
`D:/ARCMesh-t036-conv-smoke-20261203T011522Z/CONV-SMOKE-REPORT.md`.
The multi-op graph shape, sustained coverage and transfer tracing listed below as open
were verified on 2026-12-03 in a monitored chain (see the graph-slice bullet); what
remains open is listed in the qualification receipt.

### Pinned stack

Windows 11 x64, WDDM 3.2, driver 32.0.101.9175, Level Zero loader 1.33.1 / SYCL driver 1.17.39894+6, compiler **icx-cl 2026.1.0 (build 20260617)** — all per [environment.lock.json](../../environment.lock.json) — plus **oneDNN 3.11.2** (source hash `e1f4a614a0b27b8f0b5d7deadd56fc9b6864bbeb`, audited in [T004](../02_platform/library_probes.md)). oneDNN 3.11.2 is installed on this host as the standalone **2026.0** component; there is no `dnnl/2026.1` in the pinned 2026.1 unified kit (its installed components are compiler, oneMKL, ocloc, deep-learning-essentials and the toolkit metapackage), so host availability does not imply inclusion by the current unified kit installer. 2026.2-era tool improvements are not in the pinned 2026.1 compiler. Official references: [oneAPI 2026 toolkit release notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-toolkit/2026.html), [DPC++ 2026 release notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-dpcpp/2026.html), [oneDNN](https://github.com/uxlfoundation/oneDNN).

### Measurable acceptance

1. **Resident training step.** Run forward, backward and an optimizer update (AdamW or stateful SGD) on the physical PCI `8086:56a0` A770. Bind the oneDNN engine and stream to ARC Mesh's selected Level Zero context and queue, bind tracked USM explicitly, and account for scratchpad and reorders. Use handwritten SYCL for missing operations and as a comparison where useful.
2. **FP32 CPU parity.** Compare forward, input and parameter gradients, and updated weights and optimizer state against T030 or an independent CPU calculation. Freeze per-output absolute and relative tolerances before measuring; use small finite-difference fixtures to check the derivatives.
3. **Residency.** Reuse device USM for weights, activations, gradients and optimizer slots (m, v for AdamW). The steady-state step must not stage those tensors through the host. Log explicit input, metrics and checkpoint transfers separately, and check for hidden copies, layout conversion and synchronization.
4. **Physical A770 evidence.** oneDNN `ONEDNN_VERBOSE=1` GPU-execution reports for the primitives used, SYCL event timestamps for kernel durations, tracked USM bytes against the live WDDM budget, and the strict device-selection record from `arcmesh doctor --json`.
5. **Allocation / event / cancel checks.** Resident buffers pass the T002 runtime contract: event-safe lifetime, sticky async errors, and cooperative cancellation of an in-flight step without leaking or corrupting the resident state.
6. **Both desktop probe lanes.** Taskbar and D3D11 graphics must stay healthy and covered during a bounded soak. Stop the owned worker on timeout, error or lost coverage; drain queued work before a positive yield. See [desktop responsiveness](../02_platform/profiling.md#desktop-responsiveness-on-the-shared-a770).
7. **Realistic profiling.** First-use vs steady-state separated (JIT and primitive-cache warmup excluded), per-step wall and device time, p50/p95 over a bounded run; profiled with VTune 2026.2 where its Windows/Arc GPU metrics are supported, otherwise SYCL event profiling plus instrumented counters, labelled accordingly.

### Bounded resident slices executed so far (staged smokes, not full qualification)

- **Matmul slice** (2026-12-03, sole lease granted by the owner): `tools/probes/resident_train.cpp`, 8 resident FP32 64x64x64 matmul fwd/dX/dW + device AdamW steps on the A770 through `DeviceContext::submitInterop`; 24 oneDNN GPU execs logged, transfers h2d 5 ops / d2h 7 ops with zero between steps, 7 FP32 parity arrays vs an independent FP64 CPU reference all within 1e-4, both desktop-probe lanes clean (21+21 load samples). Receipt: `D:\ARCMesh-t036-smoke-20261203T010607Z\SMOKE-REPORT.md`.
- **Conv slice** (same lease pattern): `tools/probes/resident_conv.cpp`, T004-audited 2x32x17x19 3x3 NHWC/OIHW FP32 conv fwd/bwd-data/bwd-weights+bias + residual + device AdamW, 8 steps; scratchpad 36,992 B on one shared tracked buffer; 24 oneDNN GPU conv execs; 11 parity checks passed (worst 9.87e-5); owned bytes 2,928,896 resident and 0 after scope; cancel checkpoint+submit both blocked; both lanes clean (20+20). Warm step wall 441 ms vs steady 0.8-1.8 ms, event device 53-61 us/step. VTune 2026.2 xpu-offload trace captured (gen_conv x24, conv_reorder x16). Receipt: `D:\ARCMesh-t036-conv-smoke-20261203T011522Z\CONV-SMOKE-REPORT.md`.
- **Multi-op graph slice (CPU-only this stage)**: `tools/probes/resident_graph.cpp` — T032-refiner-shaped conv2d+tanh+conv2d+matmul+MSE+AdamW graph. The `--cpu-only` harness runs the real T030 graph (`src/nn`) on the matched fixture against an independent FP64 reference: loss trajectory max error 1.3e-5, all six parameter arrays <= 5.4e-7, finite-difference gradient control max rel error 7.6e-4 (threshold 5e-2); exit 0, no GPU touched. Evidence: `D:\ARCMesh-t036-graph-cpu-20261203T152644Z\cpu-harness.log`.
- **Multi-op graph slice, monitored A770 chain (2026-12-03, sole lease, owned job, pinned isolated monitor copy v8 sha256 `25638ada566dfdc9307f2cdaff461f201ce6d31d69da199f2275e2e6aaedb0e9`; production `tools/run_desktop_probe.ps1` unchanged `e5c43c43...f259`)**: `tools/probes/resident_graph.cpp` built as the opt-in PTI exe `arcmesh_resident_graph_pti` sha256 `5487ca7a0810b5ccfdd1c3a83d032ed58526069803f5660d38083e6ed1e9f8db`, control `arcmesh_pti_copy_control` sha256 `f4f49a959d046498f77b02c57cf055f8a9089e27b1c68abed64041a0784eae7b`, sampler `e24a90f9...a769`. Phases idle/control/graph/vtune all PASS (`run_graph_prep3.py`, receipts in `D:\ARCMesh-t036-graph-prep-20261203T153558Z\{idle,control,graph,vtune}.receipt.json`):
  - **PTI copy control**: known-upload h2d=1/1 MiB, known-d2d d2d=1/1 MiB, known-readback d2h=1/1 MiB, failures=0, `PTI COPY CONTROL PASS` (workload.log preserved; phase-boundary flush fixed the earlier attribution race).
  - **Graph run** (`--parity-steps 8 --soak-steps 1000000 --max-seconds 30`): conv descriptor queried, not assumed — logged `algorithm=direct creatable on this backend`, `src=nchw wei=oihw dst=nchw` (logical dims; the earlier `{N,H,W,C}`+nhwc ordering was the status=2 bug), scratchpads 3520/4608 B. soak_steps=**1826**, soak_seconds=**30.0089**, soak_class=**sustained** (>= 25 s predeclared). Parity at the aligned 8-step point: **25/25 checks PASS** — 13 device-vs-T030 arrays (logits, 6 params, 6 grads; max abs err 1.86e-5) + 12 device-vs-FP64 AdamW m/v moments (max 1.2e-5); `finite_checks=25 PASS`. Warm step 1 wall 571,820 us (JIT) vs steady steps 2-8 wall 8.4-12.1 ms, event device 141-168 us (wall and event kept apart; oneDNN event may mark a barrier). Transfers h2d_ops=20 / d2h_ops=25, `soak_transfers_unchanged=true` (zero transfers across the 1826-step soak); memory_resident owned=384,640 B, memory_after_scope owned=0; cancel_checkpoint_seen=1, cancel_submit_blocked=1.
  - **PTI per-phase buckets (failures=0 everywhere)**: known-upload other=20 (upload reorders), warmup 0, **steady 0 host-involving copies**, known-readback other=25, soak 0. Reorders are bucketed "other", never claimed as safe D2D; no driver-internal migration claimed.
  - **Lanes**: load ui 324 / graphics 325 samples (idle 50/50, recovery 20/20), all sufficient_coverage, 0 timeouts/errors, sampler exit 0, zero_bound.
  - **VTune 2026.2 xpu-offload** under the same monitor: soak 1958 steps / 30.0037 s sustained; `vtune-results/r01` shows gen_conv x7864 + conv_reorder x7864 on the A770. Bounded claim: this VTune summary does not break out per-copy direction/bytes, so copy evidence is the PTI records above.
  - Monitor v8 drain fix: a post-exit log-drain timeout is a recorded warning (`drain-warnings.txt`), not a failure; real drain faults still throw; proven offline (simulated drain timeout: v7 threw, v8 warned) and by HealthSelfTest 9/9 with `-WorkerExe` binding verified.
  - Receipts/artifacts: `D:\ARCMesh-t036-graph-prep-20261203T153558Z\` (receipts, run dirs, `CHECKPOINT-T036-lease4-20261203T1935Z.md`, `T036-QUALIFICATION-RECEIPT.md`); failed attempts preserved as `*.failed-*`. Qualification boundary: staged synthetic slice — **not yet qualified** for bf16/XMX, wider on-device T030 parity, final-state long-soak parity, held-out data.

### Where the pilots already used specialized GPU kernels (not a resident runtime)

- **T031** descriptor pilot: FP32 convolutions, spatial pooling and parameter gradients ran on the A770 via `src/gpu/descriptor.cpp` and the shared `src/gpu/conv_stage.h` stages; the InfoNCE loss and AdamW update ran on the CPU (T030), and weights were snapshotted, not kept resident with optimizer state. See [matching network](matching_network.md#result-training-verified-sift-stays-in-use).
- **T032** stereo refiner pilot: both 3x3 convolutions and their input/parameter gradients ran on the A770 (`src/gpu/stereo_refiner.cpp`), the bounded log-depth recurrence and objective gradient stayed on the host; one packed device buffer held weights and gradients for a single tile step. See [stereo network](stereo_network.md#t032-pilot-measured-result-verified-not-promoted).
- **T033** hash SDF reference: field evaluation and backpropagation (atomic parameter-gradient accumulation) ran on the A770 in `src/gpu/hash_sdf.cpp` for bounded batches, with host-side readback per call and zero tracked bytes between calls. See [representation](../05_surface/representation.md#t033-measured-cpua770-reference-verified-not-trained).
- **T004** oneDNN probe: opt-in only, own queues, no production integration; established shapes/layouts/gradients, not residency. See [library probes](../02_platform/library_probes.md).

### Installed toolkit inventory (read-only check, 2026-12-03)

Status legend: **installed** = present on this host under `C:\Program Files (x86)\Intel\oneAPI`; **pinned** = the version the environment lock verified; **proven** = exercised with measured results in this repo; **candidate** = installed/supported but not yet justified by measurement here.

| Component | Installed | Version(s) | Status for T036 |
|---|---|---|---|
| DPC++/C++ compiler (`icx-cl`) | yes | 2024.2, **2026.1** | **pinned** 2026.1.0 build 20260617; 2026.2 improvements are not in it |
| oneMKL (incl. `mkl_sycl_*` SYCL BLAS) | yes | 2024.2, **2026.1** (20260100) | installed + pinned; **candidate** for dense math only after actual GPU-support checks (see Approach) |
| oneDNN | yes, standalone | 2024.2 = 3.5.0, **2026.0 = 3.11.2** | **proven** for audited shapes in the T004 probe; not in the 2026.1 unified kit; per-shape availability must be re-probed |
| oneDPL | yes | 2022.13, 2022.6 | candidate for device-policy scan/compaction and host algorithms |
| Intel IPP | yes | 2021.12, 2026.0 | candidate for CPU image preprocessing |
| oneTBB | yes | 2021.13, 2023.1 (tbb12) | installed; host threading, not a GPU path |
| oneMath | no | — | not installed on this host; do not assume |
| VTune Profiler | yes | 2026.2.0 build 632324 | installed; use GPU offload/hotspots only where Windows/Arc driver support is verified, else SYCL events |
| Intel PTI / unitrace | PTI only confirmed | 1.0 | PTI View DLL present; no `unitrace.exe` found in this installation |
| Advisor | yes | 2026.0.0 build 616522 | standalone component since 2026.0 per the official toolkit release notes; not needed for T036 |
| Debugger (GDB-oneapi) | yes | 2024.2 | installed; host/device debug aid, no GPU perf claim |
| ocloc | yes | 2024.2, 2026.1 | pinned 2026.1; already used for the T003 XMX disassembly evidence |
| dpcpp-ct (migration) | yes | 2024.2 | installed; not needed, code is native |
| oneAPI unified kit metapackage | yes | 2026.1 (compiler, oneMKL, ocloc, deep-learning-essentials) + 2024.2 | pinned 2026.1; note oneDNN/VTune/Advisor are not in it on this host |

Official sources: [oneAPI toolkit 2026 release notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-toolkit/2026.html), [DPC++ release notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-dpcpp/2026.html), [VTune Profiler](https://www.intel.com/content/www/us/en/developer/tools/oneapi/vtune-profiler.html), [oneMKL](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html), [oneDPL](https://github.com/uxlfoundation/oneDPL), [oneIPP](https://www.intel.com/content/www/us/en/developer/tools/oneapi/ipp.html), [oneTBB](https://github.com/uxlfoundation/oneTBB), [PTI](https://github.com/intel/pti-gpu).

### Windows/Arc limitations, go/no-go probes and alternatives

- oneDNN primitives are not automatic differentiation and not residency: own backward graph, optimizer and transfer discipline remain ours; test per-shape primitive availability and treat unsupported shapes as planned handwritten-SYCL replacements, not silent CPU fallbacks.
- [oneDNN SYCL interoperability](https://uxlfoundation.github.io/oneDNN/dev_guide_dpcpp_interoperability.html): run matmul and convolution forward/backward on the selected queue with user USM; verify returned event dependencies and the verbose GPU record on the pinned headers and runtime. If the interop check fails, keep T036 open and record which operations can run through native SYCL.
- Test other toolkit libraries on measured bottlenecks: oneMKL for supported dense math at representative shapes, oneDPL device-policy scan/compaction against existing SYCL kernels, and Intel IPP or bounded oneTBB task parallelism for profiled CPU preprocessing. Count transfers, reorders and thread contention in wall time; retain numerical parity and both desktop probe outcomes before adoption.
- Hash coordinate gradients remain unsupported by the pinned tiny-dpcpp-nn path; use independent coordinate derivatives or numerical spatial differences.
- Windows/Arc limits: shared WDDM budget, TDR recovery that can invalidate device state, Level Zero JIT first-use cost, and FP64 references on the CPU. Enable ESIMD/XMX only after capability probes. If profiling or the desktop probes reject a run, test smaller microbatches with recompute or native SYCL. A host fallback with explicit transfer logging can help diagnose a failure; it cannot pass the resident-step gate.

## T030 native tensor and autograd (verified)

`src/nn` is the CPU reference every later learning module is written against: T031's descriptor encoder, T032's
warp/correlation stereo net and T033's hash field all speak this tensor. It is deliberately a small runtime, not
a PyTorch clone. One CTest target, `arcmesh_nn_tests` (label `nn`), covers it; the T032 warp, stereo cost, refiner
and evidence suites live in the same target, so the close-out run measured 53 printed PASS groups and 0.28 s in
`windows-relwithdebinfo`.

### The API that was settled on

| Piece | Decision | Why |
|---|---|---|
| Storage | one contiguous row-major (C order) `std::vector<float>` plus a shape; strides are exposed but derived from the shape | every op then reads a contiguous block with a shape, which is exactly a device-kernel argument; a strided layout would have to be materialised before any device pass |
| Views | `reshape`, `transpose`, `slice` copy, and their backward closures scatter | no alias analysis, no hidden write hazard, and the copy cost is measured in a copy |
| dtype | float32 only | the contract above keeps FP32 master weights, gradients, moments and reductions; half/BF16 remains an open storage question |
| Access | `at`/`atLinear` read on any node; `atMutable`/`atMutableLinear`/`data` require a leaf | an op result's values are what its backward closure saved, so writing them would silently corrupt the gradient; a separate name keeps a read independent of whether the handle is const |
| Graph | one node per op, recording its input nodes and a backward closure that *adds* into their gradients | fan-out accumulates, and `backward()` walks a reverse post-order so a tensor used twice is complete before its closure runs |
| Gradient memory | allocated on first accumulation | an inference graph costs nothing; a training graph pays only for nodes that need a gradient |
| Errors | `std::invalid_argument` shape, `std::out_of_range` axis/index, `std::domain_error` non-finite input or an undefined result, `std::logic_error` graph misuse | a NaN is reported at the op that received it, not at the optimizer step |
| Extremes | a finite input never becomes inf or NaN inside an op: bounded ops are finite by construction, `exp` saturates at FLT_MAX, `log` refuses a non-positive argument, `div` refuses an exact zero divisor | one inf poisons every reduction behind it, and an optimised build may reassociate the failure into something that cannot be reproduced |
| Subnormals | nothing in the ops or the tests depends on them | measured: the two presets disagree in the subnormal range (see below) |

Broadcasting is the usual right-aligned rule and the backward reduces over the stretched axes. `matmul` takes 2-D
operands or a batched stack whose leading axes are *equal* - no batch broadcasting, because T031/T032 hold one weight
matrix against a batch of activations and a silent broadcast would hide a shape mistake a long training run cannot.
Axes accept a negative index; reductions take an axis list (empty means all), duplicate axes are rejected.

### Operations and their gradients

Elementwise `add`, `sub`, `mul`, `div` (tensor-tensor with broadcasting, and scalar forms, with an exact zero divisor
refused), `neg`, `relu`, `sigmoid` (stable on both branches: in [0, 1] with a derivative in [0, 1/4]), `tanh`,
`exp` (saturated at the largest finite float at or above log(FLT_MAX) = 88.7228, with a saturated derivative), `log`
(refuses a non-positive argument and clamps 1/x at the largest finite float); `matmul` 2-D and batched; `sum`, `mean`
over any axis set with `keepDim`; `softmax` and `logSoftmax` over one axis (maximum subtracted, so every value is in
[0, 1] and each row sums to 1 for any finite logits; `logSoftmax` forms its shift in double and clamps it, and
recomputes its probability in the backward so a -1000 logit keeps a usable gradient); `layerNorm` over the last axis
with `y = gamma * (x - mean) / sqrt(var + epsilon) + beta`, biased variance, epsilon inside the root, row statistics
in double so a row holding -FLT_MAX and FLT_MAX stays finite; `reshape`,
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

`arcmesh_nn_tests` on this machine, icx-cl 2026.1, run in **both** presets (CTest: 2.16 s Debug, 0.27 s
RelWithDebInfo, 31 test groups each, 0 failures). The numbers below describe that T030 pass; the T032 suites were
added afterwards and only `windows-relwithdebinfo` was re-run at their close-out.

- Finite differences for every differentiable op above, central differences with step h = 5e-3 and the symmetric
  relative metric `|a - n| / max(|a| + |n|, 1e-6)`, bound 1e-2. Worst component per preset: matmul 2-D 2.53e-3 in
  both, conv2d 8.87e-4 (Debug) / 8.11e-4 (RelWithDebInfo), softmax on a cube 7.24e-4 in both, layerNorm 9.95e-5 in
  both; tanh moves 8.5e-6 -> 2.7e-5 and conv2d without padding 3.0e-4 -> 1.08e-3. Nothing approaches the bound.
- `matmul` (2-D and batched) against a hand-written triple loop; `softmax`, `layerNorm`, `sum`, `mean` and `conv2d`
  against independent double-precision reference formulas; broadcasting shapes `(2,1,3)+(1,4,1)`, `(2,1)*(1,3)`,
  rank-0 operands and a trailing vector, with the gradient reduction over a broadcast operand checked separately.
- Fan-out: `sum(x*x)` gives exactly `2x`, `sum(x*x*x)` exactly `3x^2`, `sum(x*x + x*x)` exactly `4x`, a shared weight in
  two matmuls exactly twice one matmul's gradient, and a tensor used through `transpose` accumulates twice.
- Determinism: the same chain (matmul, conv2d, softmax, layerNorm, transpose, tanh) evaluated twice is bit-identical in
  value and in every leaf gradient (`memcmp`), and two training runs with the same seed end with bit-identical losses.
- AdamW: three steps against a hand-computed double reference, worst deviation 7.3e-8 (Debug) and 1.49e-7
  (RelWithDebInfo), asserted bound 5e-6; the decoupled decay reproduces `w * (1 - lr * wd)^3` with a zero gradient;
  SGD with momentum 0.9 and coupled weight decay matches its reference to 7.3e-8 in both (bound 1e-6).
- Training regression: a 1-16-16-1 tanh MLP fitted to `0.5 sin(3x)` on 48 points reaches mean squared error
  1.12e-5 (Debug) and 3.01e-6 (RelWithDebInfo) in 1500 AdamW steps (lr 5e-3, no weight decay); the Debug curve falls
  1.39e-1, 2.99e-2, 2.00e-3, 5.07e-4, 1.12e-5 at steps 0, 100, 200, 600, 1499. A 2-16-16-2 MLP on 64 points of an
  analytic two-class circle reaches cross-entropy 7.81e-3 and classifies all 64 points in both presets. The two
  presets take different but equally deterministic paths: each run is reproducible bit for bit within its own build,
  and that is what the suite asserts - not equality across builds.
- Extremes: `testExtremeValues()` pins sigmoid, tanh, softmax, logSoftmax and layerNorm at -FLT_MAX, -100, 0, 100 and
  FLT_MAX with their gradients, plus exp saturation, log refusal at 0 and at a negative argument, division by an exact
  zero, and layerNorm over a constant extreme row (see below for the numbers and for the bug this replaced).
- Error paths: shape mismatch, non-broadcastable shapes, bad axis, slice past the end, writing an op result, reading a
  missing gradient, NaN and infinity at every op, gradient of a non-scalar output, optimizer refusal on a NaN gradient.

### Where the two presets differ, and the assertion that only failed in one

The first version of this suite passed in Debug and failed in RelWithDebInfo, on an assertion that `sigmoid(-100)` is
finite and below 1e-40. Measured with each value's raw bits, because a denormal prints as `0.000000000e+00` in both
presets:

| Expression | Debug | RelWithDebInfo |
|---|---|---|
| `sigmoid(-100.0f)` | 3.7835e-44 (`0x0000001b`) | 0.0 (`0x00000000`) |
| `std::exp(-100.0f)` | 3.7835e-44 (`0x0000001b`) | 0.0 (`0x00000000`) |
| the `1e-40f` threshold literal | `0x000116c2`, compares below 1 | `0x000116c2`, compares as 0 |
| `std::isfinite(NaN)`, `std::isfinite(inf)` | 0, 0 | 0, 0 |
| `std::exp(100.0f)` | inf | inf |

So the optimised build runs with denormals flushed (FTZ/DAZ). The op was right in both cases - 0 and 3.8e-44 are both
the limit of the sigmoid, and both finite - and the assertion failed only because its threshold was a denormal
*literal*, which the same flush makes equal to zero. The lesson is not that the test was unlucky: an op whose
behaviour differs between two builds of the same source cannot be reasoned about, so

- no test threshold sits in the subnormal range any more; every edge assertion is "finite and inside the
  mathematically valid interval" with a normal-range threshold, and the exact bit pattern of `sigmoid(-100)` is not
  asserted;
- `std::isfinite` was measured to still work in both presets (it could have been folded away under a no-NaN
  assumption), so the op-level guard and the optimizer check keep using it;
- the ops that can leave the representable range now saturate or refuse instead of returning inf or NaN: `exp`
  saturates at the largest finite float with a saturated derivative, `log` refuses a non-positive argument, `div`
  refuses an exact zero divisor, `softmax` divides by a denominator of at least 1, `logSoftmax` forms its shift in
  double and clamps it (-FLT_MAX - FLT_MAX is not representable in float), and `layerNorm` takes its row statistics
  in double so a row holding +-FLT_MAX does not overflow into `inf * 0`.

### Deliberately not implemented in T030

Strided views, in-place arithmetic, `gather`/`index_select`, pooling/resize, bilinear sampling, correlation, transposed
convolution, mixed precision, graph capture, activation checkpointing and any device path. T031-T033 add the ops they
need; device kernels for the tensor runtime remain a follow-up under G4, and the host graph stays host-only.
The finite-input scan at the head of every op is the one cost that a production kernel should fold away or gate behind a
build option, and that is recorded here rather than discovered later.
