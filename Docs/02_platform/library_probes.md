# T004 — native GPU library conformance

These opt-in probes run on the Arc A770 on Level Zero. The regular ARC Mesh build does not link the candidate libraries. The probes use the same strict device selection as `arcmesh doctor` and create their own queues; production integration still needs ARC Mesh's allocation accounting, event ownership and cancellation.

## oneDNN

Verified the Intel oneAPI Windows package **oneDNN 3.11.2**, source hash `e1f4a614a0b27b8f0b5d7deadd56fc9b6864bbeb`. The probe checks that the oneDNN GPU engine and stream retain the selected SYCL device, context and queue. It binds USM explicitly and supplies the queried scratchpad, if any.

Installation note (read-only check 2026-12-03): oneDNN 3.11.2 is installed on this host as the standalone **2026.0** component (`oneAPI/dnnl/2026.0`, `DNNL_VERSION 3.11.2`; 2024.2 ships 3.5.0). There is **no `dnnl/2026.1`** under the pinned 2026.1 unified kit — its installed components are compiler, oneMKL, ocloc, deep-learning-essentials and the toolkit metapackage — so oneDNN being present on this host does not imply inclusion by the current unified kit installer, per the [official oneAPI 2026 toolkit release notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-toolkit/2026.html). Likewise, Intel [Advisor is a standalone component since 2026.0](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-toolkit/2026.html) (installed here as 2026.0.0 build 616522), and VTune Profiler 2026.2.0 build 632324 is installed separately; 2026.2 tool improvements are not in the pinned 2026.1 compiler. Production residency integration (weights/activations/gradients/optimizer slots resident across steps) is the open T036 prerequisite, not established by this probe.

| Workload | Coverage | Implementation | Largest reported scratchpad |
|---|---|---|---:|
| Matmul, 31×32 by 32×48 | FP32 and BF16 inputs, FP32 outputs; forward, dX and dW via separate matmuls | `jit:gemm:any` | 0 bytes |
| Convolution, 2×32×17×19, 3×3 weights, 32 outputs, stride 1, pad 1 | FP32 and BF16; forward-training, backward-data, backward-weights and bias. BF16 data output/gradient; FP32 weight/bias gradients. NHWC activations and OIHW weights. | `jit:ir` | 36,992 bytes |

All 14 forward and gradient result arrays matched independent FP64 CPU calculations exactly after rounding to the requested output type. `ONEDNN_VERBOSE=1` reported GPU execution for all 12 primitive calls. This establishes those shapes and layouts only. The implementation names do not establish XMX use, and the per-primitive wall times in the probe include first-use overhead. Keep ordinary SYCL matmul and custom convolution available for unsupported or inefficient shapes.

```bat
cmake --preset windows-relwithdebinfo -B build\t004-onednn -DARCMESH_ONEDNN_PROBE=ON -DARCMESH_TINY_NN_PROBE=OFF
cmake --build build\t004-onednn
ctest --test-dir build\t004-onednn -R arcmesh_onednn_probe -V
```

## tiny-dpcpp-nn

Pin Intel's [BSD-3-Clause source](https://github.com/intel/tiny-dpcpp-nn/tree/29b7ec9d16852320b5e2971eabef65e63db0350c) to `29b7ec9d16852320b5e2971eabef65e63db0350c`. This revision's CMake expects `TARGET_DEVICE=ACM` for Alchemist. Its upstream build overrides `CMAKE_CXX_COMPILER` with the unavailable `mpiicpx`, even when `icx-cl` is given explicitly. The [local compatibility patch](../../tools/probes/tiny-dpcpp-nn-windows.patch) respects the selected compiler, skips MPI discovery for the library-only build and removes `SYCL_EXTERNAL` from the host-only `isequalstring` function. Before the latter change, probe binaries linked but failed on their first GPU work with `No device image found for external symbol tolower`.

From the repository root in the same native Windows prompt, using a fresh checkout:

```bat
git clone --no-checkout https://github.com/intel/tiny-dpcpp-nn.git .tools\tiny-dpcpp-nn
git -C .tools\tiny-dpcpp-nn checkout --detach 29b7ec9d16852320b5e2971eabef65e63db0350c
git -C .tools\tiny-dpcpp-nn apply --unidiff-zero ../../tools/probes/tiny-dpcpp-nn-windows.patch
cmake -S .tools\tiny-dpcpp-nn -B build\t004-tiny-native -G Ninja -DCMAKE_CXX_COMPILER=icx-cl -DCMAKE_BUILD_TYPE=Release -DTARGET_DEVICE=ACM -DBUILD_TEST=OFF -DBUILD_BENCHMARK=OFF -DBUILD_PYBIND=OFF
cmake --build build\t004-tiny-native --parallel 5
cmake --preset windows-relwithdebinfo -B build\t004-tiny-probe -DARCMESH_TINY_NN_PROBE=ON -DARCMESH_ONEDNN_PROBE=OFF
cmake --build build\t004-tiny-probe
ctest --test-dir build\t004-tiny-probe -R arcmesh_tiny_nn_probe -V
```

The library build and probe passed natively. `dumpbin /DEPENDENTS` showed the SYCL runtime and oneMKL SYCL BLAS/RNG imports; it showed no Python, Torch, or MPI imports. The upstream libraries' Unix-style `-fp-model=precise` is ignored by `icx-cl`; this audit measures the actual compiled behavior.

| Check | Result on the A770 |
|---|---|
| FP16 MLP, batch 32, width 16, one hidden layer, linear activations | Forward max absolute error `1.53e-5`. CPU-double directional finite differences agreed with dX (`1.67e-5` absolute error) and dW (`6.29e-4`). dW is output-major (`dYᵀX`) and was transposed for comparison with input-major weights. |
| MLP weight snapshot | Read packed weights back to the host, loaded them into a fresh model, and reproduced the forward pass exactly. Full training-checkpoint restore is outside this probe. |
| FP32 hash grid, one level with eight hash slots and two features | Forward matched CPU exactly. Parameter gradient agreed with CPU-double directional finite differences; repeat backward with `Accumulate` doubled every parameter gradient. The fixture includes repeated points and hash collisions. |
| Hash-grid coordinate gradients | The pinned forward path rejects `prepare_input_gradients=true` and returns no forward context for accepted calls. The backward-input branch requires that context. Use an independently implemented coordinate derivative or numerical spatial differences for experiments. |

Both candidates remain optional. Keep SYCL/oneDNN matmul as the fallback for the fused MLP. Higher-order derivatives and production optimizer/checkpoint state need separate validation.

The optional Embree/DXR visibility probe is deferred to the mesh visibility work. No GPU ray tracing capability is asserted by this milestone.

## What to measure next on the release path

The qualified scan1/scan6 RGB-only development runs report Align at
174.56/203.69 s and geometry-only Reconstruct at 33.32/26.51 s (stage
wall times; the monitor accounts for startup separately). Within Align,
matching takes 64.94/64.75 s and extraction 3.49/3.93 s. The W3 scan1
Preserve gaps replay spends 293.43 s in Atlas, 357.56 s in Bake and
302.50 s in Export, skipping the earlier geometry stages. See
`D:/ARCMesh-w5-native-pacing/receipts/align-scan1-pacing-workload.log`,
its scan6 counterpart, and
`D:/ARCMesh-w3-photosonly-export/replay2/runs/scan1-preserve/manifest.json`.
These development runs establish where to profile; they are not a
held-out throughput measurement.

Both Bake and Export call `rebuildAtlas` in
[`src/app/reconstruct.cpp`](../../src/app/reconstruct.cpp), which
reruns charting and checks the layout digest each time. Profile those
rebuilds separately from baking and GLB serialization. Test reusing a
verified layout before adding a parallel library. Any reuse must
preserve the layout digest, the bake inputs, resume/refusal behavior
and the Blender-validated GLB.

| Toolkit | Adoption decision |
|---|---|
| oneDNN and VTune | Continue the opt-in A770 residency and GPU offload checks in [T036](../04_learning/native_training.md#t036-gpu-residency-prerequisite-open). Keep SYCL event timing and explicit copy accounting. |
| PTI View | Test on the installed Windows/Level Zero stack with known-byte copies before using it to assess transfers in the resident loop. A compiled trace and VTune kernel attribution alone cannot establish residency. |
| oneTBB | Candidate for independent CPU chart/bake work after profiling and removing repeated charting. Compare wall time at identical output and measure desktop contention. |
| Intel IPP | No adoption for scan1 extraction on this evidence: that entire stage is 3.49 s versus 953.50 s of post-geometry export. Revisit only when profiling isolates preprocessing in a representative workload. |
| oneMKL and oneDPL | Defer replacing existing kernels. Measure oneMKL as a dense-math control on supported resident shapes, and oneDPL only when scan/compaction is a measured bottleneck. Include copies, layout conversion and host synchronization in the comparison. |
