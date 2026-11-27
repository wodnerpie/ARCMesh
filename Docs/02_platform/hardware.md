# Intel Arc A770 hardware: map algorithms to silicon

**Verified**: Intel's [A770 16 GB specifications](https://www.intel.com/content/www/us/en/products/sku/229151/intel-arc-a770-graphics-16gb/specifications.html) identify Xe-HPG, 32 Xe-cores, 512 XMX engines, 32 ray tracing units, 16 GB GDDR6, and up to 560 GB/s memory bandwidth. Board clocks, cooling and real memory budget vary. [Intel GPU architecture guide](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-1/xe-arch.html) explains Xe-core structure. 16 GB marketed capacity does not imply 16 GiB available to one process. Measure actual memory, frequency, power, and driver capabilities.

## Compute mapping

| Hardware | Use it for | Do not assume |
|---|---|---|
| XMX matrix engines | CNN convolution, descriptor matching GEMM, attention projections, fused hash-grid MLP, forward/backward matrix products | Arbitrary sparse geometry or FP32 elementwise math will use XMX automatically |
| Xe vector engines (XVE) | bilinear sampling, feature pyramids, depth search, geometry transforms, hashing, compaction, scan, reductions, marching cubes | Every kernel is bandwidth-limited or benefits from the same subgroup size |
| ESIMD extension | explicit vector/block memory operations, tiled warp/cost aggregation, hash lookups, gather/scatter with tuned layouts | ESIMD and regular SIMT subgroup semantics are interchangeable |
| Local memory/caches | reuse source image tiles, patch neighborhoods, GEMM blocks, sparse bricks and ray data | Large local allocations are free; they reduce occupancy |
| RT units | mesh visibility, shadow/occlusion rays, nearest intersection via supported APIs | SYCL exposes raw RT units; arbitrary neural SDF tracing is accelerated automatically |
| Media engines | optional decode of source H.264/H.265/AV1 video using supported oneVPL/Windows decode path | JPEG/PNG photo decoding or training automatically use media engines |
| Copy engines / PCIe | overlap staging and compute when the driver exposes useful concurrency | More queues guarantee independent engines or throughput |
| CPU | sparse BA, graph traversal, image metadata, UV charts, reference tests | GPU is always faster, especially for sparse FP64 problems |

RT integration research: [Embree SYCL API](https://github.com/RenderKit/embree/blob/master/doc/src/api.md); require a Windows/A770 smoke test and prove actual acceleration. Alternative native D3D12/DXR visibility pass; share resources only if explicit interop and synchronization are reliable. Neural volume rendering remains custom compute. No mandatory RT integration if software BVH is faster for the workload.

## Numerical policy

Use FP32 coordinates (in normalized local submap frames), camera transforms and photometric reductions on GPU. CPU pose solve/reference in FP64. Use FP16/BF16 inputs and XMX operations where supported; accumulate in FP32, preserve master weights and optimizer moments in FP32. BF16 can avoid some dynamic-range issues; FP16 may be more accurate for small normalized values; compare. Do not assume FP8 or hardware FP64 support. INT8 inference may help later; do not quantize training gradients or geometry without independent tests.

## Device discovery and guardrails

Enumerate devices and backends, select the exact discrete A770, refuse unintended CPU/iGPU selection for the production GPU path. Log vendor/device IDs, driver, runtime, PCI/LUID identity where exposed, memory sizes, max work-group size, subgroups, USM aspects, matrix combinations, profiling and relevant extensions. Verify ReBAR availability in firmware/OS using system tools (do not change BIOS blindly). Run device-only kernels and inspect backend traces, not just Task Manager's 3D graph.

A770-specific tuning is a requirement, not a claim that every kernel should use exotic extensions. Each fast path must be paired with a tested straightforward reference and measured on the actual board. See [kernel cookbook](kernel_design.md), [profiling](profiling.md) and [Windows setup](windows_toolchain.md).
