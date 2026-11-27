# Memory management for a 16 GB Windows GPU

The target is not a fixed `16 GB` allocation. Windows WDDM and other applications share the card. [DXGI QueryVideoMemoryInfo](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-queryvideomemoryinfo) exposes budget/current usage; match the DXGI adapter LUID to the SYCL/Level Zero device (verify interop support or map PCI identity carefully). Poll budget and react to budget-change notifications. Budget is process/adapter information, not guaranteed free capacity. Cross-check allocator tracked bytes, device metrics and WDDM behavior.

## Proposed starting budget

Illustrative GiB allocations for heavy surface stage **if OS budget allows**; caps are adaptive and not measurements. Start at ~10–11 GiB owned peak, expand to ~12–13 only after stability tests and if live budget supports. Maintain 1–2 GiB safety margin beneath the actual budget and dynamically trim. Stereo/training/extraction stages have separate arenas; do not sum overlapping maxima.

| Component | Surface stage cap (GiB) |
|---|---:|
| Image/feature tiles | 2.0 |
| Sparse field + trainable features + optimizer | 2.0 |
| Ray samples / MLP activations / gradient buffers | 3.0 |
| Geometry/visibility/occupancy | 1.0 |
| Scratch + library temporary buffers | 1.5 |
| Transfers, double-buffering and other | 1.0 |
| Total | 10.5 |

## Arithmetic that prevents bad architecture

- 100 × 24 MP × 3 bytes = 7.2 GB (~6.7 GiB) for decoded RGB8 alone. Float32 RGB is 28.8 GB. Never load all originals as float on GPU. Store encoded originals and multiscale disk cache; transfer small tiles.
- 2048 × 1536 × 64 hypotheses × 8 FP16 channels = 3.0 GiB for **one** cost volume; activations/backward and multi-view dimensions multiply this. At 1/4 linear resolution, 512 × 384 × 64 × 8 × 2 = 192 MiB. Prefer streamed reduction and local hypotheses.
- Example hash table with 16 levels, 2^19 entries max/level, 2 features/entry: at most 16.8M scalars. FP16 forward copy ≈32 MiB; FP32 masters + FP32 gradients + 2 FP32 Adam moments add ≈256 MiB (upper bound, some levels smaller). Higher-dimensional grids and multiple submaps multiply this.
- 32K rays × 96 samples × 64 activation channels × 2 bytes ≈384 MiB per stored activation layer. Four such layers already ~1.5 GiB, without backward buffers. Split rays into microbatches, recompute activations, and accumulate gradients correctly.
- 1024³ FP32 grid = 4 GiB; 2048³ = 32 GiB. Never allocate a whole fine grid for Marching Cubes. Stream active bricks and share global edge keys.
- Adam mixed precision rough storage: FP16 parameter copy + FP32 master + FP32 gradient + FP32 m + FP32 v = 18 bytes/parameter, excluding activations/other state. 10M parameters ≈172 MiB; activation memory often dominates. If master is the only weight storage, avoid counting extra copies incorrectly.

## Allocation architecture

The T002 runtime owns device USM through move-only `Buffer<T>` objects. One profiled, in-order SYCL queue tracks the last event for each buffer declared at submission. Moving over or destroying a buffer waits for those uses before releasing the allocation and its budget charge. The caller still owns the lifetime of host memory borrowed for asynchronous copies.

The runtime matches the selected Arc adapter by its Level Zero LUID and samples DXGI local-memory budget and process usage before each allocation. Admission is limited by both the configured owned-byte cap and WDDM headroom after the safety margin. Headroom uses the larger of tracked bytes and DXGI usage to account for delayed WDDM updates without double-counting; driver allocation can still fail. Budget exhaustion, invalid sizes and driver allocation errors are distinct. `arcmesh doctor --json` reports both WDDM values and the runtime-owned peak.

Use `malloc_device` for persistent hot GPU arrays, `malloc_host` or verified pinned memory for transfers, ordinary CPU RAM for cold caches, and `malloc_shared` selectively after measuring migration/page faults. A single allocator owns aligned arenas with typed handles and event-lifetime tracking. Use RAII and a memory lease; reject allocation before crossing budget. Libraries must expose scratch size or be profiled conservatively. Never free or reuse memory until all consumers complete.

Use tile cache keys `(image_id, pyramid_level, tile, photometric_version)`, LRU weighted by reuse, async prefetch; evict inactive depth/feature chunks to SSD. Store depth and confidence in lossless or bounded-error encodings; keep FP32 geometry when depth precision matters. For huge scenes use submaps with overlapping anchors; schedule one heavy stage at a time.

## Gradient memory reductions

Microbatch with fixed effective batch and loss normalization by total valid sample count; gradient accumulation in FP32; activation checkpointing with recomputation; tiled matmul and sparse hash updates; avoid storing per-ray Jacobian matrices; stream derivative recurrence. If sample count varies across microbatches, weight by valid observations. Test equivalence against full batch on a tiny case. Gradient clipping after unscale and accumulation, not per arbitrary microbatch.

## WDDM pressure algorithm

```
allowed = min(user_cap, live_budget - safety_margin)
if current_engine_allocation + requested > allowed:
    release completed scratch and cold cache
    reduce tile/ray batch or spill checkpointable state
    retry once with smaller work unit
    if minimum configuration still exceeds budget: return recoverable OOM
```

Account for external process pressure, allocator fragmentation, and transient scratch. Record maximum allocated bytes, DXGI peak current usage, min budget, paging symptoms, memory bandwidth and stage throughput. Never use shared system memory as a silent VRAM extension for hot tensors. [Intel USM optimization guidance](https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2024-1/memory.html).
