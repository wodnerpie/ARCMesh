# Core C++ data contracts and pipeline APIs

Illustrative interfaces, not compiled implementation. All coordinates, shapes, storage and ownership must be explicit. See [camera conventions](../03_geometry/cameras.md) and [memory](../02_platform/memory.md).

```cpp
using ImageId = uint64_t;
using CameraId = uint64_t;
using TrackId = uint64_t;
struct Intrinsics { double fx, fy, cx, cy; /* model + coefficients */ };
struct Camera {
    CameraId id; Intrinsics k;
    // world-to-camera: Xc = R Xw + t; double precision on host
    double R[9], t[3];
    uint32_t width, height;
    uint64_t calibration_version;
};
struct ImageTileKey {
    ImageId image; uint32_t level, x, y;
    uint64_t radiometry_version;
};
struct BrickKey { uint32_t submap, level; int32_t x,y,z; };
enum class DepthKind { CameraZ, RayDistance };
enum class Evidence { Observed, RefinedSupported, Inferred, Unknown };
struct DepthTileDesc {
    ImageId ref; uint64_t pose_version;
    uint32_t level, x,y,w,h;
    DepthKind kind;
    // references to arrays: float depth, normal, sigma; mask; support; source IDs
};
```

Use strong types for units/frame and checked index arithmetic. Prefer contiguous SoA or AoSoA on GPU; CPU data structs can be convenient but no implicit device ABI assumptions. Store transforms and origin in FP64, local geometry FP32. Every view tile includes exact pixel-to-original transform and validity; no hidden resize. Tensor metadata includes dtype, shape, strides, layout, byte length, device/context, ownership and last-use event. Views borrow storage with lifetime guaranteed. Do not pass std::vector/string into device kernels. Kernel descriptors trivially copyable and aligned.

## Stage result abstraction

```
StageResult { status, artifacts[], diagnostics, resource_stats, error? }
Artifact { id, type, schema_version, content_hash, dependency_hashes[], path }
JobContext { resolved_config, cancel_token, gpu_runtime, artifact_store, logger }
```

Stages consume immutable artifact IDs and produce new artifacts; versions of camera calibration, image transforms, model weights and field must match. Changing camera invalidates depth/fusion/visibility/texture; changing image preprocessing invalidates descriptors and feature cache; changing weight version invalidates learned features; changing geometry invalidates UV visibility and texture; changing output formatting alone not geometry. Implement dependency DAG and hash-based cache; verify checksum before resume. Never reuse stale artifacts just because a filename exists.

## GPU runtime contract

`DeviceContext` owns SYCL device/context, queues, async error handler and capabilities. `Buffer<T>` move-only owns allocation via allocator; `BufferView<T>` borrows shape/offset; `submit` accepts explicit dependencies and returns event; buffer tracks last read/write uses so free only after all consumers complete. A `MemoryLease` limits per-stage allocation; scratch pool with event-tagged reuse; pinned staging ring. If shared queue uses oneDNN/Embree, prove correct interop context and lifetime. Keep host references alive across async copy. No unbounded allocations inside kernels; overflow flags propagate to scheduler and retry smaller batch.

## Error taxonomy

`InvalidInput`, `UnsupportedCamera`, `InsufficientOverlap`, `DegenerateGeometry`, `DisconnectedComponents`, `InsufficientDepthEvidence`, `UnsupportedDeviceFeature`, `OutOfBudget`, `DeviceLost`, `NumericalFailure`, `CorruptArtifact`, `Cancelled`, `LicensePolicyViolation`. Partial results are explicit with confidence and stage success status. Do not catch all exceptions and continue. Async GPU failure invalidates context/state; supervisor starts new worker from durable boundary. Distinguish user cancellation (valid checkpoint) from fatal state corruption.

## Versioning

Binary formats little-endian with magic, schema version, sizes, CRC/hash, optional compression codec and checked limits; never deserialize raw C++ structs with padding/compiler ABI. JSON manifest for human-readable metadata. Atomic writes with temp file and rename after validation, directory/file durability appropriate for Windows. Test old schema migration and reject future unknown versions. All outputs have provenance and build/env hashes.
