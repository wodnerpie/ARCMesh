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
    uint64_t photometric_version;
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

## Image ingestion contract

T010 implements the CPU-only image foundation in `src/image`; it does not link the GPU runtime.

- `decodeImage(path)` hashes the immutable original bytes with Windows CNG SHA-256 and returns `DecodedImage { ImageMetadata, LinearImage }`. `ImageMetadata::id` is the first eight digest bytes as a big-endian cache key; the full hex digest remains authoritative. WIC decodes the first frame as 8- or 16-bit RGBA.
- EXIF orientation 1–8 is applied before use. JPEG APP1, PNG `eXIf` and TIFF IFD0 are parsed directly, with WIC metadata as fallback. The Windows WIC PNG decoder does not expose `eXIf` orientation on the tested build, so the direct parser is required.
- 8- or 16-bit sRGB channels use the exact piecewise sRGB transfer function into linear FP32; alpha remains straight coverage in [0, 1]. Values are clamped to the sRGB domain. ICC profile *presence* is detected (PNG `iCCP`, JPEG APP2, TIFF tag 34675) and recorded, but ICC-to-sRGB conversion is not implemented in T010; the decoder assumes sRGB and sets `colorConverted = false`.
- `buildPyramid` performs 2:1 area averaging in linear light, with ceil dimensions and odd trailing rows/columns averaging their single available pixel. Each level stores the actual `scaleX`/`scaleY` from level zero. This is a tile/display pyramid, not a Gaussian scale space.
- `TileKey { imageId, level, x, y, photometricVersion }` identifies a core tile. `extractTile` returns the core plus a clipped halo and an FNV-1a checksum. `TileCache` is a thread-safe LRU bounded by pixel bytes; the loader runs outside the cache lock. Tiles are in memory only for now.
- `probeImage` reads dimensions and normalized EXIF orientation without converting pixels; use it for manifest and COLMAP image-file checks.
- One full-frame WIC readback is limited to 4 GiB. Tiled decode for very large images, on-disk tile persistence, RAW/video inputs and quality masks remain follow-ups.

See the [CPU ingestion milestone](../03_geometry/ingest_and_capture.md#t010-cpu-ingestion-implementation) for evidence and limits.

## Camera and pose contract

T011 implements the camera contract in `src/geometry/camera.h` and `src/geometry/se3.h`; `src/gpu/camera.cpp` is its float SYCL batch path.

- `Camera` carries `id`, image size, `Intrinsics`, a world-to-camera `Rigid3` and `calibrationVersion`. `Intrinsics` supports pinhole and radial-tangential `k1,k2,p1,p2,k3`.
- `Rigid3` is `Xc = R Xw + t`. SE(3) twists are `[omega, upsilon]`. `perturbLeft` uses `exp(delta) * T`; the 2×6 pose Jacobian also uses this convention. `se3Log`/`so3Log` are stable at zero and near π.
- `project`/`projectCamera` return pixel/depth plus an explicit validity flag; projection does not apply image bounds. `inImage` uses inclusive integer pixel centers. `unproject` requires positive camera-z depth and returns both camera and world points.
- `scaledIntrinsics` uses the half-pixel convention and `croppedIntrinsics` subtracts the crop origin. Do not mix these with normalized texture coordinates.
- The float GPU path accepts `Camera` on the host (`toFloatCamera`), returns explicit validity, and is checked against the FP64 CPU reference. Reuse one `DeviceContext` across projection/unprojection calls; do not retain device pointers.
- Synthetic plane and sphere scenes are test fixtures, not production data. They establish the two-camera baseline and visibility conventions before T012/T013 add COLMAP import and multi-view geometry.

## COLMAP model contract

T012 implements classic COLMAP text import in `src/colmap/model.h`. `ColmapModel` owns cameras, images and 3D points with explicit IDs, raw camera parameters and converted `Intrinsics`. `loadColmapTextModel` validates IDs, references, tracks, parameter counts, quaternion norms and relative image names. Unsupported camera models fail rather than being silently reinterpreted.

COLMAP image poses are world-to-camera with Hamilton quaternions `(QW,QX,QY,QZ)`. COLMAP's pixel convention is corner-based (top-left center `(0.5,0.5)`); `ColmapCamera::intrinsics` and `ColmapObservation::pixel` are converted to ARC Mesh's integer-center convention. `cameraForImage` returns the T011 `Camera` used by projection and Jacobian code.

`diagnoseColmapModel` is the CPU reference diagnostic: it reprojects every track observation, reports pixel error statistics and the delta against COLMAP's stored point error, and can probe image files through `probeImage` without decoding pixels. Tracks can contain repeated image IDs when present in the source model; the count is reported. Text models only; binary models, rigs/frames and feature matching/mapping are not implemented.

## GPU runtime contract

T002 implements [`DeviceContext` and `Buffer<T>`](../../src/gpu/runtime.h) for one worker and one in-order queue. `allocate<T>(count)` returns a move-only buffer. Pass every touched buffer to `submit`; its command group receives the corresponding typed pointers. `wait(event)` completes submitted work before reporting failure or cancellation, and `checkpoint()` checks for both between work units. A caller may request cancellation through its `std::stop_source`; in-flight kernels are allowed to finish. The first async failure stays recorded and prevents further allocations or submissions on that context.

Later additions include borrowed `BufferView<T>` shapes and offsets, explicit cross-queue dependencies, per-stage `MemoryLease` limits, scratch reuse after events complete, and pinned staging. Prove context and lifetime compatibility before sharing a queue with oneDNN or Embree. Keep allocations out of kernels; propagate overflow flags to the scheduler so it can retry a smaller batch.

## Error taxonomy

`InvalidInput`, `UnsupportedCamera`, `InsufficientOverlap`, `DegenerateGeometry`, `DisconnectedComponents`, `InsufficientDepthEvidence`, `UnsupportedDeviceFeature`, `OutOfBudget`, `DeviceLost`, `NumericalFailure`, `CorruptArtifact`, `Cancelled`, `LicensePolicyViolation`. Partial results are explicit with confidence and stage success status. Do not catch all exceptions and continue. Async GPU failure invalidates context/state; supervisor starts new worker from durable boundary. Distinguish user cancellation (valid checkpoint) from fatal state corruption.

## Versioning

Binary formats little-endian with magic, schema version, sizes, CRC/hash, optional compression codec and checked limits; never deserialize raw C++ structs with padding/compiler ABI. JSON manifest for human-readable metadata. Atomic writes with temp file and rename after validation, directory/file durability appropriate for Windows. Test old schema migration and reject future unknown versions. All outputs have provenance and build/env hashes.
