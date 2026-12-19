#pragma once

#include "geometry/camera.h"
#include "geometry/fusion.h"
#include "gpu/runtime.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace arcmesh {

// Hard runtime view-count bound for the GPU fusion kernel. The kernel loops over
// viewCount in device metadata, so this is a validation policy bound, not a
// structural array size. 64 is the reviewed development capacity; a 65th view is
// refused explicitly before any host or device allocation.
inline constexpr std::uint32_t kMaxGpuFusionViews = 64;

struct GpuFusionOptions {
    double voxelSize = 0.02;
    std::uint32_t blockSize = 8;
    double truncationVoxels = 3.0;
    double maxWeight = 64.0;
    double minIncidence = 0.2;
    double surfaceBand = 0.5;
    std::uint32_t minFreeCount = 1;
    std::uint32_t pixelStride = 1;
    // Host preflight: the sparse key census is capped by this, and the exact
    // packed-depth/confidence, coordinate and read-back footprints are checked
    // before those arrays are allocated. The 12 GiB default matches the pipeline
    // budget; tests set it small to force refusal.
    std::uint64_t hostBudgetBytes = 12ULL << 30;
    // Device preflight: 0 uses DeviceContext::memoryStats().availableBytes;
    // a positive value can only tighten that budget. Budget failures are raised
    // before the first device allocation, so earlier artifacts are untouched.
    std::uint64_t deviceBudgetBytes = 0;
    // How the integration pass is split into device launches. Each voxel is one
    // work item that writes its own state once, and every launch has the same
    // fixed shape (see fusionWorkGroupSize), so any policy is bit-identical
    // while short slices keep the display responsive. tests/gpu/fusion.cpp pins
    // that over three pacings: 1 ms with a one-voxel floor, a single launch, and
    // this default.
    LaunchPacing pacing{.target = std::chrono::microseconds(2500),
                        .minimumSlice = 1024,
                        .maximumSlices = 4096};
};

struct GpuFusionStats {
    std::size_t activeBlocks = 0;
    std::size_t totalVoxels = 0;
    std::size_t integratedVoxels = 0;
    std::size_t freeVoxels = 0;
    std::size_t surfaceVoxels = 0;
    std::size_t insideVoxels = 0;
    std::size_t outsideVoxels = 0;
    std::size_t unknownVoxels = 0;
    std::size_t integratedSamples = 0;
    std::size_t freeSpaceSamples = 0;
    std::size_t depthPixelsUsed = 0;
    // Fusion allocation preflight (exact bytes checked before the first device
    // allocation). requiredHostBytes covers the host packing/read-back scratch;
    // peakHostBytes is the larger of that and the transient sparse census;
    // requiredDeviceBytes covers every USM buffer this call owns.
    std::uint64_t requiredHostBytes = 0;
    std::uint64_t peakHostBytes = 0;
    std::uint64_t requiredDeviceBytes = 0;
    std::uint64_t deviceBudgetBytes = 0;
    double seconds = 0.0;
    std::uint64_t peakOwnedBytes = 0;
    // Device/host breakdown of the same call window as `seconds` (which is
    // unchanged whole-call wall time, not device time). Appended last so
    // every field above keeps its offset; see gpu/kernel_telemetry.h.
    KernelTimeStats telemetry;
};

// Flat (block-free) GPU fusion output: one entry per allocated voxel, in
// key-sorted block order, voxel-major within each block. coords holds the
// global int32 voxel coordinates (3 per voxel).
struct GpuFusionResult {
    double voxelSize = 0.0;
    std::uint32_t blockSize = 0;
    double truncation = 0.0;
    std::vector<std::int32_t> coords;      // 3 per voxel
    std::vector<float> tsdf;               // per voxel
    std::vector<float> weight;             // per voxel
    std::vector<std::uint32_t> freeCount;  // per voxel
    GpuFusionStats stats;
};

// The actual host overlap while `blocksFromGpu` converts the flat GPU result
// into the sparse field: the returned flat arrays are still resident, and the
// converted field is allocated underneath them. This is deliberately not the
// fusion call's historical peak (the census/packed scratch is already gone at
// this point).
struct GpuHostConversionPlan {
    std::uint64_t residentBytes = 0; // coords + tsdf + weight + freeCount capacities
    std::uint64_t fieldBytes = 0;    // block containers + voxel allocations/headers
    std::uint64_t peakBytes = 0;     // residentBytes + fieldBytes
};

[[nodiscard]] std::uint64_t gpuFusionResidentHostBytes(const GpuFusionResult& result);
[[nodiscard]] GpuHostConversionPlan planGpuHostConversion(std::uint64_t blocks,
                                                          std::uint64_t voxels,
                                                          std::uint32_t blockSize);
[[nodiscard]] GpuHostConversionPlan planGpuHostConversion(std::uint64_t blocks,
                                                          std::uint32_t blockSize);
[[nodiscard]] GpuHostConversionPlan planGpuHostConversion(const GpuFusionResult& result);
// Validates the result's block/voxel/vector consistency and throws
// std::length_error before conversion when the actual overlap exceeds budget.
// budgetBytes == 0 validates but does not refuse.
void enforceGpuHostConversionBudget(const GpuFusionResult& result, std::uint64_t budgetBytes);

// SYCL sparse TSDF fusion (T020 GPU integration). The host allocates the
// sparse surface blocks with the same allocateSurfaceBlocks pass as the CPU,
// flattens them to a voxel list, and launches one kernel over the voxels:
// each work item projects its voxel center into every view, integrates the
// truncation band (|s| <= mu, running capped weighted mean) and counts
// free-space evidence (s > mu) locally, then writes its own state once —
// deterministic and bit-identical for any tile size. Math is float32; compare
// against fuseViews with the parity tolerances used in tests/gpu/fusion.cpp.
[[nodiscard]] GpuFusionResult fuseViewsGpu(DeviceContext& context,
                                           const std::vector<FusionView>& views,
                                           const GpuFusionOptions& options,
                                           const SurfaceBlockCensus* census = nullptr);

} // namespace arcmesh
