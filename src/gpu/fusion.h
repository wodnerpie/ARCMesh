#pragma once

#include "geometry/camera.h"
#include "geometry/fusion.h"
#include "gpu/runtime.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace arcmesh {

struct GpuFusionOptions {
    double voxelSize = 0.02;
    std::uint32_t blockSize = 8;
    double truncationVoxels = 3.0;
    double maxWeight = 64.0;
    double minIncidence = 0.2;
    double surfaceBand = 0.5;
    std::uint32_t minFreeCount = 1;
    std::uint32_t pixelStride = 1;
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
    double seconds = 0.0;
    std::uint64_t peakOwnedBytes = 0;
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
                                           const GpuFusionOptions& options);

} // namespace arcmesh
