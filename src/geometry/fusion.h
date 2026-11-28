#pragma once

#include "geometry/camera.h"
#include "geometry/sweep.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace arcmesh {

// T020 sparse TSDF fusion. One input view is a calibrated camera plus a
// per-pixel camera-z depth map (SweepPixel layout) and an optional per-pixel
// confidence in [0, 1] (nullptr means 1). Depth maps come from the sweep /
// PatchMatch stages.
struct FusionView {
    Camera camera;
    const SweepPixel* depthMap = nullptr; // width * height entries, row-major
    const float* confidence = nullptr;    // optional, width * height, [0, 1]
};

struct FusionOptions {
    double voxelSize = 0.02;       // world units per voxel edge
    std::uint32_t blockSize = 8;   // voxels per block edge (block = blockSize^3)
    double truncationVoxels = 3.0; // truncation margin mu in voxels
    double maxWeight = 64.0;       // Wmax cap on the accumulated weight
    double minIncidence = 0.2;     // cos(incidence) floor for a view's weight
    double surfaceBand = 0.5;      // |T| <= surfaceBand classifies surface
    std::uint32_t minFreeCount = 1; // free-space votes needed to classify free
    std::uint32_t pixelStride = 1; // integrate every stride-th depth pixel
};

// Per-voxel fused state. tsdf is the truncated signed distance in units of mu
// (positive outside/free space, zero at the surface, negative inside);
// weight is the capped accumulated integration weight; freeCount is the
// separate free-space evidence: views whose measured surface lies beyond mu
// behind this voxel along their ray.
struct FusionVoxel {
    float tsdf = 0.0f;
    float weight = 0.0f;
    std::uint32_t freeCount = 0;
};

struct FusionBlockKey {
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::int64_t z = 0;
    [[nodiscard]] bool operator<(const FusionBlockKey& other) const
    {
        if (x != other.x) {
            return x < other.x;
        }
        if (y != other.y) {
            return y < other.y;
        }
        return z < other.z;
    }
};

struct FusionBlock {
    FusionBlockKey key;
    std::vector<FusionVoxel> voxels; // blockSize^3, row-major within the block
};

enum class VoxelClass : std::uint8_t {
    unknown = 0, // no evidence either way (never classified from initialization)
    free = 1,    // free-space evidence, no surface integration
    surface = 2, // integrated, |T| <= surfaceBand
    inside = 3,  // integrated, T < -surfaceBand
    outside = 4, // integrated, T > surfaceBand
};

[[nodiscard]] VoxelClass classifyVoxel(const FusionVoxel& voxel, double surfaceBand,
                                       std::uint32_t minFreeCount);

struct FusionStats {
    std::size_t activeBlocks = 0;
    std::size_t totalVoxels = 0;
    std::size_t integratedVoxels = 0; // weight > 0
    std::size_t freeVoxels = 0;
    std::size_t surfaceVoxels = 0;
    std::size_t insideVoxels = 0;
    std::size_t outsideVoxels = 0;
    std::size_t unknownVoxels = 0;
    std::size_t integratedSamples = 0; // view-voxel band integrations
    std::size_t freeSpaceSamples = 0;  // view-voxel free-space votes
    std::size_t depthPixelsUsed = 0;
    double bytesPerBlock = 0.0;
    double seconds = 0.0;
};

struct FusionResult {
    double voxelSize = 0.0;
    std::uint32_t blockSize = 0;
    double truncation = 0.0; // mu in world units
    std::vector<FusionBlock> blocks; // sorted by key (std::map order)
    FusionStats stats;
};

// Sparse block allocation shared by the CPU and GPU fusion paths: every valid
// depth point (at pixelStride) allocates its block and the 26 neighbors,
// covering the truncation band for blockSize >= truncationVoxels. Returns the
// key-sorted block list; depthPixelsUsed reports the valid points consumed.
// Voxel coordinates are range-checked to int32 (the GPU path requires it).
[[nodiscard]] std::vector<FusionBlockKey> allocateSurfaceBlocks(const std::vector<FusionView>& views,
                                                                const FusionOptions& options,
                                                                std::size_t& depthPixelsUsed);

// Fuses the given views into a sparse block grid. Every allocated voxel
// center X is projected into every view: s = D(u) - z(X); |s| <= mu integrates
// t = clip(s/mu, -1, 1) with weight w = confidence * clamp(incidence,
// minIncidence, 1) via the running update T' = (W T + w t) / min(W + w, Wmax),
// W' = min(W + w, Wmax); s > mu records free-space evidence. Voxels are
// visited in deterministic (block, voxel, view) order.
[[nodiscard]] FusionResult fuseViews(const std::vector<FusionView>& views,
                                     const FusionOptions& options);

// World-space lookup of a voxel center's fused state; nullopt when the block
// was never allocated.
[[nodiscard]] std::optional<FusionVoxel> voxelAt(const FusionResult& result, double x, double y,
                                                 double z);
[[nodiscard]] std::optional<FusionVoxel> voxelAtCoord(const FusionResult& result,
                                                      std::int64_t vx, std::int64_t vy,
                                                      std::int64_t vz);

// Global integer voxel coordinates of a world point (floor division).
inline void worldToVoxel(double world, double voxelSize, std::int64_t& out)
{
    out = static_cast<std::int64_t>(std::floor(world / voxelSize));
}

} // namespace arcmesh
