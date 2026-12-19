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
    // Hard cap on host bytes this call may allocate for the sparse block census and
    // the fused field. 0 keeps the historical unbounded behavior (existing callers
    // and <=32-view defaults unchanged). The census is stopped before it crosses
    // this cap, so an over-budget job never allocates a prefix larger than the cap
    // and never reaches field allocation.
    std::uint64_t budgetBytes = 0;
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
    // Exact host accounting for this call. requiredHostBytes is the field footprint
    // (keys + block containers + voxels); peakHostBytes is the larger of that and
    // the transient sparse census. Both are 0 for legacy calls that never measured.
    std::uint64_t requiredHostBytes = 0;
    std::uint64_t peakHostBytes = 0;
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
// covering the truncation band for blockSize >= truncationVoxels. Voxel
// coordinates are range-checked to int32 (the GPU path requires it).
//
// The census carries its own measured peak, before any field exists.
// `peakBytes` accounts for the std::map nodes and the key vector's capacity, so
// a caller can report or enforce the real census cost rather than only the final
// key payload. An options.budgetBytes cap stops the census before it exceeds the
// budget; this is the first allocation production fusion makes.
struct SurfaceBlockCensus {
    std::vector<FusionBlockKey> keys;
    std::size_t depthPixelsUsed = 0;
    std::uint64_t peakBytes = 0;
};

[[nodiscard]] SurfaceBlockCensus censusSurfaceBlocks(const std::vector<FusionView>& views,
                                                     const FusionOptions& options);

// Key-sorted block list; depthPixelsUsed reports the valid points consumed.
[[nodiscard]] std::vector<FusionBlockKey> allocateSurfaceBlocks(const std::vector<FusionView>& views,
                                                                const FusionOptions& options,
                                                                std::size_t& depthPixelsUsed);

// Host-memory estimates shared by the CPU/GPU fusion preflight and the production
// fuse stage. They are deliberately conservative: a budget is a stop line, not a
// prediction, so allocator headers and container growth are charged rather than
// ignored. `blocks` is the allocator's sparse block count.
[[nodiscard]] std::uint64_t fusionCensusBytes(std::uint64_t blocks);
[[nodiscard]] std::uint64_t fusionFieldBytes(std::uint64_t blocks, std::uint32_t blockSize);
// The field the GPU flat result is regrouped into: block containers, one
// allocation header per block's voxel vector and the voxels themselves. This is
// the allocation `blocksFromGpu` performs, not the larger publication copy.
[[nodiscard]] std::uint64_t fusionConvertedFieldBytes(std::uint64_t blocks,
                                                      std::uint64_t voxels,
                                                      std::uint32_t blockSize);
[[nodiscard]] std::uint64_t fusionSerializedBytes(std::uint64_t blocks, std::uint32_t blockSize);
// Field allocation + the writeField payload and its vector growth headroom: the
// peak while a fused field is being published. This is the number the fuse stage
// records as its peak and the number a run-level budget must cover before it lets
// fusion start.
[[nodiscard]] std::uint64_t fusionPublicationPeakBytes(std::uint64_t blocks,
                                                       std::uint32_t blockSize);

// Fuses the given views into a sparse block grid. Every allocated voxel
// center X is projected into every view: s = D(u) - z(X); |s| <= mu integrates
// t = clip(s/mu, -1, 1) with weight w = confidence * clamp(incidence,
// minIncidence, 1) via the running update T' = (W T + w t) / min(W + w, Wmax),
// W' = min(W + w, Wmax); s > mu records free-space evidence. Voxels are
// visited in deterministic (block, voxel, view) order.
// A caller that already performed the budgeted census (the production fuse
// stage does) can pass it here to avoid scanning the depth maps twice. The
// census must have been produced from the same views/options; a null pointer
// keeps the historical self-contained behavior.
[[nodiscard]] FusionResult fuseViews(const std::vector<FusionView>& views,
                                     const FusionOptions& options,
                                     const SurfaceBlockCensus* census = nullptr);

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
