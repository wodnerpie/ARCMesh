#include "geometry/fusion.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace arcmesh {
namespace {

constexpr double kSampleEdgeEpsilon = 1e-4; // same edge clamp as the sweep

// Bilinear camera-z over the valid entries of a depth map; known=false when
// no valid neighbor contributes.
double sampleDepth(const SweepPixel* depthMap, std::uint32_t width, std::uint32_t height,
                   double u, double v, bool& known)
{
    known = false;
    if (depthMap == nullptr || !std::isfinite(u) || !std::isfinite(v)) {
        return 0.0;
    }
    const double maxX = static_cast<double>(width - 1);
    const double maxY = static_cast<double>(height - 1);
    if (u < -kSampleEdgeEpsilon || v < -kSampleEdgeEpsilon || u > maxX + kSampleEdgeEpsilon ||
        v > maxY + kSampleEdgeEpsilon) {
        return 0.0;
    }
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const auto x0 = static_cast<std::uint32_t>(std::floor(u));
    const auto y0 = static_cast<std::uint32_t>(std::floor(v));
    const auto x1 = std::min(x0 + 1, width - 1);
    const auto y1 = std::min(y0 + 1, height - 1);
    const double fx = u - static_cast<double>(x0);
    const double fy = v - static_cast<double>(y0);
    const std::uint32_t corners[4][2] = {{x0, y0}, {x1, y0}, {x0, y1}, {x1, y1}};
    const double weights[4] = {(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy),
                               (1.0 - fx) * fy, fx * fy};
    double sum = 0.0;
    double weight = 0.0;
    for (int corner = 0; corner < 4; ++corner) {
        const auto& entry = depthMap[static_cast<std::size_t>(corners[corner][1]) * width +
                                      corners[corner][0]];
        if (entry.valid && weights[corner] > 0.0) {
            sum += weights[corner] * entry.depth;
            weight += weights[corner];
        }
    }
    if (weight <= 0.0) {
        return 0.0;
    }
    known = true;
    return sum / weight;
}

double sampleConfidence(const float* confidence, std::uint32_t width, std::uint32_t height,
                        double u, double v)
{
    if (confidence == nullptr) {
        return 1.0;
    }
    const double maxX = static_cast<double>(width - 1);
    const double maxY = static_cast<double>(height - 1);
    if (u < -kSampleEdgeEpsilon || v < -kSampleEdgeEpsilon || u > maxX + kSampleEdgeEpsilon ||
        v > maxY + kSampleEdgeEpsilon) {
        return 0.0;
    }
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const auto x0 = static_cast<std::uint32_t>(std::floor(u));
    const auto y0 = static_cast<std::uint32_t>(std::floor(v));
    const auto x1 = std::min(x0 + 1, width - 1);
    const auto y1 = std::min(y0 + 1, height - 1);
    const double fx = u - static_cast<double>(x0);
    const double fy = v - static_cast<double>(y0);
    const std::uint32_t corners[4][2] = {{x0, y0}, {x1, y0}, {x0, y1}, {x1, y1}};
    const double weights[4] = {(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy),
                               (1.0 - fx) * fy, fx * fy};
    double sum = 0.0;
    for (int corner = 0; corner < 4; ++corner) {
        sum += weights[corner] *
               static_cast<double>(confidence[static_cast<std::size_t>(corners[corner][1]) *
                                                   width +
                                               corners[corner][0]]);
    }
    return std::clamp(sum, 0.0, 1.0);
}

// Surface normal of a depth map at (u, v) from central differences of the
// unprojected neighbors, oriented toward the camera.
Vec3 depthNormal(const Camera& camera, const SweepPixel* depthMap, std::uint32_t width,
                 std::uint32_t height, double u, double v, double depth)
{
    bool k0 = false;
    const double d0 = sampleDepth(depthMap, width, height, u, v, k0);
    bool kx = false;
    const double dx = sampleDepth(depthMap, width, height, u + 1.0, v, kx);
    bool ky = false;
    const double dy = sampleDepth(depthMap, width, height, u, v + 1.0, ky);
    if (!k0 || !kx || !ky) {
        return {0.0, 0.0, 0.0};
    }
    const auto p0 = unproject(camera, u, v, d0);
    const auto px = unproject(camera, u + 1.0, v, dx);
    const auto py = unproject(camera, u, v + 1.0, dy);
    if (!p0.valid || !px.valid || !py.valid) {
        return {0.0, 0.0, 0.0};
    }
    Vec3 n = normalized(cross(px.world - p0.world, py.world - p0.world));
    const Vec3 toCamera = camera.worldToCamera.center() - p0.world;
    if (dot(n, toCamera) < 0.0) {
        n = -n;
    }
    return n;
}

void validateFusionInputs(const std::vector<FusionView>& views, const FusionOptions& options)
{
    if (views.empty()) {
        throw std::invalid_argument("At least one view is required.");
    }
    for (const auto& view : views) {
        requireValidCamera(view.camera);
        if (view.depthMap == nullptr) {
            throw std::invalid_argument("Each view needs a depth map.");
        }
    }
    if (!std::isfinite(options.voxelSize) || options.voxelSize <= 0.0) {
        throw std::invalid_argument("voxelSize must be finite and positive.");
    }
    if (options.blockSize < 1) {
        throw std::invalid_argument("blockSize must be at least 1.");
    }
    if (!std::isfinite(options.truncationVoxels) || options.truncationVoxels <= 0.0) {
        throw std::invalid_argument("truncationVoxels must be finite and positive.");
    }
    if (options.truncationVoxels > options.blockSize) {
        throw std::invalid_argument("truncationVoxels must not exceed blockSize (allocation "
                                    "covers the band with the 26 neighbor blocks).");
    }
    if (!std::isfinite(options.maxWeight) || options.maxWeight <= 0.0) {
        throw std::invalid_argument("maxWeight must be finite and positive.");
    }
    if (!std::isfinite(options.minIncidence) || options.minIncidence < 0.0 ||
        options.minIncidence > 1.0) {
        throw std::invalid_argument("minIncidence must be finite and in [0, 1].");
    }
    if (!std::isfinite(options.surfaceBand) || options.surfaceBand < 0.0 ||
        options.surfaceBand > 1.0) {
        throw std::invalid_argument("surfaceBand must be finite and in [0, 1].");
    }
    if (options.minFreeCount < 1) {
        throw std::invalid_argument("minFreeCount must be at least 1.");
    }
    if (options.pixelStride < 1) {
        throw std::invalid_argument("pixelStride must be at least 1.");
    }
}

[[nodiscard]] std::int64_t floorDiv(std::int64_t value, std::int64_t divisor)
{
    const std::int64_t q = value / divisor;
    return (value % divisor != 0 && ((value < 0) != (divisor < 0))) ? q - 1 : q;
}

[[nodiscard]] FusionBlockKey blockKeyOf(std::int64_t vx, std::int64_t vy, std::int64_t vz,
                                        std::uint32_t blockSize)
{
    const auto b = static_cast<std::int64_t>(blockSize);
    return {floorDiv(vx, b), floorDiv(vy, b), floorDiv(vz, b)};
}

void checkVoxelRange(std::int64_t coord)
{
    if (coord > std::numeric_limits<std::int32_t>::max() ||
        coord < std::numeric_limits<std::int32_t>::min()) {
        throw std::out_of_range("Voxel coordinate out of int32 range (GPU path requires it).");
    }
}

} // namespace

VoxelClass classifyVoxel(const FusionVoxel& voxel, double surfaceBand, std::uint32_t minFreeCount)
{
    if (voxel.weight > 0.0f) {
        if (voxel.tsdf < -surfaceBand) {
            return VoxelClass::inside;
        }
        if (voxel.tsdf <= surfaceBand) {
            return VoxelClass::surface;
        }
        return VoxelClass::outside;
    }
    if (voxel.freeCount >= minFreeCount) {
        return VoxelClass::free;
    }
    return VoxelClass::unknown;
}

std::vector<FusionBlockKey> allocateSurfaceBlocks(const std::vector<FusionView>& views,
                                                  const FusionOptions& options,
                                                  std::size_t& depthPixelsUsed)
{
    validateFusionInputs(views, options);
    depthPixelsUsed = 0;
    std::map<FusionBlockKey, bool> seen;
    std::vector<FusionBlockKey> keys;
    const std::uint32_t stride = options.pixelStride;
    for (const auto& view : views) {
        const std::uint32_t width = view.camera.width;
        const std::uint32_t height = view.camera.height;
        for (std::uint32_t y = 0; y < height; y += stride) {
            for (std::uint32_t x = 0; x < width; x += stride) {
                const auto& entry = view.depthMap[static_cast<std::size_t>(y) * width + x];
                if (!entry.valid) {
                    continue;
                }
                ++depthPixelsUsed;
                const auto point = unproject(view.camera, static_cast<double>(x),
                                             static_cast<double>(y), entry.depth);
                if (!point.valid) {
                    continue;
                }
                std::int64_t vx = 0;
                std::int64_t vy = 0;
                std::int64_t vz = 0;
                worldToVoxel(point.world.x, options.voxelSize, vx);
                worldToVoxel(point.world.y, options.voxelSize, vy);
                worldToVoxel(point.world.z, options.voxelSize, vz);
                checkVoxelRange(vx);
                checkVoxelRange(vy);
                checkVoxelRange(vz);
                const FusionBlockKey base = blockKeyOf(vx, vy, vz, options.blockSize);
                for (std::int64_t dz = -1; dz <= 1; ++dz) {
                    for (std::int64_t dy = -1; dy <= 1; ++dy) {
                        for (std::int64_t dx = -1; dx <= 1; ++dx) {
                            const FusionBlockKey key{base.x + dx, base.y + dy, base.z + dz};
                            if (seen.emplace(key, true).second) {
                                keys.push_back(key);
                            }
                        }
                    }
                }
            }
        }
    }
    std::sort(keys.begin(), keys.end(),
              [](const FusionBlockKey& a, const FusionBlockKey& b) { return a < b; });
    return keys;
}

FusionResult fuseViews(const std::vector<FusionView>& views, const FusionOptions& options)
{
    const auto start = std::chrono::steady_clock::now();

    FusionResult result;
    result.voxelSize = options.voxelSize;
    result.blockSize = options.blockSize;
    result.stats.seconds = 0.0;

    const double mu = options.truncationVoxels * options.voxelSize;
    result.truncation = mu;
    const auto blockSize = static_cast<std::int64_t>(options.blockSize);
    const std::size_t voxelsPerBlock =
        static_cast<std::size_t>(options.blockSize) * options.blockSize * options.blockSize;

    std::size_t depthPixelsUsed = 0;
    const std::vector<FusionBlockKey> keys = allocateSurfaceBlocks(views, options, depthPixelsUsed);
    result.stats.depthPixelsUsed = depthPixelsUsed;
    for (const auto& key : keys) {
        FusionBlock block;
        block.key = key;
        block.voxels.assign(voxelsPerBlock, FusionVoxel{});
        result.blocks.push_back(std::move(block));
    }
    result.stats.activeBlocks = result.blocks.size();
    result.stats.totalVoxels = result.blocks.size() * voxelsPerBlock;
    result.stats.bytesPerBlock =
        static_cast<double>(voxelsPerBlock * sizeof(FusionVoxel) + sizeof(FusionBlockKey));

    // Integration pass: project every allocated voxel center into every view.
    for (auto& block : result.blocks) {
        const std::int64_t baseVx = block.key.x * blockSize;
        const std::int64_t baseVy = block.key.y * blockSize;
        const std::int64_t baseVz = block.key.z * blockSize;
        for (std::uint32_t vz = 0; vz < options.blockSize; ++vz) {
            for (std::uint32_t vy = 0; vy < options.blockSize; ++vy) {
                for (std::uint32_t vx = 0; vx < options.blockSize; ++vx) {
                    const std::int64_t gvx = baseVx + vx;
                    const std::int64_t gvy = baseVy + vy;
                    const std::int64_t gvz = baseVz + vz;
                    const Vec3 center{(static_cast<double>(gvx) + 0.5) * options.voxelSize,
                                      (static_cast<double>(gvy) + 0.5) * options.voxelSize,
                                      (static_cast<double>(gvz) + 0.5) * options.voxelSize};
                    auto& voxel = block.voxels[static_cast<std::size_t>(vz) *
                                                    options.blockSize * options.blockSize +
                                                static_cast<std::size_t>(vy) * options.blockSize +
                                                vx];
                    for (const auto& view : views) {
                        const auto projected = project(view.camera, center);
                        if (!projected.valid ||
                            !inImage(view.camera, projected.u, projected.v)) {
                            continue;
                        }
                        bool known = false;
                        const double mapDepth =
                            sampleDepth(view.depthMap, view.camera.width, view.camera.height,
                                        projected.u, projected.v, known);
                        if (!known) {
                            continue;
                        }
                        const double s = mapDepth - projected.depth;
                        if (s > mu) {
                            // Voxel is in measured free space along this ray.
                            ++voxel.freeCount;
                            ++result.stats.freeSpaceSamples;
                            continue;
                        }
                        if (s < -mu) {
                            continue; // behind the measured surface: no evidence
                        }
                        const double t = std::clamp(s / mu, -1.0, 1.0);
                        const Vec3 normal =
                            depthNormal(view.camera, view.depthMap, view.camera.width,
                                        view.camera.height, projected.u, projected.v,
                                        mapDepth);
                        const Vec3 rayDir = normalized(center - view.camera.worldToCamera.center());
                        const double incidence = dot(-rayDir, normal);
                        if (incidence < options.minIncidence) {
                            continue; // grazing view contributes nothing
                        }
                        const double confidence =
                            sampleConfidence(view.confidence, view.camera.width,
                                             view.camera.height, projected.u, projected.v);
                        const double w = confidence * incidence;
                        if (w <= 0.0) {
                            continue;
                        }
                        // Running update with capped weight: T' = (W T + w t) /
                        // min(W + w, Wmax), W' = min(W + w, Wmax).
                        const double newWeight =
                            std::min(static_cast<double>(voxel.weight) + w, options.maxWeight);
                        const double tNew =
                            (static_cast<double>(voxel.weight) * voxel.tsdf + w * t) / newWeight;
                        voxel.tsdf = static_cast<float>(tNew);
                        voxel.weight = static_cast<float>(newWeight);
                        ++result.stats.integratedSamples;
                    }
                }
            }
        }
    }

    // Classification and stats.
    for (const auto& block : result.blocks) {
        for (const auto& voxel : block.voxels) {
            const VoxelClass cls = classifyVoxel(voxel, options.surfaceBand, options.minFreeCount);
            switch (cls) {
            case VoxelClass::free:
                ++result.stats.freeVoxels;
                break;
            case VoxelClass::surface:
                ++result.stats.surfaceVoxels;
                break;
            case VoxelClass::inside:
                ++result.stats.insideVoxels;
                break;
            case VoxelClass::outside:
                ++result.stats.outsideVoxels;
                break;
            case VoxelClass::unknown:
                ++result.stats.unknownVoxels;
                break;
            }
            if (voxel.weight > 0.0f) {
                ++result.stats.integratedVoxels;
            }
        }
    }

    result.stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                               .count();
    return result;
}

std::optional<FusionVoxel> voxelAtCoord(const FusionResult& result, std::int64_t vx,
                                        std::int64_t vy, std::int64_t vz)
{
    const FusionBlockKey key = blockKeyOf(vx, vy, vz, result.blockSize);
    // Linear scan over a sorted vector via binary search on keys.
    auto it = std::lower_bound(
        result.blocks.begin(), result.blocks.end(), key,
        [](const FusionBlock& block, const FusionBlockKey& k) { return block.key < k; });
    if (it == result.blocks.end() || key < it->key) {
        return std::nullopt;
    }
    const auto b = static_cast<std::int64_t>(result.blockSize);
    const std::size_t local = static_cast<std::size_t>(vz - key.z * b) * result.blockSize *
                                  result.blockSize +
                              static_cast<std::size_t>(vy - key.y * b) * result.blockSize +
                              static_cast<std::size_t>(vx - key.x * b);
    return it->voxels[local];
}

std::optional<FusionVoxel> voxelAt(const FusionResult& result, double x, double y, double z)
{
    std::int64_t vx = 0;
    std::int64_t vy = 0;
    std::int64_t vz = 0;
    worldToVoxel(x, result.voxelSize, vx);
    worldToVoxel(y, result.voxelSize, vy);
    worldToVoxel(z, result.voxelSize, vz);
    return voxelAtCoord(result, vx, vy, vz);
}

} // namespace arcmesh
