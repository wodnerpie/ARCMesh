#include "geometry/analytic_field.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

// Mirror of the fusion internals: block index of a global voxel coordinate.
[[nodiscard]] std::int64_t floorDiv(std::int64_t value, std::int64_t divisor)
{
    const std::int64_t quotient = value / divisor;
    return (value % divisor != 0 && ((value < 0) != (divisor < 0))) ? quotient - 1 : quotient;
}

} // namespace

FusionResult sampleField(const FieldFunction& field, const FieldWindow& window,
                         const SampleOptions& options, const MaskFunction& known)
{
    if (!field) {
        throw std::invalid_argument("A field function is required.");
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
    for (int axis = 0; axis < 3; ++axis) {
        if (window.count[axis] == 0) {
            throw std::invalid_argument("The sample window must not be empty.");
        }
        if (window.count[axis] > 4096) {
            throw std::invalid_argument("The sample window is limited to 4096 samples per axis.");
        }
    }

    FusionResult result;
    result.voxelSize = options.voxelSize;
    result.blockSize = options.blockSize;
    result.truncation = options.truncationVoxels * options.voxelSize;
    const double mu = result.truncation;
    const auto block = static_cast<std::int64_t>(options.blockSize);
    const std::size_t voxelsPerBlock =
        static_cast<std::size_t>(block) * static_cast<std::size_t>(block) *
        static_cast<std::size_t>(block);

    const std::int64_t firstBlock[3] = {floorDiv(window.origin[0], block),
                                        floorDiv(window.origin[1], block),
                                        floorDiv(window.origin[2], block)};
    std::int64_t lastBlock[3] = {0, 0, 0};
    for (int axis = 0; axis < 3; ++axis) {
        lastBlock[axis] =
            floorDiv(window.origin[axis] + static_cast<std::int64_t>(window.count[axis]) - 1, block);
    }

    // Blocks are emitted in FusionBlockKey order (x, then y, then z), which is what
    // voxelAtCoord's binary search expects.
    std::size_t integrated = 0;
    std::size_t freeVoxels = 0;
    for (std::int64_t bx = firstBlock[0]; bx <= lastBlock[0]; ++bx) {
        for (std::int64_t by = firstBlock[1]; by <= lastBlock[1]; ++by) {
            for (std::int64_t bz = firstBlock[2]; bz <= lastBlock[2]; ++bz) {
                FusionBlock output;
                output.key = {bx, by, bz};
                output.voxels.assign(voxelsPerBlock, FusionVoxel{});
                bool any = false;
                for (std::uint32_t localZ = 0; localZ < options.blockSize; ++localZ) {
                    for (std::uint32_t localY = 0; localY < options.blockSize; ++localY) {
                        for (std::uint32_t localX = 0; localX < options.blockSize; ++localX) {
                            const std::int64_t vx = bx * block + localX;
                            const std::int64_t vy = by * block + localY;
                            const std::int64_t vz = bz * block + localZ;
                            if (vx < window.origin[0] ||
                                vx >= window.origin[0] + static_cast<std::int64_t>(window.count[0]) ||
                                vy < window.origin[1] ||
                                vy >= window.origin[1] + static_cast<std::int64_t>(window.count[1]) ||
                                vz < window.origin[2] ||
                                vz >= window.origin[2] + static_cast<std::int64_t>(window.count[2])) {
                                continue;
                            }
                            // Sample centers follow the T020 convention.
                            const double x = (static_cast<double>(vx) + 0.5) * options.voxelSize;
                            const double y = (static_cast<double>(vy) + 0.5) * options.voxelSize;
                            const double z = (static_cast<double>(vz) + 0.5) * options.voxelSize;
                            if (known && !known(x, y, z)) {
                                continue;
                            }
                            const double value = field(x, y, z);
                            if (!std::isfinite(value)) {
                                continue;
                            }
                            FusionVoxel& voxel =
                                output.voxels[static_cast<std::size_t>(localZ) *
                                                  options.blockSize * options.blockSize +
                                              static_cast<std::size_t>(localY) *
                                                  options.blockSize +
                                              localX];
                            if (options.mode == SamplingMode::observed && value > mu) {
                                voxel.freeCount = 1; // measured free space, no distance sample
                                ++freeVoxels;
                                any = true;
                                continue;
                            }
                            if (options.mode == SamplingMode::observed && value < -mu) {
                                continue; // behind the measured surface: no evidence
                            }
                            voxel.tsdf = static_cast<float>(std::clamp(value / mu, -1.0, 1.0));
                            voxel.weight = 1.0f;
                            ++integrated;
                            any = true;
                        }
                    }
                }
                if (any) {
                    result.blocks.push_back(std::move(output));
                }
            }
        }
    }

    result.stats.activeBlocks = result.blocks.size();
    result.stats.totalVoxels = result.blocks.size() * voxelsPerBlock;
    result.stats.integratedVoxels = integrated;
    result.stats.freeVoxels = freeVoxels;
    result.stats.unknownVoxels = result.stats.totalVoxels - integrated - freeVoxels;
    result.stats.bytesPerBlock =
        static_cast<double>(voxelsPerBlock * sizeof(FusionVoxel) + sizeof(FusionBlockKey));
    return result;
}

FieldWindow centeredWindow(const Vec3& center, std::uint32_t samplesPerAxis, double voxelSize)
{
    if (samplesPerAxis == 0) {
        throw std::invalid_argument("samplesPerAxis must be at least 1.");
    }
    if (!std::isfinite(voxelSize) || voxelSize <= 0.0) {
        throw std::invalid_argument("voxelSize must be finite and positive.");
    }
    FieldWindow window;
    const double coordinates[3] = {center.x, center.y, center.z};
    for (int axis = 0; axis < 3; ++axis) {
        const double index = coordinates[axis] / voxelSize;
        if (!std::isfinite(index) ||
            std::fabs(index) > static_cast<double>(std::numeric_limits<std::int64_t>::max() / 4)) {
            throw std::invalid_argument("Window center is out of voxel index range.");
        }
        const auto rounded = static_cast<std::int64_t>(std::llround(index));
        window.origin[axis] = rounded - static_cast<std::int64_t>(samplesPerAxis / 2);
        window.count[axis] = samplesPerAxis;
    }
    return window;
}

FieldFunction sphereField(const Vec3& center, double radius)
{
    if (!std::isfinite(radius) || radius <= 0.0) {
        throw std::invalid_argument("Sphere radius must be finite and positive.");
    }
    return [center, radius](double x, double y, double z) {
        const double dx = x - center.x;
        const double dy = y - center.y;
        const double dz = z - center.z;
        return std::sqrt(dx * dx + dy * dy + dz * dz) - radius;
    };
}

FieldFunction boxField(const Vec3& center, const Vec3& halfExtents)
{
    if (!std::isfinite(halfExtents.x) || !std::isfinite(halfExtents.y) ||
        !std::isfinite(halfExtents.z) || halfExtents.x <= 0.0 || halfExtents.y <= 0.0 ||
        halfExtents.z <= 0.0) {
        throw std::invalid_argument("Box half extents must be finite and positive.");
    }
    return [center, halfExtents](double x, double y, double z) {
        const double qx = std::fabs(x - center.x) - halfExtents.x;
        const double qy = std::fabs(y - center.y) - halfExtents.y;
        const double qz = std::fabs(z - center.z) - halfExtents.z;
        const double outsideX = std::max(qx, 0.0);
        const double outsideY = std::max(qy, 0.0);
        const double outsideZ = std::max(qz, 0.0);
        const double outside =
            std::sqrt(outsideX * outsideX + outsideY * outsideY + outsideZ * outsideZ);
        return outside + std::min(std::max(qx, std::max(qy, qz)), 0.0);
    };
}

FieldFunction torusField(const Vec3& center, double majorRadius, double minorRadius)
{
    if (!std::isfinite(majorRadius) || !std::isfinite(minorRadius) || majorRadius <= 0.0 ||
        minorRadius <= 0.0 || minorRadius >= majorRadius) {
        throw std::invalid_argument("Torus radii must be positive with minorRadius < majorRadius.");
    }
    return [center, majorRadius, minorRadius](double x, double y, double z) {
        const double dx = x - center.x;
        const double dy = y - center.y;
        const double dz = z - center.z;
        const double radial = std::sqrt(dx * dx + dz * dz) - majorRadius;
        return std::sqrt(radial * radial + dy * dy) - minorRadius;
    };
}

} // namespace arcmesh
