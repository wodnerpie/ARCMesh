#include "geometry/marching_cubes.h"

#include "geometry/fusion.h"
#include "geometry/math.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>

namespace arcmesh {
namespace {

struct FieldSample {
    double value = 0.0;
    Vec3 gradient{0.0, 0.0, 0.0};
    bool ok = false;
};

// Trilinear TSDF sample at a world position. Only fully supported cells (all
// eight corners carry integrated weight) are used; free-space or unknown corners
// skip the vertex rather than inventing a zero crossing.
[[nodiscard]] FieldSample sampleField(const FusionResult& field, const Vec3& position,
                                      const SurfaceRefinementOptions& options)
{
    FieldSample sample;
    if (!(field.voxelSize > 0.0)) {
        return sample;
    }
    const double cx = position.x / field.voxelSize - 0.5;
    const double cy = position.y / field.voxelSize - 0.5;
    const double cz = position.z / field.voxelSize - 0.5;
    const std::int64_t ix = static_cast<std::int64_t>(std::floor(cx));
    const std::int64_t iy = static_cast<std::int64_t>(std::floor(cy));
    const std::int64_t iz = static_cast<std::int64_t>(std::floor(cz));
    const double fx = cx - static_cast<double>(ix);
    const double fy = cy - static_cast<double>(iy);
    const double fz = cz - static_cast<double>(iz);
    double value[8];
    for (int corner = 0; corner < 8; ++corner) {
        const std::int64_t dx = corner & 1;
        const std::int64_t dy = (corner >> 1) & 1;
        const std::int64_t dz = (corner >> 2) & 1;
        const auto voxel = voxelAtCoord(field, ix + dx, iy + dy, iz + dz);
        if (!voxel.has_value()) {
            return sample;
        }
        if (voxel->weight > 0.0f) {
            value[corner] = static_cast<double>(voxel->tsdf);
        } else if (options.freeSpaceAsOutside &&
                   voxel->freeCount >= options.minFreeCount) {
            value[corner] = 1.0;
        } else {
            return sample;
        }
    }
    const double x00 = value[0] * (1.0 - fx) + value[1] * fx;
    const double x10 = value[2] * (1.0 - fx) + value[3] * fx;
    const double x01 = value[4] * (1.0 - fx) + value[5] * fx;
    const double x11 = value[6] * (1.0 - fx) + value[7] * fx;
    const double y0 = x00 * (1.0 - fy) + x10 * fy;
    const double y1 = x01 * (1.0 - fy) + x11 * fy;
    sample.value = y0 * (1.0 - fz) + y1 * fz;

    const double dx00 = value[1] - value[0];
    const double dx10 = value[3] - value[2];
    const double dx01 = value[5] - value[4];
    const double dx11 = value[7] - value[6];
    const double dy00 = value[2] - value[0];
    const double dy10 = value[3] - value[1];
    const double dy01 = value[6] - value[4];
    const double dy11 = value[7] - value[5];
    const double dz00 = value[4] - value[0];
    const double dz10 = value[5] - value[1];
    const double dz01 = value[6] - value[2];
    const double dz11 = value[7] - value[3];
    const double dx = ((dx00 * (1.0 - fy) + dx10 * fy) * (1.0 - fz) +
                       (dx01 * (1.0 - fy) + dx11 * fy) * fz);
    const double dy = ((dy00 * (1.0 - fx) + dy10 * fx) * (1.0 - fz) +
                       (dy01 * (1.0 - fx) + dy11 * fx) * fz);
    const double dz = ((dz00 * (1.0 - fx) + dz10 * fx) * (1.0 - fy) +
                       (dz01 * (1.0 - fx) + dz11 * fx) * fy);
    sample.gradient = Vec3{dx, dy, dz} * (1.0 / field.voxelSize);
    sample.ok = true;
    return sample;
}

} // namespace

SurfaceRefinementStats refineSurfaceToField(const FusionResult& field, Mesh& mesh,
                                            const SurfaceRefinementOptions& options)
{
    SurfaceRefinementStats stats;
    stats.vertices = mesh.vertices.size();
    const auto start = std::chrono::steady_clock::now();
    const double maxStep = std::max(0.0, options.maxStepVoxels) * field.voxelSize;
    double stepSum = 0.0;
    for (MeshVertex& vertex : mesh.vertices) {
        const Vec3 original = vertex.position;
        Vec3 position = original;
        bool moved = false;
        for (int iteration = 0; iteration < std::max(0, options.iterations); ++iteration) {
            const FieldSample sample = sampleField(field, position, options);
            if (!sample.ok || std::fabs(sample.value) <= 1e-12) {
                break;
            }
            const double denominator = dot(sample.gradient, sample.gradient);
            if (!(denominator > 1e-12)) {
                break;
            }
            Vec3 delta = sample.gradient * (-sample.value / denominator);
            const double length = norm(delta);
            if (!(length > 1e-12)) {
                break;
            }
            if (maxStep > 0.0 && length > maxStep) {
                delta = delta * (maxStep / length);
            }
            position = position + delta;
            moved = true;
        }
        if (!moved) {
            ++stats.skipped;
            continue;
        }
        const FieldSample finalSample = sampleField(field, position, options);
        if (!finalSample.ok) {
            vertex.position = original;
            ++stats.skipped;
            continue;
        }
        const double step = norm(position - original);
        vertex.position = position;
        if (norm(finalSample.gradient) > 0.0) {
            vertex.normal = normalized(finalSample.gradient);
        }
        ++stats.moved;
        stepSum += step;
        stats.maxStepVoxels =
            std::max(stats.maxStepVoxels, step / field.voxelSize);
    }
    stats.meanStepVoxels =
        stats.moved > 0 ? (stepSum / static_cast<double>(stats.moved)) / field.voxelSize : 0.0;
    stats.seconds = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - start)
                        .count();
    return stats;
}

} // namespace arcmesh
