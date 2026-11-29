#pragma once

#include "geometry/fusion.h"

#include <array>
#include <cstdint>
#include <functional>

namespace arcmesh {

// Analytic signed distance fields sampled into the T020 sparse block grid. These
// are the ground truth for the T021 extraction tests and for `arcmesh extract`:
// positive outside, negative inside, zero on the surface.
using FieldFunction = std::function<double(double, double, double)>;
using MaskFunction = std::function<bool(double, double, double)>;

enum class SamplingMode : std::uint8_t {
    // Every voxel inside the mask stores clamp(f / mu) with weight 1: a complete
    // analytic field, which isolates extraction from the support policy.
    signedDistance = 0,
    // Only |f| <= mu is integrated; f > mu becomes free-space evidence and
    // f < -mu stays unknown, which is what one-sided depth fusion produces.
    observed = 1,
};

// Voxel index window: samples are the centers (index + 0.5) * voxelSize.
struct FieldWindow {
    std::int64_t origin[3] = {0, 0, 0}; // first voxel index per axis
    std::uint32_t count[3] = {0, 0, 0}; // samples per axis
};

struct SampleOptions {
    double voxelSize = 0.05;
    std::uint32_t blockSize = 8;
    double truncationVoxels = 2.0; // mu in voxels
    SamplingMode mode = SamplingMode::signedDistance;
};

// Samples `field` over `window` into a key-sorted sparse block grid. Blocks
// without a single voxel carrying evidence are not allocated. `known` (optional)
// restricts support, which is how the open-sheet scene marks its unsupported
// borders.
[[nodiscard]] FusionResult sampleField(const FieldFunction& field, const FieldWindow& window,
                                       const SampleOptions& options,
                                       const MaskFunction& known = {});

// Cubic window of `samplesPerAxis` voxels centered on a world point.
[[nodiscard]] FieldWindow centeredWindow(const Vec3& center, std::uint32_t samplesPerAxis,
                                         double voxelSize);

// Exact Euclidean distances (positive outside, zero on the surface).
[[nodiscard]] FieldFunction sphereField(const Vec3& center, double radius);
[[nodiscard]] FieldFunction boxField(const Vec3& center, const Vec3& halfExtents);
[[nodiscard]] FieldFunction torusField(const Vec3& center, double majorRadius,
                                       double minorRadius);

} // namespace arcmesh
