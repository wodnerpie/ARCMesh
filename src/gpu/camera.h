#pragma once

#include "geometry/camera.h"
#include "runtime.h"

#include <span>
#include <vector>

namespace arcmesh {

struct Point3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct ProjectionF {
    float u = 0.0f;
    float v = 0.0f;
    float depth = 0.0f;
    std::uint32_t valid = 0;
};

struct PixelDepthF {
    float u = 0.0f;
    float v = 0.0f;
    float depth = 0.0f;
};

struct UnprojectionF {
    Point3f world;
    std::uint32_t valid = 0;
};

// Batch FP32 projection and unprojection on the device. The caller owns the
// context, so a larger stage can reuse one queue and allocation ledger.
[[nodiscard]] std::vector<ProjectionF> projectPoints(DeviceContext& context,
                                                     const Camera& camera,
                                                     std::span<const Vec3> worldPoints);
[[nodiscard]] std::vector<UnprojectionF> unprojectPixels(DeviceContext& context,
                                                         const Camera& camera,
                                                         std::span<const PixelDepthF> pixels);

} // namespace arcmesh
