#pragma once

// Shared synthetic fusion scenes: testkit cameras (from sweep_scene.h),
// analytic depth maps for planes (analyticDepthMap) and an infinite cylinder
// ("thin rod") along the world Y axis, as SweepPixel camera-z maps.

#include "geometry/fusion.h"
#include "testkit/sweep_scene.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace arcmesh::testkit {

// Depth map of an infinite cylinder of the given radius along the world Y
// axis through (centerX, centerZ), nearest ray/cylinder intersection per
// pixel. Pixels with no hit are invalid.
inline std::vector<SweepPixel> rodDepthMap(const Camera& camera, double centerX, double centerZ,
                                           double radius)
{
    std::vector<SweepPixel> map(static_cast<std::size_t>(camera.width) * camera.height);
    const Vec3 origin = camera.worldToCamera.center();
    const auto rotationT = arcmesh::transpose(camera.worldToCamera.rotation);
    for (std::uint32_t y = 0; y < camera.height; ++y) {
        for (std::uint32_t x = 0; x < camera.width; ++x) {
            const Vec3 dirCamera{(static_cast<double>(x) - camera.intrinsics.cx) /
                                     camera.intrinsics.fx,
                                 (static_cast<double>(y) - camera.intrinsics.cy) /
                                     camera.intrinsics.fy,
                                 1.0};
            const Vec3 dir = rotationT * dirCamera;
            // Cylinder: (X - cx)^2 + (Z - cz)^2 = r^2 along Y.
            const double ox = origin.x - centerX;
            const double oz = origin.z - centerZ;
            const double a = dir.x * dir.x + dir.z * dir.z;
            if (a < 1e-12) {
                continue;
            }
            const double b = 2.0 * (ox * dir.x + oz * dir.z);
            const double c = ox * ox + oz * oz - radius * radius;
            const double discriminant = b * b - 4.0 * a * c;
            if (discriminant < 0.0) {
                continue;
            }
            const double t = (-b - std::sqrt(discriminant)) / (2.0 * a);
            if (t <= 1e-9) {
                continue;
            }
            const Vec3 point = origin + dir * t;
            auto& entry = map[static_cast<std::size_t>(y) * camera.width + x];
            entry.valid = true;
            entry.depth = camera.worldToCamera.apply(point).z;
            entry.inverseDepth = 1.0 / entry.depth;
        }
    }
    return map;
}

inline arcmesh::FusionView fusionView(const Camera& camera, const std::vector<SweepPixel>& map,
                                      const std::vector<float>* confidence = nullptr)
{
    return {camera, map.data(), confidence != nullptr ? confidence->data() : nullptr};
}

} // namespace arcmesh::testkit
