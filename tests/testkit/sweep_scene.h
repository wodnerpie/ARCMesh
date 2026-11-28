#pragma once

// Shared synthetic plane-sweep scene for CPU and GPU sweep tests: pinhole
// cameras on the world X axis looking down +Z, a smooth analytic RGB
// texture, and a ray/plane renderer. With baseline 0.4 and focal 130 the
// disparity at depth 2 is exactly 26 integer pixels, so the true plane maps
// to integer source pixels and the photo-cost minimum is unique instead of
// spread over a subpixel plateau.

#include "geometry/camera.h"
#include "geometry/sweep.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace arcmesh::testkit {


constexpr std::uint32_t kWidth = 160;
constexpr std::uint32_t kHeight = 120;
constexpr double kFocal = 130.0;
constexpr double kCx = 80.0;
constexpr double kCy = 60.0;

inline Camera testCamera(std::uint64_t id, double centerX, double centerZ = 0.0,
                         std::uint32_t width = kWidth, std::uint32_t height = kHeight,
                         double focal = kFocal, double cx = kCx, double cy = kCy)
{
    Camera camera;
    camera.id = id;
    camera.width = width;
    camera.height = height;
    camera.intrinsics.model = CameraModel::pinhole;
    camera.intrinsics.fx = focal;
    camera.intrinsics.fy = focal;
    camera.intrinsics.cx = cx;
    camera.intrinsics.cy = cy;
    camera.worldToCamera.translation = {-centerX, 0.0, -centerZ};
    return camera;
}

// Deterministic smooth high-frequency RGB texture. Smooth (unlike a
// piecewise-constant cell hash) so that 1-ulp differences in the world
// coordinate between the renderer and the sweep's project/unproject round
// trip cannot flip a cell at a boundary; the photo-cost minimum is then
// exactly at zero disparity shift.
inline Vec3 wallpaper(const Vec3& point, double freq = 80.0)
{
    return {0.5 + 0.5 * std::sin(freq * point.x + 1.3) * std::sin(0.79 * freq * point.y + 0.7),
            0.5 + 0.5 * std::sin(0.89 * freq * point.x + 2.1) * std::cos(0.74 * freq * point.y + 1.9),
            0.5 + 0.5 * std::cos(0.84 * freq * point.x + 0.3) * std::sin(0.96 * freq * point.y + 2.9)};
}

struct Surface {
    Vec3 normal;
    double d = 0.0; // n . X = d
    double coverXMin = -std::numeric_limits<double>::infinity();
    double coverXMax = std::numeric_limits<double>::infinity();
    bool flat = false;
};

// Analytic renderer: nearest ray/plane intersection per pixel. When the
// camera carries radial-tangential distortion, the pixel ray is undistorted
// first so the rendered image matches the distorted camera model.
inline std::vector<float> renderSurfaces(const Camera& camera,
                                         const std::vector<Surface>& surfaces,
                                         double textureFreq = 80.0)
{
    std::vector<float> image(static_cast<std::size_t>(camera.width) * camera.height * 3, 0.0f);
    const Vec3 center = camera.worldToCamera.center();
    const auto rotationT = arcmesh::transpose(camera.worldToCamera.rotation);
    const bool distort = camera.intrinsics.model == CameraModel::radialTangential;
    for (std::uint32_t y = 0; y < camera.height; ++y) {
        for (std::uint32_t x = 0; x < camera.width; ++x) {
            Vec3 normalized{(static_cast<double>(x) - camera.intrinsics.cx) /
                                camera.intrinsics.fx,
                            (static_cast<double>(y) - camera.intrinsics.cy) /
                                camera.intrinsics.fy,
                            1.0};
            if (distort) {
                bool valid = false;
                const auto undistorted =
                    arcmesh::undistortNormalized(camera.intrinsics, {normalized.x, normalized.y},
                                                 valid);
                if (!valid) {
                    continue;
                }
                normalized = {undistorted.x, undistorted.y, 1.0};
            }
            const Vec3 dirCamera = normalized;
            const Vec3 dirWorld = rotationT * dirCamera;
            double bestT = std::numeric_limits<double>::infinity();
            int bestIndex = -1;
            for (std::size_t index = 0; index < surfaces.size(); ++index) {
                const auto& surface = surfaces[index];
                const double denominator = arcmesh::dot(surface.normal, dirWorld);
                if (std::fabs(denominator) < 1e-12) {
                    continue;
                }
                const double t =
                    (surface.d - arcmesh::dot(surface.normal, center)) / denominator;
                if (t <= 1e-9 || t >= bestT) {
                    continue;
                }
                const Vec3 point = center + dirWorld * t;
                if (point.x < surface.coverXMin || point.x > surface.coverXMax) {
                    continue;
                }
                bestT = t;
                bestIndex = static_cast<int>(index);
            }
            if (bestIndex >= 0) {
                const Vec3 point = center + dirWorld * bestT;
                const Vec3 color = surfaces[static_cast<std::size_t>(bestIndex)].flat
                                       ? Vec3{0.5, 0.5, 0.5}
                                       : wallpaper(point, textureFreq);
                float* pixel = image.data() +
                               (static_cast<std::size_t>(y) * camera.width + x) * 3;
                pixel[0] = static_cast<float>(color.x);
                pixel[1] = static_cast<float>(color.y);
                pixel[2] = static_cast<float>(color.z);
            }
        }
    }
    return image;
}

inline SweepImage sweepImage(const std::vector<float>& image,
                             std::uint32_t width = kWidth, std::uint32_t height = kHeight)
{
    return {image.data(), width, height};
}

// Exact per-pixel camera-z depth of the rendered surfaces (same nearest
// ray/plane intersection as renderSurfaces), as a SweepPixel array usable as
// an occlusion / geometry-consistency map. Pixels with no surface hit are
// invalid (depth 0).
inline std::vector<SweepPixel> analyticDepthMap(const Camera& camera,
                                                const std::vector<Surface>& surfaces)
{
    std::vector<SweepPixel> map(static_cast<std::size_t>(camera.width) * camera.height);
    const Vec3 center = camera.worldToCamera.center();
    const auto rotationT = arcmesh::transpose(camera.worldToCamera.rotation);
    const bool distort = camera.intrinsics.model == CameraModel::radialTangential;
    for (std::uint32_t y = 0; y < camera.height; ++y) {
        for (std::uint32_t x = 0; x < camera.width; ++x) {
            Vec3 normalized{(static_cast<double>(x) - camera.intrinsics.cx) /
                                camera.intrinsics.fx,
                            (static_cast<double>(y) - camera.intrinsics.cy) /
                                camera.intrinsics.fy,
                            1.0};
            if (distort) {
                bool valid = false;
                const auto undistorted =
                    arcmesh::undistortNormalized(camera.intrinsics, {normalized.x, normalized.y},
                                                 valid);
                if (!valid) {
                    continue;
                }
                normalized = {undistorted.x, undistorted.y, 1.0};
            }
            const Vec3 dirWorld = rotationT * normalized;
            double bestT = std::numeric_limits<double>::infinity();
            int bestIndex = -1;
            for (std::size_t index = 0; index < surfaces.size(); ++index) {
                const auto& surface = surfaces[index];
                const double denominator = arcmesh::dot(surface.normal, dirWorld);
                if (std::fabs(denominator) < 1e-12) {
                    continue;
                }
                const double t =
                    (surface.d - arcmesh::dot(surface.normal, center)) / denominator;
                if (t <= 1e-9 || t >= bestT) {
                    continue;
                }
                const Vec3 point = center + dirWorld * t;
                if (point.x < surface.coverXMin || point.x > surface.coverXMax) {
                    continue;
                }
                bestT = t;
                bestIndex = static_cast<int>(index);
            }
            if (bestIndex >= 0) {
                const Vec3 point = center + dirWorld * bestT;
                auto& entry = map[static_cast<std::size_t>(y) * camera.width + x];
                entry.valid = true;
                entry.depth = camera.worldToCamera.apply(point).z;
                entry.inverseDepth = 1.0 / entry.depth;
            }
        }
    }
    return map;
}

inline SweepOptions defaultOptions(double minDepth, double maxDepth,
                                   std::uint32_t planeCount = 129)
{
    SweepOptions options;
    options.minDepth = minDepth;
    options.maxDepth = maxDepth;
    options.planeCount = planeCount;
    options.patchRadius = 2;
    options.minSupport = 1;
    return options;
}

inline const SweepPixel& pixelAt(const SweepResult& result, std::uint32_t x, std::uint32_t y)
{
    return result.pixels[static_cast<std::size_t>(y) * result.width + x];
}

inline std::size_t interiorCount(std::uint32_t width = kWidth, std::uint32_t height = kHeight,
                                 std::uint32_t radius = 2)
{
    return static_cast<std::size_t>(width - 2 * radius) * (height - 2 * radius);
}

} // namespace arcmesh::testkit
