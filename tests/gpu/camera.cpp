#include "geometry/camera.h"
#include "geometry/synthetic.h"
#include "gpu/camera.h"
#include "gpu/runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::CameraModel;
using arcmesh::DeviceContext;
using arcmesh::PixelDepthF;
using arcmesh::Point3f;
using arcmesh::ProjectionF;
using arcmesh::SyntheticScene;
using arcmesh::Vec3;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void requireNear(double actual, double expected, double tolerance, std::string_view message)
{
    if (std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error(std::string(message) + " (actual " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected) + ")");
    }
}

void requireVecNear(const Vec3& actual, const Vec3& expected, double tolerance,
                    std::string_view message)
{
    requireNear(actual.x, expected.x, tolerance, message);
    requireNear(actual.y, expected.y, tolerance, message);
    requireNear(actual.z, expected.z, tolerance, message);
}

void compareProjection(const Camera& camera, const std::vector<Vec3>& points,
                       const std::vector<ProjectionF>& actual, double pixelTolerance,
                       std::string_view label)
{
    require(actual.size() == points.size(), "Projection result count.");
    std::size_t validCount = 0;
    double maxPixelError = 0.0;
    double maxDepthError = 0.0;
    for (std::size_t index = 0; index < points.size(); ++index) {
        const auto expected = arcmesh::project(camera, points[index]);
        require(static_cast<bool>(actual[index].valid) == expected.valid,
                std::string(label) + " valid flag differs.");
        if (expected.valid) {
            ++validCount;
            maxPixelError = std::max(maxPixelError, std::fabs(actual[index].u - expected.u));
            maxPixelError = std::max(maxPixelError, std::fabs(actual[index].v - expected.v));
            maxDepthError = std::max(maxDepthError, std::fabs(actual[index].depth - expected.depth));
        }
    }
    require(validCount > 0, std::string(label) + " has no valid points.");
    require(maxPixelError <= pixelTolerance,
            std::string(label) + " exceeds its pixel tolerance (max " +
                std::to_string(maxPixelError) + ").");
    require(maxDepthError <= 1e-4,
            std::string(label) + " exceeds its depth tolerance (max " +
                std::to_string(maxDepthError) + ").");
}

void testProjection(DeviceContext& context)
{
    const auto plane = arcmesh::makeTwoCameraPlaneScene();
    for (const auto& camera : plane.cameras) {
        compareProjection(camera, plane.points,
                          arcmesh::projectPoints(context, camera, plane.points), 0.02,
                          "Plane projection");
    }

    const auto sphere = arcmesh::makeTwoCameraSphereScene();
    for (const auto& camera : sphere.cameras) {
        compareProjection(camera, sphere.points,
                          arcmesh::projectPoints(context, camera, sphere.points), 0.02,
                          "Sphere projection");
    }

    for (std::size_t view = 0; view < 2; ++view) {
        Camera distorted = plane.cameras[view];
        distorted.intrinsics.model = CameraModel::radialTangential;
        distorted.intrinsics.k1 = -0.12;
        distorted.intrinsics.k2 = 0.05;
        distorted.intrinsics.p1 = 0.001;
        distorted.intrinsics.p2 = -0.002;
        distorted.intrinsics.k3 = 0.01;
        compareProjection(distorted, plane.points,
                          arcmesh::projectPoints(context, distorted, plane.points), 0.02,
                          "Distorted projection");
    }
}

void compareUnprojection(DeviceContext& context, const Camera& camera,
                         const std::vector<PixelDepthF>& pixels,
                         const std::vector<Vec3>& expected, double tolerance,
                         std::string_view label)
{
    const auto actual = arcmesh::unprojectPixels(context, camera, pixels);
    require(actual.size() == expected.size(), "Unprojection result count.");
    double maxError = 0.0;
    std::size_t validCount = 0;
    for (std::size_t index = 0; index < expected.size(); ++index) {
        require(actual[index].valid != 0, std::string(label) + " rejected a valid pixel.");
        ++validCount;
        maxError = std::max(maxError, std::fabs(actual[index].world.x - expected[index].x));
        maxError = std::max(maxError, std::fabs(actual[index].world.y - expected[index].y));
        maxError = std::max(maxError, std::fabs(actual[index].world.z - expected[index].z));
    }
    require(validCount > 0, std::string(label) + " has no valid unprojection pixels.");
    require(maxError <= tolerance,
            std::string(label) + " exceeds its world tolerance (max " +
                std::to_string(maxError) + ").");
}

void testUnprojection(DeviceContext& context)
{
    const auto checkScene = [&](const SyntheticScene& scene, std::string_view label) {
        for (std::size_t view = 0; view < 2; ++view) {
            const auto& camera = scene.cameras[view];
            std::vector<PixelDepthF> pixels;
            std::vector<Vec3> expected;
            for (const auto& observation : scene.observations[view]) {
                if (!observation.valid) {
                    continue;
                }
                pixels.push_back({static_cast<float>(observation.pixel.x),
                                  static_cast<float>(observation.pixel.y),
                                  static_cast<float>(observation.depth)});
                const auto unprojected =
                    arcmesh::unproject(camera, observation.pixel.x, observation.pixel.y,
                                       observation.depth);
                require(unprojected.valid, "CPU unprojection of a generated pixel failed.");
                expected.push_back(unprojected.world);
            }
            compareUnprojection(context, camera, pixels, expected, 1e-4, label);
        }
    };
    checkScene(arcmesh::makeTwoCameraPlaneScene(), "Plane unprojection");
    checkScene(arcmesh::makeTwoCameraSphereScene(), "Sphere unprojection");

    auto distorted = arcmesh::makeTwoCameraPlaneScene().cameras[0];
    distorted.intrinsics.model = CameraModel::radialTangential;
    distorted.intrinsics.k1 = -0.12;
    distorted.intrinsics.k2 = 0.05;
    distorted.intrinsics.p1 = 0.001;
    distorted.intrinsics.p2 = -0.002;
    distorted.intrinsics.k3 = 0.01;
    const auto plane = arcmesh::makeTwoCameraPlaneScene();
    std::vector<PixelDepthF> pixels;
    std::vector<Vec3> expected;
    for (const auto& point : plane.points) {
        const auto projected = arcmesh::project(distorted, point);
        if (!projected.valid) {
            continue;
        }
        pixels.push_back({static_cast<float>(projected.u), static_cast<float>(projected.v),
                          static_cast<float>(projected.depth)});
        const auto unprojected =
            arcmesh::unproject(distorted, projected.u, projected.v, projected.depth);
        require(unprojected.valid, "CPU distorted unprojection failed.");
        expected.push_back(unprojected.world);
    }
    compareUnprojection(context, distorted, pixels, expected, 2e-4, "Distorted unprojection");
}

void testInvalidAndBatchSizes(DeviceContext& context)
{
    const auto camera = arcmesh::makeTwoCameraPlaneScene().cameras[0];
    const std::vector<Vec3> invalid = {{0.0, 0.0, 0.0}, {0.0, 0.0, -1.0}, {0.0, 0.0, 1e-9},
                                       {1.0, 2.0, 3.0}};
    const auto projections = arcmesh::projectPoints(context, camera, invalid);
    require(projections.size() == invalid.size(), "Invalid batch count.");
    for (std::size_t index = 0; index < 3; ++index) {
        require(projections[index].valid == 0, "Non-positive depth must be rejected on GPU.");
    }
    require(projections[3].valid != 0, "A positive-depth point must remain valid.");

    const auto scene = arcmesh::makeTwoCameraPlaneScene();
    for (const std::size_t count : {std::size_t{1}, std::size_t{17}, std::size_t{257}}) {
        std::vector<Vec3> points(count);
        for (std::size_t index = 0; index < count; ++index) {
            points[index] = {static_cast<double>(index % 9) * 0.1 - 0.4,
                             static_cast<double>(index / 9) * 0.1 - 0.4, 2.0};
        }
        const auto result = arcmesh::projectPoints(context, scene.cameras[0], points);
        require(result.size() == count, "Batch projection count.");
    }
    const auto empty = arcmesh::projectPoints(context, scene.cameras[0],
                                               std::span<const Vec3>{});
    require(empty.empty(), "Empty projection batch must return empty.");
}

} // namespace

int main()
{
    try {
        const auto discovery = arcmesh::discoverArcDevices();
        if (!discovery.selected) {
            throw std::runtime_error("GPU camera tests require the selected Arc A770.");
        }
        DeviceContext context(discovery.selected->device);
        testProjection(context);
        testUnprojection(context);
        testInvalidAndBatchSizes(context);
        require(context.memoryStats().ownedBytes == 0,
                "GPU camera tests leaked tracked device memory.");
        std::cout << "All GPU camera tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GPU camera test failed: " << error.what() << '\n';
        return 1;
    }
}
