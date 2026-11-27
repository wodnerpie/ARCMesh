#include "geometry/synthetic.h"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace arcmesh {
namespace {

Camera makeCamera(std::uint64_t id, const TwoCameraOptions& options, double baseline)
{
    Camera camera;
    camera.id = id;
    camera.width = options.width;
    camera.height = options.height;
    camera.intrinsics.model = CameraModel::pinhole;
    camera.intrinsics.fx = options.focal;
    camera.intrinsics.fy = options.focal;
    camera.intrinsics.cx = static_cast<double>(options.width) * 0.5;
    camera.intrinsics.cy = static_cast<double>(options.height) * 0.5;
    camera.worldToCamera.translation = {-baseline, 0.0, 0.0};
    return camera;
}

SceneObservation observePinhole(const Camera& camera, const Vec3& point)
{
    SceneObservation observation;
    const auto cameraPoint = camera.worldToCamera.apply(point);
    if (!isFinite(cameraPoint) || cameraPoint.z <= 0.0) {
        return observation;
    }
    observation.pixel.x = camera.intrinsics.fx * cameraPoint.x / cameraPoint.z +
                          camera.intrinsics.cx;
    observation.pixel.y = camera.intrinsics.fy * cameraPoint.y / cameraPoint.z +
                          camera.intrinsics.cy;
    observation.depth = cameraPoint.z;
    observation.valid = inImage(camera, observation.pixel.x, observation.pixel.y);
    return observation;
}

double endpoint(std::uint32_t index, std::uint32_t count, double minimum, double maximum)
{
    if (count <= 1) {
        return (minimum + maximum) * 0.5;
    }
    return minimum + (maximum - minimum) * static_cast<double>(index) /
                         static_cast<double>(count - 1);
}

void validateOptions(const TwoCameraOptions& options)
{
    if (options.width == 0 || options.height == 0 || options.focal <= 0.0 ||
        options.baseline <= 0.0 || options.distance <= 0.0 || options.gridX == 0 ||
        options.gridY == 0 || options.sphereLatitudes == 0 || options.sphereLongitudes == 0) {
        throw std::invalid_argument("Synthetic scene options must be positive.");
    }
}

} // namespace

SyntheticScene makeTwoCameraPlaneScene(const TwoCameraOptions& options)
{
    validateOptions(options);
    SyntheticScene scene;
    scene.cameras[0] = makeCamera(0, options, 0.0);
    scene.cameras[1] = makeCamera(1, options, options.baseline);

    const double halfX =
        0.6 * options.distance * static_cast<double>(options.width) / (2.0 * options.focal);
    const double halfY =
        0.6 * options.distance * static_cast<double>(options.height) / (2.0 * options.focal);
    scene.observations[0].reserve(static_cast<std::size_t>(options.gridX) * options.gridY);
    scene.observations[1].reserve(static_cast<std::size_t>(options.gridX) * options.gridY);
    scene.points.reserve(static_cast<std::size_t>(options.gridX) * options.gridY);
    scene.normals.reserve(static_cast<std::size_t>(options.gridX) * options.gridY);

    for (std::uint32_t row = 0; row < options.gridY; ++row) {
        for (std::uint32_t column = 0; column < options.gridX; ++column) {
            const Vec3 point{endpoint(column, options.gridX, -halfX, halfX),
                             endpoint(row, options.gridY, -halfY, halfY),
                             options.distance};
            scene.points.push_back(point);
            scene.normals.push_back({0.0, 0.0, -1.0});
            scene.observations[0].push_back(observePinhole(scene.cameras[0], point));
            scene.observations[1].push_back(observePinhole(scene.cameras[1], point));
        }
    }
    return scene;
}

SyntheticScene makeTwoCameraSphereScene(const TwoCameraOptions& options)
{
    validateOptions(options);
    SyntheticScene scene;
    scene.cameras[0] = makeCamera(0, options, 0.0);
    scene.cameras[1] = makeCamera(1, options, options.baseline);

    const Vec3 center{options.baseline * 0.5, 0.0, options.distance};
    const double radius = 0.4 * options.distance;
    const auto pointCount = static_cast<std::size_t>(options.sphereLatitudes) *
                            options.sphereLongitudes;
    scene.points.reserve(pointCount);
    scene.normals.reserve(pointCount);
    scene.observations[0].reserve(pointCount);
    scene.observations[1].reserve(pointCount);
    const double pi = std::numbers::pi;
    const auto cameraCenter0 = scene.cameras[0].worldToCamera.center();
    const auto cameraCenter1 = scene.cameras[1].worldToCamera.center();

    for (std::uint32_t latitude = 0; latitude < options.sphereLatitudes; ++latitude) {
        const double phi =
            endpoint(latitude, options.sphereLatitudes, -pi * 0.5, pi * 0.5);
        for (std::uint32_t longitude = 0; longitude < options.sphereLongitudes; ++longitude) {
            const double theta =
                2.0 * pi * static_cast<double>(longitude) /
                static_cast<double>(options.sphereLongitudes);
            const Vec3 normal{std::cos(phi) * std::cos(theta),
                              std::cos(phi) * std::sin(theta),
                              std::sin(phi)};
            const auto point = center + normal * radius;
            scene.points.push_back(point);
            scene.normals.push_back(normal);

            auto observation0 = observePinhole(scene.cameras[0], point);
            observation0.valid = observation0.valid &&
                                 dot(normal, cameraCenter0 - point) > 1e-9;
            auto observation1 = observePinhole(scene.cameras[1], point);
            observation1.valid = observation1.valid &&
                                 dot(normal, cameraCenter1 - point) > 1e-9;
            scene.observations[0].push_back(observation0);
            scene.observations[1].push_back(observation1);
        }
    }
    return scene;
}

} // namespace arcmesh
