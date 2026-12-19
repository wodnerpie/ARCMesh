#include "geometry/camera.h"
#include "geometry/capture_envelope.h"
#include "geometry/math.h"
#include "geometry/se3.h"
#include "geometry/synthetic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::CameraModel;
using arcmesh::Intrinsics;
using arcmesh::Mat3;
using arcmesh::Rigid3;
using arcmesh::Se3Tangent;
using arcmesh::SyntheticScene;
using arcmesh::Vec2;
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

void requireMatNear(const Mat3& actual, const Mat3& expected, double tolerance,
                    std::string_view message)
{
    for (std::size_t index = 0; index < 9; ++index) {
        requireNear(actual.m[index], expected.m[index], tolerance, message);
    }
}

template <class Error, class Action>
void expectThrow(Action action, std::string_view message)
{
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(std::string(message));
}

Camera pinholeCamera()
{
    Camera camera;
    camera.width = 640;
    camera.height = 480;
    camera.intrinsics.model = CameraModel::pinhole;
    camera.intrinsics.fx = 500.0;
    camera.intrinsics.fy = 500.0;
    camera.intrinsics.cx = 320.0;
    camera.intrinsics.cy = 240.0;
    return camera;
}

void testMathAndRigid()
{
    const Vec3 a{1.0, -2.0, 3.0};
    const Vec3 b{0.5, 4.0, -1.0};
    requireVecNear(arcmesh::skew(a) * b, arcmesh::cross(a, b), 1e-12,
                   "Skew matrix must implement the cross product.");
    requireVecNear(arcmesh::vee(arcmesh::skew(a)), a, 1e-12, "Vee must invert skew.");
    require(arcmesh::isApproxRotation(arcmesh::identity3()), "Identity must be a rotation.");

    const Mat3 rz{{0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0}};
    const Rigid3 transform{rz, {1.0, 2.0, 3.0}};
    requireVecNear(transform.apply({1.0, 0.0, 0.0}), {1.0, 3.0, 3.0}, 1e-12,
                   "Rigid transform application.");
    requireVecNear(transform.applyInverse({1.0, 3.0, 3.0}), {1.0, 0.0, 0.0}, 1e-12,
                   "Rigid transform inverse application.");
    requireVecNear(transform.center(), {-2.0, 1.0, -3.0}, 1e-12,
                   "Camera center must be -R^T t.");
    requireMatNear(transform.compose(transform.inverse()).rotation, arcmesh::identity3(), 1e-12,
                   "Composition with the inverse must be identity.");
    requireVecNear(transform.compose(transform.inverse()).translation, {0.0, 0.0, 0.0}, 1e-12,
                   "Composition with the inverse must cancel translation.");
    require(transform.isApproxRotation(), "A proper rotation must pass validation.");

    Mat3 scaled = rz;
    scaled.m[1] *= 1.01;
    require(!arcmesh::isApproxRotation(scaled), "A scaled matrix must not pass as a rotation.");
}

void testSe3()
{
    requireMatNear(arcmesh::so3Exp({0.0, 0.0, 0.0}), arcmesh::identity3(), 1e-15,
                   "Zero rotation vector must produce identity.");
    const auto quarterTurn = arcmesh::so3Exp({0.0, 0.0, 3.14159265358979323846 / 2.0});
    const Mat3 expectedQuarter{{0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0}};
    requireMatNear(quarterTurn, expectedQuarter, 1e-12, "Known 90-degree Z rotation.");
    requireVecNear(arcmesh::so3Log(quarterTurn), {0.0, 0.0, 3.14159265358979323846 / 2.0},
                   1e-12, "Known rotation logarithm.");

    const std::array<Vec3, 4> moderate = {{
        {1e-9, -2e-9, 3e-9},
        {0.3, -0.4, 0.5},
        {-0.7, 0.2, 0.1},
        {0.0, 0.0, 1.0},
    }};
    for (const auto& omega : moderate) {
        const auto rotation = arcmesh::so3Exp(omega);
        requireMatNear(arcmesh::so3Exp(arcmesh::so3Log(rotation)), rotation, 1e-10,
                       "SO(3) exp/log round trip.");
        requireVecNear(arcmesh::so3Log(rotation), omega, 1e-9, "SO(3) log vector round trip.");
    }

    constexpr double pi = 3.14159265358979323846;
    for (const auto& axis : {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0},
                             arcmesh::normalized(Vec3{1.0, 2.0, 3.0})}) {
        const auto rotation = arcmesh::so3Exp(axis * (pi - 1e-8));
        requireMatNear(arcmesh::so3Exp(arcmesh::so3Log(rotation)), rotation, 1e-7,
                       "SO(3) log near pi must reconstruct the rotation.");
        const auto exact = arcmesh::so3Exp(axis * pi);
        requireMatNear(arcmesh::so3Exp(arcmesh::so3Log(exact)), exact, 1e-7,
                       "SO(3) log at pi must reconstruct the rotation.");
    }

    const Se3Tangent tangent{{0.2, -0.3, 0.4}, {1.5, -0.5, 2.0}};
    const auto transform = arcmesh::se3Exp(tangent);
    require(transform.isApproxRotation(), "SE(3) exponential must produce a rotation.");
    const auto roundTrip = arcmesh::se3Exp(arcmesh::se3Log(transform));
    requireMatNear(roundTrip.rotation, transform.rotation, 1e-9,
                   "SE(3) exp/log rotation round trip.");
    requireVecNear(roundTrip.translation, transform.translation, 1e-9,
                   "SE(3) exp/log translation round trip.");
    const auto recovered = arcmesh::se3Log(transform);
    requireVecNear(recovered.omega, tangent.omega, 1e-9, "SE(3) log rotation vector.");
    requireVecNear(recovered.upsilon, tangent.upsilon, 1e-9, "SE(3) log translation vector.");

    const Se3Tangent tiny{{1e-9, -2e-9, 3e-9}, {-4e-9, 5e-9, -6e-9}};
    requireVecNear(arcmesh::se3Log(arcmesh::se3Exp(tiny)).upsilon, tiny.upsilon, 1e-12,
                   "Small SE(3) translation log.");

    const Se3Tangent nearPi{{0.0, 0.0, pi - 1e-8}, {0.3, 0.2, -0.1}};
    const auto nearPiTransform = arcmesh::se3Exp(nearPi);
    const auto nearPiRoundTrip = arcmesh::se3Exp(arcmesh::se3Log(nearPiTransform));
    requireMatNear(nearPiRoundTrip.rotation, nearPiTransform.rotation, 1e-7,
                   "SE(3) near-pi rotation round trip.");
    requireVecNear(nearPiRoundTrip.translation, nearPiTransform.translation, 1e-7,
                   "SE(3) near-pi translation round trip.");

    const Se3Tangent delta{{0.01, -0.02, 0.03}, {0.04, 0.05, -0.06}};
    requireMatNear(arcmesh::perturbLeft(transform, delta).rotation,
                   arcmesh::se3Exp(delta).compose(transform).rotation, 1e-12,
                   "Left perturbation convention.");
    requireMatNear(arcmesh::perturbRight(transform, delta).rotation,
                   transform.compose(arcmesh::se3Exp(delta)).rotation, 1e-12,
                   "Right perturbation convention.");
    require(arcmesh::isFinite(transform), "Finite SE(3) transform must validate.");
}

void testPinholeProjection()
{
    const auto camera = pinholeCamera();
    require(arcmesh::validateCamera(camera), "Valid pinhole camera rejected.");
    require(arcmesh::inImage(camera, 0.0, 0.0), "Top-left pixel center must be inside.");
    require(arcmesh::inImage(camera, 639.0, 479.0), "Bottom-right pixel center must be inside.");
    require(!arcmesh::inImage(camera, -0.001, 0.0), "Left of the image must be outside.");
    require(!arcmesh::inImage(camera, 640.0, 0.0), "Right of the last center must be outside.");

    const auto center = arcmesh::project(camera, {0.0, 0.0, 2.0});
    require(center.valid, "Point in front must project.");
    requireNear(center.u, 320.0, 1e-12, "Pinhole center u.");
    requireNear(center.v, 240.0, 1e-12, "Pinhole center v.");
    requireNear(center.depth, 2.0, 1e-12, "Pinhole center depth.");

    const auto offset = arcmesh::project(camera, {1.0, -0.5, 2.0});
    requireNear(offset.u, 570.0, 1e-12, "Pinhole offset u.");
    requireNear(offset.v, 115.0, 1e-12, "Pinhole offset v.");

    Camera translated = camera;
    translated.worldToCamera.translation = {-1.0, 0.0, 0.0};
    const auto shifted = arcmesh::project(translated, {1.0, 0.0, 2.0});
    requireNear(shifted.u, 320.0, 1e-12, "Translated camera u.");
    requireNear(shifted.v, 240.0, 1e-12, "Translated camera v.");

    const auto unprojected = arcmesh::unproject(camera, 570.0, 115.0, 2.0);
    require(unprojected.valid, "Valid pixel and depth must unproject.");
    requireVecNear(unprojected.camera, {1.0, -0.5, 2.0}, 1e-12, "Unprojected camera point.");
    requireVecNear(unprojected.world, {1.0, -0.5, 2.0}, 1e-12, "Unprojected world point.");
    require(!arcmesh::unproject(camera, 320.0, 240.0, 0.0).valid,
            "Zero depth must be rejected.");
    require(!arcmesh::unproject(camera, 320.0, 240.0, -1.0).valid,
            "Negative depth must be rejected.");
    require(!arcmesh::project(camera, {0.0, 0.0, 0.0}).valid, "Zero camera z must be rejected.");
    require(!arcmesh::project(camera, {0.0, 0.0, -1.0}).valid, "Negative camera z must be rejected.");

    auto invalid = camera;
    invalid.intrinsics.fx = 0.0;
    require(!arcmesh::validateCamera(invalid), "Zero focal length must be rejected.");
    expectThrow<std::invalid_argument>(
        [&] { arcmesh::requireValidCamera(invalid); },
        "Invalid camera must throw when required.");
    invalid = camera;
    invalid.intrinsics.k1 = std::numeric_limits<double>::quiet_NaN();
    require(!arcmesh::validateCamera(invalid), "NaN distortion must be rejected.");
    invalid = camera;
    invalid.worldToCamera.rotation.m[0] = 2.0;
    require(!arcmesh::validateCamera(invalid), "Non-orthonormal rotation must be rejected.");
    invalid = camera;
    invalid.width = 0;
    require(!arcmesh::validateCamera(invalid), "Zero image width must be rejected.");
    invalid = camera;
    invalid.intrinsics.model = static_cast<CameraModel>(99);
    require(!arcmesh::validateCamera(invalid), "Unknown camera model must be rejected.");
}

void testDistortion()
{
    Intrinsics intrinsics;
    intrinsics.model = CameraModel::radialTangential;
    intrinsics.fx = 500.0;
    intrinsics.fy = 520.0;
    intrinsics.cx = 320.0;
    intrinsics.cy = 240.0;
    intrinsics.k1 = -0.12;
    intrinsics.k2 = 0.05;
    intrinsics.p1 = 0.001;
    intrinsics.p2 = -0.002;
    intrinsics.k3 = 0.01;

    for (const Vec2 normalized : {Vec2{0.1, 0.2}, Vec2{-0.4, 0.3}, Vec2{0.5, -0.2},
                                  Vec2{0.0, 0.0}}) {
        const auto distorted = arcmesh::distortNormalized(intrinsics, normalized);
        bool valid = false;
        const auto recovered = arcmesh::undistortNormalized(intrinsics, distorted, valid);
        require(valid, "Moderate distortion inversion must converge.");
        requireNear(recovered.x, normalized.x, 1e-12, "Undistorted x round trip.");
        requireNear(recovered.y, normalized.y, 1e-12, "Undistorted y round trip.");
    }

    Camera camera;
    camera.width = 640;
    camera.height = 480;
    camera.intrinsics = intrinsics;
    const Vec3 cameraPoint{0.6, -0.4, 2.0};
    const auto projected = arcmesh::projectCamera(camera, cameraPoint);
    require(projected.valid, "Distorted point must project.");
    const auto unprojected = arcmesh::unproject(camera, projected.u, projected.v, projected.depth);
    require(unprojected.valid, "Distorted projection must invert.");
    requireVecNear(unprojected.camera, cameraPoint, 1e-9, "Distorted camera-space round trip.");

    const auto pinholeDistorted =
        arcmesh::distortNormalized(Intrinsics{}, {0.25, -0.125});
    requireNear(pinholeDistorted.x, 0.25, 0.0, "Pinhole distortion must be identity.");
    requireNear(pinholeDistorted.y, -0.125, 0.0, "Pinhole distortion must be identity.");
}

void testJacobians()
{
    Camera camera;
    camera.width = 800;
    camera.height = 600;
    camera.intrinsics.model = CameraModel::radialTangential;
    camera.intrinsics.fx = 600.0;
    camera.intrinsics.fy = 610.0;
    camera.intrinsics.cx = 400.0;
    camera.intrinsics.cy = 300.0;
    camera.intrinsics.k1 = -0.08;
    camera.intrinsics.k2 = 0.03;
    camera.intrinsics.p1 = 0.0005;
    camera.intrinsics.p2 = -0.001;
    camera.intrinsics.k3 = 0.005;
    camera.worldToCamera =
        arcmesh::se3Exp({{0.05, -0.1, 0.2}, {0.1, -0.2, 0.3}});
    const Vec3 world{0.4, -0.3, 2.1};
    const auto cameraPoint = camera.worldToCamera.apply(world);
    require(cameraPoint.z > 0.0, "Jacobian test point must be in front.");

    const auto analytical = arcmesh::projectionJacobianCamera(camera, cameraPoint);
    constexpr double epsilon = 1e-6;
    for (int column = 0; column < 3; ++column) {
        Vec3 offset;
        if (column == 0) {
            offset.x = epsilon;
        } else if (column == 1) {
            offset.y = epsilon;
        } else {
            offset.z = epsilon;
        }
        const auto plus = arcmesh::projectCamera(camera, cameraPoint + offset);
        const auto minus = arcmesh::projectCamera(camera, cameraPoint - offset);
        require(plus.valid && minus.valid, "Finite-difference point must be visible.");
        requireNear(analytical.m[0][column], (plus.u - minus.u) / (2.0 * epsilon), 1e-5,
                    "Camera Jacobian du.");
        requireNear(analytical.m[1][column], (plus.v - minus.v) / (2.0 * epsilon), 1e-5,
                    "Camera Jacobian dv.");
    }

    const auto worldJacobian = arcmesh::projectionJacobianWorld(camera, world);
    for (int column = 0; column < 3; ++column) {
        Vec3 offset;
        if (column == 0) {
            offset.x = epsilon;
        } else if (column == 1) {
            offset.y = epsilon;
        } else {
            offset.z = epsilon;
        }
        const auto plus = arcmesh::project(camera, world + offset);
        const auto minus = arcmesh::project(camera, world - offset);
        requireNear(worldJacobian.m[0][column], (plus.u - minus.u) / (2.0 * epsilon), 1e-5,
                    "World Jacobian du.");
        requireNear(worldJacobian.m[1][column], (plus.v - minus.v) / (2.0 * epsilon), 1e-5,
                    "World Jacobian dv.");
    }

    const auto checkPoseJacobian = [&](const Camera& poseCamera, const Vec3& poseWorld) {
        const auto poseJacobian = arcmesh::projectionJacobianPoseLeft(poseCamera, poseWorld);
        for (int column = 0; column < 6; ++column) {
            Se3Tangent delta;
            Vec3* vector = column < 3 ? &delta.omega : &delta.upsilon;
            if (column == 0 || column == 3) {
                vector->x = epsilon;
            } else if (column == 1 || column == 4) {
                vector->y = epsilon;
            } else {
                vector->z = epsilon;
            }
            auto plus = poseCamera;
            plus.worldToCamera = arcmesh::perturbLeft(poseCamera.worldToCamera, delta);
            auto minus = poseCamera;
            minus.worldToCamera = arcmesh::perturbLeft(poseCamera.worldToCamera, -delta);
            const auto plusPoint = arcmesh::project(plus, poseWorld);
            const auto minusPoint = arcmesh::project(minus, poseWorld);
            requireNear(poseJacobian.m[0][column],
                        (plusPoint.u - minusPoint.u) / (2.0 * epsilon), 1e-5,
                        "Pose Jacobian du.");
            requireNear(poseJacobian.m[1][column],
                        (plusPoint.v - minusPoint.v) / (2.0 * epsilon), 1e-5,
                        "Pose Jacobian dv.");
        }
    };
    checkPoseJacobian(camera, world);

    Camera nearPiCamera = camera;
    nearPiCamera.worldToCamera =
        arcmesh::se3Exp({{0.0, 0.0, 3.14159265358979323846 - 1e-5}, {0.0, 0.0, 0.0}});
    checkPoseJacobian(nearPiCamera, {0.2, -0.1, 2.0});

    expectThrow<std::domain_error>(
        [&] { (void)arcmesh::projectionJacobianCamera(camera, {0.1, 0.2, 0.0}); },
        "Jacobian at zero depth must be rejected.");
}

void testIntrinsicsTransforms()
{
    const Intrinsics original = pinholeCamera().intrinsics;
    const auto scaled = arcmesh::scaledIntrinsics(original, 0.5);
    requireNear(scaled.fx, 250.0, 1e-12, "Scaled fx.");
    requireNear(scaled.fy, 250.0, 1e-12, "Scaled fy.");
    requireNear(scaled.cx, 159.75, 1e-12, "Half-pixel scaled cx.");
    requireNear(scaled.cy, 119.75, 1e-12, "Half-pixel scaled cy.");

    const auto cropped = arcmesh::croppedIntrinsics(original, 10.0, 20.0);
    requireNear(cropped.cx, 310.0, 1e-12, "Cropped cx.");
    requireNear(cropped.cy, 220.0, 1e-12, "Cropped cy.");

    Camera camera = pinholeCamera();
    const auto before = arcmesh::project(camera, {1.0, 1.0, 2.0});
    camera.intrinsics = scaled;
    const auto after = arcmesh::project(camera, {1.0, 1.0, 2.0});
    requireNear(after.u, 0.5 * (before.u + 0.5) - 0.5, 1e-12,
                "Half-pixel resize must map pixel centers.");
    requireNear(after.v, 0.5 * (before.v + 0.5) - 0.5, 1e-12,
                "Half-pixel resize must map pixel centers.");

    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::scaledIntrinsics(original, 0.0); },
        "Zero image scale must be rejected.");
}

void testSyntheticScenes()
{
    const arcmesh::TwoCameraOptions options;
    const auto plane = arcmesh::makeTwoCameraPlaneScene(options);
    require(plane.cameras[0].worldToCamera.center().x == 0.0, "Plane camera 0 center.");
    requireNear(plane.cameras[1].worldToCamera.center().x, options.baseline, 1e-12,
                "Plane camera 1 baseline.");
    require(plane.points.size() == options.gridX * options.gridY, "Plane point count.");
    require(plane.normals.size() == plane.points.size(), "Plane normal count.");
    std::size_t validBoth = 0;
    for (std::size_t index = 0; index < plane.points.size(); ++index) {
        requireNear(plane.points[index].z, options.distance, 1e-12, "Plane must be fronto-parallel.");
        requireVecNear(plane.normals[index], {0.0, 0.0, -1.0}, 1e-12, "Plane normal.");
        bool validInBoth = true;
        for (std::size_t view = 0; view < 2; ++view) {
            const auto& observation = plane.observations[view][index];
            const auto projected = arcmesh::project(plane.cameras[view], plane.points[index]);
            require(projected.valid, "Plane point must project.");
            requireNear(projected.u, observation.pixel.x, 1e-9, "Plane generated u.");
            requireNear(projected.v, observation.pixel.y, 1e-9, "Plane generated v.");
            requireNear(projected.depth, observation.depth, 1e-9, "Plane generated depth.");
            require(observation.valid ==
                        arcmesh::inImage(plane.cameras[view], observation.pixel.x,
                                         observation.pixel.y),
                    "Plane validity must match image bounds.");
            if (observation.valid) {
                const auto unprojected = arcmesh::unproject(plane.cameras[view], observation.pixel.x,
                                                            observation.pixel.y, observation.depth);
                require(unprojected.valid, "Plane observation must unproject.");
                requireVecNear(unprojected.world, plane.points[index], 1e-9,
                               "Plane unprojection must recover the point.");
            } else {
                validInBoth = false;
            }
        }
        if (validInBoth) {
            ++validBoth;
        }
    }
    require(validBoth > 40, "Plane scene needs shared visible points.");

    const auto sphere = arcmesh::makeTwoCameraSphereScene(options);
    const Vec3 center{options.baseline / 2.0, 0.0, options.distance};
    const double radius = 0.4 * options.distance;
    require(!sphere.points.empty(), "Sphere scene must contain points.");
    std::size_t sphereValidBoth = 0;
    for (std::size_t index = 0; index < sphere.points.size(); ++index) {
        requireNear(arcmesh::norm(sphere.points[index] - center), radius, 1e-9,
                    "Sphere point radius.");
        requireNear(arcmesh::norm(sphere.normals[index]), 1.0, 1e-12, "Sphere normal length.");
        requireNear(arcmesh::dot(sphere.normals[index], sphere.points[index] - center), radius,
                    1e-9, "Sphere normal must be radial.");
        bool validInBoth = true;
        for (std::size_t view = 0; view < 2; ++view) {
            const auto& observation = sphere.observations[view][index];
            if (observation.valid) {
                const auto cameraCenter = sphere.cameras[view].worldToCamera.center();
                require(arcmesh::dot(sphere.normals[index], cameraCenter - sphere.points[index]) >
                            0.0,
                        "Visible sphere points must face the camera.");
                const auto projected = arcmesh::project(sphere.cameras[view], sphere.points[index]);
                requireNear(projected.u, observation.pixel.x, 1e-9, "Sphere generated u.");
                requireNear(projected.v, observation.pixel.y, 1e-9, "Sphere generated v.");
                const auto unprojected = arcmesh::unproject(sphere.cameras[view], observation.pixel.x,
                                                            observation.pixel.y, observation.depth);
                require(unprojected.valid, "Sphere observation must unproject.");
                requireVecNear(unprojected.world, sphere.points[index], 1e-9,
                               "Sphere unprojection must recover the point.");
            } else {
                validInBoth = false;
            }
        }
        if (validInBoth) {
            ++sphereValidBoth;
        }
    }
    require(sphereValidBoth > 10, "Sphere scene needs shared visible points.");
}

void testRandomizedRoundTrips()
{
    std::mt19937 random(20261127U);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    constexpr double pi = 3.14159265358979323846;
    for (int sample = 0; sample < 120; ++sample) {
        Camera camera;
        camera.width = 800;
        camera.height = 600;
        camera.intrinsics.fx = 480.0 + 120.0 * std::fabs(unit(random));
        camera.intrinsics.fy = 480.0 + 120.0 * std::fabs(unit(random));
        camera.intrinsics.cx = 400.0 + 10.0 * unit(random);
        camera.intrinsics.cy = 300.0 + 10.0 * unit(random);
        if (sample % 2 == 0) {
            camera.intrinsics.model = CameraModel::radialTangential;
            camera.intrinsics.k1 = -0.1;
            camera.intrinsics.k2 = 0.03;
            camera.intrinsics.p1 = 0.0005;
            camera.intrinsics.p2 = -0.0008;
            camera.intrinsics.k3 = 0.005;
        }
        Vec3 omega{0.3 * unit(random), 0.3 * unit(random), 0.3 * unit(random)};
        if (sample % 10 == 0) {
            omega = {0.0, 0.0, pi - 1e-6};
        }
        camera.worldToCamera =
            arcmesh::se3Exp({omega, {0.4 * unit(random), 0.3 * unit(random),
                                      0.2 * unit(random)}});
        const Vec3 cameraPoint{2.0 * unit(random), 1.5 * unit(random),
                               0.5 + 2.5 * std::fabs(unit(random))};
        const Vec3 world = camera.worldToCamera.applyInverse(cameraPoint);
        const auto projected = arcmesh::project(camera, world);
        require(projected.valid, "Random camera point must project.");
        const auto unprojected =
            arcmesh::unproject(camera, projected.u, projected.v, projected.depth);
        require(unprojected.valid, "Random camera point must unproject.");
        requireVecNear(unprojected.world, world, 1e-8, "Random world round trip.");
        requireVecNear(unprojected.camera, cameraPoint, 1e-8, "Random camera-space round trip.");
    }
}

void testSimilarityEquivariance()
{
    Camera camera;
    camera.width = 640;
    camera.height = 480;
    camera.intrinsics.model = CameraModel::radialTangential;
    camera.intrinsics.fx = 510.0;
    camera.intrinsics.fy = 505.0;
    camera.intrinsics.cx = 318.0;
    camera.intrinsics.cy = 242.0;
    camera.intrinsics.k1 = -0.08;
    camera.intrinsics.k2 = 0.02;
    camera.intrinsics.p1 = 0.0004;
    camera.intrinsics.p2 = -0.0006;
    camera.worldToCamera = arcmesh::se3Exp({{0.05, -0.02, 0.03}, {0.2, -0.1, 0.3}});

    std::vector<Vec3> points;
    for (int row = -2; row <= 2; ++row) {
        for (int column = -2; column <= 2; ++column) {
            points.push_back({column * 0.3, row * 0.2, 2.0 + 0.1 * (row + column)});
        }
    }

    for (const double scale : {0.25, 2.5, 17.0}) {
        Camera scaled = camera;
        scaled.worldToCamera.translation = camera.worldToCamera.translation * scale;
        for (const auto& point : points) {
            const auto original = arcmesh::project(camera, point);
            const auto transformed = arcmesh::project(scaled, point * scale);
            require(original.valid && transformed.valid, "Similarity point must project.");
            requireNear(transformed.u, original.u, 1e-10, "Similarity must preserve u.");
            requireNear(transformed.v, original.v, 1e-10, "Similarity must preserve v.");
            requireNear(transformed.depth, original.depth * scale, 1e-9,
                        "Similarity must scale camera depth.");
            const auto unprojected =
                arcmesh::unproject(scaled, transformed.u, transformed.v, transformed.depth);
            require(unprojected.valid, "Similarity point must unproject.");
            requireVecNear(unprojected.world, point * scale, 1e-8,
                           "Similarity must scale the world point.");
        }
    }
}

void testCaptureEnvelope()
{
    const auto fibonacci = [](std::size_t count) {
        std::vector<Vec3> directions;
        directions.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            const double fraction = (static_cast<double>(index) + 0.5) /
                                    static_cast<double>(count);
            const double z = 1.0 - 2.0 * fraction;
            const double radius = std::sqrt(std::max(0.0, 1.0 - z * z));
            const double phi = static_cast<double>(index) * 2.399963229728653;
            directions.push_back({radius * std::cos(phi), z, radius * std::sin(phi)});
        }
        return directions;
    };
    const auto rings = [](std::size_t count, const std::vector<double>& elevations,
                          const std::vector<double>& offsets) {
        std::vector<Vec3> directions;
        const std::size_t per = (count + elevations.size() - 1) / elevations.size();
        for (std::size_t ring = 0; ring < elevations.size(); ++ring) {
            const double elevation = elevations[ring] * 3.14159265358979323846 / 180.0;
            for (std::size_t step = 0; step < per && directions.size() < count; ++step) {
                const double azimuth =
                    (offsets[ring] + 360.0 * static_cast<double>(step) /
                                           static_cast<double>(per)) *
                    3.14159265358979323846 / 180.0;
                directions.push_back({std::cos(elevation) * std::cos(azimuth),
                                      std::sin(elevation),
                                      std::cos(elevation) * std::sin(azimuth)});
            }
        }
        return directions;
    };
    const auto centres = [](const std::vector<Vec3>& directions) {
        std::vector<Vec3> result;
        result.reserve(directions.size());
        for (const Vec3& direction : directions) {
            result.push_back(direction * 3.0);
        }
        return result;
    };

    arcmesh::CaptureEnvelopeOptions options;
    // A well-covered three-ring capture is inside the frozen envelope.
    const std::vector<Vec3> good =
        centres(rings(36, {-55.0, 0.0, 55.0}, {0.0, 15.0, 0.0}));
    const arcmesh::CaptureEnvelopeMetrics goodMetrics =
        arcmesh::measureCaptureCoverage(good, {0.0, 0.0, 0.0});
    require(goodMetrics.views == 36, "capture envelope: every good view is usable");
    require(goodMetrics.nearestNeighborMaxDeg <= 35.0,
            "capture envelope: good ring nearest-neighbour is within 35 degrees");
    require(goodMetrics.coveringRadiusDeg <= 35.0,
            "capture envelope: good ring covering radius is within 35 degrees");
    std::string reason;
    require(arcmesh::captureEnvelopePasses(goodMetrics, options, &reason),
            "capture envelope: good ring passes: " + reason);
    require(reason.empty(), "capture envelope: pass leaves no reason");

    // A two-ring capture leaves the bottom cap unseen; covering radius exposes it.
    const std::vector<Vec3> twoRings =
        centres(rings(24, {28.0, -18.0}, {0.0, 180.0}));
    const arcmesh::CaptureEnvelopeMetrics capMetrics =
        arcmesh::measureCaptureCoverage(twoRings, {0.0, 0.0, 0.0});
    require(capMetrics.coveringRadiusDeg > 60.0,
            "capture envelope: the two-ring cap is measured as a large gap");
    require(!arcmesh::captureEnvelopePasses(capMetrics, options, &reason),
            "capture envelope: an unseen cap is refused");
    require(reason.find("covering") != std::string::npos,
            "capture envelope: the cap refusal names the covering radius: " + reason);

    // A uniform but sparse sphere has no unseen cap yet no close pair either.
    const std::vector<Vec3> sparse = centres(fibonacci(24));
    const arcmesh::CaptureEnvelopeMetrics sparseMetrics =
        arcmesh::measureCaptureCoverage(sparse, {0.0, 0.0, 0.0});
    require(sparseMetrics.coveringRadiusDeg <= 35.0,
            "capture envelope: the sparse sphere still covers the sphere");
    require(sparseMetrics.nearestNeighborMaxDeg > 35.0,
            "capture envelope: the sparse sphere has a wide nearest-neighbour angle");
    require(!arcmesh::captureEnvelopePasses(sparseMetrics, options, &reason),
            "capture envelope: a sparse sphere is refused");
    require(reason.find("nearest") != std::string::npos,
            "capture envelope: the sparse refusal names the nearest-neighbour angle: " + reason);

    // The two bounds are independent: loosening the nearest-neighbour bound
    // admits the same capture without touching the coverage check.
    arcmesh::CaptureEnvelopeOptions loose = options;
    loose.maximumNearestNeighborDeg = 40.0;
    require(arcmesh::captureEnvelopePasses(sparseMetrics, loose, &reason),
            "capture envelope: the nearest-neighbour bound is the deciding clause");

    // Too few views is refused even when the directions themselves cover.
    const std::vector<Vec3> few = centres(fibonacci(8));
    const arcmesh::CaptureEnvelopeMetrics fewMetrics =
        arcmesh::measureCaptureCoverage(few, {0.0, 0.0, 0.0});
    require(!arcmesh::captureEnvelopePasses(fewMetrics, options, &reason),
            "capture envelope: a low view count is refused");
    require(reason.find("views") != std::string::npos,
            "capture envelope: the view refusal names the count: " + reason);

    // Degenerate inputs never pass.
    const arcmesh::CaptureEnvelopeMetrics one =
        arcmesh::measureCaptureCoverage({{0.0, 0.0, 3.0}}, {0.0, 0.0, 0.0});
    require(one.views == 1 && one.nearestNeighborMaxDeg == 180.0 &&
                one.coveringRadiusDeg == 180.0,
            "capture envelope: one direction is a 180-degree sentinel");
    require(!arcmesh::captureEnvelopePasses(one, options, &reason),
            "capture envelope: one direction is refused");

    // The object centre is the coordinate median, so a few far sparse points
    // cannot move it.
    const Vec3 centre = arcmesh::medianPoint({{0.0, 0.0, 0.0},
                                              {0.0, 0.0, 0.0},
                                              {0.0, 0.0, 0.0},
                                              {1.0, 2.0, 3.0},
                                              {-1.0, -2.0, -3.0},
                                              {100.0, -80.0, 60.0},
                                              {-100.0, 80.0, -60.0}});
    requireNear(centre.x, 0.0, 1e-12, "capture envelope: median x ignores the outlier");
    requireNear(centre.y, 0.0, 1e-12, "capture envelope: median y ignores the outlier");
    requireNear(centre.z, 0.0, 1e-12, "capture envelope: median z ignores the outlier");
    require(arcmesh::medianPoint({}).x == 0.0 &&
                arcmesh::medianPoint({}).y == 0.0 &&
                arcmesh::medianPoint({}).z == 0.0,
            "capture envelope: an empty point set has the zero centre");

    // The measurement is deterministic.
    const arcmesh::CaptureEnvelopeMetrics repeat =
        arcmesh::measureCaptureCoverage(good, {0.0, 0.0, 0.0});
    require(repeat.nearestNeighborMaxDeg == goodMetrics.nearestNeighborMaxDeg &&
                repeat.coveringRadiusDeg == goodMetrics.coveringRadiusDeg,
            "capture envelope: repeated measurement is identical");
}

template <class Action>
void run(std::string_view name, Action action)
{
    action();
    std::cout << "PASS " << name << '\n';
}

} // namespace

int main()
{
    try {
        run("math and rigid transforms", testMathAndRigid);
        run("SE(3)", testSe3);
        run("pinhole projection", testPinholeProjection);
        run("distortion", testDistortion);
        run("projection Jacobians", testJacobians);
        run("intrinsics resize and crop", testIntrinsicsTransforms);
        run("randomized projection round trips", testRandomizedRoundTrips);
        run("similarity equivariance", testSimilarityEquivariance);
        run("synthetic plane and sphere", testSyntheticScenes);
        run("capture envelope", testCaptureEnvelope);
        std::cout << "All camera geometry tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Camera geometry test failed: " << error.what() << '\n';
        return 1;
    }
}
