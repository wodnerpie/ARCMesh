#include "geometry/camera.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace arcmesh {
namespace {

struct DistortionValues {
    double x = 0.0;
    double y = 0.0;
    double j00 = 1.0;
    double j01 = 0.0;
    double j10 = 0.0;
    double j11 = 1.0;
};

DistortionValues evaluateDistortion(const Intrinsics& intrinsics, double x, double y)
{
    DistortionValues values;
    if (intrinsics.model == CameraModel::pinhole) {
        values.x = x;
        values.y = y;
        return values;
    }
    if (intrinsics.model != CameraModel::radialTangential) {
        throw std::invalid_argument("Unsupported camera model.");
    }
    const double r2 = x * x + y * y;
    const double radial = 1.0 + intrinsics.k1 * r2 + intrinsics.k2 * r2 * r2 +
                          intrinsics.k3 * r2 * r2 * r2;
    const double radialX = 2.0 * x *
                           (intrinsics.k1 + 2.0 * intrinsics.k2 * r2 +
                            3.0 * intrinsics.k3 * r2 * r2);
    const double radialY = 2.0 * y *
                           (intrinsics.k1 + 2.0 * intrinsics.k2 * r2 +
                            3.0 * intrinsics.k3 * r2 * r2);
    const double xy = x * y;

    values.x = x * radial + 2.0 * intrinsics.p1 * xy +
               intrinsics.p2 * (r2 + 2.0 * x * x);
    values.y = y * radial + intrinsics.p1 * (r2 + 2.0 * y * y) +
               2.0 * intrinsics.p2 * xy;
    values.j00 = radial + x * radialX + 2.0 * intrinsics.p1 * y + 6.0 * intrinsics.p2 * x;
    values.j01 = x * radialY + 2.0 * intrinsics.p1 * x + 2.0 * intrinsics.p2 * y;
    values.j10 = y * radialX + 2.0 * intrinsics.p1 * x + 2.0 * intrinsics.p2 * y;
    values.j11 = radial + y * radialY + 6.0 * intrinsics.p1 * y + 2.0 * intrinsics.p2 * x;
    return values;
}

bool fail(const char* message, std::string* error)
{
    if (error != nullptr) {
        *error = message;
    }
    return false;
}

} // namespace

bool isFinite(const Intrinsics& intrinsics)
{
    return std::isfinite(intrinsics.fx) && std::isfinite(intrinsics.fy) &&
           std::isfinite(intrinsics.cx) && std::isfinite(intrinsics.cy) &&
           std::isfinite(intrinsics.k1) && std::isfinite(intrinsics.k2) &&
           std::isfinite(intrinsics.p1) && std::isfinite(intrinsics.p2) &&
           std::isfinite(intrinsics.k3);
}

bool isFinite(const Camera& camera)
{
    return isFinite(camera.intrinsics) && isFinite(camera.worldToCamera);
}

bool validateCamera(const Camera& camera, std::string* error)
{
    if (camera.width == 0 || camera.height == 0) {
        return fail("Image dimensions must be positive.", error);
    }
    if (camera.intrinsics.model != CameraModel::pinhole &&
        camera.intrinsics.model != CameraModel::radialTangential) {
        return fail("Unsupported camera model.", error);
    }
    if (!isFinite(camera.intrinsics)) {
        return fail("Camera intrinsics contain a non-finite value.", error);
    }
    if (camera.intrinsics.fx <= 0.0 || camera.intrinsics.fy <= 0.0) {
        return fail("Focal lengths must be positive.", error);
    }
    if (!isFinite(camera.worldToCamera)) {
        return fail("Camera pose contains a non-finite value.", error);
    }
    if (!camera.worldToCamera.isApproxRotation(1e-6)) {
        return fail("Camera rotation is not orthonormal.", error);
    }
    return true;
}

void requireValidCamera(const Camera& camera)
{
    std::string error;
    if (!validateCamera(camera, &error)) {
        throw std::invalid_argument("Invalid camera: " + error);
    }
}

Vec2 distortNormalized(const Intrinsics& intrinsics, const Vec2& normalized)
{
    const auto values = evaluateDistortion(intrinsics, normalized.x, normalized.y);
    return {values.x, values.y};
}

Vec2 undistortNormalized(const Intrinsics& intrinsics, const Vec2& distorted, bool& valid)
{
    valid = false;
    if (!std::isfinite(distorted.x) || !std::isfinite(distorted.y)) {
        return {};
    }
    if (intrinsics.model == CameraModel::pinhole) {
        valid = true;
        return distorted;
    }
    if (intrinsics.model != CameraModel::radialTangential) {
        throw std::invalid_argument("Unsupported camera model.");
    }

    double x = distorted.x;
    double y = distorted.y;
    bool converged = false;
    for (int iteration = 0; iteration < 20; ++iteration) {
        const auto values = evaluateDistortion(intrinsics, x, y);
        const double residualX = values.x - distorted.x;
        const double residualY = values.y - distorted.y;
        const double determinant = values.j00 * values.j11 - values.j01 * values.j10;
        if (!std::isfinite(determinant) || std::fabs(determinant) < 1e-15) {
            return {};
        }
        const double stepX = (residualX * values.j11 - residualY * values.j01) / determinant;
        const double stepY = (residualY * values.j00 - residualX * values.j10) / determinant;
        x -= stepX;
        y -= stepY;
        if (!std::isfinite(x) || !std::isfinite(y)) {
            return {};
        }
        if (std::fabs(stepX) + std::fabs(stepY) < 1e-14) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        return {};
    }
    const auto values = evaluateDistortion(intrinsics, x, y);
    if (std::fabs(values.x - distorted.x) + std::fabs(values.y - distorted.y) > 1e-10) {
        return {};
    }
    valid = true;
    return {x, y};
}

ProjectedPoint projectCamera(const Camera& camera, const Vec3& cameraPoint)
{
    ProjectedPoint result;
    if (!isFinite(cameraPoint) || cameraPoint.z <= minimumCameraDepth) {
        return result;
    }
    const double x = cameraPoint.x / cameraPoint.z;
    const double y = cameraPoint.y / cameraPoint.z;
    const auto distorted = evaluateDistortion(camera.intrinsics, x, y);
    result.u = camera.intrinsics.fx * distorted.x + camera.intrinsics.cx;
    result.v = camera.intrinsics.fy * distorted.y + camera.intrinsics.cy;
    result.depth = cameraPoint.z;
    result.valid = std::isfinite(result.u) && std::isfinite(result.v) &&
                   std::isfinite(result.depth);
    return result;
}

ProjectedPoint project(const Camera& camera, const Vec3& world)
{
    return projectCamera(camera, camera.worldToCamera.apply(world));
}

UnprojectedPoint unproject(const Camera& camera, double u, double v, double depth)
{
    UnprojectedPoint result;
    if (!std::isfinite(u) || !std::isfinite(v) || !std::isfinite(depth) || depth <= minimumCameraDepth) {
        return result;
    }
    const double distortedX = (u - camera.intrinsics.cx) / camera.intrinsics.fx;
    const double distortedY = (v - camera.intrinsics.cy) / camera.intrinsics.fy;
    bool valid = false;
    const auto normalized =
        undistortNormalized(camera.intrinsics, {distortedX, distortedY}, valid);
    if (!valid) {
        return result;
    }
    result.camera = {normalized.x * depth, normalized.y * depth, depth};
    result.world = camera.worldToCamera.applyInverse(result.camera);
    result.valid = isFinite(result.world) && isFinite(result.camera);
    return result;
}

bool inImage(const Camera& camera, double u, double v)
{
    if (camera.width == 0 || camera.height == 0 || !std::isfinite(u) || !std::isfinite(v)) {
        return false;
    }
    return u >= 0.0 && v >= 0.0 && u <= static_cast<double>(camera.width - 1) &&
           v <= static_cast<double>(camera.height - 1);
}

Jacobian2x3 projectionJacobianCamera(const Camera& camera, const Vec3& cameraPoint)
{
    if (!isFinite(cameraPoint) || cameraPoint.z <= minimumCameraDepth) {
        throw std::domain_error("Projection Jacobian requires a finite point with positive z.");
    }
    const double x = cameraPoint.x / cameraPoint.z;
    const double y = cameraPoint.y / cameraPoint.z;
    const auto distortion = evaluateDistortion(camera.intrinsics, x, y);
    const double inverseZ = 1.0 / cameraPoint.z;
    const double dxdX = inverseZ;
    const double dxdY = 0.0;
    const double dxdZ = -x * inverseZ;
    const double dydX = 0.0;
    const double dydY = inverseZ;
    const double dydZ = -y * inverseZ;

    Jacobian2x3 result;
    result.m[0][0] = camera.intrinsics.fx * (distortion.j00 * dxdX + distortion.j01 * dydX);
    result.m[0][1] = camera.intrinsics.fx * (distortion.j00 * dxdY + distortion.j01 * dydY);
    result.m[0][2] = camera.intrinsics.fx * (distortion.j00 * dxdZ + distortion.j01 * dydZ);
    result.m[1][0] = camera.intrinsics.fy * (distortion.j10 * dxdX + distortion.j11 * dydX);
    result.m[1][1] = camera.intrinsics.fy * (distortion.j10 * dxdY + distortion.j11 * dydY);
    result.m[1][2] = camera.intrinsics.fy * (distortion.j10 * dxdZ + distortion.j11 * dydZ);
    return result;
}

Jacobian2x3 projectionJacobianWorld(const Camera& camera, const Vec3& world)
{
    const auto cameraJacobian =
        projectionJacobianCamera(camera, camera.worldToCamera.apply(world));
    Jacobian2x3 result;
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (int inner = 0; inner < 3; ++inner) {
                sum += cameraJacobian.m[row][inner] *
                       camera.worldToCamera.rotation.at(inner, column);
            }
            result.m[row][column] = sum;
        }
    }
    return result;
}

Jacobian2x6 projectionJacobianPoseLeft(const Camera& camera, const Vec3& world)
{
    const auto cameraPoint = camera.worldToCamera.apply(world);
    const auto cameraJacobian = projectionJacobianCamera(camera, cameraPoint);
    const Vec3 columns[3] = {
        {0.0, -cameraPoint.z, cameraPoint.y},
        {cameraPoint.z, 0.0, -cameraPoint.x},
        {-cameraPoint.y, cameraPoint.x, 0.0},
    };
    Jacobian2x6 result;
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 3; ++column) {
            result.m[row][column] = cameraJacobian.m[row][0] * columns[column].x +
                                    cameraJacobian.m[row][1] * columns[column].y +
                                    cameraJacobian.m[row][2] * columns[column].z;
            result.m[row][column + 3] = cameraJacobian.m[row][column];
        }
    }
    return result;
}

Intrinsics scaledIntrinsics(const Intrinsics& intrinsics, double scale)
{
    if (!std::isfinite(scale) || scale <= 0.0) {
        throw std::invalid_argument("Image scale must be finite and positive.");
    }
    Intrinsics result = intrinsics;
    result.fx *= scale;
    result.fy *= scale;
    result.cx = scale * (intrinsics.cx + 0.5) - 0.5;
    result.cy = scale * (intrinsics.cy + 0.5) - 0.5;
    return result;
}

Intrinsics croppedIntrinsics(const Intrinsics& intrinsics, double left, double top)
{
    Intrinsics result = intrinsics;
    result.cx -= left;
    result.cy -= top;
    return result;
}

CameraFloat toFloatCamera(const Camera& camera)
{
    CameraFloat result;
    result.model = static_cast<std::uint32_t>(camera.intrinsics.model);
    result.fx = static_cast<float>(camera.intrinsics.fx);
    result.fy = static_cast<float>(camera.intrinsics.fy);
    result.cx = static_cast<float>(camera.intrinsics.cx);
    result.cy = static_cast<float>(camera.intrinsics.cy);
    result.k1 = static_cast<float>(camera.intrinsics.k1);
    result.k2 = static_cast<float>(camera.intrinsics.k2);
    result.p1 = static_cast<float>(camera.intrinsics.p1);
    result.p2 = static_cast<float>(camera.intrinsics.p2);
    result.k3 = static_cast<float>(camera.intrinsics.k3);
    for (std::size_t index = 0; index < 9; ++index) {
        result.rotation[index] = static_cast<float>(camera.worldToCamera.rotation.m[index]);
    }
    result.translation[0] = static_cast<float>(camera.worldToCamera.translation.x);
    result.translation[1] = static_cast<float>(camera.worldToCamera.translation.y);
    result.translation[2] = static_cast<float>(camera.worldToCamera.translation.z);
    result.width = camera.width;
    result.height = camera.height;
    return result;
}

} // namespace arcmesh
