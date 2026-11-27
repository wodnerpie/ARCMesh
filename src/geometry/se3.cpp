#include "geometry/se3.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace arcmesh {
namespace {

constexpr double pi = 3.14159265358979323846;

} // namespace

Mat3 so3Exp(const Vec3& omega)
{
    const double theta2 = dot(omega, omega);
    const auto skewOmega = skew(omega);
    const auto skewSquared = skewOmega * skewOmega;
    if (theta2 < 1e-8) {
        return identity3() + (1.0 - theta2 / 6.0) * skewOmega +
               (0.5 - theta2 / 24.0) * skewSquared;
    }
    const double theta = std::sqrt(theta2);
    const double a = std::sin(theta) / theta;
    const double b = (1.0 - std::cos(theta)) / theta2;
    return identity3() + a * skewOmega + b * skewSquared;
}

Vec3 so3Log(const Mat3& rotation)
{
    if (!isFinite(rotation)) {
        throw std::invalid_argument("so3Log requires a finite rotation matrix.");
    }
    const double cosine = std::clamp((rotation.at(0, 0) + rotation.at(1, 1) +
                                      rotation.at(2, 2) - 1.0) /
                                         2.0,
                                     -1.0, 1.0);
    const double theta = std::acos(cosine);
    if (theta < 1e-8) {
        return vee(rotation - transpose(rotation)) * 0.5;
    }
    if (pi - theta > 1e-6) {
        return vee(rotation - transpose(rotation)) * (theta / (2.0 * std::sin(theta)));
    }

    // Near pi the antisymmetric part vanishes. Recover the axis from the
    // symmetric part, choosing the largest diagonal term for stability.
    const double xx = std::max(0.0, (rotation.at(0, 0) + 1.0) * 0.5);
    const double yy = std::max(0.0, (rotation.at(1, 1) + 1.0) * 0.5);
    const double zz = std::max(0.0, (rotation.at(2, 2) + 1.0) * 0.5);
    Vec3 axis;
    if (xx >= yy && xx >= zz) {
        axis.x = std::sqrt(xx);
        if (axis.x > 1e-12) {
            axis.y = (rotation.at(0, 1) + rotation.at(1, 0)) / (4.0 * axis.x);
            axis.z = (rotation.at(0, 2) + rotation.at(2, 0)) / (4.0 * axis.x);
        }
    } else if (yy >= zz) {
        axis.y = std::sqrt(yy);
        if (axis.y > 1e-12) {
            axis.x = (rotation.at(0, 1) + rotation.at(1, 0)) / (4.0 * axis.y);
            axis.z = (rotation.at(1, 2) + rotation.at(2, 1)) / (4.0 * axis.y);
        }
    } else {
        axis.z = std::sqrt(zz);
        if (axis.z > 1e-12) {
            axis.x = (rotation.at(0, 2) + rotation.at(2, 0)) / (4.0 * axis.z);
            axis.y = (rotation.at(1, 2) + rotation.at(2, 1)) / (4.0 * axis.z);
        }
    }
    const double length = norm(axis);
    if (length < 1e-12) {
        throw std::domain_error("so3Log cannot recover a rotation axis.");
    }
    return axis * (theta / length);
}

Rigid3 se3Exp(const Se3Tangent& tangent)
{
    const Mat3 rotation = so3Exp(tangent.omega);
    const double theta2 = dot(tangent.omega, tangent.omega);
    const auto skewOmega = skew(tangent.omega);
    const auto skewSquared = skewOmega * skewOmega;
    Mat3 v;
    if (theta2 < 1e-8) {
        v = identity3() + (0.5 - theta2 / 24.0) * skewOmega +
            (1.0 / 6.0 - theta2 / 120.0) * skewSquared;
    } else {
        const double theta = std::sqrt(theta2);
        const double b = (1.0 - std::cos(theta)) / theta2;
        const double c = (theta - std::sin(theta)) / (theta2 * theta);
        v = identity3() + b * skewOmega + c * skewSquared;
    }
    return {rotation, v * tangent.upsilon};
}

Se3Tangent se3Log(const Rigid3& transform)
{
    const Vec3 omega = so3Log(transform.rotation);
    const double theta2 = dot(omega, omega);
    const auto skewOmega = skew(omega);
    const auto skewSquared = skewOmega * skewOmega;
    Mat3 inverseV;
    if (theta2 < 1e-8) {
        inverseV = identity3() - 0.5 * skewOmega +
                   (1.0 / 12.0 + theta2 / 720.0) * skewSquared;
    } else {
        const double theta = std::sqrt(theta2);
        const double d = (1.0 - theta * std::sin(theta) / (2.0 * (1.0 - std::cos(theta)))) /
                         theta2;
        inverseV = identity3() - 0.5 * skewOmega + d * skewSquared;
    }
    return {omega, inverseV * transform.translation};
}

Rigid3 perturbLeft(const Rigid3& transform, const Se3Tangent& delta)
{
    return se3Exp(delta).compose(transform);
}

Rigid3 perturbRight(const Rigid3& transform, const Se3Tangent& delta)
{
    return transform.compose(se3Exp(delta));
}

bool isFinite(const Rigid3& transform)
{
    return isFinite(transform.rotation) && isFinite(transform.translation);
}

} // namespace arcmesh
