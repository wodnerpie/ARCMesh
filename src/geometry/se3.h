#pragma once

#include "geometry/math.h"

namespace arcmesh {

// Twist ordering: omega (rotation vector) first, upsilon (translation) second.
struct Se3Tangent {
    Vec3 omega;
    Vec3 upsilon;
};

[[nodiscard]] inline Se3Tangent operator+(const Se3Tangent& a, const Se3Tangent& b)
{
    return {a.omega + b.omega, a.upsilon + b.upsilon};
}
[[nodiscard]] inline Se3Tangent operator-(const Se3Tangent& a, const Se3Tangent& b)
{
    return {a.omega - b.omega, a.upsilon - b.upsilon};
}
[[nodiscard]] inline Se3Tangent operator-(const Se3Tangent& value)
{
    return {-value.omega, -value.upsilon};
}
[[nodiscard]] inline Se3Tangent operator*(const Se3Tangent& value, double scale)
{
    return {value.omega * scale, value.upsilon * scale};
}
[[nodiscard]] inline Se3Tangent operator*(double scale, const Se3Tangent& value)
{
    return value * scale;
}

// World-to-camera transform: Xc = R Xw + t.
struct Rigid3 {
    Mat3 rotation;
    Vec3 translation;

    [[nodiscard]] Vec3 apply(const Vec3& world) const { return rotation * world + translation; }
    [[nodiscard]] Vec3 applyInverse(const Vec3& camera) const
    {
        return transpose(rotation) * (camera - translation);
    }
    [[nodiscard]] Rigid3 inverse() const
    {
        const auto inverseRotation = transpose(rotation);
        return {inverseRotation, -(inverseRotation * translation)};
    }
    [[nodiscard]] Rigid3 compose(const Rigid3& other) const
    {
        return {rotation * other.rotation, rotation * other.translation + translation};
    }
    [[nodiscard]] Vec3 center() const { return inverse().translation; }
    [[nodiscard]] bool isApproxRotation(double tolerance = 1e-9) const
    {
        return arcmesh::isApproxRotation(rotation, tolerance);
    }
};

[[nodiscard]] Mat3 so3Exp(const Vec3& omega);
[[nodiscard]] Vec3 so3Log(const Mat3& rotation);

[[nodiscard]] Rigid3 se3Exp(const Se3Tangent& tangent);
[[nodiscard]] Se3Tangent se3Log(const Rigid3& transform);

// Left update: T' = exp(delta) * T, with delta expressed in the camera frame.
[[nodiscard]] Rigid3 perturbLeft(const Rigid3& transform, const Se3Tangent& delta);
// Right update: T' = T * exp(delta), with delta expressed in the parent frame.
[[nodiscard]] Rigid3 perturbRight(const Rigid3& transform, const Se3Tangent& delta);

[[nodiscard]] bool isFinite(const Rigid3& transform);

} // namespace arcmesh
