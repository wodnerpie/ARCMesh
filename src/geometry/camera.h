#pragma once

#include "geometry/se3.h"

#include <cstdint>
#include <string>
#include <type_traits>

namespace arcmesh {

enum class CameraModel : std::uint32_t {
    pinhole = 0,
    radialTangential = 1,
};

struct Intrinsics {
    CameraModel model = CameraModel::pinhole;
    double fx = 1.0;
    double fy = 1.0;
    double cx = 0.0;
    double cy = 0.0;
    double k1 = 0.0;
    double k2 = 0.0;
    double p1 = 0.0;
    double p2 = 0.0;
    double k3 = 0.0;
};

struct Camera {
    std::uint64_t id = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    Intrinsics intrinsics;
    Rigid3 worldToCamera;
    std::uint64_t calibrationVersion = 1;
};

inline constexpr double minimumCameraDepth = 1e-6;

struct ProjectedPoint {
    double u = 0.0;
    double v = 0.0;
    double depth = 0.0;
    bool valid = false;
};

struct UnprojectedPoint {
    Vec3 world;
    Vec3 camera;
    bool valid = false;
};

struct Jacobian2x3 {
    double m[2][3]{};
};

struct Jacobian2x6 {
    double m[2][6]{};
};

// Trivially copyable float camera for the SYCL kernel. Rotation is row-major.
struct CameraFloat {
    std::uint32_t model = 0;
    float fx = 1.0f;
    float fy = 1.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    float k1 = 0.0f;
    float k2 = 0.0f;
    float p1 = 0.0f;
    float p2 = 0.0f;
    float k3 = 0.0f;
    float rotation[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    float translation[3] = {0.0f, 0.0f, 0.0f};
    std::uint32_t width = 0;
    std::uint32_t height = 0;
};
static_assert(std::is_trivially_copyable_v<CameraFloat>);

[[nodiscard]] bool isFinite(const Intrinsics& intrinsics);
[[nodiscard]] bool isFinite(const Camera& camera);
[[nodiscard]] bool validateCamera(const Camera& camera, std::string* error = nullptr);
void requireValidCamera(const Camera& camera);

// Projection does not apply image bounds; check inImage separately. A point is
// valid only when its camera-space depth is positive and all values are finite.
[[nodiscard]] ProjectedPoint project(const Camera& camera, const Vec3& world);
[[nodiscard]] ProjectedPoint projectCamera(const Camera& camera, const Vec3& cameraPoint);
[[nodiscard]] UnprojectedPoint unproject(const Camera& camera, double u, double v, double depth);

// Pixel centers are integer coordinates. The image extent is the inclusive
// center range [0, width-1] x [0, height-1].
[[nodiscard]] bool inImage(const Camera& camera, double u, double v);

// Normalized pinhole coordinates, before K. Radial-tangential distortion uses
// r^2 = x^2 + y^2 and the standard Brown-Conrady terms.
[[nodiscard]] Vec2 distortNormalized(const Intrinsics& intrinsics, const Vec2& normalized);
[[nodiscard]] Vec2 undistortNormalized(const Intrinsics& intrinsics, const Vec2& distorted,
                                       bool& valid);

// Analytic Jacobians for a valid visible camera-space point.
[[nodiscard]] Jacobian2x3 projectionJacobianCamera(const Camera& camera,
                                                   const Vec3& cameraPoint);
[[nodiscard]] Jacobian2x3 projectionJacobianWorld(const Camera& camera, const Vec3& world);
// Derivative for the left SE(3) update T' = exp(delta) * T.
[[nodiscard]] Jacobian2x6 projectionJacobianPoseLeft(const Camera& camera, const Vec3& world);

// Half-pixel resize convention: c' = s (c + 0.5) - 0.5, f' = s f. The caller
// must update the image dimensions separately.
[[nodiscard]] Intrinsics scaledIntrinsics(const Intrinsics& intrinsics, double scale);
// Crop offset subtracts from the principal point; update image dimensions and
// tile origins separately.
[[nodiscard]] Intrinsics croppedIntrinsics(const Intrinsics& intrinsics, double left, double top);

[[nodiscard]] CameraFloat toFloatCamera(const Camera& camera);

} // namespace arcmesh
