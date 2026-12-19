#pragma once

// Controlled stage-isolation scene: a curved back surface, a slanted slotted panel
// (true gap), a separate occluder sphere, a hidden rear cavity (unknown space) and a
// visible blind-spot cap used by the unknown-space negative arm.
//
// The scene is analytic: exact depth is the first root of the signed distance field
// along a camera ray, and RGB is a deterministic nonrepeating world-space texture
// evaluated at that root. The two renderings share the ray but neither reads the
// other, so "exact depth" and "matched RGB" are independent products of the same
// geometry.

#include "geometry/camera.h"
#include "geometry/math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace arcmesh::stage_isolation {

inline constexpr double kPi = 3.14159265358979323846;

struct SceneParams {
    // Curved back surface.
    Vec3 backCenter{0.0, 0.0, 0.02};
    double backRadius = 0.10;

    // Slanted panel with a through-slot. The local +z axis is the panel normal.
    Vec3 panelCenter{0.160, 0.0, 0.015};
    Vec3 panelHalf{0.045, 0.070, 0.007};
    double panelYawDeg = 25.0;
    double panelPitchDeg = 6.0;
    Vec3 slotHalf{0.0060, 0.090, 0.025}; // cut through the panel thickness

    // Separate occluder in front of the back surface.
    Vec3 occluderCenter{0.0, 0.030, 0.190};
    double occluderRadius = 0.026;

    // Rear cavity subtracted from the back sphere, opening away from every camera.
    Vec3 pocketCenter{0.0, -0.005, -0.055};
    Vec3 pocketHalf{0.032, 0.042, 0.055};

    // Visible blind-spot cap on the back sphere, removed from the unknown-space arm.
    Vec3 blindDirection{0.36, 0.28, 0.89};
    double blindAngleDeg = 14.0;

    // Known-bias positive control: exact depth scaled by this factor.
    double biasScale = 1.012;
};

inline Vec3 rotateYawPitchInverse(const Vec3& q, double yaw, double pitch)
{
    // Inverse of R = Rx(pitch) * Ry(yaw): first undo pitch about x, then yaw about y.
    const double cp = std::cos(pitch);
    const double sp = std::sin(pitch);
    const Vec3 afterPitch{q.x, cp * q.y + sp * q.z, -sp * q.y + cp * q.z};
    const double cy = std::cos(yaw);
    const double sy = std::sin(yaw);
    return {cy * afterPitch.x - sy * afterPitch.z, afterPitch.y,
            sy * afterPitch.x + cy * afterPitch.z};
}

inline double sphereSdf(const Vec3& p, const Vec3& c, double r)
{
    return norm(p - c) - r;
}

inline double boxSdfLocal(const Vec3& q, const Vec3& half)
{
    const Vec3 d{std::fabs(q.x) - half.x, std::fabs(q.y) - half.y, std::fabs(q.z) - half.z};
    const Vec3 outside{std::max(d.x, 0.0), std::max(d.y, 0.0), std::max(d.z, 0.0)};
    const double inside = std::min(std::max(d.x, std::max(d.y, d.z)), 0.0);
    return norm(outside) + inside;
}

inline double boxSdf(const Vec3& p, const Vec3& c, const Vec3& half, double yaw, double pitch)
{
    return boxSdfLocal(rotateYawPitchInverse(p - c, yaw, pitch), half);
}

class ControlledScene {
public:
    explicit ControlledScene(SceneParams params = {}) : params_(params)
    {
        blindDirection_ = normalized(params_.blindDirection);
        const double yaw = params_.panelYawDeg * kPi / 180.0;
        const double pitch = params_.panelPitchDeg * kPi / 180.0;
        panelYaw_ = yaw;
        panelPitch_ = pitch;
    }

    [[nodiscard]] const SceneParams& params() const { return params_; }

    [[nodiscard]] double sdf(const Vec3& p) const
    {
        double back = sphereSdf(p, params_.backCenter, params_.backRadius);
        back = std::max(back, -boxSdf(p, params_.pocketCenter, params_.pocketHalf, 0.0, 0.0));
        double panel = boxSdf(p, params_.panelCenter, params_.panelHalf, panelYaw_, panelPitch_);
        panel = std::max(panel, -boxSdf(p, params_.panelCenter, params_.slotHalf, panelYaw_,
                                       panelPitch_));
        const double occluder =
            sphereSdf(p, params_.occluderCenter, params_.occluderRadius);
        return std::min(std::min(back, panel), occluder);
    }

    // 0 back surface, 1 panel, 2 occluder, 3 unknown/other (e.g. cavity wall).
    [[nodiscard]] int surfaceClass(const Vec3& p) const
    {
        if (insidePocket(p, 0.0)) {
            return 3;
        }
        const double back = sphereSdf(p, params_.backCenter, params_.backRadius);
        const double panel =
            std::max(boxSdf(p, params_.panelCenter, params_.panelHalf, panelYaw_, panelPitch_),
                     -boxSdf(p, params_.panelCenter, params_.slotHalf, panelYaw_, panelPitch_));
        const double occluder =
            sphereSdf(p, params_.occluderCenter, params_.occluderRadius);
        if (std::fabs(back) <= std::fabs(panel) && std::fabs(back) <= std::fabs(occluder)) {
            return 0;
        }
        if (std::fabs(panel) <= std::fabs(occluder)) {
            return 1;
        }
        return 2;
    }

    [[nodiscard]] bool insidePocket(const Vec3& p, double margin) const
    {
        const Vec3 q = p - params_.pocketCenter;
        return std::fabs(q.x) < params_.pocketHalf.x - margin &&
               std::fabs(q.y) < params_.pocketHalf.y - margin &&
               std::fabs(q.z) < params_.pocketHalf.z - margin;
    }

    [[nodiscard]] bool insideSlot(const Vec3& p, double margin) const
    {
        const Vec3 q = rotateYawPitchInverse(p - params_.panelCenter, panelYaw_, panelPitch_);
        return std::fabs(q.x) < params_.slotHalf.x - margin &&
               std::fabs(q.y) < params_.slotHalf.y - margin &&
               std::fabs(q.z) < params_.slotHalf.z - margin;
    }

    [[nodiscard]] bool insideBlindCap(const Vec3& p, double marginRadians) const
    {
        const Vec3 offset = p - params_.backCenter;
        const double radius = norm(offset);
        if (radius <= 1e-12) {
            return false;
        }
        const double cosine = dot(offset * (1.0 / radius), blindDirection_);
        const double limit = std::cos(params_.blindAngleDeg * kPi / 180.0 - marginRadians);
        return cosine >= limit;
    }

    [[nodiscard]] Vec3 blindDirection() const { return blindDirection_; }

    [[nodiscard]] double boundingRadius() const
    {
        double radius = params_.backRadius;
        radius = std::max(radius, std::abs(params_.panelCenter.x) + params_.panelHalf.x +
                                      params_.panelHalf.y + params_.panelHalf.z);
        radius = std::max(radius, norm(params_.occluderCenter) + params_.occluderRadius);
        radius = std::max(radius, norm(params_.backCenter) + params_.backRadius);
        return radius;
    }

    [[nodiscard]] Vec3 boundsMin() const
    {
        Vec3 lo = params_.backCenter - Vec3{params_.backRadius, params_.backRadius,
                                            params_.backRadius};
        const double panelReach =
            params_.panelHalf.x + params_.panelHalf.y + params_.panelHalf.z;
        lo.x = std::min(lo.x, params_.panelCenter.x - panelReach);
        lo.y = std::min(lo.y, params_.panelCenter.y - panelReach);
        lo.z = std::min(lo.z, params_.panelCenter.z - panelReach);
        lo.x = std::min(lo.x, params_.occluderCenter.x - params_.occluderRadius);
        lo.y = std::min(lo.y, params_.occluderCenter.y - params_.occluderRadius);
        lo.z = std::min(lo.z, params_.occluderCenter.z - params_.occluderRadius);
        return lo;
    }

    [[nodiscard]] Vec3 boundsMax() const
    {
        Vec3 hi = params_.backCenter + Vec3{params_.backRadius, params_.backRadius,
                                            params_.backRadius};
        const double panelReach =
            params_.panelHalf.x + params_.panelHalf.y + params_.panelHalf.z;
        hi.x = std::max(hi.x, params_.panelCenter.x + panelReach);
        hi.y = std::max(hi.y, params_.panelCenter.y + panelReach);
        hi.z = std::max(hi.z, params_.panelCenter.z + panelReach);
        hi.x = std::max(hi.x, params_.occluderCenter.x + params_.occluderRadius);
        hi.y = std::max(hi.y, params_.occluderCenter.y + params_.occluderRadius);
        hi.z = std::max(hi.z, params_.occluderCenter.z + params_.occluderRadius);
        return hi;
    }

    [[nodiscard]] Vec3 normalAt(const Vec3& p) const
    {
        constexpr double h = 1e-5;
        const Vec3 dx{sdf({p.x + h, p.y, p.z}) - sdf({p.x - h, p.y, p.z}),
                      sdf({p.x, p.y + h, p.z}) - sdf({p.x, p.y - h, p.z}),
                      sdf({p.x, p.y, p.z + h}) - sdf({p.x, p.y, p.z - h})};
        const double length = norm(dx);
        return length > 1e-12 ? dx * (1.0 / length) : Vec3{0.0, 0.0, 1.0};
    }

private:
    SceneParams params_;
    Vec3 blindDirection_{0.0, 0.0, 1.0};
    double panelYaw_ = 0.0;
    double panelPitch_ = 0.0;
};

struct RayHit {
    bool hit = false;
    double t = 0.0; // camera-z when the direction has z = 1 in camera space
    Vec3 point;
    Vec3 normal;
    int surfaceClass = 3;
};

// First SDF root along the ray. Sphere tracing brackets the crossing; bisection
// refines it to double precision. A ray that only grazes a silhouette without a
// sign change is reported as a miss.
[[nodiscard]] inline RayHit castRay(const ControlledScene& scene, const Vec3& origin,
                                    const Vec3& direction, double tMax)
{
    RayHit result;
    const double eps = 1e-7;
    const double directionLength = norm(direction);
    if (!(directionLength > 1e-12)) {
        return result;
    }
    double t = 1e-6;
    double lastOutside = -1.0;
    double s = 0.0;
    for (int step = 0; step < 1024; ++step) {
        const Vec3 p = origin + direction * t;
        s = scene.sdf(p);
        if (std::fabs(s) <= eps) {
            result.hit = true;
            result.t = t;
            result.point = p;
            result.normal = scene.normalAt(p);
            result.surfaceClass = scene.surfaceClass(p);
            return result;
        }
        if (s < 0.0) {
            if (lastOutside < 0.0) {
                return result;
            }
            double lo = lastOutside;
            double hi = t;
            for (int iteration = 0; iteration < 64; ++iteration) {
                const double mid = 0.5 * (lo + hi);
                if (scene.sdf(origin + direction * mid) > 0.0) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            result.hit = true;
            result.t = 0.5 * (lo + hi);
            result.point = origin + direction * result.t;
            result.normal = scene.normalAt(result.point);
            result.surfaceClass = scene.surfaceClass(result.point);
            return result;
        }
        lastOutside = t;
        t += std::max(0.8 * s / directionLength, 1e-8);
        if (t > tMax) {
            return result;
        }
    }
    return result;
}

// Deterministic nonrepeating 3D value noise. The lattice is hashed, so the
// texture has no tile inside the scene and is identical across views because it
// depends only on the world point.
inline std::uint32_t hashLattice(int x, int y, int z, std::uint32_t seed)
{
    std::uint32_t h = static_cast<std::uint32_t>(x) * 0x8da6b343u;
    h ^= static_cast<std::uint32_t>(y) * 0xd8163841u;
    h ^= static_cast<std::uint32_t>(z) * 0xcb1ab31fu;
    h ^= seed * 0x9e3779b9u;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

inline double latticeValue(int x, int y, int z, std::uint32_t seed)
{
    return static_cast<double>(hashLattice(x, y, z, seed) & 0x00ffffffu) /
           static_cast<double>(0x01000000u);
}

inline double smoothStep(double t)
{
    return t * t * (3.0 - 2.0 * t);
}

inline double valueNoise(const Vec3& p, double frequency, std::uint32_t seed)
{
    const Vec3 q = p * frequency;
    const int ix = static_cast<int>(std::floor(q.x));
    const int iy = static_cast<int>(std::floor(q.y));
    const int iz = static_cast<int>(std::floor(q.z));
    const double fx = smoothStep(q.x - ix);
    const double fy = smoothStep(q.y - iy);
    const double fz = smoothStep(q.z - iz);
    double value = 0.0;
    for (int dz = 0; dz < 2; ++dz) {
        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                const double wx = dx ? fx : 1.0 - fx;
                const double wy = dy ? fy : 1.0 - fy;
                const double wz = dz ? fz : 1.0 - fz;
                value += wx * wy * wz *
                         latticeValue(ix + dx, iy + dy, iz + dz, seed);
            }
        }
    }
    return value;
}

inline Vec3 sceneAlbedo(const Vec3& p, bool weakTexture = false)
{
    if (weakTexture) {
        // Weak/ambiguous material: very low contrast, low-frequency only.
        const double base = 0.5 + 0.025 * std::sin(6.0 * p.x + 0.7) *
                                     std::sin(5.0 * p.y + 1.3) +
                            0.02 * std::sin(4.0 * p.z + 2.1);
        const double r = std::clamp(base + 0.008 * std::sin(7.0 * p.x), 0.4, 0.6);
        const double g = std::clamp(base + 0.008 * std::sin(7.0 * p.y), 0.4, 0.6);
        const double b = std::clamp(base + 0.008 * std::sin(7.0 * p.z), 0.4, 0.6);
        return {r, g, b};
    }
    const double base = 0.55 * valueNoise(p, 55.0, 11u) +
                        0.30 * valueNoise(p, 135.0, 29u) +
                        0.15 * valueNoise(p, 265.0, 71u);
    auto channel = [&](double variation) {
        double value = 0.5 + (base - 0.5) * 2.6 + (variation - 0.5) * 0.35;
        value = std::clamp(value, 0.03, 0.97);
        return 0.04 + 0.92 * value;
    };
    return {channel(valueNoise(p, 47.0, 101u)), channel(valueNoise(p, 53.0, 131u)),
            channel(valueNoise(p, 59.0, 167u))};
}

inline Camera frontalCamera(std::uint64_t id, const Vec3& eye, const Vec3& target,
                            std::uint32_t width, std::uint32_t height, double focal)
{
    const Vec3 forward = normalized(target - eye);
    Vec3 up{0.0, 1.0, 0.0};
    Vec3 right = cross(forward, up);
    if (norm(right) < 1e-6) {
        right = cross(forward, Vec3{1.0, 0.0, 0.0});
    }
    right = normalized(right);
    const Vec3 down = cross(forward, right);
    Camera camera;
    camera.id = id;
    camera.width = width;
    camera.height = height;
    camera.intrinsics.model = CameraModel::pinhole;
    camera.intrinsics.fx = focal;
    camera.intrinsics.fy = focal;
    camera.intrinsics.cx = 0.5 * static_cast<double>(width) - 0.5;
    camera.intrinsics.cy = 0.5 * static_cast<double>(height) - 0.5;
    camera.worldToCamera.rotation =
        Mat3{{right.x, right.y, right.z, down.x, down.y, down.z, forward.x, forward.y,
              forward.z}};
    camera.worldToCamera.translation = -(camera.worldToCamera.rotation * eye);
    return camera;
}

// Cameras on a frontal cap of a sphere (all z > 0), spread by the golden angle.
[[nodiscard]] inline std::vector<Camera> frontalCameras(const ControlledScene& scene,
                                                       std::uint32_t count, std::uint32_t width,
                                                       std::uint32_t height, double distance,
                                                       double focal, double maxPolarDeg = 62.0)
{
    const Vec3 target = scene.params().backCenter;
    const double goldenAngle = kPi * (3.0 - std::sqrt(5.0));
    const double maxPolar = maxPolarDeg * kPi / 180.0;
    const double sinMax = std::sin(maxPolar);
    std::vector<Camera> cameras;
    cameras.reserve(count);
    for (std::uint32_t index = 0; index < count; ++index) {
        const double u = (static_cast<double>(index) + 0.5) / static_cast<double>(count);
        const double radial = std::sqrt(u) * sinMax;
        const double phi = static_cast<double>(index) * goldenAngle;
        const Vec3 direction{radial * std::cos(phi), radial * std::sin(phi),
                             std::sqrt(std::max(0.0, 1.0 - radial * radial))};
        const Vec3 eye = target + direction * distance;
        cameras.push_back(frontalCamera(index + 1, eye, target, width, height, focal));
    }
    return cameras;
}

} // namespace arcmesh::stage_isolation
