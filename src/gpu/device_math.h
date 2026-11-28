#pragma once

// Shared device-side math for the SYCL geometry kernels (sweep, patchmatch):
// float32 camera projection/unprojection, bilinear luminance and occlusion
// sampling, and the deterministic counter RNG. Mirrors the float64 CPU code
// in src/geometry; included only from SYCL translation units.

#include "geometry/camera.h"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <limits>
#include <type_traits>

namespace arcmesh::gpu::detail {

constexpr float kInfF = std::numeric_limits<float>::infinity();

// Per-pixel occlusion-map entry on device.
struct OccF {
    float depth = 0.0f;
    std::uint32_t valid = 0;
};

// Per-source packed metadata: float camera plus buffer offsets.
struct SourceMetaF {
    CameraFloat camera;
    std::uint32_t imageOffset = 0;             // float offset into the packed image buffer
    std::uint32_t occlusionOffset = 0xFFFFFFFFu; // OccF offset, or all-ones for none
};
static_assert(std::is_trivially_copyable_v<OccF>);
static_assert(std::is_trivially_copyable_v<SourceMetaF>);

inline bool finiteF(float value)
{
    return sycl::fabs(value) <= 3.402823466e38f;
}

// Samples within this many pixels of the inclusive domain boundary are
// clamped, matching the CPU sweep's edge epsilon so float-vs-double rounding
// cannot flip sample validity.
constexpr float kSampleEdgeEpsilonF = 1e-4f;

// Luminance of the bilinear sample at pixel-center coordinates (u, v); the
// inclusive valid domain is [0, width-1] x [0, height-1].
inline float luminanceBilinear(const float* image, std::uint32_t width, std::uint32_t height,
                               float u, float v, bool& ok)
{
    ok = false;
    if (!finiteF(u) || !finiteF(v)) {
        return 0.0f;
    }
    const float maxX = static_cast<float>(width - 1);
    const float maxY = static_cast<float>(height - 1);
    if (u < -kSampleEdgeEpsilonF || v < -kSampleEdgeEpsilonF || u > maxX + kSampleEdgeEpsilonF ||
        v > maxY + kSampleEdgeEpsilonF) {
        return 0.0f;
    }
    u = sycl::clamp(u, 0.0f, maxX);
    v = sycl::clamp(v, 0.0f, maxY);
    const auto x0 = static_cast<std::uint32_t>(sycl::floor(u));
    const auto y0 = static_cast<std::uint32_t>(sycl::floor(v));
    const auto x1 = sycl::min(x0 + 1, width - 1);
    const auto y1 = sycl::min(y0 + 1, height - 1);
    const float fx = u - static_cast<float>(x0);
    const float fy = v - static_cast<float>(y0);
    const auto base = static_cast<std::size_t>(y0) * width + x0;
    const auto baseX1 = static_cast<std::size_t>(y0) * width + x1;
    const auto baseY1 = static_cast<std::size_t>(y1) * width + x0;
    const auto baseY1X1 = static_cast<std::size_t>(y1) * width + x1;
    const auto lum = [&](std::size_t offset) {
        const float* p = image + offset * 3;
        return 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
    };
    const float top = lum(base) * (1.0f - fx) + lum(baseX1) * fx;
    const float bottom = lum(baseY1) * (1.0f - fx) + lum(baseY1X1) * fx;
    ok = true;
    return top * (1.0f - fy) + bottom * fy;
}

inline float luminanceAt(const float* image, std::uint32_t width, std::uint32_t height,
                         std::uint32_t x, std::uint32_t y)
{
    const float* p = image + (static_cast<std::size_t>(y) * width + x) * 3;
    return 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
}

// World-to-camera, distortion and projection; mirrors the CPU project().
inline bool projectDevice(const CameraFloat& camera, float wx, float wy, float wz,
                          float& u, float& v, float& cameraZ)
{
    const auto& r = camera.rotation;
    const float cx = r[0] * wx + r[1] * wy + r[2] * wz + camera.translation[0];
    const float cy = r[3] * wx + r[4] * wy + r[5] * wz + camera.translation[1];
    const float cz = r[6] * wx + r[7] * wy + r[8] * wz + camera.translation[2];
    cameraZ = cz;
    if (!(cz > 1e-6f) || !finiteF(cx) || !finiteF(cy) || !finiteF(cz)) {
        return false;
    }
    const float x = cx / cz;
    const float y = cy / cz;
    float dx = x;
    float dy = y;
    if (camera.model == 1) {
        const float r2 = x * x + y * y;
        const float radial = 1.0f + camera.k1 * r2 + camera.k2 * r2 * r2 +
                             camera.k3 * r2 * r2 * r2;
        dx = x * radial + 2.0f * camera.p1 * x * y + camera.p2 * (r2 + 2.0f * x * x);
        dy = y * radial + camera.p1 * (r2 + 2.0f * y * y) + 2.0f * camera.p2 * x * y;
    }
    u = camera.fx * dx + camera.cx;
    v = camera.fy * dy + camera.cy;
    return finiteF(u) && finiteF(v);
}

// Pixel + camera-z depth to world, with damped Newton undistortion for the
// radial-tangential model; mirrors the CPU unproject().
inline bool unprojectDevice(const CameraFloat& camera, float u, float v, float depth,
                            float& wx, float& wy, float& wz)
{
    if (!(depth > 1e-6f) || !finiteF(u) || !finiteF(v) || camera.fx == 0.0f ||
        camera.fy == 0.0f) {
        return false;
    }
    const float distortedX = (u - camera.cx) / camera.fx;
    const float distortedY = (v - camera.cy) / camera.fy;
    float x = distortedX;
    float y = distortedY;
    if (camera.model == 1) {
        bool converged = false;
        for (int iteration = 0; iteration < 20; ++iteration) {
            const float r2 = x * x + y * y;
            const float radial = 1.0f + camera.k1 * r2 + camera.k2 * r2 * r2 +
                                 camera.k3 * r2 * r2 * r2;
            const float radialX = 2.0f * x * (camera.k1 + 2.0f * camera.k2 * r2 +
                                              3.0f * camera.k3 * r2 * r2);
            const float radialY = 2.0f * y * (camera.k1 + 2.0f * camera.k2 * r2 +
                                              3.0f * camera.k3 * r2 * r2);
            const float currentX = x * radial + 2.0f * camera.p1 * x * y +
                                   camera.p2 * (r2 + 2.0f * x * x);
            const float currentY = y * radial + camera.p1 * (r2 + 2.0f * y * y) +
                                   2.0f * camera.p2 * x * y;
            const float residualX = currentX - distortedX;
            const float residualY = currentY - distortedY;
            const float j00 = radial + x * radialX + 2.0f * camera.p1 * y +
                              6.0f * camera.p2 * x;
            const float j01 = x * radialY + 2.0f * camera.p1 * x + 2.0f * camera.p2 * y;
            const float j10 = y * radialX + 2.0f * camera.p1 * x + 2.0f * camera.p2 * y;
            const float j11 = radial + y * radialY + 6.0f * camera.p1 * y +
                              2.0f * camera.p2 * x;
            const float determinant = j00 * j11 - j01 * j10;
            if (!finiteF(determinant) || sycl::fabs(determinant) < 1e-12f) {
                return false;
            }
            const float stepX = (residualX * j11 - residualY * j01) / determinant;
            const float stepY = (residualY * j00 - residualX * j10) / determinant;
            x -= stepX;
            y -= stepY;
            if (!finiteF(x) || !finiteF(y)) {
                return false;
            }
            if (sycl::fabs(stepX) + sycl::fabs(stepY) < 1e-5f) {
                converged = true;
                break;
            }
        }
        if (!converged) {
            return false;
        }
    }
    const float cameraX = x * depth;
    const float cameraY = y * depth;
    const float cameraZ = depth;
    const auto& r = camera.rotation;
    const float tx = cameraX - camera.translation[0];
    const float ty = cameraY - camera.translation[1];
    const float tz = cameraZ - camera.translation[2];
    wx = r[0] * tx + r[3] * ty + r[6] * tz;
    wy = r[1] * tx + r[4] * ty + r[7] * tz;
    wz = r[2] * tx + r[5] * ty + r[8] * tz;
    return finiteF(wx) && finiteF(wy) && finiteF(wz);
}

// Bilinear depth over the valid entries of an occlusion map.
inline float occlusionBilinear(const OccF* occ, std::uint32_t width, std::uint32_t height,
                               float u, float v, bool& known)
{
    known = false;
    if (!finiteF(u) || !finiteF(v)) {
        return 0.0f;
    }
    const float maxX = static_cast<float>(width - 1);
    const float maxY = static_cast<float>(height - 1);
    if (u < -kSampleEdgeEpsilonF || v < -kSampleEdgeEpsilonF || u > maxX + kSampleEdgeEpsilonF ||
        v > maxY + kSampleEdgeEpsilonF) {
        return 0.0f;
    }
    u = sycl::clamp(u, 0.0f, maxX);
    v = sycl::clamp(v, 0.0f, maxY);
    const auto x0 = static_cast<std::uint32_t>(sycl::floor(u));
    const auto y0 = static_cast<std::uint32_t>(sycl::floor(v));
    const auto x1 = sycl::min(x0 + 1, width - 1);
    const auto y1 = sycl::min(y0 + 1, height - 1);
    const float fx = u - static_cast<float>(x0);
    const float fy = v - static_cast<float>(y0);
    const std::uint32_t corners[4][2] = {{x0, y0}, {x1, y0}, {x0, y1}, {x1, y1}};
    const float weights[4] = {(1.0f - fx) * (1.0f - fy), fx * (1.0f - fy),
                              (1.0f - fx) * fy, fx * fy};
    float sum = 0.0f;
    float weight = 0.0f;
    for (int corner = 0; corner < 4; ++corner) {
        const auto& entry =
            occ[static_cast<std::size_t>(corners[corner][1]) * width + corners[corner][0]];
        if (entry.valid != 0 && weights[corner] > 0.0f) {
            sum += weights[corner] * entry.depth;
            weight += weights[corner];
        }
    }
    if (weight <= 0.0f) {
        return 0.0f;
    }
    known = true;
    return sum / weight;
}

// Deterministic counter RNG with the same key schedule as the CPU PatchMatch
// RNG (src/geometry/patchmatch.cpp). The mixing is pure uint64 (no fp64
// aspect needed on the A770); the uniform is formed in float from the top 53
// bits, so GPU draws match the CPU draws to float precision.
inline sycl::ulonglong mix64Device(sycl::ulonglong x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline float uniform01Device(sycl::ulonglong seed, sycl::ulonglong pixel,
                             std::uint32_t iteration, std::uint32_t slot)
{
    sycl::ulonglong h = mix64Device(seed ^ 0x123456789ABCDEFULL);
    h = mix64Device(h ^ mix64Device(pixel + 0x9E3779B97F4A7C15ULL));
    h = mix64Device(
        h ^ mix64Device(static_cast<sycl::ulonglong>(iteration) * 0x9E3779B97F4A7C15ULL + 1ULL));
    h = mix64Device(
        h ^ mix64Device(static_cast<sycl::ulonglong>(slot) * 0xBF58476D1CE4E5B9ULL + 2ULL));
    return static_cast<float>(h >> 11) * 1.1102230246251565e-16f; // 2^-53, exact in float
}

} // namespace arcmesh::gpu::detail
