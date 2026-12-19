#include "geometry/sweep.h"
#include "gpu/device_math.h"
#include "gpu/runtime.h"
#include "gpu/sweep.h"
#include "testkit/launch_probe.h"
#include "testkit/sweep_scene.h"

// QPC for the high-res timestamps below. NOMINMAX first, and after the project
// headers, so windows.h neither defines min/max nor reaches the SYCL headers.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::CameraModel;
using arcmesh::DeviceContext;
using arcmesh::GpuSweepImage;
using arcmesh::GpuSweepOptions;
using arcmesh::GpuSweepPixel;
using arcmesh::GpuSweepResult;
using arcmesh::GpuSweepSource;
using arcmesh::LaunchPacing;
using arcmesh::SweepOptions;
using arcmesh::SweepPixel;
using arcmesh::SweepResult;
using arcmesh::SweepSourceView;
using arcmesh::Vec3;


using namespace arcmesh::testkit;

[[nodiscard]] long long qpcTicks()
{
    LARGE_INTEGER counter{};
    QueryPerformanceCounter(&counter);
    return static_cast<long long>(counter.QuadPart);
}

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

[[nodiscard]] double longestDispatchBoundMs()
{
#ifdef NDEBUG
    return 400.0;
#else
    return 2000.0;
#endif
}

void requireNear(double actual, double expected, double tolerance, std::string_view message)
{
    if (!(std::fabs(actual - expected) <= tolerance)) {
        throw std::runtime_error(std::string(message) + " (actual " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected) + ")");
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

struct ParityStats {
    std::size_t pixels = 0;
    std::size_t validMismatch = 0;
    // Well-matched pixels (low CPU cost): the argmin is driven by a real photo
    // minimum, so CPU and GPU must agree closely. High-cost pixels are
    // ambiguous (edge/no-match), where float32 vs float64 argmin legitimately
    // differs; only validity is compared there.
    std::size_t matched = 0;
    std::size_t supportMismatch = 0;
    std::size_t planeExact = 0;
    std::size_t planeOffByOne = 0;
    std::size_t planeFar = 0;
    double maxCostDiff = 0.0;
    double maxDepthDiff = 0.0;
};

constexpr double kMatchedCostThreshold = 0.01;

// CPU (float64) vs GPU (float32) comparison over a whole result.
ParityStats compareCpuGpu(const SweepResult& cpu, const GpuSweepResult& gpu)
{
    require(cpu.width == gpu.width && cpu.height == gpu.height, "Result dimensions.");
    require(cpu.planeDepths == gpu.planeDepths, "Plane tables must be identical.");
    ParityStats stats;
    stats.pixels = cpu.pixels.size();
    for (std::size_t index = 0; index < cpu.pixels.size(); ++index) {
        const auto& c = cpu.pixels[index];
        const auto& g = gpu.pixels[index];
        const bool cpuValid = c.valid;
        const bool gpuValid = g.valid != 0;
        if (cpuValid != gpuValid) {
            ++stats.validMismatch;
            continue;
        }
        if (!cpuValid) {
            continue; // border/flat/lowSupport reasons are deterministic
        }
        if (c.cost > kMatchedCostThreshold) {
            continue; // ambiguous pixel: validity already compared
        }
        ++stats.matched;
        if (c.support != g.support) {
            ++stats.supportMismatch;
        }
        const auto planeDiff = std::abs(static_cast<long>(c.planeIndex) -
                                        static_cast<long>(g.planeIndex));
        if (planeDiff == 0) {
            ++stats.planeExact;
        } else if (planeDiff == 1) {
            ++stats.planeOffByOne;
        } else {
            ++stats.planeFar;
            if (stats.planeFar <= 400) {
                const auto x = static_cast<std::uint32_t>(index % cpu.width);
                const auto y = static_cast<std::uint32_t>(index / cpu.width);
                std::cout << "    far " << x << ' ' << y << " cp" << c.planeIndex << " gp"
                          << g.planeIndex << " cc" << c.cost << " gc" << g.cost << '\n'
                          << std::flush;
            }
        }
        stats.maxCostDiff =
            std::max(stats.maxCostDiff, std::fabs(c.cost - static_cast<double>(g.cost)));
        stats.maxDepthDiff =
            std::max(stats.maxDepthDiff, std::fabs(c.depth - static_cast<double>(g.depth)));
    }
    return stats;
}

void requireParity(const ParityStats& stats, const SweepResult& cpu, double maxPlaneStep,
                   double exactFraction, std::string_view label)
{
    const std::size_t valid = cpu.stats.validCount;
    std::cout << "  " << label << ": valid " << valid << ", matched " << stats.matched
              << ", plane exact "
              << (stats.matched == 0 ? 0.0 : 100.0 * stats.planeExact / stats.matched)
              << "%, off-by-one "
              << (stats.matched == 0 ? 0.0 : 100.0 * stats.planeOffByOne / stats.matched)
              << "%, far " << stats.planeFar << ", support mismatch " << stats.supportMismatch
              << ", max cost diff " << stats.maxCostDiff << ", max depth diff "
              << stats.maxDepthDiff << " (step " << maxPlaneStep << ")\n"
              << std::flush;
    require(valid > 0, std::string(label) + ": no valid pixels.");
    require(stats.validMismatch == 0,
            std::string(label) + ": valid flags differ on " +
                std::to_string(stats.validMismatch) + " pixels.");
    require(stats.matched > 0, std::string(label) + ": no well-matched pixels.");
    require(stats.planeFar == 0,
            std::string(label) + ": matched plane index off by more than one on " +
                std::to_string(stats.planeFar) + " pixels.");
    require(stats.supportMismatch == 0,
            std::string(label) + ": support differs on " + std::to_string(stats.supportMismatch) +
                " matched pixels.");
    require(stats.maxDepthDiff <= 1.5 * maxPlaneStep + 1e-9,
            std::string(label) + ": depth differs by more than 1.5 plane steps (max " +
                std::to_string(stats.maxDepthDiff) + ").");
    require(stats.maxCostDiff <= 0.02,
            std::string(label) + ": cost differs too much (max " +
                std::to_string(stats.maxCostDiff) + ").");
    require(static_cast<double>(stats.planeExact) >= exactFraction * static_cast<double>(stats.matched),
            std::string(label) + ": exact plane matches below " +
                std::to_string(exactFraction * 100.0) + "% (got " +
                std::to_string(100.0 * stats.planeExact / stats.matched) + "%).");
}

GpuSweepOptions gpuOptions(const SweepOptions& cpu)
{
    GpuSweepOptions options;
    options.minDepth = cpu.minDepth;
    options.maxDepth = cpu.maxDepth;
    options.planeCount = cpu.planeCount;
    options.patchRadius = cpu.patchRadius;
    options.minSupport = cpu.minSupport;
    options.flatVarianceEpsilon = cpu.flatVarianceEpsilon;
    options.occlusionCheck = cpu.occlusionCheck;
    options.occlusionMargin = cpu.occlusionMargin;
    options.bestSources = cpu.bestSources;
    options.planeFacingCheck = cpu.planeFacingCheck;
    return options;
}

// Two-view fronto-parallel plane: CPU/GPU parity on the exact-geometry scene.
void testParityTwoViewPlane(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    const auto options = defaultOptions(1.5, 2.5);
    const SweepResult cpu = arcmesh::sweepPlanes(cam0, sweepImage(image0),
                                                 {{cam1, sweepImage(image1)}}, options);
    auto gpuOptions_ = gpuOptions(options);
    const GpuSweepResult gpu = arcmesh::sweepPlanesGpu(
        context, cam0, {image0.data(), kWidth, kHeight},
        {{cam1, {image1.data(), kWidth, kHeight}, nullptr}}, gpuOptions_);
    const auto stats = compareCpuGpu(cpu, gpu);
    requireParity(stats, cpu, cpu.stats.maxPlaneStep, 0.98, "two-view plane parity");
    require(gpu.stats.validCount == cpu.stats.validCount, "Valid counts must match.");
    require(gpu.stats.borderCount == cpu.stats.borderCount, "Border counts must match.");
    require(gpu.stats.flatCount == cpu.stats.flatCount, "Flat counts must match.");
    require(gpu.stats.lowSupportCount == cpu.stats.lowSupportCount,
            "Low-support counts must match.");
}

// Three views with radial-tangential distortion: parity of the distorted
// project/unproject path in the sweep kernel.
void testParityThreeViewsDistorted(DeviceContext& context)
{
    auto distorted = [](std::uint64_t id, double centerX) {
        Camera camera = testCamera(id, centerX);
        camera.intrinsics.model = CameraModel::radialTangential;
        camera.intrinsics.k1 = -0.04;
        camera.intrinsics.k2 = 0.008;
        camera.intrinsics.p1 = 0.001;
        camera.intrinsics.p2 = -0.0015;
        camera.intrinsics.k3 = -0.001;
        return camera;
    };
    const Camera cam0 = distorted(0, 0.0);
    const Camera cam1 = distorted(1, 0.4);
    const Camera cam2 = distorted(2, 0.8);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    const auto image2 = renderSurfaces(cam2, surfaces);
    const auto options = defaultOptions(1.5, 2.5);
    auto optionsMin2 = options;
    optionsMin2.minSupport = 2;
    const SweepResult cpu =
        arcmesh::sweepPlanes(cam0, sweepImage(image0),
                             {{cam1, sweepImage(image1)}, {cam2, sweepImage(image2)}},
                             optionsMin2);
    const GpuSweepResult gpu = arcmesh::sweepPlanesGpu(
        context, cam0, {image0.data(), kWidth, kHeight},
        {{cam1, {image1.data(), kWidth, kHeight}, nullptr},
         {cam2, {image2.data(), kWidth, kHeight}, nullptr}},
        gpuOptions(optionsMin2));
    const auto stats = compareCpuGpu(cpu, gpu);
    requireParity(stats, cpu, cpu.stats.maxPlaneStep, 0.95, "three-view distorted parity");
}

// Occlusion map parity: an artificial source depth map must reject the same
// samples on CPU and GPU.
void testParityOcclusionMap(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    // Occlusion map on cam0: depth 1.0 (closer than the plane) for u < 60,
    // invalid elsewhere (unknown -> no occlusion evidence).
    std::vector<SweepPixel> occ(static_cast<std::size_t>(kWidth) * kHeight);
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            auto& entry = occ[static_cast<std::size_t>(y) * kWidth + x];
            if (x < 60) {
                entry.valid = true;
                entry.depth = 1.0;
            }
        }
    }
    const auto options = defaultOptions(1.5, 2.5);
    const SweepResult cpu =
        arcmesh::sweepPlanes(cam0, sweepImage(image0),
                             {{cam1, sweepImage(image1), occ.data()}}, options);
    const GpuSweepResult gpu = arcmesh::sweepPlanesGpu(
        context, cam0, {image0.data(), kWidth, kHeight},
        {{cam1, {image1.data(), kWidth, kHeight}, occ.data()}}, gpuOptions(options));
    const auto stats = compareCpuGpu(cpu, gpu);
    requireParity(stats, cpu, cpu.stats.maxPlaneStep, 0.98, "occlusion map parity");
    // Sanity: pixels whose true correspondence maps into the occluded band must
    // lose support. At depth 2 a cam0 pixel u maps to u + 26 in cam1, so cam1
    // pixels u < 34 project into the occluded band at the true plane.
    std::size_t occludedInvalid = 0;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 28; x < 34; ++x) {
            if (!gpu.pixels[static_cast<std::size_t>(y) * kWidth + x].valid) {
                ++occludedInvalid;
            }
        }
    }
    require(occludedInvalid > 0, "Occlusion map must reject some samples.");
    std::cout << "  occlusion map: " << occludedInvalid << " band pixels invalid on GPU\n";
}

// Look-at camera (eye/target, up +Y); same construction as the CPU sweep
// tests so the CPU and GPU scenes are the same analytic geometry.
Camera lookAtCamera(std::uint64_t id, const Vec3& eye, const Vec3& target)
{
    Camera camera;
    camera.id = id;
    camera.width = kWidth;
    camera.height = kHeight;
    camera.intrinsics.model = CameraModel::pinhole;
    camera.intrinsics.fx = kFocal;
    camera.intrinsics.fy = kFocal;
    camera.intrinsics.cx = kCx;
    camera.intrinsics.cy = kCy;
    const Vec3 fwd = arcmesh::normalized(target - eye);
    const Vec3 right = arcmesh::normalized(arcmesh::cross(fwd, Vec3{0.0, 1.0, 0.0}));
    const Vec3 down = arcmesh::cross(fwd, right);
    camera.worldToCamera.rotation = arcmesh::Mat3{{right.x, right.y, right.z, down.x, down.y,
                                                   down.z, fwd.x, fwd.y, fwd.z}};
    camera.worldToCamera.translation = -(camera.worldToCamera.rotation * eye);
    return camera;
}

// Strongly oblique source: 50-degree azimuth eye looking at the centre of
// the fronto-parallel z=2 plane (same scene as the CPU rotated-source test).
// A translated source patch samples the wrong neighbourhood here; only the
// plane-warped sampling recovers the true plane.
Camera rotatedSourceCamera()
{
    const Vec3 target{0.0, 0.0, 2.0};
    const double az = 50.0 * 3.14159265358979 / 180.0;
    const Vec3 dirSrc = arcmesh::normalized(Vec3{std::sin(az), 0.25, -std::cos(az)});
    return lookAtCamera(1, target + dirSrc * 3.0, target);
}

// Rotated-source parity: the discriminating regression for plane-warped (vs
// translated) patch sampling. On the both-visible interior the GPU sweep
// must stay valid and recover the analytic plane depth 2.0, as the CPU
// sweep does; the pre-patch translated kernel locked onto wrong depths.
void testParityRotatedSource(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = rotatedSourceCamera();
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces, 20.0);
    const auto image1 = renderSurfaces(cam1, surfaces, 20.0);
    const auto map0 = analyticDepthMap(cam0, surfaces);
    const auto map1 = analyticDepthMap(cam1, surfaces);
    const auto options = defaultOptions(1.5, 2.5);
    const SweepResult cpu = arcmesh::sweepPlanes(cam0, sweepImage(image0),
                                                 {{cam1, sweepImage(image1)}}, options);
    const GpuSweepResult gpu = arcmesh::sweepPlanesGpu(
        context, cam0, {image0.data(), kWidth, kHeight},
        {{cam1, {image1.data(), kWidth, kHeight}, nullptr}}, gpuOptions(options));
    require(cpu.planeDepths == gpu.planeDepths, "Rotated-source plane tables must match.");
    const double step = cpu.stats.maxPlaneStep;

    std::size_t checked = 0;
    std::size_t validAgree = 0;
    std::size_t gpuValid = 0;
    std::size_t gpuCorrect = 0;
    std::size_t matched = 0;
    std::size_t matchedWithinOne = 0;
    for (std::uint32_t y = 10; y < kHeight - 10; ++y) {
        for (std::uint32_t x = 30; x < kWidth - 30; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * kWidth + x;
            if (!map0[index].valid || !map1[index].valid) {
                continue;
            }
            ++checked;
            const auto& c = cpu.pixels[index];
            const auto& g = gpu.pixels[index];
            if (c.valid == (g.valid != 0)) {
                ++validAgree;
            }
            if (g.valid != 0) {
                ++gpuValid;
                if (std::fabs(static_cast<double>(g.depth) - 2.0) <= 1.5 * step) {
                    ++gpuCorrect;
                }
            }
            if (c.valid && g.valid != 0 && c.cost <= kMatchedCostThreshold) {
                ++matched;
                const auto planeDiff = std::abs(static_cast<long>(c.planeIndex) -
                                                static_cast<long>(g.planeIndex));
                if (planeDiff <= 1) {
                    ++matchedWithinOne;
                }
            }
        }
    }
    require(checked >= 800, "Rotated-source scene must cover a substantial both-visible area.");
    require(static_cast<double>(validAgree) >= 0.995 * static_cast<double>(checked),
            "Rotated-source GPU/CPU validity must agree on the both-visible interior.");
    require(static_cast<double>(gpuValid) >= 0.95 * static_cast<double>(checked),
            "Rotated-source GPU sweep must stay valid on both-visible pixels.");
    require(static_cast<double>(gpuCorrect) >= 0.90 * static_cast<double>(checked),
            "Rotated-source GPU sweep must recover depth 2.0 by plane-warped sampling, got " +
                std::to_string(gpuCorrect) + "/" + std::to_string(checked) + ".");
    require(matched > 0 &&
                static_cast<double>(matchedWithinOne) >= 0.95 * static_cast<double>(matched),
            "Rotated-source matched GPU planes must agree with CPU within one plane.");
    std::cout << "  rotated source: correct " << gpuCorrect << "/" << checked
              << " (valid " << gpuValid << ", agreed " << validAgree << ", matched "
              << matchedWithinOne << "/" << matched << " within one plane)\n";
}

// Best-k aggregation parity: three sources, one rendering a different plane
// (outlier voter). bestSources=2 must drop the outlier cost on the GPU
// exactly as on the CPU, while support still counts every source.
void testParityBestSources(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const Camera cam2 = testCamera(2, -0.4);
    const Camera cam3 = testCamera(3, 0.8);
    const std::vector<Surface> plane{{{0.0, 0.0, 1.0}, 2.0}};
    const std::vector<Surface> outlier{{{0.0, 0.0, 1.0}, 2.6}};
    const auto image0 = renderSurfaces(cam0, plane);
    const auto image1 = renderSurfaces(cam1, plane);
    const auto image2 = renderSurfaces(cam2, plane);
    const auto image3 = renderSurfaces(cam3, outlier);
    auto options = defaultOptions(1.5, 2.5);
    options.bestSources = 2;
    const SweepResult cpu = arcmesh::sweepPlanes(
        cam0, sweepImage(image0),
        {{cam1, sweepImage(image1)}, {cam2, sweepImage(image2)}, {cam3, sweepImage(image3)}},
        options);
    const GpuSweepResult gpu = arcmesh::sweepPlanesGpu(
        context, cam0, {image0.data(), kWidth, kHeight},
        {{cam1, {image1.data(), kWidth, kHeight}, nullptr},
         {cam2, {image2.data(), kWidth, kHeight}, nullptr},
         {cam3, {image3.data(), kWidth, kHeight}, nullptr}},
        gpuOptions(options));
    const auto stats = compareCpuGpu(cpu, gpu);
    requireParity(stats, cpu, cpu.stats.maxPlaneStep, 0.95, "best-k parity");
    const auto& centre = gpu.pixels[static_cast<std::size_t>(60) * kWidth + 80];
    require(centre.valid != 0 && centre.support == 3,
            "Best-k centre pixel must keep all three supporting sources.");
    require(centre.cost < 0.1f,
            "Best-k centre cost must drop the outlier source (mean over all "
            "sources would be ~0.33), got " +
                std::to_string(centre.cost) + ".");
}

// Facing parity: with planeFacingCheck on, a source behind the fronto plane
// must be rejected on the GPU exactly as on the CPU, leaving the front
// source as the only support.
void testParityFacing(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera front = testCamera(1, 0.4);
    const Camera back = lookAtCamera(2, {0.0, 0.0, 5.0}, {0.0, 0.0, 2.0});
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto imageFront = renderSurfaces(front, surfaces);
    const auto imageBack = renderSurfaces(back, surfaces);
    auto options = defaultOptions(1.5, 2.5);
    options.planeFacingCheck = true;
    const SweepResult cpu = arcmesh::sweepPlanes(
        cam0, sweepImage(image0),
        {{front, sweepImage(imageFront)}, {back, sweepImage(imageBack)}}, options);
    const GpuSweepResult gpu = arcmesh::sweepPlanesGpu(
        context, cam0, {image0.data(), kWidth, kHeight},
        {{front, {imageFront.data(), kWidth, kHeight}, nullptr},
         {back, {imageBack.data(), kWidth, kHeight}, nullptr}},
        gpuOptions(options));
    const auto stats = compareCpuGpu(cpu, gpu);
    requireParity(stats, cpu, cpu.stats.maxPlaneStep, 0.95, "facing parity");
    const auto& centre = gpu.pixels[static_cast<std::size_t>(60) * kWidth + 80];
    require(centre.valid != 0 && centre.support == 1,
            "Facing centre pixel must reject the back-facing source, support got " +
                std::to_string(centre.support) + ".");
    require(centre.cost < 0.05f, "Facing centre cost must be the front-only cost, got " +
                                     std::to_string(centre.cost) + ".");
}

// Host-only mirrors of the patched kernel's per-source patch cost and of the
// pre-patch translated sampling, built on the shared float device math. The
// accumulation (shifted one-pass statistics) is identical in both; only the
// sampling positions differ, which isolates the geometric error. Inf means
// the hypothesis has no usable source patch at this pixel/depth.
float hostHypothesisCost(bool warped, const arcmesh::CameraFloat& refCamera,
                         const arcmesh::CameraFloat& sourceCamera, const float* refImage,
                         const float* sourceImage, std::uint32_t width, std::uint32_t height,
                         std::uint32_t sourceWidth, std::uint32_t sourceHeight, std::uint32_t x,
                         std::uint32_t y, std::uint32_t radius, float depth, float meanA,
                         float varA)
{
    namespace dm = arcmesh::gpu::detail;
    constexpr float kInf = std::numeric_limits<float>::infinity();
    float centreU = 0.0f;
    float centreV = 0.0f;
    float centreZ = 0.0f;
    if (!warped) {
        float wx = 0.0f;
        float wy = 0.0f;
        float wz = 0.0f;
        if (!dm::unprojectDevice(refCamera, static_cast<float>(x), static_cast<float>(y), depth, wx,
                                 wy, wz) ||
            !dm::projectDevice(sourceCamera, wx, wy, wz, centreU, centreV, centreZ)) {
            return kInf;
        }
    }
    const std::size_t patchN =
        static_cast<std::size_t>(2 * radius + 1) * (2 * radius + 1);
    float shift = 0.0f;
    float sumShifted = 0.0f;
    float sumSqShifted = 0.0f;
    float sumCrossShifted = 0.0f;
    bool firstSample = true;
    for (std::int32_t dy = -static_cast<std::int32_t>(radius);
         dy <= static_cast<std::int32_t>(radius); ++dy) {
        for (std::int32_t dx = -static_cast<std::int32_t>(radius);
             dx <= static_cast<std::int32_t>(radius); ++dx) {
            float su = 0.0f;
            float sv = 0.0f;
            if (warped) {
                float ox = 0.0f;
                float oy = 0.0f;
                float oz = 0.0f;
                if (!dm::unprojectDevice(refCamera, static_cast<float>(x + dx),
                                         static_cast<float>(y + dy), depth, ox, oy, oz)) {
                    return kInf;
                }
                float sourceZ = 0.0f;
                if (!dm::projectDevice(sourceCamera, ox, oy, oz, su, sv, sourceZ)) {
                    return kInf;
                }
                if (su < 0.0f || sv < 0.0f || su > static_cast<float>(sourceWidth - 1) ||
                    sv > static_cast<float>(sourceHeight - 1)) {
                    return kInf;
                }
            } else {
                su = centreU + static_cast<float>(dx);
                sv = centreV + static_cast<float>(dy);
            }
            bool ok = false;
            const float b = dm::luminanceBilinear(sourceImage, sourceWidth, sourceHeight, su, sv, ok);
            if (!ok) {
                return kInf;
            }
            const float a = dm::luminanceAt(refImage, width, height, x + dx, y + dy);
            if (firstSample) {
                shift = b;
                firstSample = false;
            }
            const float shifted = b - shift;
            sumShifted += shifted;
            sumSqShifted += shifted * shifted;
            sumCrossShifted += (a - meanA) * shifted;
        }
    }
    const float meanShifted = sumShifted / static_cast<float>(patchN);
    float varB = sumSqShifted / static_cast<float>(patchN) - meanShifted * meanShifted;
    if (varB < 0.0f) {
        varB = 0.0f;
    }
    if (!(varA > 0.0f) || !(varB > 0.0f)) {
        return kInf;
    }
    const float cross = sumCrossShifted / static_cast<float>(patchN);
    const float ncc = std::clamp(cross / std::sqrt(varA * varB), -1.0f, 1.0f);
    if (!std::isfinite(ncc)) {
        return kInf;
    }
    return 1.0f - ncc;
}

// Offline discriminating test (no device): on the 50-degree rotated-source
// scene, the warped mirror must score the true plane near zero, agree with
// the float64 CPU scoreDepthHypothesis, and recover the true plane index,
// while the translated mirror must fail on all three. This is the host-side
// companion of testParityRotatedSource for environments without a GPU.
void testHostObliqueWarp()
{
    namespace dm = arcmesh::gpu::detail;
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = rotatedSourceCamera();
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces, 20.0);
    const auto image1 = renderSurfaces(cam1, surfaces, 20.0);
    const auto map0 = analyticDepthMap(cam0, surfaces);
    const auto map1 = analyticDepthMap(cam1, surfaces);
    const auto options = defaultOptions(1.5, 2.5);
    const arcmesh::CameraFloat refCamera = arcmesh::toFloatCamera(cam0);
    const arcmesh::CameraFloat sourceCamera = arcmesh::toFloatCamera(cam1);
    const double rhoMin = 1.0 / options.maxDepth;
    const double rhoMax = 1.0 / options.minDepth;
    std::vector<double> planeDepths(options.planeCount);
    for (std::uint32_t k = 0; k < options.planeCount; ++k) {
        const double fraction =
            static_cast<double>(k) / static_cast<double>(options.planeCount - 1);
        planeDepths[k] = 1.0 / (rhoMax - (rhoMax - rhoMin) * fraction);
    }
    std::uint32_t trueIndex = 0;
    for (std::uint32_t k = 0; k < options.planeCount; ++k) {
        if (std::fabs(planeDepths[k] - 2.0) <
            std::fabs(planeDepths[trueIndex] - 2.0)) {
            trueIndex = k;
        }
    }
    const std::vector<SweepSourceView> sources{{cam1, sweepImage(image1)}};

    std::size_t sampled = 0;
    std::size_t cpuCompared = 0;
    std::size_t warpedWithinOne = 0;
    std::size_t translatedWithinOne = 0;
    double warpedCostSum = 0.0;
    double translatedCostSum = 0.0;
    double maxDiffVsCpu = 0.0;
    for (std::uint32_t y = 15; y < kHeight - 15; y += 5) {
        for (std::uint32_t x = 35; x < kWidth - 35; x += 5) {
            const std::size_t index = static_cast<std::size_t>(y) * kWidth + x;
            if (!map0[index].valid || !map1[index].valid) {
                continue;
            }
            const auto patch = arcmesh::makeReferencePatch(
                cam0, sweepImage(image0), options.patchRadius, options.flatVarianceEpsilon, x, y);
            if (patch.border || patch.flat) {
                continue;
            }
            float sumA = 0.0f;
            const std::size_t patchN = patch.samples.size();
            for (std::int32_t dy = -static_cast<std::int32_t>(options.patchRadius);
                 dy <= static_cast<std::int32_t>(options.patchRadius); ++dy) {
                for (std::int32_t dx = -static_cast<std::int32_t>(options.patchRadius);
                     dx <= static_cast<std::int32_t>(options.patchRadius); ++dx) {
                    sumA += dm::luminanceAt(image0.data(), kWidth, kHeight, x + dx, y + dy);
                }
            }
            const float meanA = sumA / static_cast<float>(patchN);
            float varA = 0.0f;
            for (std::int32_t dy = -static_cast<std::int32_t>(options.patchRadius);
                 dy <= static_cast<std::int32_t>(options.patchRadius); ++dy) {
                for (std::int32_t dx = -static_cast<std::int32_t>(options.patchRadius);
                     dx <= static_cast<std::int32_t>(options.patchRadius); ++dx) {
                    const float delta =
                        dm::luminanceAt(image0.data(), kWidth, kHeight, x + dx, y + dy) - meanA;
                    varA += delta * delta;
                }
            }
            varA /= static_cast<float>(patchN);

            const float warpedTrue = hostHypothesisCost(
                true, refCamera, sourceCamera, image0.data(), image1.data(), kWidth, kHeight,
                kWidth, kHeight, x, y, options.patchRadius,
                static_cast<float>(planeDepths[trueIndex]), meanA, varA);
            const float translatedTrue = hostHypothesisCost(
                false, refCamera, sourceCamera, image0.data(), image1.data(), kWidth, kHeight,
                kWidth, kHeight, x, y, options.patchRadius,
                static_cast<float>(planeDepths[trueIndex]), meanA, varA);
            if (!std::isfinite(warpedTrue) || !std::isfinite(translatedTrue)) {
                continue;
            }
            ++sampled;
            warpedCostSum += warpedTrue;
            translatedCostSum += translatedTrue;

            const auto cpuScore =
                arcmesh::scoreDepthHypothesis(cam0, patch, sources, options, 2.0);
            if (cpuScore.support == 1) {
                ++cpuCompared;
                maxDiffVsCpu = std::max(maxDiffVsCpu,
                                        std::fabs(static_cast<double>(warpedTrue) - cpuScore.cost));
            }

            std::uint32_t warpedBest = trueIndex;
            std::uint32_t translatedBest = trueIndex;
            float warpedBestCost = std::numeric_limits<float>::infinity();
            float translatedBestCost = std::numeric_limits<float>::infinity();
            for (std::uint32_t k = 0; k < options.planeCount; ++k) {
                const float depth = static_cast<float>(planeDepths[k]);
                const float warpedCost = hostHypothesisCost(
                    true, refCamera, sourceCamera, image0.data(), image1.data(), kWidth, kHeight,
                    kWidth, kHeight, x, y, options.patchRadius, depth, meanA, varA);
                if (warpedCost < warpedBestCost) {
                    warpedBestCost = warpedCost;
                    warpedBest = k;
                }
                const float translatedCost = hostHypothesisCost(
                    false, refCamera, sourceCamera, image0.data(), image1.data(), kWidth, kHeight,
                    kWidth, kHeight, x, y, options.patchRadius, depth, meanA, varA);
                if (translatedCost < translatedBestCost) {
                    translatedBestCost = translatedCost;
                    translatedBest = k;
                }
            }
            if (std::abs(static_cast<long>(warpedBest) - static_cast<long>(trueIndex)) <= 1) {
                ++warpedWithinOne;
            }
            if (std::abs(static_cast<long>(translatedBest) - static_cast<long>(trueIndex)) <= 1) {
                ++translatedWithinOne;
            }
        }
    }
    require(sampled >= 100, "Host oblique test must sample a substantial interior.");
    require(cpuCompared >= 100, "Host oblique test must compare against the CPU scorer.");
    const double warpedMean = warpedCostSum / static_cast<double>(sampled);
    const double translatedMean = translatedCostSum / static_cast<double>(sampled);
    const double warpedFraction =
        static_cast<double>(warpedWithinOne) / static_cast<double>(sampled);
    const double translatedFraction =
        static_cast<double>(translatedWithinOne) / static_cast<double>(sampled);
    std::cout << "  host oblique warp: sampled " << sampled << ", warped cost at depth 2 "
              << warpedMean << " vs translated " << translatedMean
              << ", warped argmin within one plane " << warpedFraction
              << " vs translated " << translatedFraction << ", max |warped - CPU| "
              << maxDiffVsCpu << '\n';
    require(warpedMean < 0.10, "Warped sampling must score the true plane near zero.");
    require(translatedMean > warpedMean + 0.15,
            "Translated sampling must score the true plane far worse on an oblique source.");
    require(warpedFraction >= 0.90, "Warped argmin must recover the true plane.");
    require(translatedFraction <= 0.50,
            "Translated argmin must mostly miss the true plane on an oblique source.");
    require(maxDiffVsCpu <= 0.03,
            "Warped float mirror must agree with the float64 CPU scorer at the true depth.");
}

// Slice policies: every pixel is computed independently, so any launch split
// must give bit-identical results. This is what also keeps the display usable:
// row slices instead of one pass over the whole image.
void testSlicePolicies(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const Camera cam2 = testCamera(2, 0.8);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    const auto image2 = renderSurfaces(cam2, surfaces);
    const std::vector<GpuSweepSource> sources{{cam1, {image1.data(), kWidth, kHeight}, nullptr},
                                              {cam2, {image2.data(), kWidth, kHeight}, nullptr}};
    const auto options = gpuOptions(defaultOptions(1.5, 2.5));

    GpuSweepResult reference;
    bool first = true;
    const std::vector<std::pair<std::string, LaunchPacing>> policies{
        {"default slices", LaunchPacing{}},
        {"fine slices", LaunchPacing{std::chrono::microseconds(1000), 4096, 4096}},
        {"coarse slices", LaunchPacing{std::chrono::milliseconds(40), 1, 4096}},
        {"single launch", LaunchPacing{std::chrono::milliseconds(1000), 1, 1}}};
    for (const auto& [label, pacing] : policies) {
        auto runOptions = options;
        runOptions.pacing = pacing;
        auto result = arcmesh::sweepPlanesGpu(context, cam0, {image0.data(), kWidth, kHeight},
                                              sources, runOptions);
        if (first) {
            reference = result;
            first = false;
            continue;
        }
        require(result.pixels.size() == reference.pixels.size(), "Slice result size.");
        for (std::size_t index = 0; index < result.pixels.size(); ++index) {
            const auto& a = result.pixels[index];
            const auto& b = reference.pixels[index];
            require(a.valid == b.valid && a.reason == b.reason && a.support == b.support &&
                        a.planeIndex == b.planeIndex && a.depth == b.depth && a.cost == b.cost &&
                        a.secondCost == b.secondCost && a.inverseDepth == b.inverseDepth,
                    label + " changed pixel " + std::to_string(index) +
                        ": results must be bit-identical across launch splits.");
        }
    }
    std::cout << "  slice policies: 4 launch splits bit-identical over "
              << reference.pixels.size() << " pixels\n";
}

// The launch split must not reach the arithmetic. A launch whose range is not a
// multiple of the sub-group width the runtime picks takes a different code path
// on this device and moves bits, which is why the fusion pass launches a fixed
// shape. The policies above cannot see that: their slices are whole rows of a
// 160-wide image, so every range is a multiple of 16 whatever the split. Here a
// single launch is the reference and the first launch is 1, 2, 3, 5, 45 to 50 or
// 95 rows of a 96-row image (48 is the multiple of 16), at 160 pixels wide and at
// 150, where a row is not a multiple of 16 at all.
void testLaunchShapeDivisibility(DeviceContext& context)
{
    struct Geometry {
        std::uint32_t width;
        std::uint32_t height;
    };
    const Geometry geometries[] = {{kWidth, 96}, {150, 96}};
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    std::size_t compared = 0;
    std::size_t plans = 0;
    for (const auto& geometry : geometries) {
        const auto camera = [&](std::uint64_t id, double centerX) {
            return testCamera(id, centerX, 0.0, geometry.width, geometry.height, kFocal,
                              static_cast<double>(geometry.width) * 0.5,
                              static_cast<double>(geometry.height) * 0.5);
        };
        const Camera cam0 = camera(0, 0.0);
        const Camera cam1 = camera(1, 0.4);
        const auto image0 = renderSurfaces(cam0, surfaces);
        const auto image1 = renderSurfaces(cam1, surfaces);
        const std::vector<GpuSweepSource> sources{
            {cam1, {image1.data(), geometry.width, geometry.height}, nullptr}};
        auto options = gpuOptions(defaultOptions(1.5, 2.5, 32));
        options.pacing = LaunchPacing{std::chrono::milliseconds(1000), 1, 1};
        const GpuSweepResult reference =
            arcmesh::sweepPlanesGpu(context, cam0, {image0.data(), geometry.width, geometry.height},
                                    sources, options);
        constexpr std::uint32_t anchor = 48; // multiple of 16, half of the 96 rows
        // Small, prime, half and near-full first launches: each one lands a slice
        // boundary inside a different partial row block.
        const std::vector<std::uint32_t> firstRowCounts{1u, 2u, 3u, 5u, anchor - 3, anchor - 2,
                                                       anchor - 1, anchor, anchor + 1, anchor + 2,
                                                       geometry.height - 1};
        for (const std::uint32_t firstRows : firstRowCounts) {
            auto varied = options;
            // maximumSlices large, so the slice floor is exactly firstRows and the
            // plan is [firstRows, height - firstRows].
            varied.pacing = LaunchPacing{std::chrono::milliseconds(1000), firstRows, 1000000};
            // Guard the probe: the pacing has to start with that many rows, or a
            // green run would say nothing about a boundary landing mid-row-block.
            requireProbePlan(varied.pacing, geometry.height, firstRows);
            const GpuSweepResult probe = arcmesh::sweepPlanesGpu(
                context, cam0, {image0.data(), geometry.width, geometry.height}, sources, varied);
            require(probe.pixels.size() == reference.pixels.size(), "Probe result size.");
            require(probe.planeDepths == reference.planeDepths &&
                        probe.planeInverseDepths == reference.planeInverseDepths,
                    "Probe plane tables.");
            require(std::memcmp(probe.pixels.data(), reference.pixels.data(),
                                reference.pixels.size() * sizeof(GpuSweepPixel)) == 0,
                    "A first launch of " + std::to_string(firstRows) + " rows of " +
                        std::to_string(geometry.width) + "x" + std::to_string(geometry.height) +
                        " changed the result: launch shape must not move bits.");
            compared += probe.pixels.size();
            ++plans;
        }
    }
    std::cout << "  launch shape: " << plans << " ragged plans bit-identical to one launch over "
              << compared << " pixel results\n";
}

// Mid-size parity: 640x480, two views, 65 planes.
void testParityMidSize(DeviceContext& context)
{
    const std::uint32_t width = 640;
    const std::uint32_t height = 480;
    const double focal = 520.0;
    const Camera cam0 = testCamera(0, 0.0, 0.0, width, height, focal, 320.0, 240.0);
    const Camera cam1 = testCamera(1, 0.4, 0.0, width, height, focal, 320.0, 240.0);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    const auto options = defaultOptions(1.5, 2.5, 65);
    const SweepResult cpu =
        arcmesh::sweepPlanes(cam0, {image0.data(), width, height},
                             {{cam1, {image1.data(), width, height}}}, options);
    const GpuSweepResult gpu =
        arcmesh::sweepPlanesGpu(context, cam0, {image0.data(), width, height},
                                {{cam1, {image1.data(), width, height}, nullptr}},
                                gpuOptions(options));
    const auto stats = compareCpuGpu(cpu, gpu);
    requireParity(stats, cpu, cpu.stats.maxPlaneStep, 0.98, "mid-size parity");
}

// High-res memory: 2048x1536 with 96 planes and two sources. A naive D*H*W
// cost volume would need W*H*planes*4*sources = 2.4 GB per cost buffer plus
// reductions; the streamed kernel must stay far below that.
void testHighResMemory(DeviceContext& context, bool traceSweepWindow)
{
    const std::uint32_t width = 2048;
    const std::uint32_t height = 1536;
    const double focal = 130.0 * (static_cast<double>(width) / kWidth);
    const Camera cam0 = testCamera(0, 0.0, 0.0, width, height, focal, 1024.0, 768.0);
    const Camera cam1 = testCamera(1, 0.4, 0.0, width, height, focal, 1024.0, 768.0);
    const Camera cam2 = testCamera(2, 0.8, 0.0, width, height, focal, 1024.0, 768.0);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    std::cout << "  rendering 2048x1536 scene...\n" << std::flush;
    const auto image0 = renderSurfaces(cam0, surfaces, 40.0);
    const auto image1 = renderSurfaces(cam1, surfaces, 40.0);
    const auto image2 = renderSurfaces(cam2, surfaces, 40.0);

    auto options = gpuOptions(defaultOptions(1.5, 2.5, 96));
    // No single dispatch may monopolise the device: the desktop shares this GPU.
    context.resetPacingStats();
    // Raw QPC ticks around the sweep itself, on stderr and flushed, so the
    // supervisor can line this window up with samples.csv.
    if (traceSweepWindow) {
        std::cerr << "sweep_begin_qpc," << qpcTicks() << '\n' << std::flush;
    }
    const GpuSweepResult gpu =
        arcmesh::sweepPlanesGpu(context, cam0, {image0.data(), width, height},
                                {{cam1, {image1.data(), width, height}, nullptr},
                                 {cam2, {image2.data(), width, height}, nullptr}},
                                options);
    if (traceSweepWindow) {
        std::cerr << "sweep_end_qpc," << qpcTicks() << '\n' << std::flush;
    }
    const auto pacing = context.pacingStats();
    const double longestMs =
        std::chrono::duration<double, std::milli>(pacing.longestLaunch).count();
    // This loose guard catches long dispatches, not desktop responsiveness.
    require(longestMs < longestDispatchBoundMs(),
            "Longest high-res dispatch must stay short, saw " + std::to_string(longestMs) + " ms");
    std::cout << "  longest dispatch " << longestMs << " ms over " << pacing.launches
              << " launches, floor "
              << std::chrono::duration<double, std::milli>(pacing.launchFloor).count()
              << " ms, device time "
              << std::chrono::duration<double, std::milli>(pacing.deviceTime).count() << " ms"
              << std::endl;
    const double naiveVolumeBytes = static_cast<double>(width) * height * options.planeCount *
                                    sizeof(float) * 2.0; // cost per plane per source
    require(gpu.stats.validCount > 0, "High-res sweep must produce valid pixels.");
    require(static_cast<double>(gpu.stats.peakOwnedBytes) < 0.5 * naiveVolumeBytes,
            "Streamed sweep must use far less than a D*H*W volume: peak " +
                std::to_string(gpu.stats.peakOwnedBytes) + " vs naive " +
                std::to_string(static_cast<std::uint64_t>(naiveVolumeBytes)));
    for (const auto& pixel : gpu.pixels) {
        if (pixel.valid != 0) {
            require(pixel.depth >= static_cast<float>(options.minDepth) - 1e-4f &&
                        pixel.depth <= static_cast<float>(options.maxDepth) + 1e-4f,
                    "Valid depth must lie in the sweep range.");
        }
    }
    std::cout << "  high-res 2048x1536, 96 planes, 2 sources: valid " << gpu.stats.validCount
              << "/" << gpu.stats.pixelCount << ", peak owned "
              << gpu.stats.peakOwnedBytes / (1024.0 * 1024.0) << " MiB (naive volume "
              << naiveVolumeBytes / (1024.0 * 1024.0) << " MiB), " << gpu.stats.seconds
              << " s\n";
}

void testInvalidInputs(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    const std::vector<GpuSweepSource> sources{{cam1, {image1.data(), kWidth, kHeight}, nullptr}};
    const auto options = gpuOptions(defaultOptions(1.5, 2.5));

    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::sweepPlanesGpu(context, cam0, {nullptr, kWidth, kHeight}, sources,
                                         options);
        },
        "Null reference pixels must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::sweepPlanesGpu(context, cam0, {image0.data(), 100, kHeight}, sources,
                                         options);
        },
        "Reference size mismatch must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::sweepPlanesGpu(context, cam0, {image0.data(), kWidth, kHeight}, {},
                                         options);
        },
        "Empty sources must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.planeCount = 1;
            (void)arcmesh::sweepPlanesGpu(context, cam0, {image0.data(), kWidth, kHeight}, sources,
                                         bad);
        },
        "planeCount 1 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.pacing.maximumSlices = 0;
            (void)arcmesh::sweepPlanesGpu(context, cam0, {image0.data(), kWidth, kHeight}, sources,
                                         bad);
        },
        "Zero slice budget must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.patchRadius = 9;
            (void)arcmesh::sweepPlanesGpu(context, cam0, {image0.data(), kWidth, kHeight}, sources,
                                         bad);
        },
        "patchRadius > 8 must throw.");
}

// --small-only scope: the small analytic parity cases only (two-view plane,
// three-view distorted, occlusion map, rotated source, best-k, facing, and
// the cheap pre-launch invalid-input checks). The launch-split and
// launch-shape stress sweeps, the mid-size case and the high-resolution
// memory case stay in the default full run. Inclusion-list semantics: a
// suite label not listed here never runs under --small-only.
bool isSmallOnlyTest(std::string_view name)
{
    return name == "two-view plane CPU/GPU parity" ||
           name == "three-view distorted CPU/GPU parity" ||
           name == "occlusion map CPU/GPU parity" ||
           name == "rotated source CPU/GPU parity" || name == "best-k aggregation parity" ||
           name == "facing parity" || name == "invalid inputs";
}

// Offline proof of the --small-only scope (no device): the filter that main
// dispatches through classifies every full-run suite label as intended.
void testHostSmallOnlyPlan()
{
    const std::string_view small[] = {"two-view plane CPU/GPU parity",
                                      "three-view distorted CPU/GPU parity",
                                      "occlusion map CPU/GPU parity",
                                      "rotated source CPU/GPU parity",
                                      "best-k aggregation parity",
                                      "facing parity",
                                      "invalid inputs"};
    const std::string_view excluded[] = {"launch split bit-exact",
                                         "launch shape bit-exact",
                                         "mid-size 640x480 parity",
                                         "high-res 2048x1536 memory"};
    for (const std::string_view name : small) {
        require(isSmallOnlyTest(name),
                "small-only plan must include \"" + std::string(name) + "\".");
    }
    for (const std::string_view name : excluded) {
        require(!isSmallOnlyTest(name),
                "small-only plan must exclude \"" + std::string(name) + "\".");
    }
    require(!isSmallOnlyTest(""), "small-only plan must exclude an empty label.");
    std::cout << "  small-only plan: " << std::size(small) << " included, "
              << std::size(excluded) << " excluded (stress/mid-size/high-res)\n";
}

template <class Action>
void run(std::string_view name, Action action)
{
    action();
    std::cout << "PASS " << name << '\n';
}

} // namespace

int main(int argc, char** argv)
{
    // --high-res-only runs the 2048x1536 / 96-plane case alone, for a short
    // desktop responsiveness repro. --host-only runs the offline analytic
    // warp-vs-translation discrimination test without any device.
    // --small-only runs just the small analytic parity suites (see
    // isSmallOnlyTest) for a bounded monitored preflight; the default run
    // keeps full coverage. Arguments are checked before discovery.
    bool highResOnly = false;
    bool hostOnly = false;
    bool smallOnly = false;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        if (argument == "--high-res-only") {
            highResOnly = true;
            continue;
        }
        if (argument == "--host-only") {
            hostOnly = true;
            continue;
        }
        if (argument == "--small-only") {
            smallOnly = true;
            continue;
        }
        std::cerr << "unknown argument: " << argument << '\n'
                  << "usage: arcmesh_gpu_sweep_tests [--high-res-only | --host-only | "
                     "--small-only]\n";
        return 2;
    }
    const int modeCount = (highResOnly ? 1 : 0) + (hostOnly ? 1 : 0) + (smallOnly ? 1 : 0);
    if (modeCount > 1) {
        std::cerr << "--high-res-only, --host-only and --small-only are mutually exclusive\n";
        return 2;
    }
    if (hostOnly) {
        try {
            run("host oblique warp vs translation", [&] { testHostObliqueWarp(); });
            run("host small-only plan", [&] { testHostSmallOnlyPlan(); });
        } catch (const std::exception& error) {
            std::cerr << "GPU sweep host-only test failed: " << error.what() << '\n';
            return 1;
        }
        std::cout << "All GPU sweep host-only tests passed.\n";
        return 0;
    }
    try {
        const auto discovery = arcmesh::discoverArcDevices();
        if (!discovery.selected) {
            throw std::runtime_error("GPU sweep tests require the selected Arc A770.");
        }
        DeviceContext context(discovery.selected->device);
        // Full suite in historical order. --small-only filters this same
        // table through isSmallOnlyTest; the default run is unchanged.
        using Suite = std::pair<std::string_view, std::function<void(DeviceContext&)>>;
        const Suite suites[] = {
            {"two-view plane CPU/GPU parity", [](DeviceContext& c) { testParityTwoViewPlane(c); }},
            {"three-view distorted CPU/GPU parity",
             [](DeviceContext& c) { testParityThreeViewsDistorted(c); }},
            {"occlusion map CPU/GPU parity",
             [](DeviceContext& c) { testParityOcclusionMap(c); }},
            {"rotated source CPU/GPU parity",
             [](DeviceContext& c) { testParityRotatedSource(c); }},
            {"best-k aggregation parity", [](DeviceContext& c) { testParityBestSources(c); }},
            {"facing parity", [](DeviceContext& c) { testParityFacing(c); }},
            {"launch split bit-exact", [](DeviceContext& c) { testSlicePolicies(c); }},
            {"launch shape bit-exact", [](DeviceContext& c) { testLaunchShapeDivisibility(c); }},
            {"mid-size 640x480 parity", [](DeviceContext& c) { testParityMidSize(c); }},
            {"high-res 2048x1536 memory", [](DeviceContext& c) { testHighResMemory(c, false); }},
            {"invalid inputs", [](DeviceContext& c) { testInvalidInputs(c); }},
        };
        if (highResOnly) {
            run("high-res 2048x1536 memory", [&] { testHighResMemory(context, true); });
        } else {
            for (const auto& [name, fn] : suites) {
                if (smallOnly && !isSmallOnlyTest(name)) {
                    continue;
                }
                run(name, [&] { fn(context); });
            }
        }
        // Retained workspace pool bytes are owned by design (grow-only cache);
        // anything beyond the retained total is a genuine leak.
        require(context.memoryStats().ownedBytes == context.workspaceRetainedBytes(),
                "GPU sweep tests leaked tracked device memory.");
        std::cout << "All GPU sweep tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GPU sweep test failed: " << error.what() << '\n';
        return 1;
    }
}
