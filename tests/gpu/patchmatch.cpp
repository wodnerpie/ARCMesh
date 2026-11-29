#include "geometry/patchmatch.h"
#include "geometry/sweep.h"
#include "gpu/patchmatch.h"
#include "gpu/runtime.h"
#include "gpu/sweep.h"
#include "testkit/launch_probe.h"
#include "testkit/sweep_scene.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::DeviceContext;
using arcmesh::GpuPatchMatchOptions;
using arcmesh::GpuPatchMatchPixel;
using arcmesh::GpuPatchMatchResult;
using arcmesh::GpuPatchMatchSource;
using arcmesh::GpuSweepImage;
using arcmesh::LaunchPacing;
using arcmesh::PatchMatchOptions;
using arcmesh::PatchMatchResult;
using arcmesh::SweepResult;
using arcmesh::SweepSourceView;
using arcmesh::Vec3;


using namespace arcmesh::testkit;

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

GpuPatchMatchOptions gpuOptionsFrom(const PatchMatchOptions& cpu)
{
    GpuPatchMatchOptions options;
    options.minDepth = cpu.minDepth;
    options.maxDepth = cpu.maxDepth;
    options.patchRadius = cpu.patchRadius;
    options.minSupport = cpu.minSupport;
    options.iterations = cpu.iterations;
    options.seed = cpu.seed;
    options.seedNormalTilt = cpu.seedNormalTilt;
    options.perturbationInverseDepth = cpu.perturbationInverseDepth;
    options.perturbationNormalAngle = cpu.perturbationNormalAngle;
    options.perturbationDecay = cpu.perturbationDecay;
    options.globalProposalFraction = cpu.globalProposalFraction;
    options.ambiguityDepthFraction = cpu.ambiguityDepthFraction;
    options.flatVarianceEpsilon = cpu.flatVarianceEpsilon;
    options.occlusionCheck = cpu.occlusionCheck;
    options.occlusionMargin = cpu.occlusionMargin;
    options.geometryCheck = cpu.geometryCheck;
    options.consistencyEpsilon = cpu.consistencyEpsilon;
    options.minConsistentViews = cpu.minConsistentViews;
    return options;
}

struct PmParity {
    std::size_t pixels = 0;
    std::size_t validMismatch = 0;
    std::size_t matched = 0; // CPU cost <= threshold: unambiguous minimum
    std::size_t supportMismatch = 0;
    std::size_t withinTol = 0;
    std::size_t far = 0; // matched pixels beyond 0.05 depth (alias-minimum divergence)
    double maxDepthDiff = 0.0;
    double meanDepthDiff = 0.0;
    double maxCostDiff = 0.0;
    double maxNormalAngleDeg = 0.0;
    double tolerance = 0.0;
};

constexpr double kPmMatchedCostThreshold = 0.01;

PmParity comparePmCpuGpu(const PatchMatchResult& cpu, const GpuPatchMatchResult& gpu,
                         double depthTolerance)
{
    require(cpu.width == gpu.width && cpu.height == gpu.height, "Result dimensions.");
    PmParity stats;
    stats.pixels = cpu.pixels.size();
    stats.tolerance = depthTolerance;
    for (std::size_t index = 0; index < cpu.pixels.size(); ++index) {
        const auto& c = cpu.pixels[index];
        const auto& g = gpu.pixels[index];
        if (c.valid != (g.valid != 0)) {
            ++stats.validMismatch;
            continue;
        }
        if (!c.valid) {
            continue;
        }
        if (c.cost > kPmMatchedCostThreshold) {
            continue;
        }
        ++stats.matched;
        if (c.support != g.support) {
            ++stats.supportMismatch;
        }
        const double depthDiff = std::fabs(c.depth - static_cast<double>(g.depth));
        stats.maxDepthDiff = std::max(stats.maxDepthDiff, depthDiff);
        stats.meanDepthDiff += depthDiff;
        if (depthDiff <= depthTolerance) {
            ++stats.withinTol;
        }
        if (depthDiff > 0.05) {
            ++stats.far;
        }
        stats.maxCostDiff =
            std::max(stats.maxCostDiff, std::fabs(c.cost - static_cast<double>(g.cost)));
        const Vec3 cn = c.normal;
        const Vec3 gn{static_cast<double>(g.normal[0]), static_cast<double>(g.normal[1]),
                      static_cast<double>(g.normal[2])};
        const double cosAngle = std::clamp(arcmesh::dot(cn, gn), -1.0, 1.0);
        stats.maxNormalAngleDeg =
            std::max(stats.maxNormalAngleDeg, std::acos(cosAngle) * 180.0 / 3.14159265358979);
    }
    if (stats.matched > 0) {
        stats.meanDepthDiff /= static_cast<double>(stats.matched);
    }
    return stats;
}

void printParity(std::string_view label, const PmParity& stats)
{
    std::cout << "  " << label << ": matched " << stats.matched << ", within " << stats.tolerance
              << " " << (stats.matched == 0 ? 0.0 : 100.0 * stats.withinTol / stats.matched)
              << "%, max depth diff " << stats.maxDepthDiff << ", mean " << stats.meanDepthDiff
              << ", max cost diff " << stats.maxCostDiff << ", max normal angle "
              << stats.maxNormalAngleDeg << " deg, valid mismatch " << stats.validMismatch << '/'
              << stats.pixels << ", support mismatch " << stats.supportMismatch << '\n'
              << std::flush;
}

PatchMatchOptions basePmOptions()
{
    PatchMatchOptions options;
    options.minDepth = 1.5;
    options.maxDepth = 2.5;
    options.iterations = 6;
    return options;
}

// Two-view exact plane: CPU/GPU PatchMatch parity plus GPU determinism.
void testParityTwoViewPlane(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    const auto map1 = analyticDepthMap(cam1, surfaces);
    const SweepResult prior =
        arcmesh::sweepPlanes(cam0, sweepImage(image0), {{cam1, sweepImage(image1)}},
                             defaultOptions(1.5, 2.5));

    const PatchMatchOptions cpuOptions = basePmOptions();
    const PatchMatchResult cpu = arcmesh::patchMatch(
        cam0, sweepImage(image0), {{cam1, sweepImage(image1), map1.data()}}, cpuOptions, &prior);

    auto gpuOptions = gpuOptionsFrom(cpuOptions);
    const GpuPatchMatchResult gpu = arcmesh::patchMatchGpu(
        context, cam0, {image0.data(), kWidth, kHeight},
        {{cam1, {image1.data(), kWidth, kHeight}, map1.data()}}, gpuOptions, &prior);

    const auto stats = comparePmCpuGpu(cpu, gpu, 0.01);
    printParity("two-view plane pm parity", stats);
    require(cpu.stats.validCount > 0, "CPU must have valid pixels.");
    require(gpu.stats.validCount > 0, "GPU must have valid pixels.");
    require(stats.matched > 0, "No matched pixels.");
    require(stats.validMismatch <= stats.pixels / 100,
            "Valid flags differ on more than 1% of pixels.");
    require(static_cast<double>(stats.withinTol) >= 0.98 * static_cast<double>(stats.matched),
            "At least 98% of matched pixels must agree within 0.01 depth.");
    require(stats.maxDepthDiff <= 0.05, "Max depth diff too large on matched pixels.");
    require(stats.maxCostDiff <= 0.02, "Max cost diff too large.");
    require(stats.supportMismatch == 0, "Support must match on matched pixels.");
    require(stats.maxNormalAngleDeg < 15.0, "Normal angle too large on matched pixels.");
    require(gpu.stats.iterationsRun == gpuOptions.iterations, "GPU runs all iterations.");
    require(gpu.stats.borderCount == cpu.stats.borderCount, "Border counts must match.");
    require(gpu.stats.flatCount == cpu.stats.flatCount, "Flat counts must match.");

    // GPU determinism: identical second run is bit-identical.
    const GpuPatchMatchResult again = arcmesh::patchMatchGpu(
        context, cam0, {image0.data(), kWidth, kHeight},
        {{cam1, {image1.data(), kWidth, kHeight}, map1.data()}}, gpuOptions, &prior);
    require(again.pixels.size() == gpu.pixels.size(), "Deterministic size.");
    for (std::size_t index = 0; index < gpu.pixels.size(); ++index) {
        const auto& a = gpu.pixels[index];
        const auto& b = again.pixels[index];
        require(std::memcmp(&a, &b, sizeof(GpuPatchMatchPixel)) == 0,
                "GPU PatchMatch must be bit-deterministic.");
    }
    std::cout << "  GPU deterministic; peak owned " << gpu.stats.peakOwnedBytes / (1024.0 * 1024.0)
              << " MiB, " << gpu.stats.seconds << " s\n";
}

// Launch splits only partition the passes: results must be bit-identical.
void testSlicePolicies(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    const SweepResult prior =
        arcmesh::sweepPlanes(cam0, sweepImage(image0), {{cam1, sweepImage(image1)}},
                             defaultOptions(1.5, 2.5));
    auto options = gpuOptionsFrom(basePmOptions());
    const GpuPatchMatchResult reference = arcmesh::patchMatchGpu(
        context, cam0, {image0.data(), kWidth, kHeight},
        {{cam1, {image1.data(), kWidth, kHeight}, nullptr}}, options, &prior);
    const std::vector<std::pair<std::string, LaunchPacing>> policies{
        {"default slices", LaunchPacing{}},
        {"fine slices", LaunchPacing{std::chrono::microseconds(1000), 4096, 4096}},
        {"coarse slices", LaunchPacing{std::chrono::milliseconds(40), 1, 4096}},
        {"single launch", LaunchPacing{std::chrono::milliseconds(1000), 1, 1}}};
    for (const auto& [label, pacing] : policies) {
        auto varied = options;
        varied.pacing = pacing;
        const GpuPatchMatchResult other = arcmesh::patchMatchGpu(
            context, cam0, {image0.data(), kWidth, kHeight},
            {{cam1, {image1.data(), kWidth, kHeight}, nullptr}}, varied, &prior);
        require(other.pixels.size() == reference.pixels.size(), "Tile size.");
        for (std::size_t index = 0; index < reference.pixels.size(); ++index) {
            require(std::memcmp(&reference.pixels[index], &other.pixels[index],
                                sizeof(GpuPatchMatchPixel)) == 0,
                    label + " must be bit-identical.");
        }
    }
    std::cout << "  launch splits (4 policies) bit-identical\n";
}

// The launch split must not reach the arithmetic. A launch whose range is not a
// multiple of the sub-group width the runtime picks takes a different code path
// on this device and moves bits, which is why the fusion pass launches a fixed
// shape. The policies above cannot see that: their slices are whole rows of a
// 160-wide image, so every range is a multiple of 16 whatever the split. Here a
// single launch is the reference and the first launch of every pass is 1, 2, 3, 5,
// 45 to 50 or 95 rows of a 96-row image (48 is the multiple of 16), at 160 pixels
// wide and at 150, where a row is not a multiple of 16 at all.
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
        const std::vector<GpuPatchMatchSource> sources{
            {cam1, {image1.data(), geometry.width, geometry.height}, nullptr}};
        auto options = gpuOptionsFrom(basePmOptions());
        options.pacing = LaunchPacing{std::chrono::milliseconds(1000), 1, 1};
        const GpuPatchMatchResult reference = arcmesh::patchMatchGpu(
            context, cam0, {image0.data(), geometry.width, geometry.height}, sources, options,
            nullptr);
        constexpr std::uint32_t anchor = 48; // multiple of 16, half of the 96 rows
        // Small, prime, half and near-full first launches: each one lands a slice
        // boundary inside a different partial row block.
        const std::vector<std::uint32_t> firstRowCounts{1u, 2u, 3u, 5u, anchor - 3, anchor - 2,
                                                       anchor - 1, anchor, anchor + 1, anchor + 2,
                                                       geometry.height - 1};
        for (const std::uint32_t firstRows : firstRowCounts) {
            auto varied = options;
            // maximumSlices large, so the slice floor is exactly firstRows and every
            // pass runs the plan [firstRows, height - firstRows].
            varied.pacing = LaunchPacing{std::chrono::milliseconds(1000), firstRows, 1000000};
            // Guard the probe: the pacing has to start with that many rows, or a
            // green run would say nothing about a boundary landing mid-row-block.
            requireProbePlan(varied.pacing, geometry.height, firstRows);
            const GpuPatchMatchResult probe = arcmesh::patchMatchGpu(
                context, cam0, {image0.data(), geometry.width, geometry.height}, sources, varied,
                nullptr);
            require(probe.pixels.size() == reference.pixels.size(), "Probe result size.");
            require(std::memcmp(probe.pixels.data(), reference.pixels.data(),
                                reference.pixels.size() * sizeof(GpuPatchMatchPixel)) == 0,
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

// Input validation and no-leak.
void testInvalidInputs(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces);
    const auto image1 = renderSurfaces(cam1, surfaces);
    auto options = gpuOptionsFrom(basePmOptions());
    const std::vector<GpuPatchMatchSource> sources{{cam1, {image1.data(), kWidth, kHeight}, nullptr}};

    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::patchMatchGpu(context, cam0, {nullptr, kWidth, kHeight}, sources, options);
        },
        "Null reference pixels must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::patchMatchGpu(context, cam0, {image0.data(), 100, kHeight}, sources,
                                        options);
        },
        "Reference size mismatch must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::patchMatchGpu(context, cam0, {image0.data(), kWidth, kHeight}, {},
                                        options);
        },
        "Empty sources must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.iterations = 0;
            (void)arcmesh::patchMatchGpu(context, cam0, {image0.data(), kWidth, kHeight}, sources,
                                        bad);
        },
        "iterations 0 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.minDepth = 0.0;
            (void)arcmesh::patchMatchGpu(context, cam0, {image0.data(), kWidth, kHeight}, sources,
                                        bad);
        },
        "minDepth <= 0 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.patchRadius = 9;
            (void)arcmesh::patchMatchGpu(context, cam0, {image0.data(), kWidth, kHeight}, sources,
                                        bad);
        },
        "patchRadius > 8 must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.pacing.maximumSlices = 0;
            (void)arcmesh::patchMatchGpu(context, cam0, {image0.data(), kWidth, kHeight}, sources,
                                        bad);
        },
        "zero slice budget must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.consistencyEpsilon = 0.0;
            (void)arcmesh::patchMatchGpu(context, cam0, {image0.data(), kWidth, kHeight}, sources,
                                        bad);
        },
        "zero consistencyEpsilon must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            SweepResult badPrior;
            badPrior.width = 10;
            badPrior.height = 10;
            badPrior.pixels.assign(100, arcmesh::SweepPixel{});
            (void)arcmesh::patchMatchGpu(context, cam0, {image0.data(), kWidth, kHeight}, sources,
                                        options, &badPrior);
        },
        "Mismatched prior must throw.");

    const auto before = context.memoryStats().ownedBytes;
    (void)arcmesh::patchMatchGpu(context, cam0, {image0.data(), kWidth, kHeight}, sources, options);
    const auto after = context.memoryStats().ownedBytes;
    require(after == before, "No device memory may leak across a run.");
    std::cout << "  validation + no-leak ok\n";
}

// Slanted plane: GPU PatchMatch must track the CPU reference (which beats the
// sweep) and recover the tilted normal.
void testParitySlantedPlane(DeviceContext& context)
{
    const double theta = 0.2;
    const Vec3 normal{std::sin(theta), 0.0, std::cos(theta)};
    const double d = 2.0 * std::cos(theta);
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{normal, d}};
    const auto image0 = renderSurfaces(cam0, surfaces, 80.0);
    const auto image1 = renderSurfaces(cam1, surfaces, 80.0);
    const auto map1 = analyticDepthMap(cam1, surfaces);
    const SweepResult prior =
        arcmesh::sweepPlanes(cam0, sweepImage(image0), {{cam1, sweepImage(image1)}},
                             defaultOptions(1.5, 2.5));

    PatchMatchOptions cpuOptions = basePmOptions();
    cpuOptions.iterations = 8;
    const PatchMatchResult cpu = arcmesh::patchMatch(
        cam0, sweepImage(image0), {{cam1, sweepImage(image1), map1.data()}}, cpuOptions, &prior);
    auto gpuOptions = gpuOptionsFrom(cpuOptions);
    const GpuPatchMatchResult gpu = arcmesh::patchMatchGpu(
        context, cam0, {image0.data(), kWidth, kHeight},
        {{cam1, {image1.data(), kWidth, kHeight}, map1.data()}}, gpuOptions, &prior);

    const auto stats = comparePmCpuGpu(cpu, gpu, 0.02);
    printParity("slanted plane pm parity", stats);
    require(stats.matched > 0, "No matched pixels.");
    require(stats.validMismatch <= stats.pixels / 100, "Valid mismatch too large.");
    require(static_cast<double>(stats.withinTol) >= 0.99 * static_cast<double>(stats.matched),
            "At least 99% of matched pixels must agree within 0.02 depth.");
    require(static_cast<double>(stats.far) <= 0.005 * static_cast<double>(stats.matched),
            "Fewer than 0.5% of matched pixels may diverge beyond 0.05 (alias minima).");
    require(stats.maxNormalAngleDeg < 20.0, "Normal angle too large.");

    // Both must beat the sweep's max error on this scene (sweep max 0.594):
    // matched pixels tightly, and fewer than 1% of valid GPU pixels diverged.
    double cpuMax = 0.0;
    double gpuMatchedMax = 0.0;
    std::size_t gpuValid = 0;
    std::size_t gpuFar = 0;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 28; x < kWidth - 2; ++x) {
            const Vec3 dir{(static_cast<double>(x) - kCx) / kFocal,
                           (static_cast<double>(y) - kCy) / kFocal, 1.0};
            const double z = d / arcmesh::dot(normal, dir);
            const auto& c = cpu.pixels[static_cast<std::size_t>(y) * cpu.width + x];
            const auto& g = gpu.pixels[static_cast<std::size_t>(y) * gpu.width + x];
            if (c.valid && c.cost <= kPmMatchedCostThreshold) {
                cpuMax = std::max(cpuMax, std::fabs(c.depth - z));
            }
            if (g.valid != 0) {
                ++gpuValid;
                const double e = std::fabs(static_cast<double>(g.depth) - z);
                if (c.valid && c.cost <= kPmMatchedCostThreshold) {
                    gpuMatchedMax = std::max(gpuMatchedMax, e);
                }
                if (e > 0.05) {
                    ++gpuFar;
                }
            }
        }
    }
    require(cpuMax < 0.02, "CPU matched max error too large.");
    require(static_cast<double>(gpuFar) < 0.01 * static_cast<double>(gpuValid),
            "Fewer than 1% of valid GPU pixels may diverge on the slanted plane (matched max " +
                std::to_string(gpuMatchedMax) + ").");
    std::cout << "  slanted matched max error: cpu " << cpuMax << ", gpu " << gpuMatchedMax
              << ", gpu far " << gpuFar << '/' << gpuValid << " (sweep max 0.594)\n";
}

// Occlusion scene with exact source depth maps: the GPU must reproduce the
// band recovery and the geometry-consistency verdicts of the CPU reference.
void testParityOcclusionConsistency(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4); // reference
    const Camera cam2 = testCamera(2, 0.8);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 1.0, -std::numeric_limits<double>::infinity(), 0.05},
                                        {{0.0, 0.0, 1.0}, 2.0}};
    const auto image0 = renderSurfaces(cam0, surfaces, 20.0);
    const auto image1 = renderSurfaces(cam1, surfaces, 20.0);
    const auto image2 = renderSurfaces(cam2, surfaces, 20.0);
    const auto map0 = analyticDepthMap(cam0, surfaces);
    const auto map2 = analyticDepthMap(cam2, surfaces);

    const auto sweepOptions = defaultOptions(1.5, 4.0);
    const SweepResult prior =
        arcmesh::sweepPlanes(cam1, sweepImage(image1),
                             {{cam0, sweepImage(image0)}, {cam2, sweepImage(image2)}},
                             sweepOptions);

    PatchMatchOptions cpuOptions = basePmOptions();
    cpuOptions.minDepth = 1.5;
    cpuOptions.maxDepth = 4.0;
    cpuOptions.iterations = 8;
    cpuOptions.convergenceTolerance = 0.0;
    const PatchMatchResult cpu = arcmesh::patchMatch(
        cam1, sweepImage(image1),
        {{cam0, sweepImage(image0), map0.data()}, {cam2, sweepImage(image2), map2.data()}},
        cpuOptions, &prior);
    auto gpuOptions = gpuOptionsFrom(cpuOptions);
    const GpuPatchMatchResult gpu = arcmesh::patchMatchGpu(
        context, cam1, {image1.data(), kWidth, kHeight},
        {{cam0, {image0.data(), kWidth, kHeight}, map0.data()},
         {cam2, {image2.data(), kWidth, kHeight}, map2.data()}},
        gpuOptions, &prior);

    const auto stats = comparePmCpuGpu(cpu, gpu, 0.05);
    printParity("occlusion pm parity", stats);
    require(stats.matched > 0, "No matched pixels.");
    require(static_cast<double>(stats.withinTol) >= 0.95 * static_cast<double>(stats.matched),
            "At least 95% of matched pixels must agree within 0.05 depth.");

    // Band recovery: pixels whose far-plane hypothesis is occluded in cam0 must
    // be recovered at depth ~2 via cam2 on both implementations, and the
    // consistency verdicts must agree on the large majority.
    const auto trueDepth = [](std::uint32_t u) {
        return (0.4 + (static_cast<double>(u) - kCx) / kFocal < 0.05) ? 1.0 : 2.0;
    };
    const auto farOccludedInCam0 = [](std::uint32_t u) {
        const double farX = 0.4 + 2.0 * (static_cast<double>(u) - kCx) / kFocal;
        return farX / 2.0 < 0.05;
    };
    const auto straddleZone = [](std::uint32_t u) {
        return (u >= 33 && u <= 37) || (u >= 84 && u <= 89);
    };
    const double recoverTol = 4.0 * prior.stats.maxPlaneStep;
    std::size_t cpuRecovered = 0;
    std::size_t gpuRecovered = 0;
    std::size_t bandTotal = 0;
    std::size_t consistencyMismatch = 0;
    std::size_t consistentCount = 0;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y) {
        for (std::uint32_t x = 2; x < kWidth - 2; ++x) {
            if (straddleZone(x) || trueDepth(x) != 2.0 || !farOccludedInCam0(x)) {
                continue;
            }
            ++bandTotal;
            const auto& c = cpu.pixels[static_cast<std::size_t>(y) * cpu.width + x];
            const auto& g = gpu.pixels[static_cast<std::size_t>(y) * gpu.width + x];
            if (c.valid && std::fabs(c.depth - 2.0) <= recoverTol) {
                ++cpuRecovered;
            }
            if (g.valid != 0 &&
                std::fabs(static_cast<double>(g.depth) - 2.0) <= recoverTol) {
                ++gpuRecovered;
            }
            if (c.valid && g.valid != 0) {
                if ((c.consistent != 0) != (g.consistent != 0)) {
                    ++consistencyMismatch;
                }
                if (c.consistent) {
                    ++consistentCount;
                }
            }
        }
    }
    require(bandTotal > 500, "Band must be substantial.");
    require(static_cast<double>(cpuRecovered) >= 0.9 * static_cast<double>(bandTotal),
            "CPU must recover the band.");
    require(static_cast<double>(gpuRecovered) >= 0.85 * static_cast<double>(bandTotal),
            "GPU must recover the band nearly as well as the CPU.");
    require(consistencyMismatch <= consistentCount / 10 + 50,
            "Consistency verdicts must mostly agree.");
    require(cpu.stats.inconsistentCount < cpu.stats.validCount / 10,
            "Exact maps must leave most pixels consistent.");
    std::cout << "  occlusion band " << bandTotal << ": cpu recovered " << cpuRecovered
              << ", gpu recovered " << gpuRecovered << ", consistency mismatch "
              << consistencyMismatch << ", cpu inconsistent " << cpu.stats.inconsistentCount
              << ", gpu inconsistent " << gpu.stats.inconsistentCount << '\n';
}

// High-res memory bound: 2048x1536, 2 sources with occlusion maps, 8
// iterations. Device state is O(W*H) ping-pong plus output — never a cost
// volume.
void testHighResMemory(DeviceContext& context)
{
    const std::uint32_t width = 2048;
    const std::uint32_t height = 1536;
    const Camera cam0 = testCamera(0, 0.0, 0.0, width, height, 1300.0, 1024.0, 768.0);
    const Camera cam1 = testCamera(1, 0.4, 0.0, width, height, 1300.0, 1024.0, 768.0);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    std::cout << "  rendering 2048x1536 scene on CPU...\n" << std::flush;
    const auto image0 = renderSurfaces(cam0, surfaces, 300.0);
    const auto image1 = renderSurfaces(cam1, surfaces, 300.0);
    const auto map1 = analyticDepthMap(cam1, surfaces);

    auto options = gpuOptionsFrom(basePmOptions());
    options.iterations = 8;
    // No single dispatch may monopolise the device: the desktop shares this GPU.
    context.resetPacingStats();
    const GpuPatchMatchResult gpu = arcmesh::patchMatchGpu(
        context, cam0, {image0.data(), width, height},
        {{cam1, {image1.data(), width, height}, map1.data()}}, options, nullptr);
    const auto pacing = context.pacingStats();
    const double longestMs =
        std::chrono::duration<double, std::milli>(pacing.longestLaunch).count();
    require(longestMs < longestDispatchBoundMs(),
            "Longest high-res dispatch must stay short, saw " + std::to_string(longestMs) + " ms");
    std::cout << "  longest dispatch " << longestMs << " ms over " << pacing.launches
              << " launches, device time "
              << std::chrono::duration<double, std::milli>(pacing.deviceTime).count() << " ms"
              << std::endl;
    const double peakMiB = gpu.stats.peakOwnedBytes / (1024.0 * 1024.0);
    std::cout << "  high-res 2048x1536, 8 iterations, 1 source+map: valid " << gpu.stats.validCount
              << '/' << gpu.stats.pixelCount << ", peak owned " << peakMiB << " MiB, "
              << gpu.stats.seconds << " s\n"
              << std::flush;
    require(gpu.stats.validCount > gpu.stats.pixelCount / 2, "Most interior pixels valid.");
    require(gpu.stats.peakOwnedBytes < 2ULL * 1024 * 1024 * 1024,
            "Peak owned device memory must stay under 2 GiB (O(W*H) state, no cost volume).");
    require(gpu.stats.iterationsRun == 8, "iterationsRun.");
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
        const auto discovery = arcmesh::discoverArcDevices();
        require(discovery.selected.has_value(), "No Arc device selected.");
        DeviceContext context(discovery.selected->device);
        run("two-view plane pm parity + determinism", [&] { testParityTwoViewPlane(context); });
        run("slanted plane pm parity", [&] { testParitySlantedPlane(context); });
        run("occlusion + consistency pm parity", [&] { testParityOcclusionConsistency(context); });
        run("launch split bit-exact", [&] { testSlicePolicies(context); });
        run("launch shape bit-exact", [&] { testLaunchShapeDivisibility(context); });
        run("high-res memory bound", [&] { testHighResMemory(context); });
        run("invalid inputs and no leak", [&] { testInvalidInputs(context); });
        std::cout << "All GPU PatchMatch tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GPU PatchMatch test failed: " << error.what() << '\n';
        return 1;
    }
}
