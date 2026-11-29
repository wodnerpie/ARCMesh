#include "geometry/sweep.h"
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
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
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
    // desktop responsiveness repro. Arguments are checked before discovery.
    bool highResOnly = false;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        if (argument == "--high-res-only") {
            highResOnly = true;
            continue;
        }
        std::cerr << "unknown argument: " << argument << '\n'
                  << "usage: arcmesh_gpu_sweep_tests [--high-res-only]\n";
        return 2;
    }
    try {
        const auto discovery = arcmesh::discoverArcDevices();
        if (!discovery.selected) {
            throw std::runtime_error("GPU sweep tests require the selected Arc A770.");
        }
        DeviceContext context(discovery.selected->device);
        if (highResOnly) {
            run("high-res 2048x1536 memory", [&] { testHighResMemory(context, true); });
        } else {
            run("two-view plane CPU/GPU parity", [&] { testParityTwoViewPlane(context); });
            run("three-view distorted CPU/GPU parity", [&] { testParityThreeViewsDistorted(context); });
            run("occlusion map CPU/GPU parity", [&] { testParityOcclusionMap(context); });
            run("launch split bit-exact", [&] { testSlicePolicies(context); });
            run("launch shape bit-exact", [&] { testLaunchShapeDivisibility(context); });
            run("mid-size 640x480 parity", [&] { testParityMidSize(context); });
            run("high-res 2048x1536 memory", [&] { testHighResMemory(context, false); });
            run("invalid inputs", [&] { testInvalidInputs(context); });
        }
        require(context.memoryStats().ownedBytes == 0,
                "GPU sweep tests leaked tracked device memory.");
        std::cout << "All GPU sweep tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GPU sweep test failed: " << error.what() << '\n';
        return 1;
    }
}
