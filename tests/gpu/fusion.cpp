#include "geometry/fusion.h"
#include "gpu/fusion.h"
#include "gpu/runtime.h"
#include "testkit/fusion_scene.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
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
using arcmesh::FusionOptions;
using arcmesh::FusionResult;
using arcmesh::FusionView;
using arcmesh::FusionVoxel;
using arcmesh::GpuFusionOptions;
using arcmesh::LaunchPacing;
using arcmesh::GpuFusionResult;
using arcmesh::VoxelClass;
using namespace arcmesh::testkit;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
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

FusionOptions baseOptions(double voxelSize = 0.02)
{
    FusionOptions options;
    options.voxelSize = voxelSize;
    options.blockSize = 8;
    options.truncationVoxels = 3.0;
    return options;
}

GpuFusionOptions gpuOptionsFrom(const FusionOptions& cpu)
{
    GpuFusionOptions options;
    options.voxelSize = cpu.voxelSize;
    options.blockSize = cpu.blockSize;
    options.truncationVoxels = cpu.truncationVoxels;
    options.maxWeight = cpu.maxWeight;
    options.minIncidence = cpu.minIncidence;
    options.surfaceBand = cpu.surfaceBand;
    options.minFreeCount = cpu.minFreeCount;
    options.pixelStride = cpu.pixelStride;
    return options;
}

// Flatten the CPU block result in the same key-sorted, voxel-major order the
// GPU path produces.
struct FlatVoxel {
    std::int32_t x = 0;
    std::int32_t y = 0;
    std::int32_t z = 0;
    float tsdf = 0.0f;
    float weight = 0.0f;
    std::uint32_t freeCount = 0;
};

std::vector<FlatVoxel> flattenCpu(const FusionResult& cpu)
{
    std::vector<FlatVoxel> flat;
    flat.reserve(cpu.stats.totalVoxels);
    const auto b = static_cast<std::int64_t>(cpu.blockSize);
    for (const auto& block : cpu.blocks) {
        for (std::uint32_t vz = 0; vz < cpu.blockSize; ++vz) {
            for (std::uint32_t vy = 0; vy < cpu.blockSize; ++vy) {
                for (std::uint32_t vx = 0; vx < cpu.blockSize; ++vx) {
                    const auto& v =
                        block.voxels[static_cast<std::size_t>(vz) * cpu.blockSize * cpu.blockSize +
                                      static_cast<std::size_t>(vy) * cpu.blockSize + vx];
                    flat.push_back({static_cast<std::int32_t>(block.key.x * b + vx),
                                    static_cast<std::int32_t>(block.key.y * b + vy),
                                    static_cast<std::int32_t>(block.key.z * b + vz), v.tsdf, v.weight,
                                    v.freeCount});
                }
            }
        }
    }
    return flat;
}

struct FusionParity {
    std::size_t voxels = 0;
    std::size_t coordMismatch = 0;
    std::size_t tsdfMismatch = 0;   // |dT| > 2e-3 on integrated voxels
    std::size_t weightMismatch = 0; // |dW| > 2e-3 on integrated voxels
    std::size_t freeMismatch = 0;   // freeCount differs (band-edge flips)
    std::size_t classMismatch = 0;
    double maxTsdfDiff = 0.0;
    double maxWeightDiff = 0.0;
};

FusionParity compareFusion(const FusionResult& cpu, const GpuFusionResult& gpu,
                           const FusionOptions& options)
{
    require(cpu.stats.totalVoxels == gpu.stats.totalVoxels, "Voxel counts must match.");
    const auto flat = flattenCpu(cpu);
    FusionParity parity;
    parity.voxels = flat.size();
    for (std::size_t i = 0; i < flat.size(); ++i) {
        const auto& c = flat[i];
        if (c.x != gpu.coords[i * 3] || c.y != gpu.coords[i * 3 + 1] ||
            c.z != gpu.coords[i * 3 + 2]) {
            ++parity.coordMismatch;
            continue;
        }
        const float gT = gpu.tsdf[i];
        const float gW = gpu.weight[i];
        if (c.weight > 0.0f) {
            const double dT = std::fabs(c.tsdf - gT);
            const double dW = std::fabs(c.weight - gW);
            parity.maxTsdfDiff = std::max(parity.maxTsdfDiff, dT);
            parity.maxWeightDiff = std::max(parity.maxWeightDiff, dW);
            if (dT > 2e-3) {
                ++parity.tsdfMismatch;
            }
            if (dW > 2e-3) {
                ++parity.weightMismatch;
            }
        }
        if (c.freeCount != gpu.freeCount[i]) {
            ++parity.freeMismatch;
        }
        // Class comparison skips voxels within 0.01 of the +-surfaceBand
        // decision boundary: a 2e-6 float difference legitimately flips those.
        const double band = options.surfaceBand;
        const bool cBoundary = c.weight > 0.0f &&
                               (std::fabs(std::fabs(c.tsdf) - band) < 0.01);
        const bool gBoundary = gW > 0.0f && (std::fabs(std::fabs(gT) - band) < 0.01);
        if (!cBoundary && !gBoundary) {
            const auto cClass = arcmesh::classifyVoxel({c.tsdf, c.weight, c.freeCount},
                                                      options.surfaceBand, options.minFreeCount);
            const auto gClass = arcmesh::classifyVoxel({gT, gW, gpu.freeCount[i]},
                                                      options.surfaceBand, options.minFreeCount);
            if (cClass != gClass) {
                ++parity.classMismatch;
            }
        }
    }
    return parity;
}

void printParity(std::string_view label, const FusionParity& p)
{
    std::cout << "  " << label << ": voxels " << p.voxels << ", coord mismatch " << p.coordMismatch
              << ", tsdf mismatch " << p.tsdfMismatch << " (max " << p.maxTsdfDiff << "), weight "
              << "mismatch " << p.weightMismatch << " (max " << p.maxWeightDiff << "), free "
              << "mismatch " << p.freeMismatch << ", class mismatch " << p.classMismatch << '\n'
              << std::flush;
}

// Two-view plane: CPU/GPU fusion parity.
void testParityPlane(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto map0 = analyticDepthMap(cam0, surfaces);
    const auto map1 = analyticDepthMap(cam1, surfaces);
    const auto options = baseOptions();
    const FusionResult cpu =
        arcmesh::fuseViews({fusionView(cam0, map0), fusionView(cam1, map1)}, options);
    auto gpuOptions = gpuOptionsFrom(options);
    const GpuFusionResult gpu =
        arcmesh::fuseViewsGpu(context, {fusionView(cam0, map0), fusionView(cam1, map1)}, gpuOptions);
    const auto parity = compareFusion(cpu, gpu, options);
    printParity("plane fusion parity", parity);
    require(parity.coordMismatch == 0, "Voxel coordinates must match exactly.");
    require(parity.voxels > 0, "Voxels fused.");
    require(static_cast<double>(parity.tsdfMismatch) < 0.001 * parity.voxels,
            "TSDF mismatches must be under 0.1%.");
    require(static_cast<double>(parity.weightMismatch) < 0.001 * parity.voxels,
            "Weight mismatches must be under 0.1%.");
    require(static_cast<double>(parity.freeMismatch) < 0.005 * parity.voxels,
            "Free-count mismatches must be under 0.5% (band-edge flips).");
    require(static_cast<double>(parity.classMismatch) < 0.005 * parity.voxels,
            "Classification mismatches must be under 0.5%.");
    require(gpu.stats.surfaceVoxels > 0 && gpu.stats.freeVoxels > 0 &&
                gpu.stats.unknownVoxels > 0,
            "GPU stats buckets present.");
    std::cout << "  gpu: surface " << gpu.stats.surfaceVoxels << ", free " << gpu.stats.freeVoxels
              << ", unknown " << gpu.stats.unknownVoxels << ", samples "
              << gpu.stats.integratedSamples << ", peak "
              << gpu.stats.peakOwnedBytes / (1024.0 * 1024.0) << " MiB, " << gpu.stats.seconds
              << " s (cpu " << cpu.stats.seconds << " s)\n";
}

// Thin rod: the GPU fusion must keep the rod integrated (not averaged away).
void testParityRod(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const double radius = 1.5 * 0.02;
    const auto map0 = rodDepthMap(cam0, 0.0, 2.0, radius);
    const auto map1 = rodDepthMap(cam1, 0.0, 2.0, radius);
    const auto options = baseOptions();
    const std::vector<FusionView> views{fusionView(cam0, map0), fusionView(cam1, map1)};
    const FusionResult cpu = arcmesh::fuseViews(views, options);
    const GpuFusionResult gpu = arcmesh::fuseViewsGpu(context, views, gpuOptionsFrom(options));
    const auto parity = compareFusion(cpu, gpu, options);
    printParity("rod fusion parity", parity);
    require(parity.coordMismatch == 0, "Coords match.");
    require(static_cast<double>(parity.tsdfMismatch) < 0.005 * parity.voxels,
            "Rod tsdf mismatches under 0.5%.");

    // Rod center voxel on the GPU side: find voxel (0,0,100) in the flat list.
    bool found = false;
    for (std::size_t i = 0; i < gpu.stats.totalVoxels; ++i) {
        if (gpu.coords[i * 3] == 0 && gpu.coords[i * 3 + 1] == 0 && gpu.coords[i * 3 + 2] == 100) {
            found = true;
            require(gpu.weight[i] > 1.0f,
                    "GPU rod center integrated by both views, W=" + std::to_string(gpu.weight[i]));
            require(gpu.tsdf[i] < 0.0f, "GPU rod center negative tsdf.");
        }
    }
    require(found, "Rod center voxel present on GPU.");
    std::cout << "  rod: center integrated on GPU, parity ok\n";
}

// GPU determinism and tile-shape bit-exactness.
void testDeterminismAndTiles(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto map0 = analyticDepthMap(cam0, surfaces);
    const auto map1 = analyticDepthMap(cam1, surfaces);
    const std::vector<FusionView> views{fusionView(cam0, map0), fusionView(cam1, map1)};
    auto options = gpuOptionsFrom(baseOptions());
    const GpuFusionResult a = arcmesh::fuseViewsGpu(context, views, options);
    const GpuFusionResult b = arcmesh::fuseViewsGpu(context, views, options);
    require(a.tsdf == b.tsdf && a.weight == b.weight && a.freeCount == b.freeCount &&
                a.coords == b.coords,
            "GPU fusion must be bit-deterministic.");
    auto wide = options;
    wide.pacing = LaunchPacing{std::chrono::milliseconds(1000), 1, 1};
    const GpuFusionResult c = arcmesh::fuseViewsGpu(context, views, wide);
    require(a.tsdf == c.tsdf && a.weight == c.weight && a.freeCount == c.freeCount,
            "Launch split must not change results (bit-identical).");
    std::cout << "  deterministic + launch-split bit-exact over " << a.stats.totalVoxels << " voxels\n";
}

// Bit-level difference between two fused results, over exactly the fields the
// determinism guarantee covers, compared as bits rather than with ==: a value
// that is identical in both runs has to compare equal even when it is a NaN,
// and a differing zero sign is still a difference.
struct SplitDiff {
    std::size_t sizeMismatch = 0;
    std::size_t coordMismatch = 0;
    std::size_t tsdfMismatch = 0;
    std::size_t weightMismatch = 0;
    std::size_t freeMismatch = 0;
    double maxTsdfDiff = 0.0;
    double maxWeightDiff = 0.0;
};

[[nodiscard]] std::uint32_t bitsOf(float value)
{
    return std::bit_cast<std::uint32_t>(value);
}

[[nodiscard]] SplitDiff diffSplits(const GpuFusionResult& left, const GpuFusionResult& right)
{
    SplitDiff diff;
    if (left.coords.size() != right.coords.size() || left.tsdf.size() != right.tsdf.size() ||
        left.weight.size() != right.weight.size() ||
        left.freeCount.size() != right.freeCount.size()) {
        diff.sizeMismatch = 1;
        return diff;
    }
    for (std::size_t i = 0; i < left.coords.size(); ++i) {
        if (left.coords[i] != right.coords[i]) {
            ++diff.coordMismatch;
        }
    }
    for (std::size_t i = 0; i < left.tsdf.size(); ++i) {
        if (bitsOf(left.tsdf[i]) != bitsOf(right.tsdf[i])) {
            ++diff.tsdfMismatch;
            diff.maxTsdfDiff = std::max(diff.maxTsdfDiff,
                                        std::fabs(static_cast<double>(left.tsdf[i]) -
                                                  static_cast<double>(right.tsdf[i])));
        }
        if (bitsOf(left.weight[i]) != bitsOf(right.weight[i])) {
            ++diff.weightMismatch;
            diff.maxWeightDiff = std::max(diff.maxWeightDiff,
                                          std::fabs(static_cast<double>(left.weight[i]) -
                                                    static_cast<double>(right.weight[i])));
        }
        if (left.freeCount[i] != right.freeCount[i]) {
            ++diff.freeMismatch;
        }
    }
    return diff;
}

void printSplitDiff(std::string_view leftName, std::string_view rightName, const SplitDiff& diff)
{
    std::cout << "  " << leftName << " vs " << rightName << ':';
    if (diff.sizeMismatch != 0) {
        std::cout << " result sizes differ";
    } else {
        std::cout << " tsdf mismatch " << diff.tsdfMismatch << " (max " << diff.maxTsdfDiff
                  << "), weight mismatch " << diff.weightMismatch << " (max " << diff.maxWeightDiff
                  << "), freeCount mismatch " << diff.freeMismatch << ", coord mismatch "
                  << diff.coordMismatch;
    }
    std::cout << '\n' << std::flush;
}

// The bit-determinism guarantee must not depend on where the launch split
// falls. Three splits of the same input that differ in launch count and in
// boundary alignment: a 1 ms target with minimumSlice 1 and maximumSlices
// 1000000 (slices grow from a single voxel), a 1000 ms target with a slice
// budget of one (a single dispatch for the whole job), and the default pacing.
// A pass that accumulated across launches, reused a buffer between launches
// without clearing it, or summed on the host in launch order would disagree
// here. Comparing two calls under the same pacing cannot catch that: the pacer
// reproduces the same split twice, which is why the guarantee held in isolation
// and broke inside the GPU label.
void testLaunchSplitDeterminism(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto map0 = analyticDepthMap(cam0, surfaces);
    const auto map1 = analyticDepthMap(cam1, surfaces);
    const std::vector<FusionView> views{fusionView(cam0, map0), fusionView(cam1, map1)};
    const GpuFusionOptions defaults;

    struct Split {
        std::string_view name;
        LaunchPacing pacing;
    };
    // A slice budget of one is what makes the 1000 ms entry a single dispatch:
    // the slice floor is the larger of minimumSlice and total / maximumSlices.
    const Split splits[] = {
        {"1 ms target, floor 1 voxel", LaunchPacing{std::chrono::milliseconds(1), 1, 1000000}},
        {"1000 ms target, one slice", LaunchPacing{std::chrono::milliseconds(1000), 1, 1}},
        {"default pacing", defaults.pacing},
    };
    constexpr std::size_t splitCount = sizeof(splits) / sizeof(splits[0]);

    std::vector<GpuFusionResult> results;
    results.reserve(splitCount);
    std::vector<std::size_t> recorded;
    recorded.reserve(splitCount);
    for (const auto& split : splits) {
        auto options = gpuOptionsFrom(baseOptions());
        options.pacing = split.pacing;
        // Pacing counters are cumulative per context and count drained batches,
        // so clear them: the printed number then belongs to this call alone.
        context.resetPacingStats();
        results.push_back(arcmesh::fuseViewsGpu(context, views, options));
        const auto stats = context.pacingStats();
        recorded.push_back(stats.launches);
        std::cout << "  " << split.name << ": " << stats.launches << " recorded launches, "
                  << results.back().stats.totalVoxels << " voxels, "
                  << results.back().stats.seconds << " s\n"
                  << std::flush;
    }

    const std::size_t voxels = results.front().stats.totalVoxels;
    require(voxels > 0, "Split comparison needs a non-empty voxel set.");
    // Guard the guard: the three pacings have to produce different splits, or a
    // green run would prove nothing about split independence.
    require(recorded[1] == 1, "The 1000 ms pacing must come out as one launch.");
    require(recorded[0] > recorded[1],
            "The 1 ms pacing must produce a larger launch count than one launch.");

    bool identical = true;
    for (std::size_t a = 0; a < splitCount; ++a) {
        for (std::size_t b = a + 1; b < splitCount; ++b) {
            require(results[a].stats.totalVoxels == results[b].stats.totalVoxels,
                    "The launch split must not change the allocated voxel set.");
            const SplitDiff diff = diffSplits(results[a], results[b]);
            printSplitDiff(splits[a].name, splits[b].name, diff);
            identical = identical && diff.sizeMismatch == 0 && diff.coordMismatch == 0 &&
                        diff.tsdfMismatch == 0 && diff.weightMismatch == 0 &&
                        diff.freeMismatch == 0;
        }
    }
    // coords are compared too: equal coords mean the split did not change the
    // block set or the key-sorted order the flat list is built in.
    require(identical,
            "tsdf, weight, freeCount and coords must be bit-identical across launch splits.");
    std::cout << "  bit-identical over " << voxels << " voxels across " << splitCount << " splits\n";
}

// Higher-resolution memory bound: 640x480 views, voxelSize 0.01.
void testHighResMemory(DeviceContext& context)
{
    const std::uint32_t width = 640;
    const std::uint32_t height = 480;
    const Camera cam0 = testCamera(0, 0.0, 0.0, width, height, 520.0, 320.0, 240.0);
    const Camera cam1 = testCamera(1, 0.4, 0.0, width, height, 520.0, 320.0, 240.0);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto map0 = analyticDepthMap(cam0, surfaces);
    const auto map1 = analyticDepthMap(cam1, surfaces);
    const std::vector<FusionView> views{fusionView(cam0, map0), fusionView(cam1, map1)};
    auto options = gpuOptionsFrom(baseOptions(0.01));
    const GpuFusionResult gpu = arcmesh::fuseViewsGpu(context, views, options);
    std::cout << "  high-res 640x480 voxel 0.01: blocks " << gpu.stats.activeBlocks
              << ", voxels " << gpu.stats.totalVoxels << ", integrated "
              << gpu.stats.integratedVoxels << ", peak "
              << gpu.stats.peakOwnedBytes / (1024.0 * 1024.0) << " MiB, " << gpu.stats.seconds
              << " s\n"
              << std::flush;
    require(gpu.stats.totalVoxels > 500000, "Substantial voxel count.");
    require(gpu.stats.integratedVoxels > 10000, "Surface integrated.");
    require(gpu.stats.peakOwnedBytes < 256ULL * 1024 * 1024,
            "Peak owned device memory under 256 MiB (sparse flat volume).");
}

// Validation and no-leak.
void testInvalidInputs(DeviceContext& context)
{
    const Camera cam0 = testCamera(0, 0.0);
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, 2.0}};
    const auto map0 = analyticDepthMap(cam0, surfaces);
    auto options = gpuOptionsFrom(baseOptions());
    const std::vector<FusionView> views{fusionView(cam0, map0)};

    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::fuseViewsGpu(context, {}, options); }, "Empty views must throw.");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::fuseViewsGpu(context, {{cam0, nullptr, nullptr}}, options); },
        "Null depth map must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.voxelSize = -1.0;
            (void)arcmesh::fuseViewsGpu(context, views, bad);
        },
        "Negative voxelSize must throw.");
    expectThrow<std::invalid_argument>(
        [&] {
            auto bad = options;
            bad.pacing.maximumSlices = 0;
            (void)arcmesh::fuseViewsGpu(context, views, bad);
        },
        "Zero slice budget must throw.");

    const auto before = context.memoryStats().ownedBytes;
    (void)arcmesh::fuseViewsGpu(context, views, options);
    require(context.memoryStats().ownedBytes == before, "No device memory may leak.");
    std::cout << "  validation + no-leak ok\n";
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
        run("plane fusion parity", [&] { testParityPlane(context); });
        run("rod fusion parity", [&] { testParityRod(context); });
        run("determinism and tiles", [&] { testDeterminismAndTiles(context); });
        run("launch split determinism", [&] { testLaunchSplitDeterminism(context); });
        run("high-res memory", [&] { testHighResMemory(context); });
        run("invalid inputs and no leak", [&] { testInvalidInputs(context); });
        std::cout << "All GPU fusion tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GPU fusion test failed: " << error.what() << '\n';
        return 1;
    }
}
