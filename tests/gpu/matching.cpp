// A770 descriptor matching parity: the same top-1/top-2 sweep as the CPU reference, on
// random L2-normalized descriptors with planted correspondences, plus contract
// rejections and bounded workspace reuse. FP32 only.

#include "gpu/matching.h"
#include "gpu/runtime.h"
#include "sfm/matching.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::DeviceContext;
using arcmesh::GpuTopMatches;
using arcmesh::sfm::MatchOptions;
using arcmesh::sfm::TopMatches;
using arcmesh::sfm::filterMatches;
using arcmesh::sfm::matchTop1Cpu;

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

constexpr int kDimension = 128;

std::vector<float> randomDescriptors(std::size_t count, std::uint32_t seed, bool normalize)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::vector<float> descriptors(count * kDimension);
    for (float& value : descriptors) {
        value = unit(rng);
    }
    if (normalize) {
        for (std::size_t row = 0; row < count; ++row) {
            float norm = 0.0f;
            for (int index = 0; index < kDimension; ++index) {
                const float value = descriptors[row * kDimension + index];
                norm += value * value;
            }
            norm = std::sqrt(norm);
            for (int index = 0; index < kDimension; ++index) {
                descriptors[row * kDimension + index] /= norm;
            }
        }
    }
    return descriptors;
}

void testGpuMatchesCpu(DeviceContext& context)
{
    const std::size_t count = 4096;
    std::vector<float> first = randomDescriptors(count, 1234u, true);
    std::vector<float> second = randomDescriptors(count, 5678u, true);
    // Plant 150 correspondences as noisy copies.
    std::mt19937 rng(999u);
    std::uniform_real_distribution<float> noise(-0.02f, 0.02f);
    for (std::size_t row = 0; row < 150; ++row) {
        for (int index = 0; index < kDimension; ++index) {
            second[row * kDimension + index] = first[row * kDimension + index] + noise(rng);
        }
        float norm = 0.0f;
        for (int index = 0; index < kDimension; ++index) {
            const float value = second[row * kDimension + index];
            norm += value * value;
        }
        norm = std::sqrt(norm);
        for (int index = 0; index < kDimension; ++index) {
            second[row * kDimension + index] /= norm;
        }
    }
    const auto [gpu, gpuBackward] =
        arcmesh::matchTop1GpuBoth(context, first.data(), count, second.data(), count, kDimension);
    const TopMatches cpu = matchTop1Cpu(first.data(), count, second.data(), count, kDimension);
    require(gpu.bestIndex.size() == count, "one result per query");
    std::size_t sameIndex = 0;
    float worstScore = 0.0f;
    for (std::size_t query = 0; query < count; ++query) {
        if (gpu.bestIndex[query] == cpu.bestIndex[query]) {
            ++sameIndex;
        }
        worstScore = std::max(worstScore, std::fabs(gpu.bestScore[query] - cpu.bestScore[query]));
        worstScore = std::max(worstScore,
                              std::fabs(gpu.secondScore[query] - cpu.secondScore[query]));
    }
    // FP32 dot products over 128 terms in a different order: the scores agree to a few
    // ulps and the argmax agrees except for near-ties, which the ratio test discards.
    require(worstScore < 1e-5f, "top scores agree, worst difference " + std::to_string(worstScore));
    require(sameIndex >= count * 99 / 100,
            "the argmax agrees on all but near-ties, agreed " + std::to_string(sameIndex) + "/" +
                std::to_string(count));

    // The full ratio + mutual filter must give the same match set from either sweep.
    const TopMatches cpuBackward = matchTop1Cpu(second.data(), count, first.data(), count, kDimension);
    MatchOptions options;
    options.ratioThreshold = 0.9f;
    const auto gpuMatches = filterMatches(
        {std::vector<std::int32_t>(gpu.bestIndex.begin(), gpu.bestIndex.end()), gpu.bestScore,
         gpu.secondScore},
        {std::vector<std::int32_t>(gpuBackward.bestIndex.begin(), gpuBackward.bestIndex.end()),
         gpuBackward.bestScore, gpuBackward.secondScore},
        count, count, options);
    const auto cpuMatches =
        filterMatches(cpu, cpuBackward, count, count, options);
    require(gpuMatches == cpuMatches, "bidirectional filtered matches agree exactly");
    require(!gpuMatches.empty(), "the pair has matches");
    std::size_t planted = 0;
    for (const auto& match : gpuMatches) {
        if (match.first == match.second && match.first < 150) {
            ++planted;
        }
    }
    require(planted >= 120, "planted correspondences recovered on the A770, got " +
                               std::to_string(planted) + " of " + std::to_string(gpuMatches.size()));
    const auto bytes = context.memoryStats().ownedBytes;
    require(bytes >= 2 * count * kDimension * sizeof(float), "workspace holds both matrices");
    require(bytes < 2 * count * kDimension * sizeof(float) + count * 32,
            "workspace memory stays linear in descriptor size");
    const auto small = arcmesh::matchTop1Gpu(context, first.data(), 3, second.data(), 5, kDimension);
    const auto smallCpu = matchTop1Cpu(first.data(), 3, second.data(), 5, kDimension);
    require(small.bestIndex == smallCpu.bestIndex, "odd-sized call reuses the workspace");
    require(context.memoryStats().ownedBytes == bytes, "smaller calls do not grow the workspace");
    std::cout << "  gpu-vs-cpu: argmax agreed " << sameIndex << "/" << count
              << ", worst score diff " << worstScore << ", matches " << gpuMatches.size()
              << " (" << planted << " planted), cpu matches " << cpuMatches.size() << '\n';
}

void testParityAbovePilotCap(DeviceContext& context)
{
    // The real DTU views carry 8,000-8,001 SIFT descriptors: parity at 8001 x 128 through
    // the paced sliced path (no truncation, no full score matrix).
    constexpr int kDimension = 128;
    const std::size_t count = 8001;
    auto first = randomDescriptors(count, 991u, true);
    auto second = randomDescriptors(count, 992u, true);
    const GpuTopMatches gpu = arcmesh::matchTop1Gpu(context, first.data(), count, second.data(),
                                                    count, kDimension);
    const TopMatches cpu = matchTop1Cpu(first.data(), count, second.data(), count, kDimension);
    require(gpu.bestIndex.size() == count, "8001-row result size");
    std::size_t indexMismatches = 0;
    float maxScoreDiff = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
        if (gpu.bestIndex[i] != cpu.bestIndex[i]) {
            ++indexMismatches;
        }
        maxScoreDiff = std::max(maxScoreDiff, std::fabs(gpu.bestScore[i] - cpu.bestScore[i]));
        maxScoreDiff =
            std::max(maxScoreDiff, std::fabs(gpu.secondScore[i] - cpu.secondScore[i]));
    }
    std::cout << "PASS 8001x128 parity (index mismatches " << indexMismatches
              << ", max score diff " << maxScoreDiff << ")\n";
    require(indexMismatches == 0, "8001-row indices match CPU exactly");
    require(maxScoreDiff <= 1e-5f, "8001-row scores match CPU within 1e-5");
}

void testRejections(DeviceContext& context)
{
    const auto bytes = context.memoryStats().ownedBytes;
    const std::size_t count = 8;
    std::vector<float> descriptors = randomDescriptors(count, 3u, true);
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::matchTop1Gpu(context, descriptors.data(), 0, descriptors.data(), count, kDimension); },
        "zero queries refused");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::matchTop1Gpu(context, descriptors.data(),
                                        static_cast<std::size_t>(arcmesh::kMaxMatchDescriptors) + 1,
                                        descriptors.data(), count, kDimension);
        },
        "too many queries refused");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::matchTop1Gpu(context, descriptors.data(), count, descriptors.data(), count, 0); },
        "zero dimension refused");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::matchTop1Gpu(context, descriptors.data(), count, descriptors.data(), count,
                                        arcmesh::kMaxMatchDimension + 1);
        },
        "too large a dimension refused");
    std::vector<float> poisoned = descriptors;
    poisoned[5] = std::numeric_limits<float>::quiet_NaN();
    expectThrow<std::domain_error>(
        [&] { (void)arcmesh::matchTop1Gpu(context, poisoned.data(), count, descriptors.data(), count, kDimension); },
        "a non-finite descriptor refused");
    require(context.memoryStats().ownedBytes == bytes, "a refused call does not grow the workspace");
}

// Failure seam without a real device loss: the first copy is submitted, the second
// submit is prevented by a host-side throw, and the cleanup
// must drain the first copy with a non-throwing wait before rethrowing. Afterwards the
// queue must still be fully usable - proven by running a small exact-parity match.
void testUploadFailureDrains(DeviceContext& context)
{
    const std::size_t count = 64;
    std::vector<float> first = randomDescriptors(count, 41u, true);
    std::vector<float> second = randomDescriptors(count, 42u, true);
    auto& rows = context.matchWorkspaceRows(count * kDimension);
    auto& cands = context.matchWorkspaceCandidates(count * kDimension);
    bool threw = false;
    try {
        arcmesh::detail::uploadMatchDescriptors(context, first.data(), count * kDimension, rows,
                                                second.data(), count * kDimension, cands,
                                                /*failSecondSubmit=*/true);
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, "injected second-submit failure must propagate");
    // The first copy must have been drained before the rethrow: read the rows workspace
    // back on the same context and require it to hold exactly the uploaded `first`.
    std::vector<float> readBack(count * kDimension, 0.0f);
    context.wait(context.submit(
        [&](sycl::handler& command, const float* rowsIn) {
            command.copy(rowsIn, readBack.data(), count * kDimension);
        },
        rows));
    require(readBack == first, "first upload drained before the failure propagated");
    // The queue is still fully usable: an exact-parity match on the same context.
    const arcmesh::GpuTopMatches gpu =
        arcmesh::matchTop1Gpu(context, first.data(), count, second.data(), count, kDimension);
    const TopMatches cpu = matchTop1Cpu(first.data(), count, second.data(), count, kDimension);
    for (std::size_t i = 0; i < count; ++i) {
        require(gpu.bestIndex[i] == cpu.bestIndex[i], "queue usable after drained upload failure");
    }
    std::cout << "PASS upload failure drains submitted copies\n";
}

} // namespace

int main()
{
    try {
        const auto discovery = arcmesh::discoverArcDevices();
        if (!discovery.selected || discovery.ambiguous) {
            throw std::runtime_error("GPU matching tests require the selected Arc A770.");
        }
        DeviceContext context(discovery.selected->device);
        std::cout << "Device: " << discovery.devices[discovery.selected->index].name << '\n';
        testGpuMatchesCpu(context);
        testParityAbovePilotCap(context);
        std::cout << "PASS A770 matching parity\n";
        testRejections(context);
        std::cout << "PASS matching contract rejections\n";
        testUploadFailureDrains(context);
        std::cout << "All GPU matching tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GPU matching test failed: " << error.what() << '\n';
        return 1;
    }
}
