#include "geometry/depth_consensus.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace arcmesh {
namespace {

constexpr std::size_t kMaxCandidateSlots = 12;

void addCandidate(std::array<double, kMaxCandidateSlots>& candidates, std::uint8_t& count,
                  double depth, double bin, std::uint32_t limit)
{
    for (std::uint8_t index = 0; index < count; ++index) {
        if (std::fabs(candidates[index] - depth) <= bin) {
            return;
        }
    }
    if (count < limit) {
        candidates[count++] = depth;
        return;
    }
    // Keep the frontmost distinct hypotheses: replace the farthest slot if this one
    // is nearer. The vote test below still decides whether any of them is a surface.
    std::uint8_t farthest = 0;
    for (std::uint8_t index = 1; index < count; ++index) {
        if (candidates[index] > candidates[farthest]) {
            farthest = index;
        }
    }
    if (depth < candidates[farthest]) {
        candidates[farthest] = depth;
    }
}

} // namespace

std::vector<std::vector<SweepPixel>> consensusDepthMaps(
    const std::vector<ConsensusView>& views, const ConsensusOptions& options,
    ConsensusStats& stats)
{
    stats = {};
    const auto start = std::chrono::steady_clock::now();
    if (views.empty()) {
        return {};
    }
    if (!(options.voxelSize > 0.0)) {
        throw std::invalid_argument("consensus needs a positive voxel size");
    }
    if (options.minAgree == 0) {
        throw std::invalid_argument("consensus needs minAgree >= 1");
    }
    const double tolerance = options.toleranceVoxels * options.voxelSize;
    const double bin = std::max(1e-12, options.candidateBinVoxels * options.voxelSize);
    const std::uint32_t limit =
        std::clamp(options.maxCandidates, 1u, static_cast<std::uint32_t>(kMaxCandidateSlots));

    std::vector<std::vector<SweepPixel>> output;
    output.reserve(views.size());
    for (const ConsensusView& view : views) {
        output.emplace_back(view.count);
        stats.pixels += view.count;
        for (std::size_t index = 0; index < view.count; ++index) {
            if (view.pixels[index].valid) {
                ++stats.inputValid;
            }
        }
    }

    for (std::size_t referenceIndex = 0; referenceIndex < views.size(); ++referenceIndex) {
        const ConsensusView& reference = views[referenceIndex];
        const std::uint32_t width = reference.camera.width;
        const std::uint32_t height = reference.camera.height;
        if (reference.pixels == nullptr ||
            reference.count != static_cast<std::size_t>(width) * height) {
            throw std::invalid_argument("consensus view does not cover its camera grid");
        }
        std::vector<std::array<double, kMaxCandidateSlots>> candidates(reference.count);
        std::vector<std::uint8_t> candidateCount(reference.count, 0);

        for (std::size_t index = 0; index < reference.count; ++index) {
            const SweepPixel& pixel = reference.pixels[index];
            if (pixel.valid && pixel.depth > 0.0) {
                addCandidate(candidates[index], candidateCount[index], pixel.depth, bin, limit);
            }
        }

        // Forward-splat every other view's surface points into this reference grid.
        for (std::size_t otherIndex = 0; otherIndex < views.size(); ++otherIndex) {
            if (otherIndex == referenceIndex) {
                continue;
            }
            const ConsensusView& other = views[otherIndex];
            if (other.pixels == nullptr ||
                other.count != static_cast<std::size_t>(other.camera.width) * other.camera.height) {
                continue;
            }
            for (std::size_t index = 0; index < other.count; ++index) {
                const SweepPixel& pixel = other.pixels[index];
                if (!pixel.valid || !(pixel.depth > 0.0)) {
                    continue;
                }
                const std::size_t x = index % other.camera.width;
                const std::size_t y = index / other.camera.width;
                const UnprojectedPoint point =
                    unproject(other.camera, static_cast<double>(x), static_cast<double>(y),
                              pixel.depth);
                if (!point.valid) {
                    continue;
                }
                const ProjectedPoint projected = project(reference.camera, point.world);
                if (!projected.valid || !inImage(reference.camera, projected.u, projected.v)) {
                    continue;
                }
                const auto u = static_cast<std::size_t>(std::llround(projected.u));
                const auto v = static_cast<std::size_t>(std::llround(projected.v));
                addCandidate(candidates[v * width + u], candidateCount[v * width + u],
                             projected.depth, bin, limit);
            }
        }

        for (std::size_t index = 0; index < reference.count; ++index) {
            const std::size_t x = index % width;
            const std::size_t y = index / width;
            double bestDepth = 0.0;
            std::uint32_t bestAgree = 0;
            std::uint32_t bestFarther = 0;
            std::uint32_t bestNearer = 0;
            double bestScore = -std::numeric_limits<double>::infinity();
            for (std::uint8_t candidateIndex = 0; candidateIndex < candidateCount[index];
                 ++candidateIndex) {
                const double depth = candidates[index][candidateIndex];
                const UnprojectedPoint point =
                    unproject(reference.camera, static_cast<double>(x), static_cast<double>(y),
                              depth);
                if (!point.valid) {
                    continue;
                }
                std::uint32_t agree = 0;
                std::uint32_t farther = 0;
                std::uint32_t nearer = 0;
                for (std::size_t otherIndex = 0; otherIndex < views.size(); ++otherIndex) {
                    if (otherIndex == referenceIndex) {
                        continue;
                    }
                    const ConsensusView& other = views[otherIndex];
                    const ProjectedPoint projected = project(other.camera, point.world);
                    if (!projected.valid || !inImage(other.camera, projected.u, projected.v)) {
                        continue;
                    }
                    const auto u = static_cast<std::size_t>(std::llround(projected.u));
                    const auto v = static_cast<std::size_t>(std::llround(projected.v));
                    const SweepPixel& pixel = other.pixels[v * other.camera.width + u];
                    if (!pixel.valid || !(pixel.depth > 0.0)) {
                        continue;
                    }
                    if (std::fabs(pixel.depth - projected.depth) <= tolerance) {
                        ++agree;
                    } else if (pixel.depth > projected.depth + tolerance) {
                        ++farther;
                    } else {
                        ++nearer;
                    }
                }
                if (agree < options.minAgree || agree <= farther) {
                    continue;
                }
                const double score = static_cast<double>(agree) * 1024.0 -
                                     static_cast<double>(farther) * 8.0 -
                                     static_cast<double>(nearer);
                if (score > bestScore || (score == bestScore && depth < bestDepth)) {
                    bestScore = score;
                    bestDepth = depth;
                    bestAgree = agree;
                    bestFarther = farther;
                    bestNearer = nearer;
                }
            }

            SweepPixel& result = output[referenceIndex][index];
            const SweepPixel& input = reference.pixels[index];
            result = {};
            if (bestScore == -std::numeric_limits<double>::infinity()) {
                if (input.valid) {
                    ++stats.dropped;
                }
                continue;
            }
            result.depth = bestDepth;
            result.inverseDepth = 1.0 / bestDepth;
            result.cost = static_cast<double>(bestFarther);
            result.secondCost = static_cast<double>(bestNearer);
            result.support = bestAgree;
            result.valid = true;
            ++stats.outputValid;
            if (input.valid && input.depth > 0.0) {
                if (std::fabs(input.depth - bestDepth) <= tolerance) {
                    ++stats.kept;
                } else {
                    ++stats.replaced;
                }
            } else {
                ++stats.filled;
            }
        }
    }

    stats.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return output;
}

} // namespace arcmesh
