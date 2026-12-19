#include "sfm/matching.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace arcmesh::sfm {

TopMatches matchTop1Cpu(const float* first, std::size_t firstCount, const float* second,
                        std::size_t secondCount, int dimension)
{
    TopMatches result;
    result.bestIndex.assign(firstCount, -1);
    result.bestScore.assign(firstCount, -2.0f);
    result.secondScore.assign(firstCount, -2.0f);
    if (firstCount == 0 || secondCount == 0) {
        return result;
    }
    for (std::size_t query = 0; query < firstCount; ++query) {
        const float* row = first + query * static_cast<std::size_t>(dimension);
        float best = -2.0f;
        float secondBest = -2.0f;
        std::int32_t bestIndex = -1;
        for (std::size_t candidate = 0; candidate < secondCount; ++candidate) {
            const float* other = second + candidate * static_cast<std::size_t>(dimension);
            float dot = 0.0f;
            for (int index = 0; index < dimension; ++index) {
                dot += row[index] * other[index];
            }
            if (dot > best) {
                secondBest = best;
                best = dot;
                bestIndex = static_cast<std::int32_t>(candidate);
            } else if (dot > secondBest) {
                secondBest = dot;
            }
        }
        result.bestIndex[query] = bestIndex;
        result.bestScore[query] = best;
        result.secondScore[query] = secondBest;
    }
    return result;
}

std::pair<TopMatches, TopMatches> matchTop1CpuBoth(const float* first, std::size_t firstCount,
                                                   const float* second, std::size_t secondCount,
                                                   int dimension)
{
    TopMatches forward;
    TopMatches backward;
    forward.bestIndex.assign(firstCount, -1);
    forward.bestScore.assign(firstCount, -2.0f);
    forward.secondScore.assign(firstCount, -2.0f);
    backward.bestIndex.assign(secondCount, -1);
    backward.bestScore.assign(secondCount, -2.0f);
    backward.secondScore.assign(secondCount, -2.0f);
    if (firstCount == 0 || secondCount == 0) {
        return {std::move(forward), std::move(backward)};
    }
    const std::size_t dim = static_cast<std::size_t>(dimension);
    for (std::size_t query = 0; query < firstCount; ++query) {
        const float* row = first + query * dim;
        float best = -2.0f;
        float secondBest = -2.0f;
        std::int32_t bestIndex = -1;
        for (std::size_t candidate = 0; candidate < secondCount; ++candidate) {
            const float* other = second + candidate * dim;
            float dot = 0.0f;
            for (int index = 0; index < dimension; ++index) {
                dot += row[index] * other[index];
            }
            if (dot > best) {
                secondBest = best;
                best = dot;
                bestIndex = static_cast<std::int32_t>(candidate);
            } else if (dot > secondBest) {
                secondBest = dot;
            }
            float& backwardBest = backward.bestScore[candidate];
            if (dot > backwardBest) {
                backward.secondScore[candidate] = backwardBest;
                backwardBest = dot;
                backward.bestIndex[candidate] = static_cast<std::int32_t>(query);
            } else if (dot > backward.secondScore[candidate]) {
                backward.secondScore[candidate] = dot;
            }
        }
        forward.bestIndex[query] = bestIndex;
        forward.bestScore[query] = best;
        forward.secondScore[query] = secondBest;
    }
    return {std::move(forward), std::move(backward)};
}

std::vector<std::pair<std::uint32_t, std::uint32_t>> filterMatches(
    const TopMatches& forward, const TopMatches& backward, std::size_t firstCount,
    std::size_t secondCount, const MatchOptions& options)
{
    if (!(options.ratioThreshold > 0.0f && options.ratioThreshold <= 1.0f)) {
        throw std::invalid_argument("filterMatches: ratioThreshold must be in (0, 1], got " +
                                    std::to_string(options.ratioThreshold));
    }
    std::vector<std::pair<std::uint32_t, std::uint32_t>> matches;
    const std::size_t count = std::min(forward.bestIndex.size(), firstCount);
    const float ratioSquared = options.ratioThreshold * options.ratioThreshold;
    for (std::size_t query = 0; query < count; ++query) {
        const std::int32_t candidate = forward.bestIndex[query];
        if (candidate < 0) {
            continue;
        }
        // Lowe ratio on squared Euclidean distance of the L2-normalized descriptors:
        // d^2 = 2 - 2*dot, so the best is accepted iff d_best^2 < ratio^2 * d_second^2.
        // Comparing raw dots (best > ratio * second) would accept equal positive scores;
        // the distance form rejects any ambiguity, including best == second. The clamp
        // keeps rounding (dot slightly above 1) from producing a negative d^2. With a
        // single candidate there is no second neighbor, so the ratio test is vacuous and
        // the mutual-best check below decides.
        if (secondCount > 1) {
            const float best = forward.bestScore[query];
            const float second = forward.secondScore[query];
            const float bestDistanceSquared = std::max(0.0f, 2.0f - 2.0f * best);
            const float secondDistanceSquared = std::max(0.0f, 2.0f - 2.0f * second);
            if (!(bestDistanceSquared < ratioSquared * secondDistanceSquared)) {
                continue;
            }
        }
        // Mutual best (unless disabled): the candidate's own best match in the other image
        // is this query.
        const std::size_t other = static_cast<std::size_t>(candidate);
        if (options.requireMutualBest) {
            if (other >= backward.bestIndex.size()) {
                continue;
            }
            if (backward.bestIndex[other] != static_cast<std::int32_t>(query)) {
                continue;
            }
        }
        (void)firstCount;
        matches.push_back({static_cast<std::uint32_t>(query), static_cast<std::uint32_t>(other)});
    }
    return matches;
}

std::vector<std::pair<std::uint32_t, std::uint32_t>> matchImagePair(
    DeviceContext* context, const ImageFeatures& first, const ImageFeatures& second,
    const MatchOptions& options)
{
    const std::size_t firstCount = first.keypoints.size();
    const std::size_t secondCount = second.keypoints.size();
    if (firstCount == 0 || secondCount == 0) {
        return {};
    }
    if (static_cast<int>(first.descriptors.size()) != static_cast<int>(firstCount) * options.descriptorDimension ||
        static_cast<int>(second.descriptors.size()) != static_cast<int>(secondCount) * options.descriptorDimension) {
        throw std::invalid_argument("matchImagePair: descriptor array does not match the keypoint count");
    }
    TopMatches forward;
    TopMatches backward;
    if (context != nullptr) {
        auto [gpuForward, gpuBackward] = arcmesh::matchTop1GpuBoth(
            *context, first.descriptors.data(), firstCount, second.descriptors.data(), secondCount,
            options.descriptorDimension);
        forward = toTopMatches(std::move(gpuForward));
        backward = toTopMatches(std::move(gpuBackward));
    } else {
        auto [cpuForward, cpuBackward] = matchTop1CpuBoth(
            first.descriptors.data(), firstCount, second.descriptors.data(), secondCount,
            options.descriptorDimension);
        forward = std::move(cpuForward);
        backward = std::move(cpuBackward);
    }
    return filterMatches(forward, backward, firstCount, secondCount, options);
}

std::pair<std::vector<std::pair<std::uint32_t, std::uint32_t>>,
          std::vector<std::pair<std::uint32_t, std::uint32_t>>>
matchImagePairBoth(DeviceContext* context, const ImageFeatures& first, const ImageFeatures& second,
                   const MatchOptions& options, const MatchOptions& wideOptions)
{
    const std::size_t firstCount = first.keypoints.size();
    const std::size_t secondCount = second.keypoints.size();
    if (firstCount == 0 || secondCount == 0) {
        return {};
    }
    if (static_cast<int>(first.descriptors.size()) != static_cast<int>(firstCount) * options.descriptorDimension ||
        static_cast<int>(second.descriptors.size()) != static_cast<int>(secondCount) * options.descriptorDimension) {
        throw std::invalid_argument("matchImagePairBoth: descriptor array does not match the keypoint count");
    }
    TopMatches forward;
    TopMatches backward;
    if (context != nullptr) {
        auto [gpuForward, gpuBackward] = arcmesh::matchTop1GpuBoth(
            *context, first.descriptors.data(), firstCount, second.descriptors.data(), secondCount,
            options.descriptorDimension);
        forward = toTopMatches(std::move(gpuForward));
        backward = toTopMatches(std::move(gpuBackward));
    } else {
        auto [cpuForward, cpuBackward] = matchTop1CpuBoth(
            first.descriptors.data(), firstCount, second.descriptors.data(), secondCount,
            options.descriptorDimension);
        forward = std::move(cpuForward);
        backward = std::move(cpuBackward);
    }
    return {filterMatches(forward, backward, firstCount, secondCount, options),
            filterMatches(forward, backward, firstCount, secondCount, wideOptions)};
}

} // namespace arcmesh::sfm
