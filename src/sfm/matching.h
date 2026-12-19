#pragma once

// Descriptor matching for the native aligner. The heavy part - the (nA x nB) dot
// product sweep over 128-dimensional descriptors - runs on the A770 through
// gpu/matching.h; this header holds the CPU reference, the ratio/mutual test that both
// paths share, and the pair candidate selection. For the W1 slice the candidate graph
// is exhaustive (small object captures), with an explicit refusal above the cap.

#include "gpu/matching.h"
#include "gpu/runtime.h"
#include "sfm/model.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace arcmesh::sfm {

struct MatchOptions {
    float ratioThreshold = 0.8f; // Lowe ratio on squared distance of L2-normalized descriptors:
                                 // accept iff d_best^2 < ratio^2 * d_second^2 with d^2 = 2 - 2*dot.
    // When false, the mutual-best check is skipped and every forward ratio-passing match is
    // kept (COLMAP-style candidate generation); geometric verification downstream is the
    // outlier filter. Default true keeps the stricter mutual-best set used by the tests.
    bool requireMutualBest = true;
    int descriptorDimension = 128;
    int maximumExhaustiveImages = 64; // Above this the pair graph needs retrieval, not all pairs.
};

// Top-1 and top-2 cosine scores of every descriptor of `first` against all of `second`.
// `first`/`second` are row-major (count, dimension) L2-normalized float arrays. The CPU
// reference below is the same sweep in the same order; the A770 version is
// arcmesh::matchTop1Gpu (gpu/matching.h) with the same caps and contract.
struct TopMatches {
    std::vector<std::int32_t> bestIndex; // -1 when `second` is empty.
    std::vector<float> bestScore;
    std::vector<float> secondScore;
};

[[nodiscard]] TopMatches matchTop1Cpu(const float* first, std::size_t firstCount,
                                      const float* second, std::size_t secondCount,
                                      int dimension);

// Both directions in one descriptor sweep. Bit-identical to calling matchTop1Cpu(first,
// second) and matchTop1Cpu(second, first): every dot product is evaluated with the same
// summation order, the forward lists see candidates in increasing second-index order and
// the backward lists see candidates in increasing first-index order, so best/second and
// first-maximum tie-breaking match the two-call reference exactly.
[[nodiscard]] std::pair<TopMatches, TopMatches> matchTop1CpuBoth(const float* first,
                                                                  std::size_t firstCount,
                                                                  const float* second,
                                                                  std::size_t secondCount,
                                                                  int dimension);

// Converts the A770 result to the shared shape so both paths feed one filter.
[[nodiscard]] inline TopMatches toTopMatches(const arcmesh::GpuTopMatches& gpu)
{
    TopMatches result;
    result.bestIndex = gpu.bestIndex;
    result.bestScore = gpu.bestScore;
    result.secondScore = gpu.secondScore;
    return result;
}

// Ratio test plus mutual-best check on the two top-match lists. Returns the surviving
// index pairs into the two descriptor arrays.
[[nodiscard]] std::vector<std::pair<std::uint32_t, std::uint32_t>> filterMatches(
    const TopMatches& forward, const TopMatches& backward, std::size_t firstCount,
    std::size_t secondCount, const MatchOptions& options);

// Matches one image pair, on the A770 when a context is given and on the CPU otherwise.
[[nodiscard]] std::vector<std::pair<std::uint32_t, std::uint32_t>> matchImagePair(
    DeviceContext* context, const ImageFeatures& first, const ImageFeatures& second,
    const MatchOptions& options);

// One descriptor sweep, two filters: `wideOptions` must differ from `options` only in
// requireMutualBest (the usual ratio-only retry set). The top-1/top-2 lists are identical
// for both filters, so on the GPU the pair is swept once instead of twice; results are
// bit-identical to calling matchImagePair with each option set.
[[nodiscard]] std::pair<std::vector<std::pair<std::uint32_t, std::uint32_t>>,
                        std::vector<std::pair<std::uint32_t, std::uint32_t>>>
matchImagePairBoth(DeviceContext* context, const ImageFeatures& first, const ImageFeatures& second,
                   const MatchOptions& options, const MatchOptions& wideOptions);

} // namespace arcmesh::sfm
