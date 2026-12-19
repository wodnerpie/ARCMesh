#pragma once

// A770 descriptor matching: the dot-product sweep of one image pair's descriptors.
// One work item per query descriptor keeps its top two candidates in registers, so no
// full (nA x nB) score matrix is ever materialized - for 4096 x 4096 x 128 that matrix
// would be 128 MiB per pair and is exactly what the roadmap forbids. Two dispatches per
// pair (A->B and B->A) give the mutual-best test its backward list; both are drained
// before the read-back, FP32 throughout.

#include "gpu/runtime.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace arcmesh {

// Caps for one pair's descriptors. 16384 covers the real DTU views (8,000-8,001 SIFT
// descriptors per view) without feature truncation; every kernel launch is still bounded
// by the LaunchPacer query slicing inside matchTop1Gpu/matchTop1GpuBoth (no launch grows
// with the descriptor count, and no full score matrix is ever materialized).
inline constexpr std::int64_t kMaxMatchDescriptors = 16384;
inline constexpr std::int64_t kMaxMatchDimension = 256;

struct GpuTopMatches {
    std::vector<std::int32_t> bestIndex;
    std::vector<float> bestScore;
    std::vector<float> secondScore;
};

// Top-1/top-2 of every descriptor of `first` against all descriptors of `second`.
// `first`/`second` are row-major (count, dimension) host arrays, 1..4096 rows and
// 1..256 columns, finite. Throws std::invalid_argument outside the caps and
// std::domain_error for a non-finite entry.
// Uses reusable device workspace, scalar dot products, and one packed read-back.
// Calls sharing a context's matching workspace must be serialized.
[[nodiscard]] GpuTopMatches matchTop1Gpu(DeviceContext& context, const float* first,
                                         std::size_t firstCount, const float* second,
                                         std::size_t secondCount, int dimension);

// Both directions of one image pair in a single call: each matrix is uploaded once, both
// kernels are submitted in separate command groups, and both packed outputs are read back in one
// command group. Identical semantics to calling matchTop1Gpu twice.
[[nodiscard]] std::pair<GpuTopMatches, GpuTopMatches> matchTop1GpuBoth(
    DeviceContext& context, const float* first, std::size_t firstCount, const float* second,
    std::size_t secondCount, int dimension);

namespace detail {

// Completes both borrowed descriptor uploads. On failure it waits for the recorded
// copy events before rethrowing. Exposed for the second-submit failure test.
void uploadMatchDescriptors(DeviceContext& context, const float* first, std::size_t firstElements,
                            Buffer<float>& rows, const float* second, std::size_t secondElements,
                            Buffer<float>& cands, bool failSecondSubmit = false);

} // namespace detail

} // namespace arcmesh
