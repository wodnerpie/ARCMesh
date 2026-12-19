#include "gpu/matching.h"

#include <sycl/sycl.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh {

namespace {

constexpr const char* kOperation = "matchTop1Gpu";

// Opt-in stderr trace (ARCMESH_ALIGN_TRACE=1): per-call GPU match timing/pacing.
void traceMatch(const char* what, std::size_t a, std::size_t b, double seconds,
                const LaunchPacingStats* stats = nullptr)
{
    if (std::getenv("ARCMESH_ALIGN_TRACE") == nullptr) {
        return;
    }
    std::fprintf(stderr, "[trace-gpu] %s %zu %zu %.3f", what, a, b, seconds);
    if (stats != nullptr) {
        std::fprintf(stderr, " launches=%zu longest_ms=%.3f device_ms=%.3f floor_ms=%.3f",
                     stats->launches,
                     static_cast<double>(stats->longestLaunch.count()) / 1e6,
                     static_cast<double>(stats->deviceTime.count()) / 1e6,
                     static_cast<double>(stats->launchFloor.count()) / 1e6);
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

} // namespace

namespace detail {

void uploadMatchDescriptors(DeviceContext& context, const float* first,
                            std::size_t firstElements, Buffer<float>& rows,
                            const float* second, std::size_t secondElements,
                            Buffer<float>& cands, bool failSecondSubmit)
{
    sycl::event upA;
    sycl::event upB;
    bool upAOk = false;
    bool upBOk = false;
    try {
        upA = context.submit(
            [&](sycl::handler& command, float* rowsTarget) {
                command.copy(first, rowsTarget, firstElements);
            },
            rows);
        upAOk = true;
        if (failSecondSubmit) {
            // Test seam: throw host-side after the first copy was queued but before
            // the second submit, so no device work is enqueued for upB.
            throw std::runtime_error("injected second-submit failure");
        }
        upB = context.submit(
            [&](sycl::handler& command, float* candsTarget) {
                command.copy(second, candsTarget, secondElements);
            },
            cands);
        upBOk = true;
        // A checked wait can surface cancellation while the other copy is pending.
        context.wait(upA);
        context.wait(upB);
    } catch (...) {
        // Borrowed host memory: every submitted copy must complete before the caller's
        // arrays may go away. Wait without a context checkpoint so cancellation or
        // a recorded async failure cannot skip the second event or mask the error.
        if (upAOk) {
            try {
                upA.wait();
            } catch (...) {
            }
        }
        if (upBOk) {
            try {
                upB.wait();
            } catch (...) {
            }
        }
        throw;
    }
}

} // namespace detail

namespace {

void requireDescriptors(const float* data, std::size_t count, int dimension, const char* what)
{
    if (count < 1 || count > static_cast<std::size_t>(kMaxMatchDescriptors)) {
        throw std::invalid_argument(std::string(kOperation) + ": " + what + " count must be 1.." +
                                    std::to_string(kMaxMatchDescriptors) + ", got " +
                                    std::to_string(count) + '.');
    }
    if (dimension < 1 || dimension > kMaxMatchDimension) {
        throw std::invalid_argument(std::string(kOperation) + ": dimension must be 1.." +
                                    std::to_string(kMaxMatchDimension) + ", got " +
                                    std::to_string(dimension) + '.');
    }
    const std::size_t elements = count * static_cast<std::size_t>(dimension);
    for (std::size_t index = 0; index < elements; ++index) {
        if (!std::isfinite(data[index])) {
            throw std::domain_error(std::string(kOperation) + ": non-finite " + what +
                                    " entry at element " + std::to_string(index) + '.');
        }
    }
}

// One work item per query keeps the two best scores without materializing a score matrix.
// `queryBase` offsets both the rows and the output, so each launch covers one bounded
// query slice. Candidates are unrolled by 8 with an independent accumulator each: every
// dot product still sums strictly over index 0..dim-1 in order and the best/second update
// runs in increasing candidate order, so results are bit-identical to the scalar loop
// (and to the CPU reference) while the FMA chains overlap instead of serializing.
void top1KernelNaive(sycl::handler& command, const float* rows, const float* candidates,
                     std::int32_t queryBase, std::int32_t queries, std::int32_t candidateCount,
                     std::int32_t dim, detail::PackedMatchOut* out)
{
    command.parallel_for(sycl::range<1>{static_cast<std::size_t>(queries)},
                         [=](sycl::id<1> item) {
                             const auto query = queryBase + static_cast<std::int32_t>(item[0]);
                             const float* row = rows + static_cast<std::size_t>(query) * dim;
                             float best = -2.0f;
                             float second = -2.0f;
                             std::int32_t bestIndex = -1;
                             auto consider = [&](std::int32_t candidate, float dot) {
                                 if (dot > best) {
                                     second = best;
                                     best = dot;
                                     bestIndex = candidate;
                                 } else if (dot > second) {
                                     second = dot;
                                 }
                             };
                             std::int32_t candidate = 0;
                             for (; candidate + 8 <= candidateCount; candidate += 8) {
                                 const float* c0 = candidates + static_cast<std::size_t>(candidate + 0) * dim;
                                 const float* c1 = candidates + static_cast<std::size_t>(candidate + 1) * dim;
                                 const float* c2 = candidates + static_cast<std::size_t>(candidate + 2) * dim;
                                 const float* c3 = candidates + static_cast<std::size_t>(candidate + 3) * dim;
                                 const float* c4 = candidates + static_cast<std::size_t>(candidate + 4) * dim;
                                 const float* c5 = candidates + static_cast<std::size_t>(candidate + 5) * dim;
                                 const float* c6 = candidates + static_cast<std::size_t>(candidate + 6) * dim;
                                 const float* c7 = candidates + static_cast<std::size_t>(candidate + 7) * dim;
                                 float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                                 float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
                                 for (std::int32_t index = 0; index < dim; ++index) {
                                     const float r = row[index];
                                     d0 += r * c0[index];
                                     d1 += r * c1[index];
                                     d2 += r * c2[index];
                                     d3 += r * c3[index];
                                     d4 += r * c4[index];
                                     d5 += r * c5[index];
                                     d6 += r * c6[index];
                                     d7 += r * c7[index];
                                 }
                                 consider(candidate + 0, d0);
                                 consider(candidate + 1, d1);
                                 consider(candidate + 2, d2);
                                 consider(candidate + 3, d3);
                                 consider(candidate + 4, d4);
                                 consider(candidate + 5, d5);
                                 consider(candidate + 6, d6);
                                 consider(candidate + 7, d7);
                             }
                             for (; candidate < candidateCount; ++candidate) {
                                 const float* other =
                                     candidates + static_cast<std::size_t>(candidate) * dim;
                                 float dot = 0.0f;
                                 for (std::int32_t index = 0; index < dim; ++index) {
                                     dot += row[index] * other[index];
                                 }
                                 consider(candidate, dot);
                             }
                             out[query].index = bestIndex;
                             out[query].best = best;
                             out[query].second = second;
                         });
}

// Paced, bounded top-1 sweep: the LaunchPacer hands out disjoint query slices (starting
// small so the first launch cannot stall the display, growing toward the 20 ms target),
// each slice is one kernel launch, and pacer.complete/drain retire events in submission
// order, draining each batch before yielding. Dispatch lengths are recorded in the
// context's pacingStats.
void runTop1Paced(DeviceContext& context, Buffer<float>& rows, Buffer<float>& cands,
                  Buffer<detail::PackedMatchOut>& out, std::int32_t queryBaseTotal,
                  std::int32_t candidateCount, std::int32_t dim, std::int32_t outBase)
{
    LaunchPacing pacing;
    pacing.minimumSlice = 512;
    // Opt-in dense-capture pacing (DeviceContext::setDensePacing, align --dense-pacing,
    // dev-validated on dense multi-view aligns): 8 slices / 16 ms drain instead of
    // 16 / 8 ms. maxInflight, the 10 ms target and the no-floor rule are the same either
    // way; with the knob off these are exactly the production constants.
    pacing.maximumSlices = context.densePacing() ? 8 : 16; // bounded launch count when slices are small
    pacing.maxInflight = 1;    // one in-flight launch: each launch is drained before the next
    pacing.subtractLaunchFloor = false; // size slices from real occupancy, not floor-adjusted
    pacing.target = std::chrono::microseconds{10000}; // 10 ms bounded launch target
    // Matching runs many small calls back to back; with one launch in flight, a real
    // host pause after each drained launch is what keeps the display lane's packets
    // from starving behind a saturated in-order queue (measured: a 213 ms lane stall
    // with the previous 3-in-flight/5 ms-yield setup; 8 ms after each <= ~10 ms launch
    // gives the graphics lane room while costing little; the dense-pacing variant uses
    // 16 ms for a longer positive drain on dense captures).
    pacing.yieldPerBatch =
        std::chrono::microseconds{context.densePacing() ? 16000 : 8000};
    LaunchPacer pacer(static_cast<std::size_t>(queryBaseTotal), pacing);
    while (const auto slice = pacer.next()) {
        sycl::event event = context.submit(
            [&](sycl::handler& command, const float* rowsIn, const float* candsIn,
                detail::PackedMatchOut* outTarget) {
                top1KernelNaive(command, rowsIn, candsIn,
                                static_cast<std::int32_t>(slice->first),
                                static_cast<std::int32_t>(slice->count), candidateCount, dim,
                                outTarget + outBase);
            },
            rows, cands, out);
        pacer.complete(context, event);
    }
    pacer.drain(context);
}

GpuTopMatches unpack(const detail::PackedMatchOut* packed, std::size_t count)
{
    GpuTopMatches result;
    result.bestIndex.resize(count);
    result.bestScore.resize(count);
    result.secondScore.resize(count);
    for (std::size_t index = 0; index < count; ++index) {
        if (!std::isfinite(packed[index].best) || !std::isfinite(packed[index].second)) {
            throw std::domain_error(std::string(kOperation) + ": non-finite score read back");
        }
        result.bestIndex[index] = packed[index].index;
        result.bestScore[index] = packed[index].best;
        result.secondScore[index] = packed[index].second;
    }
    return result;
}

} // namespace

GpuTopMatches matchTop1Gpu(DeviceContext& context, const float* first, std::size_t firstCount,
                           const float* second, std::size_t secondCount, int dimension)
{
    requireDescriptors(first, firstCount, dimension, "first");
    requireDescriptors(second, secondCount, dimension, "second");
    const auto queries = static_cast<std::int32_t>(firstCount);
    const auto candidates = static_cast<std::int32_t>(secondCount);
    const auto dim = static_cast<std::int32_t>(dimension);

    const auto firstElements = firstCount * static_cast<std::size_t>(dimension);
    const auto secondElements = secondCount * static_cast<std::size_t>(dimension);
    Buffer<float>& rows = context.matchWorkspaceRows(firstElements);
    Buffer<float>& cands = context.matchWorkspaceCandidates(secondElements);
    Buffer<detail::PackedMatchOut>& out = context.matchWorkspaceOut(firstCount);

    detail::uploadMatchDescriptors(context, first, firstElements, rows, second, secondElements,
                                   cands);
    runTop1Paced(context, rows, cands, out, queries, candidates, dim, 0);
    std::vector<detail::PackedMatchOut> packed(firstCount);
    context.wait(context.submit(
        [&](sycl::handler& command, const detail::PackedMatchOut* outIn) {
            command.copy(outIn, packed.data(), firstCount);
        },
        out));
    return unpack(packed.data(), firstCount);
}

std::pair<GpuTopMatches, GpuTopMatches> matchTop1GpuBoth(DeviceContext& context,
                                                        const float* first,
                                                        std::size_t firstCount,
                                                        const float* second,
                                                        std::size_t secondCount, int dimension)
{
    requireDescriptors(first, firstCount, dimension, "first");
    requireDescriptors(second, secondCount, dimension, "second");
    const auto dim = static_cast<std::int32_t>(dimension);
    const auto forwardQueries = static_cast<std::int32_t>(firstCount);
    const auto backwardQueries = static_cast<std::int32_t>(secondCount);

    const auto firstElements = firstCount * static_cast<std::size_t>(dimension);
    const auto secondElements = secondCount * static_cast<std::size_t>(dimension);
    Buffer<float>& rows = context.matchWorkspaceRows(firstElements);
    Buffer<float>& cands = context.matchWorkspaceCandidates(secondElements);
    Buffer<detail::PackedMatchOut>& out =
        context.matchWorkspaceOut(firstCount + secondCount);

    detail::uploadMatchDescriptors(context, first, firstElements, rows, second, secondElements,
                                   cands);
    // Both directions, each paced into bounded query slices: forward = first(rows) x
    // second(cands); backward = second(cands) as queries against first(rows) as candidates.
    const auto sweepStart = std::chrono::steady_clock::now();
    context.resetPacingStats();
    runTop1Paced(context, rows, cands, out, forwardQueries,
                 static_cast<std::int32_t>(secondCount), dim, 0);
    const LaunchPacingStats forwardStats = context.pacingStats();
    traceMatch("both-forward", firstCount, secondCount,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - sweepStart)
                   .count(),
               &forwardStats);
    runTop1Paced(context, cands, rows, out, backwardQueries,
                 static_cast<std::int32_t>(firstCount), dim,
                 static_cast<std::int32_t>(firstCount));
    const LaunchPacingStats bothStats = context.pacingStats();
    traceMatch("both-backward", secondCount, firstCount,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - sweepStart)
                   .count(),
               &bothStats);
    std::vector<detail::PackedMatchOut> packed(firstCount + secondCount);
    context.wait(context.submit(
        [&](sycl::handler& command, const detail::PackedMatchOut* outIn) {
            command.copy(outIn, packed.data(), firstCount + secondCount);
        },
        out));
    return {unpack(packed.data(), firstCount),
            unpack(packed.data() + firstCount, secondCount)};
}

} // namespace arcmesh
