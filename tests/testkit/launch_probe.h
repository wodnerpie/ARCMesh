#pragma once

// Shared check for the launch-shape probes in tests/gpu/sweep.cpp and
// tests/gpu/patchmatch.cpp: a probe that means to place a slice boundary at a
// specific row has to prove the pacing really produced that plan. Without this,
// a green probe could just be two runs of one launch.

#include "gpu/runtime.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace arcmesh::testkit {

// Replays the pacing without a device and requires that the plan starts with
// exactly firstRows, hands out contiguous slices and covers every row.
inline void requireProbePlan(const LaunchPacing& pacing, std::uint32_t rows, std::uint32_t firstRows)
{
    LaunchPacer planned(rows, pacing);
    std::size_t covered = 0;
    std::size_t slices = 0;
    std::uint32_t first = 0;
    while (const auto slice = planned.next()) {
        if (slice->first != covered) {
            throw std::runtime_error("Probe plan slices must be contiguous: first " +
                                     std::to_string(slice->first) + ", expected " +
                                     std::to_string(covered) + ".");
        }
        if (slices == 0) {
            first = static_cast<std::uint32_t>(slice->count);
        }
        covered += slice->count;
        ++slices;
    }
    if (first != firstRows) {
        throw std::runtime_error("Probe plan must start with " + std::to_string(firstRows) +
                                 " rows, got " + std::to_string(first) + ".");
    }
    if (covered != rows || slices < 2) {
        throw std::runtime_error("Probe plan must cover " + std::to_string(rows) +
                                 " rows over more than one launch, covered " +
                                 std::to_string(covered) + " in " + std::to_string(slices) + ".");
    }
}

} // namespace arcmesh::testkit
