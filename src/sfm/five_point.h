#pragma once

// Project-owned calibrated five-point relative-pose solver (Nister's five-point
// formulation with the Stewenius action-matrix extraction). Inputs are correspondences in
// CAMERA-NORMALIZED coordinates (x = (u - cx) / fx, y = (v - cy) / fy), so the solver
// estimates the essential matrix directly and never needs a focal-free fundamental matrix.
// Every returned matrix satisfies x2^T E x1 = 0 on the five samples; the caller scores the
// candidates on the full match set and decomposes them for cheirality. FP64 CPU only.

#include "geometry/math.h"

#include <array>
#include <cstddef>

namespace arcmesh::sfm {

// Returns the number of real essential-matrix candidates (0 when the sample is
// degenerate). `essential` is filled in for the first `count` entries.
[[nodiscard]] int solveEssentialFivePoint(const std::array<Vec2, 5>& first,
                                          const std::array<Vec2, 5>& second,
                                          std::array<Mat3, 10>& essential);

} // namespace arcmesh::sfm
