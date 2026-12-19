#pragma once

// Capture-envelope measurement for the photos-only workflow.
//
// The dense stages can only recover a surface that the capture actually saw. A
// ring with two elevations leaves an unseen cap; a uniform but sparse sphere
// leaves no pair of views close enough for reliable matching and depth. Those
// are geometry facts about the estimated camera directions, not about the
// object or the photographs' content, and they can be measured from the
// calibrated model alone (the model is inferred from RGB; no truth is read).
//
// Two numbers describe the envelope:
//   * nearest-neighbour: the largest angular distance from a camera to its
//     closest other camera. This bounds the baseline of the easiest pair.
//   * covering radius: the largest angular distance from any direction on the
//     sphere to the closest camera. This bounds the unseen caps.
//
// Both are measured on normalized camera directions around the object centre.
// The thresholds are frozen policy constants, not per-scene tuning.

#include "geometry/math.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace arcmesh {

struct CaptureEnvelopeMetrics {
    std::size_t views = 0;
    double nearestNeighborMaxDeg = 0.0;
    double coveringRadiusDeg = 0.0;
};

struct CaptureEnvelopeOptions {
    std::size_t minimumViews = 24;
    double maximumNearestNeighborDeg = 35.0;
    double maximumCoveringRadiusDeg = 35.0;
    std::uint32_t coverageGridCount = 4096;
};

// Median of the three coordinates of `points`: a robust object centre for the
// direction test. Returns the zero vector for an empty input.
[[nodiscard]] Vec3 medianPoint(const std::vector<Vec3>& points);

// Measure the angular coverage of normalized directions from `objectCentre` to
// each camera centre. Cameras at the centre are skipped. A degenerate input
// (fewer than two usable directions) yields the 180-degree sentinels instead of
// a false pass.
[[nodiscard]] CaptureEnvelopeMetrics measureCaptureCoverage(
    const std::vector<Vec3>& cameraCentres, const Vec3& objectCentre,
    std::uint32_t coverageGridCount = 4096);

// True only when the measured metrics satisfy every bound. On failure `reason`
// (when non-null) receives a deterministic one-line explanation naming the
// measured value and its bound.
[[nodiscard]] bool captureEnvelopePasses(const CaptureEnvelopeMetrics& metrics,
                                         const CaptureEnvelopeOptions& options,
                                         std::string* reason = nullptr);

} // namespace arcmesh
