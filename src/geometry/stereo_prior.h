#pragma once

#include "geometry/camera.h"
#include "geometry/sweep.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace arcmesh {

// One classical plane-sweep artifact offered as pseudo depth evidence for the
// T032 stereo pilot. `camera` is the calibrated view and `pixels` its row-major
// camera-z label map of exactly width * height entries (SweepPixel). Every view
// of one call is expressed in the same arbitrary SfM unit: this filter compares
// agreement between sweeps and never infers scale, pose or intrinsics.
struct StereoDepthView {
    Camera camera;
    std::span<const SweepPixel> pixels;
};

struct StereoPrior {
    std::vector<SweepPixel> pixels; // one entry per reference pixel, zero when rejected
    std::size_t eligible = 0;       // reference labels that passed the confidence gate
    std::size_t accepted = 0;       // eligible labels confirmed by >= 2 sources
};

// Fixed pilot thresholds. Cross-view agreement is pseudo evidence, not ground truth.
inline constexpr std::size_t kStereoPriorMinSources = 2;      // source views, and agreeing votes
inline constexpr std::size_t kStereoPriorMaxSources = 4;      // distinct source views allowed
inline constexpr std::uint32_t kStereoPriorMinSupport = 2;    // sweep sources behind one label
inline constexpr double kStereoPriorMaxCost = 0.35;           // best photo cost ceiling
inline constexpr double kStereoPriorMinCostGap = 0.005;       // second best minus best
inline constexpr double kStereoPriorMaxDepthRelError = 0.03;  // source camera-z agreement
inline constexpr double kStereoPriorMaxRoundtripPixels = 1.0; // source-to-reference error

// Cross-checks one reference sweep against 2..4 other sweeps of the same
// capture and keeps the reference labels the others confirm. The result holds
// one entry per reference label (reference.pixels.size()) and every entry that
// is not accepted stays a default (zero) SweepPixel, so the caller gets dense
// but sparse-valued evidence.
//
// Invalid cameras, extents, source counts or duplicate camera IDs are rejected.
// Eligibility requires a supported reference depth and an unambiguous score.
// Each vote checks the nearest source pixel's depth and the round trip through
// the subpixel ray. Accepted labels carry the number of agreeing sources.
[[nodiscard]] StereoPrior filterStereoPrior(StereoDepthView reference,
                                            std::span<const StereoDepthView> sources);

} // namespace arcmesh
