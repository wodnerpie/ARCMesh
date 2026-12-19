#pragma once

#include "geometry/camera.h"
#include "geometry/sweep.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace arcmesh {

// T015 CPU multi-view PatchMatch. Each reference pixel owns a depth+normal
// plane hypothesis in the reference camera frame (n . X = d, unit n, d > 0);
// the camera-z depth at pixel (u, v) with undistorted ray dir is
// z = d / dot(n, dir). Hypotheses are seeded from an optional sweep prior
// (fronto-parallel at the sweep depth) or deterministically random inverse
// depth + normal, then refined by alternating checkerboard passes that
// propagate neighbor planes, apply decaying inverse-depth/normal perturbations
// and occasional global random proposals. Every candidate is scored with the
// same multi-view patch ZNCC as the plane sweep (scoreDepthHypothesis).
struct PatchMatchPixel {
    double depth = 0.0;          // reference camera-z of the best hypothesis
    double inverseDepth = 0.0;   // exactly 1 / depth
    Vec3 normal{0.0, 0.0, 1.0};  // unit plane normal in the reference camera frame
    double cost = 0.0;           // aggregated ZNCC cost (1 - NCC) of the best hypothesis
    double secondCost = 0.0;     // best distinct runner-up candidate cost seen (ambiguity);
                                 // infinity when no distinct alternative ever scored
    std::uint32_t support = 0;   // sources with an unoccluded, in-bounds, non-flat sample
    std::uint32_t consistentViews = 0; // source depth maps agreeing forward and reverse
    double confidence = 0.0;     // combined photo/ambiguity/support/consistency confidence
    bool valid = false;
    bool consistent = false;     // geometry-consistency verdict (vacuously true without maps)
};

struct PatchMatchOptions {
    double minDepth = 0.5;  // reference camera-z range, inclusive
    double maxDepth = 8.0;
    std::uint32_t patchRadius = 2;
    std::uint32_t minSupport = 1;
    double flatVarianceEpsilon = 1e-8;
    bool occlusionCheck = true;
    double occlusionMargin = 0.02;
    std::uint32_t iterations = 8;          // checkerboard update rounds (red + black per round)
    std::uint64_t seed = 0x9E3779B97F4A7C15ULL; // deterministic counter RNG key
    double seedNormalTilt = 0.8;           // random seed normals tilt off the ray by this (tangent)
    double perturbationInverseDepth = 0.2; // initial relative inverse-depth perturbation
    double perturbationNormalAngle = 0.35; // initial normal perturbation angle (rad)
    double perturbationDecay = 0.5;        // geometric decay of both perturbations per iteration
    double globalProposalFraction = 0.25;  // probability of an extra random candidate per update
    double ambiguityDepthFraction = 0.02;  // relative inverse-depth separation for a candidate to
                                           // count as a distinct runner-up (ambiguity)
    bool geometryCheck = true;             // forward/reverse consistency against source depth maps
    double consistencyEpsilon = 0.02;      // relative camera-z agreement of one consistency vote
    std::uint32_t minConsistentViews = 1;  // votes required for consistent == true
    // Robust multi-view cost: with at least three supporting sources, drop the worst
    // (largest 1-NCC) source before averaging. This rejects one occluded/outlier view
    // without changing the source set or the sweep. Default false preserves the mean.
    bool trimWorstSource = false;
    // Best-k robust aggregation (same semantics as SweepOptions::bestSources):
    // > 1 aggregates the mean of the smallest k per-source costs, taking
    // precedence over trimWorstSource. 0 preserves the mean/trim behaviour.
    std::uint32_t bestSources = 0;
    bool facingCheck = false; // hypothesis self-visibility (SweepOptions::planeFacingCheck)
    double convergenceTolerance = 1e-6;    // relative mean-cost change that stops iterations early
};

struct PatchMatchStats {
    std::size_t pixelCount = 0;
    std::size_t validCount = 0;
    std::size_t flatCount = 0;
    std::size_t lowSupportCount = 0;
    std::size_t borderCount = 0;
    std::size_t inconsistentCount = 0;  // valid but failed the consistency verdict
    std::size_t lowConfidenceCount = 0; // valid with confidence < 0.5
    double meanCost = 0.0;              // over valid pixels
    double meanSupport = 0.0;           // over valid pixels
    double meanConfidence = 0.0;        // over valid pixels
    std::uint32_t iterationsRun = 0;
};

struct PatchMatchResult {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<PatchMatchPixel> pixels; // row-major, width * height
    PatchMatchStats stats;
};

// Runs PatchMatch for one reference view. `sources` may carry per-pixel
// camera-z depth maps (SweepSourceView::occlusionDepth): they drive both the
// occlusion rejection during scoring and the geometry-consistency votes.
// `sweepPrior`, when given, must match the reference dimensions and seeds each
// pixel with the fronto-parallel plane at the sweep depth. Pixels whose patch
// touches the border, whose reference patch is flat, or whose final support is
// below minSupport are invalid (depth 0); invalid pixels never become valid.
[[nodiscard]] PatchMatchResult patchMatch(const Camera& reference,
                                          const SweepImage& referenceImage,
                                          const std::vector<SweepSourceView>& sources,
                                          const PatchMatchOptions& options,
                                          const SweepResult* sweepPrior = nullptr);

// Pixel-wise comparison of a PatchMatch result against a plane-sweep result
// over the same reference view (the T015 "compare against sweep" report).
struct PatchMatchComparison {
    std::size_t bothValid = 0;
    std::size_t agree = 0;    // both valid and |depth diff| <= tolerance
    std::size_t disagree = 0; // both valid but beyond tolerance
    double tolerance = 0.0;
    double meanDepthDiff = 0.0; // over bothValid
    double maxDepthDiff = 0.0;  // over bothValid
    std::size_t patchMatchOnly = 0;
    std::size_t sweepOnly = 0;
    std::size_t bothInvalid = 0;
};

[[nodiscard]] PatchMatchComparison compareWithSweep(const PatchMatchResult& patchMatch,
                                                    const SweepResult& sweep,
                                                    double depthTolerance);

} // namespace arcmesh
