#pragma once

// Multi-view depth consensus: for each reference pixel, build candidate depths from
// the refined depth maps of the other views (forward-splat their surface points into
// the reference pixel), then score every candidate against all other views with the
// same agreement / occlusion / visible-mismatch vote the production consistency stage
// uses. A candidate that passes the vote can replace a wrong depth or fill a hole.
//
// This is an observation-stage correction: it never uses truth, a mask, a reference
// pose or an evaluation point. It does not change fusion or extraction.

#include "geometry/camera.h"
#include "geometry/sweep.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace arcmesh {

struct ConsensusView {
    Camera camera;
    const SweepPixel* pixels = nullptr;
    std::size_t count = 0;
};

struct ConsensusOptions {
    double voxelSize = 0.0;          // world units per voxel; scales the tolerance
    double toleranceVoxels = 1.5;    // |candidate depth - other depth| agreement
    std::uint32_t minAgree = 3;      // agreeing views required
    std::uint32_t maxCandidates = 8; // distinct depth hypotheses kept per pixel
    double candidateBinVoxels = 0.5; // dedup separation
};

struct ConsensusStats {
    std::size_t pixels = 0;
    std::size_t inputValid = 0;
    std::size_t outputValid = 0;
    std::size_t kept = 0;
    std::size_t replaced = 0;
    std::size_t filled = 0;
    std::size_t dropped = 0;
    double seconds = 0.0;
};

// Returns one consensus depth map per input view, row-major in the view's own camera
// grid. The input pixels are not modified.
[[nodiscard]] std::vector<std::vector<SweepPixel>> consensusDepthMaps(
    const std::vector<ConsensusView>& views, const ConsensusOptions& options,
    ConsensusStats& stats);

} // namespace arcmesh
