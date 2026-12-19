#pragma once

// Exact-feed fusion confidence (surface-completeness workstream).
//
// The exact-consensus estimator reports, per valid depth pixel, how many of
// the run's views agreed on that pixel's depth (`SweepPixel::support` =
// agreeViews). The default fusion path integrates every valid pixel at full
// weight (confidence 1), so single-view outlier planes vote as loudly as the
// multi-view-agreeing surface and fragment the fused field into shards and
// cracks. Weighting fusion by the agreement fraction makes the field follow
// the agreeing surface; completion (inferred) pixels carry proportionally
// little weight, matching the measured-versus-inferred provenance policy.
//
// Applies only when the caller enables it for the exact feed; every other
// feed's fusion weight semantics are unchanged.

#include "surface_stage.h"

#include <cstddef>
#include <vector>

namespace arcmesh::app {

// Fills `storage` with one float per depth-map pixel (confidence in [0, 1])
// and points each map's `confidence` at it: confidence = support / viewCount
// for valid pixels, 0 for invalid ones. viewCount must be positive; every map
// must carry a non-null depth array of `pixels` entries. Invalid inputs throw
// std::invalid_argument instead of fusing nonsense.
void applyExactSupportConfidence(std::vector<arcmesh::app::surface::DepthMap>& maps,
                                 std::vector<std::vector<float>>& storage,
                                 std::size_t viewCount);

} // namespace arcmesh::app
