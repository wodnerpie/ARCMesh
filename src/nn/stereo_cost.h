#pragma once

#include "nn/warp.h"

#include <cstdint>

namespace arcmesh::nn {

// Both costs take two finite (C,H,W) tensors and a detached binary (H,W) mask.
// Callers supply any occlusion mask. Invalid pixels contribute no gradients.
// The mean over contiguous channel groups returns (groups,H,W), including
// zero at each masked pixel. Use the mask to distinguish no support from zero.
[[nodiscard]] Tensor groupwiseCorrelation(const Tensor& reference,
                                          const CalibratedWarp& warped, std::int64_t groups);

struct PhotometricLoss {
    // Rank-0: the robust residual averaged over the valid pixels and all three
    // channels.
    Tensor value;
    // Pixels the mean divided by; the denominator is three times this. Never zero.
    std::int64_t validPixels = 0;
};

// Mean of sqrt(r^2 + 1e-6) - 1e-3 over valid pixels and three RGB channels.
// An all-masked image has no photometric loss and is rejected.
[[nodiscard]] PhotometricLoss maskedRgbCharbonnier(const Tensor& reference,
                                                   const CalibratedWarp& warped);

} // namespace arcmesh::nn
