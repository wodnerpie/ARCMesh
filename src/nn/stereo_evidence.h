#pragma once

#include "geometry/camera.h"
#include "nn/tensor.h"

#include <cstdint>

namespace arcmesh::nn {

// T032 stereo evidence: the fixed three-hypothesis inverse-depth volume the compact
// refiner consumes. One call warps the source RGB onto the reference grid at three
// scaled depths, scores the sample photometrically and reports where it has support.
//
// The result is (6, H, W) on the reference grid and detached. Planes 0..2 are the
// costs of hypotheses 0..2, planes 3..5 are their 0/1 support. A cost is the mean
// absolute channel difference over the sampled value and is exactly 0 where there is
// no support, so a reader must use the support plane to tell "no evidence" from
// "perfect match". Nothing here is learned, differentiated or written to a file.
inline constexpr std::int64_t kStereoEvidenceChannels = 6;
inline constexpr std::int64_t kStereoEvidenceHypotheses = 3;
// Hypothesis i multiplies inverse depth by kInverseDepthScales[i], so the depth handed
// to warpCalibrated is initialDepth / kInverseDepthScales[i]: hypothesis 0 is the
// farthest, hypothesis 1 is the initial depth itself, hypothesis 2 the nearest.
inline constexpr float kInverseDepthScales[kStereoEvidenceHypotheses] = {0.92f, 1.0f, 1.08f};
// The refiner's window: both evidence extents must be 1..32.
inline constexpr std::int64_t kStereoEvidenceMaximumExtent = 32;

// Both images are finite (3, H, W) RGB in [0, 1] on their own camera grid and are
// checked against that contract; the source grid may be larger than the reference one,
// and the reference grid must match initialDepth. initialDepth is finite camera-z on that
// grid: a zero means missing classical depth and stays unsupported under every
// hypothesis, a depth below the camera's projectable floor is unsupported for the same
// reason, and a negative depth is refused. The cameras, their agreement with the two
// grids, and the per-hypothesis sampling are warpCalibrated's; this function adds no
// second copy of them. The reference image is read where it is and the source is copied
// only when it carries a gradient, so an autograd caller's tape sees nothing.
[[nodiscard]] Tensor buildStereoEvidence(const Tensor& referenceRgb, const Tensor& sourceRgb,
                                         const Tensor& initialDepth, const Camera& reference,
                                         const Camera& source);

} // namespace arcmesh::nn
