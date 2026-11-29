#pragma once

#include "geometry/camera.h"
#include "nn/tensor.h"

namespace arcmesh::nn {

struct CalibratedWarp {
    // (C, Hr, Wr): the source features seen from the reference pixel grid.
    Tensor values;
    // (Hr, Wr): detached 0/1 mask, no gradient.
    Tensor valid;
};

// Bilinear pull from finite source features (C, Hs, Ws) onto the reference
// integer-centered pixels, using camera-z depth (Hr, Wr). Spatial extents must
// match the cameras and C must be positive. On the last row or column the
// sampler repeats the edge neighbor. Rays with invalid depth or projection
// yield masked zeros and zero gradients. Validity means in-frame; occlusion
// and camera/pose differentiation are outside this CPU reference.
[[nodiscard]] CalibratedWarp warpCalibrated(const Tensor& sourceFeatures,
                                            const Tensor& referenceDepth,
                                            const Camera& reference, const Camera& source);

} // namespace arcmesh::nn
