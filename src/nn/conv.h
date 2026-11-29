#pragma once

// T030 convolution and patch extraction.
//
// T031 needs a small fully convolutional descriptor encoder and T032 needs a
// correlation volume; both are built from one primitive: take every patch of a
// feature map as a column, then multiply by a weight matrix. `im2col` is that
// primitive and is differentiable, so a T032 correlation over patches picks up
// encoder gradients through it instead of detaching the features.
//
// Convention, stated once because every later module depends on it:
//   out[n, o, y, x] = bias[o] + sum_{c, ky, kx} weight[o, c, ky, kx]
//                                       * input[n, c, y * stride + ky * dilation - padding,
//                                                    x * stride + kx * dilation - padding]
// This is cross-correlation, which is what every framework and every published
// stereo network means by "conv". Samples outside the input are zero padding. The
// kernel is not flipped; a flipped kernel would silently change the sign of the
// learned filters and make a checkpoint non-portable.
//
// Layouts are NCHW for the input and (out, in, kh, kw) for the weight, both
// contiguous, as in the rest of this module.

#include "nn/tensor.h"

#include <cstdint>

namespace arcmesh::nn {

struct Conv2dOptions {
    std::int64_t stride = 1;
    std::int64_t padding = 0;
    std::int64_t dilation = 1;
};

// floor((extent + 2 * padding - dilation * (kernel - 1) - 1) / stride) + 1.
// Throws std::invalid_argument when the window does not fit.
[[nodiscard]] std::int64_t convOutputExtent(std::int64_t extent, std::int64_t kernel,
                                            const Conv2dOptions& options, const char* op);

// (N, C, H, W) -> (N, C * KH * KW, OH * OW). Column index is oh * OW + ow and
// kernel index is ((c * KH) + kh) * KW + kw, so column-major over the patch.
// Differentiable: the backward closure scatters into the input, and overlapping
// patches accumulate.
[[nodiscard]] Tensor im2col(const Tensor& input, std::int64_t kernelHeight,
                            std::int64_t kernelWidth, const Conv2dOptions& options = {});

// Cross-correlation as stated above. input (N, C, H, W), weight (O, C, KH, KW),
// optional bias (O,), result (N, O, OH, OW). Backward computes the input gradient,
// the weight gradient (both inputs required by the docs' operator inventory) and
// the bias gradient.
[[nodiscard]] Tensor conv2d(const Tensor& input, const Tensor& weight,
                            const Conv2dOptions& options = {});
[[nodiscard]] Tensor conv2d(const Tensor& input, const Tensor& weight, const Tensor& bias,
                            const Conv2dOptions& options = {});

} // namespace arcmesh::nn
