#pragma once

// Private 3x3/pad-1 convolution stages shared by the A770 learning slices.
//
// T031's descriptor encoder and T032's stereo refiner both need the same three
// stages: a padded 3x3 cross-correlation per layer with the activations kept on
// device for the backward pass, the transposed-tap input gradient, and a parameter
// gradient that reduces one weight or bias over the batch without atomics. They were
// written and verified against the CPU reference for T031, so they are shared here
// rather than copied: a fix to a transposed tap or to a missing tanh derivative then
// reaches both slices at once.
//
// Declared here and defined once in descriptor.cpp, because the device kernels are
// already compiled there at -O2 and a second definition would only add compile time.
// The header is private: it is not part of the gpu public API and no test includes it.
//
// Contract per call: FP32 contiguous NCHW activations of one batch, kernel 3x3 with
// padding 1 and stride 1, and exactly one command group per submission so a caller
// controls the queue depth. `activation` selects the layer's output activation: true
// applies tanh, and the backward stages then fold tanh' into every reduction that
// reads that layer's output; false keeps the layer linear, which is what a conv
// followed directly by a host recurrence needs.

#include "gpu/runtime.h"

#include <cstddef>
#include <cstdint>

namespace arcmesh::gpu_detail {

inline constexpr std::int32_t kConvKernelExtent = 3;
inline constexpr std::int32_t kConvPadding = 1;
inline constexpr std::int32_t kConvKernelArea = kConvKernelExtent * kConvKernelExtent;

// One layer of a batch of single-channel-group images: `samples` images of
// `inChannels` planes of height * width, producing `outChannels` planes.
struct ConvStageShape {
    std::int32_t samples;
    std::int32_t inChannels;
    std::int32_t outChannels;
    std::int32_t height;
    std::int32_t width;
};

// output[s, o, y, x] = bias[o] + sum_{c, ky, kx} weight[o, c, ky, kx] *
//                      input[s, c, y + ky - 1, x + kx - 1], then tanh.
// Weight and bias are read from the single packed parameter buffer at the given
// offsets; a non-finite convolution result is stored as NaN rather than as an
// arbitrary value, so the caller's read-back check names the stage.
void runConvStage(DeviceContext& context, ConvStageShape shape, Buffer<float>& input,
                  Buffer<float>& parameters, std::size_t weightOffset, std::size_t biasOffset,
                  Buffer<float>& output, bool activation = true);

// dInput for the layer whose output activation is `layerOutput` and whose output
// gradient is `dOutput`. Taps are transposed: a contribution to (y, x) comes from
// output (y + padding - ky, x + padding - kx). Useless for a first layer whose input
// is a leaf, so callers skip it there.
void runConvInputGradient(DeviceContext& context, ConvStageShape shape, Buffer<float>& layerOutput,
                          Buffer<float>& dOutput, Buffer<float>& parameters,
                          std::size_t weightOffset, Buffer<float>& dInput, bool activation = true);

// dWeight and dBias for one layer, written into the packed gradient buffer at
// `weightOffset` and `biasOffset`. Each item is one weight or bias, reduced over the
// whole batch on the device, so no accumulation kernel or atomic is needed.
void runConvParameterGradients(DeviceContext& context, ConvStageShape shape, Buffer<float>& input,
                               Buffer<float>& layerOutput, Buffer<float>& dOutput,
                               Buffer<float>& parameterGradients, std::size_t weightOffset,
                               std::size_t biasOffset, bool activation = true);

} // namespace arcmesh::gpu_detail
