#pragma once

// T032 stereo refiner on the A770.
//
// The CPU reference in nn/stereo_refiner.h is two padded 3x3 convolutions of the
// (6, H, W) evidence stack, the first 6 -> 8 followed by tanh and the second 8 -> 1
// linear, then two applications of a bounded log-depth update to the initial depth
// grid. That is the whole network: 513 weights and biases, no imported values.
//
// This module runs the two convolutions on the device and keeps the recurrence on the
// host, because the recurrence is the part the supplied objective differentiates
// through. A training step is therefore:
//
//   device   evidence --conv 6->8, tanh--> hidden --conv 8->1--> signal (H, W)
//   host     refined = StereoRefiner::applyUpdate(signal, initialDepth)
//   host     loss = objective(refined), loss.backward()
//   device   dSignal -> hidden gradient -> both parameter-gradient stages
//
// Every convolution is the shared 3x3 stage in gpu/conv_stage.h, the same code T031's
// descriptor encoder was verified against; there is no host fallback path. Only the
// signal gradient the objective produced is used: the evidence stack and the initial
// depth are validated constants, so the evidence input gradient is not computed.
//
// FP32 only, one reference grid per call, one command group per submission. Both
// extents are bounded by the sweep the pilot calibrates against, 1..32, so a caller
// cannot hand this a tile the CPU reference would refuse.

#include "gpu/runtime.h"
#include "nn/stereo_refiner.h"
#include "nn/tensor.h"

#include <functional>

namespace arcmesh {

// Finite (6, H, W) evidence with 1 <= H, W <= 32, and an (H, W) initial depth grid that
// is finite and strictly above the camera's minimum projectable depth. Returns the
// refined (H, W) depth as a detached leaf: the refiner's parameters are read, never
// written, and no graph edge is kept. No tape is built, so this is the inference path.
[[nodiscard]] nn::Tensor refineStereoGpu(DeviceContext& context, const nn::Tensor& evidence,
                                         const nn::Tensor& initialDepth,
                                         nn::StereoRefiner& refiner);

// One training step on the same recurrence. The device computes the signal, the host
// recurrence and the caller's objective produce the scalar loss, and the signal
// gradient it leaves is propagated back through both convolutions on the device.
// Adds the four parameter gradients into the refiner's tensors and leaves the weights
// untouched: the caller owns zeroGrad and the optimizer step, exactly as in T031.
//
// `objective` must map the (H, W) refined depth to a one-element tensor. Its value is
// returned. A non-finite loss, a missing objective and an objective that returns any
// other shape are refused before the backward pass runs.
[[nodiscard]] float differentiateStereoGpu(
    DeviceContext& context, const nn::Tensor& evidence, const nn::Tensor& initialDepth,
    nn::StereoRefiner& refiner,
    const std::function<nn::Tensor(const nn::Tensor&)>& objective);

} // namespace arcmesh
