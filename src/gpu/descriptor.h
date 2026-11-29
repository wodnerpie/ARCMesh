#pragma once

#include "gpu/runtime.h"
#include "nn/descriptor.h"
#include "nn/tensor.h"

#include <cstdint>

namespace arcmesh {

// Bounded A770 pilot for the CPU reference encoder.
inline constexpr std::int64_t kMaxGpuPatchCount = 32;
inline constexpr std::int64_t kMaxGpuPatchExtent = 11;
inline constexpr std::int64_t kMaxGpuPairCount = kMaxGpuPatchCount / 2;

// Finite linear RGB (N, 3, H, W), with positive extents up to the caps above.
// Returns a detached (N, 16) host tensor without changing the encoder.
[[nodiscard]] nn::Tensor encodeRgbPatchesGpu(DeviceContext& context, const nn::Tensor& patches,
                                            nn::RgbPatchEncoder& encoder);

// Two same-shape batches of 2..16 paired patches, one distinct track per row.
// Returns the host InfoNCE loss and adds the GPU gradients to the encoder
// parameters after checking all four blocks. Caller owns zeroGrad and updates.
[[nodiscard]] float differentiateRgbPatchPairsGpu(DeviceContext& context, const nn::Tensor& first,
                                                 const nn::Tensor& second,
                                                 nn::RgbPatchEncoder& encoder, float temperature);

} // namespace arcmesh
