#pragma once

#include "nn/tensor.h"

#include <cstdint>
#include <vector>

namespace arcmesh::nn {

// T031 CPU reference: two 3x3 conv/tanh layers, spatial mean, then row L2
// normalization with epsilon inside the square root. Tensor copies share weights.
class RgbPatchEncoder {
public:
    static constexpr std::int64_t kInputChannels = 3;
    static constexpr std::int64_t kHiddenChannels = 8;
    static constexpr std::int64_t kDescriptorWidth = 16;
    static constexpr std::int64_t kKernelExtent = 3;
    static constexpr std::int64_t kPadding = 1;
    static constexpr float kNormalizationEpsilon = 1e-6f;

    // Seeded Glorot-uniform weights and zero biases.
    explicit RgbPatchEncoder(std::uint32_t seed);

    // Finite linear RGB patches (N, 3, H, W) -> (N, 16). N, H and W must be positive.
    [[nodiscard]] Tensor encode(const Tensor& patches) const;

    // The four trainable tensors in forward order, for AdamW/Sgd and zeroGrad.
    // Weight shapes are (8, 3, 3, 3) and (16, 8, 3, 3), biases are (8) and (16).
    [[nodiscard]] std::vector<Tensor*> parameters();

private:
    Tensor firstWeight_;
    Tensor firstBias_;
    Tensor secondWeight_;
    Tensor secondBias_;
};

// Symmetric scalar InfoNCE for paired (N, D) descriptors, N >= 2, D >= 1 and
// finite positive temperature. The caller supplies one distinct track per row,
// with matching rows across views. Off-diagonal pairs are negatives.
[[nodiscard]] Tensor symmetricInfoNce(const Tensor& first, const Tensor& second,
                                      float temperature);

} // namespace arcmesh::nn
