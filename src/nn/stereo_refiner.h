#pragma once

#include "nn/tensor.h"

#include <cstdint>
#include <vector>

namespace arcmesh::nn {

class StereoRefiner {
public:
    // Three inverse-depth costs followed by three support maps.
    static constexpr std::int64_t kEvidenceChannels = 6;
    static constexpr std::int64_t kHiddenChannels = 8;
    static constexpr std::int64_t kKernelExtent = 3;
    static constexpr std::int64_t kPadding = 1;
    // Two applications of one update projection, and the per-step log-depth scale.
    static constexpr std::int64_t kUpdateSteps = 2;
    static constexpr float kStepScale = 0.1f;
    // |residual| <= kStepScale * kUpdateSteps, so the depth ratio is bounded by
    // exp(-0.2) and exp(0.2).
    static constexpr float kMaximumLogResidual = kStepScale * static_cast<float>(kUpdateSteps);
    // The pilot grid: the sweep cost volumes this is calibrated against are small.
    static constexpr std::int64_t kMaximumExtent = 32;

    // Seeded uniform weights with no pretrained values: half the Glorot bound for
    // both convolutions, zero biases. Same seed, same parameters.
    explicit StereoRefiner(std::uint32_t seed);

    // Two convolutions of finite (6,H,W) evidence, followed by applyUpdate.
    // Both spatial dimensions must be 1..32.
    [[nodiscard]] Tensor refine(const Tensor& evidence, const Tensor& initialDepth) const;

    // Two bounded updates to the log-depth residual driven by the same signal.
    // Both inputs are (H,W); depths must remain finite and projectable.
    [[nodiscard]] static Tensor applyUpdate(const Tensor& signal, const Tensor& initialDepth);

    // The four trainable tensors in forward order, for AdamW/Sgd and zeroGrad.
    // Weight shapes are (8, 6, 3, 3) and (1, 8, 3, 3), biases are (8) and (1).
    [[nodiscard]] std::vector<Tensor*> parameters();

private:
    Tensor evidenceWeight_;
    Tensor evidenceBias_;
    Tensor updateWeight_;
    Tensor updateBias_;
};

} // namespace arcmesh::nn
