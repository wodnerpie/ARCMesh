#include "nn/descriptor.h"

#include "nn/conv.h"
#include "nn/ops.h"

#include <cmath>
#include <random>
#include <stdexcept>

namespace arcmesh::nn {
namespace {

// Derive a separate deterministic seed for each layer.
[[nodiscard]] std::uint32_t mixSeed(std::uint32_t seed, std::uint32_t layer)
{
    std::uint32_t value = seed + layer * 0x9e3779b9u;
    value ^= value >> 16u;
    value *= 0x7feb352du;
    value ^= value >> 15u;
    value *= 0x846ca68bu;
    value ^= value >> 16u;
    return value;
}

// Map 24 RNG bits to an exactly representable float, independent of library
// distribution implementations.
void fillGlorot(Tensor& weight, std::uint32_t seed)
{
    const auto fanSum = (weight.size(0) + weight.size(1)) * weight.size(2) * weight.size(3);
    const float limit = static_cast<float>(std::sqrt(6.0 / static_cast<double>(fanSum)));
    std::mt19937 engine(seed);
    float* values = weight.data();
    for (std::int64_t index = 0; index < weight.numel(); ++index) {
        const auto unit = static_cast<float>(engine() >> 8) * (1.0f / 16777216.0f);
        values[index] = limit * (2.0f * unit - 1.0f);
    }
}

} // namespace

RgbPatchEncoder::RgbPatchEncoder(std::uint32_t seed)
    : firstWeight_(Tensor::zeros({kHiddenChannels, kInputChannels, kKernelExtent, kKernelExtent},
                                 true)),
      firstBias_(Tensor::zeros({kHiddenChannels}, true)),
      secondWeight_(Tensor::zeros(
          {kDescriptorWidth, kHiddenChannels, kKernelExtent, kKernelExtent}, true)),
      secondBias_(Tensor::zeros({kDescriptorWidth}, true))
{
    fillGlorot(firstWeight_, mixSeed(seed, 1u));
    fillGlorot(secondWeight_, mixSeed(seed, 2u));
}

Tensor RgbPatchEncoder::encode(const Tensor& patches) const
{
    if (!patches.valid() || patches.rank() != 4 || patches.size(1) != kInputChannels ||
        patches.size(0) <= 0 || patches.size(2) <= 0 || patches.size(3) <= 0) {
        throw std::invalid_argument("RGB patches must have shape (N, 3, H, W) with positive extents.");
    }
    const Conv2dOptions options{.stride = 1, .padding = kPadding, .dilation = 1};
    Tensor features = tanh(conv2d(patches, firstWeight_, firstBias_, options));
    features = tanh(conv2d(features, secondWeight_, secondBias_, options));
    const Tensor pooled = mean(features, std::vector<std::int64_t>{2, 3});
    const Tensor energy = sum(pooled * pooled, 1, true);
    // Express the square root through available differentiable ops.
    return pooled / exp(0.5f * log(energy + kNormalizationEpsilon));
}

std::vector<Tensor*> RgbPatchEncoder::parameters()
{
    return {&firstWeight_, &firstBias_, &secondWeight_, &secondBias_};
}

Tensor symmetricInfoNce(const Tensor& first, const Tensor& second, float temperature)
{
    if (!first.valid() || !second.valid() || first.rank() != 2 || first.shape() != second.shape() ||
        first.size(0) < 2 || first.size(1) < 1) {
        throw std::invalid_argument("InfoNCE expects paired (N, D) tensors with N >= 2 and D >= 1.");
    }
    if (!std::isfinite(temperature) || temperature <= 0.0f) {
        throw std::invalid_argument("InfoNCE temperature must be positive and finite.");
    }
    const std::int64_t rows = first.size(0);
    Tensor mask = Tensor::zeros({rows, rows});
    for (std::int64_t row = 0; row < rows; ++row) {
        mask.atMutable({row, row}) = 1.0f;
    }
    const Tensor logits = matmul(first, transpose(second, 0, 1)) / temperature;
    const Tensor rowAverage = mean(sum(logSoftmax(logits, 1) * mask, 1));
    const Tensor columnAverage = mean(sum(logSoftmax(logits, 0) * mask, 0));
    return -0.5f * rowAverage - 0.5f * columnAverage;
}

} // namespace arcmesh::nn
