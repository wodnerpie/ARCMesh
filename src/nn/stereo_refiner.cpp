#include "nn/stereo_refiner.h"

#include "geometry/camera.h"
#include "nn/conv.h"
#include "nn/ops.h"

#include <cmath>
#include <random>
#include <stdexcept>
#include <string>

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

// Half the Glorot bound. The tanh evidence layer then starts close to linear, which
// keeps the first update small, and the 8 -> 1 projection is still non-zero, so its
// gradients reach the evidence filters on the very first backward pass.
constexpr float kInitialWeightShrink = 0.5f;

// Top 24 RNG bits mapped to an exactly representable float, so the initialisation
// does not depend on a library distribution implementation. Same construction as
// descriptor.cpp, because a second convention inside one module is one too many.
void fillUniformScaled(Tensor& weight, std::uint32_t seed)
{
    const auto fanSum = (weight.size(0) + weight.size(1)) * weight.size(2) * weight.size(3);
    const float limit =
        kInitialWeightShrink * static_cast<float>(std::sqrt(6.0 / static_cast<double>(fanSum)));
    std::mt19937 engine(seed);
    float* values = weight.data();
    for (std::int64_t index = 0; index < weight.numel(); ++index) {
        const auto unit = static_cast<float>(engine() >> 8) * (1.0f / 16777216.0f);
        values[index] = limit * (2.0f * unit - 1.0f);
    }
}

} // namespace

StereoRefiner::StereoRefiner(std::uint32_t seed)
    : evidenceWeight_(Tensor::zeros(
          {kHiddenChannels, kEvidenceChannels, kKernelExtent, kKernelExtent}, true)),
      evidenceBias_(Tensor::zeros({kHiddenChannels}, true)),
      updateWeight_(
          Tensor::zeros({1, kHiddenChannels, kKernelExtent, kKernelExtent}, true)),
      updateBias_(Tensor::zeros({1}, true))
{
    fillUniformScaled(evidenceWeight_, mixSeed(seed, 1u));
    fillUniformScaled(updateWeight_, mixSeed(seed, 2u));
}

std::vector<Tensor*> StereoRefiner::parameters()
{
    return {&evidenceWeight_, &evidenceBias_, &updateWeight_, &updateBias_};
}

Tensor StereoRefiner::refine(const Tensor& evidence, const Tensor& initialDepth) const
{
    if (!evidence.valid() || evidence.rank() != 3 || evidence.size(0) != kEvidenceChannels) {
        throw std::invalid_argument(
            "StereoRefiner::refine: evidence must be finite (6, H, W), got " +
            detail::shapeTextFor(evidence.valid() ? evidence.shape() : Shape{}));
    }
    const std::int64_t height = evidence.size(1);
    const std::int64_t width = evidence.size(2);
    if (height < 1 || width < 1 || height > kMaximumExtent || width > kMaximumExtent) {
        throw std::invalid_argument(
            "StereoRefiner::refine: evidence grid " + detail::shapeTextFor(evidence.shape()) +
            " must have extents in [1, " + std::to_string(kMaximumExtent) + "].");
    }
    const Conv2dOptions options{.stride = 1, .padding = kPadding, .dilation = 1};
    const Tensor features = tanh(conv2d(reshape(evidence, {1, kEvidenceChannels, height, width}),
                                        evidenceWeight_, evidenceBias_, options));
    const Tensor signal = reshape(conv2d(features, updateWeight_, updateBias_, options), {height, width});
    return applyUpdate(signal, initialDepth);
}

Tensor StereoRefiner::applyUpdate(const Tensor& signal, const Tensor& initialDepth)
{
    if (!signal.valid() || signal.rank() != 2 || signal.size(0) < 1 || signal.size(1) < 1 ||
        signal.size(0) > kMaximumExtent || signal.size(1) > kMaximumExtent) {
        throw std::invalid_argument("Stereo update signal must have shape (H,W), extents 1..32.");
    }
    const Shape& grid = signal.shape();
    if (!initialDepth.valid() || initialDepth.rank() != 2 || initialDepth.shape() != grid) {
        throw std::invalid_argument(
            "StereoRefiner::refine: initial depth must be the (H, W) grid " +
            detail::shapeTextFor(grid) + ", got " +
            detail::shapeTextFor(initialDepth.valid() ? initialDepth.shape() : Shape{}));
    }
    detail::requireFinite(signal, "StereoRefiner::applyUpdate");
    detail::requireFinite(initialDepth, "StereoRefiner::refine");

    // A depth at or below the project floor names a ray the calibrated camera cannot
    // represent, so it is refused here instead of becoming a masked or infinite
    // sample somewhere behind the caller's back.
    const float* supplied = initialDepth.data();
    for (std::int64_t index = 0; index < initialDepth.numel(); ++index) {
        const auto value = static_cast<double>(supplied[index]);
        if (!(value > minimumCameraDepth)) {
            throw std::invalid_argument(
                "StereoRefiner::refine: initial depth must be strictly above "
                "minimumCameraDepth " + std::to_string(minimumCameraDepth) +
                " at element " + std::to_string(index) + ", got " + std::to_string(value) + ".");
        }
    }

    // One projection, two applications, and each application sees the residual the
    // previous one produced.
    Tensor residual = Tensor::zeros(grid);
    for (std::int64_t step = 0; step < kUpdateSteps; ++step) {
        residual = residual + kStepScale * tanh(signal - residual);
    }

    const Tensor depth = initialDepth * exp(residual);
    const float* refined = depth.data();
    for (std::int64_t index = 0; index < depth.numel(); ++index) {
        if (!std::isfinite(refined[index])) {
            throw std::overflow_error("StereoRefiner::refine: refined depth at element " +
                                      std::to_string(index) +
                                      " is not finite; the bounded log update cannot represent "
                                       "this initial depth.");
        }
        if (refined[index] <= minimumCameraDepth) {
            throw std::domain_error("StereoRefiner::applyUpdate: refined depth is not projectable.");
        }
    }
    return depth;
}

} // namespace arcmesh::nn
