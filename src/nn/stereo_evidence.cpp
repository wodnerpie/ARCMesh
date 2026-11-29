#include "nn/stereo_evidence.h"

#include "nn/warp.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh::nn {
namespace {

constexpr const char* kOp = "buildStereoEvidence";

[[nodiscard]] std::string shapeOf(const Tensor& tensor)
{
    return tensor.valid() ? detail::shapeTextFor(tensor.shape()) : std::string("<undefined>");
}

// The reference image is the evidence grid, so it is the one extent limit this
// function owns: the refiner's 32-pixel window.
void requireReferenceGrid(const Tensor& referenceRgb, const Tensor& initialDepth)
{
    if (!referenceRgb.valid() || referenceRgb.rank() != 3 || referenceRgb.size(0) != 3) {
        throw std::invalid_argument(std::string(kOp) + ": reference RGB must be (3, H, W), got " +
                                    shapeOf(referenceRgb));
    }
    if (!initialDepth.valid() || initialDepth.rank() != 2) {
        throw std::invalid_argument(std::string(kOp) + ": initial depth must be (H, W), got " +
                                    shapeOf(initialDepth));
    }
    const std::int64_t height = referenceRgb.size(1);
    const std::int64_t width = referenceRgb.size(2);
    if (height < 1 || width < 1 || height > kStereoEvidenceMaximumExtent ||
        width > kStereoEvidenceMaximumExtent) {
        throw std::invalid_argument(std::string(kOp) + ": evidence grid " +
                                    detail::shapeTextFor(Shape{height, width}) +
                                    " must have extents in [1, " +
                                    std::to_string(kStereoEvidenceMaximumExtent) + "].");
    }
    if (initialDepth.shape() != Shape{height, width}) {
        throw std::invalid_argument(std::string(kOp) + ": initial depth " +
                                    detail::shapeTextFor(initialDepth.shape()) +
                                    " is not the reference grid " +
                                    detail::shapeTextFor(Shape{height, width}) + ".");
    }
}

// The value contract both images share: finite RGB in [0, 1]. A non-finite sample is a
// domain error wherever the range is read, an out-of-range one a shape-contract
// violation.
void requireRgbValues(const Tensor& rgb, const char* name)
{
    const float* values = rgb.data();
    for (std::int64_t index = 0; index < rgb.numel(); ++index) {
        const float value = values[index];
        if (!std::isfinite(value)) {
            throw std::domain_error(std::string(kOp) + ": " + name +
                                    " RGB is not finite at element " + std::to_string(index) +
                                    ".");
        }
        if (value < 0.0f || value > 1.0f) {
            throw std::invalid_argument(std::string(kOp) + ": " + name +
                                        " RGB must be in [0, 1], got " +
                                        std::to_string(value) + " at element " +
                                        std::to_string(index) + ".");
        }
    }
}

// Depth for one hypothesis. Multiplying zero by any scale keeps it zero, so missing
// classical depth is masked by the same rule under every hypothesis.
[[nodiscard]] Tensor scaledDepth(const Tensor& initialDepth, float scale)
{
    const double factor = 1.0 / static_cast<double>(scale);
    const float* depths = initialDepth.data();
    std::vector<float> values(static_cast<std::size_t>(initialDepth.numel()));
    for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] = static_cast<float>(static_cast<double>(depths[index]) * factor);
    }
    return Tensor::fromData(initialDepth.shape(), std::move(values));
}

} // namespace

Tensor buildStereoEvidence(const Tensor& referenceRgb, const Tensor& sourceRgb,
                           const Tensor& initialDepth, const Camera& reference,
                           const Camera& source)
{
    requireReferenceGrid(referenceRgb, initialDepth);
    if (!sourceRgb.valid() || sourceRgb.rank() != 3 || sourceRgb.size(0) != 3) {
        throw std::invalid_argument(std::string(kOp) + ": source RGB must be (3, Hs, Ws), got " +
                                    shapeOf(sourceRgb));
    }

    // Depth: finiteness first, so the sign test below only ever sees a number. Zero names
    // a missing classical depth; a negative one is not a depth at all.
    detail::requireFinite(initialDepth, kOp);
    const float* depths = initialDepth.data();
    for (std::int64_t index = 0; index < initialDepth.numel(); ++index) {
        if (depths[index] < 0.0f) {
            throw std::invalid_argument(std::string(kOp) +
                                        ": initial depth must be non-negative, got " +
                                        std::to_string(depths[index]) + " at element " +
                                        std::to_string(index) + ".");
        }
    }

    requireRgbValues(referenceRgb, "reference");
    requireRgbValues(sourceRgb, "source");

    // The evidence is a statistic over the sampler, not a differentiable value: the
    // reference is read where it already is, and the source is copied only when it
    // carries a gradient the warp would otherwise record. The output is assembled from
    // floats, so a caller holding autograd tensors still gets a detached leaf back.
    const float* colour = referenceRgb.data();
    const Tensor sourceImage = sourceRgb.requiresGrad() ? sourceRgb.detach() : sourceRgb;

    const std::int64_t height = referenceRgb.size(1);
    const std::int64_t width = referenceRgb.size(2);
    const std::int64_t grid = height * width;
    std::vector<float> values(static_cast<std::size_t>(kStereoEvidenceChannels * grid), 0.0f);

    for (std::int64_t hypothesis = 0; hypothesis < kStereoEvidenceHypotheses; ++hypothesis) {
        const CalibratedWarp warped = warpCalibrated(
            sourceImage, scaledDepth(initialDepth, kInverseDepthScales[hypothesis]), reference,
            source);
        const float* sampled = warped.values.data();
        const float* support = warped.valid.data();
        float* cost = values.data() + hypothesis * grid;
        float* mask = values.data() + (kStereoEvidenceHypotheses + hypothesis) * grid;
        for (std::int64_t pixel = 0; pixel < grid; ++pixel) {
            mask[pixel] = support[pixel]; // the warp mask is already exactly 0 or 1
            if (support[pixel] == 0.0f) {
                continue; // no sample: the cost stays exactly zero
            }
            double total = 0.0;
            for (std::int64_t channel = 0; channel < 3; ++channel) {
                total += std::fabs(static_cast<double>(colour[channel * grid + pixel]) -
                                   static_cast<double>(sampled[channel * grid + pixel]));
            }
            cost[pixel] = static_cast<float>(total / 3.0);
        }
    }

    return Tensor::fromData(Shape{kStereoEvidenceChannels, height, width}, std::move(values));
}

} // namespace arcmesh::nn
