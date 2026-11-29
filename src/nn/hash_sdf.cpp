#include "nn/hash_sdf.h"

#include "nn/ops.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh::nn {
namespace {

// Reasons are prefixed with the method, matching the encoder's message style.
constexpr const char* kGradientOperation = "HashSdf::spatialGradient";

// Splitmix-style seed mix, the same construction as the T031/T032 initialisers and the
// hash-grid tables: the same (seed, stream) always gives the same tensor.
[[nodiscard]] std::uint32_t mixSeed(std::uint32_t seed, std::uint32_t stream)
{
    std::uint32_t value = seed + stream * 0x9e3779b9u;
    value ^= value >> 16u;
    value *= 0x7feb352du;
    value ^= value >> 15u;
    value *= 0x846ca68bu;
    value ^= value >> 16u;
    return value;
}

// Seeded, exactly representable: the top 24 RNG bits mapped to [-scale, scale), so a
// value never depends on a library distribution implementation.
void fillUniformScaled(Tensor& tensor, std::uint32_t seed, float scale)
{
    std::mt19937 engine(seed);
    float* values = tensor.data();
    for (std::int64_t index = 0; index < tensor.numel(); ++index) {
        const auto unit = static_cast<float>(engine() >> 8) * (1.0f / 16777216.0f);
        values[index] = scale * (2.0f * unit - 1.0f);
    }
}

// One (N, 3) batch with a single axis taken from `side` and every other coordinate kept.
// `side` already holds the rounded float32 samples, so the point that is evaluated is
// exactly the sample the denominator is built from.
[[nodiscard]] std::vector<float> withAxis(const std::vector<float>& centre,
                                          const std::vector<float>& side, std::int64_t axis)
{
    std::vector<float> points(centre);
    for (std::size_t element = static_cast<std::size_t>(axis); element < points.size();
         element += 3) {
        points[element] = side[element];
    }
    return points;
}

} // namespace

HashSdf::HashSdf(const HashGridOptions& options, std::uint32_t seed)
    : encoder_(options, seed), seed_(seed)
{
    // The residual streams continue after the encoder's table streams, so no residual
    // tensor can repeat a table's initial values for the same seed.
    const auto featureWidth = static_cast<std::int64_t>(encoder_.levels().size()) *
                              encoder_.featuresPerLevel();
    const auto stream = static_cast<std::uint32_t>(encoder_.levels().size() + 1);
    featureWeight_ = Tensor::zeros({featureWidth, kHiddenWidth}, true);
    pointWeight_ = Tensor::zeros({3, kHiddenWidth}, true);
    hiddenBias_ = Tensor::zeros({kHiddenWidth}, true);
    outputWeight_ = Tensor::zeros({kHiddenWidth, 1}, true);
    outputBias_ = Tensor::zeros({1}, true);
    // Hidden weights near zero and a small but nonzero output projection: the field starts
    // as the sphere, and the output weights are what carry a gradient from the first
    // backward pass into the hidden units and the tables in the first place.
    fillUniformScaled(featureWeight_, mixSeed(seed_, stream), 0.1f);
    fillUniformScaled(pointWeight_, mixSeed(seed_, stream + 1u), 0.1f);
    fillUniformScaled(outputWeight_, mixSeed(seed_, stream + 2u), 0.05f);
    // hiddenBias_ and outputBias_ keep their zeros: any offset in the output bias would
    // move the whole surface, and a hidden bias has nothing to break here yet.
}

Tensor HashSdf::evaluate(const Tensor& normalizedPoints) const
{
    // encode() owns the (N, 3) shape, size, closed-box and finiteness contract, so the
    // base term of the positional part is checked exactly once, there.
    const Tensor encoded = encoder_.encode(normalizedPoints);
    const Tensor offset = normalizedPoints - kCenter; // (N, 3)
    const Tensor squared = sum(offset * offset, 1, true); // (N, 1)
    const Tensor distance = exp(0.5f * log(squared + kNormEpsilon));
    const Tensor base = distance - kRadius;
    const Tensor hidden = tanh(matmul(encoded, featureWeight_) +
                               matmul(normalizedPoints, pointWeight_) + hiddenBias_);
    const Tensor residual = matmul(hidden, outputWeight_) + outputBias_;
    return base + residual;
}

Tensor HashSdf::spatialGradient(const Tensor& normalizedPoints, float step) const
{
    if (!std::isfinite(step) || !(step > 0.0f)) {
        throw std::invalid_argument(std::string(kGradientOperation) +
                                    ": the finite difference step must be finite and positive, "
                                    "got " +
                                    std::to_string(step) + '.');
    }
    if (!normalizedPoints.valid() || normalizedPoints.rank() != 2 ||
        normalizedPoints.size(1) != 3 || normalizedPoints.size(0) < 1) {
        throw std::invalid_argument(
            std::string(kGradientOperation) + " expects (N, 3) normalized positions, got " +
            detail::shapeTextFor(normalizedPoints.valid() ? normalizedPoints.shape() : Shape{}));
    }
    const std::int64_t count = normalizedPoints.size(0);
    const float* source = normalizedPoints.data();
    const auto elements = static_cast<std::size_t>(count * 3);
    std::vector<float> centre(source, source + elements);
    std::vector<float> upper(elements, 0.0f);
    std::vector<float> lower(elements, 0.0f);
    for (std::int64_t index = 0; index < count; ++index) {
        for (std::int64_t axis = 0; axis < 3; ++axis) {
            const std::size_t element = static_cast<std::size_t>(index * 3 + axis);
            const float value = centre[element];
            if (!std::isfinite(value)) {
                throw std::domain_error(std::string(kGradientOperation) + ": position " +
                                        std::to_string(index) + " axis " + std::to_string(axis) +
                                        " is not finite, got " + std::to_string(value) + '.');
            }
            // Both samples have to be float32 numbers distinct from the coordinate. A step
            // below half an ulp of the coordinate rounds back onto it, and the difference
            // would then measure the rounding instead of the field, which is a zero
            // derivative by accident rather than a small one.
            const float high = value + step;
            const float low = value - step;
            if (high == value || low == value) {
                throw std::invalid_argument(
                    std::string(kGradientOperation) + ": position " + std::to_string(index) +
                    " axis " + std::to_string(axis) + " at " + std::to_string(value) +
                    " cannot be moved to a distinct float32 sample by step " +
                    std::to_string(step) +
                    "; the requested difference is below that coordinate's resolution.");
            }
            upper[element] = high;
            lower[element] = low;
        }
    }
    // Refuse rather than clip: a clipped sample is a one-sided difference of a different
    // point, which is not the operator this method claims to be. The rounded samples decide,
    // so the check agrees with the coordinates that are actually evaluated.
    for (std::size_t element = 0; element < elements; ++element) {
        if (lower[element] < 0.0f || upper[element] > 1.0f) {
            throw std::invalid_argument(
                std::string(kGradientOperation) + ": position " +
                std::to_string(static_cast<std::int64_t>(element / 3)) + " axis " +
                std::to_string(static_cast<std::int64_t>(element % 3)) + " at " +
                std::to_string(centre[element]) + " leaves the closed box [0, 1] with step " +
                std::to_string(step) + ", its samples are " + std::to_string(lower[element]) +
                " and " + std::to_string(upper[element]) +
                "; central differences need both inside it.");
        }
    }
    std::vector<float> gradient(elements, 0.0f);
    for (std::int64_t axis = 0; axis < 3; ++axis) {
        const Tensor plus =
            evaluate(Tensor::fromData(Shape{count, 3}, withAxis(centre, upper, axis)));
        const Tensor minus =
            evaluate(Tensor::fromData(Shape{count, 3}, withAxis(centre, lower, axis)));
        const float* plusValues = plus.data();
        const float* minusValues = minus.data();
        for (std::int64_t index = 0; index < count; ++index) {
            const std::size_t element = static_cast<std::size_t>(index * 3 + axis);
            // The distance the two samples actually have, in double. Rounding the coordinate
            // moves both samples unevenly, so the nominal 2 * step is a different divisor once
            // the coordinate's resolution is comparable to the step.
            const double denominator =
                static_cast<double>(upper[element]) - static_cast<double>(lower[element]);
            gradient[element] = static_cast<float>(
                (static_cast<double>(plusValues[index]) -
                 static_cast<double>(minusValues[index])) /
                denominator);
        }
    }
    return Tensor::fromData(Shape{count, 3}, std::move(gradient));
}

std::vector<Tensor*> HashSdf::parameters()
{
    std::vector<Tensor*> parameters = encoder_.parameters();
    parameters.reserve(parameters.size() + 5);
    parameters.push_back(&featureWeight_);
    parameters.push_back(&pointWeight_);
    parameters.push_back(&hiddenBias_);
    parameters.push_back(&outputWeight_);
    parameters.push_back(&outputBias_);
    return parameters;
}

} // namespace arcmesh::nn
