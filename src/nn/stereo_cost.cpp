#include "nn/stereo_cost.h"

#include "nn/ops.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace arcmesh::nn {
namespace {

// The reference/source pair after the checks both cost functions share.
struct CheckedPair {
    std::int64_t channels = 0;
    std::int64_t height = 0;
    std::int64_t width = 0;
    std::int64_t validPixels = 0;
};

[[nodiscard]] CheckedPair checkPair(const Tensor& reference, const CalibratedWarp& warped,
                                    const char* op)
{
    if (!reference.valid() || reference.rank() != 3) {
        throw std::invalid_argument(std::string(op) + ": reference must be (C, H, W).");
    }
    if (!warped.values.valid() || !warped.valid.valid()) {
        throw std::invalid_argument(std::string(op) +
                                    ": warp values and mask must both be defined tensors.");
    }
    const std::int64_t channels = reference.size(0);
    const std::int64_t height = reference.size(1);
    const std::int64_t width = reference.size(2);
    if (channels <= 0 || height <= 0 || width <= 0) {
        throw std::invalid_argument(std::string(op) + ": reference " +
                                    detail::shapeTextFor(reference.shape()) +
                                    " has an empty extent.");
    }
    if (warped.values.shape() != reference.shape()) {
        throw std::invalid_argument(std::string(op) + ": warped values " +
                                    detail::shapeTextFor(warped.values.shape()) +
                                    " do not match the reference " +
                                    detail::shapeTextFor(reference.shape()) + ".");
    }
    const Shape grid{height, width};
    if (warped.valid.shape() != grid) {
        throw std::invalid_argument(std::string(op) + ": warp mask " +
                                    detail::shapeTextFor(warped.valid.shape()) +
                                    " is not the reference grid " + detail::shapeTextFor(grid) +
                                    ".");
    }
    if (warped.valid.requiresGrad()) {
        throw std::invalid_argument(std::string(op) +
                                    ": the warp mask must be detached; visibility is a flag, "
                                    "not a value to differentiate.");
    }
    detail::requireFinite(reference, op);
    detail::requireFinite(warped.values, op);
    detail::requireFinite(warped.valid, op);

    CheckedPair pair;
    pair.channels = channels;
    pair.height = height;
    pair.width = width;
    const float* mask = warped.valid.data();
    for (std::int64_t pixel = 0; pixel < height * width; ++pixel) {
        const float flag = mask[pixel];
        if (flag != 0.0f && flag != 1.0f) {
            throw std::invalid_argument(std::string(op) + ": warp mask must be exactly 0 or 1, got " +
                                        std::to_string(flag) + ".");
        }
        pair.validPixels += (flag == 1.0f) ? 1 : 0;
    }
    return pair;
}

} // namespace

Tensor groupwiseCorrelation(const Tensor& reference, const CalibratedWarp& warped,
                            std::int64_t groups)
{
    constexpr const char* kOp = "groupwiseCorrelation";
    const CheckedPair pair = checkPair(reference, warped, kOp);
    if (groups <= 0) {
        throw std::invalid_argument(std::string(kOp) + ": groups must be positive, got " +
                                    std::to_string(groups) + ".");
    }
    if (pair.channels % groups != 0) {
        throw std::invalid_argument(std::string(kOp) + ": " + std::to_string(groups) +
                                    " groups do not divide " + std::to_string(pair.channels) +
                                    " channels.");
    }
    const Tensor masked = mul(warped.values, warped.valid);
    const Tensor products = mul(reference, masked);
    const Tensor grouped = reshape(products, Shape{groups, pair.channels / groups, pair.height,
                                                  pair.width});
    return mean(grouped, 1);
}

PhotometricLoss maskedRgbCharbonnier(const Tensor& reference, const CalibratedWarp& warped)
{
    constexpr const char* kOp = "maskedRgbCharbonnier";
    constexpr float kEpsilon = 1e-3f;
    const CheckedPair pair = checkPair(reference, warped, kOp);
    if (pair.channels != 3) {
        throw std::invalid_argument(std::string(kOp) + ": needs 3 colour channels, got " +
                                    std::to_string(pair.channels) + ".");
    }
    if (pair.validPixels == 0) {
        throw std::invalid_argument("maskedRgbCharbonnier: no valid pixels.");
    }
    const Tensor residual = reference * warped.valid - warped.values * warped.valid;
    const Tensor squared = residual * residual;
    const Tensor root = exp(0.5f * log(squared + kEpsilon * kEpsilon));
    // Rationalize the subtraction so equal or masked pixels are exactly zero.
    const Tensor value = sum(squared / (root + kEpsilon)) /
                         (3.0f * static_cast<float>(pair.validPixels));
    return PhotometricLoss{value, pair.validPixels};
}

} // namespace arcmesh::nn
