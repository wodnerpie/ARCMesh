#include "nn/warp.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh::nn {
namespace {

constexpr const char* kOp = "warpCalibrated";

// The frozen discrete half of one reference pixel's warp, plus the analytic depth
// derivative. `valid == false` is the masked pixel: forward writes 0 and backward
// skips it, so neither can produce a partial sample across the mask.
struct PixelPlan {
    std::int64_t u0 = 0;
    std::int64_t v0 = 0;
    double fx = 0.0;
    double fy = 0.0;
    double duDepth = 0.0;
    double dvDepth = 0.0;
    bool valid = false;
};

// The four source cells of a valid plan and their bilinear weights. dU and dV
// differentiate the weights with respect to the projected coordinate, which is the
// derivative with respect to the fraction because the cell indices are constant.
struct Bilinear {
    std::int64_t offset[4]{};
    double weight[4]{};
    double dU[4]{};
    double dV[4]{};
};

[[nodiscard]] Bilinear bilinearOf(const PixelPlan& plan, std::int64_t width,
                                  std::int64_t height)
{
    // Last row and column repeat their own pixel: a border sample stays in the
    // feature map, and the duplicated weights cancel in the coordinate derivative.
    const std::int64_t u1 = std::min(plan.u0 + 1, width - 1);
    const std::int64_t v1 = std::min(plan.v0 + 1, height - 1);
    Bilinear sample;
    sample.offset[0] = plan.v0 * width + plan.u0;
    sample.offset[1] = plan.v0 * width + u1;
    sample.offset[2] = v1 * width + plan.u0;
    sample.offset[3] = v1 * width + u1;
    sample.weight[0] = (1.0 - plan.fx) * (1.0 - plan.fy);
    sample.weight[1] = plan.fx * (1.0 - plan.fy);
    sample.weight[2] = (1.0 - plan.fx) * plan.fy;
    sample.weight[3] = plan.fx * plan.fy;
    sample.dU[0] = -(1.0 - plan.fy);
    sample.dU[1] = 1.0 - plan.fy;
    sample.dU[2] = -plan.fy;
    sample.dU[3] = plan.fy;
    sample.dV[0] = -(1.0 - plan.fx);
    sample.dV[1] = -plan.fx;
    sample.dV[2] = 1.0 - plan.fx;
    sample.dV[3] = plan.fx;
    return sample;
}

// One reference pixel through the calibrated warp. Every failure below is a masked
// pixel, not an error: the depth gate keeps an unrepresentable ray away from the
// projection, and inImage applies the inclusive centre bound.
[[nodiscard]] PixelPlan planPixel(std::int64_t x, std::int64_t y, double depth,
                                  const Camera& reference, const Camera& source,
                                  const Rigid3& sourceFromReference, bool depthGradient)
{
    PixelPlan plan;
    if (!(std::isfinite(depth) && depth > minimumCameraDepth)) {
        return plan;
    }
    const UnprojectedPoint ray =
        unproject(reference, static_cast<double>(x), static_cast<double>(y), 1.0);
    if (!ray.valid) {
        return plan;
    }
    const Vec3 direction = sourceFromReference.rotation * ray.camera;
    const Vec3 cameraPoint = direction * depth + sourceFromReference.translation;
    const ProjectedPoint projected = projectCamera(source, cameraPoint);
    if (!projected.valid || !inImage(source, projected.u, projected.v)) {
        return plan;
    }
    plan.u0 = static_cast<std::int64_t>(std::floor(projected.u));
    plan.v0 = static_cast<std::int64_t>(std::floor(projected.v));
    plan.fx = projected.u - static_cast<double>(plan.u0);
    plan.fy = projected.v - static_cast<double>(plan.v0);
    if (depthGradient) {
        const auto jacobian = projectionJacobianCamera(source, cameraPoint);
        plan.duDepth = dot({jacobian.m[0][0], jacobian.m[0][1], jacobian.m[0][2]}, direction);
        plan.dvDepth = dot({jacobian.m[1][0], jacobian.m[1][1], jacobian.m[1][2]}, direction);
        if (!std::isfinite(plan.duDepth) || !std::isfinite(plan.dvDepth)) {
            throw std::domain_error("warpCalibrated: non-finite depth Jacobian.");
        }
    }
    plan.valid = true;
    return plan;
}

void requireCameraOf(const Camera& camera, const char* name)
{
    std::string error;
    if (!validateCamera(camera, &error)) {
        throw std::invalid_argument(std::string(kOp) + ": invalid " + name +
                                    " camera: " + error);
    }
}

} // namespace

CalibratedWarp warpCalibrated(const Tensor& sourceFeatures, const Tensor& referenceDepth,
                              const Camera& reference, const Camera& source)
{
    requireCameraOf(reference, "reference");
    requireCameraOf(source, "source");

    if (!sourceFeatures.valid() || sourceFeatures.rank() != 3) {
        throw std::invalid_argument(std::string(kOp) +
                                    ": source features must be (C, Hs, Ws).");
    }
    if (!referenceDepth.valid() || referenceDepth.rank() != 2) {
        throw std::invalid_argument(std::string(kOp) +
                                    ": reference depth must be (Hr, Wr).");
    }
    detail::requireFinite(sourceFeatures, kOp);
    detail::requireFinite(referenceDepth, kOp);
    const std::int64_t channels = sourceFeatures.size(0);
    const std::int64_t sourceHeight = sourceFeatures.size(1);
    const std::int64_t sourceWidth = sourceFeatures.size(2);
    const std::int64_t height = referenceDepth.size(0);
    const std::int64_t width = referenceDepth.size(1);
    if (channels <= 0) {
        throw std::invalid_argument(std::string(kOp) +
                                    ": source features need at least one channel, got " +
                                    detail::shapeTextFor(sourceFeatures.shape()));
    }
    if (sourceWidth != static_cast<std::int64_t>(source.width) ||
        sourceHeight != static_cast<std::int64_t>(source.height)) {
        throw std::invalid_argument(std::string(kOp) + ": source features " +
                                    detail::shapeTextFor(sourceFeatures.shape()) +
                                    " do not match the source camera " +
                                    std::to_string(source.width) + " x " +
                                    std::to_string(source.height));
    }
    if (width != static_cast<std::int64_t>(reference.width) ||
        height != static_cast<std::int64_t>(reference.height)) {
        throw std::invalid_argument(std::string(kOp) + ": reference depth " +
                                    detail::shapeTextFor(referenceDepth.shape()) +
                                    " does not match the reference camera " +
                                    std::to_string(reference.width) + " x " +
                                    std::to_string(reference.height));
    }

    const std::int64_t plane = sourceFeatures.numel() / channels;
    const Shape outputShape{channels, height, width};
    // The relative pose is fixed over the whole grid, so it is folded once.
    const Rigid3 sourceFromReference =
        source.worldToCamera.compose(reference.worldToCamera.inverse());
    // The plan is kept only when a backward pass could need it; an inference warp
    // pays for one scratch pixel instead of Hr * Wr.
    const bool depthGradient = referenceDepth.requiresGrad();
    const bool keepsPlan = sourceFeatures.requiresGrad() || depthGradient;
    std::vector<PixelPlan> plan(keepsPlan ? static_cast<std::size_t>(height * width)
                                          : std::size_t{0});
    std::vector<float> values(static_cast<std::size_t>(detail::numelOf(outputShape)), 0.0f);
    std::vector<float> mask(static_cast<std::size_t>(height * width), 0.0f);
    const float* features = sourceFeatures.data();
    const float* depths = referenceDepth.data();
    PixelPlan scratch;

    for (std::int64_t y = 0; y < height; ++y) {
        for (std::int64_t x = 0; x < width; ++x) {
            const std::int64_t pixel = y * width + x;
            PixelPlan& slot = keepsPlan ? plan[static_cast<std::size_t>(pixel)] : scratch;
            slot = planPixel(x, y, static_cast<double>(depths[pixel]), reference, source,
                             sourceFromReference, depthGradient);
            if (!slot.valid) {
                continue; // masked: the values and both gradients stay exactly zero
            }
            mask[static_cast<std::size_t>(pixel)] = 1.0f;
            const Bilinear sample = bilinearOf(slot, sourceWidth, sourceHeight);
            for (std::int64_t channel = 0; channel < channels; ++channel) {
                const float* channelFeatures = features + channel * plane;
                double sum = 0.0;
                for (int corner = 0; corner < 4; ++corner) {
                    sum += sample.weight[corner] *
                           static_cast<double>(channelFeatures[sample.offset[corner]]);
                }
                values[static_cast<std::size_t>((channel * height + y) * width + x)] =
                    static_cast<float>(sum);
            }
        }
    }

    auto backward = [plan = std::move(plan), sourceFeatures, referenceDepth, channels, height,
                     width, sourceWidth, sourceHeight,
                     plane](const std::vector<float>& gradOut) {
        const float* featureValues = sourceFeatures.data();
        float* featureGrad = nullptr;
        if (sourceFeatures.requiresGrad()) {
            featureGrad = detail::mutableGrad(*sourceFeatures.node()).data();
        }
        float* depthGrad = nullptr;
        if (referenceDepth.requiresGrad()) {
            depthGrad = detail::mutableGrad(*referenceDepth.node()).data();
        }
        for (std::int64_t y = 0; y < height; ++y) {
            for (std::int64_t x = 0; x < width; ++x) {
                const std::int64_t pixel = y * width + x;
                const PixelPlan& slot = plan[static_cast<std::size_t>(pixel)];
                if (!slot.valid) {
                    continue; // the masked forward pass owes no gradient
                }
                const Bilinear sample = bilinearOf(slot, sourceWidth, sourceHeight);
                double depthSlope = 0.0;
                for (std::int64_t channel = 0; channel < channels; ++channel) {
                    const float g = gradOut[static_cast<std::size_t>(
                        (channel * height + y) * width + x)];
                    if (g == 0.0f) {
                        continue; // both contributions below are proportional to g
                    }
                    const float* channelFeatures = featureValues + channel * plane;
                    double alongU = 0.0;
                    double alongV = 0.0;
                    for (int corner = 0; corner < 4; ++corner) {
                        const double value =
                            static_cast<double>(channelFeatures[sample.offset[corner]]);
                        alongU += sample.dU[corner] * value;
                        alongV += sample.dV[corner] * value;
                        if (featureGrad != nullptr) {
                            featureGrad[static_cast<std::size_t>(
                                channel * plane + sample.offset[corner])] +=
                                static_cast<float>(static_cast<double>(g) *
                                                   sample.weight[corner]);
                        }
                    }
                    depthSlope += static_cast<double>(g) *
                                  (alongU * slot.duDepth + alongV * slot.dvDepth);
                }
                if (depthGrad != nullptr) {
                    depthGrad[static_cast<std::size_t>(pixel)] +=
                        static_cast<float>(depthSlope);
                }
            }
        }
    };

    return CalibratedWarp{
        Tensor(detail::makeNode(outputShape, std::move(values),
                                {sourceFeatures, referenceDepth}, std::move(backward))),
        Tensor::fromData(Shape{height, width}, std::move(mask))};
}

} // namespace arcmesh::nn
