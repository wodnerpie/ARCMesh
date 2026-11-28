#include "geometry/sweep.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace arcmesh {
namespace {

// Rec. 709 weights applied to linear-light RGB.
constexpr double kLuminanceR = 0.2126;
constexpr double kLuminanceG = 0.7152;
constexpr double kLuminanceB = 0.0722;

[[nodiscard]] double luminance(const float* rgb)
{
    return kLuminanceR * rgb[0] + kLuminanceG * rgb[1] + kLuminanceB * rgb[2];
}

// Samples within this many pixels of the inclusive domain boundary are
// clamped instead of rejected, so float-vs-double rounding of a projected
// coordinate cannot flip sample validity between CPU and GPU paths.
constexpr double kSampleEdgeEpsilon = 1e-4;

// Bilinear sample at pixel-center coordinates; the inclusive valid domain is
// [0, width-1] x [0, height-1].
[[nodiscard]] bool sampleLuminance(const SweepImage& image, double u, double v, double& out)
{
    if (!std::isfinite(u) || !std::isfinite(v)) {
        return false;
    }
    const double maxX = static_cast<double>(image.width - 1);
    const double maxY = static_cast<double>(image.height - 1);
    if (u < -kSampleEdgeEpsilon || v < -kSampleEdgeEpsilon || u > maxX + kSampleEdgeEpsilon ||
        v > maxY + kSampleEdgeEpsilon) {
        return false;
    }
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const auto x0 = static_cast<std::uint32_t>(std::floor(u));
    const auto y0 = static_cast<std::uint32_t>(std::floor(v));
    const auto x1 = std::min(x0 + 1, image.width - 1);
    const auto y1 = std::min(y0 + 1, image.height - 1);
    const double fx = u - static_cast<double>(x0);
    const double fy = v - static_cast<double>(y0);
    const float* p00 = image.pixels + (static_cast<std::size_t>(y0) * image.width + x0) * 3;
    const float* p01 = image.pixels + (static_cast<std::size_t>(y0) * image.width + x1) * 3;
    const float* p10 = image.pixels + (static_cast<std::size_t>(y1) * image.width + x0) * 3;
    const float* p11 = image.pixels + (static_cast<std::size_t>(y1) * image.width + x1) * 3;
    const double top = luminance(p00) * (1.0 - fx) + luminance(p01) * fx;
    const double bottom = luminance(p10) * (1.0 - fx) + luminance(p11) * fx;
    out = top * (1.0 - fy) + bottom * fy;
    return true;
}

// Bilinear depth over the valid entries of an occlusion map; unknown when no
// neighbor is valid.
[[nodiscard]] double sampleOcclusionDepth(const SweepSourceView& source, double u, double v,
                                          bool& known)
{
    known = false;
    if (source.occlusionDepth == nullptr || !std::isfinite(u) || !std::isfinite(v)) {
        return 0.0;
    }
    const double maxX = static_cast<double>(source.image.width - 1);
    const double maxY = static_cast<double>(source.image.height - 1);
    if (u < -kSampleEdgeEpsilon || v < -kSampleEdgeEpsilon || u > maxX + kSampleEdgeEpsilon ||
        v > maxY + kSampleEdgeEpsilon) {
        return 0.0;
    }
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const auto x0 = static_cast<std::uint32_t>(std::floor(u));
    const auto y0 = static_cast<std::uint32_t>(std::floor(v));
    const auto x1 = std::min(x0 + 1, source.image.width - 1);
    const auto y1 = std::min(y0 + 1, source.image.height - 1);
    const double fx = u - static_cast<double>(x0);
    const double fy = v - static_cast<double>(y0);
    const std::uint32_t corners[4][2] = {{x0, y0}, {x1, y0}, {x0, y1}, {x1, y1}};
    const double weights[4] = {(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy),
                               (1.0 - fx) * fy, fx * fy};
    double sum = 0.0;
    double weight = 0.0;
    for (int corner = 0; corner < 4; ++corner) {
        const auto& entry =
            source.occlusionDepth[static_cast<std::size_t>(corners[corner][1]) *
                                      source.image.width +
                                  corners[corner][0]];
        if (entry.valid && weights[corner] > 0.0) {
            sum += weights[corner] * entry.depth;
            weight += weights[corner];
        }
    }
    if (weight <= 0.0) {
        return 0.0;
    }
    known = true;
    return sum / weight;
}

void checkImageMatchesCamera(const Camera& camera, const SweepImage& image,
                             const char* what)
{
    if (image.pixels == nullptr) {
        throw std::invalid_argument(std::string(what) + " image has no pixels.");
    }
    if (image.width != camera.width || image.height != camera.height) {
        throw std::invalid_argument(std::string(what) +
                                    " image dimensions must match its camera.");
    }
}

void validateSweepInputs(const Camera& reference, const SweepImage& referenceImage,
                         const std::vector<SweepSourceView>& sources,
                         const SweepOptions& options)
{
    requireValidCamera(reference);
    checkImageMatchesCamera(reference, referenceImage, "Reference");
    if (sources.empty()) {
        throw std::invalid_argument("At least one source view is required.");
    }
    for (const auto& source : sources) {
        requireValidCamera(source.camera);
        checkImageMatchesCamera(source.camera, source.image, "Source");
    }
    if (!std::isfinite(options.minDepth) || options.minDepth <= 0.0) {
        throw std::invalid_argument("minDepth must be finite and positive.");
    }
    if (!std::isfinite(options.maxDepth) || options.maxDepth <= options.minDepth) {
        throw std::invalid_argument("maxDepth must be finite and greater than minDepth.");
    }
    if (options.planeCount < 2) {
        throw std::invalid_argument("planeCount must be at least 2.");
    }
    if (options.patchRadius < 1) {
        throw std::invalid_argument("patchRadius must be at least 1.");
    }
    if (options.minSupport < 1) {
        throw std::invalid_argument("minSupport must be at least 1.");
    }
    if (!std::isfinite(options.flatVarianceEpsilon) || options.flatVarianceEpsilon < 0.0) {
        throw std::invalid_argument("flatVarianceEpsilon must be finite and non-negative.");
    }
    if (!std::isfinite(options.occlusionMargin) || options.occlusionMargin < 0.0 ||
        options.occlusionMargin >= 1.0) {
        throw std::invalid_argument("occlusionMargin must be finite and in [0, 1).");
    }
}

} // namespace

double sampleSourceDepth(const SweepSourceView& source, double u, double v, bool& known)
{
    return sampleOcclusionDepth(source, u, v, known);
}

ReferencePatch makeReferencePatch(const Camera& reference, const SweepImage& referenceImage,
                                  std::uint32_t patchRadius, double flatVarianceEpsilon,
                                  std::uint32_t x, std::uint32_t y)
{
    ReferencePatch patch;
    patch.x = x;
    patch.y = y;
    patch.radius = patchRadius;
    const std::uint32_t radius = patchRadius;
    if (x < radius || x >= reference.width - radius || y < radius ||
        y >= reference.height - radius) {
        patch.border = true;
        return patch;
    }
    const std::size_t patchSize = static_cast<std::size_t>(2 * radius + 1) * (2 * radius + 1);
    patch.samples.assign(patchSize, 0.0);
    double sum = 0.0;
    for (std::int32_t dy = -static_cast<std::int32_t>(radius);
         dy <= static_cast<std::int32_t>(radius); ++dy) {
        for (std::int32_t dx = -static_cast<std::int32_t>(radius);
             dx <= static_cast<std::int32_t>(radius); ++dx) {
            double value = 0.0;
            const bool ok = sampleLuminance(referenceImage, static_cast<double>(x) + dx,
                                            static_cast<double>(y) + dy, value);
            if (!ok) {
                throw std::logic_error("Interior reference patch left the image.");
            }
            const auto index =
                static_cast<std::size_t>(dy + static_cast<std::int32_t>(radius)) *
                    (2 * radius + 1) +
                static_cast<std::size_t>(dx + static_cast<std::int32_t>(radius));
            patch.samples[index] = value;
            sum += value;
        }
    }
    patch.mean = sum / static_cast<double>(patchSize);
    double variance = 0.0;
    for (const double value : patch.samples) {
        const double delta = value - patch.mean;
        variance += delta * delta;
    }
    patch.variance = variance / static_cast<double>(patchSize);
    patch.flat = patch.variance < flatVarianceEpsilon;
    return patch;
}

HypothesisScore scoreDepthHypothesis(const Camera& reference, const ReferencePatch& patch,
                                     const std::vector<SweepSourceView>& sources,
                                     const SweepOptions& options, double depth)
{
    HypothesisScore score;
    const auto unprojected =
        unproject(reference, static_cast<double>(patch.x), static_cast<double>(patch.y), depth);
    if (!unprojected.valid) {
        return score;
    }
    const std::uint32_t radius = options.patchRadius;
    const std::size_t patchSize = static_cast<std::size_t>(2 * radius + 1) * (2 * radius + 1);
    thread_local std::vector<double> sourcePatch;
    sourcePatch.assign(patchSize, 0.0);
    const double meanA = patch.mean;
    const double varA = patch.variance;
    double costSum = 0.0;
    std::uint32_t support = 0;
    std::uint32_t occluded = 0;
    for (const auto& source : sources) {
        const Vec3 cameraPoint = source.camera.worldToCamera.apply(unprojected.world);
        const auto projected = projectCamera(source.camera, cameraPoint);
        if (!projected.valid || !inImage(source.camera, projected.u, projected.v)) {
            continue;
        }
        if (options.occlusionCheck && source.occlusionDepth != nullptr) {
            bool known = false;
            const double occlusionDepth =
                sampleOcclusionDepth(source, projected.u, projected.v, known);
            if (known && occlusionDepth < cameraPoint.z * (1.0 - options.occlusionMargin)) {
                // The source sees a closer point along this ray:
                // the hypothesis is occluded there.
                ++occluded;
                continue;
            }
        }
        double sourceSum = 0.0;
        bool patchOk = true;
        for (std::int32_t dy = -static_cast<std::int32_t>(radius);
             dy <= static_cast<std::int32_t>(radius) && patchOk; ++dy) {
            for (std::int32_t dx = -static_cast<std::int32_t>(radius);
                 dx <= static_cast<std::int32_t>(radius); ++dx) {
                double value = 0.0;
                if (!sampleLuminance(source.image, projected.u + dx, projected.v + dy, value)) {
                    patchOk = false;
                    break;
                }
                const auto index =
                    static_cast<std::size_t>(dy + static_cast<std::int32_t>(radius)) *
                        (2 * radius + 1) +
                    static_cast<std::size_t>(dx + static_cast<std::int32_t>(radius));
                sourcePatch[index] = value;
                sourceSum += value;
            }
        }
        if (!patchOk) {
            continue;
        }
        const double meanB = sourceSum / static_cast<double>(patchSize);
        double varB = 0.0;
        double cross = 0.0;
        for (std::size_t index = 0; index < patchSize; ++index) {
            const double deltaB = sourcePatch[index] - meanB;
            varB += deltaB * deltaB;
            cross += (patch.samples[index] - meanA) * deltaB;
        }
        varB /= static_cast<double>(patchSize);
        cross /= static_cast<double>(patchSize);
        if (varB < options.flatVarianceEpsilon) {
            // Flat source patch cannot confirm the hypothesis.
            continue;
        }
        const double ncc = std::clamp(cross / std::sqrt(varA * varB), -1.0, 1.0);
        costSum += 1.0 - ncc;
        ++support;
    }
    if (support == 0) {
        return score;
    }
    score.cost = costSum / static_cast<double>(support);
    score.support = support;
    score.occluded = occluded;
    return score;
}

HypothesisScore scorePlaneHypothesis(const Camera& reference, const ReferencePatch& patch,
                                     const std::vector<SweepSourceView>& sources,
                                     const SweepOptions& options, const Vec3& normal, double d)
{
    HypothesisScore score;
    if (!isFinite(normal) || !std::isfinite(d) || d <= 0.0) {
        return score;
    }
    const std::uint32_t radius = options.patchRadius;
    const std::size_t patchSize = static_cast<std::size_t>(2 * radius + 1) * (2 * radius + 1);
    thread_local std::vector<double> sourcePatch;
    sourcePatch.assign(patchSize, 0.0);
    const double meanA = patch.mean;
    const double varA = patch.variance;
    double costSum = 0.0;
    std::uint32_t support = 0;
    std::uint32_t occluded = 0;
    for (const auto& source : sources) {
        double sourceSum = 0.0;
        bool patchOk = true;
        for (std::int32_t dy = -static_cast<std::int32_t>(radius);
             dy <= static_cast<std::int32_t>(radius) && patchOk; ++dy) {
            for (std::int32_t dx = -static_cast<std::int32_t>(radius);
                 dx <= static_cast<std::int32_t>(radius); ++dx) {
                const auto ox = static_cast<std::uint32_t>(static_cast<std::int64_t>(patch.x) + dx);
                const auto oy = static_cast<std::uint32_t>(static_cast<std::int64_t>(patch.y) + dy);
                // Undistorted ray of the offset pixel (depth 1), then the
                // plane depth along that ray.
                const auto rayPoint = unproject(reference, static_cast<double>(ox),
                                                static_cast<double>(oy), 1.0);
                if (!rayPoint.valid) {
                    patchOk = false;
                    break;
                }
                const Vec3 ray = rayPoint.camera; // z component exactly 1
                const double denominator = dot(normal, ray);
                if (!std::isfinite(denominator) || denominator <= 1e-9) {
                    patchOk = false;
                    break;
                }
                const double offsetDepth = d / denominator;
                const auto point = unproject(reference, static_cast<double>(ox),
                                             static_cast<double>(oy), offsetDepth);
                if (!point.valid) {
                    patchOk = false;
                    break;
                }
                const Vec3 cameraPoint = source.camera.worldToCamera.apply(point.world);
                const auto projected = projectCamera(source.camera, cameraPoint);
                if (!projected.valid || !inImage(source.camera, projected.u, projected.v)) {
                    patchOk = false;
                    break;
                }
                if (options.occlusionCheck && source.occlusionDepth != nullptr) {
                    bool known = false;
                    const double occlusionDepth =
                        sampleOcclusionDepth(source, projected.u, projected.v, known);
                    if (known &&
                        occlusionDepth < cameraPoint.z * (1.0 - options.occlusionMargin)) {
                        ++occluded;
                        patchOk = false;
                        break;
                    }
                }
                double value = 0.0;
                if (!sampleLuminance(source.image, projected.u, projected.v, value)) {
                    patchOk = false;
                    break;
                }
                const auto index =
                    static_cast<std::size_t>(dy + static_cast<std::int32_t>(radius)) *
                        (2 * radius + 1) +
                    static_cast<std::size_t>(dx + static_cast<std::int32_t>(radius));
                sourcePatch[index] = value;
                sourceSum += value;
            }
        }
        if (!patchOk) {
            continue;
        }
        const double meanB = sourceSum / static_cast<double>(patchSize);
        double varB = 0.0;
        double cross = 0.0;
        for (std::size_t index = 0; index < patchSize; ++index) {
            const double deltaB = sourcePatch[index] - meanB;
            varB += deltaB * deltaB;
            cross += (patch.samples[index] - meanA) * deltaB;
        }
        varB /= static_cast<double>(patchSize);
        cross /= static_cast<double>(patchSize);
        if (varB < options.flatVarianceEpsilon) {
            continue;
        }
        const double ncc = std::clamp(cross / std::sqrt(varA * varB), -1.0, 1.0);
        costSum += 1.0 - ncc;
        ++support;
    }
    if (support == 0) {
        return score;
    }
    score.cost = costSum / static_cast<double>(support);
    score.support = support;
    score.occluded = occluded;
    return score;
}

SweepResult sweepPlanes(const Camera& reference, const SweepImage& referenceImage,
                        const std::vector<SweepSourceView>& sources,
                        const SweepOptions& options)
{
    validateSweepInputs(reference, referenceImage, sources, options);

    SweepResult result;
    result.width = reference.width;
    result.height = reference.height;
    result.stats.pixelCount = static_cast<std::size_t>(reference.width) * reference.height;

    // Hypothesis table: uniform in inverse depth over [1/maxDepth, 1/minDepth],
    // stored so that camera-z depths ascend from minDepth to maxDepth.
    const double rhoMin = 1.0 / options.maxDepth;
    const double rhoMax = 1.0 / options.minDepth;
    result.planeInverseDepths.resize(options.planeCount);
    result.planeDepths.resize(options.planeCount);
    for (std::uint32_t k = 0; k < options.planeCount; ++k) {
        const double fraction =
            static_cast<double>(k) / static_cast<double>(options.planeCount - 1);
        const double rho = rhoMax - (rhoMax - rhoMin) * fraction;
        result.planeInverseDepths[k] = rho;
        result.planeDepths[k] = 1.0 / rho;
        if (k > 0) {
            result.stats.maxPlaneStep =
                std::max(result.stats.maxPlaneStep, result.planeDepths[k] - result.planeDepths[k - 1]);
        }
    }

    result.pixels.assign(result.stats.pixelCount, SweepPixel{});

    for (std::uint32_t y = 0; y < reference.height; ++y) {
        for (std::uint32_t x = 0; x < reference.width; ++x) {
            SweepPixel& pixel = result.pixels[static_cast<std::size_t>(y) * reference.width + x];
            const ReferencePatch patch = makeReferencePatch(reference, referenceImage,
                                                           options.patchRadius,
                                                           options.flatVarianceEpsilon, x, y);
            if (patch.border) {
                ++result.stats.borderCount;
                continue;
            }
            if (patch.flat) {
                // Flat patch: reject rather than report a perfect match.
                ++result.stats.flatCount;
                continue;
            }

            double bestCost = std::numeric_limits<double>::infinity();
            double secondCost = std::numeric_limits<double>::infinity();
            std::uint32_t bestIndex = 0;
            std::uint32_t bestSupport = 0;
            for (std::uint32_t k = 0; k < options.planeCount; ++k) {
                const HypothesisScore score = scoreDepthHypothesis(reference, patch, sources,
                                                                   options, result.planeDepths[k]);
                if (score.support == 0) {
                    continue;
                }
                const double meanCost = score.cost;
                if (meanCost < bestCost) {
                    secondCost = bestCost;
                    bestCost = meanCost;
                    bestIndex = k;
                    bestSupport = score.support;
                } else if (meanCost < secondCost) {
                    secondCost = meanCost;
                }
            }

            if (bestSupport == 0 || bestSupport < options.minSupport) {
                ++result.stats.lowSupportCount;
                continue;
            }
            pixel.valid = true;
            pixel.planeIndex = bestIndex;
            pixel.depth = result.planeDepths[bestIndex];
            pixel.inverseDepth = result.planeInverseDepths[bestIndex];
            pixel.cost = bestCost;
            pixel.secondCost = std::isfinite(secondCost) ? secondCost : bestCost;
            pixel.support = bestSupport;
            ++result.stats.validCount;
            result.stats.meanCost += bestCost;
            result.stats.meanSupport += static_cast<double>(bestSupport);
        }
    }
    if (result.stats.validCount > 0) {
        result.stats.meanCost /= static_cast<double>(result.stats.validCount);
        result.stats.meanSupport /= static_cast<double>(result.stats.validCount);
    }
    return result;
}

DepthRange depthRangeFromPoints(const Camera& camera, const std::vector<Vec3>& points,
                                double lowQuantile, double highQuantile, double marginFraction)
{
    requireValidCamera(camera);
    if (!std::isfinite(lowQuantile) || !std::isfinite(highQuantile) || lowQuantile < 0.0 ||
        highQuantile > 1.0 || lowQuantile > highQuantile) {
        throw std::invalid_argument("Quantiles must satisfy 0 <= low <= high <= 1.");
    }
    if (!std::isfinite(marginFraction) || marginFraction < 0.0) {
        throw std::invalid_argument("marginFraction must be finite and non-negative.");
    }
    std::vector<double> depths;
    depths.reserve(points.size());
    for (const auto& point : points) {
        if (!isFinite(point)) {
            continue;
        }
        const auto projected = project(camera, point);
        if (projected.valid && inImage(camera, projected.u, projected.v)) {
            depths.push_back(projected.depth);
        }
    }
    DepthRange range;
    range.sampleCount = depths.size();
    if (depths.empty()) {
        return range;
    }
    std::sort(depths.begin(), depths.end());
    const auto quantile = [&](double q) {
        const double position = q * static_cast<double>(depths.size() - 1);
        const auto lower = static_cast<std::size_t>(std::floor(position));
        const double fraction = position - static_cast<double>(lower);
        const auto upper = std::min(lower + 1, depths.size() - 1);
        return depths[lower] * (1.0 - fraction) + depths[upper] * fraction;
    };
    const double low = quantile(lowQuantile);
    const double high = quantile(highQuantile);
    const double span = high - low;
    range.minDepth = std::max(low - marginFraction * span, minimumCameraDepth);
    range.maxDepth = high + marginFraction * span;
    return range;
}

} // namespace arcmesh
