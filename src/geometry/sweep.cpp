#include "geometry/dense_workers.h"
#include "geometry/sweep.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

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

// Support-gate predicate sharing sampleLuminance's edge-epsilon domain above.
// The strict inImage() gate (in camera.cpp, unchanged for its many other
// callers) rejected offsets whose projected coordinate lands a rounding-dust
// distance outside [0, w-1]x[0, h-1] (e.g. v=-2.8e-14 at the top patch row),
// while the GPU float path accepts the same sample via its matching epsilon
// domain — flipping support/validity on one borderline pixel (mid-size parity:
// pixel (86,2), dy=-2 offset, far plane). Using the same epsilon domain here
// makes the gate consistent with the sample that follows it.
[[nodiscard]] bool inImageEps(const Camera& camera, double u, double v)
{
    if (camera.width == 0 || camera.height == 0 || !std::isfinite(u) || !std::isfinite(v)) {
        return false;
    }
    return u >= -kSampleEdgeEpsilon && v >= -kSampleEdgeEpsilon &&
           u <= static_cast<double>(camera.width - 1) + kSampleEdgeEpsilon &&
           v <= static_cast<double>(camera.height - 1) + kSampleEdgeEpsilon;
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
    const std::uint32_t radius = patch.radius;
    const std::size_t patchSize = static_cast<std::size_t>(2 * radius + 1) * (2 * radius + 1);
    thread_local std::vector<double> sourcePatch;
    sourcePatch.assign(patchSize, 0.0);
    const double meanA = patch.mean;
    const double varA = patch.variance;
    double costSum = 0.0;
    thread_local std::vector<double> sourceCosts;
    sourceCosts.clear();
    std::uint32_t support = 0;
    std::uint32_t occluded = 0;
    // Fronto-plane outward normal in world coordinates (-z of the
    // reference frame, transported by the inverse rotation), for the
    // centre-only facing test below.
    const Vec3 outwardWorld =
        -(transpose(reference.worldToCamera.rotation) * Vec3{0.0, 0.0, 1.0});
    for (const auto& source : sources) {
        const Vec3 cameraPoint = source.camera.worldToCamera.apply(unprojected.world);
        const auto projected = projectCamera(source.camera, cameraPoint);
        if (!projected.valid || !inImageEps(source.camera, projected.u, projected.v)) {
            continue;
        }
        if (options.planeFacingCheck &&
            dot(outwardWorld, source.camera.worldToCamera.center() - unprojected.world) <=
                0.0) {
            // The fronto plane faces away from this source at the centre:
            // same centre-only visibility convention as the occlusion test.
            ++occluded;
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
                // Warped sampling on the fronto-parallel hypothesis plane: the
                // offset pixel is unprojected at this depth (its own ray, same
                // camera-z) and projected into the source, so the source patch is
                // the plane-induced homography image of the reference patch. A
                // translated patch (projected centre + integer offset) coincides
                // with this only for parallel-axis cameras; under a rotated
                // (converging) source it samples the wrong neighbourhood and the
                // true plane scores near chance.
                const auto offsetPoint =
                    unproject(reference, static_cast<double>(patch.x) + dx,
                              static_cast<double>(patch.y) + dy, depth);
                if (!offsetPoint.valid) {
                    patchOk = false;
                    break;
                }
                const Vec3 offsetCamera =
                    source.camera.worldToCamera.apply(offsetPoint.world);
                const auto offsetProjected = projectCamera(source.camera, offsetCamera);
                if (!offsetProjected.valid || !inImageEps(source.camera, offsetProjected.u,
                                                          offsetProjected.v)) {
                    patchOk = false;
                    break;
                }
                double value = 0.0;
                if (!sampleLuminance(source.image, offsetProjected.u, offsetProjected.v,
                                     value)) {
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
        sourceCosts.push_back(1.0 - ncc);
        ++support;
    }
    if (support == 0) {
        return score;
    }
    if (options.bestSources > 1 && support > options.bestSources) {
        // Robust aggregation: mean of the smallest `bestSources` costs.
        // Sources are few (single digits in every caller), so a full sort
        // of the collected costs is simpler and cheaper than nth_element
        // bookkeeping here.
        std::vector<double> sorted = sourceCosts;
        std::sort(sorted.begin(), sorted.end());
        double kept = 0.0;
        for (std::uint32_t k = 0; k < options.bestSources; ++k) {
            kept += sorted[k];
        }
        score.cost = kept / static_cast<double>(options.bestSources);
    } else {
        score.cost = costSum / static_cast<double>(support);
    }
    score.support = support;
    score.occluded = occluded;
    return score;
}

HypothesisScore scorePlaneHypothesis(const Camera& reference, const ReferencePatch& patch,
                                     const std::vector<SweepSourceView>& sources,
                                     const SweepOptions& options, const Vec3& normal, double d,
                                     bool trimWorstSource, std::uint32_t bestSources)
{
    HypothesisScore score;
    if (!isFinite(normal) || !std::isfinite(d) || d <= 0.0) {
        return score;
    }
    const std::uint32_t radius = patch.radius;
    const std::size_t patchSize = static_cast<std::size_t>(2 * radius + 1) * (2 * radius + 1);
    thread_local std::vector<double> sourcePatch;
    sourcePatch.assign(patchSize, 0.0);
    const double meanA = patch.mean;
    const double varA = patch.variance;
    double costSum = 0.0;
    double worstCost = 0.0;
    thread_local std::vector<double> sourceCosts;
    sourceCosts.clear();
    std::uint32_t support = 0;
    std::uint32_t occluded = 0;
    // Outward plane normal in world coordinates (the convention above puts
    // `normal` pointing from the reference camera into the scene, so the
    // side a viewer sees is -normal transported by the inverse rotation).
    const Vec3 outwardWorld =
        -(transpose(reference.worldToCamera.rotation) * normal);
    for (const auto& source : sources) {
        const Vec3 sourceCentre =
            options.planeFacingCheck ? source.camera.worldToCamera.center() : Vec3{0.0, 0.0, 0.0};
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
                if (options.planeFacingCheck &&
                    dot(outwardWorld, sourceCentre - point.world) <= 0.0) {
                    // The plane faces away from this source at this offset:
                    // the source cannot see this surface element.
                    ++occluded;
                    patchOk = false;
                    break;
                }
                const Vec3 cameraPoint = source.camera.worldToCamera.apply(point.world);
                const auto projected = projectCamera(source.camera, cameraPoint);
                if (!projected.valid || !inImageEps(source.camera, projected.u, projected.v)) {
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
        const double cost = 1.0 - ncc;
        costSum += cost;
        worstCost = std::max(worstCost, cost);
        sourceCosts.push_back(cost);
        ++support;
    }
    if (support == 0) {
        return score;
    }
    if (bestSources > 1 && support > bestSources) {
        // Best-k aggregation takes precedence over trim-worst: with many
        // sources the number of occluded voters can exceed one.
        std::vector<double> sorted = sourceCosts;
        std::sort(sorted.begin(), sorted.end());
        double kept = 0.0;
        for (std::uint32_t k = 0; k < bestSources; ++k) {
            kept += sorted[k];
        }
        score.cost = kept / static_cast<double>(bestSources);
    } else {
        score.cost = trimWorstSource && support >= 3
                         ? (costSum - worstCost) / static_cast<double>(support - 1)
                         : costSum / static_cast<double>(support);
    }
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


    // Per-pixel outcome codes for the statistics reduction below. The pixel
    // loop is parallel over rows; every pixel is computed by exactly one
    // worker through the serial code path, and the floating-point means are
    // reduced afterwards in row-major order (the serial accumulation order),
    // so results and statistics are identical to the serial loop.
    enum Outcome : std::uint8_t {
        kBorder = 0,
        kFlat = 1,
        kLowSupport = 2,
        kValid = 3,
        kWideValid = 4,
        kWideLowSupport = 5,
    };
    std::vector<std::uint8_t> outcome(result.stats.pixelCount, kLowSupport);

    auto processPixel = [&](std::uint32_t x, std::uint32_t y) {
        const std::size_t index = static_cast<std::size_t>(y) * reference.width + x;
        SweepPixel& pixel = result.pixels[index];
        ReferencePatch patch = makeReferencePatch(reference, referenceImage,
                                                  options.patchRadius,
                                                  options.flatVarianceEpsilon, x, y);
        if (patch.border) {
            outcome[index] = kBorder;
            return;
        }
        bool wideUsed = false;
        if (patch.flat) {
            if (options.widePatchFallback) {
                // Quarantined experiment: retry once with a larger square. It is opt-in
                // because the cached sneakers run showed a neutral final mesh.
                const std::uint32_t wideRadius = std::min<std::uint32_t>(
                    8, std::max<std::uint32_t>(options.patchRadius * 2,
                                               options.patchRadius + 2));
                ReferencePatch wide = makeReferencePatch(reference, referenceImage, wideRadius,
                                                         options.flatVarianceEpsilon, x, y);
                if (!wide.border && !wide.flat) {
                    patch = std::move(wide);
                    wideUsed = true;
                } else {
                    outcome[index] = kFlat;
                    return;
                }
            } else {
                // Historical behavior: flat patch is rejected rather than reported as a
                // perfect match.
                outcome[index] = kFlat;
                return;
            }
        }

        double bestCost = std::numeric_limits<double>::infinity();
        double secondCost = std::numeric_limits<double>::infinity();
        std::uint32_t bestIndex = 0;
        std::uint32_t bestSupport = 0;
        for (std::uint32_t k = 0; k < options.planeCount; ++k) {
            const HypothesisScore score =
                scoreDepthHypothesis(reference, patch, sources, options,
                                     result.planeDepths[k]);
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
            outcome[index] = wideUsed ? kWideLowSupport : kLowSupport;
            return;
        }
        pixel.valid = true;
        pixel.planeIndex = bestIndex;
        pixel.depth = result.planeDepths[bestIndex];
        pixel.inverseDepth = result.planeInverseDepths[bestIndex];
        pixel.cost = bestCost;
        pixel.secondCost = std::isfinite(secondCost) ? secondCost : bestCost;
        pixel.support = bestSupport;
        outcome[index] = wideUsed ? kWideValid : kValid;
    };

    const auto workers = detail::denseWorkerCount(result.stats.pixelCount);
    if (workers == 1) {
        for (std::uint32_t y = 0; y < reference.height; ++y) {
            for (std::uint32_t x = 0; x < reference.width; ++x) {
                processPixel(x, y);
            }
        }
    } else {
        std::atomic<std::uint32_t> nextRow{0};
        std::vector<std::exception_ptr> errors(workers);
        auto worker = [&](std::size_t slot) {
            try {
                for (;;) {
                    const std::uint32_t row = nextRow.fetch_add(1);
                    if (row >= reference.height) {
                        break;
                    }
                    for (std::uint32_t x = 0; x < reference.width; ++x) {
                        processPixel(x, row);
                    }
                }
            } catch (...) {
                errors[slot] = std::current_exception();
            }
        };
        detail::runDenseTeam(workers, worker);
        for (const auto& error : errors) {
            if (error != nullptr) {
                std::rethrow_exception(error);
            }
        }
    }

    // Serial statistics reduction in row-major order: integer counts are
    // exact under any order, and the floating-point sums accumulate the
    // stored per-pixel values in the same sequence as the serial loop.
    for (std::size_t index = 0; index < outcome.size(); ++index) {
        switch (outcome[index]) {
            case kBorder:
                ++result.stats.borderCount;
                break;
            case kFlat:
                ++result.stats.flatCount;
                break;
            case kLowSupport:
                ++result.stats.lowSupportCount;
                break;
            case kWideLowSupport:
                ++result.stats.widePatchCount;
                ++result.stats.lowSupportCount;
                break;
            case kValid:
            case kWideValid:
                if (outcome[index] == kWideValid) {
                    ++result.stats.widePatchCount;
                }
                ++result.stats.validCount;
                result.stats.meanCost += result.pixels[index].cost;
                result.stats.meanSupport += static_cast<double>(result.pixels[index].support);
                break;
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

namespace {

[[nodiscard]] double quantileSorted(const std::vector<double>& sorted, double q)
{
    const double position = q * static_cast<double>(sorted.size() - 1);
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const double fraction = position - static_cast<double>(lower);
    const auto upper = std::min(lower + 1, sorted.size() - 1);
    return sorted[lower] * (1.0 - fraction) + sorted[upper] * fraction;
}

[[nodiscard]] double medianOf(std::vector<double> values)
{
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    return quantileSorted(values, 0.5);
}

void applyMargin(double& minimum, double& maximum, double marginFraction)
{
    const double span = maximum - minimum;
    minimum = std::max(minimum - marginFraction * span, minimumCameraDepth);
    maximum = maximum + marginFraction * span;
}

} // namespace

DepthSummary summarizeDepths(std::vector<double> depths)
{
    depths.erase(std::remove_if(depths.begin(), depths.end(),
                                [](double value) {
                                    return !std::isfinite(value) ||
                                           value <= minimumCameraDepth;
                                }),
                 depths.end());
    DepthSummary summary;
    summary.samples = depths.size();
    if (depths.empty()) {
        return summary;
    }
    std::sort(depths.begin(), depths.end());
    summary.minDepth = depths.front();
    summary.maxDepth = depths.back();
    summary.q05 = quantileSorted(depths, 0.05);
    summary.q25 = quantileSorted(depths, 0.25);
    summary.q50 = quantileSorted(depths, 0.50);
    summary.q75 = quantileSorted(depths, 0.75);
    summary.q95 = quantileSorted(depths, 0.95);
    return summary;
}

DepthConsensus depthConsensus(const std::vector<DepthSummary>& summaries,
                              const DepthConsensusOptions& options)
{
    if (!std::isfinite(options.marginFraction) || options.marginFraction < 0.0 ||
        !std::isfinite(options.fenceIqrMultiplier) || options.fenceIqrMultiplier < 0.0 ||
        !std::isfinite(options.minimumCoverage) || options.minimumCoverage < 0.0 ||
        options.minimumCoverage > 1.0 || options.minimumViewSamples == 0 ||
        options.minimumGlobalViews == 0) {
        throw std::invalid_argument("Depth consensus options are invalid.");
    }
    DepthConsensus consensus;
    std::vector<double> allLows;
    std::vector<double> allHighs;
    std::vector<double> lows;
    std::vector<double> highs;
    for (const DepthSummary& summary : summaries) {
        if (summary.samples == 0) {
            continue;
        }
        ++consensus.viewsWithSamples;
        allLows.push_back(summary.q05);
        allHighs.push_back(summary.q95);
        if (summary.samples >= options.minimumViewSamples) {
            ++consensus.admittedViews;
            lows.push_back(summary.q05);
            highs.push_back(summary.q95);
        }
    }
    if (consensus.viewsWithSamples == 0) {
        consensus.weak = true;
        consensus.fallback = "no view has a finite positive in-image sparse depth";
        return consensus;
    }
    if (consensus.admittedViews < options.minimumGlobalViews) {
        // Documented fallback: too few views to estimate a cross-view
        // distribution. Use the union of the per-view quintiles.
        consensus.weak = true;
        consensus.fallback = "fewer than the minimum admitted views";
        consensus.globalCoreMin = *std::min_element(allLows.begin(), allLows.end());
        consensus.globalCoreMax = *std::max_element(allHighs.begin(), allHighs.end());
        consensus.globalMin = consensus.globalCoreMin;
        consensus.globalMax = consensus.globalCoreMax;
        applyMargin(consensus.globalMin, consensus.globalMax, options.marginFraction);
        return consensus;
    }
    const auto fence = [&options](const std::vector<double>& values) {
        // The quintile pools are in view order, not sorted order; sorting a
        // copy first is load-bearing (an early contaminated view would
        // otherwise sit exactly on a quartile interpolation index).
        std::vector<double> sorted = values;
        std::sort(sorted.begin(), sorted.end());
        const double q1 = quantileSorted(sorted, 0.25);
        const double q3 = quantileSorted(sorted, 0.75);
        const double iqr = q3 - q1;
        return std::pair<double, double>{q1 - options.fenceIqrMultiplier * iqr,
                                         q3 + options.fenceIqrMultiplier * iqr};
    };
    const auto [lowFenceMin, lowFenceMax] = fence(lows);
    const auto [highFenceMin, highFenceMax] = fence(highs);
    std::vector<double> retainedLows;
    std::vector<double> retainedHighs;
    for (const double value : lows) {
        if (value >= lowFenceMin && value <= lowFenceMax) {
            retainedLows.push_back(value);
        }
    }
    for (const double value : highs) {
        if (value >= highFenceMin && value <= highFenceMax) {
            retainedHighs.push_back(value);
        }
    }
    consensus.retainedLowViews = retainedLows.size();
    consensus.retainedHighViews = retainedHighs.size();
    if (retainedLows.empty() || retainedHighs.empty()) {
        consensus.weak = true;
        consensus.fallback = "the Tukey far-out fence removed every quintile pool";
        consensus.globalCoreMin = medianOf(lows);
        consensus.globalCoreMax = medianOf(highs);
    } else {
        consensus.globalCoreMin = *std::min_element(retainedLows.begin(), retainedLows.end());
        consensus.globalCoreMax = *std::max_element(retainedHighs.begin(), retainedHighs.end());
    }
    if (!(consensus.globalCoreMax > consensus.globalCoreMin) ||
        !std::isfinite(consensus.globalCoreMin) || !std::isfinite(consensus.globalCoreMax)) {
        consensus.weak = true;
        consensus.fallback = "degenerate retained quintiles";
        consensus.globalCoreMin = medianOf(lows);
        consensus.globalCoreMax = medianOf(highs);
    }
    if (!(consensus.globalCoreMax > consensus.globalCoreMin) ||
        !std::isfinite(consensus.globalCoreMin) || !std::isfinite(consensus.globalCoreMax)) {
        consensus.weak = true;
        consensus.fallback = "union fallback after degenerate medians";
        consensus.globalCoreMin = *std::min_element(lows.begin(), lows.end());
        consensus.globalCoreMax = *std::max_element(highs.begin(), highs.end());
    }
    consensus.globalMin = consensus.globalCoreMin;
    consensus.globalMax = consensus.globalCoreMax;
    applyMargin(consensus.globalMin, consensus.globalMax, options.marginFraction);
    return consensus;
}

RobustViewRange robustViewRange(const std::vector<double>& depths,
                                const DepthSummary& summary,
                                const DepthConsensus& consensus,
                                const DepthConsensusOptions& options)
{
    RobustViewRange result;
    result.range.sampleCount = summary.samples;
    if (depths.empty() || summary.samples == 0) {
        result.globalFallback = true;
        result.range.minDepth = consensus.globalMin;
        result.range.maxDepth = consensus.globalMax;
        return result;
    }
    result.coreMin = std::max(summary.q05, consensus.globalCoreMin);
    result.coreMax = std::min(summary.q95, consensus.globalCoreMax);
    const auto countWithin = [&depths](double minimum, double maximum) {
        return static_cast<std::size_t>(std::count_if(
            depths.begin(), depths.end(),
            [minimum, maximum](double value) {
                return value >= minimum && value <= maximum;
            }));
    };
    result.used = countWithin(result.coreMin, result.coreMax);
    const auto required = std::max<std::size_t>(
        options.minimumViewSamples,
        static_cast<std::size_t>(std::ceil(options.minimumCoverage *
                                           static_cast<double>(summary.samples))));
    if (!(result.coreMax > result.coreMin) || result.used < required) {
        result.globalFallback = true;
        result.range.minDepth = consensus.globalMin;
        result.range.maxDepth = consensus.globalMax;
        result.used = countWithin(result.range.minDepth, result.range.maxDepth);
        result.rejectedOutside = summary.samples - result.used;
        result.coverage = static_cast<double>(result.used) /
                          static_cast<double>(summary.samples);
        return result;
    }
    double minimum = result.coreMin;
    double maximum = result.coreMax;
    applyMargin(minimum, maximum, options.marginFraction);
    minimum = std::max(minimum, consensus.globalMin);
    maximum = std::min(maximum, consensus.globalMax);
    if (!(maximum > minimum)) {
        result.globalFallback = true;
        result.range.minDepth = consensus.globalMin;
        result.range.maxDepth = consensus.globalMax;
        result.used = countWithin(result.range.minDepth, result.range.maxDepth);
        result.rejectedOutside = summary.samples - result.used;
        result.coverage = static_cast<double>(result.used) /
                          static_cast<double>(summary.samples);
        return result;
    }
    result.range.minDepth = minimum;
    result.range.maxDepth = maximum;
    result.used = countWithin(minimum, maximum);
    result.rejectedOutside = summary.samples - result.used;
    result.coverage = static_cast<double>(result.used) /
                      static_cast<double>(summary.samples);
    return result;
}

} // namespace arcmesh
