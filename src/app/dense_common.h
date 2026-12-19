#pragma once

// Shared helpers for the dense-stereo CLI commands (sweep, patchmatch):
// pyramid-level view loading and the sparse-track depth check. Both commands
// report against the same COLMAP model and linear-light pyramid levels.

#include "colmap/model.h"
#include "geometry/camera.h"
#include "geometry/sweep.h"
#include "image/decode.h"
#include "image/pyramid.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh::app::dense {

struct LevelView {
    arcmesh::Camera camera;      // camera scaled to the pyramid level
    arcmesh::SweepImage image;   // linear-light RGB float
    std::vector<float> rgb;
    double scale = 1.0;
    std::string name;
    std::uint64_t id = 0;
    std::string sha256;
};

inline LevelView loadLevelView(const arcmesh::ColmapModel& model, const arcmesh::ColmapImage& image,
                               const std::filesystem::path& imagesDir, double targetScale)
{
    const auto path = arcmesh::resolveImagePath(imagesDir, image.name);
    const auto decoded = arcmesh::decodeImage(path);
    // The camera's intrinsics belong to its declared pixel size. An image
    // file of any other size (stored or EXIF-oriented) would be described
    // by the wrong intrinsics and silently reconstruct garbage, so refuse
    // by name instead. Either the stored or the oriented size may match:
    // EXIF rotation swaps the two, and both describe the same pixels.
    {
        const arcmesh::Camera declared = arcmesh::cameraForImage(model, image);
        const auto& meta = decoded.metadata;
        const bool matches =
            (meta.storedWidth == declared.width && meta.storedHeight == declared.height) ||
            (meta.width == declared.width && meta.height == declared.height);
        if (!matches) {
            throw std::runtime_error(
                "image dimensions mismatch for " + image.name + " (" + path.generic_string() +
                "): the camera declares " + std::to_string(declared.width) + "x" +
                std::to_string(declared.height) + " but the file is " +
                std::to_string(meta.storedWidth) + "x" + std::to_string(meta.storedHeight) +
                " stored (" + std::to_string(meta.width) + "x" + std::to_string(meta.height) +
                " oriented); re-export the images at the model size, or rebuild the model "
                "from these images");
        }
    }
    auto pyramid = arcmesh::buildPyramid(decoded.pixels, 32);
    if (pyramid.levels.empty()) {
        throw std::runtime_error("Empty pyramid for " + image.name);
    }
    // PyramidLevel::scaleX is the downscale factor base/level, so the level
    // fraction is 1/scaleX.
    std::size_t best = 0;
    double bestDistance = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < pyramid.levels.size(); ++index) {
        const double fraction = 1.0 / pyramid.levels[index].scaleX;
        const double distance = std::fabs(std::log(fraction / targetScale));
        if (distance < bestDistance) {
            bestDistance = distance;
            best = index;
        }
    }
    const auto& level = pyramid.levels[best];
    LevelView view;
    view.id = image.id;
    view.name = image.name;
    view.sha256 = decoded.metadata.sha256;
    view.scale = 1.0 / level.scaleX;
    arcmesh::Camera full = arcmesh::cameraForImage(model, image);
    view.camera = full;
    view.camera.intrinsics = arcmesh::scaledIntrinsics(full.intrinsics, view.scale);
    view.camera.width = level.image.width;
    view.camera.height = level.image.height;
    view.rgb.resize(level.image.pixelCount() * 3);
    for (std::size_t pixel = 0; pixel < level.image.pixelCount(); ++pixel) {
        const float* rgba = level.image.pixel(static_cast<std::uint32_t>(pixel % level.image.width),
                                              static_cast<std::uint32_t>(pixel / level.image.width));
        view.rgb[pixel * 3 + 0] = rgba[0];
        view.rgb[pixel * 3 + 1] = rgba[1];
        view.rgb[pixel * 3 + 2] = rgba[2];
    }
    view.image = {view.rgb.data(), level.image.width, level.image.height};
    return view;
}

// Sparse 3D track points of the reference image projected into the pyramid
// level and compared against a per-pixel depth map (SweepPixel or
// PatchMatchPixel: both expose valid/depth).
struct SparseCheck {
    std::size_t count = 0;
    double mean = 0.0;
    double median = 0.0;
    double p95 = 0.0;
    double max = 0.0;
    double meanRelative = 0.0;
};

template <class Pixel>
SparseCheck checkAgainstSparsePoints(const arcmesh::ColmapModel& model,
                                     const arcmesh::ColmapImage& referenceImage,
                                     const arcmesh::Camera& fullCamera, double levelScale,
                                     std::uint32_t width, std::uint32_t height,
                                     const std::vector<Pixel>& pixels)
{
    std::vector<double> errors;
    std::vector<double> relative;
    for (const auto& observation : referenceImage.points2D) {
        if (observation.point3DId == 0) {
            continue;
        }
        const auto pointIt = model.points.find(observation.point3DId);
        if (pointIt == model.points.end()) {
            continue;
        }
        const auto projected = arcmesh::project(fullCamera, pointIt->second.position);
        if (!projected.valid || !arcmesh::inImage(fullCamera, projected.u, projected.v)) {
            continue;
        }
        // Half-pixel scale into the pyramid level, then nearest integer center.
        const double us = (projected.u + 0.5) * levelScale - 0.5;
        const double vs = (projected.v + 0.5) * levelScale - 0.5;
        const auto x = static_cast<std::int64_t>(std::lround(us));
        const auto y = static_cast<std::int64_t>(std::lround(vs));
        if (x < 0 || y < 0 || x >= static_cast<std::int64_t>(width) ||
            y >= static_cast<std::int64_t>(height)) {
            continue;
        }
        const auto& pixel = pixels[static_cast<std::size_t>(y) * width + static_cast<std::uint32_t>(x)];
        if (!pixel.valid) {
            continue;
        }
        const double error = std::fabs(pixel.depth - projected.depth);
        errors.push_back(error);
        relative.push_back(error / projected.depth);
    }
    SparseCheck check;
    check.count = errors.size();
    if (errors.empty()) {
        return check;
    }
    std::sort(errors.begin(), errors.end());
    std::sort(relative.begin(), relative.end());
    const auto quantile = [](const std::vector<double>& values, double q) {
        const double position = q * static_cast<double>(values.size() - 1);
        const auto lower = static_cast<std::size_t>(std::floor(position));
        const double fraction = position - static_cast<double>(lower);
        const auto upper = std::min(lower + 1, values.size() - 1);
        return values[lower] * (1.0 - fraction) + values[upper] * fraction;
    };
    check.median = quantile(errors, 0.5);
    check.p95 = quantile(errors, 0.95);
    check.max = errors.back();
    check.mean = 0.0;
    check.meanRelative = 0.0;
    for (std::size_t index = 0; index < errors.size(); ++index) {
        check.mean += errors[index];
        check.meanRelative += relative[index];
    }
    check.mean /= static_cast<double>(errors.size());
    check.meanRelative /= static_cast<double>(errors.size());
    return check;
}

inline SparseCheck checkAgainstSparsePoints(const arcmesh::ColmapModel& model,
                                            const arcmesh::ColmapImage& referenceImage,
                                            const arcmesh::Camera& fullCamera, double levelScale,
                                            const arcmesh::SweepResult& result)
{
    return checkAgainstSparsePoints<arcmesh::SweepPixel>(model, referenceImage, fullCamera,
                                                         levelScale, result.width, result.height,
                                                         result.pixels);
}

// The W30 robust sparse-depth range plan: one admitted range per selected view
// plus the cross-view consensus that bounds them. The plan is built from the
// model alone (finite positive in-image sparse-track depths), so it never
// reads truth, reference cameras or comparator output. It is computed once in
// the preflight and recorded by the fuse stage as depth-range.json.
struct ViewSparseRange {
    std::uint64_t viewId = 0;
    arcmesh::DepthSummary summary;
    arcmesh::RobustViewRange robust;
    std::size_t rejectedNonFinite = 0;   // non-finite point or camera-space value
    std::size_t rejectedNonPositive = 0; // camera-z <= minimumCameraDepth
    std::size_t rejectedProjection = 0;  // non-finite projection
    std::size_t rejectedOutOfImage = 0;
    std::string source = "view-global"; // view-global | global-fallback-*
};

struct SparseRangePlan {
    std::string policy = "robust-v1";
    arcmesh::DepthConsensusOptions options;
    arcmesh::DepthConsensus consensus;
    std::vector<ViewSparseRange> views;
    std::string digest; // content digest of the chosen ranges, for fingerprints

    [[nodiscard]] const ViewSparseRange* find(std::uint64_t viewId) const
    {
        for (const ViewSparseRange& view : views) {
            if (view.viewId == viewId) {
                return &view;
            }
        }
        return nullptr;
    }
};

[[nodiscard]] inline std::string sparseRangePlanDigest(const SparseRangePlan& plan)
{
    std::ostringstream text;
    text << std::setprecision(17) << plan.policy << ';';
    for (const ViewSparseRange& view : plan.views) {
        text << view.viewId << ':' << view.summary.samples << ':'
             << view.robust.range.minDepth << ',' << view.robust.range.maxDepth << ':'
             << view.robust.used << ':' << view.rejectedNonFinite << ','
             << view.rejectedNonPositive << ',' << view.rejectedProjection << ','
             << view.rejectedOutOfImage << ':' << view.source << ';';
    }
    // FNV-1a 64 is enough to make a changed plan invalidate resumed stages.
    std::uint64_t digest = 1469598103934665603ull;
    for (const unsigned char byte : text.str()) {
        digest ^= byte;
        digest *= 1099511628211ull;
    }
    std::ostringstream hex;
    hex << std::hex << std::setfill('0') << std::setw(16) << digest;
    return hex.str();
}

[[nodiscard]] inline SparseRangePlan buildSparseRangePlan(
    const arcmesh::ColmapModel& model, const std::vector<std::uint64_t>& viewIds,
    const arcmesh::DepthConsensusOptions& options = {})
{
    SparseRangePlan plan;
    plan.options = options;
    std::vector<arcmesh::DepthSummary> summaries;
    std::vector<std::vector<double>> depthsPerView;
    summaries.reserve(viewIds.size());
    depthsPerView.reserve(viewIds.size());
    plan.views.reserve(viewIds.size());
    for (const std::uint64_t viewId : viewIds) {
        const auto imageIt = model.images.find(viewId);
        if (imageIt == model.images.end()) {
            throw std::invalid_argument("The robust depth range has no image " +
                                        std::to_string(viewId) + ".");
        }
        const arcmesh::ColmapImage& image = imageIt->second;
        const arcmesh::Camera camera = arcmesh::cameraForImage(model, image);
        ViewSparseRange view;
        view.viewId = viewId;
        depthsPerView.emplace_back();
        for (const arcmesh::ColmapObservation& observation : image.points2D) {
            if (observation.point3DId == 0) {
                continue;
            }
            const auto pointIt = model.points.find(observation.point3DId);
            if (pointIt == model.points.end()) {
                continue;
            }
            const arcmesh::Vec3& world = pointIt->second.position;
            if (!arcmesh::isFinite(world)) {
                ++view.rejectedNonFinite;
                continue;
            }
            const arcmesh::Vec3 cameraPoint = camera.worldToCamera.apply(world);
            if (!arcmesh::isFinite(cameraPoint)) {
                ++view.rejectedNonFinite;
                continue;
            }
            if (cameraPoint.z <= arcmesh::minimumCameraDepth) {
                ++view.rejectedNonPositive;
                continue;
            }
            const arcmesh::ProjectedPoint projected =
                arcmesh::projectCamera(camera, cameraPoint);
            if (!projected.valid) {
                ++view.rejectedProjection;
                continue;
            }
            if (!arcmesh::inImage(camera, projected.u, projected.v)) {
                ++view.rejectedOutOfImage;
                continue;
            }
            depthsPerView.back().push_back(cameraPoint.z);
        }
        view.summary = arcmesh::summarizeDepths(depthsPerView.back());
        plan.views.push_back(std::move(view));
        summaries.push_back(plan.views.back().summary);
    }
    plan.consensus = arcmesh::depthConsensus(summaries, options);
    for (std::size_t index = 0; index < plan.views.size(); ++index) {
        ViewSparseRange& view = plan.views[index];
        view.robust = arcmesh::robustViewRange(depthsPerView[index], view.summary,
                                              plan.consensus, options);
        if (view.summary.samples == 0) {
            view.source = "global-fallback-no-samples";
        } else if (view.robust.globalFallback) {
            view.source = "global-fallback-low-support";
        } else {
            view.source = "view-global";
        }
    }
    plan.digest = sparseRangePlanDigest(plan);
    return plan;
}

// How the automatic camera-z range is chosen when no explicit bounds are given.
//
// SparseQuantile is the historical policy: the 5/95 quantiles of the reference
// image's own sparse track depths. Those tracks are image observations, so they
// cluster on the well-matched central surface and can sit far inside the real
// object (a silhouette limb is rarely a SIFT track). That is safe for a narrow
// front-facing capture but clips a full-surround object.
//
// CloudQuantile projects every sparse point in the model into the reference
// image and takes the 2/98 quantiles with a 12% margin. It uses no truth, no
// masks and no reference calibration: the same sparse model the reconstruction
// already trusts, measured over the whole cloud rather than one image's tracks.
// The wider bounds are intended for the photos workflow, where a full 360-degree
// capture needs the whole object inside every view's search range.
enum class DepthRangePolicy {
    SparseQuantile,
    CloudQuantile,
};

// Robust camera-z range of the reference image's sparse track points, or an
// explicit [min, max] when both flags are given.
inline arcmesh::DepthRange resolveDepthRange(
    const arcmesh::ColmapModel& model, const arcmesh::ColmapImage& referenceImage,
    double depthMin, double depthMax, bool& fromSparse,
    DepthRangePolicy policy = DepthRangePolicy::SparseQuantile)
{
    arcmesh::Camera fullReference = arcmesh::cameraForImage(model, referenceImage);
    arcmesh::DepthRange range;
    fromSparse = false;
    if (depthMin > 0.0 && depthMax > depthMin) {
        range.minDepth = depthMin;
        range.maxDepth = depthMax;
        return range;
    }
    std::vector<arcmesh::Vec3> points;
    if (policy == DepthRangePolicy::CloudQuantile) {
        points.reserve(model.points.size());
        for (const auto& [id, point] : model.points) {
            static_cast<void>(id);
            points.push_back(point.position);
        }
        range = arcmesh::depthRangeFromPoints(fullReference, points, 0.02, 0.98, 0.12);
    } else {
        points.reserve(referenceImage.points2D.size());
        for (const auto& observation : referenceImage.points2D) {
            if (observation.point3DId == 0) {
                continue;
            }
            const auto pointIt = model.points.find(observation.point3DId);
            if (pointIt != model.points.end()) {
                points.push_back(pointIt->second.position);
            }
        }
        range = arcmesh::depthRangeFromPoints(fullReference, points);
    }
    fromSparse = true;
    if (range.sampleCount == 0) {
        throw std::runtime_error(
            "No sparse point projects into the reference view; pass --depth-min/--depth-max.");
    }
    return range;
}

} // namespace arcmesh::app::dense
