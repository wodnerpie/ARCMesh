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
#include <stdexcept>
#include <string>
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

// Robust camera-z range of the reference image's sparse track points, or an
// explicit [min, max] when both flags are given.
inline arcmesh::DepthRange resolveDepthRange(const arcmesh::ColmapModel& model,
                                            const arcmesh::ColmapImage& referenceImage,
                                            double depthMin, double depthMax, bool& fromSparse)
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
    fromSparse = true;
    if (range.sampleCount == 0) {
        throw std::runtime_error(
            "No sparse point projects into the reference view; pass --depth-min/--depth-max.");
    }
    return range;
}

} // namespace arcmesh::app::dense
