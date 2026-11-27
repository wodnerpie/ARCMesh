#include "colmap/diagnostics.h"

#include "image/decode.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace arcmesh {
namespace {

template <class Map>
std::vector<std::uint64_t> sortedIds(const Map& map)
{
    std::vector<std::uint64_t> ids;
    ids.reserve(map.size());
    for (const auto& [id, value] : map) {
        (void)value;
        ids.push_back(id);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

double percentile(const std::vector<double>& sorted, double fraction)
{
    if (sorted.empty()) {
        return 0.0;
    }
    const auto rank = static_cast<std::size_t>(
        std::ceil(fraction * static_cast<double>(sorted.size())));
    const auto index = std::min(sorted.size() - 1, rank == 0 ? 0 : rank - 1);
    return sorted[index];
}

} // namespace

ColmapDiagnostics diagnoseColmapModel(const ColmapModel& model,
                                      const std::filesystem::path& imageDirectory)
{
    ColmapDiagnostics diagnostics;
    diagnostics.cameraCount = model.cameras.size();
    diagnostics.imageCount = model.images.size();
    diagnostics.pointCount = model.points.size();

    std::unordered_map<std::uint64_t, CameraUsage> usage;
    usage.reserve(model.cameras.size());
    for (const auto cameraId : sortedIds(model.cameras)) {
        const auto& camera = model.cameras.at(cameraId);
        CameraUsage entry;
        entry.cameraId = camera.id;
        entry.model = camera.model;
        entry.width = camera.width;
        entry.height = camera.height;
        usage.emplace(cameraId, std::move(entry));
    }

    for (const auto& [imageId, image] : model.images) {
        (void)imageId;
        auto& cameraUsage = usage.at(image.cameraId);
        ++cameraUsage.imageCount;
        cameraUsage.observationCount += image.points2D.size();
        diagnostics.observationCount += image.points2D.size();
        for (const auto& observation : image.points2D) {
            if (observation.point3DId != 0) {
                ++diagnostics.associatedObservationCount;
            }
        }
    }

    std::unordered_map<std::uint64_t, Camera> imageCameras;
    imageCameras.reserve(model.images.size());
    for (const auto& [imageId, image] : model.images) {
        imageCameras.emplace(imageId, cameraForImage(model, image));
    }

    std::vector<double> errors;
    errors.reserve(diagnostics.associatedObservationCount);
    std::vector<double> colmapDifferences;
    colmapDifferences.reserve(model.points.size());
    double errorSum = 0.0;

    std::size_t minimumTrack = std::numeric_limits<std::size_t>::max();
    std::size_t maximumTrack = 0;
    for (const auto pointId : sortedIds(model.points)) {
        const auto& point = model.points.at(pointId);
        if (point.track.empty()) {
            continue;
        }
        minimumTrack = std::min(minimumTrack, point.track.size());
        maximumTrack = std::max(maximumTrack, point.track.size());
        diagnostics.trackEntryCount += point.track.size();
        {
            std::unordered_set<std::uint64_t> trackImages;
            for (const auto& track : point.track) {
                if (!trackImages.insert(track.imageId).second) {
                    ++diagnostics.duplicateTrackImageEntryCount;
                }
            }
        }

        std::vector<double> pointErrors;
        pointErrors.reserve(point.track.size());
        for (const auto& track : point.track) {
            const auto imageIt = model.images.find(track.imageId);
            if (imageIt == model.images.end() || track.point2DIndex >= imageIt->second.points2D.size()) {
                ++diagnostics.invalidProjectionCount;
                continue;
            }
            const auto cameraIt = imageCameras.find(track.imageId);
            if (cameraIt == imageCameras.end()) {
                ++diagnostics.invalidProjectionCount;
                continue;
            }
            const auto& observation = imageIt->second.points2D[track.point2DIndex];
            const auto projected = project(cameraIt->second, point.position);
            if (!projected.valid) {
                ++diagnostics.invalidProjectionCount;
                continue;
            }
            const double error = std::hypot(projected.u - observation.pixel.x,
                                            projected.v - observation.pixel.y);
            if (!std::isfinite(error)) {
                ++diagnostics.invalidProjectionCount;
                continue;
            }
            errors.push_back(error);
            pointErrors.push_back(error);
            errorSum += error;
            ++diagnostics.reprojectionCount;

            auto& cameraUsage = usage.at(imageIt->second.cameraId);
            ++cameraUsage.reprojectionCount;
            cameraUsage.meanReprojectionErrorPx += error;
        }

        if (!pointErrors.empty() && point.error >= 0.0) {
            double pointMean = 0.0;
            for (const auto value : pointErrors) {
                pointMean += value;
            }
            pointMean /= static_cast<double>(pointErrors.size());
            const double difference = std::fabs(pointMean - point.error);
            diagnostics.meanAbsoluteColmapErrorDifferencePx += difference;
            diagnostics.maxAbsoluteColmapErrorDifferencePx =
                std::max(diagnostics.maxAbsoluteColmapErrorDifferencePx, difference);
            colmapDifferences.push_back(difference);
            ++diagnostics.colmapErrorPointCount;
        }
    }

    if (diagnostics.pointCount != 0) {
        diagnostics.meanTrackLength =
            static_cast<double>(diagnostics.trackEntryCount) /
            static_cast<double>(diagnostics.pointCount);
    }
    diagnostics.minTrackLength = minimumTrack == std::numeric_limits<std::size_t>::max()
                                     ? 0
                                     : minimumTrack;
    diagnostics.maxTrackLength = maximumTrack;

    if (!errors.empty()) {
        std::sort(errors.begin(), errors.end());
        diagnostics.meanReprojectionErrorPx =
            errorSum / static_cast<double>(errors.size());
        diagnostics.medianReprojectionErrorPx = percentile(errors, 0.5);
        diagnostics.p95ReprojectionErrorPx = percentile(errors, 0.95);
        diagnostics.maxReprojectionErrorPx = errors.back();
    }
    if (diagnostics.colmapErrorPointCount != 0) {
        diagnostics.meanAbsoluteColmapErrorDifferencePx /=
            static_cast<double>(diagnostics.colmapErrorPointCount);
        std::sort(colmapDifferences.begin(), colmapDifferences.end());
        diagnostics.p95AbsoluteColmapErrorDifferencePx = percentile(colmapDifferences, 0.95);
    }

    for (const auto cameraId : sortedIds(model.cameras)) {
        auto& cameraUsage = usage.at(cameraId);
        if (cameraUsage.reprojectionCount != 0) {
            cameraUsage.meanReprojectionErrorPx /=
                static_cast<double>(cameraUsage.reprojectionCount);
        }
        diagnostics.cameras.push_back(std::move(cameraUsage));
    }

    if (!imageDirectory.empty()) {
        for (const auto imageId : sortedIds(model.images)) {
            const auto& image = model.images.at(imageId);
            ImageFileCheck check;
            check.imageId = image.id;
            check.name = image.name;
            try {
                const auto path = resolveImagePath(imageDirectory, image.name);
                std::error_code error;
                check.exists = std::filesystem::is_regular_file(path, error);
                if (!check.exists) {
                    check.error = "missing";
                } else {
                    const auto probe = probeImage(path);
                    check.probed = true;
                    check.width = probe.width;
                    check.height = probe.height;
                    const auto& camera = model.cameras.at(image.cameraId);
                    check.dimensionsMatch =
                        probe.width == camera.width && probe.height == camera.height;
                    if (!check.dimensionsMatch) {
                        check.error = "dimension mismatch";
                    }
                }
            } catch (const std::exception& error) {
                check.error = error.what();
            }
            diagnostics.imageFiles.push_back(std::move(check));
        }
    }
    return diagnostics;
}

} // namespace arcmesh
