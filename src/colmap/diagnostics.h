#pragma once

#include "colmap/model.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace arcmesh {

struct CameraUsage {
    std::uint64_t cameraId = 0;
    std::string model;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::size_t imageCount = 0;
    std::size_t observationCount = 0;
    std::size_t reprojectionCount = 0;
    double meanReprojectionErrorPx = 0.0;
};

struct ImageFileCheck {
    std::uint64_t imageId = 0;
    std::string name;
    bool exists = false;
    bool probed = false;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    bool dimensionsMatch = false;
    std::string error;
};

struct ColmapDiagnostics {
    std::size_t cameraCount = 0;
    std::size_t imageCount = 0;
    std::size_t pointCount = 0;
    std::size_t observationCount = 0;
    std::size_t associatedObservationCount = 0;
    std::size_t trackEntryCount = 0;
    std::size_t duplicateTrackImageEntryCount = 0;

    std::size_t minTrackLength = 0;
    std::size_t maxTrackLength = 0;
    double meanTrackLength = 0.0;

    std::size_t reprojectionCount = 0;
    std::size_t invalidProjectionCount = 0;
    double meanReprojectionErrorPx = 0.0;
    double medianReprojectionErrorPx = 0.0;
    double p95ReprojectionErrorPx = 0.0;
    double maxReprojectionErrorPx = 0.0;

    std::size_t colmapErrorPointCount = 0;
    double meanAbsoluteColmapErrorDifferencePx = 0.0;
    double p95AbsoluteColmapErrorDifferencePx = 0.0;
    double maxAbsoluteColmapErrorDifferencePx = 0.0;

    std::vector<CameraUsage> cameras;
    std::vector<ImageFileCheck> imageFiles;
};

// Projects every track observation with the imported camera and compares it
// with the stored 2D point. If imageDirectory is non-empty, checks existence,
// decodability, EXIF-normalized dimensions and camera dimensions for each image.
[[nodiscard]] ColmapDiagnostics diagnoseColmapModel(
    const ColmapModel& model, const std::filesystem::path& imageDirectory = {});

} // namespace arcmesh
