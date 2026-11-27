#include "colmap/diagnostics.h"
#include "colmap/model.h"
#include "json.h"

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

struct Options {
    std::filesystem::path model;
    std::filesystem::path images;
    bool json = false;
};

Options parse(int count, wchar_t* const args[])
{
    Options options;
    for (int index = 0; index < count; ++index) {
        const std::wstring_view flag = args[index];
        if (flag == L"--json") {
            options.json = true;
            continue;
        }
        if ((flag != L"--model" && flag != L"--images") || ++index == count) {
            throw std::invalid_argument(
                "Colmap requires --model DIRECTORY [--images DIRECTORY] [--json].");
        }
        if (flag == L"--model") {
            options.model = args[index];
        } else {
            options.images = args[index];
        }
    }
    if (options.model.empty()) {
        throw std::invalid_argument(
            "Colmap requires --model DIRECTORY [--images DIRECTORY] [--json].");
    }
    return options;
}

void writeJson(const Options& options, const arcmesh::ColmapModel& model,
               const arcmesh::ColmapDiagnostics& diagnostics)
{
    std::cout << "{\"schema_version\":1,\"model\":";
    arcmesh::app::writeJsonString(std::cout, options.model.string());
    std::cout << ",\"cameras\":[";
    for (std::size_t index = 0; index < diagnostics.cameras.size(); ++index) {
        const auto& usage = diagnostics.cameras[index];
        const auto& camera = model.cameras.at(usage.cameraId);
        if (index != 0) {
            std::cout << ',';
        }
        std::cout << "{\"id\":" << camera.id << ",\"model\":";
        arcmesh::app::writeJsonString(std::cout, camera.model);
        std::cout << ",\"width\":" << camera.width << ",\"height\":" << camera.height
                  << ",\"fx\":" << camera.intrinsics.fx << ",\"fy\":" << camera.intrinsics.fy
                  << ",\"cx\":" << camera.intrinsics.cx << ",\"cy\":" << camera.intrinsics.cy
                  << ",\"k1\":" << camera.intrinsics.k1 << ",\"k2\":" << camera.intrinsics.k2
                  << ",\"p1\":" << camera.intrinsics.p1 << ",\"p2\":" << camera.intrinsics.p2
                  << ",\"k3\":" << camera.intrinsics.k3
                  << ",\"images\":" << usage.imageCount
                  << ",\"observations\":" << usage.observationCount
                  << ",\"mean_reprojection_error_px\":" << usage.meanReprojectionErrorPx << '}';
    }
    std::cout << "],\"images\":{\"total\":" << diagnostics.imageCount
              << ",\"observations\":" << diagnostics.observationCount
              << ",\"associated\":" << diagnostics.associatedObservationCount
              << "},\"points\":{\"total\":" << diagnostics.pointCount
              << ",\"tracks\":" << diagnostics.trackEntryCount
              << ",\"duplicate_track_images\":" << diagnostics.duplicateTrackImageEntryCount
              << ",\"min_track_length\":" << diagnostics.minTrackLength
              << ",\"mean_track_length\":" << diagnostics.meanTrackLength
              << ",\"max_track_length\":" << diagnostics.maxTrackLength
              << "},\"reprojection\":{\"observations\":" << diagnostics.reprojectionCount
              << ",\"invalid\":" << diagnostics.invalidProjectionCount
              << ",\"mean_px\":" << diagnostics.meanReprojectionErrorPx
              << ",\"median_px\":" << diagnostics.medianReprojectionErrorPx
              << ",\"p95_px\":" << diagnostics.p95ReprojectionErrorPx
              << ",\"max_px\":" << diagnostics.maxReprojectionErrorPx
              << "},\"colmap_error\":{\"points\":" << diagnostics.colmapErrorPointCount
              << ",\"mean_abs_px\":" << diagnostics.meanAbsoluteColmapErrorDifferencePx
              << ",\"p95_abs_px\":" << diagnostics.p95AbsoluteColmapErrorDifferencePx
              << ",\"max_abs_px\":" << diagnostics.maxAbsoluteColmapErrorDifferencePx
              << '}';
    if (!options.images.empty()) {
        std::size_t present = 0;
        std::size_t probed = 0;
        std::size_t mismatches = 0;
        for (const auto& check : diagnostics.imageFiles) {
            present += check.exists ? 1 : 0;
            probed += check.probed ? 1 : 0;
            mismatches += check.probed && !check.dimensionsMatch ? 1 : 0;
        }
        std::cout << ",\"image_files\":{\"directory\":";
        arcmesh::app::writeJsonString(std::cout, options.images.string());
        std::cout << ",\"total\":" << diagnostics.imageFiles.size() << ",\"present\":" << present
                  << ",\"probed\":" << probed << ",\"dimension_mismatches\":" << mismatches
                  << ",\"missing\":[";
        bool firstMissing = true;
        for (const auto& check : diagnostics.imageFiles) {
            if (!check.exists) {
                if (!firstMissing) {
                    std::cout << ',';
                }
                firstMissing = false;
                arcmesh::app::writeJsonString(std::cout, check.name);
            }
        }
        std::cout << "],\"errors\":[";
        bool firstError = true;
        for (const auto& check : diagnostics.imageFiles) {
            if (!check.error.empty() && check.error != "missing") {
                if (!firstError) {
                    std::cout << ',';
                }
                firstError = false;
                std::cout << "{\"image_id\":" << check.imageId << ",\"name\":";
                arcmesh::app::writeJsonString(std::cout, check.name);
                std::cout << ",\"error\":";
                arcmesh::app::writeJsonString(std::cout, check.error);
                std::cout << '}';
            }
        }
        std::cout << "]}";
    }
    std::cout << "}\n" << std::flush;
    if (!std::cout) {
        throw std::runtime_error("Could not write COLMAP diagnostic.");
    }
}

void writeText(const Options& options, const arcmesh::ColmapModel& model,
               const arcmesh::ColmapDiagnostics& diagnostics)
{
    std::cout << "COLMAP model: " << options.model.string() << '\n'
              << "  Cameras: " << diagnostics.cameraCount << '\n';
    for (const auto& usage : diagnostics.cameras) {
        const auto& camera = model.cameras.at(usage.cameraId);
        std::cout << "    " << camera.id << ": " << camera.model << ' ' << camera.width << 'x'
                  << camera.height << " fx=" << camera.intrinsics.fx
                  << " fy=" << camera.intrinsics.fy << " cx=" << camera.intrinsics.cx
                  << " cy=" << camera.intrinsics.cy << " images=" << usage.imageCount << '\n';
    }
    std::cout << "  Images: " << diagnostics.imageCount
              << ", observations: " << diagnostics.observationCount
              << " (associated " << diagnostics.associatedObservationCount << ")\n"
              << "  Points: " << diagnostics.pointCount << ", track entries: "
              << diagnostics.trackEntryCount << ", duplicate-image entries "
              << diagnostics.duplicateTrackImageEntryCount << ", length min/mean/max "
              << diagnostics.minTrackLength << '/' << diagnostics.meanTrackLength << '/'
              << diagnostics.maxTrackLength << '\n'
              << "  Reprojection: count " << diagnostics.reprojectionCount << ", invalid "
              << diagnostics.invalidProjectionCount << ", mean/median/p95/max "
              << diagnostics.meanReprojectionErrorPx << '/'
              << diagnostics.medianReprojectionErrorPx << '/'
              << diagnostics.p95ReprojectionErrorPx << '/'
              << diagnostics.maxReprojectionErrorPx << " px\n"
              << "  COLMAP point error delta: "
              << diagnostics.meanAbsoluteColmapErrorDifferencePx << " mean, "
              << diagnostics.p95AbsoluteColmapErrorDifferencePx << " p95, "
              << diagnostics.maxAbsoluteColmapErrorDifferencePx << " max px over "
              << diagnostics.colmapErrorPointCount << " points\n";

    if (!options.images.empty()) {
        std::size_t present = 0;
        std::size_t probed = 0;
        std::size_t mismatches = 0;
        std::size_t missing = 0;
        for (const auto& check : diagnostics.imageFiles) {
            present += check.exists ? 1 : 0;
            probed += check.probed ? 1 : 0;
            mismatches += check.probed && !check.dimensionsMatch ? 1 : 0;
            missing += check.exists ? 0 : 1;
        }
        std::cout << "  Image files: " << present << '/' << diagnostics.imageFiles.size()
                  << " present, " << probed << " probed, " << mismatches
                  << " dimension mismatches, " << missing << " missing\n";
        if (missing != 0) {
            std::cout << "    missing (first 8):";
            std::size_t shown = 0;
            for (const auto& check : diagnostics.imageFiles) {
                if (!check.exists && shown < 8) {
                    std::cout << ' ' << check.name;
                    ++shown;
                }
            }
            std::cout << '\n';
        }
        for (const auto& check : diagnostics.imageFiles) {
            if (!check.error.empty() && check.error != "missing") {
                std::cout << "    image " << check.imageId << " (" << check.name
                          << "): " << check.error << '\n';
            }
        }
    }
    std::cout << std::flush;
    if (!std::cout) {
        throw std::runtime_error("Could not write COLMAP diagnostic.");
    }
}

} // namespace

int runColmap(int count, wchar_t* const args[])
{
    try {
        const auto options = parse(count, args);
        const auto model = arcmesh::loadColmapTextModel(options.model);
        const auto diagnostics = arcmesh::diagnoseColmapModel(model, options.images);
        std::cout << std::setprecision(9);
        if (options.json) {
            writeJson(options, model, diagnostics);
        } else {
            writeText(options, model, diagnostics);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Colmap: " << error.what() << '\n';
        return 1;
    }
}
