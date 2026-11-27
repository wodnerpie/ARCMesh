#pragma once

#include "geometry/camera.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace arcmesh {

struct ColmapCamera {
    std::uint64_t id = 0;
    std::string model;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<double> params; // Raw COLMAP parameter order.
    Intrinsics intrinsics;      // Converted to integer pixel-center convention.
};

struct ColmapObservation {
    Vec2 pixel; // Integer pixel-center convention: COLMAP corner coordinate - 0.5.
    std::uint64_t point3DId = 0; // Zero means the observation is not in a track.
    std::uint32_t point2DIndex = 0;
};

struct ColmapImage {
    std::uint64_t id = 0;
    std::uint64_t cameraId = 0;
    std::string name;
    Rigid3 worldToCamera;
    std::vector<ColmapObservation> points2D;
};

struct ColmapTrackEntry {
    std::uint64_t imageId = 0;
    std::uint32_t point2DIndex = 0;
};

struct ColmapPoint3D {
    std::uint64_t id = 0;
    Vec3 position;
    std::array<std::uint8_t, 3> color{};
    double error = 0.0; // COLMAP mean reprojection error in pixels.
    std::vector<ColmapTrackEntry> track;
};

struct ColmapModel {
    std::unordered_map<std::uint64_t, ColmapCamera> cameras;
    std::unordered_map<std::uint64_t, ColmapImage> images;
    std::unordered_map<std::uint64_t, ColmapPoint3D> points;
};

// Hamilton quaternion (qw, qx, qy, qz) to a row-major rotation matrix.
[[nodiscard]] Mat3 quaternionToRotation(double qw, double qx, double qy, double qz);

[[nodiscard]] Camera cameraForImage(const ColmapModel& model, const ColmapImage& image);

// Loads classic COLMAP text output: cameras.txt, images.txt, points3D.txt.
// Rigs/frames are ignored; only one sensor per image is supported. Unsupported
// camera models and unsafe image names are rejected rather than reinterpreted.
[[nodiscard]] ColmapModel loadColmapTextModel(const std::filesystem::path& directory);

// Validates that an image path is relative and does not escape its root.
[[nodiscard]] bool isSafeRelativeImageName(std::string_view name);
[[nodiscard]] std::filesystem::path resolveImagePath(const std::filesystem::path& root,
                                                     std::string_view name);

} // namespace arcmesh
