#pragma once

// The native sparse model produced by `arcmesh align`: cameras with world-to-camera
// poses, verified image pairs and a track graph, in the same conventions the COLMAP
// importer (src/colmap) already consumes. Pixel centers are integers, so a COLMAP
// corner-based coordinate is ours + 0.5 on every axis, and the exporter applies that
// shift; the importer applies the inverse.

#include "geometry/camera.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace arcmesh::sfm {

struct FeaturePoint {
    double x = 0.0; // Integer pixel-center coordinates in the level-zero image.
    double y = 0.0;
};

struct ImageFeatures {
    std::uint64_t imageId = 0;
    std::string name;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<FeaturePoint> keypoints;
    // Row-major (keypoints.size(), 128) L2-normalized descriptors.
    std::vector<float> descriptors;
};

struct VerifiedPair {
    std::uint64_t first = 0;
    std::uint64_t second = 0;
    std::vector<std::uint32_t> firstIndices;  // Parallel to secondIndices.
    std::vector<std::uint32_t> secondIndices;
    Rigid3 worldToCameraSecond; // Relative pose of `second` w.r.t. `first`'s frame.
    double meanSampsonError = 0.0;
    int inlierCount = 0;
};

struct TrackObservation {
    std::uint64_t imageId = 0;
    std::uint32_t keypointIndex = 0;
};

struct SfmPoint {
    Vec3 position;
    std::vector<TrackObservation> observations;
    double meanReprojectionError = 0.0;
};

struct SfmImage {
    std::uint64_t id = 0;
    std::string name;
    Camera camera; // id, dimensions, intrinsics and world-to-camera pose.
    bool registered = false;
    // Order in which the camera was registered (-1 = not registered). Used by the
    // structure-quarantine pass to identify the youngest observer of a track; not exported.
    int registrationSequence = -1;
};

struct SfmModel {
    std::vector<SfmImage> images;
    std::vector<VerifiedPair> pairs;
    std::vector<SfmPoint> points;
    std::uint32_t registeredCount = 0;
    double meanReprojectionError = 0.0;
    double medianReprojectionError = 0.0;
};

// Writes cameras.txt, images.txt and points3D.txt (classic COLMAP text model) into
// `directory`, which is created when missing. One shared camera record is written
// for the registered images (the first registered image's camera; the front
// image's when none is registered), with the integer pixel-center shift applied:
// PINHOLE when the shared camera has no effective distortion, RADIAL for a
// {k1, k2} distortion with fx == fy, and OPENCV when tangential terms or
// fx != fy must be preserved. Registered images that do not share one camera
// (dimensions or effective intrinsics), a nonzero k3, or invalid intrinsics are
// refused before any file is written rather than silently reinterpreted. Every
// track observation is written with its 2D coordinate taken from `features`
// (matched by image id; an observation whose image has no feature set is skipped
// and counted in the returned report). The output loads back through
// loadColmapTextModel. Throws std::runtime_error when the directory cannot be
// written or the shared camera cannot be represented.
struct ColmapExportReport {
    std::uint64_t images = 0;
    std::uint64_t points = 0;
    std::uint64_t observations = 0;
    std::uint64_t skippedObservations = 0;
};
[[nodiscard]] ColmapExportReport writeColmapTextModel(const SfmModel& model,
                                                       const std::vector<ImageFeatures>& features,
                                                       const std::filesystem::path& directory);

} // namespace arcmesh::sfm
