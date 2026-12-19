#pragma once

// Opt-in subject-to-dense handoff.
//
// The normal aligner already decodes JPEG, TIFF, PNG and BMP through WIC and normalizes
// EXIF orientation. The handoff must preserve that identity: every registered model view
// becomes one upright PNG whose name is written into a copied model, so the normal dense
// loader sees a complete, collision-free model/image set. No supplied mask, truth or
// camera-only shortcut is used.

#include "sfm/model.h"
#include "sfm/subject_motion.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace arcmesh::sfm {

struct SubjectHandoffImage {
    std::string source;       // Original filename in the align input directory.
    std::string image;        // PNG filename inside <handoff>/images.
    std::string sourceSha256; // Hash of the original source bytes.
    std::uint16_t sourceOrientation = 1;
    std::uint32_t sourceStoredWidth = 0;
    std::uint32_t sourceStoredHeight = 0;
    std::uint32_t width = 0; // Oriented handoff dimensions; must equal the model camera.
    std::uint32_t height = 0;
};

struct SubjectHandoffReport {
    std::uint64_t images = 0;
    std::uint64_t imageBytes = 0;
    std::vector<SubjectHandoffImage> entries;
};

// Writes:
//   <outputDirectory>/cameras.txt
//   <outputDirectory>/images.txt     names rewritten to the handoff PNGs
//   <outputDirectory>/points3D.txt
//   <outputDirectory>/images/<name>.png
//   <outputDirectory>/handoff.json
//
// Refuses before creating the output directory when a registered model view has no hull,
// a hull is degenerate, two sources map to the same PNG name, or a hull names an unknown
// view. Any decode/encode/dimension mismatch removes the partially written directory and
// rethrows; align calls this inside its own staging directory, so nothing incomplete is
// ever published.
//
// Opt-in foreground masks (parallel to `features`): when non-null, each registered view
// uses its RGB-derived binary foreground mask (dilated by marginPixels) instead of the
// sparse-point convex hull as the dense handoff mask, and hulls may be empty. This keeps
// a camera-fixed textured backdrop out of dense matching even when the sparse tracks see
// only one compact subject motion.
[[nodiscard]] SubjectHandoffReport writeSubjectHandoff(
    const SfmModel& model, const std::vector<ImageFeatures>& features,
    const std::vector<SubjectHull>& hulls, const std::filesystem::path& sourceDirectory,
    const std::filesystem::path& outputDirectory, double marginPixels,
    const std::vector<std::vector<std::uint8_t>>* foregroundMasks = nullptr);

} // namespace arcmesh::sfm
