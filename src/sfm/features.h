#pragma once

// Classical SIFT-style feature extraction, the CPU reference the A770 stages are
// compared against (Docs/03_geometry/sfm.md keeps SIFT as the quality baseline). The
// input is a decoded linear-light RGBA image; the extractor works on a grayscale
// conversion in 8-bit units, builds a Gaussian pyramid with three intervals per
// octave, detects Difference-of-Gaussians extrema with contrast and edge tests, refines
// them subpixel, assigns a dominant orientation and emits a 128-bin L2-normalized
// descriptor. Keypoint coordinates are level-zero integer pixel centers.

#include "image/linear_image.h"
#include "sfm/model.h"

#include <cstdint>
#include <vector>

namespace arcmesh::sfm {

struct FeatureOptions {
    int intervals = 3;               // S in the SIFT paper.
    double contrastThreshold = 0.04; // In 8-bit units per interval, as in the paper.
    double edgeRatio = 10.0;         // Hessian trace/determinant rejection ratio r.
    int maxKeypoints = 4000;         // Deterministic spatial quota, strongest first.
    double orientationPeakRatio = 0.8;
    int minimumOctaveSize = 32;
    // Opt-in local-contrast preconditioning (`align --feature-contrast`): flatten
    // illumination gradients and normalize local contrast before SIFT detection. Off by
    // default so the historical/plain extraction path is byte-identical. The OpenCV
    // extractor implements the measured preconditioner; the native extractor refuses it.
    bool localContrast = false;
    // Opt-in binary detection mask (width*height bytes, 1 = detect, 0 = suppress) at
    // level-zero pixel coordinates. Used by the RGB-only static-background separation
    // path so a camera-fixed textured backdrop cannot consume the SIFT response budget.
    // The OpenCV extractor passes it to cv::SIFT; the native extractor refuses it.
    const std::vector<std::uint8_t>* detectionMask = nullptr;
};

// Extracts keypoints and descriptors. `image` is the level-zero linear-light RGBA.
// The returned descriptors are row-major (keypoints.size(), 128) and L2-normalized.
[[nodiscard]] ImageFeatures extractFeatures(const LinearImage& image, std::uint64_t imageId,
                                            const std::string& name, const FeatureOptions& options);

// Grayscale conversion used by the extractor, exposed for tests.
[[nodiscard]] std::vector<float> toGrayscale255(const LinearImage& image);

} // namespace arcmesh::sfm
