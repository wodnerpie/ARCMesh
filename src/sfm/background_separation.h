#pragma once

// RGB-only static-background separation for textured-backdrop captures.
//
// For an unordered set of images of one scene, a camera-fixed (turntable) backdrop
// occupies the same image pixels with nearly the same colour in every view, while the
// subject rotates or moves and changes those pixels. This module measures that
// per-pixel temporal stability after a robust per-channel exposure/white-balance
// normalisation, so it can build a per-view foreground detection mask without any
// truth, mask, calibration, metadata or file-order cue. Images are combined only through
// order-independent per-pixel statistics (median, percentiles).
//
// When no substantial static pixel layer exists (world-fixed room, ordinary orbiting
// scene) the analysis reports detected=false and callers keep their ordinary path.

#include "image/linear_image.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace arcmesh::sfm {

struct BackgroundSeparationOptions {
    int minimumImages = 3;
    // Temporal dispersion is the mean over RGB of |p90 - p10| in sRGB 8-bit units.
    double staticDispersion = 3.0;
    // A camera-fixed background is declared only when this fraction of pixels is static
    // and some foreground remains.
    double minimumStaticFraction = 0.05;
    double minimumForegroundFraction = 0.01;
    // Per-pixel temporal mode of the normalised colours: a static backdrop repeats the
    // same RGB triple in at least minimumModeFraction of views within foregroundTolerance
    // (max channel, sRGB 8-bit units). Pixels in a view that match that mode are
    // background; everything else is foreground subject.
    double foregroundTolerance = 2.0;
    double minimumModeFraction = 0.20;
    // Photometric gain estimation uses pixels above this sRGB level and the peak of the
    // log-ratio histogram so a large moving subject cannot drag the gain estimate.
    double referenceLevel = 5.0;
    double histogramMaxLogRatio = 0.6931471805599453; // ln(2)
    int histogramBins = 128;
    double minimumGain = 0.5;
    double maximumGain = 2.0;
    // Small binary morphology on the foreground mask: open removes isolated speckle,
    // close fills pinholes in the subject region.
    int openRadius = 1;
    int closeRadius = 2;
};

struct BackgroundSeparation {
    bool enabled = false;
    bool detected = false;
    std::string reason;
    double staticFraction = 0.0;
    double foregroundFractionMedian = 0.0;
    double gainMin = 1.0;
    double gainMax = 1.0;
    // Linear-light gain per image per RGB channel estimated against the temporal median.
    // Dividing linear RGB by these gains aligns exposure and white-balance drift.
    std::vector<std::array<double, 3>> gains;
    // 1 = foreground/subject candidate, 0 = static background, one mask per input image.
    std::vector<std::vector<std::uint8_t>> foregroundMasks;
};

[[nodiscard]] BackgroundSeparation analyzeStaticBackground(
    const std::vector<LinearImage>& images,
    const BackgroundSeparationOptions& options = BackgroundSeparationOptions{});

[[nodiscard]] std::vector<std::uint8_t> dilateBinaryMask(
    const std::vector<std::uint8_t>& mask, std::uint32_t width, std::uint32_t height,
    int radius);

} // namespace arcmesh::sfm
