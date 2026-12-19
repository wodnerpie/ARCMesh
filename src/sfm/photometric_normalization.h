#pragma once

// RGB-only photometric normalisation for photos-only reconstruction under
// realistic lighting/exposure variation. The input is the unordered set of
// decoded linear-light images; no reference cameras, calibration, masks, truth
// or generator metadata are read. The transform is deterministic and
// order-independent across the image set:
//   1. temporal static-background analysis (existing background separation)
//      supplies an RGB-derived foreground mask when a camera-fixed background
//      is present; otherwise the whole frame is used;
//   2. per-image, per-channel 90th-percentile foreground white balance /
//      exposure gain equalisation against the set median;
//   3. masked local log-luminance flat-field (normalised convolution) that
//      removes smooth directional shading and vignetting while preserving
//      local chromaticity detail;
//   4. canonical mid-grey luminance scale so the exported albedo-level texture
//      has a consistent unexposed brightness convention.
// Background pixels outside the mask are set to black so the dense stage does
// not match a static backdrop.

#include "image/linear_image.h"

#include <cstdint>
#include <string>
#include <vector>

namespace arcmesh::sfm {

struct PhotometricNormalizationOptions {
    double targetLuminance = 0.45; // canonical local mean linear luminance
    double sigmaFraction = 0.075;  // flat-field sigma / min(width, height)
    double gainPercentile = 0.90;  // per-channel foreground percentile
    double minGain = 0.25;
    double maxGain = 4.0;
    std::size_t minimumImages = 3;
    // The temporal foreground mask is dilated by this many pixels so antialiased
    // silhouette pixels are not clipped; matches the subject-handoff margin convention.
    int maskDilationPixels = 3;
};

struct PhotometricNormalizationReport {
    bool applied = false;
    std::string reason;
    bool foreground_mask_used = false;
    bool background_separation_detected = false;
    double static_fraction = 0.0;
    double foreground_fraction_median = 0.0;
    double gain_min = 1.0;
    double gain_max = 1.0;
    double target_luminance = 0.45;
    double sigma_pixels = 0.0;
    std::uint32_t grid_factor = 1;
    std::uint64_t clamped_channel_values = 0;
    std::vector<double> gains; // flattened per image: r,g,b
};

[[nodiscard]] std::vector<LinearImage> normalizePhotometric(
    const std::vector<LinearImage>& images, const PhotometricNormalizationOptions& options,
    PhotometricNormalizationReport* report = nullptr);

} // namespace arcmesh::sfm
