#include "sfm/photometric_normalization.h"

#include "sfm/background_separation.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace arcmesh::sfm {
namespace {

[[nodiscard]] double medianOf(std::vector<double> values)
{
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 1) {
        return values[middle];
    }
    return 0.5 * (values[middle - 1] + values[middle]);
}

[[nodiscard]] double quantileSorted(const std::vector<double>& sorted, double q)
{
    if (sorted.empty()) {
        return 0.0;
    }
    const double position = std::clamp(q, 0.0, 1.0) * static_cast<double>(sorted.size() - 1);
    const std::size_t lower = static_cast<std::size_t>(std::floor(position));
    const std::size_t upper = std::min(lower + 1, sorted.size() - 1);
    const double fraction = position - static_cast<double>(lower);
    return sorted[lower] * (1.0 - fraction) + sorted[upper] * fraction;
}

[[nodiscard]] std::vector<double> gaussianKernel(double sigma)
{
    if (!(sigma > 1e-9)) {
        return {1.0};
    }
    const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<double> kernel(static_cast<std::size_t>(2 * radius + 1));
    double sum = 0.0;
    for (int index = -radius; index <= radius; ++index) {
        const double value = std::exp(-0.5 * (static_cast<double>(index) * index) /
                                      (sigma * sigma));
        kernel[static_cast<std::size_t>(index + radius)] = value;
        sum += value;
    }
    for (double& value : kernel) {
        value /= sum;
    }
    return kernel;
}

// Separable Gaussian blur on a small grid with clamped (nearest) borders, matching
// the reference implementation used to validate the filter.
void blurGrid(std::vector<double>& grid, std::uint32_t width, std::uint32_t height, double sigma)
{
    if (!(sigma > 1e-9) || width == 0 || height == 0) {
        return;
    }
    const std::vector<double> kernel = gaussianKernel(sigma);
    const int radius = static_cast<int>(kernel.size() / 2);
    std::vector<double> temp(grid.size(), 0.0);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            double total = 0.0;
            for (int offset = -radius; offset <= radius; ++offset) {
                const int xx = std::clamp(static_cast<int>(x) + offset, 0,
                                          static_cast<int>(width) - 1);
                total += kernel[static_cast<std::size_t>(offset + radius)] *
                         grid[static_cast<std::size_t>(y) * width +
                              static_cast<std::size_t>(xx)];
            }
            temp[static_cast<std::size_t>(y) * width + x] = total;
        }
    }
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            double total = 0.0;
            for (int offset = -radius; offset <= radius; ++offset) {
                const int yy = std::clamp(static_cast<int>(y) + offset, 0,
                                          static_cast<int>(height) - 1);
                total += kernel[static_cast<std::size_t>(offset + radius)] *
                         temp[static_cast<std::size_t>(yy) * width + x];
            }
            grid[static_cast<std::size_t>(y) * width + x] = total;
        }
    }
}

[[nodiscard]] bool finiteImage(const LinearImage& image)
{
    return image.width > 0 && image.height > 0 &&
           image.rgba.size() == image.pixelCount() * 4;
}

} // namespace

std::vector<LinearImage> normalizePhotometric(const std::vector<LinearImage>& images,
                                              const PhotometricNormalizationOptions& options,
                                              PhotometricNormalizationReport* reportOut)
{
    PhotometricNormalizationReport report;
    report.target_luminance = options.targetLuminance;
    report.gains.assign(images.size() * 3, 1.0);
    if (images.size() < options.minimumImages) {
        report.reason = "fewer than the minimum number of images; normalisation skipped";
        if (reportOut != nullptr) {
            *reportOut = report;
        }
        return images;
    }
    const std::uint32_t width = images.front().width;
    const std::uint32_t height = images.front().height;
    for (const LinearImage& image : images) {
        if (!finiteImage(image) || image.width != width || image.height != height) {
            report.reason = "images do not share a finite RGBA grid; normalisation skipped";
            if (reportOut != nullptr) {
                *reportOut = report;
            }
            return images;
        }
    }
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    const std::size_t imageCount = images.size();

    const BackgroundSeparation separation = analyzeStaticBackground(images);
    report.background_separation_detected = separation.detected;
    report.static_fraction = separation.staticFraction;
    report.foreground_fraction_median = separation.foregroundFractionMedian;
    bool maskUsed = separation.detected &&
                    separation.foregroundMasks.size() == imageCount &&
                    separation.foregroundFractionMedian > 0.02 &&
                    separation.foregroundFractionMedian < 0.98;
    std::vector<std::vector<std::uint8_t>> masks;
    if (maskUsed) {
        masks = separation.foregroundMasks;
        for (const auto& mask : masks) {
            if (mask.size() != pixels) {
                maskUsed = false;
                break;
            }
        }
        if (maskUsed && options.maskDilationPixels > 0) {
            for (auto& mask : masks) {
                mask = dilateBinaryMask(mask, width, height, options.maskDilationPixels);
            }
        }
    }
    report.foreground_mask_used = maskUsed;

    // Per-image per-channel foreground high-percentile gain equalisation.
    std::vector<std::array<double, 3>> percentiles(imageCount, {1.0, 1.0, 1.0});
    for (std::size_t index = 0; index < imageCount; ++index) {
        const LinearImage& image = images[index];
        for (int channel = 0; channel < 3; ++channel) {
            std::vector<double> values;
            values.reserve(pixels / 2 + 1);
            for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
                if (maskUsed && masks[index][pixel] == 0) {
                    continue;
                }
                const double value = static_cast<double>(image.rgba[pixel * 4 + channel]);
                if (!maskUsed) {
                    const double luminance =
                        0.2126 * image.rgba[pixel * 4 + 0] +
                        0.7152 * image.rgba[pixel * 4 + 1] +
                        0.0722 * image.rgba[pixel * 4 + 2];
                    if (luminance <= 1e-5) {
                        continue;
                    }
                }
                if (std::isfinite(value) && value > 0.0) {
                    values.push_back(value);
                }
            }
            std::sort(values.begin(), values.end());
            percentiles[index][static_cast<std::size_t>(channel)] =
                values.empty() ? 0.0 : quantileSorted(values, options.gainPercentile);
        }
    }
    std::array<double, 3> targetPercentile{1.0, 1.0, 1.0};
    for (int channel = 0; channel < 3; ++channel) {
        std::vector<double> perImage;
        perImage.reserve(imageCount);
        for (const auto& row : percentiles) {
            if (row[static_cast<std::size_t>(channel)] > 1e-6) {
                perImage.push_back(row[static_cast<std::size_t>(channel)]);
            }
        }
        targetPercentile[static_cast<std::size_t>(channel)] =
            perImage.empty() ? 1.0 : medianOf(perImage);
    }
    std::vector<std::array<double, 3>> gains(imageCount);
    double gainMin = std::numeric_limits<double>::infinity();
    double gainMax = 0.0;
    for (std::size_t index = 0; index < imageCount; ++index) {
        for (int channel = 0; channel < 3; ++channel) {
            const double q = percentiles[index][static_cast<std::size_t>(channel)];
            double gain = 1.0;
            if (q > 1e-6 && targetPercentile[static_cast<std::size_t>(channel)] > 1e-6) {
                gain = targetPercentile[static_cast<std::size_t>(channel)] / q;
                gain = std::clamp(gain, options.minGain, options.maxGain);
            }
            gains[index][static_cast<std::size_t>(channel)] = gain;
            report.gains[index * 3 + static_cast<std::size_t>(channel)] = gain;
            gainMin = std::min(gainMin, gain);
            gainMax = std::max(gainMax, gain);
        }
    }
    report.gain_min = std::isfinite(gainMin) ? gainMin : 1.0;
    report.gain_max = std::isfinite(gainMax) ? gainMax : 1.0;

    // Masked log-luminance flat-field computed on a bounded grid (normalised convolution).
    const double sigmaPixels = options.sigmaFraction *
                               static_cast<double>(std::min(width, height));
    const double gridScale =
        std::max(1.0, static_cast<double>(std::min(width, height)) / 80.0);
    const std::uint32_t gridFactor =
        std::max<std::uint32_t>(1, static_cast<std::uint32_t>(std::lround(gridScale)));
    const std::uint32_t gridWidth = (width + gridFactor - 1) / gridFactor;
    const std::uint32_t gridHeight = (height + gridFactor - 1) / gridFactor;
    const double sigmaGrid = sigmaPixels / static_cast<double>(gridFactor);
    report.sigma_pixels = sigmaPixels;
    report.grid_factor = gridFactor;

    std::vector<LinearImage> outputs;
    outputs.reserve(imageCount);
    std::vector<double> numerator(static_cast<std::size_t>(gridWidth) * gridHeight);
    std::vector<double> denominator(numerator.size());
    std::vector<double> blurredNumerator;
    std::vector<double> blurredDenominator;
    std::uint64_t clampedValues = 0;
    const double logTarget = std::log(std::max(options.targetLuminance, 1e-6));
    for (std::size_t index = 0; index < imageCount; ++index) {
        const LinearImage& image = images[index];
        std::fill(numerator.begin(), numerator.end(), 0.0);
        std::fill(denominator.begin(), denominator.end(), 0.0);
        for (std::uint32_t y = 0; y < height; ++y) {
            for (std::uint32_t x = 0; x < width; ++x) {
                const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
                const double weight = maskUsed ? (masks[index][pixel] != 0 ? 1.0 : 0.0) : 1.0;
                if (!(weight > 0.0)) {
                    continue;
                }
                const double r = std::max(0.0, static_cast<double>(image.rgba[pixel * 4 + 0]) *
                                                 gains[index][0]);
                const double g = std::max(0.0, static_cast<double>(image.rgba[pixel * 4 + 1]) *
                                                 gains[index][1]);
                const double b = std::max(0.0, static_cast<double>(image.rgba[pixel * 4 + 2]) *
                                                 gains[index][2]);
                const double luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                // Exclude near-black silhouette/background pixels that the dilated temporal
                // mask may include: their log-luminance floor would otherwise drag the local
                // illumination estimate down and over-brighten the limb.
                const double effectiveWeight = luminance > 1e-4 ? weight : 0.0;
                if (effectiveWeight > 0.0) {
                    const double logLuminance = std::log(std::max(luminance, 1e-5));
                    const std::size_t cell =
                        static_cast<std::size_t>(y / gridFactor) * gridWidth +
                        static_cast<std::size_t>(x / gridFactor);
                    numerator[cell] += effectiveWeight * logLuminance;
                    denominator[cell] += effectiveWeight;
                }
            }
        }
        blurredNumerator = numerator;
        blurredDenominator = denominator;
        blurGrid(blurredNumerator, gridWidth, gridHeight, sigmaGrid);
        blurGrid(blurredDenominator, gridWidth, gridHeight, sigmaGrid);

        LinearImage output;
        output.width = width;
        output.height = height;
        output.rgba.assign(pixels * 4, 0.0f);
        for (std::uint32_t y = 0; y < height; ++y) {
            const double gy = std::clamp(
                (static_cast<double>(y) + 0.5) / static_cast<double>(gridFactor) - 0.5, 0.0,
                static_cast<double>(gridHeight) - 1.0);
            const std::uint32_t y0 = static_cast<std::uint32_t>(std::floor(gy));
            const std::uint32_t y1 = std::min(y0 + 1, gridHeight - 1);
            const double fy = gy - static_cast<double>(y0);
            for (std::uint32_t x = 0; x < width; ++x) {
                const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
                const bool foreground = !maskUsed || masks[index][pixel] != 0;
                float* target = output.rgba.data() + pixel * 4;
                if (!foreground) {
                    target[0] = target[1] = target[2] = 0.0f;
                    target[3] = 1.0f;
                    continue;
                }
                const double gx = std::clamp(
                    (static_cast<double>(x) + 0.5) / static_cast<double>(gridFactor) - 0.5, 0.0,
                    static_cast<double>(gridWidth) - 1.0);
                const std::uint32_t x0 = static_cast<std::uint32_t>(std::floor(gx));
                const std::uint32_t x1 = std::min(x0 + 1, gridWidth - 1);
                const double fx = gx - static_cast<double>(x0);
                const auto cellValue = [&](const std::vector<double>& grid, std::uint32_t xx,
                                           std::uint32_t yy) {
                    return grid[static_cast<std::size_t>(yy) * gridWidth + xx];
                };
                const double den =
                    (1.0 - fy) * ((1.0 - fx) * cellValue(blurredDenominator, x0, y0) +
                                  fx * cellValue(blurredDenominator, x1, y0)) +
                    fy * ((1.0 - fx) * cellValue(blurredDenominator, x0, y1) +
                          fx * cellValue(blurredDenominator, x1, y1));
                const double num =
                    (1.0 - fy) * ((1.0 - fx) * cellValue(blurredNumerator, x0, y0) +
                                  fx * cellValue(blurredNumerator, x1, y0)) +
                    fy * ((1.0 - fx) * cellValue(blurredNumerator, x0, y1) +
                          fx * cellValue(blurredNumerator, x1, y1));
                const double smooth = den > 1e-6 ? num / den : 0.0;
                const double scale = std::exp(logTarget - smooth);
                for (int channel = 0; channel < 3; ++channel) {
                    const double value =
                        static_cast<double>(image.rgba[pixel * 4 + channel]) *
                        gains[index][static_cast<std::size_t>(channel)] * scale;
                    if (value > 1.0) {
                        ++clampedValues;
                    }
                    target[channel] = static_cast<float>(std::clamp(value, 0.0, 1.0));
                }
                target[3] = 1.0f;
            }
        }
        outputs.push_back(std::move(output));
    }
    report.clamped_channel_values = clampedValues;
    report.applied = true;
    report.reason = maskUsed
                        ? "foreground-masked exposure/WB gain and log-luminance flat-field applied"
                        : "unmasked exposure/WB gain and log-luminance flat-field applied";
    if (reportOut != nullptr) {
        *reportOut = report;
    }
    return outputs;
}

} // namespace arcmesh::sfm
