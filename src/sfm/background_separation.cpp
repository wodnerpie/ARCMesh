#include "sfm/background_separation.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

namespace arcmesh::sfm {
namespace {

[[nodiscard]] double linearToSrgb255(double linear)
{
    const double clamped = std::min(1.0, std::max(0.0, linear));
    const double srgb = clamped <= 0.0031308 ? 12.92 * clamped
                                             : 1.055 * std::pow(clamped, 1.0 / 2.4) - 0.055;
    return std::min(255.0, std::max(0.0, srgb * 255.0));
}

[[nodiscard]] double srgbToLinear(double srgb255)
{
    const double value = std::min(1.0, std::max(0.0, srgb255 / 255.0));
    return value <= 0.04045 ? value / 12.92 : std::pow((value + 0.055) / 1.055, 2.4);
}

[[nodiscard]] double medianOf(std::vector<double>& values)
{
    if (values.empty()) {
        return 0.0;
    }
    const std::size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle),
                     values.end());
    double result = values[middle];
    if (values.size() % 2 == 0) {
        const double lower =
            *std::max_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle));
        result = 0.5 * (result + lower);
    }
    return result;
}

[[nodiscard]] std::vector<std::uint8_t> morphology(const std::vector<std::uint8_t>& mask,
                                                   std::uint32_t width, std::uint32_t height,
                                                   int radius, bool dilate)
{
    if (radius <= 0) {
        return mask;
    }
    std::vector<std::uint8_t> horizontal(mask.size(), 0);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            std::uint8_t value = dilate ? 0 : 1;
            const int x0 = std::max(0, static_cast<int>(x) - radius);
            const int x1 = std::min(static_cast<int>(width) - 1, static_cast<int>(x) + radius);
            for (int xx = x0; xx <= x1; ++xx) {
                const std::uint8_t sample =
                    mask[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(xx)] != 0
                        ? 1
                        : 0;
                if (dilate) {
                    value = static_cast<std::uint8_t>(value | sample);
                } else {
                    value = static_cast<std::uint8_t>(value & sample);
                }
            }
            horizontal[static_cast<std::size_t>(y) * width + x] = value;
        }
    }
    std::vector<std::uint8_t> result(mask.size(), 0);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            std::uint8_t value = dilate ? 0 : 1;
            const int y0 = std::max(0, static_cast<int>(y) - radius);
            const int y1 = std::min(static_cast<int>(height) - 1, static_cast<int>(y) + radius);
            for (int yy = y0; yy <= y1; ++yy) {
                const std::uint8_t sample =
                    horizontal[static_cast<std::size_t>(yy) * width + x] != 0 ? 1 : 0;
                if (dilate) {
                    value = static_cast<std::uint8_t>(value | sample);
                } else {
                    value = static_cast<std::uint8_t>(value & sample);
                }
            }
            result[static_cast<std::size_t>(y) * width + x] = value;
        }
    }
    return result;
}

// Keep the largest 4-connected foreground component and fill enclosed background holes
// (holes that do not touch the image border). The subject is one connected object (or the
// dominant one); this removes detached background speckle without needing truth.
void keepLargestForegroundAndFillHoles(std::vector<std::uint8_t>& mask, std::uint32_t width,
                                       std::uint32_t height)
{
    const std::size_t count = static_cast<std::size_t>(width) * height;
    std::vector<int> label(count, -1);
    std::vector<std::size_t> stack;
    stack.reserve(count / 4);
    int bestLabel = -1;
    std::size_t bestArea = 0;
    int nextLabel = 0;
    for (std::size_t start = 0; start < count; ++start) {
        if (mask[start] == 0 || label[start] >= 0) {
            continue;
        }
        const int current = nextLabel++;
        label[start] = current;
        stack.push_back(start);
        std::size_t area = 0;
        while (!stack.empty()) {
            const std::size_t index = stack.back();
            stack.pop_back();
            ++area;
            const std::uint32_t x = static_cast<std::uint32_t>(index % width);
            const std::uint32_t y = static_cast<std::uint32_t>(index / width);
            if (x > 0) {
                const std::size_t neighbor = index - 1;
                if (mask[neighbor] != 0 && label[neighbor] < 0) {
                    label[neighbor] = current;
                    stack.push_back(neighbor);
                }
            }
            if (x + 1 < width) {
                const std::size_t neighbor = index + 1;
                if (mask[neighbor] != 0 && label[neighbor] < 0) {
                    label[neighbor] = current;
                    stack.push_back(neighbor);
                }
            }
            if (y > 0) {
                const std::size_t neighbor = index - width;
                if (mask[neighbor] != 0 && label[neighbor] < 0) {
                    label[neighbor] = current;
                    stack.push_back(neighbor);
                }
            }
            if (y + 1 < height) {
                const std::size_t neighbor = index + width;
                if (mask[neighbor] != 0 && label[neighbor] < 0) {
                    label[neighbor] = current;
                    stack.push_back(neighbor);
                }
            }
        }
        if (area > bestArea) {
            bestArea = area;
            bestLabel = current;
        }
    }
    for (std::size_t index = 0; index < count; ++index) {
        mask[index] = label[index] >= 0 && label[index] == bestLabel ? 1 : 0;
    }
    if (bestLabel < 0) {
        return;
    }
    // Flood the exterior background from the image border; unvisited background pixels
    // are enclosed holes and belong to the foreground mask.
    std::vector<std::uint8_t> exterior(count, 0);
    auto pushIfBackground = [&](std::uint32_t x, std::uint32_t y) {
        const std::size_t index = static_cast<std::size_t>(y) * width + x;
        if (mask[index] == 0 && exterior[index] == 0) {
            exterior[index] = 1;
            stack.push_back(index);
        }
    };
    for (std::uint32_t x = 0; x < width; ++x) {
        pushIfBackground(x, 0);
        pushIfBackground(x, height - 1);
    }
    for (std::uint32_t y = 0; y < height; ++y) {
        pushIfBackground(0, y);
        pushIfBackground(width - 1, y);
    }
    while (!stack.empty()) {
        const std::size_t index = stack.back();
        stack.pop_back();
        const std::uint32_t x = static_cast<std::uint32_t>(index % width);
        const std::uint32_t y = static_cast<std::uint32_t>(index / width);
        if (x > 0) {
            pushIfBackground(x - 1, y);
        }
        if (x + 1 < width) {
            pushIfBackground(x + 1, y);
        }
        if (y > 0) {
            pushIfBackground(x, y - 1);
        }
        if (y + 1 < height) {
            pushIfBackground(x, y + 1);
        }
    }
    for (std::size_t index = 0; index < count; ++index) {
        if (mask[index] == 0 && exterior[index] == 0) {
            mask[index] = 1;
        }
    }
}

} // namespace

std::vector<std::uint8_t> dilateBinaryMask(const std::vector<std::uint8_t>& mask,
                                           std::uint32_t width, std::uint32_t height, int radius)
{
    if (mask.size() != static_cast<std::size_t>(width) * height) {
        return mask;
    }
    return morphology(mask, width, height, radius, true);
}

BackgroundSeparation analyzeStaticBackground(const std::vector<LinearImage>& images,
                                             const BackgroundSeparationOptions& options)
{
    BackgroundSeparation result;
    result.gains.assign(images.size(), {1.0, 1.0, 1.0});
    result.enabled = images.size() >= static_cast<std::size_t>(options.minimumImages);
    if (!result.enabled) {
        result.reason = "too few images for temporal background analysis";
        return result;
    }
    const std::uint32_t width = images.front().width;
    const std::uint32_t height = images.front().height;
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    if (width < 8 || height < 8) {
        result.enabled = false;
        result.reason = "image too small for temporal background analysis";
        return result;
    }
    for (const LinearImage& image : images) {
        if (image.width != width || image.height != height ||
            image.rgba.size() != pixels * 4) {
            result.enabled = false;
            result.reason = "image dimensions differ; temporal analysis requires one camera";
            return result;
        }
    }
    const std::size_t imageCount = images.size();
    // sRGB 8-bit view of every image, matching the extractor's display-space detection.
    std::vector<std::vector<std::uint8_t>> srgb(imageCount,
                                                std::vector<std::uint8_t>(pixels * 3, 0));
    for (std::size_t index = 0; index < imageCount; ++index) {
        const LinearImage& image = images[index];
        for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
            for (int channel = 0; channel < 3; ++channel) {
                const double value =
                    linearToSrgb255(static_cast<double>(image.rgba[pixel * 4 + channel]));
                srgb[index][pixel * 3 + channel] =
                    static_cast<std::uint8_t>(std::lround(std::min(255.0, std::max(0.0, value))));
            }
        }
    }
    // Per-pixel temporal median as the order-independent reference (display space for
    // colour clustering, linear light for photometric gain estimation).
    std::vector<std::uint8_t> reference(pixels * 3, 0);
    std::vector<double> referenceLinear(pixels * 3, 0.0);
    std::vector<double> scratch(imageCount);
    for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
        for (int channel = 0; channel < 3; ++channel) {
            for (std::size_t index = 0; index < imageCount; ++index) {
                scratch[index] = srgb[index][pixel * 3 + channel];
            }
            reference[pixel * 3 + channel] =
                static_cast<std::uint8_t>(std::lround(medianOf(scratch)));
            for (std::size_t index = 0; index < imageCount; ++index) {
                scratch[index] = static_cast<double>(
                    images[index].rgba[pixel * 4 + static_cast<std::size_t>(channel)]);
            }
            referenceLinear[pixel * 3 + channel] = medianOf(scratch);
        }
    }
    // Estimate per-image/channel gain by the mode of the log-ratio histogram against the
    // temporal median, then refine with a median inside the winning mode. A textured
    // static backdrop forms a sharp peak even when a large moving subject fills the rest;
    // ordinary median-of-ratios would be dragged when foreground and background are both
    // large, and it also handles exposure/white-balance drift before masking.
    const double logMin = -std::log(options.maximumGain);
    const double logSpan = 2.0 * std::log(options.maximumGain);
    const int bins = std::max(16, options.histogramBins);
    std::vector<int> histogram(static_cast<std::size_t>(bins), 0);
    for (std::size_t index = 0; index < imageCount; ++index) {
        for (int channel = 0; channel < 3; ++channel) {
            std::fill(histogram.begin(), histogram.end(), 0);
            for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
                const double ref = reference[pixel * 3 + channel];
                const double refLinear = referenceLinear[pixel * 3 + channel];
                const double value =
                    static_cast<double>(images[index].rgba[pixel * 4 + static_cast<std::size_t>(channel)]);
                if (ref < options.referenceLevel || ref > 250.0 || refLinear <= 1e-5 ||
                    value <= 1e-5) {
                    continue;
                }
                const double ratio = value / refLinear;
                if (!(ratio > 0.0)) {
                    continue;
                }
                const double logRatio = std::log(ratio);
                if (logRatio < logMin || logRatio > logMin + logSpan) {
                    continue;
                }
                const int bin = std::min(
                    bins - 1, static_cast<int>((logRatio - logMin) / logSpan * bins));
                ++histogram[static_cast<std::size_t>(bin)];
            }
            int bestBin = -1;
            int bestCount = 0;
            for (int bin = 0; bin < bins; ++bin) {
                if (histogram[static_cast<std::size_t>(bin)] > bestCount) {
                    bestCount = histogram[static_cast<std::size_t>(bin)];
                    bestBin = bin;
                }
            }
            double gain = 1.0;
            if (bestBin >= 0 && bestCount > 0) {
                const double center = logMin + (bestBin + 0.5) * logSpan / bins;
                const double halfWidth = 1.5 * logSpan / bins;
                std::vector<double> peak;
                peak.reserve(pixels / 4);
                for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
                    const double ref = reference[pixel * 3 + channel];
                    const double refLinear = referenceLinear[pixel * 3 + channel];
                    const double value = static_cast<double>(
                        images[index].rgba[pixel * 4 + static_cast<std::size_t>(channel)]);
                    if (ref < options.referenceLevel || ref > 250.0 || refLinear <= 1e-5 ||
                        value <= 1e-5) {
                        continue;
                    }
                    const double ratio = value / refLinear;
                    if (!(ratio > 0.0)) {
                        continue;
                    }
                    const double logRatio = std::log(ratio);
                    if (std::fabs(logRatio - center) <= halfWidth) {
                        peak.push_back(ratio);
                    }
                }
                if (!peak.empty()) {
                    gain = medianOf(peak);
                }
            }
            result.gains[index][static_cast<std::size_t>(channel)] =
                std::min(options.maximumGain, std::max(options.minimumGain, gain));
        }
    }
    // Temporal dispersion after sRGB-domain gain normalisation, then a linear-light
    // refinement on the first-pass static pixels so exposure/white-balance drift is
    // removed in the same space the renderer applied it.
    const auto buildNormalizedSrgb = [&](const std::vector<std::array<double, 3>>& gains) {
        std::vector<std::vector<std::uint8_t>> normalized(
            imageCount, std::vector<std::uint8_t>(pixels * 3, 0));
        for (std::size_t index = 0; index < imageCount; ++index) {
            const LinearImage& image = images[index];
            for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
                for (int channel = 0; channel < 3; ++channel) {
                    const double linear =
                        static_cast<double>(image.rgba[pixel * 4 + channel]) /
                        std::max(1e-9, gains[index][static_cast<std::size_t>(channel)]);
                    normalized[index][pixel * 3 + channel] = static_cast<std::uint8_t>(
                        std::lround(std::min(255.0, std::max(0.0, linearToSrgb255(linear)))));
                }
            }
        }
        return normalized;
    };
    const auto dispersionOf = [&](const std::vector<std::vector<std::uint8_t>>& normalized) {
        std::vector<double> dispersion(pixels, 0.0);
        std::vector<double> low(imageCount);
        std::vector<double> high(imageCount);
        const std::size_t lowIndex =
            static_cast<std::size_t>(std::floor(0.10 * static_cast<double>(imageCount - 1)));
        const std::size_t highIndex =
            static_cast<std::size_t>(std::ceil(0.90 * static_cast<double>(imageCount - 1)));
        for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
            double sum = 0.0;
            for (int channel = 0; channel < 3; ++channel) {
                for (std::size_t index = 0; index < imageCount; ++index) {
                    low[index] = normalized[index][pixel * 3 + channel];
                }
                std::nth_element(low.begin(),
                                 low.begin() + static_cast<std::ptrdiff_t>(lowIndex), low.end());
                const double p10 = low[lowIndex];
                for (std::size_t index = 0; index < imageCount; ++index) {
                    high[index] = normalized[index][pixel * 3 + channel];
                }
                std::nth_element(high.begin(),
                                 high.begin() + static_cast<std::ptrdiff_t>(highIndex),
                                 high.end());
                const double p90 = high[highIndex];
                sum += std::fabs(p90 - p10);
            }
            dispersion[pixel] = sum / 3.0;
        }
        return dispersion;
    };
    // First pass without photometric normalisation guards the gain estimate itself:
    // normalised background pixels are nearly identical, so their median ratio in linear
    // light recovers the exact renderer gain.
    std::vector<std::array<double, 3>> gains = result.gains;
    std::vector<double> firstDispersion = dispersionOf(buildNormalizedSrgb(gains));
    std::vector<std::uint8_t> firstStatic(pixels, 0);
    std::size_t firstStaticCount = 0;
    for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
        if (firstDispersion[pixel] < options.staticDispersion) {
            firstStatic[pixel] = 1;
            ++firstStaticCount;
        }
    }
    if (firstStaticCount >= 100) {
        for (std::size_t index = 0; index < imageCount; ++index) {
            const LinearImage& image = images[index];
            for (int channel = 0; channel < 3; ++channel) {
                std::vector<double> ratios;
                ratios.reserve(firstStaticCount);
                for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
                    if (firstStatic[pixel] == 0) {
                        continue;
                    }
                    const double refSrgb = reference[pixel * 3 + channel];
                    if (refSrgb < options.referenceLevel) {
                        continue;
                    }
                    const double refLinear = srgbToLinear(refSrgb);
                    const double value = static_cast<double>(image.rgba[pixel * 4 + channel]);
                    if (refLinear > 1e-5 && value > 1e-5) {
                        ratios.push_back(value / refLinear);
                    }
                }
                if (ratios.size() >= 100) {
                    const double gain = medianOf(ratios);
                    gains[index][static_cast<std::size_t>(channel)] =
                        std::min(options.maximumGain, std::max(options.minimumGain, gain));
                }
            }
        }
    }
    const std::vector<std::vector<std::uint8_t>> normalized = buildNormalizedSrgb(gains);
    const std::vector<double> dispersion = dispersionOf(normalized);
    // Per-pixel temporal colour mode: the static backdrop repeats the same RGB triple in
    // every view in which it is unoccluded, so it forms a dense cluster even when a
    // rotating subject covers the pixel in other views. Pixels with no repeated colour
    // (world-fixed room with parallax, ordinary orbiting scene) are always foreground.
    std::vector<std::uint8_t> backgroundValid(pixels, 0);
    std::vector<std::uint8_t> modeColor(pixels * 3, 128);
    const int minimumModeCount =
        std::max(4, static_cast<int>(std::ceil(options.minimumModeFraction *
                                               static_cast<double>(imageCount))));
    const double tolerance = options.foregroundTolerance;
    std::vector<double> valuesR(imageCount);
    std::vector<double> valuesG(imageCount);
    std::vector<double> valuesB(imageCount);
    std::vector<double> clusterR;
    std::vector<double> clusterG;
    std::vector<double> clusterB;
    clusterR.reserve(imageCount);
    clusterG.reserve(imageCount);
    clusterB.reserve(imageCount);
    for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
        for (std::size_t index = 0; index < imageCount; ++index) {
            valuesR[index] = normalized[index][pixel * 3 + 0];
            valuesG[index] = normalized[index][pixel * 3 + 1];
            valuesB[index] = normalized[index][pixel * 3 + 2];
        }
        int bestIndex = -1;
        int bestCount = 0;
        for (std::size_t candidate = 0; candidate < imageCount; ++candidate) {
            int count = 0;
            for (std::size_t other = 0; other < imageCount; ++other) {
                if (std::fabs(valuesR[candidate] - valuesR[other]) <= tolerance &&
                    std::fabs(valuesG[candidate] - valuesG[other]) <= tolerance &&
                    std::fabs(valuesB[candidate] - valuesB[other]) <= tolerance) {
                    ++count;
                }
            }
            bool better = count > bestCount;
            if (!better && count == bestCount && bestIndex >= 0) {
                // Order-independent tie-break: the lexicographically smaller RGB triple.
                const std::size_t best = static_cast<std::size_t>(bestIndex);
                better = valuesR[candidate] < valuesR[best] ||
                         (valuesR[candidate] == valuesR[best] &&
                          (valuesG[candidate] < valuesG[best] ||
                           (valuesG[candidate] == valuesG[best] &&
                            valuesB[candidate] < valuesB[best])));
            }
            if (better) {
                bestCount = count;
                bestIndex = static_cast<int>(candidate);
            }
        }
        if (bestIndex < 0 || bestCount < minimumModeCount) {
            continue;
        }
        const std::size_t best = static_cast<std::size_t>(bestIndex);
        clusterR.clear();
        clusterG.clear();
        clusterB.clear();
        for (std::size_t other = 0; other < imageCount; ++other) {
            if (std::fabs(valuesR[best] - valuesR[other]) <= tolerance &&
                std::fabs(valuesG[best] - valuesG[other]) <= tolerance &&
                std::fabs(valuesB[best] - valuesB[other]) <= tolerance) {
                clusterR.push_back(valuesR[other]);
                clusterG.push_back(valuesG[other]);
                clusterB.push_back(valuesB[other]);
            }
        }
        backgroundValid[pixel] = 1;
        modeColor[pixel * 3 + 0] = static_cast<std::uint8_t>(
            std::lround(std::min(255.0, std::max(0.0, medianOf(clusterR)))));
        modeColor[pixel * 3 + 1] = static_cast<std::uint8_t>(
            std::lround(std::min(255.0, std::max(0.0, medianOf(clusterG)))));
        modeColor[pixel * 3 + 2] = static_cast<std::uint8_t>(
            std::lround(std::min(255.0, std::max(0.0, medianOf(clusterB)))));
    }
    std::vector<std::vector<std::uint8_t>> masks;
    masks.reserve(imageCount);
    std::vector<double> foregroundFractions;
    foregroundFractions.reserve(imageCount);
    for (std::size_t index = 0; index < imageCount; ++index) {
        std::vector<std::uint8_t> foreground(pixels, 0);
        for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
            if (dispersion[pixel] < options.staticDispersion) {
                foreground[pixel] = 0;
                continue;
            }
            if (backgroundValid[pixel] == 0) {
                foreground[pixel] = 1;
                continue;
            }
            const bool sameAsBackground =
                std::fabs(static_cast<double>(normalized[index][pixel * 3 + 0]) -
                          static_cast<double>(modeColor[pixel * 3 + 0])) <= tolerance &&
                std::fabs(static_cast<double>(normalized[index][pixel * 3 + 1]) -
                          static_cast<double>(modeColor[pixel * 3 + 1])) <= tolerance &&
                std::fabs(static_cast<double>(normalized[index][pixel * 3 + 2]) -
                          static_cast<double>(modeColor[pixel * 3 + 2])) <= tolerance;
            foreground[pixel] = sameAsBackground ? 0 : 1;
        }
        // Clean the mask: open removes isolated speckle, close joins thin gaps, the
        // largest component keeps the subject, and enclosed holes are filled.
        if (options.openRadius > 0) {
            foreground = morphology(foreground, width, height, options.openRadius, false);
            foreground = morphology(foreground, width, height, options.openRadius, true);
        }
        if (options.closeRadius > 0) {
            foreground = morphology(foreground, width, height, options.closeRadius, true);
            foreground = morphology(foreground, width, height, options.closeRadius, false);
        }
        keepLargestForegroundAndFillHoles(foreground, width, height);
        std::size_t foregroundCount = 0;
        for (const std::uint8_t value : foreground) {
            foregroundCount += value != 0 ? 1 : 0;
        }
        foregroundFractions.push_back(static_cast<double>(foregroundCount) /
                                      static_cast<double>(pixels));
        masks.push_back(std::move(foreground));
    }
    std::sort(foregroundFractions.begin(), foregroundFractions.end());
    const double foregroundFraction =
        foregroundFractions.empty() ? 0.0 : foregroundFractions[foregroundFractions.size() / 2];
    result.gains = std::move(gains);
    result.gainMin = std::numeric_limits<double>::infinity();
    result.gainMax = 0.0;
    for (const auto& imageGains : result.gains) {
        for (const double gain : imageGains) {
            result.gainMin = std::min(result.gainMin, gain);
            result.gainMax = std::max(result.gainMax, gain);
        }
    }
    if (!std::isfinite(result.gainMin) || !std::isfinite(result.gainMax)) {
        result.gainMin = 1.0;
        result.gainMax = 1.0;
    }
    result.staticFraction = 1.0 - foregroundFraction;
    result.foregroundFractionMedian = foregroundFraction;
    if (result.staticFraction < options.minimumStaticFraction) {
        result.detected = false;
        result.reason = "no substantial camera-fixed static background layer";
        result.gains.assign(images.size(), {1.0, 1.0, 1.0});
        result.gainMin = 1.0;
        result.gainMax = 1.0;
        return result;
    }
    if (foregroundFraction < options.minimumForegroundFraction) {
        result.detected = true;
        result.reason = "static background detected but foreground support is negligible";
        result.foregroundMasks.assign(imageCount, std::vector<std::uint8_t>(pixels, 0));
        return result;
    }
    result.detected = true;
    result.reason = "camera-fixed static background separated from moving foreground";
    result.foregroundMasks = std::move(masks);
    return result;
}

} // namespace arcmesh::sfm
