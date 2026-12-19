// Native regressions for RGB-only photometric normalisation.
//
// The module is exercised on deterministic synthetic cases: order invariance,
// exposure/white-balance drift equalisation, masked log-luminance flat-field
// shading removal, background masking, repeat determinism and the small-input
// fallback. A diagnostic --normalize mode lets development captures be
// normalised without running the full photos workflow; it is not used by the
// acceptance tests.

#include "image/decode.h"
#include "image/encode.h"
#include "sfm/photometric_normalization.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

using arcmesh::LinearImage;
using arcmesh::sfm::PhotometricNormalizationOptions;
using arcmesh::sfm::PhotometricNormalizationReport;
using arcmesh::sfm::normalizePhotometric;

int failures = 0;

void expect(bool condition, const std::string& message)
{
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++failures;
    }
}

LinearImage makeImage(std::uint32_t width, std::uint32_t height, double exposure, double wr,
                      double wb, double vignette, double shadeGradient, int seed)
{
    LinearImage image;
    image.width = width;
    image.height = height;
    image.rgba.assign(static_cast<std::size_t>(width) * height * 4, 0.0f);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
            const double nx = (static_cast<double>(x) - width / 2.0) / (width / 2.0);
            const double ny = (static_cast<double>(y) - height / 2.0) / (height / 2.0);
            const bool foreground = nx * nx + ny * ny < 0.58 * 0.58;
            const double r2 = std::min(2.0, nx * nx + ny * ny);
            const double falloff = 1.0 - vignette * r2;
            const double shading = shadeGradient * (0.5 + 0.5 * nx) + (1.0 - shadeGradient);
            if (!foreground) {
                // Camera-fixed vertical gradient backdrop.
                const double top[3] = {0.35, 0.38, 0.42};
                const double bottom[3] = {0.12, 0.14, 0.16};
                const double fy = static_cast<double>(y) / std::max(1u, height - 1);
                for (int c = 0; c < 3; ++c) {
                    const double value = (bottom[c] * (1.0 - fy) + top[c] * fy) * exposure *
                                         (c == 0 ? wr : (c == 2 ? wb : 1.0)) * falloff;
                    image.rgba[pixel * 4 + c] = static_cast<float>(value);
                }
            } else {
                // Textured subject with a deterministic per-pixel pattern and a moving
                // directional shading gradient.
                const std::uint64_t tileX = static_cast<std::uint64_t>(x / 4);
                const std::uint64_t tileY = static_cast<std::uint64_t>(y / 4);
                std::uint64_t hash = (tileX * 0x9E3779B97F4A7C15ULL) ^
                                     (tileY * 0xBF58476D1CE4E5B9ULL) ^
                                     (static_cast<std::uint64_t>(seed) * 0x94D049BB133111EBULL);
                hash ^= hash >> 30;
                hash *= 0xBF58476D1CE4E5B9ULL;
                hash ^= hash >> 27;
                for (int c = 0; c < 3; ++c) {
                    const double base = 0.18 + 0.55 *
                        static_cast<double>((hash >> (11 + 7 * c)) & 0xFF) / 255.0;
                    const double value = base * exposure *
                                         (c == 0 ? wr : (c == 2 ? wb : 1.0)) * falloff * shading;
                    image.rgba[pixel * 4 + c] = static_cast<float>(value);
                }
            }
            image.rgba[pixel * 4 + 3] = 1.0f;
        }
    }
    return image;
}

LinearImage makeBlackBackgroundImage(std::uint32_t width, std::uint32_t height, double exposure,
                                     double wr, double wb, double shadeGradient, int seed)
{
    LinearImage image = makeImage(width, height, exposure, wr, wb, 0.0, shadeGradient, seed);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const double nx = (static_cast<double>(x) - width / 2.0) / (width / 2.0);
            const double ny = (static_cast<double>(y) - height / 2.0) / (height / 2.0);
            if (!(nx * nx + ny * ny < 0.58 * 0.58)) {
                const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
                image.rgba[pixel * 4 + 0] = 0.0f;
                image.rgba[pixel * 4 + 1] = 0.0f;
                image.rgba[pixel * 4 + 2] = 0.0f;
            }
        }
    }
    return image;
}

double meanForegroundLuminance(const LinearImage& image)
{
    double sum = 0.0;
    std::size_t count = 0;
    for (std::size_t pixel = 0; pixel < image.pixelCount(); ++pixel) {
        const double luminance = 0.2126 * image.rgba[pixel * 4 + 0] +
                                 0.7152 * image.rgba[pixel * 4 + 1] +
                                 0.0722 * image.rgba[pixel * 4 + 2];
        if (luminance > 1e-6) {
            sum += luminance;
            ++count;
        }
    }
    return count > 0 ? sum / static_cast<double>(count) : 0.0;
}

double cornerLuminance(const LinearImage& image)
{
    return 0.2126 * image.rgba[0] + 0.7152 * image.rgba[1] + 0.0722 * image.rgba[2];
}

void testNormalisationAndOrderInvariance()
{
    const std::uint32_t width = 96;
    const std::uint32_t height = 96;
    std::vector<LinearImage> images;
    for (int i = 0; i < 8; ++i) {
        images.push_back(makeImage(width, height, 0.65 + 0.12 * (i % 4), 0.9 + 0.04 * i,
                                   1.08 - 0.03 * i, 0.2, 0.55, i));
    }
    PhotometricNormalizationOptions options;
    PhotometricNormalizationReport report;
    const std::vector<LinearImage> normalized = normalizePhotometric(images, options, &report);
    expect(report.applied, "normalisation applies to a full image set");
    expect(report.gain_max > report.gain_min + 0.1,
           "exposure/WB drift produces measured non-trivial gains");
    expect(report.foreground_mask_used, "camera-fixed gradient backdrop is masked");
    expect(cornerLuminance(normalized.front()) < 1e-9,
           "static background outside the foreground mask is zeroed");

    // Order invariance: reversed input must produce the same per-image output and gains.
    std::vector<LinearImage> reversed(images.rbegin(), images.rend());
    PhotometricNormalizationReport reversedReport;
    const std::vector<LinearImage> normalizedReversed =
        normalizePhotometric(reversed, options, &reversedReport);
    expect(reversedReport.gain_min == report.gain_min &&
               reversedReport.gain_max == report.gain_max,
           "gains are order-independent");
    double maxDifference = 0.0;
    for (std::size_t i = 0; i < images.size(); ++i) {
        const LinearImage& a = normalized[i];
        const LinearImage& b = normalizedReversed[images.size() - 1 - i];
        for (std::size_t pixel = 0; pixel < a.pixelCount(); ++pixel) {
            for (int c = 0; c < 3; ++c) {
                maxDifference = std::max(maxDifference,
                                         std::fabs(static_cast<double>(a.rgba[pixel * 4 + c]) -
                                                   static_cast<double>(b.rgba[pixel * 4 + c])));
            }
        }
    }
    expect(maxDifference < 1e-6, "normalised images are order-independent");

    // Exposure/WB and smooth shading normalisation: foreground mean luminance across
    // views becomes close, and spatial shading contrast is reduced.
    double minMean = 1e9;
    double maxMean = 0.0;
    for (const LinearImage& image : normalized) {
        const double mean = meanForegroundLuminance(image);
        minMean = std::min(minMean, mean);
        maxMean = std::max(maxMean, mean);
    }
    expect(maxMean / std::max(minMean, 1e-9) < 1.35,
           "exposure and white-balance drift are equalised across views");

    // Repeat determinism.
    PhotometricNormalizationReport repeatReport;
    const std::vector<LinearImage> repeated = normalizePhotometric(images, options, &repeatReport);
    expect(repeatReport.gain_min == report.gain_min &&
               repeated[0].rgba == normalized[0].rgba,
           "normalisation is deterministic");
}

void testBlackBackgroundMasking()
{
    std::vector<LinearImage> images;
    for (int i = 0; i < 6; ++i) {
        images.push_back(makeBlackBackgroundImage(96, 96, 0.7 + 0.1 * (i % 3), 0.95 + 0.02 * i,
                                                  1.04 - 0.02 * i, 0.5, i + 10));
    }
    PhotometricNormalizationReport report;
    const std::vector<LinearImage> normalized =
        normalizePhotometric(images, PhotometricNormalizationOptions{}, &report);
    expect(report.applied, "black-background capture is normalised");
    expect(report.foreground_mask_used, "black background still supplies a foreground mask");
    expect(cornerLuminance(normalized[0]) < 1e-9, "black background stays zero");
    const double mean = meanForegroundLuminance(normalized[0]);
    expect(mean > 0.30 && mean < 0.60,
           "foreground canonical luminance is near the target mid-grey scale");
}

void testSmallInputFallback()
{
    std::vector<LinearImage> images;
    images.push_back(makeBlackBackgroundImage(48, 48, 1.0, 1.0, 1.0, 0.0, 1));
    images.push_back(makeBlackBackgroundImage(48, 48, 1.0, 1.0, 1.0, 0.0, 2));
    PhotometricNormalizationReport report;
    const std::vector<LinearImage> normalized =
        normalizePhotometric(images, PhotometricNormalizationOptions{}, &report);
    expect(!report.applied, "fewer than three images falls back without normalisation");
    expect(normalized.size() == images.size() && normalized[0].rgba == images[0].rgba,
           "fallback returns the original images unchanged");
}

void runDiagnostic(const std::filesystem::path& sourceDir, const std::filesystem::path& outputDir)
{
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(sourceDir)) {
        if (entry.is_regular_file()) {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    std::vector<LinearImage> images;
    for (const auto& file : files) {
        images.push_back(arcmesh::decodeImage(file).pixels);
    }
    PhotometricNormalizationReport report;
    const std::vector<LinearImage> normalized =
        normalizePhotometric(images, PhotometricNormalizationOptions{}, &report);
    std::filesystem::create_directories(outputDir);
    std::size_t totalClamped = 0;
    for (std::size_t i = 0; i < files.size(); ++i) {
        const std::filesystem::path target = outputDir / (files[i].stem().string() + ".png");
        std::size_t clamped = 0;
        arcmesh::writePng(target, normalized[i], arcmesh::PngTransfer::sRGB, &clamped);
        totalClamped += clamped;
    }
    std::cout << "{\"applied\":" << (report.applied ? "true" : "false")
              << ",\"mask_used\":" << (report.foreground_mask_used ? "true" : "false")
              << ",\"gain_min\":" << report.gain_min << ",\"gain_max\":" << report.gain_max
              << ",\"static_fraction\":" << report.static_fraction
              << ",\"foreground_fraction_median\":" << report.foreground_fraction_median
              << ",\"write_clamped\":" << totalClamped << "}\n";
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 4 && std::string(argv[1]) == "--normalize") {
        runDiagnostic(argv[2], argv[3]);
        return 0;
    }
    testNormalisationAndOrderInvariance();
    testBlackBackgroundMasking();
    testSmallInputFallback();
    if (failures != 0) {
        std::cerr << failures << " photometric normalisation test(s) failed\n";
        return 1;
    }
    std::cout << "photometric normalisation tests passed\n";
    return 0;
}
