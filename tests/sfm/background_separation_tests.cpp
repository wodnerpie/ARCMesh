// RGB-only static-background separation and foreground-masked feature extraction tests.
// These are synthetic unit regressions (generated fixtures), not quality confirmation.

#include "image/linear_image.h"
#include "sfm/background_separation.h"
#include "sfm/extract_opencv.h"
#include "sfm/features.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using arcmesh::LinearImage;
using arcmesh::sfm::BackgroundSeparation;
using arcmesh::sfm::BackgroundSeparationOptions;
using arcmesh::sfm::FeatureOptions;
using arcmesh::sfm::analyzeStaticBackground;
using arcmesh::sfm::dilateBinaryMask;
using arcmesh::sfm::extractFeatures;
using arcmesh::sfm::extractFeaturesOpencv;
using arcmesh::sfm::opencvExtractorAvailable;

int failures = 0;

void expect(bool condition, const std::string& message)
{
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

void setPixel(LinearImage& image, std::uint32_t x, std::uint32_t y, double r, double g, double b)
{
    const std::size_t index =
        (static_cast<std::size_t>(y) * image.width + static_cast<std::size_t>(x)) * 4;
    image.rgba[index + 0] = static_cast<float>(r);
    image.rgba[index + 1] = static_cast<float>(g);
    image.rgba[index + 2] = static_cast<float>(b);
    image.rgba[index + 3] = 1.0f;
}

LinearImage makeDriftingScene(std::uint32_t width, std::uint32_t height, int frame, int frames)
{
    LinearImage image;
    image.width = width;
    image.height = height;
    image.rgba.assign(static_cast<std::size_t>(width) * height * 4, 0.0f);
    const double exposure = 1.0 + 0.06 * (static_cast<double>(frame) -
                                         0.5 * static_cast<double>(frames - 1));
    const double gains[3] = {exposure, 1.0 + 0.02 * (frame - frames / 2), 1.0 - 0.03 * (frame - frames / 2)};
    // Static high-contrast textured backdrop: deterministic pseudo-random cells.
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            std::uint32_t hash = x * 73856093u ^ y * 19349663u ^ 0x9E3779B9u;
            hash ^= hash >> 13;
            hash *= 0x5bd1e995u;
            hash ^= hash >> 15;
            const double r = 0.08 + 0.85 * static_cast<double>((hash >> 0) & 255u) / 255.0;
            const double g = 0.08 + 0.85 * static_cast<double>((hash >> 8) & 255u) / 255.0;
            const double b = 0.08 + 0.85 * static_cast<double>((hash >> 16) & 255u) / 255.0;
            setPixel(image, x, y, r * gains[0], g * gains[1], b * gains[2]);
        }
    }
    // Moving foreground blob with changing texture (a rotating subject proxy).
    const int cx = static_cast<int>(width) / 2 + (frame % 3) - 1;
    const int cy = static_cast<int>(height) / 2 + ((frame / 3) % 3) - 1;
    const int radius = static_cast<int>(std::min(width, height)) / 5;
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            if (dx * dx + dy * dy > radius * radius) {
                continue;
            }
            const int x = cx + dx;
            const int y = cy + dy;
            if (x < 0 || y < 0 || x >= static_cast<int>(width) || y >= static_cast<int>(height)) {
                continue;
            }
            const double angle = 0.47 * frame + 0.11 * frame * frame * 0.07;
            const double wave = 0.5 + 0.38 * std::sin(0.7 * dx + 0.4 * dy + angle) *
                                           std::cos(0.5 * dy - 0.3 * dx - 0.7 * angle);
            setPixel(image, static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y),
                     std::clamp(0.12 + 0.76 * wave, 0.05, 0.95) * gains[0],
                     std::clamp(0.16 + 0.68 * (1.0 - wave), 0.05, 0.95) * gains[1],
                     std::clamp(0.20 + 0.60 * wave, 0.05, 0.95) * gains[2]);
        }
    }
    return image;
}

void testStaticBackgroundWithDrift()
{
    const std::uint32_t width = 72;
    const std::uint32_t height = 64;
    const int frames = 12;
    std::vector<LinearImage> images;
    for (int frame = 0; frame < frames; ++frame) {
        images.push_back(makeDriftingScene(width, height, frame, frames));
    }
    const BackgroundSeparation separation = analyzeStaticBackground(images);
    expect(separation.enabled, "drift scene analysis enabled");
    expect(separation.detected, "drift scene detects the camera-fixed static backdrop");
    expect(separation.foregroundMasks.size() == images.size(), "one foreground mask per image");
    expect(separation.staticFraction > 0.4 && separation.staticFraction < 0.95,
           "static fraction is substantial but not everything");
    expect(separation.gainMin < 0.90 && separation.gainMax > 1.10,
           "exposure/white-balance gains are estimated");
    if (separation.foregroundMasks.size() == images.size()) {
        const std::vector<std::uint8_t>& mask = separation.foregroundMasks[0];
        expect(mask.size() == static_cast<std::size_t>(width) * height, "mask size");
        expect(mask[0] == 0 && mask[width - 1] == 0, "textured background corners are masked out");
        const std::size_t center = static_cast<std::size_t>(height / 2) * width + width / 2;
        expect(mask[center] == 1, "moving subject center is foreground");
        std::size_t count = 0;
        for (const std::uint8_t value : mask) {
            count += value != 0 ? 1 : 0;
        }
        const double fraction = static_cast<double>(count) / static_cast<double>(mask.size());
        expect(fraction > 0.07 && fraction < 0.35, "foreground fraction matches the moving blob");
    }
    // Order independence: permute the unordered image set and check per-image results.
    std::vector<LinearImage> reversed(images.rbegin(), images.rend());
    const BackgroundSeparation reversedSeparation = analyzeStaticBackground(reversed);
    expect(reversedSeparation.detected == separation.detected, "permutation detection invariant");
    expect(reversedSeparation.foregroundMasks.size() == separation.foregroundMasks.size(),
           "permutation mask count invariant");
    if (reversedSeparation.foregroundMasks.size() == separation.foregroundMasks.size()) {
        bool masksEqual = true;
        bool gainsEqual = true;
        for (std::size_t index = 0; index < images.size(); ++index) {
            const std::size_t other = images.size() - 1 - index;
            if (reversedSeparation.foregroundMasks[other] != separation.foregroundMasks[index]) {
                masksEqual = false;
            }
            for (int channel = 0; channel < 3; ++channel) {
                const double a = reversedSeparation.gains[other][static_cast<std::size_t>(channel)];
                const double b = separation.gains[index][static_cast<std::size_t>(channel)];
                if (std::fabs(a - b) > 1e-9) {
                    gainsEqual = false;
                }
            }
        }
        expect(masksEqual, "foreground masks are invariant to image order");
        expect(gainsEqual, "photometric gains are invariant to image order");
    }
    // RGB-only: results must not depend on any truth or mask input (only images exist).
    expect(separation.reason.find("static background") != std::string::npos,
           "detection reason is reported");
}

void testMovingBackgroundIsNotSuppressed()
{
    const std::uint32_t width = 64;
    const std::uint32_t height = 64;
    const int frames = 6;
    std::vector<LinearImage> images;
    for (int frame = 0; frame < frames; ++frame) {
        LinearImage image;
        image.width = width;
        image.height = height;
        image.rgba.assign(static_cast<std::size_t>(width) * height * 4, 0.0f);
        for (std::uint32_t y = 0; y < height; ++y) {
            for (std::uint32_t x = 0; x < width; ++x) {
                const std::uint32_t shifted = (x + static_cast<std::uint32_t>(frame) * 11u) % width;
                std::uint32_t hash = shifted * 2654435761u ^ y * 40503u ^ 0xA5A5A5A5u;
                hash ^= hash >> 16;
                hash *= 0x7feb352du;
                const double r = 0.1 + 0.8 * static_cast<double>((hash >> 0) & 255u) / 255.0;
                const double g = 0.1 + 0.8 * static_cast<double>((hash >> 8) & 255u) / 255.0;
                const double b = 0.1 + 0.8 * static_cast<double>((hash >> 16) & 255u) / 255.0;
                setPixel(image, x, y, r, g, b);
            }
        }
        images.push_back(std::move(image));
    }
    const BackgroundSeparation separation = analyzeStaticBackground(images);
    expect(separation.enabled, "moving background analysis enabled");
    expect(!separation.detected, "world-fixed moving background is not treated as static");
    expect(separation.foregroundMasks.empty(), "no suppression mask without static background");
    bool gainsUnity = true;
    for (const auto& imageGains : separation.gains) {
        for (const double gain : imageGains) {
            if (std::fabs(gain - 1.0) > 1e-12) {
                gainsUnity = false;
            }
        }
    }
    expect(gainsUnity, "non-detected analysis leaves gains at one");
}

void testTooFewAndMismatchedImages()
{
    std::vector<LinearImage> two;
    two.push_back(makeDriftingScene(32, 32, 0, 2));
    two.push_back(makeDriftingScene(32, 32, 1, 2));
    const BackgroundSeparation few = analyzeStaticBackground(two);
    expect(!few.enabled && !few.detected, "two images are not enough for temporal analysis");
    std::vector<LinearImage> mismatched;
    mismatched.push_back(makeDriftingScene(32, 32, 0, 4));
    mismatched.push_back(makeDriftingScene(32, 32, 1, 4));
    mismatched.push_back(makeDriftingScene(40, 32, 2, 4));
    mismatched.push_back(makeDriftingScene(32, 32, 3, 4));
    const BackgroundSeparation mismatch = analyzeStaticBackground(mismatched);
    expect(!mismatch.enabled && !mismatch.detected,
           "mixed image dimensions refuse temporal analysis");
    expect(!mismatch.reason.empty(), "mismatch reason reported");
}

void testDilateMask()
{
    std::vector<std::uint8_t> mask(25, 0);
    mask[12] = 1;
    const std::vector<std::uint8_t> dilated = dilateBinaryMask(mask, 5, 5, 1);
    expect(dilated.size() == 25, "dilate keeps size");
    int count = 0;
    for (const std::uint8_t value : dilated) {
        count += value != 0 ? 1 : 0;
    }
    expect(count == 9, "radius-one dilation of a single pixel covers 3x3");
    expect(dilated[6] == 1 && dilated[18] == 1 && dilated[7] == 1, "dilated neighborhood");
    expect(dilated[0] == 0, "dilation does not fill far pixels");
    const std::vector<std::uint8_t> wrong = dilateBinaryMask(mask, 4, 5, 1);
    expect(wrong == mask, "size mismatch returns input unchanged");
}

void testMaskedSiftBudget()
{
    if (!opencvExtractorAvailable()) {
        std::cout << "opencv extractor unavailable; masked SIFT test skipped\n";
        return;
    }
    const std::uint32_t width = 128;
    const std::uint32_t height = 96;
    LinearImage image;
    image.width = width;
    image.height = height;
    image.rgba.assign(static_cast<std::size_t>(width) * height * 4, 0.0f);
    std::vector<std::uint8_t> mask(static_cast<std::size_t>(width) * height, 0);
    const int x0 = 36;
    const int x1 = 92;
    const int y0 = 20;
    const int y1 = 76;
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const bool inside = x >= static_cast<std::uint32_t>(x0) &&
                                x < static_cast<std::uint32_t>(x1) &&
                                y >= static_cast<std::uint32_t>(y0) &&
                                y < static_cast<std::uint32_t>(y1);
            if (inside) {
                mask[static_cast<std::size_t>(y) * width + x] = 1;
                // Low-contrast textured subject inside the mask.
                const double fx = static_cast<double>(x);
                const double fy = static_cast<double>(y);
                const double value = 0.42 + 0.06 * std::sin(0.55 * fx) * std::cos(0.47 * fy) +
                                     0.04 * std::sin(1.31 * fx + 0.9 * fy);
                setPixel(image, x, y, value, value * 0.95, value * 0.9);
            } else {
                // High-contrast checker background outside the mask; without background
                // replacement it would consume the entire keypoint budget.
                const bool dark = ((x / 2) + (y / 2)) % 2 == 0;
                const double value = dark ? 0.02 : 0.98;
                setPixel(image, x, y, value, value, value);
            }
        }
    }
    FeatureOptions options;
    options.maxKeypoints = 80;
    options.contrastThreshold = 0.01;
    options.localContrast = true;
    options.detectionMask = &mask;
    const arcmesh::sfm::ImageFeatures features =
        extractFeaturesOpencv(image, 1, "masked.png", options);
    expect(!features.keypoints.empty(), "masked extraction finds subject keypoints");
    expect(features.keypoints.size() <= 80, "keypoint cap is respected");
    bool allInside = true;
    for (const auto& point : features.keypoints) {
        if (point.x < static_cast<double>(x0) - 1.0 || point.y < static_cast<double>(y0) - 1.0 ||
            point.x >= static_cast<double>(x1) + 1.0 || point.y >= static_cast<double>(y1) + 1.0) {
            allInside = false;
        }
    }
    expect(allInside, "background checkerboard receives no keypoints when masked");
    expect(static_cast<int>(features.keypoints.size()) >= 20,
           "masked keypoint budget is spent on the subject, not the background");

    FeatureOptions badOptions;
    badOptions.detectionMask = &mask;
    bool nativeThrew = false;
    try {
        (void)extractFeatures(image, 1, "masked.png", badOptions);
    } catch (const std::invalid_argument&) {
        nativeThrew = true;
    }
    expect(nativeThrew, "native extractor refuses a detection mask instead of ignoring it");
    std::vector<std::uint8_t> shortMask(10, 1);
    badOptions.detectionMask = &shortMask;
    bool sizeThrew = false;
    try {
        (void)extractFeaturesOpencv(image, 1, "masked.png", badOptions);
    } catch (const std::invalid_argument&) {
        sizeThrew = true;
    }
    expect(sizeThrew, "OpenCV extractor refuses a mask with wrong dimensions");
}

} // namespace

int main()
{
    try {
        testStaticBackgroundWithDrift();
        testMovingBackgroundIsNotSuppressed();
        testTooFewAndMismatchedImages();
        testDilateMask();
        testMaskedSiftBudget();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    if (failures != 0) {
        std::cerr << failures << " background-separation test(s) failed\n";
        return 1;
    }
    std::cout << "background-separation tests passed\n";
    return 0;
}
