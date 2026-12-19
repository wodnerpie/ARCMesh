#include "sfm/features.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace arcmesh::sfm {
namespace {

constexpr double kPi = 3.14159265358979323846;

struct GrayImage {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<float> pixels; // 8-bit units, row-major.
};

[[nodiscard]] float at(const GrayImage& image, int x, int y)
{
    x = std::min(std::max(x, 0), static_cast<int>(image.width) - 1);
    y = std::min(std::max(y, 0), static_cast<int>(image.height) - 1);
    return image.pixels[static_cast<std::size_t>(y) * image.width + static_cast<std::size_t>(x)];
}

// Separable Gaussian blur with a truncated kernel (radius = ceil(3 sigma)).
[[nodiscard]] GrayImage gaussianBlur(const GrayImage& source, double sigma)
{
    if (!(sigma > 1e-12) || !std::isfinite(sigma)) {
        return source; // Zero-width blur is the identity; avoid a 0/0 NaN kernel.
    }
    const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<float> kernel(static_cast<std::size_t>(2 * radius + 1), 0.0f);
    double sum = 0.0;
    for (int index = -radius; index <= radius; ++index) {
        const double value = std::exp(-0.5 * (index * index) / (sigma * sigma));
        kernel[static_cast<std::size_t>(index + radius)] = static_cast<float>(value);
        sum += value;
    }
    for (float& value : kernel) {
        value /= static_cast<float>(sum);
    }
    GrayImage horizontal{source.width, source.height,
                         std::vector<float>(source.pixels.size(), 0.0f)};
    for (std::uint32_t y = 0; y < source.height; ++y) {
        for (std::uint32_t x = 0; x < source.width; ++x) {
            double total = 0.0;
            for (int offset = -radius; offset <= radius; ++offset) {
                total += kernel[static_cast<std::size_t>(offset + radius)] *
                         at(source, static_cast<int>(x) + offset, static_cast<int>(y));
            }
            horizontal.pixels[static_cast<std::size_t>(y) * source.width + x] =
                static_cast<float>(total);
        }
    }
    GrayImage result{source.width, source.height, std::vector<float>(source.pixels.size(), 0.0f)};
    for (std::uint32_t y = 0; y < source.height; ++y) {
        for (std::uint32_t x = 0; x < source.width; ++x) {
            double total = 0.0;
            for (int offset = -radius; offset <= radius; ++offset) {
                total += kernel[static_cast<std::size_t>(offset + radius)] *
                         at(horizontal, static_cast<int>(x), static_cast<int>(y) + offset);
            }
            result.pixels[static_cast<std::size_t>(y) * source.width + x] = static_cast<float>(total);
        }
    }
    return result;
}

// 2x2 area average with ceil dimensions: output pixel j covers input pixels 2j, 2j+1,
// so its center is input coordinate 2j + 0.5 in the integer pixel-center convention.
[[nodiscard]] GrayImage downsample2x(const GrayImage& source)
{
    const std::uint32_t width = (source.width + 1) / 2;
    const std::uint32_t height = (source.height + 1) / 2;
    GrayImage result{width, height, std::vector<float>(static_cast<std::size_t>(width) * height, 0.0f)};
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const int x0 = static_cast<int>(2 * x);
            const int y0 = static_cast<int>(2 * y);
            const int x1 = std::min(x0 + 1, static_cast<int>(source.width) - 1);
            const int y1 = std::min(y0 + 1, static_cast<int>(source.height) - 1);
            const float value = 0.25f * (at(source, x0, y0) + at(source, x0, y1) +
                                        at(source, x1, y0) + at(source, x1, y1));
            result.pixels[static_cast<std::size_t>(y) * width + x] = value;
        }
    }
    return result;
}

struct RawKeypoint {
    int octave = 0;
    int layer = 0; // DoG layer index, 0..intervals-1.
    float x = 0.0f;
    float y = 0.0f;
    float scale = 0.0f; // Sigma of the Gaussian image the keypoint sits in.
    float response = 0.0f;
};

} // namespace

std::vector<float> toGrayscale255(const LinearImage& image)
{
    std::vector<float> gray(image.pixelCount(), 0.0f);
    for (std::size_t index = 0; index < image.pixelCount(); ++index) {
        const float* pixel = image.rgba.data() + index * 4;
        // Linear-light Rec. 709 weights, mapped back to 8-bit units.
        const double linear = 0.2126 * pixel[0] + 0.7152 * pixel[1] + 0.0722 * pixel[2];
        const double srgb = linear <= 0.0031308 ? 12.92 * linear
                                                : 1.055 * std::pow(linear, 1.0 / 2.4) - 0.055;
        gray[index] = static_cast<float>(std::min(255.0, std::max(0.0, srgb * 255.0)));
    }
    return gray;
}

ImageFeatures extractFeatures(const LinearImage& image, std::uint64_t imageId,
                              const std::string& name, const FeatureOptions& options)
{
    if (options.localContrast) {
        throw std::invalid_argument(
            "extractFeatures: --feature-contrast requires the OpenCV extractor "
            "(--extractor opencv); the native path refuses rather than silently ignoring it");
    }
    if (options.detectionMask != nullptr) {
        throw std::invalid_argument(
            "extractFeatures: a detection mask requires the OpenCV extractor "
            "(--extractor opencv); the native path refuses rather than silently ignoring it");
    }
    if (image.width < 16 || image.height < 16) {
        throw std::invalid_argument("extractFeatures: image " + name + " is too small (" +
                                    std::to_string(image.width) + "x" +
                                    std::to_string(image.height) + ")");
    }
    GrayImage base{image.width, image.height, toGrayscale255(image)};

    // Per octave: `intervals + 3` Gaussian layers so the DoG has `intervals + 2` layers
    // and extrema can be sought in `intervals` of them. The base of every octave carries
    // sigma = 0.5 in that octave's pixels (level-0 sigma 0.5 * 2^octave, Lowe's scheme): the
    // next octave is the downsample of this octave's sigma = 1.0 layer (k^intervals), not of
    // the raw base, so keypoint scales stay in [0.5*k, 0.5*k^(intervals+1)] octave pixels at
    // every octave and the fixed 16x16 descriptor window below stays scale-consistent.
    const int layers = options.intervals + 3;
    std::vector<std::vector<GrayImage>> pyramid;
    std::vector<double> octaveBaseSigma;
    GrayImage current = base;
    const double baseSigma = 0.5; // The input is assumed pre-blurred to 0.5 px.
    const double k = std::pow(2.0, 1.0 / options.intervals);
    while (true) {
        std::vector<GrayImage> gaussians;
        gaussians.reserve(static_cast<std::size_t>(layers));
        const double sigma = baseSigma;
        for (int layer = 0; layer < layers; ++layer) {
            const double targetSigma = sigma * std::pow(k, layer);
            const double needed = std::sqrt(std::max(targetSigma * targetSigma - sigma * sigma, 0.0));
            gaussians.push_back(gaussianBlur(current, needed));
        }
        pyramid.push_back(std::move(gaussians));
        octaveBaseSigma.push_back(sigma);
        if (std::min(current.width, current.height) / 2 <
            static_cast<std::uint32_t>(options.minimumOctaveSize)) {
            break;
        }
        // The sigma = k^intervals = 2 layer of this octave, i.e. sigma 1.0 in octave pixels,
        // becomes the next octave's base after downsampling (sigma 0.5 in its pixels).
        current = downsample2x(pyramid.back()[static_cast<std::size_t>(options.intervals)]);
        if (pyramid.size() >= 6) {
            break;
        }
    }

    // DoG and extrema.
    std::vector<RawKeypoint> raw;
    const float contrastThreshold =
        static_cast<float>(0.5 * options.contrastThreshold / options.intervals * 255.0);
    for (std::size_t octave = 0; octave < pyramid.size(); ++octave) {
        const auto& gaussians = pyramid[octave];
        std::vector<GrayImage> dogs;
        dogs.reserve(gaussians.size() - 1);
        for (std::size_t layer = 1; layer < gaussians.size(); ++layer) {
            GrayImage difference{gaussians[layer].width, gaussians[layer].height,
                                 std::vector<float>(gaussians[layer].pixels.size(), 0.0f)};
            for (std::size_t index = 0; index < difference.pixels.size(); ++index) {
                difference.pixels[index] = gaussians[layer].pixels[index] - gaussians[layer - 1].pixels[index];
            }
            dogs.push_back(std::move(difference));
        }
        const double sigma0 = octaveBaseSigma[octave] * k; // Sigma of DoG layer 0's upper image.
        for (int layer = 1; layer + 1 < static_cast<int>(dogs.size()); ++layer) {
            const GrayImage& below = dogs[static_cast<std::size_t>(layer - 1)];
            const GrayImage& middle = dogs[static_cast<std::size_t>(layer)];
            const GrayImage& above = dogs[static_cast<std::size_t>(layer + 1)];
            for (int y = 1; y + 1 < static_cast<int>(middle.height); ++y) {
                for (int x = 1; x + 1 < static_cast<int>(middle.width); ++x) {
                    const float value = middle.pixels[static_cast<std::size_t>(y) * middle.width + x];
                    if (std::fabs(value) < contrastThreshold) {
                        continue;
                    }
                    bool extremum = true;
                    for (int dz = -1; dz <= 1 && extremum; ++dz) {
                        for (int dy = -1; dy <= 1 && extremum; ++dy) {
                            for (int dx = -1; dx <= 1; ++dx) {
                                if (dx == 0 && dy == 0 && dz == 0) {
                                    continue;
                                }
                                const GrayImage& image =
                                    dz < 0 ? below : dz > 0 ? above : middle;
                                const float other =
                                    image.pixels[static_cast<std::size_t>(y + dy) * image.width +
                                                 static_cast<std::size_t>(x + dx)];
                                if (value >= 0.0f ? other > value : other < value) {
                                    extremum = false;
                                }
                            }
                        }
                    }
                    if (!extremum) {
                        continue;
                    }
                    // Edge rejection from the Hessian of the DoG image.
                    const float dxx = at(middle, x + 1, y) + at(middle, x - 1, y) - 2.0f * value;
                    const float dyy = at(middle, x, y + 1) + at(middle, x, y - 1) - 2.0f * value;
                    const float dxy = 0.25f * (at(middle, x + 1, y + 1) - at(middle, x + 1, y - 1) -
                                               at(middle, x - 1, y + 1) + at(middle, x - 1, y - 1));
                    const double trace = dxx + dyy;
                    const double determinant = dxx * dyy - dxy * dxy;
                    if (determinant <= 0.0) {
                        continue;
                    }
                    const double ratio = options.edgeRatio;
                    if (trace * trace / determinant >= (ratio + 1.0) * (ratio + 1.0) / ratio) {
                        continue;
                    }
                    // Subpixel/subscale refinement: fit the 3D quadratic of the DoG around
                    // the extremum (x, y, layer) and move to its stationary point. Keypoints
                    // that would move more than half a sample in any dimension are discarded,
                    // as in Lowe's refinement loop.
                    const double g[3] = {
                        0.5 * (at(middle, x + 1, y) - at(middle, x - 1, y)),
                        0.5 * (at(middle, x, y + 1) - at(middle, x, y - 1)),
                        0.5 * (at(above, x, y) - at(below, x, y))};
                    const double h[3][3] = {
                        {static_cast<double>(dxx), static_cast<double>(dxy),
                         0.5 * (at(above, x + 1, y) - at(above, x - 1, y) - at(below, x + 1, y) +
                                at(below, x - 1, y))},
                        {static_cast<double>(dxy), static_cast<double>(dyy),
                         0.5 * (at(above, x, y + 1) - at(above, x, y - 1) - at(below, x, y + 1) +
                                at(below, x, y - 1))},
                        {0.5 * (at(above, x + 1, y) - at(above, x - 1, y) - at(below, x + 1, y) +
                               at(below, x - 1, y)),
                         0.5 * (at(above, x, y + 1) - at(above, x, y - 1) - at(below, x, y + 1) +
                                at(below, x, y - 1)),
                         static_cast<double>(at(above, x, y) + at(below, x, y) - 2.0f * value)}};
                    double hInv[3][3];
                    const double det =
                        h[0][0] * (h[1][1] * h[2][2] - h[1][2] * h[2][1]) -
                        h[0][1] * (h[1][0] * h[2][2] - h[1][2] * h[2][0]) +
                        h[0][2] * (h[1][0] * h[2][1] - h[1][1] * h[2][0]);
                    if (!(std::fabs(det) > 1e-20)) {
                        continue;
                    }
                    hInv[0][0] = (h[1][1] * h[2][2] - h[1][2] * h[2][1]) / det;
                    hInv[0][1] = (h[0][2] * h[2][1] - h[0][1] * h[2][2]) / det;
                    hInv[0][2] = (h[0][1] * h[1][2] - h[0][2] * h[1][1]) / det;
                    hInv[1][0] = (h[1][2] * h[2][0] - h[1][0] * h[2][2]) / det;
                    hInv[1][1] = (h[0][0] * h[2][2] - h[0][2] * h[2][0]) / det;
                    hInv[1][2] = (h[0][2] * h[1][0] - h[0][0] * h[1][2]) / det;
                    hInv[2][0] = (h[1][0] * h[2][1] - h[1][1] * h[2][0]) / det;
                    hInv[2][1] = (h[0][1] * h[2][0] - h[0][0] * h[2][1]) / det;
                    hInv[2][2] = (h[0][0] * h[1][1] - h[0][1] * h[1][0]) / det;
                    const double offset[3] = {
                        -(hInv[0][0] * g[0] + hInv[0][1] * g[1] + hInv[0][2] * g[2]),
                        -(hInv[1][0] * g[0] + hInv[1][1] * g[1] + hInv[1][2] * g[2]),
                        -(hInv[2][0] * g[0] + hInv[2][1] * g[1] + hInv[2][2] * g[2])};
                    if (std::fabs(offset[0]) > 0.5 || std::fabs(offset[1]) > 0.5 ||
                        std::fabs(offset[2]) > 0.5) {
                        continue;
                    }
                    const double refinedX = x + offset[0];
                    const double refinedY = y + offset[1];
                    const double refinedLayer = layer + offset[2];
                    raw.push_back({static_cast<int>(octave), layer,
                                   static_cast<float>(refinedX), static_cast<float>(refinedY),
                                   static_cast<float>(sigma0 * std::pow(k, refinedLayer)),
                                   std::fabs(value + 0.5 * (g[0] * offset[0] + g[1] * offset[1] +
                                                            g[2] * offset[2]))});
                }
            }
        }
    }

    // Deterministic quota: strongest responses first, ties by position for stability.
    std::sort(raw.begin(), raw.end(), [](const RawKeypoint& a, const RawKeypoint& b) {
        if (a.response != b.response) {
            return a.response > b.response;
        }
        if (a.octave != b.octave) {
            return a.octave < b.octave;
        }
        if (a.y != b.y) {
            return a.y < b.y;
        }
        return a.x < b.x;
    });
    if (static_cast<int>(raw.size()) > options.maxKeypoints) {
        raw.resize(static_cast<std::size_t>(options.maxKeypoints));
    }
    // Restore a spatial scan order for the output so keypoint indices are stable.
    std::sort(raw.begin(), raw.end(), [](const RawKeypoint& a, const RawKeypoint& b) {
        if (a.octave != b.octave) {
            return a.octave < b.octave;
        }
        if (a.y != b.y) {
            return a.y < b.y;
        }
        return a.x < b.x;
    });

    // Orientation and descriptor per keypoint, in its octave's Gaussian image.
    ImageFeatures features;
    features.imageId = imageId;
    features.name = name;
    features.width = image.width;
    features.height = image.height;
    features.keypoints.reserve(raw.size());
    features.descriptors.assign(raw.size() * 128, 0.0f);
    const double octaveScale = 1.0;
    for (const RawKeypoint& keypoint : raw) {
        const auto& gaussians = pyramid[static_cast<std::size_t>(keypoint.octave)];
        const GrayImage& level = gaussians[static_cast<std::size_t>(keypoint.layer + 1)];
        const double pixelScale = std::pow(2.0, keypoint.octave); // Octave pixel to level-zero.
        // Dominant orientation from a 36-bin histogram over a window of radius 4.5 * 1.5 * scale.
        const int radius = std::max(2, static_cast<int>(std::lround(4.5 * 1.5 * keypoint.scale)));
        std::vector<double> histogram(36, 0.0);
        const int cx = static_cast<int>(std::lround(keypoint.x));
        const int cy = static_cast<int>(std::lround(keypoint.y));
        // Gaussian weight of sigma 1.5*scale = radius/4.5 (Lowe's orientation window).
        const double orientationSigma = radius / 4.5;
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dx = -radius; dx <= radius; ++dx) {
                const double weight = std::exp(-0.5 * (dx * dx + dy * dy) /
                                               (orientationSigma * orientationSigma));
                const float gx = 0.5f * (at(level, cx + dx + 1, cy + dy) - at(level, cx + dx - 1, cy + dy));
                const float gy = 0.5f * (at(level, cx + dx, cy + dy + 1) - at(level, cx + dx, cy + dy - 1));
                const double magnitude = std::sqrt(gx * gx + gy * gy) * weight;
                double angle = std::atan2(gy, gx);
                if (angle < 0.0) {
                    angle += 2.0 * kPi;
                }
                const int bin = static_cast<int>(angle / (2.0 * kPi) * 36.0) % 36;
                histogram[static_cast<std::size_t>(bin)] += magnitude;
            }
        }
        double peak = 0.0;
        for (const double value : histogram) {
            peak = std::max(peak, value);
        }
        if (!(peak > 0.0)) {
            continue;
        }
        // Dominant orientation: the global maximum bin of the histogram with parabolic
        // interpolation (Lowe). Collecting every local peak >= orientationPeakRatio of the
        // maximum and keeping the first in bin order picks arbitrary secondary peaks on
        // noisy histograms, which rotates the descriptor inconsistently between views.
        std::vector<double> orientations;
        {
            int bestBin = -1;
            double bestValue = 0.0;
            for (int bin = 0; bin < 36; ++bin) {
                const double value = histogram[static_cast<std::size_t>(bin)];
                if (value > bestValue) {
                    bestValue = value;
                    bestBin = bin;
                }
            }
            if (bestBin < 0) {
                continue;
            }
            const double value = histogram[static_cast<std::size_t>(bestBin)];
            const double previous = histogram[static_cast<std::size_t>((bestBin + 35) % 36)];
            const double next = histogram[static_cast<std::size_t>((bestBin + 1) % 36)];
            const double denominator = previous - 2.0 * value + next;
            const double offset =
                std::fabs(denominator) > 1e-12 ? 0.5 * (previous - next) / denominator : 0.0;
            double angle = (bestBin + offset) * (2.0 * kPi / 36.0);
            if (angle < 0.0) {
                angle += 2.0 * kPi;
            }
            orientations.push_back(angle);
        }
        if (orientations.empty()) {
            continue;
        }
        for (const double orientation : orientations) {
            // Descriptor: rotated window of half-width 8*scale (a 16x16 sample window at
            // the keypoint's own scale, so the descriptor is scale-invariant across octaves
            // and layers), 4x4 spatial bins, 8 orientation bins, magnitudes weighted by a
            // Gaussian of sigma half the window width (Lowe).
            std::vector<float> descriptor(128, 0.0f);
            const double cosine = std::cos(orientation);
            const double sine = std::sin(orientation);
            const int windowRadius =
                std::max(2, static_cast<int>(std::lround(8.0 * keypoint.scale)));
            const double binWidth = 2.0 * windowRadius / 4.0;
            const double weightDenominator =
                windowRadius * windowRadius; // exp(-0.5 r^2 / R^2): sigma = R = half width
            for (int dy = -windowRadius; dy < windowRadius; ++dy) {
                for (int dx = -windowRadius; dx < windowRadius; ++dx) {
                    const double rotatedX = cosine * dx + sine * dy;
                    const double rotatedY = -sine * dx + cosine * dy;
                    const int px = cx + dx;
                    const int py = cy + dy;
                    if (px < 1 || py < 1 || px + 1 >= static_cast<int>(level.width) ||
                        py + 1 >= static_cast<int>(level.height)) {
                        continue;
                    }
                    const float gx = 0.5f * (at(level, px + 1, py) - at(level, px - 1, py));
                    const float gy = 0.5f * (at(level, px, py + 1) - at(level, px, py - 1));
                    const double weight =
                        std::exp(-0.5 * (rotatedX * rotatedX + rotatedY * rotatedY) /
                                 weightDenominator);
                    // atan2 returns [-pi, pi] and the dominant orientation is in [0, 2pi),
                    // so the difference can reach -3pi: wrap fully into [0, 2pi) before
                    // converting to an orientation bin (a single conditional add is not enough).
                    double angle = std::atan2(gy, gx) - orientation;
                    angle = std::fmod(angle, 2.0 * kPi);
                    if (angle < 0.0) {
                        angle += 2.0 * kPi;
                    }
                    const double spatialX = (rotatedX + windowRadius) / binWidth;
                    const double spatialY = (rotatedY + windowRadius) / binWidth;
                    const int binX = std::min(3, std::max(0, static_cast<int>(spatialX)));
                    const int binY = std::min(3, std::max(0, static_cast<int>(spatialY)));
                    const int orientationBin =
                        std::min(7, static_cast<int>(angle / (2.0 * kPi) * 8.0));
                    descriptor[static_cast<std::size_t>(binY * 4 * 8 + binX * 8 + orientationBin)] +=
                        static_cast<float>(std::sqrt(gx * gx + gy * gy) * weight);
                }
            }
            double norm = 0.0;
            for (const float value : descriptor) {
                norm += value * value;
            }
            norm = std::sqrt(norm);
            if (!(norm > 1e-12)) {
                continue;
            }
            for (float& value : descriptor) {
                value = std::min(value / static_cast<float>(norm), 0.2f);
            }
            double renorm = 0.0;
            for (const float value : descriptor) {
                renorm += value * value;
            }
            renorm = std::sqrt(renorm);
            if (!(renorm > 1e-12)) {
                continue;
            }
            for (float& value : descriptor) {
                value /= static_cast<float>(renorm);
            }
            // Level-zero integer pixel-center coordinates: octave pixel j maps to
            // 2^o * j + (2^o - 1) / 2.
            const double level0X =
                pixelScale * keypoint.x + (pixelScale - 1.0) * 0.5 + octaveScale * 0.0;
            const double level0Y = pixelScale * keypoint.y + (pixelScale - 1.0) * 0.5;
            features.keypoints.push_back({level0X, level0Y});
            std::copy(descriptor.begin(), descriptor.end(),
                      features.descriptors.begin() +
                          static_cast<std::ptrdiff_t>(features.keypoints.size() - 1) * 128);
            break; // One dominant orientation per keypoint in this slice.
        }
    }
    // Keypoints whose orientation histogram had no peak were skipped above, so the fixed
    // raw.size()*128 buffer can be oversized with all-zero tail rows; track the actual rows
    // so descriptors stay exactly keypoints.size()*128 and every row is a used descriptor.
    features.descriptors.resize(features.keypoints.size() * 128);
    return features;
}

} // namespace arcmesh::sfm
