#include "image/pyramid.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace arcmesh {
namespace {

void validateImage(const LinearImage& image)
{
    if (image.width == 0 || image.height == 0 ||
        image.rgba.size() != image.pixelCount() * 4) {
        throw std::invalid_argument("Linear image dimensions do not match its RGBA buffer.");
    }
}

} // namespace

LinearImage downsample2x(const LinearImage& source)
{
    validateImage(source);
    const std::uint32_t width = (source.width + 1) / 2;
    const std::uint32_t height = (source.height + 1) / 2;
    LinearImage result;
    result.width = width;
    result.height = height;
    result.rgba.resize(result.pixelCount() * 4);

    for (std::uint32_t y = 0; y < height; ++y) {
        const auto y0 = y * 2;
        const auto y1 = std::min(y0 + 1, source.height - 1);
        for (std::uint32_t x = 0; x < width; ++x) {
            const auto x0 = x * 2;
            const auto x1 = std::min(x0 + 1, source.width - 1);
            const auto count = static_cast<float>((x1 - x0 + 1) * (y1 - y0 + 1));
            double sum0 = 0.0;
            double sum1 = 0.0;
            double sum2 = 0.0;
            double sum3 = 0.0;
            for (std::uint32_t sampleY = y0; sampleY <= y1; ++sampleY) {
                for (std::uint32_t sampleX = x0; sampleX <= x1; ++sampleX) {
                    const auto* pixel = source.pixel(sampleX, sampleY);
                    sum0 += pixel[0];
                    sum1 += pixel[1];
                    sum2 += pixel[2];
                    sum3 += pixel[3];
                }
            }
            auto* pixel = result.pixel(x, y);
            pixel[0] = static_cast<float>(sum0 / count);
            pixel[1] = static_cast<float>(sum1 / count);
            pixel[2] = static_cast<float>(sum2 / count);
            pixel[3] = static_cast<float>(sum3 / count);
        }
    }
    return result;
}

Pyramid buildPyramid(LinearImage base, std::uint32_t minimumSize)
{
    validateImage(base);
    if (minimumSize == 0) {
        throw std::invalid_argument("Pyramid minimum size must be positive.");
    }

    const auto baseWidth = base.width;
    const auto baseHeight = base.height;
    Pyramid pyramid;
    pyramid.levels.push_back({std::move(base), 1.0, 1.0});
    while (pyramid.levels.back().image.width > minimumSize ||
           pyramid.levels.back().image.height > minimumSize) {
        if (pyramid.levels.size() >= 64) {
            throw std::runtime_error("Pyramid level count exceeded its safety limit.");
        }
        auto next = downsample2x(pyramid.levels.back().image);
        const auto width = next.width;
        const auto height = next.height;
        pyramid.levels.push_back({std::move(next), static_cast<double>(baseWidth) / width,
                                  static_cast<double>(baseHeight) / height});
    }
    return pyramid;
}

} // namespace arcmesh
