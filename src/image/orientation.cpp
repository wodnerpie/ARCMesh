#include "image/orientation.h"

#include <algorithm>
#include <stdexcept>

namespace arcmesh {
namespace {

void validateOrientation(std::uint16_t orientation)
{
    if (orientation < 1 || orientation > 8) {
        throw std::invalid_argument("EXIF orientation must be between 1 and 8.");
    }
}

void validateImage(const LinearImage& image)
{
    if (image.width == 0 || image.height == 0 ||
        image.rgba.size() != image.pixelCount() * 4) {
        throw std::invalid_argument("Linear image dimensions do not match its RGBA buffer.");
    }
}

} // namespace

void orientedSize(std::uint32_t width, std::uint32_t height, std::uint16_t orientation,
                  std::uint32_t& outWidth, std::uint32_t& outHeight)
{
    validateOrientation(orientation);
    if (width == 0 || height == 0) {
        throw std::invalid_argument("Image dimensions must be positive.");
    }
    outWidth = orientation >= 5 ? height : width;
    outHeight = orientation >= 5 ? width : height;
}

void mapOrientedPixel(std::uint16_t orientation, std::uint32_t width, std::uint32_t height,
                      std::uint32_t x, std::uint32_t y, std::uint32_t& outX, std::uint32_t& outY)
{
    if (x >= width || y >= height) {
        throw std::out_of_range("Stored pixel is outside the image.");
    }
    switch (orientation) {
    case 1:
        outX = x;
        outY = y;
        break;
    case 2:
        outX = width - 1 - x;
        outY = y;
        break;
    case 3:
        outX = width - 1 - x;
        outY = height - 1 - y;
        break;
    case 4:
        outX = x;
        outY = height - 1 - y;
        break;
    case 5:
        outX = y;
        outY = x;
        break;
    case 6:
        outX = height - 1 - y;
        outY = x;
        break;
    case 7:
        outX = height - 1 - y;
        outY = width - 1 - x;
        break;
    case 8:
        outX = y;
        outY = width - 1 - x;
        break;
    default:
        throw std::invalid_argument("EXIF orientation must be between 1 and 8.");
    }
}

LinearImage applyOrientation(const LinearImage& source, std::uint16_t orientation)
{
    validateImage(source);
    if (orientation == 1) {
        return source;
    }

    std::uint32_t width = 0;
    std::uint32_t height = 0;
    orientedSize(source.width, source.height, orientation, width, height);
    LinearImage result;
    result.width = width;
    result.height = height;
    result.rgba.resize(result.pixelCount() * 4);

    for (std::uint32_t y = 0; y < source.height; ++y) {
        for (std::uint32_t x = 0; x < source.width; ++x) {
            std::uint32_t outX = 0;
            std::uint32_t outY = 0;
            mapOrientedPixel(orientation, source.width, source.height, x, y, outX, outY);
            const auto* input = source.pixel(x, y);
            auto* output = result.pixel(outX, outY);
            std::copy_n(input, 4, output);
        }
    }
    return result;
}

} // namespace arcmesh
