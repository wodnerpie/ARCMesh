#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace arcmesh {

// Row-major RGBA with linear-light RGB and straight coverage alpha in [0, 1].
struct LinearImage {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<float> rgba;

    [[nodiscard]] std::size_t pixelCount() const
    {
        return static_cast<std::size_t>(width) * height;
    }

    [[nodiscard]] const float* pixel(std::uint32_t x, std::uint32_t y) const
    {
        return rgba.data() + (static_cast<std::size_t>(y) * width + x) * 4;
    }

    [[nodiscard]] float* pixel(std::uint32_t x, std::uint32_t y)
    {
        return rgba.data() + (static_cast<std::size_t>(y) * width + x) * 4;
    }
};

struct ImageMetadata {
    std::string sha256;
    std::uint64_t id = 0; // First eight SHA-256 bytes, big-endian, for cache keys.
    std::uint32_t storedWidth = 0;
    std::uint32_t storedHeight = 0;
    std::uint32_t width = 0; // After EXIF orientation normalization.
    std::uint32_t height = 0;
    std::uint16_t orientation = 1;
    std::uint16_t bitsPerChannel = 8;
    bool hasAlpha = false;
    bool embeddedColorProfile = false;
    bool colorConverted = false;
};

struct DecodedImage {
    ImageMetadata metadata;
    LinearImage pixels;
};

} // namespace arcmesh
