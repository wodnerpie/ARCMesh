#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace arcmesh {

// T022 baked texture. Linear light throughout: the storage form is linear
// because blending, seam levelling and mip generation only behave physically in
// linear light, and the sRGB transfer function is applied once, at export.
//
// Texel (x, y) is the one whose centre is ((x + 0.5) / width, (y + 0.5) / height)
// in atlas UV space, with v downwards. Valid, gutter and sourceView are all
// indexed by y * width + x.
struct Texture {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<float> rgb;                 // 3 * width * height, linear light
    std::vector<std::uint8_t> valid;        // 1 = the surface was observed here
    std::vector<std::uint8_t> gutter;       // 1 = padding copied from a valid texel
    std::vector<std::int32_t> sourceView;   // source view index, -1 when none
    std::vector<std::uint8_t> sampleCount;  // views that contributed, 0 = none

    [[nodiscard]] std::size_t texelCount() const
    {
        return static_cast<std::size_t>(width) * height;
    }

    [[nodiscard]] std::size_t index(std::uint32_t x, std::uint32_t y) const
    {
        return static_cast<std::size_t>(y) * width + x;
    }

    [[nodiscard]] float* pixel(std::uint32_t x, std::uint32_t y)
    {
        return rgb.data() + index(x, y) * 3;
    }

    [[nodiscard]] const float* pixel(std::uint32_t x, std::uint32_t y) const
    {
        return rgb.data() + index(x, y) * 3;
    }

    // Allocates width * height texels and clears them to black, invalid, no
    // source.
    void resize(std::uint32_t newWidth, std::uint32_t newHeight);
};

} // namespace arcmesh
