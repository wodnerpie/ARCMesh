#include "image/color.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace arcmesh {
namespace {

const std::array<float, 256>& table8()
{
    static const std::array<float, 256> table = [] {
        std::array<float, 256> values{};
        for (std::size_t index = 0; index < values.size(); ++index) {
            values[index] = srgbToLinear(static_cast<float>(index) / 255.0f);
        }
        return values;
    }();
    return table;
}

const std::array<float, 65536>& table16()
{
    static const std::array<float, 65536> table = [] {
        std::array<float, 65536> values{};
        for (std::size_t index = 0; index < values.size(); ++index) {
            values[index] = srgbToLinear(static_cast<float>(index) / 65535.0f);
        }
        return values;
    }();
    return table;
}

} // namespace

float srgbToLinear(float encoded)
{
    const auto value = std::clamp(static_cast<double>(encoded), 0.0, 1.0);
    return static_cast<float>(value <= 0.04045 ? value / 12.92
                                               : std::pow((value + 0.055) / 1.055, 2.4));
}

float linearToSrgb(float linear)
{
    const auto value = std::clamp(static_cast<double>(linear), 0.0, 1.0);
    return static_cast<float>(value <= 0.0031308 ? value * 12.92
                                                 : 1.055 * std::pow(value, 1.0 / 2.4) - 0.055);
}

float srgb8ToLinear(std::uint8_t value)
{
    return table8()[value];
}

float srgb16ToLinear(std::uint16_t value)
{
    return table16()[value];
}

std::uint8_t linearToSrgb8(float linear)
{
    const auto rounded = std::lround(static_cast<double>(linearToSrgb(linear)) * 255.0);
    return static_cast<std::uint8_t>(std::clamp(rounded, 0L, 255L));
}

std::uint16_t linearToSrgb16(float linear)
{
    const auto rounded = std::lround(static_cast<double>(linearToSrgb(linear)) * 65535.0);
    return static_cast<std::uint16_t>(std::clamp(rounded, 0L, 65535L));
}

} // namespace arcmesh
