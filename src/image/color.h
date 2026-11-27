#pragma once

#include <cstdint>

namespace arcmesh {

// Branch-free enough for ingest: the exact piecewise sRGB transfer functions,
// not the common 2.2 power approximation.
[[nodiscard]] float srgbToLinear(float encoded);
[[nodiscard]] float linearToSrgb(float linear);
[[nodiscard]] float srgb8ToLinear(std::uint8_t value);
[[nodiscard]] float srgb16ToLinear(std::uint16_t value);
[[nodiscard]] std::uint8_t linearToSrgb8(float linear);
[[nodiscard]] std::uint16_t linearToSrgb16(float linear);

} // namespace arcmesh
