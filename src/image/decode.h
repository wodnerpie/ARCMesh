#pragma once

#include "image/linear_image.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>

namespace arcmesh {

// Windows CNG SHA-256 over the immutable original bytes.
[[nodiscard]] std::array<std::uint8_t, 32> sha256Digest(std::span<const std::uint8_t> bytes);
[[nodiscard]] std::string sha256Hex(std::span<const std::uint8_t> bytes);

// Decodes the first frame with Windows Imaging Component, normalizes EXIF
// orientation, and converts 8- or 16-bit sRGB channels to linear light. The
// original bytes are hashed and never modified. An embedded ICC profile is
// applied through WIC when the decoder exposes one; otherwise sRGB is assumed.
[[nodiscard]] DecodedImage decodeImage(const std::filesystem::path& path);

} // namespace arcmesh
