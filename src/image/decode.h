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
// original bytes are hashed and never modified. Embedded ICC profile presence
// is recorded, but values are assumed sRGB; ICC conversion is a follow-up.
[[nodiscard]] DecodedImage decodeImage(const std::filesystem::path& path);

struct ImageProbe {
    std::uint32_t storedWidth = 0;
    std::uint32_t storedHeight = 0;
    std::uint32_t width = 0; // After EXIF orientation.
    std::uint32_t height = 0;
    std::uint16_t orientation = 1;
};

// Reads dimensions and orientation without converting or uploading pixels.
// Useful for validating a manifest or a COLMAP model against files on disk.
[[nodiscard]] ImageProbe probeImage(const std::filesystem::path& path);

} // namespace arcmesh
