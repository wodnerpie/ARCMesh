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
// Streaming SHA-256 over a file, for artifacts too large to hold in memory.
[[nodiscard]] std::string sha256FileHex(const std::filesystem::path& path);

// Decodes the first frame with Windows Imaging Component, normalizes EXIF
// orientation, and converts 8- or 16-bit sRGB channels to linear light. The
// original bytes are hashed and never modified. Embedded ICC profile presence
// is recorded, but values are assumed sRGB; ICC conversion is a follow-up.
// PNG and JPEG containers are validated strictly before decoding (chunk
// lengths/CRCs and a complete, exact-size zlib stream for PNG; a complete
// marker walk ending in EOI for JPEG), because WIC tolerates truncated
// files and fills the missing rows — a corrupt capture must refuse here,
// not publish wrong pixels downstream. Both entry points share the check,
// so probeImage (the reconstruct preflight seam) refuses the same files.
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
