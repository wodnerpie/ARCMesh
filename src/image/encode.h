#pragma once

#include "image/linear_image.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace arcmesh {

// PNG encoding through WIC, the same codec path the decoder uses. The caller
// states the transfer function of the data, because the two cases must never be
// confused: linear data written as sRGB looks washed out and sRGB data written
// as linear looks crushed, and both round-trip "successfully".
enum class PngTransfer : std::uint32_t {
    linear = 0, // data is linear light; tag gAMA 1.0
    sRGB = 1,   // data is sRGB-encoded; tag sRGB chunk
};

// Writes 8-bit RGB PNG. Alpha is dropped. Values outside [0, 1] are clamped and
// counted in *clamped, so a caller can tell that its radiance exceeded display
// range instead of silently losing the highlights.
void writePng(const std::filesystem::path& path, const LinearImage& image, PngTransfer transfer,
              std::size_t* clamped = nullptr);

// Convenience for an interleaved RGB float buffer with no alpha, which is the
// layout of the baked texture.
void writePngRgb(const std::filesystem::path& path, std::uint32_t width, std::uint32_t height,
                 const float* rgb, PngTransfer transfer, std::size_t* clamped = nullptr);

// Reads a PNG back into linear RGBA through the existing decoder, for round-trip
// tests and for checking a GLB's embedded texture.
[[nodiscard]] LinearImage readPng(const std::filesystem::path& path);

// Decodes PNG bytes already in memory, for the embedded texture in a GLB.
[[nodiscard]] LinearImage decodePngBytes(const std::vector<std::uint8_t>& bytes);

} // namespace arcmesh
