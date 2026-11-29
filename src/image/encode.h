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

// The same 8-bit RGB PNG as writePngRgb, returned as bytes. A GLB embeds the
// base-colour image in its BIN chunk, so the export path must reach the encoded
// bytes without a scratch file on disk.
[[nodiscard]] std::vector<std::uint8_t> encodePngRgb(std::uint32_t width, std::uint32_t height,
                                                     const float* rgb, PngTransfer transfer,
                                                     std::size_t* clamped = nullptr);

// Reads a PNG back into linear RGBA, honouring the transfer tag: the sRGB chunk
// (and an untagged file, which is the project default for 8-bit albedo) goes
// through the sRGB table, while gAMA 1.0 means the samples are already linear and
// are returned scaled but otherwise unchanged. For round-trip tests and for
// checking a GLB's embedded texture. The result equals decodePngBytes of the same
// file; EXIF orientation and ICC conversion are not applied, because an exported
// texture carries neither.
[[nodiscard]] LinearImage readPng(const std::filesystem::path& path);

// Decodes PNG bytes already in memory, for the embedded texture in a GLB. Same
// transfer rules as readPng, so both paths agree on the same file.
[[nodiscard]] LinearImage decodePngBytes(const std::vector<std::uint8_t>& bytes);

} // namespace arcmesh
