#pragma once

#include "image/linear_image.h"

#include <cstdint>

namespace arcmesh {

// EXIF orientation values 1..8 describe the transform that must be applied to
// stored pixels before display. Values 5..8 swap the output dimensions.
void orientedSize(std::uint32_t width, std::uint32_t height, std::uint16_t orientation,
                  std::uint32_t& outWidth, std::uint32_t& outHeight);

// Maps a stored pixel to its normalized output pixel. Call orientedSize first;
// this function assumes width/height match the stored orientation and rejects
// an unknown orientation.
void mapOrientedPixel(std::uint16_t orientation, std::uint32_t width, std::uint32_t height,
                      std::uint32_t x, std::uint32_t y, std::uint32_t& outX, std::uint32_t& outY);

[[nodiscard]] LinearImage applyOrientation(const LinearImage& source, std::uint16_t orientation);

} // namespace arcmesh
