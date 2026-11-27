#pragma once

#include "image/linear_image.h"

#include <cstdint>
#include <vector>

namespace arcmesh {

struct PyramidLevel {
    LinearImage image;
    double scaleX = 1.0;
    double scaleY = 1.0;
};

struct Pyramid {
    std::vector<PyramidLevel> levels;
};

// Adds an area-averaged level until both dimensions are at most minimumSize.
// Level zero takes ownership of base; odd trailing rows and columns average
// their one available pixel rather than being dropped.
[[nodiscard]] Pyramid buildPyramid(LinearImage base, std::uint32_t minimumSize = 1);

// 2:1 area reduction in linear-light RGBA. Output dimensions are ceil(w/2),
// ceil(h/2).
[[nodiscard]] LinearImage downsample2x(const LinearImage& source);

} // namespace arcmesh
