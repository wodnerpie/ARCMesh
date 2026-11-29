#include "geometry/texture.h"

namespace arcmesh {

void Texture::resize(std::uint32_t newWidth, std::uint32_t newHeight)
{
    width = newWidth;
    height = newHeight;
    const std::size_t count = texelCount();
    rgb.assign(count * 3, 0.0f);
    valid.assign(count, 0);
    gutter.assign(count, 0);
    sourceView.assign(count, -1);
    sampleCount.assign(count, 0);
}

} // namespace arcmesh
