#include "geometry/metrics.h"

#include <stdexcept>

namespace arcmesh {

TextureMetrics evaluateTexture(const Mesh&, const AtlasLayout&, const Texture&, const BakeSourceView*,
                               std::size_t, const HeldOutView*, std::size_t, const RasterOptions&)
{
    throw std::runtime_error("T022 metrics: evaluateTexture is not implemented yet");
}

double psnrMasked(const RenderedView&, const LinearImage&, bool)
{
    throw std::runtime_error("T022 metrics: psnrMasked is not implemented yet");
}

} // namespace arcmesh
