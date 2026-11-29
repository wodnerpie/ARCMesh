#include "geometry/raster.h"

#include <stdexcept>

namespace arcmesh {

RenderedView renderTextured(const Mesh&, const AtlasLayout&, const Texture&, const Camera&,
                            const RasterOptions&)
{
    throw std::runtime_error("T022 raster: renderTextured is not implemented yet");
}

RenderedView renderUntextured(const Mesh&, const Camera&, const RasterOptions&)
{
    throw std::runtime_error("T022 raster: renderUntextured is not implemented yet");
}

} // namespace arcmesh
