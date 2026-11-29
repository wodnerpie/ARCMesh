#include "geometry/bake.h"

#include <stdexcept>

namespace arcmesh {

Texture bakeTexture(const Mesh&, const AtlasLayout&, const BakeSourceView*, std::size_t,
                    const BakeOptions&, BakeStats*)
{
    throw std::runtime_error("T022 bake: bakeTexture is not implemented yet");
}

} // namespace arcmesh
