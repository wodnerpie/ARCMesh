#include "geometry/atlas.h"

#include <stdexcept>

namespace arcmesh {

AtlasLayout buildAtlas(const Mesh&, const AtlasOptions&)
{
    throw std::runtime_error("T022 atlas: buildAtlas is not implemented yet");
}

bool validateAtlas(const AtlasLayout&, std::string*)
{
    throw std::runtime_error("T022 atlas: validateAtlas is not implemented yet");
}

} // namespace arcmesh
