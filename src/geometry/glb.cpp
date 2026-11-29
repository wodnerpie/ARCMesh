#include "geometry/glb.h"

#include <stdexcept>

namespace arcmesh {

void writeGlb(const std::filesystem::path&, const Mesh&, const AtlasLayout&, const Texture&,
              const GlbExportOptions&, GlbReport*)
{
    throw std::runtime_error("T022 glb: writeGlb is not implemented yet");
}

GlbValidation validateGlb(const std::filesystem::path&)
{
    throw std::runtime_error("T022 glb: validateGlb is not implemented yet");
}

GlbGeometry readGlbGeometry(const std::filesystem::path&)
{
    throw std::runtime_error("T022 glb: readGlbGeometry is not implemented yet");
}

} // namespace arcmesh
