#include "geometry/bvh.h"

#include <stdexcept>

namespace arcmesh {

void TriangleBvh::build(const Mesh&)
{
    throw std::runtime_error("T022 bvh: build is not implemented yet");
}

void TriangleBvh::build(const std::vector<Vec3>&, const std::vector<std::array<std::uint32_t, 3>>&)
{
    throw std::runtime_error("T022 bvh: build is not implemented yet");
}

bool TriangleBvh::anyHit(const Vec3&, const Vec3&, double, double) const
{
    throw std::runtime_error("T022 bvh: anyHit is not implemented yet");
}

RayHit TriangleBvh::firstHit(const Vec3&, const Vec3&, double, double) const
{
    throw std::runtime_error("T022 bvh: firstHit is not implemented yet");
}

} // namespace arcmesh
