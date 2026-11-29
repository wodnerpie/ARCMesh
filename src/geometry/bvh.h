#pragma once

#include "geometry/marching_cubes.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace arcmesh {

// T022 ray caster over the extracted surface.
//
// Texture visibility is decided by two independent tests and both are needed: a
// depth-map test is cheap and catches self-occlusion in the source view itself,
// while a ray cast against the mesh catches the case where the surface is hidden
// behind another part of the geometry that the depth map happens to see. The
// two disagree only where the depth map is wrong, which is exactly the case the
// ray test exists to catch.
struct RayHit {
    bool hit = false;
    double t = 0.0;          // parametric distance along the direction
    std::uint32_t triangle = 0;
    double u = 0.0;          // barycentric of (b - a)
    double v = 0.0;          // barycentric of (c - a)
};

// Static bounding volume hierarchy, built once and then read-only. The build is
// deterministic: triangles are split by a binned median on the widest axis, ties
// broken by triangle index, so the same mesh always produces the same tree and
// therefore the same floating-point hit order.
class TriangleBvh {
public:
    TriangleBvh() = default;

    void build(const Mesh& mesh);
    void build(const std::vector<Vec3>& positions,
               const std::vector<std::array<std::uint32_t, 3>>& triangles);

    // True when anything is hit strictly inside (tMin, tMax). The open interval
    // matters: a ray from the surface towards the camera must not count its own
    // triangle, which sits at t = 0 within rounding.
    [[nodiscard]] bool anyHit(const Vec3& origin, const Vec3& direction, double tMin,
                              double tMax) const;
    // Same as anyHit but never reports skipTriangle - the bake passes the
    // triangle the sample sits on. The open interval already excludes a hit at
    // t = 0; excluding the index as well keeps the answer independent of how
    // much rounding placed the sample off its own plane.
    [[nodiscard]] bool anyHitExcept(const Vec3& origin, const Vec3& direction, double tMin,
                                    double tMax, std::uint32_t skipTriangle) const;
    [[nodiscard]] RayHit firstHit(const Vec3& origin, const Vec3& direction, double tMin,
                                  double tMax) const;

    [[nodiscard]] bool empty() const { return triangles_.empty(); }
    [[nodiscard]] std::size_t triangleCount() const { return triangles_.size(); }
    [[nodiscard]] std::size_t nodeCount() const { return nodes_.size(); }
    [[nodiscard]] const Vec3& position(std::size_t index) const { return positions_[index]; }
    [[nodiscard]] const std::array<std::uint32_t, 3>& triangle(std::size_t index) const
    {
        return triangles_[index];
    }

private:
    struct Node {
        double lower[3]{};
        double upper[3]{};
        std::uint32_t firstChild = 0; // interior: left child, leaves: first triangle
        std::uint32_t count = 0;      // 0 = interior node
    };

    std::vector<Vec3> positions_;
    std::vector<std::array<std::uint32_t, 3>> triangles_;
    // Build order: slot -> index in triangles_. Leaves address a contiguous run
    // of slots, so a leaf walk touches neighbouring triangles; RayHit::triangle
    // is always the triangle_ index, never a slot.
    std::vector<std::uint32_t> order_;
    std::vector<Node> nodes_;
};

} // namespace arcmesh
