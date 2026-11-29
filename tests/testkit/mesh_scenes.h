#pragma once

// T021 extraction scenes: analytic fields sampled into the sparse T020 block grid.
// Positive outside, negative inside, zero on the surface. The sphere, box, torus
// and the two-sphere union are exact Euclidean distances, so |value(p)| is the
// distance from p to the surface; the saddle fields are only sign-correct.

#include "geometry/analytic_field.h"
#include "geometry/marching_cubes.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace arcmesh::testkit {

struct Scene {
    FieldFunction value;
    MaskFunction known; // empty: every voxel carries evidence
};

struct SceneOptions {
    double voxelSize = 0.05;
    std::uint32_t blockSize = 8;
    double truncationVoxels = 2.0;
    SamplingMode mode = SamplingMode::signedDistance;
    std::uint32_t samplesPerAxis = 56;
};

inline FusionResult sampleScene(const Scene& scene, const Vec3& center,
                               const SceneOptions& options)
{
    const FieldWindow window = centeredWindow(center, options.samplesPerAxis, options.voxelSize);
    return sampleField(scene.value, window,
                       {options.voxelSize, options.blockSize, options.truncationVoxels,
                        options.mode},
                       scene.known);
}

inline Scene sphereScene(const Vec3& center, double radius)
{
    return {sphereField(center, radius), {}};
}

inline Scene boxScene(const Vec3& center, const Vec3& halfExtents)
{
    return {boxField(center, halfExtents), {}};
}

inline Scene torusScene(const Vec3& center, double majorRadius, double minorRadius)
{
    return {torusField(center, majorRadius, minorRadius), {}};
}

// Hyperbolic paraboloid z = x^2 - y^2: the canonical saddle, open by nature so the
// surface is cut by the window border.
inline Scene saddleScene()
{
    return {[](double x, double y, double z) { return z - (x * x - y * y); }, {}};
}

// Saddle field x * y + shear * (x + y): a cell that straddles the saddle alternates
// in sign on its z faces, so the face decider has to run. The shear keeps the saddle
// value off zero (-shear^2), so the decider picks a side instead of a tie.
inline Scene crossingSaddleScene(double shear)
{
    return {[shear](double x, double y, double) { return x * y + shear * (x + y); }, {}};
}

// The same saddle intersected with a cube, which closes it: the sheet is capped by
// the box walls, so every edge of the extracted surface must have two triangles.
inline Scene clippedSaddleScene(double halfExtent)
{
    const auto box = boxField({0.0, 0.0, 0.0}, {halfExtent, halfExtent, halfExtent});
    return {[box](double x, double y, double z) {
                return std::max(z - (x * x - y * y), box(x, y, z));
            },
            {}};
}

// Flat plate: two sheets separated by 2 * halfThickness.
inline Scene plateScene(double halfWidth, double halfThickness)
{
    return {boxField({0.0, 0.0, 0.0}, {halfWidth, halfWidth, halfThickness}), {}};
}

inline Scene twoSpheresScene(double radius, const Vec3& first, const Vec3& second)
{
    const auto a = sphereField(first, radius);
    const auto b = sphereField(second, radius);
    return {[a, b](double x, double y, double z) { return std::min(a(x, y, z), b(x, y, z)); },
            {}};
}

// Sheet on z = 0, supported only inside a disc: the border of the disc is a
// legitimate open boundary, not a place to invent a cap.
inline Scene openSheetScene(double radius)
{
    return {[](double, double, double z) { return z; },
            [radius](double x, double y, double) { return x * x + y * y <= radius * radius; }};
}

// Plane exactly on a sample plane, so a whole grid plane of samples is exactly zero.
inline Scene exactZeroPlaneScene(double height)
{
    return {[height](double, double, double z) { return z - height; }, {}};
}

// Sphere plus a box of unsupported voxels in free space, far from the surface:
// nothing may be extracted there (no zero padding).
inline Scene sphereWithUnknownBox(const Vec3& center, double radius, const Vec3& boxCenter,
                                 const Vec3& boxHalfExtents)
{
    return {sphereField(center, radius),
            [boxCenter, boxHalfExtents](double x, double y, double z) {
                const bool inBox = std::fabs(x - boxCenter.x) <= boxHalfExtents.x &&
                                   std::fabs(y - boxCenter.y) <= boxHalfExtents.y &&
                                   std::fabs(z - boxCenter.z) <= boxHalfExtents.z;
                return !inBox;
            }};
}

} // namespace arcmesh::testkit
