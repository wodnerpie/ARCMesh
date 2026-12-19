#pragma once

// Bounded local surface placement from mutually agreeing, geometrically separated
// depth rays. The method moves existing mesh vertices only: for each vertex it
// collects depth samples from multiple calibrated views, requires independent ray
// directions and a consistent local plane, then projects the vertex onto that
// plane by a bounded amount. It never adds vertices/triangles and never fills
// unknown space. Evidence is used only where the local plane is well conditioned;
// conflicting/occluded rays and weakly separated views are rejected.

#include "geometry/camera.h"
#include "geometry/marching_cubes.h"
#include "geometry/sweep.h"

#include <cstdint>
#include <vector>

namespace arcmesh {

struct PlacementDepthView {
    Camera camera;
    const SweepPixel* pixels = nullptr; // camera.width * camera.height
    std::uint32_t width = 0;
    std::uint32_t height = 0;
};

struct SurfacePlacementOptions {
    int minimumSupport = 3;              // independent views with a close depth sample
    double minimumSeparationDeg = 2.0;   // max pairwise ray angle required
    double maximumDepthResidualVoxels = 3.0; // sample must be near the vertex along its ray
    double maximumPlaneResidualVoxels = 1.5; // robust local plane agreement
    double minimumNormalAlignment = 0.5;     // plane normal vs existing vertex normal
    double maximumCorrectionVoxels = 2.0;    // bounded vertex displacement
    double minimumCorrectionVoxels = 0.05;   // ignore sub-noise corrections
};

struct SurfacePlacementStats {
    std::size_t vertices = 0;
    std::size_t candidates = 0; // at least minimumSupport close depth samples
    std::size_t corrected = 0;
    std::size_t rejectedSupport = 0;
    std::size_t rejectedSeparation = 0;
    std::size_t rejectedPlane = 0;
    std::size_t rejectedNormal = 0;
    std::size_t rejectedCorrection = 0;
    double meanAbsCorrectionVoxels = 0.0;
    double maxCorrectionVoxels = 0.0;
    double seconds = 0.0;
};

// `voxelSize` is the fused-field voxel size in the same world units as the mesh
// and camera poses; it only scales the bounded gates. Topology is unchanged.
[[nodiscard]] SurfacePlacementStats applySurfacePlacement(
    Mesh& mesh, const std::vector<PlacementDepthView>& views, double voxelSize,
    const SurfacePlacementOptions& options = {});

} // namespace arcmesh
