#pragma once

#include "geometry/fusion.h"
#include "geometry/marching_cubes.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace arcmesh {

// Support-aware cleanup of disconnected extraction components.
//
// The fused field is a projective TSDF: a voxel with integrated evidence
// (weight > 0, or >= the extraction gate) carries a distance sample, while
// known free space may stand in as +1 so that the observed surface can close
// against empty space.  A cell that touches only a couple of integrated voxels
// and otherwise free-space stand-ins can still bracket the iso level; when the
// surrounding cells are unsupported, that cell becomes a small disconnected
// island with no coherent observed surface behind it.
//
// This pass does not prune by face count.  It measures two independent pieces
// of support for every connected component:
//
//   * fusion weight: the area-weighted median of the per-face minimum
//     integrated voxel weight, in the same units as the extraction
//     min-weight gate;
//   * depth support: the area-weighted median number of independent depth
//     maps whose measured camera-z at the projected vertex agrees with the
//     field surface within the field truncation.
//
// The largest component (by area) is always kept.  Every other component is
// kept when either support measure meets its frozen floor; it is removed when
// both are below.  Supported small parts therefore survive, while a component
// carried only by free-space stand-ins and a local depth tail does not.
// Removed triangles are dropped, and vertices used only by them are removed;
// retained geometry is byte-identical to the extraction output.
struct ComponentSupportOptions {
    float minWeight = 1.1f;       // integrated weight that counts as fusion support
    std::uint32_t minDepthViews = 2; // independent depth maps that count as multi-view support
};

struct ComponentSupportRecord {
    std::size_t faces = 0;
    std::size_t vertices = 0;
    double area = 0.0;
    double medianWeight = 0.0;   // area-weighted median of the per-face minimum weight
    std::uint32_t medianDepthViews = 0; // area-weighted median of the per-face minimum view count
    bool largest = false;
    bool depthSupported = false;
    bool weightSupported = false;
    bool retained = false;
};

struct ComponentSupportStats {
    std::size_t componentsBefore = 0;
    std::size_t componentsAfter = 0;
    std::size_t removedComponents = 0;
    std::size_t removedFaces = 0;
    std::size_t removedVertices = 0;
    double removedArea = 0.0;
    std::size_t retainedByDepth = 0;  // non-largest components kept by depth support
    std::size_t retainedByWeight = 0; // non-largest components kept by fusion weight
    std::size_t largestComponentFaces = 0;
    double largestComponentArea = 0.0;
    double largestComponentFaceFraction = 0.0;
    std::vector<ComponentSupportRecord> components;
};

// Analyze (and by default prune) the connected components of `mesh` against
// `field` and the depth maps in `depthViews`.  `depthViews` may be empty: then
// the depth measure is unavailable and only the fusion-weight floor applies.
// Passing a null `stats` is allowed; the mesh is still cleaned.
void pruneUnsupportedComponents(const FusionResult& field, Mesh& mesh,
                                const std::vector<FusionView>& depthViews,
                                const ComponentSupportOptions& options,
                                ComponentSupportStats* stats = nullptr);

// Tiny-component (marching-cubes debris) cleanup. The field can bracket the iso
// level in a few isolated cells around a silhouette or a depth tail, producing
// detached 6–9 face islands with negligible area. This pass is deliberately not
// part of pruneUnsupportedComponents: those islands often carry real fusion
// weight or a couple of depth votes, so the support pass keeps them. The debris
// rule is geometric and scale-relative: a non-largest component is removed only
// when it has fewer than `maxFaces` faces AND its surface area is below
// `maxAreaFractionOfLargest` of the largest component's area. The largest
// component is always kept. A genuinely separate observed part with either
// many faces or a material area share survives. Removed geometry is recorded;
// retained vertices are copied byte-for-byte and face order is preserved.
struct DebrisCleanupOptions {
    std::size_t maxFaces = 64;                    // exclusive upper bound
    double maxAreaFractionOfLargest = 0.01;       // exclusive, [0, 1]
    // Opt-in single-object retention: remove every non-largest connected component
    // regardless of face/area size (observed fragments, not inferred fill).
    bool keepLargestOnly = false;
};

struct DebrisComponentRecord {
    std::size_t faces = 0;
    std::size_t vertices = 0;
    double area = 0.0;
    bool largest = false;
    bool removed = false;
};

struct DebrisCleanupStats {
    std::size_t componentsBefore = 0;
    std::size_t componentsAfter = 0;
    std::size_t removedComponents = 0;
    std::size_t removedFaces = 0;
    std::size_t removedVertices = 0;
    double removedArea = 0.0;
    double largestArea = 0.0;
    double totalArea = 0.0;
    std::vector<DebrisComponentRecord> components;
};

// Clean tiny extraction components from `mesh`. A no-op when the mesh has at
// most one component or nothing satisfies the debris rule. Passing a null
// `stats` is allowed; the mesh is still cleaned.
void pruneDebrisComponents(Mesh& mesh, const DebrisCleanupOptions& options,
                           DebrisCleanupStats* stats = nullptr);

} // namespace arcmesh
