#pragma once

#include "geometry/marching_cubes.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace arcmesh {

// T022 UV charting and packing.
//
// The atlas is built for a frozen mesh: vertices and triangles are copied, a
// chart decomposition is grown over the source triangles, every chart is
// parametrised into its own rectangle of one square atlas, and the rectangles
// are packed with a gutter. A vertex that touches more than one chart has to
// appear once per chart, because a UV is per-corner; those duplicates are
// counted in AtlasLayout::duplicateVertices and each copy keeps the source
// vertex index, which is how seam levelling finds the two texels that observe
// the same point of the surface.
//
// Conventions:
//  - UV is atlas space in [0, 1]^2 with v increasing downwards (image order).
//  - Texel (i, j) has its centre at ((i + 0.5) / width, (j + 0.5) / height), so
//    a texel centre is exact and a triangle edge that runs through texel
//    centres does not depend on rounding.
//  - Texel density is uniform across charts: all charts share one
//    texelsPerUnit, so a chart's rectangle grows with its world area. Charts are
//    never rescaled to fill the atlas; unused atlas space stays unused and is
//    reported by coverage.
struct Uv {
    float u = 0.0f;
    float v = 0.0f;
};

struct AtlasOptions {
    // A triangle joins a chart while its normal stays inside this cone around
    // the chart's seed normal. Larger cones give fewer, more distorted charts. The cone
    // is also clamped to the angle maxDistortion allows, because a wider cone can only
    // grow charts the refinement has to cut again; a smaller explicit value is honoured.
    double maxChartAngleDegrees = 66.0;
    // Charts smaller than this are absorbed into a chart whose plane they fit. A fused
    // reconstruction is often hundreds of loose fragments, and a two-triangle chart
    // surrounded by the gutter of a 2048 atlas wastes more texels than a chart with two
    // islands. Zero disables merging.
    std::uint32_t minChartTriangles = 32;
    // Charts are packed into a square atlas of this size. When the requested
    // texel density does not fit, density is lowered until it does.
    std::uint32_t targetAtlasSize = 2048;
    std::uint32_t maxAtlasSize = 8192;
    // Empty margin in texels kept around every chart rectangle.
    std::uint32_t gutter = 4;
    // Texels per world unit. Zero derives the density from targetAtlasSize.
    double texelsPerUnit = 0.0;
    // A chart is split when its worst triangle distortion (|s1 / s2 - 1|, with
    // s1, s2 the singular values of the UV-to-world area map) exceeds this.
    double maxDistortion = 0.25;
};

struct AtlasChart {
    std::uint32_t firstTriangle = 0; // slot in AtlasLayout::chartTriangles
    std::uint32_t triangleCount = 0;
    std::array<std::uint32_t, 4> rect{}; // x, y, width, height in texels, gutter excluded
    // Axis of the normal cone the chart grew in; a chart that was split to lower its
    // distortion inherits the cone of the chart it came from. Every triangle whose
    // normal is defined lies inside the cone around this normal, which is what bounds
    // how far the chart can bend before its planar projection folds over.
    Vec3 seedNormal{0.0, 0.0, 1.0};
    double worldArea = 0.0;  // summed triangle area, world units squared
    double texelArea = 0.0;  // rectangle area in texels
    double distortion = 0.0; // worst |s1 / s2 - 1| over the chart's triangles
};

struct AtlasVertex {
    std::uint32_t sourceVertex = 0; // index into the input mesh
    Uv uv;
};

// Where the charts came from: the counters that make a charting regression diagnosable
// from a log line instead of a debugger. The reasons are not exclusive - a chart can be
// regrown with a narrower cone and then bisected - but every refusal and every cut is
// counted, so a chart set that is far too fine always shows its cause here.
struct AtlasChartingStats {
    // Growth. A refusal is a triangle that was reachable from a chart and did not join it.
    std::uint32_t charts = 0;            // charts in the layout
    std::uint32_t grown = 0;             // charts the cone growth seeded
    std::uint32_t coneRefusals = 0;      // the neighbour's normal was outside the cone
    std::uint32_t takenRefusals = 0;     // the neighbour already belonged to another chart
    std::uint32_t nonManifoldEdges = 0;  // mesh edges shared by more than two triangles
    // Refinement.
    std::uint32_t coneSplits = 0;        // charts regrown inside themselves with a narrower cone
    std::uint32_t distortionSplits = 0;  // charts cut because the distortion was over the limit
    std::uint32_t inversionSplits = 0;   // charts cut because a triangle projected inverted
    std::uint32_t overlapSplits = 0;     // charts cut because two projected triangles overlapped with positive area
    std::uint32_t topologySplits = 0;    // charts bisected because no cone could separate them
    std::uint32_t merged = 0;            // small charts merged into a neighbour
    std::uint32_t mergeRefusals = 0;     // merges refused because the merged plane did not fit
    std::uint32_t grouped = 0;           // fragments that share a rectangle as separate islands
    double coneDegrees = 0.0;            // angle of the cone the charts were grown with
    // Sizes, as chart count by triangle count.
    std::uint32_t maxChartTriangles = 0;
    double meanChartTriangles = 0.0;
    std::array<std::uint32_t, 8> histogram{}; // 1, 2-3, 4-7, 8-15, 16-31, 32-63, 64-127, 128+
    // Seams: edges whose two triangles sit in different charts, and source vertices that
    // appear more than once because they lie on a chart boundary.
    std::uint32_t seamEdges = 0;
    std::uint32_t seamVertices = 0;
    // Triangles whose emitted UV triangle is under one texel of area. The texel grid
    // cannot hold them, so their measured distortion is quantisation noise: they are
    // counted here and left out of maxDistortion and meanDistortion. A non-zero count means
    // the atlas is too small to resolve that much of the surface, which is an atlas size
    // problem and not a charting one, so it is reported instead of measured.
    std::uint32_t subTexelTriangles = 0;
    // Triangles whose world area is zero or a float32 denormal. They keep their slots, so
    // the chart partition stays total, but they have no normal: they are left out of the
    // flip test and of maxDistortion/meanDistortion and counted here instead. A chart made
    // only of them gets a one texel island with every UV on its centre, so the UVs stay
    // finite and inside the atlas.
    std::uint32_t degenerateTriangles = 0;
};

struct AtlasLayout {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    // The side the caller asked for, before the packer grew the atlas. Equal to width
    // unless the chart set only fits in a larger atlas, which describeAtlasGrowth
    // reports.
    std::uint32_t requestedAtlasSize = 0;
    std::vector<AtlasVertex> vertices;
    std::vector<std::array<std::uint32_t, 3>> triangles; // indices into vertices
    // World area of the source triangle of each slot of `triangles` (same order and
    // length). Without it a layout cannot be checked on its own: an inverted UV
    // triangle has a positive world area, whereas a triangle that is degenerate in
    // space has no area to orient and no orientation can be preserved for it. It is
    // also the weight a bake pass needs to spread samples over the surface.
    std::vector<float> triangleArea;
    std::vector<AtlasChart> charts;
    std::vector<std::uint32_t> chartTriangles; // source triangle index per slot
    std::vector<std::uint32_t> sourceChart;    // chart index per source triangle
    std::uint32_t gutter = 0;
    double texelsPerUnit = 0.0;
    double coverage = 0.0; // sum of chart rectangle area / atlas area
    // Worst and area-weighted mean of |s1 / s2 - 1| over the emitted UV triangles that are
    // at least one texel across; see AtlasChartingStats::subTexelTriangles for the ones
    // that are not.
    double maxDistortion = 0.0;
    double meanDistortion = 0.0; // area-weighted over the measured triangles
    std::uint32_t flippedTriangles = 0; // UV triangles with non-positive area, counted
                                        // where the world triangle carries an orientation
                                        // (see triangleArea) and float32 can express one
    std::size_t duplicateVertices = 0;
    AtlasChartingStats charting;
};

// One log line for a charting run: chart count, growth refusals, split reasons, the cone
// the charts were grown with, the chart size histogram and the triangles that were left out
// of the statistics. An empty layout gives a line of zeros.
//
// Plain text: no surrounding quotes and no character a bare JSON string could not carry, so
// the caller owns the quoting. A caller that wraps the result in quotes gets exactly one
// pair, and a caller that escapes it gets a valid string either way.
[[nodiscard]] std::string describeCharting(const AtlasLayout& layout);

// One log line when the packer had to grow the atlas beyond the requested size, empty
// otherwise. Growing is not a failure - some chart sets only fit in a larger atlas - but
// it changes the texel size the caller asked for, so it must not happen silently. Plain
// text on the same terms as describeCharting: the caller owns the quoting.
[[nodiscard]] std::string describeAtlasGrowth(const AtlasLayout& layout);

// Charts, parametrises and packs the mesh. Deterministic: the same input and
// options give the same layout byte for byte, whatever the traversal order of
// the source data, because charts are ordered by their smallest source
// triangle index and packing walks that order.
[[nodiscard]] AtlasLayout buildAtlas(const Mesh& mesh, const AtlasOptions& options = {});

// Canvas-search bounds used by buildAtlasCompact: the smallest side probed, and the fraction
// of the requested texel density a smaller canvas must still hold to be chosen.
constexpr std::uint32_t kCompactSearchMinimumSide = 64;
constexpr double kCompactSearchDensityFactor = 0.99;

// Charts, parametrises, packs and sizes the atlas in one call. Chart preparation (topology,
// island planes, fragment grouping) depends only on the mesh and the charting options, so it
// runs once; the canvas search then re-packs per probed side - the initial pack at
// options.targetAtlasSize, a bisection over [kCompactSearchMinimumSide, initial width] asking
// the packer whether a side still holds >= kCompactSearchDensityFactor of the requested
// density, and a final pack at the smallest such side. Byte-identical to probing with the
// one-shot buildAtlas per side; buildAtlas itself stays the one-shot path.
[[nodiscard]] AtlasLayout buildAtlasCompact(const Mesh& mesh, const AtlasOptions& options);

// Structural check: every source triangle belongs to exactly one chart, every
// UV is finite and inside [0, 1]^2, no texel is claimed by two charts, no chart
// rectangle touches another within the gutter, no UV triangle is flipped, and
// no two UV triangles of one chart intersect with positive area (shared edges
// and vertex touches are not area overlaps). The overlap rule matters because
// a texel centre inside two UV triangles has two surface owners, and the bake
// (first covering slot) and the evaluator (best barycentric candidate) would
// read different surface points there.
// Returns false and fills error when a rule is broken.
[[nodiscard]] bool validateAtlas(const AtlasLayout& layout, std::string* error = nullptr);

} // namespace arcmesh
