#pragma once

// The stage bodies that `arcmesh texture` (T022) and `arcmesh reconstruct` (T023) share.
//
// Everything here was lifted out of texture.cpp: the working-scale view, the plane sweep
// against a set of source views, the sparse fusion and the surface extraction, the charting
// pass with its density search, the bake, the evaluation and the GLB export. Neither
// command owns a second copy, so a change to how a view is loaded or how a texel finds its
// source view cannot make the two disagree about the same atlas.
//
// The functions take explicit inputs and return plain values. Persisting what a stage
// produces is the caller's business (see stage_artifacts.h), which is what lets
// `reconstruct` checkpoint between a sweep and a bake while `texture` stays one pass.

#include "colmap/model.h"
#include "dense_common.h"
#include "geometry/analytic_field.h"
#include "geometry/atlas.h"
#include "geometry/bake.h"
#include "geometry/camera.h"
#include "geometry/fusion.h"
#include "geometry/glb.h"
#include "geometry/marching_cubes.h"
#include "geometry/metrics.h"
#include "geometry/raster.h"
#include "geometry/sweep.h"
#include "image/pyramid.h"

#include <array>
#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace arcmesh::app::surface {

// Empty margin in voxels between an analytic shape and the edge of its field window, so a
// shape that reaches the window boundary is still extracted correctly. The `texture` CLI's
// minimum resolution is derived from it (twice the margin plus room for a surface).
inline constexpr double analyticPaddingVoxels = 4.0;

// One view at the working scale.
//
// `rgb` is linear light, three floats per pixel, and is what the sweep reads. `finalise`
// converts it into pyramid level zero and releases it, then renders the occlusion depth map
// from the frozen mesh: the bake needs both, the sweep needs neither.
struct View {
    arcmesh::Camera camera;  // scaled to the working level
    std::uint64_t id = 0;
    std::string name;
    std::string sha256;
    double scale = 1.0;      // working level / original resolution
    std::vector<float> rgb;  // 3 * width * height, released by finalise
    arcmesh::Pyramid pyramid;
    std::vector<arcmesh::SweepPixel> depthMap; // camera-z depth of the frozen mesh
    std::size_t pyramidBytes = 0;

    [[nodiscard]] arcmesh::SweepImage image() const
    {
        return {rgb.data(), camera.width, camera.height};
    }

    void finalise(const arcmesh::Mesh& mesh);
};

// Depth in the layout fusion, the bake and the density measurement all read: one camera-z
// map per view on that view's own pixel grid. Not owned.
struct DepthMap {
    arcmesh::Camera camera;
    const arcmesh::SweepPixel* depth = nullptr;
    std::size_t pixels = 0;
};

// The sweep inputs both commands accept.
struct SweepOptions {
    std::uint32_t planes = 64;
    std::uint32_t patch = 2;
    std::uint32_t minSupport = 1;
    double depthMin = 0.0; // both zero: the range comes from the reference's sparse tracks
    double depthMax = 0.0;
};

// The CPU plane sweep for one reference view against its source views, with the sparse-track
// check that says whether the depth it produced is plausible at all.
struct DepthSweep {
    arcmesh::SweepResult sweep;
    arcmesh::DepthRange range;
    bool rangeFromSparse = false;
    arcmesh::app::dense::SparseCheck sparse;
    double seconds = 0.0;
};

// `sources` borrows views: a sweep reads their images and holds no copy, so a caller can
// name any subset without duplicating megabytes of pixels.
[[nodiscard]] DepthSweep sweepViewDepth(const arcmesh::ColmapModel& model,
                                        const arcmesh::ColmapImage& referenceImage,
                                        const View& reference,
                                        const std::vector<const View*>& sources,
                                        const SweepOptions& options);

// Two source pixels at the mean camera-z depth of the range: the finest voxel the reference
// view can still support. Both commands derive an unset voxel size this way.
[[nodiscard]] double deriveVoxelSize(double focal, double minDepth, double maxDepth);

[[nodiscard]] arcmesh::FusionResult fuseDepthMaps(const std::vector<DepthMap>& depthMaps,
                                                  double voxelSize);

// Marching cubes over the fused blocks. Throws when the field contains no surface: a stage
// whose whole job is the mesh must not hand an empty mesh to the next one.
[[nodiscard]] arcmesh::Mesh extractSurface(const arcmesh::FusionResult& field);

// The depth maps of a view set, in declaration order, for fusion and density measurement.
[[nodiscard]] std::vector<DepthMap> depthMapsOf(const std::vector<View>& views);

// Texel density the depth maps can support: the median of focal / camera-z depth over the
// surface they actually see, sampled with the same stride the T022 CLI used. A density above
// this bakes texels that can only interpolate between source pixels.
[[nodiscard]] double derivedTexelsPerUnit(const std::vector<DepthMap>& depthMaps,
                                          std::size_t& sampleCount);

[[nodiscard]] View loadView(const arcmesh::ColmapModel& model, const arcmesh::ColmapImage& image,
                            const std::filesystem::path& imagesDir, double scale);

// One synthesised view of the analytic rig. The image is converted into the same
// three-channel working form, so nothing downstream can tell it from a decoded photograph.
[[nodiscard]] View syntheticView(const arcmesh::Mesh& mesh, const arcmesh::Camera& camera,
                                 std::array<std::uint8_t, 2> axes,
                                 const arcmesh::SyntheticRigOptions& rig);

struct AnalyticMesh {
    arcmesh::Mesh mesh;
    double voxelSize = 0.0;
    std::string parameters;
    double seconds = 0.0;
};

// The analytic shapes of the `texture` command: a field, sampled and extracted. This is not
// shared with `reconstruct`, which has no use for a synthetic object, but it is part of the
// same stage layer and belongs next to the rig it feeds.
[[nodiscard]] AnalyticMesh buildAnalyticMesh(const std::string& shape, std::uint32_t resolution,
                                             std::uint32_t block);

struct AtlasRequest {
    std::uint32_t atlas = 2048;       // maximum canvas side
    std::uint32_t gutter = 4;
    double texelsPerUnit = 0.0;       // > 0: given; 0: derive from derivedTexelsPerUnit
    double derivedTexelsPerUnit = 0.0; // measured by the caller, 0 when it measured nothing
    std::size_t densitySamples = 0;   // points the measurement used, for the report
};

struct AtlasResult {
    arcmesh::AtlasLayout layout;
    bool densityDerived = false;
    double wantedTexelsPerUnit = 0.0;
    double seconds = 0.0;
};

// Charts the mesh, then shrinks the canvas to the smallest side that still holds the
// requested density. The layout is validated here: an invalid layout is a stage failure, not
// something a later stage discovers as wrong texels.
[[nodiscard]] AtlasResult buildAtlasForMesh(const arcmesh::Mesh& mesh, const AtlasRequest& request);

// The bake inputs. `firstView` is the first view that contributes colour; the views before it
// are held out (they fixed the geometry or the comparison and must not colour the atlas).
struct BakeRequest {
    std::uint32_t gutter = 4;
    std::size_t firstView = 0;
};

struct BakeResult {
    arcmesh::Texture texture;
    arcmesh::BakeStats stats;
    std::vector<arcmesh::BakeSourceView> sources; // valid while the View set is alive
    double seconds = 0.0;
};

[[nodiscard]] BakeResult bakeAtlas(const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
                                   const std::vector<View>& views, const BakeRequest& request);

struct EvaluationRequest {
    const arcmesh::HeldOutView* heldOut = nullptr;
    std::size_t heldOutCount = 0;
};

struct Evaluation {
    arcmesh::TextureMetrics metrics;
    std::vector<arcmesh::ViewVisibilityStats> perView;
    std::size_t visibilityStride = 1;
    double seconds = 0.0;
};

[[nodiscard]] Evaluation evaluateAtlas(const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
                                       const arcmesh::Texture& texture,
                                       const std::vector<arcmesh::BakeSourceView>& sources,
                                       const EvaluationRequest& request);

// Share of the atlas that no texel centre inside a UV triangle claims: packing waste, not a
// bake hole. Both commands report the same number for the same layout.
[[nodiscard]] inline double wastedAtlasFraction(const arcmesh::AtlasLayout& layout,
                                                const arcmesh::TextureMetrics& metrics)
{
    const double texels = static_cast<double>(layout.width) * layout.height;
    return texels > 0.0 ? 1.0 - static_cast<double>(metrics.triangleTexels) / texels : 0.0;
}

// Renders the textured mesh from one camera. A texel that is neither observed nor gutter
// padding paints magenta, so `holePixels` counts the holes a consumer would see.
struct RenderCheck {
    std::uint64_t viewId = 0;
    std::size_t coveredPixels = 0;
    std::size_t holePixels = 0;
};

[[nodiscard]] RenderCheck renderCheck(const arcmesh::Mesh& mesh, const arcmesh::AtlasLayout& layout,
                                      const arcmesh::Texture& texture, const arcmesh::Camera& camera,
                                      std::uint64_t viewId);

struct GlbRequest {
    std::filesystem::path output;
    std::vector<std::uint64_t> textureSourceIds;
    // A COLMAP model without a metric calibration is unitless, so an export never claims
    // metres unless the caller says it may.
    bool metricScale = false;
};

[[nodiscard]] arcmesh::GlbReport exportGlb(const arcmesh::Mesh& mesh,
                                           const arcmesh::AtlasLayout& layout,
                                           const arcmesh::Texture& texture,
                                           const GlbRequest& request);

} // namespace arcmesh::app::surface
