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
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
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
[[nodiscard]] inline double deriveVoxelSize(double focal, double minDepth, double maxDepth)
{
    return 2.0 * 0.5 * (minDepth + maxDepth) / std::max(1.0, focal);
}

// How many fusion blocks the field will hold for these depth maps at this voxel size. This is
// the allocation `fuseDepthMaps` performs, called on its own, so the count is the number of
// blocks the run is about to allocate rather than an estimate; it costs one pass over the
// valid depth pixels.
[[nodiscard]] inline std::uint64_t surfaceBlockCount(const std::vector<DepthMap>& depthMaps,
                                                     double voxelSize)
{
    if (depthMaps.empty()) {
        throw std::runtime_error("Block counting needs at least one depth map.");
    }
    if (!std::isfinite(voxelSize) || !(voxelSize > 0.0)) {
        throw std::runtime_error("Block counting needs a positive voxel size.");
    }
    std::vector<arcmesh::FusionView> views;
    views.reserve(depthMaps.size());
    for (const DepthMap& map : depthMaps) {
        if (map.depth == nullptr ||
            map.pixels != static_cast<std::size_t>(map.camera.width) * map.camera.height) {
            throw std::runtime_error("A depth map does not cover its camera's pixel grid.");
        }
        views.push_back(arcmesh::FusionView{map.camera, map.depth, nullptr});
    }
    arcmesh::FusionOptions options;
    options.voxelSize = voxelSize;
    std::size_t pixelsUsed = 0;
    return static_cast<std::uint64_t>(
        arcmesh::allocateSurfaceBlocks(views, options, pixelsUsed).size());
}

// Ceiling on the block count a run may ask for. A block is 8^3 voxels of 12 bytes held in
// memory while it is fused, so the block count is the fuse stage's memory demand: two million
// blocks is about twelve gigabytes of field, past what this machine fuses, which is why a
// derived size that lands above the ceiling is coarsened instead of attempted.
inline constexpr std::uint64_t defaultBlockCeiling = 350000;
// 350,000 blocks is about 2 GiB of field at the 6,144 bytes a block costs
// (8^3 voxels of tsdf, weight and free count). A block count is what the
// allocator answers, so the ceiling is expressed in blocks, and the byte cost
// is stated here rather than guessed at the call site: a derived voxel size that
// would need more is coarsened and reported instead of allocating the 12 GB that
// two million blocks would ask for.

// The voxel size fusion will use and the evidence for it: the requested size, the derived one,
// the block count at each, and the warning when the ceiling forced the derived size up.
struct VoxelPlan {
    double requested = 0.0;            // an explicit --voxel; 0 when the size is derived
    double derived = 0.0;              // what the two-pixel rule asks for
    double voxelSize = 0.0;            // what fusion uses
    std::uint64_t blocks = 0;          // blocks at voxelSize; 0 until the field measures it
    std::uint64_t blocksAtDerived = 0; // blocks at derived: differs from blocks only when a
                                       // requested size was given or the ceiling coarsened it
    std::uint64_t ceiling = defaultBlockCeiling;
    bool coarsened = false;
    std::string warning; // empty unless the ceiling coarsened the derived size
};

// The voxel size a run should use. An explicit request is honoured as given: the operator named
// a size, and changing it silently would make the run's own record wrong. An unset request
// comes from the two-pixel rule, and that rule follows the depth range and the focal length,
// not memory, so a set of high-resolution views can ask for a field no machine holds. The
// derived size is therefore measured against `blockCeiling` and coarsened to the finest size
// that fits, with a warning naming both sizes and both counts. Coarsening is deterministic -
// the same depth maps give the same size - so a resumed run fuses exactly what a cold one did.
//
// The plan measures the derived size always, and the requested size never: a requested size is
// used as it stands, so a pass to count its blocks would be a pass paid for a number the fused
// field already knows.
[[nodiscard]] inline VoxelPlan planVoxelSize(const std::vector<DepthMap>& depthMaps, double focal,
                                             double minDepth, double maxDepth,
                                             double requestedVoxel = 0.0,
                                             std::uint64_t blockCeiling = defaultBlockCeiling)
{
    VoxelPlan plan;
    plan.requested = requestedVoxel;
    plan.ceiling = blockCeiling;
    plan.derived = deriveVoxelSize(focal, minDepth, maxDepth);
    // The derived count is always measured: it is what decides whether the ceiling applies, and
    // it is the number a reader needs to see that it did or did not.
    plan.blocksAtDerived = surfaceBlockCount(depthMaps, plan.derived);
    if (requestedVoxel > 0.0) {
        // An explicit size needs no measuring pass: it is used as given, and the field fusion is
        // about to allocate reports its own block count when it exists.
        plan.voxelSize = requestedVoxel;
        plan.blocks = 0;
        return plan;
    }
    plan.voxelSize = plan.derived;
    plan.blocks = plan.blocksAtDerived;
    if (plan.blocks <= blockCeiling) {
        return plan;
    }
    // Blocks fall roughly with the square of the voxel size, which is only used to seed the
    // bracket: block alignment and the 3x3x3 band around each point make the count not exactly
    // quadratic, so every step asks the allocator.
    double low = plan.derived; // known to be over the ceiling
    double high = low * std::max(1.01, std::sqrt(static_cast<double>(plan.blocks) /
                                                  static_cast<double>(blockCeiling)));
    while (surfaceBlockCount(depthMaps, high) > blockCeiling) {
        low = high;
        high *= 1.5;
        if (!std::isfinite(high) || high > 1.0e6) {
            throw std::runtime_error(
                "No voxel size up to 1e6 keeps the field under the block ceiling.");
        }
    }
    // Bisect towards the boundary from a size that is already known to fit, so the plan always
    // ends on a voxel size whose block count was measured, not predicted.
    for (std::uint32_t step = 0; step < 12; ++step) {
        const double middle = 0.5 * (low + high);
        if (surfaceBlockCount(depthMaps, middle) > blockCeiling) {
            low = middle;
        } else {
            high = middle;
        }
    }
    plan.voxelSize = high;
    plan.blocks = surfaceBlockCount(depthMaps, plan.voxelSize);
    plan.coarsened = true;
    std::ostringstream warning;
    warning << std::setprecision(9) << "voxel " << plan.derived
            << " derived from the two-pixel rule would need " << plan.blocksAtDerived
            << " fusion blocks, above the " << blockCeiling << " block ceiling; coarsened to "
            << plan.voxelSize << " (" << plan.blocks
            << " blocks). Pass --voxel to choose the size yourself.";
    plan.warning = warning.str();
    return plan;
}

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
