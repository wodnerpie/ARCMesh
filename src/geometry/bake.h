#pragma once

#include "geometry/atlas.h"
#include "geometry/bvh.h"
#include "geometry/camera.h"
#include "geometry/marching_cubes.h"
#include "geometry/sweep.h"
#include "geometry/texture.h"
#include "image/pyramid.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace arcmesh {

// T022 visibility-aware texture baking.
//
// One source view is a calibrated camera plus the pyramid of the image it sees.
// The pyramid is what makes footprint-aware sampling possible: a texel whose
// projection covers k source pixels is sampled from the level that holds about
// one sample per pixel of footprint, which is the difference between a sharp
// atlas and a blurry one.
struct BakeSourceView {
    Camera camera;
    const Pyramid* pyramid = nullptr; // level 0 is the full-resolution image
    // Camera-z depth of the same view, width * height entries in the SweepPixel
    // layout, used both for the occlusion test and as the geometric consistency
    // reference. A null depth map makes the view unoccluded by construction,
    // which is only meaningful for views that see the whole mesh.
    const SweepPixel* depthMap = nullptr;
    const float* confidence = nullptr; // optional per-pixel confidence in [0, 1]
    double exposureScale = 1.0;        // linear-light gain, 1 = trust the image as is
};

struct BakeOptions {
    // A view only contributes where the surface faces it: the cosine between the
    // outward normal and the direction to the camera must reach this floor.
    double minIncidenceCos = 0.15;
    // Occlusion test slack. A sample is rejected when the mesh sits measurably
    // behind the depth map of the same pixel; the slack absorbs depth-map noise
    // so that a surface does not reject its own view.
    double occlusionMarginRelative = 0.02; // times the sample depth
    double occlusionMarginPixels = 1.5;    // transverse slack, in source pixels
    // Views blended per texel. Geometry-consistent samples only: samples whose
    // colours agree with the best view within colourTolerance are averaged, the
    // rest are dropped, because averaging misaligned images blurs detail.
    std::uint32_t maxViewsPerTexel = 3;
    double colourTolerance = 0.12; // in linear luminance units
    double minViewWeight = 0.05;
    // Seam levelling: per-chart linear gain that makes chart boundaries agree.
    bool levelSeams = true;
    // Passes of the robust reweighting of the log-domain least-squares seam fit.
    // The first pass is the plain fit weighted by pair count; later passes
    // downweight pairs whose residual is far outside the run of the data, so one
    // mis-measured pair cannot drag a whole chart.
    std::uint32_t seamLevelIterations = 2;
    // Gutter: dilate valid texels outward by this many texels, limited to the
    // chart rectangle plus its gutter, never across unrelated charts. The texels a
    // mesh vertex UV samples are padded whatever this reach is, because a consumer
    // reads exactly one texel per vertex (see the sampling rule above).
    std::uint32_t gutterDilation = 4;
};

struct BakeStats {
    std::size_t texels = 0;
    std::size_t validTexels = 0;      // observed by at least one view
    std::size_t gutterTexels = 0;     // synthesized padding
    std::size_t noViewTexels = 0;     // projected but no view accepted
    // Rejection counters are per (texel, view) evaluation, so with one view they
    // equal texel counts and with several they count every refused view.
    std::size_t rejectedFrustum = 0;      // outside the image rectangle
    std::size_t rejectedBehindCamera = 0;  // at or behind the camera plane
    std::size_t rejectedBackface = 0;
    std::size_t rejectedOccluded = 0;      // by the depth map or by the mesh
    std::size_t rejectedDisagreement = 0; // dropped by the consistency filter
    double meanSampleCount = 0.0;         // over valid texels
    double meanTexelFootprint = 0.0;      // source pixels per texel, over valid texels
    // Seam pairs are (texel, texel) correspondences that observe the same source
    // vertex through two charts. A pair whose either side is unobserved, or only
    // gutter padding, is not a colour observation and is skipped: levelling
    // towards padding is how a levelling pass makes a seam worse.
    double seamColourError = 0.0;         // mean |delta| across chart boundaries after levelling
    double seamColourErrorBefore = 0.0;   // same measure before levelling
    std::size_t seamPairs = 0;            // pairs the level fit used
    std::size_t seamPairsSkipped = 0;     // pairs dropped for want of a real colour
    double seconds = 0.0;
};

// Why a view cannot be used for a surface sample. The bake and the evaluator
// both go through testVisibility, so the leakage metric measures the rule the
// baker actually applied instead of a second opinion about it.
enum class Visibility : std::uint8_t {
    visible = 0,
    outsideFrustum = 1,
    behindCamera = 2,
    backface = 3,
    occludedByDepth = 4, // the view's own depth map sees something in front
    occludedByMesh = 5,  // the surface is behind other geometry, given a BVH
};

struct VisibilityContext {
    const TriangleBvh* mesh = nullptr; // optional; enables the ray test
    const Mesh* surface = nullptr;     // the mesh the texel belongs to
    std::uint32_t skipTriangle = 0;    // triangle the sample sits on
};

[[nodiscard]] Visibility testVisibility(const BakeSourceView& view, const Vec3& world,
                                        const Vec3& normal, const BakeOptions& options,
                                        const VisibilityContext* context = nullptr);

// How to sample a baked Texture. A texel is coloured when Texture::valid is 1,
// because the surface was observed there, or when Texture::gutter is 1, because
// its colour was copied from an observed texel. A consumer that samples colour
// must accept both: testing valid alone throws away correct gutter colour and
// exports black, which is exactly what a mesh vertex sitting on a chart boundary
// hits, because the texel under a boundary UV has its centre outside every UV
// triangle of the chart and is padding rather than an observation.
//
// Gutter is colour, not evidence. A gutter texel does not mean the surface was
// observed there, so coverage, leakage and seam statistics test Texture::valid
// alone; a texel with neither flag is uncoloured and stays black.
//
// Bakes the atlas. Every texel is mapped back to a world point through the
// layout's UV triangles, projected into the candidate views, checked for
// visibility (frustum, incidence, and occlusion against the source depth map),
// sampled in linear light with footprint selection, blended over consistent
// views, seam-levelled and gutter-filled.
//
// Visibility uses the depth maps of the source views themselves, so the views
// passed here must carry depth in the same sense that produced the mesh. Texels
// with no acceptable view stay invalid; nothing is filled in by assumption.
//
// Gutter padding is only ever written outside chart coverage, so a texel inside
// a chart triangle that no view accepted stays invalid, because filling it would
// be inpainting, not padding. Dilation is required to reach every texel that a
// mesh vertex UV can land on: a boundary vertex samples the first texel on or
// just outside its chart rectangle, so a bake that leaves that texel uncoloured
// makes a correctly observed chart export a black vertex.
[[nodiscard]] Texture bakeTexture(const Mesh& mesh, const AtlasLayout& layout,
                                  const BakeSourceView* views, std::size_t viewCount,
                                  const BakeOptions& options = {}, BakeStats* stats = nullptr);

} // namespace arcmesh
