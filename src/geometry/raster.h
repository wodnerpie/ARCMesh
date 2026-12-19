#pragma once

#include "geometry/atlas.h"
#include "geometry/camera.h"
#include "geometry/marching_cubes.h"
#include "geometry/texture.h"
#include "image/linear_image.h"

#include <array>
#include <cstdint>
#include <vector>

namespace arcmesh {

// T022 CPU rasteriser for textured and untextured views.
//
// This exists for two reasons that are both about honesty of the evaluation:
// an untextured render shows the geometry a texture would otherwise hide, and a
// render from a held-out camera is the only way to measure a texture against an
// image that the baking never saw. It is a z-buffered triangle rasteriser with
// perspective-correct interpolation, pixel-centre sampling and a top-left fill
// rule, so a shared edge is covered exactly once and a rendered image does not
// depend on triangle order. Pixel centres are integer camera coordinates
// (see geometry/camera.h); only normalized atlas texel centres keep the
// half-texel offset.
struct RenderedView {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<float> rgb;         // 3 * width * height, linear light
    std::vector<float> depth;       // camera-z of the winning triangle, 0 = empty
    std::vector<std::uint8_t> coverage; // 1 = a triangle covered the pixel
};

struct RasterOptions {
    bool shadeNormals = true;  // untextured: Lambert + ambient from the camera axis
    bool backfaceCull = true;
    bool emphasiseSeams = false; // tint the two sides of a chart seam differently
    float background = 0.0f;     // pixels no triangle covers
};

// Renders the textured mesh through a camera whose intrinsics and pose place it
// anywhere in the world; texels that are neither observed nor gutter padding render
// as magenta so an unobserved hole is never mistaken for black paint. emphasiseSeams tints whole
// triangles by chart, so it changes nothing here for a single-chart atlas.
[[nodiscard]] RenderedView renderTextured(const Mesh& mesh, const AtlasLayout& layout,
                                          const Texture& texture, const Camera& camera,
                                          const RasterOptions& options = {});

// The atlas sampling rule the renderer uses, exposed so the evaluator samples a
// texel exactly the way a pixel would: bilinear, v downwards, clamped at the
// edges, and false when the nearest texel is neither observed nor gutter padding
// (a hole stays a hole instead of being averaged into its neighbours). A gutter
// texel holds a colour the bake copied from an observed texel, so it is not a hole.
// Valid taps are renormalised.
[[nodiscard]] bool sampleAtlasBilinear(const Texture& texture, double u, double v, float out[3]);

// Renders the geometry with normal shading, no texture at all.
[[nodiscard]] RenderedView renderUntextured(const Mesh& mesh, const Camera& camera,
                                            const RasterOptions& options = {});

// Renders the unit camera-frame surface normal of the winning triangle per
// covered pixel into rgb (no lighting); depth and coverage are the same as
// renderUntextured. Consumers that need the actual surface orientation (for
// instance photometric estimation) must use this rather than decoding the
// lit normal-shaded render.
[[nodiscard]] RenderedView renderSurfaceNormals(const Mesh& mesh, const Camera& camera,
                                                const RasterOptions& options = {});

// Synthetic source rig for the analytic `arcmesh texture` mode.
//
// The analytic shapes come from a field, not from images, so that mode has no cameras
// and would bake from nothing. The rig supplies them: a deterministic set of cameras
// around the mesh and an albedo that is a function of world position only. Because the
// albedo is world space, a correct bake under one texel density reproduces its
// checkerboard as equal square cells in atlas space, which is exactly what a consumer
// (the Blender validator) can check without a ground-truth photograph.
struct SyntheticRigOptions {
    std::uint32_t viewCount = 8;   // one camera per golden-angle position
    std::uint32_t width = 512;     // source image of every synthetic view
    std::uint32_t height = 512;
    double coverageFraction = 0.7; // bounding sphere silhouette / image half extent
    double distanceFactor = 3.0;   // camera distance in bounding radii
    double cellsPerUnit = 16.0;    // checkerboard cells per world unit
    double modulationAmplitude = 0.05; // smooth sinusoidal term added to the board
    // Opt-in nonrepeating texture: when true, syntheticAlbedo returns a deterministic
    // world-space hash texture (same cells-per-unit frequency and the same [0.1, 0.9]
    // contrast span) instead of the periodic checkerboard. Default false keeps the
    // checker bytes of every existing capture unchanged.
    bool nonrepeatingTexture = false;
};

// The two axes of the mesh bounding box with the largest extent, ties broken by the
// fixed order x, y, z. The checkerboard is defined on them, so a plate gets its board
// on the plane it lies in rather than on a degenerate axis.
[[nodiscard]] std::array<std::uint8_t, 2> syntheticAxes(const Mesh& mesh);

// Linear-light albedo at a world point: a checkerboard of options.cellsPerUnit cells
// per unit on the two axes, 0.05 to 0.95, modulated by a smooth diagonal sinusoid so a
// sampled image also carries a low-frequency gradient. With
// options.nonrepeatingTexture the albedo is instead a deterministic hash of the 3D
// integer cell at cellsPerUnit, mapped to [0.1, 0.9] - nonrepeating in world space and
// stable across views because it depends only on the world point.
[[nodiscard]] double syntheticAlbedo(const Vec3& world, std::array<std::uint8_t, 2> axes,
                                     const SyntheticRigOptions& options = {});

// options.viewCount cameras on a golden-angle sphere around the mesh centre, each aimed
// at that centre, with the focal length that puts the bounding sphere silhouette at
// options.coverageFraction of the image half extent. Ids are 1..viewCount.
[[nodiscard]] std::vector<Camera> syntheticCameras(const Mesh& mesh,
                                                   const SyntheticRigOptions& options = {});

// What one synthetic camera sees: a covered pixel takes the albedo of the world point
// it observes, an uncovered pixel keeps alpha 0.
[[nodiscard]] LinearImage syntheticViewImage(const Mesh& mesh, const Camera& camera,
                                             std::array<std::uint8_t, 2> axes,
                                             const SyntheticRigOptions& options = {});

} // namespace arcmesh
