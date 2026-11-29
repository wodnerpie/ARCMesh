#pragma once

#include "geometry/atlas.h"
#include "geometry/camera.h"
#include "geometry/marching_cubes.h"
#include "geometry/texture.h"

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
// depend on triangle order.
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
// anywhere in the world; texels outside the valid region render as magenta so an
// unobserved hole is never mistaken for black paint. emphasiseSeams tints whole
// triangles by chart, so it changes nothing here for a single-chart atlas.
[[nodiscard]] RenderedView renderTextured(const Mesh& mesh, const AtlasLayout& layout,
                                          const Texture& texture, const Camera& camera,
                                          const RasterOptions& options = {});

// The atlas sampling rule the renderer uses, exposed so the evaluator samples a
// texel exactly the way a pixel would: bilinear, v downwards, clamped at the
// edges, and false when the nearest texel is invalid (a hole stays a hole instead
// of being averaged into its neighbours). Valid taps are renormalised.
[[nodiscard]] bool sampleAtlasBilinear(const Texture& texture, double u, double v, float out[3]);

// Renders the geometry with normal shading, no texture at all.
[[nodiscard]] RenderedView renderUntextured(const Mesh& mesh, const Camera& camera,
                                            const RasterOptions& options = {});

} // namespace arcmesh
