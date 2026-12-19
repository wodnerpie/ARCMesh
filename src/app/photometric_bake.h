#pragma once

// Photometric albedo recovery at the texture-bake seam.
//
// The dense stages work on the exposure/shading-normalised working images so
// that registration, stereo sweeps and fusion stay robust. This module works
// on the original linear-light working-resolution views instead: it samples
// the reconstructed surface, observes those colours through the inferred
// cameras and mesh, fits the photometric model (src/sfm/albedo_recovery) and
// rewrites each view's colours to albedo-level values before the unchanged
// atlas bake, seam levelling and preserve export run.
//
// Inputs are only the inferred mesh, the inferred cameras and the unordered
// RGB images. No truth, reference calibration, masks or generator metadata are
// read. With the feature switched off the bake stage never calls this module
// and every output byte stays what it was.

#include "app/surface_stage.h"
#include "geometry/marching_cubes.h"
#include "sfm/albedo_recovery.h"

#include <cstddef>
#include <string>
#include <vector>

namespace arcmesh::app {

struct PhotometricBakeReport {
    arcmesh::sfm::AlbedoRecoveryResult recovery;
    arcmesh::sfm::PixelRecoveryResult pixelWorld;
    std::size_t surfaceSamples = 0;
    std::size_t correctedPixels = 0;
    std::size_t zeroedPixels = 0;
    std::size_t totalPixels = 0;
    double seconds = 0.0;

    [[nodiscard]] std::string toJson() const;
};

// Samples the mesh, fits the photometric model and rewrites `views[i].rgb` in
// place (albedo-level linear RGB, background outside the rendered surface set
// to black). Call before `View::finalise` builds the bake pyramids.
[[nodiscard]] PhotometricBakeReport applyPhotometricAlbedoRecovery(
    const arcmesh::Mesh& mesh, std::vector<surface::View>& views,
    const arcmesh::sfm::AlbedoRecoveryOptions& options = {});

} // namespace arcmesh::app
