#pragma once

// RGB-only photometric albedo recovery for the textured bake stage.
//
// Given the mesh-derived surface samples and the linear-light colours the
// selected (original) views observe at them, this module factors each
// observation into
//
//     O[v,c] = albedo[c] * chromaGain[v,c] * exposure[v] * vignette[v] *
//              shading(model, normal, view)
//
// and returns a normalised shading model, per-view white-balance/exposure
// gains and a vignette coefficient. The shading models are low-dimensional
// physical families fitted from the observations alone:
//
//   * world-fixed directional lights (one or two Lambert lobes plus ambient),
//   * a camera-relative directional key light plus ambient,
//   * a camera-coincident headlight plus ambient,
//   * a constant-illumination fallback using a documented mid-grey mean albedo
//     convention with relative per-view exposure/WB and vignette correction.
//
// No reference cameras, truth colours, generator metadata, masks or meshes
// are inputs here: the caller supplies only observations derived from the
// unordered RGB images and the inferred geometry. Evaluation is deterministic
// and invariant to the order of the views up to floating-point summation.

#include "geometry/math.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace arcmesh::sfm {

enum class AlbedoShadingModel : std::uint8_t {
    fallback = 0,       // constant shading, global mean exposure convention
    worldOneLight = 1,  // ambient + one world-fixed Lambert lobe
    worldTwoLights = 2, // ambient + two world-fixed Lambert lobes
    cameraRelative = 3, // ambient + camera-relative Lambert lobe
    headlight = 4       // ambient + camera-coincident cosine lobe
};

struct AlbedoObservation {
    float rgb[3] = {0.0f, 0.0f, 0.0f}; // linear-light observation
    float radialSquared = 0.0f;        // normalised image radius squared (vignette)
    float ndv = 0.0f;                  // max(0, normal . unit(eye - point))
    bool valid = false;
};

struct AlbedoRecoveryInput {
    std::size_t views = 0;
    std::size_t samples = 0;
    // Per-view world-to-camera rotation, row-major (Xc = R Xw + t).
    std::vector<std::array<double, 9>> worldToCamera;
    // samples-major: observations[sample * views + view].
    std::vector<AlbedoObservation> observations;
    // World-frame unit normal of each surface sample.
    std::vector<Vec3> sampleNormals;
};

struct AlbedoRecoveryOptions {
    double chromaTolerance = 0.055; // L1 distance from per-sample median chroma
    int chromaIterations = 3;
    double worldContrastMin = 0.35; // world model accepted only above this contrast
    double viewContrastMin = 0.25;  // camera/headlight accepted above this contrast
    double worldSecondLightMinShare = 0.12;
    double worldSecondLightFitGain = 0.98;
    double worldViewResidualGain = 0.90;
    int trimKeepNumerator = 1;      // final per-sample consensus keeps 1/2 lowest residuals
    int trimKeepDenominator = 2;
    double canonicalMeanLuminance = 0.50; // documented mid-grey linear albedo convention
};

struct AlbedoRecoveryResult {
    bool applied = false; // false: input unusable, caller keeps its original colours
    std::string reason;
    AlbedoShadingModel model = AlbedoShadingModel::fallback;
    std::string modelName = "fallback";
    // Normalised shading parameters: the shading function's maximum over the
    // unit sphere is one for the lighting models.
    double ambient = 0.0;
    double intensity1 = 0.0;
    double intensity2 = 0.0;
    Vec3 lightDirection1{};
    Vec3 lightDirection2{};
    double contrast = 0.0; // fitted lobe contrast (view-varying or world)
    double vignette = 0.0; // radial falloff coefficient
    std::vector<double> exposureLog;              // mean zero across views
    std::vector<std::array<double, 3>> chromaLogGain; // zero mean across views per channel
    double globalGain = 1.0; // 1 for lighting models; fallback mean-level gain otherwise
    // Diagnostics (all deterministic measurements for the run record).
    std::array<double, 4> componentContrast{0.0, 0.0, 0.0, 0.0}; // world1, world2, cam, head
    std::array<double, 4> componentResidualRms{-1.0, -1.0, -1.0, -1.0};
    std::array<double, 2> worldTwoLightShare{0.0, 0.0};
    std::size_t validObservations = 0;
    std::size_t totalObservations = 0;
    std::size_t samples = 0;
    std::size_t views = 0;
    std::size_t samplesWithObservations = 0;
    double fallbackMeanLuminance = 0.0;
};

// Fits the photometric model and returns the normalised shading parameters and
// per-view gains/offsets. When the observations are unusable (too few views or
// samples, non-finite input) the result has applied=false and the caller leaves
// its view pixels untouched.
[[nodiscard]] AlbedoRecoveryResult fitAlbedoRecovery(const AlbedoRecoveryInput& input,
                                                     const AlbedoRecoveryOptions& options = {});

// ---------------------------------------------------------------------------------------
// Dense-pixel world-fixed shading recovery.
//
// Each observation is one valid foreground pixel of one view with the camera-
// and world-frame surface normal rendered from the inferred mesh. No pixel
// correspondence across views is needed: pixels of all views are pooled into
// one robust regression of log luminance on world-fixed Lambertian shading
// plus per-view exposure/white balance and radial vignette, with the texture
// treated as zero-mean log-albedo noise. This is used only for strong
// world-fixed studio shading, where the shading signal dominates that noise;
// weak/constant illumination keeps the constant-shading global-mean fallback
// rather than fitting texture structure.
// ---------------------------------------------------------------------------------------
struct PixelObservation {
    float rgb[3] = {0.0f, 0.0f, 0.0f};
    Vec3 normalWorld{};
    Vec3 normalCamera{};
    float radialSquared = 0.0f;
    float ndv = 0.0f;
    std::uint32_t view = 0;
};

struct PixelRecoveryInput {
    std::size_t views = 0;
    std::vector<std::array<double, 9>> worldToCamera;
    std::vector<PixelObservation> pixels;
};

struct PixelRecoveryOptions {
    double huberDelta = 0.35;
    std::size_t maxPixels = 20000;
    double minContrast = 0.35;
    double minResidualReduction = 0.08;
    double canonicalMeanLuminance = 0.50;
};

struct PixelRecoveryResult {
    AlbedoRecoveryResult result; // applied=true only when a world model is accepted
    bool accepted = false;
    std::string reason;
    double baselineResidualVariance = 0.0;
    double world1ResidualVariance = 0.0;
    double world2ResidualVariance = 0.0;
    double world1ResidualRms = 0.0;
    double world2ResidualRms = 0.0;
    double world1Contrast = 0.0;
    double world2Contrast = 0.0;
    double world1Reduction = 0.0;
    double world2Reduction = 0.0;
    double cameraContrast = 0.0;
    double cameraResidualVariance = 0.0;
    double cameraReduction = 0.0;
    double cameraResidualRms = 0.0;
    double headlightContrast = 0.0;
    double headlightResidualVariance = 0.0;
    double headlightReduction = 0.0;
    double headlightResidualRms = 0.0;
    std::array<double, 2> worldTwoLightShare{0.0, 0.0};
};

[[nodiscard]] PixelRecoveryResult fitPixelWorldRecovery(const PixelRecoveryInput& input,
                                                        const PixelRecoveryOptions& options = {});

// Log shading (maximum-normalised for the lighting models; zero for fallback)
// at one surface direction. `cameraNormal` is R * normalWorld. `ndv` is
// max(0, normalWorld . unit(eye - point)).
[[nodiscard]] double evaluateLogShading(const AlbedoRecoveryResult& result, std::size_t view,
                                        const Vec3& normalWorld, const Vec3& cameraNormal,
                                        double ndv);

[[nodiscard]] const char* albedoShadingModelName(AlbedoShadingModel model);

} // namespace arcmesh::sfm
