// Native regressions for RGB-only photometric albedo recovery at the bake seam.
//
// Synthetic observation tables (surface samples with linear-light colours seen
// through deterministic camera rigs) exercise the three physical illumination
// families, varied dark/bright albedo, exposure/white-balance drift, vignette,
// specular outliers, the constant-illumination fallback, determinism, view
// order invariance and insufficient-input refusal.

#include "sfm/albedo_recovery.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using arcmesh::Vec3;
using arcmesh::sfm::AlbedoObservation;
using arcmesh::sfm::AlbedoRecoveryInput;
using arcmesh::sfm::AlbedoRecoveryOptions;
using arcmesh::sfm::AlbedoRecoveryResult;
using arcmesh::sfm::AlbedoShadingModel;

int failures = 0;

void expect(bool condition, const std::string& message)
{
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++failures;
    }
}

double srgbEncode(double linear)
{
    linear = std::clamp(linear, 0.0, 1.0);
    return linear <= 0.0031308 ? 12.92 * linear
                               : 1.055 * std::pow(linear, 1.0 / 2.4) - 0.055;
}

std::uint64_t splitmix64(std::uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

double uniformOf(std::uint64_t& state)
{
    state = splitmix64(state);
    return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
}

struct Rig {
    std::vector<std::array<double, 9>> worldToCamera;
    std::vector<Vec3> eyes;
};

Rig makeRig(std::size_t views)
{
    Rig rig;
    rig.worldToCamera.reserve(views);
    rig.eyes.reserve(views);
    for (std::size_t index = 0; index < views; ++index) {
        const double fraction = (static_cast<double>(index) + 0.5) / static_cast<double>(views);
        const double elevation = (fraction - 0.5) * 2.2; // ~+-63 deg
        const double azimuth = fraction * 2.0 * 3.14159265358979323846 * 3.0;
        const Vec3 direction{std::cos(elevation) * std::cos(azimuth), std::sin(elevation),
                             std::cos(elevation) * std::sin(azimuth)};
        const double distance = 3.2;
        const Vec3 eye = direction * distance;
        rig.eyes.push_back(eye);
        const Vec3 forward = arcmesh::normalized(Vec3{0.0, 0.0, 0.0} - eye);
        Vec3 right = arcmesh::cross(forward, Vec3{0.0, 1.0, 0.0});
        if (arcmesh::norm(right) < 1e-6) {
            right = arcmesh::cross(forward, Vec3{1.0, 0.0, 0.0});
        }
        right = arcmesh::normalized(right);
        const Vec3 down = arcmesh::cross(forward, right);
        // Rows: right, down, forward (world -> camera).
        rig.worldToCamera.push_back({right.x, right.y, right.z, down.x, down.y, down.z,
                                     forward.x, forward.y, forward.z});
    }
    return rig;
}

Vec3 multiplyRotation(const std::array<double, 9>& rotation, const Vec3& value)
{
    return {rotation[0] * value.x + rotation[1] * value.y + rotation[2] * value.z,
            rotation[3] * value.x + rotation[4] * value.y + rotation[5] * value.z,
            rotation[6] * value.x + rotation[7] * value.y + rotation[8] * value.z};
}

Vec3 multiplyTranspose(const std::array<double, 9>& rotation, const Vec3& value)
{
    return {rotation[0] * value.x + rotation[3] * value.y + rotation[6] * value.z,
            rotation[1] * value.x + rotation[4] * value.y + rotation[7] * value.z,
            rotation[2] * value.x + rotation[5] * value.y + rotation[8] * value.z};
}

struct Scene {
    AlbedoRecoveryInput input;
    std::vector<Vec3> normals;
    std::vector<Vec3> cameraNormals; // S*V
    std::vector<double> ndv;         // S*V
    std::vector<Vec3> albedoTrue;    // S
    std::vector<double> radialSquared; // S*V
    std::vector<double> exposureTrue;  // V
    std::vector<std::array<double, 3>> wbTrue; // V
    double vignetteTrue = 0.0;
};

enum class LightingKind {
    worldTwo,
    cameraKey,
    headlight,
    uniform,
    worldOneClean,
    worldOneStrong,
    cleanPhoto
};

Scene makeScene(LightingKind kind, double albedoLow, double albedoHigh, bool specular,
                std::size_t views = 24, std::size_t samples = 900, bool injectDrift = true)
{
    Scene scene;
    const std::size_t V = views;
    const std::size_t S = samples;
    const Rig rig = makeRig(V);
    scene.input.views = V;
    scene.input.samples = S;
    scene.input.worldToCamera = rig.worldToCamera;
    scene.input.sampleNormals.resize(S);
    scene.input.observations.assign(S * V, AlbedoObservation{});
    scene.normals.resize(S);
    scene.cameraNormals.assign(S * V, Vec3{});
    scene.ndv.assign(S * V, 0.0);
    scene.albedoTrue.resize(S);
    scene.radialSquared.assign(S * V, 0.0);
    scene.exposureTrue.assign(V, 0.0);
    scene.wbTrue.assign(V, {0.0, 0.0, 0.0});
    scene.vignetteTrue = injectDrift ? 0.15 : 0.0;

    // Deterministic surface normals (Fibonacci sphere).
    std::uint64_t rng = 0x1234567890ABCDEFull;
    for (std::size_t s = 0; s < S; ++s) {
        const double i = static_cast<double>(s) + 0.5;
        const double z = 1.0 - 2.0 * i / static_cast<double>(S);
        const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
        const double phi = i * 2.39996322972865332 + 0.4;
        Vec3 normal{r * std::cos(phi), z, r * std::sin(phi)};
        scene.normals[s] = normal;
        scene.input.sampleNormals[s] = normal;
        const double base = uniformOf(rng);
        for (int c = 0; c < 3; ++c) {
            const double value = albedoLow + (albedoHigh - albedoLow) * base;
            if (c == 0) {
                scene.albedoTrue[s].x = value;
            } else if (c == 1) {
                scene.albedoTrue[s].y = value;
            } else {
                scene.albedoTrue[s].z = value;
            }
        }
    }
    // Zero-mean deterministic exposure and white-balance logs.
    std::vector<double> expTmp(V, 0.0);
    std::vector<double> wbTmp(V * 3, 0.0);
    for (std::size_t v = 0; v < V; ++v) {
        const double a = 2.0 * 3.14159265358979323846 * static_cast<double>(v) / static_cast<double>(V);
        expTmp[v] = 0.11 * std::sin(a * 3.0) + 0.05 * std::cos(a * 5.0);
        for (int c = 0; c < 3; ++c) {
            wbTmp[v * 3 + c] = 0.055 * std::sin(a * (4.0 + c) + 1.1 * c);
        }
    }
    double meanExp = 0.0, meanWb[3] = {0.0, 0.0, 0.0};
    for (std::size_t v = 0; v < V; ++v) {
        meanExp += expTmp[v];
        for (int c = 0; c < 3; ++c) {
            meanWb[c] += wbTmp[v * 3 + c];
        }
    }
    meanExp /= static_cast<double>(V);
    for (int c = 0; c < 3; ++c) {
        meanWb[c] /= static_cast<double>(V);
    }
    for (std::size_t v = 0; v < V; ++v) {
        scene.exposureTrue[v] = injectDrift ? expTmp[v] - meanExp : 0.0;
        for (int c = 0; c < 3; ++c) {
            scene.wbTrue[v][static_cast<std::size_t>(c)] =
                injectDrift ? wbTmp[v * 3 + c] - meanWb[c] : 0.0;
        }
    }
    const Vec3 worldLight1 = arcmesh::normalized(Vec3{0.5, 0.8, 0.4});
    const Vec3 worldLight2 = arcmesh::normalized(Vec3{-0.4, -0.2, 0.7});
    const Vec3 cameraLight = arcmesh::normalized(Vec3{0.35, -0.45, -0.82});
    for (std::size_t v = 0; v < V; ++v) {
        const std::array<double, 9>& rotation = rig.worldToCamera[v];
        for (std::size_t s = 0; s < S; ++s) {
            const std::size_t idx = s * V + v;
            const Vec3 normal = scene.normals[s];
            const Vec3 cameraNormal = multiplyRotation(rotation, normal);
            scene.cameraNormals[idx] = cameraNormal;
            // Camera looks along +z; visible front faces have n_cam.z < 0.
            const double ndv = std::max(0.0, -cameraNormal.z);
            scene.ndv[idx] = ndv;
            const double r2 = 0.15 + 1.1 * uniformOf(rng);
            scene.radialSquared[idx] = r2;
            AlbedoObservation& obs = scene.input.observations[idx];
            obs.radialSquared = static_cast<float>(r2);
            obs.ndv = static_cast<float>(ndv);
            obs.valid = cameraNormal.z < -0.25;
            if (!obs.valid) {
                continue;
            }
            double shade = 1.0;
            switch (kind) {
            case LightingKind::worldTwo:
                shade = 0.30 + 0.62 * std::max(0.0, arcmesh::dot(normal, worldLight1)) +
                        0.24 * std::max(0.0, arcmesh::dot(normal, worldLight2));
                break;
            case LightingKind::cameraKey:
                shade = 0.34 + 0.72 * std::max(0.0, arcmesh::dot(cameraNormal, cameraLight));
                break;
            case LightingKind::headlight:
                shade = 0.30 + 0.70 * ndv;
                break;
            case LightingKind::uniform:
                shade = 0.42 + 0.035 * arcmesh::dot(normal, worldLight1);
                break;
            case LightingKind::worldOneClean:
                shade = 0.90 + 0.10 * std::max(0.0, arcmesh::dot(normal, worldLight1));
                break;
            case LightingKind::worldOneStrong:
                shade = 0.28 + 0.82 * std::max(0.0, arcmesh::dot(normal, worldLight1));
                break;
            case LightingKind::cleanPhoto:
                shade = 1.0;
                break;
            }
            const double falloff = std::max(0.05, 1.0 - scene.vignetteTrue * r2);
            const double exposure = std::exp(scene.exposureTrue[v]) * falloff;
            double rgb[3];
            for (int c = 0; c < 3; ++c) {
                const double albedo =
                    c == 0 ? scene.albedoTrue[s].x
                           : (c == 1 ? scene.albedoTrue[s].y : scene.albedoTrue[s].z);
                const double wb = std::exp(scene.wbTrue[v][static_cast<std::size_t>(c)]);
                rgb[c] = albedo * shade * exposure * wb;
            }
            if (specular) {
                const double highlight = std::pow(std::max(0.0, ndv), 6.0) *
                                         (0.055 + 0.03 * std::sin(static_cast<double>(s) * 0.37 +
                                                                 static_cast<double>(v) * 1.1));
                for (int c = 0; c < 3; ++c) {
                    rgb[c] += std::max(0.0, highlight) * exposure;
                }
            }
            for (int c = 0; c < 3; ++c) {
                obs.rgb[c] = static_cast<float>(std::clamp(rgb[c], 0.0, 0.99));
            }
        }
    }
    return scene;
}

struct ErrorStats {
    double recoveredMae = 0.0;
    double rawMae = 0.0;
    double meanRatio = 0.0;
    std::array<double, 3> recoveredMean{};
    std::array<double, 3> truthMean{};
};

ErrorStats evaluate(const Scene& scene, const AlbedoRecoveryResult& result)
{
    const std::size_t S = scene.input.samples;
    const std::size_t V = scene.input.views;
    ErrorStats stats;
    double ratioSum = 0.0;
    std::size_t ratioCount = 0;
    for (std::size_t s = 0; s < S; ++s) {
        const Vec3 truth = scene.albedoTrue[s];
        double recovered[3] = {0.0, 0.0, 0.0};
        double raw[3] = {0.0, 0.0, 0.0};
        std::size_t count = 0;
        for (int c = 0; c < 3; ++c) {
            std::vector<double> values;
            std::vector<double> rawValues;
            for (std::size_t v = 0; v < V; ++v) {
                const std::size_t idx = s * V + v;
                const AlbedoObservation& obs = scene.input.observations[idx];
                if (!obs.valid || obs.rgb[2] <= 0.0f) {
                    continue;
                }
                if (obs.rgb[0] >= 0.985f || obs.rgb[1] >= 0.985f || obs.rgb[2] >= 0.985f ||
                    obs.rgb[0] <= 0.004f || obs.rgb[1] <= 0.004f || obs.rgb[2] <= 0.004f) {
                    continue;
                }
                const double channel = c == 0 ? obs.rgb[0] : (c == 1 ? obs.rgb[1] : obs.rgb[2]);
                const double logShade = arcmesh::sfm::evaluateLogShading(
                    result, v, scene.normals[s], scene.cameraNormals[idx], scene.ndv[idx]);
                const double r2 = scene.radialSquared[idx];
                const double logfall = std::log(std::clamp(1.0 - result.vignette * r2, 0.05, 2.0));
                const double value = std::log(std::max(channel, 1e-6)) -
                                     result.chromaLogGain[v][static_cast<std::size_t>(c)] -
                                     result.exposureLog[v] - logfall - logShade;
                values.push_back(value);
                rawValues.push_back(channel);
            }
            if (values.empty()) {
                continue;
            }
            std::sort(values.begin(), values.end());
            std::sort(rawValues.begin(), rawValues.end());
            const std::size_t keep = std::max<std::size_t>(1, values.size() / 2);
            double sum = 0.0, rawSum = 0.0;
            for (std::size_t i = 0; i < keep; ++i) {
                sum += values[i];
                rawSum += rawValues[i];
            }
            recovered[c] = std::exp(sum / static_cast<double>(keep)) * result.globalGain;
            raw[c] = rawSum / static_cast<double>(keep);
            count = keep;
        }
        if (count == 0) {
            continue;
        }
        const double truthChannel[3] = {truth.x, truth.y, truth.z};
        for (int c = 0; c < 3; ++c) {
            stats.recoveredMae += std::fabs(srgbEncode(recovered[c]) - srgbEncode(truthChannel[c]));
            stats.rawMae += std::fabs(srgbEncode(raw[c]) - srgbEncode(truthChannel[c]));
            stats.recoveredMean[static_cast<std::size_t>(c)] += recovered[c];
            stats.truthMean[static_cast<std::size_t>(c)] += truthChannel[c];
        }
        const double truthLum = 0.2126 * truth.x + 0.7152 * truth.y + 0.0722 * truth.z;
        const double recoveredLum =
            0.2126 * recovered[0] + 0.7152 * recovered[1] + 0.0722 * recovered[2];
        if (truthLum > 1e-6) {
            ratioSum += recoveredLum / truthLum;
            ++ratioCount;
        }
    }
    const double denom = static_cast<double>(S * 3);
    stats.recoveredMae /= denom;
    stats.rawMae /= denom;
    for (int c = 0; c < 3; ++c) {
        stats.recoveredMean[static_cast<std::size_t>(c)] /= static_cast<double>(S);
        stats.truthMean[static_cast<std::size_t>(c)] /= static_cast<double>(S);
    }
    stats.meanRatio = ratioCount > 0 ? ratioSum / static_cast<double>(ratioCount) : 0.0;
    return stats;
}

void testWorldTwoLightsAndVariedAlbedo()
{
    for (const auto& range : {std::array<double, 2>{0.05, 0.90}, std::array<double, 2>{0.02, 0.35},
                              std::array<double, 2>{0.48, 0.95}}) {
        const Scene scene = makeScene(LightingKind::worldTwo, range[0], range[1], false);
        const AlbedoRecoveryResult result = arcmesh::sfm::fitAlbedoRecovery(scene.input);
        expect(result.applied, "world-two-light fit applies");
        expect(result.model == AlbedoShadingModel::worldTwoLights ||
                   result.model == AlbedoShadingModel::worldOneLight,
               "world-fixed studio lighting is recognised as a world shading model");
        expect(result.worldTwoLightShare[0] >= 0.12 && result.worldTwoLightShare[1] >= 0.12,
               "both studio lights contribute");
        expect(result.contrast > 0.45, "studio lighting contrast is recovered");
        expect(std::fabs(result.vignette - scene.vignetteTrue) < 0.05,
               "world-fit vignette matches the injected radial falloff");
        const ErrorStats stats = evaluate(scene, result);
        expect(stats.recoveredMae < 0.055,
               "world-fit albedo error is small across the tested albedo range");
        expect(stats.rawMae > stats.recoveredMae * 2.0,
               "world-fit clearly improves on raw observed colours");
        expect(stats.meanRatio > 0.75 && stats.meanRatio < 1.25,
               "world-fit adapts to dark and bright albedo instead of forcing a mid-grey mean");
        // Shading maximum over the unit sphere is normalised to one.
        double maxShade = 0.0;
        std::uint64_t state = 7;
        for (int sample = 0; sample < 1024; ++sample) {
            const double z = 2.0 * uniformOf(state) - 1.0;
            const double phi = 2.0 * 3.14159265358979323846 * uniformOf(state);
            const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
            const Vec3 direction{r * std::cos(phi), z, r * std::sin(phi)};
            const double cameraNormal = 1.0;
            static_cast<void>(cameraNormal);
            const double shade = std::exp(arcmesh::sfm::evaluateLogShading(
                result, 0, direction, direction, 0.0));
            maxShade = std::max(maxShade, shade);
        }
        expect(std::fabs(maxShade - 1.0) < 0.03, "normalised world shading peaks near one");
    }
}

void testCameraRelativeRecoveryAndSpeclessContrast()
{
    const Scene scene = makeScene(LightingKind::cameraKey, 0.06, 0.92, true);
    const AlbedoRecoveryResult result = arcmesh::sfm::fitAlbedoRecovery(scene.input);
    expect(result.applied, "camera-relative fit applies");
    expect(result.model == AlbedoShadingModel::cameraRelative,
           "camera-relative moving key is recognised despite specular highlights");
    const double expectedContrast = 0.72 / (0.34 + 0.72);
    expect(std::fabs(result.contrast - expectedContrast) < 0.09,
           "camera-relative shading contrast matches the injected key light");
    const ErrorStats stats = evaluate(scene, result);
    expect(stats.recoveredMae < 0.065,
           "camera-relative albedo error stays small with specular outliers");
    expect(stats.rawMae > stats.recoveredMae * 2.5,
           "camera-relative recovery removes much of the moving-light error");
}

void testHeadlightRecovery()
{
    const Scene scene = makeScene(LightingKind::headlight, 0.10, 0.90, false);
    const AlbedoRecoveryResult result = arcmesh::sfm::fitAlbedoRecovery(scene.input);
    expect(result.applied, "headlight fit applies");
    expect(result.model == AlbedoShadingModel::headlight ||
               result.model == AlbedoShadingModel::cameraRelative,
           "camera-coincident shading is recognised");
    const ErrorStats stats = evaluate(scene, result);
    expect(stats.recoveredMae < 0.06, "headlight albedo error is small");
    expect(stats.rawMae > stats.recoveredMae * 2.0,
           "headlight recovery improves on raw observed colours");
}

void testConstantLightingFallbackAndCleanControl()
{
    // Constant-illumination fallback uses the documented mid-grey mean albedo
    // convention (0.50 linear) with unbiased symmetric trimming, and removes
    // relative exposure/WB drift and vignette. Varied albedo under directional
    // lighting is covered by the shading-family tests above.
    for (const auto& range : {std::array<double, 2>{0.08, 0.90}, std::array<double, 2>{0.04, 0.35},
                              std::array<double, 2>{0.45, 0.95}}) {
        const Scene scene = makeScene(LightingKind::cleanPhoto, range[0], range[1], false, 24,
                                      900, true);
        AlbedoRecoveryOptions options;
        const AlbedoRecoveryResult result = arcmesh::sfm::fitAlbedoRecovery(scene.input, options);
        expect(result.applied, "clean constant-illumination fallback applies");
        expect(result.model == AlbedoShadingModel::fallback,
               "constant clean illumination stays on the constant-shading fallback");
        expect(std::fabs(options.canonicalMeanLuminance - 0.50) < 1e-12,
               "fallback documents the linear mid-grey mean convention");
        expect(result.globalGain > 0.0 && std::isfinite(result.globalGain),
               "fallback gain is finite and positive");
        expect(std::fabs(result.vignette - scene.vignetteTrue) < 0.05,
               "fallback removes the radial vignette");
        const ErrorStats stats = evaluate(scene, result);
        const double recoveredLum =
            0.2126 * stats.recoveredMean[0] + 0.7152 * stats.recoveredMean[1] +
            0.0722 * stats.recoveredMean[2];
        expect(std::fabs(recoveredLum - options.canonicalMeanLuminance) < 0.04,
               "fallback normalises the recovered mean luminance to the documented convention");
        if (range[0] <= 0.10 && range[1] >= 0.85) {
            expect(stats.recoveredMae < 0.06,
                   "mid-grey clean fallback keeps albedo error small with drift");
        }
    }
    // No-drift clean control: the symmetric estimator is unbiased on identical views.
    {
        const Scene scene = makeScene(LightingKind::cleanPhoto, 0.05, 0.98, false, 24, 900,
                                      false);
        const AlbedoRecoveryResult result = arcmesh::sfm::fitAlbedoRecovery(scene.input);
        expect(result.applied && result.model == AlbedoShadingModel::fallback,
               "no-drift clean control uses the fallback");
        expect(std::fabs(result.vignette) < 0.02, "no-drift clean control fit vignette is small");
        expect(std::fabs(result.globalGain - 0.50 / result.fallbackMeanLuminance) < 1e-9,
               "fallback gain derives from the symmetric mean luminance and mid-grey target");
        const ErrorStats stats = evaluate(scene, result);
        expect(std::fabs(stats.meanRatio - 1.0) < 0.06,
               "no-drift mid-albedo clean control recovers the albedo level");
    }
    for (const LightingKind kind : {LightingKind::uniform, LightingKind::worldOneClean}) {
        const Scene scene = makeScene(kind, 0.10, 0.88, false);
        AlbedoRecoveryOptions options;
        const AlbedoRecoveryResult result = arcmesh::sfm::fitAlbedoRecovery(scene.input, options);
        expect(result.applied, "constant-illumination fallback applies");
        expect(result.model == AlbedoShadingModel::fallback,
               "low-contrast illumination stays on the constant-shading fallback");
        expect(std::fabs(result.vignette - scene.vignetteTrue) < 0.05,
               "fallback still removes the radial vignette");
        expect(result.globalGain > 0.0 && std::isfinite(result.globalGain),
               "weak-shading fallback gain is finite");
        expect(!result.chromaLogGain.empty() && !result.exposureLog.empty(),
               "fallback records per-view relative gains");
    }
}

void testDeterminismAndViewOrderInvariance()
{
    const Scene scene = makeScene(LightingKind::cameraKey, 0.08, 0.90, true, 18, 400);
    const AlbedoRecoveryResult first = arcmesh::sfm::fitAlbedoRecovery(scene.input);
    const AlbedoRecoveryResult second = arcmesh::sfm::fitAlbedoRecovery(scene.input);
    expect(first.model == second.model && first.applied == second.applied,
           "repeated fits select the same model");
    expect(first.exposureLog == second.exposureLog &&
               first.chromaLogGain == second.chromaLogGain,
           "repeated fits are bit-identical");
    expect(first.globalGain == second.globalGain && first.contrast == second.contrast,
           "repeat fit scalars are bit-identical");

    // Reverse view order in the input table: selected model and shading must agree.
    AlbedoRecoveryInput reversed;
    reversed.views = scene.input.views;
    reversed.samples = scene.input.samples;
    reversed.worldToCamera = scene.input.worldToCamera;
    std::reverse(reversed.worldToCamera.begin(), reversed.worldToCamera.end());
    reversed.sampleNormals = scene.input.sampleNormals;
    reversed.observations.resize(scene.input.observations.size());
    const std::size_t V = scene.input.views;
    const std::size_t S = scene.input.samples;
    for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t v = 0; v < V; ++v) {
            reversed.observations[s * V + (V - 1 - v)] =
                scene.input.observations[s * V + v];
        }
    }
    const AlbedoRecoveryResult flipped = arcmesh::sfm::fitAlbedoRecovery(reversed);
    expect(flipped.model == first.model,
           "view order does not change the selected shading model");
    expect(std::fabs(flipped.contrast - first.contrast) < 1e-5,
           "view order does not change the fitted shading contrast");
    expect(std::fabs(flipped.globalGain - first.globalGain) < 1e-5,
           "view order does not change the global gain");
    for (std::size_t v = 0; v < V; ++v) {
        expect(std::fabs(flipped.exposureLog[V - 1 - v] - first.exposureLog[v]) < 1e-4,
               "per-view exposure follows the permuted view");
    }
}

void testInsufficientInputRefuses()
{
    AlbedoRecoveryInput empty;
    const AlbedoRecoveryResult refused = arcmesh::sfm::fitAlbedoRecovery(empty);
    expect(!refused.applied, "empty observation set is refused");
    expect(!refused.reason.empty(), "refusal carries a measured reason");
    expect(arcmesh::sfm::evaluateLogShading(refused, 0, Vec3{0, 0, 1}, Vec3{0, 0, 1}, 1.0) == 0.0,
           "refused result applies no shading correction");
}

struct PixelScene {
    arcmesh::sfm::PixelRecoveryInput input;
    std::vector<Vec3> albedoTrue;
    std::vector<double> exposureTrue;
    std::vector<std::array<double, 3>> wbTrue;
    double vignetteTrue = 0.15;
};

PixelScene makePixelScene(LightingKind kind, double albedoLow, double albedoHigh,
                          std::size_t views = 24, std::size_t pixelsPerView = 420)
{
    PixelScene scene;
    const Rig rig = makeRig(views);
    scene.input.views = views;
    scene.input.worldToCamera = rig.worldToCamera;
    scene.exposureTrue.assign(views, 0.0);
    scene.wbTrue.assign(views, {0.0, 0.0, 0.0});
    std::vector<double> expTmp(views, 0.0);
    std::vector<double> wbTmp(views * 3, 0.0);
    for (std::size_t v = 0; v < views; ++v) {
        const double angle = 2.0 * 3.14159265358979323846 * static_cast<double>(v) /
                             static_cast<double>(views);
        expTmp[v] = 0.10 * std::sin(angle * 2.0) + 0.05 * std::cos(angle * 5.0);
        for (int c = 0; c < 3; ++c) {
            wbTmp[v * 3 + static_cast<std::size_t>(c)] =
                0.05 * std::sin(angle * (3.0 + c) + 0.7 * c);
        }
    }
    double meanExp = 0.0;
    double meanWb[3] = {0.0, 0.0, 0.0};
    for (std::size_t v = 0; v < views; ++v) {
        meanExp += expTmp[v];
        for (int c = 0; c < 3; ++c) {
            meanWb[c] += wbTmp[v * 3 + static_cast<std::size_t>(c)];
        }
    }
    meanExp /= static_cast<double>(views);
    for (int c = 0; c < 3; ++c) {
        meanWb[c] /= static_cast<double>(views);
    }
    for (std::size_t v = 0; v < views; ++v) {
        scene.exposureTrue[v] = expTmp[v] - meanExp;
        for (int c = 0; c < 3; ++c) {
            scene.wbTrue[v][static_cast<std::size_t>(c)] =
                wbTmp[v * 3 + static_cast<std::size_t>(c)] - meanWb[c];
        }
    }
    const Vec3 worldLight1 = arcmesh::normalized(Vec3{0.5, 0.8, 0.4});
    const Vec3 worldLight2 = arcmesh::normalized(Vec3{-0.4, -0.2, 0.7});
    const Vec3 cameraLight = arcmesh::normalized(Vec3{0.35, -0.45, -0.82});
    std::uint64_t rng = 0x9876543210FEDCBAull;
    for (std::size_t v = 0; v < views; ++v) {
        std::size_t produced = 0;
        while (produced < pixelsPerView) {
            // Uniform visible camera-frame normal in the front hemisphere (nz < -0.15).
            const double z = -0.15 - 0.85 * uniformOf(rng);
            const double radius = std::sqrt(std::max(0.0, 1.0 - z * z));
            const double phi = 2.0 * 3.14159265358979323846 * uniformOf(rng);
            const Vec3 cameraNormal{radius * std::cos(phi), radius * std::sin(phi), z};
            const Vec3 worldNormal =
                multiplyTranspose(rig.worldToCamera[v], cameraNormal);
            double shade = 1.0;
            switch (kind) {
            case LightingKind::worldTwo:
                shade = 0.30 + 0.62 * std::max(0.0, arcmesh::dot(worldNormal, worldLight1)) +
                        0.24 * std::max(0.0, arcmesh::dot(worldNormal, worldLight2));
                break;
            case LightingKind::cameraKey:
                shade = 0.34 + 0.72 * std::max(0.0, arcmesh::dot(cameraNormal, cameraLight));
                break;
            case LightingKind::headlight:
                shade = 0.30 + 0.70 * std::max(0.0, -cameraNormal.z);
                break;
            case LightingKind::uniform:
                shade = 0.42 + 0.02 * std::max(0.0, arcmesh::dot(worldNormal, worldLight1));
                break;
            case LightingKind::worldOneClean:
                shade = 0.90 + 0.10 * std::max(0.0, arcmesh::dot(worldNormal, worldLight1));
                break;
            case LightingKind::worldOneStrong:
                shade = 0.28 + 0.82 * std::max(0.0, arcmesh::dot(worldNormal, worldLight1));
                break;
            case LightingKind::cleanPhoto:
                shade = 1.0;
                break;
            }
            const double r2 = 0.05 + 1.2 * uniformOf(rng);
            const double falloff = std::max(0.05, 1.0 - scene.vignetteTrue * r2);
            const double base = 0.25 + 0.5 * uniformOf(rng);
            Vec3 albedo;
            for (int c = 0; c < 3; ++c) {
                const double value = albedoLow + (albedoHigh - albedoLow) * base;
                if (c == 0) {
                    albedo.x = value;
                } else if (c == 1) {
                    albedo.y = value;
                } else {
                    albedo.z = value;
                }
            }
            arcmesh::sfm::PixelObservation obs;
            for (int c = 0; c < 3; ++c) {
                const double channelAlbedo = c == 0 ? albedo.x : (c == 1 ? albedo.y : albedo.z);
                const double wb = std::exp(scene.wbTrue[v][static_cast<std::size_t>(c)]);
                obs.rgb[c] = static_cast<float>(std::clamp(
                    channelAlbedo * shade * std::exp(scene.exposureTrue[v]) * falloff * wb, 0.0,
                    0.99));
            }
            obs.normalWorld = worldNormal;
            obs.normalCamera = cameraNormal;
            obs.radialSquared = static_cast<float>(r2);
            obs.ndv = static_cast<float>(std::max(0.0, -cameraNormal.z));
            obs.view = static_cast<std::uint32_t>(v);
            scene.input.pixels.push_back(obs);
            scene.albedoTrue.push_back(albedo);
            ++produced;
        }
    }
    return scene;
}

double evaluatePixelRecovery(const PixelScene& scene, const AlbedoRecoveryResult& result,
                             double* rawMaeOut = nullptr, double* meanRatioOut = nullptr)
{
    const std::size_t V = scene.input.views;
    double recoveredSum = 0.0, rawSum = 0.0, ratioSum = 0.0;
    std::size_t count = 0, ratioCount = 0;
    for (std::size_t i = 0; i < scene.input.pixels.size(); ++i) {
        const auto& obs = scene.input.pixels[i];
        const Vec3 truth = scene.albedoTrue[i];
        const std::size_t v = obs.view;
        const double logfall = std::log(std::clamp(1.0 - result.vignette * obs.radialSquared, 0.05, 2.0));
        const double logShade = arcmesh::sfm::evaluateLogShading(result, v, obs.normalWorld,
                                                                 obs.normalCamera, obs.ndv);
        const double truthChannel[3] = {truth.x, truth.y, truth.z};
        double recovered[3], raw[3];
        for (int c = 0; c < 3; ++c) {
            recovered[c] = std::clamp(
                static_cast<double>(obs.rgb[c]) *
                    std::exp(-result.chromaLogGain[v][static_cast<std::size_t>(c)] -
                             result.exposureLog[v] - logfall - logShade) *
                    result.globalGain,
                0.0, 1.0);
            raw[c] = std::clamp(static_cast<double>(obs.rgb[c]), 0.0, 1.0);
            recoveredSum += std::fabs(srgbEncode(recovered[c]) - srgbEncode(truthChannel[c]));
            rawSum += std::fabs(srgbEncode(raw[c]) - srgbEncode(truthChannel[c]));
            ++count;
        }
        const double truthLum =
            0.2126 * truth.x + 0.7152 * truth.y + 0.0722 * truth.z;
        const double gotLum = 0.2126 * recovered[0] + 0.7152 * recovered[1] + 0.0722 * recovered[2];
        if (truthLum > 1e-5) {
            ratioSum += gotLum / truthLum;
            ++ratioCount;
        }
    }
    const double denom = static_cast<double>(std::max<std::size_t>(count, 1));
    if (rawMaeOut != nullptr) {
        *rawMaeOut = rawSum / denom;
    }
    if (meanRatioOut != nullptr) {
        *meanRatioOut = ratioCount > 0 ? ratioSum / static_cast<double>(ratioCount) : 0.0;
    }
    return recoveredSum / denom;
}

void testPixelWorldRecoveryAcrossAlbedo()
{
    for (const auto& range : {std::array<double, 2>{0.05, 0.90}, std::array<double, 2>{0.03, 0.42},
                              std::array<double, 2>{0.45, 0.98}}) {
        const PixelScene scene = makePixelScene(LightingKind::worldTwo, range[0], range[1]);
        const arcmesh::sfm::PixelRecoveryResult fit = arcmesh::sfm::fitPixelWorldRecovery(scene.input);
        expect(fit.accepted && fit.result.applied, "pixel world fit accepts strong studio shading");
        expect(fit.result.model == AlbedoShadingModel::worldTwoLights ||
                   fit.result.model == AlbedoShadingModel::worldOneLight,
               "pixel world fit selects a world lighting model");
        expect(fit.world2Reduction > 0.40, "strong studio shading explains a large residual fraction");
        expect(fit.result.contrast > 0.55 && fit.result.contrast < 0.90,
               "pixel world contrast is in the physical range");
        expect(std::fabs(fit.result.vignette - scene.vignetteTrue) < 0.08,
               "pixel world fit recovers the radial vignette");
        double rawMae = 0.0, meanRatio = 0.0;
        const double mae = evaluatePixelRecovery(scene, fit.result, &rawMae, &meanRatio);
        expect(mae < 0.055, "pixel world albedo error is small across dark/mid/bright textures");
        expect(rawMae > mae * 2.0, "pixel world fit clearly improves on raw pixel colours");
        expect(meanRatio > 0.72 && meanRatio < 1.25,
               "pixel world scale adapts across dark and bright albedo");
        // Determinism and pixel-order invariance.
        const arcmesh::sfm::PixelRecoveryResult repeat =
            arcmesh::sfm::fitPixelWorldRecovery(scene.input);
        expect(repeat.result.exposureLog == fit.result.exposureLog &&
                   repeat.result.chromaLogGain == fit.result.chromaLogGain &&
                   repeat.result.contrast == fit.result.contrast,
               "repeat pixel world fit is bit-identical");
        arcmesh::sfm::PixelRecoveryInput reversed = scene.input;
        std::reverse(reversed.pixels.begin(), reversed.pixels.end());
        const arcmesh::sfm::PixelRecoveryResult flipped =
            arcmesh::sfm::fitPixelWorldRecovery(reversed);
        expect(flipped.accepted, "pixel order does not change acceptance");
        expect(std::fabs(flipped.result.contrast - fit.result.contrast) < 1e-5,
               "pixel order does not change fitted contrast");
        expect(std::fabs(flipped.result.vignette - fit.result.vignette) < 1e-5,
               "pixel order does not change fitted vignette");
    }
    const PixelScene singleScene = makePixelScene(LightingKind::worldOneStrong, 0.10, 0.90);
    const arcmesh::sfm::PixelRecoveryResult single =
        arcmesh::sfm::fitPixelWorldRecovery(singleScene.input);
    expect(single.accepted && single.result.applied, "strong single-light shading is accepted");
    expect(single.result.model == AlbedoShadingModel::worldOneLight,
           "single world-fixed light is classified as one-light shading");
    double rawMae = 0.0, meanRatio = 0.0;
    const double singleMae = evaluatePixelRecovery(singleScene, single.result, &rawMae, &meanRatio);
    expect(singleMae < 0.055, "single-light pixel recovery gives faithful albedo");
    expect(rawMae > singleMae * 2.0, "single-light pixel recovery improves on raw pixels");
}

void testPixelWorldRejectsNonWorldOrWeakLighting()
{
    for (const LightingKind kind : {LightingKind::uniform, LightingKind::worldOneClean}) {
        const PixelScene scene = makePixelScene(kind, 0.08, 0.90);
        const arcmesh::sfm::PixelRecoveryResult fit = arcmesh::sfm::fitPixelWorldRecovery(scene.input);
        expect(!fit.accepted && !fit.result.applied,
               "weak or constant lighting is refused by pixel photometric recovery");
        expect(!fit.reason.empty(), "pixel photometric rejection carries a measured reason");
        expect(fit.world2Reduction < 0.20 && fit.cameraReduction < 0.20 &&
                   fit.headlightReduction < 0.20,
               "weak lighting does not explain enough residual variance for any model");
    }
    {
        const PixelScene scene = makePixelScene(LightingKind::cameraKey, 0.08, 0.90);
        const arcmesh::sfm::PixelRecoveryResult fit = arcmesh::sfm::fitPixelWorldRecovery(scene.input);
        expect(fit.accepted && fit.result.applied,
               "strong camera-relative shading is recovered by its own family");
        expect(fit.result.model == AlbedoShadingModel::cameraRelative ||
                   fit.result.model == AlbedoShadingModel::headlight,
               "camera-relative shading is not misclassified as a world-fixed model");
        expect(fit.world1ResidualVariance > fit.cameraResidualVariance ||
                   fit.world1ResidualVariance > fit.headlightResidualVariance,
               "view-varying shading fits better than a world-fixed model");
        const double mae = evaluatePixelRecovery(scene, fit.result);
        expect(mae < 0.06, "camera-relative pixel recovery gives faithful albedo");
    }
    arcmesh::sfm::PixelRecoveryInput empty;
    const arcmesh::sfm::PixelRecoveryResult refused =
        arcmesh::sfm::fitPixelWorldRecovery(empty);
    expect(!refused.accepted && !refused.result.applied && !refused.reason.empty(),
           "empty pixel input is refused");
}

} // namespace

int main()
{
    testWorldTwoLightsAndVariedAlbedo();
    testCameraRelativeRecoveryAndSpeclessContrast();
    testHeadlightRecovery();
    testConstantLightingFallbackAndCleanControl();
    testDeterminismAndViewOrderInvariance();
    testInsufficientInputRefuses();
    testPixelWorldRecoveryAcrossAlbedo();
    testPixelWorldRejectsNonWorldOrWeakLighting();
    if (failures == 0) {
        std::cout << "albedo_recovery tests passed\n";
        return 0;
    }
    std::cerr << failures << " albedo_recovery test assertion(s) failed\n";
    return 1;
}
