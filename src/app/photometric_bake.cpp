#include "app/photometric_bake.h"

#include "geometry/camera.h"
#include "geometry/math.h"
#include "geometry/raster.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh::app {
namespace {

constexpr std::size_t kSurfaceSampleTarget = 4000;
constexpr double kMinimumIncidence = 0.08;
// The photometric model is smooth; fitting it on a low-passed copy of each
// view makes the cross-view consistency tests insensitive to sub-texel
// registration residual while the final correction still uses every sharp
// original pixel.
constexpr double kObservationBlurSigma = 0.0;
constexpr double kOcclusionMarginRelative = 0.02;
constexpr double kOcclusionMarginPixels = 1.5;
constexpr double kSampleEdgeEpsilon = 1e-4;

struct ViewGeometry {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<float> depth;
    std::vector<Vec3> normalCamera;
    std::vector<std::uint8_t> covered;
};

[[nodiscard]] std::vector<float> blurLinearImage(const std::vector<float>& rgb,
                                                std::uint32_t width, std::uint32_t height,
                                                double sigma)
{
    if (width == 0 || height == 0 || rgb.size() != static_cast<std::size_t>(width) * height * 3 ||
        !(sigma > 0.1)) {
        return rgb;
    }
    const int radius = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<double> kernel(static_cast<std::size_t>(2 * radius + 1), 0.0);
    double sum = 0.0;
    for (int offset = -radius; offset <= radius; ++offset) {
        const double value = std::exp(-0.5 * static_cast<double>(offset * offset) / (sigma * sigma));
        kernel[static_cast<std::size_t>(offset + radius)] = value;
        sum += value;
    }
    for (double& value : kernel) {
        value /= sum;
    }
    std::vector<float> horizontal(rgb.size(), 0.0f);
    std::vector<float> result(rgb.size(), 0.0f);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            for (int c = 0; c < 3; ++c) {
                double total = 0.0;
                for (int offset = -radius; offset <= radius; ++offset) {
                    const int xx = std::clamp(static_cast<int>(x) + offset, 0,
                                              static_cast<int>(width) - 1);
                    total += kernel[static_cast<std::size_t>(offset + radius)] *
                             static_cast<double>(
                                 rgb[(static_cast<std::size_t>(y) * width +
                                      static_cast<std::size_t>(xx)) * 3 + c]);
                }
                horizontal[(static_cast<std::size_t>(y) * width + x) * 3 + c] =
                    static_cast<float>(total);
            }
        }
    }
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            for (int c = 0; c < 3; ++c) {
                double total = 0.0;
                for (int offset = -radius; offset <= radius; ++offset) {
                    const int yy = std::clamp(static_cast<int>(y) + offset, 0,
                                              static_cast<int>(height) - 1);
                    total += kernel[static_cast<std::size_t>(offset + radius)] *
                             static_cast<double>(
                                 horizontal[(static_cast<std::size_t>(yy) * width + x) * 3 + c]);
                }
                result[(static_cast<std::size_t>(y) * width + x) * 3 + c] =
                    static_cast<float>(total);
            }
        }
    }
    return result;
}

[[nodiscard]] bool sampleBilinear(const std::vector<float>& rgb, std::uint32_t width,
                                  std::uint32_t height, double u, double v, Vec3& colour)
{
    if (width == 0 || height == 0 || rgb.size() != static_cast<std::size_t>(width) * height * 3 ||
        !std::isfinite(u) || !std::isfinite(v)) {
        return false;
    }
    const double maxX = static_cast<double>(width) - 1.0;
    const double maxY = static_cast<double>(height) - 1.0;
    if (u < -kSampleEdgeEpsilon || v < -kSampleEdgeEpsilon || u > maxX + kSampleEdgeEpsilon ||
        v > maxY + kSampleEdgeEpsilon) {
        return false;
    }
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const auto x0 = static_cast<std::uint32_t>(std::floor(u));
    const auto y0 = static_cast<std::uint32_t>(std::floor(v));
    const auto x1 = std::min(x0 + 1, width - 1);
    const auto y1 = std::min(y0 + 1, height - 1);
    const double fx = u - static_cast<double>(x0);
    const double fy = v - static_cast<double>(y0);
    const auto at = [&rgb, width](std::uint32_t x, std::uint32_t y, int c) {
        return static_cast<double>(rgb[(static_cast<std::size_t>(y) * width + x) * 3 +
                                      static_cast<std::size_t>(c)]);
    };
    double values[3];
    for (int c = 0; c < 3; ++c) {
        const double top = at(x0, y0, c) * (1.0 - fx) + at(x1, y0, c) * fx;
        const double bottom = at(x0, y1, c) * (1.0 - fx) + at(x1, y1, c) * fx;
        values[c] = top * (1.0 - fy) + bottom * fy;
        if (!std::isfinite(values[c])) {
            return false;
        }
    }
    colour = {values[0], values[1], values[2]};
    return true;
}

[[nodiscard]] bool farthestValidDepth(const ViewGeometry& geometry, double u, double v,
                                      double radius, double& depth)
{
    const double maxX = static_cast<double>(geometry.width) - 1.0;
    const double maxY = static_cast<double>(geometry.height) - 1.0;
    if (!std::isfinite(u) || !std::isfinite(v) || u < -kSampleEdgeEpsilon ||
        v < -kSampleEdgeEpsilon || u > maxX + kSampleEdgeEpsilon ||
        v > maxY + kSampleEdgeEpsilon) {
        return false;
    }
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const auto lowX = std::max<std::int64_t>(
        static_cast<std::int64_t>(std::ceil(u - radius)), 0);
    const auto highX = std::min<std::int64_t>(
        static_cast<std::int64_t>(std::floor(u + radius)),
        static_cast<std::int64_t>(geometry.width) - 1);
    const auto lowY = std::max<std::int64_t>(
        static_cast<std::int64_t>(std::ceil(v - radius)), 0);
    const auto highY = std::min<std::int64_t>(
        static_cast<std::int64_t>(std::floor(v + radius)),
        static_cast<std::int64_t>(geometry.height) - 1);
    bool known = false;
    double farthest = 0.0;
    for (std::int64_t y = lowY; y <= highY; ++y) {
        for (std::int64_t x = lowX; x <= highX; ++x) {
            const double dx = static_cast<double>(x) - u;
            const double dy = static_cast<double>(y) - v;
            if (dx * dx + dy * dy > radius * radius) {
                continue;
            }
            const std::size_t index =
                static_cast<std::size_t>(y) * geometry.width + static_cast<std::size_t>(x);
            if (geometry.covered[index] == 0 || !(geometry.depth[index] > 0.0f)) {
                continue;
            }
            const double value = static_cast<double>(geometry.depth[index]);
            if (!known || value > farthest) {
                farthest = value;
                known = true;
            }
        }
    }
    depth = farthest;
    return known;
}

[[nodiscard]] double radialSquared(double u, double v, double width, double height)
{
    const double hx = 0.5 * width;
    const double hy = 0.5 * height;
    const double nx = (u - hx) / std::max(hx, 1e-9);
    const double ny = (v - hy) / std::max(hy, 1e-9);
    return nx * nx + ny * ny;
}

struct SurfaceSample {
    Vec3 position{};
    Vec3 normal{};
};

[[nodiscard]] std::vector<SurfaceSample> sampleSurface(const arcmesh::Mesh& mesh,
                                                       std::size_t target)
{
    std::vector<SurfaceSample> samples;
    if (mesh.vertices.empty() || mesh.triangles.empty()) {
        return samples;
    }
    std::vector<double> cumulative;
    cumulative.reserve(mesh.triangles.size());
    double total = 0.0;
    for (const auto& triangle : mesh.triangles) {
        const auto& a = mesh.vertices[triangle[0]];
        const auto& b = mesh.vertices[triangle[1]];
        const auto& c = mesh.vertices[triangle[2]];
        const Vec3 areaVector = cross(b.position - a.position, c.position - a.position);
        double area = 0.5 * norm(areaVector);
        if (!std::isfinite(area) || area < 0.0) {
            area = 0.0;
        }
        total += area;
        cumulative.push_back(total);
    }
    if (!(total > 0.0)) {
        return samples;
    }
    std::mt19937_64 rng(0x5EED1234ULL);
    const auto uniform = [&rng]() {
        return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
    };
    samples.reserve(target);
    for (std::size_t index = 0; index < target; ++index) {
        const double pick = uniform() * total;
        const auto it = std::upper_bound(cumulative.begin(), cumulative.end(), pick);
        const std::size_t triangleIndex = static_cast<std::size_t>(
            std::min<std::ptrdiff_t>(it - cumulative.begin(),
                                     static_cast<std::ptrdiff_t>(mesh.triangles.size()) - 1));
        const auto& triangle = mesh.triangles[triangleIndex];
        const auto& a = mesh.vertices[triangle[0]];
        const auto& b = mesh.vertices[triangle[1]];
        const auto& c = mesh.vertices[triangle[2]];
        const double r1 = uniform();
        const double r2 = uniform();
        const double sr = std::sqrt(r1);
        const double w0 = 1.0 - sr;
        const double w1 = sr * (1.0 - r2);
        const double w2 = sr * r2;
        SurfaceSample sample;
        sample.position = a.position * w0 + b.position * w1 + c.position * w2;
        Vec3 normal = a.normal * w0 + b.normal * w1 + c.normal * w2;
        double length = norm(normal);
        if (!(length > 1e-12) || !std::isfinite(length)) {
            normal = cross(b.position - a.position, c.position - a.position);
            length = norm(normal);
            if (!(length > 1e-12) || !std::isfinite(length)) {
                continue;
            }
        }
        sample.normal = normal / length;
        if (!std::isfinite(sample.position.x) || !std::isfinite(sample.position.y) ||
            !std::isfinite(sample.position.z)) {
            continue;
        }
        samples.push_back(sample);
    }
    return samples;
}

[[nodiscard]] std::string jsonQuoted(const std::string& text)
{
    std::string out;
    out.reserve(text.size() + 2);
    out.push_back('"');
    for (const char ch : text) {
        if (ch == '"' || static_cast<int>(ch) == 92) {
            out.push_back(static_cast<char>(92));
        }
        if (static_cast<unsigned char>(ch) >= 0x20) {
            out.push_back(ch);
        }
    }
    out.push_back('"');
    return out;
}

void appendNumber(std::ostringstream& out, double value)
{
    if (std::isfinite(value)) {
        out << value;
    } else {
        out << "null";
    }
}

void appendArray(std::ostringstream& out, const std::vector<double>& values)
{
    out << '[';
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        appendNumber(out, values[index]);
    }
    out << ']';
}

} // namespace

std::string PhotometricBakeReport::toJson() const
{
    std::ostringstream out;
    out << std::setprecision(12);
    out << "{\"schema_version\":1,\"stage\":\"bake\",\"policy\":\"albedo-recovery-v2\","
        << "\"applied\":" << (recovery.applied ? "true" : "false") << ",\"reason\":"
        << jsonQuoted(recovery.reason) << ",\"model\":" << jsonQuoted(recovery.modelName)
        << ",\"shading\":{\"ambient\":";
    appendNumber(out, recovery.ambient);
    out << ",\"intensity1\":";
    appendNumber(out, recovery.intensity1);
    out << ",\"intensity2\":";
    appendNumber(out, recovery.intensity2);
    out << ",\"light_direction1\":[";
    appendNumber(out, recovery.lightDirection1.x);
    out << ',';
    appendNumber(out, recovery.lightDirection1.y);
    out << ',';
    appendNumber(out, recovery.lightDirection1.z);
    out << "],\"light_direction2\":[";
    appendNumber(out, recovery.lightDirection2.x);
    out << ',';
    appendNumber(out, recovery.lightDirection2.y);
    out << ',';
    appendNumber(out, recovery.lightDirection2.z);
    out << "],\"contrast\":";
    appendNumber(out, recovery.contrast);
    out << ",\"vignette\":";
    appendNumber(out, recovery.vignette);
    out << ",\"global_gain\":";
    appendNumber(out, recovery.globalGain);
    out << ",\"fallback_mean_luminance\":";
    appendNumber(out, recovery.fallbackMeanLuminance);
    out << "},\"components\":{\"contrast\":[";
    for (std::size_t index = 0; index < recovery.componentContrast.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        appendNumber(out, recovery.componentContrast[index]);
    }
    out << "],\"residual_rms\":[";
    for (std::size_t index = 0; index < recovery.componentResidualRms.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        appendNumber(out, recovery.componentResidualRms[index]);
    }
    out << "],\"world_two_light_share\":[";
    appendNumber(out, recovery.worldTwoLightShare[0]);
    out << ',';
    appendNumber(out, recovery.worldTwoLightShare[1]);
    out << "]},\"views\":{\"count\":" << recovery.views << ",\"exposure_log\":";
    appendArray(out, recovery.exposureLog);
    out << ",\"chroma_log_gain\":[";
    for (std::size_t v = 0; v < recovery.chromaLogGain.size(); ++v) {
        if (v != 0) {
            out << ',';
        }
        out << '[';
        for (int c = 0; c < 3; ++c) {
            if (c != 0) {
                out << ',';
            }
            appendNumber(out, recovery.chromaLogGain[v][static_cast<std::size_t>(c)]);
        }
        out << ']';
    }
    out << "]},\"samples\":{\"surface_samples\":" << recovery.samples
        << ",\"samples_with_observations\":" << recovery.samplesWithObservations
        << ",\"valid_observations\":" << recovery.validObservations
        << ",\"total_observations\":" << recovery.totalObservations << "},\"pixel_world_fit\":{"
        << "\"accepted\":" << (pixelWorld.accepted ? "true" : "false") << ",\"reason\":"
        << jsonQuoted(pixelWorld.reason) << ",\"baseline_residual_variance\":";
    appendNumber(out, pixelWorld.baselineResidualVariance);
    out << ",\"world1_contrast\":";
    appendNumber(out, pixelWorld.world1Contrast);
    out << ",\"world2_contrast\":";
    appendNumber(out, pixelWorld.world2Contrast);
    out << ",\"world1_residual_variance\":";
    appendNumber(out, pixelWorld.world1ResidualVariance);
    out << ",\"world2_residual_variance\":";
    appendNumber(out, pixelWorld.world2ResidualVariance);
    out << ",\"world1_reduction\":";
    appendNumber(out, pixelWorld.world1Reduction);
    out << ",\"world2_reduction\":";
    appendNumber(out, pixelWorld.world2Reduction);
    out << ",\"world1_residual_rms\":";
    appendNumber(out, pixelWorld.world1ResidualRms);
    out << ",\"world2_residual_rms\":";
    appendNumber(out, pixelWorld.world2ResidualRms);
    out << ",\"camera_contrast\":";
    appendNumber(out, pixelWorld.cameraContrast);
    out << ",\"camera_residual_variance\":";
    appendNumber(out, pixelWorld.cameraResidualVariance);
    out << ",\"camera_reduction\":";
    appendNumber(out, pixelWorld.cameraReduction);
    out << ",\"camera_residual_rms\":";
    appendNumber(out, pixelWorld.cameraResidualRms);
    out << ",\"headlight_contrast\":";
    appendNumber(out, pixelWorld.headlightContrast);
    out << ",\"headlight_residual_variance\":";
    appendNumber(out, pixelWorld.headlightResidualVariance);
    out << ",\"headlight_reduction\":";
    appendNumber(out, pixelWorld.headlightReduction);
    out << ",\"headlight_residual_rms\":";
    appendNumber(out, pixelWorld.headlightResidualRms);
    out << ",\"world_two_light_share\":[";
    appendNumber(out, pixelWorld.worldTwoLightShare[0]);
    out << ',';
    appendNumber(out, pixelWorld.worldTwoLightShare[1]);
    out << "]},\"pixels\":{"
        << "\"corrected\":" << correctedPixels << ",\"zeroed\":" << zeroedPixels
        << ",\"total\":" << totalPixels << "},\"seconds\":" << seconds << "}\n";
    return out.str();
}

PhotometricBakeReport applyPhotometricAlbedoRecovery(const arcmesh::Mesh& mesh,
                                                     std::vector<surface::View>& views,
                                                     const arcmesh::sfm::AlbedoRecoveryOptions& options)
{
    const auto start = std::chrono::steady_clock::now();
    PhotometricBakeReport report;
    const std::size_t viewCount = views.size();
    report.totalPixels = 0;
    if (viewCount == 0) {
        report.recovery.applied = false;
        report.recovery.reason = "no views supplied; albedo recovery skipped";
        return report;
    }
    std::vector<ViewGeometry> geometry(viewCount);
    for (std::size_t v = 0; v < viewCount; ++v) {
        const surface::View& view = views[v];
        const arcmesh::Camera& camera = view.camera;
        ViewGeometry& map = geometry[v];
        map.width = camera.width;
        map.height = camera.height;
        const std::size_t pixelCount = static_cast<std::size_t>(camera.width) * camera.height;
        map.depth.assign(pixelCount, 0.0f);
        map.normalCamera.assign(pixelCount, Vec3{});
        map.covered.assign(pixelCount, 0);
        if (pixelCount == 0 || view.rgb.size() != pixelCount * 3) {
            continue;
        }
        const arcmesh::RenderedView rendered = arcmesh::renderSurfaceNormals(mesh, camera);
        if (rendered.width != camera.width || rendered.height != camera.height) {
            continue;
        }
        for (std::size_t pixel = 0; pixel < pixelCount; ++pixel) {
            if (rendered.coverage[pixel] == 0 || !(rendered.depth[pixel] > 0.0f) ||
                !std::isfinite(rendered.depth[pixel])) {
                continue;
            }
            Vec3 normal{rendered.rgb[pixel * 3 + 0], rendered.rgb[pixel * 3 + 1],
                        rendered.rgb[pixel * 3 + 2]};
            const double length = norm(normal);
            if (!(length > 0.5) || !std::isfinite(length) || normal.z > 1e-6) {
                continue;
            }
            normal = normal / length;
            map.depth[pixel] = rendered.depth[pixel];
            map.normalCamera[pixel] = normal;
            map.covered[pixel] = 1;
        }
    }
    const std::vector<SurfaceSample> samples = sampleSurface(mesh, kSurfaceSampleTarget);
    report.surfaceSamples = samples.size();
    if (samples.size() < 16 || viewCount < 3) {
        report.recovery.applied = false;
        report.recovery.reason = "too few surface samples or views; albedo recovery skipped";
        return report;
    }
    arcmesh::sfm::AlbedoRecoveryInput input;
    input.views = viewCount;
    input.samples = samples.size();
    input.worldToCamera.resize(viewCount);
    input.sampleNormals.resize(samples.size());
    input.observations.assign(samples.size() * viewCount, arcmesh::sfm::AlbedoObservation{});
    for (std::size_t v = 0; v < viewCount; ++v) {
        const auto& rotation = views[v].camera.worldToCamera.rotation;
        for (std::size_t k = 0; k < 9; ++k) {
            input.worldToCamera[v][k] = rotation.m[k];
        }
    }
    for (std::size_t s = 0; s < samples.size(); ++s) {
        input.sampleNormals[s] = samples[s].normal;
    }
    // Low-passed observation copies (edge-clamped Gaussian) used only for the
    // photometric fit; the sharp view pixels remain the texture source.
    std::vector<std::vector<float>> blurredObservations(viewCount);
    for (std::size_t v = 0; v < viewCount; ++v) {
        blurredObservations[v] = blurLinearImage(views[v].rgb, views[v].camera.width,
                                                 views[v].camera.height, kObservationBlurSigma);
    }
    for (std::size_t v = 0; v < viewCount; ++v) {
        const surface::View& view = views[v];
        const arcmesh::Camera& camera = view.camera;
        const ViewGeometry& map = geometry[v];
        const Vec3 eye = camera.worldToCamera.center();
        const std::uint32_t width = camera.width;
        const std::uint32_t height = camera.height;
        if (width == 0 || height == 0 || map.width != width || map.height != height) {
            continue;
        }
        for (std::size_t s = 0; s < samples.size(); ++s) {
            const SurfaceSample& sample = samples[s];
            const arcmesh::ProjectedPoint projected =
                arcmesh::project(camera, sample.position);
            if (!projected.valid || !(projected.depth > 0.0) ||
                !arcmesh::inImage(camera, projected.u, projected.v)) {
                continue;
            }
            Vec3 toCamera = eye - sample.position;
            const double distance = norm(toCamera);
            if (!(distance > 1e-9)) {
                continue;
            }
            toCamera = toCamera / distance;
            const double facing = dot(sample.normal, toCamera);
            if (!(facing > kMinimumIncidence)) {
                continue;
            }
            double mapDepth = 0.0;
            if (farthestValidDepth(map, projected.u, projected.v, kOcclusionMarginPixels,
                                   mapDepth)) {
                if (projected.depth > mapDepth * (1.0 + kOcclusionMarginRelative)) {
                    continue;
                }
            }
            Vec3 colour;
            if (!sampleBilinear(blurredObservations[v], width, height, projected.u,
                                projected.v, colour)) {
                continue;
            }
            arcmesh::sfm::AlbedoObservation& obs =
                input.observations[s * viewCount + v];
            obs.rgb[0] = static_cast<float>(colour.x);
            obs.rgb[1] = static_cast<float>(colour.y);
            obs.rgb[2] = static_cast<float>(colour.z);
            obs.radialSquared = static_cast<float>(
                radialSquared(projected.u, projected.v, static_cast<double>(width),
                              static_cast<double>(height)));
            obs.ndv = static_cast<float>(std::max(0.0, facing));
            obs.valid = true;
        }
    }
    arcmesh::sfm::AlbedoRecoveryOptions fitOptions = options;
    // The sample-correspondence model is intentionally kept on its constant-
    // illumination fallback here: with real camera/mesh residual the discrete
    // lighting family fits are not reliable enough to scale albedo, while the
    // fallback's per-view exposure/WB/vignette recovery and global mean
    // convention are stable. Strong world-fixed studio shading is instead
    // recognised by the dense-pixel regression below.
    fitOptions.worldContrastMin = 1e9;
    fitOptions.viewContrastMin = 1e9;
    report.recovery = arcmesh::sfm::fitAlbedoRecovery(input, fitOptions);
    const std::vector<std::array<double, 3>> sampleChromaGain = report.recovery.chromaLogGain;

    // Dense-pixel world-fixed shading fit (strong studio lighting only).
    {
        arcmesh::sfm::PixelRecoveryInput pixelInput;
        pixelInput.views = viewCount;
        pixelInput.worldToCamera = input.worldToCamera;
        const std::size_t erosion = 4;
        for (std::size_t v = 0; v < viewCount; ++v) {
            const surface::View& view = views[v];
            const arcmesh::Camera& camera = view.camera;
            const ViewGeometry& map = geometry[v];
            const std::uint32_t width = camera.width;
            const std::uint32_t height = camera.height;
            if (width == 0 || height == 0 || map.width != width || map.height != height ||
                view.rgb.size() != static_cast<std::size_t>(width) * height * 3) {
                continue;
            }
            std::vector<std::uint8_t> mask = map.covered;
            for (std::size_t step = 0; step < erosion; ++step) {
                std::vector<std::uint8_t> next = mask;
                for (std::uint32_t y = 1; y + 1 < height; ++y) {
                    for (std::uint32_t x = 1; x + 1 < width; ++x) {
                        const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
                        std::uint8_t keep = mask[pixel];
                        for (int dy = -1; dy <= 1 && keep != 0; ++dy) {
                            for (int dx = -1; dx <= 1; ++dx) {
                                const std::size_t neighbour =
                                    static_cast<std::size_t>(y + dy) * width +
                                    static_cast<std::size_t>(x + dx);
                                if (mask[neighbour] == 0) {
                                    keep = 0;
                                    break;
                                }
                            }
                        }
                        next[pixel] = keep;
                    }
                    next[static_cast<std::size_t>(y) * width] = 0;
                    next[static_cast<std::size_t>(y) * width + width - 1] = 0;
                }
                for (std::uint32_t x = 0; x < width; ++x) {
                    next[x] = 0;
                    next[static_cast<std::size_t>(height - 1) * width + x] = 0;
                }
                mask.swap(next);
            }
            const auto& rotation = camera.worldToCamera.rotation;
            const Vec3 eye = camera.worldToCamera.center();
            for (std::uint32_t y = 0; y < height; ++y) {
                for (std::uint32_t x = 0; x < width; ++x) {
                    const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
                    if (mask[pixel] == 0) {
                        continue;
                    }
                    arcmesh::sfm::PixelObservation obs;
                    obs.rgb[0] = view.rgb[pixel * 3 + 0];
                    obs.rgb[1] = view.rgb[pixel * 3 + 1];
                    obs.rgb[2] = view.rgb[pixel * 3 + 2];
                    const Vec3 cn = map.normalCamera[pixel];
                    obs.normalCamera = cn;
                    obs.normalWorld = {
                        rotation.m[0] * cn.x + rotation.m[3] * cn.y + rotation.m[6] * cn.z,
                        rotation.m[1] * cn.x + rotation.m[4] * cn.y + rotation.m[7] * cn.z,
                        rotation.m[2] * cn.x + rotation.m[5] * cn.y + rotation.m[8] * cn.z};
                    obs.radialSquared = static_cast<float>(
                        radialSquared(x, y, static_cast<double>(width), static_cast<double>(height)));
                    const arcmesh::UnprojectedPoint unprojected =
                        arcmesh::unproject(camera, static_cast<double>(x), static_cast<double>(y),
                                           static_cast<double>(map.depth[pixel]));
                    if (unprojected.valid) {
                        const Vec3 toEye = eye - unprojected.world;
                        const double length = norm(toEye);
                        if (length > 1e-12) {
                            obs.ndv = static_cast<float>(
                                std::max(0.0, dot(obs.normalWorld, toEye / length)));
                        }
                    }
                    obs.view = static_cast<std::uint32_t>(v);
                    pixelInput.pixels.push_back(obs);
                }
            }
        }
        report.pixelWorld = arcmesh::sfm::fitPixelWorldRecovery(pixelInput);
        if (report.pixelWorld.accepted) {
            report.recovery = report.pixelWorld.result;
            // White balance is better constrained by corresponding surface samples
            // than by per-view median chromaticity of different visible patches.
            if (report.recovery.model == arcmesh::sfm::AlbedoShadingModel::cameraRelative &&
                sampleChromaGain.size() == report.recovery.chromaLogGain.size()) {
                report.recovery.chromaLogGain = sampleChromaGain;
            }
        }
    }
    if (!report.recovery.applied) {
        report.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return report;
    }
    const auto& recovery = report.recovery;
    for (std::size_t v = 0; v < viewCount; ++v) {
        surface::View& view = views[v];
        const arcmesh::Camera& camera = view.camera;
        const ViewGeometry& map = geometry[v];
        const std::uint32_t width = camera.width;
        const std::uint32_t height = camera.height;
        if (width == 0 || height == 0 || view.rgb.size() != static_cast<std::size_t>(width) * height * 3 ||
            map.width != width || map.height != height) {
            continue;
        }
        const Vec3 eye = camera.worldToCamera.center();
        const auto& rotation = camera.worldToCamera.rotation;
        // World normal = R^T * camera normal (R is row-major world-to-camera).
        const auto transposeMultiply = [&rotation](const Vec3& value) {
            return Vec3{rotation.m[0] * value.x + rotation.m[3] * value.y + rotation.m[6] * value.z,
                        rotation.m[1] * value.x + rotation.m[4] * value.y + rotation.m[7] * value.z,
                        rotation.m[2] * value.x + rotation.m[5] * value.y + rotation.m[8] * value.z};
        };
        for (std::uint32_t y = 0; y < height; ++y) {
            for (std::uint32_t x = 0; x < width; ++x) {
                const std::size_t pixel = static_cast<std::size_t>(y) * width + x;
                float* rgb = view.rgb.data() + pixel * 3;
                if (map.covered[pixel] == 0) {
                    rgb[0] = rgb[1] = rgb[2] = 0.0f;
                    ++report.zeroedPixels;
                    continue;
                }
                const Vec3 cameraNormal = map.normalCamera[pixel];
                const Vec3 worldNormal = transposeMultiply(cameraNormal);
                const double depth = static_cast<double>(map.depth[pixel]);
                const arcmesh::UnprojectedPoint unprojected =
                    arcmesh::unproject(camera, static_cast<double>(x), static_cast<double>(y), depth);
                if (!unprojected.valid) {
                    rgb[0] = rgb[1] = rgb[2] = 0.0f;
                    ++report.zeroedPixels;
                    continue;
                }
                Vec3 viewDirection = eye - unprojected.world;
                const double viewLength = norm(viewDirection);
                if (!(viewLength > 1e-12)) {
                    rgb[0] = rgb[1] = rgb[2] = 0.0f;
                    ++report.zeroedPixels;
                    continue;
                }
                viewDirection = viewDirection / viewLength;
                const double ndv = std::max(0.0, dot(worldNormal, viewDirection));
                const double logShade = arcmesh::sfm::evaluateLogShading(
                    recovery, v, worldNormal, cameraNormal, ndv);
                const double r2 = radialSquared(static_cast<double>(x), static_cast<double>(y),
                                                static_cast<double>(width),
                                                static_cast<double>(height));
                const double logfall =
                    std::log(std::clamp(1.0 - recovery.vignette * r2, 0.05, 2.0));
                const double base = -recovery.exposureLog[v] - logfall - logShade;
                for (int c = 0; c < 3; ++c) {
                    const double logGain = -recovery.chromaLogGain[v][static_cast<std::size_t>(c)];
                    double value = static_cast<double>(rgb[c]) *
                                   std::exp(logGain + base) * recovery.globalGain;
                    if (!std::isfinite(value)) {
                        value = 0.0;
                    }
                    rgb[c] = static_cast<float>(std::clamp(value, 0.0, 1.0));
                }
                ++report.correctedPixels;
            }
        }
    }
    report.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return report;
}

} // namespace arcmesh::app
