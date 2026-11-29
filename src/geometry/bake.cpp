#include "geometry/bake.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

// Rec. 709 weights applied to linear-light RGB.
constexpr double kLuminanceR = 0.2126;
constexpr double kLuminanceG = 0.7152;
constexpr double kLuminanceB = 0.0722;

// Samples within this many pixels of the inclusive image domain are clamped
// instead of rejected (the rule src/geometry/sweep.cpp uses), so that
// float-vs-double rounding of a projected coordinate cannot flip sample
// validity between the bake and anything that re-samples the same view.
constexpr double kSampleEdgeEpsilon = 1e-4;

// Ray origin offset towards the camera, relative to the sample-to-camera
// distance. The sample sits on its own triangle at t = 0; this only has to be
// larger than the rounding of the barycentric world point.
constexpr double kRayOriginEpsilon = 1e-6;

// Seam gains are clamped: a gain outside this range is a measurement error, not
// a white-balance difference, and applying it would crush or clip the chart.
constexpr double kMinSeamGain = 0.5;
constexpr double kMaxSeamGain = 2.0;

// Seam pairs are compared on log luminance, so a zero channel must not reach
// log(0); this floor is far below any observable linear colour.
constexpr double kMinLogLuminance = 1e-4;

constexpr std::uint32_t kNoChart = std::numeric_limits<std::uint32_t>::max();

[[nodiscard]] double luminance(const Vec3& colour)
{
    return kLuminanceR * colour.x + kLuminanceG * colour.y + kLuminanceB * colour.z;
}

[[nodiscard]] double elapsedSeconds(const std::chrono::steady_clock::time_point& start)
{
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return std::chrono::duration<double>(elapsed).count();
}

void requireBakeableView(const BakeSourceView& view)
{
    requireValidCamera(view.camera);
    if (view.pyramid == nullptr || view.pyramid->levels.empty()) {
        throw std::invalid_argument("Bake view " + std::to_string(view.camera.id) +
                                    " has no image pyramid.");
    }
    // Level zero is the image the depth map and the confidence map are indexed
    // by, so the two must describe the same pixel grid.
    const auto& base = view.pyramid->levels.front().image;
    if (base.width != view.camera.width || base.height != view.camera.height) {
        throw std::invalid_argument("Bake view " + std::to_string(view.camera.id) +
                                    " pyramid base does not match its camera size.");
    }
    if (!(view.exposureScale > 0.0)) {
        throw std::invalid_argument("Bake view " + std::to_string(view.camera.id) +
                                    " has a non-positive exposure scale.");
    }
}

// Bilinear sample of pixel-centre coordinates in a linear-light image. The
// accepted domain is the inclusive centre range [0, width-1] x [0, height-1]
// plus the sweep's edge epsilon, and the coordinate is clamped into that range,
// so the returned value never reads outside the image.
[[nodiscard]] bool sampleBilinear(const LinearImage& image, double u, double v, Vec3& colour)
{
    if (image.width == 0 || image.height == 0 || !std::isfinite(u) || !std::isfinite(v)) {
        return false;
    }
    const double maxX = static_cast<double>(image.width) - 1.0;
    const double maxY = static_cast<double>(image.height) - 1.0;
    if (u < -kSampleEdgeEpsilon || v < -kSampleEdgeEpsilon || u > maxX + kSampleEdgeEpsilon ||
        v > maxY + kSampleEdgeEpsilon) {
        return false;
    }
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const auto x0 = static_cast<std::uint32_t>(std::floor(u));
    const auto y0 = static_cast<std::uint32_t>(std::floor(v));
    const auto x1 = std::min(x0 + 1, image.width - 1);
    const auto y1 = std::min(y0 + 1, image.height - 1);
    const double fx = u - static_cast<double>(x0);
    const double fy = v - static_cast<double>(y0);
    const float* p00 = image.pixel(x0, y0);
    const float* p01 = image.pixel(x1, y0);
    const float* p10 = image.pixel(x0, y1);
    const float* p11 = image.pixel(x1, y1);
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const double top = p00[channel] * (1.0 - fx) + p01[channel] * fx;
        const double bottom = p10[channel] * (1.0 - fx) + p11[channel] * fx;
        double value = top * (1.0 - fy) + bottom * fy;
        if (channel == 0) {
            colour.x = value;
        } else if (channel == 1) {
            colour.y = value;
        } else {
            colour.z = value;
        }
    }
    return true;
}

// The level whose scale factor is closest to the texel footprint in a log
// sense, so a texel covering about k source pixels reads the level that was
// reduced by about k. Levels finer than the footprint are not preferred: a
// footprint of one pixel already means level zero.
[[nodiscard]] std::size_t choosePyramidLevel(const Pyramid& pyramid, double footprint)
{
    const double target = std::max(footprint, 1e-6);
    std::size_t best = 0;
    double bestDistance = std::numeric_limits<double>::infinity();
    for (std::size_t index = 0; index < pyramid.levels.size(); ++index) {
        const double scale = pyramid.levels[index].scaleX;
        const auto& image = pyramid.levels[index].image;
        if (!(scale > 0.0) || image.width == 0 || image.height == 0) {
            continue;
        }
        const double distance = std::fabs(std::log(scale / target));
        if (distance < bestDistance) {
            bestDistance = distance;
            best = index;
        }
    }
    return best;
}

// Farthest valid entry of a view's camera-z depth map over the square of
// `radius` pixels around the projected coordinate, which is the slack direction
// the option describes: a texel is rejected only when every nearby depth agrees
// that something sits in front of it, so a subpixel registration error at a
// silhouette cannot reject a surface the view plainly sees. The cost is that an
// occluder narrower than the slack leaks - the mesh-ray test is what catches it.
// Known is false when no valid entry is that close, which is not evidence of
// occlusion.
[[nodiscard]] bool farthestValidDepth(const Camera& camera, const SweepPixel* depthMap, double u,
                                      double v, double radius, double& depth)
{
    if (depthMap == nullptr || camera.width == 0 || camera.height == 0) {
        return false;
    }
    const double maxX = static_cast<double>(camera.width) - 1.0;
    const double maxY = static_cast<double>(camera.height) - 1.0;
    if (!std::isfinite(u) || !std::isfinite(v) || u < -kSampleEdgeEpsilon ||
        v < -kSampleEdgeEpsilon || u > maxX + kSampleEdgeEpsilon || v > maxY + kSampleEdgeEpsilon) {
        return false;
    }
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const double reach = std::max(radius, 0.0);
    const auto lowX = std::max<std::int64_t>(
        static_cast<std::int64_t>(std::ceil(u - reach)), 0);
    const auto highX = std::min<std::int64_t>(
        static_cast<std::int64_t>(std::floor(u + reach)),
        static_cast<std::int64_t>(camera.width) - 1);
    const auto lowY = std::max<std::int64_t>(
        static_cast<std::int64_t>(std::ceil(v - reach)), 0);
    const auto highY = std::min<std::int64_t>(
        static_cast<std::int64_t>(std::floor(v + reach)),
        static_cast<std::int64_t>(camera.height) - 1);
    bool known = false;
    double farthest = 0.0;
    for (std::int64_t y = lowY; y <= highY; ++y) {
        for (std::int64_t x = lowX; x <= highX; ++x) {
            const double dx = static_cast<double>(x) - u;
            const double dy = static_cast<double>(y) - v;
            if (dx * dx + dy * dy > reach * reach) {
                continue;
            }
            const auto& entry = depthMap[static_cast<std::size_t>(y) * camera.width +
                                         static_cast<std::size_t>(x)];
            if (!entry.valid) {
                continue;
            }
            if (!known || entry.depth > farthest) {
                farthest = entry.depth;
                known = true;
            }
        }
    }
    depth = farthest;
    return known;
}

// One view's answer for one surface sample. testVisibility is the reason alone;
// the bake also needs the projection and the incidence cosine for weighting, so
// both read the same evaluation instead of repeating the rules.
struct ViewEvaluation {
    Visibility reason = Visibility::visible;
    ProjectedPoint projected;
    double incidence = 0.0;
};

[[nodiscard]] ViewEvaluation evaluateView(const BakeSourceView& view, const Vec3& world,
                                          const Vec3& normal, const BakeOptions& options,
                                          const VisibilityContext* context)
{
    ViewEvaluation result;
    result.projected = project(view.camera, world);
    if (!result.projected.valid || result.projected.depth <= 0.0) {
        result.reason = Visibility::behindCamera;
        return result;
    }
    if (!inImage(view.camera, result.projected.u, result.projected.v)) {
        result.reason = Visibility::outsideFrustum;
        return result;
    }

    const Vec3 toCamera = view.camera.worldToCamera.center() - world;
    const double distance = norm(toCamera);
    const double normalLength = norm(normal);
    if (!(distance > 0.0) || !(normalLength > 0.0)) {
        // A camera sitting on the sample, or a surface with no normal, cannot be
        // shown to face the view; refusing is the only honest answer.
        result.reason = Visibility::backface;
        return result;
    }
    const Vec3 towardsCamera = toCamera / distance;
    result.incidence = dot(normal / normalLength, towardsCamera);
    if (!(result.incidence >= options.minIncidenceCos)) {
        result.reason = Visibility::backface;
        return result;
    }

    double mappedDepth = 0.0;
    if (farthestValidDepth(view.camera, view.depthMap, result.projected.u, result.projected.v,
                           options.occlusionMarginPixels, mappedDepth)) {
        if (result.projected.depth > mappedDepth * (1.0 + options.occlusionMarginRelative)) {
            result.reason = Visibility::occludedByDepth;
            return result;
        }
    }

    if (context != nullptr && context->mesh != nullptr && !context->mesh->empty()) {
        // Cast towards the camera, stopping short of it: nothing between the
        // sample and the viewpoint means visible, and the interval is open at
        // both ends so the sample's own triangle cannot occlude itself.
        const double tMin = kRayOriginEpsilon * distance;
        if (context->mesh->anyHitExcept(world, towardsCamera, tMin, distance,
                                        context->skipTriangle)) {
            result.reason = Visibility::occludedByMesh;
            return result;
        }
    }
    return result;
}

// Signed area of the UV triangle in atlas units, used both to reject degenerate
// parametrisations and to invert the affine UV-to-barycentric map.
[[nodiscard]] double uvDeterminant(double ax, double ay, double bx, double by, double cx, double cy)
{
    return (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
}

struct SampleCandidate {
    std::uint32_t view = 0;
    double weight = 0.0;
    double incidence = 0.0;
    double footprint = 1.0;
    Vec3 colour;
};

struct SeamPair {
    std::uint32_t chartA = 0;
    std::uint32_t chartB = 0;
    std::size_t texelA = 0;
    std::size_t texelB = 0;
};

struct SeamTerm {
    std::uint32_t other = 0;
    double delta = 0.0; // x_this = x_other + delta
};

// Mean relative L1 colour difference across the seam pairs, gain applied per
// chart. Unit-free so it can be compared before and after levelling.
[[nodiscard]] double seamColourError(const std::vector<SeamPair>& pairs, const Texture& texture,
                                     const std::vector<double>& gains)
{
    if (pairs.empty()) {
        return 0.0;
    }
    double total = 0.0;
    for (const auto& pair : pairs) {
        const float* pixelA = texture.rgb.data() + pair.texelA * 3;
        const float* pixelB = texture.rgb.data() + pair.texelB * 3;
        const double gainA = pair.chartA < gains.size() ? gains[pair.chartA] : 1.0;
        const double gainB = pair.chartB < gains.size() ? gains[pair.chartB] : 1.0;
        double sumA = 0.0;
        double sumB = 0.0;
        double difference = 0.0;
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const double valueA = pixelA[channel] * gainA;
            const double valueB = pixelB[channel] * gainB;
            sumA += valueA;
            sumB += valueB;
            difference += std::fabs(valueA - valueB);
        }
        total += difference / (0.5 * (sumA + sumB) + 1e-6);
    }
    return total / static_cast<double>(pairs.size());
}

// Distance in texels from a point to a chart rectangle, zero inside it.
[[nodiscard]] double rectDistance(const AtlasChart& chart, std::int64_t x, std::int64_t y)
{
    const auto x0 = static_cast<std::int64_t>(chart.rect[0]);
    const auto y0 = static_cast<std::int64_t>(chart.rect[1]);
    const auto x1 = x0 + static_cast<std::int64_t>(chart.rect[2]) - 1;
    const auto y1 = y0 + static_cast<std::int64_t>(chart.rect[3]) - 1;
    const std::int64_t dx = x < x0 ? x0 - x : (x > x1 ? x - x1 : 0);
    const std::int64_t dy = y < y0 ? y0 - y : (y > y1 ? y - y1 : 0);
    return std::sqrt(static_cast<double>(dx * dx + dy * dy));
}

} // namespace

Visibility testVisibility(const BakeSourceView& view, const Vec3& world, const Vec3& normal,
                          const BakeOptions& options, const VisibilityContext* context)
{
    return evaluateView(view, world, normal, options, context).reason;
}

Texture bakeTexture(const Mesh& mesh, const AtlasLayout& layout, const BakeSourceView* views,
                    std::size_t viewCount, const BakeOptions& options, BakeStats* stats)
{
    const auto start = std::chrono::steady_clock::now();
    if (viewCount > 0 && views == nullptr) {
        throw std::invalid_argument("bakeTexture needs a view array for a positive view count.");
    }
    for (std::size_t index = 0; index < viewCount; ++index) {
        requireBakeableView(views[index]);
    }

    BakeStats local;
    Texture texture;
    texture.resize(layout.width, layout.height);
    local.texels = texture.texelCount();

    const auto finish = [&]() {
        local.seconds = elapsedSeconds(start);
        if (stats != nullptr) {
            *stats = local;
        }
        return texture;
    };
    if (texture.texelCount() == 0 || layout.triangles.empty()) {
        return finish();
    }

    TriangleBvh meshBvh;
    const TriangleBvh* meshTest = nullptr;
    if (!mesh.triangles.empty()) {
        meshBvh.build(mesh);
        meshTest = &meshBvh;
    }

    const std::size_t texelCount = texture.texelCount();
    std::vector<std::uint8_t> covered(texelCount, 0); // centre inside a chart triangle
    std::vector<std::uint32_t> texelChart(texelCount, kNoChart);
    std::vector<SampleCandidate> candidates;
    double sampleTotal = 0.0;
    double footprintTotal = 0.0;

    for (std::size_t slot = 0; slot < layout.triangles.size(); ++slot) {
        const auto& uvTriangle = layout.triangles[slot];
        for (const std::uint32_t index : uvTriangle) {
            if (index >= layout.vertices.size()) {
                throw std::invalid_argument("Atlas triangle vertex " + std::to_string(index) +
                                            " is outside a layout of " +
                                            std::to_string(layout.vertices.size()) + " vertices.");
            }
        }
        const auto& corner0 = layout.vertices[uvTriangle[0]];
        const auto& corner1 = layout.vertices[uvTriangle[1]];
        const auto& corner2 = layout.vertices[uvTriangle[2]];
        for (const auto* corner : {&corner0, &corner1, &corner2}) {
            if (corner->sourceVertex >= mesh.vertices.size()) {
                throw std::invalid_argument("Atlas vertex source index " +
                                            std::to_string(corner->sourceVertex) +
                                            " is outside a mesh of " +
                                            std::to_string(mesh.vertices.size()) + " vertices.");
            }
        }

        const double ax = corner0.uv.u;
        const double ay = corner0.uv.v;
        const double bx = corner1.uv.u;
        const double by = corner1.uv.v;
        const double cx = corner2.uv.u;
        const double cy = corner2.uv.v;
        const double determinant = uvDeterminant(ax, ay, bx, by, cx, cy);
        if (!(std::fabs(determinant) > 0.0)) {
            // A zero-area UV triangle maps no texel; there is nothing to bake.
            continue;
        }
        const double inverseDeterminant = 1.0 / determinant;

        const Vec3 position0 = mesh.vertices[corner0.sourceVertex].position;
        const Vec3 position1 = mesh.vertices[corner1.sourceVertex].position;
        const Vec3 position2 = mesh.vertices[corner2.sourceVertex].position;
        const Vec3 normal0 = mesh.vertices[corner0.sourceVertex].normal;
        const Vec3 normal1 = mesh.vertices[corner1.sourceVertex].normal;
        const Vec3 normal2 = mesh.vertices[corner2.sourceVertex].normal;
        const Vec3 edge1 = position1 - position0;
        const Vec3 edge2 = position2 - position0;
        const Vec3 geometricNormal = cross(edge1, edge2);

        const std::uint32_t sourceTriangle =
            slot < layout.chartTriangles.size() ? layout.chartTriangles[slot] : kNoChart;
        std::uint32_t chart = kNoChart;
        if (sourceTriangle != kNoChart && sourceTriangle < layout.sourceChart.size()) {
            chart = layout.sourceChart[sourceTriangle];
        }

        // World step of one texel in u and in v, from the affine UV-to-world map
        // of this triangle. Constant over the triangle, so the footprint only
        // needs the two projections below per texel and view.
        const auto worldStep = [&](double du, double dv) {
            const double baryB = (du * (cy - ay) - dv * (cx - ax)) * inverseDeterminant;
            const double baryC = (dv * (bx - ax) - du * (by - ay)) * inverseDeterminant;
            return edge1 * baryB + edge2 * baryC;
        };
        const Vec3 stepU = worldStep(1.0 / static_cast<double>(layout.width), 0.0);
        const Vec3 stepV = worldStep(0.0, 1.0 / static_cast<double>(layout.height));

        const double minU = std::min(ax, std::min(bx, cx));
        const double maxU = std::max(ax, std::max(bx, cx));
        const double minV = std::min(ay, std::min(by, cy));
        const double maxV = std::max(ay, std::max(by, cy));
        const auto firstX = static_cast<std::int64_t>(
            std::floor(minU * static_cast<double>(layout.width) - 0.5));
        const auto lastX = static_cast<std::int64_t>(
            std::ceil(maxU * static_cast<double>(layout.width) - 0.5));
        const auto firstY = static_cast<std::int64_t>(
            std::floor(minV * static_cast<double>(layout.height) - 0.5));
        const auto lastY = static_cast<std::int64_t>(
            std::ceil(maxV * static_cast<double>(layout.height) - 0.5));

        for (std::int64_t y = std::max<std::int64_t>(firstY, 0);
             y <= std::min<std::int64_t>(lastY, static_cast<std::int64_t>(layout.height) - 1);
             ++y) {
            const double v = (static_cast<double>(y) + 0.5) / static_cast<double>(layout.height);
            for (std::int64_t x = std::max<std::int64_t>(firstX, 0);
                 x <= std::min<std::int64_t>(lastX, static_cast<std::int64_t>(layout.width) - 1);
                 ++x) {
                const double u =
                    (static_cast<double>(x) + 0.5) / static_cast<double>(layout.width);
                // Barycentrics of the texel centre in the UV triangle; the same
                // weights on the world corners give the surface point exactly.
                const double baryB = ((cy - ay) * (u - ax) - (cx - ax) * (v - ay)) *
                                     inverseDeterminant;
                const double baryC = ((bx - ax) * (v - ay) - (by - ay) * (u - ax)) *
                                     inverseDeterminant;
                const double baryA = 1.0 - baryB - baryC;
                if (!(baryA >= 0.0) || !(baryB >= 0.0) || !(baryC >= 0.0)) {
                    continue;
                }
                const std::size_t texel =
                    static_cast<std::size_t>(y) * layout.width + static_cast<std::size_t>(x);
                if (covered[texel] != 0) {
                    // Shared edges and repeated coverage resolve to the first
                    // triangle in slot order.
                    continue;
                }
                covered[texel] = 1;
                texelChart[texel] = chart;

                const Vec3 world = position0 * baryA + position1 * baryB + position2 * baryC;
                Vec3 interpolated = normal0 * baryA + normal1 * baryB + normal2 * baryC;
                const double interpolatedLength = norm(interpolated);
                if (interpolatedLength > 0.0) {
                    interpolated = interpolated / interpolatedLength;
                } else {
                    const double geometricLength = norm(geometricNormal);
                    interpolated = geometricLength > 0.0 ? geometricNormal / geometricLength
                                                         : Vec3{};
                }

                VisibilityContext context;
                context.mesh = meshTest;
                context.surface = &mesh;
                context.skipTriangle = sourceTriangle;

                candidates.clear();
                for (std::size_t viewIndex = 0; viewIndex < viewCount; ++viewIndex) {
                    const auto& view = views[viewIndex];
                    const auto evaluation =
                        evaluateView(view, world, interpolated, options, &context);
                    switch (evaluation.reason) {
                    case Visibility::behindCamera:
                        ++local.rejectedBehindCamera;
                        continue;
                    case Visibility::outsideFrustum:
                        ++local.rejectedFrustum;
                        continue;
                    case Visibility::backface:
                        ++local.rejectedBackface;
                        continue;
                    case Visibility::occludedByDepth:
                    case Visibility::occludedByMesh:
                        ++local.rejectedOccluded;
                        continue;
                    case Visibility::visible:
                        break;
                    }

                    double confidence = 1.0;
                    if (view.confidence != nullptr) {
                        const auto pixelX = static_cast<std::uint32_t>(std::clamp(
                            std::lround(evaluation.projected.u), 0L,
                            static_cast<long>(view.camera.width) - 1));
                        const auto pixelY = static_cast<std::uint32_t>(std::clamp(
                            std::lround(evaluation.projected.v), 0L,
                            static_cast<long>(view.camera.height) - 1));
                        confidence = std::clamp(
                            static_cast<double>(
                                view.confidence[static_cast<std::size_t>(pixelY) *
                                                    view.camera.width +
                                                pixelX]),
                            0.0, 1.0);
                    }
                    const double weight = evaluation.incidence * confidence;
                    if (weight < options.minViewWeight) {
                        continue;
                    }

                    const double footprint =
                        [&]() {
                            double measured = 0.0;
                            bool any = false;
                            for (const Vec3* step : {&stepU, &stepV}) {
                                const auto neighbour = project(view.camera, world + *step);
                                if (!neighbour.valid) {
                                    continue;
                                }
                                const double du = neighbour.u - evaluation.projected.u;
                                const double dv = neighbour.v - evaluation.projected.v;
                                measured = std::max(measured, std::sqrt(du * du + dv * dv));
                                any = true;
                            }
                            return any && measured > 0.0 ? measured : 1.0;
                        }();

                    const auto& level = view.pyramid->levels[choosePyramidLevel(
                        *view.pyramid, footprint)];
                    // Half-pixel convention from base pixels to the level grid,
                    // as in src/app/dense_common.h.
                    const double levelU =
                        (evaluation.projected.u + 0.5) / level.scaleX - 0.5;
                    const double levelV =
                        (evaluation.projected.v + 0.5) / level.scaleY - 0.5;
                    Vec3 colour;
                    if (!sampleBilinear(level.image, levelU, levelV, colour)) {
                        // The footprint pushed the sample off the level grid;
                        // no colour means no contribution, not an invention.
                        continue;
                    }
                    colour = colour * view.exposureScale;
                    candidates.push_back({static_cast<std::uint32_t>(viewIndex), weight,
                                          evaluation.incidence, footprint, colour});
                }

                if (candidates.empty()) {
                    ++local.noViewTexels;
                    continue;
                }

                // Best view first: highest weight, ties by view index because
                // the candidates are already in view order.
                std::size_t bestIndex = 0;
                for (std::size_t index = 1; index < candidates.size(); ++index) {
                    if (candidates[index].weight > candidates[bestIndex].weight) {
                        bestIndex = index;
                    }
                }
                const double bestLuminance = luminance(candidates[bestIndex].colour);
                std::vector<SampleCandidate> accepted;
                accepted.reserve(candidates.size());
                accepted.push_back(candidates[bestIndex]);
                for (std::size_t index = 0; index < candidates.size(); ++index) {
                    if (index == bestIndex) {
                        continue;
                    }
                    if (std::fabs(luminance(candidates[index].colour) - bestLuminance) <=
                        options.colourTolerance) {
                        accepted.push_back(candidates[index]);
                    } else {
                        ++local.rejectedDisagreement;
                    }
                }
                // Averaging misaligned images blurs detail, so at most
                // maxViewsPerTexel views are blended: the heaviest ones.
                if (accepted.size() > std::max<std::uint32_t>(options.maxViewsPerTexel, 1)) {
                    std::stable_sort(accepted.begin() + 1, accepted.end(),
                                     [](const SampleCandidate& left, const SampleCandidate& right) {
                                         return left.weight > right.weight;
                                     });
                    accepted.resize(std::max<std::uint32_t>(options.maxViewsPerTexel, 1));
                }

                Vec3 blended;
                double weightSum = 0.0;
                for (const auto& candidate : accepted) {
                    blended = blended + candidate.colour * candidate.weight;
                    weightSum += candidate.weight;
                }
                if (!(weightSum > 0.0)) {
                    ++local.noViewTexels;
                    continue;
                }
                blended = blended / weightSum;
                float* pixel = texture.pixel(static_cast<std::uint32_t>(x),
                                             static_cast<std::uint32_t>(y));
                pixel[0] = static_cast<float>(blended.x);
                pixel[1] = static_cast<float>(blended.y);
                pixel[2] = static_cast<float>(blended.z);
                texture.valid[texel] = 1;
                texture.sourceView[texel] = static_cast<std::int32_t>(
                    accepted.front().view);
                texture.sampleCount[texel] =
                    static_cast<std::uint8_t>(std::min<std::size_t>(accepted.size(), 255));
                ++local.validTexels;
                sampleTotal += static_cast<double>(accepted.size());
                footprintTotal += candidates[bestIndex].footprint;
            }
        }
    }

    if (local.validTexels > 0) {
        local.meanSampleCount = sampleTotal / static_cast<double>(local.validTexels);
        local.meanTexelFootprint = footprintTotal / static_cast<double>(local.validTexels);
    }

    // Seam leveling: the two atlas copies of one source vertex observe the same
    // surface point through different charts, so their colours must agree once
    // each chart carries its own linear gain. The correspondence is exact
    // because AtlasLayout::vertices keeps sourceVertex. The error is measured
    // whether or not levelling runs, so a bake with the feature off still reports
    // the seam it left in place.
    std::vector<SeamPair> seamPairs;
    std::vector<double> seamGains(layout.charts.size(), 1.0);
    // The error is measured on the stored colours, so it always uses unit gains:
    // gains that have already been applied must not be applied a second time.
    const std::vector<double> unityGains(layout.charts.size(), 1.0);
    if (layout.charts.size() > 1) {
        std::vector<std::uint32_t> vertexChart(layout.vertices.size(), kNoChart);
        for (std::size_t slot = 0; slot < layout.triangles.size(); ++slot) {
            if (slot >= layout.chartTriangles.size()) {
                break;
            }
            const std::uint32_t sourceTriangle = layout.chartTriangles[slot];
            if (sourceTriangle >= layout.sourceChart.size()) {
                continue;
            }
            const std::uint32_t chart = layout.sourceChart[sourceTriangle];
            for (const std::uint32_t index : layout.triangles[slot]) {
                if (index < vertexChart.size() && vertexChart[index] == kNoChart) {
                    vertexChart[index] = chart;
                }
            }
        }

        std::vector<std::pair<std::uint32_t, std::uint32_t>> copies; // source, atlas
        copies.reserve(layout.vertices.size());
        for (std::size_t index = 0; index < layout.vertices.size(); ++index) {
            copies.push_back({layout.vertices[index].sourceVertex,
                              static_cast<std::uint32_t>(index)});
        }
        std::sort(copies.begin(), copies.end());

        // The texel that observes a chart vertex. A vertex on the chart's own
        // rectangle boundary floors into the neighbouring region, so the index is
        // clamped into the chart rectangle: the boundary texel is the one that
        // observes that vertex.
        const auto texelOfUv = [&layout](double u, double v, std::uint32_t chart) {
            auto x = static_cast<std::int64_t>(
                std::floor(u * static_cast<double>(layout.width)));
            auto y = static_cast<std::int64_t>(
                std::floor(v * static_cast<double>(layout.height)));
            if (chart < layout.charts.size() && layout.charts[chart].rect[2] > 0 &&
                layout.charts[chart].rect[3] > 0) {
                const auto& rectangle = layout.charts[chart].rect;
                x = std::clamp<std::int64_t>(x, rectangle[0],
                                             static_cast<std::int64_t>(rectangle[0]) +
                                                 static_cast<std::int64_t>(rectangle[2]) - 1);
                y = std::clamp<std::int64_t>(y, rectangle[1],
                                             static_cast<std::int64_t>(rectangle[1]) +
                                                 static_cast<std::int64_t>(rectangle[3]) - 1);
            }
            const auto clampedX = std::clamp<std::int64_t>(
                x, 0, static_cast<std::int64_t>(layout.width) - 1);
            const auto clampedY = std::clamp<std::int64_t>(
                y, 0, static_cast<std::int64_t>(layout.height) - 1);
            return static_cast<std::size_t>(clampedY) * layout.width +
                   static_cast<std::size_t>(clampedX);
        };

        std::size_t begin = 0;
        while (begin < copies.size()) {
            std::size_t end = begin + 1;
            while (end < copies.size() && copies[end].first == copies[begin].first) {
                ++end;
            }
            for (std::size_t left = begin; left < end; ++left) {
                const std::uint32_t atlasLeft = copies[left].second;
                const std::uint32_t chartLeft = vertexChart[atlasLeft];
                if (chartLeft == kNoChart) {
                    continue;
                }
                const std::size_t texelLeft =
                    texelOfUv(layout.vertices[atlasLeft].uv.u, layout.vertices[atlasLeft].uv.v,
                              chartLeft);
                if (texture.valid[texelLeft] == 0 || texelChart[texelLeft] != chartLeft) {
                    continue;
                }
                for (std::size_t right = left + 1; right < end; ++right) {
                    const std::uint32_t atlasRight = copies[right].second;
                    const std::uint32_t chartRight = vertexChart[atlasRight];
                    if (chartRight == kNoChart || chartRight == chartLeft) {
                        continue;
                    }
                    const std::size_t texelRight =
                        texelOfUv(layout.vertices[atlasRight].uv.u,
                                  layout.vertices[atlasRight].uv.v, chartRight);
                    if (texture.valid[texelRight] == 0 || texelChart[texelRight] != chartRight) {
                        continue;
                    }
                    seamPairs.push_back({chartLeft, chartRight, texelLeft, texelRight});
                }
            }
            begin = end;
        }
        std::sort(seamPairs.begin(), seamPairs.end(),
                  [](const SeamPair& left, const SeamPair& right) {
                      return left.texelA != right.texelA ? left.texelA < right.texelA
                                                         : left.texelB < right.texelB;
                  });
        seamPairs.erase(std::unique(seamPairs.begin(), seamPairs.end(),
                                    [](const SeamPair& left, const SeamPair& right) {
                                        return left.texelA == right.texelA &&
                                               left.texelB == right.texelB;
                                    }),
                        seamPairs.end());

        local.seamColourErrorBefore = seamColourError(seamPairs, texture, unityGains);
        if (options.levelSeams && !seamPairs.empty() && options.seamLevelIterations > 0) {
            // The gain equations are linear in log space: x_a - x_b = log(L_b /
            // L_a). Gauss-Seidel over the charts in index order converges fast
            // for the small, sparse graph a chart adjacency is, and it needs no
            // matrix storage.
            std::vector<std::vector<SeamTerm>> terms(layout.charts.size());
            for (const auto& pair : seamPairs) {
                if (pair.chartA >= terms.size() || pair.chartB >= terms.size()) {
                    continue;
                }
                const float* pixelA = texture.rgb.data() + pair.texelA * 3;
                const float* pixelB = texture.rgb.data() + pair.texelB * 3;
                const double luminanceA =
                    std::max(kLuminanceR * pixelA[0] + kLuminanceG * pixelA[1] +
                                 kLuminanceB * pixelA[2],
                             kMinLogLuminance);
                const double luminanceB =
                    std::max(kLuminanceR * pixelB[0] + kLuminanceG * pixelB[1] +
                                 kLuminanceB * pixelB[2],
                             kMinLogLuminance);
                const double delta = std::log(luminanceB) - std::log(luminanceA);
                terms[pair.chartA].push_back({pair.chartB, delta});
                terms[pair.chartB].push_back({pair.chartA, -delta});
            }
            std::vector<double> logGains(layout.charts.size(), 0.0);
            const double minLog = std::log(kMinSeamGain);
            const double maxLog = std::log(kMaxSeamGain);
            for (std::uint32_t iteration = 0; iteration < options.seamLevelIterations;
                 ++iteration) {
                for (std::size_t chart = 0; chart < terms.size(); ++chart) {
                    if (terms[chart].empty()) {
                        continue;
                    }
                    double sum = 0.0;
                    for (const auto& term : terms[chart]) {
                        sum += logGains[term.other] + term.delta;
                    }
                    logGains[chart] =
                        std::clamp(sum / static_cast<double>(terms[chart].size()), minLog,
                                   maxLog);
                }
            }
            for (std::size_t chart = 0; chart < seamGains.size(); ++chart) {
                seamGains[chart] = std::exp(logGains[chart]);
            }
            for (std::size_t texel = 0; texel < texelCount; ++texel) {
                if (texture.valid[texel] == 0) {
                    continue;
                }
                const std::uint32_t chart = texelChart[texel];
                if (chart >= seamGains.size()) {
                    continue;
                }
                const double gain = seamGains[chart];
                if (gain == 1.0) {
                    continue;
                }
                float* pixel = texture.rgb.data() + texel * 3;
                for (std::size_t channel = 0; channel < 3; ++channel) {
                    pixel[channel] = static_cast<float>(static_cast<double>(pixel[channel]) * gain);
                }
            }
        }
        local.seamColourError = seamColourError(seamPairs, texture, unityGains);
    }

    // Gutter: dilate observed colours outwards, one texel ring per round, always
    // towards the chart rectangle the texel is nearest to. A texel inside
    // another chart's rectangle is owned by that chart, so padding can never
    // cross into it, and a texel covered by a chart triangle is never written:
    // observed and unobserved stay distinguishable.
    if (options.gutterDilation > 0 && !layout.charts.empty()) {
        std::vector<std::uint32_t> owner(texelCount, kNoChart);
        for (std::size_t chart = 0; chart < layout.charts.size(); ++chart) {
            const auto& rectangle = layout.charts[chart].rect;
            const auto reach = static_cast<std::int64_t>(options.gutterDilation);
            const auto x0 = std::max<std::int64_t>(
                static_cast<std::int64_t>(rectangle[0]) - reach, 0);
            const auto y0 = std::max<std::int64_t>(
                static_cast<std::int64_t>(rectangle[1]) - reach, 0);
            const auto x1 = std::min<std::int64_t>(
                static_cast<std::int64_t>(rectangle[0]) + static_cast<std::int64_t>(rectangle[2]) -
                    1 + reach,
                static_cast<std::int64_t>(layout.width) - 1);
            const auto y1 = std::min<std::int64_t>(
                static_cast<std::int64_t>(rectangle[1]) + static_cast<std::int64_t>(rectangle[3]) -
                    1 + reach,
                static_cast<std::int64_t>(layout.height) - 1);
            for (std::int64_t y = y0; y <= y1; ++y) {
                for (std::int64_t x = x0; x <= x1; ++x) {
                    const double distance =
                        rectDistance(layout.charts[chart], x, y);
                    if (distance > static_cast<double>(options.gutterDilation)) {
                        continue;
                    }
                    const std::size_t texel =
                        static_cast<std::size_t>(y) * layout.width + static_cast<std::size_t>(x);
                    if (owner[texel] == kNoChart) {
                        owner[texel] = static_cast<std::uint32_t>(chart);
                        continue;
                    }
                    const double currentDistance =
                        rectDistance(layout.charts[owner[texel]], x, y);
                    // Strictly nearer only: equal distance keeps the lower chart
                    // index, so two charts sharing a gap never fight over it.
                    if (distance < currentDistance) {
                        owner[texel] = static_cast<std::uint32_t>(chart);
                    }
                }
            }
        }

        std::vector<std::uint8_t> filled(texelCount, 0);
        std::vector<std::uint32_t> filledChart(texelCount, kNoChart);
        struct Fill {
            std::size_t texel = 0;
            Vec3 colour;
            std::uint32_t chart = kNoChart;
        };
        std::vector<Fill> round;
        for (std::uint32_t step = 0; step < options.gutterDilation; ++step) {
            round.clear();
            for (std::int64_t y = 0; y < static_cast<std::int64_t>(layout.height); ++y) {
                for (std::int64_t x = 0; x < static_cast<std::int64_t>(layout.width); ++x) {
                    const std::size_t texel =
                        static_cast<std::size_t>(y) * layout.width + static_cast<std::size_t>(x);
                    if (texture.valid[texel] != 0 || filled[texel] != 0 || covered[texel] != 0) {
                        continue;
                    }
                    const std::uint32_t chart = owner[texel];
                    if (chart == kNoChart) {
                        continue;
                    }
                    const float* source = nullptr;
                    for (std::int64_t ny = std::max<std::int64_t>(y - 1, 0);
                         ny <= std::min<std::int64_t>(y + 1,
                                                     static_cast<std::int64_t>(layout.height) - 1);
                         ++ny) {
                        for (std::int64_t nx = std::max<std::int64_t>(x - 1, 0);
                             nx <= std::min<std::int64_t>(x + 1,
                                                         static_cast<std::int64_t>(layout.width) -
                                                             1);
                             ++nx) {
                            if (nx == x && ny == y) {
                                continue;
                            }
                            const std::size_t neighbour =
                                static_cast<std::size_t>(ny) * layout.width +
                                static_cast<std::size_t>(nx);
                            if (texture.valid[neighbour] != 0) {
                                if (texelChart[neighbour] != chart) {
                                    continue;
                                }
                            } else if (filled[neighbour] != 0) {
                                if (filledChart[neighbour] != chart) {
                                    continue;
                                }
                            } else {
                                continue;
                            }
                            const float* candidatePixel = texture.rgb.data() + neighbour * 3;
                            // First match in row-major order wins, which keeps the
                            // padding reproducible for equal distances.
                            if (source == nullptr) {
                                source = candidatePixel;
                            }
                        }
                    }
                    if (source == nullptr) {
                        continue;
                    }
                    round.push_back({texel, {source[0], source[1], source[2]}, chart});
                }
            }
            if (round.empty()) {
                break;
            }
            for (const auto& fill : round) {
                float* pixel = texture.rgb.data() + fill.texel * 3;
                pixel[0] = static_cast<float>(fill.colour.x);
                pixel[1] = static_cast<float>(fill.colour.y);
                pixel[2] = static_cast<float>(fill.colour.z);
                texture.gutter[fill.texel] = 1;
                filled[fill.texel] = 1;
                filledChart[fill.texel] = fill.chart;
                ++local.gutterTexels;
            }
        }
    }

    return finish();
}

} // namespace arcmesh
