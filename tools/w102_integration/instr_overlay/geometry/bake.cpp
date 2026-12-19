#include "geometry/bake.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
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

// A seam pair whose residual exceeds this (in log luminance, so about one stop)
// loses influence instead of steering its charts: across a real atlas a pair
// measured through a silhouette says more about the view than about the chart.
constexpr double kSeamRobustScale = 0.69;

// Resolution of the two grid sizes the gain refinement searches: the whole
// allowed range on its first pass, then a window of kSeamRefineGrid coarse steps
// around the current value.
constexpr std::int32_t kSeamRefineSteps = 48;
constexpr std::int32_t kSeamRefineGrid = 8;

// Reach of the padding pass that guarantees a colour under every vertex UV. A
// chart-boundary vertex samples a texel at most one texel outside its rectangle,
// and the texels just inside it are where the chart's own observation starts, so
// three texels cross an unobserved boundary row without letting a chart borrow
// colour from across the gutter it shares with another.
constexpr std::int64_t kVertexPadReach = 3;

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

// W102 instrumentation (probe-only): records the seam bake's final
// per-chart gains, seam pairs and gutter fills to the file named by
// the W102_INSTRUMENT_PATH environment variable. Recording only:
// nothing here reads or writes any texture, colour or validity
// value, so an instrumented bake stays byte-identical to its
// uninstrumented original.
struct InstrFill {
    std::size_t texel = 0;
    std::uint32_t chart = 0;
    std::size_t sourceTexel = 0;
    std::uint32_t sourceChart = 0;
    std::uint32_t phase = 0; // 0 dilation ring, 1 vertex pad
};

void writeInstrumentFile(const char* path, const std::vector<double>& gains,
                         const std::vector<SeamPair>& pairs,
                         const std::vector<InstrFill>& fills,
                         std::uint32_t width, std::uint32_t height)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("W102 instrument file cannot be written: " +
                               std::string(path));
    }
    const char magic[] = "W102INST1\n";
    out.write(magic, static_cast<std::streamsize>(sizeof(magic) - 1));
    const auto put32 = [&out](std::uint32_t value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    const auto put64 = [&out](std::uint64_t value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    const auto putF64 = [&out](double value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    put32(static_cast<std::uint32_t>(gains.size()));
    put64(static_cast<std::uint64_t>(pairs.size()));
    put64(static_cast<std::uint64_t>(fills.size()));
    put32(width);
    put32(height);
    for (const double gain : gains) {
        putF64(gain);
    }
    for (const SeamPair& pair : pairs) {
        put32(pair.chartA);
        put32(pair.chartB);
        put64(static_cast<std::uint64_t>(pair.texelA));
        put64(static_cast<std::uint64_t>(pair.texelB));
    }
    for (const InstrFill& fill : fills) {
        put64(static_cast<std::uint64_t>(fill.texel));
        put32(fill.chart);
        put64(static_cast<std::uint64_t>(fill.sourceTexel));
        put32(fill.sourceChart);
        put32(fill.phase);
    }
    if (!out) {
        throw std::runtime_error("W102 instrument file write failed: " +
                               std::string(path));
    }
}

// One chart pair of the adjacency graph, with the pairs that support it.
struct SeamEdge {
    std::uint32_t low = 0;
    std::uint32_t high = 0;
    std::vector<std::size_t> members; // indices into the SeamPair array
};

// Root lookup with path halving; the graph is small, so no union by rank.
[[nodiscard]] std::uint32_t findRoot(std::vector<std::uint32_t>& parent, std::uint32_t node)
{
    while (parent[node] != node) {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    return node;
}

// Per-chart log gains from the seam pairs, as the weighted least-squares solution
// of x_a - x_b = log(L_b / L_a) over the chart adjacency graph.
//
// The equations are linear in log space, so the fit is one sparse least-squares
// problem per connected component. Each component is anchored on one chart to
// remove the scale ambiguity of a set of differences (adding a constant to every
// chart preserves them all), then shifted so the pair-weighted mean log gain is
// zero: levelling redistributes brightness between charts, it does not brighten or
// darken the atlas as a whole. A later pass downweights a pair whose residual is
// more than about one stop, because a pair measured across a silhouette or from a
// different best view says more about the view than about the chart.
//
// This is the fit alone. refineSeamGains finishes the estimate on the measure the
// bake reports, which is not the objective this fit minimises.
[[nodiscard]] std::vector<double> solveSeamGains(const std::vector<SeamPair>& pairs,
                                                 const Texture& texture,
                                                 std::size_t chartCount,
                                                 std::uint32_t passes)
{
    std::vector<double> gains(chartCount, 1.0);
    if (pairs.empty() || chartCount == 0) {
        return gains;
    }

    // Edge list, built once and in pair order, so the edge order depends only on
    // the (already sorted) pair list.
    std::vector<SeamEdge> edges;
    for (std::size_t index = 0; index < pairs.size(); ++index) {
        const SeamPair& pair = pairs[index];
        if (pair.chartA >= chartCount || pair.chartB >= chartCount ||
            pair.chartA == pair.chartB) {
            continue;
        }
        const std::uint32_t low = std::min(pair.chartA, pair.chartB);
        const std::uint32_t high = std::max(pair.chartA, pair.chartB);
        std::size_t slot = edges.size();
        for (std::size_t candidate = 0; candidate < edges.size(); ++candidate) {
            if (edges[candidate].low == low && edges[candidate].high == high) {
                slot = candidate;
                break;
            }
        }
        if (slot == edges.size()) {
            edges.push_back({low, high, {}});
        }
        edges[slot].members.push_back(index);
    }
    if (edges.empty()) {
        return gains;
    }

    // Residual of a pair's own equation, signed in edge orientation: with the
    // edge oriented low -> high the requirement is x_low - x_high = delta.
    const auto pairDelta = [&texture, &pairs](std::size_t index, std::uint32_t low) {
        const SeamPair& pair = pairs[index];
        const float* pixelA = texture.rgb.data() + pair.texelA * 3;
        const float* pixelB = texture.rgb.data() + pair.texelB * 3;
        const double luminanceA = std::max(
            kLuminanceR * pixelA[0] + kLuminanceG * pixelA[1] + kLuminanceB * pixelA[2],
            kMinLogLuminance);
        const double luminanceB = std::max(
            kLuminanceR * pixelB[0] + kLuminanceG * pixelB[1] + kLuminanceB * pixelB[2],
            kMinLogLuminance);
        const double delta = std::log(luminanceB) - std::log(luminanceA);
        return pair.chartA == low ? delta : -delta;
    };

    std::vector<std::uint32_t> parent(chartCount);
    for (std::uint32_t chart = 0; chart < chartCount; ++chart) {
        parent[chart] = chart;
    }
    // Pair count per chart, which is the weight the gauge below re-centres with.
    std::vector<double> chartWeight(chartCount, 0.0);
    for (const auto& edge : edges) {
        const double weight = static_cast<double>(edge.members.size());
        chartWeight[edge.low] += weight;
        chartWeight[edge.high] += weight;
    }
    for (const auto& edge : edges) {
        const std::uint32_t rootLow = findRoot(parent, edge.low);
        const std::uint32_t rootHigh = findRoot(parent, edge.high);
        if (rootLow != rootHigh) {
            parent[std::max(rootLow, rootHigh)] = std::min(rootLow, rootHigh);
        }
    }

    std::vector<double> logGains(chartCount, 0.0);
    std::vector<double> pairWeight(pairs.size(), 1.0);
    const double minLogGain = std::log(kMinSeamGain);
    const double maxLogGain = std::log(kMaxSeamGain);
    const std::uint32_t totalPasses = std::max<std::uint32_t>(passes, 1);

    for (std::uint32_t pass = 0; pass < totalPasses; ++pass) {
        // Charts of one component, in index order, so the dense solve below has a
        // canonical variable order.
        std::vector<std::vector<std::uint32_t>> components(chartCount);
        for (const auto& edge : edges) {
            components[findRoot(parent, edge.low)].push_back(edge.low);
            components[findRoot(parent, edge.high)].push_back(edge.high);
        }
        for (auto& members : components) {
            std::sort(members.begin(), members.end());
            members.erase(std::unique(members.begin(), members.end()), members.end());
        }

        for (std::uint32_t root = 0; root < chartCount; ++root) {
            const auto& members = components[root];
            if (members.size() < 2) {
                continue;
            }
            // Anchor: the chart carrying the most pair weight, ties to the lower
            // index. Its log gain stays zero and the shift below re-centres the
            // component, so the choice only affects conditioning.
            std::uint32_t anchor = members.front();
            for (const std::uint32_t chart : members) {
                if (chartWeight[chart] > chartWeight[anchor]) {
                    anchor = chart;
                }
            }

            std::vector<std::uint32_t> freeIndex(chartCount, kNoChart);
            std::size_t freeCount = 0;
            for (const std::uint32_t chart : members) {
                if (chart != anchor) {
                    freeIndex[chart] = static_cast<std::uint32_t>(freeCount++);
                }
            }
            std::vector<double> normal(freeCount * freeCount, 0.0);
            std::vector<double> rightHand(freeCount, 0.0);
            const auto add = [&normal, freeCount](std::uint32_t row, std::uint32_t column,
                                                 double value) {
                normal[static_cast<std::size_t>(row) * freeCount + column] += value;
            };
            for (const auto& edge : edges) {
                const std::uint32_t rootLow = findRoot(parent, edge.low);
                if (rootLow != root) {
                    continue;
                }
                double weight = 0.0;
                double weightedDelta = 0.0;
                for (const std::size_t member : edge.members) {
                    const double w = pairWeight[member];
                    weight += w;
                    weightedDelta += w * pairDelta(member, edge.low);
                }
                if (!(weight > 0.0)) {
                    continue;
                }
                const double mean = weightedDelta / weight;
                const std::uint32_t indexLow = freeIndex[edge.low];
                const std::uint32_t indexHigh = freeIndex[edge.high];
                if (indexLow != kNoChart) {
                    add(indexLow, indexLow, weight);
                    rightHand[indexLow] += weight * mean;
                }
                if (indexHigh != kNoChart) {
                    add(indexHigh, indexHigh, weight);
                    rightHand[indexHigh] -= weight * mean;
                }
                if (indexLow != kNoChart && indexHigh != kNoChart) {
                    add(indexLow, indexHigh, -weight);
                    add(indexHigh, indexLow, -weight);
                }
            }

            // Cholesky on a small symmetric positive definite system; a component
            // of distinct charts with positive weights is positive definite, and a
            // non-positive pivot can only come from degenerate weights, in which
            // case the component keeps unit gains.
            std::vector<double> solution(freeCount, 0.0);
            bool solved = true;
            for (std::size_t row = 0; row < freeCount && solved; ++row) {
                for (std::size_t column = 0; column <= row; ++column) {
                    double value = normal[row * freeCount + column];
                    for (std::size_t inner = 0; inner < column; ++inner) {
                        value -= normal[row * freeCount + inner] *
                                 normal[column * freeCount + inner];
                    }
                    if (row == column) {
                        if (!(value > 0.0)) {
                            solved = false;
                            break;
                        }
                        normal[row * freeCount + column] = std::sqrt(value);
                    } else {
                        normal[row * freeCount + column] =
                            value / normal[column * freeCount + column];
                    }
                }
            }
            if (!solved) {
                continue;
            }
            std::vector<double> intermediate(freeCount, 0.0);
            for (std::size_t row = 0; row < freeCount; ++row) {
                double value = rightHand[row];
                for (std::size_t inner = 0; inner < row; ++inner) {
                    value -= normal[row * freeCount + inner] * intermediate[inner];
                }
                intermediate[row] = value / normal[row * freeCount + row];
            }
            for (std::size_t row = freeCount; row-- > 0;) {
                double value = intermediate[row];
                for (std::size_t inner = row + 1; inner < freeCount; ++inner) {
                    value -= normal[inner * freeCount + row] * solution[inner];
                }
                solution[row] = value / normal[row * freeCount + row];
            }
            for (const std::uint32_t chart : members) {
                if (chart == anchor) {
                    // The anchor holds no variable of its own; leaving a value from
                    // an earlier pass here would be added on top of the solve.
                    logGains[chart] = 0.0;
                    continue;
                }
                logGains[chart] = solution[freeIndex[chart]];
            }

            // Re-centre: only the differences are observable, so the absolute level
            // is set to the pair-weighted mean of zero.
            double weightSum = 0.0;
            double valueSum = 0.0;
            for (const std::uint32_t chart : members) {
                weightSum += chartWeight[chart];
                valueSum += chartWeight[chart] * logGains[chart];
            }
            const double shift = weightSum > 0.0 ? -valueSum / weightSum : 0.0;
            for (const std::uint32_t chart : members) {
                logGains[chart] =
                    std::clamp(logGains[chart] + shift, minLogGain, maxLogGain);
            }
        }

        if (pass + 1 < totalPasses) {
            // Robust reweighting: a pair further than one stop from what the fit
            // predicts is a mis-measurement more often than it is a real colour
            // difference, so it loses influence instead of steering its charts.
            for (std::size_t index = 0; index < pairs.size(); ++index) {
                const SeamPair& pair = pairs[index];
                if (pair.chartA >= chartCount || pair.chartB >= chartCount ||
                    pair.chartA == pair.chartB) {
                    continue;
                }
                const double residual =
                    logGains[pair.chartA] - logGains[pair.chartB] -
                    pairDelta(index, std::min(pair.chartA, pair.chartB));
                const double magnitude = std::fabs(residual);
                pairWeight[index] =
                    magnitude > kSeamRobustScale ? kSeamRobustScale / magnitude : 1.0;
            }
        }
    }

    for (std::size_t chart = 0; chart < gains.size(); ++chart) {
        gains[chart] = std::exp(logGains[chart]);
    }
    return gains;
}

// One pair's contribution: |gA A - gB B| relative to the mean of the two, which
// is the measure a viewer sees at a chart boundary.
[[nodiscard]] double seamPairCost(const float* pixelA, const float* pixelB, double gainA,
                                 double gainB)
{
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
    return difference / (0.5 * (sumA + sumB) + 1e-6);
}

[[nodiscard]] double seamPairCost(const std::vector<SeamPair>& pairs, const Texture& texture,
                                  const std::vector<double>& gains, std::size_t index)
{
    const SeamPair& pair = pairs[index];
    const double gainA = pair.chartA < gains.size() ? gains[pair.chartA] : 1.0;
    const double gainB = pair.chartB < gains.size() ? gains[pair.chartB] : 1.0;
    return seamPairCost(texture.rgb.data() + pair.texelA * 3,
                        texture.rgb.data() + pair.texelB * 3, gainA, gainB);
}

// Mean relative L1 colour difference across the seam pairs, gain applied per
// chart. Unit-free so it can be compared before and after levelling.
[[nodiscard]] double seamColourError(const std::vector<SeamPair>& pairs, const Texture& texture,
                                     const std::vector<double>& gains)
{
    if (pairs.empty()) {
        return 0.0;
    }
    double total = 0.0;
    for (std::size_t index = 0; index < pairs.size(); ++index) {
        total += seamPairCost(pairs, texture, gains, index);
    }
    return total / static_cast<double>(pairs.size());
}

// Coordinate descent on the error the bake reports, starting from `gains`.
//
// The least-squares fit minimises squared log residuals, which is not the measure
// a viewer sees at a chart boundary: on a real atlas whose pairs disagree it can
// leave the reported error worse than unit gains. One chart at a time, over a
// grid that covers the whole allowed gain range on the first pass and refines
// around the current value after that, is enough to make the descent monotone in
// the reported measure -- a candidate is kept only when it strictly lowers the sum
// of the pairs that touch the chart, and every other pair is unaffected.
[[nodiscard]] std::vector<double> refineSeamGains(const std::vector<SeamPair>& pairs,
                                                  const Texture& texture,
                                                  std::vector<double> gains,
                                                  std::uint32_t passes)
{
    if (pairs.empty() || gains.empty()) {
        return gains;
    }
    const double minLogGain = std::log(kMinSeamGain);
    const double maxLogGain = std::log(kMaxSeamGain);
    // Starting from unit gains when the fit is not better than them keeps the
    // descent from spending its passes walking back out of a worse basin.
    if (!(seamColourError(pairs, texture, gains) <
          seamColourError(pairs, texture, std::vector<double>(gains.size(), 1.0)))) {
        gains.assign(gains.size(), 1.0);
    }

    std::vector<std::vector<std::size_t>> chartPairs(gains.size());
    for (std::size_t index = 0; index < pairs.size(); ++index) {
        const SeamPair& pair = pairs[index];
        if (pair.chartA >= gains.size() || pair.chartB >= gains.size() ||
            pair.chartA == pair.chartB) {
            continue;
        }
        chartPairs[pair.chartA].push_back(index);
        chartPairs[pair.chartB].push_back(index);
    }

    const auto costFor = [&pairs, &texture, &gains, &chartPairs](std::size_t chart,
                                                                 double trial) {
        double total = 0.0;
        for (const std::size_t index : chartPairs[chart]) {
            const SeamPair& pair = pairs[index];
            const double gainA = pair.chartA == chart ? trial : gains[pair.chartA];
            const double gainB = pair.chartB == chart ? trial : gains[pair.chartB];
            total += seamPairCost(texture.rgb.data() + pair.texelA * 3,
                                  texture.rgb.data() + pair.texelB * 3, gainA, gainB);
        }
        return total;
    };

    const std::uint32_t totalPasses = std::max<std::uint32_t>(passes, 1);
    const double span = maxLogGain - minLogGain;
    const double coarseStep = span / static_cast<double>(kSeamRefineSteps);
    const double fineStep = span / static_cast<double>(kSeamRefineGrid * kSeamRefineSteps);
    for (std::uint32_t pass = 0; pass < totalPasses; ++pass) {
        for (std::size_t chart = 0; chart < gains.size(); ++chart) {
            if (chartPairs[chart].empty()) {
                continue;
            }
            const double current = std::clamp(std::log(gains[chart]), minLogGain, maxLogGain);
            double bestLog = current;
            double bestCost = costFor(chart, gains[chart]);
            const auto consider = [&](double candidate) {
                const double clamped = std::clamp(candidate, minLogGain, maxLogGain);
                const double cost = costFor(chart, std::exp(clamped));
                if (cost < bestCost) {
                    bestCost = cost;
                    bestLog = clamped;
                }
            };
            if (pass == 0) {
                // The whole allowed range, so a chart is not limited by the fit.
                for (std::int32_t index = 0; index <= kSeamRefineSteps; ++index) {
                    consider(minLogGain + static_cast<double>(index) * coarseStep);
                }
            } else {
                for (std::int32_t index = -kSeamRefineGrid; index <= kSeamRefineGrid; ++index) {
                    consider(current + static_cast<double>(index) * fineStep);
                }
            }
            gains[chart] = std::exp(bestLog);
        }
    }
    return gains;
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

    // W101 probe-only overlay (hunk 1 of 2): per-vertex oriented
    // area-weighted unit normals from stored winding, for the bounded
    // fallback at the candidates.empty() site below. A zero vector marks
    // a vertex whose incident face vectors cancel exactly (or a vertex in
    // no valid triangle); the fallback fails closed on it. This
    // precomputation changes no other bake behaviour.
    std::vector<Vec3> awVertexUnits(mesh.vertices.size());
    {
        std::vector<Vec3> awSums(mesh.vertices.size());
        for (const auto& tri : mesh.triangles) {
            if (tri[0] >= mesh.vertices.size() || tri[1] >= mesh.vertices.size() ||
                tri[2] >= mesh.vertices.size()) {
                continue;
            }
            const Vec3 faceVector =
                cross(mesh.vertices[tri[1]].position - mesh.vertices[tri[0]].position,
                      mesh.vertices[tri[2]].position - mesh.vertices[tri[0]].position);
            for (const std::uint32_t index : tri) {
                awSums[index] = awSums[index] + faceVector;
            }
        }
        for (std::size_t index = 0; index < awSums.size(); ++index) {
            const double length = norm(awSums[index]);
            if (length > 0.0 && std::isfinite(length) && std::isfinite(awSums[index].x) &&
                std::isfinite(awSums[index].y) && std::isfinite(awSums[index].z)) {
                awVertexUnits[index] = awSums[index] / length;
            }
        }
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

                // W101 probe-only overlay (hunk 2 of 2): bounded AW facing
                // fallback, reachable only when the production pass found
                // no candidate. Fail closed on a zero corner AW unit, a
                // zero/non-finite interpolated AW normal, a zero geometric
                // normal, or an AW direction opposed to the slot geometric
                // normal. Recovered views must additionally satisfy the
                // geometric front-facing floor; every other rule below is
                // the production rule repeated verbatim. Rejections in
                // this retry increment no counter.
                if (candidates.empty()) {
                    const Vec3 awInterpolated =
                        awVertexUnits[corner0.sourceVertex] * baryA +
                        awVertexUnits[corner1.sourceVertex] * baryB +
                        awVertexUnits[corner2.sourceVertex] * baryC;
                    const double awLength = norm(awInterpolated);
                    const double geometricLengthRetry = norm(geometricNormal);
                    const bool cornerAwDefined =
                        norm(awVertexUnits[corner0.sourceVertex]) > 0.0 &&
                        norm(awVertexUnits[corner1.sourceVertex]) > 0.0 &&
                        norm(awVertexUnits[corner2.sourceVertex]) > 0.0;
                    bool awUsable = cornerAwDefined && awLength > 1e-12 &&
                                    geometricLengthRetry > 0.0 && std::isfinite(awLength) &&
                                    std::isfinite(geometricLengthRetry) &&
                                    std::isfinite(awInterpolated.x) &&
                                    std::isfinite(awInterpolated.y) &&
                                    std::isfinite(awInterpolated.z);
                    Vec3 awNormal;
                    Vec3 geometricUnitRetry;
                    if (awUsable) {
                        awNormal = awInterpolated / awLength;
                        geometricUnitRetry = geometricNormal / geometricLengthRetry;
                        if (!(dot(awNormal, geometricUnitRetry) > 0.0)) {
                            awUsable = false;
                        }
                    }
                    if (awUsable) {
                        for (std::size_t viewIndex = 0; viewIndex < viewCount; ++viewIndex) {
                            const auto& view = views[viewIndex];
                            const auto retryProjected = project(view.camera, world);
                            if (!retryProjected.valid || retryProjected.depth <= 0.0 ||
                                !inImage(view.camera, retryProjected.u, retryProjected.v)) {
                                continue;
                            }
                            const Vec3 retryToCamera =
                                view.camera.worldToCamera.center() - world;
                            const double retryDistance = norm(retryToCamera);
                            if (!(retryDistance > 0.0)) {
                                continue;
                            }
                            const double geometricIncidence =
                                dot(geometricUnitRetry, retryToCamera / retryDistance);
                            if (!(geometricIncidence >= options.minIncidenceCos)) {
                                continue;
                            }
                            const auto evaluation =
                                evaluateView(view, world, awNormal, options, &context);
                            if (evaluation.reason != Visibility::visible) {
                                continue;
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
                                    static_cast<double>(view.confidence[static_cast<std::size_t>(
                                                                  pixelY) *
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
                                        const auto neighbour =
                                            project(view.camera, world + *step);
                                        if (!neighbour.valid) {
                                            continue;
                                        }
                                        const double du = neighbour.u - evaluation.projected.u;
                                        const double dv = neighbour.v - evaluation.projected.v;
                                        measured =
                                            std::max(measured, std::sqrt(du * du + dv * dv));
                                        any = true;
                                    }
                                    return any && measured > 0.0 ? measured : 1.0;
                                }();

                            const auto& level = view.pyramid->levels[choosePyramidLevel(
                                *view.pyramid, footprint)];
                            const double levelU =
                                (evaluation.projected.u + 0.5) / level.scaleX - 0.5;
                            const double levelV =
                                (evaluation.projected.v + 0.5) / level.scaleY - 0.5;
                            Vec3 colour;
                            if (!sampleBilinear(level.image, levelU, levelV, colour)) {
                                continue;
                            }
                            colour = colour * view.exposureScale;
                            candidates.push_back({static_cast<std::uint32_t>(viewIndex), weight,
                                                  evaluation.incidence, footprint, colour});
                        }
                    }
                    if (candidates.empty()) {
                        ++local.noViewTexels;
                        continue;
                    }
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

    // Chart of every atlas vertex, resolved from the layout: a vertex belongs to
    // the chart of the first triangle slot that uses it. Seam levelling and the
    // gutter pass both need it, and neither depends on the other.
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

    // Seam leveling: the two atlas copies of one source vertex observe the same
    // surface point through different charts, so their colours must agree once
    // each chart carries its own linear gain. The correspondence is exact
    // because AtlasLayout::vertices keeps sourceVertex. The error is measured
    // whether or not levelling runs, so a bake with the feature off still reports
    // the seam it left in place.
    std::vector<SeamPair> seamPairs;
    std::vector<double> seamGains(layout.charts.size(), 1.0);
    std::vector<InstrFill> instrFills;
    // The error is measured on the stored colours, so it always uses unit gains:
    // gains that have already been applied must not be applied a second time.
    const std::vector<double> unityGains(layout.charts.size(), 1.0);
    if (layout.charts.size() > 1) {
        std::size_t skippedPairs = 0;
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
                if (texture.valid[texelLeft] == 0 || texture.gutter[texelLeft] != 0 ||
                    texelChart[texelLeft] != chartLeft) {
                    // An unobserved or padding-only side is not a colour
                    // observation; levelling towards it is how a levelling pass
                    // makes a seam worse.
                    ++skippedPairs;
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
                    if (texture.valid[texelRight] == 0 || texture.gutter[texelRight] != 0 ||
                        texelChart[texelRight] != chartRight) {
                        ++skippedPairs;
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

        local.seamPairs = seamPairs.size();
        local.seamPairsSkipped = skippedPairs;
        local.seamColourErrorBefore = seamColourError(seamPairs, texture, unityGains);
        local.seamColourError = local.seamColourErrorBefore;
        if (options.levelSeams && !seamPairs.empty() && options.seamLevelIterations > 0) {
            seamGains = solveSeamGains(seamPairs, texture, layout.charts.size(),
                                       options.seamLevelIterations);
            seamGains = refineSeamGains(seamPairs, texture, seamGains,
                                        options.seamLevelIterations);
            // A gain field is only worth keeping when it is measurably better: the
            // error the fit predicts is the same measure that is reported, so an
            // estimate that would leave the seam as bad or worse is dropped and the
            // charts keep unit gains. Levelling must never make the thing it
            // measures worse.
            const double predicted = seamColourError(seamPairs, texture, seamGains);
            if (predicted < local.seamColourErrorBefore) {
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
                        pixel[channel] =
                            static_cast<float>(static_cast<double>(pixel[channel]) * gain);
                    }
                }
                // Measured on the stored colours rather than on the prediction, so
                // the reported number is the seam the texture carries, not the one
                // float rounding was expected to leave.
                local.seamColourError = seamColourError(seamPairs, texture, unityGains);
            } else {
                seamGains.assign(seamGains.size(), 1.0);
            }
        }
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
            std::size_t sourceTexel = 0;
            std::uint32_t sourceChart = kNoChart;
            std::uint32_t phase = 0;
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
                    std::size_t sourceTexel = texelCount;
                    std::uint32_t sourceChart = kNoChart;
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
                                sourceTexel = neighbour;
                                sourceChart = texture.valid[neighbour] != 0
                                              ? texelChart[neighbour]
                                              : filledChart[neighbour];
                            }
                        }
                    }
                    if (source == nullptr) {
                        continue;
                    }
                    round.push_back({texel, {source[0], source[1], source[2]}, chart,
                                     sourceTexel, sourceChart, 0});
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
                instrFills.push_back({fill.texel, fill.chart, fill.sourceTexel,
                                      fill.sourceChart, fill.phase});
            }
        }

        // Every texel a mesh vertex UV samples has to carry a colour, because a
        // consumer reads one texel per vertex and a boundary vertex samples the
        // first texel on or just outside its chart rectangle, where the centre is
        // outside every UV triangle and no view ever wrote one. The ring above
        // usually reaches those; this pass guarantees it, copying the nearest
        // coloured texel of the vertex's own chart and never writing a texel a
        // chart triangle covers, so a hole inside a chart stays a hole.
        std::vector<Fill> pending;
        const auto texelUnderUv = [&layout](const Uv& uv) {
            // The consumer convention: scale, truncate, clamp to the atlas.
            const auto x = std::clamp<std::int64_t>(
                static_cast<std::int64_t>(uv.u * static_cast<float>(layout.width)), 0,
                static_cast<std::int64_t>(layout.width) - 1);
            const auto y = std::clamp<std::int64_t>(
                static_cast<std::int64_t>(uv.v * static_cast<float>(layout.height)), 0,
                static_cast<std::int64_t>(layout.height) - 1);
            return static_cast<std::size_t>(y) * layout.width + static_cast<std::size_t>(x);
        };
        for (std::size_t index = 0; index < layout.vertices.size(); ++index) {
            const std::uint32_t chart = vertexChart[index];
            if (chart == kNoChart) {
                continue;
            }
            const std::size_t texel = texelUnderUv(layout.vertices[index].uv);
            if (texture.valid[texel] != 0 || texture.gutter[texel] != 0 || covered[texel] != 0) {
                continue;
            }
            const auto x = static_cast<std::int64_t>(texel % layout.width);
            const auto y = static_cast<std::int64_t>(texel / layout.width);
            const float* source = nullptr;
            std::size_t sourceTexel = texelCount;
            std::uint32_t sourceChart = kNoChart;
            std::int64_t bestDistance = std::numeric_limits<std::int64_t>::max();
            for (std::int64_t dy = -kVertexPadReach; dy <= kVertexPadReach; ++dy) {
                for (std::int64_t dx = -kVertexPadReach; dx <= kVertexPadReach; ++dx) {
                    const std::int64_t nx = x + dx;
                    const std::int64_t ny = y + dy;
                    if (nx < 0 || ny < 0 || nx >= static_cast<std::int64_t>(layout.width) ||
                        ny >= static_cast<std::int64_t>(layout.height)) {
                        continue;
                    }
                    const std::int64_t distance = dx * dx + dy * dy;
                    if (distance >= bestDistance) {
                        continue;
                    }
                    const std::size_t neighbour =
                        static_cast<std::size_t>(ny) * layout.width + static_cast<std::size_t>(nx);
                    // Only a texel this chart owns: padding may never take colour
                    // from a chart it does not belong to.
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
                    const float* candidate = texture.rgb.data() + neighbour * 3;
                    source = candidate;
                    sourceTexel = neighbour;
                    sourceChart = texture.valid[neighbour] != 0
                                  ? texelChart[neighbour]
                                  : filledChart[neighbour];
                    bestDistance = distance;
                }
            }
            if (source == nullptr) {
                // Nothing of this chart is close enough to be its padding; the
                // vertex stays uncoloured rather than taking a stranger's colour.
                continue;
            }
            pending.push_back({texel, {source[0], source[1], source[2]}, chart,
                               sourceTexel, sourceChart, 1});
        }
        for (const auto& fill : pending) {
            // A texel two vertices share is written once, from the first vertex in
            // layout order, so the padding does not depend on traversal state.
            if (texture.gutter[fill.texel] != 0 || texture.valid[fill.texel] != 0) {
                continue;
            }
            float* pixel = texture.rgb.data() + fill.texel * 3;
            pixel[0] = static_cast<float>(fill.colour.x);
            pixel[1] = static_cast<float>(fill.colour.y);
            pixel[2] = static_cast<float>(fill.colour.z);
            texture.gutter[fill.texel] = 1;
            ++local.gutterTexels;
            instrFills.push_back({fill.texel, fill.chart, fill.sourceTexel,
                                  fill.sourceChart, fill.phase});
        }
    }

    if (options.levelSeams) {
        if (const char* instrumentPath = std::getenv("W102_INSTRUMENT_PATH");
            instrumentPath != nullptr && instrumentPath[0] != '\0') {
            writeInstrumentFile(instrumentPath, seamGains, seamPairs, instrFills,
                                layout.width, layout.height);
        }
    }

    return finish();
}

} // namespace arcmesh
