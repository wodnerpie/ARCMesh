#include "geometry/raster.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

constexpr double kAmbient = 0.25;
constexpr float kMagenta[3] = {1.0f, 0.0f, 1.0f};
// Distinguishable tints cycled over charts when seams are emphasised.
constexpr float kChartTints[6][3] = {
    {1.0f, 0.35f, 0.35f}, {0.35f, 1.0f, 0.35f}, {0.35f, 0.55f, 1.0f},
    {1.0f, 0.90f, 0.30f}, {0.85f, 0.40f, 1.0f}, {0.30f, 0.95f, 0.95f},
};

struct ClipVertex {
    Vec3 camera;
    Vec3 normal;
    double u = 0.0;
    double v = 0.0;
};

// Divided-by-w the vertex form: 1/z, normal/z, uv/z and world/z are the
// quantities that interpolate linearly across a projected triangle.
struct ScreenVertex {
    double x = 0.0; // pinhole pixel coordinates, v downwards
    double y = 0.0;
    double invZ = 0.0;
    Vec3 normalOverZ;
    Vec3 worldOverZ;
    double uOverZ = 0.0;
    double vOverZ = 0.0;
};

// A triangle edge with its endpoints in a canonical order. Two triangles that
// share an edge then evaluate the same expression on the same values, so the
// shared edge is exactly zero in both and the top-left rule hands it to one of
// them. Without that, one rounding difference could cover a pixel twice.
struct Edge {
    double ax = 0.0;
    double ay = 0.0;
    double bx = 0.0;
    double by = 0.0;
    double sign = 1.0;   // +1 when the winding runs a -> b
    bool topLeft = false;

    [[nodiscard]] double evaluate(double px, double py) const
    {
        return sign * ((bx - ax) * (py - ay) - (by - ay) * (px - ax));
    }
};

// Winding is normalised to a negative screen area before edges are classified, so
// "top" and "left" are one fixed rule: with v downwards and the interior on the left
// of travel, an edge belongs to the pixel centres it passes through when it runs
// downwards or exactly leftwards along the top. Reversing the edge flips both tests,
// so a shared edge is claimed by exactly one of the two triangles.
[[nodiscard]] Edge makeEdge(const ScreenVertex& a, const ScreenVertex& b)
{
    Edge edge;
    const bool forward = a.x < b.x || (a.x == b.x && a.y < b.y);
    edge.ax = forward ? a.x : b.x;
    edge.ay = forward ? a.y : b.y;
    edge.bx = forward ? b.x : a.x;
    edge.by = forward ? b.y : a.y;
    edge.sign = forward ? 1.0 : -1.0;
    const double dx = b.x - a.x;
    const double dy = b.y - a.y;
    edge.topLeft = dy > 0.0 || (dy == 0.0 && dx < 0.0);
    return edge;
}

// Pixel centres in the pinhole image the intrinsics describe: integer
// coordinates (camera.h), so a pinhole centre is (x, y) itself. Distortion bends
// straight lines, so edges are straight only before it: the rasteriser tests
// pinhole coordinates and looks up where each pixel centre falls in that space,
// which is exact for any invertible distortion model and free for a pinhole camera.
// A distorted centre can lie outside the [0, width-1] x [0, height-1] extent and
// far from its own pixel index, so the centre table also records the finite
// centre range and displacement ranges the rasteriser's bounding box needs:
// a pixel whose centre can fall in a triangle's pinhole bounding box must lie
// in that box shifted by the displacement range (per row, when available).
class PixelCentres {
public:
    explicit PixelCentres(const Camera& camera)
        : width_(camera.width), identity_(camera.intrinsics.model == CameraModel::pinhole)
    {
        if (identity_) {
            if (camera.width > 0 && camera.height > 0) {
                minCentreX_ = 0.0;
                maxCentreX_ = static_cast<double>(camera.width - 1);
                minCentreY_ = 0.0;
                maxCentreY_ = static_cast<double>(camera.height - 1);
            }
            return;
        }
        const auto& intrinsics = camera.intrinsics;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double infinity = std::numeric_limits<double>::infinity();
        values_.resize(static_cast<std::size_t>(camera.width) * camera.height);
        minCentreX_ = infinity;
        maxCentreX_ = -infinity;
        minCentreY_ = infinity;
        maxCentreY_ = -infinity;
        minOffsetX_ = infinity;
        maxOffsetX_ = -infinity;
        minOffsetY_ = infinity;
        maxOffsetY_ = -infinity;
        const std::size_t rowCount = static_cast<std::size_t>(camera.height);
        rowMinCentreY_.assign(rowCount, infinity);
        rowMaxCentreY_.assign(rowCount, -infinity);
        rowMinOffsetX_.assign(rowCount, infinity);
        rowMaxOffsetX_.assign(rowCount, -infinity);
        for (std::uint32_t y = 0; y < camera.height; ++y) {
            for (std::uint32_t x = 0; x < camera.width; ++x) {
                const double distortedX = (static_cast<double>(x) - intrinsics.cx) /
                                          intrinsics.fx;
                const double distortedY = (static_cast<double>(y) - intrinsics.cy) /
                                          intrinsics.fy;
                bool valid = false;
                const Vec2 normalized =
                    undistortNormalized(intrinsics, {distortedX, distortedY}, valid);
                Vec2& value = values_[static_cast<std::size_t>(y) * camera.width + x];
                // A pixel whose ray cannot be inverted stays outside every triangle.
                value = valid ? Vec2{intrinsics.fx * normalized.x + intrinsics.cx,
                                     intrinsics.fy * normalized.y + intrinsics.cy}
                              : Vec2{nan, nan};
                if (valid && std::isfinite(value.x) && std::isfinite(value.y)) {
                    const double offsetX = value.x - static_cast<double>(x);
                    const double offsetY = value.y - static_cast<double>(y);
                    minCentreX_ = std::min(minCentreX_, value.x);
                    maxCentreX_ = std::max(maxCentreX_, value.x);
                    minCentreY_ = std::min(minCentreY_, value.y);
                    maxCentreY_ = std::max(maxCentreY_, value.y);
                    minOffsetX_ = std::min(minOffsetX_, offsetX);
                    maxOffsetX_ = std::max(maxOffsetX_, offsetX);
                    minOffsetY_ = std::min(minOffsetY_, offsetY);
                    maxOffsetY_ = std::max(maxOffsetY_, offsetY);
                    const std::size_t row = static_cast<std::size_t>(y);
                    rowMinCentreY_[row] = std::min(rowMinCentreY_[row], value.y);
                    rowMaxCentreY_[row] = std::max(rowMaxCentreY_[row], value.y);
                    rowMinOffsetX_[row] = std::min(rowMinOffsetX_[row], offsetX);
                    rowMaxOffsetX_[row] = std::max(rowMaxOffsetX_[row], offsetX);
                    seenCentre_ = true;
                }
            }
        }
        if (!seenCentre_) {
            minCentreX_ = 0.0;
            maxCentreX_ = 0.0;
            minCentreY_ = 0.0;
            maxCentreY_ = 0.0;
            minOffsetX_ = 0.0;
            maxOffsetX_ = 0.0;
            minOffsetY_ = 0.0;
            maxOffsetY_ = 0.0;
        }
    }

    [[nodiscard]] Vec2 at(std::uint32_t x, std::uint32_t y) const
    {
        if (identity_) {
            return {static_cast<double>(x), static_cast<double>(y)};
        }
        return values_[static_cast<std::size_t>(y) * width_ + x];
    }

    [[nodiscard]] double minCentreX() const { return minCentreX_; }
    [[nodiscard]] double maxCentreX() const { return maxCentreX_; }
    [[nodiscard]] double minCentreY() const { return minCentreY_; }
    [[nodiscard]] double maxCentreY() const { return maxCentreY_; }
    [[nodiscard]] double minOffsetX() const { return minOffsetX_; }
    [[nodiscard]] double maxOffsetX() const { return maxOffsetX_; }
    [[nodiscard]] double minOffsetY() const { return minOffsetY_; }
    [[nodiscard]] double maxOffsetY() const { return maxOffsetY_; }
    [[nodiscard]] bool hasRowRanges() const { return !rowMinCentreY_.empty(); }
    [[nodiscard]] double rowMinCentreY(std::uint32_t y) const
    {
        return rowMinCentreY_[static_cast<std::size_t>(y)];
    }
    [[nodiscard]] double rowMaxCentreY(std::uint32_t y) const
    {
        return rowMaxCentreY_[static_cast<std::size_t>(y)];
    }
    [[nodiscard]] double rowMinOffsetX(std::uint32_t y) const
    {
        return rowMinOffsetX_[static_cast<std::size_t>(y)];
    }
    [[nodiscard]] double rowMaxOffsetX(std::uint32_t y) const
    {
        return rowMaxOffsetX_[static_cast<std::size_t>(y)];
    }

private:
    std::uint32_t width_ = 0;
    bool identity_ = true;
    bool seenCentre_ = false;
    double minCentreX_ = 0.0;
    double maxCentreX_ = 0.0;
    double minCentreY_ = 0.0;
    double maxCentreY_ = 0.0;
    double minOffsetX_ = 0.0;
    double maxOffsetX_ = 0.0;
    double minOffsetY_ = 0.0;
    double maxOffsetY_ = 0.0;
    std::vector<Vec2> values_;
    std::vector<double> rowMinCentreY_;
    std::vector<double> rowMaxCentreY_;
    std::vector<double> rowMinOffsetX_;
    std::vector<double> rowMaxOffsetX_;
};

struct SurfaceAttributes {
    // Per source triangle: the atlas UV of each corner, in source corner order.
    std::vector<std::array<Uv, 3>> uv;
    std::vector<std::uint8_t> uvValid;
    std::vector<std::array<float, 3>> tint; // empty: no seam emphasis
};

struct Fragment {
    Vec3 world;
    Vec3 normal;
    double u = 0.0;
    double v = 0.0;
    bool mapped = false; // the triangle has an atlas UV
};

// Bilinear atlas sample, v downwards, clamped at the edges. Returns false when the
// nearest texel is invalid: a hole must never read as black paint, and it must not
// be averaged away by its neighbours either. Valid taps are renormalised so an
// observed texel does not darken towards a hole.
// Bilinear atlas sample, v downwards, clamped at the edges. Returns false only for a
// texel that is neither observed nor gutter padding: a gutter texel holds a colour the
// bake copied from an observed texel, so it must render that colour, and only a true
// hole becomes magenta. Valid taps are renormalised so an observed texel does not
// darken towards a hole.
[[nodiscard]] bool sampleAtlas(const Texture& texture, double u, double v, float out[3])
{
    const std::uint32_t width = texture.width;
    const std::uint32_t height = texture.height;
    if (width == 0 || height == 0 || texture.rgb.size() != texture.texelCount() * 3 ||
        texture.valid.size() != texture.texelCount()) {
        return false;
    }
    const bool hasGutter = texture.gutter.size() == texture.texelCount();
    const auto usable = [&](std::size_t texel) {
        return texture.valid[texel] != 0 || (hasGutter && texture.gutter[texel] != 0);
    };
    const double x = u * static_cast<double>(width) - 0.5;
    const double y = v * static_cast<double>(height) - 0.5;
    const auto clampIndex = [](double value, std::uint32_t extent) {
        const auto index = static_cast<std::int64_t>(std::floor(value + 0.5));
        return static_cast<std::uint32_t>(
            std::min<std::int64_t>(std::max<std::int64_t>(index, 0),
                                   static_cast<std::int64_t>(extent) - 1));
    };
    if (!usable(static_cast<std::size_t>(clampIndex(y, height)) * width +
                clampIndex(x, width))) {
        return false;
    }
    const double floorX = std::floor(x);
    const double floorY = std::floor(y);
    const double fractionX = x - floorX;
    const double fractionY = y - floorY;
    const auto tap = [&](double cellX, double cellY, std::uint32_t& outX, std::uint32_t& outY) {
        const auto ix = static_cast<std::int64_t>(cellX);
        const auto iy = static_cast<std::int64_t>(cellY);
        outX = static_cast<std::uint32_t>(
            std::min<std::int64_t>(std::max<std::int64_t>(ix, 0),
                                   static_cast<std::int64_t>(width) - 1));
        outY = static_cast<std::uint32_t>(
            std::min<std::int64_t>(std::max<std::int64_t>(iy, 0),
                                   static_cast<std::int64_t>(height) - 1));
    };
    const double weights[4] = {(1.0 - fractionX) * (1.0 - fractionY),
                               fractionX * (1.0 - fractionY),
                               (1.0 - fractionX) * fractionY, fractionX * fractionY};
    const double offsets[4][2] = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}};
    double sum[3] = {0.0, 0.0, 0.0};
    double total = 0.0;
    for (int tapIndex = 0; tapIndex < 4; ++tapIndex) {
        if (weights[tapIndex] <= 0.0) {
            continue;
        }
        std::uint32_t tapX = 0;
        std::uint32_t tapY = 0;
        tap(floorX + offsets[tapIndex][0], floorY + offsets[tapIndex][1], tapX, tapY);
        const std::size_t index = static_cast<std::size_t>(tapY) * width + tapX;
        if (!usable(index)) {
            continue;
        }
        const float* colour = texture.rgb.data() + index * 3;
        for (int channel = 0; channel < 3; ++channel) {
            sum[channel] += weights[tapIndex] * static_cast<double>(colour[channel]);
        }
        total += weights[tapIndex];
    }
    if (!(total > 0.0)) {
        return false;
    }
    for (int channel = 0; channel < 3; ++channel) {
        out[channel] = static_cast<float>(sum[channel] / total);
    }
    return true;
}

// Sources the atlas UVs of every source triangle through the layout's charts. A
// triangle whose corners cannot be matched to the chart through sourceVertex gets
// no UV at all and renders as a hole, never with a guessed UV.
[[nodiscard]] SurfaceAttributes bindUvs(const Mesh& mesh, const AtlasLayout& layout,
                                        bool emphasiseSeams)
{
    SurfaceAttributes attributes;
    attributes.uv.assign(mesh.triangles.size(), {});
    attributes.uvValid.assign(mesh.triangles.size(), 0);
    if (emphasiseSeams) {
        attributes.tint.assign(mesh.triangles.size(), {1.0f, 1.0f, 1.0f});
    }
    for (std::size_t chartIndex = 0; chartIndex < layout.charts.size(); ++chartIndex) {
        const AtlasChart& chart = layout.charts[chartIndex];
        const std::uint64_t end = static_cast<std::uint64_t>(chart.firstTriangle) +
                                  chart.triangleCount;
        for (std::uint64_t slot = chart.firstTriangle; slot < end; ++slot) {
            if (slot >= layout.chartTriangles.size() || slot >= layout.triangles.size()) {
                continue;
            }
            const std::uint32_t source = layout.chartTriangles[slot];
            if (source >= mesh.triangles.size()) {
                continue;
            }
            const auto& atlasTriangle = layout.triangles[slot];
            const auto& sourceTriangle = mesh.triangles[source];
            std::array<Uv, 3> uvs{};
            bool matched[3] = {false, false, false};
            bool complete = true;
            for (std::size_t corner = 0; corner < 3 && complete; ++corner) {
                if (atlasTriangle[corner] >= layout.vertices.size()) {
                    complete = false;
                    break;
                }
                const std::uint32_t vertex = layout.vertices[atlasTriangle[corner]].sourceVertex;
                std::size_t target = 3;
                for (std::size_t candidate = 0; candidate < 3; ++candidate) {
                    if (!matched[candidate] && sourceTriangle[candidate] == vertex) {
                        target = candidate;
                        break;
                    }
                }
                if (target == 3) {
                    complete = false;
                    break;
                }
                matched[target] = true;
                uvs[target] = layout.vertices[atlasTriangle[corner]].uv;
            }
            if (!complete) {
                continue;
            }
            attributes.uv[source] = uvs;
            attributes.uvValid[source] = 1;
            if (emphasiseSeams) {
                attributes.tint[source] = {kChartTints[chartIndex % 6][0],
                                           kChartTints[chartIndex % 6][1],
                                           kChartTints[chartIndex % 6][2]};
            }
        }
    }
    return attributes;
}

// Shading sample of the untextured view: normal encoded in the channel values,
// modulated by a Lambert term from the camera axis plus ambient. The light term is
// clamped at zero, so no sample is ever negative and ambient alone is the floor.
void shadeNormal(const Vec3& normal, const Camera& camera, float out[3])
{
    Vec3 cameraNormal = camera.worldToCamera.rotation * normal;
    const double length = norm(cameraNormal);
    if (length > 0.0) {
        cameraNormal = cameraNormal / length;
    }
    const double towardsCamera = std::max(0.0, -cameraNormal.z);
    const double intensity = kAmbient + (1.0 - kAmbient) * towardsCamera;
    for (int channel = 0; channel < 3; ++channel) {
        const double axis = channel == 0 ? cameraNormal.x
                                        : (channel == 1 ? cameraNormal.y : cameraNormal.z);
        out[channel] = static_cast<float>(0.5 * (1.0 + axis) * intensity);
    }
}

template <class Shade>
[[nodiscard]] RenderedView rasterise(const Mesh& mesh, const Camera& camera,
                                     const RasterOptions& options,
                                     const SurfaceAttributes& attributes, Shade shade)
{
    RenderedView view;
    if (camera.width == 0 || camera.height == 0) {
        return view;
    }
    view.width = camera.width;
    view.height = camera.height;
    const std::size_t pixelCount = static_cast<std::size_t>(view.width) * view.height;
    view.rgb.assign(pixelCount * 3, options.background);
    view.depth.assign(pixelCount, 0.0);
    view.coverage.assign(pixelCount, 0);

    const Intrinsics& intrinsics = camera.intrinsics;
    const PixelCentres centres(camera);
    for (std::size_t triangleIndex = 0; triangleIndex < mesh.triangles.size();
         ++triangleIndex) {
        const auto& triangle = mesh.triangles[triangleIndex];
        const bool mapped = triangleIndex < attributes.uvValid.size() &&
                            triangleIndex < attributes.uv.size() &&
                            attributes.uvValid[triangleIndex] != 0;
        const std::array<Uv, 3>* uvs = mapped ? &attributes.uv[triangleIndex] : nullptr;

        ClipVertex polygon[4];
        bool vertexOk = true;
        for (std::size_t corner = 0; corner < 3; ++corner) {
            const std::uint32_t index = triangle[corner];
            if (index >= mesh.vertices.size()) {
                vertexOk = false;
                break;
            }
            const MeshVertex& vertex = mesh.vertices[index];
            polygon[corner].camera = camera.worldToCamera.apply(vertex.position);
            polygon[corner].normal = camera.worldToCamera.rotation * vertex.normal;
            polygon[corner].u = uvs != nullptr ? (*uvs)[corner].u : 0.0;
            polygon[corner].v = uvs != nullptr ? (*uvs)[corner].v : 0.0;
        }
        if (!vertexOk) {
            continue;
        }

        // Clip against the near plane: a vertex at or behind the camera has no
        // screen position, and a triangle that straddles it must be cut, not culled.
        ClipVertex clipped[4];
        int clippedCount = 0;
        for (int corner = 0; corner < 3; ++corner) {
            const ClipVertex& current = polygon[corner];
            const ClipVertex& next = polygon[(corner + 1) % 3];
            const bool currentInside = current.camera.z >= minimumCameraDepth;
            const bool nextInside = next.camera.z >= minimumCameraDepth;
            if (currentInside) {
                clipped[clippedCount++] = current;
            }
            if (currentInside != nextInside) {
                const double denominator = next.camera.z - current.camera.z;
                if (denominator == 0.0) {
                    continue;
                }
                const double t = (minimumCameraDepth - current.camera.z) / denominator;
                ClipVertex intersection;
                intersection.camera = current.camera + (next.camera - current.camera) * t;
                intersection.camera.z = minimumCameraDepth;
                intersection.normal = current.normal + (next.normal - current.normal) * t;
                intersection.u = current.u + (next.u - current.u) * t;
                intersection.v = current.v + (next.v - current.v) * t;
                clipped[clippedCount++] = intersection;
            }
        }
        if (clippedCount < 3) {
            continue;
        }

        for (int fan = 1; fan + 1 < clippedCount; ++fan) {
            const ClipVertex* corners[3] = {&clipped[0], &clipped[fan], &clipped[fan + 1]};
            ScreenVertex screen[3];
            bool projectable = true;
            for (int corner = 0; corner < 3; ++corner) {
                const ClipVertex& source = *corners[corner];
                const double invZ = 1.0 / source.camera.z;
                screen[corner].x = intrinsics.fx * (source.camera.x * invZ) + intrinsics.cx;
                screen[corner].y = intrinsics.fy * (source.camera.y * invZ) + intrinsics.cy;
                screen[corner].invZ = invZ;
                screen[corner].normalOverZ = source.normal * invZ;
                screen[corner].worldOverZ =
                    camera.worldToCamera.applyInverse(source.camera) * invZ;
                screen[corner].uOverZ = source.u * invZ;
                screen[corner].vOverZ = source.v * invZ;
                if (!std::isfinite(screen[corner].x) || !std::isfinite(screen[corner].y) ||
                    !std::isfinite(invZ)) {
                    projectable = false;
                }
            }
            if (!projectable) {
                continue;
            }
            double area2 = (screen[1].x - screen[0].x) * (screen[2].y - screen[0].y) -
                           (screen[1].y - screen[0].y) * (screen[2].x - screen[0].x);
            if (!(area2 != 0.0)) {
                continue;
            }
            const bool frontFacing = area2 < 0.0;
            if (options.backfaceCull && !frontFacing) {
                continue;
            }
            if (!frontFacing) {
                std::swap(screen[1], screen[2]);
                area2 = -area2;
            }
            const Edge edges[3] = {makeEdge(screen[1], screen[2]), makeEdge(screen[2], screen[0]),
                                   makeEdge(screen[0], screen[1])};
            const double minX = std::min({screen[0].x, screen[1].x, screen[2].x});
            const double maxX = std::max({screen[0].x, screen[1].x, screen[2].x});
            const double minY = std::min({screen[0].y, screen[1].y, screen[2].y});
            const double maxY = std::max({screen[0].y, screen[1].y, screen[2].y});
            // Conservative screen box: a pixel can be covered only when its
            // centre lies in this box, and a distorted centre is displaced from
            // its pixel index by a measured range, so the candidate pixel box
            // is the triangle box shifted by that range (per row for x). For a
            // pinhole camera the ranges are zero and the centre range is the
            // integer extent [0, width-1] x [0, height-1].
            if (!(maxX >= centres.minCentreX() && minX <= centres.maxCentreX() &&
                  maxY >= centres.minCentreY() && minY <= centres.maxCentreY())) {
                continue;
            }
            const auto clampToPixel = [](double value, std::uint32_t extent) {
                return static_cast<std::uint32_t>(std::min<double>(
                    std::max<double>(value, 0.0), static_cast<double>(extent) - 1.0));
            };
            const auto firstX = clampToPixel(std::floor(minX - centres.maxOffsetX()), view.width);
            const auto lastX = clampToPixel(std::ceil(maxX - centres.minOffsetX()), view.width);
            const auto firstY = clampToPixel(std::floor(minY - centres.maxOffsetY()), view.height);
            const auto lastY = clampToPixel(std::ceil(maxY - centres.minOffsetY()), view.height);
            const double inverseArea = 1.0 / area2;
            for (std::uint32_t y = firstY; y <= lastY; ++y) {
                std::uint32_t rowFirstX = firstX;
                std::uint32_t rowLastX = lastX;
                if (centres.hasRowRanges()) {
                    if (maxY < centres.rowMinCentreY(y) || minY > centres.rowMaxCentreY(y)) {
                        continue;
                    }
                    rowFirstX = clampToPixel(std::floor(minX - centres.rowMaxOffsetX(y)), view.width);
                    rowLastX = clampToPixel(std::ceil(maxX - centres.rowMinOffsetX(y)), view.width);
                }
                for (std::uint32_t x = rowFirstX; x <= rowLastX; ++x) {
                    const Vec2 centre = centres.at(x, y);
                    if (!std::isfinite(centre.x) || !std::isfinite(centre.y)) {
                        continue;
                    }
                    double values[3];
                    bool inside = true;
                    for (int edge = 0; edge < 3 && inside; ++edge) {
                        values[edge] = edges[edge].evaluate(centre.x, centre.y);
                        if (!(values[edge] <= 0.0)) {
                            inside = false;
                        } else if (values[edge] == 0.0 && !edges[edge].topLeft) {
                            inside = false;
                        }
                    }
                    if (!inside) {
                        continue;
                    }
                    const double lambda0 = values[0] * inverseArea;
                    const double lambda1 = values[1] * inverseArea;
                    const double lambda2 = values[2] * inverseArea;
                    const double invZ = lambda0 * screen[0].invZ + lambda1 * screen[1].invZ +
                                        lambda2 * screen[2].invZ;
                    if (!(invZ > 0.0)) {
                        continue;
                    }
                    const double depth = 1.0 / invZ;
                    const std::size_t index = static_cast<std::size_t>(y) * view.width + x;
                    if (view.coverage[index] != 0 && !(depth < view.depth[index])) {
                        continue;
                    }
                    Fragment fragment;
                    fragment.world = (screen[0].worldOverZ * lambda0 +
                                      screen[1].worldOverZ * lambda1 +
                                      screen[2].worldOverZ * lambda2) /
                                     invZ;
                    fragment.normal = (screen[0].normalOverZ * lambda0 +
                                       screen[1].normalOverZ * lambda1 +
                                       screen[2].normalOverZ * lambda2) /
                                      invZ;
                    fragment.u = (lambda0 * screen[0].uOverZ + lambda1 * screen[1].uOverZ +
                                  lambda2 * screen[2].uOverZ) /
                                 invZ;
                    fragment.v = (lambda0 * screen[0].vOverZ + lambda1 * screen[1].vOverZ +
                                  lambda2 * screen[2].vOverZ) /
                                 invZ;
                    fragment.mapped = mapped;
                    float colour[3];
                    shade(fragment, colour);
                    if (!attributes.tint.empty() && triangleIndex < attributes.tint.size()) {
                        const auto& tint = attributes.tint[triangleIndex];
                        for (int channel = 0; channel < 3; ++channel) {
                            colour[channel] *= tint[channel];
                        }
                    }
                    for (int channel = 0; channel < 3; ++channel) {
                        view.rgb[index * 3 + channel] = colour[channel];
                    }
                    view.depth[index] = depth;
                    view.coverage[index] = 1;
                }
            }
        }
    }
    return view;
}

void fillMagenta(float out[3])
{
    out[0] = kMagenta[0];
    out[1] = kMagenta[1];
    out[2] = kMagenta[2];
}

} // namespace

bool sampleAtlasBilinear(const Texture& texture, double u, double v, float out[3])
{
    return sampleAtlas(texture, u, v, out);
}

RenderedView renderTextured(const Mesh& mesh, const AtlasLayout& layout, const Texture& texture,
                            const Camera& camera, const RasterOptions& options)
{
    const SurfaceAttributes attributes = bindUvs(mesh, layout, options.emphasiseSeams);
    return rasterise(mesh, camera, options, attributes,
                     [&texture](const Fragment& fragment, float out[3]) {
                         if (!fragment.mapped ||
                             !sampleAtlas(texture, fragment.u, fragment.v, out)) {
                             fillMagenta(out);
                         }
                     });
}

RenderedView renderUntextured(const Mesh& mesh, const Camera& camera,
                              const RasterOptions& options)
{
    SurfaceAttributes attributes;
    return rasterise(mesh, camera, options, attributes,
                     [&camera](const Fragment& fragment, float out[3]) {
                         shadeNormal(fragment.normal, camera, out);
                     });
}

RenderedView renderSurfaceNormals(const Mesh& mesh, const Camera& camera,
                                  const RasterOptions& options)
{
    SurfaceAttributes attributes;
    return rasterise(mesh, camera, options, attributes,
                     [](const Fragment& fragment, float out[3]) {
                         // fragment.normal is the interpolated camera-frame normal.
                         const double length = norm(fragment.normal);
                         if (length > 1e-12 && std::isfinite(length)) {
                             const Vec3 unit = fragment.normal / length;
                             out[0] = static_cast<float>(unit.x);
                             out[1] = static_cast<float>(unit.y);
                             out[2] = static_cast<float>(unit.z);
                         } else {
                             out[0] = out[1] = out[2] = 0.0f;
                         }
                     });
}

// Synthetic rig ---------------------------------------------------------------------

namespace {

constexpr double kGoldenAngle = 2.39996322972865332; // pi * (3 - sqrt(5))
constexpr double kPinnedPi = 3.14159265358979323846;

struct RigFrame {
    Vec3 centre;
    double radius = 0.0;
};

[[nodiscard]] RigFrame rigFrame(const Mesh& mesh)
{
    RigFrame frame;
    if (mesh.vertices.empty()) {
        throw std::invalid_argument("The synthetic rig needs a mesh with vertices.");
    }
    Vec3 lower = mesh.vertices.front().position;
    Vec3 upper = lower;
    for (const auto& vertex : mesh.vertices) {
        lower.x = std::min(lower.x, vertex.position.x);
        lower.y = std::min(lower.y, vertex.position.y);
        lower.z = std::min(lower.z, vertex.position.z);
        upper.x = std::max(upper.x, vertex.position.x);
        upper.y = std::max(upper.y, vertex.position.y);
        upper.z = std::max(upper.z, vertex.position.z);
    }
    frame.centre = (lower + upper) * 0.5;
    for (const auto& vertex : mesh.vertices) {
        frame.radius = std::max(frame.radius, norm(vertex.position - frame.centre));
    }
    if (!(frame.radius > 0.0)) {
        throw std::invalid_argument("The synthetic rig needs a mesh with a positive extent.");
    }
    return frame;
}

[[nodiscard]] double coordinate(const Vec3& value, std::uint8_t axis)
{
    return axis == 0 ? value.x : (axis == 1 ? value.y : value.z);
}

} // namespace

std::array<std::uint8_t, 2> syntheticAxes(const Mesh& mesh)
{
    const RigFrame frame = rigFrame(mesh);
    double extent[3] = {0.0, 0.0, 0.0};
    for (const auto& vertex : mesh.vertices) {
        for (std::uint8_t axis = 0; axis < 3; ++axis) {
            extent[axis] = std::max(extent[axis],
                                    std::fabs(coordinate(vertex.position, axis) -
                                              coordinate(frame.centre, axis)));
        }
    }
    std::array<std::uint8_t, 3> order{0, 1, 2};
    std::stable_sort(order.begin(), order.end(), [&extent](std::uint8_t left, std::uint8_t right) {
        return extent[left] > extent[right];
    });
    return {order[0], order[1]};
}

double syntheticAlbedo(const Vec3& world, std::array<std::uint8_t, 2> axes,
                       const SyntheticRigOptions& options)
{
    if (options.nonrepeatingTexture) {
        // Deterministic nonrepeating texture: splitmix64 hash of the integer cell at
        // cellsPerUnit in all three world axes, mapped to [0.1, 0.9] (the same span the
        // checkerboard covers). A pure function of the world point, so every view sees
        // the same surface pattern.
        const double s = options.cellsPerUnit;
        const std::int64_t cell[3] = {static_cast<std::int64_t>(std::floor(world.x * s)),
                                      static_cast<std::int64_t>(std::floor(world.y * s)),
                                      static_cast<std::int64_t>(std::floor(world.z * s))};
        std::uint64_t h = 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < 3; ++i) {
            std::uint64_t z = static_cast<std::uint64_t>(cell[i]) + 0x9E3779B97F4A7C15ULL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            h = (h ^ (z ^ (z >> 31))) * 0x2545F4914F6CDD1DULL;
        }
        return 0.1 + 0.8 * static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
    }
    const double first = coordinate(world, axes[0]) * options.cellsPerUnit;
    const double second = coordinate(world, axes[1]) * options.cellsPerUnit;
    const auto cell = [](double value) { return static_cast<std::int64_t>(std::floor(value)); };
    const std::int64_t parity = cell(first) + cell(second);
    const bool dark = ((parity % 2) + 2) % 2 != 0;
    const double checker = dark ? -1.0 : 1.0;
    // Two cycles per world unit along the diagonal: slow enough that one cell holds
    // almost one value, which is what makes the board checkable in atlas space.
    const double modulation =
        options.modulationAmplitude *
        std::sin(2.0 * kPinnedPi * 2.0 * (coordinate(world, axes[0]) + coordinate(world, axes[1])));
    return std::clamp(0.5 + 0.4 * checker + modulation, 0.0, 1.0);
}

std::vector<Camera> syntheticCameras(const Mesh& mesh, const SyntheticRigOptions& options)
{
    if (options.viewCount == 0) {
        throw std::invalid_argument("The synthetic rig needs at least one view.");
    }
    if (options.width == 0 || options.height == 0) {
        throw std::invalid_argument("Synthetic view dimensions must be positive.");
    }
    if (!(options.coverageFraction > 0.0) || options.coverageFraction >= 1.0) {
        throw std::invalid_argument("Synthetic coverage must be in (0, 1).");
    }
    if (!(options.distanceFactor > 1.0)) {
        throw std::invalid_argument("Synthetic cameras must sit outside the bounding sphere.");
    }
    const RigFrame frame = rigFrame(mesh);
    const double distance = options.distanceFactor * frame.radius;
    // A sphere of radius r at distance d covers tan(asin(r / d)) of the half image, so
    // this focal length puts its silhouette at exactly the requested fraction.
    const double silhouette =
        std::sqrt(distance * distance / (frame.radius * frame.radius) - 1.0);
    const double focal = options.coverageFraction *
                         (0.5 * static_cast<double>(std::min(options.width, options.height))) *
                         silhouette;
    std::vector<Camera> cameras;
    cameras.reserve(options.viewCount);
    for (std::uint32_t view = 0; view < options.viewCount; ++view) {
        // Fibonacci sphere: one latitude per view, longitudes on the golden angle, so the
        // positions are spread and identical for the same count on every run.
        const double fraction = (static_cast<double>(view) + 0.5) /
                                static_cast<double>(options.viewCount);
        const double cosTheta = 1.0 - 2.0 * fraction;
        const double sinTheta = std::sqrt(std::max(0.0, 1.0 - cosTheta * cosTheta));
        const double phi = static_cast<double>(view) * kGoldenAngle;
        const Vec3 direction{sinTheta * std::cos(phi), cosTheta, sinTheta * std::sin(phi)};
        const Vec3 eye = frame.centre + direction * distance;

        const Vec3 forward = normalized(frame.centre - eye);
        Vec3 up{0.0, 1.0, 0.0};
        Vec3 right = cross(forward, up);
        if (norm(right) < 1e-6) {
            right = cross(forward, Vec3{1.0, 0.0, 0.0});
        }
        right = normalized(right);
        const Vec3 down = cross(forward, right); // x cross y = z keeps the frame right-handed
        Camera camera;
        camera.id = view + 1;
        camera.width = options.width;
        camera.height = options.height;
        camera.intrinsics.model = CameraModel::pinhole;
        camera.intrinsics.fx = focal;
        camera.intrinsics.fy = focal;
        camera.intrinsics.cx = 0.5 * static_cast<double>(options.width);
        camera.intrinsics.cy = 0.5 * static_cast<double>(options.height);
        camera.worldToCamera.rotation =
            Mat3{{right.x, right.y, right.z, down.x, down.y, down.z, forward.x, forward.y,
                  forward.z}};
        camera.worldToCamera.translation = -(camera.worldToCamera.rotation * eye);
        cameras.push_back(camera);
    }
    return cameras;
}

LinearImage syntheticViewImage(const Mesh& mesh, const Camera& camera,
                               std::array<std::uint8_t, 2> axes,
                               const SyntheticRigOptions& options)
{
    LinearImage image;
    image.width = camera.width;
    image.height = camera.height;
    image.rgba.assign(image.pixelCount() * 4, 0.0f);
    if (image.pixelCount() == 0) {
        return image;
    }
    const RenderedView depth = renderUntextured(mesh, camera);
    for (std::uint32_t y = 0; y < camera.height; ++y) {
        for (std::uint32_t x = 0; x < camera.width; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * camera.width + x;
            if (depth.coverage[index] == 0) {
                continue; // alpha stays 0: nothing was observed here
            }
            const UnprojectedPoint point =
                unproject(camera, static_cast<double>(x), static_cast<double>(y),
                          depth.depth[index]);
            if (!point.valid) {
                continue;
            }
            const auto value = static_cast<float>(syntheticAlbedo(point.world, axes, options));
            float* pixel = image.rgba.data() + index * 4;
            pixel[0] = value;
            pixel[1] = value;
            pixel[2] = value;
            pixel[3] = 1.0f;
        }
    }
    return image;
}

} // namespace arcmesh
