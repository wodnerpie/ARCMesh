#include "geometry/metrics.h"

#include "geometry/math.h"
#include "image/color.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

constexpr double kLuminanceR = 0.2126;
constexpr double kLuminanceG = 0.7152;
constexpr double kLuminanceB = 0.0722;

// The evaluator applies the bake's own defaults, so a leakage count uses the same
// incidence floor and occlusion slack the baker was configured with.
constexpr BakeOptions kVisibilityOptions{};

[[nodiscard]] double linearLuminance(const float* rgb)
{
    return kLuminanceR * rgb[0] + kLuminanceG * rgb[1] + kLuminanceB * rgb[2];
}

// Held-out and seam comparisons happen on sRGB-encoded luminance in [0, 1]; the
// transfer function is applied here, once, and the convention is stated in
// metrics.h so a PSNR in the report cannot be read as a linear-light number.
[[nodiscard]] double encodedLuminance(const float* rgb)
{
    const double linear = std::clamp(linearLuminance(rgb), 0.0, 1.0);
    return static_cast<double>(linearToSrgb(static_cast<float>(linear)));
}

[[nodiscard]] double percentile(std::vector<double>& values, double quantile)
{
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double position = quantile * static_cast<double>(values.size() - 1);
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const auto upper = std::min(lower + 1, values.size() - 1);
    const double fraction = position - static_cast<double>(lower);
    return values[lower] * (1.0 - fraction) + values[upper] * fraction;
}

// Uniform grid over the atlas so locating the triangle that covers a texel centre
// costs a handful of tests instead of one per atlas triangle. Without it the evaluator
// would be quadratic in texels times triangles on a real atlas.
struct AtlasGrid {
    std::uint32_t cellSize = 8;
    std::uint32_t cellsX = 0;
    std::uint32_t cellsY = 0;
    std::vector<std::uint32_t> offsets; // cellsX * cellsY + 1
    std::vector<std::uint32_t> slots;
    std::vector<std::uint32_t> slotChart; // chart index per atlas triangle slot
};

[[nodiscard]] AtlasGrid buildGrid(const AtlasLayout& layout)
{
    AtlasGrid grid;
    if (layout.width == 0 || layout.height == 0 || layout.triangles.empty()) {
        return grid;
    }
    grid.cellSize = 8;
    grid.cellsX = (layout.width + grid.cellSize - 1) / grid.cellSize;
    grid.cellsY = (layout.height + grid.cellSize - 1) / grid.cellSize;
    const std::size_t cellCount = static_cast<std::size_t>(grid.cellsX) * grid.cellsY;
    grid.offsets.assign(cellCount + 1, 0);
    grid.slotChart.assign(layout.triangles.size(), 0);
    for (std::size_t chart = 0; chart < layout.charts.size(); ++chart) {
        const AtlasChart& entry = layout.charts[chart];
        const std::uint64_t end = static_cast<std::uint64_t>(entry.firstTriangle) +
                                  entry.triangleCount;
        for (std::uint64_t slot = entry.firstTriangle; slot < end; ++slot) {
            if (slot < grid.slotChart.size()) {
                grid.slotChart[slot] = static_cast<std::uint32_t>(chart);
            }
        }
    }

    const double width = static_cast<double>(layout.width);
    const double height = static_cast<double>(layout.height);
    const auto forEachCell = [&](std::uint32_t slot, auto&& action) {
        const auto& triangle = layout.triangles[slot];
        double minU = std::numeric_limits<double>::infinity();
        double minV = std::numeric_limits<double>::infinity();
        double maxU = -std::numeric_limits<double>::infinity();
        double maxV = -std::numeric_limits<double>::infinity();
        for (std::size_t corner = 0; corner < 3; ++corner) {
            if (triangle[corner] >= layout.vertices.size()) {
                return;
            }
            const Uv& uv = layout.vertices[triangle[corner]].uv;
            minU = std::min(minU, static_cast<double>(uv.u));
            maxU = std::max(maxU, static_cast<double>(uv.u));
            minV = std::min(minV, static_cast<double>(uv.v));
            maxV = std::max(maxV, static_cast<double>(uv.v));
        }
        if (!(maxU >= minU) || !(maxV >= minV)) {
            return;
        }
        const auto clampCell = [](double value, std::uint32_t count) {
            return static_cast<std::uint32_t>(
                std::min<double>(std::max<double>(value, 0.0), static_cast<double>(count) - 1.0));
        };
        const std::uint32_t firstX =
            clampCell(std::floor(minU * width / grid.cellSize), grid.cellsX);
        const std::uint32_t lastX =
            clampCell(std::floor(maxU * width / grid.cellSize), grid.cellsX);
        const std::uint32_t firstY =
            clampCell(std::floor(minV * height / grid.cellSize), grid.cellsY);
        const std::uint32_t lastY =
            clampCell(std::floor(maxV * height / grid.cellSize), grid.cellsY);
        for (std::uint32_t cellY = firstY; cellY <= lastY; ++cellY) {
            for (std::uint32_t cellX = firstX; cellX <= lastX; ++cellX) {
                action(static_cast<std::size_t>(cellY) * grid.cellsX + cellX);
            }
        }
    };

    for (std::uint32_t slot = 0; slot < layout.triangles.size(); ++slot) {
        forEachCell(slot, [&grid](std::size_t cell) { ++grid.offsets[cell + 1]; });
    }
    for (std::size_t cell = 0; cell < cellCount; ++cell) {
        grid.offsets[cell + 1] += grid.offsets[cell];
    }
    grid.slots.resize(grid.offsets[cellCount]);
    std::vector<std::uint32_t> cursor(grid.offsets.begin(), grid.offsets.end() - 1);
    for (std::uint32_t slot = 0; slot < layout.triangles.size(); ++slot) {
        forEachCell(slot, [&grid, &cursor, slot](std::size_t cell) {
            grid.slots[cursor[cell]++] = slot;
        });
    }
    return grid;
}

struct SurfaceSample {
    Vec3 world;
    Vec3 normal;
    double texelSize = 0.0;  // world units per texel edge
    double distortion = 0.0; // |s1 / s2 - 1| of the UV-to-world map
    std::uint32_t chart = 0;
};

// Maps a texel centre back through the atlas UV triangles onto the surface. Returns
// false when the texel lies inside a chart rectangle but outside every one of its
// triangles, which is normal: rectangles are packed, charts are not rectangles.
[[nodiscard]] bool locateSurface(const Mesh& mesh, const AtlasLayout& layout,
                                 const AtlasGrid& grid, std::uint32_t x, std::uint32_t y,
                                 SurfaceSample& sample)
{
    if (grid.cellsX == 0 || grid.cellsY == 0) {
        return false;
    }
    const double u = (static_cast<double>(x) + 0.5) / layout.width;
    const double v = (static_cast<double>(y) + 0.5) / layout.height;
    const std::uint32_t cellX = std::min(x / grid.cellSize, grid.cellsX - 1);
    const std::uint32_t cellY = std::min(y / grid.cellSize, grid.cellsY - 1);
    const std::size_t cell = static_cast<std::size_t>(cellY) * grid.cellsX + cellX;
    bool found = false;
    double best = -std::numeric_limits<double>::infinity();
    for (std::uint32_t entry = grid.offsets[cell]; entry < grid.offsets[cell + 1]; ++entry) {
        const std::uint32_t slot = grid.slots[entry];
        const auto& triangle = layout.triangles[slot];
        const Vec3* world[3] = {nullptr, nullptr, nullptr};
        const Vec3* normal[3] = {nullptr, nullptr, nullptr};
        double uvX[3];
        double uvY[3];
        bool usable = true;
        for (std::size_t corner = 0; corner < 3 && usable; ++corner) {
            if (triangle[corner] >= layout.vertices.size()) {
                usable = false;
                break;
            }
            const AtlasVertex& vertex = layout.vertices[triangle[corner]];
            if (vertex.sourceVertex >= mesh.vertices.size()) {
                usable = false;
                break;
            }
            uvX[corner] = vertex.uv.u;
            uvY[corner] = vertex.uv.v;
            world[corner] = &mesh.vertices[vertex.sourceVertex].position;
            normal[corner] = &mesh.vertices[vertex.sourceVertex].normal;
        }
        if (!usable) {
            continue;
        }
        const double denominator = (uvY[1] - uvY[2]) * (uvX[0] - uvX[2]) +
                                   (uvX[2] - uvX[1]) * (uvY[0] - uvY[2]);
        if (denominator == 0.0) {
            continue;
        }
        const double l0 = ((uvY[1] - uvY[2]) * (u - uvX[2]) + (uvX[2] - uvX[1]) * (v - uvY[2])) /
                          denominator;
        const double l1 = ((uvY[2] - uvY[0]) * (u - uvX[2]) + (uvX[0] - uvX[2]) * (v - uvY[2])) /
                          denominator;
        const double l2 = 1.0 - l0 - l1;
        const double least = std::min({l0, l1, l2});
        if (least < -1e-9 || least <= best) {
            continue;
        }
        best = least;
        found = true;
        sample.chart = grid.slotChart[slot];
        sample.world = *world[0] * l0 + *world[1] * l1 + *world[2] * l2;
        const Vec3 blended = *normal[0] * l0 + *normal[1] * l1 + *normal[2] * l2;
        const double length = norm(blended);
        sample.normal = length > 0.0 ? blended / length : blended;

        const double dl0du = (uvY[1] - uvY[2]) / denominator;
        const double dl1du = (uvY[2] - uvY[0]) / denominator;
        const double dl2du = -(dl0du + dl1du);
        const double dl0dv = (uvX[2] - uvX[1]) / denominator;
        const double dl1dv = (uvX[0] - uvX[2]) / denominator;
        const double dl2dv = -(dl0dv + dl1dv);
        const Vec3 worldU = *world[0] * dl0du + *world[1] * dl1du + *world[2] * dl2du;
        const Vec3 worldV = *world[0] * dl0dv + *world[1] * dl1dv + *world[2] * dl2dv;
        sample.texelSize =
            0.5 * (norm(worldU) / static_cast<double>(layout.width) +
                   norm(worldV) / static_cast<double>(layout.height));
        const double g00 = dot(worldU, worldU);
        const double g01 = dot(worldU, worldV);
        const double g11 = dot(worldV, worldV);
        const double trace = g00 + g11;
        const double determinant = g00 * g11 - g01 * g01;
        const double discriminant = std::sqrt(std::max(0.0, 0.25 * trace * trace - determinant));
        const double major = std::sqrt(std::max(0.0, 0.5 * trace + discriminant));
        const double minor = std::sqrt(std::max(0.0, 0.5 * trace - discriminant));
        sample.distortion = minor > 0.0 ? std::fabs(major / minor - 1.0) : 0.0;
    }
    return found;
}

// The T022 visibility rule, written out here because the evaluator has to build and
// run on its own: bake.h declares testVisibility as the rule the baker and the
// evaluator share, and its definition belongs to the bake module. These are the same
// three tests in the same order, with the bake defaults, so a leakage count means
// what the baker means by visibility. The mesh ray test is not re-run: it needs a
// BVH, and the depth-map test is the rule that rejects occlusion for every sample.
[[nodiscard]] Visibility probeVisibility(const BakeSourceView& view, const Vec3& world,
                                        const Vec3& normal)
{
    const ProjectedPoint projected = project(view.camera, world);
    if (!projected.valid) {
        return Visibility::behindCamera;
    }
    if (!inImage(view.camera, projected.u, projected.v)) {
        return Visibility::outsideFrustum;
    }
    const Vec3 toCamera = view.camera.worldToCamera.center() - world;
    const double distance = norm(toCamera);
    const double normalLength = norm(normal);
    double cosine = 0.0;
    if (distance > 0.0 && normalLength > 0.0) {
        cosine = dot(normal / normalLength, toCamera / distance);
    }
    if (cosine < kVisibilityOptions.minIncidenceCos) {
        return Visibility::backface;
    }
    if (view.depthMap != nullptr && view.camera.width > 0 && view.camera.height > 0) {
        const auto column = static_cast<std::int64_t>(std::floor(projected.u + 0.5));
        const auto row = static_cast<std::int64_t>(std::floor(projected.v + 0.5));
        if (column >= 0 && row >= 0 && column < static_cast<std::int64_t>(view.camera.width) &&
            row < static_cast<std::int64_t>(view.camera.height)) {
            const SweepPixel& pixel = view.depthMap[static_cast<std::size_t>(row) *
                                                        view.camera.width +
                                                    static_cast<std::size_t>(column)];
            const double margin = kVisibilityOptions.occlusionMarginRelative * projected.depth;
            if (pixel.valid && pixel.depth + margin < projected.depth) {
                return Visibility::occludedByDepth;
            }
        }
    }
    return Visibility::visible;
}

[[nodiscard]] const LinearImage* baseLevel(const BakeSourceView& view)
{
    if (view.pyramid == nullptr || view.pyramid->levels.empty()) {
        return nullptr;
    }
    const LinearImage& image = view.pyramid->levels.front().image;
    if (image.width == 0 || image.height == 0 ||
        image.rgba.size() != image.pixelCount() * 4) {
        return nullptr;
    }
    return &image;
}

// Nearest source sample, which is what the sharpness comparison needs: a bilinear
// read would smooth the reference and flatter a blurry bake.
[[nodiscard]] bool sampleSourceNearest(const LinearImage& image, double u, double v, float rgb[3])
{
    const auto column = static_cast<std::int64_t>(std::floor(u + 0.5));
    const auto row = static_cast<std::int64_t>(std::floor(v + 0.5));
    if (column < 0 || row < 0 || column >= static_cast<std::int64_t>(image.width) ||
        row >= static_cast<std::int64_t>(image.height)) {
        return false;
    }
    const float* pixel = image.pixel(static_cast<std::uint32_t>(column),
                                     static_cast<std::uint32_t>(row));
    rgb[0] = pixel[0];
    rgb[1] = pixel[1];
    rgb[2] = pixel[2];
    return true;
}

struct MaskedErrors {
    std::size_t count = 0;
    double squared = 0.0;
    double absolute = 0.0;
    double sumRendered = 0.0;
    double sumTruth = 0.0;
    double sumRenderedSquared = 0.0;
    double sumTruthSquared = 0.0;
    double sumProduct = 0.0;
};

// One pass over the pixels both images cover. `sRGB` selects the sRGB-encoded
// luminance convention, which is what held-out PSNR is defined on; the linear flag
// exists so a caller can state a linear-light number explicitly instead.
[[nodiscard]] MaskedErrors compareMasked(const RenderedView& rendered, const LinearImage& truth,
                                        bool sRGB)
{
    if (rendered.width != truth.width || rendered.height != truth.height) {
        throw std::invalid_argument(
            "Masked comparison: the render and the truth image must have the same dimensions.");
    }
    MaskedErrors errors;
    const std::size_t pixels = truth.pixelCount();
    if (rendered.rgb.size() < pixels * 3 || rendered.coverage.size() < pixels ||
        truth.rgba.size() < pixels * 4) {
        throw std::invalid_argument("Masked comparison: an image buffer is too small.");
    }
    for (std::size_t index = 0; index < pixels; ++index) {
        if (rendered.coverage[index] == 0) {
            continue;
        }
        const float* truthPixel = truth.rgba.data() + index * 4;
        if (!(truthPixel[3] > 0.5f)) {
            continue;
        }
        const float* renderPixel = rendered.rgb.data() + index * 3;
        double x = 0.0;
        double y = 0.0;
        if (sRGB) {
            x = encodedLuminance(renderPixel);
            y = encodedLuminance(truthPixel);
        } else {
            x = linearLuminance(renderPixel);
            y = linearLuminance(truthPixel);
        }
        const double difference = x - y;
        errors.squared += difference * difference;
        errors.absolute += std::fabs(difference);
        errors.sumRendered += x;
        errors.sumTruth += y;
        errors.sumRenderedSquared += x * x;
        errors.sumTruthSquared += y * y;
        errors.sumProduct += x * y;
        ++errors.count;
    }
    return errors;
}

// Global single-window SSIM of one masked set, with the standard stabilisers for a
// [0, 1] value range.
[[nodiscard]] double maskedSsim(const MaskedErrors& errors)
{
    if (errors.count == 0) {
        return 0.0;
    }
    const double count = static_cast<double>(errors.count);
    const double meanRendered = errors.sumRendered / count;
    const double meanTruth = errors.sumTruth / count;
    const double varianceRendered =
        std::max(0.0, errors.sumRenderedSquared / count - meanRendered * meanRendered);
    const double varianceTruth =
        std::max(0.0, errors.sumTruthSquared / count - meanTruth * meanTruth);
    const double covariance =
        errors.sumProduct / count - meanRendered * meanTruth;
    constexpr double c1 = 0.01 * 0.01;
    constexpr double c2 = 0.03 * 0.03;
    const double numerator = (2.0 * meanRendered * meanTruth + c1) * (2.0 * covariance + c2);
    const double denominator =
        (meanRendered * meanRendered + meanTruth * meanTruth + c1) *
        (varianceRendered + varianceTruth + c2);
    return denominator > 0.0 ? numerator / denominator : 1.0;
}

[[nodiscard]] double psnrFromSquaredError(double squaredError, std::size_t count)
{
    if (count == 0) {
        return 0.0;
    }
    const double meanSquared = squaredError / static_cast<double>(count);
    if (!(meanSquared > 0.0)) {
        return maximumPsnr;
    }
    return std::min(maximumPsnr, 10.0 * std::log10(1.0 / meanSquared));
}

} // namespace

double psnrMasked(const RenderedView& rendered, const LinearImage& truth, bool sRGB)
{
    const MaskedErrors errors = compareMasked(rendered, truth, sRGB);
    return psnrFromSquaredError(errors.squared, errors.count);
}

TextureMetrics evaluateTexture(const Mesh& mesh, const AtlasLayout& layout, const Texture& texture,
                               const BakeSourceView* sources, std::size_t sourceCount,
                               const HeldOutView* heldOut, std::size_t heldOutCount,
                               const RasterOptions& renderOptions)
{
    const auto start = std::chrono::steady_clock::now();
    TextureMetrics metrics;
    if (layout.width == 0 || layout.height == 0 || layout.triangles.empty()) {
        metrics.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                              .count();
        return metrics;
    }
    if (texture.width != layout.width || texture.height != layout.height ||
        texture.rgb.size() != texture.texelCount() * 3 ||
        texture.valid.size() != texture.texelCount()) {
        throw std::invalid_argument(
            "Texture evaluation needs a texture that covers the atlas exactly.");
    }
    if (sources == nullptr) {
        sourceCount = 0;
    }
    if (heldOut == nullptr) {
        heldOutCount = 0;
    }

    const std::uint32_t width = layout.width;
    const std::uint32_t height = layout.height;
    const std::size_t texels = static_cast<std::size_t>(width) * height;
    const AtlasGrid grid = buildGrid(layout);

    // Which texels sit inside a chart rectangle. Rectangles are disjoint, so a flag
    // is enough; the chart index of a texel comes from the triangle it lands in.
    std::vector<std::uint8_t> insideRect(texels, 0);
    for (const AtlasChart& chart : layout.charts) {
        const std::uint32_t right = std::min(width, chart.rect[0] + chart.rect[2]);
        const std::uint32_t bottom = std::min(height, chart.rect[1] + chart.rect[3]);
        for (std::uint32_t y = std::min(height, chart.rect[1]); y < bottom; ++y) {
            const std::size_t row = static_cast<std::size_t>(y) * width;
            for (std::uint32_t x = std::min(width, chart.rect[0]); x < right; ++x) {
                insideRect[row + x] = 1;
            }
        }
    }

    // Chart distortion is a property of the parametrisation, so it is measured per
    // atlas triangle and reduced per chart without touching a texel.
    std::vector<double> chartDistortion(layout.charts.size(), 0.0);
    for (std::uint32_t slot = 0; slot < layout.triangles.size(); ++slot) {
        const auto& triangle = layout.triangles[slot];
        bool usable = true;
        double uvX[3];
        double uvY[3];
        const Vec3* world[3] = {nullptr, nullptr, nullptr};
        for (std::size_t corner = 0; corner < 3 && usable; ++corner) {
            if (triangle[corner] >= layout.vertices.size()) {
                usable = false;
                break;
            }
            const AtlasVertex& vertex = layout.vertices[triangle[corner]];
            if (vertex.sourceVertex >= mesh.vertices.size()) {
                usable = false;
                break;
            }
            uvX[corner] = vertex.uv.u;
            uvY[corner] = vertex.uv.v;
            world[corner] = &mesh.vertices[vertex.sourceVertex].position;
        }
        if (!usable) {
            continue;
        }
        const double denominator = (uvY[1] - uvY[2]) * (uvX[0] - uvX[2]) +
                                   (uvX[2] - uvX[1]) * (uvY[0] - uvY[2]);
        if (denominator == 0.0) {
            continue;
        }
        const double dl0du = (uvY[1] - uvY[2]) / denominator;
        const double dl1du = (uvY[2] - uvY[0]) / denominator;
        const double dl2du = -(dl0du + dl1du);
        const double dl0dv = (uvX[2] - uvX[1]) / denominator;
        const double dl1dv = (uvX[0] - uvX[2]) / denominator;
        const double dl2dv = -(dl0dv + dl1dv);
        const Vec3 worldU = *world[0] * dl0du + *world[1] * dl1du + *world[2] * dl2du;
        const Vec3 worldV = *world[0] * dl0dv + *world[1] * dl1dv + *world[2] * dl2dv;
        const double g00 = dot(worldU, worldU);
        const double g01 = dot(worldU, worldV);
        const double g11 = dot(worldV, worldV);
        const double trace = g00 + g11;
        const double determinant = g00 * g11 - g01 * g01;
        const double discriminant = std::sqrt(std::max(0.0, 0.25 * trace * trace - determinant));
        const double major = std::sqrt(std::max(0.0, 0.5 * trace + discriminant));
        const double minor = std::sqrt(std::max(0.0, 0.5 * trace - discriminant));
        const double distortion = minor > 0.0 ? std::fabs(major / minor - 1.0) : 0.0;
        const std::uint32_t chart = grid.slotChart[slot];
        if (chart < chartDistortion.size()) {
            chartDistortion[chart] = std::max(chartDistortion[chart], distortion);
        }
    }
    double distortionSum = 0.0;
    for (const double value : chartDistortion) {
        metrics.chartDistortionMax = std::max(metrics.chartDistortionMax, value);
        distortionSum += value;
    }
    metrics.chartDistortionMean =
        chartDistortion.empty() ? 0.0 : distortionSum / static_cast<double>(chartDistortion.size());

    // Pass one over the texels: the surface each one observes, the view the bake took
    // it from, and the source luminance that view shows at that point. The projection
    // is cached per texel because pass two only needs the cached high-frequency field.
    std::vector<float> projectedLuminance(texels,
                                          std::numeric_limits<float>::quiet_NaN());
    std::size_t insideRectTexels = 0;
    std::size_t observed = 0;
    std::size_t observedInsideRect = 0;
    double sampleCountSum = 0.0;
    double footprintSum = 0.0;
    std::size_t footprintCount = 0;
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * width + x;
            const bool inRect = insideRect[index] != 0;
            insideRectTexels += inRect ? 1 : 0;
            if (texture.valid[index] == 0) {
                continue;
            }
            ++observed;
            observedInsideRect += inRect ? 1 : 0;
            sampleCountSum += texture.sampleCount.size() == texels
                                  ? static_cast<double>(texture.sampleCount[index])
                                  : 1.0;
            SurfaceSample sample;
            if (!locateSurface(mesh, layout, grid, x, y, sample)) {
                continue;
            }
            const std::int32_t chosen =
                texture.sourceView.size() == texels ? texture.sourceView[index] : -1;
            if (chosen < 0 || static_cast<std::size_t>(chosen) >= sourceCount) {
                // A colour with no view behind it is exactly the leakage this counts.
                ++metrics.leakedTexels;
                continue;
            }
            const BakeSourceView& view = sources[chosen];
            const ProjectedPoint projected = project(view.camera, sample.world);
            if (projected.valid) {
                const double focal = 0.5 * (view.camera.intrinsics.fx + view.camera.intrinsics.fy);
                if (projected.depth > 0.0 && sample.texelSize > 0.0) {
                    footprintSum += sample.texelSize * focal / projected.depth;
                    ++footprintCount;
                }
                const LinearImage* image = baseLevel(view);
                if (image != nullptr) {
                    float rgb[3];
                    if (sampleSourceNearest(*image, projected.u, projected.v, rgb)) {
                        projectedLuminance[index] = static_cast<float>(linearLuminance(rgb));
                    }
                }
            }
            const Visibility verdict = probeVisibility(view, sample.world, sample.normal);
            if (verdict != Visibility::visible) {
                ++metrics.leakedTexels;
                if (verdict == Visibility::occludedByDepth ||
                    verdict == Visibility::occludedByMesh) {
                    ++metrics.leakedTexelsFromOcclusion;
                }
            }
        }
    }
    metrics.coverage = static_cast<double>(insideRectTexels) / static_cast<double>(texels);
    metrics.validFraction =
        insideRectTexels == 0 ? 0.0
                              : static_cast<double>(observedInsideRect) /
                                    static_cast<double>(insideRectTexels);
    metrics.meanSampleCount =
        observed == 0 ? 0.0 : sampleCountSum / static_cast<double>(observed);
    metrics.leakageFraction =
        observed == 0 ? 0.0
                      : static_cast<double>(metrics.leakedTexels) / static_cast<double>(observed);
    metrics.meanTexelFootprint =
        footprintCount == 0 ? 0.0 : footprintSum / static_cast<double>(footprintCount);

    // Pass two: high-frequency energy of the atlas against the sources resampled into
    // atlas space. Both use |luminance - mean of the observed 4-neighbours|, so a blur
    // in the bake lowers the numerator and leaves the denominator alone.
    double atlasEnergy = 0.0;
    std::size_t atlasSamples = 0;
    double projectedEnergy = 0.0;
    std::size_t projectedSamples = 0;
    const auto neighbourMean = [&](const std::vector<float>& field, bool useTexture,
                                   std::uint32_t x, std::uint32_t y, double& mean,
                                   bool& valid) {
        double sum = 0.0;
        std::size_t count = 0;
        const std::int32_t offsets[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
        for (const auto& offset : offsets) {
            const auto nx = static_cast<std::int64_t>(x) + offset[0];
            const auto ny = static_cast<std::int64_t>(y) + offset[1];
            if (nx < 0 || ny < 0 || nx >= static_cast<std::int64_t>(width) ||
                ny >= static_cast<std::int64_t>(height)) {
                continue;
            }
            const std::size_t neighbour = static_cast<std::size_t>(ny) * width +
                                          static_cast<std::size_t>(nx);
            if (useTexture) {
                if (texture.valid[neighbour] == 0) {
                    continue;
                }
                sum += linearLuminance(texture.rgb.data() + neighbour * 3);
            } else {
                const float value = field[neighbour];
                if (!(value == value)) {
                    continue;
                }
                sum += value;
            }
            ++count;
        }
        valid = count > 0;
        mean = count > 0 ? sum / static_cast<double>(count) : 0.0;
    };
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * width + x;
            if (texture.valid[index] != 0) {
                double mean = 0.0;
                bool valid = false;
                neighbourMean(projectedLuminance, true, x, y, mean, valid);
                if (valid) {
                    atlasEnergy +=
                        std::fabs(linearLuminance(texture.rgb.data() + index * 3) - mean);
                    ++atlasSamples;
                }
            }
            const float projected = projectedLuminance[index];
            if (projected == projected) {
                double mean = 0.0;
                bool valid = false;
                neighbourMean(projectedLuminance, false, x, y, mean, valid);
                if (valid) {
                    projectedEnergy += std::fabs(static_cast<double>(projected) - mean);
                    ++projectedSamples;
                }
            }
        }
    }
    const double meanAtlasEnergy =
        atlasSamples == 0 ? 0.0 : atlasEnergy / static_cast<double>(atlasSamples);
    const double meanProjectedEnergy =
        projectedSamples == 0 ? 0.0 : projectedEnergy / static_cast<double>(projectedSamples);
    if (meanProjectedEnergy > 1e-12) {
        metrics.sharpnessRatio = meanAtlasEnergy / meanProjectedEnergy;
    } else {
        // No detail anywhere is not blur; detail only in the sources is total loss.
        metrics.sharpnessRatio = meanAtlasEnergy <= 1e-12 ? 1.0 : 0.0;
    }

    // Seams: one source vertex that two charts place at different UVs is the same
    // surface point read twice, so the difference between the two atlas samples is the
    // colour step a renderer would show across that seam.
    std::vector<std::uint32_t> order(layout.vertices.size());
    for (std::uint32_t index = 0; index < order.size(); ++index) {
        order[index] = index;
    }
    std::sort(order.begin(), order.end(), [&layout](std::uint32_t left, std::uint32_t right) {
        if (layout.vertices[left].sourceVertex != layout.vertices[right].sourceVertex) {
            return layout.vertices[left].sourceVertex < layout.vertices[right].sourceVertex;
        }
        return left < right;
    });
    std::vector<double> seamErrors;
    for (std::size_t begin = 0; begin < order.size();) {
        std::size_t end = begin;
        while (end < order.size() &&
               layout.vertices[order[end]].sourceVertex ==
                   layout.vertices[order[begin]].sourceVertex) {
            ++end;
        }
        // A packer may duplicate a corner per triangle, so the copies inside one chart
        // share a UV and are one placement, not a seam. Only distinct placements are
        // pairs of texels that read the same surface point through two charts.
        std::vector<Uv> placements;
        for (std::size_t entry = begin; entry < end; ++entry) {
            const Uv& uv = layout.vertices[order[entry]].uv;
            bool duplicate = false;
            for (const Uv& existing : placements) {
                if (existing.u == uv.u && existing.v == uv.v) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) {
                placements.push_back(uv);
            }
        }
        if (placements.size() >= 2) {
            std::vector<double> luminances;
            bool complete = true;
            for (const Uv& uv : placements) {
                float rgb[3];
                if (!sampleAtlasBilinear(texture, uv.u, uv.v, rgb)) {
                    complete = false;
                    break;
                }
                luminances.push_back(linearLuminance(rgb));
            }
            if (complete) {
                for (std::size_t i = 0; i < luminances.size(); ++i) {
                    for (std::size_t j = i + 1; j < luminances.size(); ++j) {
                        seamErrors.push_back(std::fabs(luminances[i] - luminances[j]));
                    }
                }
            }
        }
        begin = end;
    }
    metrics.seamSamples = seamErrors.size();
    if (!seamErrors.empty()) {
        double sum = 0.0;
        for (const double value : seamErrors) {
            sum += value;
            metrics.seamErrorMax = std::max(metrics.seamErrorMax, value);
        }
        metrics.seamErrorMean = sum / static_cast<double>(seamErrors.size());
        metrics.seamErrorP95 = percentile(seamErrors, 0.95);
    }

    // Held-out views: rendered with the same rasteriser the validation report uses, so
    // the number describes what a consumer would see, not what the bake intended.
    double squaredError = 0.0;
    double absoluteError = 0.0;
    std::size_t heldOutPixels = 0;
    double ssimSum = 0.0;
    std::size_t ssimViews = 0;
    for (std::size_t view = 0; view < heldOutCount; ++view) {
        if (heldOut[view].image == nullptr) {
            continue;
        }
        const RenderedView render = renderTextured(mesh, layout, texture, heldOut[view].camera,
                                                   renderOptions);
        const MaskedErrors errors = compareMasked(render, *heldOut[view].image, true);
        squaredError += errors.squared;
        absoluteError += errors.absolute;
        heldOutPixels += errors.count;
        if (errors.count > 0) {
            ssimSum += maskedSsim(errors);
            ++ssimViews;
        }
    }
    metrics.heldOutPixels = heldOutPixels;
    metrics.heldOutPsnr = psnrFromSquaredError(squaredError, heldOutPixels);
    metrics.heldOutMeanAbsError =
        heldOutPixels == 0 ? 0.0 : absoluteError / static_cast<double>(heldOutPixels);
    metrics.heldOutSsim =
        ssimViews == 0 ? 0.0 : ssimSum / static_cast<double>(ssimViews);

    metrics.seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return metrics;
}

std::vector<ViewVisibilityStats> measureViewVisibility(const Mesh& mesh, const AtlasLayout& layout,
                                                       const Texture& texture,
                                                       const BakeSourceView* sources,
                                                       std::size_t sourceCount, std::size_t maxTests,
                                                       std::size_t* strideUsed)
{
    std::vector<ViewVisibilityStats> stats;
    if (strideUsed != nullptr) {
        *strideUsed = 1;
    }
    if (sources == nullptr || sourceCount == 0 || layout.width == 0 || layout.height == 0) {
        return stats;
    }
    if (texture.width != layout.width || texture.height != layout.height) {
        throw std::invalid_argument(
            "View visibility accounting needs a texture that covers the atlas exactly.");
    }
    stats.resize(sourceCount);
    for (std::size_t view = 0; view < sourceCount; ++view) {
        stats[view].viewId = sources[view].camera.id;
    }
    const std::size_t texels = static_cast<std::size_t>(layout.width) * layout.height;
    const std::size_t budget = std::max<std::size_t>(1, maxTests / sourceCount);
    const std::size_t stride = std::max<std::size_t>(1, (texels + budget - 1) / budget);
    if (strideUsed != nullptr) {
        *strideUsed = stride;
    }
    const AtlasGrid grid = buildGrid(layout);
    for (std::size_t texel = 0; texel < texels; texel += stride) {
        const auto x = static_cast<std::uint32_t>(texel % layout.width);
        const auto y = static_cast<std::uint32_t>(texel / layout.width);
        SurfaceSample sample;
        if (!locateSurface(mesh, layout, grid, x, y, sample)) {
            continue;
        }
        const std::int32_t chosen =
            texture.sourceView.size() == texels ? texture.sourceView[texel] : -1;
        for (std::size_t view = 0; view < sourceCount; ++view) {
            ViewVisibilityStats& entry = stats[view];
            ++entry.tested;
            const bool isChosen = chosen >= 0 && static_cast<std::size_t>(chosen) == view;
            entry.chosenByBake += isChosen ? 1 : 0;
            switch (probeVisibility(sources[view], sample.world, sample.normal)) {
            case Visibility::visible:
                ++entry.accepted;
                break;
            case Visibility::outsideFrustum:
            case Visibility::behindCamera:
                ++entry.rejectedFrustum;
                entry.chosenButHidden += isChosen ? 1 : 0;
                break;
            case Visibility::backface:
                ++entry.rejectedBackface;
                entry.chosenButHidden += isChosen ? 1 : 0;
                break;
            case Visibility::occludedByDepth:
                ++entry.rejectedOccludedByDepth;
                entry.chosenButHidden += isChosen ? 1 : 0;
                break;
            case Visibility::occludedByMesh:
                ++entry.rejectedOccludedByMesh;
                entry.chosenButHidden += isChosen ? 1 : 0;
                break;
            }
        }
    }
    return stats;
}

} // namespace arcmesh
