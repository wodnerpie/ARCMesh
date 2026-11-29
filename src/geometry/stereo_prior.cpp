#include "geometry/stereo_prior.h"

#include <cmath>
#include <stdexcept>

namespace arcmesh {
namespace {

[[nodiscard]] std::size_t labelCount(const Camera& camera)
{
    return static_cast<std::size_t>(camera.width) * static_cast<std::size_t>(camera.height);
}

// A view is usable only when its camera is calibrated and its label map holds
// exactly one entry per pixel: a short or long span would silently shift labels.
[[nodiscard]] bool isWellFormed(const StereoDepthView& view)
{
    return validateCamera(view.camera) && view.pixels.size() == labelCount(view.camera);
}

// A label must be valid, finite, positive and supported before it can be read
// at all, in the reference view or in a source view.
[[nodiscard]] bool hasDepthLabel(const SweepPixel& label)
{
    return label.valid && std::isfinite(label.depth) && label.depth > minimumCameraDepth &&
           label.support >= kStereoPriorMinSupport;
}

// Reference gate on top of that: the sweep's own score must be good and
// unambiguous. A source label only has to carry a usable depth.
[[nodiscard]] bool isConfidentReferenceLabel(const SweepPixel& label)
{
    const double gap = label.secondCost - label.cost;
    return hasDepthLabel(label) && std::isfinite(label.cost) &&
           label.cost <= kStereoPriorMaxCost && std::isfinite(label.secondCost) &&
           std::isfinite(gap) && gap >= kStereoPriorMinCostGap;
}

// One source vote for the reference pixel centre (x, y), whose depth is already
// unprojected to `world`. Missing, out-of-frame, occluded and disagreeing
// samples all abstain instead of voting against the label.
[[nodiscard]] bool sourceAgrees(const Camera& reference, const StereoDepthView& source,
                               const Vec3& world, double x, double y)
{
    const ProjectedPoint projected = project(source.camera, world);
    if (!projected.valid) {
        return false;
    }
    const double column = std::round(projected.u);
    const double row = std::round(projected.v);
    if (!inImage(source.camera, column, row)) {
        return false;
    }
    const SweepPixel& label = source.pixels[
        static_cast<std::size_t>(row) * source.camera.width + static_cast<std::size_t>(column)];
    if (!hasDepthLabel(label)) {
        return false;
    }
    if (!(std::fabs(label.depth - projected.depth) <=
          kStereoPriorMaxDepthRelError * projected.depth)) {
        return false;
    }
    // The subpixel projection is held here: the measured source depth must put
    // the source ray back on the reference pixel that produced it.
    const UnprojectedPoint back = unproject(source.camera, projected.u, projected.v, label.depth);
    if (!back.valid) {
        return false;
    }
    const ProjectedPoint roundtrip = project(reference, back.world);
    return roundtrip.valid &&
           std::hypot(roundtrip.u - x, roundtrip.v - y) <= kStereoPriorMaxRoundtripPixels;
}

} // namespace

StereoPrior filterStereoPrior(StereoDepthView reference, std::span<const StereoDepthView> sources)
{
    if (!isWellFormed(reference) || sources.size() < kStereoPriorMinSources ||
        sources.size() > kStereoPriorMaxSources) {
        throw std::invalid_argument("Stereo prior requires a calibrated reference and 2..4 sources.");
    }
    for (std::size_t index = 0; index < sources.size(); ++index) {
        if (!isWellFormed(sources[index]) || sources[index].camera.id == reference.camera.id) {
            throw std::invalid_argument("Stereo prior sources must be calibrated and distinct from the reference.");
        }
        for (std::size_t other = 0; other < index; ++other) {
            if (sources[other].camera.id == sources[index].camera.id) {
                throw std::invalid_argument("Stereo prior source camera IDs must be distinct.");
            }
        }
    }

    StereoPrior prior;
    prior.pixels.resize(reference.pixels.size());
    const std::uint32_t width = reference.camera.width;
    for (std::size_t index = 0; index < prior.pixels.size(); ++index) {
        const SweepPixel& label = reference.pixels[index];
        if (!isConfidentReferenceLabel(label)) {
            continue;
        }
        ++prior.eligible;
        const auto x = static_cast<double>(index % width);
        const auto y = static_cast<double>(index / width);
        const UnprojectedPoint point = unproject(reference.camera, x, y, label.depth);
        if (!point.valid) {
            continue;
        }
        std::uint32_t votes = 0;
        for (const StereoDepthView& source : sources) {
            if (sourceAgrees(reference.camera, source, point.world, x, y)) {
                ++votes;
            }
        }
        if (static_cast<std::size_t>(votes) < kStereoPriorMinSources) {
            continue;
        }
        prior.pixels[index] = label;
        prior.pixels[index].inverseDepth = 1.0 / label.depth;
        prior.pixels[index].support = votes;
        ++prior.accepted;
    }
    return prior;
}

} // namespace arcmesh
