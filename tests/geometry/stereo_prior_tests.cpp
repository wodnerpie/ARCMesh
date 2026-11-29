#include "geometry/stereo_prior.h"
#include "geometry/sweep.h"
#include "testkit/sweep_scene.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::StereoDepthView;
using arcmesh::StereoPrior;
using arcmesh::SweepPixel;
using arcmesh::filterStereoPrior;
using namespace arcmesh::testkit;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void requireNear(double actual, double expected, double tolerance, std::string_view message)
{
    if (!(std::fabs(actual - expected) <= tolerance)) {
        throw std::runtime_error(std::string(message) + " (actual " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected) + ")");
    }
}

// Sweep labels for one fronto-parallel plane in the shared testkit scene. Depth
// and validity come from the exact ray/plane render, so a correct filter must
// reproduce the plane analytically. Cost, ambiguity and support are stamped:
// this fixture exercises the filter's gates, not sweep photometry.
std::vector<SweepPixel> planeLabels(const Camera& camera, double planeZ, double cost = 0.1,
                                    double secondCost = 0.2, std::uint32_t support = 3)
{
    const std::vector<Surface> surfaces{{{0.0, 0.0, 1.0}, planeZ}};
    auto labels = analyticDepthMap(camera, surfaces);
    for (SweepPixel& label : labels) {
        if (!label.valid) {
            continue;
        }
        label.cost = cost;
        label.secondCost = secondCost;
        label.support = support;
        label.planeIndex = 42;
    }
    return labels;
}

StereoDepthView view(const Camera& camera, const std::vector<SweepPixel>& labels)
{
    return {camera, labels};
}

std::vector<StereoDepthView> sourceList(std::initializer_list<StereoDepthView> views)
{
    return std::vector<StereoDepthView>{views};
}

void requireAllZero(const StereoPrior& prior, std::size_t expectedPixels, std::string_view message)
{
    require(prior.pixels.size() == expectedPixels, message);
    require(prior.accepted == 0, message);
    for (const SweepPixel& pixel : prior.pixels) {
        require(!pixel.valid && pixel.depth == 0.0 && pixel.inverseDepth == 0.0 &&
                    pixel.cost == 0.0 && pixel.support == 0,
                message);
    }
}

constexpr std::size_t kReferencePixels = static_cast<std::size_t>(kWidth) * kHeight;
// Focal 130 at baseline 0.8 gives a disparity of exactly 52 px at z = 2, so the
// cam2 column x maps to the source centre x - 52 and pixels left of it fall out
// of that source. Baseline 0.4 gives exactly 26 px, the weaker constraint.
constexpr std::uint32_t kFirstAcceptedColumn = 52;
constexpr std::size_t kAcceptedPixels =
    static_cast<std::size_t>(kWidth - kFirstAcceptedColumn) * kHeight;

// Analytic planar depth with exact nearest-centre lookups: two matching sources
// accept the plane and keep the reference label, but only where both sources
// can see the point.
void testPlanarDepthSurvivesTwoCameras()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const Camera cam2 = testCamera(2, 0.8);
    const auto labels0 = planeLabels(cam0, 2.0);
    const auto labels1 = planeLabels(cam1, 2.0);
    const auto labels2 = planeLabels(cam2, 2.0);
    const std::vector<StereoDepthView> sources = sourceList({view(cam1, labels1), view(cam2, labels2)});
    const StereoPrior prior = filterStereoPrior(view(cam0, labels0), sources);

    require(prior.pixels.size() == kReferencePixels, "One prior entry per reference pixel.");
    require(prior.eligible == kReferencePixels, "Every analytic label passes the confidence gate.");
    require(prior.accepted == kAcceptedPixels, "Only pixels inside both sources are confirmed.");

    for (std::uint32_t y = 0; y < kHeight; ++y) {
        for (std::uint32_t x = 0; x < kWidth; ++x) {
            const SweepPixel& pixel = prior.pixels[static_cast<std::size_t>(y) * kWidth + x];
            if (x < kFirstAcceptedColumn) {
                require(!pixel.valid && pixel.depth == 0.0,
                        "A pixel one source cannot see stays a zero label.");
                continue;
            }
            require(pixel.valid, "Two matching sources must confirm the plane.");
            requireNear(pixel.depth, 2.0, 1e-9, "Accepted depth is the reference plane depth.");
            requireNear(pixel.inverseDepth, 0.5, 1e-12, "Inverse depth stays consistent.");
            require(pixel.cost == 0.1 && pixel.secondCost == 0.2 && pixel.planeIndex == 42,
                    "Accepted labels keep the reference score and plane index.");
            require(pixel.support == 2, "Support counts the agreeing sources, not the sweep sources.");
        }
    }
}

// One agreeing source is never enough: a nearer surface, a farther surface, an
// absent depth map and a low-support label in the second source each abstain,
// so the label stays masked instead of being accepted on a single vote.
void testDisagreeingSourcesStayMasked()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const Camera cam2 = testCamera(2, 0.8);
    const auto labels0 = planeLabels(cam0, 2.0);
    const auto labels1 = planeLabels(cam1, 2.0);
    const StereoDepthView reference = view(cam0, labels0);

    // Every case below leaves cam1 as the only agreeing source, and one vote is
    // never enough, so the whole map must stay masked.
    const auto requireOneVoteMasks = [&](const std::vector<SweepPixel>& second,
                                         std::string_view message) {
        const std::vector<StereoDepthView> pair = sourceList({view(cam1, labels1), view(cam2, second)});
        const StereoPrior prior = filterStereoPrior(reference, pair);
        require(prior.eligible == kReferencePixels, "Reference labels were eligible.");
        require(prior.accepted == 0, message);
    };

    // 1.8 against a projected camera-z of 2.0 is a 10% error, over three times
    // the pilot tolerance: the classic foreground-occlusion disagreement.
    const auto nearer = planeLabels(cam2, 1.8);
    requireOneVoteMasks(nearer, "A nearer source sample must not confirm the label.");

    // 2.5 is a 25% error: the source disagrees the other way.
    const auto farther = planeLabels(cam2, 2.5);
    requireOneVoteMasks(farther, "A disagreeing source must not confirm the label.");

    // A source that never produced a depth map has no vote to give.
    auto missing = planeLabels(cam2, 2.0);
    for (SweepPixel& label : missing) {
        label.valid = false;
        label.depth = 0.0;
        label.inverseDepth = 0.0;
    }
    requireOneVoteMasks(missing, "A missing source map must not confirm the label.");

    // A source label resting on a single sweep source is not independent
    // evidence, even when its depth agrees.
    const auto thin = planeLabels(cam2, 2.0, 0.1, 0.2, 1);
    requireOneVoteMasks(thin, "A single-source label must not confirm the label.");

    // Masked entries are default SweepPixel values, not copies of the label.
    const std::vector<StereoDepthView> pair = sourceList({view(cam1, labels1), view(cam2, nearer)});
    requireAllZero(filterStereoPrior(reference, pair), kReferencePixels,
                   "One vote leaves every label masked.");
}

// The reference gate: ambiguous, expensive, thin or non-finite reference labels
// never become eligible, and only those pixels stay masked.
void testLowConfidenceReferenceStaysMasked()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const Camera cam2 = testCamera(2, 0.8);
    const auto labels1 = planeLabels(cam1, 2.0);
    const auto labels2 = planeLabels(cam2, 2.0);

    // Four reference columns inside the accepted span, one rejection reason
    // each: cost above the pilot cap, ambiguous runner-up, thin support and a
    // non-finite depth.
    auto labels0 = planeLabels(cam0, 2.0);
    for (std::uint32_t y = 0; y < kHeight; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * kWidth;
        labels0[row + 100].cost = 0.4;
        labels0[row + 101].secondCost = 0.104;
        labels0[row + 102].support = 1;
        labels0[row + 103].depth = std::numeric_limits<double>::quiet_NaN();
    }
    const std::vector<StereoDepthView> sources =
        sourceList({view(cam1, labels1), view(cam2, labels2)});
    const StereoPrior prior = filterStereoPrior(view(cam0, labels0), sources);

    require(prior.eligible == kReferencePixels - 4 * kHeight, "Only confident labels are eligible.");
    require(prior.accepted == (kWidth - kFirstAcceptedColumn - 4) * kHeight,
            "Low-confidence columns stay masked and the rest are accepted.");
    const std::size_t row = static_cast<std::size_t>(60) * kWidth;
    for (std::uint32_t x = 100; x <= 103; ++x) {
        const SweepPixel& pixel = prior.pixels[row + x];
        require(!pixel.valid && pixel.depth == 0.0, "Rejected reference label stays zero.");
    }
    require(prior.pixels[row + 99].valid, "Neighbouring confident label is still accepted.");
    require(prior.pixels[row + 104].valid, "Neighbouring confident label is still accepted.");
}

// The view set is a precondition: sources must be 2..4 distinct other cameras
// with well-formed label maps. Malformed input is distinct from an empty result.
void testViewSetPreconditions()
{
    const Camera cam0 = testCamera(0, 0.0);
    const Camera cam1 = testCamera(1, 0.4);
    const Camera cam2 = testCamera(2, 0.8);
    const Camera cam3 = testCamera(3, 1.2);
    const Camera cam4 = testCamera(4, 1.6);
    const Camera cam5 = testCamera(5, 2.0);
    const auto labels0 = planeLabels(cam0, 2.0);
    const auto labels1 = planeLabels(cam1, 2.0);
    const auto labels2 = planeLabels(cam2, 2.0);
    const auto labels3 = planeLabels(cam3, 2.0);
    const auto labels4 = planeLabels(cam4, 2.0);
    const auto labels5 = planeLabels(cam5, 2.0);
    const StereoDepthView reference = view(cam0, labels0);

    const std::vector<StereoDepthView> single = sourceList({view(cam1, labels1)});
    const std::vector<StereoDepthView> duplicated =
        sourceList({view(cam1, labels1), view(cam1, labels1)});
    const std::vector<StereoDepthView> selfSourced =
        sourceList({view(cam0, labels0), view(cam1, labels1)});
    const std::vector<StereoDepthView> tooMany =
        sourceList({view(cam1, labels1), view(cam2, labels2), view(cam3, labels3),
                    view(cam4, labels4), view(cam5, labels5)});
    Camera broken = cam2;
    broken.intrinsics.fx = 0.0;
    const std::vector<StereoDepthView> uncalibrated =
        sourceList({view(cam1, labels1), view(broken, labels2)});
    const StereoDepthView shortMap{cam2,
                                   std::span<const SweepPixel>(labels2).first(labels2.size() - 1)};
    const std::vector<StereoDepthView> mismatched = sourceList({view(cam1, labels1), shortMap});
    const std::vector<StereoDepthView> wellFormed = sourceList({view(cam1, labels1), view(cam2, labels2)});

    for (const auto* invalid : {&single, &duplicated, &selfSourced, &tooMany, &uncalibrated, &mismatched}) {
        try {
            (void)filterStereoPrior(reference, *invalid);
            throw std::runtime_error("Malformed source set was accepted.");
        } catch (const std::invalid_argument&) {
        }
    }
    require(filterStereoPrior(reference, wellFormed).accepted == kAcceptedPixels,
            "A well-formed view set still accepts the plane.");
}

template <class Action>
void run(std::string_view name, Action action)
{
    action();
    std::cout << "PASS " << name << '\n';
}

} // namespace

int main()
{
    try {
        run("planar depth from two matching cameras", testPlanarDepthSurvivesTwoCameras);
        run("disagreeing and missing sources", testDisagreeingSourcesStayMasked);
        run("low confidence reference labels", testLowConfidenceReferenceStaysMasked);
        run("view set preconditions", testViewSetPreconditions);
        std::cout << "All stereo prior tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Stereo prior test failed: " << error.what() << '\n';
        return 1;
    }
}
