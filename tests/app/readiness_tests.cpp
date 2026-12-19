// Unit tests for the pure readiness-preview decision helpers. The CLI itself is
// exercised end-to-end by the evidence-root runner; these tests keep the frozen
// thresholds and the range/uncertainty arithmetic independent of image data.

#include "app/readiness.h"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void require(bool condition, const std::string& what)
{
    if (condition) {
        std::cout << "PASS " << what << '\n';
    } else {
        ++failures;
        std::cerr << "FAIL " << what << '\n';
    }
}

void testPercentiles()
{
    std::vector<double> values = {0.0, 0.25, 0.5, 0.75, 1.0};
    require(std::fabs(arcmesh::app::readiness::median(values) - 0.5) < 1e-12,
            "median of five values");
    require(std::fabs(arcmesh::app::readiness::percentile(values, 0.25) - 0.25) < 1e-12,
            "p25 of five values");
    require(std::fabs(arcmesh::app::readiness::percentile(values, 0.75) - 0.75) < 1e-12,
            "p75 of five values");
    require(arcmesh::app::readiness::median({}) == 0.0, "empty median is zero");
}

arcmesh::app::readiness::ViewMetrics view(double agreement, double coverage, double valid,
                                          double ambiguity, std::size_t supported = 1000)
{
    arcmesh::app::readiness::ViewMetrics result;
    result.supportedPixels = supported;
    result.validPixels = static_cast<std::size_t>(valid * supported);
    result.agreementFraction = agreement;
    result.coverageFraction = coverage;
    result.validFraction = valid;
    result.ambiguityFraction = ambiguity;
    result.backgroundValidFraction = 0.1;
    result.sparseMeanRelative = 0.01;
    return result;
}

void testSummaryAndUncertainty()
{
    const std::vector<arcmesh::app::readiness::ViewMetrics> views = {
        view(0.90, 0.60, 0.70, 0.10), view(0.80, 0.55, 0.65, 0.12),
        view(0.70, 0.50, 0.60, 0.14), view(0.60, 0.45, 0.55, 0.16)};
    const auto summary = arcmesh::app::readiness::summarize(views);
    require(summary.viewsEvaluated == 4, "summary counts four views");
    require(std::fabs(summary.medianAgreement - 0.75) < 1e-12, "agreement median");
    require(std::fabs(summary.p25Agreement - 0.675) < 1e-12, "agreement p25");
    require(std::fabs(summary.p75Agreement - 0.825) < 1e-12, "agreement p75");
    require(summary.uncertainty == "medium", "four-view sample has at least medium uncertainty");

    const std::vector<arcmesh::app::readiness::ViewMetrics> spread = {
        view(0.95, 0.60, 0.70, 0.10), view(0.10, 0.20, 0.30, 0.40),
        view(0.90, 0.55, 0.65, 0.12), view(0.05, 0.10, 0.20, 0.50)};
    require(arcmesh::app::readiness::summarize(spread).uncertainty == "high",
            "wide spread is high uncertainty");
}

void testRangeCompatibility()
{
    const std::vector<double> depths = {3.0, 3.2, 3.5, 4.0};
    const auto incompatible = arcmesh::app::readiness::checkRangeCompatibility(
        depths, 0.28, 0.80, 2.9, 4.1);
    require(incompatible.explicitRange, "explicit range is recorded");
    require(!incompatible.compatible, "metric range is incompatible with model units");
    require(incompatible.advice == "incompatible_range", "incompatible advice");

    const auto partial = arcmesh::app::readiness::checkRangeCompatibility(
        depths, 3.3, 3.6, 2.9, 4.1);
    require(partial.compatible, "partial overlap runs");
    require(partial.advice == "range_partial", "partial advice");
    require(std::fabs(partial.overlap - 0.25) < 1e-12, "partial overlap fraction");

    const auto full = arcmesh::app::readiness::checkRangeCompatibility(
        depths, 3.0, 3.5, 2.9, 4.1);
    require(full.compatible && full.advice == "explicit_range", "full overlap advice");
    require(std::fabs(full.overlap - 0.75) < 1e-12, "full overlap fraction");

    const auto automatic = arcmesh::app::readiness::checkRangeCompatibility(
        depths, 0.0, 0.0, 2.9, 4.1);
    require(!automatic.explicitRange && automatic.compatible &&
                automatic.advice == "auto_range",
            "auto range is accepted");
}

arcmesh::app::readiness::Summary summary(double agreement, double coverage, double valid,
                                         double ambiguity = 0.10)
{
    arcmesh::app::readiness::Summary result;
    result.viewsEvaluated = 6;
    result.medianAgreement = agreement;
    result.medianCoverage = coverage;
    result.medianValid = valid;
    result.medianAmbiguity = ambiguity;
    result.medianSupportedPixels = 1000;
    return result;
}

void testClassification()
{
    const auto autoRange = arcmesh::app::readiness::checkRangeCompatibility({3.0}, 0.0, 0.0,
                                                                            2.9, 4.1);
    const auto good = arcmesh::app::readiness::classify(summary(0.80, 0.50, 0.60), autoRange,
                                                        true, false, true, true);
    require(good.status == arcmesh::app::readiness::Status::Proceed, "good metrics proceed");

    const auto weak = arcmesh::app::readiness::classify(summary(0.30, 0.10, 0.10), autoRange,
                                                         true, false, true, true);
    require(weak.status == arcmesh::app::readiness::Status::Warn, "weak metrics warn");

    const auto ambiguous = arcmesh::app::readiness::classify(summary(0.80, 0.50, 0.60, 0.80),
                                                             autoRange, true, false, true, true);
    require(ambiguous.status == arcmesh::app::readiness::Status::Warn,
            "high depth ambiguity warns even with high agreement");

    const auto disagreeing = arcmesh::app::readiness::classify(summary(0.01, 0.50, 0.60, 0.10),
                                                               autoRange, true, false, true, true);
    require(disagreeing.status == arcmesh::app::readiness::Status::Warn,
            "near-zero mutual agreement warns");

    const auto incompatible = arcmesh::app::readiness::checkRangeCompatibility(
        {3.0}, 0.28, 0.80, 2.9, 4.1);
    const auto rangeRefusal = arcmesh::app::readiness::classify(
        summary(0.80, 0.50, 0.60), incompatible, true, false, true, true);
    require(rangeRefusal.status == arcmesh::app::readiness::Status::Inconclusive,
            "incompatible range is inconclusive, not a quality failure");

    auto tooFew = summary(0.80, 0.50, 0.60);
    tooFew.viewsEvaluated = 2;
    require(arcmesh::app::readiness::classify(tooFew, autoRange, true, false, true, true).status ==
                arcmesh::app::readiness::Status::Inconclusive,
            "fewer than three views is inconclusive");

    auto fourViews = summary(0.80, 0.50, 0.60);
    fourViews.viewsEvaluated = 4;
    require(arcmesh::app::readiness::classify(fourViews, autoRange, true, false, true, true).status ==
                arcmesh::app::readiness::Status::Warn,
            "four views warns rather than claiming proceed");

    require(arcmesh::app::readiness::classify(summary(0.80, 0.50, 0.60), autoRange, false, false, true,
                                               true)
                    .status == arcmesh::app::readiness::Status::Inconclusive,
            "missing model is inconclusive");

    require(arcmesh::app::readiness::classify(summary(0.80, 0.50, 0.60), autoRange, true, true,
                                               true, true)
                    .status == arcmesh::app::readiness::Status::Inconclusive,
            "trackless known-camera model is not applicable");

    auto tooLittleSupport = summary(0.80, 0.50, 0.60);
    tooLittleSupport.medianSupportedPixels = 99;
    require(arcmesh::app::readiness::classify(tooLittleSupport, autoRange, true, false, true, true)
                    .status == arcmesh::app::readiness::Status::Inconclusive,
            "too little sparse support is inconclusive");
}

} // namespace

int main()
{
    testPercentiles();
    testSummaryAndUncertainty();
    testRangeCompatibility();
    testClassification();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "all readiness tests passed\n";
    return 0;
}
