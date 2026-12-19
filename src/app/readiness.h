#pragma once

// Pure decision helpers for `arcmesh readiness`. The CLI samples actual multi-view
// depth observability; these helpers turn the per-view evidence into a bounded,
// advisory proceed/warn/inconclusive report. No truth, calibration or physical
// scale is read here.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace arcmesh::app::readiness {

enum class Status { Proceed, Warn, Inconclusive };

[[nodiscard]] inline const char* statusName(Status status)
{
    switch (status) {
    case Status::Proceed:
        return "proceed";
    case Status::Warn:
        return "warn";
    case Status::Inconclusive:
        return "inconclusive";
    }
    return "inconclusive";
}

struct ViewMetrics {
    std::uint64_t imageId = 0;
    std::string name;
    std::size_t totalPixels = 0;
    std::size_t supportedPixels = 0;
    std::size_t validPixels = 0;
    std::size_t ambiguousPixels = 0;
    std::size_t agreement = 0;
    std::size_t mismatch = 0;
    std::size_t occluded = 0;
    std::size_t unobserved = 0;
    std::size_t mutualPixels = 0;
    std::size_t backgroundValidPixels = 0;
    std::size_t backgroundPixels = 0;
    double rangeMin = 0.0;
    double rangeMax = 0.0;
    double meanCost = 0.0;
    double meanSupport = 0.0;
    double sparseMedian = 0.0;
    double sparseP95 = 0.0;
    double sparseMeanRelative = 0.0;
    double agreementFraction = 0.0;
    double coverageFraction = 0.0;
    double validFraction = 0.0;
    double ambiguityFraction = 0.0;
    double backgroundValidFraction = 0.0;
};

struct Summary {
    std::size_t viewsRequested = 0;
    std::size_t viewsEvaluated = 0;
    std::size_t viewsSkipped = 0;
    double medianAgreement = 0.0;
    double p25Agreement = 0.0;
    double p75Agreement = 0.0;
    double medianCoverage = 0.0;
    double medianValid = 0.0;
    double medianAmbiguity = 0.0;
    double medianBackgroundValid = 0.0;
    double medianSparseRelative = 0.0;
    double p95SparseRelative = 0.0;
    std::size_t medianSupportedPixels = 0;
    std::string uncertainty = "high";
};

struct RangeCompatibility {
    bool explicitRange = false;
    double minDepth = 0.0;
    double maxDepth = 0.0;
    double autoMin = 0.0;
    double autoMax = 0.0;
    double overlap = 1.0;
    bool compatible = true;
    std::string advice;
};

struct Decision {
    Status status = Status::Inconclusive;
    std::string reason;
    std::string advice;
};

[[nodiscard]] inline double percentile(std::vector<double> values, double fraction)
{
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double clamped = std::clamp(fraction, 0.0, 1.0);
    const double position = clamped * static_cast<double>(values.size() - 1);
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const auto upper = static_cast<std::size_t>(std::ceil(position));
    const double weight = position - static_cast<double>(lower);
    return values[lower] * (1.0 - weight) + values[upper] * weight;
}

[[nodiscard]] inline double median(std::vector<double> values)
{
    return percentile(std::move(values), 0.5);
}

[[nodiscard]] inline Summary summarize(const std::vector<ViewMetrics>& views)
{
    Summary summary;
    summary.viewsEvaluated = views.size();
    if (views.empty()) {
        return summary;
    }
    std::vector<double> agreement;
    std::vector<double> coverage;
    std::vector<double> valid;
    std::vector<double> ambiguity;
    std::vector<double> background;
    std::vector<double> sparse;
    std::vector<double> supported;
    agreement.reserve(views.size());
    coverage.reserve(views.size());
    valid.reserve(views.size());
    ambiguity.reserve(views.size());
    background.reserve(views.size());
    sparse.reserve(views.size());
    supported.reserve(views.size());
    for (const ViewMetrics& view : views) {
        agreement.push_back(view.agreementFraction);
        coverage.push_back(view.coverageFraction);
        valid.push_back(view.validFraction);
        ambiguity.push_back(view.ambiguityFraction);
        background.push_back(view.backgroundValidFraction);
        sparse.push_back(view.sparseMeanRelative);
        supported.push_back(static_cast<double>(view.supportedPixels));
    }
    summary.medianAgreement = median(agreement);
    summary.p25Agreement = percentile(agreement, 0.25);
    summary.p75Agreement = percentile(agreement, 0.75);
    summary.medianCoverage = median(coverage);
    summary.medianValid = median(valid);
    summary.medianAmbiguity = median(ambiguity);
    summary.medianBackgroundValid = median(background);
    summary.medianSparseRelative = median(sparse);
    summary.p95SparseRelative = percentile(sparse, 0.95);
    summary.medianSupportedPixels =
        static_cast<std::size_t>(std::max(0.0, median(supported)));
    const double iqr = summary.p75Agreement - summary.p25Agreement;
    // A tiny epsilon keeps an exactly-on-threshold IQR from flipping class through
    // floating-point representation noise.
    if (summary.viewsEvaluated < 4 || iqr > 0.30 + 1e-9) {
        summary.uncertainty = "high";
    } else if (summary.viewsEvaluated < 5 || iqr > 0.15 + 1e-9) {
        summary.uncertainty = "medium";
    } else {
        summary.uncertainty = "low";
    }
    return summary;
}

[[nodiscard]] inline RangeCompatibility checkRangeCompatibility(
    const std::vector<double>& sparseDepths, double minDepth, double maxDepth, double autoMin,
    double autoMax)
{
    RangeCompatibility result;
    result.autoMin = autoMin;
    result.autoMax = autoMax;
    if (!(minDepth > 0.0 && maxDepth > minDepth)) {
        result.explicitRange = false;
        result.overlap = 1.0;
        result.compatible = true;
        result.advice = "auto_range";
        return result;
    }
    result.explicitRange = true;
    result.minDepth = minDepth;
    result.maxDepth = maxDepth;
    if (sparseDepths.empty()) {
        result.overlap = 0.0;
        result.compatible = false;
        result.advice = "incompatible_range_no_sparse_depth";
        return result;
    }
    std::size_t inside = 0;
    for (const double depth : sparseDepths) {
        if (depth >= minDepth && depth <= maxDepth) {
            ++inside;
        }
    }
    result.overlap = static_cast<double>(inside) / static_cast<double>(sparseDepths.size());
    result.compatible = result.overlap >= 0.05;
    if (!result.compatible) {
        result.advice = "incompatible_range";
    } else if (result.overlap < 0.50) {
        result.advice = "range_partial";
    } else {
        result.advice = "explicit_range";
    }
    return result;
}

[[nodiscard]] inline Decision classify(const Summary& summary, const RangeCompatibility& range,
                                       bool modelLoaded, bool tracklessModel, bool enoughSources,
                                       bool anyValid)
{
    Decision decision;
    if (!modelLoaded) {
        decision.status = Status::Inconclusive;
        decision.reason = "model could not be loaded";
        decision.advice = "run `arcmesh colmap`/`arcmesh align` and retry with a solved model";
        return decision;
    }
    if (tracklessModel) {
        decision.status = Status::Inconclusive;
        decision.reason = "model has no sparse-point depths; preview is not applicable";
        decision.advice = "use a solved model with sparse tracks, or use the known-camera path";
        return decision;
    }
    if (!range.compatible) {
        decision.status = Status::Inconclusive;
        decision.reason = "explicit depth range is incompatible with the model's sparse depths";
        decision.advice = "omit --depth-min/--depth-max and let the preview use the auto range";
        return decision;
    }
    if (summary.viewsEvaluated < 3) {
        decision.status = Status::Inconclusive;
        decision.reason = "fewer than three usable sampled views";
        decision.advice = "check image registration and image paths; at least three views are needed";
        return decision;
    }
    if (!enoughSources) {
        decision.status = Status::Inconclusive;
        decision.reason = "fewer than two usable source views for a sampled reference";
        decision.advice = "add overlapping views or check the model's sparse tracks";
        return decision;
    }
    if (!anyValid) {
        decision.status = Status::Inconclusive;
        decision.reason = "the sampled sweeps produced no valid depth";
        decision.advice = "check texture, exposure and depth-range compatibility";
        return decision;
    }
    if (summary.medianSupportedPixels < 100) {
        decision.status = Status::Inconclusive;
        decision.reason = "too few sparse-supported pixels in the sampled views";
        decision.advice = "use a model with object-covering sparse tracks or a larger preview scale";
        return decision;
    }
    if (summary.viewsEvaluated < 5) {
        decision.status = Status::Warn;
        decision.reason = "too few sampled views for a confident proceed";
        decision.advice = "add at least five overlapping views before a long dense run";
        return decision;
    }
    // Ambiguity is the primary depth-observability gate: the runner-up cost gap
    // measures whether the multi-view match is decisive. Mutual agreement is kept
    // as a sanity check and as per-view evidence, but at preview resolution it is
    // too sensitive to occlusions/footprint quantization to be the primary gate.
    if (summary.medianAgreement >= 0.05 && summary.medianCoverage >= 0.20 &&
        summary.medianValid >= 0.20 && summary.medianAmbiguity <= 0.50) {
        decision.status = Status::Proceed;
        decision.reason = "sampled multi-view depth observability is decisive and consistent";
        decision.advice = "proceed to the long dense run; keep the preview report with the capture";
        return decision;
    }
    decision.status = Status::Warn;
    decision.reason = "sampled multi-view depth observability is weak or inconsistent";
    decision.advice = "inspect the per-view metrics; add views/overlap or check calibration before a long dense run";
    return decision;
}

} // namespace arcmesh::app::readiness
