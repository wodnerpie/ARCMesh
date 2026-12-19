// `arcmesh readiness`: a bounded RGB-only reconstruction-readiness preview.
//
// It samples a handful of views from an ordinarily solved COLMAP model, runs the
// same native plane sweep as production at low resolution, and reports actual
// multi-view depth observability. It is advisory: no truth, masks, calibration or
// physical scale is read, and no status blocks a valid mesh.

#include "app/json.h"
#include "app/readiness.h"
#include "colmap/model.h"
#include "dense_common.h"
#include "geometry/camera.h"
#include "geometry/sweep.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using arcmesh::app::dense::LevelView;
using arcmesh::app::dense::SparseCheck;
using arcmesh::app::dense::checkAgainstSparsePoints;
using arcmesh::app::dense::loadLevelView;
using arcmesh::app::dense::resolveDepthRange;
using arcmesh::app::readiness::Decision;
using arcmesh::app::readiness::RangeCompatibility;
using arcmesh::app::readiness::Status;
using arcmesh::app::readiness::Summary;
using arcmesh::app::readiness::ViewMetrics;

struct Options {
    std::filesystem::path model;
    std::filesystem::path images;
    std::filesystem::path out;
    bool json = false;
    std::size_t views = 6;
    std::size_t sources = 2;
    double scale = 0.25;
    std::uint32_t planes = 32;
    std::uint32_t patch = 2;
    double depthMin = 0.0;
    double depthMax = 0.0;
};

[[nodiscard]] std::string narrow(std::wstring_view value)
{
    std::string result;
    result.reserve(value.size());
    for (const wchar_t character : value) {
        result.push_back(static_cast<char>(character));
    }
    return result;
}

Options parse(int count, wchar_t* const args[])
{
    Options options;
    auto needValue = [&](int& index) -> const wchar_t* {
        if (++index == count) {
            throw std::invalid_argument("Readiness option missing its value.");
        }
        return args[index];
    };
    for (int index = 0; index < count; ++index) {
        const std::wstring_view flag = args[index];
        if (flag == L"--json") {
            options.json = true;
        } else if (flag == L"--model") {
            options.model = needValue(index);
        } else if (flag == L"--images") {
            options.images = needValue(index);
        } else if (flag == L"--out") {
            options.out = needValue(index);
        } else if (flag == L"--views") {
            options.views = static_cast<std::size_t>(std::stoull(needValue(index)));
        } else if (flag == L"--sources") {
            options.sources = static_cast<std::size_t>(std::stoull(needValue(index)));
        } else if (flag == L"--scale") {
            options.scale = std::stod(needValue(index));
        } else if (flag == L"--planes") {
            options.planes = static_cast<std::uint32_t>(std::stoul(needValue(index)));
        } else if (flag == L"--patch") {
            options.patch = static_cast<std::uint32_t>(std::stoul(needValue(index)));
        } else if (flag == L"--depth-min") {
            options.depthMin = std::stod(needValue(index));
        } else if (flag == L"--depth-max") {
            options.depthMax = std::stod(needValue(index));
        } else {
            throw std::invalid_argument("Unknown readiness option.");
        }
    }
    if (options.model.empty() || options.images.empty()) {
        throw std::invalid_argument(
            "Readiness requires --model DIR --images DIR [--out PATH] [--json] "
            "[--views N] [--sources N] [--scale S] [--planes N] [--patch N] "
            "[--depth-min D --depth-max D].");
    }
    if (options.views < 3) {
        throw std::invalid_argument("--views must be at least 3.");
    }
    if (options.sources < 2) {
        throw std::invalid_argument("--sources must be at least 2.");
    }
    if (!(options.scale > 0.0 && options.scale <= 1.0)) {
        throw std::invalid_argument("--scale must be in (0, 1].");
    }
    if (options.planes < 2) {
        throw std::invalid_argument("--planes must be at least 2.");
    }
    if (options.patch < 1) {
        throw std::invalid_argument("--patch must be at least 1.");
    }
    const bool hasMin = options.depthMin > 0.0;
    const bool hasMax = options.depthMax > 0.0;
    if (hasMin != hasMax) {
        throw std::invalid_argument("Pass both --depth-min and --depth-max, or neither.");
    }
    if (hasMin && !(options.depthMax > options.depthMin)) {
        throw std::invalid_argument("--depth-max must be greater than --depth-min.");
    }
    return options;
}

struct LoadedView {
    std::uint64_t id = 0;
    std::string name;
    arcmesh::ColmapImage image;
    LevelView level;
};

struct RefResult {
    LoadedView* view = nullptr;
    std::vector<LoadedView*> sources;
    arcmesh::DepthRange range;
    arcmesh::SweepResult sweep;
    SparseCheck sparse;
    std::vector<std::uint8_t> support;
    std::size_t supportedPixels = 0;
};

struct Skip {
    std::uint64_t id = 0;
    std::string name;
    std::string reason;
};

[[nodiscard]] std::vector<std::uint64_t> sortedImageIds(const arcmesh::ColmapModel& model)
{
    std::vector<std::uint64_t> ids;
    ids.reserve(model.images.size());
    for (const auto& [id, image] : model.images) {
        (void)image;
        ids.push_back(id);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

[[nodiscard]] std::vector<std::uint64_t> sampleIds(const std::vector<std::uint64_t>& ids,
                                                   std::size_t count)
{
    if (count >= ids.size()) {
        return ids;
    }
    std::vector<std::uint64_t> sample;
    sample.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const double position = count == 1
                                    ? 0.0
                                    : static_cast<double>(index) *
                                          static_cast<double>(ids.size() - 1) /
                                          static_cast<double>(count - 1);
        const auto choice = static_cast<std::size_t>(std::llround(position));
        if (sample.empty() || sample.back() != ids[choice]) {
            sample.push_back(ids[choice]);
        }
    }
    return sample;
}

[[nodiscard]] std::size_t sharedPointCount(const arcmesh::ColmapImage& left,
                                           const arcmesh::ColmapImage& right)
{
    std::unordered_set<std::uint64_t> leftPoints;
    leftPoints.reserve(left.points2D.size());
    for (const auto& observation : left.points2D) {
        if (observation.point3DId != 0) {
            leftPoints.insert(observation.point3DId);
        }
    }
    std::size_t shared = 0;
    std::unordered_set<std::uint64_t> seen;
    for (const auto& observation : right.points2D) {
        if (observation.point3DId != 0 && leftPoints.count(observation.point3DId) != 0 &&
            seen.insert(observation.point3DId).second) {
            ++shared;
        }
    }
    return shared;
}

[[nodiscard]] double cameraDistance(const arcmesh::ColmapImage& left,
                                    const arcmesh::ColmapImage& right)
{
    return arcmesh::norm(left.worldToCamera.center() - right.worldToCamera.center());
}

[[nodiscard]] std::vector<LoadedView*> chooseSources(const LoadedView& reference,
                                                     const std::vector<LoadedView*>& loaded,
                                                     std::size_t count)
{
    struct Candidate {
        LoadedView* view = nullptr;
        std::size_t shared = 0;
        double distance = 0.0;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(loaded.size());
    for (LoadedView* view : loaded) {
        if (view == nullptr || view->id == reference.id) {
            continue;
        }
        candidates.push_back(
            {view, sharedPointCount(reference.image, view->image),
             cameraDistance(reference.image, view->image)});
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& left, const Candidate& right) {
        if (left.shared != right.shared) {
            return left.shared > right.shared;
        }
        if (left.distance != right.distance) {
            return left.distance < right.distance;
        }
        return left.view->id < right.view->id;
    });
    std::vector<LoadedView*> result;
    for (const Candidate& candidate : candidates) {
        if (result.size() >= count) {
            break;
        }
        if (candidate.shared == 0 && !result.empty()) {
            // A second source with no shared track is still allowed only when there is
            // no better option; the final selection below keeps the ordering stable.
        }
        result.push_back(candidate.view);
    }
    return result;
}

[[nodiscard]] std::vector<double> sparseDepths(const arcmesh::ColmapModel& model,
                                               const arcmesh::ColmapImage& image)
{
    std::vector<double> depths;
    depths.reserve(image.points2D.size());
    for (const auto& observation : image.points2D) {
        if (observation.point3DId == 0) {
            continue;
        }
        const auto point = model.points.find(observation.point3DId);
        if (point == model.points.end()) {
            continue;
        }
        const double z = image.worldToCamera.apply(point->second.position).z;
        if (std::isfinite(z) && z > 0.0) {
            depths.push_back(z);
        }
    }
    return depths;
}

[[nodiscard]] double planeSpacing(double depth, const arcmesh::DepthRange& range,
                                  std::uint32_t planes)
{
    if (!(depth > 0.0) || !(range.minDepth > 0.0) || !(range.maxDepth > range.minDepth) ||
        planes < 2) {
        return 0.0;
    }
    const double spacing = depth * depth * (1.0 / range.minDepth - 1.0 / range.maxDepth) /
                           static_cast<double>(planes - 1);
    return std::isfinite(spacing) && spacing > 0.0 ? spacing : 0.0;
}

[[nodiscard]] std::vector<std::uint8_t> supportMask(const arcmesh::ColmapModel& model,
                                                    const LoadedView& view)
{
    const arcmesh::Camera full = arcmesh::cameraForImage(model, view.image);
    const std::uint32_t width = view.level.camera.width;
    const std::uint32_t height = view.level.camera.height;
    std::vector<std::uint8_t> mask(static_cast<std::size_t>(width) * height, 0);
    const double radius = std::max(2.0, 0.05 * static_cast<double>(std::min(width, height)));
    const int reach = static_cast<int>(std::ceil(radius));
    for (const auto& observation : view.image.points2D) {
        if (observation.point3DId == 0) {
            continue;
        }
        const auto point = model.points.find(observation.point3DId);
        if (point == model.points.end()) {
            continue;
        }
        const arcmesh::ProjectedPoint projected = arcmesh::project(full, point->second.position);
        if (!projected.valid || !arcmesh::inImage(full, projected.u, projected.v)) {
            continue;
        }
        const double u = (projected.u + 0.5) * view.level.scale - 0.5;
        const double v = (projected.v + 0.5) * view.level.scale - 0.5;
        const int cx = static_cast<int>(std::lround(u));
        const int cy = static_cast<int>(std::lround(v));
        for (int dy = -reach; dy <= reach; ++dy) {
            for (int dx = -reach; dx <= reach; ++dx) {
                if (dx * dx + dy * dy > reach * reach) {
                    continue;
                }
                const int x = cx + dx;
                const int y = cy + dy;
                if (x >= 0 && y >= 0 && x < static_cast<int>(width) &&
                    y < static_cast<int>(height)) {
                    mask[static_cast<std::size_t>(y) * width + static_cast<std::size_t>(x)] = 1;
                }
            }
        }
    }
    return mask;
}

[[nodiscard]] double medianDepthOfValid(const arcmesh::SweepResult& sweep,
                                         const std::vector<std::uint8_t>& support)
{
    std::vector<double> depths;
    for (std::size_t index = 0; index < sweep.pixels.size(); ++index) {
        if (support[index] != 0 && sweep.pixels[index].valid) {
            depths.push_back(sweep.pixels[index].depth);
        }
    }
    return arcmesh::app::readiness::median(std::move(depths));
}

[[nodiscard]] double fraction(std::size_t numerator, std::size_t denominator)
{
    return denominator == 0 ? 0.0 : static_cast<double>(numerator) /
                                         static_cast<double>(denominator);
}

[[nodiscard]] std::string jsonNumber(double value)
{
    if (!std::isfinite(value)) {
        return "null";
    }
    std::ostringstream stream;
    stream << std::setprecision(9) << value;
    return stream.str();
}

void writeReportJson(std::ostream& out, const Options& options, const Decision& decision,
                     const RangeCompatibility& range, const Summary& summary,
                     const std::vector<ViewMetrics>& views, const std::vector<Skip>& skips,
                     bool modelLoaded, bool tracklessModel, const std::string& modelError,
                     double seconds)
{
    using arcmesh::app::writeJsonString;
    out << "{\n  \"schema_version\": 1,\n  \"kind\": \"arcmesh_reconstruction_readiness\",\n";
    out << "  \"status\": ";
    writeJsonString(out, arcmesh::app::readiness::statusName(decision.status));
    out << ",\n  \"reason\": ";
    writeJsonString(out, decision.reason);
    out << ",\n  \"advice\": ";
    writeJsonString(out, decision.advice);
    out << ",\n  \"model\": ";
    writeJsonString(out, options.model.generic_string());
    out << ",\n  \"images\": ";
    writeJsonString(out, options.images.generic_string());
    out << ",\n  \"model_loaded\": " << (modelLoaded ? "true" : "false")
        << ",\n  \"trackless_model\": " << (tracklessModel ? "true" : "false") << ",\n";
    if (!modelError.empty()) {
        out << "  \"model_error\": ";
        writeJsonString(out, modelError);
        out << ",\n";
    }
    out << "  \"sampling\": {\"views_requested\": " << options.views
        << ", \"sources\": " << options.sources << ", \"scale\": " << jsonNumber(options.scale)
        << ", \"planes\": " << options.planes << ", \"patch\": " << options.patch << "},\n";
    out << "  \"range\": {\"source\": ";
    writeJsonString(out, range.explicitRange ? (range.compatible ? "explicit" : "incompatible")
                                             : "auto");
    out << ", \"explicit\": " << (range.explicitRange ? "true" : "false")
        << ", \"min\": " << jsonNumber(range.minDepth)
        << ", \"max\": " << jsonNumber(range.maxDepth)
        << ", \"auto_min\": " << jsonNumber(range.autoMin)
        << ", \"auto_max\": " << jsonNumber(range.autoMax)
        << ", \"overlap\": " << jsonNumber(range.overlap) << ", \"advice\": ";
    writeJsonString(out, range.advice);
    out << "},\n";
    out << "  \"metrics\": {\"agreement_median\": " << jsonNumber(summary.medianAgreement)
        << ", \"agreement_p25\": " << jsonNumber(summary.p25Agreement)
        << ", \"agreement_p75\": " << jsonNumber(summary.p75Agreement)
        << ", \"coverage_median\": " << jsonNumber(summary.medianCoverage)
        << ", \"valid_median\": " << jsonNumber(summary.medianValid)
        << ", \"ambiguity_median\": " << jsonNumber(summary.medianAmbiguity)
        << ", \"background_valid_median\": " << jsonNumber(summary.medianBackgroundValid)
        << ", \"sparse_relative_median\": " << jsonNumber(summary.medianSparseRelative)
        << ", \"sparse_relative_p95\": " << jsonNumber(summary.p95SparseRelative)
        << ", \"supported_pixels_median\": " << summary.medianSupportedPixels << "},\n";
    out << "  \"uncertainty\": ";
    writeJsonString(out, summary.uncertainty);
    out << ",\n  \"views_requested\": " << summary.viewsRequested
        << ",\n  \"views_evaluated\": " << summary.viewsEvaluated
        << ",\n  \"views_skipped\": " << summary.viewsSkipped << ",\n  \"views\": [";
    for (std::size_t index = 0; index < views.size(); ++index) {
        const ViewMetrics& view = views[index];
        if (index != 0) {
            out << ',';
        }
        out << "\n    {\"id\": " << view.imageId << ", \"name\": ";
        writeJsonString(out, view.name);
        out << ", \"status\": \"evaluated\", \"supported_pixels\": " << view.supportedPixels
            << ", \"valid_pixels\": " << view.validPixels
            << ", \"valid_fraction\": " << jsonNumber(view.validFraction)
            << ", \"agreement\": " << view.agreement << ", \"mismatch\": " << view.mismatch
            << ", \"occluded\": " << view.occluded << ", \"unobserved\": " << view.unobserved
            << ", \"mutual_pixels\": " << view.mutualPixels
            << ", \"agreement_fraction\": " << jsonNumber(view.agreementFraction)
            << ", \"coverage_fraction\": " << jsonNumber(view.coverageFraction)
            << ", \"ambiguity_fraction\": " << jsonNumber(view.ambiguityFraction)
            << ", \"background_valid_fraction\": " << jsonNumber(view.backgroundValidFraction)
            << ", \"range_min\": " << jsonNumber(view.rangeMin)
            << ", \"range_max\": " << jsonNumber(view.rangeMax)
            << ", \"mean_cost\": " << jsonNumber(view.meanCost)
            << ", \"mean_support\": " << jsonNumber(view.meanSupport)
            << ", \"sparse_median\": " << jsonNumber(view.sparseMedian)
            << ", \"sparse_p95\": " << jsonNumber(view.sparseP95)
            << ", \"sparse_mean_relative\": " << jsonNumber(view.sparseMeanRelative) << '}';
    }
    out << "\n  ],\n  \"skipped\": [";
    for (std::size_t index = 0; index < skips.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << "\n    {\"id\": " << skips[index].id << ", \"name\": ";
        writeJsonString(out, skips[index].name);
        out << ", \"reason\": ";
        writeJsonString(out, skips[index].reason);
        out << '}';
    }
    out << "\n  ],\n  \"limitations\": [\"model units; no physical scale is inferred\", "
           "\"sparse-supported region is a proxy for object support\", "
           "\"sampled two-source sweeps are diagnostic, not a full dense reconstruction\", "
           "\"advisory status; no exit code blocks a valid mesh\"],\n";
    out << "  \"seconds\": " << jsonNumber(seconds) << "\n}\n";
}

void writeHuman(const Options& options, const Decision& decision, const RangeCompatibility& range,
                const Summary& summary, const std::vector<ViewMetrics>& views,
                const std::vector<Skip>& skips, double seconds)
{
    const double displayMin = range.explicitRange ? range.minDepth : range.autoMin;
    const double displayMax = range.explicitRange ? range.maxDepth : range.autoMax;
    std::cout << "reconstruction readiness: " << arcmesh::app::readiness::statusName(decision.status)
              << "\n  model: " << options.model.generic_string()
              << "\n  images: " << options.images.generic_string()
              << "\n  range: " << (range.explicitRange ? "explicit" : "auto") << " ["
              << displayMin << ", " << displayMax << "] auto ["
              << range.autoMin << ", " << range.autoMax << "] overlap " << range.overlap
              << "\n  views: " << summary.viewsRequested << " requested, "
              << summary.viewsEvaluated << " evaluated, " << summary.viewsSkipped << " skipped"
              << "\n  median agreement " << summary.medianAgreement << ", coverage "
              << summary.medianCoverage << ", valid " << summary.medianValid << ", ambiguity "
              << summary.medianAmbiguity << ", uncertainty " << summary.uncertainty
              << "\n  reason: " << decision.reason << "\n";
    for (const ViewMetrics& view : views) {
        std::cout << "  view " << view.imageId << " " << view.name << ": agreement "
                  << view.agreementFraction << ", coverage " << view.coverageFraction
                  << ", valid " << view.validFraction << ", supported " << view.supportedPixels
                  << "\n";
    }
    for (const Skip& skip : skips) {
        std::cout << "  skipped " << skip.id << " " << skip.name << ": " << skip.reason << "\n";
    }
    std::cout << "  advice: " << decision.advice << "\n  seconds: " << seconds << "\n";
}

} // namespace

int runReadiness(int count, wchar_t* const args[])
{
    if (count == 1 && std::wstring_view(args[0]) == L"--help") {
        std::cout << "Usage: arcmesh readiness --model DIRECTORY --images DIRECTORY [--out PATH]\n"
                     "           [--views N] [--sources N] [--scale S] [--planes N] [--patch N]\n"
                     "           [--depth-min D --depth-max D] [--json]\n"
                     "  Samples actual multi-view depth observability from an ordinarily solved\n"
                     "  model and reports proceed/warn/inconclusive before a long dense run.\n"
                     "  Advisory only: every status exits 0. Default depth range is derived from\n"
                     "  the model's sparse tracks in model units; an explicit range that does not\n"
                     "  overlap those depths is reported as incompatible, not as a quality score.\n";
        return 0;
    }
    const auto start = std::chrono::steady_clock::now();
    Options options;
    try {
        options = parse(count, args);
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }

    arcmesh::ColmapModel model;
    bool modelLoaded = false;
    std::string modelError;
    try {
        model = arcmesh::loadColmapTextModel(options.model);
        modelLoaded = true;
    } catch (const std::exception& error) {
        modelError = error.what();
    }

    RangeCompatibility range;
    Summary summary;
    std::vector<ViewMetrics> viewMetrics;
    std::vector<Skip> skips;
    std::vector<std::unique_ptr<LoadedView>> loaded;
    std::vector<std::unique_ptr<RefResult>> references;
    std::unordered_map<std::uint64_t, RefResult*> byId;
    bool enoughSources = false;
    bool anyValid = false;
    bool tracklessModel = false;
    std::size_t requestedViews = 0;
    std::vector<double> allSparseDepths;

    if (modelLoaded) {
        const std::vector<std::uint64_t> ids = sortedImageIds(model);
        const std::vector<std::uint64_t> sampled = sampleIds(ids, options.views);
        requestedViews = sampled.size();
        if (sampled.size() < 3) {
            skips.push_back({0, "", "fewer than three model images"});
        } else {
            for (const std::uint64_t id : sampled) {
                const auto imageIt = model.images.find(id);
                if (imageIt == model.images.end()) {
                    continue;
                }
                try {
                    auto entry = std::make_unique<LoadedView>();
                    entry->id = id;
                    entry->name = imageIt->second.name;
                    entry->image = imageIt->second;
                    entry->level = loadLevelView(model, entry->image, options.images, options.scale);
                    allSparseDepths = [&] {
                        std::vector<double> depths = sparseDepths(model, entry->image);
                        allSparseDepths.insert(allSparseDepths.end(), depths.begin(), depths.end());
                        return allSparseDepths;
                    }();
                    loaded.push_back(std::move(entry));
                } catch (const std::exception& error) {
                    skips.push_back({id, imageIt->second.name, error.what()});
                }
            }
            if (allSparseDepths.empty()) {
                tracklessModel = true;
                skips.push_back({0, "", "no sparse-point camera-z depths in the sampled views"});
            } else {
                const double autoMin = arcmesh::app::readiness::percentile(allSparseDepths, 0.05);
                const double autoMax = arcmesh::app::readiness::percentile(allSparseDepths, 0.95);
                range = arcmesh::app::readiness::checkRangeCompatibility(
                    allSparseDepths, options.depthMin, options.depthMax, autoMin, autoMax);
            }
        }
    } else {
        skips.push_back({0, "", modelError.empty() ? "model load failed" : modelError});
    }

    if (modelLoaded && !tracklessModel && range.compatible && loaded.size() >= 3) {
        std::vector<LoadedView*> loadedPointers;
        loadedPointers.reserve(loaded.size());
        for (const auto& entry : loaded) {
            loadedPointers.push_back(entry.get());
        }
        for (const auto& entry : loaded) {
            std::vector<LoadedView*> sources = chooseSources(*entry, loadedPointers, options.sources);
            if (sources.size() < 2) {
                skips.push_back({entry->id, entry->name, "fewer than two selected source views"});
                continue;
            }
            bool fromSparse = false;
            arcmesh::DepthRange depthRange;
            try {
                depthRange = resolveDepthRange(model, entry->image, options.depthMin,
                                               options.depthMax, fromSparse);
            } catch (const std::exception& error) {
                skips.push_back({entry->id, entry->name, error.what()});
                continue;
            }
            arcmesh::SweepOptions sweepOptions;
            sweepOptions.planeCount = options.planes;
            sweepOptions.patchRadius = options.patch;
            sweepOptions.minSupport = 1;
            sweepOptions.minDepth = depthRange.minDepth;
            sweepOptions.maxDepth = depthRange.maxDepth;
            std::vector<arcmesh::SweepSourceView> sweepSources;
            sweepSources.reserve(sources.size());
            for (LoadedView* source : sources) {
                sweepSources.push_back(
                    {source->level.camera, source->level.image, nullptr});
            }
            arcmesh::SweepResult sweep;
            try {
                sweep = arcmesh::sweepPlanes(entry->level.camera, entry->level.image, sweepSources,
                                             sweepOptions);
            } catch (const std::exception& error) {
                skips.push_back({entry->id, entry->name, error.what()});
                continue;
            }
            if (sweep.stats.validCount == 0) {
                skips.push_back({entry->id, entry->name, "no valid depth pixels"});
                continue;
            }
            const arcmesh::Camera full = arcmesh::cameraForImage(model, entry->image);
            SparseCheck sparse = checkAgainstSparsePoints(model, entry->image, full,
                                                          entry->level.scale,
                                                          entry->level.camera.width,
                                                          entry->level.camera.height,
                                                          sweep.pixels);
            auto reference = std::make_unique<RefResult>();
            reference->view = entry.get();
            reference->sources = std::move(sources);
            reference->range = depthRange;
            reference->sweep = std::move(sweep);
            reference->sparse = sparse;
            reference->support = supportMask(model, *entry);
            for (const std::uint8_t value : reference->support) {
                reference->supportedPixels += value != 0 ? 1 : 0;
            }
            byId[entry->id] = reference.get();
            references.push_back(std::move(reference));
            enoughSources = true;
            anyValid = true;
        }
    }

    for (const auto& referencePtr : references) {
        RefResult& reference = *referencePtr;
        const arcmesh::SweepResult& sweep = reference.sweep;
        ViewMetrics metrics;
        metrics.imageId = reference.view->id;
        metrics.name = reference.view->name;
        metrics.totalPixels = sweep.pixels.size();
        metrics.supportedPixels = reference.supportedPixels;
        metrics.rangeMin = reference.range.minDepth;
        metrics.rangeMax = reference.range.maxDepth;
        metrics.sparseMedian = reference.sparse.median;
        metrics.sparseP95 = reference.sparse.p95;
        metrics.sparseMeanRelative = reference.sparse.meanRelative;

        std::vector<double> validDepths;
        double costSum = 0.0;
        double supportSum = 0.0;
        std::size_t backgroundValid = 0;
        std::size_t backgroundPixels = 0;
        for (std::size_t index = 0; index < sweep.pixels.size(); ++index) {
            const bool supported = reference.support[index] != 0;
            const arcmesh::SweepPixel& pixel = sweep.pixels[index];
            if (!supported) {
                ++backgroundPixels;
                if (pixel.valid) {
                    ++backgroundValid;
                }
                continue;
            }
            if (!pixel.valid) {
                continue;
            }
            ++metrics.validPixels;
            validDepths.push_back(pixel.depth);
            costSum += pixel.cost;
            supportSum += pixel.support;
            if (pixel.secondCost > pixel.cost && pixel.secondCost - pixel.cost < 0.02) {
                ++metrics.ambiguousPixels;
            }
        }
        metrics.backgroundValidPixels = backgroundValid;
        metrics.backgroundPixels = backgroundPixels;
        metrics.validFraction = fraction(metrics.validPixels, metrics.supportedPixels);
        metrics.ambiguityFraction = fraction(metrics.ambiguousPixels, metrics.validPixels);
        metrics.backgroundValidFraction = fraction(backgroundValid, backgroundPixels);
        metrics.meanCost = metrics.validPixels == 0 ? 0.0 : costSum / metrics.validPixels;
        metrics.meanSupport = metrics.validPixels == 0 ? 0.0 : supportSum / metrics.validPixels;
        const double medianDepth = arcmesh::app::readiness::median(validDepths);
        if (medianDepth > 0.0) {
            metrics.sparseMedian = reference.sparse.median / medianDepth;
            metrics.sparseP95 = reference.sparse.p95 / medianDepth;
        }

        const std::uint32_t width = sweep.width;
        for (std::size_t index = 0; index < sweep.pixels.size(); ++index) {
            if (reference.support[index] == 0 || !sweep.pixels[index].valid) {
                continue;
            }
            const std::uint32_t x = static_cast<std::uint32_t>(index % width);
            const std::uint32_t y = static_cast<std::uint32_t>(index / width);
            const arcmesh::UnprojectedPoint world = arcmesh::unproject(
                reference.view->level.camera, x, y, sweep.pixels[index].depth);
            if (!world.valid) {
                ++metrics.unobserved;
                continue;
            }
            bool anyAgreement = false;
            bool anyMismatch = false;
            for (LoadedView* source : reference.sources) {
                const auto sourceIt = byId.find(source->id);
                if (sourceIt == byId.end()) {
                    ++metrics.unobserved;
                    continue;
                }
                const arcmesh::SweepResult& sourceSweep = sourceIt->second->sweep;
                const arcmesh::ProjectedPoint projected =
                    arcmesh::project(source->level.camera, world.world);
                if (!projected.valid ||
                    !arcmesh::inImage(source->level.camera, projected.u, projected.v)) {
                    ++metrics.unobserved;
                    continue;
                }
                const long sx = std::lround(projected.u);
                const long sy = std::lround(projected.v);
                if (sx < 0 || sy < 0 || sx >= static_cast<long>(sourceSweep.width) ||
                    sy >= static_cast<long>(sourceSweep.height)) {
                    ++metrics.unobserved;
                    continue;
                }
                const arcmesh::SweepPixel& sourcePixel =
                    sourceSweep.pixels[static_cast<std::size_t>(sy) * sourceSweep.width +
                                       static_cast<std::size_t>(sx)];
                if (!sourcePixel.valid) {
                    ++metrics.unobserved;
                    continue;
                }
                const double zReference = sweep.pixels[index].depth;
                double tolerance = std::max(0.01 * zReference,
                                            1.5 * planeSpacing(zReference, reference.range,
                                                               options.planes));
                if (!(tolerance > 0.0) || !std::isfinite(tolerance)) {
                    tolerance = 0.01 * zReference;
                }
                if (std::fabs(sourcePixel.depth - zReference) <= tolerance) {
                    ++metrics.agreement;
                    anyAgreement = true;
                } else if (sourcePixel.depth < zReference) {
                    ++metrics.occluded;
                } else {
                    ++metrics.mismatch;
                    anyMismatch = true;
                }
            }
            if (anyAgreement || anyMismatch) {
                ++metrics.mutualPixels;
            }
        }
        metrics.agreementFraction = fraction(metrics.agreement,
                                             metrics.agreement + metrics.mismatch);
        metrics.coverageFraction = fraction(metrics.mutualPixels, metrics.validPixels);
        viewMetrics.push_back(std::move(metrics));
    }

    summary = arcmesh::app::readiness::summarize(viewMetrics);
    summary.viewsRequested = requestedViews;
    summary.viewsEvaluated = viewMetrics.size();
    summary.viewsSkipped =
        requestedViews > viewMetrics.size() ? requestedViews - viewMetrics.size() : 0;
    const Decision decision = arcmesh::app::readiness::classify(
        summary, range, modelLoaded, tracklessModel, enoughSources, anyValid);

    std::ostringstream json;
    const auto end = std::chrono::steady_clock::now();
    const double seconds =
        std::chrono::duration<double>(end - start).count();
    writeReportJson(json, options, decision, range, summary, viewMetrics, skips, modelLoaded,
                    tracklessModel, modelError, seconds);

    if (!options.out.empty()) {
        std::ofstream file(options.out);
        if (!file) {
            std::cerr << "cannot open --out " << options.out.generic_string() << "\n";
            return 1;
        }
        file << json.str();
    }
    if (options.json) {
        std::cout << json.str();
    } else {
        writeHuman(options, decision, range, summary, viewMetrics, skips, seconds);
    }
    return 0;
}
