#include "colmap/model.h"
#include "dense_common.h"
#include "geometry/patchmatch.h"
#include "geometry/sweep.h"
#include "gpu/patchmatch.h"
#include "gpu/runtime.h"
#include "json.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::app::dense::LevelView;
using arcmesh::app::dense::SparseCheck;
using arcmesh::app::dense::checkAgainstSparsePoints;
using arcmesh::app::dense::loadLevelView;

struct Options {
    std::filesystem::path model;
    std::filesystem::path images;
    std::uint64_t reference = 0;
    std::vector<std::uint64_t> sources;
    std::uint32_t planes = 64;      // sweep-prior planes
    std::uint32_t patch = 2;
    std::uint32_t minSupport = 1;
    std::uint32_t iterations = 8;
    std::uint64_t seed = 0x9E3779B97F4A7C15ULL;
    double scale = 0.25;
    double depthMin = 0.0;
    double depthMax = 0.0;
    std::string consistency = "sweep"; // sweep | none
    std::string device = "cpu";        // cpu | gpu | both
    bool json = false;
};

std::uint64_t parseId(std::wstring_view text, const wchar_t* flag)
{
    try {
        std::size_t used = 0;
        const auto value = std::stoull(std::wstring(text), &used);
        if (used != text.size() || value == 0) {
            throw std::invalid_argument("bad id");
        }
        return value;
    } catch (...) {
        std::wstring message = std::wstring(L"Invalid positive image id for ") + flag;
        throw std::invalid_argument(std::string(message.begin(), message.end()));
    }
}

std::uint64_t parseSeed(std::wstring_view text)
{
    try {
        std::size_t used = 0;
        const auto value = std::stoull(std::wstring(text), &used, 0);
        if (used != text.size()) {
            throw std::invalid_argument("bad seed");
        }
        return value;
    } catch (...) {
        throw std::invalid_argument("Invalid --seed (decimal or 0x hex).");
    }
}

Options parse(int count, wchar_t* const args[])
{
    Options options;
    auto needValue = [&](int& index) -> const wchar_t* {
        if (++index == count) {
            throw std::invalid_argument("PatchMatch option missing its value.");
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
        } else if (flag == L"--reference") {
            options.reference = parseId(needValue(index), L"--reference");
        } else if (flag == L"--sources") {
            const std::wstring text = needValue(index);
            std::size_t start = 0;
            while (start <= text.size()) {
                const auto comma = text.find(L',', start);
                const auto part = text.substr(start, comma == std::wstring::npos
                                                           ? std::wstring::npos
                                                           : comma - start);
                if (!part.empty()) {
                    options.sources.push_back(parseId(part, L"--sources"));
                }
                if (comma == std::wstring::npos) {
                    break;
                }
                start = comma + 1;
            }
        } else if (flag == L"--planes") {
            options.planes = static_cast<std::uint32_t>(std::stoul(needValue(index)));
        } else if (flag == L"--patch") {
            options.patch = static_cast<std::uint32_t>(std::stoul(needValue(index)));
        } else if (flag == L"--min-support") {
            options.minSupport = static_cast<std::uint32_t>(std::stoul(needValue(index)));
        } else if (flag == L"--iterations") {
            options.iterations = static_cast<std::uint32_t>(std::stoul(needValue(index)));
        } else if (flag == L"--seed") {
            options.seed = parseSeed(needValue(index));
        } else if (flag == L"--scale") {
            options.scale = std::stod(needValue(index));
        } else if (flag == L"--depth-min") {
            options.depthMin = std::stod(needValue(index));
        } else if (flag == L"--depth-max") {
            options.depthMax = std::stod(needValue(index));
        } else if (flag == L"--consistency") {
            const std::wstring text = needValue(index);
            options.consistency = std::string(text.begin(), text.end());
        } else if (flag == L"--device") {
            const std::wstring text = needValue(index);
            options.device = std::string(text.begin(), text.end());
        } else {
            throw std::invalid_argument("Unknown patchmatch option.");
        }
    }
    if (options.model.empty() || options.images.empty() || options.reference == 0 ||
        options.sources.empty()) {
        throw std::invalid_argument(
            "PatchMatch requires --model DIR --images DIR --reference ID --sources ID[,ID...] "
            "[--planes N] [--patch N] [--min-support N] [--iterations N] [--seed N] [--scale S] "
            "[--depth-min D] [--depth-max D] [--consistency sweep|none] [--device cpu|gpu|both] "
            "[--json].");
    }
    if (options.sources.size() > 2) {
        throw std::invalid_argument(
            "T015 PatchMatch supports at most two sources (three views).");
    }
    if (options.consistency != "sweep" && options.consistency != "none") {
        throw std::invalid_argument("--consistency must be sweep or none.");
    }
    if (options.device != "cpu" && options.device != "gpu" && options.device != "both") {
        throw std::invalid_argument("--device must be cpu, gpu or both.");
    }
    for (const auto id : options.sources) {
        if (id == options.reference) {
            throw std::invalid_argument("A source id must differ from the reference id.");
        }
    }
    return options;
}

// Per-sparse-point comparison of two depth maps over the same reference view:
// how often each map is closer to the track point (the failure-pattern log).
struct SparseDelta {
    std::size_t compared = 0;
    std::size_t patchMatchBetter = 0;
    std::size_t sweepBetter = 0;
    std::size_t equal = 0;
};

template <class PixelA, class PixelB>
SparseDelta sparseErrorDelta(const arcmesh::ColmapModel& model,
                             const arcmesh::ColmapImage& referenceImage,
                             const arcmesh::Camera& fullCamera, double levelScale,
                             std::uint32_t width, std::uint32_t height,
                             const std::vector<PixelA>& a, const std::vector<PixelB>& b)
{
    SparseDelta delta;
    for (const auto& observation : referenceImage.points2D) {
        if (observation.point3DId == 0) {
            continue;
        }
        const auto pointIt = model.points.find(observation.point3DId);
        if (pointIt == model.points.end()) {
            continue;
        }
        const auto projected = arcmesh::project(fullCamera, pointIt->second.position);
        if (!projected.valid || !arcmesh::inImage(fullCamera, projected.u, projected.v)) {
            continue;
        }
        const double us = (projected.u + 0.5) * levelScale - 0.5;
        const double vs = (projected.v + 0.5) * levelScale - 0.5;
        const auto x = static_cast<std::int64_t>(std::lround(us));
        const auto y = static_cast<std::int64_t>(std::lround(vs));
        if (x < 0 || y < 0 || x >= static_cast<std::int64_t>(width) ||
            y >= static_cast<std::int64_t>(height)) {
            continue;
        }
        const auto& pa = a[static_cast<std::size_t>(y) * width + static_cast<std::uint32_t>(x)];
        const auto& pb = b[static_cast<std::size_t>(y) * width + static_cast<std::uint32_t>(x)];
        if (!pa.valid || !pb.valid) {
            continue;
        }
        const double ea = std::fabs(pa.depth - projected.depth);
        const double eb = std::fabs(pb.depth - projected.depth);
        ++delta.compared;
        if (ea < eb - 1e-12) {
            ++delta.patchMatchBetter;
        } else if (eb < ea - 1e-12) {
            ++delta.sweepBetter;
        } else {
            ++delta.equal;
        }
    }
    return delta;
}

// Host-side CPU-shaped view of a GPU PatchMatch result, for the sparse check
// and the sweep comparison when --device gpu runs alone.
arcmesh::PatchMatchResult asPatchMatchResult(const arcmesh::GpuPatchMatchResult& gpu)
{
    arcmesh::PatchMatchResult result;
    result.width = gpu.width;
    result.height = gpu.height;
    result.stats = {};
    result.stats.pixelCount = gpu.stats.pixelCount;
    result.stats.validCount = gpu.stats.validCount;
    result.stats.flatCount = gpu.stats.flatCount;
    result.stats.lowSupportCount = gpu.stats.lowSupportCount;
    result.stats.borderCount = gpu.stats.borderCount;
    result.stats.inconsistentCount = gpu.stats.inconsistentCount;
    result.stats.lowConfidenceCount = gpu.stats.lowConfidenceCount;
    result.stats.meanCost = gpu.stats.meanCost;
    result.stats.meanSupport = gpu.stats.meanSupport;
    result.stats.meanConfidence = gpu.stats.meanConfidence;
    result.stats.iterationsRun = gpu.stats.iterationsRun;
    result.pixels.resize(gpu.pixels.size());
    for (std::size_t index = 0; index < gpu.pixels.size(); ++index) {
        const auto& g = gpu.pixels[index];
        auto& c = result.pixels[index];
        c.depth = g.depth;
        c.inverseDepth = g.inverseDepth;
        c.normal = {g.normal[0], g.normal[1], g.normal[2]};
        c.cost = g.cost;
        c.secondCost = g.secondCost;
        c.support = g.support;
        c.consistentViews = g.consistentViews;
        c.confidence = g.confidence;
        c.valid = g.valid != 0;
        c.consistent = g.consistent != 0;
    }
    return result;
}

// CPU vs GPU PatchMatch parity report (same matched-pixel convention as the
// sweep parity: only low-cost CPU pixels are compared closely).
struct PmParity {
    std::size_t validMismatch = 0;
    std::size_t matched = 0;
    std::size_t withinTol = 0;
    std::size_t supportMismatch = 0;
    std::size_t consistencyMismatch = 0;
    double tolerance = 0.0;
    double meanDepthDiff = 0.0;
    double maxDepthDiff = 0.0;
    double maxCostDiff = 0.0;
};

constexpr double kPmMatchedCost = 0.01;

PmParity comparePmCpuGpu(const arcmesh::PatchMatchResult& cpu,
                         const arcmesh::GpuPatchMatchResult& gpu, double tolerance)
{
    if (cpu.width != gpu.width || cpu.height != gpu.height) {
        throw std::runtime_error("CPU/GPU PatchMatch results are not comparable.");
    }
    PmParity parity;
    parity.tolerance = tolerance;
    for (std::size_t index = 0; index < cpu.pixels.size(); ++index) {
        const auto& c = cpu.pixels[index];
        const auto& g = gpu.pixels[index];
        if (c.valid != (g.valid != 0)) {
            ++parity.validMismatch;
            continue;
        }
        if (!c.valid || c.cost > kPmMatchedCost) {
            continue;
        }
        ++parity.matched;
        if (c.support != g.support) {
            ++parity.supportMismatch;
        }
        if ((c.consistent != 0) != (g.consistent != 0)) {
            ++parity.consistencyMismatch;
        }
        const double diff = std::fabs(c.depth - static_cast<double>(g.depth));
        parity.meanDepthDiff += diff;
        parity.maxDepthDiff = std::max(parity.maxDepthDiff, diff);
        if (diff <= tolerance) {
            ++parity.withinTol;
        }
        parity.maxCostDiff =
            std::max(parity.maxCostDiff, std::fabs(c.cost - static_cast<double>(g.cost)));
    }
    if (parity.matched > 0) {
        parity.meanDepthDiff /= static_cast<double>(parity.matched);
    }
    return parity;
}

void writeText(const Options& options, const LevelView& reference,
               const std::vector<LevelView>& sources, const arcmesh::DepthRange& range,
               bool rangeFromSparse, const arcmesh::SweepOptions& sweepOptions,
               double sweepSeconds, const arcmesh::SweepResult& sweep,
               const arcmesh::PatchMatchOptions& pmOptions, double pmSeconds,
               const arcmesh::PatchMatchResult& pm, const SparseCheck& pmCheck,
               const SparseCheck& sweepCheck, const arcmesh::PatchMatchComparison& comparison,
               const SparseDelta& delta, std::size_t sourceMapCount,
               const arcmesh::GpuPatchMatchResult* gpu, const PmParity* parity)
{
    std::cout << "PatchMatch (T015): model " << options.model.string() << '\n'
              << "  Reference: image " << reference.id << " (" << reference.name << ") at scale "
              << reference.scale << " (" << reference.camera.width << 'x'
              << reference.camera.height << ")\n";
    for (const auto& source : sources) {
        std::cout << "  Source: image " << source.id << " (" << source.name << ") at scale "
                  << source.scale << " (" << source.camera.width << 'x' << source.camera.height
                  << ")\n";
    }
    std::cout << "  Sweep prior: " << sweepOptions.planeCount
              << " planes uniform in inverse depth over [" << range.minDepth << ", "
              << range.maxDepth << "] camera-z ("
              << (rangeFromSparse ? "sparse-point quantiles" : "explicit flags")
              << "), max plane step " << sweep.stats.maxPlaneStep << ", " << sweepSeconds
              << " s\n"
              << "  PatchMatch: iterations " << pmOptions.iterations << " (ran "
              << pm.stats.iterationsRun << "), patch radius " << pmOptions.patchRadius
              << ", min support " << pmOptions.minSupport << ", seed " << pmOptions.seed
              << ", consistency " << options.consistency << " (" << sourceMapCount
              << " source depth maps), " << pmSeconds << " s\n"
              << "  PatchMatch stats: pixels " << pm.stats.pixelCount << ", valid "
              << pm.stats.validCount << ", flat " << pm.stats.flatCount << ", low support "
              << pm.stats.lowSupportCount << ", border " << pm.stats.borderCount
              << ", inconsistent " << pm.stats.inconsistentCount << ", low confidence "
              << pm.stats.lowConfidenceCount << ", mean cost " << pm.stats.meanCost
              << ", mean support " << pm.stats.meanSupport << ", mean confidence "
              << pm.stats.meanConfidence << '\n'
              << "  Sparse check patchmatch: " << pmCheck.count << " pixels, depth error mean "
              << pmCheck.mean << ", median " << pmCheck.median << ", p95 " << pmCheck.p95
              << ", max " << pmCheck.max << ", mean relative " << pmCheck.meanRelative << '\n'
              << "  Sparse check sweep: " << sweepCheck.count << " pixels, depth error mean "
              << sweepCheck.mean << ", median " << sweepCheck.median << ", p95 " << sweepCheck.p95
              << ", max " << sweepCheck.max << ", mean relative " << sweepCheck.meanRelative
              << '\n'
              << "  Compare vs sweep (tolerance " << comparison.tolerance
              << "): both valid " << comparison.bothValid << ", agree " << comparison.agree
              << ", disagree " << comparison.disagree << ", patchmatch only "
              << comparison.patchMatchOnly << ", sweep only " << comparison.sweepOnly
              << ", both invalid " << comparison.bothInvalid << ", mean depth diff "
              << comparison.meanDepthDiff << ", max depth diff " << comparison.maxDepthDiff << '\n'
              << "  Failure patterns over " << delta.compared
              << " sparse-checked pixels: patchmatch better " << delta.patchMatchBetter
              << ", sweep better " << delta.sweepBetter << ", equal " << delta.equal << '\n';
    if (gpu != nullptr) {
        std::cout << "  GPU (Arc A770): valid " << gpu->stats.validCount << ", flat "
                  << gpu->stats.flatCount << ", low support " << gpu->stats.lowSupportCount
                  << ", border " << gpu->stats.borderCount << ", inconsistent "
                  << gpu->stats.inconsistentCount << ", low confidence "
                  << gpu->stats.lowConfidenceCount << ", mean cost " << gpu->stats.meanCost
                  << ", mean support " << gpu->stats.meanSupport << ", mean confidence "
                  << gpu->stats.meanConfidence << ", iterations run " << gpu->stats.iterationsRun
                  << ", peak owned " << gpu->stats.peakOwnedBytes / (1024.0 * 1024.0)
                  << " MiB, time " << gpu->stats.seconds << " s\n";
    }
    if (parity != nullptr) {
        std::cout << "  CPU/GPU PatchMatch parity (tolerance " << parity->tolerance
                  << "): valid mismatches " << parity->validMismatch << ", matched "
                  << parity->matched << ", within tol "
                  << (parity->matched == 0 ? 0.0 : 100.0 * parity->withinTol / parity->matched)
                  << "%, support mismatches " << parity->supportMismatch
                  << ", consistency mismatches " << parity->consistencyMismatch
                  << ", mean depth diff " << parity->meanDepthDiff << ", max depth diff "
                  << parity->maxDepthDiff << ", max cost diff " << parity->maxCostDiff << '\n';
    }
    std::cout << std::flush;
}

void writeJson(const Options& options, const LevelView& reference,
               const std::vector<LevelView>& sources, const arcmesh::DepthRange& range,
               bool rangeFromSparse, const arcmesh::SweepOptions& sweepOptions,
               double sweepSeconds, const arcmesh::SweepResult& sweep,
               const arcmesh::PatchMatchOptions& pmOptions, double pmSeconds,
               const arcmesh::PatchMatchResult& pm, const SparseCheck& pmCheck,
               const SparseCheck& sweepCheck, const arcmesh::PatchMatchComparison& comparison,
               const SparseDelta& delta, std::size_t sourceMapCount,
               const arcmesh::GpuPatchMatchResult* gpu, const PmParity* parity)
{
    std::cout << "{\"schema_version\":1,\"stage\":\"t016_patchmatch\",\"device\":";
    arcmesh::app::writeJsonString(std::cout, options.device);
    std::cout << ",\"model\":";
    arcmesh::app::writeJsonString(std::cout, options.model.string());
    std::cout << ",\"images_dir\":";
    arcmesh::app::writeJsonString(std::cout, options.images.string());
    std::cout << ",\"reference\":{\"id\":" << reference.id << ",\"name\":";
    arcmesh::app::writeJsonString(std::cout, reference.name);
    std::cout << ",\"sha256\":";
    arcmesh::app::writeJsonString(std::cout, reference.sha256);
    std::cout << ",\"scale\":" << reference.scale << ",\"width\":" << reference.camera.width
              << ",\"height\":" << reference.camera.height << "},\"sources\":[";
    for (std::size_t index = 0; index < sources.size(); ++index) {
        if (index != 0) {
            std::cout << ',';
        }
        std::cout << "{\"id\":" << sources[index].id << ",\"name\":";
        arcmesh::app::writeJsonString(std::cout, sources[index].name);
        std::cout << ",\"sha256\":";
        arcmesh::app::writeJsonString(std::cout, sources[index].sha256);
        std::cout << ",\"scale\":" << sources[index].scale
                  << ",\"width\":" << sources[index].camera.width
                  << ",\"height\":" << sources[index].camera.height << '}';
    }
    std::cout << "],\"depth_convention\":\"reference camera-z; sweep planes uniform in inverse "
                 "depth; patchmatch continuous depth per pixel\",\"depth_range\":{\"min\":"
              << range.minDepth << ",\"max\":" << range.maxDepth << ",\"samples\":"
              << range.sampleCount
              << ",\"source\":" << (rangeFromSparse ? "\"sparse_quantiles\"" : "\"explicit\"")
              << "},\"sweep_prior\":{\"planes\":" << sweepOptions.planeCount
              << ",\"patch_radius\":" << sweepOptions.patchRadius
              << ",\"min_support\":" << sweepOptions.minSupport << ",\"max_plane_step\":"
              << sweep.stats.maxPlaneStep << ",\"valid\":" << sweep.stats.validCount
              << ",\"seconds\":" << sweepSeconds << "},\"patchmatch\":{\"iterations\":"
              << pmOptions.iterations << ",\"iterations_run\":" << pm.stats.iterationsRun
              << ",\"patch_radius\":" << pmOptions.patchRadius
              << ",\"min_support\":" << pmOptions.minSupport << ",\"seed\":" << pmOptions.seed
              << ",\"consistency\":";
    arcmesh::app::writeJsonString(std::cout, options.consistency);
    std::cout << ",\"source_depth_maps\":" << sourceMapCount << ",\"stats\":{\"pixels\":"
              << pm.stats.pixelCount << ",\"valid\":" << pm.stats.validCount << ",\"flat\":"
              << pm.stats.flatCount << ",\"low_support\":" << pm.stats.lowSupportCount
              << ",\"border\":" << pm.stats.borderCount
              << ",\"inconsistent\":" << pm.stats.inconsistentCount
              << ",\"low_confidence\":" << pm.stats.lowConfidenceCount
              << ",\"mean_cost\":" << pm.stats.meanCost
              << ",\"mean_support\":" << pm.stats.meanSupport
              << ",\"mean_confidence\":" << pm.stats.meanConfidence
              << "},\"seconds\":" << pmSeconds << "},\"sparse_check\":{\"patchmatch\":{\"pixels\":"
              << pmCheck.count << ",\"mean_abs_depth_error\":" << pmCheck.mean
              << ",\"median_abs_depth_error\":" << pmCheck.median
              << ",\"p95_abs_depth_error\":" << pmCheck.p95
              << ",\"max_abs_depth_error\":" << pmCheck.max
              << ",\"mean_relative_depth_error\":" << pmCheck.meanRelative
              << "},\"sweep\":{\"pixels\":" << sweepCheck.count
              << ",\"mean_abs_depth_error\":" << sweepCheck.mean
              << ",\"median_abs_depth_error\":" << sweepCheck.median
              << ",\"p95_abs_depth_error\":" << sweepCheck.p95
              << ",\"max_abs_depth_error\":" << sweepCheck.max
              << ",\"mean_relative_depth_error\":" << sweepCheck.meanRelative
              << "}},\"comparison\":{\"tolerance\":" << comparison.tolerance
              << ",\"both_valid\":" << comparison.bothValid << ",\"agree\":" << comparison.agree
              << ",\"disagree\":" << comparison.disagree
              << ",\"patchmatch_only\":" << comparison.patchMatchOnly
              << ",\"sweep_only\":" << comparison.sweepOnly
              << ",\"both_invalid\":" << comparison.bothInvalid
              << ",\"mean_depth_diff\":" << comparison.meanDepthDiff
              << ",\"max_depth_diff\":" << comparison.maxDepthDiff
              << "},\"failure_patterns\":{\"sparse_compared\":" << delta.compared
              << ",\"patchmatch_better\":" << delta.patchMatchBetter
              << ",\"sweep_better\":" << delta.sweepBetter << ",\"equal\":" << delta.equal
              << "}";
    if (gpu != nullptr) {
        std::cout << ",\"gpu\":{\"stats\":{\"pixels\":" << gpu->stats.pixelCount
                  << ",\"valid\":" << gpu->stats.validCount << ",\"flat\":" << gpu->stats.flatCount
                  << ",\"low_support\":" << gpu->stats.lowSupportCount << ",\"border\":"
                  << gpu->stats.borderCount << ",\"inconsistent\":" << gpu->stats.inconsistentCount
                  << ",\"low_confidence\":" << gpu->stats.lowConfidenceCount
                  << ",\"mean_cost\":" << gpu->stats.meanCost
                  << ",\"mean_support\":" << gpu->stats.meanSupport
                  << ",\"mean_confidence\":" << gpu->stats.meanConfidence
                  << ",\"iterations_run\":" << gpu->stats.iterationsRun
                  << "},\"peak_owned_bytes\":" << gpu->stats.peakOwnedBytes
                  << ",\"seconds\":" << gpu->stats.seconds << '}';
    }
    if (parity != nullptr) {
        std::cout << ",\"pm_parity\":{\"tolerance\":" << parity->tolerance
                  << ",\"valid_mismatch\":" << parity->validMismatch
                  << ",\"matched\":" << parity->matched
                  << ",\"within_tol\":" << parity->withinTol
                  << ",\"support_mismatch\":" << parity->supportMismatch
                  << ",\"consistency_mismatch\":" << parity->consistencyMismatch
                  << ",\"mean_depth_diff\":" << parity->meanDepthDiff
                  << ",\"max_depth_diff\":" << parity->maxDepthDiff
                  << ",\"max_cost_diff\":" << parity->maxCostDiff << '}';
    }
    std::cout << "}\n" << std::flush;
    if (!std::cout) {
        throw std::runtime_error("Could not write patchmatch diagnostic.");
    }
}

} // namespace

int runPatchMatch(int count, wchar_t* const args[])
{
    try {
        const auto options = parse(count, args);
        const auto model = arcmesh::loadColmapTextModel(options.model);
        const auto referenceIt = model.images.find(options.reference);
        if (referenceIt == model.images.end()) {
            throw std::invalid_argument("Reference image id not in the model.");
        }
        std::vector<const arcmesh::ColmapImage*> sourceImages;
        for (const auto id : options.sources) {
            const auto it = model.images.find(id);
            if (it == model.images.end()) {
                throw std::invalid_argument("Source image id not in the model.");
            }
            sourceImages.push_back(&it->second);
        }

        const auto reference =
            loadLevelView(model, referenceIt->second, options.images, options.scale);
        std::vector<LevelView> sources;
        for (const auto* image : sourceImages) {
            sources.push_back(loadLevelView(model, *image, options.images, options.scale));
        }

        const arcmesh::Camera fullReference = arcmesh::cameraForImage(model, referenceIt->second);
        bool rangeFromSparse = false;
        const arcmesh::DepthRange range =
            arcmesh::app::dense::resolveDepthRange(model, referenceIt->second, options.depthMin,
                                                   options.depthMax, rangeFromSparse);

        arcmesh::SweepOptions sweepOptions;
        sweepOptions.minDepth = range.minDepth;
        sweepOptions.maxDepth = range.maxDepth;
        sweepOptions.planeCount = options.planes;
        sweepOptions.patchRadius = options.patch;
        sweepOptions.minSupport = options.minSupport;

        // Reference sweep: PatchMatch prior and the comparison baseline.
        std::vector<arcmesh::SweepSourceView> plainSources;
        for (const auto& source : sources) {
            plainSources.push_back({source.camera, source.image, nullptr});
        }
        const auto sweepStart = std::chrono::steady_clock::now();
        const arcmesh::SweepResult sweep = arcmesh::sweepPlanes(reference.camera, reference.image,
                                                                plainSources, sweepOptions);
        const double sweepSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - sweepStart).count();

        // Optional per-source depth maps for the geometry-consistency votes:
        // sweep every source view with the remaining views as its sources.
        std::vector<arcmesh::SweepResult> sourceMaps;
        std::vector<const arcmesh::SweepPixel*> sourceMapPtrs(sources.size(), nullptr);
        if (options.consistency == "sweep") {
            for (std::size_t s = 0; s < sources.size(); ++s) {
                bool sourceFromSparse = false;
                const arcmesh::DepthRange sourceRange = arcmesh::app::dense::resolveDepthRange(
                    model, *sourceImages[s], 0.0, 0.0, sourceFromSparse);
                arcmesh::SweepOptions sourceOptions = sweepOptions;
                sourceOptions.minDepth = sourceRange.minDepth;
                sourceOptions.maxDepth = sourceRange.maxDepth;
                std::vector<arcmesh::SweepSourceView> others;
                others.push_back({reference.camera, reference.image, nullptr});
                for (std::size_t t = 0; t < sources.size(); ++t) {
                    if (t != s) {
                        others.push_back({sources[t].camera, sources[t].image, nullptr});
                    }
                }
                sourceMaps.push_back(
                    arcmesh::sweepPlanes(sources[s].camera, sources[s].image, others, sourceOptions));
                sourceMapPtrs[s] = sourceMaps.back().pixels.data();
            }
        }

        arcmesh::PatchMatchOptions pmOptions;
        pmOptions.minDepth = range.minDepth;
        pmOptions.maxDepth = range.maxDepth;
        pmOptions.patchRadius = options.patch;
        pmOptions.minSupport = options.minSupport;
        pmOptions.iterations = options.iterations;
        pmOptions.seed = options.seed;

        std::vector<arcmesh::SweepSourceView> pmSources;
        for (std::size_t s = 0; s < sources.size(); ++s) {
            pmSources.push_back({sources[s].camera, sources[s].image, sourceMapPtrs[s]});
        }

        const bool runCpu = options.device == "cpu" || options.device == "both";
        const bool runGpu = options.device == "gpu" || options.device == "both";

        arcmesh::PatchMatchResult pm;
        double pmSeconds = 0.0;
        if (runCpu) {
            const auto pmStart = std::chrono::steady_clock::now();
            pm = arcmesh::patchMatch(reference.camera, reference.image, pmSources, pmOptions, &sweep);
            pmSeconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - pmStart).count();
        }

        std::optional<arcmesh::GpuPatchMatchResult> gpu;
        if (runGpu) {
            const auto discovery = arcmesh::discoverArcDevices();
            if (!discovery.selected) {
                throw std::runtime_error(
                    "GPU PatchMatch requires the selected Arc A770; run 'arcmesh doctor' to check.");
            }
            arcmesh::DeviceContext context(discovery.selected->device);
            arcmesh::GpuPatchMatchOptions gpuOptions;
            gpuOptions.minDepth = pmOptions.minDepth;
            gpuOptions.maxDepth = pmOptions.maxDepth;
            gpuOptions.patchRadius = pmOptions.patchRadius;
            gpuOptions.minSupport = pmOptions.minSupport;
            gpuOptions.iterations = pmOptions.iterations;
            gpuOptions.seed = pmOptions.seed;
            gpuOptions.seedNormalTilt = pmOptions.seedNormalTilt;
            gpuOptions.perturbationInverseDepth = pmOptions.perturbationInverseDepth;
            gpuOptions.perturbationNormalAngle = pmOptions.perturbationNormalAngle;
            gpuOptions.perturbationDecay = pmOptions.perturbationDecay;
            gpuOptions.globalProposalFraction = pmOptions.globalProposalFraction;
            gpuOptions.ambiguityDepthFraction = pmOptions.ambiguityDepthFraction;
            gpuOptions.flatVarianceEpsilon = pmOptions.flatVarianceEpsilon;
            gpuOptions.occlusionCheck = pmOptions.occlusionCheck;
            gpuOptions.occlusionMargin = pmOptions.occlusionMargin;
            gpuOptions.geometryCheck = pmOptions.geometryCheck;
            gpuOptions.consistencyEpsilon = pmOptions.consistencyEpsilon;
            gpuOptions.minConsistentViews = pmOptions.minConsistentViews;
            gpuOptions.tileWidth = 16;
            gpuOptions.tileHeight = 16;
            std::vector<arcmesh::GpuPatchMatchSource> gpuSources;
            for (std::size_t s = 0; s < sources.size(); ++s) {
                gpuSources.push_back({sources[s].camera,
                                      {sources[s].image.pixels, sources[s].image.width,
                                       sources[s].image.height},
                                      sourceMapPtrs[s]});
            }
            gpu = arcmesh::patchMatchGpu(
                context, reference.camera,
                {reference.image.pixels, reference.camera.width, reference.camera.height},
                gpuSources, gpuOptions, &sweep);
        }

        // Host-side CPU-shaped view of the primary result for the sparse check
        // and the sweep comparison.
        const arcmesh::PatchMatchResult& primary =
            runCpu ? pm : asPatchMatchResult(*gpu);
        const SparseCheck pmCheck = arcmesh::app::dense::checkAgainstSparsePoints<arcmesh::PatchMatchPixel>(
            model, referenceIt->second, fullReference, reference.scale, primary.width,
            primary.height, primary.pixels);
        const SparseCheck sweepCheck =
            checkAgainstSparsePoints(model, referenceIt->second, fullReference, reference.scale, sweep);
        const arcmesh::PatchMatchComparison comparison =
            arcmesh::compareWithSweep(primary, sweep, 2.0 * sweep.stats.maxPlaneStep);
        const SparseDelta delta =
            sparseErrorDelta(model, referenceIt->second, fullReference, reference.scale, primary.width,
                             primary.height, primary.pixels, sweep.pixels);

        std::optional<PmParity> parity;
        if (runCpu && runGpu) {
            parity = comparePmCpuGpu(pm, *gpu, 0.02);
        }

        std::cout << std::setprecision(9);
        if (options.json) {
            writeJson(options, reference, sources, range, rangeFromSparse, sweepOptions,
                      sweepSeconds, sweep, pmOptions, pmSeconds, primary, pmCheck, sweepCheck,
                      comparison, delta, sourceMaps.size(), gpu ? &*gpu : nullptr,
                      parity ? &*parity : nullptr);
        } else {
            writeText(options, reference, sources, range, rangeFromSparse, sweepOptions,
                      sweepSeconds, sweep, pmOptions, pmSeconds, primary, pmCheck, sweepCheck,
                      comparison, delta, sourceMaps.size(), gpu ? &*gpu : nullptr,
                      parity ? &*parity : nullptr);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "PatchMatch: " << error.what() << '\n';
        return 1;
    }
}
