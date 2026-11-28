#include "colmap/model.h"
#include "dense_common.h"
#include "geometry/sweep.h"
#include "gpu/runtime.h"
#include "gpu/sweep.h"
#include "image/decode.h"
#include "image/pyramid.h"
#include "json.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <optional>
#include <vector>

namespace {

struct Options {
    std::filesystem::path model;
    std::filesystem::path images;
    std::uint64_t reference = 0;
    std::vector<std::uint64_t> sources;
    std::uint32_t planes = 64;
    std::uint32_t patch = 2;
    std::uint32_t minSupport = 1;
    double scale = 0.25;
    double depthMin = 0.0;
    double depthMax = 0.0;
    std::string device = "cpu"; // cpu | gpu | both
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

Options parse(int count, wchar_t* const args[])
{
    Options options;
    auto needValue = [&](int& index) -> const wchar_t* {
        if (++index == count) {
            throw std::invalid_argument("Sweep option missing its value.");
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
        } else if (flag == L"--scale") {
            options.scale = std::stod(needValue(index));
        } else if (flag == L"--depth-min") {
            options.depthMin = std::stod(needValue(index));
        } else if (flag == L"--depth-max") {
            options.depthMax = std::stod(needValue(index));
        } else if (flag == L"--device") {
            const std::wstring text = needValue(index);
            options.device = std::string(text.begin(), text.end());
        } else {
            throw std::invalid_argument("Unknown sweep option.");
        }
    }
    if (options.model.empty() || options.images.empty() || options.reference == 0 ||
        options.sources.empty()) {
        throw std::invalid_argument(
            "Sweep requires --model DIR --images DIR --reference ID --sources ID[,ID...] "
            "[--planes N] [--patch N] [--min-support N] [--scale S] [--depth-min D] "
            "[--depth-max D] [--json].");
    }
    if (options.sources.size() > 2) {
        throw std::invalid_argument("T013/T014 sweeps support at most two sources (three views).");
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

using arcmesh::app::dense::LevelView;
using arcmesh::app::dense::SparseCheck;
using arcmesh::app::dense::checkAgainstSparsePoints;
using arcmesh::app::dense::loadLevelView;

struct ParityReport {
    std::size_t validMismatch = 0;
    std::size_t matched = 0; // valid pixels with CPU cost <= 0.01 (unambiguous argmin)
    std::size_t planeExact = 0;
    std::size_t planeOffByOne = 0;
    std::size_t planeFar = 0;
    std::size_t supportMismatch = 0;
    double maxCostDiff = 0.0;
    double maxDepthDiff = 0.0;
    double maxPlaneStep = 0.0;
};

constexpr double kMatchedCostThreshold = 0.01;

ParityReport compareCpuGpu(const arcmesh::SweepResult& cpu, const arcmesh::GpuSweepResult& gpu)
{
    if (cpu.width != gpu.width || cpu.height != gpu.height || cpu.planeDepths != gpu.planeDepths) {
        throw std::runtime_error("CPU/GPU results are not comparable.");
    }
    ParityReport report;
    report.maxPlaneStep = cpu.stats.maxPlaneStep;
    for (std::size_t index = 0; index < cpu.pixels.size(); ++index) {
        const auto& c = cpu.pixels[index];
        const auto& g = gpu.pixels[index];
        if (c.valid != (g.valid != 0)) {
            ++report.validMismatch;
            continue;
        }
        if (!c.valid || c.cost > kMatchedCostThreshold) {
            continue;
        }
        ++report.matched;
        if (c.support != g.support) {
            ++report.supportMismatch;
        }
        const auto diff =
            std::abs(static_cast<long>(c.planeIndex) - static_cast<long>(g.planeIndex));
        if (diff == 0) {
            ++report.planeExact;
        } else if (diff == 1) {
            ++report.planeOffByOne;
        } else {
            ++report.planeFar;
        }
        report.maxCostDiff =
            std::max(report.maxCostDiff, std::fabs(c.cost - static_cast<double>(g.cost)));
        report.maxDepthDiff =
            std::max(report.maxDepthDiff, std::fabs(c.depth - static_cast<double>(g.depth)));
    }
    return report;
}

// Host-side view of a GPU result in CPU result shape, for the sparse check.
arcmesh::SweepResult asSweepResult(const arcmesh::GpuSweepResult& gpu)
{
    arcmesh::SweepResult result;
    result.width = gpu.width;
    result.height = gpu.height;
    result.planeDepths = gpu.planeDepths;
    result.planeInverseDepths = gpu.planeInverseDepths;
    result.stats = {};
    result.stats.pixelCount = gpu.stats.pixelCount;
    result.stats.validCount = gpu.stats.validCount;
    result.stats.flatCount = gpu.stats.flatCount;
    result.stats.lowSupportCount = gpu.stats.lowSupportCount;
    result.stats.borderCount = gpu.stats.borderCount;
    result.stats.maxPlaneStep = gpu.stats.maxPlaneStep;
    result.stats.meanCost = gpu.stats.meanCost;
    result.stats.meanSupport = gpu.stats.meanSupport;
    result.pixels.resize(gpu.pixels.size());
    for (std::size_t index = 0; index < gpu.pixels.size(); ++index) {
        const auto& g = gpu.pixels[index];
        auto& c = result.pixels[index];
        c.depth = g.depth;
        c.inverseDepth = g.inverseDepth;
        c.cost = g.cost;
        c.secondCost = g.secondCost;
        c.planeIndex = g.planeIndex;
        c.support = g.support;
        c.valid = g.valid != 0;
    }
    return result;
}

void writeText(const Options& options, const LevelView& reference,
               const std::vector<LevelView>& sources, const arcmesh::DepthRange& range,
               bool rangeFromSparse, const arcmesh::SweepOptions& sweepOptions,
               const arcmesh::SweepResult& result, const SparseCheck& check, double seconds,
               const arcmesh::GpuSweepResult* gpu, const ParityReport* parity)
{
    std::cout << "Plane sweep (" << options.device << "): model " << options.model.string()
              << '\n'
              << "  Reference: image " << reference.id << " (" << reference.name << ") at scale "
              << reference.scale << " (" << reference.camera.width << 'x'
              << reference.camera.height << ")\n";
    for (const auto& source : sources) {
        std::cout << "  Source: image " << source.id << " (" << source.name << ") at scale "
                  << source.scale << " (" << source.camera.width << 'x' << source.camera.height
                  << ")\n";
    }
    std::cout << "  Planes: " << sweepOptions.planeCount << " uniform in inverse depth over ["
              << range.minDepth << ", " << range.maxDepth << "] camera-z ("
              << (rangeFromSparse ? "sparse-point quantiles" : "explicit flags")
              << "), max plane step " << result.stats.maxPlaneStep << '\n'
              << "  Patch radius " << sweepOptions.patchRadius << ", min support "
              << sweepOptions.minSupport << ", occlusion check "
              << (sweepOptions.occlusionCheck ? "on" : "off") << '\n'
              << "  CPU: pixels " << result.stats.pixelCount << ", valid "
              << result.stats.validCount << ", flat " << result.stats.flatCount
              << ", low support " << result.stats.lowSupportCount << ", border "
              << result.stats.borderCount << ", mean cost " << result.stats.meanCost
              << ", mean support " << result.stats.meanSupport << ", time " << seconds << " s\n"
              << "  Sparse check vs reference track points: " << check.count << " pixels, depth "
                 "error mean " << check.mean << ", median " << check.median << ", p95 "
              << check.p95 << ", max " << check.max << ", mean relative " << check.meanRelative
              << '\n';
    if (gpu != nullptr) {
        std::cout << "  GPU (Arc A770): valid " << gpu->stats.validCount << ", flat "
                  << gpu->stats.flatCount << ", low support " << gpu->stats.lowSupportCount
                  << ", border " << gpu->stats.borderCount << ", mean cost "
                  << gpu->stats.meanCost << ", mean support " << gpu->stats.meanSupport
                  << ", peak owned " << gpu->stats.peakOwnedBytes / (1024.0 * 1024.0)
                  << " MiB, time " << gpu->stats.seconds << " s\n";
    }
    if (parity != nullptr) {
        std::cout << "  CPU/GPU parity: valid mismatches " << parity->validMismatch
                  << ", matched " << parity->matched << ", plane exact "
                  << (parity->matched == 0 ? 0.0 : 100.0 * parity->planeExact / parity->matched)
                  << "%, off-by-one " << parity->planeOffByOne << ", far " << parity->planeFar
                  << ", support mismatches " << parity->supportMismatch << ", max cost diff "
                  << parity->maxCostDiff << ", max depth diff " << parity->maxDepthDiff
                  << " (plane step " << parity->maxPlaneStep << ")\n";
    }
    std::cout << std::flush;
}

void writeJson(const Options& options, const LevelView& reference,
               const std::vector<LevelView>& sources, const arcmesh::DepthRange& range,
               bool rangeFromSparse, const arcmesh::SweepOptions& sweepOptions,
               const arcmesh::SweepResult& result, const SparseCheck& check, double seconds,
               const arcmesh::GpuSweepResult* gpu, const ParityReport* parity)
{
    std::cout << "{\"schema_version\":1,\"device\":";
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
    std::cout << "],\"depth_convention\":\"reference camera-z, planes uniform in inverse depth\""
              << ",\"depth_range\":{\"min\":" << range.minDepth << ",\"max\":" << range.maxDepth
              << ",\"samples\":" << range.sampleCount
              << ",\"source\":" << (rangeFromSparse ? "\"sparse_quantiles\"" : "\"explicit\"")
              << "},\"options\":{\"planes\":" << sweepOptions.planeCount
              << ",\"patch_radius\":" << sweepOptions.patchRadius
              << ",\"min_support\":" << sweepOptions.minSupport
              << ",\"occlusion_check\":" << (sweepOptions.occlusionCheck ? "true" : "false")
              << ",\"flat_variance_epsilon\":" << sweepOptions.flatVarianceEpsilon
              << ",\"occlusion_margin\":" << sweepOptions.occlusionMargin
              << "},\"cpu\":{\"stats\":{\"pixels\":" << result.stats.pixelCount
              << ",\"valid\":" << result.stats.validCount << ",\"flat\":" << result.stats.flatCount
              << ",\"low_support\":" << result.stats.lowSupportCount
              << ",\"border\":" << result.stats.borderCount
              << ",\"max_plane_step\":" << result.stats.maxPlaneStep
              << ",\"mean_cost\":" << result.stats.meanCost
              << ",\"mean_support\":" << result.stats.meanSupport
              << "},\"sparse_check\":{\"pixels\":" << check.count
              << ",\"mean_abs_depth_error\":" << check.mean
              << ",\"median_abs_depth_error\":" << check.median
              << ",\"p95_abs_depth_error\":" << check.p95
              << ",\"max_abs_depth_error\":" << check.max
              << ",\"mean_relative_depth_error\":" << check.meanRelative
              << "},\"seconds\":" << seconds << '}';
    if (gpu != nullptr) {
        std::cout << ",\"gpu\":{\"stats\":{\"pixels\":" << gpu->stats.pixelCount
                  << ",\"valid\":" << gpu->stats.validCount << ",\"flat\":" << gpu->stats.flatCount
                  << ",\"low_support\":" << gpu->stats.lowSupportCount
                  << ",\"border\":" << gpu->stats.borderCount
                  << ",\"max_plane_step\":" << gpu->stats.maxPlaneStep
                  << ",\"mean_cost\":" << gpu->stats.meanCost
                  << ",\"mean_support\":" << gpu->stats.meanSupport
                  << "},\"peak_owned_bytes\":" << gpu->stats.peakOwnedBytes
                  << ",\"seconds\":" << gpu->stats.seconds << '}';
    }
    if (parity != nullptr) {
        std::cout << ",\"parity\":{\"valid_mismatch\":" << parity->validMismatch
                  << ",\"matched\":" << parity->matched
                  << ",\"plane_exact\":" << parity->planeExact
                  << ",\"plane_off_by_one\":" << parity->planeOffByOne
                  << ",\"plane_far\":" << parity->planeFar
                  << ",\"support_mismatch\":" << parity->supportMismatch
                  << ",\"max_cost_diff\":" << parity->maxCostDiff
                  << ",\"max_depth_diff\":" << parity->maxDepthDiff
                  << ",\"max_plane_step\":" << parity->maxPlaneStep << '}';
    }
    std::cout << "}\n" << std::flush;
    if (!std::cout) {
        throw std::runtime_error("Could not write sweep diagnostic.");
    }
}

} // namespace

int runSweep(int count, wchar_t* const args[])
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

        const auto reference = loadLevelView(model, referenceIt->second, options.images,
                                             options.scale);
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

        const bool runCpu = options.device == "cpu" || options.device == "both";
        const bool runGpu = options.device == "gpu" || options.device == "both";

        arcmesh::SweepResult cpuResult;
        double cpuSeconds = 0.0;
        if (runCpu) {
            std::vector<arcmesh::SweepSourceView> sourceViews;
            for (const auto& source : sources) {
                sourceViews.push_back({source.camera, source.image, nullptr});
            }
            const auto start = std::chrono::steady_clock::now();
            cpuResult =
                arcmesh::sweepPlanes(reference.camera, reference.image, sourceViews, sweepOptions);
            cpuSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                             .count();
        }

        std::optional<arcmesh::GpuSweepResult> gpuResult;
        if (runGpu) {
            const auto discovery = arcmesh::discoverArcDevices();
            if (!discovery.selected) {
                throw std::runtime_error(
                    "GPU sweep requires the selected Arc A770; run 'arcmesh doctor' to check.");
            }
            arcmesh::DeviceContext context(discovery.selected->device);
            arcmesh::GpuSweepOptions gpuOptions;
            gpuOptions.minDepth = sweepOptions.minDepth;
            gpuOptions.maxDepth = sweepOptions.maxDepth;
            gpuOptions.planeCount = sweepOptions.planeCount;
            gpuOptions.patchRadius = sweepOptions.patchRadius;
            gpuOptions.minSupport = sweepOptions.minSupport;
            gpuOptions.flatVarianceEpsilon = sweepOptions.flatVarianceEpsilon;
            gpuOptions.occlusionCheck = sweepOptions.occlusionCheck;
            gpuOptions.occlusionMargin = sweepOptions.occlusionMargin;
            gpuOptions.tileWidth = 16;
            gpuOptions.tileHeight = 16;
            std::vector<arcmesh::GpuSweepSource> gpuSources;
            for (const auto& source : sources) {
                gpuSources.push_back({source.camera,
                                      {source.image.pixels, source.image.width,
                                       source.image.height},
                                      nullptr});
            }
            gpuResult = arcmesh::sweepPlanesGpu(
                context, reference.camera,
                {reference.rgb.data(), reference.camera.width, reference.camera.height},
                gpuSources, gpuOptions);
        }

        const arcmesh::SweepResult& primary = runCpu ? cpuResult : asSweepResult(*gpuResult);
        const auto check = checkAgainstSparsePoints(model, referenceIt->second, fullReference,
                                                    reference.scale, primary);

        std::optional<ParityReport> parity;
        if (runCpu && runGpu) {
            parity = compareCpuGpu(cpuResult, *gpuResult);
        }

        std::cout << std::setprecision(9);
        if (options.json) {
            writeJson(options, reference, sources, range, rangeFromSparse, sweepOptions, primary,
                      check, cpuSeconds, gpuResult ? &*gpuResult : nullptr,
                      parity ? &*parity : nullptr);
        } else {
            writeText(options, reference, sources, range, rangeFromSparse, sweepOptions, primary,
                      check, cpuSeconds, gpuResult ? &*gpuResult : nullptr,
                      parity ? &*parity : nullptr);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Sweep: " << error.what() << '\n';
        return 1;
    }
}
