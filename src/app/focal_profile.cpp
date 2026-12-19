// Offline profiled focal/model-selection diagnostic on a cached COLMAP text model.
// This is the cached-track development entry for the same profile that `arcmesh align
// --focal-profile` runs on its solved model. No publisher intrinsics, GT or images are read.

#include "colmap/model.h"
#include "sfm/incremental.h"
#include "sfm/solve.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

struct Options {
    std::filesystem::path model;
    std::filesystem::path output;
    double perturbFocalPct = 0.0;
};

std::string narrow(std::wstring_view text)
{
    std::string out;
    out.reserve(text.size());
    for (const wchar_t c : text) {
        out.push_back(static_cast<char>(c));
    }
    return out;
}

void writeString(std::ostream& out, const std::string& text)
{
    out << '"';
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            out << '\\' << c;
        } else if (c == '\n') {
            out << "\\n";
        } else {
            out << c;
        }
    }
    out << '"';
}

void writeSamples(std::ostream& out, const std::vector<arcmesh::sfm::FocalProfileSample>& samples)
{
    out << '[';
    for (std::size_t i = 0; i < samples.size(); ++i) {
        if (i != 0) out << ',';
        const auto& s = samples[i];
        out << "{\"scale\":" << s.scale << ",\"focal_px\":" << s.focalPx
            << ",\"train_sse\":" << s.trainSse << ",\"held_out_sse\":" << s.heldOutSse
            << ",\"ok\":" << (s.ok ? "true" : "false") << '}';
    }
    out << ']';
}

} // namespace

int runFocalProfileImpl(int count, wchar_t* const args[])
{
    Options options;
    for (int index = 0; index < count; ++index) {
        const std::wstring_view flag = args[index];
        auto need = [&](const char* name) -> std::wstring {
            if (++index >= count) {
                throw std::invalid_argument(std::string(name) + " needs a value");
            }
            return std::wstring(args[index]);
        };
        if (flag == L"--model") {
            options.model = need("--model");
        } else if (flag == L"--output") {
            options.output = need("--output");
        } else if (flag == L"--perturb-focal-pct") {
            options.perturbFocalPct = std::stod(narrow(need("--perturb-focal-pct")));
        } else {
            throw std::invalid_argument("unknown focal-profile option " + narrow(flag));
        }
    }
    if (options.model.empty()) {
        throw std::invalid_argument("focal-profile requires --model DIRECTORY");
    }

    const arcmesh::ColmapModel colmap = arcmesh::loadColmapTextModel(options.model);
    std::vector<const arcmesh::ColmapImage*> images;
    images.reserve(colmap.images.size());
    for (const auto& entry : colmap.images) {
        images.push_back(&entry.second);
    }
    std::sort(images.begin(), images.end(), [](const auto* a, const auto* b) {
        return a->id < b->id;
    });
    std::vector<const arcmesh::ColmapPoint3D*> points;
    points.reserve(colmap.points.size());
    for (const auto& entry : colmap.points) {
        points.push_back(&entry.second);
    }
    std::sort(points.begin(), points.end(), [](const auto* a, const auto* b) {
        return a->id < b->id;
    });

    arcmesh::sfm::SfmModel model;
    std::unordered_map<std::uint64_t, std::size_t> imageIndex;
    std::unordered_map<std::uint64_t, std::size_t> pointIndex;
    for (const arcmesh::ColmapImage* image : images) {
        arcmesh::sfm::SfmImage sfmImage;
        sfmImage.id = image->id;
        sfmImage.name = image->name;
        sfmImage.camera = arcmesh::cameraForImage(colmap, *image);
        sfmImage.registered = true;
        imageIndex[image->id] = model.images.size();
        model.images.push_back(std::move(sfmImage));
    }
    for (const arcmesh::ColmapPoint3D* point : points) {
        arcmesh::sfm::SfmPoint sfmPoint;
        sfmPoint.position = point->position;
        pointIndex[point->id] = model.points.size();
        model.points.push_back(std::move(sfmPoint));
    }
    std::vector<arcmesh::sfm::BaObservation> observations;
    for (const arcmesh::ColmapPoint3D* point : points) {
        const auto p = pointIndex.find(point->id);
        if (p == pointIndex.end()) continue;
        for (const arcmesh::ColmapTrackEntry& track : point->track) {
            const auto i = imageIndex.find(track.imageId);
            if (i == imageIndex.end()) continue;
            const arcmesh::ColmapImage& image = *images[i->second];
            if (track.point2DIndex >= image.points2D.size()) continue;
            const arcmesh::Vec2 pixel = image.points2D[track.point2DIndex].pixel;
            observations.push_back({i->second, p->second, pixel});
            model.points[p->second].observations.push_back(
                {track.imageId, track.point2DIndex});
        }
    }
    if (options.perturbFocalPct != 0.0) {
        const double factor = 1.0 + options.perturbFocalPct / 100.0;
        if (!(factor > 0.0)) throw std::invalid_argument("invalid focal perturbation");
        for (auto& image : model.images) {
            image.camera.intrinsics.fx *= factor;
            image.camera.intrinsics.fy *= factor;
        }
    }

    arcmesh::sfm::AlignOptions alignOptions;
    const arcmesh::sfm::FocalProfileReport report =
        arcmesh::sfm::profileFocalObservability(model, observations, alignOptions);

    std::ostream* out = &std::cout;
    std::ofstream file;
    if (!options.output.empty()) {
        file.open(options.output, std::ios::binary | std::ios::trunc);
        if (!file) throw std::runtime_error("cannot write " + options.output.string());
        out = &file;
    }
    const auto& r = report;
    *out << "{\"schema_version\":1,\"model\":";
    writeString(*out, options.model.string());
    *out << ",\"perturb_focal_pct\":" << options.perturbFocalPct
         << ",\"enabled\":" << (r.enabled ? "true" : "false")
         << ",\"identifiable\":" << (r.identifiable ? "true" : "false")
         << ",\"abstain\":" << (r.abstain ? "true" : "false")
         << ",\"stable_current\":" << (r.stableCurrent ? "true" : "false")
         << ",\"local_minima\":" << (r.localMinima ? "true" : "false")
         << ",\"start_disagreement\":" << (r.startDisagreement ? "true" : "false")
         << ",\"radial_supported\":" << (r.radialSupported ? "true" : "false")
         << ",\"radial_at_bound\":" << (r.radialAtBound ? "true" : "false")
         << ",\"model_selected\":";
    writeString(*out, r.modelSelected);
    *out << ",\"observations\":" << r.observations << ",\"points\":" << r.points
         << ",\"images\":" << r.images << ",\"current_focal_px\":" << r.currentFocalPx
         << ",\"best_focal_px\":" << r.bestFocalPx
         << ",\"uncertainty_pct\":" << r.uncertaintyPct
         << ",\"radial_p10\":" << r.radialSpreadP10
         << ",\"radial_p90\":" << r.radialSpreadP90
         << ",\"motion_deg\":" << r.motionSpanDeg
         << ",\"current_held_sse\":" << r.currentHeldSse
         << ",\"best_held_sse\":" << r.bestHeldSse
         << ",\"pinhole\":";
    writeSamples(*out, r.pinhole);
    *out << ",\"radial\":";
    writeSamples(*out, r.radial);
    *out << ",\"decision\":";
    writeString(*out, r.decision);
    *out << "}\n";
    return 0;
}

// Every other `run*` entry point converts its refusals to `command: reason`
// on stderr with exit 1; this command previously let parse/model errors
// escape wmain and abort the process with no message at all.
int runFocalProfile(int count, wchar_t* const args[])
{
    try {
        return runFocalProfileImpl(count, args);
    } catch (const std::exception& error) {
        std::cerr << "focal-profile: " << error.what() << '\n';
        return 1;
    }
}
