#include "app/stage_artifacts.h"
#include "geometry/stereo_prior.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace artifacts = arcmesh::app::artifacts;
namespace fs = std::filesystem;

std::uint64_t imageId(std::wstring_view text)
{
    std::uint64_t value = 0;
    for (const wchar_t digit : text) {
        if (digit < L'0' || digit > L'9' ||
            value > (std::numeric_limits<std::uint64_t>::max() - (digit - L'0')) / 10) {
            throw std::invalid_argument("Expected a positive integer camera ID.");
        }
        value = value * 10 + static_cast<std::uint64_t>(digit - L'0');
    }
    if (value == 0) {
        throw std::invalid_argument("Expected a positive integer camera ID.");
    }
    return value;
}

} // namespace

int wmain(int argc, wchar_t* argv[])
{
    if (argc < 6 || argc > 8) {
        std::cerr << "Usage: arcmesh_stereo_prior RECONSTRUCT_DEPTH_DIR NEW_RUN_DIR REF SRC SRC [SRC [SRC]]\n";
        return 2;
    }
    try {
        const fs::path input(argv[1]);
        const fs::path out(argv[2]);
        std::vector<artifacts::DepthArtifact> inputs;
        std::vector<std::string> hashes;
        for (int arg = 3; arg < argc; ++arg) {
            const auto id = imageId(argv[arg]);
            const auto file = input / (std::to_string(id) + ".depth");
            if (fs::file_size(file) > (16u << 20)) {
                throw std::runtime_error("Input exceeds the 16 MiB per-view prior pilot limit.");
            }
            inputs.push_back(artifacts::readDepth(file));
            if (inputs.back().viewId != id || inputs.back().camera.id != id) {
                throw std::invalid_argument("Depth artifact does not match its requested camera ID.");
            }
            hashes.push_back(artifacts::fileSha256(file));
        }

        auto& reference = inputs.front();
        std::vector<arcmesh::StereoDepthView> sources;
        for (std::size_t index = 1; index < inputs.size(); ++index) {
            sources.push_back({inputs[index].camera, inputs[index].pixels});
        }
        auto label = arcmesh::filterStereoPrior({reference.camera, reference.pixels}, sources);
        const auto count = reference.pixels.size();
        if (!fs::create_directory(out)) {
            throw std::runtime_error("The prior output directory must be new.");
        }
        reference.pixels = std::move(label.pixels);
        artifacts::writeDepth(out / "prior.depth", reference);

        std::ofstream report(out / "summary.json");
        report.exceptions(std::ios::failbit | std::ios::badbit);
        report << "{\"schema_version\":1,\"ref\":" << reference.viewId
               << ",\"pixels\":" << count << ",\"eligible\":" << label.eligible
               << ",\"accepted\":" << label.accepted << ",\"inputs\":[";
        for (std::size_t index = 0; index < inputs.size(); ++index) {
            if (index != 0) {
                report << ',';
            }
            report << "{\"view\":" << inputs[index].viewId << ",\"sha256\":\"" << hashes[index] << "\"}";
        }
        report << "],\"prior_sha256\":\"" << artifacts::fileSha256(out / "prior.depth") << "\"}\n";
        report.close();
        std::cout << "View " << reference.viewId << ": " << label.accepted << '/' << count
                  << " pixels passed two-source consistency (" << label.eligible << " eligible).\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Stereo prior: " << error.what() << '\n';
        return 1;
    }
}
