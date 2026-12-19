// Multi-view depth consensus over retained refined depth artifacts. Observation-stage
// only: reads cameras + depth, writes a consensus depth directory; no truth, masks or
// evaluation points are consulted.
//
//   arcmesh_depth_consensus --run RUN --out DIR [--source depth-refined]
//       [--voxel V] [--tol-voxels T] [--min-agree N] [--max-candidates K]

#include "app/stage_artifacts.h"
#include "geometry/depth_consensus.h"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    std::filesystem::path run;
    std::filesystem::path out;
    std::string source = "depth-refined";
    double voxel = 0.0;
    double toleranceVoxels = 1.5;
    std::uint32_t minAgree = 3;
    std::uint32_t maxCandidates = 12;
};

Options parse(int argc, char* argv[])
{
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        auto need = [&](const char* name) -> std::string {
            if (++index == argc) {
                throw std::invalid_argument(std::string("missing value for ") + name);
            }
            return argv[index];
        };
        if (flag == "--run") {
            options.run = need("--run");
        } else if (flag == "--out") {
            options.out = need("--out");
        } else if (flag == "--source") {
            options.source = need("--source");
        } else if (flag == "--voxel") {
            options.voxel = std::stod(need("--voxel"));
        } else if (flag == "--tol-voxels") {
            options.toleranceVoxels = std::stod(need("--tol-voxels"));
        } else if (flag == "--min-agree") {
            options.minAgree = static_cast<std::uint32_t>(std::stoul(need("--min-agree")));
        } else if (flag == "--max-candidates") {
            options.maxCandidates =
                static_cast<std::uint32_t>(std::stoul(need("--max-candidates")));
        } else {
            throw std::invalid_argument("unknown option " + flag);
        }
    }
    if (options.run.empty() || options.out.empty()) {
        throw std::invalid_argument("requires --run DIR --out DIR");
    }
    if (!(options.voxel > 0.0)) {
        throw std::invalid_argument("--voxel must be positive");
    }
    return options;
}

} // namespace

int main(int argc, char* argv[])
{
    try {
        const Options options = parse(argc, argv);
        if (std::filesystem::exists(options.out)) {
            throw std::runtime_error("refusing existing --out " + options.out.generic_string());
        }
        std::vector<std::filesystem::path> paths;
        for (const auto& entry :
             std::filesystem::directory_iterator(options.run / options.source)) {
            if (entry.is_regular_file() && entry.path().extension() == ".depth") {
                paths.push_back(entry.path());
            }
        }
        std::sort(paths.begin(), paths.end());
        if (paths.empty()) {
            throw std::runtime_error("no .depth artifacts in " +
                                     (options.run / options.source).generic_string());
        }
        std::vector<arcmesh::app::artifacts::DepthArtifact> depths;
        depths.reserve(paths.size());
        for (const auto& path : paths) {
            depths.push_back(arcmesh::app::artifacts::readDepth(path));
        }
        std::vector<arcmesh::ConsensusView> views;
        views.reserve(depths.size());
        for (const auto& depth : depths) {
            views.push_back({depth.camera, depth.pixels.data(), depth.pixels.size()});
        }
        arcmesh::ConsensusOptions consensus;
        consensus.voxelSize = options.voxel;
        consensus.toleranceVoxels = options.toleranceVoxels;
        consensus.minAgree = options.minAgree;
        consensus.maxCandidates = options.maxCandidates;
        arcmesh::ConsensusStats stats;
        const std::vector<std::vector<arcmesh::SweepPixel>> result =
            arcmesh::consensusDepthMaps(views, consensus, stats);

        std::filesystem::create_directories(options.out / "depth-consensus");
        for (std::size_t index = 0; index < depths.size(); ++index) {
            arcmesh::app::artifacts::DepthArtifact output = depths[index];
            output.pixels = result[index];
            arcmesh::app::artifacts::writeDepth(
                options.out / "depth-consensus" / (std::to_string(depths[index].viewId) + ".depth"),
                output);
        }
        std::uint64_t depthBytes = 0;
        for (const auto& depth : depths) {
            depthBytes += depth.pixels.size() * sizeof(arcmesh::SweepPixel);
        }
        const std::uint64_t candidateBytes =
            static_cast<std::uint64_t>(stats.pixels / std::max<std::size_t>(1, depths.size())) *
            (12 * sizeof(double) + 1);
        const std::uint64_t estimatedPeakBytes = 2 * depthBytes + candidateBytes + 64 * 1024 * 1024;
        const std::string json =
            "{\"schema_version\":1,\"kind\":\"arcmesh_depth_consensus\",\"run\":\"" +
            options.run.generic_string() + "\",\"source\":\"" + options.source +
            "\",\"views\":" + std::to_string(depths.size()) +
            ",\"voxel\":" + std::to_string(options.voxel) +
            ",\"tolerance_voxels\":" + std::to_string(options.toleranceVoxels) +
            ",\"min_agree\":" + std::to_string(options.minAgree) +
            ",\"max_candidates\":" + std::to_string(options.maxCandidates) +
            ",\"pixels\":" + std::to_string(stats.pixels) +
            ",\"input_valid\":" + std::to_string(stats.inputValid) +
            ",\"output_valid\":" + std::to_string(stats.outputValid) +
            ",\"kept\":" + std::to_string(stats.kept) +
            ",\"replaced\":" + std::to_string(stats.replaced) +
            ",\"filled\":" + std::to_string(stats.filled) +
            ",\"dropped\":" + std::to_string(stats.dropped) +
            ",\"seconds\":" + std::to_string(stats.seconds) + "}\n";
        std::cout << json;
        std::filesystem::create_directories(options.out);
        std::ofstream out(options.out / "consensus.json", std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("cannot write consensus.json");
        }
        out << json;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "depth_consensus: " << error.what() << '\n';
        return 1;
    }
}
