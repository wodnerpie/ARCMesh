// Fuse a directory of AMDP depth maps with the unchanged production fusion and
// extraction functions. Used for depth-stage evidence and for the scan1 transfer arm.
//
//   arcmesh_fuse_depth_dir --depth-dir DIR --voxel V --min-weight W --out DIR

#include "app/stage_artifacts.h"
#include "geometry/fusion.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"
#include "geometry/ply.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    std::filesystem::path depthDir;
    std::filesystem::path out;
    double voxel = 0.0;
    double minWeight = 0.0;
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
        if (flag == "--depth-dir") {
            options.depthDir = need("--depth-dir");
        } else if (flag == "--out") {
            options.out = need("--out");
        } else if (flag == "--voxel") {
            options.voxel = std::stod(need("--voxel"));
        } else if (flag == "--min-weight") {
            options.minWeight = std::stod(need("--min-weight"));
        } else {
            throw std::invalid_argument("unknown option " + flag);
        }
    }
    if (options.depthDir.empty() || options.out.empty() || !(options.voxel > 0.0)) {
        throw std::invalid_argument("requires --depth-dir DIR --voxel V --out DIR");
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
        const auto start = std::chrono::steady_clock::now();
        std::vector<std::filesystem::path> paths;
        for (const auto& entry : std::filesystem::directory_iterator(options.depthDir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".depth") {
                paths.push_back(entry.path());
            }
        }
        std::sort(paths.begin(), paths.end());
        if (paths.empty()) {
            throw std::runtime_error("no .depth artifacts in " + options.depthDir.generic_string());
        }
        std::vector<arcmesh::app::artifacts::DepthArtifact> depths;
        std::vector<arcmesh::FusionView> views;
        depths.reserve(paths.size());
        views.reserve(paths.size());
        for (const auto& path : paths) {
            depths.push_back(arcmesh::app::artifacts::readDepth(path));
            views.push_back({depths.back().camera, depths.back().pixels.data(), nullptr});
        }
        arcmesh::FusionOptions fusion;
        fusion.voxelSize = options.voxel;
        const arcmesh::FusionResult field = arcmesh::fuseViews(views, fusion);
        arcmesh::MarchingCubesOptions extraction;
        extraction.minWeight = static_cast<float>(options.minWeight);
        const arcmesh::Mesh mesh = arcmesh::extractSurface(field, extraction);
        if (mesh.triangles.empty()) {
            throw std::runtime_error("extraction produced no triangles");
        }
        std::filesystem::create_directories(options.out);
        arcmesh::writePly(options.out / "mesh.ply", mesh);
        arcmesh::app::artifacts::writeField(options.out / "field.tsdf", field);
        const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);
        std::ofstream auditOut(options.out / "audit.json", std::ios::binary | std::ios::trunc);
        auditOut << "{\"vertices\":" << audit.vertices << ",\"triangles\":" << audit.triangles
                 << ",\"boundary_edges\":" << audit.boundaryEdges
                 << ",\"non_manifold_edges\":" << audit.nonManifoldEdges
                 << ",\"misoriented_edges\":" << audit.misorientedEdges
                 << ",\"components\":" << audit.components
                 << ",\"euler\":" << audit.eulerCharacteristic
                 << ",\"signed_volume\":" << audit.signedVolume << "}\n";
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << "{\"depth_dir\":\"" << options.depthDir.generic_string()
                  << "\",\"views\":" << views.size() << ",\"voxel\":" << options.voxel
                  << ",\"min_weight\":" << options.minWeight
                  << ",\"vertices\":" << mesh.vertices.size()
                  << ",\"triangles\":" << mesh.triangles.size()
                  << ",\"components\":" << audit.components
                  << ",\"boundary_edges\":" << audit.boundaryEdges
                  << ",\"non_manifold_edges\":" << audit.nonManifoldEdges
                  << ",\"seconds\":" << seconds << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "fuse_depth_dir: " << error.what() << '\n';
        return 1;
    }
}
