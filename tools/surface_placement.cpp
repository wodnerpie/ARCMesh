// Offline/ordinary seam for bounded local surface placement on a frozen mesh and
// frozen depth artifacts. Inference-only: no truth/model edits. The placement
// moves existing vertices only and writes a new mesh plus audit/stats.
//
//   arcmesh_surface_placement --mesh MESH.ply --depth-dir DIR --voxel V \
//       --out OUT.ply [--audit OUT.json] [--min-support N] [--min-separation DEG] ...

#include "app/stage_artifacts.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"
#include "geometry/ply.h"
#include "geometry/surface_placement.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    std::filesystem::path mesh;
    std::filesystem::path depthDir;
    std::filesystem::path out;
    std::filesystem::path audit;
    double voxel = 0.0;
    arcmesh::SurfacePlacementOptions placement;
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
        if (flag == "--mesh") {
            options.mesh = need("--mesh");
        } else if (flag == "--depth-dir") {
            options.depthDir = need("--depth-dir");
        } else if (flag == "--voxel") {
            options.voxel = std::stod(need("--voxel"));
        } else if (flag == "--out") {
            options.out = need("--out");
        } else if (flag == "--audit") {
            options.audit = need("--audit");
        } else if (flag == "--min-support") {
            options.placement.minimumSupport = std::stoi(need("--min-support"));
        } else if (flag == "--min-separation") {
            options.placement.minimumSeparationDeg = std::stod(need("--min-separation"));
        } else if (flag == "--max-depth-residual") {
            options.placement.maximumDepthResidualVoxels =
                std::stod(need("--max-depth-residual"));
        } else if (flag == "--max-plane-residual") {
            options.placement.maximumPlaneResidualVoxels =
                std::stod(need("--max-plane-residual"));
        } else if (flag == "--min-normal") {
            options.placement.minimumNormalAlignment = std::stod(need("--min-normal"));
        } else if (flag == "--max-correction") {
            options.placement.maximumCorrectionVoxels = std::stod(need("--max-correction"));
        } else if (flag == "--min-correction") {
            options.placement.minimumCorrectionVoxels = std::stod(need("--min-correction"));
        } else {
            throw std::invalid_argument("unknown option " + flag);
        }
    }
    if (options.mesh.empty() || options.depthDir.empty() || options.out.empty()) {
        throw std::invalid_argument(
            "requires --mesh FILE --depth-dir DIR --voxel V --out FILE [--audit FILE]");
    }
    if (!(options.voxel > 0.0)) {
        throw std::invalid_argument("--voxel must be positive");
    }
    return options;
}

} // namespace

static std::string jsonString(const std::string& text)
{
    std::string escaped;
    escaped.reserve(text.size() + 8);
    for (const char character : text) {
        if (character == '\\' || character == '"') {
            escaped.push_back('\\');
        }
        escaped.push_back(character);
    }
    return escaped;
}

int main(int argc, char* argv[])
{
    try {
        const Options options = parse(argc, argv);
        arcmesh::PlyReadResult read = arcmesh::readPly(options.mesh);
        std::vector<std::filesystem::path> paths;
        for (const auto& entry : std::filesystem::directory_iterator(options.depthDir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".depth") {
                paths.push_back(entry.path());
            }
        }
        std::sort(paths.begin(), paths.end());
        if (paths.empty()) {
            throw std::runtime_error("no .depth artifacts in " + options.depthDir.string());
        }
        std::vector<arcmesh::app::artifacts::DepthArtifact> depths;
        depths.reserve(paths.size());
        std::vector<arcmesh::PlacementDepthView> views;
        views.reserve(paths.size());
        for (const auto& path : paths) {
            depths.push_back(arcmesh::app::artifacts::readDepth(path));
            const auto& depth = depths.back();
            views.push_back({depth.camera, depth.pixels.data(), depth.camera.width,
                             depth.camera.height});
        }
        const arcmesh::SurfacePlacementStats stats =
            arcmesh::applySurfacePlacement(read.mesh, views, options.voxel,
                                           options.placement);
        arcmesh::writePly(options.out, read.mesh);
        const arcmesh::MeshAudit audit = arcmesh::auditMesh(read.mesh);
        const std::string json =
            "{\"schema_version\":1,\"mesh\":\"" + jsonString(options.mesh.string()) +
            "\",\"depth_dir\":\"" + jsonString(options.depthDir.string()) + "\",\"out\":\"" +
            jsonString(options.out.string()) + "\",\"voxel\":" + std::to_string(options.voxel) +
            ",\"views\":" + std::to_string(views.size()) +
            ",\"placement\":{\"vertices\":" + std::to_string(stats.vertices) +
            ",\"candidates\":" + std::to_string(stats.candidates) +
            ",\"corrected\":" + std::to_string(stats.corrected) +
            ",\"rejected_support\":" + std::to_string(stats.rejectedSupport) +
            ",\"rejected_separation\":" + std::to_string(stats.rejectedSeparation) +
            ",\"rejected_plane\":" + std::to_string(stats.rejectedPlane) +
            ",\"rejected_normal\":" + std::to_string(stats.rejectedNormal) +
            ",\"rejected_correction\":" + std::to_string(stats.rejectedCorrection) +
            ",\"mean_abs_correction_voxels\":" +
            std::to_string(stats.meanAbsCorrectionVoxels) +
            ",\"max_correction_voxels\":" + std::to_string(stats.maxCorrectionVoxels) +
            ",\"seconds\":" + std::to_string(stats.seconds) +
            "},\"audit\":{\"vertices\":" + std::to_string(audit.vertices) +
            ",\"triangles\":" + std::to_string(audit.triangles) +
            ",\"boundary_edges\":" + std::to_string(audit.boundaryEdges) +
            ",\"non_manifold_edges\":" + std::to_string(audit.nonManifoldEdges) +
            ",\"misoriented_edges\":" + std::to_string(audit.misorientedEdges) +
            ",\"components\":" + std::to_string(audit.components) +
            ",\"euler\":" + std::to_string(audit.eulerCharacteristic) +
            ",\"signed_volume\":" + std::to_string(audit.signedVolume) + "}}\n";
        std::cout << json;
        if (!options.audit.empty()) {
            std::ofstream out(options.audit);
            if (!out) {
                throw std::runtime_error("cannot write " + options.audit.string());
            }
            out << json;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "surface placement failed: " << error.what() << '\n';
        return 1;
    }
}
