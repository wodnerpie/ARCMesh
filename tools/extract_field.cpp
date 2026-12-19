// W2 evaluation seam (EXCLUDE_FROM_ALL, never part of `arcmesh reconstruct`/export):
// runs the production extractor arcmesh::extractSurface on a frozen field.tsdf
// (AMTS v1) with MarchingCubesOptions, writes the mesh PLY (production writePly)
// and an audit JSON. Used to compare flag-off vs --no-shared-face-diagonals on the
// frozen DTU fields without touching product commands. CPU only.
//
//   arcmesh_extract_field --field D:/.../field.tsdf --out mesh.ply --audit audit.json
//       [--min-weight W] [--no-shared-face-diagonals] [--strict-diagonals]
//       [--split-diagonal-fans] [--diagonal-fan-offset D] [--repeat N]

#include "geometry/fusion.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"
#include "geometry/ply.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

arcmesh::FusionResult readFieldAmts(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open " + path.string());
    }
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
    auto get = [&bytes](std::size_t& off, auto& out) {
        if (off + sizeof(out) > bytes.size()) {
            throw std::runtime_error("truncated field");
        }
        std::memcpy(&out, bytes.data() + off, sizeof(out));
        off += sizeof(out);
    };
    if (bytes.size() < 8 || std::memcmp(bytes.data(), "AMTS", 4) != 0) {
        throw std::runtime_error("bad magic in " + path.string());
    }
    std::size_t off = 4;
    std::uint32_t version = 0;
    get(off, version);
    if (version != 1) {
        throw std::runtime_error("unsupported field version");
    }
    arcmesh::FusionResult field;
    get(off, field.voxelSize);
    get(off, field.blockSize);
    get(off, field.truncation);
    std::uint64_t blockCount = 0;
    get(off, blockCount);
    const std::size_t voxelBytes = sizeof(float) * 2 + sizeof(std::uint32_t);
    const std::size_t blockBytes =
        sizeof(std::int64_t) * 3 + static_cast<std::size_t>(field.blockSize) * field.blockSize *
                                       field.blockSize * voxelBytes;
    field.blocks.resize(blockCount);
    for (auto& block : field.blocks) {
        get(off, block.key.x);
        get(off, block.key.y);
        get(off, block.key.z);
        block.voxels.resize(static_cast<std::size_t>(field.blockSize) * field.blockSize *
                            field.blockSize);
        for (auto& voxel : block.voxels) {
            get(off, voxel.tsdf);
            get(off, voxel.weight);
            get(off, voxel.freeCount);
        }
        (void)blockBytes;
    }
    return field;
}

} // namespace

int main(int argc, char* argv[])
{
    try {
        std::filesystem::path fieldPath, outPath, auditPath;
        arcmesh::MarchingCubesOptions options;
        arcmesh::SurfaceRefinementOptions refineOptions;
        bool refine = false;
        int repeat = 1;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            auto need = [&](const char* name) -> std::string {
                if (++i == argc) {
                    throw std::invalid_argument(std::string("missing value for ") + name);
                }
                return argv[i];
            };
            if (flag == "--field") {
                fieldPath = need("--field");
            } else if (flag == "--out") {
                outPath = need("--out");
            } else if (flag == "--audit") {
                auditPath = need("--audit");
            } else if (flag == "--min-weight") {
                options.minWeight = std::stof(need("--min-weight"));
            } else if (flag == "--no-shared-face-diagonals") {
                options.forbidSharedFaceDiagonals = true;
            } else if (flag == "--strict-diagonals") {
                options.strictNoSharedFaceDiagonals = true;
            } else if (flag == "--split-diagonal-fans") {
                options.splitDiagonalEdgeFans = true;
            } else if (flag == "--diagonal-fan-offset") {
                options.diagonalFanOffset = std::stod(need("--diagonal-fan-offset"));
            } else if (flag == "--refine-surface") {
                refineOptions.iterations = std::stoi(need("--refine-surface"));
                refine = refineOptions.iterations > 0;
            } else if (flag == "--refine-max-step") {
                refineOptions.maxStepVoxels = std::stod(need("--refine-max-step"));
            } else if (flag == "--repeat") {
                repeat = std::stoi(need("--repeat"));
            } else {
                throw std::invalid_argument("unknown option " + flag);
            }
        }
        if (fieldPath.empty() || outPath.empty()) {
            throw std::invalid_argument("requires --field FILE --out FILE [--audit FILE]");
        }
        const auto field = readFieldAmts(fieldPath);
        arcmesh::Mesh first;
        arcmesh::SurfaceRefinementStats refinement;
        for (int r = 0; r < repeat; ++r) {
            arcmesh::Mesh mesh = arcmesh::extractSurface(field, options);
            if (refine) {
                const arcmesh::SurfaceRefinementStats stats =
                    arcmesh::refineSurfaceToField(field, mesh, refineOptions);
                if (r == 0) {
                    refinement = stats;
                }
            }
            if (r == 0) {
                first = std::move(mesh);
            } else {
                if (mesh.vertices.size() != first.vertices.size() ||
                    mesh.triangles.size() != first.triangles.size()) {
                    throw std::runtime_error("non-deterministic extraction (counts differ)");
                }
                for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
                    if (mesh.triangles[i] != first.triangles[i]) {
                        throw std::runtime_error("non-deterministic extraction (triangles differ)");
                    }
                }
                for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
                    if (mesh.vertices[i].position.x != first.vertices[i].position.x ||
                        mesh.vertices[i].position.y != first.vertices[i].position.y ||
                        mesh.vertices[i].position.z != first.vertices[i].position.z) {
                        throw std::runtime_error("non-deterministic refinement (positions differ)");
                    }
                }
            }
        }
        arcmesh::writePly(outPath, first);
        const auto audit = arcmesh::auditMesh(first);
        std::cout << "{\"vertices\":" << audit.vertices << ",\"triangles\":" << audit.triangles
                  << ",\"edges\":" << audit.edges << ",\"boundary_edges\":" << audit.boundaryEdges
                  << ",\"non_manifold_edges\":" << audit.nonManifoldEdges
                  << ",\"misoriented_edges\":" << audit.misorientedEdges
                  << ",\"repeated_index_triangles\":" << audit.repeatedIndexTriangles
                  << ",\"euler\":" << audit.eulerCharacteristic
                  << ",\"components\":" << audit.components
                  << ",\"watertight\":" << (audit.boundaryEdges == 0 ? "true" : "false")
                  << ",\"signed_volume\":" << audit.signedVolume
                  << ",\"stats\":{\"blocks\":" << first.stats.blocks
                  << ",\"cells_visited\":" << first.stats.cellsVisited
                  << ",\"cells_extracted\":" << first.stats.cellsExtracted
                  << ",\"ambiguous_faces\":" << first.stats.ambiguousFaces
                  << ",\"crossing_loops\":" << first.stats.crossingLoops
                  << ",\"shared_face_fallbacks\":" << first.stats.sharedFaceFallbacks
                  << ",\"diagonal_infeasible_loops\":" << first.stats.diagonalInfeasibleLoops
                  << ",\"degenerate_triangles\":" << first.stats.degenerateTriangles
                  << ",\"seconds\":" << first.stats.seconds << "}"
                  << ",\"forbid_shared_face_diagonals\":"
                  << (options.forbidSharedFaceDiagonals || options.strictNoSharedFaceDiagonals ? "true" : "false")
                  << ",\"strict\":" << (options.strictNoSharedFaceDiagonals ? "true" : "false")
                  << ",\"split_diagonal_fans\":" << (options.splitDiagonalEdgeFans ? "true" : "false")
                  << ",\"diagonal_fan_offset\":" << options.diagonalFanOffset
                  << ",\"diagonal_fan_splits\":" << first.stats.diagonalFanSplits
                  << ",\"min_weight\":" << options.minWeight
                  << ",\"voxel_size\":" << field.voxelSize
                  << ",\"refine_iterations\":" << refineOptions.iterations
                  << ",\"refine_max_step_voxels\":" << refineOptions.maxStepVoxels
                  << ",\"refine_vertices\":" << refinement.vertices
                  << ",\"refine_moved\":" << refinement.moved
                  << ",\"refine_skipped\":" << refinement.skipped
                  << ",\"refine_mean_step_voxels\":" << refinement.meanStepVoxels
                  << ",\"refine_max_step_actual_voxels\":" << refinement.maxStepVoxels
                  << ",\"refine_seconds\":" << refinement.seconds
                  << ",\"repeat\":" << repeat << "}\n";
        if (!auditPath.empty()) {
            std::ofstream out(auditPath);
            out << "{\"schema_version\":1,\"field\":\"" << fieldPath.string()
                << "\",\"forbid_shared_face_diagonals\":" << (options.forbidSharedFaceDiagonals ? "true" : "false")
                << ",\"audit\":{\"vertices\":" << audit.vertices << ",\"triangles\":" << audit.triangles
                << ",\"edges\":" << audit.edges << ",\"boundary_edges\":" << audit.boundaryEdges
                << ",\"non_manifold_edges\":" << audit.nonManifoldEdges
                << ",\"misoriented_edges\":" << audit.misorientedEdges
                << ",\"components\":" << audit.components << ",\"euler\":" << audit.eulerCharacteristic
                << ",\"signed_volume\":" << audit.signedVolume << "}}\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "extract_field: " << error.what() << '\n';
        return 1;
    }
}
