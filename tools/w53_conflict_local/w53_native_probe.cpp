// W53 isolated native-seam probe (evaluation only, not production code).
// Loads a retained field.tsdf (replica reader with FNV checksum verification,
// after W52), runs extractSurface + auditMesh compiled from the W53 overlay
// marching_cubes sources, prints audit + extraction/conflict telemetry.
// Usage: w53_native_probe <field.tsdf> <legacy|guarded|strict|candidate|candidate0> <minWeight> [out.ply]
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"
#include "geometry/ply.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#define NOMINMAX
#include <windows.h>
#include <psapi.h>

namespace {

std::pair<std::size_t, std::size_t> memoryUsage()
{
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                              sizeof(counters))) {
        return {0, 0};
    }
    return {static_cast<std::size_t>(counters.PeakWorkingSetSize),
            static_cast<std::size_t>(counters.WorkingSetSize)};
}

std::uint64_t fnv1a(const std::uint8_t* data, std::size_t size)
{
    std::uint64_t hash = 14695981039346656037ull;
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

template <class T>
T getPod(const std::vector<std::uint8_t>& bytes, std::size_t& at)
{
    T value{};
    std::memcpy(&value, bytes.data() + at, sizeof(T));
    at += sizeof(T);
    return value;
}

arcmesh::FusionResult readFieldReplica(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read field");
    std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(in),
                                    std::istreambuf_iterator<char>()};
    if (bytes.size() < 20 || std::memcmp(bytes.data(), "AMTS", 4) != 0)
        throw std::runtime_error("bad field magic");
    const std::uint32_t version = *reinterpret_cast<const std::uint32_t*>(bytes.data() + 4);
    if (version != 1) throw std::runtime_error("bad field version");
    std::uint64_t checksum = 0;
    std::memcpy(&checksum, bytes.data() + bytes.size() - 8, 8);
    const std::size_t headerAt = 8;
    const std::size_t payloadBegin = headerAt + 8 + 4 + 8 + 8;
    if (payloadBegin + 8 > bytes.size()) throw std::runtime_error("short field");
    if (fnv1a(bytes.data() + payloadBegin, bytes.size() - payloadBegin - 8) != checksum)
        throw std::runtime_error("field checksum mismatch");
    std::size_t at = headerAt;
    arcmesh::FusionResult field;
    field.voxelSize = getPod<double>(bytes, at);
    field.blockSize = getPod<std::uint32_t>(bytes, at);
    field.truncation = getPod<double>(bytes, at);
    const std::uint64_t blockCount = getPod<std::uint64_t>(bytes, at);
    const std::size_t voxelsPerBlock =
        static_cast<std::size_t>(field.blockSize) * field.blockSize * field.blockSize;
    const std::size_t blockBytes = 24 + voxelsPerBlock * 12;
    if (bytes.size() - payloadBegin - 8 != blockCount * blockBytes)
        throw std::runtime_error("field payload size mismatch");
    field.blocks.resize(static_cast<std::size_t>(blockCount));
    for (auto& block : field.blocks) {
        block.key.x = getPod<std::int64_t>(bytes, at);
        block.key.y = getPod<std::int64_t>(bytes, at);
        block.key.z = getPod<std::int64_t>(bytes, at);
        block.voxels.resize(voxelsPerBlock);
        for (auto& voxel : block.voxels) {
            voxel.tsdf = getPod<float>(bytes, at);
            voxel.weight = getPod<float>(bytes, at);
            voxel.freeCount = getPod<std::uint32_t>(bytes, at);
        }
    }
    return field;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 4) {
        std::cerr << "usage: probe <field.tsdf> <legacy|guarded|strict|candidate|candidate0> <minWeight> [out.ply]\n";
        return 2;
    }
    const std::string mode = argv[2];
    const float minWeight = std::stof(argv[3]);
    arcmesh::FusionResult field = readFieldReplica(argv[1]);
    arcmesh::MarchingCubesOptions options;
    options.minWeight = minWeight;
    if (mode == "guarded") options.forbidSharedFaceDiagonals = true;
    if (mode == "strict") options.strictNoSharedFaceDiagonals = true;
    if (mode == "candidate") options.conflictLocalTriangulation = true;
    if (mode == "candidate0") {
        options.conflictLocalTriangulation = true;
        options.conflictSearchBudget = 0;
    }
    if (mode != "legacy" && mode != "guarded" && mode != "strict" && mode != "candidate" &&
        mode != "candidate0") {
        std::cerr << "bad mode\n";
        return 2;
    }
    arcmesh::Mesh mesh;
    try {
        mesh = arcmesh::extractSurface(field, options);
    } catch (const std::exception& error) {
        std::cout << "EXTRACT_THREW mode=" << mode << " what=" << error.what() << "\n";
        return 3;
    }
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);
    std::cout << std::setprecision(12)
              << "mode=" << mode << " minWeight=" << minWeight
              << " voxelSize=" << field.voxelSize << " blocks=" << field.blocks.size() << "\n"
              << "vertices=" << audit.vertices << " triangles=" << audit.triangles
              << " edges=" << audit.edges << " boundary=" << audit.boundaryEdges
              << " nonmanifold=" << audit.nonManifoldEdges
              << " misoriented=" << audit.misorientedEdges
              << " repeated=" << audit.repeatedIndexTriangles
              << " euler=" << audit.eulerCharacteristic
              << " components=" << audit.components
              << " largestFaces=" << audit.largestComponentFaces
              << " largestFaceFraction=" << audit.largestComponentFaceFraction
              << " componentsLe8=" << audit.componentsLe8Faces
              << " signedVolume=" << audit.signedVolume << "\n"
              << "stats cellsVisited=" << mesh.stats.cellsVisited
              << " cellsExtracted=" << mesh.stats.cellsExtracted
              << " cellsUnsupported=" << mesh.stats.cellsUnsupported
              << " ambiguousFaces=" << mesh.stats.ambiguousFaces
              << " crossingLoops=" << mesh.stats.crossingLoops
              << " sharedFaceFallbacks=" << mesh.stats.sharedFaceFallbacks
              << " diagonalInfeasibleLoops=" << mesh.stats.diagonalInfeasibleLoops
              << " diagonalFanSplits=" << mesh.stats.diagonalFanSplits
              << " degenerateTriangles=" << mesh.stats.degenerateTriangles
              << " conflictLoops=" << mesh.stats.conflictLoops
              << " conflictResolvedLoops=" << mesh.stats.conflictResolvedLoops
              << " conflictClusters=" << mesh.stats.conflictClusters
              << " conflictMaxClusterLoops=" << mesh.stats.conflictMaxClusterLoops
              << " conflictSharedFaceDiagonals=" << mesh.stats.conflictSharedFaceDiagonals
              << " conflictWindingLoops=" << mesh.stats.conflictWindingLoops
              << " conflictChangedLoops=" << mesh.stats.conflictChangedLoops
              << " conflictChangedTriangles=" << mesh.stats.conflictChangedTriangles
              << " conflictSearchNodes=" << mesh.stats.conflictSearchNodes
              << " extractSeconds=" << mesh.stats.seconds << "\n";
    const auto memory = memoryUsage();
    std::cout << "memory peakWorkingSetBytes=" << memory.first
              << " workingSetBytes=" << memory.second << "\n";
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<std::size_t>> incidence;
    for (std::size_t f = 0; f < mesh.triangles.size(); ++f) {
        const auto& t = mesh.triangles[f];
        for (int k = 0; k < 3; ++k) {
            std::uint32_t a = t[k], b = t[(k + 1) % 3];
            incidence[{std::min(a, b), std::max(a, b)}].push_back(f);
        }
    }
    for (const auto& entry : incidence) {
        if (entry.second.size() <= 2) continue;
        const auto& pa = mesh.vertices[entry.first.first].position;
        const auto& pb = mesh.vertices[entry.first.second].position;
        std::cout << "NONMANIFOLD edge=(" << entry.first.first << "," << entry.first.second
                  << ") incidence=" << entry.second.size() << " p0=(" << pa.x << "," << pa.y << ","
                  << pa.z << ") p1=(" << pb.x << "," << pb.y << "," << pb.z << ") faces=";
        for (std::size_t f : entry.second) std::cout << f << ",";
        std::cout << "\n";
    }
    if (argc >= 5) arcmesh::writePly(argv[4], mesh);
    return 0;
}
