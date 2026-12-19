// W66 probe (evaluation only, new file). Two modes, mirroring the W65
// probe's interfaces exactly (same AMTS v1 writer, same downstream KV
// contract) but with W66-disjoint synthetic specs:
//   w66_probe genfield <spec> --gen-out <path>
//       Writes a fresh AMTS v1 field (CREATE_NEW) using the production
//       analytic sampler (arcmesh::sampleField/sphereField), weight x2 so
//       the frozen minWeight 1.1 applies. Specs (same scale class as the
//       W65/W63 fields, centres/radii disjoint from every W65 spec):
//         w66dsparse / w66psparse: sparse-band sphere (voxel ~0.010,
//           n~188, radius ~0.64, kind 3 = observed band within 5 voxels
//           of the surface).
//         w66d1 / w66p1: small dense sphere control.
//       Dev (w66d*) and prospective (w66p*) centres are disjoint from
//       each other and from all w65d*/w65p* specs.
//   w66_probe downstream <ply> <expectedVertices> <expectedFaces>
//       Downstream consumer check on a PUBLISHED PLY through production
//       code paths: arcmesh::readPly (src/geometry/ply.cpp), then
//       arcmesh::auditMesh (candidate library) and
//       arcmesh::orientMeshConsistent (src/geometry/mesh_orient.cpp).
//       Prints KV lines; exit 0 iff counts match the worker report and
//       the PLY-reader audit agrees with auditMesh.
#include "geometry/analytic_field.h"
#include "geometry/fusion.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"
#include "geometry/mesh_orient.h"
#include "geometry/ply.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace {

struct SynthSpec {
    arcmesh::Vec3 centre;
    double radius;
    double voxel;
    int n;
    int kind = 0; // 0 dense sphere, 3 sparse-band sphere
};

bool synthSpec(const std::string& name, SynthSpec& out)
{
    // Dev series (pre-freeze diagnostics only). Disjoint from w65dsparse
    // centre (0.17,-0.21,0.19) r0.65 and w65d1 (-0.27,0.13,0.19) r0.58.
    if (name == "w66dsparse") { out = {{0.31, 0.07, -0.23}, 0.66, 0.0105, 184, 3}; return true; }
    if (name == "w66d1") { out = {{-0.19, -0.31, 0.07}, 0.57, 0.046, 56, 0}; return true; }
    // Prospective series (generated only by the frozen prospective run).
    // Disjoint from w65psparse centre (-0.23,0.25,-0.17) r0.64 and
    // w65p1 (0.23,-0.29,0.11) r0.58; same scale class (voxel 0.010,
    // n=188, radius near 0.64).
    if (name == "w66psparse") { out = {{0.13, 0.29, 0.21}, 0.63, 0.010, 188, 3}; return true; }
    if (name == "w66p1") { out = {{-0.23, 0.17, -0.29}, 0.59, 0.044, 60, 0}; return true; }
    return false;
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
void appendPod(std::vector<std::uint8_t>& bytes, const T& value)
{
    const auto* raw = reinterpret_cast<const std::uint8_t*>(&value);
    bytes.insert(bytes.end(), raw, raw + sizeof(T));
}

arcmesh::FusionResult synthField(const SynthSpec& spec)
{
    arcmesh::SampleOptions so;
    so.voxelSize = spec.voxel;
    arcmesh::FieldFunction fn = arcmesh::sphereField(spec.centre, spec.radius);
    arcmesh::MaskFunction known;
    if (spec.kind == 3) {
        so.mode = arcmesh::SamplingMode::observed;
        const arcmesh::Vec3 c = spec.centre;
        const double r = spec.radius;
        const double band = 5.0 * spec.voxel;
        known = [c, r, band](double x, double y, double z) {
            const double dx = x - c.x, dy = y - c.y, dz = z - c.z;
            return std::fabs(std::sqrt(dx * dx + dy * dy + dz * dz) - r) <= band;
        };
    }
    arcmesh::FusionResult field = arcmesh::sampleField(
        fn, arcmesh::centeredWindow(spec.centre, static_cast<std::uint32_t>(spec.n), spec.voxel), so,
        known);
    for (auto& block : field.blocks)
        for (auto& voxel : block.voxels)
            if (voxel.weight > 0.0f) voxel.weight *= 2.0f; // frozen minWeight 1.1 applies
    return field;
}

int runGenfield(const std::string& name, const std::string& outPath)
{
    SynthSpec spec{};
    if (!synthSpec(name, spec)) {
        std::cerr << "genfield: unknown spec '" << name << "'\n";
        return 2;
    }
    arcmesh::FusionResult field = synthField(spec);
    std::vector<std::uint8_t> bytes;
    const char magic[4] = {'A', 'M', 'T', 'S'};
    bytes.insert(bytes.end(), magic, magic + 4);
    appendPod<std::uint32_t>(bytes, 1u);
    appendPod<double>(bytes, field.voxelSize);
    appendPod<std::uint32_t>(bytes, field.blockSize);
    appendPod<double>(bytes, field.truncation);
    appendPod<std::uint64_t>(bytes, static_cast<std::uint64_t>(field.blocks.size()));
    const std::size_t payloadBegin = bytes.size();
    for (const auto& block : field.blocks) {
        appendPod<std::int64_t>(bytes, block.key.x);
        appendPod<std::int64_t>(bytes, block.key.y);
        appendPod<std::int64_t>(bytes, block.key.z);
        for (const auto& voxel : block.voxels) {
            appendPod<float>(bytes, voxel.tsdf);
            appendPod<float>(bytes, voxel.weight);
            appendPod<std::uint32_t>(bytes, voxel.freeCount);
        }
    }
    appendPod<std::uint64_t>(bytes, fnv1a(bytes.data() + payloadBegin, bytes.size() - payloadBegin));
    HANDLE h = ::CreateFileW(std::wstring(outPath.begin(), outPath.end()).c_str(), GENERIC_WRITE, 0,
                             nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        std::cerr << "genfield: cannot create-new " << outPath << " gle=" << ::GetLastError() << "\n";
        return 3;
    }
    const char* data = reinterpret_cast<const char*>(bytes.data());
    std::size_t left = bytes.size();
    while (left > 0) {
        DWORD wrote = 0;
        if (!::WriteFile(h, data, static_cast<DWORD>(left), &wrote, nullptr) || wrote == 0) {
            std::cerr << "genfield: write failed gle=" << ::GetLastError() << "\n";
            ::CloseHandle(h);
            return 3;
        }
        data += wrote;
        left -= wrote;
    }
    ::CloseHandle(h);
    std::cout << "GENFIELDW66 name=" << name << " size=" << bytes.size()
              << " blocks=" << field.blocks.size() << " voxel=" << field.voxelSize << "\n";
    return 0;
}

int runDownstream(const std::string& plyPath, std::size_t expectV, std::size_t expectF)
{
    arcmesh::PlyReadResult read;
    try {
        read = arcmesh::readPly(plyPath);
    } catch (const std::exception& e) {
        std::cout << "DOWNSTREAM readThrew=1 what=" << e.what() << "\n";
        return 3;
    }
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(read.mesh);
    const arcmesh::OrientationResult oriented = arcmesh::orientMeshConsistent(read.mesh);
    const arcmesh::MeshAudit after = arcmesh::auditMesh(oriented.mesh);
    const bool countsOk = read.mesh.vertices.size() == expectV && read.mesh.triangles.size() == expectF;
    const bool readerAuditOk = audit.boundaryEdges == read.boundaryEdges &&
                               audit.misorientedEdges == read.misorientedEdges &&
                               audit.nonManifoldEdges == read.nonManifoldEdges;
    std::cout << "DOWNSTREAM vertices=" << read.mesh.vertices.size()
              << " triangles=" << read.mesh.triangles.size()
              << " boundary=" << audit.boundaryEdges
              << " misoriented=" << audit.misorientedEdges
              << " nonmanifold=" << audit.nonManifoldEdges
              << " components=" << audit.components
              << " largestFaces=" << audit.largestComponentFaces
              << " euler=" << audit.eulerCharacteristic
              << " readerBoundary=" << read.boundaryEdges
              << " readerMisoriented=" << read.misorientedEdges
              << " readerNonManifold=" << read.nonManifoldEdges
              << " orientedMisorientedAfter=" << after.misorientedEdges
              << " orientedFlipped=" << oriented.flippedFaces
              << " countsOk=" << (countsOk ? 1 : 0)
              << " readerAuditOk=" << (readerAuditOk ? 1 : 0) << "\n";
    return (countsOk && readerAuditOk) ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc >= 2 && std::string(argv[1]) == "genfield") {
        if (argc != 5 || std::string(argv[3]) != "--gen-out") {
            std::cerr << "usage: w66_probe genfield <spec> --gen-out <path>\n";
            return 2;
        }
        try {
            return runGenfield(argv[2], argv[4]);
        } catch (const std::exception& e) {
            std::cerr << "genfield threw: " << e.what() << "\n";
            return 3;
        }
    }
    if (argc >= 2 && std::string(argv[1]) == "downstream") {
        if (argc != 5) {
            std::cerr << "usage: w66_probe downstream <ply> <expectedVertices> <expectedFaces>\n";
            return 2;
        }
        try {
            return runDownstream(argv[2], std::stoul(argv[3]), std::stoul(argv[4]));
        } catch (const std::exception& e) {
            std::cerr << "downstream threw: " << e.what() << "\n";
            return 3;
        }
    }
    std::cerr << "usage: w66_probe <genfield|downstream> ...\n";
    return 2;
}
