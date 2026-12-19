// W53 prospective evaluation generator (evaluation only, frozen before the
// single prospective run). Generates fresh analytic fields, runs legacy /
// guarded / candidate extraction on each, writes PLYs for independent audit,
// and prints one SUMMARY line per field plus scaling lines for the sphere
// resolution series. With --compile-check it exits immediately without
// generating any field (used before the freeze to smoke-test the binary).
#include "geometry/analytic_field.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"
#include "geometry/ply.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#define NOMINMAX
#include <windows.h>
#include <psapi.h>

namespace {

std::size_t peakWorkingSetBytes()
{
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                              sizeof(counters))) {
        return 0;
    }
    return static_cast<std::size_t>(counters.PeakWorkingSetSize);
}

struct DSU {
    std::vector<int> p;
    explicit DSU(int n) : p(static_cast<std::size_t>(n)) { for (int i = 0; i < n; ++i) p[static_cast<std::size_t>(i)] = i; }
    int find(int x) { return p[static_cast<std::size_t>(x)] == x ? x : p[static_cast<std::size_t>(x)] = find(p[static_cast<std::size_t>(x)]); }
    void unite(int a, int b) { a = find(a); b = find(b); if (a != b) p[static_cast<std::size_t>(b)] = a; }
};

std::pair<std::size_t, std::size_t> edgeComponentsAndPinches(const arcmesh::Mesh& mesh)
{
    const int f = static_cast<int>(mesh.triangles.size());
    DSU dsu(f);
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<int>> edgeFaces;
    for (int i = 0; i < f; ++i) {
        const auto& t = mesh.triangles[static_cast<std::size_t>(i)];
        for (int k = 0; k < 3; ++k) {
            std::uint32_t a = t[static_cast<std::size_t>(k)], b = t[static_cast<std::size_t>((k + 1) % 3)];
            edgeFaces[{std::min(a, b), std::max(a, b)}].push_back(i);
        }
    }
    for (const auto& entry : edgeFaces) {
        for (std::size_t i = 1; i < entry.second.size(); ++i) dsu.unite(entry.second[0], entry.second[i]);
    }
    std::set<int> roots;
    std::map<std::uint32_t, std::set<int>> vertRoots;
    for (int i = 0; i < f; ++i) {
        const int root = dsu.find(i);
        roots.insert(root);
        for (std::uint32_t v : mesh.triangles[static_cast<std::size_t>(i)]) vertRoots[v].insert(root);
    }
    std::size_t pinches = 0;
    for (const auto& entry : vertRoots) if (entry.second.size() > 1) ++pinches;
    return {roots.size(), pinches};
}

std::set<std::array<std::uint32_t, 3>> triangleSet(const arcmesh::Mesh& mesh)
{
    std::set<std::array<std::uint32_t, 3>> out;
    for (auto tri : mesh.triangles) {
        std::sort(tri.begin(), tri.end());
        out.insert(tri);
    }
    return out;
}

std::int64_t floorDiv(std::int64_t value, std::int64_t divisor)
{
    std::int64_t q = value / divisor;
    if ((value % divisor != 0) && ((value < 0) != (divisor < 0))) --q;
    return q;
}

struct VoxelValue { std::int64_t x, y, z; double v; };

arcmesh::FusionResult buildField(const std::vector<VoxelValue>& voxels)
{
    arcmesh::FusionResult field;
    field.voxelSize = 1.0;
    field.blockSize = 4;
    field.truncation = 3.0;
    std::map<std::array<std::int64_t, 3>, arcmesh::FusionBlock> blocks;
    const std::int64_t b = 4;
    for (const auto& voxel : voxels) {
        const std::array<std::int64_t, 3> key{floorDiv(voxel.x, b), floorDiv(voxel.y, b), floorDiv(voxel.z, b)};
        auto [it, inserted] = blocks.try_emplace(key);
        if (inserted) {
            it->second.key = {key[0], key[1], key[2]};
            it->second.voxels.assign(64, arcmesh::FusionVoxel{});
        }
        const std::size_t index = static_cast<std::size_t>(
            (voxel.z - key[2] * b) * b * b + (voxel.y - key[1] * b) * b + (voxel.x - key[0] * b));
        it->second.voxels[index].tsdf = static_cast<float>(voxel.v);
        it->second.voxels[index].weight = 1.0f;
    }
    for (auto& [key, block] : blocks) field.blocks.push_back(std::move(block));
    return field;
}

std::vector<VoxelValue> transformVoxels(std::vector<VoxelValue> voxels,
                                          const std::array<int, 3>& perm,
                                          const std::array<bool, 3>& flip)
{
    std::int64_t maxAxis[3] = {0, 0, 0};
    for (const auto& v : voxels) {
        maxAxis[0] = std::max(maxAxis[0], v.x);
        maxAxis[1] = std::max(maxAxis[1], v.y);
        maxAxis[2] = std::max(maxAxis[2], v.z);
    }
    std::vector<VoxelValue> out;
    for (const auto& v : voxels) {
        const std::int64_t src[3] = {v.x, v.y, v.z};
        std::int64_t dst[3] = {0, 0, 0};
        for (int i = 0; i < 3; ++i) {
            dst[perm[static_cast<std::size_t>(i)]] =
                flip[static_cast<std::size_t>(i)] ? maxAxis[i] - src[i] : src[i];
        }
        out.push_back({dst[0], dst[1], dst[2], v.v});
    }
    return out;
}

struct ArmResult {
    arcmesh::Mesh mesh;
    arcmesh::MeshAudit audit;
    double wallSeconds = 0.0;
};

ArmResult runArm(const arcmesh::FusionResult& field, const arcmesh::MarchingCubesOptions& options)
{
    ArmResult r;
    const auto start = std::chrono::steady_clock::now();
    r.mesh = arcmesh::extractSurface(field, options);
    r.wallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    r.audit = arcmesh::auditMesh(r.mesh);
    return r;
}

void evaluateField(const std::string& name, const arcmesh::FusionResult& field,
                   const std::filesystem::path& outDir)
{
    arcmesh::MarchingCubesOptions legacy;
    arcmesh::MarchingCubesOptions guarded;
    guarded.forbidSharedFaceDiagonals = true;
    arcmesh::MarchingCubesOptions candidate;
    candidate.conflictLocalTriangulation = true;

    const auto leg = runArm(field, legacy);
    const auto grd = runArm(field, guarded);
    const auto can = runArm(field, candidate);
    const auto can2 = runArm(field, candidate);
    const bool deterministic = can.mesh.triangles == can2.mesh.triangles &&
                               can.mesh.vertices.size() == can2.mesh.vertices.size();
    const auto [legEdge, legPinch] = edgeComponentsAndPinches(leg.mesh);
    const auto [canEdge, canPinch] = edgeComponentsAndPinches(can.mesh);
    const auto setG = triangleSet(grd.mesh);
    const auto setC = triangleSet(can.mesh);
    std::size_t changed = 0;
    for (const auto& tri : setC) if (!setG.count(tri)) ++changed;

    arcmesh::writePly(outDir / (name + "_legacy.ply"), leg.mesh);
    arcmesh::writePly(outDir / (name + "_guarded.ply"), grd.mesh);
    arcmesh::writePly(outDir / (name + "_candidate.ply"), can.mesh);

    std::cout << "SUMMARY field=" << name
              << " blocks=" << field.blocks.size()
              << " voxelSize=" << field.voxelSize
              << " legacyWall=" << leg.wallSeconds
              << " guardedWall=" << grd.wallSeconds
              << " candidateWall=" << can.wallSeconds
              << " candidateExtractSeconds=" << can.mesh.stats.seconds
              << " Vleg=" << leg.mesh.vertices.size() << " Vcand=" << can.mesh.vertices.size()
              << " Fleg=" << leg.mesh.triangles.size() << " Fcand=" << can.mesh.triangles.size()
              << " boundaryLeg=" << leg.audit.boundaryEdges << " boundaryCand=" << can.audit.boundaryEdges
              << " nonmanLeg=" << leg.audit.nonManifoldEdges << " nonmanCand=" << can.audit.nonManifoldEdges
              << " misLeg=" << leg.audit.misorientedEdges << " misGuarded=" << grd.audit.misorientedEdges
              << " misCand=" << can.audit.misorientedEdges
              << " degenLeg=" << leg.mesh.stats.degenerateTriangles << " degenCand=" << can.mesh.stats.degenerateTriangles
              << " repeatedCand=" << can.audit.repeatedIndexTriangles
              << " vertCompLeg=" << leg.audit.components << " vertCompCand=" << can.audit.components
              << " edgeCompLeg=" << legEdge << " edgeCompCand=" << canEdge
              << " pinchesLeg=" << legPinch << " pinchesCand=" << canPinch
              << " largestLeg=" << leg.audit.largestComponentFaces << " largestCand=" << can.audit.largestComponentFaces
              << " fallbacksCand=" << can.mesh.stats.sharedFaceFallbacks
              << " conflictLoops=" << can.mesh.stats.conflictLoops
              << " conflictResolved=" << can.mesh.stats.conflictResolvedLoops
              << " conflictClusters=" << can.mesh.stats.conflictClusters
              << " conflictMaxCluster=" << can.mesh.stats.conflictMaxClusterLoops
              << " conflictSF=" << can.mesh.stats.conflictSharedFaceDiagonals
              << " windingLoops=" << can.mesh.stats.conflictWindingLoops
              << " changedLoops=" << can.mesh.stats.conflictChangedLoops
              << " changedTrisStats=" << can.mesh.stats.conflictChangedTriangles
              << " changedTrisPlyVsGuarded=" << changed
              << " deterministic=" << (deterministic ? 1 : 0)
              << " peakWorkingSetBytes=" << peakWorkingSetBytes() << "\n";
}

} // namespace

int main(int argc, char** argv)
{
    if (argc > 1 && std::string(argv[1]) == "--compile-check") {
        std::cout << "compile-check ok\n";
        return 0;
    }
    if (argc < 2) {
        std::cerr << "usage: w53_prospective <outDir>\n";
        return 2;
    }
    const std::filesystem::path outDir = argv[1];
    std::filesystem::create_directories(outDir);

    arcmesh::MarchingCubesOptions legacy;
    arcmesh::MarchingCubesOptions candidate;
    candidate.conflictLocalTriangulation = true;

    // P1: coarse sphere (different resolution from dev controls).
    {
        arcmesh::SampleOptions so;
        so.voxelSize = 0.07;
        const auto field = arcmesh::sampleField(arcmesh::sphereField({0, 0, 0}, 0.9),
                                                arcmesh::centeredWindow({0, 0, 0}, 48, 0.07), so);
        evaluateField("p1_sphere_coarse", field, outDir);
    }
    // P2: torus.
    {
        arcmesh::SampleOptions so;
        so.voxelSize = 0.045;
        const auto field = arcmesh::sampleField(arcmesh::torusField({0, 0, 0}, 0.55, 0.22),
                                                arcmesh::centeredWindow({0, 0, 0}, 56, 0.045), so);
        evaluateField("p2_torus", field, outDir);
    }
    // P3: rounded box (sharp feature edges).
    {
        arcmesh::SampleOptions so;
        so.voxelSize = 0.05;
        const auto field = arcmesh::sampleField(arcmesh::boxField({0, 0, 0}, {0.7, 0.45, 0.55}),
                                                arcmesh::centeredWindow({0, 0, 0}, 56, 0.05), so);
        evaluateField("p3_box", field, outDir);
    }
    // P4: two separated spheres, fresh centres/radii/resolution.
    {
        auto twoSpheres = [](double x, double y, double z) {
            const double d1 = std::sqrt((x + 0.7) * (x + 0.7) + (y - 0.1) * (y - 0.1) + z * z) - 0.5;
            const double d2 = std::sqrt((x - 0.65) * (x - 0.65) + (y + 0.15) * (y + 0.15) +
                                        (z - 0.05) * (z - 0.05)) - 0.16;
            return d1 < d2 ? d1 : d2;
        };
        arcmesh::SampleOptions so;
        so.voxelSize = 0.045;
        const auto field = arcmesh::sampleField(twoSpheres, arcmesh::centeredWindow({0, 0, 0}, 64, 0.045), so);
        evaluateField("p4_two_spheres", field, outDir);
    }
    // P5: ellipsoid-like sign field.
    {
        auto ellipsoid = [](double x, double y, double z) {
            return 0.5 * (std::sqrt((x / 0.8) * (x / 0.8) + (y / 0.5) * (y / 0.5) +
                                    (z / 0.62) * (z / 0.62)) - 1.0);
        };
        arcmesh::SampleOptions so;
        so.voxelSize = 0.05;
        const auto field = arcmesh::sampleField(ellipsoid, arcmesh::centeredWindow({0, 0, 0}, 64, 0.05), so);
        evaluateField("p5_ellipsoid", field, outDir);
    }
    // P6: adjacent infeasible pair under a fresh orthogonal transform
    // (axis permutation (2,0,1), flips on source axes 0 and 2).
    {
        const std::vector<VoxelValue> voxels{
            {0, 0, 0, 1.4777194847734136},  {0, 0, 1, -1.1085268928267542},
            {0, 1, 0, -1.238831655217267},  {0, 1, 1, -1.3881434650124307},
            {1, 0, 0, -0.6731226289419825}, {1, 0, 1, 1.3837750688784998},
            {1, 1, 0, 0.6498807813298736},  {1, 1, 1, -1.4434618250757174},
            {2, 0, 0, 0.836152279707909},   {2, 0, 1, -0.9792525998701621},
            {2, 1, 0, -0.06415935254932915},{2, 1, 1, -0.542148126319999},
        };
        const auto field = buildField(transformVoxels(voxels, {2, 0, 1}, {true, false, true}));
        evaluateField("p6_adjacent_infeasible_xform", field, outDir);
    }
    // Scaling series: same sphere, four resolutions (candidate + legacy timing).
    const std::array<std::pair<double, std::uint32_t>, 4> series{{
        {0.09, 30}, {0.06, 44}, {0.04, 66}, {0.03, 88},
    }};
    int seriesIdx = 0;
    for (const auto& [voxelSize, count] : series) {
        arcmesh::SampleOptions so;
        so.voxelSize = voxelSize;
        const auto field = arcmesh::sampleField(arcmesh::sphereField({0, 0, 0}, 0.9),
                                                arcmesh::centeredWindow({0, 0, 0}, count, voxelSize), so);
        const auto leg = runArm(field, legacy);
        const auto can = runArm(field, candidate);
        std::cout << "SCALING idx=" << seriesIdx++ << " voxelSize=" << voxelSize
                  << " samplesPerAxis=" << count
                  << " blocks=" << field.blocks.size()
                  << " cellsVisited=" << can.mesh.stats.cellsVisited
                  << " cellsExtracted=" << can.mesh.stats.cellsExtracted
                  << " V=" << can.mesh.vertices.size() << " F=" << can.mesh.triangles.size()
                  << " legacyWall=" << leg.wallSeconds
                  << " candidateWall=" << can.wallSeconds
                  << " candidateExtractSeconds=" << can.mesh.stats.seconds
                  << " legacyNonman=" << leg.audit.nonManifoldEdges
                  << " candidateNonman=" << can.audit.nonManifoldEdges
                  << " candidateBoundary=" << can.audit.boundaryEdges
                  << " candidateMis=" << can.audit.misorientedEdges
                  << " legacyMis=" << leg.audit.misorientedEdges
                  << " conflictLoops=" << can.mesh.stats.conflictLoops
                  << " changedTris=" << can.mesh.stats.conflictChangedTriangles
                  << " peakWorkingSetBytes=" << peakWorkingSetBytes() << "\n";
    }
    std::cout << "PROSPECTIVE DONE peakWorkingSetBytes=" << peakWorkingSetBytes() << "\n";
    return 0;
}
