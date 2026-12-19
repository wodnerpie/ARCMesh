// W61 low-memory candidate tests (evaluation only).
// Exercises the actual extractSurface seam in the W61 overlay:
// chord (all 48 cube orientations), adjacent infeasible pair, single infeasible
// loop, pinch/slab/two-sphere controls, block-size/order invariance, and
// fail-closed unresolved-cluster paths. Fixture constructions mirror the
// W53 tests; assertions add W61 streaming-telemetry checks (perfect loops
// streamed, only conflict/imperfect loops deferred). Exit 0 iff all pass.
#include "geometry/analytic_field.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;
int checks = 0;
void check(bool ok, const std::string& label)
{
    ++checks;
    std::cout << (ok ? "PASS " : "FAIL ") << label << "\n";
    if (!ok) ++failures;
}

struct Run {
    arcmesh::Mesh mesh;
    arcmesh::MeshAudit audit;
};
Run run(const arcmesh::FusionResult& field, const arcmesh::MarchingCubesOptions& options)
{
    Run r;
    r.mesh = arcmesh::extractSurface(field, options);
    r.audit = arcmesh::auditMesh(r.mesh);
    return r;
}

struct DSU {
    std::vector<int> p;
    explicit DSU(int n) : p(static_cast<std::size_t>(n)) { for (int i = 0; i < n; ++i) p[static_cast<std::size_t>(i)] = i; }
    int find(int x) { return p[static_cast<std::size_t>(x)] == x ? x : p[static_cast<std::size_t>(x)] = find(p[static_cast<std::size_t>(x)]); }
    void unite(int a, int b) { a = find(a); b = find(b); if (a != b) p[static_cast<std::size_t>(b)] = a; }
};

// Edge-connected components and pinched vertices (independent of auditMesh,
// which uses vertex components).
std::pair<int, int> edgeComponentsAndPinches(const arcmesh::Mesh& mesh)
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
    int pinches = 0;
    for (const auto& entry : vertRoots) if (entry.second.size() > 1) ++pinches;
    return {static_cast<int>(roots.size()), pinches};
}

std::int64_t floorDiv(std::int64_t value, std::int64_t divisor)
{
    std::int64_t q = value / divisor;
    if ((value % divisor != 0) && ((value < 0) != (divisor < 0))) --q;
    return q;
}

struct VoxelValue {
    std::int64_t x, y, z;
    double v;
};

// Build a field from explicit voxel values. blockSize and block order are
// parameters for invariance tests.
arcmesh::FusionResult buildField(const std::vector<VoxelValue>& voxels, int blockSize,
                                 bool reverseBlocks)
{
    arcmesh::FusionResult field;
    field.voxelSize = 1.0;
    field.blockSize = static_cast<std::uint32_t>(blockSize);
    field.truncation = 3.0;
    std::map<std::array<std::int64_t, 3>, arcmesh::FusionBlock> blocks;
    const std::int64_t b = blockSize;
    for (const auto& voxel : voxels) {
        const std::array<std::int64_t, 3> key{floorDiv(voxel.x, b), floorDiv(voxel.y, b),
                                              floorDiv(voxel.z, b)};
        auto [it, inserted] = blocks.try_emplace(key);
        if (inserted) {
            it->second.key = {key[0], key[1], key[2]};
            it->second.voxels.assign(static_cast<std::size_t>(b * b * b), arcmesh::FusionVoxel{});
        }
        const std::size_t index = static_cast<std::size_t>(
            (voxel.z - key[2] * b) * b * b + (voxel.y - key[1] * b) * b + (voxel.x - key[0] * b));
        it->second.voxels[index].tsdf = static_cast<float>(voxel.v);
        it->second.voxels[index].weight = 1.0f;
    }
    std::vector<arcmesh::FusionBlock> ordered;
    for (auto& [key, block] : blocks) ordered.push_back(std::move(block));
    if (reverseBlocks) std::reverse(ordered.begin(), ordered.end());
    field.blocks = std::move(ordered);
    return field;
}

// Orthogonal transform: source axis i -> dest axis perm[i], optional flip
// along source axis i (max is the per-source-axis extent in the voxel list).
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
            dst[perm[static_cast<std::size_t>(i)]] = flip[static_cast<std::size_t>(i)] ? maxAxis[i] - src[i] : src[i];
        }
        out.push_back({dst[0], dst[1], dst[2], v.v});
    }
    return out;
}

// Shared-face chord fixture (values from production testSharedFaceChord,
// on a local 2x2x3 voxel grid).
std::vector<VoxelValue> chordVoxels()
{
    const std::array<std::array<std::array<double, 2>, 2>, 3> planes{{
        {{{-0.57257, -0.49209}, {-0.20316, -0.5199}}},
        {{{-0.48853, 1.0}, {1.0, -0.41052}}},
        {{{-0.7806, -0.84348}, {-0.5679, -0.58694}}}}};
    std::vector<VoxelValue> voxels;
    for (int z = 0; z < 3; ++z)
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < 2; ++x) voxels.push_back({x, y, z, planes[static_cast<std::size_t>(z)][static_cast<std::size_t>(y)][static_cast<std::size_t>(x)]});
    return voxels;
}

// Adjacent infeasible pair: two cells sharing the x=1 face, each with one
// length-9 DP-infeasible loop (sign-pattern search + magnitude realisation
// of the asymptotic-decider choices; see W53 report).
std::vector<VoxelValue> adjacentInfeasibleVoxels()
{
    return {
        {0, 0, 0, 1.4777194847734136},  {0, 0, 1, -1.1085268928267542},
        {0, 1, 0, -1.238831655217267},  {0, 1, 1, -1.3881434650124307},
        {1, 0, 0, -0.6731226289419825}, {1, 0, 1, 1.3837750688784998},
        {1, 1, 0, 0.6498807813298736},  {1, 1, 1, -1.4434618250757174},
        {2, 0, 0, 0.836152279707909},   {2, 0, 1, -0.9792525998701621},
        {2, 1, 0, -0.06415935254932915},{2, 1, 1, -0.542148126319999},
    };
}

// Single DP-infeasible length-8 loop (values from production
// testStrictInfeasibleLoop, corner order = cube corner index).
std::vector<VoxelValue> singleInfeasibleVoxels()
{
    const std::array<double, 8> values{-0.2269974797964096, 1.0, 0.019949698820710182,
                                       -0.1246442198753357, -0.5900385975837708, 1.0, 1.0,
                                       -0.6097273826599121};
    std::vector<VoxelValue> voxels;
    for (int c = 0; c < 8; ++c) {
        voxels.push_back({c & 1, (c >> 1) & 1, (c >> 2) & 1, values[static_cast<std::size_t>(c)]});
    }
    return voxels;
}

arcmesh::FusionResult diagonalFanField(bool includeSecond)
{
    std::vector<VoxelValue> voxels;
    auto slab = [&](std::int64_t x0, std::int64_t y0) {
        for (std::int64_t x = x0; x <= x0 + 1; ++x)
            for (std::int64_t y = y0; y <= y0 + 1; ++y) {
                voxels.push_back({x, y, 0, -1.0});
                voxels.push_back({x, y, 1, 1.0});
            }
    };
    slab(0, 0);
    if (includeSecond) slab(-1, -1);
    return buildField(voxels, 4, false);
}

bool sameMesh(const arcmesh::Mesh& a, const arcmesh::Mesh& b)
{
    if (a.vertices.size() != b.vertices.size() || a.triangles != b.triangles) return false;
    for (std::size_t i = 0; i < a.vertices.size(); ++i) {
        if (a.vertices[i].position.x != b.vertices[i].position.x ||
            a.vertices[i].position.y != b.vertices[i].position.y ||
            a.vertices[i].position.z != b.vertices[i].position.z) return false;
    }
    return true;
}

} // namespace

int main()
{
    arcmesh::MarchingCubesOptions legacy;
    arcmesh::MarchingCubesOptions guarded;
    guarded.forbidSharedFaceDiagonals = true;
    arcmesh::MarchingCubesOptions candidate;
    candidate.conflictLocalTriangulation = true;
    arcmesh::MarchingCubesOptions candidateSplit;
    candidateSplit.conflictLocalTriangulation = true;
    candidateSplit.splitDiagonalEdgeFans = true;

    // 1. Chord fixture in all 48 cube orientations.
    {
        int orientFail = 0;
        int legacyBad = 0;
        const auto base = chordVoxels();
        std::array<int, 3> perm{0, 1, 2};
        int permCount = 0;
        do {
            ++permCount;
            for (int flipBits = 0; flipBits < 8; ++flipBits) {
                const std::array<bool, 3> flip{static_cast<bool>(flipBits & 1),
                                               static_cast<bool>(flipBits & 2),
                                               static_cast<bool>(flipBits & 4)};
                const auto field = buildField(transformVoxels(base, perm, flip), 4, false);
                const auto leg = run(field, legacy);
                const auto can = run(field, candidate);
                const bool ok = can.audit.nonManifoldEdges == 0 &&
                                can.mesh.vertices.size() == leg.mesh.vertices.size() &&
                                can.mesh.triangles.size() == leg.mesh.triangles.size() &&
                                can.audit.boundaryEdges == leg.audit.boundaryEdges &&
                                can.mesh.stats.degenerateTriangles == 0 &&
                                can.mesh.stats.sharedFaceFallbacks == 0 &&
                                can.audit.misorientedEdges <= leg.audit.misorientedEdges;
                if (!ok) {
                    ++orientFail;
                    std::cout << "  orient perm=" << perm[0] << perm[1] << perm[2]
                              << " flips=" << flipBits << " legacyNonman=" << leg.audit.nonManifoldEdges
                              << " candNonman=" << can.audit.nonManifoldEdges
                              << " legMis=" << leg.audit.misorientedEdges
                              << " candMis=" << can.audit.misorientedEdges
                              << " legBnd=" << leg.audit.boundaryEdges
                              << " candBnd=" << can.audit.boundaryEdges << "\n";
                }
                if (leg.audit.nonManifoldEdges > 0) ++legacyBad;
            }
        } while (std::next_permutation(perm.begin(), perm.end()));
        std::cout << "chord orientations=" << permCount * 8 << " legacyNonmanifoldOrientations=" << legacyBad << "\n";
        check(orientFail == 0, "1 chord all-48-orientations: candidate 0 nonmanifold, same V/F/boundary, no degen/fallback, misoriented<=legacy");
        check(legacyBad > 0, "1 chord: legacy reproduces the defect in at least one orientation");
    }

    // 2. Adjacent infeasible pair (both loops DP-infeasible, shared face).
    {
        const auto voxels = adjacentInfeasibleVoxels();
        const auto field = buildField(voxels, 4, false);
        const auto leg = run(field, legacy);
        const auto grd = run(field, guarded);
        const auto can = run(field, candidate);
        std::cout << "adjacentPair legacyNonman=" << leg.audit.nonManifoldEdges
                  << " guardedFallbacks=" << grd.mesh.stats.sharedFaceFallbacks
                  << " guardedInfeasible=" << grd.mesh.stats.diagonalInfeasibleLoops
                  << " candidate conflictLoops=" << can.mesh.stats.conflictLoops
                  << " resolved=" << can.mesh.stats.conflictResolvedLoops
                  << " clusters=" << can.mesh.stats.conflictClusters
                  << " maxCluster=" << can.mesh.stats.conflictMaxClusterLoops
                  << " sfDiagonals=" << can.mesh.stats.conflictSharedFaceDiagonals
                  << " changedTris=" << can.mesh.stats.conflictChangedTriangles
                  << " nonman=" << can.audit.nonManifoldEdges
                  << " misoriented leg/cand=" << leg.audit.misorientedEdges << "/" << can.audit.misorientedEdges << "\n";
        check(grd.mesh.stats.diagonalInfeasibleLoops == 2, "2 adjacent pair: guarded sees 2 infeasible loops");
        check(can.mesh.stats.conflictLoops == 2 && can.mesh.stats.conflictResolvedLoops == 2,
              "2 adjacent pair: both infeasible loops resolved jointly (no fan)");
        check(can.mesh.stats.sharedFaceFallbacks == 0 && can.audit.nonManifoldEdges == 0 &&
                  can.mesh.stats.degenerateTriangles == 0,
              "2 adjacent pair: 0 fallbacks, 0 non-manifold, 0 degenerate");
        check(can.mesh.vertices.size() == leg.mesh.vertices.size() &&
                  can.mesh.triangles.size() == leg.mesh.triangles.size() &&
                  can.audit.boundaryEdges == leg.audit.boundaryEdges,
              "2 adjacent pair: same V/F/boundary as legacy");
        check(can.mesh.stats.w61DeferredLoops == 2 && can.mesh.stats.w61StreamedPerfectLoops == 0,
              "2 adjacent pair: exactly the 2 conflict loops deferred, none streamed");
        // Axis permutations of the adjacent pair.
        int permFail = 0;
        std::array<int, 3> perm{0, 1, 2};
        do {
            const std::array<bool, 3> flip{false, false, false};
            const auto pfield = buildField(transformVoxels(voxels, perm, flip), 4, false);
            const auto pcan = run(pfield, candidate);
            if (!(pcan.mesh.stats.conflictResolvedLoops == 2 && pcan.audit.nonManifoldEdges == 0 &&
                  pcan.mesh.stats.sharedFaceFallbacks == 0)) {
                ++permFail;
                std::cout << "  pair perm=" << perm[0] << perm[1] << perm[2]
                          << " resolved=" << pcan.mesh.stats.conflictResolvedLoops
                          << " nonman=" << pcan.audit.nonManifoldEdges << "\n";
            }
        } while (std::next_permutation(perm.begin(), perm.end()));
        check(permFail == 0, "2 adjacent pair all-6-axis-permutations: resolved, 0 non-manifold");
    }

    // 3. Single infeasible loop.
    {
        const auto field = buildField(singleInfeasibleVoxels(), 4, false);
        const auto can = run(field, candidate);
        std::cout << "singleInfeasible conflictLoops=" << can.mesh.stats.conflictLoops
                  << " resolved=" << can.mesh.stats.conflictResolvedLoops
                  << " clusters=" << can.mesh.stats.conflictClusters
                  << " sf=" << can.mesh.stats.conflictSharedFaceDiagonals
                  << " fallbacks=" << can.mesh.stats.sharedFaceFallbacks
                  << " nonman=" << can.audit.nonManifoldEdges
                  << " F=" << can.mesh.triangles.size() << "\n";
        check(can.mesh.stats.conflictLoops == 1 && can.mesh.stats.conflictResolvedLoops == 1 &&
                  can.mesh.stats.sharedFaceFallbacks == 0 && can.audit.nonManifoldEdges == 0 &&
                  can.mesh.triangles.size() == 6,
              "3 single infeasible: resolved with SF diagonal(s), 6 triangles, 0 non-manifold");
    }

    // 4. Controls: slab, pinch (candidate and candidate+split), closed sphere,
    //    two separated spheres (gap preserved).
    {
        const auto slab = run(diagonalFanField(false), candidate);
        check(slab.mesh.vertices.size() == 4 && slab.mesh.triangles.size() == 2 &&
                  slab.audit.boundaryEdges == 4 && slab.audit.nonManifoldEdges == 0,
              "4 slab control: open quad unchanged");
        const auto pinchField = diagonalFanField(true);
        const auto pinch = run(pinchField, candidate);
        const auto [pinchEdge, pinchPinches] = edgeComponentsAndPinches(pinch.mesh);
        const auto pinchSplit = run(pinchField, candidateSplit);
        const auto [splitEdge, splitPinches] = edgeComponentsAndPinches(pinchSplit.mesh);
        std::cout << "pinch candidate vertexComp=" << pinch.audit.components
                  << " edgeComp=" << pinchEdge << " pinches=" << pinchPinches
                  << " split vertexComp=" << pinchSplit.audit.components
                  << " edgeComp=" << splitEdge << " pinches=" << splitPinches
                  << " splits=" << pinchSplit.mesh.stats.diagonalFanSplits << "\n";
        check(pinch.audit.components == 1 && pinchEdge == 2 && pinchPinches == 1 &&
                  pinch.audit.nonManifoldEdges == 0,
              "4 pinch control: candidate reports vertex=1 edge=2 pinches=1, edge-manifold");
        check(pinchSplit.audit.components == 2 && splitEdge == 2 && splitPinches == 0 &&
                  pinchSplit.mesh.stats.diagonalFanSplits == 1,
              "4 pinch control: candidate+split separates to 2 components, 0 pinches");
    }
    {
        arcmesh::SampleOptions so;
        so.voxelSize = 0.05;
        const auto sphere = arcmesh::sampleField(arcmesh::sphereField({0, 0, 0}, 0.9),
                                                 arcmesh::centeredWindow({0, 0, 0}, 48, 0.05), so);
        const auto leg = run(sphere, legacy);
        const auto can = run(sphere, candidate);
        const auto [edgeComp, pinches] = edgeComponentsAndPinches(can.mesh);
        std::cout << "sphere candidate boundary=" << can.audit.boundaryEdges
                  << " nonman=" << can.audit.nonManifoldEdges
                  << " mis leg/cand=" << leg.audit.misorientedEdges << "/" << can.audit.misorientedEdges
                  << " conflictLoops=" << can.mesh.stats.conflictLoops
                  << " windingLoops=" << can.mesh.stats.conflictWindingLoops
                  << " edgeComp=" << edgeComp << " pinches=" << pinches << "\n";
        check(can.audit.boundaryEdges == 0 && can.audit.nonManifoldEdges == 0 &&
                  can.audit.components == 1 && edgeComp == 1 &&
                  can.mesh.vertices.size() == leg.mesh.vertices.size() &&
                  can.mesh.triangles.size() == leg.mesh.triangles.size() &&
                  can.audit.misorientedEdges <= leg.audit.misorientedEdges,
              "4 sphere control: closed, 1 component both definitions, same V/F as legacy");
        check(can.mesh.stats.w61DeferredLoops == 0 &&
                  can.mesh.stats.w61StreamedPerfectLoops == can.mesh.stats.crossingLoops,
              "4 sphere control: every loop streamed (0 deferred on a smooth sphere)");
        auto twoSpheres = [](double x, double y, double z) {
            const double d1 = std::sqrt((x + 0.8) * (x + 0.8) + y * y + z * z) - 0.55;
            const double d2 = std::sqrt((x - 0.75) * (x - 0.75) + y * y + z * z) - 0.18;
            return d1 < d2 ? d1 : d2;
        };
        const auto two = arcmesh::sampleField(twoSpheres, arcmesh::centeredWindow({0, 0, 0}, 64, 0.05), so);
        const auto twoCan = run(two, candidate);
        const auto [twoEdge, twoPinches] = edgeComponentsAndPinches(twoCan.mesh);
        std::size_t gapVertices = 0;
        for (const auto& v : twoCan.mesh.vertices) {
            const double p = v.position.x;
            const double r = std::sqrt(v.position.y * v.position.y + v.position.z * v.position.z);
            if (p > -0.20 && p < 0.52 && r < 0.30) ++gapVertices;
        }
        std::cout << "twoSphere candidate vertexComp=" << twoCan.audit.components
                  << " edgeComp=" << twoEdge << " pinches=" << twoPinches
                  << " boundary=" << twoCan.audit.boundaryEdges
                  << " nonman=" << twoCan.audit.nonManifoldEdges
                  << " gapVertices=" << gapVertices << "\n";
        check(twoCan.audit.components == 2 && twoEdge == 2 && twoCan.audit.boundaryEdges == 0 &&
                  twoCan.audit.nonManifoldEdges == 0 && gapVertices == 0,
              "4 two-sphere gap control: exactly 2 separated closed pieces, no bridging");
    }

    // 5. Block-size and block-order invariance on the adjacent pair.
    {
        const auto voxels = adjacentInfeasibleVoxels();
        const auto ref = run(buildField(voxels, 4, false), candidate);
        const auto altSize = run(buildField(voxels, 3, false), candidate);
        const auto altOrder = run(buildField(voxels, 4, true), candidate);
        const auto altBoth = run(buildField(voxels, 8, true), candidate);
        const auto ref2 = run(buildField(voxels, 4, false), candidate);
        check(sameMesh(ref.mesh, ref2.mesh), "5 determinism: repeated candidate extraction identical");
        check(sameMesh(ref.mesh, altSize.mesh), "5 invariance: blockSize 3 identical");
        check(sameMesh(ref.mesh, altOrder.mesh), "5 invariance: reversed block order identical");
        check(sameMesh(ref.mesh, altBoth.mesh), "5 invariance: blockSize 8 + reversed order identical");
    }

    // 6. Fail-closed paths.
    {
        arcmesh::MarchingCubesOptions budget0;
        budget0.conflictLocalTriangulation = true;
        budget0.conflictSearchBudget = 0;
        const auto singleField = buildField(singleInfeasibleVoxels(), 4, false);
        bool threw = false;
        std::string what;
        try {
            (void)arcmesh::extractSurface(singleField, budget0);
        } catch (const std::runtime_error& error) {
            threw = true;
            what = error.what();
        }
        std::cout << "budget0 single: threw=" << threw << " what=" << what << "\n";
        check(threw && what.find("w61 lowmem conflict-local") != std::string::npos &&
                  what.find("cell (0,0,0)") != std::string::npos,
              "6 fail-closed: budget-0 on infeasible loop throws with cell telemetry");
        const auto pairField = buildField(adjacentInfeasibleVoxels(), 4, false);
        threw = false;
        try {
            (void)arcmesh::extractSurface(pairField, budget0);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, "6 fail-closed: budget-0 on adjacent infeasible pair throws");
        // Budget-0 with no conflict loops must succeed (search never needed).
        const auto chordField = buildField(chordVoxels(), 4, false);
        bool okBudget = true;
        try {
            const auto r = run(chordField, budget0);
            okBudget = r.audit.nonManifoldEdges == 0;
        } catch (...) {
            okBudget = false;
        }
        check(okBudget, "6 budget-0 on feasible-only field: succeeds, 0 non-manifold");
        // Mutually exclusive configuration is rejected.
        arcmesh::MarchingCubesOptions bad;
        bad.conflictLocalTriangulation = true;
        bad.strictNoSharedFaceDiagonals = true;
        bool invalid = false;
        try {
            (void)arcmesh::extractSurface(chordField, bad);
        } catch (const std::invalid_argument&) {
            invalid = true;
        }
        check(invalid, "6 config: candidate+strict rejected as invalid_argument");
    }

    std::cout << "checks=" << checks << " failures=" << failures << "\n";
    std::cout << (failures == 0 ? "ALL PASS\n" : "FAILURES\n");
    return failures == 0 ? 0 : 1;
}
