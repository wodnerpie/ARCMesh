// W55 combined-adapter dev tests (evaluation only, pre-freeze).
// Usage: w55_tests <workDirUnderBuild>   (all file writes stay under workDir)
// Exit 0 iff every check passes. Covers: disabled parity vs direct
// extraction, enabled equivalence to independent staged results (in-memory
// and PLY-roundtrip comparators), budget refusal before allocation,
// extraction fail-closed, invalid-config refusal, atomic output,
// permutation invariance, analytic sign on a smooth sphere, cavity /
// open-sheet / separated-piece preservation, determinism.
#include "w55_adapter.hpp"

#include "geometry/analytic_field.h"
#include "geometry/mesh_audit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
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

struct DSU {
    std::vector<int> p;
    explicit DSU(int n) : p(static_cast<std::size_t>(n)) { for (int i = 0; i < n; ++i) p[static_cast<std::size_t>(i)] = i; }
    int find(int x) { return p[static_cast<std::size_t>(x)] == x ? x : p[static_cast<std::size_t>(x)] = find(p[static_cast<std::size_t>(x)]); }
    void unite(int a, int b) { a = find(a); b = find(b); if (a != b) p[static_cast<std::size_t>(b)] = a; }
};

int edgeComponents(const arcmesh::Mesh& mesh)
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
    for (const auto& entry : edgeFaces)
        for (std::size_t i = 1; i < entry.second.size(); ++i) dsu.unite(entry.second[0], entry.second[i]);
    std::set<int> roots;
    for (int i = 0; i < f; ++i) roots.insert(dsu.find(i));
    return static_cast<int>(roots.size());
}

bool sameVertices(const arcmesh::Mesh& a, const arcmesh::Mesh& b)
{
    if (a.vertices.size() != b.vertices.size()) return false;
    for (std::size_t i = 0; i < a.vertices.size(); ++i) {
        if (a.vertices[i].position.x != b.vertices[i].position.x ||
            a.vertices[i].position.y != b.vertices[i].position.y ||
            a.vertices[i].position.z != b.vertices[i].position.z ||
            a.vertices[i].normal.x != b.vertices[i].normal.x ||
            a.vertices[i].normal.y != b.vertices[i].normal.y ||
            a.vertices[i].normal.z != b.vertices[i].normal.z ||
            a.vertices[i].confidence != b.vertices[i].confidence) return false;
    }
    return true;
}

std::set<std::array<std::uint32_t, 3>> unorientedSet(const arcmesh::Mesh& m)
{
    std::set<std::array<std::uint32_t, 3>> out;
    for (auto t : m.triangles) { std::sort(t.begin(), t.end()); out.insert(t); }
    return out;
}

// Independent staged comparator (in-memory): extract -> float view -> solve -> flip.
arcmesh::Mesh stagedInMemory(const arcmesh::Mesh& extracted, bool& ok)
{
    const w54::SolveResult s = w54::solveOrientation(w55::toFloatMesh(extracted));
    ok = s.ok;
    arcmesh::Mesh out = extracted;
    if (s.ok) {
        for (std::size_t f = 0; f < out.triangles.size(); ++f)
            if (s.flip[f]) std::swap(out.triangles[f][1], out.triangles[f][2]);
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
    for (const auto& voxel : voxels) {
        const std::array<std::int64_t, 3> key{floorDiv(voxel.x, 4), floorDiv(voxel.y, 4), floorDiv(voxel.z, 4)};
        auto [it, inserted] = blocks.try_emplace(key);
        if (inserted) {
            it->second.key = {key[0], key[1], key[2]};
            it->second.voxels.assign(64, arcmesh::FusionVoxel{});
        }
        const std::size_t index = static_cast<std::size_t>(
            (voxel.z - key[2] * 4) * 16 + (voxel.y - key[1] * 4) * 4 + (voxel.x - key[0] * 4));
        it->second.voxels[index].tsdf = static_cast<float>(voxel.v);
        it->second.voxels[index].weight = 1.0f;
    }
    for (auto& [key, block] : blocks) field.blocks.push_back(std::move(block));
    return field;
}

std::vector<VoxelValue> adjacentVoxels()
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

arcmesh::Mesh mobiusMesh()
{
    arcmesh::Mesh m;
    const int N = 20;
    const double PI = 3.14159265358979323846;
    for (int i = 0; i < N; ++i) {
        const double u = 2 * PI * i / N;
        const double cu = std::cos(u), su = std::sin(u), hu = u / 2;
        const double dx = std::cos(hu) * cu, dy = std::cos(hu) * su, dz = std::sin(hu);
        m.vertices.push_back({{cu - 0.3 * dx, su - 0.3 * dy, -0.3 * dz}, {dx, dy, dz}, 1.0f});
        m.vertices.push_back({{cu + 0.3 * dx, su + 0.3 * dy, 0.3 * dz}, {dx, dy, dz}, 1.0f});
    }
    auto A = [](int i) { return static_cast<std::uint32_t>(2 * i); };
    auto B = [](int i) { return static_cast<std::uint32_t>(2 * i + 1); };
    for (int i = 0; i < N - 1; ++i) {
        m.triangles.push_back({A(i), B(i), B(i + 1)});
        m.triangles.push_back({A(i), B(i + 1), A(i + 1)});
    }
    m.triangles.push_back({A(N - 1), B(N - 1), A(0)});
    m.triangles.push_back({A(N - 1), A(0), B(0)});
    return m;
}

arcmesh::Mesh octaMesh(bool scrambleFlips)
{
    arcmesh::Mesh m;
    const float dirs[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    for (auto& d : dirs) {
        m.vertices.push_back({{d[0], d[1], d[2]}, {d[0], d[1], d[2]}, 1.0f});
    }
    m.triangles = {{0,2,4},{2,1,4},{1,3,4},{3,0,4},{0,5,2},{2,5,1},{1,5,3},{3,5,0}};
    if (scrambleFlips) {
        // Deterministic scramble: flip faces 1, 4, 6 (indices 1<->2 swap).
        for (int f : {1, 4, 6}) std::swap(m.triangles[static_cast<std::size_t>(f)][1], m.triangles[static_cast<std::size_t>(f)][2]);
    }
    return m;
}

std::set<std::array<std::array<float, 3>, 3>> directedPosTriples(const arcmesh::Mesh& m)
{
    std::set<std::array<std::array<float, 3>, 3>> out;
    for (const auto& t : m.triangles) {
        // cyclically normalise to lexicographically smallest rotation by position
        std::array<std::array<float, 3>, 3> tri;
        for (int i = 0; i < 3; ++i) {
            const auto& p = m.vertices[t[static_cast<std::size_t>(i)]].position;
            tri[static_cast<std::size_t>(i)] = {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)};
        }
        int best = 0;
        for (int r = 1; r < 3; ++r) {
            if (tri[static_cast<std::size_t>(r)] < tri[static_cast<std::size_t>(best)]) best = r;
        }
        std::array<std::array<float, 3>, 3> canon = {tri[best], tri[(best + 1) % 3], tri[(best + 2) % 3]};
        out.insert(canon);
    }
    return out;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: w55_tests <workDir>\n";
        return 2;
    }
    const std::filesystem::path workDir = argv[1];
    std::filesystem::create_directories(workDir);

    arcmesh::MarchingCubesOptions candidate;
    candidate.conflictLocalTriangulation = true;

    // Fields.
    arcmesh::SampleOptions so;
    so.voxelSize = 0.055;
    const auto sphereField = arcmesh::sampleField(arcmesh::sphereField({0.1, -0.05, 0.02}, 0.82),
                                                  arcmesh::centeredWindow({0.1, -0.05, 0.02}, 54, 0.055), so);
    const auto pairField = buildField(adjacentVoxels());

    w55::Options disOpt;
    disOpt.extract = candidate;
    disOpt.orientEnabled = false;
    w55::Options enOpt;
    enOpt.extract = candidate;
    enOpt.orientEnabled = true;
    enOpt.orientExtraBytesBudget = 1ULL << 30;

    // 1. Disabled parity: combined-disabled == direct candidate extraction.
    {
        check(w55::combine(sphereField, disOpt).code == w55::kFailExtraction ||
                  w55::combine(sphereField, disOpt).code == w55::kOkDisabled,
              "1 disabled code is canonical (succeeded => W55_OK_DISABLED)");
        const auto direct = arcmesh::extractSurface(sphereField, candidate);
        const w55::Result dis = w55::combine(sphereField, disOpt);
        check(dis.ok && dis.code == w55::kOkDisabled && !dis.oriented, "1 disabled sphere ok/W55_OK_DISABLED/not oriented");
        check(sameVertices(direct, dis.mesh) && direct.triangles == dis.mesh.triangles,
              "1 disabled parity: vertices+triangles identical to direct extraction (sphere)");
        const auto directPair = arcmesh::extractSurface(pairField, candidate);
        const w55::Result disPair = w55::combine(pairField, disOpt);
        check(disPair.ok && sameVertices(directPair, disPair.mesh) && directPair.triangles == disPair.mesh.triangles,
              "1 disabled parity: identical on adjacent-conflict field");
        const auto directAudit = arcmesh::auditMesh(dis.mesh);
        check(directAudit.nonManifoldEdges == 0, "1 disabled sphere extraction itself is manifold");
    }

    // 2. Enabled equivalence to independent staged results (in-memory + PLY).
    {
        const auto extracted = arcmesh::extractSurface(sphereField, candidate);
        const w55::Result comb = w55::combine(sphereField, enOpt);
        bool stagedOk = false;
        const arcmesh::Mesh staged = stagedInMemory(extracted, stagedOk);
        check(comb.ok && comb.code == w55::kOk && comb.oriented, "2 enabled sphere ok/W55_OK/oriented");
        check(stagedOk && staged.triangles == comb.mesh.triangles,
              "2 enabled == staged in-memory (sphere, directed triangles identical)");
        check(sameVertices(extracted, comb.mesh), "2 vertex attributes unchanged across orientation");
        check(unorientedSet(extracted) == unorientedSet(comb.mesh), "2 unoriented face multiset unchanged (sphere)");

        // PLY-roundtrip staged comparator (harness writes only under workDir).
        const auto stagedPlyPath = workDir / "sphere_extracted.ply";
        std::string err;
        const bool wrote = w55::writeMeshAtomic(stagedPlyPath, extracted, err);
        bool plyEqual = false;
        if (wrote) {
            const auto read = arcmesh::readPly(stagedPlyPath);
            bool ok2 = false;
            const arcmesh::Mesh stagedPly = stagedInMemory(read.mesh, ok2);
            plyEqual = ok2 && stagedPly.triangles == comb.mesh.triangles;
        }
        check(plyEqual, "2 enabled == staged PLY-roundtrip comparator (sphere)");

        // Adjacent pair: enabled fixes misorientation, staged-equal.
        const auto extractedPair = arcmesh::extractSurface(pairField, candidate);
        const w55::Result combPair = w55::combine(pairField, enOpt);
        bool okPair = false;
        const arcmesh::Mesh stagedPair = stagedInMemory(extractedPair, okPair);
        const auto auditPair = arcmesh::auditMesh(combPair.mesh);
        check(combPair.ok && okPair && stagedPair.triangles == combPair.mesh.triangles,
              "2 enabled == staged on adjacent-conflict field");
        check(auditPair.nonManifoldEdges == 0 && auditPair.misorientedEdges == 0,
              "2 adjacent pair: 0 non-manifold + 0 misoriented after orientation");
        check(combPair.mesh.stats.conflictResolvedLoops == 2,
              "2 adjacent pair: candidate resolved both conflict loops before orientation");
    }

    // 3. Analytic sign on smooth sphere (independent gradient = centroid-centre).
    {
        const w55::Result comb = w55::combine(sphereField, enOpt);
        bool allPos = comb.ok;
        if (comb.ok) {
            for (const auto& t : comb.mesh.triangles) {
                const auto& pa = comb.mesh.vertices[t[0]].position;
                const auto& pb = comb.mesh.vertices[t[1]].position;
                const auto& pc = comb.mesh.vertices[t[2]].position;
                const double ux = pb.x - pa.x, uy = pb.y - pa.y, uz = pb.z - pa.z;
                const double vx = pc.x - pa.x, vy = pc.y - pa.y, vz = pc.z - pa.z;
                const double gx = uy * vz - uz * vy, gy = uz * vx - ux * vz, gz = ux * vy - uy * vx;
                const double cx = (pa.x + pb.x + pc.x) / 3.0 - 0.1;
                const double cy = (pa.y + pb.y + pc.y) / 3.0 + 0.05;
                const double cz = (pa.z + pb.z + pc.z) / 3.0 - 0.02;
                if (!(gx * cx + gy * cy + gz * cz > 0.0)) { allPos = false; break; }
            }
        }
        check(allPos, "3 analytic sign: every sphere face agrees with radial gradient");
    }

    // 4. Cavity / open sheet / small piece preservation through combined path.
    {
        auto shell = [](double x, double y, double z) {
            const double dx = x - 0.05, dy = y + 0.02, dz = z - 0.03;
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            return std::max(r - 0.88, 0.42 - r);
        };
        arcmesh::SampleOptions s4;
        s4.voxelSize = 0.045;
        const auto cavityField = arcmesh::sampleField(shell, arcmesh::centeredWindow({0.05, -0.02, 0.03}, 58, 0.045), s4);
        const auto extracted = arcmesh::extractSurface(cavityField, candidate);
        const w55::Result comb = w55::combine(cavityField, enOpt);
        const auto aBefore = arcmesh::auditMesh(extracted);
        const auto aAfter = arcmesh::auditMesh(comb.mesh);
        check(comb.ok && aAfter.components == 2 && aAfter.boundaryEdges == 0 &&
                  aAfter.nonManifoldEdges == 0 && aAfter.misorientedEdges == 0,
              "4 cavity: 2 closed components, 0 boundary/nonmanifold/misoriented after orientation");
        check(aBefore.components == aAfter.components && edgeComponents(extracted) == edgeComponents(comb.mesh),
              "4 cavity: vertex/edge components preserved across orientation");
        // Inner surface must wind inward (analytic): face centroid radius <0.65 => dot with radial < 0.
        bool cavitySign = comb.ok;
        for (const auto& t : comb.mesh.triangles) {
            const auto& pa = comb.mesh.vertices[t[0]].position;
            const auto& pb = comb.mesh.vertices[t[1]].position;
            const auto& pc = comb.mesh.vertices[t[2]].position;
            const double ux = pb.x - pa.x, uy = pb.y - pa.y, uz = pb.z - pa.z;
            const double vx = pc.x - pa.x, vy = pc.y - pa.y, vz = pc.z - pa.z;
            const double gx = uy * vz - uz * vy, gy = uz * vx - ux * vz, gz = ux * vy - uy * vx;
            const double cx = (pa.x + pb.x + pc.x) / 3.0 - 0.05;
            const double cy = (pa.y + pb.y + pc.y) / 3.0 + 0.02;
            const double cz = (pa.z + pb.z + pc.z) / 3.0 - 0.03;
            const double rad = std::sqrt(cx * cx + cy * cy + cz * cz);
            const double dot = gx * cx + gy * cy + gz * cz;
            if (rad > 0.65 ? !(dot > 0.0) : !(dot < 0.0)) { cavitySign = false; break; }
        }
        check(cavitySign, "4 cavity analytic sign: outer outward, inner inward");

        auto sheet = [](double x, double y, double z) { return z - 0.3 * (x * x + y * y); };
        auto known = [](double x, double y, double) { return std::abs(x) <= 0.62 && std::abs(y) <= 0.62; };
        arcmesh::SampleOptions s5;
        s5.voxelSize = 0.05;
        const auto sheetField = arcmesh::sampleField(sheet, arcmesh::centeredWindow({0, 0, 0}, 48, 0.05), s5, known);
        const auto sheetExtracted = arcmesh::extractSurface(sheetField, candidate);
        const w55::Result sheetComb = w55::combine(sheetField, enOpt);
        const auto sb = arcmesh::auditMesh(sheetExtracted);
        const auto sa = arcmesh::auditMesh(sheetComb.mesh);
        std::set<std::array<std::uint32_t, 2>> bSet(sb.boundaryEdgeList.begin(), sb.boundaryEdgeList.end());
        std::set<std::array<std::uint32_t, 2>> aSet(sa.boundaryEdgeList.begin(), sa.boundaryEdgeList.end());
        check(sheetComb.ok && sb.boundaryEdges > 0 && sa.boundaryEdges == sb.boundaryEdges && bSet == aSet &&
                  sa.misorientedEdges == 0 && sa.nonManifoldEdges == 0,
              "4 open sheet: exact boundary-edge set preserved, 0 misoriented/non-manifold");

        auto two = [](double x, double y, double z) {
            const double d1 = std::sqrt((x + 0.55) * (x + 0.55) + y * y + z * z) - 0.58;
            const double dx = x - 0.72, dy = y - 0.28, dz = z - 0.05;
            const double d2 = std::sqrt(dx * dx + dy * dy + dz * dz) - 0.13;
            return d1 < d2 ? d1 : d2;
        };
        arcmesh::SampleOptions s6;
        s6.voxelSize = 0.042;
        const auto twoField = arcmesh::sampleField(two, arcmesh::centeredWindow({0.05, 0.1, 0.0}, 66, 0.042), s6);
        const w55::Result twoComb = w55::combine(twoField, enOpt);
        const auto ta = arcmesh::auditMesh(twoComb.mesh);
        check(twoComb.ok && ta.components == 2 && edgeComponents(twoComb.mesh) == 2 &&
                  ta.boundaryEdges == 0 && ta.misorientedEdges == 0,
              "4 separated small piece: exactly 2 components (no bridging), closed, 0 misoriented");
    }

    // 5. Budget refusal happens before the solver (tiny budget on a real mesh).
    {
        const auto extracted = arcmesh::extractSurface(sphereField, candidate);
        const w55::Result refused = w55::orientInMemory(extracted, 1);
        check(!refused.ok && refused.code == w55::kFailBudget && refused.mesh.triangles.empty(),
              "5 tiny orient budget refused pre-solve with W55_FAIL_BUDGET_BEFORE_ALLOC, empty mesh");
        const auto upper = w55::orientExtraUpperBound(1000);
        check(upper && *upper == 286000, "5 upper-bound formula: 286 bytes/face at F=1000");
        check(!w55::orientExtraUpperBound(std::numeric_limits<std::size_t>::max()),
              "5 upper bound overflows safely to refusal (nullopt)");
    }

    // 6. Extraction fail-closed + invalid config (canonical codes, empty mesh).
    {
        w55::Options b0 = enOpt;
        b0.extract.conflictSearchBudget = 0;
        const w55::Result r0 = w55::combine(pairField, b0);
        check(!r0.ok && r0.code == w55::kFailExtraction && r0.mesh.triangles.empty(),
              "6 extraction budget-0 on conflict field fails closed W55_FAIL_EXTRACTION");
        w55::Options bad = enOpt;
        bad.extract.conflictLocalTriangulation = false;
        const w55::Result rb = w55::combine(sphereField, bad);
        check(!rb.ok && rb.code == w55::kFailInvalidConfig, "6 orient+legacy extraction refused W55_FAIL_INVALID_CONFIG");
        const w55::Result mob = w55::orientInMemory(mobiusMesh(), 1ULL << 30);
        check(!mob.ok && mob.code == w55::kFailOrientationNonorientable && mob.mesh.triangles.empty(),
              "6 Mobius fails closed W55_FAIL_ORIENTATION_NONORIENTABLE_CONFLICT");
    }

    // 7. Atomic output: sentinel survives failure; success replaces atomically.
    {
        const auto dest = workDir / "atomic_sentinel.ply";
        {
            std::ofstream os(dest, std::ios::binary);
            os << "SENTINEL-BYTES";
        }
        const w55::Result mob = w55::orientInMemory(mobiusMesh(), 1ULL << 30);
        std::string err;
        bool wroteOnFailure = false;
        if (mob.ok) wroteOnFailure = w55::writeMeshAtomic(dest, mob.mesh, err);
        std::string after;
        {
            std::ifstream is(dest, std::ios::binary);
            after.assign(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>());
        } // closed before the atomic replace below (an open handle blocks MoveFileEx)
        check(!wroteOnFailure && after == "SENTINEL-BYTES",
              "7 failed orientation never touches destination (sentinel intact)");
        const w55::Result comb = w55::combine(sphereField, enOpt);
        const bool okWrite = comb.ok && w55::writeMeshAtomic(dest, comb.mesh, err);
        bool replacedOk = false;
        if (okWrite) {
            const auto read = arcmesh::readPly(dest);
            const auto audit = arcmesh::auditMesh(read.mesh);
            replacedOk = audit.misorientedEdges == 0 && read.mesh.triangles.size() == comb.mesh.triangles.size();
        }
        check(replacedOk, "7 successful atomic write replaces sentinel with clean oriented PLY");
    }

    // 8. Permutation invariance at the orientation seam (octahedron).
    {
        const arcmesh::Mesh base = octaMesh(true);
        const w55::Result r1 = w55::orientInMemory(base, 1ULL << 30);
        // Permute vertices (reverse order) and face order (reverse), remapping indices.
        arcmesh::Mesh perm;
        const int V = static_cast<int>(base.vertices.size());
        for (int i = V - 1; i >= 0; --i) perm.vertices.push_back(base.vertices[static_cast<std::size_t>(i)]);
        for (int fi = static_cast<int>(base.triangles.size()) - 1; fi >= 0; --fi) {
            auto t = base.triangles[static_cast<std::size_t>(fi)];
            for (auto& idx : t) idx = static_cast<std::uint32_t>(V - 1 - static_cast<int>(idx));
            perm.triangles.push_back(t);
        }
        const w55::Result r2 = w55::orientInMemory(perm, 1ULL << 30);
        check(r1.ok && r2.ok && directedPosTriples(r1.mesh) == directedPosTriples(r2.mesh),
              "8 permutation invariance: identical directed orientation map under vertex/face permutation");
        const arcmesh::Mesh clean = octaMesh(false);
        check(r1.ok && directedPosTriples(r1.mesh) == directedPosTriples(clean),
              "8 scrambled octahedron restored to outward template");
    }

    // 9. Determinism of the combined path.
    {
        const w55::Result a = w55::combine(sphereField, enOpt);
        const w55::Result b = w55::combine(sphereField, enOpt);
        check(a.ok && b.ok && a.mesh.triangles == b.mesh.triangles && sameVertices(a.mesh, b.mesh),
              "9 determinism: repeated combined extraction+orientation identical");
    }

    std::cout << "checks=" << checks << " failures=" << failures << "\n";
    std::cout << (failures == 0 ? "ALL PASS\n" : "FAILURES\n");
    return failures == 0 ? 0 : 1;
}
