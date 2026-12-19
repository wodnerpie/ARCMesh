// W56 hardened-adapter dev tests (evaluation only, pre-freeze).
// Usage: w56_tests <workDirUnderBuild>  (all file writes stay under workDir)
// Exit 0 iff every check passes. Covers: block precondition (sorted /
// duplicate / invalid), serialized-precision geometry gate (exact hit,
// float-only collapse, collinear, sliver-nonzero, nonfinite, uncertified,
// random differential vs long double), C++ finite-difference gradient
// audit (Y-axis torus regression), positive shuffled-then-sorted
// permutation, flip mechanism (scrambled octahedron + scrambled
// field-derived sphere), cavity/gap/sheet/small-piece preservation,
// atomic sentinel behaviour, retained W55 refusals, determinism.
#include "w56_adapter.hpp"

#include "geometry/analytic_field.h"
#include "geometry/mesh_audit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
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
bool contains(const std::string& s, const std::string& needle) { return s.find(needle) != std::string::npos; }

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

std::int64_t floorDiv(std::int64_t value, std::int64_t divisor)
{
    std::int64_t q = value / divisor;
    if ((value % divisor != 0) && ((value < 0) != (divisor < 0))) --q;
    return q;
}

struct VoxelValue { std::int64_t x, y, z; double v; };

arcmesh::FusionResult buildField(const std::vector<VoxelValue>& voxels, int blockSize)
{
    arcmesh::FusionResult field;
    field.voxelSize = 1.0;
    field.blockSize = static_cast<std::uint32_t>(blockSize);
    field.truncation = 3.0;
    std::map<std::array<std::int64_t, 3>, arcmesh::FusionBlock> blocks;
    const std::int64_t b = blockSize;
    for (const auto& voxel : voxels) {
        const std::array<std::int64_t, 3> key{floorDiv(voxel.x, b), floorDiv(voxel.y, b), floorDiv(voxel.z, b)};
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
        for (int i = 0; i < 3; ++i)
            dst[perm[static_cast<std::size_t>(i)]] = flip[static_cast<std::size_t>(i)] ? maxAxis[i] - src[i] : src[i];
        out.push_back({dst[0], dst[1], dst[2], v.v});
    }
    return out;
}

std::vector<VoxelValue> adjacentVoxels()
{
    return {
        {0,0,0,1.4777194847734136},{0,0,1,-1.1085268928267542},
        {0,1,0,-1.238831655217267},{0,1,1,-1.3881434650124307},
        {1,0,0,-0.6731226289419825},{1,0,1,1.3837750688784998},
        {1,1,0,0.6498807813298736},{1,1,1,-1.4434618250757174},
        {2,0,0,0.836152279707909},{2,0,1,-0.9792525998701621},
        {2,1,0,-0.06415935254932915},{2,1,1,-0.542148126319999}};
}

arcmesh::FusionResult exactHitField()
{
    // Single inside corner with TSDF exactly 0: its three crossing edges all
    // land exactly on the corner sample (t=0), forming one loop of three
    // coincident vertices -> one exactly-zero-area triangle.
    return buildField({{0,0,0,0.0},{1,0,0,1.0},{0,1,0,1.0},{0,0,1,1.0},
                       {1,1,0,1.0},{1,0,1,1.0},{0,1,1,1.0},{1,1,1,1.0}}, 4);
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

arcmesh::Mesh octaMesh(bool scramble, bool zeroNormals)
{
    arcmesh::Mesh m;
    const float dirs[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    for (auto& d : dirs) {
        const arcmesh::Vec3 n = zeroNormals ? arcmesh::Vec3{0, 0, 0} : arcmesh::Vec3{d[0], d[1], d[2]};
        m.vertices.push_back({{d[0], d[1], d[2]}, n, 1.0f});
    }
    m.triangles = {{0,2,4},{2,1,4},{1,3,4},{3,0,4},{0,5,2},{2,5,1},{1,5,3},{3,5,0}};
    if (scramble) for (int f : {1, 4, 6}) std::swap(m.triangles[static_cast<std::size_t>(f)][1], m.triangles[static_cast<std::size_t>(f)][2]);
    return m;
}

std::set<std::array<std::array<float, 3>, 3>> directedPosTriples(const arcmesh::Mesh& m)
{
    std::set<std::array<std::array<float, 3>, 3>> out;
    for (const auto& t : m.triangles) {
        std::array<std::array<float, 3>, 3> tri;
        for (int i = 0; i < 3; ++i) {
            const auto& p = m.vertices[t[static_cast<std::size_t>(i)]].position;
            tri[static_cast<std::size_t>(i)] = {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)};
        }
        int best = 0;
        for (int r = 1; r < 3; ++r) if (tri[static_cast<std::size_t>(r)] < tri[static_cast<std::size_t>(best)]) best = r;
        out.insert({tri[best], tri[(best + 1) % 3], tri[(best + 2) % 3]});
    }
    return out;
}

// Closed-form gradients (mirror w56_audit.py) for the FD audit.
arcmesh::Vec3 sphereGrad(const arcmesh::Vec3& c, const arcmesh::Vec3& p)
{
    return {p.x - c.x, p.y - c.y, p.z - c.z};
}
arcmesh::Vec3 torusYGrad(const arcmesh::Vec3& c, double R, const arcmesh::Vec3& p)
{
    const double dx = p.x - c.x, dz = p.z - c.z;
    const double rho = std::sqrt(dx * dx + dz * dz);
    const arcmesh::Vec3 ring{c.x + R * dx / rho, c.y, c.z + R * dz / rho};
    return {p.x - ring.x, p.y - ring.y, p.z - ring.z};
}
arcmesh::Vec3 torusZGradWrong(const arcmesh::Vec3& c, double R, const arcmesh::Vec3& p)
{
    const double u = std::atan2(p.y - c.y, p.x - c.x);
    const arcmesh::Vec3 cc{c.x + R * std::cos(u), c.y + R * std::sin(u), c.z};
    return {p.x - cc.x, p.y - cc.y, p.z - cc.z};
}
double cosine3(const arcmesh::Vec3& a, const arcmesh::Vec3& b)
{
    const double na = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    const double nb = std::sqrt(b.x * b.x + b.y * b.y + b.z * b.z);
    if (na == 0.0 || nb == 0.0) return 0.0;
    return (a.x * b.x + a.y * b.y + a.z * b.z) / (na * nb);
}
arcmesh::Vec3 fdGrad(const arcmesh::FieldFunction& f, const arcmesh::Vec3& p)
{
    const double h = 1e-6;
    auto at = [&](double x, double y, double z) { return f(x, y, z); };
    return {(at(p.x + h, p.y, p.z) - at(p.x - h, p.y, p.z)) / (2 * h),
            (at(p.x, p.y + h, p.z) - at(p.x, p.y - h, p.z)) / (2 * h),
            (at(p.x, p.y, p.z + h) - at(p.x, p.y, p.z - h)) / (2 * h)};
}

w56::Options enabledOpts()
{
    w56::Options o;
    o.extract.conflictLocalTriangulation = true;
    o.orientEnabled = true;
    o.orientExtraBytesBudget = 1ULL << 30;
    return o;
}
w56::Options disabledOpts()
{
    w56::Options o;
    o.extract.conflictLocalTriangulation = true;
    o.orientEnabled = false;
    return o;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) { std::cerr << "usage: w56_tests <workDir>\n"; return 2; }
    const std::filesystem::path workDir = argv[1];
    std::filesystem::create_directories(workDir);

    arcmesh::SampleOptions so;
    so.voxelSize = 0.051;
    const auto sphereField = arcmesh::sampleField(arcmesh::sphereField({0.23, -0.11, 0.07}, 0.74),
                                                  arcmesh::centeredWindow({0.23, -0.11, 0.07}, 56, 0.051), so);

    // 0. Finite-difference gradient audit (production <-> audit formulas).
    {
        const arcmesh::Vec3 c{0.09, 0.13, -0.06};
        const auto tf = arcmesh::torusField(c, 0.52, 0.21);
        double worstY = 1.0;
        int zAgree = 0, nPts = 0;
        for (double th : {0.0, 0.7, 2.1, 4.0, 5.5}) {
            for (double ph : {0.0, 1.2, 3.5, 5.0}) {
                const double rad = 0.52 + 0.30 * std::cos(ph);
                const arcmesh::Vec3 p{c.x + rad * std::cos(th), c.y + 0.30 * std::sin(ph),
                                      c.z + rad * std::sin(th)};
                const arcmesh::Vec3 fd = fdGrad(tf, p);
                worstY = std::min(worstY, cosine3(torusYGrad(c, 0.52, p), fd));
                if (cosine3(torusZGradWrong(c, 0.52, p), fd) > 1 - 1e-7) ++zAgree;
                ++nPts;
            }
        }
        check(worstY > 1 - 1e-7, "0 FD audit: Y-axis torus gradient == FD of production torusField");
        check(zAgree < nPts / 2, "0 FD audit: Z-axis torus formula (W55 auditor bug) disagrees with FD");
        const auto sf = arcmesh::sphereField({0.23, -0.11, 0.07}, 0.74);
        const arcmesh::Vec3 sp{0.23 + 0.87, -0.11 + 0.2, 0.07 - 0.3};
        check(cosine3(sphereGrad({0.23, -0.11, 0.07}, sp), fdGrad(sf, sp)) > 1 - 1e-9,
              "0 FD audit: sphere gradient == FD of production sphereField");
        const auto bf = arcmesh::boxField({0, 0, 0}, {0.5, 0.42, 0.38});
        const arcmesh::Vec3 bp{0.8, 0.62, 0.58};
        const arcmesh::Vec3 bg{0.3, 0.2, 0.2};
        check(cosine3(bg, fdGrad(bf, bp)) > 1 - 1e-7,
              "0 FD audit: box corner gradient == FD of production boxField");
    }

    // 1. Block precondition: sorted unique validated BEFORE lookup.
    {
        check(w56::validateBlocks(sphereField).ok, "1 valid sorted field passes block validation");
        auto reversed = sphereField;
        std::reverse(reversed.blocks.begin(), reversed.blocks.end());
        const auto vr = w56::validateBlocks(reversed);
        check(!vr.ok && vr.code == w56::kFailBlocksUnsorted && vr.badIndex == 1 &&
                  contains(vr.message, "not >"),
              "1 reversed blocks refused W56_FAIL_BLOCKS_UNSORTED at index 1 with both keys");
        const w56::Result cr = w56::combine(reversed, disabledOpts());
        check(!cr.ok && cr.code == w56::kFailBlocksUnsorted && cr.mesh.triangles.empty(),
              "1 combine() refuses unsorted field before extraction (disabled arm too)");
        auto dup = sphereField;
        dup.blocks.insert(dup.blocks.begin() + 1, dup.blocks[0]);
        const auto vd = w56::validateBlocks(dup);
        check(!vd.ok && vd.code == w56::kFailBlocksDuplicate && vd.badIndex == 1,
              "1 duplicated block key refused W56_FAIL_BLOCKS_DUPLICATE at index 1");
        auto shortVox = sphereField;
        shortVox.blocks[0].voxels.pop_back();
        const auto vs = w56::validateBlocks(shortVox);
        check(!vs.ok && vs.code == w56::kFailBlocksInvalid && vs.badIndex == 0,
              "1 truncated voxel vector refused W56_FAIL_BLOCKS_INVALID (no unchecked indexing)");
        auto zeroBs = sphereField;
        zeroBs.blockSize = 0;
        check(w56::validateBlocks(zeroBs).code == w56::kFailBlocksInvalid,
              "1 blockSize 0 refused W56_FAIL_BLOCKS_INVALID");
        auto badVox = sphereField;
        badVox.voxelSize = -1.0;
        check(w56::validateBlocks(badVox).code == w56::kFailBlocksInvalid,
              "1 negative voxelSize refused W56_FAIL_BLOCKS_INVALID");
    }

    // 2. Serialized-precision geometry gate.
    {
        const w56::Result good = w56::combine(sphereField, enabledOpts());
        check(good.ok && good.geometry.ok && good.geometry.zeroAreaFaces == 0,
              "2 valid sphere passes serialized geometry gate");

        // W55 q2 regression: known float32 collapse must refuse in both arms.
        arcmesh::SampleOptions sq;
        sq.voxelSize = 0.048;
        const auto q2 = arcmesh::sampleField(arcmesh::torusField({-0.05, 0.08, 0.0}, 0.58, 0.23),
                                             arcmesh::centeredWindow({-0.05, 0.08, 0.0}, 62, 0.048), sq);
        const w56::Result q2c = w56::combine(q2, enabledOpts());
        check(!q2c.ok && q2c.code == w56::kFailGeometryZeroArea &&
                  q2c.geometry.zeroAreaFaces == 8 && q2c.geometry.duplicatePositionGroups == 2 &&
                  q2c.geometry.duplicateExtraVertices == 4 &&
                  contains(q2c.message, "coincident-float32-vertices"),
              "2 W55 q2 torus refused ZERO_AREA (8 faces, 2 dup groups, coincident kind)");
        const w56::Result q2d = w56::combine(q2, disabledOpts());
        check(!q2d.ok && q2d.code == w56::kFailGeometryZeroArea,
              "2 W55 q2 torus disabled arm also refused (no degenerate publication)");

        // Float-only collapse: distinct doubles, identical float32.
        arcmesh::Mesh fm;
        const double e = 1.0 + std::ldexp(1.0, -30);
        fm.vertices = {{{1.0, 0, 0}, {0, 0, 1}, 1.0f},
                       {{e, 0, 0}, {0, 0, 1}, 1.0f},
                       {{2.0, 1.0, 0}, {0, 0, 1}, 1.0f},
                       {{1.0, 1.0, 1.0}, {0, 0, 1}, 1.0f}};
        fm.triangles = {{0, 1, 2}, {0, 2, 3}, {1, 2, 3}};
        check(fm.vertices[0].position.x != fm.vertices[1].position.x &&
                  static_cast<float>(fm.vertices[0].position.x) == static_cast<float>(fm.vertices[1].position.x),
              "2 float-only fixture: doubles distinct, float32 identical");
        const auto gf = w56::validateGeometrySerialized(fm);
        check(!gf.ok && gf.code == w56::kFailGeometryZeroArea && gf.zeroAreaFaces == 1 &&
                  contains(gf.message, "coincident-float32-vertices"),
              "2 float-only collapse refused ZERO_AREA coincident");

        // Exactly collinear distinct float vertices.
        arcmesh::Mesh cm;
        cm.vertices = {{{0, 0, 0}, {0, 0, 1}, 1.0f}, {{1, 0, 0}, {0, 0, 1}, 1.0f},
                       {{2, 0, 0}, {0, 0, 1}, 1.0f}, {{0, 1, 0}, {0, 0, 1}, 1.0f}};
        cm.triangles = {{0, 1, 2}, {0, 1, 3}};
        const auto gc = w56::validateGeometrySerialized(cm);
        check(!gc.ok && gc.code == w56::kFailGeometryZeroArea &&
                  contains(gc.message, "exactly-collinear"),
              "2 collinear distinct floats refused ZERO_AREA collinear (no epsilon)");

        // Slivers with exactly-nonzero float32 area PASS (no epsilon floor).
        arcmesh::Mesh sm;
        sm.vertices = {{{0, 0, 0}, {0, 0, 1}, 1.0f},
                       {{2, 0, 0}, {0, 0, 1}, 1.0f},
                       {{1.0, std::ldexp(1.0, -40), 0}, {0, 0, 1}, 1.0f}};
        sm.triangles = {{0, 1, 2}};
        check(w56::validateGeometrySerialized(sm).ok,
              "2 sliver with exact nonzero float32 area passes (2^-39 cross)");
        arcmesh::Mesh sm2 = sm;
        sm2.vertices[2].position.y = 1e-320; // double subnormal -> float32 zero -> collinear
        check(w56::validateGeometrySerialized(sm2).code == w56::kFailGeometryZeroArea,
              "2 double-subnormal height collapsing to float32 zero refused ZERO_AREA");

        // Non-finite / overflow.
        arcmesh::Mesh nm = octaMesh(false, false);
        nm.vertices[0].position.x = std::numeric_limits<double>::quiet_NaN();
        check(w56::validateGeometrySerialized(nm).code == w56::kFailGeometryNonfinite,
              "2 NaN position refused GEOMETRY_NONFINITE");
        arcmesh::Mesh om = octaMesh(false, false);
        om.vertices[0].position.x = 1e300;
        check(w56::validateGeometrySerialized(om).code == w56::kFailGeometryNonfinite,
              "2 float32-overflowing position refused GEOMETRY_NONFINITE");

        // Extreme exponents still certify exactly (multi-precision integers):
        // cross = 1e60 - 1e-60 != 0 in float32 arithmetic, so the gate passes
        // that face on exact grounds (a 64-bit certificate would have to guess).
        arcmesh::Mesh um;
        um.vertices = {{{0, 0, 0}, {0, 0, 1}, 1.0f},
                       {{1e30, 1e-30, 0}, {0, 0, 1}, 1.0f},
                       {{1e-30, 1e30, 0}, {0, 0, 1}, 1.0f}};
        um.triangles = {{0, 1, 2}};
        check(w56::validateGeometrySerialized(um).ok,
              "2 extreme-exponent triangle certified exactly nonzero (no epsilon guess)");

        // Differential test: certified verdict vs independent long-double cross.
        std::uint64_t lcg = 0x9E3779B97F4A7C15ULL;
        auto rnd = [&]() {
            lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
            double v = static_cast<double>((lcg >> 33) & 0xFFFFFFu) / 16777216.0 * 4.0 - 2.0;
            if (v >= -0.25 && v <= 0.25) v += (v >= 0.0 ? 0.25 : -0.25); // stay out of subnormal range
            return v;
        };
        int mismatches = 0, uncertified = 0;
        for (int iter = 0; iter < 2000; ++iter) {
            arcmesh::Mesh rm;
            for (int vi = 0; vi < 3; ++vi)
                rm.vertices.push_back({{rnd(), rnd(), rnd()}, {0, 0, 1}, 1.0f});
            rm.triangles = {{0, 1, 2}};
            // Independently convert to float32 then long-double cross.
            float fp[3][3];
            for (int vi = 0; vi < 3; ++vi) {
                fp[vi][0] = static_cast<float>(rm.vertices[static_cast<std::size_t>(vi)].position.x);
                fp[vi][1] = static_cast<float>(rm.vertices[static_cast<std::size_t>(vi)].position.y);
                fp[vi][2] = static_cast<float>(rm.vertices[static_cast<std::size_t>(vi)].position.z);
            }
            const long double ux = (long double)fp[1][0] - fp[0][0], uy = (long double)fp[1][1] - fp[0][1],
                              uz = (long double)fp[1][2] - fp[0][2];
            const long double vx = (long double)fp[2][0] - fp[0][0], vy = (long double)fp[2][1] - fp[0][1],
                              vz = (long double)fp[2][2] - fp[0][2];
            const bool ldZero = (uy * vz - uz * vy == 0.0L) && (uz * vx - ux * vz == 0.0L) &&
                                (ux * vy - uy * vx == 0.0L);
            const auto gv = w56::validateGeometrySerialized(rm);
            if (gv.code == w56::kFailGeometryUncertified) { ++uncertified; continue; }
            const bool certZero = (gv.code == w56::kFailGeometryZeroArea);
            if (certZero != ldZero) ++mismatches;
        }
        check(mismatches == 0 && uncertified == 0,
              "2 certified cross == long-double cross on 2000 random float32 triangles (mismatches=" +
                  std::to_string(mismatches) + " uncertified=" + std::to_string(uncertified) + ")");

        // Exact-grid-hit field arrives coincident in double already.
        const w56::Result hit = w56::combine(exactHitField(), enabledOpts());
        check(!hit.ok && hit.code == w56::kFailGeometryZeroArea && hit.geometry.zeroAreaFaces >= 1,
              "2 exact-grid-hit field (TSDF exactly 0) refused ZERO_AREA");
    }

    // 3. Positive permutation: shuffled construction then canonical sort.
    {
        arcmesh::SampleOptions sp;
        sp.voxelSize = 0.05;
        sp.blockSize = 5;
        const auto orig = arcmesh::sampleField(arcmesh::sphereField({-0.17, 0.09, 0.04}, 0.69),
                                               arcmesh::centeredWindow({-0.17, 0.09, 0.04}, 52, 0.05), sp);
        auto shuffled = orig;
        std::reverse(shuffled.blocks.begin(), shuffled.blocks.end());
        std::rotate(shuffled.blocks.begin(), shuffled.blocks.begin() + 17, shuffled.blocks.end());
        check(w56::validateBlocks(shuffled).code == w56::kFailBlocksUnsorted,
              "3 shuffled blocks are (correctly) rejected before sorting");
        std::sort(shuffled.blocks.begin(), shuffled.blocks.end(),
                  [](const arcmesh::FusionBlock& a, const arcmesh::FusionBlock& b) { return a.key < b.key; });
        check(w56::validateBlocks(shuffled).ok, "3 shuffled-then-sorted blocks pass validation");
        const w56::Result a = w56::combine(orig, enabledOpts());
        const w56::Result b = w56::combine(shuffled, enabledOpts());
        check(a.ok && b.ok && a.mesh.triangles == b.mesh.triangles && sameVertices(a.mesh, b.mesh),
              "3 shuffled-then-sorted == direct sorted extraction (identical mesh)");
    }

    // 4. Orientation flips: mechanism proves on analytic scramble, then on
    //    a scrambled field-derived mesh (raw candidate extraction itself is
    //    misorientation-free in every hunted family; flips repair scrambles).
    {
        const arcmesh::Mesh clean = octaMesh(false, false);
        const w56::Result r1 = w56::orientInMemory(octaMesh(true, false), 1ULL << 30);
        check(r1.ok && r1.diag.flippedFaces == 3 &&
                  directedPosTriples(r1.mesh) == directedPosTriples(clean),
              "4 scrambled octahedron: flips==3, outward template restored");

        arcmesh::MarchingCubesOptions cand;
        cand.conflictLocalTriangulation = true;
        arcmesh::SampleOptions ss;
        ss.voxelSize = 0.055;
        const auto sf = arcmesh::sampleField(arcmesh::sphereField({0.05, -0.02, 0.01}, 0.55),
                                             arcmesh::centeredWindow({0.05, -0.02, 0.01}, 26, 0.055), ss);
        arcmesh::Mesh mesh = arcmesh::extractSurface(sf, cand);
        const auto origTris = mesh.triangles;
        int scrambled = 0;
        for (std::size_t i = 0; i < mesh.triangles.size(); ++i) {
            if ((i * 2654435761u) % 5u < 2u) { std::swap(mesh.triangles[i][1], mesh.triangles[i][2]); ++scrambled; }
        }
        const auto auditScr = arcmesh::auditMesh(mesh);
        const w56::Result r2 = w56::orientInMemory(mesh, 1ULL << 30);
        check(r2.ok && scrambled > 0 && auditScr.misorientedEdges > 0 &&
                  r2.diag.flippedFaces == scrambled && r2.mesh.triangles == origTris,
              "4 scrambled field-derived sphere: flips==scrambled>0, original directed triangles restored");
    }

    // 5. Preservation: cavity sign, open sheet, gap sheet, small piece, torus.
    {
        auto shell = [](double x, double y, double z) {
            const double dx = x + 0.08, dy = y - 0.04, dz = z - 0.11;
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            return std::max(r - 0.84, 0.40 - r);
        };
        arcmesh::SampleOptions sc;
        sc.voxelSize = 0.047;
        const auto cavityField = arcmesh::sampleField(shell, arcmesh::centeredWindow({-0.08, 0.04, 0.11}, 56, 0.047), sc);
        const w56::Result cav = w56::combine(cavityField, enabledOpts());
        const auto ca = arcmesh::auditMesh(cav.mesh);
        bool cavitySign = cav.ok;
        if (cav.ok) {
            for (const auto& t : cav.mesh.triangles) {
                const auto& pa = cav.mesh.vertices[t[0]].position;
                const auto& pb = cav.mesh.vertices[t[1]].position;
                const auto& pc = cav.mesh.vertices[t[2]].position;
                const double ux = pb.x - pa.x, uy = pb.y - pa.y, uz = pb.z - pa.z;
                const double vx = pc.x - pa.x, vy = pc.y - pa.y, vz = pc.z - pa.z;
                const double gx = uy * vz - uz * vy, gy = uz * vx - ux * vz, gz = ux * vy - uy * vx;
                const double cx = (pa.x + pb.x + pc.x) / 3.0 + 0.08;
                const double cy = (pa.y + pb.y + pc.y) / 3.0 - 0.04;
                const double cz = (pa.z + pb.z + pc.z) / 3.0 - 0.11;
                const double rad = std::sqrt(cx * cx + cy * cy + cz * cz);
                const double dot = gx * cx + gy * cy + gz * cz;
                if (rad > 0.62 ? !(dot > 0.0) : !(dot < 0.0)) { cavitySign = false; break; }
            }
        }
        check(cav.ok && ca.components == 2 && ca.boundaryEdges == 0 && ca.misorientedEdges == 0 &&
                  ca.nonManifoldEdges == 0 && cavitySign,
              "5 cavity: 2 closed components, outer outward / inner inward analytic sign");

        auto sheet = [](double x, double y, double z) { return z - 0.3 * (x * x + y * y); };
        arcmesh::SampleOptions sh;
        sh.voxelSize = 0.047;
        auto knownSheet = [](double x, double y, double) { return std::abs(x) <= 0.58 && std::abs(y) <= 0.58; };
        const auto sheetField = arcmesh::sampleField(sheet, arcmesh::centeredWindow({0, 0, 0}, 46, 0.047), sh, knownSheet);
        arcmesh::MarchingCubesOptions cand;
        cand.conflictLocalTriangulation = true;
        const auto sheetExt = arcmesh::extractSurface(sheetField, cand);
        const w56::Result sheetComb = w56::combine(sheetField, enabledOpts());
        const auto sb = arcmesh::auditMesh(sheetExt);
        const auto sa = arcmesh::auditMesh(sheetComb.mesh);
        std::set<std::array<std::uint32_t, 2>> bSet(sb.boundaryEdgeList.begin(), sb.boundaryEdgeList.end());
        std::set<std::array<std::uint32_t, 2>> aSet(sa.boundaryEdgeList.begin(), sa.boundaryEdgeList.end());
        check(sheetComb.ok && sb.boundaryEdges > 0 && sa.boundaryEdges == sb.boundaryEdges && bSet == aSet &&
                  sa.misorientedEdges == 0 && sa.nonManifoldEdges == 0,
              "5 open sheet: exact boundary set preserved, 0 misoriented/non-manifold");

        arcmesh::SampleOptions sg;
        sg.voxelSize = 0.05;
        auto knownGap = [](double x, double y, double) {
            return std::abs(x) <= 0.62 && std::abs(y) <= 0.62 && !(std::abs(x) < 0.18 && std::abs(y) < 0.14);
        };
        const auto gapField = arcmesh::sampleField(sheet, arcmesh::centeredWindow({0, 0, 0}, 48, 0.05), sg, knownGap);
        const auto gapExt = arcmesh::extractSurface(gapField, cand);
        const w56::Result gapComb = w56::combine(gapField, enabledOpts());
        const auto gb = arcmesh::auditMesh(gapExt);
        const auto ga = arcmesh::auditMesh(gapComb.mesh);
        check(gapComb.ok && gb.boundaryEdges > sb.boundaryEdges &&
                  ga.boundaryEdges == gb.boundaryEdges && ga.misorientedEdges == 0 &&
                  ga.nonManifoldEdges == 0,
              "5 gap sheet: interior hole boundary exists and is preserved exactly");

        auto two = [](double x, double y, double z) {
            const double d1 = std::sqrt((x - 0.5) * (x - 0.5) + (y - 0.12) * (y - 0.12) + (z + 0.2) * (z + 0.2)) - 0.55;
            const double d2 = std::sqrt((x + 0.62) * (x + 0.62) + (y + 0.3) * (y + 0.3) + (z - 0.25) * (z - 0.25)) - 0.12;
            return d1 < d2 ? d1 : d2;
        };
        arcmesh::SampleOptions st;
        st.voxelSize = 0.043;
        const auto twoField = arcmesh::sampleField(two, arcmesh::centeredWindow({0, 0, 0}, 64, 0.043), st);
        const w56::Result twoComb = w56::combine(twoField, enabledOpts());
        const auto ta = arcmesh::auditMesh(twoComb.mesh);
        std::cout << "DIAG smallpiece code=" << twoComb.code << " msg=" << twoComb.message
                  << " V=" << twoComb.mesh.vertices.size() << " F=" << twoComb.mesh.triangles.size()
                  << " comps=" << ta.components << " boundary=" << ta.boundaryEdges
                  << " mis=" << ta.misorientedEdges << " zeroArea=" << twoComb.geometry.zeroAreaFaces << "\n";
        check(twoComb.ok && ta.components == 2 && edgeComponents(twoComb.mesh) == 2 &&
                  ta.boundaryEdges == 0 && ta.misorientedEdges == 0,
              "5 separated small piece: exactly 2 components, closed, 0 misoriented");

        arcmesh::SampleOptions sto;
        sto.voxelSize = 0.044;
        const arcmesh::Vec3 tc{0.09, 0.13, -0.06};
        const auto torusField = arcmesh::sampleField(arcmesh::torusField(tc, 0.52, 0.21),
                                                     arcmesh::centeredWindow(tc, 60, 0.044), sto);
        const w56::Result tor = w56::combine(torusField, enabledOpts());
        bool torSign = tor.ok;
        if (tor.ok) {
            for (const auto& t : tor.mesh.triangles) {
                const auto& pa = tor.mesh.vertices[t[0]].position;
                const auto& pb = tor.mesh.vertices[t[1]].position;
                const auto& pc = tor.mesh.vertices[t[2]].position;
                const double ux = pb.x - pa.x, uy = pb.y - pa.y, uz = pb.z - pa.z;
                const double vx = pc.x - pa.x, vy = pc.y - pa.y, vz = pc.z - pa.z;
                const double gx = uy * vz - uz * vy, gy = uz * vx - ux * vz, gz = ux * vy - uy * vx;
                const arcmesh::Vec3 cen{(pa.x + pb.x + pc.x) / 3.0, (pa.y + pb.y + pc.y) / 3.0,
                                        (pa.z + pb.z + pc.z) / 3.0};
                const arcmesh::Vec3 g = torusYGrad(tc, 0.52, cen);
                if (!(gx * g.x + gy * g.y + gz * g.z > 0.0)) { torSign = false; break; }
            }
        }
        check(tor.ok && tor.geometry.zeroAreaFaces == 0 && torSign,
              "5 regular Y-axis torus: geometry-valid, every face agrees with Y-axis gradient");
    }

    // 6. Atomic publication: sentinel survives geometry refusal (no temp).
    {
        const auto dest = workDir / "atomic_sentinel.ply";
        {
            std::ofstream os(dest, std::ios::binary);
            os << "SENTINEL-BYTES";
        }
        arcmesh::Mesh fm;
        const double e = 1.0 + std::ldexp(1.0, -30);
        fm.vertices = {{{1.0, 0, 0}, {0, 0, 1}, 1.0f}, {{e, 0, 0}, {0, 0, 1}, 1.0f},
                       {{2.0, 1.0, 0}, {0, 0, 1}, 1.0f}};
        fm.triangles = {{0, 1, 2}};
        std::string err;
        const bool wrote = w56::writeMeshAtomic(dest, fm, err);
        std::string after;
        {
            std::ifstream is(dest, std::ios::binary);
            after.assign(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>());
        }
        const std::filesystem::path temp(dest.string() + ".w56tmp");
        check(!wrote && contains(err, w56::kFailGeometryZeroArea) && after == "SENTINEL-BYTES" &&
                  !std::filesystem::exists(temp),
              "6 degenerate mesh write refused pre-creation: sentinel intact, no temp file");
        const w56::Result comb = w56::combine(sphereField, enabledOpts());
        const bool okWrite = comb.ok && w56::writeMeshAtomic(dest, comb.mesh, err);
        bool replacedOk = false;
        if (okWrite) {
            const auto read = arcmesh::readPly(dest);
            const auto audit = arcmesh::auditMesh(read.mesh);
            replacedOk = audit.misorientedEdges == 0 && read.mesh.triangles.size() == comb.mesh.triangles.size();
        }
        check(replacedOk, "6 successful atomic write replaces sentinel with clean oriented PLY");
    }

    // 7. Retained fail-closed behaviours (W56 codes).
    {
        const w56::Result mob = w56::orientInMemory(mobiusMesh(), 1ULL << 30);
        std::cout << "DIAG mobius code=" << mob.code << " msg=" << mob.message << "\n";
        check(!mob.ok && mob.code == w56::kFailOrientationNonorientable && mob.mesh.triangles.empty(),
              "7 Mobius fails closed NONORIENTABLE");
        arcmesh::Mesh inc;
        inc.vertices = {{{0,0,0},{0,0,1},1.0f},{{1,0,0},{0,0,1},1.0f},{{0,1,0},{0,0,1},1.0f},
                        {{0,0,1},{0,0,1},1.0f},{{1,1,1},{0,0,1},1.0f}};
        inc.triangles = {{0,1,2},{1,0,3},{0,1,4}};
        const w56::Result incR = w56::orientInMemory(inc, 1ULL << 30);
        check(!incR.ok && incR.code == w56::kFailOrientationIncidenceGt2,
              "7 incidence>2 fails closed INCIDENCE_GT2");
        const w56::Result ze = w56::orientInMemory(octaMesh(false, true), 1ULL << 30);
        check(!ze.ok && ze.code == w56::kFailOrientationZeroEvidence,
              "7 zero stored normals fail closed ZERO_EVIDENCE");
        const auto extracted = arcmesh::extractSurface(sphereField, [] {
            arcmesh::MarchingCubesOptions c; c.conflictLocalTriangulation = true; return c; }());
        const w56::Result refused = w56::orientInMemory(extracted, 1);
        check(!refused.ok && refused.code == w56::kFailBudget && refused.mesh.triangles.empty(),
              "7 tiny orient budget refused pre-solve BUDGET_BEFORE_ALLOC");
        const auto pairField = buildField(transformVoxels(adjacentVoxels(), {2, 1, 0}, {true, false, true}), 4);
        w56::Options b0 = enabledOpts();
        b0.extract.conflictSearchBudget = 0;
        const w56::Result r0 = w56::combine(pairField, b0);
        check(!r0.ok && r0.code == w56::kFailExtraction && r0.mesh.triangles.empty(),
              "7 extraction budget-0 on conflict field fails closed EXTRACTION");
        w56::Options bad = enabledOpts();
        bad.extract.conflictLocalTriangulation = false;
        const w56::Result rb = w56::combine(sphereField, bad);
        check(!rb.ok && rb.code == w56::kFailInvalidConfig,
              "7 orient+legacy extraction refused INVALID_CONFIG");
        const w56::Result pairOk = w56::combine(pairField, enabledOpts());
        const auto pairAudit = arcmesh::auditMesh(pairOk.mesh);
        check(pairOk.ok && pairAudit.nonManifoldEdges == 0 && pairAudit.misorientedEdges == 0 &&
                  pairOk.mesh.stats.conflictResolvedLoops == 2,
              "7 adjacent pair (fresh transform): conflict loops resolved, clean audit");
    }

    // 8. Disabled parity (bytes) + determinism on a valid field.
    {
        arcmesh::MarchingCubesOptions cand;
        cand.conflictLocalTriangulation = true;
        const auto direct = arcmesh::extractSurface(sphereField, cand);
        const auto directPath = workDir / "direct.ply";
        arcmesh::writePly(directPath, direct);
        const w56::Result dis = w56::combine(sphereField, disabledOpts());
        const auto disPath = workDir / "disabled.ply";
        std::string err;
        const bool wrote = dis.ok && w56::writeMeshAtomic(disPath, dis.mesh, err);
        auto bytes = [](const std::filesystem::path& p) {
            std::ifstream is(p, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>());
        };
        check(wrote && bytes(directPath) == bytes(disPath),
              "8 disabled parity: byte-identical to direct extraction");
        const w56::Result a = w56::combine(sphereField, enabledOpts());
        const w56::Result b = w56::combine(sphereField, enabledOpts());
        check(a.ok && b.ok && a.mesh.triangles == b.mesh.triangles && sameVertices(a.mesh, b.mesh),
              "8 determinism: repeated combined extraction+orientation identical");
    }

    std::cout << "checks=" << checks << " failures=" << failures << "\n";
    std::cout << (failures == 0 ? "ALL PASS\n" : "FAILURES\n");
    return failures == 0 ? 0 : 1;
}
