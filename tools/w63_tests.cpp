// W63 compact-orientation native tests (evaluation only).
// Usage: w63_tests <workdir> (must exist; files written there are never
// deleted). Prints one line per check and "w63orient checks=N failures=M".
// Coverage: compact demand formulas; baseline-vs-compact parity (codes,
// messages, full Diag incl. patch list with bit-exact doubles, flip
// vectors, output meshes) on clean/scrambled octahedra, disconnected
// pairs, a vertex pinch, an open sheet, cavity / two-sphere / torus /
// open-sheet / perturbed fields (all scrambled to exercise real flips),
// Mobius (nonorientable), incidence>2, duplicate, repeated, index-range,
// nonfinite and zero-evidence failures, degenerate/sliver guards,
// permutations (vertex renumber + face shuffle + cyclic rotation), and
// in-place failure atomicity (mesh untouched on refusal).
#include "w63_bounded.hpp"

#include "geometry/analytic_field.h"
#include "geometry/mesh_audit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;
void expect(bool cond, const std::string& name)
{
    ++g_checks;
    if (!cond) ++g_failures;
    std::cout << (cond ? "ok " : "notok ") << name << "\n";
}
bool bitsEq(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

bool patchEq(const w54::PatchDiag& a, const w54::PatchDiag& b)
{
    return a.faces == b.faces && a.interiorEdges == b.interiorEdges &&
           a.boundaryEdges == b.boundaryEdges && a.initiallyMisoriented == b.initiallyMisoriented &&
           a.flippedFaces == b.flippedFaces && a.evidencePosFaces == b.evidencePosFaces &&
           a.evidenceNegFaces == b.evidenceNegFaces && a.evidenceZeroFaces == b.evidenceZeroFaces &&
           a.unsupportedFaces == b.unsupportedFaces && a.storedDisagreeFaces == b.storedDisagreeFaces &&
           a.degenerateFaces == b.degenerateFaces && bitsEq(a.evidenceBefore, b.evidenceBefore) &&
           bitsEq(a.evidenceAfter, b.evidenceAfter) && bitsEq(a.evidenceMargin, b.evidenceMargin) &&
           bitsEq(a.area, b.area);
}
bool diagEq(const w54::Diag& a, const w54::Diag& b)
{
    if (!(a.patches == b.patches && a.faces == b.faces && a.interiorEdges == b.interiorEdges &&
          a.boundaryEdges == b.boundaryEdges && a.initiallyMisoriented == b.initiallyMisoriented &&
          a.flippedFaces == b.flippedFaces && a.storedDisagreeFaces == b.storedDisagreeFaces &&
          a.degenerateFaces == b.degenerateFaces && a.sharpFoldEdgesGt90 == b.sharpFoldEdgesGt90 &&
          bitsEq(a.totalArea, b.totalArea) && a.edgeEntries == b.edgeEntries &&
          a.extraBytesEstimate == b.extraBytesEstimate &&
          a.patchList.size() == b.patchList.size()))
        return false;
    for (std::size_t i = 0; i < a.patchList.size(); ++i)
        if (!patchEq(a.patchList[i], b.patchList[i])) return false;
    return true;
}
bool sameVertices(const arcmesh::Mesh& a, const arcmesh::Mesh& b)
{
    if (a.vertices.size() != b.vertices.size()) return false;
    for (std::size_t i = 0; i < a.vertices.size(); ++i) {
        const auto& x = a.vertices[i];
        const auto& y = b.vertices[i];
        if (x.position.x != y.position.x || x.position.y != y.position.y ||
            x.position.z != y.position.z || x.normal.x != y.normal.x ||
            x.normal.y != y.normal.y || x.normal.z != y.normal.z ||
            x.confidence != y.confidence)
            return false;
    }
    return true;
}
bool meshEq(const arcmesh::Mesh& a, const arcmesh::Mesh& b)
{
    return a.triangles == b.triangles && sameVertices(a, b);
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
    if (scramble)
        for (int f : {1, 4, 6})
            std::swap(m.triangles[static_cast<std::size_t>(f)][1], m.triangles[static_cast<std::size_t>(f)][2]);
    return m;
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

arcmesh::Mesh incidenceMesh()
{
    arcmesh::Mesh m;
    m.vertices = {{{0,0,0},{0,0,1},1.0f},{{1,0,0},{0,0,1},1.0f},{{0,1,0},{0,0,1},1.0f},
                  {{0,0,1},{0,0,1},1.0f},{{1,1,1},{0,0,1},1.0f}};
    m.triangles = {{0,1,2},{1,0,3},{0,1,4}};
    return m;
}

// Two octahedra: disjoint pair (offset) or vertex-pinch pair sharing the
// (0,0,1) vertex of the first with the (0,0,-1) vertex of the second.
arcmesh::Mesh twoOcta(bool pinch)
{
    arcmesh::Mesh a = octaMesh(false, false);
    arcmesh::Mesh b = octaMesh(false, false);
    arcmesh::Mesh out = a;
    const std::uint32_t base = static_cast<std::uint32_t>(a.vertices.size());
    // Second octahedron centre: disjoint -> (3,0,0); pinch -> (0,0,2) so its
    // bottom vertex (0,0,1) coincides with the first octahedron's top.
    const arcmesh::Vec3 c = pinch ? arcmesh::Vec3{0, 0, 2} : arcmesh::Vec3{3, 0, 0};
    if (!pinch) {
        for (auto& v : b.vertices) {
            v.position.x += c.x; v.position.y += c.y; v.position.z += c.z;
            out.vertices.push_back(v);
        }
    } else {
        // Skip b's bottom vertex (index 5, direction (0,0,-1)); map it to a's top (index 4).
        for (int i = 0; i < 5; ++i) {
            auto v = b.vertices[static_cast<std::size_t>(i)];
            v.position.x += c.x; v.position.y += c.y; v.position.z += c.z;
            out.vertices.push_back(v);
        }
    }
    for (auto& t : b.triangles) {
        std::array<std::uint32_t, 3> nt{};
        for (int i = 0; i < 3; ++i) {
            const std::uint32_t idx = t[static_cast<std::size_t>(i)];
            if (pinch && idx == 5) nt[static_cast<std::size_t>(i)] = 4;
            else if (pinch) nt[static_cast<std::size_t>(i)] = base + idx;
            else nt[static_cast<std::size_t>(i)] = base + idx;
        }
        out.triangles.push_back(nt);
    }
    return out;
}

arcmesh::Mesh openSheetMesh(bool scramble)
{
    arcmesh::Mesh m;
    const int N = 5;
    auto vid = [&](int ix, int iy) { return static_cast<std::uint32_t>(iy * N + ix); };
    for (int iy = 0; iy < N; ++iy) {
        for (int ix = 0; ix < N; ++ix) {
            const double x = -1.0 + 0.5 * ix, y = -1.0 + 0.5 * iy;
            const double z = 0.2 * (x * x + y * y);
            arcmesh::Vec3 n{-0.4 * x, -0.4 * y, 1.0};
            const double len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
            m.vertices.push_back({{x, y, z}, {n.x / len, n.y / len, n.z / len}, 1.0f});
        }
    }
    for (int iy = 0; iy < N - 1; ++iy) {
        for (int ix = 0; ix < N - 1; ++ix) {
            const auto a = vid(ix, iy), b = vid(ix + 1, iy), c = vid(ix + 1, iy + 1), d = vid(ix, iy + 1);
            m.triangles.push_back({a, b, c});
            m.triangles.push_back({a, c, d});
        }
    }
    if (scramble) {
        for (std::size_t i = 0; i < m.triangles.size(); ++i)
            if (i % 3 == 0) std::swap(m.triangles[i][1], m.triangles[i][2]);
    }
    return m;
}

std::size_t scrambleMesh(arcmesh::Mesh& m)
{
    std::size_t n = 0;
    for (std::size_t i = 0; i < m.triangles.size(); ++i) {
        if ((static_cast<std::uint32_t>(i) * 2654435761u) % 5u < 2u) {
            std::swap(m.triangles[i][1], m.triangles[i][2]);
            ++n;
        }
    }
    return n;
}

std::set<std::array<std::array<float, 3>, 3>> directedPosTriples(const arcmesh::Mesh& m)
{
    std::set<std::array<std::array<float, 3>, 3>> out;
    for (const auto& t : m.triangles) {
        std::array<std::array<float, 3>, 3> tri;
        for (int i = 0; i < 3; ++i) {
            const auto& p = m.vertices[t[static_cast<std::size_t>(i)]].position;
            tri[static_cast<std::size_t>(i)] = {static_cast<float>(p.x), static_cast<float>(p.y),
                                                static_cast<float>(p.z)};
        }
        int best = 0;
        for (int r = 1; r < 3; ++r)
            if (tri[static_cast<std::size_t>(r)] < tri[static_cast<std::size_t>(best)]) best = r;
        out.insert({tri[best], tri[(best + 1) % 3], tri[(best + 2) % 3]});
    }
    return out;
}

// Deterministic permutation: vertex renumbering + face shuffle + cyclic
// rotations (directedPosTriples is invariant under all three).
arcmesh::Mesh permutedMesh(const arcmesh::Mesh& in, std::uint32_t seed)
{
    const std::size_t V = in.vertices.size();
    std::vector<std::uint32_t> vp(V);
    for (std::uint32_t i = 0; i < V; ++i) vp[i] = i;
    std::uint32_t s = seed * 2654435761u + 97u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };
    for (std::size_t i = V; i-- > 1;) std::swap(vp[i], vp[rnd() % (i + 1)]);
    std::vector<std::uint32_t> inv(V);
    for (std::uint32_t i = 0; i < V; ++i) inv[vp[i]] = i;
    arcmesh::Mesh out;
    for (auto idx : vp) out.vertices.push_back(in.vertices[idx]);
    out.triangles = in.triangles;
    for (auto& t : out.triangles)
        for (auto& x : t) x = inv[x];
    for (std::size_t i = out.triangles.size(); i-- > 1;) {
        const std::size_t j = rnd() % (i + 1);
        std::swap(out.triangles[i], out.triangles[j]);
    }
    for (std::size_t i = 0; i < out.triangles.size(); ++i) {
        const auto t = out.triangles[i];
        const std::size_t r = i % 3;
        out.triangles[i] = {t[r], t[(r + 1) % 3], t[(r + 2) % 3]};
    }
    return out;
}

// Full wrapper parity: codes, messages, diag, output mesh.
void parityCase(const arcmesh::Mesh& mesh, const std::string& label)
{
    const w56::Result b = w56::orientInMemory(mesh, 1ull << 30);
    const w63::Result63 c = w63::orientInMemory63(mesh, 1ull << 30);
    expect(b.ok == c.ok && b.code == c.code, label + ":ok_code_parity");
    expect(b.message == c.message, label + ":message_parity");
    expect(diagEq(b.diag, c.diag), label + ":diag_parity");
    expect(b.ok ? meshEq(b.mesh, c.mesh)
                : (b.mesh.triangles.empty() && c.mesh.triangles.empty()),
           label + ":mesh_parity");
}

// Core parity (geometry gate bypassed): flip vectors, patch ids, diag.
void coreParity(const arcmesh::Mesh& mesh, const std::string& label)
{
    const w54::InputMesh fm = w56::toFloatMesh(mesh);
    const w54::SolveResult b = w54::solveOrientation(fm);
    const w63::SolveResult63 c = w63::solveOrientation63(mesh);
    expect(b.ok == c.ok && b.code == c.code && b.message == c.message,
           label + ":core_code_message_parity");
    expect(b.flip == c.flip && b.patchId == c.patchId && diagEq(b.diag, c.diag),
           label + ":core_flip_patch_diag_parity");
}

arcmesh::Mesh extractCandidate(const arcmesh::FusionResult& field, float minWeight = 0.0f)
{
    arcmesh::MarchingCubesOptions o;
    o.conflictLocalTriangulation = true;
    o.minWeight = minWeight;
    return arcmesh::extractSurface(field, o);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: w63_tests <existing-workdir>\n";
        return 2;
    }
    const std::filesystem::path workDir = argv[1];

    // ---- Demand formulas -----------------------------------------------------
    expect(sizeof(w63::detail63::EdgeEntry) == 16, "demand:EdgeEntry16Bytes");
    expect(w63::orientLowerBoundBytes63(100, 200) == 12400, "demand:lb63_small_exact");
    expect(w63::orientLowerBoundBytes63(77352, 154700) == 9591400,
           "demand:lb63_sparse_scale_exact");
    expect(w63::orientLowerBoundBytes63(77352, 0) == 0, "demand:lb63_empty_faces_zero");
    expect(w63::orientLowerBoundBytes63(10, std::numeric_limits<std::size_t>::max() / 16) ==
               std::numeric_limits<std::uint64_t>::max(),
           "demand:lb63_overflow_saturates");
    {
        const std::uint64_t oldLb = w59::orientLowerBoundBytes(77352, 154700);
        const std::uint64_t newLb = w63::orientLowerBoundBytes63(77352, 154700);
        expect(oldLb == 16707648 && newLb < oldLb, "demand:lb63_below_baseline_lb_sparse_scale");
        const std::uint64_t base = 22000000, reserve = w59::kReserveBytes;
        const std::uint64_t capBoundary = base + newLb + reserve;
        expect(!w59::preflightRefuses(base, capBoundary, newLb, reserve) &&
                   w59::preflightRefuses(base, capBoundary - 1, newLb, reserve) &&
                   w59::preflightRefuses(base, capBoundary, oldLb, reserve),
               "demand:preflight_window_uses_new_formula_only");
    }
    {
        const auto c = w63::orientInMemory63(octaMesh(false, false), 1ull << 30);
        expect(c.ok && c.compactDemandBytes == w63::orientLowerBoundBytes63(6, 8),
               "demand:solve_reports_lb63");
    }

    // ---- Analytic parity cases ----------------------------------------------
    parityCase(octaMesh(false, false), "octa_clean");
    parityCase(octaMesh(true, false), "octa_scrambled");
    {
        const auto c = w63::orientInMemory63(octaMesh(true, false), 1ull << 30);
        expect(c.ok && c.diag.flippedFaces == 3, "octa_scrambled:flips_eq_3");
    }
    parityCase(octaMesh(false, true), "octa_zero_normals");
    {
        const auto c = w63::orientInMemory63(octaMesh(false, true), 1ull << 30);
        expect(!c.ok && c.code == w56::kFailOrientationZeroEvidence,
               "octa_zero_normals:zero_evidence_code");
    }
    parityCase(mobiusMesh(), "mobius");
    {
        const auto c = w63::orientInMemory63(mobiusMesh(), 1ull << 30);
        expect(!c.ok && c.code == w56::kFailOrientationNonorientable,
               "mobius:nonorientable_code");
    }
    parityCase(incidenceMesh(), "incidence_gt2");
    {
        const auto c = w63::orientInMemory63(incidenceMesh(), 1ull << 30);
        expect(!c.ok && c.code == w56::kFailOrientationIncidenceGt2,
               "incidence_gt2:code");
    }
    parityCase(arcmesh::Mesh{}, "empty_mesh");
    {
        arcmesh::Mesh m = octaMesh(false, false);
        m.triangles[0] = {0, 2, 99};
        parityCase(m, "index_range");
    }
    {
        arcmesh::Mesh m = octaMesh(false, false);
        m.vertices[0].position.x = std::numeric_limits<double>::quiet_NaN();
        parityCase(m, "nan_position");
    }
    {
        arcmesh::Mesh m = octaMesh(false, false);
        m.vertices[1].normal.y = std::numeric_limits<double>::infinity();
        parityCase(m, "inf_normal");
    }
    {
        arcmesh::Mesh m = octaMesh(false, false);
        m.triangles[0] = {0, 0, 2}; // repeated index -> zero area at geometry gate
        parityCase(m, "repeated_index");
    }
    {
        arcmesh::Mesh m = octaMesh(false, false);
        m.triangles.push_back(m.triangles[0]); // duplicate unoriented triangle
        parityCase(m, "duplicate_triangle");
    }
    {
        arcmesh::Mesh m;
        m.vertices = {{{0,0,0},{0,0,1},1.0f},{{1,0,0},{0,0,1},1.0f},
                      {{2,0,0},{0,0,1},1.0f},{{0,1,0},{0,0,1},1.0f}};
        m.triangles = {{0,1,2},{0,1,3}};
        parityCase(m, "collinear_zero_area");
        const auto c = w63::orientInMemory63(m, 1ull << 30);
        expect(!c.ok && c.code == w56::kFailGeometryZeroArea, "collinear:geometry_code");
    }
    {
        // Float-only collapse (distinct doubles, identical float32).
        arcmesh::Mesh m;
        const double e = 1.0 + std::ldexp(1.0, -30);
        m.vertices = {{{1.0,0,0},{0,0,1},1.0f},{{e,0,0},{0,0,1},1.0f},
                      {{2.0,1.0,0},{0,0,1},1.0f},{{1.0,1.0,1.0},{0,0,1},1.0f}};
        m.triangles = {{0,1,2},{0,2,3},{1,2,3}};
        parityCase(m, "float_collapse");
    }
    {
        // Sliver with exactly nonzero float32 area passes (no epsilon).
        arcmesh::Mesh m;
        m.vertices = {{{0,0,0},{0,0,1},1.0f},{{2,0,0},{0,0,1},1.0f},
                      {{1.0, std::ldexp(1.0, -40), 0},{0,0,1},1.0f}};
        m.triangles = {{0,1,2}};
        parityCase(m, "sliver_nonzero");
        const auto c = w63::orientInMemory63(m, 1ull << 30);
        expect(c.ok && c.diag.flippedFaces == 0, "sliver_nonzero:passes_no_flips");
    }
    {
        const auto b = w56::orientInMemory(octaMesh(false, false), 1);
        const auto c = w63::orientInMemory63(octaMesh(false, false), 1);
        expect(!c.ok && c.code == w56::kFailBudget && c.code == b.code &&
                   c.message == b.message && c.mesh.triangles.empty(),
               "budget_tiny:budget_before_alloc_parity");
    }
    {
        arcmesh::Mesh m = twoOcta(false);
        scrambleMesh(m);
        parityCase(m, "two_octa_disconnected_scrambled");
        const auto c = w63::orientInMemory63(m, 1ull << 30);
        expect(c.ok && c.diag.patches == 2 && c.diag.patchList.size() == 2,
               "two_octa:two_patches");
    }
    {
        arcmesh::Mesh m = twoOcta(true);
        const std::size_t scr = scrambleMesh(m);
        parityCase(m, "pinch_shared_vertex_scrambled");
        const auto c = w63::orientInMemory63(m, 1ull << 30);
        expect(c.ok && scr > 0 && c.diag.patches == 2,
               "pinch:shared_vertex_two_edge_patches");
    }
    {
        arcmesh::Mesh m = openSheetMesh(true);
        parityCase(m, "open_sheet_scrambled");
        const auto before = arcmesh::auditMesh(m);
        const auto c = w63::orientInMemory63(m, 1ull << 30);
        const auto after = arcmesh::auditMesh(c.mesh);
        expect(c.ok && before.boundaryEdges > 0 && after.boundaryEdges == before.boundaryEdges &&
                   after.misorientedEdges == 0 && after.nonManifoldEdges == 0,
               "open_sheet:boundary_preserved_clean");
    }

    // ---- Core solver parity (no geometry gate) ------------------------------
    coreParity(octaMesh(true, false), "core_octa_scrambled");
    coreParity(mobiusMesh(), "core_mobius");
    coreParity(octaMesh(false, true), "core_zero_evidence");
    {
        arcmesh::Mesh m = octaMesh(false, false);
        m.triangles[0] = {0, 0, 2};
        coreParity(m, "core_repeated_index");
        const auto c = w63::solveOrientation63(m);
        expect(!c.ok && c.code == "W54_FAIL_REPEATED_INDEX", "core_repeated:code");
    }
    {
        arcmesh::Mesh m = octaMesh(false, false);
        m.triangles.push_back(m.triangles[1]);
        coreParity(m, "core_duplicate");
    }
    {
        arcmesh::Mesh m = octaMesh(false, false);
        m.vertices[2].position.z = std::numeric_limits<double>::quiet_NaN();
        coreParity(m, "core_nan");
    }
    {
        // Degenerate (zero-geom) face sharing an edge: core solver counts it
        // in degenerateFaces and still orients via the other face's evidence.
        arcmesh::Mesh m;
        m.vertices = {{{0,0,0},{0,0,1},1.0f},{{1,0,0},{0,0,1},1.0f},
                      {{1,1,0},{0,0,1},1.0f},{{1,1,0},{0,0,1},1.0f}};
        m.triangles = {{0,1,2},{1,2,3}};
        coreParity(m, "core_degenerate_face");
        const auto c = w63::solveOrientation63(m);
        expect(c.ok && c.diag.degenerateFaces == 1 && c.diag.patchList.size() == 1 &&
                   c.diag.patchList[0].degenerateFaces == 1,
               "core_degenerate:counted_once");
    }

    // ---- In-place semantics --------------------------------------------------
    {
        arcmesh::Mesh m = octaMesh(true, false);
        const arcmesh::Mesh clean = octaMesh(false, false);
        arcmesh::Mesh work = m;
        const auto r = w63::orientInPlace63(work, 1ull << 30);
        expect(r.ok && meshEq(work, clean), "inplace:scrambled_octa_restored_in_place");
    }
    {
        arcmesh::Mesh work = mobiusMesh();
        const arcmesh::Mesh before = work;
        const auto r = w63::orientInPlace63(work, 1ull << 30);
        expect(!r.ok && meshEq(work, before), "inplace:mobius_failure_mesh_untouched");
    }
    {
        arcmesh::Mesh work = octaMesh(true, false);
        const arcmesh::Mesh before = work;
        const auto r = w63::orientInPlace63(work, 1);
        expect(!r.ok && r.code == w56::kFailBudget && meshEq(work, before),
               "inplace:budget_failure_mesh_untouched");
    }
    {
        const arcmesh::Mesh input = mobiusMesh();
        const arcmesh::Mesh before = input;
        const auto r = w63::orientInMemory63(input, 1ull << 30);
        expect(!r.ok && r.mesh.triangles.empty() && meshEq(input, before),
               "inmemory_failure:input_untouched_output_empty");
    }

    // ---- Field-derived flips (real extracted meshes, scrambled) -------------
    {
        arcmesh::SampleOptions ss;
        ss.voxelSize = 0.055;
        const auto sf = arcmesh::sampleField(
            arcmesh::sphereField({0.05, -0.02, 0.01}, 0.55),
            arcmesh::centeredWindow({0.05, -0.02, 0.01}, 26, 0.055), ss);
        arcmesh::Mesh mesh = extractCandidate(sf);
        const auto origTris = mesh.triangles;
        const std::size_t scr = scrambleMesh(mesh);
        parityCase(mesh, "field_sphere_scrambled");
        const auto c = w63::orientInMemory63(mesh, 1ull << 30);
        expect(c.ok && scr > 0 && c.diag.flippedFaces == static_cast<int>(scr) &&
                   c.mesh.triangles == origTris,
               "field_sphere:flips_eq_scrambled_original_restored");
    }
    {
        // Cavity: two closed components, outer outward / inner inward.
        auto shell = [](double x, double y, double z) {
            const double dx = x + 0.08, dy = y - 0.04, dz = z - 0.11;
            const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
            return std::max(r - 0.84, 0.40 - r);
        };
        arcmesh::SampleOptions sc;
        sc.voxelSize = 0.047;
        const auto cavityField = arcmesh::sampleField(
            shell, arcmesh::centeredWindow({-0.08, 0.04, 0.11}, 56, 0.047), sc);
        arcmesh::Mesh mesh = extractCandidate(cavityField);
        scrambleMesh(mesh);
        parityCase(mesh, "field_cavity_scrambled");
        const auto c = w63::orientInMemory63(mesh, 1ull << 30);
        bool cavitySign = c.ok;
        if (c.ok) {
            for (const auto& t : c.mesh.triangles) {
                const auto& pa = c.mesh.vertices[t[0]].position;
                const auto& pb = c.mesh.vertices[t[1]].position;
                const auto& pc = c.mesh.vertices[t[2]].position;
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
        const auto ca = c.ok ? arcmesh::auditMesh(c.mesh) : arcmesh::MeshAudit{};
        expect(c.ok && ca.components == 2 && ca.boundaryEdges == 0 &&
                   ca.misorientedEdges == 0 && ca.nonManifoldEdges == 0 && cavitySign &&
                   c.diag.patches == 2,
               "field_cavity:signs_and_two_patches");
    }
    {
        // Open sheet field (supported paraboloid patch with boundary).
        auto sheet = [](double x, double y, double z) { return z - 0.3 * (x * x + y * y); };
        arcmesh::SampleOptions sh;
        sh.voxelSize = 0.047;
        auto knownSheet = [](double x, double y, double) {
            return std::abs(x) <= 0.58 && std::abs(y) <= 0.58;
        };
        const auto sheetField = arcmesh::sampleField(
            sheet, arcmesh::centeredWindow({0, 0, 0}, 46, 0.047), sh, knownSheet);
        arcmesh::Mesh mesh = extractCandidate(sheetField);
        const auto before = arcmesh::auditMesh(mesh);
        scrambleMesh(mesh);
        parityCase(mesh, "field_open_sheet_scrambled");
        const auto c = w63::orientInMemory63(mesh, 1ull << 30);
        const auto after = c.ok ? arcmesh::auditMesh(c.mesh) : arcmesh::MeshAudit{};
        expect(c.ok && before.boundaryEdges > 0 && after.boundaryEdges == before.boundaryEdges &&
                   after.misorientedEdges == 0 && after.nonManifoldEdges == 0,
               "field_open_sheet:boundary_preserved");
    }
    {
        // Disconnected two-sphere field (small component included).
        auto two = [](double x, double y, double z) {
            const double d1 = std::sqrt((x - 0.5) * (x - 0.5) + (y - 0.12) * (y - 0.12) +
                                        (z + 0.2) * (z + 0.2)) - 0.55;
            const double d2 = std::sqrt((x + 0.62) * (x + 0.62) + (y + 0.3) * (y + 0.3) +
                                        (z - 0.25) * (z - 0.25)) - 0.12;
            return d1 < d2 ? d1 : d2;
        };
        arcmesh::SampleOptions st;
        st.voxelSize = 0.043;
        const auto twoField = arcmesh::sampleField(two, arcmesh::centeredWindow({0, 0, 0}, 64, 0.043), st);
        arcmesh::Mesh mesh = extractCandidate(twoField);
        scrambleMesh(mesh);
        parityCase(mesh, "field_two_spheres_scrambled");
        const auto c = w63::orientInMemory63(mesh, 1ull << 30);
        expect(c.ok && c.diag.patches == 2, "field_two_spheres:two_patches");
    }
    {
        // Torus field scrambled.
        arcmesh::SampleOptions sto;
        sto.voxelSize = 0.044;
        const arcmesh::Vec3 tc{0.09, 0.13, -0.06};
        const auto torusField = arcmesh::sampleField(
            arcmesh::torusField(tc, 0.52, 0.21), arcmesh::centeredWindow(tc, 60, 0.044), sto);
        arcmesh::Mesh mesh = extractCandidate(torusField);
        scrambleMesh(mesh);
        parityCase(mesh, "field_torus_scrambled");
        const auto c = w63::orientInMemory63(mesh, 1ull << 30);
        const auto ta = c.ok ? arcmesh::auditMesh(c.mesh) : arcmesh::MeshAudit{};
        expect(c.ok && ta.boundaryEdges == 0 && ta.misorientedEdges == 0 &&
                   ta.nonManifoldEdges == 0,
               "field_torus:clean_after_orient");
    }
    {
        // Perturbed sphere (winding-sensitive control) scrambled.
        auto pert = [](double x, double y, double z) {
            const double dx = x - 0.05, dy = y + 0.03, dz = z - 0.07;
            const double d = std::sqrt(dx * dx + dy * dy + dz * dz) - 0.58;
            return d + 0.035 * std::sin(31.0 * x + 1.7) * std::sin(29.0 * y - 0.6) *
                           std::sin(27.0 * z + 2.3);
        };
        arcmesh::SampleOptions sp;
        sp.voxelSize = 0.021;
        const auto pertField = arcmesh::sampleField(
            pert, arcmesh::centeredWindow({0.05, -0.03, 0.07}, 112, 0.021), sp);
        arcmesh::Mesh mesh = extractCandidate(pertField);
        scrambleMesh(mesh);
        parityCase(mesh, "field_perturbed_scrambled");
    }

    // ---- Permutations ---------------------------------------------------------
    {
        arcmesh::SampleOptions ss;
        ss.voxelSize = 0.055;
        const auto sf = arcmesh::sampleField(
            arcmesh::sphereField({0.05, -0.02, 0.01}, 0.55),
            arcmesh::centeredWindow({0.05, -0.02, 0.01}, 26, 0.055), ss);
        arcmesh::Mesh mesh = extractCandidate(sf);
        scrambleMesh(mesh);
        const auto cleanTriples = directedPosTriples(extractCandidate(sf));
        for (std::uint32_t seed = 1; seed <= 3; ++seed) {
            const arcmesh::Mesh pm = permutedMesh(mesh, seed);
            const auto b = w56::orientInMemory(pm, 1ull << 30);
            const auto c = w63::orientInMemory63(pm, 1ull << 30);
            expect(b.ok && c.ok && directedPosTriples(c.mesh) == cleanTriples &&
                       directedPosTriples(b.mesh) == cleanTriples &&
                       diagEq(b.diag, c.diag),
                   "permutation_sphere_seed" + std::to_string(seed) + ":canonical_outcome_parity");
        }
    }
    {
        const auto cleanTriples = directedPosTriples(octaMesh(false, false));
        for (std::uint32_t seed = 1; seed <= 3; ++seed) {
            const arcmesh::Mesh pm = permutedMesh(octaMesh(true, false), seed);
            const auto c = w63::orientInMemory63(pm, 1ull << 30);
            expect(c.ok && directedPosTriples(c.mesh) == cleanTriples,
                   "permutation_octa_seed" + std::to_string(seed) + ":template_restored");
        }
    }

    // ---- Serialized safety downstream of compact orient ---------------------
    {
        const auto dest = workDir / ("w63sentinel-" +
                                     std::to_string(::GetCurrentProcessId()) + ".ply");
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
        expect(!wrote && err.find(w56::kFailGeometryZeroArea) != std::string::npos &&
                   after == "SENTINEL-BYTES" && !std::filesystem::exists(temp),
               "serialize:degenerate_refused_sentinel_intact_no_temp");
        // Compact-oriented sphere publishes through the same atomic writer.
        arcmesh::SampleOptions ss;
        ss.voxelSize = 0.055;
        const auto sf = arcmesh::sampleField(
            arcmesh::sphereField({0.05, -0.02, 0.01}, 0.55),
            arcmesh::centeredWindow({0.05, -0.02, 0.01}, 26, 0.055), ss);
        arcmesh::Mesh mesh = extractCandidate(sf);
        scrambleMesh(mesh);
        const auto oriented = w63::orientInMemory63(mesh, 1ull << 30);
        const bool okWrite = oriented.ok && w56::writeMeshAtomic(dest, oriented.mesh, err);
        bool replacedOk = false;
        if (okWrite) {
            const auto read = arcmesh::readPly(dest);
            const auto audit = arcmesh::auditMesh(read.mesh);
            replacedOk = audit.misorientedEdges == 0 &&
                         read.mesh.triangles.size() == oriented.mesh.triangles.size();
        }
        expect(replacedOk, "serialize:compact_oriented_publishes_clean");
    }

    std::cout << "w63orient checks=" << g_checks << " failures=" << g_failures << "\n";
    return g_failures == 0 ? 0 : 1;
}
