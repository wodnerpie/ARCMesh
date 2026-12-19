// W64 differential tests (evaluation only): tools/w64_mesh_audit.cpp
// (arcmesh::auditMesh) against an embedded renamed transcription of
// the baseline src/geometry/mesh_audit.cpp logic (w64ref oracle).
// Every case compares ALL MeshAudit fields bit-for-bit (doubles by
// bit pattern, boundaryEdgeList exact order/content).
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace wr {

int g_checks = 0;
int g_failures = 0;

void expect(const std::string& name, bool cond)
{
    ++g_checks;
    if (!cond) ++g_failures;
    std::cout << (cond ? "PASS " : "FAIL ") << name << "\n";
}

std::uint64_t bits(double v)
{
    std::uint64_t b = 0;
    std::memcpy(&b, &v, 8);
    return b;
}

} // namespace wr

// ---- Embedded baseline oracle (renamed verbatim baseline logic) -------------
namespace w64ref {
class DisjointSets {
public:
    explicit DisjointSets(std::size_t count) : parent_(count), rank_(count, 0)
    {
        for (std::size_t index = 0; index < count; ++index) {
            parent_[index] = static_cast<std::uint32_t>(index);
        }
    }
    [[nodiscard]] std::uint32_t find(std::uint32_t value)
    {
        while (parent_[value] != value) {
            parent_[value] = parent_[parent_[value]];
            value = parent_[value];
        }
        return value;
    }
    void join(std::uint32_t a, std::uint32_t b)
    {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (rank_[a] < rank_[b]) std::swap(a, b);
        parent_[b] = a;
        if (rank_[a] == rank_[b]) ++rank_[a];
    }
private:
    std::vector<std::uint32_t> parent_;
    std::vector<std::uint32_t> rank_;
};
struct EdgeIncidence {
    std::uint32_t forward = 0;
    std::uint32_t backward = 0;
};
} // namespace w64ref

arcmesh::MeshAudit auditMeshRef(const arcmesh::Mesh& mesh)
{
    using namespace arcmesh;
    MeshAudit audit;
    audit.vertices = mesh.vertices.size();
    audit.triangles = mesh.triangles.size();
    if (mesh.vertices.empty()) {
        return audit;
    }
    std::map<std::pair<std::uint32_t, std::uint32_t>, w64ref::EdgeIncidence> edges;
    w64ref::DisjointSets sets(mesh.vertices.size());
    double sixTimesVolume = 0.0;
    for (const auto& triangle : mesh.triangles) {
        if (triangle[0] == triangle[1] || triangle[1] == triangle[2] ||
            triangle[0] == triangle[2]) {
            ++audit.repeatedIndexTriangles;
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t a = triangle[static_cast<std::size_t>(k)];
            const std::uint32_t b = triangle[static_cast<std::size_t>((k + 1) % 3)];
            const auto key = a < b ? std::make_pair(a, b) : std::make_pair(b, a);
            auto& incidence = edges[key];
            if (a < b) {
                ++incidence.forward;
            } else {
                ++incidence.backward;
            }
            sets.join(a, b);
        }
        const Vec3& pa = mesh.vertices[triangle[0]].position;
        const Vec3& pb = mesh.vertices[triangle[1]].position;
        const Vec3& pc = mesh.vertices[triangle[2]].position;
        sixTimesVolume += dot(pa, cross(pb, pc));
    }
    audit.edges = edges.size();
    for (const auto& entry : edges) {
        const auto total = entry.second.forward + entry.second.backward;
        if (total == 1) {
            ++audit.boundaryEdges;
            audit.boundaryEdgeList.push_back({entry.first.first, entry.first.second});
        } else if (total == 2) {
            if (entry.second.forward == 2 || entry.second.backward == 2) {
                ++audit.misorientedEdges;
            }
        } else {
            ++audit.nonManifoldEdges;
        }
    }
    std::size_t used = 0;
    std::vector<bool> seen(mesh.vertices.size(), false);
    for (const auto& triangle : mesh.triangles) {
        if (triangle[0] == triangle[1] || triangle[1] == triangle[2] ||
            triangle[0] == triangle[2]) {
            continue;
        }
        for (const auto index : triangle) {
            if (!seen[index]) {
                seen[index] = true;
                ++used;
            }
        }
    }
    std::vector<std::uint32_t> roots;
    for (std::size_t index = 0; index < mesh.vertices.size(); ++index) {
        if (seen[index]) {
            roots.push_back(sets.find(static_cast<std::uint32_t>(index)));
        }
    }
    std::sort(roots.begin(), roots.end());
    roots.erase(std::unique(roots.begin(), roots.end()), roots.end());
    audit.components = roots.size();
    std::map<std::uint32_t, std::size_t> componentFaces;
    for (const auto& triangle : mesh.triangles) {
        if (triangle[0] == triangle[1] || triangle[1] == triangle[2] ||
            triangle[0] == triangle[2]) {
            continue;
        }
        ++componentFaces[sets.find(triangle[0])];
    }
    for (const auto& entry : componentFaces) {
        audit.largestComponentFaces = std::max(audit.largestComponentFaces, entry.second);
        if (entry.second <= 8) {
            ++audit.componentsLe8Faces;
        }
    }
    audit.largestComponentFaceFraction =
        mesh.triangles.empty()
            ? 0.0
            : static_cast<double>(audit.largestComponentFaces) /
                  static_cast<double>(mesh.triangles.size());
    audit.eulerCharacteristic =
        static_cast<long long>(used) - static_cast<long long>(edges.size()) +
        static_cast<long long>(mesh.triangles.size() - audit.repeatedIndexTriangles);
    audit.signedVolume = sixTimesVolume / 6.0;
    return audit;
}

namespace {

bool sameAudit(const arcmesh::MeshAudit& a, const arcmesh::MeshAudit& b, std::string& why)
{
    auto neq = [&](const char* name, bool same) {
        if (!same && why.empty()) why = name;
        return same;
    };
    bool ok = true;
    ok &= neq("vertices", a.vertices == b.vertices);
    ok &= neq("triangles", a.triangles == b.triangles);
    ok &= neq("edges", a.edges == b.edges);
    ok &= neq("boundaryEdges", a.boundaryEdges == b.boundaryEdges);
    ok &= neq("nonManifoldEdges", a.nonManifoldEdges == b.nonManifoldEdges);
    ok &= neq("misorientedEdges", a.misorientedEdges == b.misorientedEdges);
    ok &= neq("repeatedIndexTriangles", a.repeatedIndexTriangles == b.repeatedIndexTriangles);
    ok &= neq("eulerCharacteristic", a.eulerCharacteristic == b.eulerCharacteristic);
    ok &= neq("components", a.components == b.components);
    ok &= neq("largestComponentFaces", a.largestComponentFaces == b.largestComponentFaces);
    ok &= neq("largestComponentFaceFractionBits",
              wr::bits(a.largestComponentFaceFraction) == wr::bits(b.largestComponentFaceFraction));
    ok &= neq("componentsLe8Faces", a.componentsLe8Faces == b.componentsLe8Faces);
    ok &= neq("signedVolumeBits", wr::bits(a.signedVolume) == wr::bits(b.signedVolume));
    ok &= neq("boundaryEdgeList", a.boundaryEdgeList == b.boundaryEdgeList);
    return ok;
}

arcmesh::MeshAudit compareCase(const std::string& name, const arcmesh::Mesh& mesh)
{
    const arcmesh::MeshAudit cand = arcmesh::auditMesh(mesh);
    const arcmesh::MeshAudit ref = auditMeshRef(mesh);
    std::string why;
    const bool ok = sameAudit(cand, ref, why);
    wr::expect(name + ":oracle_parity_all_fields" + (ok ? std::string() : std::string(":" + why)), ok);
    return cand;
}

void addVert(arcmesh::Mesh& m, double x, double y, double z)
{
    arcmesh::MeshVertex v;
    v.position = {x, y, z};
    m.vertices.push_back(v);
}
void addTri(arcmesh::Mesh& m, std::uint32_t a, std::uint32_t b, std::uint32_t c)
{
    m.triangles.push_back({a, b, c});
}

std::array<std::array<double, 3>, 4> tetraPos(const std::array<double, 3>& off, double s)
{
    const std::array<std::array<double, 3>, 4> base = {
        {{1, 1, 1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}}};
    std::array<std::array<double, 3>, 4> out;
    for (int i = 0; i < 4; ++i) {
        out[i] = {base[i][0] * s + off[0], base[i][1] * s + off[1], base[i][2] * s + off[2]};
    }
    return out;
}

// Appends a tetrahedron; role0 uses firstIndex if >=0 (pinch sharing).
void addTetra(arcmesh::Mesh& m, const std::array<std::array<double, 3>, 4>& pos, bool flip,
              long long firstIndex = -1)
{
    std::array<std::uint32_t, 4> idx{};
    if (firstIndex >= 0) {
        idx[0] = static_cast<std::uint32_t>(firstIndex);
        for (int i = 1; i < 4; ++i) {
            idx[i] = static_cast<std::uint32_t>(m.vertices.size());
            addVert(m, pos[i][0], pos[i][1], pos[i][2]);
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            idx[i] = static_cast<std::uint32_t>(m.vertices.size());
            addVert(m, pos[i][0], pos[i][1], pos[i][2]);
        }
    }
    const std::array<std::array<std::uint32_t, 3>, 4> faces = {
        {{0, 1, 2}, {0, 3, 1}, {0, 2, 3}, {1, 3, 2}}};
    for (auto f : faces) {
        if (flip) std::swap(f[1], f[2]);
        addTri(m, idx[f[0]], idx[f[1]], idx[f[2]]);
    }
}

arcmesh::Mesh makeSheet(int nx, int ny)
{
    arcmesh::Mesh m;
    for (int i = 0; i < ny; ++i) {
        for (int j = 0; j < nx; ++j) {
            addVert(m, j * 0.3, i * 0.3, 0.05 * std::sin(j * 1.1) * std::cos(i * 0.9));
        }
    }
    auto at = [&](int i, int j) { return static_cast<std::uint32_t>(i * nx + j); };
    for (int i = 0; i + 1 < ny; ++i) {
        for (int j = 0; j + 1 < nx; ++j) {
            addTri(m, at(i, j), at(i, j + 1), at(i + 1, j + 1));
            addTri(m, at(i, j), at(i + 1, j + 1), at(i + 1, j));
        }
    }
    return m;
}

arcmesh::Mesh makeUv(int nLat, int nLon, double r)
{
    arcmesh::Mesh m;
    addVert(m, 0, 0, r);
    addVert(m, 0, 0, -r);
    const double pi = 3.14159265358979323846;
    for (int i = 1; i < nLat; ++i) {
        const double phi = pi * i / nLat;
        for (int j = 0; j < nLon; ++j) {
            const double th = 2.0 * pi * j / nLon;
            addVert(m, r * std::sin(phi) * std::cos(th), r * std::sin(phi) * std::sin(th),
                    r * std::cos(phi));
        }
    }
    auto ring = [&](int i, int j) {
        const int jj = ((j % nLon) + nLon) % nLon;
        return static_cast<std::uint32_t>(2 + (i - 1) * nLon + jj);
    };
    for (int j = 0; j < nLon; ++j) {
        addTri(m, 0, ring(1, j), ring(1, j + 1));
        addTri(m, 1, ring(nLat - 1, j + 1), ring(nLat - 1, j));
    }
    for (int i = 1; i < nLat - 1; ++i) {
        for (int j = 0; j < nLon; ++j) {
            const std::uint32_t a = ring(i, j), b = ring(i, j + 1), c = ring(i + 1, j + 1),
                                d = ring(i + 1, j);
            addTri(m, a, c, b);
            addTri(m, a, d, c);
        }
    }
    return m;
}

arcmesh::Mesh makeTorus(int nu, int nv)
{
    arcmesh::Mesh m;
    const double pi = 3.14159265358979323846;
    for (int i = 0; i < nu; ++i) {
        const double u = 2.0 * pi * i / nu;
        for (int j = 0; j < nv; ++j) {
            const double v = 2.0 * pi * j / nv;
            addVert(m, (2.0 + 0.7 * std::cos(v)) * std::cos(u),
                    (2.0 + 0.7 * std::cos(v)) * std::sin(u), 0.7 * std::sin(v));
        }
    }
    auto at = [&](int i, int j) {
        const int ii = ((i % nu) + nu) % nu;
        const int jj = ((j % nv) + nv) % nv;
        return static_cast<std::uint32_t>(ii * nv + jj);
    };
    for (int i = 0; i < nu; ++i) {
        for (int j = 0; j < nv; ++j) {
            addTri(m, at(i, j), at(i + 1, j), at(i + 1, j + 1));
            addTri(m, at(i, j), at(i + 1, j + 1), at(i, j + 1));
        }
    }
    return m;
}

arcmesh::Mesh makeMobius(int nu, int nv)
{
    arcmesh::Mesh m;
    const double pi = 3.14159265358979323846;
    for (int i = 0; i < nu; ++i) {
        const double u = 2.0 * pi * i / nu;
        for (int j = 0; j < nv; ++j) {
            const double w = (j - (nv - 1) / 2.0) * 0.3;
            const double rr = 1.0 + w * std::cos(u / 2.0);
            addVert(m, rr * std::cos(u), rr * std::sin(u), w * std::sin(u / 2.0));
        }
    }
    auto at = [&](int i, int j) { return static_cast<std::uint32_t>(i * nv + j); };
    for (int i = 0; i < nu; ++i) {
        const int inext = (i + 1) % nu;
        const bool wrap = inext == 0;
        for (int j = 0; j + 1 < nv; ++j) {
            const std::uint32_t a = at(i, j);
            const std::uint32_t b = at(inext, wrap ? nv - 1 - j : j);
            const std::uint32_t c = at(inext, wrap ? nv - 2 - j : j + 1);
            const std::uint32_t d = at(i, j + 1);
            addTri(m, a, b, c);
            addTri(m, a, c, d);
        }
    }
    return m;
}

struct Rng {
    std::uint64_t s;
    std::uint64_t next()
    {
        s += 0x9e3779b97f4a7c15ull;
        std::uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    std::size_t below(std::size_t n) { return static_cast<std::size_t>(next() % n); }
};

arcmesh::Mesh permuteVertices(const arcmesh::Mesh& in, std::uint64_t seed)
{
    const std::size_t n = in.vertices.size();
    std::vector<std::uint32_t> perm(n);
    for (std::size_t i = 0; i < n; ++i) perm[i] = static_cast<std::uint32_t>(i);
    Rng rng{seed};
    for (std::size_t i = n; i > 1; --i) {
        std::swap(perm[i - 1], perm[rng.below(i)]);
    }
    arcmesh::Mesh out;
    out.vertices.resize(n);
    for (std::size_t old = 0; old < n; ++old) {
        out.vertices[perm[old]] = in.vertices[old];
    }
    out.triangles = in.triangles;
    for (auto& t : out.triangles) {
        for (auto& idx : t) idx = perm[idx];
    }
    return out;
}

arcmesh::Mesh shuffleFaces(arcmesh::Mesh in, std::uint64_t seed)
{
    Rng rng{seed};
    auto& f = in.triangles;
    for (std::size_t i = f.size(); i > 1; --i) {
        std::swap(f[i - 1], f[rng.below(i)]);
    }
    return in;
}

arcmesh::Mesh rotateFaces(arcmesh::Mesh in)
{
    for (std::size_t i = 0; i < in.triangles.size(); ++i) {
        auto& t = in.triangles[i];
        const int r = static_cast<int>(i % 3);
        std::rotate(t.begin(), t.begin() + r, t.end());
    }
    return in;
}

arcmesh::Mesh flipSome(arcmesh::Mesh in, std::size_t every)
{
    for (std::size_t i = 0; i < in.triangles.size(); ++i) {
        if (i % every == 0) std::swap(in.triangles[i][1], in.triangles[i][2]);
    }
    return in;
}

bool approx(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

} // namespace

int main()
{
    using namespace wr;
    try {
        // 1 empty vertices, empty triangles
        {
            arcmesh::Mesh m;
            auto a = compareCase("empty_both", m);
            expect("empty_both:all_zero",
                   a.vertices == 0 && a.triangles == 0 && a.edges == 0 && a.eulerCharacteristic == 0 &&
                       a.components == 0 && wr::bits(a.signedVolume) == 0);
        }
        // 2 empty vertices with triangles (baseline early return)
        {
            arcmesh::Mesh m;
            addTri(m, 0, 1, 2);
            addTri(m, 2, 1, 0);
            auto a = compareCase("empty_verts_with_tris", m);
            expect("empty_verts_with_tris:early_return",
                   a.vertices == 0 && a.triangles == 2 && a.edges == 0 && a.components == 0 &&
                       a.eulerCharacteristic == 0 && wr::bits(a.signedVolume) == 0 &&
                       a.boundaryEdgeList.empty());
        }
        // 3 vertices, no triangles
        {
            arcmesh::Mesh m;
            for (int i = 0; i < 5; ++i) addVert(m, i, 0, 0);
            auto a = compareCase("verts_no_tris", m);
            expect("verts_no_tris:zero_topology",
                   a.edges == 0 && a.components == 0 && a.eulerCharacteristic == 0 &&
                       wr::bits(a.largestComponentFaceFraction) == 0);
        }
        // 4 single triangle
        {
            arcmesh::Mesh m;
            addVert(m, 0, 0, 0); addVert(m, 1, 0, 0); addVert(m, 0, 1, 0);
            addTri(m, 0, 1, 2);
            auto a = compareCase("single_tri", m);
            expect("single_tri:open_unit",
                   a.boundaryEdges == 3 && a.edges == 3 && a.components == 1 &&
                       a.largestComponentFaces == 1 && a.componentsLe8Faces == 1 &&
                       a.eulerCharacteristic == 1);
        }
        // 5 tetra outward
        {
            arcmesh::Mesh m;
            addTetra(m, tetraPos({0, 0, 0}, 1.0), false);
            auto a = compareCase("tetra_outward", m);
            expect("tetra_outward:closed_positive",
                   a.edges == 6 && a.misorientedEdges == 0 && a.eulerCharacteristic == 2 &&
                       approx(a.signedVolume, 8.0 / 3.0, 1e-12));
        }
        // 6 tetra one face flipped
        {
            arcmesh::Mesh m;
            addTetra(m, tetraPos({0, 0, 0}, 1.0), false);
            std::swap(m.triangles[0][1], m.triangles[0][2]);
            auto a = compareCase("tetra_one_face_flipped", m);
            expect("tetra_one_face_flipped:misoriented3",
                   a.misorientedEdges == 3 && a.nonManifoldEdges == 0 && a.boundaryEdges == 0);
        }
        // 7 open sheet 5x4
        {
            auto a = compareCase("open_sheet_5x4", makeSheet(5, 4));
            expect("open_sheet_5x4:counts",
                   a.edges == 43 && a.boundaryEdges == 14 && a.eulerCharacteristic == 1 &&
                       a.components == 1 && a.boundaryEdgeList.size() == 14);
        }
        // 8 sheet permuted (vertex renumber + face shuffle + rotations)
        {
            arcmesh::Mesh m = rotateFaces(shuffleFaces(permuteVertices(makeSheet(5, 4), 42), 7));
            auto a = compareCase("open_sheet_permuted", m);
            expect("open_sheet_permuted:counts_invariant",
                   a.edges == 43 && a.boundaryEdges == 14 && a.eulerCharacteristic == 1 &&
                       a.components == 1 && a.misorientedEdges == 0 && a.nonManifoldEdges == 0);
        }
        // 9 nonmanifold shared edge (3 triangles on edge 0-1)
        {
            arcmesh::Mesh m;
            addVert(m, 0, 0, 0); addVert(m, 1, 0, 0); addVert(m, 0, 1, 0); addVert(m, 0, 0, 1);
            addVert(m, 1, 1, 1);
            addTri(m, 0, 1, 2); addTri(m, 0, 1, 3); addTri(m, 1, 0, 4);
            auto a = compareCase("nonmanifold_shared_edge", m);
            expect("nonmanifold_shared_edge:one_edge", a.nonManifoldEdges == 1);
        }
        // 10 duplicate triangles, same winding
        {
            arcmesh::Mesh m;
            addVert(m, 0, 0, 0); addVert(m, 1, 0, 0); addVert(m, 0, 1, 0);
            addTri(m, 0, 1, 2); addTri(m, 0, 1, 2);
            auto a = compareCase("duplicate_same_winding", m);
            expect("duplicate_same_winding:misoriented3",
                   a.misorientedEdges == 3 && a.boundaryEdges == 0 && a.eulerCharacteristic == 2);
        }
        // 11 duplicate triangles, opposite winding
        {
            arcmesh::Mesh m;
            addVert(m, 0, 0, 0); addVert(m, 1, 0, 0); addVert(m, 0, 1, 0);
            addTri(m, 0, 1, 2); addTri(m, 0, 2, 1);
            auto a = compareCase("duplicate_opposite_winding", m);
            expect("duplicate_opposite_winding:clean_pair",
                   a.misorientedEdges == 0 && a.boundaryEdges == 0 && a.eulerCharacteristic == 2 &&
                       wr::bits(a.signedVolume) == 0);
        }
        // 12 triple duplicate
        {
            arcmesh::Mesh m;
            addVert(m, 0, 0, 0); addVert(m, 1, 0, 0); addVert(m, 0, 1, 0);
            addTri(m, 0, 1, 2); addTri(m, 0, 1, 2); addTri(m, 0, 1, 2);
            auto a = compareCase("duplicate_triple", m);
            expect("duplicate_triple:nonmanifold3", a.nonManifoldEdges == 3 && a.misorientedEdges == 0);
        }
        // 13 repeated-index triangles mixed with tetra (denominator!)
        {
            arcmesh::Mesh m;
            addTetra(m, tetraPos({0, 0, 0}, 1.0), false);
            addVert(m, 10, 0, 0);
            addVert(m, 11, 0, 0);
            addTri(m, 4, 4, 5);
            addTri(m, 4, 5, 5);
            auto a = compareCase("repeated_mixed_with_tetra", m);
            expect("repeated_mixed:denominator_includes_repeated",
                   a.repeatedIndexTriangles == 2 && a.largestComponentFaces == 4 &&
                       wr::bits(a.largestComponentFaceFraction) ==
                           wr::bits(static_cast<double>(4) / static_cast<double>(6)) &&
                       a.eulerCharacteristic == 2);
        }
        // 14 all repeated
        {
            arcmesh::Mesh m;
            addVert(m, 0, 0, 0); addVert(m, 1, 0, 0); addVert(m, 0, 1, 0);
            addTri(m, 0, 0, 1); addTri(m, 2, 1, 1);
            auto a = compareCase("all_repeated", m);
            expect("all_repeated:zero_topology",
                   a.repeatedIndexTriangles == 2 && a.edges == 0 && a.components == 0 &&
                       a.eulerCharacteristic == 0 && wr::bits(a.signedVolume) == 0);
        }
        // 15 two disconnected tetrahedra
        {
            arcmesh::Mesh m;
            addTetra(m, tetraPos({0, 0, 0}, 1.0), false);
            addTetra(m, tetraPos({5, 0, 0}, 1.0), false);
            auto a = compareCase("two_disconnected_tetra", m);
            expect("two_disconnected_tetra:counts",
                   a.components == 2 && a.largestComponentFaces == 4 && a.componentsLe8Faces == 2 &&
                       a.eulerCharacteristic == 4);
        }
        // 16 pinch: two tetrahedra sharing exactly one vertex
        {
            arcmesh::Mesh m;
            addTetra(m, tetraPos({0, 0, 0}, 1.0), false);
            addTetra(m, tetraPos({3, 0, 0}, 0.8), false, 0);
            auto a = compareCase("pinch_shared_vertex", m);
            expect("pinch_shared_vertex:vertex_connectivity",
                   a.components == 1 && a.largestComponentFaces == 8);
        }
        // 17 pinch pair plus a disconnected tetrahedron
        {
            arcmesh::Mesh m;
            addTetra(m, tetraPos({0, 0, 0}, 1.0), false);
            addTetra(m, tetraPos({3, 0, 0}, 0.8), false, 0);
            addTetra(m, tetraPos({-5, 0, 0}, 0.5), false);
            auto a = compareCase("pinch_plus_disconnected", m);
            expect("pinch_plus_disconnected:counts",
                   a.components == 2 && a.largestComponentFaces == 8 && a.componentsLe8Faces == 2);
        }
        // 18 many tiny components plus one larger patch
        {
            arcmesh::Mesh m;
            for (int i = 0; i < 10; ++i) {
                const std::uint32_t b = static_cast<std::uint32_t>(m.vertices.size());
                addVert(m, 10.0 * i, 0, 0); addVert(m, 10.0 * i + 1, 0, 0); addVert(m, 10.0 * i, 1, 0);
                addTri(m, b, b + 1, b + 2);
            }
            arcmesh::Mesh patch = makeSheet(4, 3);
            for (auto& v : patch.vertices) {
                v.position.x += 100.0;
                m.vertices.push_back(v);
            }
            const std::uint32_t base = 30;
            for (auto& t : patch.triangles) {
                addTri(m, base + t[0], base + t[1], base + t[2]);
            }
            auto a = compareCase("tiny_components_many", m);
            expect("tiny_components_many:counts",
                   a.components == 11 && a.componentsLe8Faces == 10 && a.largestComponentFaces == 12);
        }
        // 19 cavity: outer tetra outward, inner tetra inward
        {
            arcmesh::Mesh m;
            addTetra(m, tetraPos({0, 0, 0}, 1.0), false);
            addTetra(m, tetraPos({0.1, -0.1, 0.05}, 0.5), true);
            auto a = compareCase("cavity_two_tetra", m);
            expect("cavity_two_tetra:net_volume",
                   a.components == 2 && approx(a.signedVolume, 8.0 / 3.0 - 8.0 / 24.0, 1e-12));
        }
        // 20 high-degree edge: 500 triangles on one edge
        {
            arcmesh::Mesh m;
            addVert(m, 0, 0, 0); addVert(m, 1, 0, 0);
            for (int i = 0; i < 500; ++i) {
                addVert(m, std::cos(i * 0.37), std::sin(i * 0.37), 0.3 * std::sin(i * 1.7));
            }
            for (int i = 0; i < 500; ++i) {
                addTri(m, 0, 1, static_cast<std::uint32_t>(2 + i));
            }
            auto a = compareCase("high_degree_edge_500", m);
            expect("high_degree_edge_500:counts_over_255",
                   a.nonManifoldEdges == 1 && a.edges == 1001 && a.boundaryEdges == 1000 &&
                       a.eulerCharacteristic == 1);
        }
        // 21 high-degree vertex fan (open cone disc, 360 tris)
        {
            arcmesh::Mesh m;
            addVert(m, 0, 0, 1);
            const double pi = 3.14159265358979323846;
            for (int i = 0; i < 360; ++i) {
                addVert(m, std::cos(2.0 * pi * i / 360.0), std::sin(2.0 * pi * i / 360.0), 0);
            }
            for (int i = 0; i < 360; ++i) {
                addTri(m, 0, static_cast<std::uint32_t>(1 + i),
                       static_cast<std::uint32_t>(1 + (i + 1) % 360));
            }
            auto a = compareCase("high_degree_vertex_fan_360", m);
            expect("high_degree_vertex_fan_360:counts",
                   a.boundaryEdges == 360 && a.eulerCharacteristic == 1 && a.components == 1);
        }
        // 22 Mobius strip
        {
            auto a = compareCase("mobius_strip", makeMobius(24, 4));
            expect("mobius_strip:counts",
                   a.components == 1 && a.nonManifoldEdges == 0 && a.boundaryEdges == 48 &&
                       a.eulerCharacteristic == 0);
        }
        // 23-25 UV sphere permutations, 3 seeds (no winding flips)
        {
            const arcmesh::Mesh base = makeUv(14, 28, 1.5);
            for (std::uint64_t seed : {1ull, 2ull, 3ull}) {
                arcmesh::Mesh m = rotateFaces(
                    shuffleFaces(permuteVertices(base, seed * 7919), seed * 104729));
                const std::string name = "uv_sphere_permuted_seed" + std::to_string(seed);
                auto a = compareCase(name, m);
                expect(name + ":closed_counts",
                       a.boundaryEdges == 0 && a.nonManifoldEdges == 0 && a.misorientedEdges == 0 &&
                           a.eulerCharacteristic == 2 && a.components == 1);
            }
        }
        // 26 UV sphere with scrambled windings
        {
            arcmesh::Mesh m = flipSome(makeUv(14, 28, 1.5), 3);
            auto a = compareCase("uv_sphere_scrambled_windings", m);
            expect("uv_sphere_scrambled_windings:misoriented_positive",
                   a.misorientedEdges > 0 && a.eulerCharacteristic == 2 && a.boundaryEdges == 0);
        }
        // 27 collinear (zero-area) triangle
        {
            arcmesh::Mesh m;
            addVert(m, 0, 0, 0); addVert(m, 1, 0, 0); addVert(m, 2, 0, 0);
            addTri(m, 0, 1, 2);
            auto a = compareCase("collinear_zero_area", m);
            expect("collinear_zero_area:volume_zero",
                   wr::bits(a.signedVolume) == 0 && a.boundaryEdges == 3);
        }
        // 28 coincident positions, distinct indices, tetra topology
        {
            arcmesh::Mesh m;
            addTetra(m, tetraPos({0, 0, 0}, 1.0), false);
            m.vertices[3].position = m.vertices[0].position;
            auto a = compareCase("coincident_positions_tetra", m);
            expect("coincident_positions_tetra:topology_index_based",
                   a.edges == 6 && a.eulerCharacteristic == 2 && a.components == 1);
        }
        // 29 sheet plus 50 unused vertices
        {
            arcmesh::Mesh m = makeSheet(5, 4);
            for (int i = 0; i < 50; ++i) addVert(m, 100 + i, 100, 100);
            auto a = compareCase("sheet_plus_unused_vertices", m);
            expect("sheet_plus_unused_vertices:used_excludes_unused",
                   a.eulerCharacteristic == 1 && a.components == 1 && a.edges == 43);
        }
        // 30 two triangles sharing only a vertex (pinch sheet pair)
        {
            arcmesh::Mesh m;
            addVert(m, 0, 0, 0); addVert(m, 1, 0, 0); addVert(m, 0, 1, 0); addVert(m, 2, 0, 0);
            addVert(m, 0, 2, 0);
            addTri(m, 0, 1, 2); addTri(m, 0, 3, 4);
            auto a = compareCase("vertex_pinch_two_tris", m);
            expect("vertex_pinch_two_tris:one_component", a.components == 1 && a.eulerCharacteristic == 1);
        }
        // 31 tetra all faces reversed (inward)
        {
            arcmesh::Mesh m;
            addTetra(m, tetraPos({0, 0, 0}, 1.0), true);
            auto a = compareCase("tetra_inward", m);
            expect("tetra_inward:negative_volume",
                   a.misorientedEdges == 0 && a.eulerCharacteristic == 2 &&
                       approx(a.signedVolume, -8.0 / 3.0, 1e-12));
        }
        // 32 torus (closed seam)
        {
            auto a = compareCase("torus_small_closed", makeTorus(16, 10));
            expect("torus_small_closed:counts",
                   a.boundaryEdges == 0 && a.nonManifoldEdges == 0 && a.eulerCharacteristic == 0 &&
                       a.components == 1);
        }
        // 33 duplicate positions with distinct indices: index connectivity
        {
            arcmesh::Mesh m;
            addVert(m, 0, 0, 0); addVert(m, 1, 0, 0); addVert(m, 0, 1, 0);
            addVert(m, 0, 0, 0); addVert(m, 1, 0, 0); addVert(m, 0, 1, 0);
            addTri(m, 0, 1, 2); addTri(m, 3, 4, 5);
            auto a = compareCase("duplicate_geometry_distinct_indices", m);
            expect("duplicate_geometry_distinct_indices:two_components_by_index",
                   a.components == 2 && a.eulerCharacteristic == 2);
        }
        // 34 square, consistent diagonal
        {
            arcmesh::Mesh m;
            addVert(m, 0, 0, 0); addVert(m, 1, 0, 0); addVert(m, 1, 1, 0); addVert(m, 0, 1, 0);
            addTri(m, 0, 1, 2); addTri(m, 0, 2, 3);
            auto a = compareCase("square_consistent_diag", m);
            expect("square_consistent_diag:clean", a.misorientedEdges == 0 && a.boundaryEdges == 4);
        }
        // 35 square, shared diagonal same direction
        {
            arcmesh::Mesh m;
            addVert(m, 0, 0, 0); addVert(m, 1, 0, 0); addVert(m, 1, 1, 0); addVert(m, 0, 1, 0);
            addTri(m, 0, 1, 2); addTri(m, 0, 3, 2);
            auto a = compareCase("square_same_diag", m);
            expect("square_same_diag:misoriented1", a.misorientedEdges == 1 && a.boundaryEdges == 4);
        }
        // 36 larger sheet permuted + winding flips
        {
            arcmesh::Mesh m = flipSome(
                rotateFaces(shuffleFaces(permuteVertices(makeSheet(48, 40), 12345), 6789)), 4);
            auto a = compareCase("large_sheet_permuted_flipped", m);
            expect("large_sheet_permuted_flipped:boundary_invariant",
                   a.boundaryEdges == 172 && a.eulerCharacteristic == 1 && a.components == 1);
        }
        // 37 nonfinite position (audit performs no finiteness check)
        {
            arcmesh::Mesh m;
            addTetra(m, tetraPos({0, 0, 0}, 1.0), false);
            m.vertices[0].position.x = std::numeric_limits<double>::quiet_NaN();
            auto a = compareCase("nonfinite_position_nan", m);
            expect("nonfinite_position_nan:volume_nan", std::isnan(a.signedVolume));
        }
    } catch (const std::exception& e) {
        std::cout << "FAIL exception what=" << e.what() << "\n";
        ++g_failures;
    }
    std::cout << "checks=" << g_checks << " failures=" << g_failures << "\n";
    return g_failures == 0 ? 0 : 1;
}
