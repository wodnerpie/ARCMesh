// W65 differential audit test: W64 compact TU (tools/w64_mesh_audit.cpp,
// arcmesh::auditMesh) vs the ACTUAL production TU
// (src/geometry/mesh_audit.cpp, compiled via audit_prod_wrapper.cpp as
// arcmesh::auditMeshProdImpl). Every MeshAudit field must match, doubles
// (signedVolume, largestComponentFaceFraction) bit-for-bit, and the
// boundaryEdgeList exactly. Hand-computed semantic expectations are also
// asserted so a shared misreading cannot pass silently.
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh {
// Renamed entry point of the actual production TU (see wrapper).
MeshAudit auditMeshProdImpl(const Mesh& mesh);
} // namespace arcmesh

namespace {

int g_checks = 0;
int g_failures = 0;

void expect(bool cond, const std::string& name)
{
    ++g_checks;
    if (!cond) ++g_failures;
    std::cout << (cond ? "ok " : "notok ") << name << "\n";
}

arcmesh::MeshVertex vtx(double x, double y, double z)
{
    arcmesh::MeshVertex v{};
    v.position = {x, y, z};
    return v;
}

bool sameBits(double a, double b)
{
    std::uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 8);
    std::memcpy(&ub, &b, 8);
    return ua == ub;
}

bool auditsEqual(const arcmesh::MeshAudit& a, const arcmesh::MeshAudit& b)
{
    return a.vertices == b.vertices && a.triangles == b.triangles && a.edges == b.edges &&
           a.boundaryEdges == b.boundaryEdges && a.nonManifoldEdges == b.nonManifoldEdges &&
           a.misorientedEdges == b.misorientedEdges &&
           a.repeatedIndexTriangles == b.repeatedIndexTriangles &&
           a.components == b.components && a.largestComponentFaces == b.largestComponentFaces &&
           a.componentsLe8Faces == b.componentsLe8Faces &&
           a.eulerCharacteristic == b.eulerCharacteristic &&
           sameBits(a.largestComponentFaceFraction, b.largestComponentFaceFraction) &&
           sameBits(a.signedVolume, b.signedVolume) && a.boundaryEdgeList == b.boundaryEdgeList;
}

void compare(const arcmesh::Mesh& mesh, const std::string& name,
             arcmesh::MeshAudit* prodOut = nullptr)
{
    const arcmesh::MeshAudit prod = arcmesh::auditMeshProdImpl(mesh);
    const arcmesh::MeshAudit cand = arcmesh::auditMesh(mesh);
    expect(auditsEqual(prod, cand), name + ":prod_vs_w64_all_fields_bit_exact");
    if (prodOut) *prodOut = prod;
}

arcmesh::Mesh tetra(bool flipOne)
{
    arcmesh::Mesh m;
    m.vertices = {vtx(0, 0, 0), vtx(1, 0, 0), vtx(0, 1, 0), vtx(0, 0, 1)};
    m.triangles = {{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {2, 0, 3}};
    if (flipOne) std::swap(m.triangles[2][1], m.triangles[2][2]);
    return m;
}

arcmesh::Mesh sheet(std::size_t nx, std::size_t nz)
{
    arcmesh::Mesh m;
    for (std::size_t j = 0; j <= nz; ++j)
        for (std::size_t i = 0; i <= nx; ++i)
            m.vertices.push_back(vtx(static_cast<double>(i), 0, static_cast<double>(j)));
    auto id = [&](std::size_t i, std::size_t j) { return static_cast<std::uint32_t>(j * (nx + 1) + i); };
    for (std::size_t j = 0; j < nz; ++j)
        for (std::size_t i = 0; i < nx; ++i) {
            m.triangles.push_back({id(i, j), id(i + 1, j), id(i, j + 1)});
            m.triangles.push_back({id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)});
        }
    return m;
}

} // namespace

int main()
{
    arcmesh::MeshAudit a;

    compare(arcmesh::Mesh{}, "empty_both");
    {
        arcmesh::Mesh m;
        m.vertices = {vtx(0, 0, 0), vtx(1, 0, 0)};
        compare(m, "verts_no_tris", &a);
        expect(a.vertices == 2 && a.triangles == 0 && a.edges == 0 && a.components == 0,
               "verts_no_tris:semantic");
    }
    {
        arcmesh::Mesh m;
        m.vertices = {vtx(0, 0, 0), vtx(1, 0, 0), vtx(0, 1, 0)};
        m.triangles = {{0, 1, 2}};
        compare(m, "single_triangle", &a);
        expect(a.boundaryEdges == 3 && a.components == 1 && a.largestComponentFaces == 1,
               "single_triangle:semantic");
    }
    compare(tetra(false), "tetra_outward", &a);
    expect(a.boundaryEdges == 0 && a.nonManifoldEdges == 0 && a.misorientedEdges == 0 &&
               a.components == 1 && a.eulerCharacteristic == 2 && a.signedVolume > 0,
           "tetra_outward:semantic");
    compare(tetra(true), "tetra_one_flipped", &a);
    expect(a.misorientedEdges == 3 && a.nonManifoldEdges == 0, "tetra_one_flipped:semantic");

    compare(sheet(4, 3), "open_sheet", &a);
    expect(a.boundaryEdges == 2 * (4 + 3) && a.nonManifoldEdges == 0 && a.components == 1,
           "open_sheet:semantic");

    {
        // Non-manifold: three triangles on one shared edge.
        arcmesh::Mesh m;
        m.vertices = {vtx(0, 0, 0), vtx(1, 0, 0), vtx(0, 1, 0), vtx(0, 0, 1), vtx(1, 1, 0)};
        m.triangles = {{0, 1, 2}, {1, 0, 3}, {0, 1, 4}};
        compare(m, "nonmanifold_edge", &a);
        expect(a.nonManifoldEdges == 1, "nonmanifold_edge:semantic");
    }
    {
        // Duplicate triangles (same and opposite winding).
        arcmesh::Mesh m = tetra(false);
        m.triangles.push_back(m.triangles[0]);
        m.triangles.push_back({m.triangles[0][0], m.triangles[0][2], m.triangles[0][1]});
        compare(m, "duplicate_triangles");
    }
    {
        // Repeated-index triangle: denominator check (4/6) and exclusion.
        arcmesh::Mesh m = tetra(false);
        m.vertices.push_back(vtx(5, 5, 5));
        m.triangles.push_back({0, 0, 4});
        m.triangles.push_back({4, 4, 4});
        compare(m, "repeated_index_denominator", &a);
        expect(a.repeatedIndexTriangles == 2 && a.largestComponentFaces == 4 &&
                   std::fabs(a.largestComponentFaceFraction - 4.0 / 6.0) < 1e-15,
               "repeated_index_denominator:semantic");
    }
    {
        // Two disconnected tetrahedra + vertex pinch (shared vertex = 1 comp).
        arcmesh::Mesh m = tetra(false);
        arcmesh::Mesh t2 = tetra(false);
        const std::uint32_t base = static_cast<std::uint32_t>(m.vertices.size());
        for (auto& v : t2.vertices) {
            v.position.x += 3.0;
            m.vertices.push_back(v);
        }
        for (auto& t : t2.triangles) m.triangles.push_back({t[0] + base, t[1] + base, t[2] + base});
        compare(m, "two_disconnected", &a);
        expect(a.components == 2 && a.largestComponentFaces == 4, "two_disconnected:semantic");

        arcmesh::Mesh pinch;
        pinch.vertices = {vtx(0, 0, 0), vtx(1, 0, 0), vtx(0, 1, 0), vtx(2, 0, 0), vtx(2, 1, 0)};
        pinch.triangles = {{0, 1, 2}, {0, 3, 4}};
        compare(pinch, "vertex_pinch", &a);
        expect(a.components == 1, "vertex_pinch:semantic_one_vertex_component");
    }
    {
        // Tiny components: 11 disjoint single triangles.
        arcmesh::Mesh m;
        for (int i = 0; i < 11; ++i) {
            const double x = 3.0 * i;
            const std::uint32_t b = static_cast<std::uint32_t>(m.vertices.size());
            m.vertices.push_back(vtx(x, 0, 0));
            m.vertices.push_back(vtx(x + 1, 0, 0));
            m.vertices.push_back(vtx(x, 1, 0));
            m.triangles.push_back({b, b + 1, b + 2});
        }
        compare(m, "tiny_components", &a);
        expect(a.components == 11 && a.componentsLe8Faces == 11, "tiny_components:semantic");
    }
    {
        // Permuted sheet: renumber vertices + shuffle/reverse some faces.
        arcmesh::Mesh m = sheet(6, 5);
        std::vector<std::uint32_t> perm(m.vertices.size());
        for (std::size_t i = 0; i < perm.size(); ++i) perm[i] = static_cast<std::uint32_t>(perm.size() - 1 - i);
        for (auto& v : m.vertices) (void)v;
        arcmesh::Mesh p;
        p.vertices.resize(m.vertices.size());
        for (std::size_t i = 0; i < m.vertices.size(); ++i) p.vertices[perm[i]] = m.vertices[i];
        for (std::size_t i = 0; i < m.triangles.size(); ++i) {
            auto t = m.triangles[m.triangles.size() - 1 - i];
            if (i % 2 == 0) std::swap(t[1], t[2]);
            p.triangles.push_back({perm[t[0]], perm[t[1]], perm[t[2]]});
        }
        compare(p, "permuted_sheet");
    }
    {
        // Closed UV-ish sphere grid (lat/long, seam duplicated positions are
        // distinct indices) plus scrambled windings on some faces.
        arcmesh::Mesh m;
        const int nu = 24, nv = 12;
        for (int j = 0; j <= nv; ++j) {
            const double phi = 3.141592653589793 * j / nv;
            for (int i = 0; i <= nu; ++i) {
                const double th = 2 * 3.141592653589793 * i / nu;
                m.vertices.push_back(vtx(std::sin(phi) * std::cos(th), std::cos(phi),
                                         std::sin(phi) * std::sin(th)));
            }
        }
        auto id = [&](int i, int j) { return static_cast<std::uint32_t>(j * (nu + 1) + i); };
        for (int j = 0; j < nv; ++j)
            for (int i = 0; i < nu; ++i) {
                m.triangles.push_back({id(i, j), id(i + 1, j), id(i, j + 1)});
                m.triangles.push_back({id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)});
            }
        compare(m, "uv_sphere", &a);
        arcmesh::Mesh s = m;
        for (std::size_t i = 0; i < s.triangles.size(); ++i)
            if (i % 3 == 0) std::swap(s.triangles[i][1], s.triangles[i][2]);
        compare(s, "uv_sphere_scrambled");
    }
    {
        // Collinear zero-area + NaN position (baseline has no finiteness gate).
        arcmesh::Mesh m;
        m.vertices = {vtx(0, 0, 0), vtx(1, 0, 0), vtx(2, 0, 0), vtx(0, 1, 0)};
        m.triangles = {{0, 1, 2}, {0, 1, 3}};
        compare(m, "collinear_zero_area");
        arcmesh::Mesh nanMesh = tetra(false);
        nanMesh.vertices[1].position.x = std::nan("");
        compare(nanMesh, "nan_position_bits_match");
    }
    {
        // High-degree edge: 60 triangles fanning on one edge.
        arcmesh::Mesh m;
        m.vertices = {vtx(0, 0, 0), vtx(1, 0, 0)};
        for (int i = 0; i < 60; ++i) {
            const double ang = i * 0.1;
            m.vertices.push_back(vtx(0.5, std::cos(ang), std::sin(ang)));
            const std::uint32_t c = static_cast<std::uint32_t>(m.vertices.size() - 1);
            m.triangles.push_back({0, 1, c});
        }
        compare(m, "high_degree_edge", &a);
        expect(a.nonManifoldEdges == 1, "high_degree_edge:semantic");
    }

    std::cout << "w65auditdiff checks=" << g_checks << " failures=" << g_failures << "\n";
    return g_failures == 0 ? 0 : 1;
}
