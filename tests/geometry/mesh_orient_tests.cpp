#include "geometry/mesh_audit.h"
#include "geometry/mesh_orient.h"
#include "geometry/ply.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <functional>
#include <algorithm>

namespace {

using arcmesh::FillOptions;
using arcmesh::FillResult;
using arcmesh::Mesh;
using arcmesh::MeshVertex;
using arcmesh::OrientationResult;
using arcmesh::Vec3;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void run(std::string_view name, void (*test)())
{
    test();
    std::cout << "PASS " << name << '\n';
}

MeshVertex vertex(double x, double y, double z)
{
    return MeshVertex{Vec3{x, y, z}, Vec3{0.0, 0.0, 1.0}, 1.0f};
}

// A closed octahedron: 8 triangles, watertight, outward when wound as below.
Mesh octahedron()
{
    Mesh mesh;
    mesh.vertices = {vertex(1, 0, 0), vertex(-1, 0, 0), vertex(0, 1, 0),
                     vertex(0, -1, 0), vertex(0, 0, 1), vertex(0, 0, -1)};
    mesh.triangles = {{0, 2, 4}, {2, 1, 4}, {1, 3, 4}, {3, 0, 4},
                      {2, 0, 5}, {1, 2, 5}, {3, 1, 5}, {0, 3, 5}};
    return mesh;
}

// An open box: the unit cube's 12 triangles minus the two top (z = +0.5) faces, leaving
// one boundary loop of 4 edges around the top opening.
Mesh openBox()
{
    Mesh mesh;
    mesh.vertices.resize(8);
    for (std::size_t i = 0; i < 8; ++i) {
        const double x = (i & 1u) != 0 ? 0.5 : -0.5;
        const double y = (i & 2u) != 0 ? 0.5 : -0.5;
        const double z = (i & 4u) != 0 ? 0.5 : -0.5;
        mesh.vertices[i].position = Vec3{x, y, z};
        mesh.vertices[i].normal = normalized(Vec3{x, y, z});
        mesh.vertices[i].confidence = 1.0f;
    }
    const std::array<std::array<std::uint32_t, 3>, 12> all{{
        {0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6}, {0, 1, 5}, {0, 5, 4},
        {2, 6, 7}, {2, 7, 3}, {0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5},
    }};
    // Drop the two top (z = +0.5) faces {4,5,7} and {4,7,6}, leaving one boundary loop
    // of 4 edges around the top opening.
    for (std::size_t i = 0; i < all.size(); ++i) {
        if (i == 2 || i == 3) {
            continue;
        }
        mesh.triangles.push_back(all[i]);
    }
    return mesh;
}

// Three triangles sharing one edge: non-manifold, fill must refuse.
Mesh nonManifoldFan()
{
    Mesh mesh;
    mesh.vertices = {vertex(0, 0, 0), vertex(1, 0, 0), vertex(0, 1, 0), vertex(0, -1, 0),
                     vertex(0, 0, 1)};
    mesh.triangles = {{0, 1, 2}, {0, 3, 1}, {0, 1, 4}};
    return mesh;
}


// The open box with one top corner lifted: the four-edge rim is a real-shaped, simple,
// non-planar boundary loop (the kind a noisy reconstruction produces).
Mesh openBoxNonPlanarRim()
{
    Mesh mesh = openBox();
    mesh.vertices[6].position.z = 0.8;
    return mesh;
}

// An open L-shaped prism: the top rim is a simple planar non-convex hexagon, which the
// historical planar-convex-only fill refused. Wall and bottom winding is outward.
Mesh openLPrism()
{
    const double plan[6][2] = {{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}};
    Mesh mesh;
    for (int ring = 0; ring < 2; ++ring) {
        for (int i = 0; i < 6; ++i) {
            mesh.vertices.push_back(vertex(plan[i][0], plan[i][1], ring == 0 ? 0.0 : 1.0));
        }
    }
    // bottom (normal -z): the L triangulation reversed
    const std::array<std::array<std::uint32_t, 3>, 4> bottom{{
        {0, 1, 2}, {0, 2, 3}, {0, 3, 5}, {3, 4, 5},
    }};
    for (const auto& t : bottom) {
        mesh.triangles.push_back({t[0], t[2], t[1]});
    }
    // walls between ring 0 and ring 1 (outward for a CCW plan)
    for (std::uint32_t i = 0; i < 6; ++i) {
        const std::uint32_t j = (i + 1) % 6;
        const std::uint32_t b0 = i;
        const std::uint32_t b1 = j;
        const std::uint32_t t0 = 6 + i;
        const std::uint32_t t1 = 6 + j;
        mesh.triangles.push_back({b0, b1, t1});
        mesh.triangles.push_back({b0, t1, t0});
    }
    return mesh;
}

void testFillNonPlanarSimpleLoop()
{
    const Mesh mesh = openBoxNonPlanarRim();
    FillOptions options;
    options.maxInferredAreaFraction = 0.5;
    const FillResult result = arcmesh::fillBoundaryLoops(mesh, options);
    require(result.ok, (std::string("a simple non-planar rim fills: ") + result.refusal).c_str());
    require(result.boundaryLoops == 1, "one non-planar boundary loop");
    require(result.inferredFaces == 2, "the quad ear-clips into two cap triangles");
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(result.mesh);
    require(audit.boundaryEdges == 0 && audit.nonManifoldEdges == 0 &&
                audit.misorientedEdges == 0,
            "the non-planar fill is a valid closed oriented surface");
    require(audit.signedVolume > 0.0, "the filled box is wound outward");
}

void testFillNonConvexPlanarLoop()
{
    const Mesh mesh = openLPrism();
    FillOptions options;
    options.maxInferredAreaFraction = 0.5; // the cap is 3 of 11 observed area
    const FillResult result = arcmesh::fillBoundaryLoops(mesh, options);
    require(result.ok, (std::string("a non-convex planar rim fills: ") + result.refusal).c_str());
    require(result.boundaryLoops == 1, "one non-convex boundary loop");
    require(result.inferredFaces == 4, "the L hexagon ear-clips into four cap triangles");
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(result.mesh);
    require(audit.boundaryEdges == 0 && audit.nonManifoldEdges == 0 &&
                audit.misorientedEdges == 0,
            "the non-convex fill is a valid closed oriented surface");
    require(std::fabs(audit.signedVolume - 3.0) < 1e-9, "the capped L prism has volume 3");
}

void testFillTwoDisjointShells()
{
    // Two disjoint open boxes are two loops in two closed shells. The fill must close both
    // and accept multiple non-intersecting shells instead of refusing a forest.
    Mesh mesh = openBox();
    const Mesh second = openBox();
    const std::uint32_t offset = static_cast<std::uint32_t>(mesh.vertices.size());
    for (const auto& v : second.vertices) {
        MeshVertex moved = v;
        moved.position.x += 2.0;
        mesh.vertices.push_back(moved);
    }
    for (const auto& t : second.triangles) {
        mesh.triangles.push_back({t[0] + offset, t[1] + offset, t[2] + offset});
    }
    const FillResult result = arcmesh::fillBoundaryLoops(mesh);
    require(result.ok, (std::string("two disjoint shells close: ") + result.refusal).c_str());
    require(result.boundaryLoops == 2, "two boundary loops");
    require(result.inferredFaces == 4, "two quad caps, two triangles each");
    require(result.closedComponents == 2, "two closed shells are reported");
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(result.mesh);
    require(audit.boundaryEdges == 0 && audit.nonManifoldEdges == 0 &&
                audit.misorientedEdges == 0,
            "both shells are valid closed oriented surfaces");
}

// Small disjoint triangles used to force a split tree. Each stays inside a 0.3 box, so
// spacing 0.7 keeps the bboxes disjoint.
void appendDisjointTriangles(Mesh& mesh, double x, int count, double y0, double z0)
{
    for (int i = 0; i < count; ++i) {
        const double y = y0 + 0.7 * static_cast<double>(i % 7);
        const double z = z0 + 0.7 * static_cast<double>(i / 7);
        const std::uint32_t base = static_cast<std::uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back(vertex(x, y, z));
        mesh.vertices.push_back(vertex(x + 0.3, y, z));
        mesh.vertices.push_back(vertex(x, y + 0.3, z));
        mesh.triangles.push_back({base, base + 1, base + 2});
    }
}

// 33 triangles far left, then a crossing pair and one disjoint triangle far right. The
// root median split puts the crossing pair in the true right subtree, and the left child
// is itself an interior node, so a traversal that assumes right == left + 1 misses it.
Mesh splitTreeWithRightIntersection()
{
    Mesh mesh;
    appendDisjointTriangles(mesh, -10.0, 33, 0.0, 0.0);
    // A second crossing pair in the left cluster: the buggy root traversal still reaches
    // the left subtree, so the red repro is fast=1 vs brute force=2.
    {
        const std::uint32_t leftCrossing = static_cast<std::uint32_t>(mesh.vertices.size());
        mesh.vertices.push_back(vertex(-10.0, 10.0, 10.0));
        mesh.vertices.push_back(vertex(-8.0, 10.0, 10.0));
        mesh.vertices.push_back(vertex(-10.0, 12.0, 10.0));
        mesh.vertices.push_back(vertex(-9.5, 11.0, 9.0));
        mesh.vertices.push_back(vertex(-9.5, 11.0, 11.0));
        mesh.vertices.push_back(vertex(-8.5, 11.0, 10.05));
        mesh.triangles.push_back({leftCrossing, leftCrossing + 1, leftCrossing + 2});
        mesh.triangles.push_back({leftCrossing + 3, leftCrossing + 4, leftCrossing + 5});
    }
    const std::uint32_t crossing = static_cast<std::uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back(vertex(10.0, 0.0, 0.0));   // A
    mesh.vertices.push_back(vertex(12.0, 0.0, 0.0));
    mesh.vertices.push_back(vertex(10.0, 2.0, 0.0));
    mesh.vertices.push_back(vertex(10.5, 1.0, -1.0));  // B pierces A's interior
    mesh.vertices.push_back(vertex(10.5, 1.0, 1.0));
    mesh.vertices.push_back(vertex(11.5, 1.0, 0.05));
    mesh.triangles.push_back({crossing, crossing + 1, crossing + 2});
    mesh.triangles.push_back({crossing + 3, crossing + 4, crossing + 5});
    appendDisjointTriangles(mesh, 10.0, 1, 3.0, 3.0);
    return mesh;
}

void testAuditMatchesBruteForceOnSplitTree()
{
    const Mesh mesh = splitTreeWithRightIntersection();
    FillOptions options;
    const arcmesh::ObservedAudit fast = arcmesh::auditObservedEmbedding(mesh, options, false);
    const arcmesh::ObservedAudit slow = arcmesh::auditObservedEmbedding(mesh, options, true);
    require(fast.complete && slow.complete, "both audits complete");
    require(!fast.invalidIndices && !slow.invalidIndices, "fixture indices are valid");
    require(fast.candidatePairs == slow.candidatePairs,
            (std::string("BVH pair enumeration equals brute force: ") +
             std::to_string(fast.candidatePairs) + " vs " +
             std::to_string(slow.candidatePairs)).c_str());
    require(slow.intersections == 2, (std::string("brute force crossings: ") + std::to_string(slow.intersections)).c_str());
    require(fast.intersections == slow.intersections,
            (std::string("BVH finds the right-subtree crossing: ") +
             std::to_string(fast.intersections) + " vs " +
             std::to_string(slow.intersections)).c_str());
}

void testAuditEarlyAbortOnPairWorkLimit()
{
    const Mesh mesh = splitTreeWithRightIntersection();
    FillOptions options;
    options.maxCandidatePairs = 1;
    const arcmesh::ObservedAudit audit = arcmesh::auditObservedEmbedding(mesh, options, false);
    require(!audit.complete, "a pair-work limit aborts the audit as incomplete");
    require(audit.candidatePairs == 1, "work stops at the configured limit");
    const FillResult result = arcmesh::fillBoundaryLoops(mesh, options);
    require(!result.ok, "an incomplete audit refuses the fill");
    require(result.refusal.find("broadphase") != std::string::npos,
            (std::string("refusal names the broadphase bound: ") + result.refusal).c_str());
}

void testFillRefusesNonincidentCoplanarOverlap()
{
    Mesh mesh;
    mesh.vertices = {vertex(0, 0, 0), vertex(2, 0, 0), vertex(0, 2, 0),
                     vertex(0.4, 0.4, 0), vertex(1.4, 0.4, 0), vertex(0.4, 1.4, 0)};
    mesh.triangles = {{0, 1, 2}, {3, 4, 5}};
    FillOptions options;
    options.maxInferredAreaFraction = 100.0;
    const FillResult result = arcmesh::fillBoundaryLoops(mesh, options);
    require(!result.ok, "a nonincident coplanar overlap must be refused");
    require(result.refusal.find("observed face pairs are invalid") != std::string::npos,
            (std::string("refusal names the overlap: ") + result.refusal).c_str());
}

void testFillRefusesNonincidentPointContact()
{
    // The same position is used by two faces through DIFFERENT vertex indices, so the pair
    // shares no index. Only a nonincident contact check can see this.
    Mesh mesh;
    mesh.vertices = {vertex(0, 0, 0), vertex(2, 0, 0), vertex(0, 2, 0),
                     vertex(2, 0, 0), vertex(3, 0, 0), vertex(2, 1, 0)};
    mesh.triangles = {{0, 1, 2}, {3, 4, 5}};
    FillOptions options;
    options.maxInferredAreaFraction = 100.0;
    const FillResult result = arcmesh::fillBoundaryLoops(mesh, options);
    require(!result.ok, "a nonincident point contact must be refused");
    require(result.refusal.find("nonincident contact") != std::string::npos,
            (std::string("refusal names the nonincident contact: ") + result.refusal).c_str());
    const arcmesh::ObservedAudit audit = arcmesh::auditObservedEmbedding(mesh, options, true);
    require(audit.nonincidentContacts == 1, "the contact is counted once by brute force");
}

void testFillRefusesMalformedIndex()
{
    Mesh mesh = openBox();
    mesh.triangles.push_back({0, 1, 9999});
    const FillResult result = arcmesh::fillBoundaryLoops(mesh);
    require(!result.ok, "a malformed face index must be refused");
    require(result.refusal.find("outside the vertex array") != std::string::npos,
            (std::string("refusal names the bad index: ") + result.refusal).c_str());
    const arcmesh::ObservedAudit audit = arcmesh::auditObservedEmbedding(mesh);
    require(audit.invalidIndices, "the audit flags the malformed index");
    bool threw = false;
    try {
        (void)arcmesh::orientMeshConsistent(mesh);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "orientation fails closed on a malformed index");
}


void testFillRefusesDuplicateFace()
{
    Mesh mesh = openBox();
    mesh.triangles.push_back(mesh.triangles[0]); // same three vertices again
    FillOptions options;
    options.maxInferredAreaFraction = 100.0;
    const FillResult result = arcmesh::fillBoundaryLoops(mesh, options);
    require(!result.ok, "a duplicate observed face must be refused");
    require(result.refusal.find("duplicate face") != std::string::npos,
            (std::string("refusal names the duplicate: ") + result.refusal).c_str());
    const arcmesh::ObservedAudit audit = arcmesh::auditObservedEmbedding(mesh, options, true);
    require(audit.duplicateFacePairs == 1, "the duplicate pair is counted once");
}

void testFillRefusesNeedleCrossing()
{
    // A needle pierces a large triangle with a footprint of ~1e-6, far below the physical
    // tolerance, but its depth is ~1. Requiring the in-plane overlap to exceed the band
    // would silently pass this; the conservative rule must not.
    Mesh mesh;
    mesh.vertices = {vertex(0, 0, 0), vertex(10, 0, 0), vertex(0, 10, 0),
                     vertex(0.1, 0.1, -1.0), vertex(0.1, 0.100001, 1.0),
                     vertex(0.100001, 0.1, 1.0)};
    mesh.triangles = {{0, 1, 2}, {3, 4, 5}};
    FillOptions options;
    options.maxInferredAreaFraction = 100.0;
    const FillResult result = arcmesh::fillBoundaryLoops(mesh, options);
    require(!result.ok, "a deep needle crossing must be refused");
    require(result.refusal.find("observed face pairs are invalid") != std::string::npos,
            (std::string("refusal names the crossing: ") + result.refusal).c_str());
}

void testCapQueryReachesRightSubtreeIntersection()
{
    // The open box and its crossing wall sit in the true right subtree behind 40 far-left
    // triangles. The cap-vs-observed query must reach them; a query that uses left + 1
    // would look at the left subtree's descendants and miss the wall.
    Mesh mesh = openBox();
    appendDisjointTriangles(mesh, -10.0, 40, 0.0, 0.0);
    const std::uint32_t wall = static_cast<std::uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back(vertex(0.1, -0.1, 0.2));
    mesh.vertices.push_back(vertex(0.1, 0.1, 0.2));
    mesh.vertices.push_back(vertex(0.1, 0.0, 0.8));
    mesh.triangles.push_back({wall, wall + 1, wall + 2});
    FillOptions options;
    options.maxInferredAreaFraction = 100.0;
    const FillResult result = arcmesh::fillBoundaryLoops(mesh, options);
    require(!result.ok, "a cap crossing an observed face in the right subtree is refused");
    require(result.capIntersections > 0, "the cap query found the crossing");
    require(result.refusal.find("cap intersections") != std::string::npos,
            (std::string("refusal names the cap intersection [") + result.refusal + "]").c_str());
}

void testOrientClosedShapeIsUnchanged()
{
    const Mesh mesh = octahedron();
    const OrientationResult result = arcmesh::orientMeshConsistent(mesh);
    require(result.flippedFaces == 0, "a consistently wound closed mesh must not be flipped");
    require(result.misorientedEdgesBefore == 0, "octahedron should start consistent");
    require(result.misorientedEdgesAfter == 0, "octahedron must stay consistent");
    require(result.nonManifoldEdges == 0, "octahedron has no non-manifold edges");
    require(result.components == 1, "octahedron is one component");
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(result.mesh);
    require(audit.boundaryEdges == 0 && audit.nonManifoldEdges == 0, "octahedron stays closed");
    require(audit.signedVolume > 0.0, "outward winding keeps a positive signed volume");
}

void testOrientFixesInconsistentWinding()
{
    Mesh mesh = octahedron();
    // flip one face against its neighbours: 3 misoriented edges
    std::swap(mesh.triangles[0][1], mesh.triangles[0][2]);
    const OrientationResult result = arcmesh::orientMeshConsistent(mesh);
    require(result.misorientedEdgesBefore == 3, "one flipped face gives 3 misoriented edges");
    require(result.misorientedEdgesAfter == 0, "orientation pass must remove them");
    require(result.flippedFaces >= 1, "at least the flipped face is flipped back");
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(result.mesh);
    require(audit.signedVolume > 0.0, "component keeps outward orientation via vertex normals");
    // every face agrees with its (recomputed) vertex normals now
    for (const auto& t : result.mesh.triangles) {
        const Vec3& a = result.mesh.vertices[t[0]].position;
        const Vec3& b = result.mesh.vertices[t[1]].position;
        const Vec3& c = result.mesh.vertices[t[2]].position;
        const Vec3 geometric = arcmesh::cross(b - a, c - a);
        const Vec3 vote = result.mesh.vertices[t[0]].normal + result.mesh.vertices[t[1]].normal +
                          result.mesh.vertices[t[2]].normal;
        require(arcmesh::dot(geometric, vote) > 0.0, "face must agree with its vertex normals");
    }
}

void testFillClosedControlAddsNothing()
{
    const FillResult result = arcmesh::fillBoundaryLoops(octahedron());
    require(result.ok, "a closed mesh fills trivially");
    require(result.inferredFaces == 0, "no inferred faces on a closed mesh");
    require(result.boundaryEdgesAfter == 0, "still closed");
    require(result.mesh.triangles.size() == 8, "mesh unchanged");
}

void testFillOpenBoxIsBoundedLabelledAndClosed()
{
    const Mesh mesh = openBox();
    const FillResult result = arcmesh::fillBoundaryLoops(mesh);
    require(result.ok, (std::string("a 4-edge boundary loop over empty space is fillable: ") +
                        result.refusal).c_str());
    require(result.boundaryLoops == 1, "one boundary loop");
    require(result.filledLoops == 1, "the loop is filled");
    require(result.inferredFaces == 2, "a quad loop ear-clips into 2 triangles");
    require(result.inferred.size() == result.mesh.triangles.size(), "one flag per face");
    require(result.mesh.triangles.size() == 12, "observed 10 + inferred 2");
    for (std::size_t f = 0; f < 10; ++f) {
        require(result.inferred[f] == 0, "observed faces stay observed");
        require(result.mesh.triangles[f] == mesh.triangles[f], "observed faces unchanged");
    }
    for (std::size_t f = 10; f < 12; ++f) {
        require(result.inferred[f] == 1, "fill faces flagged inferred");
    }
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(result.mesh);
    require(audit.boundaryEdges == 0, "filled mesh is closed");
    require(audit.nonManifoldEdges == 0, "filled mesh is manifold");
    require(audit.misorientedEdges == 0, "fill is orientation-consistent with the surface");
    require(std::fabs(audit.signedVolume - 1.0) < 1e-9, "the capped box has volume 1");
    require(std::fabs(result.inferredArea - 1.0) < 1e-12, "the cap has the top face's area");
    require(result.capIntersections == 0, "no cap intersections on a clean hole");
}

void testFillRefusesNonManifold()
{
    const FillResult result = arcmesh::fillBoundaryLoops(nonManifoldFan());
    require(!result.ok, "non-manifold mesh must be refused");
    require(result.refusal.find("non-manifold") != std::string::npos,
            "refusal names the non-manifold edges");
    require(result.nonManifoldEdges == 1, "one non-manifold edge counted");
}

void testFillRefusesOversizedLoop()
{
    // An open prism (100-gon rim at z = 1, walls and bottom, no top): the rim is one
    // planar convex boundary loop of 100 edges.
    const std::size_t n = 100;
    Mesh mesh;
    for (std::size_t i = 0; i < n; ++i) {
        const double angle = 2.0 * 3.14159265358979323846 * static_cast<double>(i) / n;
        mesh.vertices.push_back(vertex(std::cos(angle), std::sin(angle), 0.0)); // bottom rim
        mesh.vertices.push_back(vertex(std::cos(angle), std::sin(angle), 1.0)); // top rim
    }
    // vertices are interleaved: 2i = bottom rim i, 2i+1 = top rim i
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t b0 = static_cast<std::uint32_t>(2 * i);
        const std::uint32_t b1 = static_cast<std::uint32_t>(2 * ((i + 1) % n));
        const std::uint32_t t0 = b0 + 1;
        const std::uint32_t t1 = b1 + 1;
        mesh.triangles.push_back({b0, b1, t1}); // wall
        mesh.triangles.push_back({b0, t1, t0}); // wall
    }
    for (std::size_t i = 1; i + 1 < n; ++i) {
        mesh.triangles.push_back({0, static_cast<std::uint32_t>(2 * (i + 1)),
                                  static_cast<std::uint32_t>(2 * i)}); // bottom fan
    }
    const FillResult result = arcmesh::fillBoundaryLoops(mesh);
    require(!result.ok, "a 100-edge loop exceeds the default bound of 64");
    require(result.refusal.find("exceeds the fill bound") != std::string::npos,
            "refusal states the bound");
    // with a raised bound the same rim caps cleanly: planar convex loop over empty space
    FillOptions relaxed;
    relaxed.maxLoopEdges = 128;
    relaxed.maxInferredAreaFraction = 1.0; // the rim cap is ~1/3 of the prism area
    const FillResult filled = arcmesh::fillBoundaryLoops(mesh, relaxed);
    require(filled.ok, (std::string("relaxed bound fills the rim: ") + filled.refusal).c_str());
    require(filled.inferredFaces == n - 2, "the rim ear-clips into n-2 cap triangles");
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(filled.mesh);
    require(audit.boundaryEdges == 0 && audit.nonManifoldEdges == 0 &&
                audit.misorientedEdges == 0,
            "the capped prism is a valid closed oriented surface");
}

void testFillRefusesPinchedBoundary()
{
    // two triangles touching only at vertex 0: the boundary passes through vertex 0
    // twice (degree 4), so the boundary is not a set of simple loops and must be refused
    Mesh mesh;
    mesh.vertices = {vertex(0, 0, 0), vertex(1, 0, 0), vertex(0, 1, 0),
                     vertex(-1, 0, 0), vertex(0, -1, 0)};
    mesh.triangles = {{0, 1, 2}, {0, 3, 4}};
    const FillResult result = arcmesh::fillBoundaryLoops(mesh);
    require(!result.ok, "a pinched boundary is ambiguous and must be refused");
    require(result.refusal.find("pinch") != std::string::npos,
            (std::string("refusal names the pinch: ") + result.refusal).c_str());
    require(result.pinchedBoundaryVertices == 1, "one pinched boundary vertex counted");
}

void testFillRefusesCapCrossingObservedSurface()
{
    // The open box plus a stray wall triangle lying across the top opening: the cap's
    // edges pass through that observed face, so the closed result would be
    // self-intersecting and the fill must be refused fail-closed.
    Mesh mesh = openBox();
    const std::uint32_t w0 = static_cast<std::uint32_t>(mesh.vertices.size());
    // A vertical wall inside the top opening (plane x = 0.1), not touching the box walls
    // and not coplanar with the cap: the cap crosses it, while the observed audit has no
    // nonincident contact to refuse first.
    mesh.vertices.push_back(vertex(0.1, -0.1, 0.2));
    mesh.vertices.push_back(vertex(0.1, 0.1, 0.2));
    mesh.vertices.push_back(vertex(0.1, 0.0, 0.8));
    mesh.triangles.push_back({w0, w0 + 1, w0 + 2});
    FillOptions options;
    options.maxInferredAreaFraction = 100.0; // isolate the intersection check
    const FillResult result = arcmesh::fillBoundaryLoops(mesh, options);
    require(!result.ok, "a cap crossing observed geometry must be refused");
    require(result.refusal.find("cap intersections") != std::string::npos,
            (std::string("refusal names the cap intersection [") + result.refusal + "]").c_str());
    require(result.capIntersections > 0, "intersection probes fired");
}

void testFillRefusesClosedNonManifoldMesh()
{
    // Already closed but invalid: a tetrahedron glued onto one octahedron face makes
    // that face's edges non-manifold with zero boundary edges. Watertight must refuse
    // rather than certify an invalid closed mesh.
    Mesh mesh = octahedron();
    mesh.vertices.push_back(vertex(0, 0, 2)); // apex above the top face's plane
    // Two new faces over existing edges 0-2 and 1-2 make those edges incidence 3 while
    // staying distinct from every octahedron face (no duplicate-face shortcut).
    mesh.triangles.push_back({0, 2, 6});
    mesh.triangles.push_back({1, 2, 6});
    const FillResult result = arcmesh::fillBoundaryLoops(mesh);
    require(!result.ok, "a closed non-manifold mesh must be refused, not certified");
    require(result.refusal.find("non-manifold") != std::string::npos,
            (std::string("refusal says why [") + result.refusal + "]").c_str());
}

void testFillLiftsFlatPouchIntoTent()
{
    // A single observed triangle cannot be capped in its own plane: that would be a
    // double-sided sheet. The supported closure lifts the cap apex outward into a shallow
    // tent, which is a genuine closed embedded solid (a tetrahedron) with every added face
    // labelled inferred. With lifting disabled the historical coplanar refusal is kept.
    Mesh mesh;
    mesh.vertices = {vertex(0, 0, 0), vertex(1, 0, 0), vertex(0, 1, 0)};
    mesh.triangles = {{0, 1, 2}};
    FillOptions options;
    options.maxInferredAreaFraction = 100.0;
    const FillResult result = arcmesh::fillBoundaryLoops(mesh, options);
    require(result.ok, (std::string("a single-triangle shard closes as a lifted tent: ") +
                        result.refusal).c_str());
    require(result.liftedLoops == 1, "the loop was closed by a lifted cap");
    require(result.inferredFaces == 3, "a tent over a triangle adds 3 inferred faces");
    require(result.inferred[0] == 0, "the observed triangle stays observed");
    for (std::size_t f = 1; f < result.inferred.size(); ++f) {
        require(result.inferred[f] == 1, "tent faces flagged inferred");
    }
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(result.mesh);
    require(audit.boundaryEdges == 0 && audit.nonManifoldEdges == 0 &&
                audit.misorientedEdges == 0,
            "the tented shard is a valid closed oriented surface");
    require(audit.signedVolume > 0.0, "the tent is wound outward");
    FillOptions flatOnly;
    flatOnly.maxInferredAreaFraction = 100.0;
    flatOnly.allowLiftedCaps = false;
    const FillResult refused = arcmesh::fillBoundaryLoops(mesh, flatOnly);
    require(!refused.ok, "with lifting disabled the flat pouch is still refused");
    require(refused.capIntersections > 0, "the coplanar overlap probe fired");
    require(refused.refusal.find("coplanar") != std::string::npos ||
                refused.refusal.find("embedded") != std::string::npos ||
                refused.refusal.find("lifted") != std::string::npos,
            "refusal names the non-embedded closure");
}

void testFillRefusesObservedVertexInsideCap()
{
    // Open box whose top opening contains a stray observed vertex projecting into the
    // cap interior (a small tilted triangle inside the cap): edge rays miss it, the
    // projection test must refuse.
    Mesh mesh = openBox();
    const std::uint32_t w0 = static_cast<std::uint32_t>(mesh.vertices.size());
    mesh.vertices.push_back(vertex(0.1, 0.1, 0.55));
    mesh.vertices.push_back(vertex(-0.1, 0.1, 0.45));
    mesh.vertices.push_back(vertex(0.0, -0.1, 0.6));
    mesh.triangles.push_back({w0, w0 + 1, w0 + 2});
    FillOptions options;
    options.maxInferredAreaFraction = 100.0;
    const FillResult result = arcmesh::fillBoundaryLoops(mesh, options);
    require(!result.ok, "an observed vertex piercing the cap interior must be refused");
    require(result.capIntersections > 0, "the interior-piercing probe fired");
}

void testFillRefusesInwardClosedComponent()
{
    // Already closed (no boundary at all, so the cap branch never runs) but wound
    // inward: the per-component outwardness certificate must refuse it.
    Mesh mesh = octahedron();
    for (auto& t : mesh.triangles) {
        std::swap(t[1], t[2]);
    }
    const FillResult result = arcmesh::fillBoundaryLoops(mesh);
    require(!result.ok, "an inward-wound closed mesh must be refused");
    require(result.refusal.find("outward") != std::string::npos, "refusal names outwardness");
}

void testFillRefusesObservedObservedIntersection()
{
    // Two squares crossing in 3D (one in z=0, one in y=0), no shared vertices: the
    // observed mesh already self-intersects along a line. Must be refused by the
    // observed-observed audit, not filled over.
    Mesh mesh;
    mesh.vertices = {
        vertex(0, 0, 0), vertex(2, 0, 0), vertex(2, 2, 0), vertex(0, 2, 0),       // z=0 square
        vertex(0.5, 0, -1), vertex(1.5, 0, -1), vertex(1.5, 0, 1), vertex(0.5, 0, 1), // y=0 square
    };
    mesh.triangles = {{0, 1, 2}, {0, 2, 3}, {4, 6, 5}, {4, 7, 6}};
    FillOptions options;
    options.maxInferredAreaFraction = 100.0;
    const FillResult result = arcmesh::fillBoundaryLoops(mesh, options);
    require(!result.ok, "a self-intersecting observed mesh must be refused");
    require(result.refusal.find("observed face pairs are invalid") != std::string::npos,
            (std::string("refusal names the observed-observed intersection: ") + result.refusal)
                .c_str());
}

void testFillRefusesSharedVertexCoplanarOverlap()
{
    // tri2 shares only vertex 0 with tri1 and lies inside it, coplanar: a positive-area
    // overlap beyond the shared vertex. Skipping every vertex-sharing pair (the old
    // audit) accepted this; the shared-feature audit must refuse it.
    Mesh mesh;
    mesh.vertices = {
        vertex(0, 0, 0), vertex(2, 0, 0), vertex(0, 2, 0),          // tri1, z=0
        vertex(1, 0.5, 0), vertex(0.5, 1, 0),                       // tri2 inside tri1, shares vertex 0
    };
    mesh.triangles = {{0, 1, 2}, {0, 3, 4}};
    FillOptions options;
    options.maxInferredAreaFraction = 100.0;
    const FillResult result = arcmesh::fillBoundaryLoops(mesh, options);
    require(!result.ok, "a coplanar overlap beyond a shared vertex must be refused");
    require(result.refusal.find("observed face pairs are invalid") != std::string::npos,
            (std::string("refusal names the observed-observed intersection: ") + result.refusal)
                .c_str());
}

void testFillRefusesSharedVertexCrossing()
{
    // tri2 shares only vertex 0 with the z=0 tri1 and pierces through tri1's interior:
    // a positive-length crossing beyond the shared vertex. Must be refused.
    Mesh mesh;
    mesh.vertices = {
        vertex(0, 0, 0), vertex(2, 0, 0), vertex(0, 2, 0),            // tri1, z=0
        vertex(1.5, 0.5, 1), vertex(0.5, 1.5, -1),                    // tri2 pierces tri1
    };
    mesh.triangles = {{0, 1, 2}, {0, 3, 4}};
    FillOptions options;
    options.maxInferredAreaFraction = 100.0;
    const FillResult result = arcmesh::fillBoundaryLoops(mesh, options);
    require(!result.ok, "a crossing beyond a shared vertex must be refused");
    require(result.refusal.find("observed face pairs are invalid") != std::string::npos,
            (std::string("refusal names the observed-observed intersection: ") + result.refusal)
                .c_str());
}

void testFillRefusesSharedEdgeCoplanarOverlap()
{
    // tri1 and tri2 share the edge 0-1, are coplanar (z=0), and lie on the same side, so
    // tri2 overlaps tri1 in positive area beyond the shared edge. Must be refused.
    Mesh mesh;
    mesh.vertices = {
        vertex(0, 0, 0), vertex(2, 0, 0), vertex(1, 1, 0), vertex(1, 0.5, 0),
    };
    mesh.triangles = {{0, 1, 2}, {0, 1, 3}};
    FillOptions options;
    options.maxInferredAreaFraction = 100.0;
    const FillResult result = arcmesh::fillBoundaryLoops(mesh, options);
    require(!result.ok, "a coplanar same-side overlap beyond a shared edge must be refused");
    require(result.refusal.find("observed face pairs are invalid") != std::string::npos,
            (std::string("refusal names the observed-observed intersection: ") + result.refusal)
                .c_str());
}

void testFillRefusesPinchedClosedVertex()
{
    // Two outward tetrahedra sharing exactly one apex vertex: every edge is manifold
    // (2 faces), the mesh is closed, each component has positive volume - but the
    // shared vertex's link is two disjoint cycles (pinched). Must be refused by the
    // vertex-link gate.
    auto tetra = [](const Vec3& apex, const Vec3& b1, const Vec3& b2, const Vec3& b3,
                    std::uint32_t base, Mesh& mesh) {
        mesh.vertices.push_back({apex, Vec3{0, 0, 1}, 1.0f});
        mesh.vertices.push_back({b1, Vec3{0, 0, 1}, 1.0f});
        mesh.vertices.push_back({b2, Vec3{0, 0, 1}, 1.0f});
        mesh.vertices.push_back({b3, Vec3{0, 0, 1}, 1.0f});
        const std::uint32_t a = base;
        mesh.triangles.push_back({a, a + 2, a + 1});
        mesh.triangles.push_back({a, a + 1, a + 3});
        mesh.triangles.push_back({a, a + 3, a + 2});
        mesh.triangles.push_back({a + 1, a + 2, a + 3});
    };
    Mesh mesh;
    tetra(Vec3{0, 0, 2}, Vec3{1, 1, 0}, Vec3{-1, 1, 0}, Vec3{0, -1, 0}, 0, mesh);
    // second tetra sharing apex vertex 0
    const std::uint32_t base = static_cast<std::uint32_t>(mesh.vertices.size());
    mesh.vertices[0] = mesh.vertices[0]; // apex stays shared
    mesh.vertices.push_back({Vec3{3, 0, 2}, Vec3{0, 0, 1}, 1.0f});
    mesh.vertices.push_back({Vec3{4, 1, 0}, Vec3{0, 0, 1}, 1.0f});
    mesh.vertices.push_back({Vec3{2, 1, 0}, Vec3{0, 0, 1}, 1.0f});
    mesh.vertices.push_back({Vec3{3, -1, 0}, Vec3{0, 0, 1}, 1.0f});
    mesh.triangles.push_back({0, base + 2, base + 1});
    mesh.triangles.push_back({0, base + 1, base + 3});
    mesh.triangles.push_back({0, base + 3, base + 2});
    mesh.triangles.push_back({base + 1, base + 2, base + 3});
    // ensure both tetras are outward
    if (arcmesh::auditMesh(mesh).signedVolume <= 0.0) {
        for (auto& t : mesh.triangles) {
            std::swap(t[1], t[2]);
        }
    }
    const arcmesh::MeshAudit pre = arcmesh::auditMesh(mesh);
    require(pre.boundaryEdges == 0 && pre.nonManifoldEdges == 0,
            "fixture is closed and edge-manifold");
    const FillResult result = arcmesh::fillBoundaryLoops(mesh);
    require(!result.ok, "an edge-manifold but pinched closed vertex must be refused");
    require(result.refusal.find("pinched") != std::string::npos,
            (std::string("refusal names the pinched vertex link: ") + result.refusal).c_str());
}

} // namespace

int main(int argc, char** argv)
{
    if (argc >= 3 && std::string_view(argv[1]) == "--fill-relaxed") {
        // Diagnostic only: relax the product bounds to expose the next geometric gate.
        // This never certifies an output; the product run keeps the default limits.
        FillOptions fillOptions;
        fillOptions.maxLoopEdges = 100000;
        fillOptions.maxInferredAreaFraction = 1000.0;
        fillOptions.maxInferredFaces = 1000000;
        int firstPath = 2;
        if (argc >= 5 && std::string_view(argv[2]) == "--tolerance") {
            fillOptions.geometricTolerance = std::stod(argv[3]);
            firstPath = 4;
        }
        for (int index = firstPath; index < argc; ++index) {
            const arcmesh::PlyReadResult read = arcmesh::readPly(argv[index]);
            const arcmesh::OrientationResult oriented = arcmesh::orientMeshConsistent(read.mesh);
            const FillResult r = arcmesh::fillBoundaryLoops(oriented.mesh, fillOptions);
            std::cout << "{\"path\":\"" << argv[index] << "\",\"ok\":"
                      << (r.ok ? "true" : "false") << ",\"loops\":" << r.boundaryLoops
                      << ",\"filled\":" << r.filledLoops << ",\"inferred\":" << r.inferredFaces
                      << ",\"lifted\":" << r.liftedLoops << ",\"pinched\":"
                      << r.pinchedBoundaryVertices << ",\"inferred_area\":" << r.inferredArea
                      << ",\"observed_area\":" << r.observedArea
                      << ",\"cap_intersections\":" << r.capIntersections
                      << ",\"refusal\":\"" << r.refusal << "\"}\n";
        }
        return 0;
    }
    if (argc >= 3 && std::string_view(argv[1]) == "--fill") {
        // Evidence-only diagnostic: run the full fill gate on a real PLY. An optional
        // --tolerance T TIGHTENS the audit band to inspect the next gate after a known
        // near-contact; it is never used to certify anything.
        int firstPath = 2;
        FillOptions fillOptions;
        if (argc >= 5 && std::string_view(argv[2]) == "--tolerance") {
            fillOptions.geometricTolerance = std::stod(argv[3]);
            firstPath = 4;
        }
        for (int index = firstPath; index < argc; ++index) {
            const arcmesh::PlyReadResult read = arcmesh::readPly(argv[index]);
            const arcmesh::OrientationResult oriented = arcmesh::orientMeshConsistent(read.mesh);
            const FillResult r = arcmesh::fillBoundaryLoops(oriented.mesh, fillOptions);
            std::cout << "{\"path\":\"" << argv[index] << "\",\"ok\":"
                      << (r.ok ? "true" : "false") << ",\"loops\":" << r.boundaryLoops
                      << ",\"filled\":" << r.filledLoops
                      << ",\"inferred\":" << r.inferredFaces
                      << ",\"lifted\":" << r.liftedLoops
                      << ",\"pinched\":" << r.pinchedBoundaryVertices
                      << ",\"inferred_area\":" << r.inferredArea
                      << ",\"observed_area\":" << r.observedArea
                      << ",\"cap_intersections\":" << r.capIntersections
                      << ",\"tolerance\":" << r.tolerance
                      << ",\"refusal\":\"" << r.refusal << "\"}\n";
        }
        return 0;
    }
    if (argc >= 3 && std::string_view(argv[1]) == "--census") {
        // Evidence-only diagnostic: measure a real PLY with the same audit the fill runs.
        for (int index = 2; index < argc; ++index) {
            const arcmesh::PlyReadResult read = arcmesh::readPly(argv[index]);
            const arcmesh::MeshAudit meshAudit = arcmesh::auditMesh(read.mesh);
            const arcmesh::ObservedAudit observed = arcmesh::auditObservedEmbedding(read.mesh);
            // Boundary degree and vertex-link fan census (evidence).
            std::unordered_map<std::uint64_t, int> edgeIncidence;
            std::unordered_map<std::uint32_t, int> boundaryDegree;
            for (const auto& t : read.mesh.triangles) {
                for (int k = 0; k < 3; ++k) {
                    const std::uint32_t a = t[k];
                    const std::uint32_t b = t[(k + 1) % 3];
                    ++edgeIncidence[(static_cast<std::uint64_t>(std::min(a, b)) << 32) |
                                    std::max(a, b)];
                }
            }
            for (const auto& [key, count] : edgeIncidence) {
                if (count == 1) {
                    ++boundaryDegree[static_cast<std::uint32_t>(key >> 32)];
                    ++boundaryDegree[static_cast<std::uint32_t>(key & 0xffffffffu)];
                }
            }
            std::unordered_map<std::uint32_t, std::vector<std::pair<std::uint32_t, std::uint32_t>>>
                links;
            for (const auto& t : read.mesh.triangles) {
                for (int k = 0; k < 3; ++k) {
                    links[t[k]].push_back({t[(k + 2) % 3], t[(k + 1) % 3]});
                }
            }
            std::size_t pinchedBoundary = 0;
            std::size_t pinchedInterior = 0;
            std::size_t badBoundaryDegree = 0;
            for (const auto& [vertex, linkEdges] : links) {
                const auto degreeIt = boundaryDegree.find(vertex);
                const bool onBoundary = degreeIt != boundaryDegree.end();
                if (onBoundary && degreeIt->second != 2) {
                    ++badBoundaryDegree;
                }
                std::unordered_map<std::uint32_t, std::uint32_t> parent;
                const std::function<std::uint32_t(std::uint32_t)> find =
                    [&](std::uint32_t node) -> std::uint32_t {
                    auto it = parent.find(node);
                    if (it == parent.end()) {
                        parent[node] = node;
                        return node;
                    }
                    if (it->second != node) {
                        it->second = find(it->second);
                    }
                    return it->second;
                };
                for (const auto& edge : linkEdges) {
                    const std::uint32_t ra = find(edge.first);
                    const std::uint32_t rb = find(edge.second);
                    if (ra != rb) {
                        parent[ra] = rb;
                    }
                }
                std::size_t fans = 0;
                for (const auto& [node, unused] : parent) {
                    (void)unused;
                    if (find(node) == node) {
                        ++fans;
                    }
                }
                if (fans > 1) {
                    if (onBoundary) {
                        ++pinchedBoundary;
                    } else {
                        ++pinchedInterior;
                    }
                }
            }
            std::cout << "{\"path\":\"" << argv[index] << "\",\"vertices\":"
                      << read.mesh.vertices.size() << ",\"triangles\":"
                      << read.mesh.triangles.size()
                      << ",\"boundary_edges\":" << meshAudit.boundaryEdges
                      << ",\"non_manifold_edges\":" << meshAudit.nonManifoldEdges
                      << ",\"components\":" << meshAudit.components
                      << ",\"complete\":" << (observed.complete ? "true" : "false")
                      << ",\"candidate_pairs\":" << observed.candidatePairs
                      << ",\"observed_intersections\":" << observed.intersections
                      << ",\"nonincident_contacts\":" << observed.nonincidentContacts
                      << ",\"duplicate_face_pairs\":" << observed.duplicateFacePairs
                      << ",\"invalid_indices\":" << (observed.invalidIndices ? "true" : "false")
                      << ",\"max_penetration\":" << observed.maxPenetration
                      << ",\"max_contact_gap\":" << observed.maxContactGap
                      << ",\"tolerance\":" << observed.tolerance
                      << ",\"crossing_examples\":[";
            for (std::size_t e = 0; e < observed.crossingExamples.size(); ++e) {
                if (e != 0) {
                    std::cout << ",";
                }
                std::cout << "[" << observed.crossingExamples[e][0] << ","
                          << observed.crossingExamples[e][1] << "]";
            }
            std::cout << "]"
                      << ",\"contact_examples\":[";
            for (std::size_t e = 0; e < observed.contactExamples.size(); ++e) {
                if (e != 0) {
                    std::cout << ",";
                }
                std::cout << "[" << observed.contactExamples[e][0] << ","
                          << observed.contactExamples[e][1] << "]";
            }
            std::cout << "]"
                      << ",\"pinched_boundary\":" << pinchedBoundary
                      << ",\"pinched_interior\":" << pinchedInterior
                      << ",\"bad_boundary_degree\":" << badBoundaryDegree << "}\n";
        }
        return 0;
    }
    try {
        run("audit: BVH equals brute force on a split tree", testAuditMatchesBruteForceOnSplitTree);
        run("audit: pair-work limit aborts and refuses", testAuditEarlyAbortOnPairWorkLimit);
        run("audit: nonincident coplanar overlap refused", testFillRefusesNonincidentCoplanarOverlap);
        run("audit: nonincident point contact refused", testFillRefusesNonincidentPointContact);
        run("audit: malformed index refused", testFillRefusesMalformedIndex);
        run("audit: deep needle crossing refused", testFillRefusesNeedleCrossing);
        run("audit: duplicate face refused", testFillRefusesDuplicateFace);
        run("fill: cap query reaches right-subtree crossing", testCapQueryReachesRightSubtreeIntersection);
        run("orient: closed control unchanged", testOrientClosedShapeIsUnchanged);
        run("orient: inconsistent winding fixed", testOrientFixesInconsistentWinding);
        run("fill: closed control adds nothing", testFillClosedControlAddsNothing);
        run("fill: open box bounded, labelled, closed", testFillOpenBoxIsBoundedLabelledAndClosed);
        run("fill: non-planar simple loop closed", testFillNonPlanarSimpleLoop);
        run("fill: non-convex planar loop closed", testFillNonConvexPlanarLoop);
        run("fill: two disjoint shells closed", testFillTwoDisjointShells);
        run("fill: non-manifold refused", testFillRefusesNonManifold);
        run("fill: oversized loop refused, relaxed bound fills", testFillRefusesOversizedLoop);
        run("fill: pinched boundary refused", testFillRefusesPinchedBoundary);
        run("fill: cap crossing observed surface refused", testFillRefusesCapCrossingObservedSurface);
        run("fill: closed non-manifold mesh refused", testFillRefusesClosedNonManifoldMesh);
        run("fill: flat pouch lifted into a tent (flat-only refused)", testFillLiftsFlatPouchIntoTent);
        run("fill: observed vertex inside cap refused", testFillRefusesObservedVertexInsideCap);
        run("fill: inward closed component refused", testFillRefusesInwardClosedComponent);
        run("fill: observed-observed intersection refused", testFillRefusesObservedObservedIntersection);
        run("fill: shared-vertex coplanar overlap refused", testFillRefusesSharedVertexCoplanarOverlap);
        run("fill: shared-vertex crossing refused", testFillRefusesSharedVertexCrossing);
        run("fill: shared-edge coplanar overlap refused", testFillRefusesSharedEdgeCoplanarOverlap);
        run("fill: pinched closed vertex refused", testFillRefusesPinchedClosedVertex);
        std::cout << "All mesh orientation/fill tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "mesh orient test failed: " << error.what() << '\n';
        return 1;
    }
}
