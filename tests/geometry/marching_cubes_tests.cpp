#include "geometry/analytic_field.h"
#include "geometry/component_support.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_orient.h"
#include "geometry/mesh_audit.h"
#include "geometry/ply.h"
#include "testkit/mesh_scenes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::FusionBlock;
using arcmesh::FusionResult;
using arcmesh::FusionVoxel;
using arcmesh::MarchingCubesOptions;
using arcmesh::Mesh;
using arcmesh::MeshAudit;
using arcmesh::SamplingMode;
using arcmesh::Vec3;
using namespace arcmesh::testkit;

constexpr double kPi = 3.14159265358979323846;
constexpr double kTiny = 1e-12;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void requireNear(double actual, double expected, double tolerance, std::string_view message)
{
    if (!(std::fabs(actual - expected) <= tolerance)) {
        throw std::runtime_error(std::string(message) + " (actual " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected) + ")");
    }
}

void requireLessEqual(double actual, double limit, std::string_view message)
{
    if (!(actual <= limit)) {
        throw std::runtime_error(std::string(message) + " (actual " + std::to_string(actual) +
                                 ", limit " + std::to_string(limit) + ")");
    }
}

template <class Error, class Action>
void expectThrow(Action action, std::string_view message)
{
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(std::string(message));
}

struct Extracted {
    Mesh mesh;
    MeshAudit audit;
};

Extracted extract(const FusionResult& field, const MarchingCubesOptions& options = {})
{
    Extracted result;
    result.mesh = arcmesh::extractSurface(field, options);
    result.audit = arcmesh::auditMesh(result.mesh);
    return result;
}

// Every edge of a closed surface must carry exactly two triangles, wound the same
// way round, and a mesh of one closed component must have Euler characteristic 2.
void requireClosedManifold(const Extracted& extracted, std::string_view label)
{
    require(!extracted.mesh.triangles.empty(), std::string(label) + ": the mesh is empty");
    require(extracted.audit.boundaryEdges == 0,
            std::string(label) + ": unexpected boundary edges " +
                std::to_string(extracted.audit.boundaryEdges));
    require(extracted.audit.nonManifoldEdges == 0,
            std::string(label) + ": non-manifold edges " +
                std::to_string(extracted.audit.nonManifoldEdges));
    require(extracted.audit.misorientedEdges == 0,
            std::string(label) + ": inconsistent winding on " +
                std::to_string(extracted.audit.misorientedEdges) + " edges");
    require(extracted.audit.repeatedIndexTriangles == 0,
            std::string(label) + ": repeated vertex indices in a triangle");
    require(extracted.audit.signedVolume > 0.0,
            std::string(label) + ": signed volume must be positive for outward winding");
}

// A boundary edge is legitimate only where the surface is cut by the sample window.
bool nearWindowBorder(const Vec3& position, double halfExtent, double margin)
{
    return std::fabs(position.x) >= halfExtent - margin ||
           std::fabs(position.y) >= halfExtent - margin ||
           std::fabs(position.z) >= halfExtent - margin;
}

// No cracks: a legitimate open edge must have an endpoint on the sample window
// border, and every edge must carry at most two triangles wound opposite ways.
void requireCrackFree(const Extracted& extracted, double halfExtent, double margin,
                      std::string_view label)
{
    require(!extracted.mesh.triangles.empty(), std::string(label) + ": the mesh is empty");
    require(extracted.audit.nonManifoldEdges == 0,
            std::string(label) + ": non-manifold edges " +
                std::to_string(extracted.audit.nonManifoldEdges));
    require(extracted.audit.misorientedEdges == 0,
            std::string(label) + ": inconsistent winding on " +
                std::to_string(extracted.audit.misorientedEdges) + " edges");
    require(extracted.audit.repeatedIndexTriangles == 0,
            std::string(label) + ": repeated vertex indices in a triangle");
    for (const auto& edge : extracted.audit.boundaryEdgeList) {
        const Vec3& pa = extracted.mesh.vertices[edge[0]].position;
        const Vec3& pb = extracted.mesh.vertices[edge[1]].position;
        require(nearWindowBorder(pa, halfExtent, margin) || nearWindowBorder(pb, halfExtent, margin),
                std::string(label) + ": open edge away from the window border (crack)");
    }
}

void requireNoDuplicatePositions(const Mesh& mesh, std::string_view label)
{
    std::set<std::array<double, 3>> unique;
    for (const auto& vertex : mesh.vertices) {
        const std::array<double, 3> key{vertex.position.x, vertex.position.y, vertex.position.z};
        require(unique.insert(key).second, std::string(label) + ": duplicate vertex position");
    }
}

void requireNoDuplicateTriangles(const Mesh& mesh, std::string_view label)
{
    std::set<std::array<std::uint32_t, 3>> unique;
    for (auto triangle : mesh.triangles) {
        std::rotate(triangle.begin(), std::min_element(triangle.begin(), triangle.end()),
                    triangle.end());
        require(unique.insert(triangle).second, std::string(label) + ": duplicate triangle");
    }
}

void requireIdentical(const Mesh& a, const Mesh& b, std::string_view label)
{
    require(a.vertices.size() == b.vertices.size(), std::string(label) + ": vertex count");
    require(a.triangles.size() == b.triangles.size(), std::string(label) + ": triangle count");
    for (std::size_t index = 0; index < a.vertices.size(); ++index) {
        const auto& left = a.vertices[index];
        const auto& right = b.vertices[index];
        require(left.position.x == right.position.x && left.position.y == right.position.y &&
                    left.position.z == right.position.z,
                std::string(label) + ": vertex position differs");
        require(left.normal.x == right.normal.x && left.normal.y == right.normal.y &&
                    left.normal.z == right.normal.z,
                std::string(label) + ": vertex normal differs");
        require(left.confidence == right.confidence, std::string(label) + ": confidence differs");
    }
    for (std::size_t index = 0; index < a.triangles.size(); ++index) {
        require(a.triangles[index] == b.triangles[index], std::string(label) + ": triangle differs");
    }
}

struct RadialError {
    double max = 0.0;
    double mean = 0.0;
    double minNormalDot = 1.0;
};

RadialError measureSphere(const Mesh& mesh, const Vec3& center, double radius)
{
    RadialError error;
    double sum = 0.0;
    for (const auto& vertex : mesh.vertices) {
        const Vec3 offset = vertex.position - center;
        const double distance = norm(offset);
        const double radial = std::fabs(distance - radius);
        error.max = std::max(error.max, radial);
        sum += radial;
        if (distance > kTiny) {
            error.minNormalDot =
                std::min(error.minNormalDot, dot(offset / distance, vertex.normal));
        }
    }
    error.mean = mesh.vertices.empty() ? 0.0 : sum / static_cast<double>(mesh.vertices.size());
    return error;
}

// Sphere: radial error small against the voxel size, enclosed volume within a few
// percent, normals agreeing with the analytic ones, watertight, outward wound, no
// duplicate vertices.
void testSphere()
{
    const double radius = 1.0;
    SceneOptions options;
    options.voxelSize = 0.05;
    options.samplesPerAxis = 56;
    const auto field = sampleScene(sphereScene({0.0, 0.0, 0.0}, radius), {}, options);
    const auto extracted = extract(field);

    requireClosedManifold(extracted, "sphere");
    require(extracted.audit.components == 1,
            "sphere: one component, got " + std::to_string(extracted.audit.components));
    require(extracted.audit.eulerCharacteristic == 2,
            "sphere: Euler characteristic 2, got " +
                std::to_string(extracted.audit.eulerCharacteristic));
    requireNoDuplicatePositions(extracted.mesh, "sphere");
    requireNoDuplicateTriangles(extracted.mesh, "sphere");
    require(extracted.mesh.stats.degenerateTriangles == 0,
            "sphere: degenerate triangles " +
                std::to_string(extracted.mesh.stats.degenerateTriangles));

    const RadialError error = measureSphere(extracted.mesh, {0.0, 0.0, 0.0}, radius);
    requireLessEqual(error.max / options.voxelSize, 0.36, "sphere: max radial error in voxels");
    require(error.minNormalDot > 0.98,
            "sphere: every vertex normal agrees with the analytic normal, got " +
                std::to_string(error.minNormalDot));

    Mesh refined = extracted.mesh;
    const arcmesh::SurfaceRefinementStats refinement =
        arcmesh::refineSurfaceToField(field, refined, {2, 1.0});
    require(refinement.vertices == extracted.mesh.vertices.size(),
            "sphere refinement: vertex count unchanged");
    require(refined.vertices.size() == extracted.mesh.vertices.size(),
            "sphere refinement: topology vertex count unchanged");
    require(refined.triangles == extracted.mesh.triangles,
            "sphere refinement: triangle list unchanged");
    const RadialError refinedError = measureSphere(refined, {0.0, 0.0, 0.0}, radius);
    requireLessEqual(refinedError.mean, error.mean + 1e-9,
                     "sphere refinement: mean radial error does not increase");
    requireLessEqual(refinedError.max, error.max + 1e-9,
                     "sphere refinement: max radial error does not increase");
    require(refinedError.minNormalDot > 0.98,
            "sphere refinement: normals remain consistent");
    std::cout << "  sphere refinement: moved " << refinement.moved << "/"
              << refinement.vertices << ", mean step " << refinement.meanStepVoxels
              << " voxels, mean error " << error.mean / options.voxelSize << " -> "
              << refinedError.mean / options.voxelSize << " voxels\n";

    const double analytic = 4.0 / 3.0 * kPi * radius * radius * radius;
    const double relativeVolume = std::fabs(extracted.audit.signedVolume - analytic) / analytic;
    requireLessEqual(relativeVolume, 0.03, "sphere: relative volume error");

    std::cout << "  sphere h " << options.voxelSize << ": vertices "
              << extracted.mesh.vertices.size() << ", triangles "
              << extracted.mesh.triangles.size() << ", cells "
              << extracted.mesh.stats.cellsExtracted << ", max radial error "
              << error.max / options.voxelSize << " voxels, mean " << error.mean / options.voxelSize
              << " voxels, min normal dot " << error.minNormalDot << ", volume error "
              << 100.0 * relativeVolume << "%, " << extracted.mesh.stats.seconds << " s\n";
}

// Box: sharp edges survive (no vertex inside the box), watertight, face count as
// expected for the surface area, Euler characteristic 2.
void testBox()
{
    const Vec3 halfExtents{0.6, 0.6, 0.6};
    SceneOptions options;
    options.voxelSize = 0.05;
    options.samplesPerAxis = 56;
    const auto scene = boxScene({0.0, 0.0, 0.0}, halfExtents);
    const auto field = sampleScene(scene, {}, options);
    const auto extracted = extract(field);

    requireClosedManifold(extracted, "box");
    require(extracted.audit.components == 1, "box: one component");
    require(extracted.audit.eulerCharacteristic == 2,
            "box: Euler characteristic 2, got " +
                std::to_string(extracted.audit.eulerCharacteristic));
    require(extracted.mesh.stats.degenerateTriangles == 0, "box: no degenerate triangles");

    double worstInside = 0.0;
    double worstDistance = 0.0;
    for (const auto& vertex : extracted.mesh.vertices) {
        const double value = scene.value(vertex.position.x, vertex.position.y, vertex.position.z);
        worstInside = std::max(worstInside, -value);
        worstDistance = std::max(worstDistance, std::fabs(value));
    }
    requireLessEqual(worstInside, 0.15 * options.voxelSize,
                     "box: no vertex inside the box beyond tolerance");
    requireLessEqual(worstDistance, 0.15 * options.voxelSize,
                     "box: every vertex lies on the box surface");

    const double area = 6.0 * (2.0 * halfExtents.x) * (2.0 * halfExtents.y);
    const double expected = 2.0 * area / (options.voxelSize * options.voxelSize);
    const double relativeCount =
        std::fabs(static_cast<double>(extracted.mesh.triangles.size()) - expected) / expected;
    requireLessEqual(relativeCount, 0.06, "box: triangle count matches 2 * area / h^2");

    const double analytic = 8.0 * halfExtents.x * halfExtents.y * halfExtents.z;
    const double relativeVolume = std::fabs(extracted.audit.signedVolume - analytic) / analytic;
    requireLessEqual(relativeVolume, 0.02, "box: relative volume error");

    std::cout << "  box h " << options.voxelSize << ": vertices "
              << extracted.mesh.vertices.size() << ", triangles "
              << extracted.mesh.triangles.size() << " (expected " << expected << "), depth "
              << worstInside / options.voxelSize << " voxels inside, volume error "
              << 100.0 * relativeVolume << "%, chi " << extracted.audit.eulerCharacteristic << "\n";
}

// Torus: genus 1, so Euler characteristic 0, watertight, radial error bounded.
void testTorus()
{
    const double major = 0.7;
    const double minor = 0.25;
    SceneOptions options;
    options.voxelSize = 0.035;
    options.samplesPerAxis = 64;
    const auto scene = torusScene({0.0, 0.0, 0.0}, major, minor);
    const auto field = sampleScene(scene, {}, options);
    const auto extracted = extract(field);

    requireClosedManifold(extracted, "torus");
    require(extracted.audit.components == 1, "torus: one component");
    require(extracted.audit.eulerCharacteristic == 0,
            "torus: Euler characteristic 0 (genus 1), got " +
                std::to_string(extracted.audit.eulerCharacteristic));
    require(extracted.mesh.stats.degenerateTriangles == 0, "torus: no degenerate triangles");

    double worst = 0.0;
    double minNormalDot = 1.0;
    for (const auto& vertex : extracted.mesh.vertices) {
        const double value = scene.value(vertex.position.x, vertex.position.y, vertex.position.z);
        worst = std::max(worst, std::fabs(value));
        const double radial = std::sqrt(vertex.position.x * vertex.position.x +
                                        vertex.position.z * vertex.position.z);
        const Vec3 offset{vertex.position.x * (radial - major) / radial, vertex.position.y,
                          vertex.position.z * (radial - major) / radial};
        const double length = norm(offset);
        if (length > kTiny) {
            minNormalDot = std::min(minNormalDot, dot(offset / length, vertex.normal));
        }
    }
    requireLessEqual(worst / options.voxelSize, 0.36, "torus: max radial error in voxels");
    require(minNormalDot > 0.98, "torus: normals agree with the analytic normal");

    const double analytic = 2.0 * kPi * kPi * major * minor * minor;
    const double relativeVolume = std::fabs(extracted.audit.signedVolume - analytic) / analytic;
    requireLessEqual(relativeVolume, 0.05, "torus: relative volume error");

    std::cout << "  torus h " << options.voxelSize << ": vertices "
              << extracted.mesh.vertices.size() << ", triangles "
              << extracted.mesh.triangles.size() << ", max radial error "
              << worst / options.voxelSize << " voxels, min normal dot " << minNormalDot
              << ", volume error " << 100.0 * relativeVolume << "%, chi "
              << extracted.audit.eulerCharacteristic << "\n";
}

// Asymptotic decider arithmetic, then the saddle surface: no cracks inside the
// sample window, no non-manifold edges, and the face decider was actually used.
void testSaddle()
{
    // Independent check: for a bilinear f(u, v) = a + b u + c v + d u v the corner
    // values in cyclic order are (a, a + b, a + b + c + d, a + c), and the saddle
    // value is a - b c / d. Chosen so the stationary point (0.4, 0.6) is inside.
    const double a = 0.05;
    const double b = -0.3;
    const double c = -0.2;
    const double d = 0.5;
    const double uSaddle = -c / d;
    const double vSaddle = -b / d;
    const double corner00 = a;
    const double corner10 = a + b;
    const double corner11 = a + b + c + d;
    const double corner01 = a + c;
    const double bilinear = corner00 * (1.0 - uSaddle) * (1.0 - vSaddle) +
                            corner10 * uSaddle * (1.0 - vSaddle) +
                            corner11 * uSaddle * vSaddle + corner01 * (1.0 - uSaddle) * vSaddle;
    requireNear(arcmesh::faceSaddleValue(corner00, corner10, corner11, corner01), bilinear, 1e-15,
                "saddle value equals the bilinear value at its stationary point");
    requireNear(arcmesh::faceSaddleValue(corner01, corner11, corner10, corner00), bilinear, 1e-15,
                "saddle value is invariant under the reversed cyclic order");
    requireNear(arcmesh::faceSaddleValue(0.25, -0.25, 0.25, -0.25), 0.0, 1e-15,
                "the symmetric checkerboard face has its saddle at zero");

    // Smooth saddle: a single sheet cut by the window, so every open edge must be on
    // the window border (no cracks) and no edge may carry more than two triangles.
    SceneOptions options;
    options.voxelSize = 0.06;
    options.samplesPerAxis = 48;
    const auto field = sampleScene(saddleScene(), {}, options);
    const auto decider = extract(field);
    requireCrackFree(decider, 0.5 * options.samplesPerAxis * options.voxelSize,
                     2.0 * options.voxelSize, "saddle");
    require(decider.audit.components == 1, "saddle: one component");
    require(decider.audit.eulerCharacteristic == 1,
            "saddle: the sheet is a disc patch, chi 1, got " +
                std::to_string(decider.audit.eulerCharacteristic));
    require(decider.mesh.stats.degenerateTriangles == 0, "saddle: no degenerate triangles");

    // Crossing saddle: the field x * y changes sign on both diagonals of the cells
    // that straddle the two planes, so alternating faces - and with them the decider -
    // really occur. Both the decider and the naive pairing must stay manifold and
    // crack free; the difference is which region the surface cuts off.
    SceneOptions coarse;
    coarse.voxelSize = 0.06;
    coarse.samplesPerAxis = 48;
    const auto coarseField = sampleScene(crossingSaddleScene(0.01), {}, coarse);
    const auto coarseDecider = extract(coarseField);
    require(coarseDecider.mesh.stats.ambiguousFaces > 0,
            "crossing saddle: the asymptotic decider must be exercised");
    requireCrackFree(coarseDecider, 0.5 * coarse.samplesPerAxis * coarse.voxelSize,
                     2.0 * coarse.voxelSize, "crossing saddle");
    MarchingCubesOptions naive;
    naive.asymptoticDecider = false;
    const auto naiveMesh = extract(coarseField, naive);
    requireCrackFree(naiveMesh, 0.5 * coarse.samplesPerAxis * coarse.voxelSize,
                     2.0 * coarse.voxelSize, "crossing saddle naive");

    // The same saddle closed by a cube must be watertight.
    SceneOptions closedOptions;
    closedOptions.voxelSize = 0.04;
    closedOptions.samplesPerAxis = 64;
    const auto closed = extract(sampleScene(clippedSaddleScene(1.0), {}, closedOptions));
    requireClosedManifold(closed, "clipped saddle");
    require(closed.audit.components == 1, "clipped saddle: one component");

    std::cout << "  saddle: smooth " << decider.mesh.triangles.size() << " triangles, boundary "
              << decider.audit.boundaryEdges << ", chi " << decider.audit.eulerCharacteristic
              << "; crossing saddle " << coarseDecider.mesh.triangles.size() << " triangles with "
              << coarseDecider.mesh.stats.ambiguousFaces << " ambiguous faces (naive "
              << naiveMesh.mesh.triangles.size() << " triangles); clipped closed "
              << closed.mesh.triangles.size() << " triangles\n";
}


// One hand-built 2x2x2 voxel block whose z face alternates in sign. Corner values
// (x + 2y + 4z): 6, -2, -4, 1, 5, 5, 5, 5. The z-low face sees the cyclic values
// (6, -2, 1, -4), so its saddle value is (6*1 - 2*4)/(6+1+2+4) = -2/13 < 0: the
// decider cuts off the two positive corners (6 and 1), while a magnitude rule takes
// the two negative ones. The two choices give different loops, and therefore a
// different triangle count, on a real mesh.
void testAmbiguousCell()
{
    const std::array<double, 8> values{6.0, -2.0, -4.0, 1.0, 5.0, 5.0, 5.0, 5.0};
    FusionResult field;
    field.voxelSize = 1.0;
    field.blockSize = 2;
    field.truncation = 2.0;
    FusionBlock block;
    block.key = {0, 0, 0};
    block.voxels.assign(8, FusionVoxel{});
    for (int corner = 0; corner < 8; ++corner) {
        const int x = corner & 1;
        const int y = (corner >> 1) & 1;
        const int z = (corner >> 2) & 1;
        FusionVoxel& voxel =
            block.voxels[static_cast<std::size_t>(z * 4 + y * 2 + x)];
        voxel.tsdf = static_cast<float>(values[static_cast<std::size_t>(corner)]);
        voxel.weight = 1.0f;
    }
    field.blocks.push_back(std::move(block));

    // The saddle value the decider works with, computed from the same four values.
    requireNear(arcmesh::faceSaddleValue(6.0, -2.0, 1.0, -4.0), -2.0 / 13.0, 1e-15,
                "ambiguous cell: the z face saddle value is -2/13");

    const auto decider = extract(field);
    require(decider.mesh.stats.ambiguousFaces == 1,
            "ambiguous cell: exactly one alternating face, got " +
                std::to_string(decider.mesh.stats.ambiguousFaces));
    require(decider.audit.nonManifoldEdges == 0, "ambiguous cell: manifold");
    require(decider.mesh.stats.degenerateTriangles == 0, "ambiguous cell: no degenerate triangles");
    require(decider.mesh.vertices.size() == 6,
            "ambiguous cell: six crossing edges, got " +
                std::to_string(decider.mesh.vertices.size()));
    // Loop of six crossings -> fan of four triangles.
    require(decider.mesh.triangles.size() == 4,
            "ambiguous cell: the decider cuts off the positive corners, giving 4 triangles, got " +
                std::to_string(decider.mesh.triangles.size()));

    MarchingCubesOptions naive;
    naive.asymptoticDecider = false;
    const auto naiveMesh = extract(field, naive);
    require(naiveMesh.mesh.stats.ambiguousFaces == 1, "ambiguous cell: naive sees the same face");
    // Two loops of three crossings -> two triangles, a different topology.
    require(naiveMesh.mesh.triangles.size() == 2,
            "ambiguous cell: the magnitude rule cuts off the negative corners, giving 2 "
            "triangles, got " +
                std::to_string(naiveMesh.mesh.triangles.size()));
    std::cout << "  ambiguous cell: decider " << decider.mesh.triangles.size()
              << " triangles, naive " << naiveMesh.mesh.triangles.size()
              << " triangles on the same six crossings\n";
}

// Thin plate: two distinct sheets, both present, not merged.
void testThinPlate()
{
    const double halfWidth = 0.4;
    const double halfThickness = 0.03;
    SceneOptions options;
    options.voxelSize = 0.025;
    options.samplesPerAxis = 64;
    const auto field = sampleScene(plateScene(halfWidth, halfThickness), {}, options);
    const auto extracted = extract(field);

    requireClosedManifold(extracted, "plate");
    require(extracted.audit.components == 1, "plate: one closed component");
    require(extracted.audit.eulerCharacteristic == 2,
            "plate: Euler characteristic 2, got " +
                std::to_string(extracted.audit.eulerCharacteristic));

    std::size_t top = 0;
    std::size_t bottom = 0;
    double minimumThickness = 1e9;
    const double inset = halfWidth - 3.0 * options.voxelSize;
    for (const auto& triangle : extracted.mesh.triangles) {
        double z = 0.0;
        for (const auto index : triangle) {
            z += extracted.mesh.vertices[index].position.z / 3.0;
        }
        if (z > 0.0) {
            ++top;
        } else if (z < 0.0) {
            ++bottom;
        }
    }
    for (const auto& vertex : extracted.mesh.vertices) {
        if (std::fabs(vertex.position.x) <= inset && std::fabs(vertex.position.y) <= inset) {
            minimumThickness = std::min(minimumThickness, std::fabs(vertex.position.z));
        }
    }
    require(top > 0 && bottom > 0, "plate: both sheets present");
    const double balance =
        std::fabs(static_cast<double>(top) - static_cast<double>(bottom)) /
        static_cast<double>(top + bottom);
    requireLessEqual(balance, 0.02, "plate: the two sheets carry equal area");
    requireLessEqual(halfThickness - minimumThickness, 0.25 * options.voxelSize,
                     "plate: sheets stay at half thickness, no merging");
    std::cout << "  plate h " << options.voxelSize << " thickness " << 2.0 * halfThickness
              << ": vertices " << extracted.mesh.vertices.size() << ", top triangles " << top
              << ", bottom " << bottom << ", min |z| inside the footprint "
              << minimumThickness / halfThickness << " * halfThickness\n";
}

// Two disconnected spheres: exactly two connected components.
void testTwoComponents()
{
    const double radius = 0.35;
    SceneOptions options;
    options.voxelSize = 0.03;
    options.samplesPerAxis = 64;
    const auto field =
        sampleScene(twoSpheresScene(radius, {-0.5, 0.0, 0.0}, {0.5, 0.0, 0.0}), {}, options);
    const auto extracted = extract(field);

    requireClosedManifold(extracted, "two spheres");
    require(extracted.audit.components == 2,
            "two spheres: exactly 2 components, got " +
                std::to_string(extracted.audit.components));
    require(extracted.audit.eulerCharacteristic == 4,
            "two spheres: Euler characteristic 4, got " +
                std::to_string(extracted.audit.eulerCharacteristic));
    const double analytic = 2.0 * 4.0 / 3.0 * kPi * radius * radius * radius;
    const double relativeVolume = std::fabs(extracted.audit.signedVolume - analytic) / analytic;
    requireLessEqual(relativeVolume, 0.05, "two spheres: relative volume error");
    std::cout << "  two spheres: vertices " << extracted.mesh.vertices.size() << ", triangles "
              << extracted.mesh.triangles.size() << ", components " << extracted.audit.components
              << ", chi " << extracted.audit.eulerCharacteristic << ", volume error "
              << 100.0 * relativeVolume << "%\n";
}

// Open sheet and an unsupported box: legitimate boundary edges only, and no surface
// invented where the field is unknown.
void testOpenSheetAndUnknown()
{
    const double radius = 0.6;
    SceneOptions options;
    options.voxelSize = 0.03;
    options.samplesPerAxis = 48;
    const auto field = sampleScene(openSheetScene(radius), {}, options);
    const auto extracted = extract(field);

    require(!extracted.mesh.triangles.empty(), "open sheet: the mesh is empty");
    require(extracted.audit.boundaryEdges > 0, "open sheet: the disc border is a real boundary");
    require(extracted.audit.nonManifoldEdges == 0, "open sheet: no non-manifold edges");
    require(extracted.audit.misorientedEdges == 0, "open sheet: consistent winding");
    require(extracted.audit.components == 1, "open sheet: one component");
    require(extracted.audit.eulerCharacteristic == 1,
            "open sheet: a disc patch has Euler characteristic 1, got " +
                std::to_string(extracted.audit.eulerCharacteristic));
    double worstOffPlane = 0.0;
    for (const auto& vertex : extracted.mesh.vertices) {
        worstOffPlane = std::max(worstOffPlane, std::fabs(vertex.position.z));
    }
    requireLessEqual(worstOffPlane, 1e-12, "open sheet: every vertex stays on z = 0");
    // No cap invented beyond the supported disc.
    const double limit = radius + 2.0 * options.voxelSize;
    for (const auto& triangle : extracted.mesh.triangles) {
        Vec3 centroid{};
        for (const auto index : triangle) {
            centroid = centroid + extracted.mesh.vertices[index].position;
        }
        centroid = centroid / 3.0;
        requireLessEqual(std::sqrt(centroid.x * centroid.x + centroid.y * centroid.y), limit,
                         "open sheet: no geometry outside the supported disc");
    }

    // An unsupported box in free space far from the surface must stay empty: unknown
    // is never read as zero, so no fake surface appears.
    SceneOptions sphereOptions;
    sphereOptions.voxelSize = 0.04;
    sphereOptions.samplesPerAxis = 56;
    const Vec3 boxCenter{0.8, 0.8, 0.8};
    const Vec3 boxHalf{0.12, 0.12, 0.12};
    const auto masked = sampleScene(sphereWithUnknownBox({0.0, 0.0, 0.0}, 0.5, boxCenter, boxHalf),
                                    {}, sphereOptions);
    const auto maskedMesh = extract(masked);
    requireClosedManifold(maskedMesh, "unknown box");
    require(maskedMesh.audit.components == 1, "unknown box: the sphere stays one component");
    require(maskedMesh.mesh.stats.cellsUnsupported > 0, "unknown box: cells were dropped");
    std::size_t insideBox = 0;
    for (const auto& vertex : maskedMesh.mesh.vertices) {
        if (std::fabs(vertex.position.x - boxCenter.x) <= boxHalf.x &&
            std::fabs(vertex.position.y - boxCenter.y) <= boxHalf.y &&
            std::fabs(vertex.position.z - boxCenter.z) <= boxHalf.z) {
            ++insideBox;
        }
    }
    require(insideBox == 0,
            "unknown box: no vertex in the unsupported region, got " +
                std::to_string(insideBox));
    std::cout << "  open sheet: vertices " << extracted.mesh.vertices.size() << ", boundary "
              << extracted.audit.boundaryEdges << ", chi " << extracted.audit.eulerCharacteristic
              << "; unknown box: dropped cells " << maskedMesh.mesh.stats.cellsUnsupported
              << ", vertices " << maskedMesh.mesh.vertices.size() << "\n";
}

// Exact-zero grid plane: deterministic, no duplicate or degenerate triangles, both
// runs identical, and the surface resolves exactly onto the sample plane.
void testExactZero()
{
    const double height = 0.025; // exactly a sample plane of a 0.05 voxel grid
    SceneOptions options;
    options.voxelSize = 0.05;
    options.samplesPerAxis = 40;
    const auto field = sampleScene(exactZeroPlaneScene(height), {}, options);
    const auto first = extract(field);
    const auto second = extract(field);

    require(!first.mesh.triangles.empty(), "exact zero: the mesh is empty");
    requireIdentical(first.mesh, second.mesh, "exact zero: two runs agree");
    require(first.mesh.stats.degenerateTriangles == 0,
            "exact zero: no degenerate triangles, got " +
                std::to_string(first.mesh.stats.degenerateTriangles));
    requireNoDuplicateTriangles(first.mesh, "exact zero");
    requireNoDuplicatePositions(first.mesh, "exact zero");
    require(first.audit.nonManifoldEdges == 0, "exact zero: no non-manifold edges");
    require(first.audit.misorientedEdges == 0, "exact zero: consistent winding");
    require(first.audit.components == 1, "exact zero: one component");
    require(first.audit.eulerCharacteristic == 1, "exact zero: a patch has chi 1");
    double worst = 0.0;
    for (const auto& vertex : first.mesh.vertices) {
        worst = std::max(worst, std::fabs(vertex.position.z - height));
    }
    requireLessEqual(worst, 1e-15, "exact zero: the surface lies on the zero sample plane");
    std::cout << "  exact zero: vertices " << first.mesh.vertices.size() << ", triangles "
              << first.mesh.triangles.size() << ", max off-plane " << worst
              << ", ambiguous faces " << first.mesh.stats.ambiguousFaces << '\n';
}

// Brick seams: the same sphere from one big block and from many small blocks must
// produce the same mesh, not merely a similar one.
void testBrickSeams()
{
    SceneOptions single;
    single.voxelSize = 0.05;
    single.samplesPerAxis = 48;
    single.blockSize = 48;
    SceneOptions small;
    small.voxelSize = 0.05;
    small.samplesPerAxis = 48;
    small.blockSize = 8;
    SceneOptions odd;
    odd.voxelSize = 0.05;
    odd.samplesPerAxis = 48;
    odd.blockSize = 7;
    const auto scene = sphereScene({0.0, 0.0, 0.0}, 0.8);
    const auto reference = extract(sampleScene(scene, {}, single));
    const auto seam = extract(sampleScene(scene, {}, small));
    const auto oddBlocks = extract(sampleScene(scene, {}, odd));

    requireClosedManifold(reference, "seams reference");
    requireClosedManifold(seam, "seams small blocks");
    require(reference.mesh.vertices.size() == seam.mesh.vertices.size(),
            "seams: same vertex count " + std::to_string(reference.mesh.vertices.size()) + " vs " +
                std::to_string(seam.mesh.vertices.size()));
    require(reference.mesh.triangles.size() == seam.mesh.triangles.size(),
            "seams: same triangle count");
    double worstPosition = 0.0;
    double worstNormal = 0.0;
    for (std::size_t index = 0; index < reference.mesh.vertices.size(); ++index) {
        const auto& a = reference.mesh.vertices[index];
        const auto& b = seam.mesh.vertices[index];
        worstPosition = std::max(worstPosition, norm(a.position - b.position));
        worstNormal = std::max(worstNormal, norm(a.normal - b.normal));
        require(a.confidence == b.confidence, "seams: confidence differs");
    }
    requireLessEqual(worstPosition, 1e-12, "seams: positions agree");
    requireLessEqual(worstNormal, 1e-12, "seams: normals agree");
    for (std::size_t index = 0; index < reference.mesh.triangles.size(); ++index) {
        require(reference.mesh.triangles[index] == seam.mesh.triangles[index],
                "seams: triangle indices agree");
    }
    require(reference.audit.eulerCharacteristic == seam.audit.eulerCharacteristic,
            "seams: same Euler characteristic");
    require(reference.audit.components == seam.audit.components, "seams: same components");
    // A non power-of-two block size must agree as well.
    require(oddBlocks.mesh.vertices.size() == reference.mesh.vertices.size(),
            "seams: block size 7 gives the same vertex count");
    for (std::size_t index = 0; index < reference.mesh.vertices.size(); ++index) {
        requireLessEqual(norm(reference.mesh.vertices[index].position -
                              oddBlocks.mesh.vertices[index].position),
                         1e-12, "seams: block size 7 positions agree");
    }
    std::cout << "  seams: vertices " << reference.mesh.vertices.size() << ", triangles "
              << reference.mesh.triangles.size() << ", blocks " << single.blockSize << " vs "
              << small.blockSize << " vs " << odd.blockSize << ", max position difference "
              << worstPosition << "\n";
}

// Huge offsets: 1e6 voxels from the origin keeps full precision, and voxel indices
// past int32 stay exact because the arithmetic is int64 before any conversion.
void testHugeOffsets()
{
    SceneOptions options;
    options.samplesPerAxis = 56;

    options.voxelSize = 0.02;
    const double radius = 0.5;
    const auto originMesh = extract(sampleScene(sphereScene({0.0, 0.0, 0.0}, radius), {}, options));
    // The offset is a whole number of voxels, so the sample grid keeps the same
    // alignment with the sphere as the centered case and the meshes must agree.
    const std::int64_t offsetIndex = 1000000;
    const Vec3 offsetCenter{static_cast<double>(offsetIndex) * options.voxelSize, 0.0, 0.0};
    const auto shifted =
        extract(sampleScene(sphereScene(offsetCenter, radius), offsetCenter, options));
    requireClosedManifold(originMesh, "huge offset origin");
    requireClosedManifold(shifted, "huge offset shifted");
    require(shifted.mesh.vertices.size() == originMesh.mesh.vertices.size(),
            "huge offset: same vertex count");
    require(shifted.mesh.triangles.size() == originMesh.mesh.triangles.size(),
            "huge offset: same triangle count");
    double worst = 0.0;
    for (std::size_t index = 0; index < shifted.mesh.vertices.size(); ++index) {
        const Vec3& a = shifted.mesh.vertices[index].position;
        const Vec3& b = originMesh.mesh.vertices[index].position;
        worst = std::max(worst, std::fabs((a.x - offsetCenter.x) - b.x));
        worst = std::max(worst, std::fabs(a.y - b.y));
        worst = std::max(worst, std::fabs(a.z - b.z));
    }
    requireLessEqual(worst, 1e-9, "huge offset: geometry matches the centered sphere");
    const RadialError shiftedError = measureSphere(shifted.mesh, offsetCenter, radius);
    requireLessEqual(shiftedError.max / options.voxelSize, 0.36,
                     "huge offset: radial error in voxels");

    // Past int32: 3e9 voxels from the origin. An int32 voxel index would wrap here.
    options.voxelSize = 1e-3;
    const double farRadius = 0.02;
    const std::int64_t farIndex = 3000000000LL;
    const Vec3 farCenter{static_cast<double>(farIndex) * options.voxelSize, 0.0, 0.0};
    const auto far = extract(sampleScene(sphereScene(farCenter, farRadius), farCenter, options));
    requireClosedManifold(far, "int64 voxel indices");
    std::int64_t maximumIndex = 0;
    double farWorst = 0.0;
    for (const auto& vertex : far.mesh.vertices) {
        maximumIndex = std::max(maximumIndex,
                                static_cast<std::int64_t>(std::llround(vertex.position.x /
                                                                       options.voxelSize)));
        farWorst = std::max(farWorst, std::fabs(norm(vertex.position - farCenter) - farRadius));
    }
    require(maximumIndex > 2147483647LL,
            "int64 voxel indices: coordinate " + std::to_string(maximumIndex) +
                " must exceed int32");
    requireLessEqual(farWorst / options.voxelSize, 0.36,
                     "int64 voxel indices: radial error in voxels");
    std::cout << "  huge offsets: 1e6 voxels max deviation " << worst << ", 3e9 voxels max index "
              << maximumIndex << ", radial error " << farWorst / options.voxelSize
              << " voxels\n";
}

// PLY round trip and strict rejection of a corrupted index or face count.
void testPlyRoundTrip()
{
    SceneOptions options;
    options.voxelSize = 0.05;
    options.samplesPerAxis = 40;
    const auto field = sampleScene(sphereScene({0.0, 0.0, 0.0}, 0.6), {}, options);
    const auto extracted = extract(field);
    requireClosedManifold(extracted, "ply");

    const auto path = std::filesystem::temp_directory_path() / "arcmesh-t021-roundtrip.ply";
    arcmesh::writePly(path, extracted.mesh);
    const auto bytes = std::filesystem::file_size(path);
    require(bytes > extracted.mesh.vertices.size() * 28,
            "ply: file must contain the vertex block");

    const auto read = arcmesh::readPly(path);
    require(read.mesh.vertices.size() == extracted.mesh.vertices.size(), "ply: vertex count");
    require(read.mesh.triangles.size() == extracted.mesh.triangles.size(), "ply: triangle count");
    require(read.boundaryEdges == 0, "ply: the closed mesh stays closed");
    require(read.misorientedEdges == 0, "ply: winding survives the round trip");
    require(read.nonManifoldEdges == 0, "ply: manifold survives the round trip");
    double worstPosition = 0.0;
    double worstNormal = 0.0;
    double worstConfidence = 0.0;
    for (std::size_t index = 0; index < read.mesh.vertices.size(); ++index) {
        const auto& a = read.mesh.vertices[index];
        const auto& b = extracted.mesh.vertices[index];
        worstPosition = std::max(worstPosition, norm(a.position - b.position));
        worstNormal = std::max(worstNormal, norm(a.normal - b.normal));
        worstConfidence = std::max(worstConfidence,
                                   std::fabs(static_cast<double>(a.confidence) -
                                             static_cast<double>(b.confidence)));
    }
    requireLessEqual(worstPosition, 1e-6, "ply: float positions survive");
    requireLessEqual(worstNormal, 1e-6, "ply: float normals survive");
    requireLessEqual(worstConfidence, 1e-6, "ply: confidence survives");
    for (std::size_t index = 0; index < read.mesh.triangles.size(); ++index) {
        require(read.mesh.triangles[index] == extracted.mesh.triangles[index],
                "ply: triangle indices survive");
    }

    // Corrupt the last face index: it must be rejected, not silently accepted.
    std::vector<char> data;
    {
        std::ifstream in(path, std::ios::binary);
        data.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    require(data.size() > 4, "ply: file is long enough");
    const auto badPath = std::filesystem::temp_directory_path() / "arcmesh-t021-bad-index.ply";
    std::vector<char> badIndex = data;
    for (std::size_t offset = 0; offset < 4; ++offset) {
        badIndex[badIndex.size() - 1 - offset] = static_cast<char>(0xFF);
    }
    {
        std::ofstream out(badPath, std::ios::binary | std::ios::trunc);
        out.write(badIndex.data(), static_cast<std::streamsize>(badIndex.size()));
    }
    expectThrow<std::runtime_error>([&] { (void)arcmesh::readPly(badPath); },
                                    "ply: out-of-range index must be rejected");

    // Corrupt the last face count to 2: a non-triangle must be rejected.
    const auto badFacePath = std::filesystem::temp_directory_path() / "arcmesh-t021-bad-face.ply";
    std::vector<char> badFace = data;
    badFace[badFace.size() - 13] = static_cast<char>(2);
    {
        std::ofstream out(badFacePath, std::ios::binary | std::ios::trunc);
        out.write(badFace.data(), static_cast<std::streamsize>(badFace.size()));
    }
    expectThrow<std::runtime_error>([&] { (void)arcmesh::readPly(badFacePath); },
                                    "ply: a non-triangle face must be rejected");

    expectThrow<std::runtime_error>(
        [&] { (void)arcmesh::readPly(std::filesystem::temp_directory_path() / "nope.ply"); },
        "ply: a missing file must be rejected");
    std::filesystem::remove(path);
    std::filesystem::remove(badPath);
    std::filesystem::remove(badFacePath);
    std::cout << "  ply: bytes " << bytes << ", vertices " << read.mesh.vertices.size()
              << ", triangles " << read.mesh.triangles.size() << ", max position error "
              << worstPosition << ", max normal error " << worstNormal << "\n";
}

// Turn voxels whose truncated distance has reached `threshold` into free-space evidence,
// the way a fused TSDF records measured empty space in front of the surface. A threshold
// of 1 only converts voxels that already hold the clamped value +1.
std::size_t makeOutsideFree(FusionResult& field, double threshold)
{
    std::size_t converted = 0;
    for (auto& block : field.blocks) {
        for (auto& voxel : block.voxels) {
            if (voxel.weight <= 0.0f) {
                continue;
            }
            if (!(static_cast<double>(voxel.tsdf) >= threshold)) {
                continue;
            }
            voxel.weight = 0.0f;
            voxel.tsdf = 0.0f;
            voxel.freeCount = 1;
            ++converted;
        }
    }
    return converted;
}

// Support policy: known free space stands in as +1, the value a saturated voxel holds
// anyway, so it may replace the integrated sample without changing the surface. Where
// it is dropped instead, the cells on the empty side disappear and the mesh moves.
void testFreeSpacePolicy()
{
    SceneOptions options;
    options.voxelSize = 0.05;
    options.samplesPerAxis = 48;
    const FusionResult base = sampleScene(sphereScene({0.0, 0.0, 0.0}, 0.9), {}, options);
    const auto reference = extract(base);
    requireClosedManifold(reference, "free space reference");

    // Saturated free space is interchangeable with its clamped value.
    FusionResult saturated = base;
    const std::size_t saturatedCount = makeOutsideFree(saturated, 1.0);
    require(saturatedCount > 0, "free space: saturated voxels were converted");
    const auto saturatedMesh = extract(saturated);
    requireIdentical(saturatedMesh.mesh, reference.mesh, "free space: saturated free space");
    MarchingCubesOptions strict;
    strict.freeSpaceAsOutside = false;
    const auto saturatedStrict = extract(saturated, strict);
    requireIdentical(saturatedStrict.mesh, reference.mesh,
                     "free space: a saturated voxel is never on a crossing cell");

    // Free space that reaches into crossing cells is material: accepted, it keeps the
    // mesh closed (biased towards +1); dropped, the empty side loses its cells.
    FusionResult outsideFree = base;
    const std::size_t outsideCount = makeOutsideFree(outsideFree, 0.6);
    require(outsideCount > saturatedCount, "free space: more than the saturated voxels changed");
    const auto supported = extract(outsideFree);
    requireClosedManifold(supported, "free space as outside");
    require(supported.audit.components == 1, "free space as outside: one component");
    require(supported.audit.eulerCharacteristic == 2,
            "free space as outside: Euler characteristic 2");
    const RadialError supportedError = measureSphere(supported.mesh, {0.0, 0.0, 0.0}, 0.9);
    requireLessEqual(supportedError.max / options.voxelSize, 0.8,
                     "free space as outside: radial error stays below a voxel");

    const auto dropped = extract(outsideFree, strict);
    require(dropped.mesh.stats.cellsUnsupported > 0, "free space not usable: cells were dropped");
    require(dropped.mesh.triangles.size() < supported.mesh.triangles.size(),
            "free space not usable: fewer triangles than with free-space support");
    require(dropped.audit.boundaryEdges > 0,
            "free space not usable: the dropped cells leave open edges, got " +
                std::to_string(dropped.audit.boundaryEdges));
    std::cout << "  free space: " << saturatedCount << " saturated and " << outsideCount
              << " outside voxels converted; supported " << supported.mesh.triangles.size()
              << " triangles, radial error " << supportedError.max / options.voxelSize
              << " voxels; strict " << dropped.mesh.triangles.size() << " triangles with "
              << dropped.audit.boundaryEdges << " open edges\n";
}

// Invalid arguments are rejected, invalid data is reported, and an empty field
// yields an empty mesh.
void testValidation()
{
    expectThrow<std::invalid_argument>(
        [&] {
            MarchingCubesOptions bad;
            bad.minFreeCount = 0;
            (void)arcmesh::extractSurface({}, bad);
        },
        "extract: minFreeCount 0 must throw");
    expectThrow<std::invalid_argument>(
        [&] {
            MarchingCubesOptions bad;
            bad.iso = std::nan("");
            (void)arcmesh::extractSurface({}, bad);
        },
        "extract: a non-finite iso must throw");
    expectThrow<std::invalid_argument>(
        [&] {
            arcmesh::SampleOptions bad;
            bad.voxelSize = 0.0;
            (void)arcmesh::sampleField([](double, double, double) { return 0.0; },
                                       {{0, 0, 0}, {4, 4, 4}}, bad);
        },
        "sample: voxelSize 0 must throw");
    expectThrow<std::invalid_argument>(
        [&] {
            (void)arcmesh::sampleField([](double, double, double) { return 0.0; },
                                       {{0, 0, 0}, {0, 4, 4}}, arcmesh::SampleOptions{});
        },
        "sample: an empty window must throw");
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::sphereField({0.0, 0.0, 0.0}, 0.0); },
        "sphere: a non-positive radius must throw");

    const auto empty = arcmesh::extractSurface({});
    require(empty.vertices.empty() && empty.triangles.empty(), "extract: an empty field is empty");

    Mesh mesh;
    mesh.vertices.push_back({{0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0f});
    mesh.triangles.push_back({0, 1, 2});
    expectThrow<std::invalid_argument>(
        [&] {
            arcmesh::writePly(std::filesystem::temp_directory_path() / "arcmesh-t021-bad.ply",
                             mesh);
        },
        "ply: an out-of-range triangle index must throw");
    std::cout << "  validation: 6 rejections and an empty field handled\n";
}

// Red fixture for the shared-face fan chord (values traced from the frozen scan1
// pp-soft field.tsdf, cells (-28,-25,289)/( -28,-25,290), translated to +x64/+y57/-z2
// so the shared face z=288 is a BLOCK boundary between blocks (4,4,35) and (4,4,36)).
// Two cells, each with a 6-crossing loop; the historical fan from loop[0] emits a
// chord on the shared face in both cells -> one non-manifold edge (incidence 4).
// With forbidSharedFaceDiagonals the same defect must disappear while the boundary
// arcs on the shared face stay identical and the output stays deterministic.
void testSharedFaceChord()
{
    FusionResult field;
    field.voxelSize = 1.0;
    field.blockSize = 8;
    field.truncation = 3.0;
    // global voxels x in {36,37}, y in {32,33}, z in {287,288,289}; traced values
    // planes[z-287][y][x]:
    const std::array<std::array<std::array<double, 2>, 2>, 3> planes{{
        {{{-0.57257, -0.49209}, {-0.20316, -0.5199}}},
        {{{-0.48853, 1.0}, {1.0, -0.41052}}},
        {{{-0.7806, -0.84348}, {-0.5679, -0.58694}}}}};
    for (int bz = 35; bz <= 36; ++bz) {
        FusionBlock block;
        block.key = {4, 4, bz};
        block.voxels.assign(8 * 8 * 8, FusionVoxel{});
        for (int z = 287; z <= 289; ++z) {
            if (z / 8 != bz) {
                continue;
            }
            for (int y = 0; y < 2; ++y) {
                for (int x = 0; x < 2; ++x) {
                    FusionVoxel voxel;
                    voxel.tsdf = static_cast<float>(planes[z - 287][y][x]);
                    voxel.weight = 1.0f;
                    const std::size_t local =
                        static_cast<std::size_t>((z - bz * 8) * 64 + (32 + y - 4 * 8) * 8 + (36 + x - 4 * 8));
                    block.voxels[local] = voxel;
                }
            }
        }
        field.blocks.push_back(std::move(block));
    }

    // All mesh edges lying on the shared face plane z = 288.5 (world units).
    auto faceEdges = [](const Mesh& mesh) {
        std::set<std::pair<std::uint32_t, std::uint32_t>> edges;
        for (const auto& tri : mesh.triangles) {
            for (int k = 0; k < 3; ++k) {
                const std::uint32_t a = tri[k], b = tri[(k + 1) % 3];
                const Vec3& pa = mesh.vertices[a].position;
                const Vec3& pb = mesh.vertices[b].position;
                if (std::fabs(pa.z - 288.5) < 1e-9 && std::fabs(pb.z - 288.5) < 1e-9) {
                    edges.insert({std::min(a, b), std::max(a, b)});
                }
            }
        }
        return edges;
    };

    const auto legacy = extract(field); // default options: fan from loop[0]
    require(legacy.audit.nonManifoldEdges >= 1,
            "shared-face chord: the historical fan must reproduce the non-manifold edge, got " +
                std::to_string(legacy.audit.nonManifoldEdges));
    require(legacy.mesh.stats.crossingLoops == 2, "shared-face chord: two loops expected");
    const auto legacyFace = faceEdges(legacy.mesh);

    MarchingCubesOptions guarded;
    guarded.forbidSharedFaceDiagonals = true;
    const auto fixed = extract(field, guarded);
    require(fixed.audit.nonManifoldEdges == 0,
            "shared-face chord: forbidSharedFaceDiagonals must remove the non-manifold edge, got " +
                std::to_string(fixed.audit.nonManifoldEdges));
    require(fixed.mesh.triangles.size() == legacy.mesh.triangles.size(),
            "shared-face chord: the triangulation must keep the triangle count");
    require(fixed.mesh.stats.degenerateTriangles == 0, "shared-face chord: no degenerate triangles");
    require(fixed.mesh.vertices.size() == legacy.mesh.vertices.size(),
            "shared-face chord: vertex set unchanged (crossings are shared)");
    // Boundary arcs on the shared face are deterministic and identical in both modes;
    // the legacy face set may additionally contain the duplicated chord(s).
    const auto fixedFace = faceEdges(fixed.mesh);
    for (const auto& edge : fixedFace) {
        require(legacyFace.count(edge) == 1,
                "shared-face chord: a guarded face edge is missing from the legacy fan");
    }
    require(fixedFace.size() < legacyFace.size(),
            "shared-face chord: the legacy fan must add face chord(s) beyond the arcs");
    // Determinism: same options, same bytes-level mesh.
    const auto again = extract(field, guarded);
    requireIdentical(fixed.mesh, again.mesh, "shared-face chord: determinism");
    std::cout << "  shared-face chord: legacy non-manifold edges "
              << legacy.audit.nonManifoldEdges << ", guarded 0, face edges "
              << legacyFace.size() << " -> " << fixedFace.size() << ", fallbacks "
              << fixed.mesh.stats.sharedFaceFallbacks << '\n';
}

std::int64_t floorDiv(std::int64_t value, std::int64_t divisor);

struct TestVoxelValue {
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::int64_t z = 0;
    double value = 0.0;
};

FusionResult buildVoxelField(const std::vector<TestVoxelValue>& voxels, std::uint32_t blockSize)
{
    FusionResult field;
    field.voxelSize = 1.0;
    field.blockSize = blockSize;
    field.truncation = 3.0;
    std::map<std::array<std::int64_t, 3>, FusionBlock> blocks;
    const std::int64_t b = static_cast<std::int64_t>(blockSize);
    for (const TestVoxelValue& voxel : voxels) {
        const std::array<std::int64_t, 3> key{floorDiv(voxel.x, b), floorDiv(voxel.y, b),
                                              floorDiv(voxel.z, b)};
        auto [it, inserted] = blocks.try_emplace(key);
        if (inserted) {
            it->second.key = {key[0], key[1], key[2]};
            it->second.voxels.assign(
                static_cast<std::size_t>(blockSize) * blockSize * blockSize, FusionVoxel{});
        }
        const std::size_t local =
            static_cast<std::size_t>((voxel.z - key[2] * b) * b * b +
                                     (voxel.y - key[1] * b) * b + (voxel.x - key[0] * b));
        it->second.voxels[local].tsdf = static_cast<float>(voxel.value);
        it->second.voxels[local].weight = 1.0f;
    }
    for (auto& [key, block] : blocks) {
        (void)key;
        field.blocks.push_back(std::move(block));
    }
    return field;
}

std::vector<TestVoxelValue> sharedFaceChordVoxels()
{
    const std::array<std::array<std::array<double, 2>, 2>, 3> planes{{
        {{{-0.57257, -0.49209}, {-0.20316, -0.5199}}},
        {{{-0.48853, 1.0}, {1.0, -0.41052}}},
        {{{-0.7806, -0.84348}, {-0.5679, -0.58694}}}}};
    std::vector<TestVoxelValue> voxels;
    for (int z = 0; z < 3; ++z) {
        for (int y = 0; y < 2; ++y) {
            for (int x = 0; x < 2; ++x) {
                voxels.push_back({x, y, z,
                                  planes[static_cast<std::size_t>(z)]
                                        [static_cast<std::size_t>(y)]
                                        [static_cast<std::size_t>(x)]});
            }
        }
    }
    return voxels;
}

std::vector<TestVoxelValue> transformTestVoxels(std::vector<TestVoxelValue> voxels,
                                                const std::array<int, 3>& permutation,
                                                const std::array<bool, 3>& flip)
{
    std::int64_t maxAxis[3] = {0, 0, 0};
    for (const TestVoxelValue& voxel : voxels) {
        maxAxis[0] = std::max(maxAxis[0], voxel.x);
        maxAxis[1] = std::max(maxAxis[1], voxel.y);
        maxAxis[2] = std::max(maxAxis[2], voxel.z);
    }
    std::vector<TestVoxelValue> out;
    out.reserve(voxels.size());
    for (const TestVoxelValue& voxel : voxels) {
        const std::int64_t source[3] = {voxel.x, voxel.y, voxel.z};
        std::int64_t destination[3] = {0, 0, 0};
        for (int axis = 0; axis < 3; ++axis) {
            const int target = permutation[static_cast<std::size_t>(axis)];
            destination[target] = flip[static_cast<std::size_t>(axis)]
                                      ? maxAxis[axis] - source[axis]
                                      : source[axis];
        }
        out.push_back({destination[0], destination[1], destination[2], voxel.value});
    }
    return out;
}

std::vector<TestVoxelValue> adjacentInfeasibleVoxels()
{
    return {
        {0, 0, 0, 1.4777194847734136},  {0, 0, 1, -1.1085268928267542},
        {0, 1, 0, -1.238831655217267},  {0, 1, 1, -1.3881434650124307},
        {1, 0, 0, -0.6731226289419825}, {1, 0, 1, 1.3837750688784998},
        {1, 1, 0, 0.6498807813298736},  {1, 1, 1, -1.4434618250757174},
        {2, 0, 0, 0.836152279707909},   {2, 0, 1, -0.9792525998701621},
        {2, 1, 0, -0.06415935254932915}, {2, 1, 1, -0.542148126319999},
    };
}

std::vector<TestVoxelValue> singleInfeasibleVoxels()
{
    const std::array<double, 8> values{-0.2269974797964096, 1.0, 0.019949698820710182,
                                       -0.1246442198753357, -0.5900385975837708, 1.0, 1.0,
                                       -0.6097273826599121};
    std::vector<TestVoxelValue> voxels;
    for (int corner = 0; corner < 8; ++corner) {
        voxels.push_back({corner & 1, (corner >> 1) & 1, (corner >> 2) & 1,
                          values[static_cast<std::size_t>(corner)]});
    }
    return voxels;
}

// Only the research arm enables conflictLocalTriangulation. These
// regressions reproduce the shared-face fan chord, resolve DP-infeasible loops
// jointly (never by fan fallback or face deletion), preserve the vertex and
// triangle sets, and fail closed when the bounded search is exhausted.
void testConflictLocalTriangulation()
{
    MarchingCubesOptions candidate;
    candidate.conflictLocalTriangulation = true;

    // Chord fixture in all 48 orthogonal cube orientations.
    {
        int orientationFailures = 0;
        int legacyDefects = 0;
        const auto base = sharedFaceChordVoxels();
        std::array<int, 3> permutation{0, 1, 2};
        do {
            for (int flipBits = 0; flipBits < 8; ++flipBits) {
                const std::array<bool, 3> flip{static_cast<bool>(flipBits & 1),
                                               static_cast<bool>(flipBits & 2),
                                               static_cast<bool>(flipBits & 4)};
                const auto field =
                    buildVoxelField(transformTestVoxels(base, permutation, flip), 4);
                const auto legacy = extract(field);
                const auto fixed = extract(field, candidate);
                const bool ok =
                    fixed.audit.nonManifoldEdges == 0 &&
                    fixed.mesh.stats.degenerateTriangles == 0 &&
                    fixed.mesh.stats.sharedFaceFallbacks == 0 &&
                    fixed.mesh.vertices.size() == legacy.mesh.vertices.size() &&
                    fixed.mesh.triangles.size() == legacy.mesh.triangles.size() &&
                    fixed.audit.boundaryEdges == legacy.audit.boundaryEdges &&
                    fixed.audit.misorientedEdges <= legacy.audit.misorientedEdges;
                if (!ok) {
                    ++orientationFailures;
                }
                if (legacy.audit.nonManifoldEdges > 0) {
                    ++legacyDefects;
                }
            }
        } while (std::next_permutation(permutation.begin(), permutation.end()));
        require(orientationFailures == 0,
                "conflict-local chord: candidate must remove every shared-face non-manifold edge "
                "in all 48 orientations while preserving vertices, faces and boundary");
        require(legacyDefects > 0,
                "conflict-local chord: legacy fixture must reproduce the shared-face defect");
    }

    // Adjacent DP-infeasible pair: both loops share a face and are resolved in
    // one joint cluster, with no fan fallback, while geometry is preserved.
    {
        const auto voxels = adjacentInfeasibleVoxels();
        const auto field = buildVoxelField(voxels, 4);
        const auto legacy = extract(field);
        MarchingCubesOptions guarded;
        guarded.forbidSharedFaceDiagonals = true;
        const auto fallback = extract(field, guarded);
        const auto fixed = extract(field, candidate);
        require(fallback.mesh.stats.diagonalInfeasibleLoops == 2,
                "conflict-local adjacent pair: guarded mode sees two infeasible loops");
        require(fixed.mesh.stats.conflictLoops == 2 &&
                    fixed.mesh.stats.conflictResolvedLoops == 2 &&
                    fixed.mesh.stats.conflictClusters == 1 &&
                    fixed.mesh.stats.conflictMaxClusterLoops == 2 &&
                    fixed.mesh.stats.conflictSharedFaceDiagonals == 2,
                "conflict-local adjacent pair: joint cluster resolves both loops");
        require(fixed.mesh.stats.sharedFaceFallbacks == 0 &&
                    fixed.audit.nonManifoldEdges == 0 &&
                    fixed.mesh.stats.degenerateTriangles == 0,
                "conflict-local adjacent pair: no fan fallback, non-manifold or degenerate face");
        require(fixed.mesh.vertices.size() == legacy.mesh.vertices.size() &&
                    fixed.mesh.triangles.size() == legacy.mesh.triangles.size() &&
                    fixed.audit.boundaryEdges == legacy.audit.boundaryEdges,
                "conflict-local adjacent pair: vertex, triangle and boundary counts preserved");
        for (std::size_t index = 0; index < fixed.mesh.vertices.size(); ++index) {
            requireNear(fixed.mesh.vertices[index].position.x,
                        legacy.mesh.vertices[index].position.x, 1e-12,
                        "conflict-local adjacent pair: vertex positions unchanged");
            requireNear(fixed.mesh.vertices[index].position.y,
                        legacy.mesh.vertices[index].position.y, 1e-12,
                        "conflict-local adjacent pair: vertex positions unchanged");
            requireNear(fixed.mesh.vertices[index].position.z,
                        legacy.mesh.vertices[index].position.z, 1e-12,
                        "conflict-local adjacent pair: vertex positions unchanged");
        }
        const auto block3 = extract(buildVoxelField(voxels, 3), candidate);
        const auto block8 = extract(buildVoxelField(voxels, 8), candidate);
        requireIdentical(fixed.mesh, block3.mesh,
                         "conflict-local adjacent pair: block size 3 invariant");
        requireIdentical(fixed.mesh, block8.mesh,
                         "conflict-local adjacent pair: block size 8 invariant");
        const auto again = extract(field, candidate);
        requireIdentical(fixed.mesh, again.mesh, "conflict-local adjacent pair: deterministic");
    }

    // A single DP-infeasible loop is resolved locally, never fanned; budget 0
    // fails closed with cell telemetry instead of emitting a defect.
    {
        const auto field = buildVoxelField(singleInfeasibleVoxels(), 4);
        const auto fixed = extract(field, candidate);
        require(fixed.mesh.stats.conflictLoops == 1 &&
                    fixed.mesh.stats.conflictResolvedLoops == 1 &&
                    fixed.mesh.stats.sharedFaceFallbacks == 0 &&
                    fixed.audit.nonManifoldEdges == 0 &&
                    fixed.mesh.triangles.size() == 6,
                "conflict-local single loop: resolved to 6 triangles, 0 non-manifold / fallback");
        MarchingCubesOptions noBudget = candidate;
        noBudget.conflictSearchBudget = 0;
        bool threwTelemetry = false;
        try {
            (void)extract(field, noBudget);
        } catch (const std::runtime_error& error) {
            const std::string message = error.what();
            threwTelemetry = message.find("conflict-local triangulation") != std::string::npos &&
                             message.find("cell (0,0,0)") != std::string::npos;
        }
        require(threwTelemetry,
                "conflict-local budget 0: must fail closed with loop/cell telemetry");
        MarchingCubesOptions invalid = candidate;
        invalid.strictNoSharedFaceDiagonals = true;
        expectThrow<std::invalid_argument>(
            [&] { (void)extract(field, invalid); },
            "conflict-local + strict: mutually exclusive configuration must throw");
        MarchingCubesOptions feasibleBudget0 = candidate;
        feasibleBudget0.conflictSearchBudget = 0;
        const auto feasible = extract(buildVoxelField(sharedFaceChordVoxels(), 4),
                                      feasibleBudget0);
        require(feasible.audit.nonManifoldEdges == 0,
                "conflict-local budget 0: feasible field still extracts without a search");
    }

    // Smooth/separated controls preserve closedness, components and the gap.
    {
        arcmesh::SampleOptions sampleOptions;
        sampleOptions.voxelSize = 0.05;
        const auto sphere = arcmesh::sampleField(
            arcmesh::sphereField({0.0, 0.0, 0.0}, 0.9),
            arcmesh::centeredWindow({0.0, 0.0, 0.0}, 48, 0.05), sampleOptions);
        const auto legacy = extract(sphere);
        const auto fixed = extract(sphere, candidate);
        require(fixed.audit.boundaryEdges == 0 &&
                    fixed.audit.nonManifoldEdges == 0 &&
                    fixed.audit.components == 1 &&
                    fixed.mesh.vertices.size() == legacy.mesh.vertices.size() &&
                    fixed.mesh.triangles.size() == legacy.mesh.triangles.size(),
                "conflict-local sphere control: closed manifold, same vertex/face counts");
        const auto twoSpheres = [](double x, double y, double z) {
            const double first =
                std::sqrt((x + 0.8) * (x + 0.8) + y * y + z * z) - 0.55;
            const double second =
                std::sqrt((x - 0.75) * (x - 0.75) + y * y + z * z) - 0.18;
            return first < second ? first : second;
        };
        const auto pair = arcmesh::sampleField(
            twoSpheres, arcmesh::centeredWindow({0.0, 0.0, 0.0}, 64, 0.05), sampleOptions);
        const auto fixedPair = extract(pair, candidate);
        std::size_t gapVertices = 0;
        for (const auto& vertex : fixedPair.mesh.vertices) {
            const double radial =
                std::sqrt(vertex.position.y * vertex.position.y +
                          vertex.position.z * vertex.position.z);
            if (vertex.position.x > -0.20 && vertex.position.x < 0.52 && radial < 0.30) {
                ++gapVertices;
            }
        }
        require(fixedPair.audit.components == 2 &&
                    fixedPair.audit.boundaryEdges == 0 &&
                    fixedPair.audit.nonManifoldEdges == 0 && gapVertices == 0,
                "conflict-local two-sphere control: two closed pieces, gap preserved");
    }
    std::cout << "  conflict-local triangulation: shared-face chord, adjacent infeasible pair, "
                 "single infeasible loop, fail-closed budget and smooth controls passed\n";
}

// A real DP-infeasible loop from the frozen scan1 pp-soft field (cell (-44,-29,297),
// translated +64/+64/-288 to cell (20,35,9) in block (2,4,1)): no triangulation of its
// 8-crossing loop avoids shared-face diagonals. Non-strict mode falls back (counted);
// strict mode must throw with telemetry.
void testStrictInfeasibleLoop()
{
    const std::array<double, 8> values{-0.2269974797964096, 1.0, 0.019949698820710182,
                                       -0.1246442198753357, -0.5900385975837708, 1.0, 1.0,
                                       -0.6097273826599121};
    FusionResult field;
    field.voxelSize = 1.0;
    field.blockSize = 8;
    field.truncation = 3.0;
    FusionBlock block;
    block.key = {2, 4, 1}; // base (16, 32, 8); cell (20,35,9) -> local (4,3,1)
    block.voxels.assign(8 * 8 * 8, FusionVoxel{});
    for (int corner = 0; corner < 8; ++corner) {
        const int x = 20 + (corner & 1);
        const int y = 35 + ((corner >> 1) & 1);
        const int z = 9 + ((corner >> 2) & 1);
        FusionVoxel voxel;
        voxel.tsdf = static_cast<float>(values[static_cast<std::size_t>(corner)]);
        voxel.weight = 1.0f;
        block.voxels[static_cast<std::size_t>((z - 8) * 64 + (y - 32) * 8 + (x - 16))] = voxel;
    }
    field.blocks.push_back(std::move(block));

    MarchingCubesOptions guarded;
    guarded.forbidSharedFaceDiagonals = true;
    const auto fallback = extract(field, guarded);
    require(!fallback.mesh.triangles.empty(), "infeasible loop: non-strict still extracts");
    require(fallback.mesh.stats.diagonalInfeasibleLoops == 1,
            "infeasible loop: exactly one DP-infeasible loop, got " +
                std::to_string(fallback.mesh.stats.diagonalInfeasibleLoops));
    require(fallback.mesh.stats.sharedFaceFallbacks == 1,
            "infeasible loop: one fallback, got " +
                std::to_string(fallback.mesh.stats.sharedFaceFallbacks));

    MarchingCubesOptions strict;
    strict.strictNoSharedFaceDiagonals = true;
    expectThrow<std::runtime_error>(
        [&] { (void)extract(field, strict); },
        "infeasible loop: strict mode must throw");
    bool sawTelemetry = false;
    try {
        (void)extract(field, strict);
    } catch (const std::exception& error) {
        sawTelemetry = std::string(error.what()).find("20,35,9") != std::string::npos;
    }
    require(sawTelemetry, "infeasible loop: strict error must name the cell");
    std::cout << "  infeasible loop: non-strict falls back once, strict throws with cell "
                 "telemetry\n";
}


// --- Support-boundary diagonal-fan remedy ------------------------------------------------
//
// Minimal field: two face-disconnected cells around the grid edge x=0,y=0,z=0..1.
// Both are slabs (z=0 inside, z=1 outside), so their quads share exactly the edge
// crossing at (0.5, 0.5, 1.0): a two-fan boundary pinch. The cells between them are
// either absent (unknown support) or, in the connected control, one is present so the
// two sheets share a face and there is no pinch.

std::int64_t floorDiv(std::int64_t value, std::int64_t divisor)
{
    std::int64_t quotient = value / divisor;
    if ((value % divisor != 0) && ((value < 0) != (divisor < 0))) {
        --quotient;
    }
    return quotient;
}

FusionResult diagonalFanField(bool includeSecondCell, bool includeAdjacentCell)
{
    FusionResult field;
    field.voxelSize = 1.0;
    field.blockSize = 4;
    field.truncation = 2.0;
    std::map<arcmesh::FusionBlockKey, FusionBlock> blocks;
    auto set = [&](std::int64_t x, std::int64_t y, std::int64_t z, float value) {
        const std::int64_t b = 4;
        const arcmesh::FusionBlockKey key{floorDiv(x, b), floorDiv(y, b), floorDiv(z, b)};
        auto [it, inserted] = blocks.try_emplace(key);
        if (inserted) {
            it->second.key = key;
            it->second.voxels.assign(static_cast<std::size_t>(b * b * b), FusionVoxel{});
        }
        const std::int64_t lx = x - key.x * b;
        const std::int64_t ly = y - key.y * b;
        const std::int64_t lz = z - key.z * b;
        const std::size_t index =
            static_cast<std::size_t>((lz * b + ly) * b + lx);
        it->second.voxels[index].tsdf = value;
        it->second.voxels[index].weight = 1.0f;
    };
    auto slab = [&](std::int64_t x0, std::int64_t y0) {
        for (std::int64_t x = x0; x <= x0 + 1; ++x) {
            for (std::int64_t y = y0; y <= y0 + 1; ++y) {
                set(x, y, 0, -1.0f);
                set(x, y, 1, 1.0f);
            }
        }
    };
    slab(0, 0);
    if (includeSecondCell) {
        slab(-1, -1);
    }
    if (includeAdjacentCell) {
        slab(0, -1);
    }
    for (auto& [key, block] : blocks) {
        field.blocks.push_back(std::move(block));
    }
    return field;
}

std::size_t pinchedBoundaryVertices(const Mesh& mesh)
{
    std::map<std::pair<std::uint32_t, std::uint32_t>, int> edges;
    for (const auto& t : mesh.triangles) {
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t a = t[k];
            const std::uint32_t b = t[(k + 1) % 3];
            ++edges[{std::min(a, b), std::max(a, b)}];
        }
    }
    std::map<std::uint32_t, int> degree;
    for (const auto& [edge, count] : edges) {
        if (count == 1) {
            ++degree[edge.first];
            ++degree[edge.second];
        }
    }
    std::size_t pinched = 0;
    for (const auto& [vertex, value] : degree) {
        (void)vertex;
        if (value != 2) {
            ++pinched;
        }
    }
    return pinched;
}

void testDiagonalFanPinch()
{
    const FusionResult field = diagonalFanField(true, false);
    const auto legacy = extract(field);
    require(legacy.mesh.vertices.size() == 7, "diagonal fan: legacy has 7 vertices");
    require(legacy.mesh.triangles.size() == 4, "diagonal fan: legacy has 4 triangles");
    require(legacy.audit.boundaryEdges == 8, "diagonal fan: legacy has 8 boundary edges");
    require(legacy.audit.nonManifoldEdges == 0, "diagonal fan: legacy has no non-manifold edges");
    require(legacy.audit.components == 1, "diagonal fan: legacy is one component");
    require(pinchedBoundaryVertices(legacy.mesh) == 1,
            "diagonal fan: legacy has exactly one pinched boundary vertex");

    MarchingCubesOptions splitOptions;
    splitOptions.splitDiagonalEdgeFans = true;
    const auto split = extract(field, splitOptions);
    require(split.mesh.stats.diagonalFanSplits == 1, "diagonal fan: one split edge");
    require(split.mesh.vertices.size() == 8, "diagonal fan: split has 8 vertices");
    require(split.mesh.triangles.size() == 4, "diagonal fan: split keeps 4 triangles");
    require(split.audit.boundaryEdges == 8, "diagonal fan: split keeps 8 boundary edges");
    require(split.audit.nonManifoldEdges == 0, "diagonal fan: split is edge-manifold");
    require(split.audit.components == 2, "diagonal fan: the two sheets separate");
    require(pinchedBoundaryVertices(split.mesh) == 0,
            "diagonal fan: split has no pinched boundary vertex");
    const arcmesh::ObservedAudit contact = arcmesh::auditObservedEmbedding(split.mesh, {}, true);
    require(contact.intersections == 0, "diagonal fan: split has no contact or crossing");
    // The two copies sit at z = 1 +/- 0.01 (offset 0.02 -> half each side).
    std::vector<double> z;
    for (const auto& vertex : split.mesh.vertices) {
        if (std::fabs(vertex.position.x - 0.5) < 1e-9 &&
            std::fabs(vertex.position.y - 0.5) < 1e-9) {
            z.push_back(vertex.position.z);
        }
    }
    require(z.size() == 2, "diagonal fan: exactly two split copies at the shared edge");
    requireNear(std::fabs(z[0] - z[1]), 0.02, 1e-6, "diagonal fan: copies are 0.02 apart");
}

void testDiagonalFanConnectedControl()
{
    const FusionResult field = diagonalFanField(true, true);
    MarchingCubesOptions splitOptions;
    splitOptions.splitDiagonalEdgeFans = true;
    const auto split = extract(field, splitOptions);
    require(split.mesh.stats.diagonalFanSplits == 0,
            "connected control: adjacent cells are one sheet and must not split");
    require(pinchedBoundaryVertices(split.mesh) == 0,
            "connected control: no pinched boundary vertex");
    const auto legacy = extract(field);
    require(split.mesh.vertices.size() == legacy.mesh.vertices.size(),
            "connected control: vertex count unchanged");
    require(split.mesh.triangles.size() == legacy.mesh.triangles.size(),
            "connected control: triangle count unchanged");
}

void testDiagonalFanUnknownControl()
{
    const FusionResult field = diagonalFanField(false, false);
    MarchingCubesOptions splitOptions;
    splitOptions.splitDiagonalEdgeFans = true;
    const auto split = extract(field, splitOptions);
    require(split.mesh.stats.diagonalFanSplits == 0,
            "unknown control: a single supported cell must not split");
    require(split.mesh.vertices.size() == 4, "unknown control: one quad has four vertices");
    require(split.mesh.triangles.size() == 2, "unknown control: one quad has two triangles");
    require(pinchedBoundaryVertices(split.mesh) == 0,
            "unknown control: no pinched boundary vertex");
}

void testDiagonalFanOffsetValidation()
{
    const FusionResult field = diagonalFanField(true, false);
    MarchingCubesOptions zero;
    zero.splitDiagonalEdgeFans = true;
    zero.diagonalFanOffset = 0.0;
    expectThrow<std::invalid_argument>([&] { (void)extract(field, zero); },
                                       "fan offset: zero must be refused");
    MarchingCubesOptions tooLarge;
    tooLarge.splitDiagonalEdgeFans = true;
    tooLarge.diagonalFanOffset = 0.3;
    expectThrow<std::invalid_argument>([&] { (void)extract(field, tooLarge); },
                                       "fan offset: above a quarter voxel must be refused");
}

void testDiagonalFanOrdinarySphere()
{
    SceneOptions options;
    options.samplesPerAxis = 32;
    const FusionResult field = sampleScene(sphereScene({0.0, 0.0, 0.0}, 0.9), {}, options);
    const auto legacy = extract(field);
    MarchingCubesOptions splitOptions;
    splitOptions.splitDiagonalEdgeFans = true;
    const auto split = extract(field, splitOptions);
    require(split.mesh.stats.diagonalFanSplits == 0,
            "ordinary sphere: no diagonal fan at continuous support");
    require(split.mesh.vertices.size() == legacy.mesh.vertices.size(),
            "ordinary sphere: vertex count unchanged");
    require(split.mesh.triangles.size() == legacy.mesh.triangles.size(),
            "ordinary sphere: triangle count unchanged");
    require(split.audit.boundaryEdges == legacy.audit.boundaryEdges,
            "ordinary sphere: boundary edges unchanged");
    require(split.audit.nonManifoldEdges == 0, "ordinary sphere: manifold");
}

void testDiagonalFanPlyRoundTrip()
{
    const FusionResult field = diagonalFanField(true, false);
    MarchingCubesOptions splitOptions;
    splitOptions.splitDiagonalEdgeFans = true;
    const auto split = extract(field, splitOptions);
    const auto path = std::filesystem::temp_directory_path() / "arcmesh-diagonal-fan-split.ply";
    arcmesh::writePly(path, split.mesh);
    const arcmesh::PlyReadResult read = arcmesh::readPly(path);
    std::filesystem::remove(path);
    require(read.mesh.vertices.size() == split.mesh.vertices.size(),
            "fan round trip: vertex count survives float32 PLY");
    require(read.mesh.triangles.size() == split.mesh.triangles.size(),
            "fan round trip: triangle count survives float32 PLY");
    require(pinchedBoundaryVertices(read.mesh) == 0,
            "fan round trip: the split boundary stays unpinched at exported precision");
    for (std::size_t i = 0; i < read.mesh.vertices.size(); ++i) {
        requireNear(read.mesh.vertices[i].position.z, split.mesh.vertices[i].position.z, 1e-6,
                    "fan round trip: split z survives float32 PLY");
    }
}

FusionResult componentSupportField()
{
    FusionResult field;
    field.voxelSize = 1.0;
    field.blockSize = 4;
    field.truncation = 2.0;
    std::map<arcmesh::FusionBlockKey, FusionBlock> blocks;
    auto set = [&](std::int64_t x, std::int64_t y, std::int64_t z, float value, float weight) {
        const std::int64_t b = 4;
        const arcmesh::FusionBlockKey key{floorDiv(x, b), floorDiv(y, b), floorDiv(z, b)};
        auto [it, inserted] = blocks.try_emplace(key);
        if (inserted) {
            it->second.key = key;
            it->second.voxels.assign(static_cast<std::size_t>(b * b * b), FusionVoxel{});
        }
        const std::int64_t lx = x - key.x * b;
        const std::int64_t ly = y - key.y * b;
        const std::int64_t lz = z - key.z * b;
        FusionVoxel& voxel =
            it->second.voxels[static_cast<std::size_t>((lz * b + ly) * b + lx)];
        voxel.tsdf = value;
        voxel.weight = weight;
    };
    auto slab = [&](std::int64_t x0, std::int64_t y0, std::int64_t size, float weight) {
        for (std::int64_t x = x0; x < x0 + size; ++x) {
            for (std::int64_t y = y0; y < y0 + size; ++y) {
                set(x, y, 0, -1.0f, weight);
                set(x, y, 1, 1.0f, weight);
            }
        }
    };
    // One larger, fully supported component; one small component with the same
    // fused support; one low-weight island; one island outside every depth map.
    slab(0, 0, 4, 2.0f);
    slab(6, 0, 2, 2.0f);
    slab(40, 0, 2, 0.5f);
    for (auto& [key, block] : blocks) {
        field.blocks.push_back(std::move(block));
    }
    return field;
}

std::vector<arcmesh::FusionView> constantDepthViews(double depth, std::size_t count)
{
    std::vector<arcmesh::SweepPixel> pixels(64 * 64);
    for (arcmesh::SweepPixel& pixel : pixels) {
        pixel.depth = depth;
        pixel.inverseDepth = 1.0 / depth;
        pixel.valid = true;
    }
    std::vector<arcmesh::FusionView> views;
    static std::vector<std::vector<arcmesh::SweepPixel>> storage;
    storage.assign(count, pixels);
    for (std::size_t index = 0; index < count; ++index) {
        arcmesh::Camera camera;
        camera.id = index + 1;
        camera.width = 64;
        camera.height = 64;
        camera.intrinsics.fx = 8.0;
        camera.intrinsics.fy = 8.0;
        camera.intrinsics.cx = 32.0;
        camera.intrinsics.cy = 32.0;
        camera.worldToCamera.translation = {0.0, 0.0, 5.0};
        views.push_back({camera, storage[index].data(), nullptr});
    }
    return views;
}

void testComponentSupport()
{
    // Weight-supported components survive; a low-weight island with no depth
    // support is removed.  The largest component is always kept.
    {
        const FusionResult field = componentSupportField();
        auto extracted = extract(field);
        require(extracted.audit.components == 3,
                "component support: the fixture must extract three components, got " +
                    std::to_string(extracted.audit.components));
        arcmesh::ComponentSupportOptions options;
        options.minWeight = 1.1f;
        options.minDepthViews = 2;
        arcmesh::ComponentSupportStats stats;
        arcmesh::pruneUnsupportedComponents(field, extracted.mesh, {}, options, &stats);
        const MeshAudit audit = arcmesh::auditMesh(extracted.mesh);
        require(audit.components == 2,
                "component support: exactly the low-support island is removed, got " +
                    std::to_string(audit.components));
        require(stats.componentsBefore == 3 && stats.componentsAfter == 2 &&
                    stats.removedComponents == 1,
                "component support: the count is recorded");
        require(stats.removedFaces > 0 && stats.removedArea > 0.0,
                "component support: removed faces and area are recorded");
        require(stats.largestComponentFaceFraction > 0.5,
                "component support: the largest component fraction is recorded");
        require(audit.nonManifoldEdges == 0,
                "component support: pruning does not create non-manifold edges");
    }
    // Two independent depth views retain a low-weight component; the island
    // outside the views is still removed.  This is the small-supported-part
    // control: support evidence wins over a weak fusion weight.
    {
        FusionResult field = componentSupportField();
        // Lower every weight below the fusion floor so only depth support can
        // keep the small component.
        for (auto& block : field.blocks) {
            for (auto& voxel : block.voxels) {
                if (voxel.tsdf != 0.0f) {
                    voxel.weight = 0.5f;
                }
            }
        }
        auto extracted = extract(field);
        require(extracted.audit.components == 3,
                "depth support: the fixture must extract three components");
        const auto views = constantDepthViews(5.0, 2);
        arcmesh::ComponentSupportOptions options;
        options.minWeight = 1.1f;
        options.minDepthViews = 2;
        arcmesh::ComponentSupportStats stats;
        arcmesh::pruneUnsupportedComponents(field, extracted.mesh, views, options, &stats);
        const MeshAudit audit = arcmesh::auditMesh(extracted.mesh);
        require(audit.components == 2,
                "depth support: the depth-observed small part is retained and the far "
                "island is removed, got " + std::to_string(audit.components));
        require(stats.retainedByDepth == 1,
                "depth support: one non-largest component is retained by depth, got " +
                    std::to_string(stats.retainedByDepth));
        require(stats.removedComponents == 1,
                "depth support: the island outside every depth view is removed");
    }
}

void testDebrisCleanup()
{
    const auto addBox = [](Mesh& mesh, arcmesh::Vec3 centre, double half) {
        const std::uint32_t base = static_cast<std::uint32_t>(mesh.vertices.size());
        for (int corner = 0; corner < 8; ++corner) {
            arcmesh::MeshVertex vertex;
            vertex.position = {centre.x + ((corner & 1) ? half : -half),
                               centre.y + ((corner & 2) ? half : -half),
                               centre.z + ((corner & 4) ? half : -half)};
            vertex.normal = {0.0, 0.0, 1.0};
            mesh.vertices.push_back(vertex);
        }
        const std::array<std::array<std::uint32_t, 3>, 12> faces{{
            {0, 2, 1}, {1, 2, 3}, {4, 5, 6}, {5, 7, 6},
            {0, 1, 4}, {1, 5, 4}, {2, 6, 3}, {3, 6, 7},
            {0, 4, 2}, {2, 4, 6}, {1, 3, 5}, {3, 7, 5}}};
        for (const auto& face : faces) {
            mesh.triangles.push_back({base + face[0], base + face[1], base + face[2]});
        }
    };
    const auto addFan = [](Mesh& mesh, arcmesh::Vec3 centre, double radius,
                           std::size_t faces) {
        const std::uint32_t base = static_cast<std::uint32_t>(mesh.vertices.size());
        arcmesh::MeshVertex hub;
        hub.position = centre;
        hub.normal = {0.0, 0.0, 1.0};
        mesh.vertices.push_back(hub);
        for (std::size_t index = 0; index < faces; ++index) {
            const double angle = 6.2831853071795864769 * static_cast<double>(index) /
                                 static_cast<double>(faces);
            arcmesh::MeshVertex rim;
            rim.position = {centre.x + radius * std::cos(angle),
                            centre.y + radius * std::sin(angle), centre.z};
            rim.normal = {0.0, 0.0, 1.0};
            mesh.vertices.push_back(rim);
        }
        for (std::size_t index = 0; index < faces; ++index) {
            const std::uint32_t next =
                base + 1 + static_cast<std::uint32_t>((index + 1) % faces);
            mesh.triangles.push_back(
                {base, base + 1 + static_cast<std::uint32_t>(index), next});
        }
    };

    Mesh mesh;
    addBox(mesh, {0.0, 0.0, 0.0}, 1.0);                  // largest: area 24
    for (int index = 0; index < 3; ++index) {            // 12 faces, tiny area: debris
        addBox(mesh, {4.0 + index, 0.0, 0.0}, 0.001);
    }
    addFan(mesh, {-4.0, 0.0, 0.0}, 0.5, 70);             // 70 faces, 3.3% area: kept
    addFan(mesh, {-6.0, 0.0, 0.0}, 0.01, 100);           // 100 faces, tiny area: kept
    addBox(mesh, {0.0, 4.0, 0.0}, 0.4);                  // 12 faces, 2.7% area: kept

    const std::size_t facesBefore = mesh.triangles.size();
    const std::size_t verticesBefore = mesh.vertices.size();
    arcmesh::DebrisCleanupOptions options;
    arcmesh::DebrisCleanupStats stats;
    arcmesh::pruneDebrisComponents(mesh, options, &stats);
    require(stats.componentsBefore == 7,
            "debris cleanup: the fixture has seven components, got " +
                std::to_string(stats.componentsBefore));
    require(stats.removedComponents == 3,
            "debris cleanup: exactly the three tiny boxes are removed, got " +
                std::to_string(stats.removedComponents));
    require(stats.removedFaces == 36,
            "debris cleanup: three twelve-face boxes are removed");
    require(stats.componentsAfter == 4, "debris cleanup: four components remain");
    require(mesh.triangles.size() == facesBefore - 36,
            "debris cleanup: removed faces are dropped");
    require(mesh.vertices.size() == verticesBefore - 24,
            "debris cleanup: removed-only vertices are dropped");
    require(stats.removedArea > 0.0 && stats.removedArea < 1e-4,
            "debris cleanup: removed area is recorded and tiny");
    require(stats.largestArea > 23.9 && stats.largestArea < 24.1,
            "debris cleanup: the largest box area is recorded");
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);
    require(audit.components == 4, "debris cleanup: the compacted mesh has four components");
    require(audit.largestComponentFaceFraction > 0.05,
            "debris cleanup: the largest component is retained");

    // Default options must not remove a real multi-component object when no
    // component is both tiny by face count and tiny by area share.
    Mesh conservative;
    addBox(conservative, {0.0, 0.0, 0.0}, 1.0);
    addBox(conservative, {4.0, 0.0, 0.0}, 0.5); // 75% of the largest area
    const std::size_t conservativeFaces = conservative.triangles.size();
    arcmesh::pruneDebrisComponents(conservative, options, &stats);
    require(conservative.triangles.size() == conservativeFaces,
            "debris cleanup: a material separate part is not removed");
    require(stats.removedComponents == 0,
            "debris cleanup: a material separate part is not counted as removed");

    // Opt-in single-object retention: every non-largest component is removed even when it
    // carries real faces and area; the largest component is retained unchanged.
    Mesh keepLargest = conservative;
    arcmesh::DebrisCleanupOptions keepOptions = options;
    keepOptions.keepLargestOnly = true;
    arcmesh::DebrisCleanupStats keepStats;
    arcmesh::pruneDebrisComponents(keepLargest, keepOptions, &keepStats);
    require(keepStats.componentsBefore == 2 && keepStats.componentsAfter == 1 &&
                keepStats.removedComponents == 1,
            "debris cleanup keep-largest: the material second part is removed");
    require(keepLargest.triangles.size() == 12,
            "debris cleanup keep-largest: only the largest box triangles remain");
    const arcmesh::MeshAudit keptAudit = arcmesh::auditMesh(keepLargest);
    require(keptAudit.components == 1 && keptAudit.largestComponentFaceFraction == 1.0,
            "debris cleanup keep-largest: the compacted mesh is one component");
    require(keepLargest.vertices.size() == 8,
            "debris cleanup keep-largest: removed-only vertices are dropped");

    // Byte-for-byte determinism on two copies.
    Mesh first;
    Mesh second;
    for (Mesh* target : {&first, &second}) {
        addBox(*target, {0.0, 0.0, 0.0}, 1.0);
        addBox(*target, {4.0, 0.0, 0.0}, 0.001);
        addFan(*target, {-4.0, 0.0, 0.0}, 0.5, 70);
    }
    arcmesh::pruneDebrisComponents(first, options, nullptr);
    arcmesh::pruneDebrisComponents(second, options, nullptr);
    require(first.vertices.size() == second.vertices.size() &&
                first.triangles.size() == second.triangles.size(),
            "debris cleanup: repeated cleanup has the same topology size");
    for (std::size_t index = 0; index < first.vertices.size(); ++index) {
        require(first.vertices[index].position.x == second.vertices[index].position.x &&
                    first.vertices[index].position.y == second.vertices[index].position.y &&
                    first.vertices[index].position.z == second.vertices[index].position.z,
                "debris cleanup: retained vertices are copied byte-for-byte");
    }
    for (std::size_t index = 0; index < first.triangles.size(); ++index) {
        require(first.triangles[index] == second.triangles[index],
                "debris cleanup: retained triangle order is deterministic");
    }

    // A single-component mesh is untouched.
    Mesh single;
    addBox(single, {0.0, 0.0, 0.0}, 1.0);
    const std::size_t singleFaces = single.triangles.size();
    arcmesh::pruneDebrisComponents(single, options, &stats);
    require(single.triangles.size() == singleFaces && stats.removedComponents == 0,
            "debris cleanup: a single component is a no-op");
}

template <class Action>
void run(std::string_view name, Action action)
{
    action();
    std::cout << "PASS " << name << '\n';
}

} // namespace

int main()
{
    try {
        run("sphere", testSphere);
        run("box", testBox);
        run("torus", testTorus);
        run("saddle", testSaddle);
        run("ambiguous cell", testAmbiguousCell);
        run("thin plate", testThinPlate);
        run("two components", testTwoComponents);
        run("open sheet and unknown", testOpenSheetAndUnknown);
        run("exact zero", testExactZero);
        run("brick seams", testBrickSeams);
        run("huge offsets", testHugeOffsets);
        run("ply round trip", testPlyRoundTrip);
        run("free space policy", testFreeSpacePolicy);
        run("shared face chord", testSharedFaceChord);
        run("conflict-local triangulation", testConflictLocalTriangulation);
        run("strict infeasible loop", testStrictInfeasibleLoop);
        run("validation", testValidation);
        run("diagonal fan pinch", testDiagonalFanPinch);
        run("diagonal fan connected control", testDiagonalFanConnectedControl);
        run("diagonal fan unknown control", testDiagonalFanUnknownControl);
        run("diagonal fan offset validation", testDiagonalFanOffsetValidation);
        run("diagonal fan ordinary sphere", testDiagonalFanOrdinarySphere);
        run("diagonal fan ply round trip", testDiagonalFanPlyRoundTrip);
        run("component support", testComponentSupport);
        run("debris cleanup", testDebrisCleanup);
        std::cout << "All marching cubes tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Marching cubes test failed: " << error.what() << '\n';
        return 1;
    }
}
