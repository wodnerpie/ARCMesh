#include "geometry/analytic_field.h"
#include "geometry/marching_cubes.h"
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
        run("validation", testValidation);
        std::cout << "All marching cubes tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Marching cubes test failed: " << error.what() << '\n';
        return 1;
    }
}
