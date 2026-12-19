#include "geometry/analytic_field.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"
#include "geometry/ply.h"
#include "json.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kPaddingVoxels = 4.0;

struct Options {
    std::string shape = "sphere";
    std::uint32_t resolution = 64;
    std::uint32_t block = 8;
    std::filesystem::path output;
    bool json = false;
};

// A numeric option has to say which option it could not read, and a negative
// value must be refused here rather than wrap (std::stoul("-1")) into a
// near-4-billion count the shape window would then try to sample.
std::uint32_t parseCount(std::wstring_view flag, const wchar_t* text)
{
    try {
        const std::wstring value(text);
        std::size_t used = 0;
        const auto parsed = std::stoull(value, &used);
        if (used != value.size() || parsed > 0xffffffffull) {
            throw std::invalid_argument("bad count");
        }
        return static_cast<std::uint32_t>(parsed);
    } catch (...) {
        std::wstring message = std::wstring(flag) +
                               L" wants a non-negative integer, got " + std::wstring(text);
        throw std::invalid_argument(std::string(message.begin(), message.end()));
    }
}

Options parse(int count, wchar_t* const args[])
{
    Options options;
    auto needValue = [&](int& index) -> const wchar_t* {
        if (++index == count) {
            throw std::invalid_argument("Extract option missing its value.");
        }
        return args[index];
    };
    for (int index = 0; index < count; ++index) {
        const std::wstring_view flag = args[index];
        if (flag == L"--json") {
            options.json = true;
        } else if (flag == L"--shape") {
            const std::wstring text = needValue(index);
            options.shape = std::string(text.begin(), text.end());
        } else if (flag == L"--resolution") {
            options.resolution = parseCount(flag, needValue(index));
        } else if (flag == L"--block") {
            options.block = parseCount(flag, needValue(index));
        } else if (flag == L"--output") {
            options.output = needValue(index);
        } else {
            throw std::invalid_argument("Unknown extract option.");
        }
    }
    if (options.output.empty()) {
        throw std::invalid_argument(
            "Extract requires --shape sphere|box|torus --resolution N [--block N] --output PATH.ply "
            "[--json].");
    }
    if (options.shape != "sphere" && options.shape != "box" && options.shape != "torus") {
        throw std::invalid_argument("--shape must be sphere, box or torus.");
    }
    if (options.block < 1) {
        throw std::invalid_argument("--block must be at least 1.");
    }
    if (options.resolution <= 2 * kPaddingVoxels + 8.0) {
        throw std::invalid_argument("--resolution must be at least 24.");
    }
    return options;
}

struct ShapeSpec {
    arcmesh::FieldFunction value;
    double halfSize = 1.0; // world half size of the shape, sets the sample window
    double analyticVolume = 0.0;
    std::string parameters;
};

ShapeSpec makeShape(const std::string& name)
{
    if (name == "sphere") {
        const double radius = 1.0;
        return {arcmesh::sphereField({0.0, 0.0, 0.0}, radius), radius,
                4.0 / 3.0 * kPi * radius * radius * radius, "radius 1"};
    }
    if (name == "box") {
        const arcmesh::Vec3 halfExtents{0.8, 0.8, 0.8};
        return {arcmesh::boxField({0.0, 0.0, 0.0}, halfExtents), halfExtents.x,
                8.0 * halfExtents.x * halfExtents.y * halfExtents.z, "half extents 0.8 0.8 0.8"};
    }
    const double major = 0.9;
    const double minor = 0.35;
    return {arcmesh::torusField({0.0, 0.0, 0.0}, major, minor), major + minor,
            2.0 * kPi * kPi * major * minor * minor, "major 0.9 minor 0.35"};
}

struct Accuracy {
    double maxError = 0.0;  // |field(vertex)|, world units
    double meanError = 0.0;
    double relativeVolumeError = 0.0;
};

Accuracy measure(const arcmesh::FieldFunction& field, const arcmesh::Mesh& mesh,
                 const arcmesh::MeshAudit& audit, double analyticVolume)
{
    Accuracy accuracy;
    double sum = 0.0;
    for (const auto& vertex : mesh.vertices) {
        const double error = std::fabs(
            field(vertex.position.x, vertex.position.y, vertex.position.z));
        accuracy.maxError = std::max(accuracy.maxError, error);
        sum += error;
    }
    accuracy.meanError = mesh.vertices.empty() ? 0.0 : sum / mesh.vertices.size();
    if (audit.boundaryEdges == 0 && analyticVolume > 0.0) {
        accuracy.relativeVolumeError =
            std::fabs(audit.signedVolume - analyticVolume) / analyticVolume;
    }
    return accuracy;
}

void writeText(const Options& options, const ShapeSpec& shape, double voxelSize,
               const arcmesh::FusionResult& field, const arcmesh::Mesh& mesh,
               const arcmesh::MeshAudit& audit, const Accuracy& accuracy, double sampleSeconds,
               double extractSeconds, std::uintmax_t bytes)
{
    std::cout << "Marching Cubes extract: shape " << options.shape << " (" << shape.parameters
              << ")\n"
              << "  Resolution " << options.resolution << " voxels per axis, voxel size "
              << voxelSize << ", block " << options.block << " (" << field.stats.activeBlocks
              << " blocks, " << field.stats.totalVoxels << " voxels)\n"
              << "  Mesh: vertices " << mesh.vertices.size() << ", triangles "
              << mesh.triangles.size() << ", cells extracted " << mesh.stats.cellsExtracted
              << ", unsupported " << mesh.stats.cellsUnsupported << ", ambiguous faces "
              << mesh.stats.ambiguousFaces << "\n"
              << "  Topology: boundary edges " << audit.boundaryEdges << ", non-manifold edges "
              << audit.nonManifoldEdges << ", misoriented edges " << audit.misorientedEdges
              << ", components " << audit.components << ", Euler " << audit.eulerCharacteristic
              << ", degenerate triangles " << mesh.stats.degenerateTriangles << "\n"
              << "  Watertight " << (audit.boundaryEdges == 0 ? "yes" : "no") << ", manifold "
              << (audit.nonManifoldEdges == 0 && audit.misorientedEdges == 0 ? "yes" : "no")
              << ", outward winding " << (audit.signedVolume > 0.0 ? "yes" : "no")
              << ", signed volume " << audit.signedVolume << " against analytic "
              << shape.analyticVolume << " (" << 100.0 * accuracy.relativeVolumeError
              << "% error)\n"
              << "  Extraction error against the analytic surface: max " << accuracy.maxError
              << " (" << accuracy.maxError / voxelSize << " voxels), mean "
              << accuracy.meanError << " (" << accuracy.meanError / voxelSize << " voxels)\n"
              << "  Time: sampling " << sampleSeconds << " s, extraction " << extractSeconds
              << " s\n"
              << "  PLY: " << options.output.string() << " (" << bytes << " bytes)\n"
              << std::flush;
}

void writeJson(const Options& options, const ShapeSpec& shape, double voxelSize,
               const arcmesh::FieldWindow& window, const arcmesh::FusionResult& field,
               const arcmesh::Mesh& mesh, const arcmesh::MeshAudit& audit,
               const Accuracy& accuracy, double sampleSeconds, double extractSeconds,
               std::uintmax_t bytes)
{
    using arcmesh::app::writeJsonString;
    std::cout << "{\"schema_version\":1,\"stage\":\"t021_extract\",\"shape\":";
    writeJsonString(std::cout, options.shape);
    std::cout << ",\"parameters\":";
    writeJsonString(std::cout, shape.parameters);
    std::cout << ",\"compiler\":";
    writeJsonString(std::cout, ARCMESH_COMPILER);
    std::cout << ",\"build_type\":";
    writeJsonString(std::cout, ARCMESH_BUILD_TYPE);
    std::cout << ",\"resolution\":" << options.resolution << ",\"voxel_size\":" << voxelSize
              << ",\"block_size\":" << options.block
              << ",\"truncation_voxels\":2,\"sampling\":\"signed_distance\""
              << ",\"window\":{\"origin\":[" << window.origin[0] << ',' << window.origin[1] << ','
              << window.origin[2] << "],\"count\":[" << window.count[0] << ',' << window.count[1]
              << ',' << window.count[2] << "]}"
              << ",\"blocks\":" << field.stats.activeBlocks << ",\"voxels\":"
              << field.stats.totalVoxels << ",\"mesh\":{\"vertices\":" << mesh.vertices.size()
              << ",\"triangles\":" << mesh.triangles.size() << ",\"cells_extracted\":"
              << mesh.stats.cellsExtracted << ",\"cells_unsupported\":"
              << mesh.stats.cellsUnsupported << ",\"cells_visited\":" << mesh.stats.cellsVisited
              << ",\"ambiguous_faces\":" << mesh.stats.ambiguousFaces
              << ",\"crossing_loops\":" << mesh.stats.crossingLoops
              << ",\"degenerate_triangles\":" << mesh.stats.degenerateTriangles << '}'
              << ",\"topology\":{\"boundary_edges\":" << audit.boundaryEdges
              << ",\"non_manifold_edges\":" << audit.nonManifoldEdges
              << ",\"misoriented_edges\":" << audit.misorientedEdges
              << ",\"repeated_index_triangles\":" << audit.repeatedIndexTriangles
              << ",\"edges\":" << audit.edges << ",\"components\":" << audit.components
              << ",\"euler_characteristic\":" << audit.eulerCharacteristic
              << ",\"watertight\":" << (audit.boundaryEdges == 0 ? "true" : "false")
              << ",\"manifold\":"
              << (audit.nonManifoldEdges == 0 && audit.misorientedEdges == 0 ? "true" : "false")
              << ",\"outward_winding\":" << (audit.signedVolume > 0.0 ? "true" : "false") << '}'
              << ",\"volume\":{\"signed\":" << audit.signedVolume
              << ",\"analytic\":" << shape.analyticVolume
              << ",\"relative_error\":" << accuracy.relativeVolumeError << '}'
              << ",\"accuracy\":{\"max_error\":" << accuracy.maxError
              << ",\"mean_error\":" << accuracy.meanError << ",\"max_error_voxels\":"
              << accuracy.maxError / voxelSize << ",\"mean_error_voxels\":"
              << accuracy.meanError / voxelSize << '}'
              << ",\"seconds\":{\"sampling\":" << sampleSeconds
              << ",\"extraction\":" << extractSeconds
              << ",\"total\":" << sampleSeconds + extractSeconds << '}'
              << ",\"ply\":{\"path\":";
    writeJsonString(std::cout, options.output.string());
    std::cout << ",\"bytes\":" << bytes << "}}\n" << std::flush;
    if (!std::cout) {
        throw std::runtime_error("Could not write the extract diagnostic.");
    }
}

} // namespace

int runExtract(int count, wchar_t* const args[])
{
    try {
        const Options options = parse(count, args);
        const ShapeSpec shape = makeShape(options.shape);

        const double resolution = static_cast<double>(options.resolution);
        const double voxelSize = 2.0 * shape.halfSize / (resolution - 2.0 * kPaddingVoxels);
        arcmesh::SampleOptions sample;
        sample.voxelSize = voxelSize;
        sample.blockSize = options.block;
        sample.truncationVoxels = 2.0;
        const arcmesh::FieldWindow window =
            arcmesh::centeredWindow({0.0, 0.0, 0.0}, options.resolution, voxelSize);

        const auto sampleStart = std::chrono::steady_clock::now();
        const arcmesh::FusionResult field = arcmesh::sampleField(shape.value, window, sample);
        const double sampleSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - sampleStart).count();

        const auto extractStart = std::chrono::steady_clock::now();
        const arcmesh::Mesh mesh = arcmesh::extractSurface(field);
        const double extractSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - extractStart).count();
        if (mesh.triangles.empty()) {
            throw std::runtime_error("Extraction produced no triangles.");
        }
        const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);
        const Accuracy accuracy =
            measure(shape.value, mesh, audit, shape.analyticVolume);

        arcmesh::writePly(options.output, mesh);
        const auto bytes = std::filesystem::file_size(options.output);

        std::cout << std::setprecision(9);
        if (options.json) {
            writeJson(options, shape, voxelSize, window, field, mesh, audit, accuracy,
                      sampleSeconds, extractSeconds, bytes);
        } else {
            writeText(options, shape, voxelSize, field, mesh, audit, accuracy, sampleSeconds,
                      extractSeconds, bytes);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Extract: " << error.what() << '\n';
        return 1;
    }
}
