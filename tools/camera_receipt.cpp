// Native camera sensitivity receipt for the frozen scan1 depth cameras.
//
// Reads the retained AMDP cameras (actual width/height, radial-tangential
// distortion) and the reconstructed mesh, projects each vertex, then unprojects
// the same (u,v,camera-z) with the nominal and a perturbed camera using the
// production camera math. Displacement is reported in native units and in the
// frozen Sim(3) truth frame (149.0368783139057 mm/native).

#include "app/stage_artifacts.h"
#include "geometry/camera.h"
#include "geometry/math.h"
#include "geometry/ply.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Options {
    std::filesystem::path run;
    std::filesystem::path mesh;
    std::filesystem::path out;
    double mmPerNative = 149.0368783139057;
    double maxTranslationMm = 0.2;
};

Options parse(int argc, char* argv[])
{
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        auto need = [&](const char* name) -> std::string {
            if (++index == argc) {
                throw std::invalid_argument(std::string("missing value for ") + name);
            }
            return argv[index];
        };
        if (flag == "--run") {
            options.run = need("--run");
        } else if (flag == "--mesh") {
            options.mesh = need("--mesh");
        } else if (flag == "--out") {
            options.out = need("--out");
        } else if (flag == "--scale-mm-per-native") {
            options.mmPerNative = std::stod(need("--scale-mm-per-native"));
        } else if (flag == "--max-translation-mm") {
            options.maxTranslationMm = std::stod(need("--max-translation-mm"));
        } else {
            throw std::invalid_argument("unknown option " + flag);
        }
    }
    if (options.run.empty() || options.mesh.empty() || options.out.empty()) {
        throw std::invalid_argument("requires --run DIR --mesh FILE --out FILE");
    }
    return options;
}

arcmesh::Mat3 rotationExp(const arcmesh::Vec3& axis, double angle)
{
    const arcmesh::Vec3 unit = arcmesh::normalized(axis);
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    const double t = 1.0 - c;
    arcmesh::Mat3 out;
    out.m[0] = t * unit.x * unit.x + c;
    out.m[1] = t * unit.x * unit.y - s * unit.z;
    out.m[2] = t * unit.x * unit.z + s * unit.y;
    out.m[3] = t * unit.x * unit.y + s * unit.z;
    out.m[4] = t * unit.y * unit.y + c;
    out.m[5] = t * unit.y * unit.z - s * unit.x;
    out.m[6] = t * unit.x * unit.z - s * unit.y;
    out.m[7] = t * unit.y * unit.z + s * unit.x;
    out.m[8] = t * unit.z * unit.z + c;
    return out;
}

double percentile(std::vector<double> values, double fraction)
{
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double position = fraction * static_cast<double>(values.size() - 1);
    const auto lower = static_cast<std::size_t>(std::floor(position));
    const auto upper = static_cast<std::size_t>(std::ceil(position));
    if (lower == upper) {
        return values[lower];
    }
    const double weight = position - static_cast<double>(lower);
    return values[lower] * (1.0 - weight) + values[upper] * weight;
}

std::string number(double value)
{
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}

struct Row {
    std::string kind;
    double delta = 0.0;
    std::vector<double> values;
};

} // namespace

int main(int argc, char* argv[])
{
    try {
        const Options options = parse(argc, argv);
        std::vector<std::filesystem::path> paths;
        for (const auto& entry : std::filesystem::directory_iterator(options.run)) {
            if (entry.is_regular_file() && entry.path().extension() == ".depth") {
                paths.push_back(entry.path());
            }
        }
        std::sort(paths.begin(), paths.end());
        if (paths.empty()) {
            throw std::runtime_error("no depth artifacts in " + options.run.generic_string());
        }
        std::vector<arcmesh::app::artifacts::DepthArtifact> depths;
        for (const auto& path : paths) {
            depths.push_back(arcmesh::app::artifacts::readDepth(path));
        }
        const arcmesh::PlyReadResult mesh = arcmesh::readPly(options.mesh);
        if (mesh.mesh.vertices.empty()) {
            throw std::runtime_error("empty mesh");
        }

        std::vector<Row> rows;
        auto indexOf = [&](const std::string& kind, double delta) -> std::size_t {
            for (std::size_t index = 0; index < rows.size(); ++index) {
                if (rows[index].kind == kind && rows[index].delta == delta) {
                    return index;
                }
            }
            rows.push_back({kind, delta, {}});
            return rows.size() - 1;
        };
        auto measure = [&](const std::string& kind, double delta,
                           const arcmesh::Camera& nominal,
                           const arcmesh::Camera& perturbed) {
            std::vector<double>& values = rows[indexOf(kind, delta)].values;
            for (const auto& vertex : mesh.mesh.vertices) {
                const arcmesh::ProjectedPoint projected =
                    arcmesh::project(nominal, vertex.position);
                if (!projected.valid || !arcmesh::inImage(nominal, projected.u, projected.v)) {
                    continue;
                }
                const arcmesh::UnprojectedPoint before =
                    arcmesh::unproject(nominal, projected.u, projected.v, projected.depth);
                const arcmesh::UnprojectedPoint after =
                    arcmesh::unproject(perturbed, projected.u, projected.v, projected.depth);
                if (!before.valid || !after.valid) {
                    continue;
                }
                values.push_back(arcmesh::norm(after.world - before.world));
            }
        };

        for (const auto& depth : depths) {
            const arcmesh::Camera& nominal = depth.camera;
            for (double delta : {-0.002, -0.001, 0.001, 0.002}) {
                arcmesh::Camera perturbed = nominal;
                perturbed.intrinsics.fx *= (1.0 + delta);
                perturbed.intrinsics.fy *= (1.0 + delta);
                measure("focal", delta, nominal, perturbed);
            }
            for (double delta : {-1.0, -0.5, 0.5, 1.0}) {
                arcmesh::Camera perturbedX = nominal;
                perturbedX.intrinsics.cx += delta;
                measure("principal_x", delta, nominal, perturbedX);
                arcmesh::Camera perturbedY = nominal;
                perturbedY.intrinsics.cy += delta;
                measure("principal_y", delta, nominal, perturbedY);
                arcmesh::Camera perturbedXY = nominal;
                perturbedXY.intrinsics.cx += delta;
                perturbedXY.intrinsics.cy += delta;
                measure("principal_xy", delta, nominal, perturbedXY);
            }
            for (double delta : {-0.005, 0.005}) {
                arcmesh::Camera perturbed = nominal;
                perturbed.worldToCamera.rotation =
                    nominal.worldToCamera.rotation * rotationExp({1.0, 1.0, 0.5},
                                                                delta * 3.14159265358979323846 /
                                                                    180.0);
                measure("rotation", delta, nominal, perturbed);
            }
            const double nativeMm = options.maxTranslationMm / options.mmPerNative;
            for (double sign : {-1.0, 1.0}) {
                for (int axis = 0; axis < 3; ++axis) {
                    arcmesh::Vec3 offset{0.0, 0.0, 0.0};
                    const double* fields[3] = {&offset.x, &offset.y, &offset.z};
                    *const_cast<double*>(fields[axis]) = sign * nativeMm;
                    arcmesh::Camera perturbed = nominal;
                    perturbed.worldToCamera.translation =
                        nominal.worldToCamera.translation -
                        nominal.worldToCamera.rotation * offset;
                    measure(std::string("translation_") + "xyz"[axis] + "_mm",
                            sign * options.maxTranslationMm, nominal, perturbed);
                }
            }
        }

        std::ostringstream json;
        json << std::setprecision(17)
             << "{\n  \"schema_version\": 1,\n"
             << "  \"kind\": \"arcmesh_camera_receipt\",\n"
             << "  \"run\": \"" << options.run.generic_string() << "\",\n"
             << "  \"mesh\": \"" << options.mesh.generic_string() << "\",\n"
             << "  \"mm_per_native\": " << options.mmPerNative << ",\n"
             << "  \"translation_grid_mm\": " << options.maxTranslationMm << ",\n"
             << "  \"camera\": {\"width\": " << depths.front().camera.width
             << ", \"height\": " << depths.front().camera.height
             << ", \"model\": " << static_cast<unsigned>(depths.front().camera.intrinsics.model)
             << ", \"fx\": " << depths.front().camera.intrinsics.fx
             << ", \"fy\": " << depths.front().camera.intrinsics.fy
             << ", \"cx\": " << depths.front().camera.intrinsics.cx
             << ", \"cy\": " << depths.front().camera.intrinsics.cy
             << ", \"k1\": " << depths.front().camera.intrinsics.k1
             << ", \"k2\": " << depths.front().camera.intrinsics.k2
             << ", \"p1\": " << depths.front().camera.intrinsics.p1
             << ", \"p2\": " << depths.front().camera.intrinsics.p2
             << ", \"k3\": " << depths.front().camera.intrinsics.k3 << "},\n"
             << "  \"rows\": [\n";
        for (std::size_t index = 0; index < rows.size(); ++index) {
            const Row& row = rows[index];
            const double medianNative = percentile(row.values, 0.5);
            const double p90Native = percentile(row.values, 0.9);
            const double maxNative = row.values.empty()
                                         ? 0.0
                                         : *std::max_element(row.values.begin(), row.values.end());
            json << "    {\"kind\": \"" << row.kind << "\", \"delta\": " << row.delta
                 << ", \"n\": " << row.values.size()
                 << ", \"median_native\": " << number(medianNative)
                 << ", \"p90_native\": " << number(p90Native)
                 << ", \"max_native\": " << number(maxNative)
                 << ", \"median_mm\": " << number(medianNative * options.mmPerNative)
                 << ", \"p90_mm\": " << number(p90Native * options.mmPerNative)
                 << ", \"max_mm\": " << number(maxNative * options.mmPerNative)
                 << "}" << (index + 1 == rows.size() ? "\n" : ",\n");
        }
        json << "  ],\n"
             << "  \"note\": \"ray displacement is camera sensitivity, not mesh causality; distortion and actual AMDP width/height are used\"\n"
             << "}\n";
        std::filesystem::create_directories(options.out.parent_path());
        std::ofstream out(options.out, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("cannot write " + options.out.generic_string());
        }
        out << json.str();
        std::cout << json.str();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "camera_receipt: " << error.what() << '\n';
        return 1;
    }
}
