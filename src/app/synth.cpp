// `arcmesh synth-capture`: a deterministic RGB-only controlled capture of an analytic shape
// with calibrated cameras, for W2 evaluation against exact geometry. The analytic mesh is
// used only to render views and to place cameras; the truth is the analytic shape itself
// (written to truth.json), never the model: the COLMAP text model carries cameras and poses
// only (points3D.txt is empty), and the depth bounds a reconstruction may be given are
// declared in truth.json as predetermined from the capture setup.
//
// Units are the analytic units of the shape (sphere radius 1, centre origin). Cameras are
// already in world frame, so the permitted alignment is the identity; the observation mask
// is "none" (every pixel is usable).

#include "geometry/camera.h"
#include "geometry/math.h"
#include "geometry/raster.h"
#include "geometry/se3.h"
#include "image/encode.h"
#include "surface_stage.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    std::filesystem::path out;
    std::string shape = "sphere";
    std::uint32_t resolution = 160;
    std::uint32_t block = 8;
    std::uint32_t views = 12;
    std::uint32_t width = 512;
    std::uint32_t height = 512;
    double cellsPerUnit = 16.0;
    std::string texture = "checker";
    bool json = false;
};

// Named numeric parsing, as in texture.cpp: the exception std::stoul /
// std::stod throw on their own names nothing, and a negative count would
// wrap into a huge value instead of being refused by name.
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

double parseNumber(std::wstring_view flag, const wchar_t* text)
{
    try {
        const std::wstring value(text);
        std::size_t used = 0;
        const double parsed = std::stod(value, &used);
        if (used != value.size()) {
            throw std::invalid_argument("bad number");
        }
        return parsed;
    } catch (...) {
        std::wstring message = std::wstring(flag) + L" wants a number, got " +
                               std::wstring(text);
        throw std::invalid_argument(std::string(message.begin(), message.end()));
    }
}

Options parse(int count, wchar_t* const args[])
{
    Options options;
    auto needValue = [&](int& index) -> const wchar_t* {
        if (++index == count) {
            throw std::invalid_argument("synth-capture option missing its value.");
        }
        return args[index];
    };
    for (int index = 0; index < count; ++index) {
        const std::wstring_view flag = args[index];
        if (flag == L"--json") {
            options.json = true;
        } else if (flag == L"--out") {
            options.out = needValue(index);
        } else if (flag == L"--shape") {
            const std::wstring value(needValue(index));
            options.shape = std::string(value.begin(), value.end());
        } else if (flag == L"--resolution") {
            options.resolution = parseCount(flag, needValue(index));
        } else if (flag == L"--block") {
            options.block = parseCount(flag, needValue(index));
        } else if (flag == L"--views") {
            options.views = parseCount(flag, needValue(index));
        } else if (flag == L"--width") {
            options.width = parseCount(flag, needValue(index));
        } else if (flag == L"--height") {
            options.height = parseCount(flag, needValue(index));
        } else if (flag == L"--cells-per-unit") {
            options.cellsPerUnit = parseNumber(flag, needValue(index));
        } else if (flag == L"--texture") {
            const std::wstring value(needValue(index));
            options.texture = std::string(value.begin(), value.end());
        } else {
            throw std::invalid_argument("Unknown synth-capture option.");
        }
    }
    if (options.out.empty()) {
        throw std::invalid_argument("synth-capture requires --out DIRECTORY. Optional: [--shape "
                                    "sphere] [--resolution N] [--block N] [--views N] "
                                    "[--width N] [--height N] [--cells-per-unit D] "
                                    "[--texture checker|hash] [--json].");
    }
    // Limited scope on purpose: truth.json describes the unit sphere, so only sphere captures
    // are emitted; box/torus are refused rather than written with wrong truth.
    if (options.shape != "sphere") {
        throw std::invalid_argument("--shape only supports sphere: the truth file is the unit "
                                    "sphere, so other shapes are refused instead of mislabeled.");
    }
    if (options.views < 3 || options.views > 64) {
        throw std::invalid_argument("--views must be between 3 and 64.");
    }
    if (options.resolution < 24 || options.resolution > 100000) {
        throw std::invalid_argument("--resolution must be in [24, 100000].");
    }
    if (options.block < 1 || options.block > 64) {
        throw std::invalid_argument("--block must be in [1, 64].");
    }
    if (options.width < 64 || options.width > 16384 || options.height < 64 ||
        options.height > 16384) {
        throw std::invalid_argument("--width/--height must be in [64, 16384].");
    }
    if (!std::isfinite(options.cellsPerUnit) || options.cellsPerUnit <= 0.0 ||
        options.cellsPerUnit > 1.0e6) {
        throw std::invalid_argument("--cells-per-unit must be finite and in (0, 1e6].");
    }
    // checker (default) is the pinned periodic board; hash is the opt-in deterministic
    // nonrepeating world-space texture used only by explicit experiment fixtures.
    if (options.texture != "checker" && options.texture != "hash") {
        throw std::invalid_argument("--texture only supports checker or hash.");
    }
    return options;
}

void writeTextFile(const std::filesystem::path& path, const std::string& text)
{
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot write " + path.generic_string());
    }
    out << text;
}

// Rotation matrix (row-major 3x3 in se3) to COLMAP quaternion (qw, qx, qy, qz).
[[nodiscard]] std::array<double, 4> quatFromRotation(const arcmesh::Mat3& r)
{
    const double trace = r.m[0] + r.m[4] + r.m[8];
    std::array<double, 4> q{};
    if (trace > 0.0) {
        const double s = std::sqrt(trace + 1.0) * 2.0;
        q = {0.25 * s, (r.m[7] - r.m[5]) / s, (r.m[2] - r.m[6]) / s, (r.m[3] - r.m[1]) / s};
    } else if (r.m[0] > r.m[4] && r.m[0] > r.m[8]) {
        const double s = std::sqrt(1.0 + r.m[0] - r.m[4] - r.m[8]) * 2.0;
        q = {(r.m[7] - r.m[5]) / s, 0.25 * s, (r.m[1] + r.m[3]) / s, (r.m[2] + r.m[6]) / s};
    } else if (r.m[4] > r.m[8]) {
        const double s = std::sqrt(1.0 + r.m[4] - r.m[0] - r.m[8]) * 2.0;
        q = {(r.m[2] - r.m[6]) / s, (r.m[1] + r.m[3]) / s, 0.25 * s, (r.m[5] + r.m[7]) / s};
    } else {
        const double s = std::sqrt(1.0 + r.m[8] - r.m[0] - r.m[4]) * 2.0;
        q = {(r.m[3] - r.m[1]) / s, (r.m[2] + r.m[6]) / s, (r.m[5] + r.m[7]) / s, 0.25 * s};
    }
    const double norm = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (double& value : q) {
        value /= norm;
    }
    return q;
}

} // namespace

int runSynthCapture(int count, wchar_t* const args[])
{
    try {
        const Options options = parse(count, args);
        // Refuse an existing output tree: the fixture is regenerated only into a fresh
        // directory, never truncated over an existing one.
        if (std::filesystem::exists(options.out)) {
            throw std::runtime_error("synth-capture refuses an existing --out (" +
                                     options.out.generic_string() +
                                     "); choose a fresh directory so existing fixtures and "
                                     "artifacts are never overwritten.");
        }
        const arcmesh::app::surface::AnalyticMesh analytic =
            arcmesh::app::surface::buildAnalyticMesh(options.shape, options.resolution,
                                                     options.block);
        const arcmesh::Mesh& mesh = analytic.mesh;

        arcmesh::SyntheticRigOptions rig;
        rig.viewCount = options.views;
        rig.width = options.width;
        rig.height = options.height;
        rig.cellsPerUnit = options.cellsPerUnit;
        rig.nonrepeatingTexture = options.texture == "hash";
        const std::vector<arcmesh::Camera> cameras = arcmesh::syntheticCameras(mesh, rig);
        const std::array<std::uint8_t, 2> axes = arcmesh::syntheticAxes(mesh);

        // Bounds of the rendered mesh drive the declared depth bounds (capture setup, not
        // ground truth: the bounds come from the rig geometry, and the truth file is separate).
        arcmesh::Vec3 lo = mesh.vertices.front().position;
        arcmesh::Vec3 hi = lo;
        for (const auto& v : mesh.vertices) {
            lo.x = std::min(lo.x, v.position.x);
            lo.y = std::min(lo.y, v.position.y);
            lo.z = std::min(lo.z, v.position.z);
            hi.x = std::max(hi.x, v.position.x);
            hi.y = std::max(hi.y, v.position.y);
            hi.z = std::max(hi.z, v.position.z);
        }
        const arcmesh::Vec3 centre{0.5 * (lo.x + hi.x), 0.5 * (lo.y + hi.y), 0.5 * (lo.z + hi.z)};
        double boundingRadius = 0.0;
        for (const auto& v : mesh.vertices) {
            boundingRadius = std::max(boundingRadius, arcmesh::norm(v.position - centre));
        }
        double minDistance = 1e30;
        double maxDistance = 0.0;
        for (const auto& camera : cameras) {
            const arcmesh::Vec3 c = camera.worldToCamera.applyInverse({0.0, 0.0, 0.0});
            const double d = arcmesh::norm(c - centre);
            minDistance = std::min(minDistance, d);
            maxDistance = std::max(maxDistance, d);
        }
        const double depthMargin = 0.25 * boundingRadius + 0.1;
        const double declaredMin = std::max(0.05, minDistance - boundingRadius - depthMargin);
        const double declaredMax = maxDistance + boundingRadius + depthMargin;

        const std::filesystem::path imagesDir = options.out / "images";
        const std::filesystem::path modelDir = options.out / "model";
        std::filesystem::create_directories(imagesDir);
        std::filesystem::create_directories(modelDir);

        std::ostringstream imagesText;
        imagesText << std::setprecision(17)
                   << "# Image list with two lines of data per image:\n"
                      "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                      "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
                      "# Number of images: "
                   << cameras.size() << ", mean observations per image: 0\n";
        for (std::size_t index = 0; index < cameras.size(); ++index) {
            const arcmesh::Camera& camera = cameras[index];
            char name[32];
            std::snprintf(name, sizeof(name), "view-%03d.png",
                          static_cast<int>(index + 1));
            const arcmesh::LinearImage view =
                arcmesh::syntheticViewImage(mesh, camera, axes, rig);
            // PngTransfer::sRGB makes the writer apply linearToSrgb8 (encode.cpp) and the
            // decoder always sRGB-decodes 8-bit PNGs, so the roundtrip is the inverse pair:
            // identity up to 8-bit quantization (standard sRGB PNG).
            arcmesh::writePng(imagesDir / name, view, arcmesh::PngTransfer::sRGB);
            const std::array<double, 4> q =
                quatFromRotation(camera.worldToCamera.rotation);
            imagesText << (index + 1) << ' ' << q[0] << ' ' << q[1] << ' ' << q[2] << ' '
                       << q[3] << ' ' << camera.worldToCamera.translation.x << ' '
                       << camera.worldToCamera.translation.y << ' '
                       << camera.worldToCamera.translation.z << " 1 " << name << "\n\n";
        }
        writeTextFile(modelDir / "images.txt", imagesText.str());

        const arcmesh::Camera& first = cameras.front();
        std::ostringstream camerasText;
        camerasText << std::setprecision(17)
                    << "# Camera list with one line of data per camera:\n"
                       "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
                       "# Number of cameras: 1\n"
                    << "1 PINHOLE " << first.width << ' ' << first.height << ' '
                    << first.intrinsics.fx << ' ' << first.intrinsics.fy << ' '
                    << first.intrinsics.cx << ' ' << first.intrinsics.cy << '\n';
        writeTextFile(modelDir / "cameras.txt", camerasText.str());
        writeTextFile(modelDir / "points3D.txt",
                      "# 3D point list with one line of data per point:\n"
                      "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
                      "# Number of points: 0\n");

        // Truth, kept separate from the model the reconstruction reads.
        std::ostringstream truth;
        truth << std::setprecision(17) << "{\"schema_version\":1,\"kind\":\"arcmesh_synth_truth\",\"shape\":\""
              << options.shape << "\",\"parameters\":\"" << analytic.parameters
              << "\",\"analytic_truth\":{\"kind\":\"sphere\",\"centre\":[0,0,0],\"radius\":1.0},"
              << "\"units\":\"analytic units, unitless; sphere radius 1\",\"alignment\":\"identity - "
                 "cameras are already world frame\",\"observation_mask\":\"none\","
              << "\"rendered_mesh_bounds\":{\"min\":[" << lo.x << ',' << lo.y << ',' << lo.z
              << "],\"max\":[" << hi.x << ',' << hi.y << ',' << hi.z << "]},"
              << "\"declared_depth_bounds\":{\"min\":" << declaredMin << ",\"max\":" << declaredMax
              << ",\"derived_from\":\"capture rig: camera distances "
              << minDistance << ".." << maxDistance << " minus/plus bounding radius "
              << boundingRadius << " plus margin " << depthMargin << "\"},"
              << "\"views\":" << cameras.size() << ",\"image\":{\"width\":" << options.width
              << ",\"height\":" << options.height << "},\"resolution\":" << options.resolution
              << ",\"block\":" << options.block << ",\"cells_per_unit\":" << options.cellsPerUnit
              << ",\"texture\":\"" << options.texture << "\""
              << ",\"model\":\"model/ (cameras.txt PINHOLE, images.txt poses, points3D.txt empty)\","
                 "\"images\":\"images/\"}\n";
        writeTextFile(options.out / "truth.json", truth.str());

        if (options.json) {
            std::cout << truth.str();
        } else {
            std::cout << "synth-capture: " << cameras.size() << " views " << options.width << 'x'
                      << options.height << " of analytic " << options.shape << " (" 
                      << analytic.parameters << ")\n  images: " << imagesDir.generic_string()
                      << "\n  model:  " << modelDir.generic_string()
                      << " (poses only, no 3D points)\n  truth:  "
                      << (options.out / "truth.json").generic_string()
                      << "\n  declared depth bounds [" << declaredMin << ", " << declaredMax
                      << "] from the rig\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "synth-capture: " << error.what() << '\n';
        return 1;
    }
}
