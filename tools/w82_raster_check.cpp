// W82 raster-overlay check (evaluation only; never part of the product).
// Builds the same small deterministic scene (curved grid, folded flap sharing
// its top edge, separate occluder and plates) and renders it from pinhole and
// radial-distorted cameras with THE rasteriser linked into this binary. The
// evaluator builds it twice -- against production src/geometry/raster.cpp and
// against the W82 additive overlay (which records winner triangle IDs beside
// depth) -- runs both, and compares the depth/coverage binaries byte-for-byte:
// unchanged depth/coverage is the overlay's core safety claim. The overlay
// build (compiled with -D W82_IDS and the overlay raster.h) additionally
// self-verifies its IDs: covered pixels carry an in-range winner whose plane
// the tap ray meets at the stored depth within 2^-12, uncovered pixels carry
// the sentinel.
//
// Usage: w82_raster_check [--outdir DIR]   (stdout: one JSON line)
#include "geometry/camera.h"
#include "geometry/math.h"
#include "geometry/raster.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::Mesh;
using arcmesh::Vec3;

[[noreturn]] void fail(const std::string& message)
{
    std::cerr << "w82_raster_check: " << message << '\n';
    std::exit(1);
}

void require(bool condition, const std::string& message)
{
    if (!condition) fail(message);
}

Camera makeCamera(std::uint64_t id, std::uint32_t w, std::uint32_t h, double fx, double fy,
                  bool radial, const Vec3& eye, const Vec3& target)
{
    const Vec3 forward = arcmesh::normalized(target - eye);
    Vec3 right = arcmesh::cross(forward, Vec3{0.0, 1.0, 0.0});
    if (arcmesh::norm(right) < 1e-6) right = arcmesh::cross(forward, Vec3{1.0, 0.0, 0.0});
    right = arcmesh::normalized(right);
    const Vec3 down = arcmesh::cross(forward, right);
    Camera camera;
    camera.id = id;
    camera.width = w;
    camera.height = h;
    camera.intrinsics.model =
        radial ? arcmesh::CameraModel::radialTangential : arcmesh::CameraModel::pinhole;
    camera.intrinsics.fx = fx;
    camera.intrinsics.fy = fy;
    camera.intrinsics.cx = 0.5 * static_cast<double>(w);
    camera.intrinsics.cy = 0.5 * static_cast<double>(h);
    if (radial) {
        camera.intrinsics.k1 = -0.05;
        camera.intrinsics.k2 = 0.01;
        camera.intrinsics.p1 = 0.0004;
        camera.intrinsics.p2 = -0.0003;
    }
    camera.worldToCamera.rotation =
        arcmesh::Mat3{{right.x, right.y, right.z, down.x, down.y, down.z, forward.x, forward.y,
                       forward.z}};
    camera.worldToCamera.translation = -(camera.worldToCamera.rotation * eye);
    return camera;
}

void addGrid(Mesh& mesh, std::uint32_t nx, std::uint32_t ny, double x0, double x1, double y0,
             double y1, double z0, double slopeX, double slopeY, double curve)
{
    const std::uint32_t first = static_cast<std::uint32_t>(mesh.vertices.size());
    for (std::uint32_t j = 0; j <= ny; ++j) {
        for (std::uint32_t i = 0; i <= nx; ++i) {
            const double x = x0 + (x1 - x0) * static_cast<double>(i) / static_cast<double>(nx);
            const double y = y0 + (y1 - y0) * static_cast<double>(j) / static_cast<double>(ny);
            const double z = z0 + slopeX * x + slopeY * y + curve * x * x;
            const Vec3 n = arcmesh::normalized(Vec3{slopeX + 2.0 * curve * x, slopeY, -1.0});
            mesh.vertices.push_back({{x, y, z}, n, 1.0f});
        }
    }
    const auto at = [&](std::uint32_t i, std::uint32_t j) { return first + j * (nx + 1) + i; };
    for (std::uint32_t j = 0; j < ny; ++j) {
        for (std::uint32_t i = 0; i < nx; ++i) {
            const std::uint32_t a = at(i, j);
            const std::uint32_t b = at(i + 1, j);
            const std::uint32_t c = at(i + 1, j + 1);
            const std::uint32_t d = at(i, j + 1);
            mesh.triangles.push_back({a, c, b});
            mesh.triangles.push_back({a, d, c});
        }
    }
}

Mesh buildScene()
{
    Mesh mesh;
    // Curved main grid; remember its top row for the folded flap hinge.
    addGrid(mesh, 14, 10, -2.0, 2.0, -1.4, 1.4, 0.3, 0.05, -0.03, 0.18);
    const std::uint32_t hingeFirstCol = 4;
    const std::uint32_t hingeLastCol = 10;
    const std::uint32_t topRow = 10 * 15 + hingeFirstCol;
    const Vec3 dir = arcmesh::normalized(Vec3{0.0, -0.45, -0.89});
    const Vec3 hingeTangent = arcmesh::normalized(mesh.vertices[topRow + (hingeLastCol - hingeFirstCol)].position -
                                                  mesh.vertices[topRow].position);
    Vec3 flapNormal = arcmesh::normalized(arcmesh::cross(hingeTangent, dir));
    if (flapNormal.z > 0.0) flapNormal = flapNormal * -1.0;
    const std::uint32_t flapFirst = static_cast<std::uint32_t>(mesh.vertices.size());
    const std::uint32_t cols = hingeLastCol - hingeFirstCol + 1;
    for (std::uint32_t r = 1; r <= 5; ++r) {
        for (std::uint32_t i = 0; i < cols; ++i) {
            const Vec3 pos = mesh.vertices[topRow + i].position + dir * (0.22 * static_cast<double>(r));
            mesh.vertices.push_back({pos, flapNormal, 1.0f});
        }
    }
    const auto fat = [&](std::uint32_t i, std::uint32_t r) {
        return r == 0 ? topRow + i : flapFirst + (r - 1) * cols + i;
    };
    for (std::uint32_t r = 0; r < 5; ++r) {
        for (std::uint32_t i = 0; i + 1 < cols; ++i) {
            const std::uint32_t a = fat(i, r);
            const std::uint32_t b = fat(i + 1, r);
            const std::uint32_t c = fat(i + 1, r + 1);
            const std::uint32_t d = fat(i, r + 1);
            const Vec3 n = arcmesh::cross(mesh.vertices[b].position - mesh.vertices[a].position,
                                          mesh.vertices[c].position - mesh.vertices[a].position);
            if (arcmesh::dot(n, flapNormal) < 0.0) {
                mesh.triangles.push_back({a, c, b});
                mesh.triangles.push_back({a, d, c});
            } else {
                mesh.triangles.push_back({a, b, c});
                mesh.triangles.push_back({a, c, d});
            }
        }
    }
    // Separate occluder plate in front and a separate steep plate.
    addGrid(mesh, 2, 9, -0.2, 0.1, -1.5, 1.5, -1.0, 0.02, 0.10, 0.0);
    addGrid(mesh, 8, 7, 0.9, 2.3, -2.2, -1.0, 0.1, 1.25, -0.15, 0.0);
    return mesh;
}

// Predicted camera-z depth of pixel (x, y) against triangle (p0,p1,p2), or
// -1 when ill-posed (same gates as the W81 plane replication).
double predictedDepth(const Camera& camera, double x, double y, const Vec3& p0, const Vec3& p1,
                      const Vec3& p2)
{
    const Vec3 e1 = p1 - p0;
    const Vec3 e2 = p2 - p0;
    const Vec3 normal = arcmesh::cross(e1, e2);
    const double normalLength = arcmesh::norm(normal);
    const double edgeLengths = arcmesh::norm(e1) * arcmesh::norm(e2);
    if (!(edgeLengths > 0.0) || !(normalLength > 0.0) ||
        normalLength / edgeLengths < 1e-3) {
        return -1.0;
    }
    const arcmesh::UnprojectedPoint ray = arcmesh::unproject(camera, x, y, 1.0);
    if (!ray.valid) return -1.0;
    const Vec3 origin = camera.worldToCamera.center();
    const Vec3 dirWorld = ray.world - origin;
    const double denominator = arcmesh::dot(normal, dirWorld);
    if (!(std::fabs(denominator) >= 0.02 * normalLength * arcmesh::norm(dirWorld))) {
        return -1.0;
    }
    const double t = arcmesh::dot(normal, p0 - origin) / denominator;
    if (!std::isfinite(t) || !(t > 0.0)) return -1.0;
    const Vec3 hit = camera.worldToCamera.apply(origin + dirWorld * t);
    return hit.z > 0.0 && std::isfinite(hit.z) ? hit.z : -1.0;
}

void writeBinary(const std::filesystem::path& path, const void* data, std::size_t bytes)
{
    std::ofstream out(path, std::ios::binary);
    if (!out) fail("cannot write " + path.string());
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!out) fail("write failed " + path.string());
}

} // namespace

int main(int argc, char** argv)
{
    std::filesystem::path outdir;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--outdir") outdir = argv[++i];
        else fail(std::string("unknown argument ") + argv[i]);
    }
    require(!outdir.empty(), "--outdir required");
    std::filesystem::create_directories(outdir);
    const Mesh mesh = buildScene();
    const std::vector<Camera> cameras = {
        makeCamera(1, 96, 72, 80.0, 80.0, false, {0.3, -0.6, -6.0}, {0.0, 0.0, 0.3}),
        makeCamera(2, 88, 66, 76.0, 76.0, true, {-2.6, 1.8, -5.4}, {0.0, 0.0, 0.3}),
        makeCamera(3, 104, 78, 92.0, 92.0, false, {1.8, -2.4, -5.2}, {-0.1, 0.1, 0.3}),
    };
    std::cout << "{\"idsBuild\":" << (0
#ifdef W82_IDS
                                       + 1
#endif
                                       )
              << ",\"views\":[";
    for (std::size_t vi = 0; vi < cameras.size(); ++vi) {
        const arcmesh::RenderedView view = arcmesh::renderUntextured(mesh, cameras[vi]);
        const std::string prefix = "view" + std::to_string(vi);
        writeBinary(outdir / (prefix + "_depth.f32"), view.depth.data(),
                    view.depth.size() * sizeof(float));
        writeBinary(outdir / (prefix + "_coverage.u8"), view.coverage.data(),
                    view.coverage.size());
        std::size_t covered = 0, invalidId = 0, sentinelElse = 0, planeMismatch = 0;
        double maxRel = 0.0;
#ifdef W82_IDS
        writeBinary(outdir / (prefix + "_ids.u32"), view.triangleId.data(),
                    view.triangleId.size() * sizeof(std::uint32_t));
        require(view.triangleId.size() == view.depth.size(), "ID map size mismatch");
        for (std::uint32_t y = 0; y < cameras[vi].height; ++y) {
            for (std::uint32_t x = 0; x < cameras[vi].width; ++x) {
                const std::size_t index = static_cast<std::size_t>(y) * cameras[vi].width + x;
                const std::uint32_t winner = view.triangleId[index];
                if (view.coverage[index] == 0) {
                    if (winner != std::numeric_limits<std::uint32_t>::max()) ++sentinelElse;
                    continue;
                }
                ++covered;
                if (winner == std::numeric_limits<std::uint32_t>::max() ||
                    winner >= mesh.triangles.size()) {
                    ++invalidId;
                    continue;
                }
                const auto& tri = mesh.triangles[winner];
                const double predicted =
                    predictedDepth(cameras[vi], static_cast<double>(x), static_cast<double>(y),
                                   mesh.vertices[tri[0]].position,
                                   mesh.vertices[tri[1]].position,
                                   mesh.vertices[tri[2]].position);
                if (!(predicted > 0.0)) {
                    ++planeMismatch;
                    continue;
                }
                const double rel =
                    std::fabs(static_cast<double>(view.depth[index]) - predicted) / predicted;
                maxRel = std::max(maxRel, rel);
                if (rel > 1.0 / 4096.0) ++planeMismatch;
            }
        }
#else
        for (std::uint8_t c : view.coverage) covered += c != 0 ? 1 : 0;
#endif
        if (vi) std::cout << ",";
        std::cout << "{\"view\":" << vi << ",\"covered\":" << covered
                  << ",\"invalidIdCovered\":" << invalidId
                  << ",\"sentinelUncoveredElse\":" << sentinelElse
                  << ",\"planeMismatchPixels\":" << planeMismatch
                  << ",\"maxRelPlane\":" << maxRel << "}";
    }
    std::cout << "]}\n";
    return 0;
}
