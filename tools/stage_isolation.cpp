// Reproducible native stage-isolation rig for the scan1 accuracy-tail question.
//
//   stage_isolation selftest
//   stage_isolation generate --out DIR
//   stage_isolation fuse --fixture DIR --source exact|bias|masked|inferred --run DIR --out DIR
//
// The fixture is one analytic scene (curved back surface, slanted slotted panel,
// separate occluder, hidden rear cavity) rendered from a frozen frontal camera cap.
// Exact depth and RGB are rendered independently from the same rays. `fuse` loads
// depth maps and calls the production fusion and extraction functions unchanged:
//   arcmesh::fuseViews + arcmesh::extractSurface
// It never uses truth to choose output points; the analytic scene is used only to
// label the resulting mesh and the observation error.

#include "app/stage_artifacts.h"
#include "colmap/model.h"
#include "geometry/camera.h"
#include "geometry/analytic_field.h"
#include "geometry/fusion.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"
#include "geometry/ply.h"
#include "image/encode.h"
#include "stage_scene.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::FusionResult;
using arcmesh::FusionVoxel;
using arcmesh::Mesh;
using arcmesh::Vec3;
namespace artifacts = arcmesh::app::artifacts;
namespace si = arcmesh::stage_isolation;

constexpr double kVoxel = 0.0020;
constexpr std::uint32_t kViews = 16;
constexpr std::uint32_t kWidth = 512;
constexpr std::uint32_t kHeight = 384;
constexpr double kFocal = 520.0;
constexpr double kDistance = 0.58;
constexpr double kMaxPolarDeg = 62.0;
constexpr double kDepthMin = 0.34;
constexpr double kDepthMax = 0.75;
constexpr double kUmbra = 3.0;      // truncation in voxels (FusionOptions default)
constexpr std::uint32_t kBlockSize = 8;
bool gWeakTexture = false;

std::string jsonNumber(double value)
{
    if (!std::isfinite(value)) {
        return "null";
    }
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}

std::string jsonString(const std::string& text)
{
    std::string escaped;
    escaped.reserve(text.size() + 8);
    for (const char c : text) {
        if (c == '\\' || c == '"') {
            escaped.push_back('\\');
        }
        escaped.push_back(c);
    }
    return escaped;
}

void writeText(const std::filesystem::path& path, const std::string& text)
{
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot write " + path.generic_string());
    }
    out << text;
}

std::string readText(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot read " + path.generic_string());
    }
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

std::array<double, 4> quatFromRotation(const arcmesh::Mat3& r)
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
    const double length = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (double& value : q) {
        value /= length;
    }
    return q;
}

struct Fixture {
    si::ControlledScene scene;
    std::vector<Camera> cameras;
    double voxel = kVoxel;
    std::uint32_t width = kWidth;
    std::uint32_t height = kHeight;
};

Fixture makeFixture()
{
    Fixture fixture;
    fixture.cameras =
        si::frontalCameras(fixture.scene, kViews, kWidth, kHeight, kDistance, kFocal,
                           kMaxPolarDeg);
    return fixture;
}

double median(std::vector<double> values)
{
    if (values.empty()) {
        return 0.0;
    }
    const std::size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + middle, values.end());
    double value = values[middle];
    if (values.size() % 2 == 0) {
        std::nth_element(values.begin(), values.begin() + middle - 1, values.end());
        value = 0.5 * (value + values[middle - 1]);
    }
    return value;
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

// ---------------------------------------------------------------------------------------
// Fixture generation.
// ---------------------------------------------------------------------------------------

struct RenderedPixel {
    bool hit = false;
    double depth = 0.0;
    Vec3 point;
    Vec3 normal;
    int surfaceClass = 3;
};

void writeCameraModel(const std::filesystem::path& modelDir, const std::vector<Camera>& cameras,
                      std::uint32_t width, std::uint32_t height)
{
    std::filesystem::create_directories(modelDir);
    std::ostringstream camerasText;
    camerasText << std::setprecision(17)
                << "# Camera list with one line of data per camera:\n"
                   "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
                   "# Number of cameras: 1\n"
                << "1 PINHOLE " << width << ' ' << height << ' ' << kFocal << ' ' << kFocal << ' '
                << (0.5 * static_cast<double>(width)) << ' '
                << (0.5 * static_cast<double>(height)) << '\n';
    writeText(modelDir / "cameras.txt", camerasText.str());

    std::ostringstream imagesText;
    imagesText << std::setprecision(17)
               << "# Image list with two lines of data per image:\n"
                  "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                  "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
                  "# Number of images: "
               << cameras.size() << ", mean observations per image: 0\n";
    for (const Camera& camera : cameras) {
        const std::array<double, 4> q = quatFromRotation(camera.worldToCamera.rotation);
        imagesText << camera.id << ' ' << q[0] << ' ' << q[1] << ' ' << q[2] << ' ' << q[3]
                   << ' ' << camera.worldToCamera.translation.x << ' '
                   << camera.worldToCamera.translation.y << ' '
                   << camera.worldToCamera.translation.z << " 1 view-"
                   << std::setw(3) << std::setfill('0') << (camera.id - 1) << ".png\n\n";
    }
    writeText(modelDir / "images.txt", imagesText.str());
    writeText(modelDir / "points3D.txt",
              "# 3D point list with one line of data per point:\n"
              "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
              "# Number of points: 0\n");
}

std::string imageName(std::uint64_t id)
{
    std::ostringstream out;
    out << "view-" << std::setw(3) << std::setfill('0') << (id - 1) << ".png";
    return out.str();
}

RenderedPixel renderPixel(const si::ControlledScene& scene, const Camera& camera,
                          std::uint32_t x, std::uint32_t y)
{
    RenderedPixel pixel;
    const Vec3 center = camera.worldToCamera.center();
    const Vec3 directionCamera{
        (static_cast<double>(x) - camera.intrinsics.cx) / camera.intrinsics.fx,
        (static_cast<double>(y) - camera.intrinsics.cy) / camera.intrinsics.fy, 1.0};
    const Vec3 directionWorld =
        arcmesh::transpose(camera.worldToCamera.rotation) * directionCamera;
    const si::RayHit hit = si::castRay(scene, center, directionWorld, 2.0);
    if (!hit.hit) {
        return pixel;
    }
    pixel.hit = true;
    pixel.depth = hit.t;
    pixel.point = hit.point;
    pixel.normal = hit.normal;
    pixel.surfaceClass = hit.surfaceClass;
    return pixel;
}

FusionResult sampleReferenceField(const si::ControlledScene& scene, double voxel)
{
    const Vec3 lo = scene.boundsMin() - Vec3{4.0 * voxel, 4.0 * voxel, 4.0 * voxel};
    const Vec3 hi = scene.boundsMax() + Vec3{4.0 * voxel, 4.0 * voxel, 4.0 * voxel};
    arcmesh::FieldWindow window;
    arcmesh::SampleOptions options;
    options.voxelSize = voxel;
    options.blockSize = kBlockSize;
    options.truncationVoxels = 2.0;
    options.mode = arcmesh::SamplingMode::signedDistance;
    for (int axis = 0; axis < 3; ++axis) {
        const double low = axis == 0 ? lo.x : (axis == 1 ? lo.y : lo.z);
        const double high = axis == 0 ? hi.x : (axis == 1 ? hi.y : hi.z);
        window.origin[axis] = static_cast<std::int64_t>(std::floor(low / voxel)) - 1;
        window.count[axis] = static_cast<std::uint32_t>(
            std::ceil((high - low) / voxel) + 3);
    }
    return arcmesh::sampleField(
        [&scene](double x, double y, double z) { return scene.sdf({x, y, z}); }, window,
        options);
}

int runGenerate(const std::filesystem::path& out, bool weakTexture, double distance,
                double maxPolarDeg)
{
    if (std::filesystem::exists(out)) {
        throw std::runtime_error("refusing existing --out " + out.generic_string());
    }
    std::filesystem::create_directories(out);
    gWeakTexture = weakTexture;
    Fixture fixture = makeFixture();
    fixture.cameras = si::frontalCameras(fixture.scene, kViews, kWidth, kHeight, distance,
                                          kFocal, maxPolarDeg);
    const si::ControlledScene& scene = fixture.scene;

    // The model is written first and re-imported, so the cameras used to render the
    // exact depth are exactly the cameras the production dense stage will import.
    const std::filesystem::path modelDir = out / "model";
    writeCameraModel(modelDir, fixture.cameras, kWidth, kHeight);
    const arcmesh::ColmapModel model = arcmesh::loadColmapTextModel(modelDir);
    std::vector<Camera> cameras;
    std::vector<std::pair<std::uint64_t, std::string>> imageIds;
    for (const auto& entry : model.images) {
        imageIds.push_back({entry.first, entry.second.name});
    }
    std::sort(imageIds.begin(), imageIds.end());
    for (const auto& entry : imageIds) {
        const auto found = model.images.find(entry.first);
        cameras.push_back(arcmesh::cameraForImage(model, found->second));
    }
    if (cameras.size() != kViews) {
        throw std::runtime_error("model did not round-trip all cameras");
    }

    const std::filesystem::path imageDir = out / "images";
    const std::filesystem::path depthDir = out / "exact-depth";
    const std::filesystem::path classDir = out / "exact-class";
    std::filesystem::create_directories(imageDir);
    std::filesystem::create_directories(depthDir);
    std::filesystem::create_directories(classDir);

    double minDepth = std::numeric_limits<double>::infinity();
    double maxDepth = 0.0;
    std::vector<std::string> hashes;
    for (const Camera& camera : cameras) {
        arcmesh::LinearImage image;
        image.width = camera.width;
        image.height = camera.height;
        image.rgba.assign(static_cast<std::size_t>(camera.width) * camera.height * 4, 0.0f);

        artifacts::DepthArtifact depth;
        depth.viewId = camera.id;
        depth.camera = camera;
        depth.scale = 1.0;
        depth.minDepth = kDepthMin;
        depth.maxDepth = kDepthMax;
        depth.rangeFromSparse = false;
        depth.pixels.resize(static_cast<std::size_t>(camera.width) * camera.height);

        std::vector<std::uint8_t> classes(depth.pixels.size(), 0);
        for (std::uint32_t y = 0; y < camera.height; ++y) {
            for (std::uint32_t x = 0; x < camera.width; ++x) {
                const std::size_t index =
                    static_cast<std::size_t>(y) * camera.width + x;
                const RenderedPixel pixel = renderPixel(scene, camera, x, y);
                classes[index] = static_cast<std::uint8_t>(pixel.hit ? pixel.surfaceClass + 1 : 0);
                if (!pixel.hit) {
                    continue;
                }
                minDepth = std::min(minDepth, pixel.depth);
                maxDepth = std::max(maxDepth, pixel.depth);
                const Vec3 color = si::sceneAlbedo(pixel.point, gWeakTexture);
                float* rgba = image.rgba.data() + index * 4;
                rgba[0] = static_cast<float>(color.x);
                rgba[1] = static_cast<float>(color.y);
                rgba[2] = static_cast<float>(color.z);
                rgba[3] = 1.0f;
                depth.pixels[index].depth = pixel.depth;
                depth.pixels[index].inverseDepth = 1.0 / pixel.depth;
                depth.pixels[index].valid = true;
                depth.pixels[index].support = 1;
            }
        }
        arcmesh::writePng(imageDir / imageName(camera.id), image,
                          arcmesh::PngTransfer::sRGB);
        artifacts::writeDepth(depthDir / (std::to_string(camera.id) + ".depth"), depth);
        writeText(classDir / (std::to_string(camera.id) + ".class"),
                  std::string(reinterpret_cast<const char*>(classes.data()), classes.size()));
        hashes.push_back(imageName(camera.id));
    }

    // Reference surface at one voxel, from the analytic field, for visible-area
    // denominators and coverage only. It is never an input to fusion or extraction.
    const FusionResult referenceField = sampleReferenceField(scene, kVoxel);
    Mesh reference = arcmesh::extractSurface(referenceField);
    if (reference.triangles.empty()) {
        throw std::runtime_error("reference extraction produced no triangles");
    }
    std::filesystem::create_directories(out / "truth");
    arcmesh::writePly(out / "truth" / "reference-mesh.ply", reference);

    std::ostringstream spec;
    spec << std::setprecision(17) << "{\n"
         << "  \"schema_version\": 1,\n"
         << "  \"kind\": \"arcmesh_stage_isolation_fixture\",\n"
         << "  \"views\": " << cameras.size() << ",\n"
         << "  \"width\": " << kWidth << ",\n"
         << "  \"height\": " << kHeight << ",\n"
         << "  \"focal\": " << kFocal << ",\n"
         << "  \"camera_distance\": " << distance << ",\n"
         << "  \"max_polar_deg\": " << maxPolarDeg << ",\n"
         << "  \"texture\": \"" << (weakTexture ? "weak" : "distinctive") << "\",\n"
         << "  \"voxel\": " << kVoxel << ",\n"
         << "  \"depth_min\": " << kDepthMin << ",\n"
         << "  \"depth_max\": " << kDepthMax << ",\n"
         << "  \"observed_depth_min\": " << minDepth << ",\n"
         << "  \"observed_depth_max\": " << maxDepth << ",\n"
         << "  \"truncation_voxels\": " << kUmbra << ",\n"
         << "  \"block_size\": " << kBlockSize << ",\n"
         << "  \"scene\": {\n"
         << "    \"back_center\": [" << scene.params().backCenter.x << ", "
         << scene.params().backCenter.y << ", " << scene.params().backCenter.z << "],\n"
         << "    \"back_radius\": " << scene.params().backRadius << ",\n"
         << "    \"panel_center\": [" << scene.params().panelCenter.x << ", "
         << scene.params().panelCenter.y << ", " << scene.params().panelCenter.z << "],\n"
         << "    \"panel_half\": [" << scene.params().panelHalf.x << ", "
         << scene.params().panelHalf.y << ", " << scene.params().panelHalf.z << "],\n"
         << "    \"panel_yaw_deg\": " << scene.params().panelYawDeg << ",\n"
         << "    \"panel_pitch_deg\": " << scene.params().panelPitchDeg << ",\n"
         << "    \"slot_half\": [" << scene.params().slotHalf.x << ", "
         << scene.params().slotHalf.y << ", " << scene.params().slotHalf.z << "],\n"
         << "    \"occluder_center\": [" << scene.params().occluderCenter.x << ", "
         << scene.params().occluderCenter.y << ", " << scene.params().occluderCenter.z << "],\n"
         << "    \"occluder_radius\": " << scene.params().occluderRadius << ",\n"
         << "    \"pocket_center\": [" << scene.params().pocketCenter.x << ", "
         << scene.params().pocketCenter.y << ", " << scene.params().pocketCenter.z << "],\n"
         << "    \"pocket_half\": [" << scene.params().pocketHalf.x << ", "
         << scene.params().pocketHalf.y << ", " << scene.params().pocketHalf.z << "],\n"
         << "    \"blind_direction\": [" << scene.params().blindDirection.x << ", "
         << scene.params().blindDirection.y << ", " << scene.params().blindDirection.z << "],\n"
         << "    \"blind_angle_deg\": " << scene.params().blindAngleDeg << ",\n"
         << "    \"bias_scale\": " << scene.params().biasScale << "\n"
         << "  },\n"
         << "  \"reference_mesh\": \"truth/reference-mesh.ply\",\n"
         << "  \"exact_depth\": \"exact-depth/\",\n"
         << "  \"images\": \"images/\"\n"
         << "}\n";
    writeText(out / "scene.json", spec.str());

    std::cout << "generated " << cameras.size() << " views " << kWidth << "x" << kHeight
              << ", exact depth [" << minDepth << ", " << maxDepth << "]\n";
    std::cout << "fixture " << out.generic_string() << '\n';
    return 0;
}

// ---------------------------------------------------------------------------------------
// Mesh metrics.
// ---------------------------------------------------------------------------------------

struct Vec3Grid {
    double cell = 0.0;
    std::unordered_map<std::int64_t, std::vector<Vec3>> cells;

    [[nodiscard]] std::int64_t key(std::int64_t x, std::int64_t y, std::int64_t z) const
    {
        return (x * 73856093LL) ^ (y * 19349663LL) ^ (z * 83492791LL);
    }

    void insert(const Vec3& p)
    {
        const std::int64_t x = static_cast<std::int64_t>(std::floor(p.x / cell));
        const std::int64_t y = static_cast<std::int64_t>(std::floor(p.y / cell));
        const std::int64_t z = static_cast<std::int64_t>(std::floor(p.z / cell));
        cells[key(x, y, z)].push_back(p);
    }

    [[nodiscard]] double nearest(const Vec3& p, double stopDistance) const
    {
        const std::int64_t cx = static_cast<std::int64_t>(std::floor(p.x / cell));
        const std::int64_t cy = static_cast<std::int64_t>(std::floor(p.y / cell));
        const std::int64_t cz = static_cast<std::int64_t>(std::floor(p.z / cell));
        double best = std::numeric_limits<double>::infinity();
        const int start = static_cast<int>(std::ceil(stopDistance / cell));
        for (int radius = 0; radius <= start + 1; ++radius) {
            for (int dx = -radius; dx <= radius; ++dx) {
                for (int dy = -radius; dy <= radius; ++dy) {
                    for (int dz = -radius; dz <= radius; ++dz) {
                        if (std::max(std::abs(dx), std::max(std::abs(dy), std::abs(dz))) !=
                            radius) {
                            continue;
                        }
                        const auto found = cells.find(key(cx + dx, cy + dy, cz + dz));
                        if (found == cells.end()) {
                            continue;
                        }
                        for (const Vec3& q : found->second) {
                            best = std::min(best, norm(p - q));
                        }
                    }
                }
            }
            if (best <= static_cast<double>(radius) * cell) {
                break;
            }
        }
        return best;
    }
};

struct Component {
    std::size_t triangles = 0;
    double area = 0.0;
    double medianAbsSdf = 0.0;
};

struct ObservationStats {
    std::size_t exactValid = 0;
    std::size_t testValid = 0;
    std::size_t matched = 0;
    std::size_t missed = 0;
    std::size_t correct = 0;
    std::size_t wrongFront = 0;
    std::size_t wrongBehind = 0;
    std::size_t holes = 0;
    std::size_t backgroundValid = 0;
    double observedArea = 0.0;
    double correctArea = 0.0;
    double wrongFrontArea = 0.0;
    double wrongBehindArea = 0.0;
    double holeArea = 0.0;
    double meanSigned = 0.0;
    double meanAbs = 0.0;
    double medianAbs = 0.0;
    double p90Abs = 0.0;
    std::array<std::size_t, 4> classRays{};
    std::array<std::size_t, 4> classCorrect{};
    std::array<std::size_t, 4> classWrong{};
    std::array<std::size_t, 4> classHole{};
    std::array<double, 4> classSignedSum{};
};

struct CoverageStats {
    std::size_t rays = 0;
    std::size_t missingRays = 0;
    double observedArea = 0.0;
    double missingArea = 0.0;
};

[[nodiscard]] CoverageStats meshCoverage(const std::vector<artifacts::DepthArtifact>& maps,
                                         const Vec3Grid& grid, const si::ControlledScene& scene,
                                         double voxel)
{
    CoverageStats stats;
    for (const artifacts::DepthArtifact& map : maps) {
        const Vec3 center = map.camera.worldToCamera.center();
        for (std::size_t index = 0; index < map.pixels.size(); ++index) {
            if (!map.pixels[index].valid || !(map.pixels[index].depth > 0.0)) {
                continue;
            }
            const std::size_t x = index % map.camera.width;
            const std::size_t y = index / map.camera.width;
            const arcmesh::UnprojectedPoint point = arcmesh::unproject(
                map.camera, static_cast<double>(x), static_cast<double>(y),
                map.pixels[index].depth);
            if (!point.valid) {
                continue;
            }
            const Vec3 normal = scene.normalAt(point.world);
            const Vec3 ray = normalized(point.world - center);
            const double cosine =
                std::clamp(std::fabs(dot(normal, ray)), 0.2, 1.0);
            const double footprint =
                (map.pixels[index].depth * map.pixels[index].depth) /
                (map.camera.intrinsics.fx * map.camera.intrinsics.fy * cosine);
            ++stats.rays;
            stats.observedArea += footprint;
            const double nearest = grid.nearest(point.world, 8.0 * voxel);
            if (nearest > 2.0 * voxel) {
                ++stats.missingRays;
                stats.missingArea += footprint;
            }
        }
    }
    return stats;
}

struct ArmMetrics {
    std::string source;
    double voxel = kVoxel;
    std::size_t vertices = 0;
    std::size_t triangles = 0;
    std::size_t components = 0;
    double meshArea = 0.0;
    double supportedArea = 0.0;
    double mislocatedArea = 0.0;
    double falseArea = 0.0;
    double pocketArea = 0.0;
    double slotArea = 0.0;
    double blindArea = 0.0;
    double artifactArea = 0.0;
    std::size_t materialComponents = 0;
    std::size_t fragmentComponents = 0;
    double fragmentArea = 0.0;
    double fragmentFarArea = 0.0;
    CoverageStats exactCoverage;
    CoverageStats armCoverage;
    double meanSignedSdf = 0.0;
    double meanAbsSdf = 0.0;
    double medianAbsSdf = 0.0;
    double p90AbsSdf = 0.0;
    double medianSignedSdf = 0.0;
    std::vector<Component> componentList;
    ObservationStats observation;
    double seconds = 0.0;
};

struct VertexRef {
    std::uint32_t a = 0;
    std::uint32_t b = 0;
};

std::uint32_t findRoot(std::vector<std::uint32_t>& parent, std::uint32_t value)
{
    while (parent[value] != value) {
        parent[value] = parent[parent[value]];
        value = parent[value];
    }
    return value;
}

void unite(std::vector<std::uint32_t>& parent, std::vector<std::uint32_t>& rank,
           std::uint32_t a, std::uint32_t b)
{
    a = findRoot(parent, a);
    b = findRoot(parent, b);
    if (a == b) {
        return;
    }
    if (rank[a] < rank[b]) {
        std::swap(a, b);
    }
    parent[b] = a;
    if (rank[a] == rank[b]) {
        ++rank[a];
    }
}

void sampleTriangle(const Vec3& a, const Vec3& b, const Vec3& c, int count,
                    std::vector<Vec3>& out)
{
    for (int index = 0; index < count; ++index) {
        const double u = (static_cast<double>(index) + 0.5) / static_cast<double>(count);
        const double v = std::fmod(u * 2.399963229728653, 1.0);
        const double su = std::sqrt(u);
        const double w0 = 1.0 - su;
        const double w1 = su * (1.0 - v);
        const double w2 = su * v;
        out.push_back(a * w0 + b * w1 + c * w2);
    }
}

ArmMetrics evaluateArm(const Mesh& mesh, const FusionResult& field, const Fixture& fixture,
                       const std::filesystem::path& fixtureDir, const std::string& source,
                       const std::vector<artifacts::DepthArtifact>& exact,
                       const std::vector<artifacts::DepthArtifact>* test, double seconds)
{
    ArmMetrics metrics;
    metrics.source = source;
    metrics.voxel = fixture.voxel;
    metrics.seconds = seconds;
    metrics.vertices = mesh.vertices.size();
    metrics.triangles = mesh.triangles.size();
    const si::ControlledScene& scene = fixture.scene;
    const double voxel = fixture.voxel;
    const double tolerance = 1.5 * voxel;

    std::vector<double> triangleArea(mesh.triangles.size(), 0.0);
    std::vector<double> triangleSdf(mesh.triangles.size(), 0.0);
    std::vector<double> signedSdf;
    signedSdf.reserve(mesh.vertices.size());
    for (const auto& vertex : mesh.vertices) {
        signedSdf.push_back(scene.sdf(vertex.position));
    }

    std::vector<std::uint32_t> parent(mesh.vertices.size());
    std::vector<std::uint32_t> rank(mesh.vertices.size(), 0);
    std::iota(parent.begin(), parent.end(), 0u);
    Vec3Grid meshSamples;
    meshSamples.cell = 2.0 * voxel;
    for (std::size_t index = 0; index < mesh.triangles.size(); ++index) {
        const auto& triangle = mesh.triangles[index];
        const Vec3& a = mesh.vertices[triangle[0]].position;
        const Vec3& b = mesh.vertices[triangle[1]].position;
        const Vec3& c = mesh.vertices[triangle[2]].position;
        const double area = 0.5 * norm(arcmesh::cross(b - a, c - a));
        triangleArea[index] = area;
        metrics.meshArea += area;
        const Vec3 centroid = (a + b + c) * (1.0 / 3.0);
        const double sdf = scene.sdf(centroid);
        triangleSdf[index] = sdf;
        const auto voxelState = arcmesh::voxelAt(field, centroid.x, centroid.y, centroid.z);
        const bool supported = voxelState && voxelState->weight > 0.0f;
        const bool pocket = scene.insidePocket(centroid, 2.0 * voxel);
        const bool slot = scene.insideSlot(centroid, 2.0 * voxel);
        const bool blind = scene.insideBlindCap(centroid, 12.0 * arcmesh::stage_isolation::kPi /
                                                                180.0) &&
                           std::fabs(norm(centroid - scene.params().backCenter) -
                                     scene.params().backRadius) < 5.0 * voxel;
        if (supported) {
            metrics.supportedArea += area;
        }
        if (supported && std::fabs(sdf) > tolerance) {
            metrics.mislocatedArea += area;
        }
        if (std::fabs(sdf) > 3.0 * tolerance) {
            metrics.falseArea += area;
        }
        if (pocket) {
            metrics.pocketArea += area;
        }
        if (slot) {
            metrics.slotArea += area;
        }
        if (blind) {
            metrics.blindArea += area;
        }
        unite(parent, rank, triangle[0], triangle[1]);
        unite(parent, rank, triangle[1], triangle[2]);
        const int samples = std::max(1, static_cast<int>(std::ceil(area / (voxel * voxel) * 4.0)));
        std::vector<Vec3> points;
        sampleTriangle(a, b, c, samples, points);
        for (const Vec3& p : points) {
            meshSamples.insert(p);
        }
    }

    const std::size_t totalVertices = mesh.vertices.size();
    std::unordered_map<std::uint32_t, std::size_t> componentIndex;
    std::vector<Component> components;
    std::vector<std::vector<double>> componentSdf;
    for (std::size_t index = 0; index < mesh.triangles.size(); ++index) {
        const std::uint32_t root = findRoot(parent, mesh.triangles[index][0]);
        auto found = componentIndex.find(root);
        if (found == componentIndex.end()) {
            found = componentIndex.emplace(root, components.size()).first;
            components.emplace_back();
            componentSdf.emplace_back();
        }
        Component& component = components[found->second];
        ++component.triangles;
        component.area += triangleArea[index];
        componentSdf[found->second].push_back(std::fabs(triangleSdf[index]));
    }
    for (std::size_t index = 0; index < components.size(); ++index) {
        components[index].medianAbsSdf = median(componentSdf[index]);
        metrics.componentList.push_back(components[index]);
    }
    metrics.components = components.size();
    for (const Component& component : components) {
        if (component.area >= 0.005 * metrics.meshArea) {
            ++metrics.materialComponents;
            if (component.medianAbsSdf > 2.0 * tolerance) {
                metrics.artifactArea += component.area;
            }
        } else {
            ++metrics.fragmentComponents;
            metrics.fragmentArea += component.area;
            if (component.medianAbsSdf > 2.0 * tolerance) {
                metrics.fragmentFarArea += component.area;
                metrics.artifactArea += component.area;
            }
        }
    }
    metrics.artifactArea = std::min(metrics.artifactArea, metrics.meshArea);

    std::vector<double> absSdf;
    absSdf.reserve(signedSdf.size());
    for (const double value : signedSdf) {
        absSdf.push_back(std::fabs(value));
    }
    metrics.meanAbsSdf =
        absSdf.empty() ? 0.0
                       : std::accumulate(absSdf.begin(), absSdf.end(), 0.0) /
                             static_cast<double>(absSdf.size());
    metrics.meanSignedSdf =
        signedSdf.empty() ? 0.0
                          : std::accumulate(signedSdf.begin(), signedSdf.end(), 0.0) /
                                static_cast<double>(signedSdf.size());
    metrics.medianAbsSdf = median(absSdf);
    metrics.p90AbsSdf = percentile(absSdf, 0.90);
    metrics.medianSignedSdf = median(signedSdf);

    metrics.exactCoverage = meshCoverage(exact, meshSamples, scene, voxel);
    if (source == "exact") {
        metrics.armCoverage = metrics.exactCoverage;
    } else if (test != nullptr) {
        metrics.armCoverage = meshCoverage(*test, meshSamples, scene, voxel);
    }

    // Observation stage: test depth against exact depth on the same rays.
    if (test != nullptr) {
        std::vector<double> absErrors;
        absErrors.reserve(exact.size() * 4096);
        double signedSum = 0.0;
        for (std::size_t view = 0; view < exact.size() && view < test->size(); ++view) {
            const artifacts::DepthArtifact& truth = exact[view];
            const artifacts::DepthArtifact& measured = (*test)[view];
            for (std::size_t index = 0; index < truth.pixels.size(); ++index) {
                if (!truth.pixels[index].valid) {
                    continue;
                }
                ++metrics.observation.exactValid;
                const std::size_t x = index % truth.camera.width;
                const std::size_t y = index / truth.camera.width;
                const auto& camera = truth.camera;
                const arcmesh::UnprojectedPoint unprojected = arcmesh::unproject(
                    camera, static_cast<double>(x), static_cast<double>(y),
                    truth.pixels[index].depth);
                const int klass = unprojected.valid ? scene.surfaceClass(unprojected.world) : 3;
                ++metrics.observation.classRays[klass];
                double footprint = 0.0;
                if (unprojected.valid) {
                    const Vec3 center = camera.worldToCamera.center();
                    const Vec3 ray = normalized(unprojected.world - center);
                    const Vec3 normal = scene.normalAt(unprojected.world);
                    const double cosine =
                        std::clamp(std::fabs(dot(normal, ray)), 0.2, 1.0);
                    footprint = (truth.pixels[index].depth * truth.pixels[index].depth) /
                                (camera.intrinsics.fx * camera.intrinsics.fy * cosine);
                    metrics.observation.observedArea += footprint;
                }
                if (!measured.pixels[index].valid) {
                    ++metrics.observation.holes;
                    ++metrics.observation.classHole[klass];
                    metrics.observation.holeArea += footprint;
                    continue;
                }
                ++metrics.observation.testValid;
                const double error = measured.pixels[index].depth - truth.pixels[index].depth;
                signedSum += error;
                metrics.observation.classSignedSum[klass] += error;
                const double absolute = std::fabs(error);
                absErrors.push_back(absolute);
                if (absolute <= 1.5 * voxel) {
                    ++metrics.observation.correct;
                    ++metrics.observation.classCorrect[klass];
                    metrics.observation.correctArea += footprint;
                } else if (error < 0.0) {
                    ++metrics.observation.wrongFront;
                    ++metrics.observation.classWrong[klass];
                    metrics.observation.wrongFrontArea += footprint;
                } else {
                    ++metrics.observation.wrongBehind;
                    ++metrics.observation.classWrong[klass];
                    metrics.observation.wrongBehindArea += footprint;
                }
            }
            for (std::size_t index = 0; index < truth.pixels.size(); ++index) {
                if (!truth.pixels[index].valid && measured.pixels[index].valid) {
                    ++metrics.observation.backgroundValid;
                }
            }
        }
        metrics.observation.matched = absErrors.size();
        metrics.observation.missed =
            metrics.observation.exactValid - metrics.observation.matched;
        if (!absErrors.empty()) {
            metrics.observation.meanSigned = signedSum / static_cast<double>(absErrors.size());
            metrics.observation.meanAbs =
                std::accumulate(absErrors.begin(), absErrors.end(), 0.0) /
                static_cast<double>(absErrors.size());
            metrics.observation.medianAbs = median(absErrors);
            metrics.observation.p90Abs = percentile(absErrors, 0.90);
        }
    }
    return metrics;
}

// ---------------------------------------------------------------------------------------
// Fusion arm.
// ---------------------------------------------------------------------------------------

std::vector<artifacts::DepthArtifact> loadDepthDirectory(const std::filesystem::path& directory)
{
    std::vector<std::filesystem::path> paths;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (entry.is_regular_file() && entry.path().extension() == ".depth") {
            paths.push_back(entry.path());
        }
    }
    std::sort(paths.begin(), paths.end());
    std::vector<artifacts::DepthArtifact> depth;
    depth.reserve(paths.size());
    for (const auto& path : paths) {
        depth.push_back(artifacts::readDepth(path));
    }
    return depth;
}

std::string depthStats(const std::vector<artifacts::DepthArtifact>& depth)
{
    std::ostringstream out;
    out << std::setprecision(17) << "[";
    for (std::size_t index = 0; index < depth.size(); ++index) {
        if (index != 0) {
            out << ", ";
        }
        std::size_t valid = 0;
        for (const auto& pixel : depth[index].pixels) {
            valid += pixel.valid ? 1 : 0;
        }
        out << "{\"id\":" << depth[index].viewId << ",\"valid\":" << valid << "}";
    }
    out << "]";
    return out.str();
}

int runFuse(const std::filesystem::path& fixtureDir, const std::string& source,
            const std::filesystem::path& runDir, const std::filesystem::path& outDir,
            const std::filesystem::path& depthOverride, double minWeight,
            bool allowCameraDifference)
{
    if (std::filesystem::exists(outDir)) {
        throw std::runtime_error("refusing existing --out " + outDir.generic_string());
    }
    const auto start = std::chrono::steady_clock::now();
    Fixture fixture = makeFixture();
    std::vector<artifacts::DepthArtifact> exact =
        loadDepthDirectory(fixtureDir / "exact-depth");
    if (exact.size() != kViews) {
        throw std::runtime_error("expected " + std::to_string(kViews) + " exact depth maps, got " +
                                 std::to_string(exact.size()));
    }
    std::vector<artifacts::DepthArtifact> test = exact;
    const bool fromRun = source == "inferred" || source == "inferred-raw" ||
                         source == "inferred-refined" || source == "inferred-consistent";
    if (fromRun) {
        std::filesystem::path depthPath = depthOverride;
        if (depthPath.empty()) {
            if (source == "inferred-refined") {
                depthPath = runDir / "depth-refined";
            } else if (source == "inferred-consistent") {
                depthPath = runDir / "depth-consistent";
            } else {
                depthPath = runDir / "depth";
            }
        }
        test = loadDepthDirectory(depthPath);
        if (test.size() != kViews) {
            throw std::runtime_error("expected " + std::to_string(kViews) +
                                     " inferred depth maps, got " +
                                     std::to_string(test.size()));
        }
        if (!allowCameraDifference) {
        // The production run must have imported the same cameras; a mismatch would
        // make the exact and inferred arms different rays.
        for (std::size_t index = 0; index < exact.size(); ++index) {
            double maximum = 0.0;
            for (int row = 0; row < 3; ++row) {
                for (int column = 0; column < 3; ++column) {
                    maximum = std::max(
                        maximum, std::fabs(exact[index].camera.worldToCamera.rotation.m[row * 3 +
                                                                                      column] -
                                           test[index].camera.worldToCamera.rotation.m[row * 3 +
                                                                                      column]));
                }
            }
            maximum = std::max(maximum, std::fabs(exact[index].camera.worldToCamera.translation.x -
                                                  test[index].camera.worldToCamera.translation.x));
            maximum = std::max(maximum, std::fabs(exact[index].camera.worldToCamera.translation.y -
                                                  test[index].camera.worldToCamera.translation.y));
            maximum = std::max(maximum, std::fabs(exact[index].camera.worldToCamera.translation.z -
                                                  test[index].camera.worldToCamera.translation.z));
            maximum = std::max(maximum, std::fabs(exact[index].camera.intrinsics.fx -
                                                  test[index].camera.intrinsics.fx));
            maximum = std::max(maximum, std::fabs(exact[index].camera.intrinsics.cx -
                                                  test[index].camera.intrinsics.cx));
            if (maximum > 1e-9) {
                throw std::runtime_error("inferred depth camera differs from the fixture ray");
            }
        }
        }
    } else if (source == "bias") {
        for (artifacts::DepthArtifact& depth : test) {
            for (auto& pixel : depth.pixels) {
                if (!pixel.valid) {
                    continue;
                }
                pixel.depth *= fixture.scene.params().biasScale;
                pixel.inverseDepth = 1.0 / pixel.depth;
            }
        }
    } else if (source == "masked") {
        for (artifacts::DepthArtifact& depth : test) {
            for (std::size_t index = 0; index < depth.pixels.size(); ++index) {
                if (!depth.pixels[index].valid) {
                    continue;
                }
                const std::size_t x = index % depth.camera.width;
                const std::size_t y = index / depth.camera.width;
                const arcmesh::UnprojectedPoint point = arcmesh::unproject(
                    depth.camera, static_cast<double>(x), static_cast<double>(y),
                    depth.pixels[index].depth);
                if (point.valid && fixture.scene.insideBlindCap(point.world, 0.0)) {
                    depth.pixels[index].valid = false;
                    depth.pixels[index].depth = 0.0;
                    depth.pixels[index].inverseDepth = 0.0;
                }
            }
        }
    } else if (source != "exact") {
        throw std::runtime_error("unknown depth source " + source);
    }

    std::vector<arcmesh::FusionView> views;
    views.reserve(test.size());
    for (const auto& depth : test) {
        views.push_back({depth.camera, depth.pixels.data(), nullptr});
    }
    arcmesh::FusionOptions fusion;
    fusion.voxelSize = fixture.voxel;
    const FusionResult field = arcmesh::fuseViews(views, fusion);
    arcmesh::MarchingCubesOptions extraction;
    extraction.minWeight = static_cast<float>(minWeight);
    Mesh mesh = arcmesh::extractSurface(field, extraction);
    if (mesh.triangles.empty()) {
        throw std::runtime_error("extraction produced no triangles");
    }
    std::filesystem::create_directories(outDir);
    arcmesh::writePly(outDir / "mesh.ply", mesh);
    artifacts::writeField(outDir / "field.tsdf", field);
    const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    const std::vector<artifacts::DepthArtifact>* testPointer =
        source == "exact" ? nullptr : &test;
    const ArmMetrics metrics =
        evaluateArm(mesh, field, fixture, fixtureDir, source, exact, testPointer, seconds);

    std::ostringstream json;
    json << std::setprecision(17) << "{\n"
         << "  \"schema_version\": 1,\n"
         << "  \"kind\": \"arcmesh_stage_isolation_arm\",\n"
         << "  \"source\": \"" << jsonString(source) << "\",\n"
         << "  \"min_weight\": " << jsonNumber(minWeight) << ",\n"
         << "  \"depth_override\": \"" << jsonString(depthOverride.generic_string()) << "\",\n"
         << "  \"fixture\": \"" << jsonString(fixtureDir.generic_string()) << "\",\n"
         << "  \"run\": \"" << jsonString(runDir.generic_string()) << "\",\n"
         << "  \"voxel\": " << kVoxel << ",\n"
         << "  \"views\": " << test.size() << ",\n"
         << "  \"depth\": " << depthStats(test) << ",\n"
         << "  \"vertices\": " << metrics.vertices << ",\n"
         << "  \"triangles\": " << metrics.triangles << ",\n"
         << "  \"components\": " << metrics.components << ",\n"
         << "  \"mesh_area\": " << jsonNumber(metrics.meshArea) << ",\n"
         << "  \"supported_area\": " << jsonNumber(metrics.supportedArea) << ",\n"
         << "  \"mislocated_area\": " << jsonNumber(metrics.mislocatedArea) << ",\n"
         << "  \"false_area\": " << jsonNumber(metrics.falseArea) << ",\n"
         << "  \"pocket_area\": " << jsonNumber(metrics.pocketArea) << ",\n"
         << "  \"slot_area\": " << jsonNumber(metrics.slotArea) << ",\n"
         << "  \"blind_area\": " << jsonNumber(metrics.blindArea) << ",\n"
         << "  \"artifact_area\": " << jsonNumber(metrics.artifactArea) << ",\n"
         << "  \"material_components\": " << metrics.materialComponents << ",\n"
         << "  \"fragment_components\": " << metrics.fragmentComponents << ",\n"
         << "  \"fragment_area\": " << jsonNumber(metrics.fragmentArea) << ",\n"
         << "  \"fragment_far_area\": " << jsonNumber(metrics.fragmentFarArea) << ",\n"
         << "  \"exact_observed_area\": " << jsonNumber(metrics.exactCoverage.observedArea) << ",\n"
         << "  \"exact_missing_area\": " << jsonNumber(metrics.exactCoverage.missingArea) << ",\n"
         << "  \"exact_rays\": " << metrics.exactCoverage.rays << ",\n"
         << "  \"exact_missing_rays\": " << metrics.exactCoverage.missingRays << ",\n"
         << "  \"exact_missing_fraction\": "
         << jsonNumber(metrics.exactCoverage.observedArea > 0.0
                           ? metrics.exactCoverage.missingArea / metrics.exactCoverage.observedArea
                           : 0.0)
         << ",\n"
         << "  \"arm_observed_area\": " << jsonNumber(metrics.armCoverage.observedArea) << ",\n"
         << "  \"arm_missing_area\": " << jsonNumber(metrics.armCoverage.missingArea) << ",\n"
         << "  \"arm_rays\": " << metrics.armCoverage.rays << ",\n"
         << "  \"arm_missing_rays\": " << metrics.armCoverage.missingRays << ",\n"
         << "  \"arm_missing_fraction\": "
         << jsonNumber(metrics.armCoverage.observedArea > 0.0
                           ? metrics.armCoverage.missingArea / metrics.armCoverage.observedArea
                           : 0.0)
         << ",\n"
         << "  \"mean_signed_sdf\": " << jsonNumber(metrics.meanSignedSdf) << ",\n"
         << "  \"mean_abs_sdf\": " << jsonNumber(metrics.meanAbsSdf) << ",\n"
         << "  \"median_abs_sdf\": " << jsonNumber(metrics.medianAbsSdf) << ",\n"
         << "  \"p90_abs_sdf\": " << jsonNumber(metrics.p90AbsSdf) << ",\n"
         << "  \"median_signed_sdf\": " << jsonNumber(metrics.medianSignedSdf) << ",\n"
         << "  \"components_detail\": [";
    for (std::size_t index = 0; index < metrics.componentList.size(); ++index) {
        if (index != 0) {
            json << ", ";
        }
        json << "{\"triangles\":" << metrics.componentList[index].triangles
             << ",\"area\":" << jsonNumber(metrics.componentList[index].area)
             << ",\"median_abs_sdf\":" << jsonNumber(metrics.componentList[index].medianAbsSdf)
             << "}";
    }
    json << "],\n"
         << "  \"observation\": {\"exact_valid\":" << metrics.observation.exactValid
         << ",\"test_valid\":" << metrics.observation.testValid
         << ",\"matched\":" << metrics.observation.matched
         << ",\"missed\":" << metrics.observation.missed
         << ",\"correct\":" << metrics.observation.correct
         << ",\"wrong_front\":" << metrics.observation.wrongFront
         << ",\"wrong_behind\":" << metrics.observation.wrongBehind
         << ",\"holes\":" << metrics.observation.holes
         << ",\"background_valid\":" << metrics.observation.backgroundValid
         << ",\"observed_area\":" << jsonNumber(metrics.observation.observedArea)
         << ",\"correct_area\":" << jsonNumber(metrics.observation.correctArea)
         << ",\"wrong_front_area\":" << jsonNumber(metrics.observation.wrongFrontArea)
         << ",\"wrong_behind_area\":" << jsonNumber(metrics.observation.wrongBehindArea)
         << ",\"hole_area\":" << jsonNumber(metrics.observation.holeArea)
         << ",\"mean_signed\":" << jsonNumber(metrics.observation.meanSigned)
         << ",\"mean_abs\":" << jsonNumber(metrics.observation.meanAbs)
         << ",\"median_abs\":" << jsonNumber(metrics.observation.medianAbs)
         << ",\"p90_abs\":" << jsonNumber(metrics.observation.p90Abs);
    json << ",\"class_rays\":[";
    for (int classification = 0; classification < 4; ++classification) {
        json << (classification ? "," : "") << metrics.observation.classRays[classification];
    }
    json << "],\"class_correct\":[";
    for (int classification = 0; classification < 4; ++classification) {
        json << (classification ? "," : "") << metrics.observation.classCorrect[classification];
    }
    json << "],\"class_wrong\":[";
    for (int classification = 0; classification < 4; ++classification) {
        json << (classification ? "," : "") << metrics.observation.classWrong[classification];
    }
    json << "],\"class_hole\":[";
    for (int classification = 0; classification < 4; ++classification) {
        json << (classification ? "," : "") << metrics.observation.classHole[classification];
    }
    json << "]},\n"
         << "  \"seconds\": " << jsonNumber(seconds) << ",\n"
         << "  \"mesh_path\": \"" << jsonString((outDir / "mesh.ply").generic_string())
         << "\"\n"
         << "}\n";
    writeText(outDir / "metrics.json", json.str());
    std::cout << json.str();
    return 0;
}

// ---------------------------------------------------------------------------------------
// Self-test.
// ---------------------------------------------------------------------------------------

int runSelfTest()
{
    Fixture fixture = makeFixture();
    const si::ControlledScene& scene = fixture.scene;
    const auto& p = scene.params();

    const double cameraSide =
        scene.sdf({p.backCenter.x, p.backCenter.y, p.backCenter.z + p.backRadius});
    const double pocketMouth =
        scene.sdf({p.backCenter.x, p.backCenter.y, p.backCenter.z - p.backRadius});
    if (std::fabs(cameraSide) > 1e-12 || !(pocketMouth > 0.0)) {
        throw std::runtime_error("self-test: sphere poles do not match the pocket cut");
    }
    if (!(scene.sdf({p.pocketCenter.x, p.pocketCenter.y, p.pocketCenter.z}) > 0.0)) {
        throw std::runtime_error("self-test: pocket interior is not empty space");
    }
    if (!scene.insidePocket(p.pocketCenter, 0.0) ||
        scene.insidePocket({p.backCenter.x, p.backCenter.y, p.backCenter.z + p.backRadius}, 0.0)) {
        throw std::runtime_error("self-test: pocket predicate is wrong");
    }
    if (!scene.insideSlot(p.panelCenter, 2.0 * kVoxel) ||
        scene.insideSlot({p.panelCenter.x + 0.03, p.panelCenter.y, p.panelCenter.z}, 0.0)) {
        throw std::runtime_error("self-test: slot predicate is wrong");
    }
    if (!scene.insideBlindCap(p.backCenter + p.blindDirection * p.backRadius, 0.0)) {
        throw std::runtime_error("self-test: blind cap predicate is wrong");
    }

    const Camera& camera = fixture.cameras.front();
    const Vec3 center = camera.worldToCamera.center();
    const Vec3 forward = arcmesh::normalized(p.backCenter - center);
    const si::RayHit hit = si::castRay(scene, center, forward, 2.0);
    if (!hit.hit) {
        throw std::runtime_error("self-test: central ray did not hit the scene");
    }
    if (std::fabs(scene.sdf(hit.point)) > 1e-6) {
        throw std::runtime_error("self-test: ray hit is not on the zero set");
    }
    const arcmesh::ProjectedPoint projected = arcmesh::project(camera, hit.point);
    if (!projected.valid) {
        throw std::runtime_error("self-test: hit does not project");
    }
    const arcmesh::UnprojectedPoint unprojected =
        arcmesh::unproject(camera, projected.u, projected.v, projected.depth);
    if (!unprojected.valid || norm(unprojected.world - hit.point) > 1e-9) {
        throw std::runtime_error("self-test: project/unproject round trip failed");
    }

    // Every sampled pixel whose ray changes sign must be hit. This is the guard
    // for the sphere-tracing step: an unnormalized direction overshoots grazing
    // rays and leaves black holes inside the silhouette.
    std::size_t signChanges = 0;
    std::size_t missedSignChanges = 0;
    for (std::uint32_t y = 8; y < kHeight; y += 16) {
        for (std::uint32_t x = 8; x < kWidth; x += 16) {
            const RenderedPixel pixel = renderPixel(scene, camera, x, y);
            const Vec3 center = camera.worldToCamera.center();
            const Vec3 directionCamera{
                (static_cast<double>(x) - camera.intrinsics.cx) / camera.intrinsics.fx,
                (static_cast<double>(y) - camera.intrinsics.cy) / camera.intrinsics.fy, 1.0};
            const Vec3 directionWorld =
                arcmesh::transpose(camera.worldToCamera.rotation) * directionCamera;
            double previous = scene.sdf(center + directionWorld * 0.2);
            bool crossed = false;
            for (int step = 1; step <= 400; ++step) {
                const double t = 0.2 + 0.002 * static_cast<double>(step);
                const double value = scene.sdf(center + directionWorld * t);
                if ((previous > 0.0) != (value > 0.0)) {
                    crossed = true;
                    break;
                }
                previous = value;
            }
            if (crossed) {
                ++signChanges;
                if (!pixel.hit) {
                    ++missedSignChanges;
                } else {
                    const arcmesh::UnprojectedPoint check =
                        arcmesh::unproject(camera, static_cast<double>(x), static_cast<double>(y),
                                           pixel.depth);
                    if (!check.valid || std::fabs(scene.sdf(check.world)) > 1e-6) {
                        throw std::runtime_error(
                            "self-test: rendered pixel disagrees with the camera ray");
                    }
                }
            }
        }
    }
    if (signChanges == 0 || missedSignChanges != 0) {
        throw std::runtime_error("self-test: ray tracer missed a sign-changing pixel");
    }
    std::cout << "self-test: scene, ray, camera and predicates pass\n";
    return 0;
}

void usage()
{
    std::cerr << "usage:\n"
              << "  stage_isolation selftest\n"
              << "  stage_isolation generate --out DIR\n"
              << "  stage_isolation fuse --fixture DIR --source exact|bias|masked|inferred "
                 "--run DIR --out DIR\n";
}

} // namespace

int main(int argc, char* argv[])
{
    try {
        if (argc < 2) {
            usage();
            return 1;
        }
        const std::string command = argv[1];
        if (command == "selftest") {
            return runSelfTest();
        }
        std::filesystem::path out;
        std::filesystem::path fixture;
        std::filesystem::path run;
        std::filesystem::path depthDir;
        double minWeight = 0.0;
        bool allowCameraDifference = false;
        std::string source;
        std::string texture = "distinctive";
        double distance = kDistance;
        double maxPolar = kMaxPolarDeg;
        for (int index = 2; index < argc; ++index) {
            const std::string flag = argv[index];
            auto need = [&](const char* name) -> std::string {
                if (++index == argc) {
                    throw std::invalid_argument(std::string("missing value for ") + name);
                }
                return argv[index];
            };
            if (flag == "--out") {
                out = need("--out");
            } else if (flag == "--fixture") {
                fixture = need("--fixture");
            } else if (flag == "--run") {
                run = need("--run");
            } else if (flag == "--source") {
                source = need("--source");
            } else if (flag == "--depth-dir") {
                depthDir = need("--depth-dir");
            } else if (flag == "--min-weight") {
                minWeight = std::stod(need("--min-weight"));
            } else if (flag == "--texture") {
                texture = need("--texture");
            } else if (flag == "--distance") {
                distance = std::stod(need("--distance"));
            } else if (flag == "--max-polar") {
                maxPolar = std::stod(need("--max-polar"));
            } else if (flag == "--allow-camera-difference") {
                allowCameraDifference = true;
            } else {
                throw std::invalid_argument("unknown option " + flag);
            }
        }
        if (command == "generate") {
            if (out.empty()) {
                throw std::invalid_argument("generate requires --out");
            }
            if (texture != "distinctive" && texture != "weak") {
                throw std::invalid_argument("--texture must be distinctive or weak");
            }
            return runGenerate(out, texture == "weak", distance, maxPolar);
        }
        if (command == "fuse") {
            if (fixture.empty() || out.empty() || source.empty()) {
                throw std::invalid_argument("fuse requires --fixture, --source and --out");
            }
            return runFuse(fixture, source, run, out, depthDir, minWeight,
                           allowCameraDifference);
        }
        usage();
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "stage_isolation: " << error.what() << '\n';
        return 1;
    }
}
