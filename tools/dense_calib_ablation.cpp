// Offline fixed-graph calibration ablation for the W1 dense-calibration milestone.
// EXCLUDE_FROM_ALL diagnostic tool: loads an exported COLMAP text model, rebuilds the
// exact native track graph (poses, points, 2D observations) from it, runs ONE native
// bundleAdjust variant, and writes the refined model back as COLMAP text. No reference
// data, no rig data, no GPU: the frozen scorer and the W2 harness read the reference
// separately. Product code is untouched.
//
// usage: dense_calib_ablation --model DIR --out DIR --arm fixed|shared|shared-more|shared-pp|huber2

#include "colmap/model.h"
#include "geometry/camera.h"
#include "sfm/model.h"
#include "sfm/solve.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <chrono>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace arcmesh;

std::array<double, 4> rotationToQuaternion(const Mat3& r)
{
    const double trace = r.at(0, 0) + r.at(1, 1) + r.at(2, 2);
    std::array<double, 4> q{};
    if (trace > 0.0) {
        const double s = std::sqrt(trace + 1.0) * 2.0;
        q = {0.25 * s, (r.at(2, 1) - r.at(1, 2)) / s, (r.at(0, 2) - r.at(2, 0)) / s,
             (r.at(1, 0) - r.at(0, 1)) / s};
    } else if (r.at(0, 0) > r.at(1, 1) && r.at(0, 0) > r.at(2, 2)) {
        const double s = std::sqrt(1.0 + r.at(0, 0) - r.at(1, 1) - r.at(2, 2)) * 2.0;
        q = {(r.at(2, 1) - r.at(1, 2)) / s, 0.25 * s, (r.at(0, 1) + r.at(1, 0)) / s,
             (r.at(0, 2) + r.at(2, 0)) / s};
    } else if (r.at(1, 1) > r.at(2, 2)) {
        const double s = std::sqrt(1.0 + r.at(1, 1) - r.at(0, 0) - r.at(2, 2)) * 2.0;
        q = {(r.at(0, 2) - r.at(2, 0)) / s, (r.at(0, 1) + r.at(1, 0)) / s, 0.25 * s,
             (r.at(1, 2) + r.at(2, 1)) / s};
    } else {
        const double s = std::sqrt(1.0 + r.at(2, 2) - r.at(0, 0) - r.at(1, 1)) * 2.0;
        q = {(r.at(1, 0) - r.at(0, 1)) / s, (r.at(0, 2) + r.at(2, 0)) / s,
             (r.at(1, 2) + r.at(2, 1)) / s, 0.25 * s};
    }
    return q;
}

struct Options {
    std::filesystem::path model;
    std::filesystem::path out;
    std::string arm;
    double offsetPx = 0.0; // synthetic control: displace the loaded principal point in cx
};

Options parse(int argc, char* argv[])
{
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        auto value = [&]() {
            if (++i == argc) {
                throw std::invalid_argument("missing value for " + flag);
            }
            return std::string(argv[i]);
        };
        if (flag == "--model") {
            o.model = value();
        } else if (flag == "--out") {
            o.out = value();
        } else if (flag == "--arm") {
            o.arm = value();
        } else if (flag == "--offset-pp") {
            o.offsetPx = std::stod(value());
        } else {
            throw std::invalid_argument("unknown flag " + flag);
        }
    }
    if (o.model.empty() || o.out.empty() || o.arm.empty()) {
        throw std::invalid_argument("--model, --out and --arm are required");
    }
    return o;
}

// Side channel used by writeModel for the per-image keypoint coordinates (set in main).
thread_local const std::unordered_map<std::uint64_t, std::vector<Vec2>>* gXy = nullptr;

// Writes a COLMAP text model from the BA structures, with one camera record per distinct
// intrinsics set (shared-camera arms produce exactly one record, byte-compatible with the
// product exporter's single-camera layout).
void writeModel(const std::vector<sfm::SfmImage>& images, const std::vector<sfm::SfmPoint>& points,
                const std::filesystem::path& dir)
{
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    std::map<std::string, std::uint64_t> cameraIdOf;
    std::vector<std::pair<std::uint64_t, const Camera*>> cameraRecords;
    auto cameraIdFor = [&](const Camera& camera) -> std::uint64_t {
        std::string key = camera.intrinsics.model == CameraModel::radialTangential ? "R" : "P";
        for (double v : {camera.intrinsics.fx, camera.intrinsics.fy, camera.intrinsics.cx,
                         camera.intrinsics.cy, camera.intrinsics.k1, camera.intrinsics.k2}) {
            key += "|" + std::to_string(v);
        }
        key += "|" + std::to_string(camera.width) + "x" + std::to_string(camera.height);
        if (const auto found = cameraIdOf.find(key); found != cameraIdOf.end()) {
            return found->second;
        }
        const std::uint64_t id = cameraRecords.size() + 1;
        cameraIdOf[key] = id;
        cameraRecords.emplace_back(id, &camera);
        return id;
    };
    // Register every registered image's camera first so cameras.txt is complete.
    for (const sfm::SfmImage& image : images) {
        if (image.registered) {
            (void)cameraIdFor(image.camera);
        }
    }
    {
        std::ofstream cameras(dir / "cameras.txt");
        cameras << "# Camera list with one line of data per camera:\n"
                << "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
                << "# Number of cameras: " << cameraRecords.size() << "\n";
        for (const auto& [id, camera] : cameraRecords) {
            const Intrinsics& k = camera->intrinsics;
            if (k.model == CameraModel::radialTangential && std::fabs(k.k1) > 0.0) {
                cameras << id << " RADIAL " << camera->width << ' ' << camera->height << ' '
                        << k.fx << ' ' << (k.cx + 0.5) << ' ' << (k.cy + 0.5) << ' ' << k.k1
                        << ' ' << k.k2 << '\n';
            } else {
                cameras << id << " PINHOLE " << camera->width << ' ' << camera->height << ' '
                        << k.fx << ' ' << k.fy << ' ' << (k.cx + 0.5) << ' ' << (k.cy + 0.5)
                        << '\n';
            }
        }
    }
    {
        std::ofstream out(dir / "images.txt");
        out << "# Image list with two lines of data per image:\n"
            << "#   IMAGE_ID, QW QX QY QZ TX TY TZ, CAMERA_ID, NAME\n"
            << "#   POINTS2D[] as (X, Y, POINT3D_ID)\n";
        for (const sfm::SfmImage& image : images) {
            if (!image.registered) {
                continue;
            }
            const auto q = rotationToQuaternion(image.camera.worldToCamera.rotation);
            const Vec3& t = image.camera.worldToCamera.translation;
            out << image.id << ' ' << q[0] << ' ' << q[1] << ' ' << q[2] << ' ' << q[3] << ' '
                << t.x << ' ' << t.y << ' ' << t.z << ' ' << cameraIdFor(image.camera) << ' '
                << image.name << '\n';
            std::vector<long long> pointOfKeypoint;
            // Determine keypoint count from the largest observed index.
            std::size_t keypointCount = 0;
            for (const sfm::SfmPoint& point : points) {
                for (const sfm::TrackObservation& observation : point.observations) {
                    if (observation.imageId == image.id) {
                        keypointCount =
                            std::max(keypointCount, static_cast<std::size_t>(observation.keypointIndex) + 1);
                    }
                }
            }
            pointOfKeypoint.assign(keypointCount, -1);
            for (std::size_t point = 0; point < points.size(); ++point) {
                for (const sfm::TrackObservation& observation : points[point].observations) {
                    if (observation.imageId == image.id &&
                        observation.keypointIndex < pointOfKeypoint.size()) {
                        pointOfKeypoint[observation.keypointIndex] = static_cast<long long>(point + 1);
                    }
                }
            }
            // The 2D coordinates come from the caller through a side channel (see main).
            const auto xy = gXy->find(image.id);
            std::string row;
            for (std::size_t keypoint = 0; keypoint < pointOfKeypoint.size(); ++keypoint) {
                const Vec2 p = xy != gXy->end() ? xy->second[keypoint] : Vec2{0.0, 0.0};
                if (keypoint != 0) {
                    row += ' ';
                }
                row += std::to_string(p.x + 0.5);
                row += ' ';
                row += std::to_string(p.y + 0.5);
                row += ' ';
                row += std::to_string(pointOfKeypoint[keypoint]);
            }
            out << row << '\n';
        }
    }
    {
        std::ofstream out(dir / "points3D.txt");
        out << "# 3D point list with one line of data per point:\n"
            << "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n";
        for (std::size_t index = 0; index < points.size(); ++index) {
            const sfm::SfmPoint& point = points[index];
            out << (index + 1) << ' ' << point.position.x << ' ' << point.position.y << ' '
                << point.position.z << " 128 128 128 " << point.meanReprojectionError;
            for (const sfm::TrackObservation& observation : point.observations) {
                out << ' ' << observation.imageId << ' ' << observation.keypointIndex;
            }
            out << '\n';
        }
    }
}

} // namespace


// --- Repaired guard machinery (supervisor review 2026-12-02) ---
// Every arm/fold refits from FRESH copies of images and points (the mutating bundleAdjust
// never sees shared state), both arms use identical settings except the principal point,
// and each train fold excludes only its own eval fold. Held-out scoring uses a fixed
// denominator (every eval observation counts) with invalid/unsupported predictions
// penalized at the cap. kMinTrainSupport: an evaluated track must have at least this many
// train observations (adequate independent training support), else it is a missing
// prediction (penalized, counted separately).
constexpr double kGuardCapPx = 5.0;
constexpr std::size_t kMinTrainSupport = 2;

struct GuardResult {
    double centeredMean = 0.0;
    double ppMean = 0.0;
    double ppF = 0.0, ppCx = 0.0, ppCy = 0.0;
    std::size_t evalN = 0, unsupportedN = 0;
    bool accept = false;
};

double guardEval(const std::vector<sfm::SfmImage>& imgs, const std::vector<sfm::SfmPoint>& pts,
                 const std::vector<sfm::BaObservation>& eval,
                 const std::unordered_map<std::size_t, std::size_t>& trainSupport,
                 std::size_t& unsupported)
{
    double sum = 0.0;
    unsupported = 0;
    for (const auto& o : eval) {
        double r = kGuardCapPx; // missing/invalid prediction penalty
        const auto sup = trainSupport.find(o.pointIndex);
        if (sup != trainSupport.end() && sup->second >= kMinTrainSupport) {
            const ProjectedPoint p = project(imgs[o.imageIndex].camera, pts[o.pointIndex].position);
            if (p.valid) {
                r = std::min(kGuardCapPx, std::hypot(p.u - o.pixel.x, p.v - o.pixel.y));
            }
        } else {
            ++unsupported;
        }
        sum += r;
    }
    return eval.empty() ? std::numeric_limits<double>::infinity()
                         : sum / static_cast<double>(eval.size());
}

GuardResult guardFold(const std::vector<sfm::SfmImage>& images,
                      const std::vector<sfm::SfmPoint>& points,
                      const std::vector<sfm::BaObservation>& train,
                      const std::vector<sfm::BaObservation>& eval)
{
    std::unordered_map<std::size_t, std::size_t> trainSupport;
    for (const auto& o : train) {
        ++trainSupport[o.pointIndex];
    }
    GuardResult res;
    res.evalN = eval.size();
    for (int arm = 0; arm < 2; ++arm) {
        const bool freePP = arm == 1;
        std::vector<sfm::SfmImage> imgs = images; // fresh copies per arm/fold
        std::vector<sfm::SfmPoint> pts = points;
        sfm::BaOptions o;
        o.refineSharedIntrinsics = true;
        o.refineSharedK2 = true;
        o.refineSharedPrincipalPoint = freePP; // the ONLY difference between the arms
        o.refinePoses = true;
        o.refinePoints = true;
        o.maxIterations = 400;
        const sfm::BaResult fit = sfm::bundleAdjust(imgs, pts, train, o);
        std::size_t unsup = 0;
        const double mean = fit.ok ? guardEval(imgs, pts, eval, trainSupport, unsup) : kGuardCapPx;
        if (arm == 0) {
            res.centeredMean = mean;
            res.unsupportedN = unsup;
        } else {
            res.ppMean = mean;
            const Intrinsics& k = imgs.front().camera.intrinsics;
            res.ppF = k.fx;
            res.ppCx = k.cx;
            res.ppCy = k.cy;
        }
    }
    res.accept = res.ppMean < res.centeredMean;
    return res;
}

struct GuardOutcome {
    GuardResult f0, f1;
    bool orderInvariant = false;
    bool accept = false;
    std::size_t obs = 0, train0n = 0, train1n = 0;
};

GuardOutcome runGuard(const std::vector<sfm::SfmImage>& images,
                      const std::vector<sfm::SfmPoint>& points,
                      const std::vector<sfm::BaObservation>& observations)
{
    std::vector<sfm::BaObservation> eval0, eval1, train0, train1;
    for (const auto& o : observations) {
        const std::uint64_t h = (o.pointIndex * 2654435761ull) ^ (o.imageIndex * 40503ull) ^
                                (static_cast<std::uint64_t>(o.pixel.x * 1024.0) * 97ull) ^
                                (static_cast<std::uint64_t>(o.pixel.y * 1024.0) * 193ull);
        const std::size_t m = static_cast<std::size_t>(h % 10);
        if (m == 0) eval0.push_back(o); else train0.push_back(o); // train0 omits ONLY eval0
        if (m == 5) eval1.push_back(o); else train1.push_back(o); // train1 omits ONLY eval1
    }
    GuardOutcome out;
    out.obs = observations.size();
    out.train0n = train0.size();
    out.train1n = train1.size();
    out.f0 = guardFold(images, points, train0, eval0);
    out.f1 = guardFold(images, points, train1, eval1);
    // Fold-order invariance: recompute in reverse order; with fresh per-arm state the
    // numbers must be bit-identical, proving no cross-fold contamination.
    const GuardResult r1 = guardFold(images, points, train1, eval1);
    const GuardResult r0 = guardFold(images, points, train0, eval0);
    out.orderInvariant = r0.accept == out.f0.accept && r1.accept == out.f1.accept &&
                         r0.ppMean == out.f0.ppMean && r1.ppMean == out.f1.ppMean &&
                         r0.centeredMean == out.f0.centeredMean &&
                         r1.centeredMean == out.f1.centeredMean;
    out.accept = out.f0.accept && out.f1.accept && out.orderInvariant;
    return out;
}

void printGuardJson(std::string label, GuardOutcome g)
{
    for (char& ch : label) {
        if (ch == 0x5C) ch = '/'; // keep the JSON valid
    }
    std::cout << "{\"label\":\"" << label << "\",\"obs\":" << g.obs
              << ",\"train0\":" << g.train0n << ",\"train1\":" << g.train1n
              << ",\"fold0\":{\"eval\":" << g.f0.evalN << ",\"unsupported\":" << g.f0.unsupportedN
              << ",\"centered\":" << g.f0.centeredMean << ",\"pp\":" << g.f0.ppMean
              << ",\"pp_f\":" << g.f0.ppF << ",\"pp_cx\":" << g.f0.ppCx << ",\"pp_cy\":" << g.f0.ppCy
              << ",\"accept\":" << (g.f0.accept ? "true" : "false") << "}"
              << ",\"fold1\":{\"eval\":" << g.f1.evalN << ",\"unsupported\":" << g.f1.unsupportedN
              << ",\"centered\":" << g.f1.centeredMean << ",\"pp\":" << g.f1.ppMean
              << ",\"pp_f\":" << g.f1.ppF << ",\"pp_cx\":" << g.f1.ppCx << ",\"pp_cy\":" << g.f1.ppCy
              << ",\"accept\":" << (g.f1.accept ? "true" : "false") << "}"
              << ",\"order_invariant\":" << (g.orderInvariant ? "true" : "false")
              << ",\"accept_pp\":" << (g.accept ? "true" : "false") << "}\n";
}

// Known-camera synthetic scene: ring of cameras looking at a random point cloud; truth
// intrinsics carry a chosen principal-point offset, observations are noisy projections with
// the TRUTH camera, and the incumbent model starts centered with true structure (isolates
// the calibration signal).
struct SyntheticScene {
    std::vector<sfm::SfmImage> images;
    std::vector<sfm::SfmPoint> points;
    std::vector<sfm::BaObservation> observations;
};

SyntheticScene makeScene(int camCount, double arcDeg, double offX, double offY, double sigma,
                         std::uint32_t seed)
{
    constexpr double kF = 1000.0, kK1 = 0.05, kK2 = -0.02;
    constexpr std::uint32_t kW = 1600, kH = 1200;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    std::normal_distribution<double> noise(0.0, sigma);
    SyntheticScene scene;
    const double arc = arcDeg * 3.14159265358979323846 / 180.0;
    for (int c = 0; c < camCount; ++c) {
        const double angle = -arc / 2.0 + arc * (camCount == 1 ? 0.5 : c / (camCount - 1.0));
        const Vec3 center{4.0 * std::sin(angle), 0.5, 4.0 * std::cos(angle)};
        const Vec3 target{0.0, 0.0, 0.0};
        const Vec3 zAxis = normalized(target - center);
        const Vec3 up{0.0, 1.0, 0.0};
        const Vec3 xAxis = normalized(cross(up, zAxis));
        const Vec3 yAxis = cross(zAxis, xAxis);
        Mat3 rot;
        rot.at(0, 0) = xAxis.x; rot.at(0, 1) = xAxis.y; rot.at(0, 2) = xAxis.z;
        rot.at(1, 0) = yAxis.x; rot.at(1, 1) = yAxis.y; rot.at(1, 2) = yAxis.z;
        rot.at(2, 0) = zAxis.x; rot.at(2, 1) = zAxis.y; rot.at(2, 2) = zAxis.z;
        sfm::SfmImage image;
        image.id = static_cast<std::uint64_t>(c + 1);
        image.name = "synthetic-" + std::to_string(c + 1) + ".png";
        image.registered = true;
        image.camera.id = 1;
        image.camera.width = kW;
        image.camera.height = kH;
        image.camera.intrinsics.model = CameraModel::radialTangential;
        image.camera.intrinsics.fx = kF;
        image.camera.intrinsics.fy = kF;
        image.camera.intrinsics.cx = kW / 2.0; // incumbent: CENTERED principal point
        image.camera.intrinsics.cy = kH / 2.0;
        image.camera.intrinsics.k1 = kK1;
        image.camera.intrinsics.k2 = kK2;
        image.camera.worldToCamera = {rot, -(rot * center)};
        scene.images.push_back(image);
    }
    // Truth intrinsics for rendering observations (pp offset by offX/offY).
    Intrinsics truthK = scene.images.front().camera.intrinsics;
    truthK.cx = kW / 2.0 + offX;
    truthK.cy = kH / 2.0 + offY;
    std::vector<Vec3> cloud;
    for (int i = 0; i < 600; ++i) {
        cloud.push_back({unit(rng) * 0.8, unit(rng) * 0.8, unit(rng) * 0.8});
    }
    for (std::size_t pi = 0; pi < cloud.size(); ++pi) {
        sfm::SfmPoint point;
        point.position = cloud[pi]; // incumbent structure is the TRUTH
        std::size_t obsCount = 0;
        for (std::size_t ci = 0; ci < scene.images.size(); ++ci) {
            Camera cam = scene.images[ci].camera;
            cam.intrinsics = truthK;
            const ProjectedPoint q = project(cam, cloud[pi]);
            if (!q.valid || q.u < 0 || q.u >= kW || q.v < 0 || q.v >= kH || q.depth <= 0.1) {
                continue;
            }
            scene.observations.push_back({ci, pi, {q.u + noise(rng), q.v + noise(rng)}});
            ++obsCount;
        }
        if (obsCount >= 3) {
            for (std::size_t ci = 0; ci < scene.images.size(); ++ci) {
                // record track membership consistent with observations added above
            }
            point.observations.reserve(obsCount);
            // rebuild track entries for this point from the observations just added
            // (they were appended with pointIndex == pi)
            for (std::size_t oi = 0; oi < scene.observations.size(); ++oi) {
                if (scene.observations[oi].pointIndex == pi) {
                    point.observations.push_back(
                        {scene.images[scene.observations[oi].imageIndex].id,
                         static_cast<std::uint32_t>(scene.observations[oi].imageIndex)});
                }
            }
            scene.points.push_back(point);
        } else {
            for (auto it = scene.observations.begin(); it != scene.observations.end();) {
                if (it->pointIndex == pi) it = scene.observations.erase(it); else ++it;
            }
        }
    }
    std::unordered_map<std::size_t, std::size_t> remap;
    std::vector<sfm::SfmPoint> compact;
    for (std::size_t i = 0; i < scene.points.size(); ++i) {
        remap[i] = compact.size();
        compact.push_back(scene.points[i]);
    }
    for (auto& o : scene.observations) o.pointIndex = remap[o.pointIndex];
    scene.points = std::move(compact);
    return scene;
}


// --- Audit machinery (next gate, 2026-12-02): parameterized, eligibility-repaired guard ---
// Repairs vs the prototype: a FAILED fit (either arm) makes the fold ineligible - never
// accept; the residual cap is reported but is not a substitute for a real solve. Train
// support is counted per DISTINCT registered view (primary) or per observation (variant).
// Finite-prediction and unsupported counts and fold wall time are recorded. The primary
// split (identity hash % 10, eval folds 0 and 5) and the both-folds rule are retained.
struct GuardParams {
    std::uint64_t seedSalt = 0;   // sensitivity: split seed variant
    int minSupport = 2;           // required train support
    bool supportByView = true;    // primary: distinct views; false: observation count
    std::size_t dropEvery = 0;    // perturbation: drop every Nth observation (0 = none)
};

struct FoldReport {
    double centeredMean = 0, ppMean = 0;      // capped means, FIXED denominator (all eval obs)
    double centeredSupported = 0, ppSupported = 0; // means over supported eval obs only
    bool centeredFitOk = false, ppFitOk = false;
    int centeredIters = 0, ppIters = 0;
    std::size_t evalN = 0, unsupportedN = 0, finiteN = 0;
    double seconds = 0;
    double ppF = 0, ppCx = 0, ppCy = 0;
    bool eligible = false;  // both fits ok
    bool accept = false;    // eligible AND pp < centered
};

FoldReport guardFoldAudit(const std::vector<sfm::SfmImage>& images,
                          const std::vector<sfm::SfmPoint>& points,
                          const std::vector<sfm::BaObservation>& train,
                          const std::vector<sfm::BaObservation>& eval,
                          const GuardParams& params)
{
    const auto t0 = std::chrono::steady_clock::now();
    // train support: distinct views (primary) or observation count (variant)
    std::unordered_map<std::size_t, std::unordered_set<std::size_t>> trainViews;
    std::unordered_map<std::size_t, std::size_t> trainObs;
    for (const auto& o : train) {
        trainViews[o.pointIndex].insert(o.imageIndex);
        ++trainObs[o.pointIndex];
    }
    auto supportOf = [&](std::size_t point) {
        if (params.supportByView) {
            const auto it = trainViews.find(point);
            return it == trainViews.end() ? 0 : it->second.size();
        }
        const auto it = trainObs.find(point);
        return it == trainObs.end() ? 0 : it->second;
    };
    FoldReport rep;
    rep.evalN = eval.size();
    for (int arm = 0; arm < 2; ++arm) {
        const bool freePP = arm == 1;
        std::vector<sfm::SfmImage> imgs = images; // fresh copies per arm/fold
        std::vector<sfm::SfmPoint> pts = points;
        sfm::BaOptions o;
        o.refineSharedIntrinsics = true;
        o.refineSharedK2 = true;
        o.refineSharedPrincipalPoint = freePP;
        o.refinePoses = true;
        o.refinePoints = true;
        o.maxIterations = 400;
        const sfm::BaResult fit = sfm::bundleAdjust(imgs, pts, train, o);
        double sum = 0, sumSup = 0;
        std::size_t unsup = 0, finite = 0;
        for (const auto& e : eval) {
            const bool supported = supportOf(e.pointIndex) >= static_cast<std::size_t>(params.minSupport);
            double r = kGuardCapPx;
            if (supported) {
                const ProjectedPoint pr = project(imgs[e.imageIndex].camera, pts[e.pointIndex].position);
                if (pr.valid) {
                    ++finite;
                    r = std::min(kGuardCapPx, std::hypot(pr.u - e.pixel.x, pr.v - e.pixel.y));
                    sumSup += r;
                }
            } else {
                ++unsup;
            }
            sum += r;
        }
        const double mean = eval.empty() ? kGuardCapPx : sum / (double)eval.size();
        const double meanSup = (eval.size() - unsup) == 0 ? kGuardCapPx
                                                          : sumSup / (double)(eval.size() - unsup);
        if (arm == 0) {
            rep.centeredMean = mean; rep.centeredSupported = meanSup;
            rep.centeredFitOk = fit.ok; rep.centeredIters = fit.iterations;
        } else {
            rep.ppMean = mean; rep.ppSupported = meanSup;
            rep.ppFitOk = fit.ok; rep.ppIters = fit.iterations;
            const Intrinsics& k = imgs.front().camera.intrinsics;
            rep.ppF = k.fx; rep.ppCx = k.cx; rep.ppCy = k.cy;
        }
        if (arm == 1) {
            rep.unsupportedN = unsup; rep.finiteN = finite;
        }
    }
    rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    rep.eligible = rep.centeredFitOk && rep.ppFitOk; // NEVER accept if either fit failed
    rep.accept = rep.eligible && rep.ppMean < rep.centeredMean;
    return rep;
}

struct AuditOutcome {
    FoldReport f0, f1;
    bool orderInvariant = false;
    bool accept = false;
    std::size_t obs = 0, train0n = 0, train1n = 0;
};

AuditOutcome runGuardAudit(const std::vector<sfm::SfmImage>& images,
                           const std::vector<sfm::SfmPoint>& points,
                           std::vector<sfm::BaObservation> observations,
                           const GuardParams& params)
{
    if (params.dropEvery > 0) {
        std::vector<sfm::BaObservation> kept;
        for (std::size_t i = 0; i < observations.size(); ++i) {
            if (i % params.dropEvery != 0) kept.push_back(observations[i]);
        }
        observations = std::move(kept);
    }
    std::vector<sfm::BaObservation> eval0, eval1, train0, train1;
    for (const auto& o : observations) {
        const std::uint64_t h = ((o.pointIndex * 2654435761ull) ^ (o.imageIndex * 40503ull) ^
                                 (static_cast<std::uint64_t>(o.pixel.x * 1024.0) * 97ull) ^
                                 (static_cast<std::uint64_t>(o.pixel.y * 1024.0) * 193ull) ^
                                 params.seedSalt);
        const std::size_t m = static_cast<std::size_t>(h % 10);
        if (m == 0) eval0.push_back(o); else train0.push_back(o);
        if (m == 5) eval1.push_back(o); else train1.push_back(o);
    }
    AuditOutcome out;
    out.obs = observations.size();
    out.train0n = train0.size();
    out.train1n = train1.size();
    out.f0 = guardFoldAudit(images, points, train0, eval0, params);
    out.f1 = guardFoldAudit(images, points, train1, eval1, params);
    const FoldReport r1 = guardFoldAudit(images, points, train1, eval1, params);
    const FoldReport r0 = guardFoldAudit(images, points, train0, eval0, params);
    out.orderInvariant = r0.accept == out.f0.accept && r1.accept == out.f1.accept &&
                         r0.ppMean == out.f0.ppMean && r1.ppMean == out.f1.ppMean &&
                         r0.centeredMean == out.f0.centeredMean &&
                         r1.centeredMean == out.f1.centeredMean &&
                         r0.eligible == out.f0.eligible && r1.eligible == out.f1.eligible;
    out.accept = out.f0.accept && out.f1.accept && out.orderInvariant;
    return out;
}

void printAuditJson(const std::string& label, const GuardParams& p, const AuditOutcome& g)
{
    std::cout << "{\"label\":\"" << label << "\",\"seed\":" << p.seedSalt
              << ",\"minSupport\":" << p.minSupport << ",\"byView\":" << (p.supportByView ? 1 : 0)
              << ",\"dropEvery\":" << p.dropEvery << ",\"obs\":" << g.obs
              << ",\"train0\":" << g.train0n << ",\"train1\":" << g.train1n
              << ",\"fold0\":{\"eval\":" << g.f0.evalN << ",\"unsupported\":" << g.f0.unsupportedN
              << ",\"finite\":" << g.f0.finiteN << ",\"fitOk\":[" << (g.f0.centeredFitOk ? 1 : 0)
              << "," << (g.f0.ppFitOk ? 1 : 0) << "],\"iters\":[" << g.f0.centeredIters << ","
              << g.f0.ppIters << "],\"centered\":" << g.f0.centeredMean
              << ",\"pp\":" << g.f0.ppMean << ",\"centeredSup\":" << g.f0.centeredSupported
              << ",\"ppSup\":" << g.f0.ppSupported << ",\"sec\":" << g.f0.seconds
              << ",\"eligible\":" << (g.f0.eligible ? 1 : 0) << ",\"accept\":"
              << (g.f0.accept ? 1 : 0) << "}"
              << ",\"fold1\":{\"eval\":" << g.f1.evalN << ",\"unsupported\":" << g.f1.unsupportedN
              << ",\"finite\":" << g.f1.finiteN << ",\"fitOk\":[" << (g.f1.centeredFitOk ? 1 : 0)
              << "," << (g.f1.ppFitOk ? 1 : 0) << "],\"iters\":[" << g.f1.centeredIters << ","
              << g.f1.ppIters << "],\"centered\":" << g.f1.centeredMean << ",\"pp\":"
              << g.f1.ppMean << ",\"centeredSup\":" << g.f1.centeredSupported
              << ",\"ppSup\":" << g.f1.ppSupported << ",\"sec\":" << g.f1.seconds
              << ",\"eligible\":" << (g.f1.eligible ? 1 : 0) << ",\"accept\":"
              << (g.f1.accept ? 1 : 0) << "}"
              << ",\"order_invariant\":" << (g.orderInvariant ? 1 : 0)
              << ",\"accept_pp\":" << (g.accept ? 1 : 0) << "}\n";
}

int main(int argc, char* argv[])
{
    try {
        const Options options = parse(argc, argv);
        if (options.arm == "synthetic") {
            struct Case { const char* name; int cams; double arc; double ox, oy; double sigma; };
            const Case cases[] = {
                {"observable-8cam-arc360-off15", 8, 360.0, 15.0, 8.0, 0.3},
                {"neutral-8cam-arc360-off0", 8, 360.0, 0.0, 0.0, 0.3},
                {"weak-3cam-arc40-off15", 3, 40.0, 15.0, 8.0, 0.3},
                {"too-few-cams-2-arc30-off15", 2, 30.0, 15.0, 8.0, 0.3},
            };
            for (const Case& c : cases) {
                const SyntheticScene scene = makeScene(c.cams, c.arc, c.ox, c.oy, c.sigma, 777u);
                const GuardOutcome g = runGuard(scene.images, scene.points, scene.observations);
                printGuardJson(std::string("synthetic-") + c.name, g);
            }
            return 0;
        }
        const ColmapModel loaded = loadColmapTextModel(options.model);

        // Deterministic ordering by id.
        std::vector<const ColmapImage*> imagePtrs;
        for (const auto& [id, image] : loaded.images) {
            imagePtrs.push_back(&image);
        }
        std::sort(imagePtrs.begin(), imagePtrs.end(),
                  [](const ColmapImage* a, const ColmapImage* b) { return a->id < b->id; });
        std::vector<const ColmapPoint3D*> pointPtrs;
        for (const auto& [id, point] : loaded.points) {
            pointPtrs.push_back(&point);
        }
        std::sort(pointPtrs.begin(), pointPtrs.end(),
                  [](const ColmapPoint3D* a, const ColmapPoint3D* b) { return a->id < b->id; });

        std::unordered_map<std::uint64_t, std::size_t> imageIndexOf;
        std::vector<sfm::SfmImage> images;
        std::unordered_map<std::uint64_t, std::vector<Vec2>> xyOf;
        for (const ColmapImage* image : imagePtrs) {
            sfm::SfmImage sfmImage;
            sfmImage.id = image->id;
            sfmImage.name = image->name;
            sfmImage.camera = cameraForImage(loaded, *image);
            sfmImage.registered = true;
            imageIndexOf[image->id] = images.size();
            images.push_back(sfmImage);
            std::vector<Vec2> xy(image->points2D.size());
            for (std::size_t i = 0; i < image->points2D.size(); ++i) {
                xy[i] = image->points2D[i].pixel;
            }
            xyOf[image->id] = std::move(xy);
        }
        gXy = &xyOf;

        std::vector<sfm::SfmPoint> points;
        std::vector<sfm::BaObservation> observations;
        for (const ColmapPoint3D* point : pointPtrs) {
            sfm::SfmPoint sfmPoint;
            sfmPoint.position = point->position;
            for (const ColmapTrackEntry& entry : point->track) {
                const auto imageIt = imageIndexOf.find(entry.imageId);
                if (imageIt == imageIndexOf.end() ||
                    entry.point2DIndex >= loaded.images.at(entry.imageId).points2D.size()) {
                    continue;
                }
                sfmPoint.observations.push_back({entry.imageId, entry.point2DIndex});
                observations.push_back({imageIt->second, points.size(),
                                        loaded.images.at(entry.imageId)
                                            .points2D[entry.point2DIndex]
                                            .pixel});
            }
            points.push_back(std::move(sfmPoint));
        }

        if (options.offsetPx != 0.0) {
            for (sfm::SfmImage& image : images) {
                image.camera.intrinsics.cx += options.offsetPx;
            }
        }
        sfm::BaOptions ba;
        ba.maxIterations = 100;
        if (options.arm == "fixed") {
            // poses + points only, intrinsics pinned at the exported values
        } else if (options.arm == "shared") {
            ba.refineSharedIntrinsics = true;
            ba.refineSharedK2 = true;
            ba.maxIterations = 400;
        } else if (options.arm == "shared-more") {
            ba.refineSharedIntrinsics = true;
            ba.refineSharedK2 = true;
            ba.maxIterations = 2000;
            ba.convergenceRatio = 1e-12;
        } else if (options.arm == "shared-pp") {
            ba.refineSharedIntrinsics = true;
            ba.refineSharedK2 = true;
            ba.refineSharedPrincipalPoint = true;
            ba.maxIterations = 400;
        } else if (options.arm == "huber2") {
            ba.refineSharedIntrinsics = true;
            ba.refineSharedK2 = true;
            ba.maxIterations = 400;
            ba.huberDeltaPixels = 2.0;
        } else if (options.arm == "guard") {
            // Repaired split-half withheld-observation guard (runGuard above): fresh
            // images+points per arm/fold, both arms refit with identical settings except
            // the principal point, fixed denominator with missing penalties, fold-order
            // invariance checked. RGB-only; no reference data.
            const GuardOutcome g = runGuard(images, points, observations);
            printGuardJson(options.model.string(), g);
            return 0;
        } else if (options.arm == "audit") {
            // Predeclared sensitivity audit (frozen before running; no outcome-based
            // choice): primary config plus disjoint split seeds, support-rule variants
            // and a 5% deterministic observation drop. Primary = seedSalt 0, >=2 distinct
            // views, no drop.
            struct Cfg { std::uint64_t seed; int sup; bool byView; std::size_t drop; const char* tag; };
            const Cfg cfgs[] = {
                {0, 2, true, 0, "primary-2view"},
                {0x9E3779B97F4A7C15ull, 2, true, 0, "seed1-2view"},
                {0xC2B2AE3D27D4EB4Full, 2, true, 0, "seed2-2view"},
                {0, 2, false, 0, "primary-2obs"},
                {0, 3, true, 0, "primary-3view"},
                {0, 2, true, 20, "primary-drop5pct"},
            };
            for (const Cfg& c : cfgs) {
                GuardParams params;
                params.seedSalt = c.seed;
                params.minSupport = c.sup;
                params.supportByView = c.byView;
                params.dropEvery = c.drop;
                const AuditOutcome g = runGuardAudit(images, points, observations, params);
                printAuditJson(std::string(options.model.string()) + "|" + c.tag, params, g);
            }
            return 0;
        } else {
            throw std::invalid_argument("unknown arm " + options.arm);
        }

        const sfm::BaResult before = sfm::reprojectionStats(images, points, observations);
        const sfm::BaResult fit = sfm::bundleAdjust(images, points, observations, ba);
        const sfm::BaResult after = sfm::reprojectionStats(images, points, observations);
        if (!fit.ok) {
            std::cerr << "arm " << options.arm << " rejected: " << fit.rejection << '\n';
            return 2;
        }
        writeModel(images, points, options.out);

        std::cout << "{\"arm\":\"" << options.arm << "\",\"model\":\"" << options.model.string()
                  << "\",\"out\":\"" << options.out.string() << "\",\"images\":" << images.size()
                  << ",\"points\":" << points.size()
                  << ",\"observations\":" << observations.size()
                  << ",\"ba_iterations\":" << fit.iterations
                  << ",\"initial_cost\":" << fit.initialCost
                  << ",\"final_cost\":" << fit.finalCost
                  << ",\"reproj_mean_before\":" << before.meanReprojectionError
                  << ",\"reproj_mean_after\":" << after.meanReprojectionError
                  << ",\"reproj_median_after\":" << after.medianReprojectionError;
        std::cout << ",\"cameras\":[";
        for (std::size_t i = 0; i < images.size(); ++i) {
            const Intrinsics& k = images[i].camera.intrinsics;
            if (i != 0) {
                std::cout << ',';
            }
            std::cout << "{\"id\":" << images[i].id << ",\"fx\":" << k.fx << ",\"cx\":" << k.cx
                      << ",\"cy\":" << k.cy << ",\"k1\":" << k.k1 << ",\"k2\":" << k.k2 << '}';
        }
        std::cout << "]}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "dense_calib_ablation failed: " << error.what() << '\n';
        return 1;
    }
}
