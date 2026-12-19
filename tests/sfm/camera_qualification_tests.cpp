#include "sfm/camera_qualification.h"

#include "geometry/camera.h"
#include "geometry/math.h"
#include "geometry/se3.h"
#include "sfm/two_view.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

bool require(bool condition, const std::string& name, int& failures)
{
    if (!condition) {
        std::cerr << "FAIL " << name << '\n';
        ++failures;
    } else {
        std::cout << "ok " << name << '\n';
    }
    return condition;
}

arcmesh::Intrinsics pinhole()
{
    arcmesh::Intrinsics intrinsics;
    intrinsics.model = arcmesh::CameraModel::pinhole;
    intrinsics.fx = 800.0;
    intrinsics.fy = 800.0;
    intrinsics.cx = 500.0;
    intrinsics.cy = 500.0;
    return intrinsics;
}

arcmesh::Rigid3 lookAt(const arcmesh::Vec3& center, const arcmesh::Vec3& target)
{
    using namespace arcmesh;
    const Vec3 forward = normalized(target - center);
    Vec3 up{0.0, 1.0, 0.0};
    if (std::fabs(dot(forward, up)) > 0.95) {
        up = {1.0, 0.0, 0.0};
    }
    const Vec3 right = normalized(cross(up, forward));
    const Vec3 down = cross(forward, right);
    Rigid3 pose;
    pose.rotation.at(0, 0) = right.x;
    pose.rotation.at(0, 1) = right.y;
    pose.rotation.at(0, 2) = right.z;
    pose.rotation.at(1, 0) = down.x;
    pose.rotation.at(1, 1) = down.y;
    pose.rotation.at(1, 2) = down.z;
    pose.rotation.at(2, 0) = forward.x;
    pose.rotation.at(2, 1) = forward.y;
    pose.rotation.at(2, 2) = forward.z;
    pose.translation = -(pose.rotation * center);
    return pose;
}

struct Scene {
    arcmesh::sfm::QualificationModel model;
    std::vector<arcmesh::Vec3> points;
};

std::vector<arcmesh::Vec3> spherePoints(int count)
{
    std::vector<arcmesh::Vec3> points;
    points.reserve(static_cast<std::size_t>(count));
    const double golden = kPi * (1.0 + std::sqrt(5.0));
    for (int index = 0; index < count; ++index) {
        const double z = 1.0 - 2.0 * (static_cast<double>(index) + 0.5) /
                                   static_cast<double>(count);
        const double radius = std::sqrt(std::max(0.0, 1.0 - z * z));
        const double theta = golden * static_cast<double>(index);
        points.push_back({0.36 * radius * std::cos(theta),
                          0.36 * radius * std::sin(theta), 0.36 * z});
    }
    return points;
}

Scene makeScene(int cameraCount = 8, int pointCount = 24)
{
    using namespace arcmesh;
    using namespace arcmesh::sfm;
    Scene scene;
    scene.points = spherePoints(pointCount);
    const double diameter = 1.5;
    std::vector<Vec3> centers;
    for (int index = 0; index < cameraCount; ++index) {
        const double angle = 2.0 * kPi * static_cast<double>(index) /
                             static_cast<double>(cameraCount);
        centers.push_back({0.75 * std::cos(angle), 0.75 * std::sin(angle),
                           0.12 * std::sin(2.0 * angle)});
    }
    scene.model.cameras.resize(static_cast<std::size_t>(cameraCount));
    for (int index = 0; index < cameraCount; ++index) {
        QualificationCamera& camera = scene.model.cameras[static_cast<std::size_t>(index)];
        camera.name = "camera-" + std::to_string(index);
        camera.camera.id = static_cast<std::uint64_t>(index + 1);
        camera.camera.width = 1000;
        camera.camera.height = 1000;
        camera.camera.intrinsics = pinhole();
        camera.camera.worldToCamera = lookAt(centers[static_cast<std::size_t>(index)],
                                             {0.0, 0.0, 0.0});
        camera.registered = true;
    }
    scene.model.tracks.resize(scene.points.size());
    for (std::size_t pointIndex = 0; pointIndex < scene.points.size(); ++pointIndex) {
        QualificationTrack& track = scene.model.tracks[pointIndex];
        track.position = scene.points[pointIndex];
        track.hasPosition = true;
        for (int cameraIndex = 0; cameraIndex < cameraCount; ++cameraIndex) {
            const ProjectedPoint projected = project(
                scene.model.cameras[static_cast<std::size_t>(cameraIndex)].camera,
                scene.points[pointIndex]);
            if (projected.valid) {
                track.observations.push_back(
                    {static_cast<std::size_t>(cameraIndex),
                     {projected.u, projected.v}});
            }
        }
    }
    (void)diameter;
    return scene;
}

// Six clusters of four near-duplicate cameras. Within a cluster the view directions differ
// by only 0.24 degrees and the centres by 0.002 of the scene diameter; between clusters the
// separation is 60 degrees. A plain leave-one-camera-out fold must abstain, while a grouped
// fold can hold out the whole cluster and train on the other twenty cameras.
Scene makeClusteredScene()
{
    using namespace arcmesh;
    using namespace arcmesh::sfm;
    Scene scene;
    scene.points = spherePoints(24);
    constexpr int clusterCount = 6;
    constexpr int perCluster = 4;
    constexpr int cameraCount = clusterCount * perCluster;
    scene.model.cameras.resize(static_cast<std::size_t>(cameraCount));
    for (int cluster = 0; cluster < clusterCount; ++cluster) {
        const double baseAngle = 2.0 * kPi * static_cast<double>(cluster) /
                                 static_cast<double>(clusterCount);
        for (int member = 0; member < perCluster; ++member) {
            const double offsetDegrees =
                (static_cast<double>(member) - 1.5) * 0.08;
            const double angle = baseAngle + offsetDegrees * kPi / 180.0;
            const Vec3 center{0.75 * std::cos(angle), 0.75 * std::sin(angle),
                              0.12 * std::sin(2.0 * angle)};
            const int index = cluster * perCluster + member;
            QualificationCamera& camera =
                scene.model.cameras[static_cast<std::size_t>(index)];
            camera.name = "cluster-" + std::to_string(cluster) + "-member-" +
                          std::to_string(member);
            camera.camera.id = static_cast<std::uint64_t>(index + 1);
            camera.camera.width = 1000;
            camera.camera.height = 1000;
            camera.camera.intrinsics = pinhole();
            camera.camera.worldToCamera = lookAt(center, {0.0, 0.0, 0.0});
            camera.registered = true;
        }
    }
    scene.model.tracks.resize(scene.points.size());
    for (std::size_t pointIndex = 0; pointIndex < scene.points.size(); ++pointIndex) {
        QualificationTrack& track = scene.model.tracks[pointIndex];
        track.position = scene.points[pointIndex];
        track.hasPosition = true;
        for (int cameraIndex = 0; cameraIndex < cameraCount; ++cameraIndex) {
            const ProjectedPoint projected = project(
                scene.model.cameras[static_cast<std::size_t>(cameraIndex)].camera,
                scene.points[pointIndex]);
            if (projected.valid) {
                track.observations.push_back(
                    {static_cast<std::size_t>(cameraIndex),
                     {projected.u, projected.v}});
            }
        }
    }
    return scene;
}

// Planar fronto-parallel structure viewed by cameras on a small arc around the model. The
// best-pair baseline ratio is approximately 2 sin(arc/2), so the caller controls whether the
// model is below the frozen 0.02 floor, just above it, or comfortably triangulable.
Scene makeArcScene(double arcDegrees, int cameraCount, int pointCount)
{
    using namespace arcmesh;
    using namespace arcmesh::sfm;
    Scene scene;
    const int columns = 6;
    for (int index = 0; index < pointCount; ++index) {
        const int row = index / columns;
        const int column = index % columns;
        const double rows = std::max(1, (pointCount + columns - 1) / columns);
        scene.points.push_back(
            {-0.20 + 0.40 * static_cast<double>(column) / static_cast<double>(columns - 1),
             -0.20 + 0.40 * static_cast<double>(row) / static_cast<double>(rows - 1),
             0.12 * std::sin(1.7 * static_cast<double>(index) + 0.4)});
    }
    scene.model.cameras.resize(static_cast<std::size_t>(cameraCount));
    for (int index = 0; index < cameraCount; ++index) {
        const double fraction =
            cameraCount > 1 ? static_cast<double>(index) /
                                  static_cast<double>(cameraCount - 1)
                            : 0.5;
        const double angle = (fraction - 0.5) * arcDegrees * kPi / 180.0;
        const Vec3 center{std::sin(angle), 0.0, std::cos(angle)};
        QualificationCamera& camera =
            scene.model.cameras[static_cast<std::size_t>(index)];
        camera.name = "arc-camera-" + std::to_string(index);
        camera.camera.id = static_cast<std::uint64_t>(index + 1);
        camera.camera.width = 1000;
        camera.camera.height = 1000;
        camera.camera.intrinsics = pinhole();
        camera.camera.worldToCamera = lookAt(center, {0.0, 0.0, 0.0});
        camera.registered = true;
    }
    scene.model.tracks.resize(scene.points.size());
    for (std::size_t pointIndex = 0; pointIndex < scene.points.size(); ++pointIndex) {
        QualificationTrack& track = scene.model.tracks[pointIndex];
        track.position = scene.points[pointIndex];
        track.hasPosition = true;
        for (int cameraIndex = 0; cameraIndex < cameraCount; ++cameraIndex) {
            const ProjectedPoint projected = project(
                scene.model.cameras[static_cast<std::size_t>(cameraIndex)].camera,
                scene.points[pointIndex]);
            if (projected.valid) {
                track.observations.push_back(
                    {static_cast<std::size_t>(cameraIndex),
                     {projected.u, projected.v}});
            }
        }
    }
    return scene;
}

// A fixed camera centre with a pure yaw: every point is seen from exactly the same position,
// so no pair has a triangulable baseline even though the intrinsics and observations are
// clean.
Scene makePureRotationScene(int cameraCount, int pointCount)
{
    using namespace arcmesh;
    using namespace arcmesh::sfm;
    Scene scene = makeArcScene(0.0, cameraCount, pointCount);
    const Rigid3 base = scene.model.cameras.front().camera.worldToCamera;
    for (std::size_t index = 0; index < scene.model.cameras.size(); ++index) {
        const double fraction = static_cast<double>(index) /
                                static_cast<double>(scene.model.cameras.size());
        const double yaw = (fraction - 0.5) * 20.0 * kPi / 180.0;
        Rigid3 pose = base;
        pose.rotation = so3Exp({0.0, yaw, 0.0}) * base.rotation;
        pose.translation = -(pose.rotation * Vec3{0.0, 0.0, 1.0});
        scene.model.cameras[index].camera.worldToCamera = pose;
    }
    for (std::size_t pointIndex = 0; pointIndex < scene.points.size(); ++pointIndex) {
        QualificationTrack& track = scene.model.tracks[pointIndex];
        track.observations.clear();
        for (std::size_t cameraIndex = 0; cameraIndex < scene.model.cameras.size();
             ++cameraIndex) {
            const ProjectedPoint projected =
                project(scene.model.cameras[cameraIndex].camera, scene.points[pointIndex]);
            if (projected.valid) {
                track.observations.push_back({cameraIndex, {projected.u, projected.v}});
            }
        }
    }
    return scene;
}

// A deliberately bogus pure-rotation-like model: all camera centres sit in a small cluster
// (so the robust camera-to-depth ratio is below 0.02), but half the model points are shallow
// enough that their per-track best-pair ratio exceeds 0.02. This is the shape the first
// W23 negative took, and it proves the per-track statistic alone is not sufficient.
Scene makeBogusShallowStructureScene()
{
    using namespace arcmesh;
    using namespace arcmesh::sfm;
    Scene scene;
    for (int layer = 0; layer < 2; ++layer) {
        const double z = layer == 0 ? -14.0 : -59.0;
        for (int row = 0; row < 10; ++row) {
            for (int column = 0; column < 10; ++column) {
                scene.points.push_back(
                    {-0.5 + 1.0 * static_cast<double>(column) / 9.0,
                     -0.5 + 1.0 * static_cast<double>(row) / 9.0, z});
            }
        }
    }
    constexpr int cameraCount = 24;
    scene.model.cameras.resize(cameraCount);
    for (int index = 0; index < cameraCount; ++index) {
        const double angle = 2.0 * kPi * static_cast<double>(index) /
                             static_cast<double>(cameraCount);
        const Vec3 center{0.268 * std::cos(angle), 0.268 * std::sin(angle), 1.0};
        QualificationCamera& camera = scene.model.cameras[static_cast<std::size_t>(index)];
        camera.name = "bogus-camera-" + std::to_string(index);
        camera.camera.id = static_cast<std::uint64_t>(index + 1);
        camera.camera.width = 1000;
        camera.camera.height = 1000;
        camera.camera.intrinsics = pinhole();
        camera.camera.worldToCamera = lookAt(center, {0.0, 0.0, 0.0});
        camera.registered = true;
    }
    scene.model.tracks.resize(scene.points.size());
    for (std::size_t pointIndex = 0; pointIndex < scene.points.size(); ++pointIndex) {
        QualificationTrack& track = scene.model.tracks[pointIndex];
        track.position = scene.points[pointIndex];
        track.hasPosition = true;
        for (std::size_t cameraIndex = 0; cameraIndex < scene.model.cameras.size();
             ++cameraIndex) {
            const ProjectedPoint projected =
                project(scene.model.cameras[cameraIndex].camera, scene.points[pointIndex]);
            if (projected.valid) {
                track.observations.push_back({cameraIndex, {projected.u, projected.v}});
            }
        }
    }
    return scene;
}

// Corrupt one camera pose, then re-triangulate every point from that camera and camera 0
// using the ORIGINAL 2D observations. The corrupted camera's in-sample reprojection stays
// small, while the other views see a shifted structure.
Scene makeCorruptedScene()
{
    using namespace arcmesh;
    using namespace arcmesh::sfm;
    Scene scene = makeScene();
    const std::size_t corruptedCamera = 3;
    const Rigid3 truePose =
        scene.model.cameras[corruptedCamera].camera.worldToCamera;
    Rigid3 corruptedPose = truePose;
    corruptedPose.rotation =
        so3Exp({0.0, 2.0 * kPi / 180.0, 0.0}) * truePose.rotation;
    corruptedPose.translation = truePose.translation + Vec3{0.02, 0.0, 0.0};
    scene.model.cameras[corruptedCamera].camera.worldToCamera = corruptedPose;

    const std::size_t anchor = 0;
    for (std::size_t pointIndex = 0; pointIndex < scene.points.size(); ++pointIndex) {
        const QualificationObservation* corruptedObservation = nullptr;
        const QualificationObservation* anchorObservation = nullptr;
        for (const QualificationObservation& observation :
             scene.model.tracks[pointIndex].observations) {
            if (observation.imageIndex == corruptedCamera) {
                corruptedObservation = &observation;
            } else if (observation.imageIndex == anchor) {
                anchorObservation = &observation;
            }
        }
        if (corruptedObservation == nullptr || anchorObservation == nullptr) {
            continue;
        }
        Vec3 world;
        if (triangulatePoint(
                scene.model.cameras[anchor].camera.intrinsics,
                scene.model.cameras[anchor].camera.worldToCamera,
                scene.model.cameras[corruptedCamera].camera.intrinsics,
                scene.model.cameras[corruptedCamera].camera.worldToCamera,
                anchorObservation->pixel, corruptedObservation->pixel, world)) {
            scene.points[pointIndex] = world;
            // Keep the corrupted camera locally self-consistent: its own observations are
            // re-projected from the shifted structure under the corrupted pose. The other
            // cameras keep their untouched observations, so the held-out check sees the
            // disagreement without the corrupted camera exposing it in its own in-sample
            // error.
            const ProjectedPoint local = project(
                scene.model.cameras[corruptedCamera].camera, world);
            if (local.valid) {
                for (QualificationObservation& observation :
                     scene.model.tracks[pointIndex].observations) {
                    if (observation.imageIndex == corruptedCamera) {
                        observation.pixel = {local.u, local.v};
                    }
                }
            }
        }
    }
    return scene;
}

double meanInSampleError(const Scene& scene, std::size_t cameraIndex)
{
    using namespace arcmesh;
    double sum = 0.0;
    std::size_t count = 0;
    for (std::size_t pointIndex = 0; pointIndex < scene.points.size(); ++pointIndex) {
        const arcmesh::sfm::QualificationTrack& track = scene.model.tracks[pointIndex];
        for (const arcmesh::sfm::QualificationObservation& observation :
             track.observations) {
            if (observation.imageIndex != cameraIndex) {
                continue;
            }
            const ProjectedPoint projected = project(
                scene.model.cameras[cameraIndex].camera, scene.points[pointIndex]);
            if (!projected.valid) {
                sum += 4.0;
            } else {
                sum += std::min(4.0, std::hypot(projected.u - observation.pixel.x,
                                               projected.v - observation.pixel.y));
            }
            ++count;
        }
    }
    return count > 0 ? sum / static_cast<double>(count) : 4.0;
}

void rebuildObservations(Scene& scene)
{
    for (std::size_t pointIndex = 0; pointIndex < scene.points.size(); ++pointIndex) {
        arcmesh::sfm::QualificationTrack& track = scene.model.tracks[pointIndex];
        track.observations.clear();
        for (std::size_t cameraIndex = 0; cameraIndex < scene.model.cameras.size();
             ++cameraIndex) {
            const arcmesh::ProjectedPoint projected = arcmesh::project(
                scene.model.cameras[cameraIndex].camera, scene.points[pointIndex]);
            if (projected.valid) {
                track.observations.push_back(
                    {cameraIndex, {projected.u, projected.v}});
            }
        }
    }
}

} // namespace

int main()
{
    using arcmesh::sfm::CameraQualificationOptions;
    using arcmesh::sfm::CameraQualificationReport;
    using arcmesh::sfm::compareCameraModels;
    using arcmesh::sfm::evaluateModelBaseline;
    using arcmesh::sfm::qualifyCameraModel;
    int failures = 0;
    CameraQualificationOptions options;
    options.maximumFolds = 8;
    options.minimumTracksPerFold = 8;
    options.minimumScorableTracksPerFold = 8;
    options.maximumMissingFraction = 0.5;
    options.minimumMedianTriangulationAngleDeg = 0.5;
    options.minimumHeldOutCenterSeparationRel = 0.001;
    options.minimumHeldOutDirectionSeparationDeg = 0.1;
    options.minimumPointSpreadRatio = 0.01;
    options.requirePoseRefit = true;
    options.maximumPosePoints = 128;
    options.poseRansacIterations = 100;
    options.poseMinimumInliers = 8;
    options.minimumPoseInlierFraction = 0.5;
    options.minimumFoldCoverage = 0.5;
    options.maximumProjectionMedianPx = 1.0;
    options.maximumProjectionP90Px = 2.0;
    options.maximumPoseRotationMedianDeg = 0.5;
    options.maximumPoseRotationP90Deg = 1.0;
    options.maximumPoseCenterMedianRel = 0.005;
    options.maximumPoseCenterP90Rel = 0.01;

    const auto started = std::chrono::steady_clock::now();
    Scene good = makeScene();
    const CameraQualificationReport goodReport = qualifyCameraModel(good.model, options);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::cout << "qualification seconds " << seconds << '\n';
    require(goodReport.enabled && !goodReport.abstain,
            "well-conditioned synthetic model is scorable", failures);
    require(goodReport.pass, "well-conditioned synthetic model passes", failures);
    require(goodReport.scoredFolds >= 4, "well-conditioned model scores multiple folds",
            failures);

    const auto goodBaseline = evaluateModelBaseline(good.model);
    std::cout << "good baseline ratio " << goodBaseline.medianMaxBaselineRatio
              << ", parallax " << goodBaseline.medianMaxParallaxDeg << " deg, coverage "
              << goodBaseline.coverage << '\n';
    require(goodBaseline.pass && goodBaseline.coverage >= 0.5,
            "adequately triangulated model passes model baseline admission", failures);

    // The frozen per-pair floor is 0.02. An arc of 0.8 degrees has a best-pair ratio of
    // about 0.014 and must fail; 1.5 degrees is about 0.026 and must remain admissible.
    Scene belowFloor = makeArcScene(0.8, 24, 24);
    const auto belowFloorBaseline = evaluateModelBaseline(belowFloor.model);
    std::cout << "below-floor baseline ratio " << belowFloorBaseline.medianMaxBaselineRatio
              << ", camera-to-depth " << belowFloorBaseline.cameraToDepthRatio
              << ", coverage " << belowFloorBaseline.coverage << '\n';
    require(!belowFloorBaseline.pass,
            "low-baseline model below the frozen ratio floor fails admission", failures);

    Scene nearBoundary = makeArcScene(1.5, 24, 24);
    const auto nearBoundaryBaseline = evaluateModelBaseline(nearBoundary.model);
    std::cout << "near-boundary baseline ratio "
              << nearBoundaryBaseline.medianMaxBaselineRatio << ", camera-to-depth "
              << nearBoundaryBaseline.cameraToDepthRatio << ", parallax "
              << nearBoundaryBaseline.medianMaxParallaxDeg << " deg, coverage "
              << nearBoundaryBaseline.coverage << ", translation pairs "
              << nearBoundaryBaseline.translationPairs << "/"
              << nearBoundaryBaseline.pairsEvaluated << ", planarity "
              << nearBoundaryBaseline.structurePlanarityRatio << '\n';
    require(nearBoundaryBaseline.pass &&
                nearBoundaryBaseline.translationParallaxPass &&
                nearBoundaryBaseline.lowBaselinePlanarityPass,
            "legitimately small but above-floor baseline remains admissible", failures);

    Scene ampleBaseline = makeArcScene(20.0, 8, 24);
    const auto ampleBaselineReport = evaluateModelBaseline(ampleBaseline.model);
    require(ampleBaselineReport.pass,
            "comfortably triangulated model passes model baseline admission", failures);

    Scene rotation = makePureRotationScene(8, 24);
    const auto rotationBaseline = evaluateModelBaseline(rotation.model);
    std::cout << "pure-rotation baseline ratio " << rotationBaseline.medianMaxBaselineRatio
              << ", eligible " << rotationBaseline.eligibleTracks << ", translation pairs "
              << rotationBaseline.translationPairs << "/"
              << rotationBaseline.pairsEvaluated << ", abstain "
              << (rotationBaseline.abstain ? 1 : 0) << '\n';
    require(!rotationBaseline.pass && !rotationBaseline.translationParallaxPass,
            "pure-rotation model abstains or fails model baseline admission", failures);

    // A tiny nonzero centre jitter gives a nonzero global centre spread (so the old
    // one-off spread test is not exactly zero) while every observing pair is still far
    // below the frozen per-pair floor. The model-level check must still refuse it.
    Scene jitteredRotation = makePureRotationScene(8, 24);
    for (std::size_t index = 0; index < jitteredRotation.model.cameras.size(); ++index) {
        arcmesh::Rigid3& pose = jitteredRotation.model.cameras[index].camera.worldToCamera;
        const arcmesh::Vec3 center{1.0e-4 * static_cast<double>(index), 0.0, 1.0};
        pose.translation = -(pose.rotation * center);
    }
    const auto jitteredBaseline = evaluateModelBaseline(jitteredRotation.model);
    std::cout << "jittered rotation baseline ratio " << jitteredBaseline.medianMaxBaselineRatio
              << ", coverage " << jitteredBaseline.coverage << '\n';
    require(!jitteredBaseline.pass,
            "nonzero-noise pure-rotation model still fails model baseline admission",
            failures);

    // The per-track best-pair median can be pushed above 0.02 by shallow points while the
    // global robust camera-to-depth ratio stays below it. The model-level admission must
    // still refuse this shape; otherwise a bogus pure-rotation structure can publish.
    Scene bogus = makeBogusShallowStructureScene();
    const auto bogusBaseline = evaluateModelBaseline(bogus.model);
    std::cout << "bogus shallow structure: per-track median "
              << bogusBaseline.medianMaxBaselineRatio << ", camera-to-depth "
              << bogusBaseline.cameraToDepthRatio << ", coverage "
              << bogusBaseline.coverage << ", median parallax "
              << bogusBaseline.medianMaxParallaxDeg << '\n';
    require(bogusBaseline.medianMaxBaselineRatio >= 0.02 &&
                bogusBaseline.coverage >= 0.5 &&
                bogusBaseline.medianMaxParallaxDeg >= 1.0,
            "bogus shallow structure can satisfy the per-track statistic alone", failures);
    require(!bogusBaseline.pass && !bogusBaseline.cameraToDepthPass,
            "model-level camera-to-depth ratio rejects the bogus shallow structure",
            failures);

    CameraQualificationOptions guardedOptions = options;
    guardedOptions.requireBaselineAdmission = true;
    const CameraQualificationReport guardedGood =
        qualifyCameraModel(good.model, guardedOptions);
    require(guardedGood.baselineRequired && guardedGood.baseline.pass && guardedGood.pass,
            "guard enables baseline admission and still passes an adequate model", failures);
    const CameraQualificationReport guardedRotation =
        qualifyCameraModel(rotation.model, guardedOptions);
    require(guardedRotation.baselineRequired && !guardedRotation.baseline.pass &&
                !guardedRotation.pass,
            "guard fails a pure-rotation model through baseline admission", failures);

    Scene corrupted = makeCorruptedScene();
    const double corruptedInSample = meanInSampleError(corrupted, 3);
    std::cout << "corrupted camera in-sample mean px " << corruptedInSample << '\n';
    require(corruptedInSample < 1.0,
            "corrupted camera hides behind low in-sample error", failures);
    const CameraQualificationReport corruptedReport =
        qualifyCameraModel(corrupted.model, options);
    require(!corruptedReport.pass, "whole-camera check rejects the corrupted model",
            failures);
    bool corruptedFoldFound = false;
    for (const auto& fold : corruptedReport.foldResults) {
        if (fold.heldOutCamera == 3) {
            corruptedFoldFound = true;
            require(!fold.scored || fold.poseRotationErrorDeg > 0.5 ||
                        fold.projectionMedianPx > 1.0,
                    "corrupted held-out camera is detected by prediction", failures);
        }
    }
    require(corruptedFoldFound, "corrupted camera fold is present", failures);

    const auto accepted = compareCameraModels(corrupted.model, good.model, options);
    require(accepted.candidateAccepted,
            "paired check admits the correct alternative over the corrupted model",
            failures);
    const auto blocked = compareCameraModels(good.model, corrupted.model, options);
    require(!blocked.candidateAccepted,
            "paired check blocks the corrupted candidate against the correct baseline",
            failures);

    Scene weak = makeScene(3, 4);
    const CameraQualificationReport weakReport = qualifyCameraModel(weak.model, options);
    require(weakReport.abstain, "weak/ambiguous model abstains", failures);

    Scene missing = makeScene();
    for (auto& track : missing.model.tracks) {
        std::vector<arcmesh::sfm::QualificationObservation> kept;
        for (const auto& observation : track.observations) {
            if (observation.imageIndex == 3 && kept.size() >= 2) {
                continue;
            }
            kept.push_back(observation);
        }
        track.observations = std::move(kept);
    }
    const CameraQualificationReport missingReport =
        qualifyCameraModel(missing.model, options);
    bool missingAbstained = false;
    for (const auto& fold : missingReport.foldResults) {
        if (fold.heldOutCamera == 3 && fold.abstained) {
            missingAbstained = true;
        }
    }
    require(missingAbstained || missingReport.abstain,
            "missing training views/tracks are charged and abstain", failures);

    Scene correlated = makeScene();
    correlated.model.cameras[7].camera.worldToCamera =
        correlated.model.cameras[6].camera.worldToCamera;
    const CameraQualificationReport correlatedReport =
        qualifyCameraModel(correlated.model, options);
    bool correlatedAbstained = false;
    for (const auto& fold : correlatedReport.foldResults) {
        if (fold.heldOutCamera == 7 && fold.abstained) {
            correlatedAbstained = true;
        }
    }
    require(correlatedAbstained, "correlated held-out camera abstains", failures);

    Scene collinear = makeScene();
    for (std::size_t index = 0; index < collinear.points.size(); ++index) {
        const double fraction = static_cast<double>(index) /
                                static_cast<double>(collinear.points.size() - 1);
        collinear.points[index] = {-0.3 + 0.6 * fraction, 0.0, 0.0};
    }
    rebuildObservations(collinear);
    const CameraQualificationReport collinearReport =
        qualifyCameraModel(collinear.model, options);
    require(collinearReport.abstain,
            "ill-conditioned collinear structure abstains", failures);

    // Grouped near-duplicate folds: a plain leave-one-camera-out fold must abstain
    // because each cluster still has three near-duplicates in training. The grouped
    // check holds out the whole cluster, buffers the correlated cameras and scores the
    // fold against the other clusters.
    Scene clustered = makeClusteredScene();
    const CameraQualificationReport plainClustered =
        qualifyCameraModel(clustered.model, options);
    require(plainClustered.abstain || plainClustered.scoredFolds == 0,
            "plain leave-one-out abstains on clustered near-duplicate views", failures);

    CameraQualificationOptions groupedOptions = options;
    groupedOptions.groupedFolds = true;
    groupedOptions.maximumFolds = 64;
    groupedOptions.minimumScoredGroups = 3;
    groupedOptions.minimumGroupCoverage = 0.5;
    groupedOptions.groupCenterSeparationRel = 0.005;
    groupedOptions.groupDirectionSeparationDeg = 0.5;
    groupedOptions.minimumTrainingCamerasPerGroup = 3;
    groupedOptions.poseLocalOptimization = true;
    groupedOptions.poseDiagnosePlainRefit = true;
    groupedOptions.poseRefitCostImprovementPx = 0.15;
    groupedOptions.poseRefitCostImprovementFraction = 0.10;
    groupedOptions.maximumAmbiguousPoseFraction = 0.25;
    const CameraQualificationReport groupedClustered =
        qualifyCameraModel(clustered.model, groupedOptions);
    std::cout << "grouped clustered: groups " << groupedClustered.groups
              << ", scored " << groupedClustered.scoredGroups << ", cameras "
              << groupedClustered.scoredCameras << ", coverage "
              << groupedClustered.coverage << ", decision "
              << groupedClustered.decision << '\n';
    require(groupedClustered.groups == 6,
            "clustered scene builds six near-duplicate groups", failures);
    require(groupedClustered.scoredGroups >= 3 &&
                groupedClustered.scoredCameras == 24,
            "grouped folds score every near-duplicate cluster", failures);
    require(groupedClustered.coverage >= 1.0 - 1e-12,
            "grouped folds cover every registered camera", failures);
    require(groupedClustered.pass,
            "grouped folds pass a clean clustered positive", failures);
    bool groupedShapeChecked = false;
    bool groupedPlainDiagnostic = false;
    for (const auto& fold : groupedClustered.foldResults) {
        if (fold.grouped && fold.scored && fold.memberNames.size() == 4) {
            groupedShapeChecked = true;
            // Each group is a whole cluster, so there is no near-duplicate left
            // outside the held-out set to buffer; training is the other 20 cameras.
            require(fold.trainingCameras == 20 && fold.bufferedCameras == 0,
                    "whole-cluster holdout leaves no correlated training camera",
                    failures);
            require(fold.minimumTrainingDirectionSeparationDeg + 1e-9 >=
                        groupedOptions.groupDirectionSeparationDeg &&
                        fold.minimumTrainingCenterSeparationRel + 1e-9 >=
                            groupedOptions.groupCenterSeparationRel,
                    "group training is outside both correlation radii", failures);
            require(fold.cameraResults.size() == 4,
                    "group fold reports one result per held-out camera", failures);
            for (const auto& camera : fold.cameraResults) {
                if (camera.plainPoseScored && camera.poseScored) {
                    groupedPlainDiagnostic = true;
                }
            }
        }
    }
    require(groupedShapeChecked,
            "grouped fold exposes members, training and buffer counts", failures);
    require(groupedPlainDiagnostic,
            "grouped fold exposes the plain re-fit diagnostic beside the robust pose",
            failures);

    Scene groupedCorrupted = makeCorruptedScene();
    const CameraQualificationReport groupedCorruptedReport =
        qualifyCameraModel(groupedCorrupted.model, groupedOptions);
    require(!groupedCorruptedReport.pass,
            "grouped robust guard still rejects a corrupted camera", failures);
    require(groupedCorruptedReport.failingFolds > 0,
            "corrupted camera produces a cost-supported failing fold", failures);

    const CameraQualificationReport groupedRepeat =
        qualifyCameraModel(clustered.model, groupedOptions);
    require(groupedRepeat.decision == groupedClustered.decision &&
                groupedRepeat.scoredGroups == groupedClustered.scoredGroups &&
                std::fabs(groupedRepeat.projectionMedianPx -
                          groupedClustered.projectionMedianPx) < 1e-15,
            "grouped qualification is deterministic", failures);

    const CameraQualificationReport repeat = qualifyCameraModel(good.model, options);
    require(repeat.decision == goodReport.decision &&
                repeat.scoredFolds == goodReport.scoredFolds &&
                std::fabs(repeat.projectionMedianPx - goodReport.projectionMedianPx) <
                    1e-15,
            "qualification is deterministic", failures);

    if (failures != 0) {
        std::cerr << failures << " checks failed\n";
        return 1;
    }
    std::cout << "whole-camera qualification: all checks passed\n";
    return 0;
}
