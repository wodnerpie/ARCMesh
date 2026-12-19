#include "sfm/refit_accept.h"

#include "geometry/camera.h"
#include "geometry/se3.h"
#include "sfm/two_view.h"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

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
    intrinsics.fx = 1000.0;
    intrinsics.fy = 1000.0;
    intrinsics.cx = 500.0;
    intrinsics.cy = 500.0;
    return intrinsics;
}

arcmesh::Rigid3 poseAt(double x, double y, double z)
{
    arcmesh::Rigid3 pose;
    pose.rotation = arcmesh::identity3();
    pose.translation = {x, y, z};
    return pose;
}

arcmesh::Rigid3 rotated(double radians)
{
    arcmesh::Rigid3 pose;
    pose.rotation = arcmesh::so3Exp({0.0, radians, 0.0});
    pose.translation = {0.0, 0.0, 0.0};
    return pose;
}

struct Scene {
    arcmesh::sfm::SfmModel model;
    std::vector<arcmesh::sfm::ImageFeatures> features;
    arcmesh::sfm::VerifiedPair baseline;
    arcmesh::sfm::VerifiedPair proposal;
};

// A small calibrated scene with three cameras and tracks visible in all three views.
// The true second-camera pose differs from the model pose when `baselineBias` is nonzero;
// the proposal is always the true relative pose when `proposalBias` is zero.
Scene makeScene(double baselineBiasRadians, double proposalBiasRadians)
{
    using namespace arcmesh;
    using namespace arcmesh::sfm;
    Scene scene;
    const Rigid3 firstPose = poseAt(0.0, 0.0, 0.0);
    const Rigid3 trueSecondPose = rotated(0.0).compose(poseAt(0.4, 0.0, 0.0));
    const Rigid3 trueThirdPose = poseAt(-0.2, 0.3, 0.1);
    const Rigid3 modelSecondPose =
        rotated(baselineBiasRadians).compose(poseAt(0.4, 0.0, 0.0));
    const Rigid3 proposalSecondPose =
        rotated(proposalBiasRadians).compose(poseAt(0.4, 0.0, 0.0));

    for (std::size_t index = 0; index < 3; ++index) {
        SfmImage image;
        image.id = index + 1;
        image.name = "camera-" + std::to_string(index);
        image.camera.id = 1;
        image.camera.width = 1000;
        image.camera.height = 1000;
        image.camera.intrinsics = pinhole();
        image.camera.worldToCamera =
            index == 0 ? firstPose : (index == 1 ? modelSecondPose : trueThirdPose);
        image.registered = true;
        image.registrationSequence = static_cast<int>(index);
        scene.model.images.push_back(image);

        ImageFeatures feature;
        feature.imageId = image.id;
        feature.name = image.name;
        feature.width = image.camera.width;
        feature.height = image.camera.height;
        scene.features.push_back(std::move(feature));
    }

    const Rigid3 trueSecondWorldToCamera = trueSecondPose;
    const std::vector<Rigid3> trueWorldToCamera = {firstPose, trueSecondPose,
                                                   trueThirdPose};
    const std::vector<Vec3> points = {
        {-0.30, -0.20, 2.0}, {-0.10, -0.20, 2.2}, {0.10, -0.20, 2.4},
        {0.30, -0.20, 2.6},  {-0.30, 0.00, 2.1},  {-0.10, 0.00, 2.3},
        {0.10, 0.00, 2.5},   {0.30, 0.00, 2.7},   {-0.20, 0.20, 2.2},
        {0.20, 0.20, 2.6},   {0.0, 0.10, 2.4},
    };
    for (std::size_t pointIndex = 0; pointIndex < points.size(); ++pointIndex) {
        SfmPoint point;
        point.position = points[pointIndex];
        for (std::size_t imageIndex = 0; imageIndex < 3; ++imageIndex) {
            Camera observationCamera = scene.model.images[imageIndex].camera;
            observationCamera.worldToCamera = trueWorldToCamera[imageIndex];
            const ProjectedPoint projected = project(observationCamera, points[pointIndex]);
            if (!projected.valid) {
                continue;
            }
            scene.features[imageIndex].keypoints.push_back({projected.u, projected.v});
            point.observations.push_back(
                {scene.model.images[imageIndex].id,
                 static_cast<std::uint32_t>(scene.features[imageIndex].keypoints.size() - 1)});
        }
        if (point.observations.size() == 3) {
            scene.model.points.push_back(std::move(point));
        } else {
            scene.features[0].keypoints.pop_back();
            scene.features[1].keypoints.pop_back();
            scene.features[2].keypoints.pop_back();
        }
    }

    scene.baseline.first = 0;
    scene.baseline.second = 1;
    scene.baseline.worldToCameraSecond = modelSecondPose.compose(firstPose.inverse());
    scene.baseline.inlierCount = 30;
    scene.baseline.meanSampsonError = 0.3;
    scene.proposal.first = 0;
    scene.proposal.second = 1;
    scene.proposal.worldToCameraSecond =
        proposalSecondPose.compose(firstPose.inverse());
    scene.proposal.inlierCount = 30;
    scene.proposal.meanSampsonError = 0.3;
    (void)trueSecondWorldToCamera;
    return scene;
}

std::vector<arcmesh::sfm::RefitTrackEvidence> tracks(double baseline, double refit,
                                                     int count)
{
    std::vector<arcmesh::sfm::RefitTrackEvidence> values;
    values.reserve(static_cast<std::size_t>(count));
    for (int index = 0; index < count; ++index) {
        values.push_back({baseline, refit});
    }
    return values;
}

double length(const arcmesh::Vec3& value)
{
    return std::sqrt(value.x * value.x + value.y * value.y + value.z * value.z);
}

} // namespace

int main()
{
    using arcmesh::sfm::RefitModelScore;
    using arcmesh::sfm::RefitMultiViewOptions;
    using arcmesh::sfm::decideRefit;
    using arcmesh::sfm::decideRefitModel;
    using arcmesh::sfm::evaluateRefitTracks;
    int failures = 0;
    const RefitMultiViewOptions options;

    // RED: a refit with more pair support is irrelevant when independent third-view
    // predictions get worse. Pair support is not an input to the decision at all.
    const auto misleading = decideRefit(true, tracks(0.25, 1.20, 12), options);
    require(!misleading.accepted, "misleading higher-support refit is rejected", failures);

    // GREEN: a valid correction can win even when its pair support is lower; the
    // third-view tracks are the admitted evidence.
    const auto correction = decideRefit(true, tracks(1.20, 0.25, 12), options);
    require(correction.accepted, "valid correction is accepted", failures);
    require(correction.evidence.improved == 12,
            "valid correction improves every independent track", failures);

    // Insufficient and conflicting evidence keeps the verified baseline.
    const auto insufficient = decideRefit(true, tracks(1.20, 0.20, 3), options);
    require(!insufficient.accepted, "insufficient third-view evidence is rejected", failures);
    auto mixed = tracks(1.20, 0.20, 10);
    for (int index = 5; index < 10; ++index) {
        mixed[static_cast<std::size_t>(index)] = {0.20, 1.20};
    }
    const auto conflicting = decideRefit(true, mixed, options);
    require(!conflicting.accepted, "conflicting third-view evidence is rejected", failures);
    const auto gateFailure = decideRefit(false, tracks(1.20, 0.20, 12), options);
    require(!gateFailure.accepted, "gate-failing refit is rejected even with good tracks",
            failures);

    const auto deterministicA = decideRefit(true, tracks(1.20, 0.25, 12), options);
    const auto deterministicB = decideRefit(true, tracks(1.20, 0.25, 12), options);
    require(deterministicA.accepted == deterministicB.accepted &&
                deterministicA.evidence.refitMedianPx ==
                    deterministicB.evidence.refitMedianPx,
            "decision is deterministic", failures);

    // Synthetic geometry: the model's second camera is biased, while the proposal is the
    // true relative pose. The third view is never part of either two-view fit.
    Scene validScene = makeScene(0.02, 0.0);
    std::vector<arcmesh::sfm::RefitTrackEvidence> validTracks;
    const auto validSummary = evaluateRefitTracks(
        validScene.model, validScene.baseline, validScene.proposal, validScene.features, options, &validTracks);
    require(validSummary.tracks >= 8, "synthetic valid scene has independent tracks", failures);
    require(validSummary.refitMedianPx < validSummary.baselineMedianPx,
            "synthetic valid proposal lowers third-view median", failures);
    const auto validGeometry =
        decideRefit(true, validTracks, options);
    require(validGeometry.accepted, "synthetic valid proposal is admitted", failures);

    Scene misleadingScene = makeScene(0.0, 0.02);
    std::vector<arcmesh::sfm::RefitTrackEvidence> misleadingTracks;
    const auto misleadingSummary = evaluateRefitTracks(
        misleadingScene.model, misleadingScene.baseline, misleadingScene.proposal, misleadingScene.features, options,
        &misleadingTracks);
    require(misleadingSummary.tracks >= 8,
            "synthetic misleading scene has independent tracks", failures);
    require(misleadingSummary.refitMedianPx > misleadingSummary.baselineMedianPx,
            "synthetic misleading proposal raises third-view median", failures);
    const auto misleadingGeometry =
        decideRefit(true, misleadingTracks, options);
    require(!misleadingGeometry.accepted,
            "synthetic misleading proposal is rejected", failures);

    Scene sameScene = makeScene(0.02, 0.02);
    std::vector<arcmesh::sfm::RefitTrackEvidence> sameTracks;
    const auto sameSummary = evaluateRefitTracks(
        sameScene.model, sameScene.baseline, sameScene.proposal, sameScene.features, options, &sameTracks);
    require(sameSummary.tracks >= 8, "same-pose scene has independent tracks", failures);
    require(std::fabs(sameSummary.refitMedianPx - sameSummary.baselineMedianPx) < 1e-12,
            "proposal equal to the model pose produces identical third-view evidence",
            failures);
    require(!decideRefit(true, sameTracks, options).accepted,
            "same-pose proposal cannot win admission", failures);

    const auto modelRelative =
        validScene.model.images[1].camera.worldToCamera.compose(
            validScene.model.images[0].camera.worldToCamera.inverse());
    arcmesh::sfm::VerifiedPair doubled = validScene.proposal;
    doubled.worldToCameraSecond.translation =
        doubled.worldToCameraSecond.translation * 2.0;
    const arcmesh::sfm::VerifiedPair scaled =
        arcmesh::sfm::scalePairToModel(validScene.model, doubled);
    require(std::fabs(length(scaled.worldToCameraSecond.translation) -
                      length(modelRelative.translation)) < 1e-12,
            "pair proposal is rescaled to the model translation gauge", failures);
    require(std::fabs(scaled.worldToCameraSecond.rotation.at(0, 1) -
                      doubled.worldToCameraSecond.rotation.at(0, 1)) < 1e-15,
            "rescaling preserves the proposal rotation", failures);

    RefitModelScore baselineModel;
    baselineModel.imagesRegistered = 12;
    baselineModel.commonCappedMeanPx = 0.80;
    baselineModel.commonPenalized = 10;
    baselineModel.meanReprojectionPx = 0.50;
    RefitModelScore betterModel = baselineModel;
    betterModel.commonCappedMeanPx = 0.70;
    require(decideRefitModel(baselineModel, betterModel).accepted,
            "whole-model guard accepts a common-score improvement", failures);
    RefitModelScore worseModel = baselineModel;
    worseModel.commonCappedMeanPx = 0.90;
    require(!decideRefitModel(baselineModel, worseModel).accepted,
            "whole-model guard rejects a common-score regression", failures);
    RefitModelScore tieModel = baselineModel;
    require(!decideRefitModel(baselineModel, tieModel).accepted,
            "whole-model guard keeps the baseline on a tie", failures);
    RefitModelScore coverageModel = betterModel;
    coverageModel.imagesRegistered = 13;
    coverageModel.commonCappedMeanPx = 0.85;
    require(!decideRefitModel(baselineModel, coverageModel).accepted,
            "extra coverage cannot hide a common-score regression", failures);
    RefitModelScore failedModel = baselineModel;
    failedModel.failed = true;
    require(!decideRefitModel(baselineModel, failedModel).accepted,
            "failed rebuilt model is rejected", failures);

    if (failures != 0) {
        std::cerr << failures << " checks failed\n";
        return 1;
    }
    std::cout << "multi-view refit acceptance: all checks passed\n";
    return 0;
}
