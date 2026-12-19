#include "sfm/refit_accept.h"

#include "geometry/camera.h"
#include "sfm/two_view.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace arcmesh::sfm {
namespace {

[[nodiscard]] double median(std::vector<double> values)
{
    if (values.empty()) {
        return 0.0;
    }
    const std::size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle),
                     values.end());
    const double upper = values[middle];
    if (values.size() % 2 != 0) {
        return upper;
    }
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle - 1),
                     values.begin() + static_cast<std::ptrdiff_t>(middle));
    return 0.5 * (values[middle - 1] + upper);
}

[[nodiscard]] RefitEvidenceSummary summarizeTracks(
    const std::vector<RefitTrackEvidence>& tracks, const RefitMultiViewOptions& options)
{
    RefitEvidenceSummary summary;
    summary.tracks = static_cast<int>(tracks.size());
    if (tracks.empty()) {
        return summary;
    }
    std::vector<double> baseline;
    std::vector<double> refit;
    baseline.reserve(tracks.size());
    refit.reserve(tracks.size());
    for (const RefitTrackEvidence& track : tracks) {
        const double b = std::min(options.capPx, std::max(0.0, track.baselinePx));
        const double r = std::min(options.capPx, std::max(0.0, track.refitPx));
        baseline.push_back(b);
        refit.push_back(r);
        summary.baselineCappedMeanPx += b;
        summary.refitCappedMeanPx += r;
        if (r + options.worsenTolerancePx < b) {
            ++summary.improved;
        } else if (r > b + options.worsenTolerancePx) {
            ++summary.worsened;
        }
    }
    const double count = static_cast<double>(tracks.size());
    summary.baselineCappedMeanPx /= count;
    summary.refitCappedMeanPx /= count;
    summary.baselineMedianPx = median(std::move(baseline));
    summary.refitMedianPx = median(std::move(refit));
    summary.worsenedFraction = static_cast<double>(summary.worsened) / count;
    return summary;
}

[[nodiscard]] std::string formatPx(double value)
{
    return std::to_string(value);
}

} // namespace

RefitDecision decideRefit(bool pairGatePasses,
                          const std::vector<RefitTrackEvidence>& tracks,
                          const RefitMultiViewOptions& options)
{
    RefitDecision decision;
    decision.evidence = summarizeTracks(tracks, options);
    if (!pairGatePasses) {
        decision.reason = "refit fails the final pair admission gates";
        return decision;
    }
    if (decision.evidence.tracks < options.minimumTracks) {
        decision.reason = "insufficient independent third-view tracks (" +
                          std::to_string(decision.evidence.tracks) + " < " +
                          std::to_string(options.minimumTracks) + ")";
        return decision;
    }
    if (decision.evidence.worsenedFraction > options.maximumWorsenedFraction) {
        decision.reason = "third-view evidence conflicts: " +
                          std::to_string(decision.evidence.worsened) + "/" +
                          std::to_string(decision.evidence.tracks) + " tracks worsen";
        return decision;
    }
    const double improvement =
        decision.evidence.baselineMedianPx - decision.evidence.refitMedianPx;
    if (improvement < options.minimumMedianImprovementPx) {
        decision.reason = "third-view median improvement " + formatPx(improvement) +
                          " px is below the admission limit " +
                          formatPx(options.minimumMedianImprovementPx) + " px";
        return decision;
    }
    const double regression = decision.evidence.refitCappedMeanPx -
                              decision.evidence.baselineCappedMeanPx;
    if (regression > options.maximumCappedMeanRegressionPx) {
        decision.reason = "third-view capped mean regresses by " + formatPx(regression) +
                          " px";
        return decision;
    }
    decision.accepted = true;
    decision.reason = "independent third-view median improves by " + formatPx(improvement) +
                      " px over " + std::to_string(decision.evidence.tracks) +
                      " tracks (improved " + std::to_string(decision.evidence.improved) +
                      ", worsened " + std::to_string(decision.evidence.worsened) + ")";
    return decision;
}

VerifiedPair scalePairToModel(const SfmModel& model, const VerifiedPair& pair)
{
    VerifiedPair scaled = pair;
    if (pair.first >= model.images.size() || pair.second >= model.images.size()) {
        return scaled;
    }
    const SfmImage& firstImage = model.images[pair.first];
    const SfmImage& secondImage = model.images[pair.second];
    if (!firstImage.registered || !secondImage.registered) {
        return scaled;
    }
    const Rigid3 modelRelative =
        secondImage.camera.worldToCamera.compose(firstImage.camera.worldToCamera.inverse());
    const double modelTranslation = norm(modelRelative.translation);
    const double pairTranslation = norm(scaled.worldToCameraSecond.translation);
    if (modelTranslation > 1e-12 && pairTranslation > 1e-12) {
        scaled.worldToCameraSecond.translation =
            scaled.worldToCameraSecond.translation *
            (modelTranslation / pairTranslation);
    }
    return scaled;
}

RefitEvidenceSummary evaluateRefitTracks(const SfmModel& model,
                                         const VerifiedPair& baseline,
                                         const VerifiedPair& proposal,
                                         const std::vector<ImageFeatures>& features,
                                         const RefitMultiViewOptions& options,
                                         std::vector<RefitTrackEvidence>* tracks)
{
    RefitEvidenceSummary empty;
    if (tracks != nullptr) {
        tracks->clear();
    }
    if (features.size() != model.images.size()) {
        return empty;
    }
    std::unordered_map<std::uint64_t, std::size_t> imageIndexOfId;
    imageIndexOfId.reserve(model.images.size());
    for (std::size_t index = 0; index < model.images.size(); ++index) {
        imageIndexOfId[model.images[index].id] = index;
        if (features[index].imageId != model.images[index].id) {
            return empty;
        }
    }
    // VerifiedPair.first/second are image INDEXES into the shared feature/model order.
    if (baseline.first != proposal.first || baseline.second != proposal.second) {
        return empty;
    }
    const std::size_t firstIndex = proposal.first;
    const std::size_t secondIndex = proposal.second;
    if (firstIndex >= model.images.size() || secondIndex >= model.images.size() ||
        firstIndex == secondIndex) {
        return empty;
    }
    if (!model.images[firstIndex].registered || !model.images[secondIndex].registered) {
        return empty;
    }
    const std::uint64_t firstImageId = model.images[firstIndex].id;
    const std::uint64_t secondImageId = model.images[secondIndex].id;
    const SfmImage& firstImage = model.images[firstIndex];
    const SfmImage& secondImage = model.images[secondIndex];
    const Rigid3 firstWorldToCamera = firstImage.camera.worldToCamera;
    const Rigid3 baselineRelative =
        scalePairToModel(model, baseline).worldToCameraSecond;
    const Rigid3 refitRelative =
        scalePairToModel(model, proposal).worldToCameraSecond;

    std::vector<RefitTrackEvidence> localTracks;
    localTracks.reserve(model.points.size());
    for (const SfmPoint& point : model.points) {
        if (point.observations.size() < 3) {
            continue;
        }
        const TrackObservation* firstObservation = nullptr;
        const TrackObservation* secondObservation = nullptr;
        std::vector<const TrackObservation*> thirdObservations;
        for (const TrackObservation& observation : point.observations) {
            if (observation.imageId == firstImageId) {
                firstObservation = &observation;
            } else if (observation.imageId == secondImageId) {
                secondObservation = &observation;
            } else {
                thirdObservations.push_back(&observation);
            }
        }
        if (firstObservation == nullptr || secondObservation == nullptr ||
            thirdObservations.empty()) {
            continue;
        }
        if (firstObservation->keypointIndex >=
                features[firstIndex].keypoints.size() ||
            secondObservation->keypointIndex >=
                features[secondIndex].keypoints.size()) {
            continue;
        }
        const FeaturePoint& firstPoint =
            features[firstIndex].keypoints[firstObservation->keypointIndex];
        const FeaturePoint& secondPoint =
            features[secondIndex].keypoints[secondObservation->keypointIndex];
        const Vec2 firstPx{firstPoint.x, firstPoint.y};
        const Vec2 secondPx{secondPoint.x, secondPoint.y};

        auto thirdViewMean = [&](const Rigid3& relativePose) {
            const Rigid3 secondWorldToCamera =
                relativePose.compose(firstWorldToCamera);
            Vec3 world;
            if (!triangulatePoint(firstImage.camera.intrinsics, firstWorldToCamera,
                                  secondImage.camera.intrinsics, secondWorldToCamera,
                                  firstPx, secondPx, world)) {
                return options.capPx;
            }
            if (!(firstWorldToCamera.apply(world).z > minimumCameraDepth) ||
                !(secondWorldToCamera.apply(world).z > minimumCameraDepth)) {
                return options.capPx;
            }
            double sum = 0.0;
            std::size_t count = 0;
            for (const TrackObservation* observation : thirdObservations) {
                const auto imageIt = imageIndexOfId.find(observation->imageId);
                if (imageIt == imageIndexOfId.end()) {
                    continue;
                }
                const std::size_t imageIndex = imageIt->second;
                if (!model.images[imageIndex].registered ||
                    imageIndex == firstIndex || imageIndex == secondIndex ||
                    observation->keypointIndex >=
                        features[imageIndex].keypoints.size()) {
                    continue;
                }
                const FeaturePoint& keypoint =
                    features[imageIndex].keypoints[observation->keypointIndex];
                const ProjectedPoint projected =
                    project(model.images[imageIndex].camera, world);
                double error = options.capPx;
                if (projected.valid) {
                    error = std::min(options.capPx,
                                     std::hypot(projected.u - keypoint.x,
                                                projected.v - keypoint.y));
                }
                sum += error;
                ++count;
            }
            if (count == 0) {
                return options.capPx;
            }
            return sum / static_cast<double>(count);
        };

        localTracks.push_back({thirdViewMean(baselineRelative),
                               thirdViewMean(refitRelative)});
    }

    if (tracks != nullptr) {
        *tracks = localTracks;
    }
    return summarizeTracks(localTracks, options);
}

RefitModelDecision decideRefitModel(const RefitModelScore& baseline,
                                    const RefitModelScore& candidate,
                                    const RefitModelOptions& options)
{
    RefitModelDecision decision;
    if (baseline.failed) {
        decision.reason = "baseline model is not valid";
        return decision;
    }
    if (candidate.failed) {
        decision.reason = "rebuilt model failed the reconstruction gate";
        return decision;
    }
    if (candidate.imagesRegistered < baseline.imagesRegistered) {
        decision.reason = "rebuilt model loses registered cameras (" +
                          std::to_string(candidate.imagesRegistered) + " < " +
                          std::to_string(baseline.imagesRegistered) + ")";
        return decision;
    }
    if (candidate.commonCappedMeanPx >
        baseline.commonCappedMeanPx + options.maximumCommonRegressionPx) {
        decision.reason = "fixed-identity common score regresses (" +
                          formatPx(candidate.commonCappedMeanPx) + " > " +
                          formatPx(baseline.commonCappedMeanPx) + " + tolerance)";
        return decision;
    }
    if (candidate.commonPenalized > baseline.commonPenalized) {
        decision.reason = "rebuilt model penalizes more common matches (" +
                          std::to_string(candidate.commonPenalized) + " > " +
                          std::to_string(baseline.commonPenalized) + ")";
        return decision;
    }
    if (candidate.meanReprojectionPx >
        baseline.meanReprojectionPx + options.maximumMeanRegressionPx) {
        decision.reason = "in-sample mean reprojection regresses (" +
                          formatPx(candidate.meanReprojectionPx) + " > " +
                          formatPx(baseline.meanReprojectionPx) + " + tolerance)";
        return decision;
    }
    if (candidate.imagesRegistered > baseline.imagesRegistered) {
        decision.accepted = true;
        decision.reason = "rebuilt model adds registered cameras without a common-score regression";
        return decision;
    }
    if (candidate.commonCappedMeanPx + options.minimumCommonImprovementPx <
        baseline.commonCappedMeanPx) {
        decision.accepted = true;
        decision.reason = "fixed-identity common score improves by " +
                          formatPx(baseline.commonCappedMeanPx -
                                   candidate.commonCappedMeanPx) +
                          " px";
        return decision;
    }
    if (candidate.commonPenalized < baseline.commonPenalized) {
        decision.accepted = true;
        decision.reason = "rebuilt model penalizes fewer common matches (" +
                          std::to_string(baseline.commonPenalized) + " -> " +
                          std::to_string(candidate.commonPenalized) + ")";
        return decision;
    }
    decision.reason = "no measurable whole-model improvement; verified baseline retained";
    return decision;
}

} // namespace arcmesh::sfm
