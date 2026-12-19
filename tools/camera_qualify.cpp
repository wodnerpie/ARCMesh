// Offline whole-camera qualification seam. Loads one or two classic COLMAP text models and
// runs the native RGB-only held-out-camera prediction check. The reference (if any) is a
// baseline model used only for a paired comparison; no image, pose, focal, mask or truth
// data enters the check. Exit codes: 0 pass/admitted, 1 fail/blocked, 2 abstain.
//
//   arcmesh_camera_qualify --model DIR [--baseline DIR] [--json] [--out FILE]

#include "colmap/model.h"
#include "sfm/camera_qualification.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

using namespace arcmesh;
using namespace arcmesh::sfm;

struct Options {
    std::filesystem::path model;
    std::filesystem::path baseline;
    std::filesystem::path out;
    bool json = false;
    bool requireBaseline = false;
    bool groupedFolds = false;
    bool poseLocal = false;
    bool diagnosePlain = false;
    bool guardPolicy = false;
    double poseCostImprovementPx = 0.0;
    double poseCostImprovementFraction = 0.0;
    double maximumAmbiguousPoseFraction = 0.0;
    int minimumScoredGroups = 3;
};

Options parse(int count, char* const args[])
{
    Options options;
    for (int index = 1; index < count; ++index) {
        const std::string_view flag = args[index];
        if (flag == "--model") {
            if (++index == count) throw std::invalid_argument("--model needs a directory");
            options.model = args[index];
        } else if (flag == "--baseline") {
            if (++index == count) throw std::invalid_argument("--baseline needs a directory");
            options.baseline = args[index];
        } else if (flag == "--out") {
            if (++index == count) throw std::invalid_argument("--out needs a file");
            options.out = args[index];
        } else if (flag == "--json") {
            options.json = true;
        } else if (flag == "--require-baseline") {
            options.requireBaseline = true;
        } else if (flag == "--grouped-folds") {
            options.groupedFolds = true;
        } else if (flag == "--pose-local") {
            options.poseLocal = true;
        } else if (flag == "--diagnose-plain") {
            options.diagnosePlain = true;
        } else if (flag == "--guard-policy") {
            options.guardPolicy = true;
            options.groupedFolds = true;
            options.poseLocal = true;
            options.diagnosePlain = true;
            options.poseCostImprovementPx = 0.15;
            options.poseCostImprovementFraction = 0.10;
            options.maximumAmbiguousPoseFraction = 0.25;
        } else if (flag == "--pose-cost-improvement-px") {
            if (++index == count) {
                throw std::invalid_argument("--pose-cost-improvement-px needs a value");
            }
            options.poseCostImprovementPx = std::stod(args[index]);
        } else if (flag == "--pose-cost-improvement-fraction") {
            if (++index == count) {
                throw std::invalid_argument(
                    "--pose-cost-improvement-fraction needs a value");
            }
            options.poseCostImprovementFraction = std::stod(args[index]);
        } else if (flag == "--maximum-ambiguous-pose-fraction") {
            if (++index == count) {
                throw std::invalid_argument(
                    "--maximum-ambiguous-pose-fraction needs a value");
            }
            options.maximumAmbiguousPoseFraction = std::stod(args[index]);
        } else if (flag == "--minimum-scored-groups") {
            if (++index == count) {
                throw std::invalid_argument("--minimum-scored-groups needs a value");
            }
            options.minimumScoredGroups = std::stoi(args[index]);
        } else {
            throw std::invalid_argument(
                "usage: arcmesh_camera_qualify --model DIR [--baseline DIR] "
                "[--require-baseline] [--grouped-folds] [--pose-local] "
                "[--diagnose-plain] [--guard-policy] [--json] [--out FILE]");
        }
    }
    if (options.model.empty()) {
        throw std::invalid_argument("--model is required");
    }
    return options;
}

std::string escapeJson(std::string_view text)
{
    std::string out;
    out.reserve(text.size() + 8);
    for (const char character : text) {
        switch (character) {
        case '\\': out += "\\\\"; break;
        case '"': out += "\\\""; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default: out += character; break;
        }
    }
    return out;
}

QualificationModel loadQualificationModel(const std::filesystem::path& directory)
{
    const ColmapModel colmap = loadColmapTextModel(directory);
    std::vector<const ColmapImage*> images;
    images.reserve(colmap.images.size());
    for (const auto& entry : colmap.images) {
        images.push_back(&entry.second);
    }
    std::sort(images.begin(), images.end(), [](const ColmapImage* first,
                                               const ColmapImage* second) {
        if (first->name != second->name) return first->name < second->name;
        return first->id < second->id;
    });
    QualificationModel model;
    model.cameras.reserve(images.size());
    std::unordered_map<std::uint64_t, std::size_t> imageIndexById;
    imageIndexById.reserve(images.size());
    for (std::size_t index = 0; index < images.size(); ++index) {
        const ColmapImage& image = *images[index];
        imageIndexById[image.id] = index;
        QualificationCamera camera;
        camera.name = image.name;
        camera.camera = cameraForImage(colmap, image);
        camera.registered = true;
        model.cameras.push_back(std::move(camera));
    }
    std::map<std::uint64_t, QualificationTrack> tracks;
    for (std::size_t imageIndex = 0; imageIndex < images.size(); ++imageIndex) {
        const ColmapImage& image = *images[imageIndex];
        for (const ColmapObservation& observation : image.points2D) {
            if (observation.point3DId == 0) {
                continue;
            }
            tracks[observation.point3DId].observations.push_back(
                {imageIndex, observation.pixel});
        }
    }
    model.tracks.reserve(tracks.size());
    for (auto& entry : tracks) {
        QualificationTrack& track = entry.second;
        const auto point = colmap.points.find(entry.first);
        if (point != colmap.points.end()) {
            track.position = point->second.position;
            track.hasPosition = true;
        }
        std::sort(track.observations.begin(), track.observations.end(),
                  [](const QualificationObservation& first,
                     const QualificationObservation& second) {
                      return first.imageIndex < second.imageIndex;
                  });
        track.observations.erase(
            std::unique(track.observations.begin(), track.observations.end(),
                        [](const QualificationObservation& first,
                           const QualificationObservation& second) {
                            return first.imageIndex == second.imageIndex;
                        }),
            track.observations.end());
        if (!track.observations.empty()) {
            model.tracks.push_back(std::move(track));
        }
    }
    return model;
}

void writeBaselineJson(std::ostream& out, const ModelBaselineReport& baseline,
                       bool required)
{
    out << "{\"required\":" << (required ? "true" : "false")
        << ",\"enabled\":" << (baseline.enabled ? "true" : "false")
        << ",\"tracks_considered\":" << baseline.tracksConsidered
        << ",\"eligible_tracks\":" << baseline.eligibleTracks
        << ",\"supported_tracks\":" << baseline.supportedTracks
        << ",\"coverage\":" << baseline.coverage
        << ",\"median_max_baseline_ratio\":" << baseline.medianMaxBaselineRatio
        << ",\"median_max_parallax_deg\":" << baseline.medianMaxParallaxDeg
        << ",\"p25_max_baseline_ratio\":" << baseline.p25MaxBaselineRatio
        << ",\"camera_center_diameter\":" << baseline.cameraCenterDiameter
        << ",\"median_point_depth\":" << baseline.medianPointDepth
        << ",\"camera_to_depth_ratio\":" << baseline.cameraToDepthRatio
        << ",\"camera_to_depth_pass\":"
        << (baseline.cameraToDepthPass ? "true" : "false")
        << ",\"pairs_evaluated\":" << baseline.pairsEvaluated
        << ",\"rotation_only_pairs\":" << baseline.rotationOnlyPairs
        << ",\"translation_pairs\":" << baseline.translationPairs
        << ",\"translation_pair_fraction\":" << baseline.translationPairFraction
        << ",\"rotation_only_residual_px\":" << baseline.rotationOnlyResidualPx
        << ",\"minimum_translation_pair_fraction\":"
        << baseline.minimumTranslationPairFraction
        << ",\"translation_parallax_pass\":"
        << (baseline.translationParallaxPass ? "true" : "false")
        << ",\"structure_planarity_ratio\":" << baseline.structurePlanarityRatio
        << ",\"low_baseline_planarity_threshold\":"
        << baseline.lowBaselinePlanarityThreshold
        << ",\"minimum_structure_planarity_ratio\":"
        << baseline.minimumStructurePlanarityRatio
        << ",\"low_baseline_planarity_pass\":"
        << (baseline.lowBaselinePlanarityPass ? "true" : "false")
        << ",\"minimum_baseline_ratio\":" << baseline.minimumBaselineRatio
        << ",\"minimum_parallax_deg\":" << baseline.minimumParallaxDeg
        << ",\"minimum_coverage\":" << baseline.minimumCoverage
        << ",\"minimum_tracks\":" << baseline.minimumTracks
        << ",\"enough_tracks\":" << (baseline.enoughTracks ? "true" : "false")
        << ",\"pass\":" << (baseline.pass ? "true" : "false")
        << ",\"abstain\":" << (baseline.abstain ? "true" : "false")
        << ",\"reason\":\"" << escapeJson(baseline.reason) << "\"}";
}

void writeCameraJson(std::ostream& out, const CameraQualificationCameraFold& camera)
{
    out << "{\"camera\":\"" << escapeJson(camera.name) << "\",\"camera_index\":"
        << camera.cameraIndex << ",\"projected\":"
        << (camera.projected ? "true" : "false")
        << ",\"expected_tracks\":" << camera.expectedTracks
        << ",\"scorable_tracks\":" << camera.scorableTracks
        << ",\"missing_tracks\":" << camera.missingTracks
        << ",\"missing_fraction\":" << camera.missingFraction
        << ",\"projection_median_px\":" << camera.projectionMedianPx
        << ",\"projection_p90_px\":" << camera.projectionP90Px
        << ",\"projection_capped_mean_px\":" << camera.projectionCappedMeanPx
        << ",\"pose_scored\":" << (camera.poseScored ? "true" : "false")
        << ",\"pose_points\":" << camera.posePoints
        << ",\"pose_inliers\":" << camera.poseInliers
        << ",\"pose_inlier_fraction\":" << camera.poseInlierFraction
        << ",\"pose_reprojection_px\":" << camera.poseReprojectionPx
        << ",\"pose_rotation_error_deg\":" << camera.poseRotationErrorDeg
        << ",\"pose_center_error_rel\":" << camera.poseCenterErrorRel
        << ",\"point_spread_ratio\":" << camera.pointSpreadRatio
        << ",\"plain_pose_scored\":" << (camera.plainPoseScored ? "true" : "false")
        << ",\"plain_pose_inliers\":" << camera.plainPoseInliers
        << ",\"plain_pose_inlier_fraction\":" << camera.plainPoseInlierFraction
        << ",\"plain_pose_reprojection_px\":" << camera.plainPoseReprojectionPx
        << ",\"plain_pose_rotation_error_deg\":" << camera.plainPoseRotationErrorDeg
        << ",\"plain_pose_center_error_rel\":" << camera.plainPoseCenterErrorRel
        << ",\"candidate_pose_cost_px\":" << camera.candidatePoseCostPx
        << ",\"refit_pose_cost_px\":" << camera.refitPoseCostPx
        << ",\"pose_cost_improvement_px\":" << camera.poseCostImprovementPx
        << ",\"pose_cost_improvement_fraction\":"
        << camera.poseCostImprovementFraction
        << ",\"pose_ambiguous\":" << (camera.poseAmbiguous ? "true" : "false")
        << ",\"pose_cost_fails\":" << (camera.poseCostFails ? "true" : "false")
        << ",\"pose_decision\":\"" << escapeJson(camera.poseDecision) << "\"}";
}

void writeReportJson(std::ostream& out, const CameraQualificationReport& report)
{
    out << "{\"enabled\":" << (report.enabled ? "true" : "false")
        << ",\"cameras\":" << report.cameras
        << ",\"folds\":" << report.folds
        << ",\"groups\":" << report.groups
        << ",\"scored_groups\":" << report.scoredGroups
        << ",\"abstained_groups\":" << report.abstainedGroups
        << ",\"scored_cameras\":" << report.scoredCameras
        << ",\"pose_scored_cameras\":" << report.poseScoredCameras
        << ",\"ambiguous_pose_cameras\":" << report.ambiguousPoseCameras
        << ",\"ambiguous_pose_folds\":" << report.ambiguousPoseFolds
        << ",\"ambiguous_pose_fraction\":" << report.ambiguousPoseFraction
        << ",\"scored_folds\":" << report.scoredFolds
        << ",\"abstained_folds\":" << report.abstainedFolds
        << ",\"failing_folds\":" << report.failingFolds
        << ",\"coverage\":" << report.coverage
        << ",\"group_coverage\":" << report.groupCoverage
        << ",\"grouped_folds\":" << (report.groupedFolds ? "true" : "false")
        << ",\"pose_local_optimization\":"
        << (report.poseLocalOptimization ? "true" : "false")
        << ",\"pose_diagnose_plain_refit\":"
        << (report.poseDiagnosePlainRefit ? "true" : "false")
        << ",\"pose_refit_cost_improvement_px\":"
        << report.poseRefitCostImprovementPx
        << ",\"pose_refit_cost_improvement_fraction\":"
        << report.poseRefitCostImprovementFraction
        << ",\"maximum_ambiguous_pose_fraction\":"
        << report.maximumAmbiguousPoseFraction
        << ",\"minimum_scored_groups\":" << report.minimumScoredGroups
        << ",\"minimum_group_coverage\":" << report.minimumGroupCoverage
        << ",\"group_direction_separation_deg\":"
        << report.groupDirectionSeparationDeg
        << ",\"group_center_separation_rel\":" << report.groupCenterSeparationRel
        << ",\"minimum_training_cameras_per_group\":"
        << report.minimumTrainingCamerasPerGroup
        << ",\"median_missing_fraction\":" << report.medianMissingFraction
        << ",\"projection_median_px\":" << report.projectionMedianPx
        << ",\"projection_p90_px\":" << report.projectionP90Px
        << ",\"projection_worst_px\":" << report.projectionWorstPx
        << ",\"pose_rotation_median_deg\":" << report.poseRotationMedianDeg
        << ",\"pose_rotation_p90_deg\":" << report.poseRotationP90Deg
        << ",\"pose_rotation_worst_deg\":" << report.poseRotationWorstDeg
        << ",\"pose_center_median_rel\":" << report.poseCenterMedianRel
        << ",\"pose_center_p90_rel\":" << report.poseCenterP90Rel
        << ",\"pose_center_worst_rel\":" << report.poseCenterWorstRel
        << ",\"baseline_required\":" << (report.baselineRequired ? "true" : "false")
        << ",\"baseline_admission\":";
    writeBaselineJson(out, report.baseline, report.baselineRequired);
    out << ",\"pass\":" << (report.pass ? "true" : "false")
        << ",\"abstain\":" << (report.abstain ? "true" : "false")
        << ",\"decision\":\"" << escapeJson(report.decision) << "\",\"fold_results\":[";
    for (std::size_t index = 0; index < report.foldResults.size(); ++index) {
        if (index != 0) out << ',';
        const CameraQualificationFold& fold = report.foldResults[index];
        out << "{\"held_out\":\"" << escapeJson(fold.name) << "\",\"grouped\":"
            << (fold.grouped ? "true" : "false") << ",\"group_index\":"
            << fold.groupIndex << ",\"member_count\":"
            << static_cast<int>(fold.memberNames.size()) << ",\"members\":[";
        for (std::size_t member = 0; member < fold.memberNames.size(); ++member) {
            if (member != 0) out << ',';
            out << '"' << escapeJson(fold.memberNames[member]) << '"';
        }
        out << "],\"training_cameras\":" << fold.trainingCameras
            << ",\"buffered_cameras\":" << fold.bufferedCameras
            << ",\"group_span_direction_deg\":" << fold.groupSpanDirectionDeg
            << ",\"minimum_training_direction_separation_deg\":"
            << fold.minimumTrainingDirectionSeparationDeg
            << ",\"minimum_training_center_separation_rel\":"
            << fold.minimumTrainingCenterSeparationRel << ",\"scored\":"
            << (fold.scored ? "true" : "false") << ",\"abstained\":"
            << (fold.abstained ? "true" : "false") << ",\"reason\":\""
            << escapeJson(fold.reason) << "\",\"expected_tracks\":" << fold.expectedTracks
            << ",\"scorable_tracks\":" << fold.scorableTracks
            << ",\"missing_tracks\":" << fold.missingTracks
            << ",\"missing_fraction\":" << fold.missingFraction
            << ",\"median_triangulation_angle_deg\":"
            << fold.medianTriangulationAngleDeg
            << ",\"projection_median_px\":" << fold.projectionMedianPx
            << ",\"projection_p90_px\":" << fold.projectionP90Px
            << ",\"projection_capped_mean_px\":" << fold.projectionCappedMeanPx
            << ",\"pose_scored\":" << (fold.poseScored ? "true" : "false")
            << ",\"pose_points\":" << fold.posePoints
            << ",\"pose_inliers\":" << fold.poseInliers
            << ",\"pose_inlier_fraction\":" << fold.poseInlierFraction
            << ",\"pose_reprojection_px\":" << fold.poseReprojectionPx
            << ",\"pose_rotation_median_deg\":" << fold.poseRotationMedianDeg
            << ",\"pose_rotation_error_deg\":" << fold.poseRotationErrorDeg
            << ",\"pose_center_median_rel\":" << fold.poseCenterMedianRel
            << ",\"pose_center_error_rel\":" << fold.poseCenterErrorRel
            << ",\"point_spread_ratio\":" << fold.pointSpreadRatio
            << ",\"pose_ambiguous\":" << (fold.poseAmbiguous ? "true" : "false")
            << ",\"cameras\":[";
        for (std::size_t cameraIndex = 0; cameraIndex < fold.cameraResults.size();
             ++cameraIndex) {
            if (cameraIndex != 0) out << ',';
            writeCameraJson(out, fold.cameraResults[cameraIndex]);
        }
        out << "]}";
    }
    out << "]}";
}

void writeReportText(std::ostream& out, const CameraQualificationReport& report)
{
    out << "cameras " << report.cameras << ", folds " << report.folds
        << ", scored " << report.scoredFolds << ", abstained " << report.abstainedFolds
        << ", failing " << report.failingFolds << ", coverage " << report.coverage
        << '\n'
        << "projection median/p90/worst " << report.projectionMedianPx << " / "
        << report.projectionP90Px << " / " << report.projectionWorstPx << " px\n"
        << "pose rotation median/p90/worst " << report.poseRotationMedianDeg << " / "
        << report.poseRotationP90Deg << " / " << report.poseRotationWorstDeg << " deg\n"
        << "pose centre median/p90/worst " << report.poseCenterMedianRel << " / "
        << report.poseCenterP90Rel << " / " << report.poseCenterWorstRel << "\n"
        << "baseline admission (required " << (report.baselineRequired ? 1 : 0)
        << "): camera_to_depth " << report.baseline.cameraToDepthRatio
        << " (floor " << report.baseline.minimumBaselineRatio
        << "), translation_pairs " << report.baseline.translationPairs << "/"
        << report.baseline.pairsEvaluated
        << " (floor " << report.baseline.minimumTranslationPairFraction
        << "), structure_planarity " << report.baseline.structurePlanarityRatio
        << " (floor " << report.baseline.minimumStructurePlanarityRatio << " below "
        << report.baseline.lowBaselinePlanarityThreshold
        << "), median ratio " << report.baseline.medianMaxBaselineRatio
        << ", median parallax " << report.baseline.medianMaxParallaxDeg
        << " deg (floor " << report.baseline.minimumParallaxDeg << "), coverage "
        << report.baseline.coverage << " (floor " << report.baseline.minimumCoverage
        << "), tracks " << report.baseline.eligibleTracks << ", pass "
        << (report.baseline.pass ? 1 : 0) << ", abstain "
        << (report.baseline.abstain ? 1 : 0) << " (" << report.baseline.reason << ")\n"
        << "decision: " << report.decision << '\n';
    for (const CameraQualificationFold& fold : report.foldResults) {
        out << "  " << fold.name << ": ";
        if (!fold.scored) {
            out << "abstain (" << fold.reason << ")";
        } else {
            out << "projection " << fold.projectionMedianPx << " px, rotation "
                << fold.poseRotationErrorDeg << " deg, centre "
                << fold.poseCenterErrorRel << ", missing " << fold.missingTracks << '/'
                << fold.expectedTracks;
        }
        out << '\n';
    }
}

void writeComparisonJson(std::ostream& out, const CameraQualificationComparison& comparison)
{
    out << "{\"enabled\":" << (comparison.enabled ? "true" : "false")
        << ",\"candidate_accepted\":"
        << (comparison.candidateAccepted ? "true" : "false")
        << ",\"abstain\":" << (comparison.abstain ? "true" : "false")
        << ",\"decision\":\"" << escapeJson(comparison.decision) << "\",\"matched_folds\":"
        << comparison.matchedFolds << ",\"improved_folds\":"
        << comparison.improvedFolds << ",\"regressed_folds\":"
        << comparison.regressedFolds << ",\"baseline_failing_folds\":"
        << comparison.baselineFailingFolds << ",\"candidate_failing_folds\":"
        << comparison.candidateFailingFolds << ",\"projection_median_delta_px\":"
        << comparison.projectionMedianDeltaPx
        << ",\"pose_rotation_median_delta_deg\":"
        << comparison.poseRotationMedianDeltaDeg
        << ",\"pose_center_median_delta_rel\":"
        << comparison.poseCenterMedianDeltaRel << ",\"baseline\":";
    writeReportJson(out, comparison.baseline);
    out << ",\"candidate\":";
    writeReportJson(out, comparison.candidate);
    out << '}';
}

} // namespace

int main(int argc, char* argv[])
{
    try {
        const Options options = parse(argc, argv);
        const QualificationModel model = loadQualificationModel(options.model);
        CameraQualificationOptions qualificationOptions;
        qualificationOptions.requireBaselineAdmission = options.requireBaseline;
        qualificationOptions.groupedFolds = options.groupedFolds;
        qualificationOptions.poseLocalOptimization = options.poseLocal;
        qualificationOptions.poseDiagnosePlainRefit = options.diagnosePlain;
        qualificationOptions.poseRefitCostImprovementPx =
            options.poseCostImprovementPx;
        qualificationOptions.poseRefitCostImprovementFraction =
            options.poseCostImprovementFraction;
        qualificationOptions.maximumAmbiguousPoseFraction =
            options.maximumAmbiguousPoseFraction;
        qualificationOptions.minimumScoredGroups = options.minimumScoredGroups;
        const CameraQualificationReport report =
            qualifyCameraModel(model, qualificationOptions);
        std::string output;
        if (!options.baseline.empty()) {
            const QualificationModel baseline = loadQualificationModel(options.baseline);
            const CameraQualificationComparison comparison =
                compareCameraModels(baseline, model, qualificationOptions);
            if (options.json) {
                writeComparisonJson(std::cout, comparison);
                std::cout << '\n';
            } else {
                std::cout << "baseline: ";
                writeReportText(std::cout, comparison.baseline);
                std::cout << "candidate: ";
                writeReportText(std::cout, comparison.candidate);
                std::cout << "comparison: " << comparison.decision << '\n';
            }
            if (!options.out.empty()) {
                std::ofstream file(options.out);
                if (!file) {
                    throw std::runtime_error("cannot write " + options.out.string());
                }
                writeComparisonJson(file, comparison);
                file << '\n';
            }
            if (comparison.abstain) return 2;
            return comparison.candidateAccepted ? 0 : 1;
        }
        if (options.json) {
            writeReportJson(std::cout, report);
            std::cout << '\n';
        } else {
            writeReportText(std::cout, report);
        }
        if (!options.out.empty()) {
            std::ofstream file(options.out);
            if (!file) {
                throw std::runtime_error("cannot write " + options.out.string());
            }
            writeReportJson(file, report);
            file << '\n';
        }
        if (report.abstain) return 2;
        return report.pass ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "camera qualification failed: " << error.what() << '\n';
        return 3;
    }
}
