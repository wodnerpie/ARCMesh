// Subject-layer analysis tests: synthetic RGB match graphs with known plane and subject
// motion. The tests exercise the public analyzeSubjectMotion seam only: no private
// homography or track internals are inspected.

#include "sfm/subject_motion.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

using arcmesh::sfm::FeaturePoint;
using arcmesh::sfm::ImageFeatures;
using arcmesh::sfm::ImagePairMatches;
using arcmesh::sfm::SubjectDecision;
using arcmesh::sfm::SubjectMode;
using arcmesh::sfm::SubjectOptions;

int failures = 0;

void expect(bool condition, const std::string& message)
{
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

struct Point {
    double x;
    double y;
};

// Homography with a small projective component, mapping the canonical image into view i.
Point project(const double h[9], Point point)
{
    const double u = h[0] * point.x + h[1] * point.y + h[2];
    const double v = h[3] * point.x + h[4] * point.y + h[5];
    const double w = h[6] * point.x + h[7] * point.y + h[8];
    return {u / w, v / w};
}

struct Scene {
    std::vector<ImageFeatures> features;
    std::vector<ImagePairMatches> pairs;
    std::size_t objectPoints = 0;
};

Scene makeScene(int images, int backgroundPoints, int objectPoints, bool spreadObject,
                bool twoObjects, bool objectOnly, bool sparseObject)
{
    const int width = 640;
    const int height = 480;
    const int objectX0 = spreadObject ? 40 : 240;
    const int objectY0 = spreadObject ? 40 : 180;
    const int objectX1 = spreadObject ? 600 : 400;
    const int objectY1 = spreadObject ? 440 : 300;
    std::vector<ImageFeatures> features;
    std::vector<ImagePairMatches> pairs;
    std::vector<Point> backgroundBase;
    std::vector<Point> objectBase;
    for (int i = 0; i < backgroundPoints; ++i) {
        const int gx = i % 20;
        const int gy = i / 20;
        backgroundBase.push_back({30.0 + gx * 29.0, 25.0 + gy * 38.0});
    }
    if (!objectOnly) {
        const int count = sparseObject ? 4 : objectPoints;
        for (int i = 0; i < count; ++i) {
            const double fx = (i % 8) / 7.0;
            const double fy = (i / 8) / 4.0;
            if (twoObjects && i % 2 == 1) {
                objectBase.push_back({440.0 + fx * 120.0, 180.0 + fy * 100.0});
            } else if (twoObjects) {
                objectBase.push_back({100.0 + fx * 120.0, 180.0 + fy * 100.0});
            } else {
                objectBase.push_back({objectX0 + fx * (objectX1 - objectX0),
                                      objectY0 + fy * (objectY1 - objectY0)});
            }
        }
    } else {
        for (int i = 0; i < objectPoints; ++i) {
            const double fx = (i % 20) / 19.0;
            const double fy = (i / 20) / 9.0;
            objectBase.push_back({40.0 + fx * 560.0, 40.0 + fy * 400.0});
        }
    }
    for (int image = 0; image < images; ++image) {
        ImageFeatures feature;
        feature.imageId = static_cast<std::uint64_t>(image + 1);
        feature.name = "view" + std::to_string(image) + ".png";
        feature.width = width;
        feature.height = height;
        const double shift = 6.0 * image;
        const double backgroundH[9] = {1.0, 0.01 * image, shift,
                                       0.005 * image, 1.0, 0.5 * image,
                                       0.00002 * image, 0.00001 * image, 1.0};
        const double objectH[9] = {1.0 + 0.01 * image, 0.02 * image, 20.0 + 2.0 * image,
                                   -0.01 * image, 1.0 + 0.005 * image, 10.0 + image,
                                   0.00008 * image, 0.00002 * image, 1.0};
        for (const Point& point : backgroundBase) {
            const Point mapped = project(backgroundH, point);
            feature.keypoints.push_back({mapped.x, mapped.y});
        }
        for (std::size_t objectIndex = 0; objectIndex < objectBase.size(); ++objectIndex) {
            Point mapped = project(objectH, objectBase[objectIndex]);
            if (spreadObject) {
                // Non-planar/parallax residual spread over the image: a single plane cannot
                // explain this scene, so it must not be mistaken for a compact subject.
                mapped.x += 24.0 * std::sin(0.7 * static_cast<double>(objectIndex) + image);
                mapped.y += 24.0 * std::cos(0.6 * static_cast<double>(objectIndex) + image);
            }
            feature.keypoints.push_back({mapped.x, mapped.y});
        }
        features.push_back(std::move(feature));
    }
    auto addPair = [&](int first, int second) {
        ImagePairMatches pair;
        pair.first = static_cast<std::size_t>(first);
        pair.second = static_cast<std::size_t>(second);
        for (std::size_t index = 0; index < backgroundBase.size(); ++index) {
            pair.matches.push_back({static_cast<std::uint32_t>(index),
                                    static_cast<std::uint32_t>(index)});
        }
        for (std::size_t index = 0; index < objectBase.size(); ++index) {
            pair.matches.push_back({static_cast<std::uint32_t>(backgroundBase.size() + index),
                                    static_cast<std::uint32_t>(backgroundBase.size() + index)});
        }
        pairs.push_back(std::move(pair));
    };
    for (int image = 1; image < images; ++image) {
        addPair(0, image);
    }
    for (int image = 1; image + 1 < images; ++image) {
        addPair(image, image + 1);
    }
    return {std::move(features), std::move(pairs), objectBase.size()};
}

void testSmallObjectSelectsSubject()
{
    Scene scene = makeScene(8, 200, 40, false, false, false, false);
    SubjectOptions options;
    options.minSubjectTracks = 12;
    options.minViewCoverage = 0.75;
    auto result = arcmesh::sfm::analyzeSubjectMotion(
        scene.features, scene.pairs, SubjectMode::Auto, options);
    expect(result.decision == SubjectDecision::Subject,
           "small compact object should select subject, got " +
               std::string(arcmesh::sfm::subjectDecisionName(result.decision)));
    expect(result.pairs.size() >= 4, "subject should leave pair matches");
    expect(result.report.subjectTracks >= 12, "subject tracks");
    expect(result.report.selectedMatches > 0, "selected subject matches");
    const auto& box = result.boxes[0];
    expect(box.valid && box.x0 < 240.0 && box.x1 > 400.0,
           "subject box should cover the compact object");
    for (const auto& pair : result.pairs) {
        for (const auto& match : pair.matches) {
            const auto& a = scene.features[pair.first].keypoints[match.first];
            const auto& b = scene.features[pair.second].keypoints[match.second];
            expect(result.boxes[pair.first].contains(a.x, a.y),
                   "selected match first point inside box");
            expect(result.boxes[pair.second].contains(b.x, b.y),
                   "selected match second point inside box");
        }
    }
}

void testPlaneOnlyIsUncertain()
{
    Scene scene = makeScene(6, 200, 0, false, false, false, false);
    SubjectOptions options;
    auto result = arcmesh::sfm::analyzeSubjectMotion(
        scene.features, scene.pairs, SubjectMode::Auto, options);
    expect(result.decision == SubjectDecision::Insufficient,
           "dominant plane without a subject is insufficient");
    expect(result.report.abstain, "plane-only uncertainty is reported");
}

void testAmbiguousTwoSubjects()
{
    Scene scene = makeScene(8, 200, 96, false, true, false, false);
    SubjectOptions options;
    options.minSubjectTracks = 12;
    options.minViewCoverage = 0.75;
    auto result = arcmesh::sfm::analyzeSubjectMotion(
        scene.features, scene.pairs, SubjectMode::Auto, options);
    std::cerr << "ambiguous diagnostic: tracks " << result.report.subjectTracks
              << " candidate " << result.report.candidateTracks
              << " secondary_bg " << result.report.secondaryBackgroundPairs
              << " views " << result.report.subjectViews
              << " plane " << result.report.planePairFraction
              << " area " << result.report.medianBoxAreaFraction
              << " sep " << result.report.ambiguitySeparation
              << " reason " << result.report.reason << '\n';
    expect(result.decision == SubjectDecision::Ambiguous,
           "two comparable subject clusters should be ambiguous, got " +
               std::string(arcmesh::sfm::subjectDecisionName(result.decision)));
    expect(result.report.abstain, "ambiguous decision abstains");
    expect(result.pairs.empty(), "ambiguous decision does not filter a pair set");
}

void testNonPlanarSpreadIsSingleScene()
{
    Scene scene = makeScene(8, 0, 200, true, false, true, false);
    SubjectOptions options;
    auto result = arcmesh::sfm::analyzeSubjectMotion(
        scene.features, scene.pairs, SubjectMode::Auto, options);
    expect(result.decision == SubjectDecision::SingleScene,
           "large non-planar scene should be single-scene, got " +
               std::string(arcmesh::sfm::subjectDecisionName(result.decision)));
    expect(result.pairs.empty(), "single-scene path does not filter");
}

void testSparseSubjectIsInsufficient()
{
    Scene scene = makeScene(8, 200, 4, false, false, false, true);
    SubjectOptions options;
    options.minSubjectTracks = 12;
    auto result = arcmesh::sfm::analyzeSubjectMotion(
        scene.features, scene.pairs, SubjectMode::Auto, options);
    expect(result.decision == SubjectDecision::Insufficient,
           "sparse compact object should be insufficient");
}

void testOffIsDisabled()
{
    Scene scene = makeScene(4, 40, 20, false, false, false, false);
    auto result = arcmesh::sfm::analyzeSubjectMotion(
        scene.features, scene.pairs, SubjectMode::Off, SubjectOptions{});
    expect(result.decision == SubjectDecision::Disabled, "off is disabled");
    expect(result.pairs.empty(), "off does not filter");
}

void testDeterministic()
{
    Scene scene = makeScene(8, 200, 40, false, false, false, false);
    SubjectOptions options;
    options.minSubjectTracks = 12;
    auto first = arcmesh::sfm::analyzeSubjectMotion(
        scene.features, scene.pairs, SubjectMode::Auto, options);
    auto second = arcmesh::sfm::analyzeSubjectMotion(
        scene.features, scene.pairs, SubjectMode::Auto, options);
    expect(first.decision == second.decision, "decision is deterministic");
    expect(first.report.selectedMatches == second.report.selectedMatches,
           "selected match count is deterministic");
    expect(first.report.subjectTracks == second.report.subjectTracks,
           "track count is deterministic");
    for (std::size_t index = 0; index < first.boxes.size(); ++index) {
        expect(first.boxes[index].x0 == second.boxes[index].x0 &&
                   first.boxes[index].x1 == second.boxes[index].x1,
               "boxes are deterministic");
    }
}

} // namespace

int main()
{
    testSmallObjectSelectsSubject();
    testPlaneOnlyIsUncertain();
    testAmbiguousTwoSubjects();
    testNonPlanarSpreadIsSingleScene();
    testSparseSubjectIsInsufficient();
    testOffIsDisabled();
    testDeterministic();
    if (failures != 0) {
        std::cerr << failures << " subject-motion test(s) failed\n";
        return 1;
    }
    std::cout << "subject-motion tests passed\n";
    return 0;
}
