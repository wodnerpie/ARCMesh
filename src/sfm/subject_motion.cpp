#include "sfm/subject_motion.h"

#include "sfm/linalg.h"
#include "sfm/two_view.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace arcmesh::sfm {
namespace {

struct HomographyModel {
    bool ok = false;
    Mat3 homography{};
    std::vector<char> inliers;
    int inlierCount = 0;
    double inlierRatio = 0.0;
};

[[nodiscard]] Mat3 invert3(const Mat3& matrix, bool& ok)
{
    const double det = determinant(matrix);
    if (!(std::fabs(det) > 1e-12) || !std::isfinite(det)) {
        ok = false;
        return Mat3{};
    }
    Mat3 inverse{};
    inverse.at(0, 0) = (matrix.at(1, 1) * matrix.at(2, 2) - matrix.at(1, 2) * matrix.at(2, 1)) / det;
    inverse.at(0, 1) = (matrix.at(0, 2) * matrix.at(2, 1) - matrix.at(0, 1) * matrix.at(2, 2)) / det;
    inverse.at(0, 2) = (matrix.at(0, 1) * matrix.at(1, 2) - matrix.at(0, 2) * matrix.at(1, 1)) / det;
    inverse.at(1, 0) = (matrix.at(1, 2) * matrix.at(2, 0) - matrix.at(1, 0) * matrix.at(2, 2)) / det;
    inverse.at(1, 1) = (matrix.at(0, 0) * matrix.at(2, 2) - matrix.at(0, 2) * matrix.at(2, 0)) / det;
    inverse.at(1, 2) = (matrix.at(0, 2) * matrix.at(1, 0) - matrix.at(0, 0) * matrix.at(1, 2)) / det;
    inverse.at(2, 0) = (matrix.at(1, 0) * matrix.at(2, 1) - matrix.at(1, 1) * matrix.at(2, 0)) / det;
    inverse.at(2, 1) = (matrix.at(0, 1) * matrix.at(2, 0) - matrix.at(0, 0) * matrix.at(2, 1)) / det;
    inverse.at(2, 2) = (matrix.at(0, 0) * matrix.at(1, 1) - matrix.at(0, 1) * matrix.at(1, 0)) / det;
    ok = isFinite(inverse);
    return inverse;
}

[[nodiscard]] bool fitHomographyNormalized(const std::vector<Vec2>& first,
                                           const std::vector<Vec2>& second,
                                           Mat3& homography)
{
    if (first.size() < 4 || first.size() != second.size()) {
        return false;
    }
    std::vector<std::vector<double>> normal(9, std::vector<double>(9, 0.0));
    for (std::size_t index = 0; index < first.size(); ++index) {
        const double x = first[index].x;
        const double y = first[index].y;
        const double x2 = second[index].x;
        const double y2 = second[index].y;
        const double rowA[9] = {-x, -y, -1.0, 0.0, 0.0, 0.0, x * x2, y * x2, x2};
        const double rowB[9] = {0.0, 0.0, 0.0, -x, -y, -1.0, x * y2, y * y2, y2};
        for (std::size_t a = 0; a < 9; ++a) {
            for (std::size_t b = 0; b < 9; ++b) {
                normal[a][b] += rowA[a] * rowA[b] + rowB[a] * rowB[b];
            }
        }
    }
    std::vector<double> direction;
    if (!smallestEigenvector(normal, direction)) {
        return false;
    }
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            homography.at(row, column) = direction[row * 3 + column];
        }
    }
    return isFinite(homography);
}

[[nodiscard]] double transferError(const Mat3& homography, const Mat3& inverse,
                                   const Vec2& first, const Vec2& second)
{
    const Vec3 firstPoint{first.x, first.y, 1.0};
    const Vec3 secondPoint{second.x, second.y, 1.0};
    const Vec3 mappedSecond = homography * firstPoint;
    const Vec3 mappedFirst = inverse * secondPoint;
    if (std::fabs(mappedSecond.z) <= 1e-12 || std::fabs(mappedFirst.z) <= 1e-12) {
        return std::numeric_limits<double>::infinity();
    }
    const double u2 = mappedSecond.x / mappedSecond.z;
    const double v2 = mappedSecond.y / mappedSecond.z;
    const double u1 = mappedFirst.x / mappedFirst.z;
    const double v1 = mappedFirst.y / mappedFirst.z;
    const double forward = std::hypot(u2 - second.x, v2 - second.y);
    const double backward = std::hypot(u1 - first.x, v1 - first.y);
    return std::max(forward, backward);
}

[[nodiscard]] HomographyModel fitHomographyRansac(
    const std::vector<FeaturePoint>& firstKeypoints,
    const std::vector<FeaturePoint>& secondKeypoints,
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& matches,
    const SubjectOptions& options, std::mt19937& rng)
{
    HomographyModel result;
    if (matches.size() < 4) {
        return result;
    }
    std::vector<Vec2> first(matches.size());
    std::vector<Vec2> second(matches.size());
    for (std::size_t index = 0; index < matches.size(); ++index) {
        first[index] = {firstKeypoints[matches[index].first].x,
                        firstKeypoints[matches[index].first].y};
        second[index] = {secondKeypoints[matches[index].second].x,
                         secondKeypoints[matches[index].second].y};
    }
    std::uniform_int_distribution<std::size_t> pick(0, matches.size() - 1);
    std::vector<char> bestInliers(matches.size(), 0);
    int bestCount = 0;
    double bestError = std::numeric_limits<double>::infinity();
    Mat3 bestHomography{};
    Mat3 bestInverse{};
    const int iterations = std::max(1, options.homographyMaxIterations);
    for (int iteration = 0; iteration < iterations; ++iteration) {
        std::size_t sample[4];
        bool distinct = false;
        for (int attempt = 0; attempt < 32 && !distinct; ++attempt) {
            for (std::size_t& value : sample) {
                value = pick(rng);
            }
            distinct = sample[0] != sample[1] && sample[0] != sample[2] &&
                       sample[0] != sample[3] && sample[1] != sample[2] &&
                       sample[1] != sample[3] && sample[2] != sample[3];
        }
        if (!distinct) {
            continue;
        }
        std::vector<Vec2> sampleFirst(4);
        std::vector<Vec2> sampleSecond(4);
        for (int index = 0; index < 4; ++index) {
            sampleFirst[index] = first[sample[index]];
            sampleSecond[index] = second[sample[index]];
        }
        std::vector<Vec2> normalizedFirst;
        std::vector<Vec2> normalizedSecond;
        Mat3 firstTransform{};
        Mat3 secondTransform{};
        try {
            firstTransform = normalizePoints(sampleFirst, normalizedFirst);
            secondTransform = normalizePoints(sampleSecond, normalizedSecond);
        } catch (const std::exception&) {
            continue;
        }
        Mat3 normalized{};
        if (!fitHomographyNormalized(normalizedFirst, normalizedSecond, normalized)) {
            continue;
        }
        bool invertible = false;
        const Mat3 secondInverse = invert3(secondTransform, invertible);
        if (!invertible) {
            continue;
        }
        Mat3 homography = secondInverse * normalized * firstTransform;
        bool inverseOk = false;
        const Mat3 inverse = invert3(homography, inverseOk);
        if (!inverseOk) {
            continue;
        }
        int count = 0;
        double errorSum = 0.0;
        std::vector<char> inliers(matches.size(), 0);
        for (std::size_t index = 0; index < matches.size(); ++index) {
            const double error = transferError(homography, inverse, first[index], second[index]);
            if (error <= options.homographyThresholdPx) {
                inliers[index] = 1;
                ++count;
                errorSum += error;
            }
        }
        if (count > bestCount || (count == bestCount && errorSum < bestError)) {
            bestCount = count;
            bestError = errorSum;
            bestInliers = std::move(inliers);
            bestHomography = homography;
            bestInverse = inverse;
        }
    }
    if (bestCount < 4) {
        return result;
    }
    // Local refit on the consensus set, then recount on the full match list.
    std::vector<Vec2> inlierFirst;
    std::vector<Vec2> inlierSecond;
    inlierFirst.reserve(static_cast<std::size_t>(bestCount));
    inlierSecond.reserve(static_cast<std::size_t>(bestCount));
    for (std::size_t index = 0; index < matches.size(); ++index) {
        if (bestInliers[index] != 0) {
            inlierFirst.push_back(first[index]);
            inlierSecond.push_back(second[index]);
        }
    }
    if (inlierFirst.size() >= 4) {
        std::vector<Vec2> normalizedFirst;
        std::vector<Vec2> normalizedSecond;
        Mat3 firstTransform{};
        Mat3 secondTransform{};
        try {
            firstTransform = normalizePoints(inlierFirst, normalizedFirst);
            secondTransform = normalizePoints(inlierSecond, normalizedSecond);
        } catch (const std::exception&) {
            return result;
        }
        Mat3 normalized{};
        if (fitHomographyNormalized(normalizedFirst, normalizedSecond, normalized)) {
            bool secondInvertible = false;
            const Mat3 secondInverse = invert3(secondTransform, secondInvertible);
            if (secondInvertible) {
                Mat3 refit = secondInverse * normalized * firstTransform;
                bool refitInvertible = false;
                const Mat3 refitInverse = invert3(refit, refitInvertible);
                if (refitInvertible) {
                    int count = 0;
                    double errorSum = 0.0;
                    std::vector<char> inliers(matches.size(), 0);
                    for (std::size_t index = 0; index < matches.size(); ++index) {
                        const double error =
                            transferError(refit, refitInverse, first[index], second[index]);
                        if (error <= options.homographyThresholdPx) {
                            inliers[index] = 1;
                            ++count;
                            errorSum += error;
                        }
                    }
                    if (count > bestCount || (count == bestCount && errorSum < bestError)) {
                        bestCount = count;
                        bestError = errorSum;
                        bestInliers = std::move(inliers);
                        bestHomography = refit;
                    }
                }
            }
        }
    }
    if (bestCount < options.homographyMinInliers ||
        static_cast<double>(bestCount) / static_cast<double>(matches.size()) <
            options.planeMinInlierRatio) {
        return result;
    }
    result.ok = true;
    result.homography = bestHomography;
    result.inliers = std::move(bestInliers);
    result.inlierCount = bestCount;
    result.inlierRatio =
        static_cast<double>(bestCount) / static_cast<double>(matches.size());
    return result;
}

[[nodiscard]] double inlierSpread(const HomographyModel& plane,
                                 const std::vector<FeaturePoint>& keypoints,
                                 const std::vector<std::pair<std::uint32_t, std::uint32_t>>& matches,
                                 int width, int height)
{
    if (!plane.ok) {
        return 0.0;
    }
    double minX = std::numeric_limits<double>::infinity();
    double minY = std::numeric_limits<double>::infinity();
    double maxX = -std::numeric_limits<double>::infinity();
    double maxY = -std::numeric_limits<double>::infinity();
    std::size_t count = 0;
    for (std::size_t index = 0; index < matches.size(); ++index) {
        if (plane.inliers[index] == 0) {
            continue;
        }
        const FeaturePoint& point = keypoints[matches[index].first];
        const double x = point.x / static_cast<double>(std::max(1, width));
        const double y = point.y / static_cast<double>(std::max(1, height));
        minX = std::min(minX, x);
        minY = std::min(minY, y);
        maxX = std::max(maxX, x);
        maxY = std::max(maxY, y);
        ++count;
    }
    if (count < 4) {
        return 0.0;
    }
    return std::max(0.0, maxX - minX) * std::max(0.0, maxY - minY);
}

class UnionFind {
public:
    explicit UnionFind(std::size_t count) : parent_(count), rank_(count, 0)
    {
        std::iota(parent_.begin(), parent_.end(), std::size_t{0});
    }

    [[nodiscard]] std::size_t find(std::size_t value)
    {
        while (parent_[value] != value) {
            parent_[value] = parent_[parent_[value]];
            value = parent_[value];
        }
        return value;
    }

    void unite(std::size_t first, std::size_t second)
    {
        first = find(first);
        second = find(second);
        if (first == second) {
            return;
        }
        if (rank_[first] < rank_[second]) {
            std::swap(first, second);
        }
        parent_[second] = first;
        if (rank_[first] == rank_[second]) {
            ++rank_[first];
        }
    }

private:
    std::vector<std::size_t> parent_;
    std::vector<int> rank_;
};

struct Track {
    std::size_t root = 0;
    std::vector<std::pair<std::size_t, std::uint32_t>> observations;
    double normalizedX = 0.0;
    double normalizedY = 0.0;
    int planeLinks = 0;
    int nonPlaneLinks = 0;
};

[[nodiscard]] std::vector<std::size_t> offsetsFor(const std::vector<ImageFeatures>& features)
{
    std::vector<std::size_t> offsets(features.size() + 1, 0);
    for (std::size_t index = 0; index < features.size(); ++index) {
        offsets[index + 1] = offsets[index] + features[index].keypoints.size();
    }
    return offsets;
}

[[nodiscard]] std::size_t flatIndex(const std::vector<std::size_t>& offsets,
                                    std::size_t image, std::uint32_t keypoint)
{
    return offsets[image] + static_cast<std::size_t>(keypoint);
}

[[nodiscard]] std::vector<Track> buildTracks(
    const std::vector<ImageFeatures>& features, const std::vector<ImagePairMatches>& pairs,
    const std::vector<HomographyModel>& planes,
    const std::vector<std::vector<char>>& subjectMatches, const SubjectOptions& options)
{
    const std::vector<std::size_t> offsets = offsetsFor(features);
    const std::size_t total = offsets.back();
    UnionFind unionFind(total);
    std::vector<std::uint64_t> imageMask(total, 0);
    std::vector<char> active(total, 0);
    for (std::size_t image = 0; image < features.size(); ++image) {
        const std::uint64_t mask = std::uint64_t{1} << image;
        for (std::size_t keypoint = 0; keypoint < features[image].keypoints.size(); ++keypoint) {
            imageMask[flatIndex(offsets, image, static_cast<std::uint32_t>(keypoint))] = mask;
        }
    }
    for (std::size_t pairIndex = 0; pairIndex < pairs.size(); ++pairIndex) {
        const ImagePairMatches& pair = pairs[pairIndex];
        for (std::size_t matchIndex = 0; matchIndex < pair.matches.size(); ++matchIndex) {
            if (subjectMatches[pairIndex][matchIndex] == 0) {
                continue; // primary background plane or an unselected outlier
            }
            const std::size_t firstFlat =
                flatIndex(offsets, pair.first, pair.matches[matchIndex].first);
            const std::size_t secondFlat =
                flatIndex(offsets, pair.second, pair.matches[matchIndex].second);
            active[firstFlat] = 1;
            active[secondFlat] = 1;
            const std::size_t firstRoot = unionFind.find(firstFlat);
            const std::size_t secondRoot = unionFind.find(secondFlat);
            if (firstRoot == secondRoot) {
                continue;
            }
            if (imageMask[firstRoot] & imageMask[secondRoot]) {
                continue; // conflict-aware: one observation per image
            }
            unionFind.unite(firstRoot, secondRoot);
            const std::size_t root = unionFind.find(firstRoot);
            imageMask[root] = imageMask[firstRoot] | imageMask[secondRoot];
        }
    }
    std::unordered_map<std::size_t, std::vector<std::pair<std::size_t, std::uint32_t>>> grouped;
    for (std::size_t image = 0; image < features.size(); ++image) {
        for (std::size_t keypoint = 0; keypoint < features[image].keypoints.size(); ++keypoint) {
            const std::size_t flat =
                flatIndex(offsets, image, static_cast<std::uint32_t>(keypoint));
            if (active[flat] == 0) {
                continue;
            }
            const std::size_t root = unionFind.find(flat);
            grouped[root].push_back({image, static_cast<std::uint32_t>(keypoint)});
        }
    }
    std::vector<Track> tracks;
    std::unordered_map<std::size_t, std::size_t> trackIndexByRoot;
    for (auto& entry : grouped) {
        if (entry.second.size() < static_cast<std::size_t>(options.minTrackObservations)) {
            continue;
        }
        std::sort(entry.second.begin(), entry.second.end());
        std::vector<std::pair<std::size_t, std::uint32_t>> observations;
        std::size_t lastImage = std::numeric_limits<std::size_t>::max();
        for (const auto& observation : entry.second) {
            if (observation.first == lastImage) {
                continue;
            }
            observations.push_back(observation);
            lastImage = observation.first;
        }
        if (observations.size() < static_cast<std::size_t>(options.minTrackObservations)) {
            continue;
        }
        Track track;
        track.root = entry.first;
        track.observations = std::move(observations);
        std::vector<double> normalizedX;
        std::vector<double> normalizedY;
        normalizedX.reserve(track.observations.size());
        normalizedY.reserve(track.observations.size());
        for (const auto& observation : track.observations) {
            const ImageFeatures& image = features[observation.first];
            const FeaturePoint& point = image.keypoints[observation.second];
            normalizedX.push_back(point.x / static_cast<double>(std::max(1u, image.width)));
            normalizedY.push_back(point.y / static_cast<double>(std::max(1u, image.height)));
        }
        std::sort(normalizedX.begin(), normalizedX.end());
        std::sort(normalizedY.begin(), normalizedY.end());
        track.normalizedX = normalizedX[normalizedX.size() / 2];
        track.normalizedY = normalizedY[normalizedY.size() / 2];
        trackIndexByRoot[track.root] = tracks.size();
        tracks.push_back(std::move(track));
    }
    // Plane-support coherence: count every verified match link whose two endpoints land in
    // the same track. A true subject track is non-plane in most of its links; a background
    // feature that happens to be an outlier in one pair must not be selected.
    std::vector<int> trackOfFlat(total, -1);
    for (std::size_t image = 0; image < features.size(); ++image) {
        for (std::size_t keypoint = 0; keypoint < features[image].keypoints.size(); ++keypoint) {
            const std::size_t flat =
                flatIndex(offsets, image, static_cast<std::uint32_t>(keypoint));
            if (active[flat] == 0) {
                continue;
            }
            const auto found = trackIndexByRoot.find(unionFind.find(flat));
            if (found != trackIndexByRoot.end()) {
                trackOfFlat[flat] = static_cast<int>(found->second);
            }
        }
    }
    for (std::size_t pairIndex = 0; pairIndex < pairs.size(); ++pairIndex) {
        const ImagePairMatches& pair = pairs[pairIndex];
        const bool hasPlane = planes[pairIndex].ok;
        for (std::size_t matchIndex = 0; matchIndex < pair.matches.size(); ++matchIndex) {
            const std::size_t firstFlat =
                flatIndex(offsets, pair.first, pair.matches[matchIndex].first);
            const std::size_t secondFlat =
                flatIndex(offsets, pair.second, pair.matches[matchIndex].second);
            const int firstTrack = trackOfFlat[firstFlat];
            const int secondTrack = trackOfFlat[secondFlat];
            if (firstTrack < 0 || firstTrack != secondTrack) {
                continue;
            }
            Track& track = tracks[static_cast<std::size_t>(firstTrack)];
            if (hasPlane && planes[pairIndex].inliers[matchIndex] != 0) {
                ++track.planeLinks;
            } else {
                ++track.nonPlaneLinks;
            }
        }
    }
    std::vector<Track> coherent;
    coherent.reserve(tracks.size());
    for (Track& track : tracks) {
        const int totalLinks = track.planeLinks + track.nonPlaneLinks;
        if (track.nonPlaneLinks < options.minTrackObservations || totalLinks <= 0) {
            continue;
        }
        if (static_cast<double>(track.nonPlaneLinks) / static_cast<double>(totalLinks) <
            options.minNonPlaneTrackFraction) {
            continue;
        }
        coherent.push_back(std::move(track));
    }
    return coherent;
}

struct DenseSelection {
    bool ok = false;
    std::vector<char> selected;
    int peakTracks = 0;
    double peakX = 0.0;
    double peakY = 0.0;
    bool ambiguous = false;
    double separation = 0.0;
};

[[nodiscard]] int clusterCount(const std::vector<Track>& tracks, double centerX,
                               double centerY, double radius)
{
    int count = 0;
    for (const Track& track : tracks) {
        if (std::hypot(track.normalizedX - centerX, track.normalizedY - centerY) <= radius) {
            ++count;
        }
    }
    return count;
}

[[nodiscard]] DenseSelection selectDenseCluster(const std::vector<Track>& tracks,
                                                const SubjectOptions& options)
{
    DenseSelection result;
    result.selected.assign(tracks.size(), 0);
    if (tracks.size() < static_cast<std::size_t>(options.minDenseTracks)) {
        return result;
    }
    const int grid = std::max(4, options.densityGrid);
    int peakCount = 0;
    for (int gy = 0; gy < grid; ++gy) {
        for (int gx = 0; gx < grid; ++gx) {
            const double cx = (static_cast<double>(gx) + 0.5) / static_cast<double>(grid);
            const double cy = (static_cast<double>(gy) + 0.5) / static_cast<double>(grid);
            const int count = clusterCount(tracks, cx, cy, options.clusterRadius);
            if (count > peakCount) {
                peakCount = count;
                result.peakX = cx;
                result.peakY = cy;
            }
        }
    }
    if (peakCount < options.minDenseTracks) {
        return result;
    }
    for (std::size_t index = 0; index < tracks.size(); ++index) {
        const double distance = std::hypot(tracks[index].normalizedX - result.peakX,
                                           tracks[index].normalizedY - result.peakY);
        if (distance <= options.clusterRadius) {
            result.selected[index] = 1;
            ++result.peakTracks;
        }
    }
    if (result.peakTracks < options.minDenseTracks) {
        result.selected.assign(tracks.size(), 0);
        result.peakTracks = 0;
        return result;
    }
    int secondCount = 0;
    double secondX = 0.0;
    double secondY = 0.0;
    for (int gy = 0; gy < grid; ++gy) {
        for (int gx = 0; gx < grid; ++gx) {
            const double cx = (static_cast<double>(gx) + 0.5) / static_cast<double>(grid);
            const double cy = (static_cast<double>(gy) + 0.5) / static_cast<double>(grid);
            const double separation = std::hypot(cx - result.peakX, cy - result.peakY) /
                                      std::sqrt(2.0);
            if (separation < options.ambiguitySeparation) {
                continue;
            }
            const int count = clusterCount(tracks, cx, cy, options.clusterRadius);
            if (count > secondCount) {
                secondCount = count;
                secondX = cx;
                secondY = cy;
            }
        }
    }
    if (secondCount >= options.minDenseTracks) {
        std::vector<char> secondSelected(tracks.size(), 0);
        for (std::size_t index = 0; index < tracks.size(); ++index) {
            if (std::hypot(tracks[index].normalizedX - secondX,
                           tracks[index].normalizedY - secondY) <= options.clusterRadius) {
                secondSelected[index] = 1;
            }
        }
        std::unordered_set<std::size_t> firstViews;
        std::unordered_set<std::size_t> secondViews;
        for (std::size_t index = 0; index < tracks.size(); ++index) {
            if (result.selected[index] != 0) {
                for (const auto& observation : tracks[index].observations) {
                    firstViews.insert(observation.first);
                }
            }
            if (secondSelected[index] != 0) {
                for (const auto& observation : tracks[index].observations) {
                    secondViews.insert(observation.first);
                }
            }
        }
        std::size_t overlap = 0;
        for (const std::size_t view : secondViews) {
            overlap += firstViews.count(view) != 0 ? 1 : 0;
        }
        const std::size_t smaller = std::min(firstViews.size(), secondViews.size());
        const double coVisibility =
            smaller == 0 ? 0.0 : static_cast<double>(overlap) / static_cast<double>(smaller);
        const bool substantial = secondCount >= static_cast<int>(std::ceil(
                                     options.ambiguityMinTrackFraction *
                                     static_cast<double>(result.peakTracks)));
        if (substantial && coVisibility >= options.ambiguityCoVisibility) {
            result.ambiguous = true;
            result.separation = std::hypot(secondX - result.peakX, secondY - result.peakY) /
                                std::sqrt(2.0);
        }
    }
    result.ok = true;
    return result;
}

} // namespace

const char* subjectDecisionName(SubjectDecision decision)
{
    switch (decision) {
    case SubjectDecision::Disabled:
        return "disabled";
    case SubjectDecision::SingleScene:
        return "single_scene";
    case SubjectDecision::Subject:
        return "subject_selected";
    case SubjectDecision::Ambiguous:
        return "ambiguous_subject";
    case SubjectDecision::Insufficient:
        return "insufficient_subject";
    }
    return "unknown";
}

SubjectAnalysis analyzeSubjectMotion(const std::vector<ImageFeatures>& features,
                                     const std::vector<ImagePairMatches>& pairs,
                                     SubjectMode mode,
                                     const SubjectOptions& options)
{
    SubjectAnalysis analysis;
    analysis.report.enabled = mode != SubjectMode::Off;
    analysis.report.images = static_cast<int>(features.size());
    analysis.report.analyzedPairs = static_cast<int>(pairs.size());
    analysis.boxes.assign(features.size(), SubjectBox{});
    if (mode == SubjectMode::Off) {
        analysis.decision = SubjectDecision::Disabled;
        analysis.report.decision = SubjectDecision::Disabled;
        analysis.report.decisionName = subjectDecisionName(SubjectDecision::Disabled);
        analysis.report.reason = "subject analysis disabled";
        return analysis;
    }
    if (features.size() < 3 || pairs.size() < 3) {
        analysis.decision = SubjectDecision::Insufficient;
        analysis.report.decision = analysis.decision;
        analysis.report.decisionName = subjectDecisionName(analysis.decision);
        analysis.report.reason = "too few images or candidate pairs for subject analysis";
        analysis.report.abstain = true;
        return analysis;
    }
    std::mt19937 rng(options.ransacSeed);
    // Secondary fits use an independent stream so the primary-plane RANSAC sequence (and
    // therefore the legacy single-plane behavior) is unchanged by role analysis.
    std::mt19937 secondaryRng(options.ransacSeed ^ 0x9E3779B9u);
    std::vector<HomographyModel> planes;
    std::vector<std::vector<char>> subjectMatches(pairs.size());
    planes.reserve(pairs.size());
    int planePairs = 0;
    int secondaryPairs = 0;
    int secondaryBackgroundPairs = 0;
    for (std::size_t pairIndex = 0; pairIndex < pairs.size(); ++pairIndex) {
        const ImagePairMatches& pair = pairs[pairIndex];
        subjectMatches[pairIndex].assign(pair.matches.size(), 0);
        if (pair.first >= features.size() || pair.second >= features.size()) {
            planes.push_back({});
            continue;
        }
        HomographyModel plane = fitHomographyRansac(
            features[pair.first].keypoints, features[pair.second].keypoints, pair.matches,
            options, rng);
        // A background plane must span a substantial part of the image.  A compact
        // homography on the subject face is not background support and must not make an
        // ordinary single-scene capture look like a subject/background split.
        const double primarySpread = plane.ok
                                         ? inlierSpread(
                                               plane, features[pair.first].keypoints, pair.matches,
                                               static_cast<int>(features[pair.first].width),
                                               static_cast<int>(features[pair.first].height))
                                         : 0.0;
        const bool primaryBackground =
            plane.ok && primarySpread >= options.backgroundMinSpread;
        if (primaryBackground) {
            ++planePairs;
        }
        ImagePairMatches other;
        other.first = pair.first;
        other.second = pair.second;
        std::vector<std::size_t> otherIndex;
        for (std::size_t matchIndex = 0; matchIndex < pair.matches.size(); ++matchIndex) {
            if (!plane.ok || plane.inliers[matchIndex] == 0) {
                other.matches.push_back(pair.matches[matchIndex]);
                otherIndex.push_back(matchIndex);
            }
        }
        SubjectOptions secondaryOptions = options;
        secondaryOptions.homographyMinInliers = options.secondaryHomographyMinInliers;
        secondaryOptions.planeMinInlierRatio = options.secondaryHomographyMinRatio;
        HomographyModel secondary;
        if (other.matches.size() >= static_cast<std::size_t>(secondaryOptions.homographyMinInliers)) {
            secondary = fitHomographyRansac(
                features[pair.first].keypoints, features[pair.second].keypoints, other.matches,
                secondaryOptions, secondaryRng);
        }
        if (secondary.ok) {
            ++secondaryPairs;
        }
        // Decide which plane is background.  A small object face can out-match the
        // surrounding wall, so the primary plane is not automatically background.  A wide
        // secondary plane replaces a compact primary plane; if neither plane is wide, the
        // pair has no background support and contributes no plane links.
        HomographyModel background;
        std::vector<char> backgroundMask(pair.matches.size(), 0);
        if (primaryBackground) {
            background = plane;
            backgroundMask = plane.inliers;
        }
        if (!primaryBackground && secondary.ok) {
            const double secondarySpread = inlierSpread(
                secondary, features[pair.first].keypoints, other.matches,
                static_cast<int>(features[pair.first].width),
                static_cast<int>(features[pair.first].height));
            const int minimumInliers = std::max(
                options.secondaryHomographyMinInliers,
                static_cast<int>(std::ceil(0.25 * static_cast<double>(plane.inlierCount))));
            if (secondary.inlierCount >= minimumInliers &&
                secondarySpread >= options.backgroundMinSpread &&
                secondarySpread > options.backgroundSpreadRatio * primarySpread) {
                background = secondary;
                for (std::size_t position = 0; position < otherIndex.size(); ++position) {
                    if (secondary.inliers[position] != 0) {
                        backgroundMask[otherIndex[position]] = 1;
                    }
                }
                ++secondaryBackgroundPairs;
                ++planePairs;
            }
        }
        background.inliers = std::move(backgroundMask);
        for (std::size_t matchIndex = 0; matchIndex < pair.matches.size(); ++matchIndex) {
            subjectMatches[pairIndex][matchIndex] =
                background.inliers[matchIndex] == 0 ? 1 : 0;
        }
        planes.push_back(std::move(background));
    }
    const double planeFraction = static_cast<double>(planePairs) /
                                 static_cast<double>(std::max<std::size_t>(1, pairs.size()));
    analysis.report.planePairs = planePairs;
    analysis.report.secondaryPairs = secondaryPairs;
    analysis.report.secondaryBackgroundPairs = secondaryBackgroundPairs;
    analysis.report.planePairFraction = planeFraction;
    if (planeFraction < options.planeMinPairFraction) {
        analysis.decision = SubjectDecision::SingleScene;
        analysis.report.decision = analysis.decision;
        analysis.report.decisionName = subjectDecisionName(analysis.decision);
        analysis.report.reason = "no dominant background plane; ordinary single-scene path";
        return analysis;
    }
    const std::vector<Track> tracks =
        buildTracks(features, pairs, planes, subjectMatches, options);
    analysis.report.candidateTracks = static_cast<int>(tracks.size());
    if (tracks.empty()) {
        analysis.decision = planeFraction >= options.planeMinPairFraction
                                ? SubjectDecision::Insufficient
                                : SubjectDecision::SingleScene;
        analysis.report.decision = analysis.decision;
        analysis.report.decisionName = subjectDecisionName(analysis.decision);
        analysis.report.reason = planeFraction >= options.planeMinPairFraction
                                     ? "dominant plane but no coherent non-plane tracks"
                                     : "no dominant plane and no compact subject tracks";
        analysis.report.abstain = analysis.decision == SubjectDecision::Insufficient;
        return analysis;
    }
    const DenseSelection dense = selectDenseCluster(tracks, options);
    analysis.report.densityPeakTracks = dense.peakTracks;
    analysis.report.densityPeakX = dense.peakX;
    analysis.report.densityPeakY = dense.peakY;
    analysis.report.ambiguitySeparation = dense.separation;
    if (!dense.ok) {
        analysis.decision = planeFraction >= options.planeMinPairFraction
                                ? SubjectDecision::Insufficient
                                : SubjectDecision::SingleScene;
        analysis.report.decision = analysis.decision;
        analysis.report.decisionName = subjectDecisionName(analysis.decision);
        analysis.report.reason = "no compact dense non-plane track cluster";
        analysis.report.abstain = analysis.decision == SubjectDecision::Insufficient;
        return analysis;
    }
    std::vector<const Track*> selectedTracks;
    selectedTracks.reserve(static_cast<std::size_t>(dense.peakTracks));
    std::vector<std::vector<char>> subjectMask(features.size());
    for (std::size_t image = 0; image < features.size(); ++image) {
        subjectMask[image].assign(features[image].keypoints.size(), 0);
    }
    for (std::size_t index = 0; index < tracks.size(); ++index) {
        if (dense.selected[index] == 0) {
            continue;
        }
        selectedTracks.push_back(&tracks[index]);
        for (const auto& observation : tracks[index].observations) {
            const ImageFeatures& image = features[observation.first];
            const FeaturePoint& point = image.keypoints[observation.second];
            const double nx = point.x / static_cast<double>(std::max(1u, image.width));
            const double ny = point.y / static_cast<double>(std::max(1u, image.height));
            if (std::hypot(nx - tracks[index].normalizedX, ny - tracks[index].normalizedY) <=
                options.maxObservationDistance) {
                subjectMask[observation.first][observation.second] = 1;
            }
        }
    }
    analysis.report.subjectTracks = static_cast<int>(selectedTracks.size());
    std::vector<SubjectBox> boxes(features.size());
    std::vector<double> areaFractions;
    int subjectViews = 0;
    for (std::size_t image = 0; image < features.size(); ++image) {
        double minX = std::numeric_limits<double>::infinity();
        double minY = std::numeric_limits<double>::infinity();
        double maxX = -std::numeric_limits<double>::infinity();
        double maxY = -std::numeric_limits<double>::infinity();
        std::size_t count = 0;
        for (std::size_t keypoint = 0; keypoint < features[image].keypoints.size(); ++keypoint) {
            if (subjectMask[image][keypoint] == 0) {
                continue;
            }
            const FeaturePoint& point = features[image].keypoints[keypoint];
            minX = std::min(minX, point.x);
            minY = std::min(minY, point.y);
            maxX = std::max(maxX, point.x);
            maxY = std::max(maxY, point.y);
            ++count;
        }
        if (count >= static_cast<std::size_t>(options.minFeaturesPerView)) {
            const double margin = options.boxMarginFraction *
                                  std::max(static_cast<double>(features[image].width),
                                           static_cast<double>(features[image].height));
            SubjectBox box;
            box.valid = true;
            box.x0 = std::max(0.0, minX - margin);
            box.y0 = std::max(0.0, minY - margin);
            box.x1 = std::min(static_cast<double>(features[image].width), maxX + margin);
            box.y1 = std::min(static_cast<double>(features[image].height), maxY + margin);
            boxes[image] = box;
            const double area = std::max(0.0, box.x1 - box.x0) * std::max(0.0, box.y1 - box.y0);
            areaFractions.push_back(area / (static_cast<double>(features[image].width) *
                                             static_cast<double>(features[image].height)));
            ++subjectViews;
        }
    }
    analysis.report.subjectViews = subjectViews;
    std::sort(areaFractions.begin(), areaFractions.end());
    const double medianArea = areaFractions.empty()
                                  ? 1.0
                                  : areaFractions[areaFractions.size() / 2];
    analysis.report.medianBoxAreaFraction = medianArea;
    const double coverage = static_cast<double>(subjectViews) /
                            static_cast<double>(std::max<std::size_t>(1, features.size()));
    // Ambiguity is only meaningful when there is a substantial subject layer.  A
    // background plane with a handful of outlier tracks must be insufficient, not
    // ambiguous, even if those outliers form two small spatial clusters.
    if (static_cast<int>(selectedTracks.size()) < options.minSubjectTracks ||
        coverage < options.minViewCoverage ||
        medianArea > options.maxMedianBoxAreaFraction) {
        analysis.decision = planeFraction >= options.planeMinPairFraction
                                ? SubjectDecision::Insufficient
                                : SubjectDecision::SingleScene;
        analysis.report.decision = analysis.decision;
        analysis.report.decisionName = subjectDecisionName(analysis.decision);
        analysis.report.reason = "subject support/coverage/compactness below the selection gate";
        analysis.report.abstain = analysis.decision == SubjectDecision::Insufficient;
        analysis.boxes = boxes;
        analysis.report.boxes = std::move(boxes);
        return analysis;
    }
    if (dense.ambiguous) {
        analysis.decision = SubjectDecision::Ambiguous;
        analysis.report.decision = analysis.decision;
        analysis.report.decisionName = subjectDecisionName(analysis.decision);
        analysis.report.reason = "two comparable spatial subject clusters";
        analysis.report.abstain = true;
        analysis.boxes = boxes;
        analysis.report.boxes = std::move(boxes);
        return analysis;
    }
    analysis.decision = SubjectDecision::Subject;
    analysis.report.decision = analysis.decision;
    analysis.report.decisionName = subjectDecisionName(analysis.decision);
    analysis.report.reason = "compact non-plane subject layer selected";
    analysis.boxes = boxes;
    analysis.report.boxes = boxes;
    for (std::size_t pairIndex = 0; pairIndex < pairs.size(); ++pairIndex) {
        const ImagePairMatches& pair = pairs[pairIndex];
        if (!boxes[pair.first].valid || !boxes[pair.second].valid) {
            continue;
        }
        ImagePairMatches filtered;
        filtered.first = pair.first;
        filtered.second = pair.second;
        for (std::size_t matchIndex = 0; matchIndex < pair.matches.size(); ++matchIndex) {
            const auto& match = pair.matches[matchIndex];
            const FeaturePoint& firstPoint = features[pair.first].keypoints[match.first];
            const FeaturePoint& secondPoint = features[pair.second].keypoints[match.second];
            if (boxes[pair.first].contains(firstPoint.x, firstPoint.y) &&
                boxes[pair.second].contains(secondPoint.x, secondPoint.y)) {
                filtered.matches.push_back(match);
                // Publish only matches whose two endpoints belong to the selected compact
                // subject tracks. Non-plane outliers used for the robust all-in-box pose are
                // not part of the asset structure.
                const bool subjectEndpoint =
                    subjectMask[pair.first][match.first] != 0 &&
                    subjectMask[pair.second][match.second] != 0;
                filtered.subject.push_back(subjectEndpoint ? 1 : 0);
            }
        }
        if (static_cast<int>(filtered.matches.size()) >= options.minSubjectPairMatches) {
            analysis.report.selectedMatches += static_cast<int>(filtered.matches.size());
            analysis.pairs.push_back(std::move(filtered));
        }
    }
    analysis.report.selectedPairs = static_cast<int>(analysis.pairs.size());
    if (analysis.pairs.empty()) {
        analysis.decision = SubjectDecision::Insufficient;
        analysis.report.decision = analysis.decision;
        analysis.report.decisionName = subjectDecisionName(analysis.decision);
        analysis.report.reason = "subject boxes left no pair matches above the minimum";
        analysis.report.abstain = true;
    }
    return analysis;
}

namespace {

[[nodiscard]] double cross(const Vec2& origin, const Vec2& first, const Vec2& second)
{
    return (first.x - origin.x) * (second.y - origin.y) -
           (first.y - origin.y) * (second.x - origin.x);
}

[[nodiscard]] std::vector<Vec2> convexHull(std::vector<Vec2> points)
{
    if (points.size() < 3) {
        return {};
    }
    std::sort(points.begin(), points.end(), [](const Vec2& a, const Vec2& b) {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    points.erase(std::unique(points.begin(), points.end(), [](const Vec2& a, const Vec2& b) {
                     return a.x == b.x && a.y == b.y;
                 }),
                 points.end());
    if (points.size() < 3) {
        return {};
    }
    std::vector<Vec2> hull(points.size() * 2);
    std::size_t count = 0;
    for (const Vec2& point : points) {
        while (count >= 2 && cross(hull[count - 2], hull[count - 1], point) <= 0.0) {
            --count;
        }
        hull[count++] = point;
    }
    const std::size_t lower = count + 1;
    for (std::size_t index = points.size() - 1; index-- > 0;) {
        const Vec2& point = points[index];
        while (count >= lower && cross(hull[count - 2], hull[count - 1], point) <= 0.0) {
            --count;
        }
        hull[count++] = point;
    }
    hull.resize(count - 1);
    return hull;
}

} // namespace

void refineSubjectModel(SfmModel& model, SubjectReport& report)
{
    report.depthRefined = false;
    report.depthCut = 0.0;
    report.depthRemoved = 0;
    report.depthKept = static_cast<int>(model.points.size());
    report.hulls.clear();
    if (model.points.size() < 20) {
        return;
    }
    std::unordered_map<std::uint64_t, const SfmImage*> images;
    for (const SfmImage& image : model.images) {
        if (image.registered) {
            images[image.id] = &image;
        }
    }
    struct PointDepth {
        double depth = std::numeric_limits<double>::infinity();
        std::size_t index = 0;
    };
    std::vector<PointDepth> depths;
    depths.reserve(model.points.size());
    for (std::size_t index = 0; index < model.points.size(); ++index) {
        std::vector<double> observed;
        observed.reserve(model.points[index].observations.size());
        for (const TrackObservation& observation : model.points[index].observations) {
            const auto found = images.find(observation.imageId);
            if (found == images.end()) {
                continue;
            }
            const ProjectedPoint projected = project(found->second->camera,
                                                     model.points[index].position);
            if (projected.valid) {
                observed.push_back(projected.depth);
            }
        }
        PointDepth entry;
        entry.index = index;
        if (!observed.empty()) {
            std::sort(observed.begin(), observed.end());
            entry.depth = observed[observed.size() / 2];
        }
        depths.push_back(entry);
    }
    std::vector<PointDepth> finite;
    finite.reserve(depths.size());
    for (const PointDepth& entry : depths) {
        if (std::isfinite(entry.depth)) {
            finite.push_back(entry);
        }
    }
    if (finite.size() < 20) {
        return;
    }
    std::sort(finite.begin(), finite.end(), [](const PointDepth& a, const PointDepth& b) {
        return a.depth < b.depth;
    });
    const std::size_t count = finite.size();
    const std::size_t low = count / 50;
    const std::size_t high = count - count / 50;
    const std::size_t farMinimum = std::max<std::size_t>(20, (count + 19) / 20);
    const double median = finite[count / 2].depth;
    double cut = 0.0;
    for (std::size_t index = low; index + 1 < high; ++index) {
        const double gap = finite[index + 1].depth - finite[index].depth;
        const std::size_t far = count - index - 1;
        if (gap >= 0.02 * median && far >= farMinimum) {
            cut = 0.5 * (finite[index].depth + finite[index + 1].depth);
            break;
        }
    }
    if (!(cut > 0.0) || !std::isfinite(cut)) {
        report.depthKept = static_cast<int>(model.points.size());
    } else {
        std::vector<SfmPoint> kept;
        kept.reserve(model.points.size());
        for (const PointDepth& entry : depths) {
            if (!std::isfinite(entry.depth) || entry.depth <= cut) {
                kept.push_back(std::move(model.points[entry.index]));
            }
        }
        report.depthRefined = true;
        report.depthCut = cut;
        report.depthRemoved = static_cast<int>(model.points.size() - kept.size());
        report.depthKept = static_cast<int>(kept.size());
        model.points = std::move(kept);
    }
    for (const SfmImage& image : model.images) {
        if (!image.registered) {
            continue;
        }
        std::vector<Vec2> projectedPoints;
        projectedPoints.reserve(model.points.size());
        for (const SfmPoint& point : model.points) {
            const ProjectedPoint projected = project(image.camera, point.position);
            if (!projected.valid || !inImage(image.camera, projected.u, projected.v)) {
                continue;
            }
            projectedPoints.push_back({projected.u, projected.v});
        }
        std::vector<Vec2> hull = convexHull(std::move(projectedPoints));
        if (hull.size() >= 3) {
            SubjectHull subjectHull;
            subjectHull.image = image.name;
            subjectHull.points.reserve(hull.size());
            for (const Vec2& point : hull) {
                subjectHull.points.emplace_back(point.x, point.y);
            }
            report.hulls.push_back(std::move(subjectHull));
        }
    }
}

} // namespace arcmesh::sfm
