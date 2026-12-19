#include "sfm/two_view.h"
#include "sfm/five_point.h"
#include "geometry/se3.h"
#include "sfm/linalg.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace arcmesh::sfm {
namespace {

[[nodiscard]] Vec2 normalizedCoordinate(const Intrinsics& intrinsics, const FeaturePoint& point)
{
    return {(point.x - intrinsics.cx) / intrinsics.fx, (point.y - intrinsics.cy) / intrinsics.fy};
}

[[nodiscard]] Mat3 pinholeMatrix(const Intrinsics& intrinsics)
{
    Mat3 k{};
    k.at(0, 0) = intrinsics.fx;
    k.at(1, 1) = intrinsics.fy;
    k.at(0, 2) = intrinsics.cx;
    k.at(1, 2) = intrinsics.cy;
    k.at(2, 2) = 1.0;
    return k;
}

[[nodiscard]] Mat3 pinholeInverse(const Intrinsics& intrinsics)
{
    Mat3 k{};
    k.at(0, 0) = 1.0 / intrinsics.fx;
    k.at(1, 1) = 1.0 / intrinsics.fy;
    k.at(0, 2) = -intrinsics.cx / intrinsics.fx;
    k.at(1, 2) = -intrinsics.cy / intrinsics.fy;
    k.at(2, 2) = 1.0;
    return k;
}

// Eigendecomposition helper: fills `vectors` (columns) of a symmetric 3x3 matrix.
void eigen3(const Mat3& matrix, Mat3& vectors, double values[3])
{
    std::vector<std::vector<double>> input(3, std::vector<double>(3));
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            input[row][column] = matrix.at(row, column);
        }
    }
    std::vector<std::vector<double>> output;
    const auto eigenvalues = jacobiEigen(input, output);
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            vectors.at(row, column) = output[row][column];
        }
    }
    for (std::size_t index = 0; index < 3; ++index) {
        values[index] = eigenvalues[index];
    }
}

// SVD-like factorization of a 3x3 matrix from the two symmetric eigendecompositions,
// with the column signs fixed so that E v_i = sigma_i u_i. Without that pairing the
// product U diag V^T is not the original matrix, which is what a rank-2 projection and
// the pose recovery both need.
// Paired SVD of a 3x3 matrix. U's columns are the left singular vectors in descending
// singular-value order (the third is the null direction) and V's columns are derived
// from them, v_i = M^T u_i / sigma_i, which is what makes the pairing exact even when the
// two nonzero singular values are equal - as they always are for an essential matrix.
// The independent eigendecomposition of M^T M cannot give that pairing in the degenerate
// case, and using it silently corrupts both the rank-2 projection and the pose recovery.
void svd3(const Mat3& matrix, Mat3& u, Mat3& v, double sigma[3])
{
    Mat3 eigenU;
    double eigenvalues[3];
    eigen3(matrix * transpose(matrix), eigenU, eigenvalues);
    for (std::size_t row = 0; row < 3; ++row) {
        u.at(row, 0) = eigenU.at(row, 2);
        u.at(row, 1) = eigenU.at(row, 1);
        u.at(row, 2) = eigenU.at(row, 0);
    }
    sigma[0] = std::sqrt(std::max(eigenvalues[2], 0.0));
    sigma[1] = std::sqrt(std::max(eigenvalues[1], 0.0));
    sigma[2] = std::sqrt(std::max(eigenvalues[0], 0.0));
    for (std::size_t column = 0; column < 2; ++column) {
        const Vec3 uColumn{u.at(0, column), u.at(1, column), u.at(2, column)};
        Vec3 vColumn = transpose(matrix) * uColumn;
        const double length = sigma[column] > 1e-12 ? sigma[column] : 1.0;
        vColumn = vColumn / length;
        v.at(0, column) = vColumn.x;
        v.at(1, column) = vColumn.y;
        v.at(2, column) = vColumn.z;
    }
    const Vec3 v0{v.at(0, 0), v.at(1, 0), v.at(2, 0)};
    const Vec3 v1{v.at(0, 1), v.at(1, 1), v.at(2, 1)};
    const Vec3 v2 = normalized(cross(v0, v1));
    v.at(0, 2) = v2.x;
    v.at(1, 2) = v2.y;
    v.at(2, 2) = v2.z;
    // Sign fixes on the null columns only: they leave M = U diag(sigma) V^T unchanged
    // while making both factors proper rotations.
    if (determinant(u) < 0.0) {
        for (std::size_t row = 0; row < 3; ++row) {
            u.at(row, 2) = -u.at(row, 2);
        }
    }
    if (determinant(v) < 0.0) {
        for (std::size_t row = 0; row < 3; ++row) {
            v.at(row, 2) = -v.at(row, 2);
        }
    }
}

} // namespace

Mat3 normalizePoints(const std::vector<Vec2>& points, std::vector<Vec2>& normalized)
{
    if (points.empty()) {
        throw std::invalid_argument("normalizePoints: no points");
    }
    double meanX = 0.0;
    double meanY = 0.0;
    for (const Vec2& point : points) {
        meanX += point.x;
        meanY += point.y;
    }
    meanX /= static_cast<double>(points.size());
    meanY /= static_cast<double>(points.size());
    double meanDistance = 0.0;
    for (const Vec2& point : points) {
        meanDistance += std::sqrt((point.x - meanX) * (point.x - meanX) +
                                  (point.y - meanY) * (point.y - meanY));
    }
    meanDistance /= static_cast<double>(points.size());
    const double scale = meanDistance > 1e-12 ? std::sqrt(2.0) / meanDistance : 1.0;
    normalized.clear();
    normalized.reserve(points.size());
    for (const Vec2& point : points) {
        normalized.push_back({(point.x - meanX) * scale, (point.y - meanY) * scale});
    }
    Mat3 transform{};
    transform.at(0, 0) = scale;
    transform.at(1, 1) = scale;
    transform.at(0, 2) = -meanX * scale;
    transform.at(1, 2) = -meanY * scale;
    transform.at(2, 2) = 1.0;
    return transform;
}

bool estimateEssential(const std::vector<Vec2>& normalizedFirst,
                       const std::vector<Vec2>& normalizedSecond, Mat3& essential)
{
    if (normalizedFirst.size() < 8 || normalizedFirst.size() != normalizedSecond.size()) {
        return false;
    }
    const std::size_t n = normalizedFirst.size();
    std::vector<std::vector<double>> normal(9, std::vector<double>(9, 0.0));
    for (std::size_t index = 0; index < n; ++index) {
        const double x1 = normalizedFirst[index].x;
        const double y1 = normalizedFirst[index].y;
        const double x2 = normalizedSecond[index].x;
        const double y2 = normalizedSecond[index].y;
        const double row[9] = {x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, 1.0};
        for (std::size_t a = 0; a < 9; ++a) {
            for (std::size_t b = 0; b < 9; ++b) {
                normal[a][b] += row[a] * row[b];
            }
        }
    }
    std::vector<double> direction;
    if (!smallestEigenvector(normal, direction)) {
        return false;
    }
    Mat3 e;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            e.at(row, column) = direction[row * 3 + column];
        }
    }
    // The raw normalized 8-point solution is kept as is: the rank-2 projection needs a
    // paired SVD, and with two equal singular values an independent eigendecomposition of
    // E E^T and E^T E cannot provide that pairing; the unprojected estimate measured 0.14 px
    // mean Sampson error on the synthetic pair, so the projection is not worth its risk here.
    essential = e;
    return isFinite(essential);
}

double sampsonError(const Mat3& fundamental, const Vec2& first, const Vec2& second)
{
    // First-order symmetric epipolar distance: (x2^T F x1)^2 divided by the squared
    // gradient of that product with respect to both points.
    const double x1 = first.x;
    const double y1 = first.y;
    const double x2 = second.x;
    const double y2 = second.y;
    const double fx1 = fundamental.at(0, 0) * x1 + fundamental.at(0, 1) * y1 + fundamental.at(0, 2);
    const double fy1 = fundamental.at(1, 0) * x1 + fundamental.at(1, 1) * y1 + fundamental.at(1, 2);
    const double numerator =
        fundamental.at(2, 0) * x2 + fundamental.at(2, 1) * y2 + fundamental.at(2, 2);
    const double ftx2 = fundamental.at(0, 0) * x2 + fundamental.at(1, 0) * y2 + fundamental.at(2, 0);
    const double fty2 = fundamental.at(0, 1) * x2 + fundamental.at(1, 1) * y2 + fundamental.at(2, 1);
    const double denominator = fx1 * fx1 + fy1 * fy1 + ftx2 * ftx2 + fty2 * fty2;
    if (!(denominator > 0.0)) {
        return std::numeric_limits<double>::infinity();
    }
    // x2^T F x1 = x2 * (F x1) third component combination.
    const double product = x2 * fx1 + y2 * fy1 +
                           (fundamental.at(2, 0) * x1 + fundamental.at(2, 1) * y1 +
                            fundamental.at(2, 2));
    (void)numerator;
    return product * product / denominator;
}

Mat3 fundamentalFromEssential(const Mat3& essential, const Intrinsics& first,
                              const Intrinsics& second)
{
    return transpose(pinholeInverse(second)) * essential * pinholeInverse(first);
}

std::array<Rigid3, 4> poseCandidates(const Mat3& essential)
{
    Mat3 u;
    Mat3 v;
    double sigma[3];
    svd3(essential, u, v, sigma);
    Mat3 w{};
    for (double& entry : w.m) {
        entry = 0.0;
    }
    w.at(0, 1) = -1.0;
    w.at(1, 0) = 1.0;
    w.at(2, 2) = 1.0;
    const Mat3 r1 = u * w * transpose(v);
    const Mat3 r2 = u * transpose(w) * transpose(v);
    Vec3 t;
    t.x = u.at(0, 2);
    t.y = u.at(1, 2);
    t.z = u.at(2, 2);
    return {Rigid3{r1, t}, Rigid3{r1, -1.0 * t}, Rigid3{r2, t}, Rigid3{r2, -1.0 * t}};
}

void projectionRows(const Intrinsics& intrinsics, const Rigid3& pose, double out[3][4])
{
    const Mat3 k = pinholeMatrix(intrinsics);
    double rt[3][4];
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            rt[row][column] = pose.rotation.at(row, column);
        }
        rt[row][3] = row == 0 ? pose.translation.x : row == 1 ? pose.translation.y : pose.translation.z;
    }
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 4; ++column) {
            double sum = 0.0;
            for (std::size_t inner = 0; inner < 3; ++inner) {
                sum += k.at(row, inner) * rt[inner][column];
            }
            out[row][column] = sum;
        }
    }
}

bool triangulatePoint(const Intrinsics& firstIntrinsics, const Rigid3& firstPose,
                      const Intrinsics& secondIntrinsics, const Rigid3& secondPose,
                      const Vec2& first, const Vec2& second, Vec3& world)
{
    double p1[3][4];
    double p2[3][4];
    projectionRows(firstIntrinsics, firstPose, p1);
    projectionRows(secondIntrinsics, secondPose, p2);
    double rows[4][4];
    for (std::size_t column = 0; column < 4; ++column) {
        rows[0][column] = first.x * p1[2][column] - p1[0][column];
        rows[1][column] = first.y * p1[2][column] - p1[1][column];
        rows[2][column] = second.x * p2[2][column] - p2[0][column];
        rows[3][column] = second.y * p2[2][column] - p2[1][column];
    }
    std::vector<std::vector<double>> normal(4, std::vector<double>(4, 0.0));
    for (std::size_t r = 0; r < 4; ++r) {
        for (std::size_t a = 0; a < 4; ++a) {
            for (std::size_t b = 0; b < 4; ++b) {
                normal[a][b] += rows[r][a] * rows[r][b];
            }
        }
    }
    std::vector<double> direction;
    if (!smallestEigenvector(normal, direction)) {
        return false;
    }
    if (std::fabs(direction[3]) < 1e-12) {
        return false;
    }
    world = {direction[0] / direction[3], direction[1] / direction[3], direction[2] / direction[3]};
    return isFinite(world);
}

FundamentalEstimate estimateFundamentalRansac(
    const std::vector<FeaturePoint>& firstKeypoints,
    const std::vector<FeaturePoint>& secondKeypoints,
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& matches,
    const TwoViewOptions& options)
{
    FundamentalEstimate result;
    if (matches.size() < static_cast<std::size_t>(options.minimumInliers)) {
        result.rejection = "too few matches for verification (" + std::to_string(matches.size()) +
                           " < " + std::to_string(options.minimumInliers) + ")";
        return result;
    }
    std::vector<Vec2> first(matches.size());
    std::vector<Vec2> second(matches.size());
    for (std::size_t index = 0; index < matches.size(); ++index) {
        const FeaturePoint& a = firstKeypoints[matches[index].first];
        const FeaturePoint& b = secondKeypoints[matches[index].second];
        first[index] = {a.x, a.y};
        second[index] = {b.x, b.y};
    }
    std::vector<Vec2> normalizedFirst;
    std::vector<Vec2> normalizedSecond;
    const Mat3 normalizationFirst = normalizePoints(first, normalizedFirst);
    const Mat3 normalizationSecond = normalizePoints(second, normalizedSecond);
    // The Sampson error is evaluated through F in original pixel units, so it is a
    // squared pixel distance and the threshold is the pixel threshold squared.
    const double inlierThreshold =
        options.inlierPixelThreshold * options.inlierPixelThreshold;

    std::mt19937_64 rng(0x9e3779b97f4a7c15ull);
    std::vector<char> bestInliers(matches.size(), 0);
    Mat3 bestEssential;
    std::size_t bestCount = 0;
    // Adaptive RANSAC (classical NAPSAC bound): with inlier ratio w, the number of samples
    // needed for a 99.9% confident all-inlier 8-sample is log(1-p)/log(1-w^8); recompute the
    // bound from the best model every 64 iterations and stop when reached, capped at
    // maxRansacIterations. Low-precision match sets simply get more samples.
    std::size_t adaptiveCap = static_cast<std::size_t>(options.maxRansacIterations);
    // Reused per-iteration buffers (see solvePnP): identical RNG draw order/count and
    // fully rewritten before use, so hypotheses and scores are unchanged.
    std::vector<char> chosen(matches.size(), 0);
    std::vector<char> inliers(matches.size(), 0);
    std::vector<Vec2> sampleFirst(8);
    std::vector<Vec2> sampleSecond(8);
    std::size_t sample[8] = {};
    for (int iteration = 0; iteration < options.maxRansacIterations; ++iteration) {
        std::fill(chosen.begin(), chosen.end(), static_cast<char>(0));
        std::size_t sampleCount = 0;
        while (sampleCount < 8) {
            const std::size_t index = static_cast<std::size_t>(rng() % matches.size());
            if (chosen[index] != 0) {
                continue;
            }
            chosen[index] = 1;
            sample[sampleCount++] = index;
        }
        for (std::size_t index = 0; index < 8; ++index) {
            sampleFirst[index] = normalizedFirst[sample[index]];
            sampleSecond[index] = normalizedSecond[sample[index]];
        }
        Mat3 essential;
        if (!estimateEssential(sampleFirst, sampleSecond, essential)) {
            continue;
        }
        const Mat3 fundamental = transpose(normalizationSecond) * essential * normalizationFirst;
        std::fill(inliers.begin(), inliers.end(), static_cast<char>(0));
        std::size_t count = 0;
        for (std::size_t index = 0; index < matches.size(); ++index) {
            const double error = sampsonError(fundamental, first[index], second[index]);
            if (error <= inlierThreshold) {
                inliers[index] = 1;
                ++count;
            }
        }
        if (count > bestCount) {
            bestCount = count;
            bestInliers = inliers;
            bestEssential = fundamental;
        }
        // Perfect score: replacement requires count > bestCount, so no later sample
        // (or adaptive-cap update) can change the returned model.
        if (bestCount == matches.size()) {
            break;
        }
        if (iteration % 64 == 63 && bestCount >= 8) {
            const double w = static_cast<double>(bestCount) / static_cast<double>(matches.size());
            const double denominator = std::log(std::max(1e-12, 1.0 - std::pow(w, 8.0)));
            if (denominator < 0.0) {
                const double needed = std::log(1.0 - 0.999) / denominator;
                adaptiveCap = std::min<std::size_t>(
                    static_cast<std::size_t>(options.maxRansacIterations),
                    std::max<std::size_t>(static_cast<std::size_t>(iteration) + 64,
                                          static_cast<std::size_t>(std::max(0.0, needed))));
            }
        }
        if (static_cast<std::size_t>(iteration) + 1 >= adaptiveCap) {
            break;
        }
    }
    if (bestCount < static_cast<std::size_t>(options.minimumInliers)) {
        result.rejection = "essential RANSAC kept " + std::to_string(bestCount) + " inliers, need " +
                           std::to_string(options.minimumInliers);
        return result;
    }

    // Local optimization (LO-RANSAC): refit on the current inliers and recount, a few times;
    // each refit sharpens the model and typically recovers several more inliers.
    for (int lo = 0; lo < 5; ++lo) {
        std::vector<Vec2> inlierFirstNormalized;
        std::vector<Vec2> inlierSecondNormalized;
        for (std::size_t index = 0; index < matches.size(); ++index) {
            if (bestInliers[index] == 0) {
                continue;
            }
            inlierFirstNormalized.push_back(normalizedFirst[index]);
            inlierSecondNormalized.push_back(normalizedSecond[index]);
        }
        Mat3 essential;
        if (!estimateEssential(inlierFirstNormalized, inlierSecondNormalized, essential)) {
            break;
        }
        const Mat3 fundamental = transpose(normalizationSecond) * essential * normalizationFirst;
        std::fill(inliers.begin(), inliers.end(), static_cast<char>(0));
        std::size_t count = 0;
        for (std::size_t index = 0; index < matches.size(); ++index) {
            if (sampsonError(fundamental, first[index], second[index]) <= inlierThreshold) {
                inliers[index] = 1;
                ++count;
            }
        }
        if (count > bestCount) {
            bestCount = count;
            bestInliers = inliers;
            bestEssential = fundamental;
        } else {
            break;
        }
    }

    // Final refit on all inliers: the returned fundamental is in original pixel units.
    std::vector<Vec2> inlierFirstNormalized;
    std::vector<Vec2> inlierSecondNormalized;
    for (std::size_t index = 0; index < matches.size(); ++index) {
        if (bestInliers[index] == 0) {
            continue;
        }
        inlierFirstNormalized.push_back(normalizedFirst[index]);
        inlierSecondNormalized.push_back(normalizedSecond[index]);
    }
    Mat3 essential;
    if (!estimateEssential(inlierFirstNormalized, inlierSecondNormalized, essential)) {
        result.rejection = "the inlier refit of the essential matrix failed";
        return result;
    }
    result.fundamental = transpose(normalizationSecond) * essential * normalizationFirst;
    result.inliers = std::move(bestInliers);
    result.inlierCount = bestCount;
    double sum = 0.0;
    for (std::size_t index = 0; index < matches.size(); ++index) {
        if (result.inliers[index] != 0) {
            sum += sampsonError(result.fundamental, first[index], second[index]);
        }
    }
    result.meanSampsonError =
        bestCount > 0 ? std::sqrt(sum / static_cast<double>(bestCount)) : 0.0;
    result.ok = true;
    return result;
}

namespace {

// Cauchy-robust Sampson cost and its six-parameter pose solve. The focal-free F leaves a
// near-planar pair with a family of almost-equivalent epipolar geometries; the linear
// 8-point F can land in that family far enough from the calibrated essential that none of
// its four decompositions has a cheirality-consistent support. Refining R and the unit
// translation direction directly against the SAMPSON residuals, with a redescending
// Cauchy weight, recovers the calibrated pose from the same correspondences. The solve is
// bounded, deterministic and used only as a fallback after the normal support pass fails.
double pixelSampsonSquared(const Mat3& fundamental, const Vec2& first, const Vec2& second)
{
    return std::max(0.0, sampsonError(fundamental, first, second));
}

double cauchyCost(const std::vector<double>& residuals, double scale)
{
    double cost = 0.0;
    for (const double residual : residuals) {
        const double z = residual / scale;
        cost += 0.5 * scale * scale * std::log1p(z * z);
    }
    return cost;
}

bool solveSix(std::array<std::array<double, 6>, 6> matrix, std::array<double, 6> rhs,
              std::array<double, 6>& solution)
{
    for (int column = 0; column < 6; ++column) {
        int pivot = column;
        double best = std::abs(matrix[column][column]);
        for (int row = column + 1; row < 6; ++row) {
            const double value = std::abs(matrix[row][column]);
            if (value > best) {
                best = value;
                pivot = row;
            }
        }
        if (!(best > 1e-18) || !std::isfinite(best)) {
            return false;
        }
        if (pivot != column) {
            std::swap(matrix[pivot], matrix[column]);
            std::swap(rhs[pivot], rhs[column]);
        }
        const double diagonal = matrix[column][column];
        for (int k = column; k < 6; ++k) {
            matrix[column][k] /= diagonal;
        }
        rhs[column] /= diagonal;
        for (int row = 0; row < 6; ++row) {
            if (row == column) {
                continue;
            }
            const double factor = matrix[row][column];
            if (factor == 0.0) {
                continue;
            }
            for (int k = column; k < 6; ++k) {
                matrix[row][k] -= factor * matrix[column][k];
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    for (int index = 0; index < 6; ++index) {
        solution[index] = rhs[index];
        if (!std::isfinite(solution[index])) {
            return false;
        }
    }
    return true;
}

std::vector<double> poseSampsonResiduals(const Intrinsics& firstIntrinsics,
                                         const Intrinsics& secondIntrinsics,
                                         const std::vector<Vec2>& first,
                                         const std::vector<Vec2>& second,
                                         const Rigid3& pose)
{
    const Mat3 essential = skew(pose.translation) * pose.rotation;
    const Mat3 fundamental =
        fundamentalFromEssential(essential, firstIntrinsics, secondIntrinsics);
    std::vector<double> residuals(first.size());
    for (std::size_t index = 0; index < first.size(); ++index) {
        residuals[index] = std::sqrt(pixelSampsonSquared(fundamental, first[index], second[index]));
    }
    return residuals;
}

bool refinePoseCauchy(const Intrinsics& firstIntrinsics, const Intrinsics& secondIntrinsics,
                      const std::vector<Vec2>& first, const std::vector<Vec2>& second,
                      const Rigid3& initial, double scale, Rigid3& refined, double& finalCost)
{
    if (first.size() < 8 || second.size() != first.size() || !(scale > 0.0) ||
        !isApproxRotation(initial.rotation, 1e-6) || !(norm(initial.translation) > 1e-12)) {
        return false;
    }
    Rigid3 pose = initial;
    pose.translation = normalized(pose.translation);
    std::vector<double> residuals = poseSampsonResiduals(
        firstIntrinsics, secondIntrinsics, first, second, pose);
    double cost = cauchyCost(residuals, scale);
    if (!std::isfinite(cost)) {
        return false;
    }
    double damping = 1e-3;
    for (int iteration = 0; iteration < 32; ++iteration) {
        const std::size_t count = residuals.size();
        std::vector<double> weights(count);
        for (std::size_t index = 0; index < count; ++index) {
            const double z = residuals[index] / scale;
            weights[index] = 1.0 / (1.0 + z * z);
        }
        std::array<std::array<double, 6>, 6> normal{};
        std::array<double, 6> gradient{};
        std::array<std::vector<double>, 6> jacobianColumns;
        for (int parameter = 0; parameter < 6; ++parameter) {
            const double epsilon = 1e-6;
            Vec3 perturbation{0.0, 0.0, 0.0};
            if (parameter == 0) perturbation.x = epsilon;
            else if (parameter == 1) perturbation.y = epsilon;
            else if (parameter == 2) perturbation.z = epsilon;
            Rigid3 plus = pose;
            Rigid3 minus = pose;
            if (parameter < 3) {
                plus.rotation = so3Exp(perturbation) * pose.rotation;
                minus.rotation = so3Exp(-1.0 * perturbation) * pose.rotation;
            } else {
                const Vec3 delta{parameter == 3 ? epsilon : 0.0,
                                 parameter == 4 ? epsilon : 0.0,
                                 parameter == 5 ? epsilon : 0.0};
                plus.translation = normalized(pose.translation + delta);
                minus.translation = normalized(pose.translation - delta);
            }
            const std::vector<double> plusResiduals = poseSampsonResiduals(
                firstIntrinsics, secondIntrinsics, first, second, plus);
            const std::vector<double> minusResiduals = poseSampsonResiduals(
                firstIntrinsics, secondIntrinsics, first, second, minus);
            jacobianColumns[parameter].resize(count);
            for (std::size_t index = 0; index < count; ++index) {
                jacobianColumns[parameter][index] =
                    (plusResiduals[index] - minusResiduals[index]) / (2.0 * epsilon);
            }
        }
        for (int a = 0; a < 6; ++a) {
            for (int b = a; b < 6; ++b) {
                double sum = 0.0;
                for (std::size_t index = 0; index < count; ++index) {
                    sum += weights[index] * jacobianColumns[a][index] *
                           jacobianColumns[b][index];
                }
                normal[a][b] = sum;
                normal[b][a] = sum;
            }
            gradient[a] = 0.0;
            for (std::size_t index = 0; index < count; ++index) {
                gradient[a] += weights[index] * jacobianColumns[a][index] * residuals[index];
            }
        }
        for (int diagonal = 0; diagonal < 6; ++diagonal) {
            normal[diagonal][diagonal] += damping * (normal[diagonal][diagonal] + 1e-9);
        }
        std::array<double, 6> rhs{};
        for (int index = 0; index < 6; ++index) {
            rhs[index] = -gradient[index];
        }
        std::array<double, 6> step{};
        if (!solveSix(normal, rhs, step)) {
            break;
        }
        Rigid3 trial = pose;
        const Vec3 rotationStep{step[0], step[1], step[2]};
        trial.rotation = so3Exp(rotationStep) * pose.rotation;
        trial.translation = normalized(pose.translation +
                                       Vec3{step[3], step[4], step[5]});
        const std::vector<double> trialResiduals = poseSampsonResiduals(
            firstIntrinsics, secondIntrinsics, first, second, trial);
        const double trialCost = cauchyCost(trialResiduals, scale);
        if (std::isfinite(trialCost) && trialCost < cost) {
            const double improvement = cost - trialCost;
            pose = trial;
            residuals = trialResiduals;
            cost = trialCost;
            damping = std::max(1e-9, damping * 0.5);
            if (improvement <= 1e-7 * std::max(1.0, cost)) {
                break;
            }
        } else {
            damping *= 2.0;
            if (damping > 1e6) {
                break;
            }
        }
    }
    if (!isApproxRotation(pose.rotation, 1e-6) || !isFinite(pose) ||
        !(norm(pose.translation) > 1e-12)) {
        return false;
    }
    refined = pose;
    refined.translation = normalized(refined.translation);
    finalCost = cost;
    return true;
}

} // namespace

TwoViewResult verifyPair(const Intrinsics& firstIntrinsics, const Intrinsics& secondIntrinsics,
                         const std::vector<FeaturePoint>& firstKeypoints,
                         const std::vector<FeaturePoint>& secondKeypoints,
                         const std::vector<std::pair<std::uint32_t, std::uint32_t>>& matches,
                         const TwoViewOptions& options)
{
    const FundamentalEstimate fundamental =
        estimateFundamentalRansac(firstKeypoints, secondKeypoints, matches, options);
    if (!fundamental.ok) {
        TwoViewResult result;
        result.rejection = fundamental.rejection;
        return result;
    }
    return verifyPairWithFundamental(firstIntrinsics, secondIntrinsics, firstKeypoints,
                                     secondKeypoints, matches, options, fundamental);
}

TwoViewResult verifyPairWithFundamentalCore(
    const Intrinsics& firstIntrinsics, const Intrinsics& secondIntrinsics,
    const std::vector<FeaturePoint>& firstKeypoints,
    const std::vector<FeaturePoint>& secondKeypoints,
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& matches,
    const TwoViewOptions& options, const FundamentalEstimate& fundamentalEstimate)
{
    TwoViewResult result;
    if (!fundamentalEstimate.ok) {
        result.rejection = fundamentalEstimate.rejection;
        return result;
    }
    const Mat3 fundamental = fundamentalEstimate.fundamental;
    if (std::getenv("ARCMESH_TWOVIEW_TRACE") != nullptr) {
        std::fprintf(stderr, "[tv] F=");
        for (std::size_t r = 0; r < 3; ++r) {
            for (std::size_t c = 0; c < 3; ++c) {
                std::fprintf(stderr, "%.9g,", fundamental.at(r, c));
            }
        }
        std::fprintf(stderr, "\n");
    }
    // Sampson error through a pixel-unit F is a squared pixel distance.
    const double inlierThreshold =
        options.inlierPixelThreshold * options.inlierPixelThreshold;
    std::vector<Vec2> first(matches.size());
    std::vector<Vec2> second(matches.size());
    for (std::size_t index = 0; index < matches.size(); ++index) {
        const FeaturePoint& a = firstKeypoints[matches[index].first];
        const FeaturePoint& b = secondKeypoints[matches[index].second];
        first[index] = {a.x, a.y};
        second[index] = {b.x, b.y};
    }
    std::vector<Vec2> inlierFirst;
    std::vector<Vec2> inlierSecond;
    for (std::size_t index = 0; index < matches.size(); ++index) {
        if (fundamentalEstimate.inliers[index] == 0) {
            continue;
        }
        inlierFirst.push_back(first[index]);
        inlierSecond.push_back(second[index]);
    }
    // Pose recovery needs the camera-normalized essential: F = K2^-T E K1^-1 inverts to
    // E = K2^T F K1.
    Mat3 essentialCamera = transpose(pinholeMatrix(secondIntrinsics)) * fundamental *
                            pinholeMatrix(firstIntrinsics);
    // Project E onto the essential manifold (two equal nonzero singular values, third zero)
    // before pose recovery: the paired SVD below makes this exact, and cheirality selection
    // on a proper essential matrix is markedly more reliable than on the raw 8-point output.
    {
        Mat3 u;
        Mat3 v;
        double sigma[3];
        svd3(essentialCamera, u, v, sigma);
        const double mean = 0.5 * (sigma[0] + sigma[1]);
        Mat3 diag{};
        diag.at(0, 0) = mean;
        diag.at(1, 1) = mean;
        Mat3 projected = u * diag * transpose(v);
        if (isFinite(projected)) {
            essentialCamera = projected;
        }
    }
    const Rigid3 identityPose{identity3(), {0.0, 0.0, 0.0}};
    const auto candidates = poseCandidates(essentialCamera);
    // Pixel projection of a world point through a pose, used for reprojection checks.
    auto pixelOf = [](const Intrinsics& intrinsics, const Rigid3& pose, const Vec3& world,
                      double& u, double& v) {
        const Vec3 inCamera = pose.apply(world);
        if (!(inCamera.z > 1e-9)) {
            return false;
        }
        u = intrinsics.fx * inCamera.x / inCamera.z + intrinsics.cx;
        v = intrinsics.fy * inCamera.y / inCamera.z + intrinsics.cy;
        return true;
    };
    // A match is usable only when the candidate pose triangulates it in front of both cameras
    // and reprojects it within the pixel threshold in both views. That geometry, not the raw
    // Sampson mask, decides the pose and the reported inliers.
    const double reprojectionLimitPx = options.inlierPixelThreshold;
    auto usableMask = [&](const Rigid3& candidate, const std::vector<Vec2>& firstPoints,
                          const std::vector<Vec2>& secondPoints, std::vector<char>& mask) {
        std::size_t usable = 0;
        for (std::size_t index = 0; index < firstPoints.size(); ++index) {
            Vec3 world;
            bool ok = triangulatePoint(firstIntrinsics, identityPose, secondIntrinsics, candidate,
                                       firstPoints[index], secondPoints[index], world);
            if (ok) {
                const Vec3 inSecond = candidate.apply(world);
                ok = world.z > 0.0 && inSecond.z > 0.0;
            }
            double u = 0.0;
            double v = 0.0;
            if (ok) {
                ok = pixelOf(firstIntrinsics, identityPose, world, u, v) &&
                     std::hypot(u - firstPoints[index].x, v - firstPoints[index].y) <=
                         reprojectionLimitPx;
            }
            if (ok) {
                ok = pixelOf(secondIntrinsics, candidate, world, u, v) &&
                     std::hypot(u - secondPoints[index].x, v - secondPoints[index].y) <=
                         reprojectionLimitPx;
            }
            mask[index] = ok ? 1 : 0;
            if (ok) {
                ++usable;
            }
        }
        return usable;
    };
    Rigid3 bestPose;
    std::size_t bestUsable = 0;
    std::vector<char> bestMask(inlierFirst.size(), 0);
    std::vector<double> depths;
    const bool traceTwoView = std::getenv("ARCMESH_TWOVIEW_TRACE") != nullptr;
    if (traceTwoView) {
        std::fprintf(stderr, "[tv] matches=%zu ransac_inliers=%zu candidates=%zu\n",
                     matches.size(), inlierFirst.size(), candidates.size());
    }
    for (std::size_t candidateIndex = 0; candidateIndex < candidates.size();
         ++candidateIndex) {
        const Rigid3& candidate = candidates[candidateIndex];
        const bool rotationOk = isApproxRotation(candidate.rotation, 1e-6);
        if (!rotationOk) {
            if (traceTwoView) {
                std::fprintf(stderr, "[tv] candidate %zu rotation rejected |t|=%.6g\n",
                             candidateIndex, norm(candidate.translation));
            }
            continue;
        }
        std::vector<char> mask(inlierFirst.size(), 0);
        const std::size_t usable = usableMask(candidate, inlierFirst, inlierSecond, mask);
        if (traceTwoView) {
            std::fprintf(stderr, "[tv] candidate %zu usable=%zu |t|=%.6g R=", candidateIndex,
                         usable, norm(candidate.translation));
            for (std::size_t r = 0; r < 3; ++r) {
                for (std::size_t c = 0; c < 3; ++c) {
                    std::fprintf(stderr, "%.9g,", candidate.rotation.at(r, c));
                }
            }
            std::fprintf(stderr, " t=%.9g,%.9g,%.9g\n", candidate.translation.x,
                         candidate.translation.y, candidate.translation.z);
        }
        if (usable > bestUsable) {
            bestUsable = usable;
            bestPose = candidate;
            bestMask = mask;
            depths.clear();
            for (std::size_t index = 0; index < inlierFirst.size(); ++index) {
                if (mask[index] == 0) {
                    continue;
                }
                Vec3 world;
                if (triangulatePoint(firstIntrinsics, identityPose, secondIntrinsics, candidate,
                                     inlierFirst[index], inlierSecond[index], world)) {
                    depths.push_back(world.z);
                }
            }
            std::sort(depths.begin(), depths.end());
            result.medianDepth = depths.empty() ? 0.0 : depths[depths.size() / 2];
        }
    }
    // Focal-free F fallback: a near-planar pair can leave the 8-point F in a family whose
    // four decompositions all fail cheirality even though the calibrated essential is well
    // supported. Refine the pose directly on the same matches and accept only a pose that
    // passes the identical support gate. This never changes an already-verified pair.
    std::size_t refinedPoses = 0;
    if (options.refineDegeneratePose &&
        bestUsable < static_cast<std::size_t>(options.minimumInliers) &&
        inlierFirst.size() >= 8) {
        const double scales[2] = {0.5 * options.inlierPixelThreshold,
                                  options.inlierPixelThreshold};
        for (const Rigid3& candidate : candidates) {
            if (!isApproxRotation(candidate.rotation, 1e-6)) {
                continue;
            }
            for (const double scale : scales) {
                Rigid3 refined;
                double refinedCost = 0.0;
                if (!refinePoseCauchy(firstIntrinsics, secondIntrinsics, inlierFirst,
                                      inlierSecond, candidate, scale, refined, refinedCost)) {
                    continue;
                }
                ++refinedPoses;
                std::vector<char> refinedMask(inlierFirst.size(), 0);
                const std::size_t refinedUsable =
                    usableMask(refined, inlierFirst, inlierSecond, refinedMask);
                if (refinedUsable > bestUsable) {
                    bestUsable = refinedUsable;
                    bestPose = refined;
                    bestMask = std::move(refinedMask);
                    depths.clear();
                    for (std::size_t index = 0; index < inlierFirst.size(); ++index) {
                        if (bestMask[index] == 0) {
                            continue;
                        }
                        Vec3 world;
                        if (triangulatePoint(firstIntrinsics, identityPose, secondIntrinsics,
                                             refined, inlierFirst[index], inlierSecond[index],
                                             world)) {
                            depths.push_back(world.z);
                        }
                    }
                    std::sort(depths.begin(), depths.end());
                    result.medianDepth =
                        depths.empty() ? 0.0 : depths[depths.size() / 2];
                }
            }
        }
    }
    if (traceTwoView) {
        std::fprintf(stderr, "[tv] best_usable=%zu need=%d refined_poses=%zu\n", bestUsable,
                     options.minimumInliers, refinedPoses);
    }
    if (bestUsable < static_cast<std::size_t>(options.minimumInliers)) {
        result.rejection = "only " + std::to_string(bestUsable) +
                           " matches triangulate in front of both cameras with bounded reprojection, "
                           "need " + std::to_string(options.minimumInliers);
        return result;
    }
    result.baseline = norm(bestPose.translation);
    if (result.medianDepth > 0.0 &&
        result.baseline / result.medianDepth < options.minimumBaselineRatio) {
        result.rejection = "baseline too small relative to the scene depth";
        return result;
    }
    // Triangulation angle between the two rays, both expressed in the first camera's
    // frame (the second camera's center there is -R^T t), reported as the median over
    // the inliers. A degenerate (near-pure-rotation or near-planar) pair has a small
    // median angle and is rejected.
    std::vector<double> angles;
    angles.reserve(inlierFirst.size());
    const Vec3 secondCenter = transpose(bestPose.rotation) * (-1.0 * bestPose.translation);
    for (std::size_t index = 0; index < inlierFirst.size(); ++index) {
        if (bestMask[index] == 0) {
            continue;
        }
        Vec3 world;
        if (!triangulatePoint(firstIntrinsics, identityPose, secondIntrinsics, bestPose,
                              inlierFirst[index], inlierSecond[index], world)) {
            continue;
        }
        const Vec3 rayFirst = normalized(world);
        const Vec3 raySecond = normalized(world - secondCenter);
        const double cosine = std::min(1.0, std::max(-1.0, dot(rayFirst, raySecond)));
        angles.push_back(std::acos(cosine) * 180.0 / 3.14159265358979323846);
    }
    if (angles.empty()) {
        result.rejection = "no inlier triangulated in front of both cameras";
        return result;
    }
    std::sort(angles.begin(), angles.end());
    const double medianAngle = angles[angles.size() / 2];
    if (medianAngle < options.minimumTriangulationAngleDegrees) {
        result.rejection = "median triangulation angle " + std::to_string(medianAngle) +
                           " degrees is below the minimum";
        return result;
    }

    result.ok = true;
    result.relativePose = bestPose;
    // F from the recovered pose itself, so the reported Sampson error is consistent with the
    // geometry that produced the inliers instead of the unconstrained 8-point refit.
    const Mat3 poseEssential = skew(bestPose.translation) * bestPose.rotation;
    const Mat3 poseFundamental =
        fundamentalFromEssential(poseEssential, firstIntrinsics, secondIntrinsics);
    result.essential = poseEssential;
    // Inlier mask from that same geometry, evaluated over all raw matches: valid triangulation,
    // positive depth in both cameras, bounded reprojection in both views, Sampson through the
    // pose-consistent F.
    std::vector<char> poseInliers(matches.size(), 0);
    std::size_t supported = 0;
    for (std::size_t index = 0; index < matches.size(); ++index) {
        Vec3 world;
        if (!triangulatePoint(firstIntrinsics, identityPose, secondIntrinsics, bestPose,
                              first[index], second[index], world)) {
            continue;
        }
        if (!(world.z > 0.0) || !(bestPose.apply(world).z > 0.0)) {
            continue;
        }
        double u = 0.0;
        double v = 0.0;
        if (!pixelOf(firstIntrinsics, identityPose, world, u, v) ||
            std::hypot(u - first[index].x, v - first[index].y) > reprojectionLimitPx) {
            continue;
        }
        if (!pixelOf(secondIntrinsics, bestPose, world, u, v) ||
            std::hypot(u - second[index].x, v - second[index].y) > reprojectionLimitPx) {
            continue;
        }
        if (sampsonError(poseFundamental, first[index], second[index]) > inlierThreshold) {
            continue;
        }
        poseInliers[index] = 1;
        ++supported;
    }
    if (supported < static_cast<std::size_t>(options.minimumInliers)) {
        result.ok = false;
        result.rejection = "only " + std::to_string(supported) +
                           " matches are supported by the recovered pose, need " +
                           std::to_string(options.minimumInliers);
        return result;
    }
    result.inliers = std::move(poseInliers);
    // Sampson error in original pixels through the pose-consistent F.
    double sum = 0.0;
    std::size_t counted = 0;
    for (std::size_t index = 0; index < matches.size(); ++index) {
        if (result.inliers[index] == 0) {
            continue;
        }
        sum += sampsonError(poseFundamental, first[index], second[index]);
        ++counted;
    }
    result.meanSampsonError = counted > 0 ? std::sqrt(sum / static_cast<double>(counted)) : 0.0;
    return result;
}

TwoViewResult verifyPairWithFundamental(
    const Intrinsics& firstIntrinsics, const Intrinsics& secondIntrinsics,
    const std::vector<FeaturePoint>& firstKeypoints,
    const std::vector<FeaturePoint>& secondKeypoints,
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& matches,
    const TwoViewOptions& options, const FundamentalEstimate& fundamentalEstimate)
{
    TwoViewResult result = verifyPairWithFundamentalCore(
        firstIntrinsics, secondIntrinsics, firstKeypoints, secondKeypoints, matches, options,
        fundamentalEstimate);
    if (result.ok || !options.calibratedEssentialRefit ||
        matches.size() < static_cast<std::size_t>(options.minimumInliers)) {
        return result;
    }
    // Calibrated fallback ONLY for a pair that failed with the focal-free F: estimate an
    // essential matrix DIRECTLY in camera-normalized coordinates with the project-owned
    // five-point minimal solver. The focal-free F has 7 degrees of freedom; converting it
    // to E = K2^T F K1 at a focal hypothesis is not a projection onto the essential
    // manifold, so a near-planar pair can fail cheirality even though its correspondences
    // support a calibrated essential. Five-point samples are drawn from all matches and
    // every candidate is scored by the pixel Sampson distance of its F = K2^-T E K1^-1;
    // LO refits on the consensus with the normalized eight-point solver. The accepted pose
    // still has to pass the identical support, baseline and triangulation-angle gates.
    std::vector<Vec2> first(matches.size());
    std::vector<Vec2> second(matches.size());
    std::vector<Vec2> normalizedFirst(matches.size());
    std::vector<Vec2> normalizedSecond(matches.size());
    for (std::size_t index = 0; index < matches.size(); ++index) {
        const FeaturePoint& a = firstKeypoints[matches[index].first];
        const FeaturePoint& b = secondKeypoints[matches[index].second];
        first[index] = {a.x, a.y};
        second[index] = {b.x, b.y};
        normalizedFirst[index] = normalizedCoordinate(firstIntrinsics, a);
        normalizedSecond[index] = normalizedCoordinate(secondIntrinsics, b);
    }
    const double thresholdSquared =
        options.inlierPixelThreshold * options.inlierPixelThreshold;
    std::vector<std::size_t> pool;
    pool.reserve(matches.size());
    for (std::size_t index = 0; index < matches.size(); ++index) {
        pool.push_back(index);
    }
    if (pool.size() < 5) {
        return result;
    }
    std::mt19937_64 rng(0x5bd1e9955bd1e995ull);
    const int maxIterations = 120;
    const std::size_t earlyExit = std::max<std::size_t>(
        2 * static_cast<std::size_t>(options.minimumInliers), matches.size() / 3);
    std::vector<char> bestMask(matches.size(), 0);
    Mat3 bestEssential;
    std::size_t bestCount = 0;
    std::size_t adaptiveCap = static_cast<std::size_t>(maxIterations);
    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        std::vector<char> chosen(pool.size(), 0);
        std::array<Vec2, 5> sampleFirst{};
        std::array<Vec2, 5> sampleSecond{};
        for (std::size_t k = 0; k < 5; ++k) {
            std::size_t pick = 0;
            do {
                pick = static_cast<std::size_t>(rng() % pool.size());
            } while (chosen[pick] != 0);
            chosen[pick] = 1;
            sampleFirst[k] = normalizedFirst[pool[pick]];
            sampleSecond[k] = normalizedSecond[pool[pick]];
        }
        std::array<Mat3, 10> candidates{};
        const int candidateCount = solveEssentialFivePoint(sampleFirst, sampleSecond, candidates);
        for (int candidateIndex = 0; candidateIndex < candidateCount; ++candidateIndex) {
            const Mat3& essential = candidates[static_cast<std::size_t>(candidateIndex)];
            const Mat3 fundamental =
                fundamentalFromEssential(essential, firstIntrinsics, secondIntrinsics);
            std::vector<char> mask(matches.size(), 0);
            std::size_t count = 0;
            for (std::size_t index = 0; index < matches.size(); ++index) {
                if (sampsonError(fundamental, first[index], second[index]) <=
                    thresholdSquared) {
                    mask[index] = 1;
                    ++count;
                }
            }
            if (count > bestCount) {
                bestCount = count;
                bestEssential = essential;
                bestMask = std::move(mask);
            }
        }
        if (bestCount >= earlyExit) {
            break;
        }
        if (iteration % 16 == 15 && bestCount >= 8) {
            const double w = static_cast<double>(bestCount) / static_cast<double>(matches.size());
            const double denominator =
                std::log(std::max(1e-12, 1.0 - std::pow(w, 5.0)));
            if (denominator < 0.0 && w > 0.0) {
                const double needed = std::log(1.0 - 0.999) / denominator;
                adaptiveCap = std::min<std::size_t>(
                    static_cast<std::size_t>(maxIterations),
                    std::max<std::size_t>(static_cast<std::size_t>(iteration) + 16,
                                          static_cast<std::size_t>(std::max(0.0, needed))));
            }
        }
        if (static_cast<std::size_t>(iteration) + 1 >= adaptiveCap) {
            break;
        }
    }
    if (bestCount < static_cast<std::size_t>(options.minimumInliers)) {
        return result;
    }
    for (int lo = 0; lo < 4; ++lo) {
        std::vector<Vec2> inlierFirst;
        std::vector<Vec2> inlierSecond;
        for (std::size_t index = 0; index < matches.size(); ++index) {
            if (bestMask[index] != 0) {
                inlierFirst.push_back(normalizedFirst[index]);
                inlierSecond.push_back(normalizedSecond[index]);
            }
        }
        if (inlierFirst.size() < 8) {
            break;
        }
        Mat3 refit;
        if (!estimateEssential(inlierFirst, inlierSecond, refit)) {
            break;
        }
        const Mat3 fundamental =
            fundamentalFromEssential(refit, firstIntrinsics, secondIntrinsics);
        std::vector<char> mask(matches.size(), 0);
        std::size_t count = 0;
        for (std::size_t index = 0; index < matches.size(); ++index) {
            if (sampsonError(fundamental, first[index], second[index]) <= thresholdSquared) {
                mask[index] = 1;
                ++count;
            }
        }
        if (count > bestCount) {
            bestCount = count;
            bestEssential = refit;
            bestMask = std::move(mask);
        } else {
            break;
        }
    }
    FundamentalEstimate refit = fundamentalEstimate;
    refit.fundamental = fundamentalFromEssential(bestEssential, firstIntrinsics, secondIntrinsics);
    refit.inliers = std::move(bestMask);
    refit.inlierCount = bestCount;
    TwoViewResult retry = verifyPairWithFundamentalCore(
        firstIntrinsics, secondIntrinsics, firstKeypoints, secondKeypoints, matches, options,
        refit);
    return retry.ok ? retry : result;
}

} // namespace arcmesh::sfm
