#include "geometry/surface_placement.h"

#include "geometry/camera.h"
#include "geometry/math.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace arcmesh {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Cyclic Jacobi eigendecomposition of a symmetric 3x3 matrix. Returns eigenvalues
// ascending and eigenvectors as columns.
void eigen3(double input[3][3], double values[3], double vectors[3][3])
{
    double a[3][3];
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            a[row][column] = input[row][column];
            vectors[row][column] = row == column ? 1.0 : 0.0;
        }
    }
    for (int iteration = 0; iteration < 64; ++iteration) {
        int p = 0;
        int q = 1;
        double largest = std::fabs(a[0][1]);
        for (int row = 0; row < 3; ++row) {
            for (int column = row + 1; column < 3; ++column) {
                if (std::fabs(a[row][column]) > largest) {
                    largest = std::fabs(a[row][column]);
                    p = row;
                    q = column;
                }
            }
        }
        if (largest < 1e-14) {
            break;
        }
        const double theta =
            0.5 * std::atan2(2.0 * a[p][q], a[q][q] - a[p][p]);
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        for (int row = 0; row < 3; ++row) {
            const double arp = a[row][p];
            const double arq = a[row][q];
            a[row][p] = c * arp - s * arq;
            a[row][q] = s * arp + c * arq;
        }
        for (int column = 0; column < 3; ++column) {
            const double apc = a[p][column];
            const double aqc = a[q][column];
            a[p][column] = c * apc - s * aqc;
            a[q][column] = s * apc + c * aqc;
        }
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for (int row = 0; row < 3; ++row) {
            const double vrp = vectors[row][p];
            const double vrq = vectors[row][q];
            vectors[row][p] = c * vrp - s * vrq;
            vectors[row][q] = s * vrp + c * vrq;
        }
    }
    for (int index = 0; index < 3; ++index) {
        values[index] = a[index][index];
    }
    for (int first = 0; first < 3; ++first) {
        for (int second = first + 1; second < 3; ++second) {
            if (values[second] < values[first]) {
                std::swap(values[first], values[second]);
                for (int row = 0; row < 3; ++row) {
                    std::swap(vectors[row][first], vectors[row][second]);
                }
            }
        }
    }
}

} // namespace

SurfacePlacementStats applySurfacePlacement(Mesh& mesh,
                                            const std::vector<PlacementDepthView>& views,
                                            double voxelSize,
                                            const SurfacePlacementOptions& options)
{
    SurfacePlacementStats stats;
    stats.vertices = mesh.vertices.size();
    if (!(voxelSize > 0.0) || views.empty()) {
        return stats;
    }
    const auto start = std::chrono::steady_clock::now();
    double correctionSum = 0.0;
    for (MeshVertex& vertex : mesh.vertices) {
        const Vec3 original = vertex.position;
        const Vec3 originalNormal = vertex.normal;
        std::vector<Vec3> points;
        std::vector<Vec3> rays;
        points.reserve(views.size());
        rays.reserve(views.size());
        for (const PlacementDepthView& view : views) {
            if (view.pixels == nullptr || view.width != view.camera.width ||
                view.height != view.camera.height) {
                continue;
            }
            const ProjectedPoint projected = project(view.camera, original);
            if (!projected.valid || projected.depth <= 1e-9) {
                continue;
            }
            const auto u = static_cast<std::int64_t>(std::llround(projected.u));
            const auto v = static_cast<std::int64_t>(std::llround(projected.v));
            if (u < 0 || v < 0 || u >= static_cast<std::int64_t>(view.width) ||
                v >= static_cast<std::int64_t>(view.height)) {
                continue;
            }
            const SweepPixel& pixel =
                view.pixels[static_cast<std::size_t>(v) * view.width +
                            static_cast<std::size_t>(u)];
            if (!pixel.valid || !(pixel.depth > 0.0)) {
                continue;
            }
            const double residual = pixel.depth - projected.depth;
            if (!(std::fabs(residual) <=
                  options.maximumDepthResidualVoxels * voxelSize)) {
                continue;
            }
            const Vec3 center = view.camera.worldToCamera.center();
            const Vec3 offset = original - center;
            const double rayLength = norm(offset);
            if (!(rayLength > 1e-12)) {
                continue;
            }
            const Vec3 point =
                center + offset * (pixel.depth / projected.depth);
            if (!isFinite(point)) {
                continue;
            }
            points.push_back(point);
            rays.push_back(offset * (1.0 / rayLength));
        }
        if (static_cast<int>(points.size()) < options.minimumSupport) {
            ++stats.rejectedSupport;
            continue;
        }
        ++stats.candidates;
        double maximumAngle = 0.0;
        for (std::size_t first = 0; first < rays.size(); ++first) {
            for (std::size_t second = first + 1; second < rays.size(); ++second) {
                const double cosine =
                    std::clamp(dot(rays[first], rays[second]), -1.0, 1.0);
                maximumAngle = std::max(
                    maximumAngle, std::acos(cosine) * 180.0 / kPi);
            }
        }
        if (maximumAngle < options.minimumSeparationDeg) {
            ++stats.rejectedSeparation;
            continue;
        }
        Vec3 centroid{0.0, 0.0, 0.0};
        for (const Vec3& point : points) {
            centroid = centroid + point;
        }
        centroid = centroid * (1.0 / static_cast<double>(points.size()));
        double covariance[3][3] = {};
        for (const Vec3& point : points) {
            const Vec3 delta = point - centroid;
            covariance[0][0] += delta.x * delta.x;
            covariance[0][1] += delta.x * delta.y;
            covariance[0][2] += delta.x * delta.z;
            covariance[1][1] += delta.y * delta.y;
            covariance[1][2] += delta.y * delta.z;
            covariance[2][2] += delta.z * delta.z;
        }
        const double count = static_cast<double>(points.size());
        covariance[0][0] /= count;
        covariance[0][1] /= count;
        covariance[0][2] /= count;
        covariance[1][1] /= count;
        covariance[1][2] /= count;
        covariance[2][2] /= count;
        covariance[1][0] = covariance[0][1];
        covariance[2][0] = covariance[0][2];
        covariance[2][1] = covariance[1][2];
        double values[3];
        double vectors[3][3];
        eigen3(covariance, values, vectors);
        Vec3 normal{vectors[0][0], vectors[1][0], vectors[2][0]};
        if (norm(normal) <= 1e-12) {
            ++stats.rejectedPlane;
            continue;
        }
        normal = normalized(normal);
        if (dot(normal, originalNormal) < 0.0) {
            normal = normal * -1.0;
        }
        const double planeRms = std::sqrt(std::max(0.0, values[0]));
        if (!(planeRms <= options.maximumPlaneResidualVoxels * voxelSize)) {
            ++stats.rejectedPlane;
            continue;
        }
        if (dot(normal, originalNormal) < options.minimumNormalAlignment) {
            ++stats.rejectedNormal;
            continue;
        }
        const double delta = dot(normal, centroid - original);
        if (std::fabs(delta) > options.maximumCorrectionVoxels * voxelSize) {
            ++stats.rejectedCorrection;
            continue;
        }
        if (std::fabs(delta) < options.minimumCorrectionVoxels * voxelSize) {
            ++stats.rejectedCorrection;
            continue;
        }
        vertex.position = original + normal * delta;
        vertex.normal = normal;
        ++stats.corrected;
        const double correction = std::fabs(delta) / voxelSize;
        correctionSum += correction;
        stats.maxCorrectionVoxels =
            std::max(stats.maxCorrectionVoxels, correction);
    }
    stats.meanAbsCorrectionVoxels =
        stats.corrected > 0 ? correctionSum / static_cast<double>(stats.corrected) : 0.0;
    stats.seconds = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - start)
                        .count();
    return stats;
}

} // namespace arcmesh
