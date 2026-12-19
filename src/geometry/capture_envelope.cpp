#include "geometry/capture_envelope.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace arcmesh {

namespace {

constexpr double kRadiansToDegrees = 57.2957795130823208768;
constexpr double kGoldenAngle = 2.3999632297286533222;

[[nodiscard]] std::string formatDegrees(double value)
{
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << value << " deg";
    return out.str();
}

} // namespace

Vec3 medianPoint(const std::vector<Vec3>& points)
{
    if (points.empty()) {
        return {};
    }
    std::vector<double> x(points.size());
    std::vector<double> y(points.size());
    std::vector<double> z(points.size());
    for (std::size_t index = 0; index < points.size(); ++index) {
        x[index] = points[index].x;
        y[index] = points[index].y;
        z[index] = points[index].z;
    }
    const std::size_t middle = points.size() / 2;
    const auto component = [middle](std::vector<double>& values) {
        std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle),
                         values.end());
        return values[middle];
    };
    return {component(x), component(y), component(z)};
}

CaptureEnvelopeMetrics measureCaptureCoverage(const std::vector<Vec3>& cameraCentres,
                                              const Vec3& objectCentre,
                                              std::uint32_t coverageGridCount)
{
    CaptureEnvelopeMetrics metrics;
    if (coverageGridCount == 0) {
        throw std::invalid_argument("coverageGridCount must be positive.");
    }
    std::vector<Vec3> directions;
    directions.reserve(cameraCentres.size());
    for (const Vec3& centre : cameraCentres) {
        const Vec3 offset = centre - objectCentre;
        const double length = norm(offset);
        if (!(length > 1e-12) || !std::isfinite(length)) {
            continue;
        }
        directions.push_back(offset / length);
    }
    metrics.views = directions.size();
    if (directions.size() < 2) {
        metrics.nearestNeighborMaxDeg = 180.0;
        metrics.coveringRadiusDeg = 180.0;
        return metrics;
    }

    double nearestMax = 0.0;
    for (std::size_t index = 0; index < directions.size(); ++index) {
        double best = -2.0;
        for (std::size_t other = 0; other < directions.size(); ++other) {
            if (other == index) {
                continue;
            }
            best = std::max(best, dot(directions[index], directions[other]));
        }
        nearestMax = std::max(nearestMax,
                              std::acos(std::clamp(best, -1.0, 1.0)) * kRadiansToDegrees);
    }
    metrics.nearestNeighborMaxDeg = nearestMax;

    double coverCosMinimum = 2.0;
    for (std::uint32_t grid = 0; grid < coverageGridCount; ++grid) {
        const double fraction =
            (static_cast<double>(grid) + 0.5) / static_cast<double>(coverageGridCount);
        const double z = 1.0 - 2.0 * fraction;
        const double radius = std::sqrt(std::max(0.0, 1.0 - z * z));
        const double phi = static_cast<double>(grid) * kGoldenAngle;
        const Vec3 direction{radius * std::cos(phi), z, radius * std::sin(phi)};
        double best = -2.0;
        for (const Vec3& camera : directions) {
            best = std::max(best, dot(direction, camera));
        }
        coverCosMinimum = std::min(coverCosMinimum, best);
    }
    metrics.coveringRadiusDeg =
        std::acos(std::clamp(coverCosMinimum, -1.0, 1.0)) * kRadiansToDegrees;
    return metrics;
}

bool captureEnvelopePasses(const CaptureEnvelopeMetrics& metrics,
                           const CaptureEnvelopeOptions& options, std::string* reason)
{
    if (options.minimumViews == 0) {
        throw std::invalid_argument("CaptureEnvelopeOptions::minimumViews must be positive.");
    }
    if (!(options.maximumNearestNeighborDeg > 0.0) ||
        !(options.maximumNearestNeighborDeg <= 180.0) ||
        !std::isfinite(options.maximumNearestNeighborDeg)) {
        throw std::invalid_argument(
            "CaptureEnvelopeOptions::maximumNearestNeighborDeg must be in (0, 180].");
    }
    if (!(options.maximumCoveringRadiusDeg > 0.0) ||
        !(options.maximumCoveringRadiusDeg <= 180.0) ||
        !std::isfinite(options.maximumCoveringRadiusDeg)) {
        throw std::invalid_argument(
            "CaptureEnvelopeOptions::maximumCoveringRadiusDeg must be in (0, 180].");
    }
    if (reason != nullptr) {
        reason->clear();
    }
    const auto fail = [reason](const std::string& text) {
        if (reason != nullptr) {
            *reason = text;
        }
        return false;
    };
    if (!std::isfinite(metrics.nearestNeighborMaxDeg) ||
        !std::isfinite(metrics.coveringRadiusDeg)) {
        return fail("capture coverage is not finite");
    }
    if (metrics.views < options.minimumViews) {
        return fail("registered views " + std::to_string(metrics.views) + " < minimum " +
                    std::to_string(options.minimumViews));
    }
    if (metrics.nearestNeighborMaxDeg > options.maximumNearestNeighborDeg) {
        return fail("nearest-neighbour angle " + formatDegrees(metrics.nearestNeighborMaxDeg) +
                    " > " + formatDegrees(options.maximumNearestNeighborDeg));
    }
    if (metrics.coveringRadiusDeg > options.maximumCoveringRadiusDeg) {
        return fail("unseen-cap covering radius " + formatDegrees(metrics.coveringRadiusDeg) +
                    " > " + formatDegrees(options.maximumCoveringRadiusDeg));
    }
    return true;
}

} // namespace arcmesh
