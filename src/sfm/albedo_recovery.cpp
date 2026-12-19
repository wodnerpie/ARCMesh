#include "sfm/albedo_recovery.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <numeric>
#include <vector>

namespace arcmesh::sfm {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kLumR = 0.2126;
constexpr double kLumG = 0.7152;
constexpr double kLumB = 0.0722;
constexpr double kMinLogValue = 1e-6;

[[nodiscard]] double clampValue(double value, double low, double high)
{
    return std::min(std::max(value, low), high);
}

[[nodiscard]] Vec3 directionFromAngles(double theta, double phi)
{
    const double st = std::sin(theta);
    return {st * std::cos(phi), std::cos(theta), st * std::sin(phi)};
}

[[nodiscard]] double angleTheta(const Vec3& direction)
{
    return std::acos(clampValue(direction.y, -1.0, 1.0));
}

[[nodiscard]] double anglePhi(const Vec3& direction)
{
    return std::atan2(direction.z, direction.x);
}

// Deterministic quasi-uniform directions on the sphere for shading maxima.
[[nodiscard]] const std::vector<Vec3>& unitSphereDirections()
{
    static const std::vector<Vec3> directions = [] {
        constexpr std::size_t count = 4096;
        std::vector<Vec3> result;
        result.reserve(count);
        for (std::size_t index = 0; index < count; ++index) {
            const double i = static_cast<double>(index) + 0.5;
            const double z = 1.0 - 2.0 * i / static_cast<double>(count);
            const double radius = std::sqrt(std::max(0.0, 1.0 - z * z));
            const double phi = i * 2.39996322972865332;
            result.push_back({radius * std::cos(phi), z, radius * std::sin(phi)});
        }
        return result;
    }();
    return directions;
}

// ---------------------------------------------------------------------------------------
// Small dense Levenberg-Marquardt / Huber-IRLS solver with box bounds.
// ---------------------------------------------------------------------------------------
template <class ResidualFunction>
[[nodiscard]] std::vector<double> lmOptimize(std::vector<double> x,
                                             const std::vector<double>& lower,
                                             const std::vector<double>& upper,
                                             ResidualFunction&& evaluate,
                                             std::size_t residualCount, int maxIterations,
                                             bool huber, double huberDelta)
{
    const std::size_t parameterCount = x.size();
    auto costOf = [huber, huberDelta](const std::vector<double>& r) {
        double total = 0.0;
        for (const double value : r) {
            const double a = std::fabs(value);
            if (!std::isfinite(a)) {
                return std::numeric_limits<double>::infinity();
            }
            total += huber && a > huberDelta ? huberDelta * (a - 0.5 * huberDelta)
                                             : 0.5 * a * a;
        }
        return total;
    };
    std::vector<double> residuals(residualCount, 0.0);
    evaluate(x, residuals);
    double cost = costOf(residuals);
    if (!(cost < std::numeric_limits<double>::infinity())) {
        return x;
    }
    double damping = 1e-4;
    std::vector<double> shifted(residualCount, 0.0);
    std::vector<double> jacobian(residualCount * parameterCount, 0.0);
    std::vector<double> normal(parameterCount * parameterCount, 0.0);
    std::vector<double> gradient(parameterCount, 0.0);
    std::vector<double> step(parameterCount, 0.0);
    std::vector<double> candidate(parameterCount, 0.0);
    std::vector<double> candidateResiduals(residualCount, 0.0);

    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        // Finite-difference Jacobian; one-sided with a bound-aware direction.
        for (std::size_t p = 0; p < parameterCount; ++p) {
            const double hBase = 1e-6 * std::max(1.0, std::fabs(x[p]));
            double forward = x[p] + hBase;
            double signedStep = hBase;
            if (forward > upper[p]) {
                forward = x[p] - hBase;
                signedStep = -hBase;
            }
            forward = clampValue(forward, lower[p], upper[p]);
            double actual = forward - x[p];
            if (std::fabs(actual) < 1e-14) {
                actual = signedStep;
                forward = clampValue(x[p] + actual, lower[p], upper[p]);
                actual = forward - x[p];
            }
            std::vector<double> perturbed = x;
            perturbed[p] = forward;
            evaluate(perturbed, shifted);
            if (std::fabs(actual) < 1e-15) {
                for (std::size_t i = 0; i < residualCount; ++i) {
                    jacobian[i * parameterCount + p] = 0.0;
                }
            } else {
                for (std::size_t i = 0; i < residualCount; ++i) {
                    jacobian[i * parameterCount + p] = (shifted[i] - residuals[i]) / actual;
                }
            }
        }
        std::fill(normal.begin(), normal.end(), 0.0);
        std::fill(gradient.begin(), gradient.end(), 0.0);
        for (std::size_t i = 0; i < residualCount; ++i) {
            const double r = residuals[i];
            const double a = std::fabs(r);
            const double weight = huber && a > huberDelta ? huberDelta / a : 1.0;
            const double* row = jacobian.data() + i * parameterCount;
            for (std::size_t p = 0; p < parameterCount; ++p) {
                gradient[p] += weight * row[p] * r;
                for (std::size_t q = p; q < parameterCount; ++q) {
                    normal[p * parameterCount + q] += weight * row[p] * row[q];
                }
            }
        }
        for (std::size_t p = 0; p < parameterCount; ++p) {
            for (std::size_t q = 0; q < p; ++q) {
                normal[p * parameterCount + q] = normal[q * parameterCount + p];
            }
        }
        bool accepted = false;
        for (int trial = 0; trial < 12 && !accepted; ++trial) {
            std::vector<double> a = normal;
            std::vector<double> b(parameterCount, 0.0);
            for (std::size_t p = 0; p < parameterCount; ++p) {
                a[p * parameterCount + p] += damping * (normal[p * parameterCount + p] + 1e-8);
                b[p] = -gradient[p];
            }
            // Gaussian elimination with partial pivoting.
            bool singular = false;
            for (std::size_t column = 0; column < parameterCount; ++column) {
                std::size_t pivot = column;
                double best = std::fabs(a[column * parameterCount + column]);
                for (std::size_t row = column + 1; row < parameterCount; ++row) {
                    const double value = std::fabs(a[row * parameterCount + column]);
                    if (value > best) {
                        best = value;
                        pivot = row;
                    }
                }
                if (!(best > 1e-18)) {
                    singular = true;
                    break;
                }
                if (pivot != column) {
                    for (std::size_t k = 0; k < parameterCount; ++k) {
                        std::swap(a[column * parameterCount + k], a[pivot * parameterCount + k]);
                    }
                    std::swap(b[column], b[pivot]);
                }
                const double diagonal = a[column * parameterCount + column];
                for (std::size_t row = column + 1; row < parameterCount; ++row) {
                    const double factor = a[row * parameterCount + column] / diagonal;
                    if (factor == 0.0) {
                        continue;
                    }
                    for (std::size_t k = column; k < parameterCount; ++k) {
                        a[row * parameterCount + k] -= factor * a[column * parameterCount + k];
                    }
                    b[row] -= factor * b[column];
                }
            }
            if (singular) {
                damping *= 10.0;
                continue;
            }
            for (std::size_t row = parameterCount; row-- > 0;) {
                double value = b[row];
                for (std::size_t k = row + 1; k < parameterCount; ++k) {
                    value -= a[row * parameterCount + k] * step[k];
                }
                step[row] = value / a[row * parameterCount + row];
            }
            double stepNorm = 0.0;
            double xNorm = 0.0;
            for (std::size_t p = 0; p < parameterCount; ++p) {
                candidate[p] = clampValue(x[p] + step[p], lower[p], upper[p]);
                stepNorm += (candidate[p] - x[p]) * (candidate[p] - x[p]);
                xNorm += x[p] * x[p];
            }
            evaluate(candidate, candidateResiduals);
            const double candidateCost = costOf(candidateResiduals);
            if (candidateCost < cost) {
                const double improvement = cost - candidateCost;
                x = candidate;
                residuals = candidateResiduals;
                cost = candidateCost;
                damping = std::max(damping / 3.0, 1e-10);
                accepted = true;
                if (improvement <= 1e-11 * (1.0 + cost) &&
                    stepNorm <= 1e-16 * (1.0 + xNorm)) {
                    return x;
                }
            } else {
                damping = std::min(damping * 10.0, 1e12);
            }
        }
        if (!accepted) {
            break;
        }
    }
    return x;
}

// ---------------------------------------------------------------------------------------
// Observation preparation: robust white-balance/chroma gains and valid masks.
// ---------------------------------------------------------------------------------------
struct Prepared {
    std::size_t S = 0;
    std::size_t V = 0;
    std::vector<double> logO;   // S*V*3 raw log RGB
    std::vector<double> logOg;  // S*V*3 after chroma gains
    std::vector<double> y;      // S*V log luminance after chroma gains
    std::vector<double> r2;     // S*V
    std::vector<double> ndv;    // S*V
    std::vector<std::uint8_t> baseValid;
    std::vector<std::uint8_t> valid;
    std::vector<double> chromaGain; // V*3
    std::vector<double> cameraNormals; // S*V*3
};

void computeChromaGains(const AlbedoRecoveryInput& input, const AlbedoRecoveryOptions& options,
                        Prepared& p)
{
    const std::size_t S = p.S;
    const std::size_t V = p.V;
    const std::size_t N = S * V;
    std::vector<double> g(static_cast<std::size_t>(V) * 3, 0.0);
    std::vector<std::uint8_t> valid = p.baseValid;
    std::vector<double> chroma(N * 3, 0.0);
    std::vector<double> median(static_cast<std::size_t>(S) * 3, 0.0);
    std::vector<double> m(N * 3, 0.0);
    std::vector<double> a(static_cast<std::size_t>(S) * 3, 0.0);
    std::vector<double> values;
    values.reserve(V);
    const int iterations = std::max(1, options.chromaIterations);
    for (int iteration = 0; iteration < iterations; ++iteration) {
        // Chromaticity from logO - g.
        for (std::size_t idx = 0; idx < N; ++idx) {
            const std::size_t v = idx % V;
            const std::size_t s = idx / V;
            const double r = p.logO[idx * 3 + 0] - g[v * 3 + 0];
            const double gr = p.logO[idx * 3 + 1] - g[v * 3 + 1];
            const double b = p.logO[idx * 3 + 2] - g[v * 3 + 2];
            const double mx = std::max(r, std::max(gr, b));
            const double er = std::exp(r - mx);
            const double eg = std::exp(gr - mx);
            const double eb = std::exp(b - mx);
            const double sum = std::max(er + eg + eb, 1e-12);
            chroma[idx * 3 + 0] = er / sum;
            chroma[idx * 3 + 1] = eg / sum;
            chroma[idx * 3 + 2] = eb / sum;
            static_cast<void>(s);
        }
        // Per-sample median chromaticity across currently valid views.
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t c = 0; c < 3; ++c) {
                values.clear();
                for (std::size_t v = 0; v < V; ++v) {
                    const std::size_t idx = s * V + v;
                    if (valid[idx] != 0) {
                        values.push_back(chroma[idx * 3 + c]);
                    }
                }
                if (values.empty()) {
                    median[s * 3 + c] = 0.0;
                } else {
                    const std::size_t mid = values.size() / 2;
                    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid),
                                     values.end());
                    double med = values[mid];
                    if (values.size() % 2 == 0) {
                        const double upper = med;
                        std::nth_element(values.begin(),
                                         values.begin() + static_cast<std::ptrdiff_t>(mid - 1),
                                         values.end());
                        med = 0.5 * (values[mid - 1] + upper);
                    }
                    median[s * 3 + c] = med;
                }
            }
        }
        std::size_t validCount = 0;
        for (std::size_t idx = 0; idx < N; ++idx) {
            if (p.baseValid[idx] == 0) {
                valid[idx] = 0;
                continue;
            }
            const std::size_t s = idx / V;
            const double distance = std::fabs(chroma[idx * 3 + 0] - median[s * 3 + 0]) +
                                    std::fabs(chroma[idx * 3 + 1] - median[s * 3 + 1]) +
                                    std::fabs(chroma[idx * 3 + 2] - median[s * 3 + 2]);
            valid[idx] = distance < options.chromaTolerance ? 1 : 0;
            validCount += valid[idx];
        }
        static_cast<void>(validCount);
        // Alternate least squares on log chromaticity.
        for (std::size_t idx = 0; idx < N; ++idx) {
            const double mean = (p.logO[idx * 3 + 0] + p.logO[idx * 3 + 1] + p.logO[idx * 3 + 2]) / 3.0;
            m[idx * 3 + 0] = p.logO[idx * 3 + 0] - mean;
            m[idx * 3 + 1] = p.logO[idx * 3 + 1] - mean;
            m[idx * 3 + 2] = p.logO[idx * 3 + 2] - mean;
        }
        for (int inner = 0; inner < 8; ++inner) {
            for (std::size_t s = 0; s < S; ++s) {
                for (std::size_t c = 0; c < 3; ++c) {
                    double sum = 0.0;
                    double weightSum = 0.0;
                    for (std::size_t v = 0; v < V; ++v) {
                        const std::size_t idx = s * V + v;
                        if (valid[idx] == 0) {
                            continue;
                        }
                        sum += m[idx * 3 + c] - g[v * 3 + c];
                        weightSum += 1.0;
                    }
                    a[s * 3 + c] = weightSum > 0.0 ? sum / weightSum : 0.0;
                }
            }
            for (std::size_t c = 0; c < 3; ++c) {
                std::vector<double> viewGain(V, 0.0);
                double sumAll = 0.0;
                for (std::size_t v = 0; v < V; ++v) {
                    double sum = 0.0;
                    double weightSum = 0.0;
                    for (std::size_t s = 0; s < S; ++s) {
                        const std::size_t idx = s * V + v;
                        if (valid[idx] == 0) {
                            continue;
                        }
                        sum += m[idx * 3 + c] - a[s * 3 + c];
                        weightSum += 1.0;
                    }
                    viewGain[v] = weightSum > 0.0 ? sum / weightSum : 0.0;
                    sumAll += viewGain[v];
                }
                const double meanGain = V > 0 ? sumAll / static_cast<double>(V) : 0.0;
                for (std::size_t v = 0; v < V; ++v) {
                    g[v * 3 + c] = viewGain[v] - meanGain;
                }
            }
        }
    }
    // Restore samples that lost every view to their base validity.
    for (std::size_t s = 0; s < S; ++s) {
        bool any = false;
        for (std::size_t v = 0; v < V; ++v) {
            any = any || valid[s * V + v] != 0;
        }
        if (!any) {
            for (std::size_t v = 0; v < V; ++v) {
                valid[s * V + v] = p.baseValid[s * V + v];
            }
        }
    }
    p.valid = std::move(valid);
    p.chromaGain = std::move(g);
    for (std::size_t idx = 0; idx < N; ++idx) {
        const std::size_t v = idx % V;
        for (int c = 0; c < 3; ++c) {
            p.logOg[idx * 3 + c] = p.logO[idx * 3 + c] - p.chromaGain[v * 3 + c];
        }
        const double r = std::exp(std::min(50.0, p.logOg[idx * 3 + 0]));
        const double gr = std::exp(std::min(50.0, p.logOg[idx * 3 + 1]));
        const double b = std::exp(std::min(50.0, p.logOg[idx * 3 + 2]));
        const double luminance = std::max(kLumR * r + kLumG * gr + kLumB * b, kMinLogValue);
        p.y[idx] = std::log(luminance);
    }
}

// Per-sample trimmed mean over views of a scalar field. Values are sorted
// ascending and the lowest ceil(keep * count) are averaged, which rejects the
// positive specular tail.
void trimmedMeanViews(const std::vector<double>& field, const std::vector<std::uint8_t>& valid,
                      std::size_t S, std::size_t V, int keepNumerator, int keepDenominator,
                      std::vector<double>& out)
{
    out.assign(S, 0.0);
    std::vector<double> values;
    values.reserve(V);
    for (std::size_t s = 0; s < S; ++s) {
        values.clear();
        for (std::size_t v = 0; v < V; ++v) {
            const std::size_t idx = s * V + v;
            if (valid[idx] != 0) {
                values.push_back(field[idx]);
            }
        }
        if (values.empty()) {
            continue;
        }
        std::sort(values.begin(), values.end());
        double fraction = static_cast<double>(keepNumerator) /
                          static_cast<double>(std::max(keepDenominator, 1));
        fraction = clampValue(fraction, 0.0, 1.0);
        const std::size_t keep = std::min(
            values.size(), std::max<std::size_t>(
                               1, static_cast<std::size_t>(std::ceil(
                                      static_cast<double>(values.size()) * fraction))));
        double sum = 0.0;
        for (std::size_t i = 0; i < keep; ++i) {
            sum += values[i];
        }
        out[s] = sum / static_cast<double>(keep);
    }
}

void trimmedMeanViews3(const std::vector<double>& field, const std::vector<std::uint8_t>& valid,
                       std::size_t S, std::size_t V, int keepNumerator, int keepDenominator,
                       std::vector<double>& out)
{
    out.assign(S * 3, 0.0);
    std::vector<double> values;
    values.reserve(V);
    for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t c = 0; c < 3; ++c) {
            values.clear();
            for (std::size_t v = 0; v < V; ++v) {
                const std::size_t idx = s * V + v;
                if (valid[idx] != 0) {
                    values.push_back(field[idx * 3 + c]);
                }
            }
            if (values.empty()) {
                continue;
            }
            std::sort(values.begin(), values.end());
            double fraction = static_cast<double>(keepNumerator) /
                              static_cast<double>(std::max(keepDenominator, 1));
            fraction = clampValue(fraction, 0.0, 1.0);
            const std::size_t keep = std::min(
                values.size(), std::max<std::size_t>(
                                   1, static_cast<std::size_t>(std::ceil(
                                          static_cast<double>(values.size()) * fraction))));
            double sum = 0.0;
            for (std::size_t i = 0; i < keep; ++i) {
                sum += values[i];
            }
            out[s * 3 + c] = sum / static_cast<double>(keep);
        }
    }
}

// Symmetric trimmed mean over valid views: drops the extreme tails so positive
// specular outliers are rejected without the downward bias a one-sided trim
// acquires when per-view observations carry projection noise.
void symmetricTrimmedMeanViews(const std::vector<double>& field,
                               const std::vector<std::uint8_t>& valid, std::size_t S,
                               std::size_t V, double dropFraction, std::vector<double>& out)
{
    out.assign(S, 0.0);
    std::vector<double> values;
    values.reserve(V);
    for (std::size_t s = 0; s < S; ++s) {
        values.clear();
        for (std::size_t v = 0; v < V; ++v) {
            const std::size_t idx = s * V + v;
            if (valid[idx] != 0) {
                values.push_back(field[idx]);
            }
        }
        if (values.empty()) {
            continue;
        }
        std::sort(values.begin(), values.end());
        const std::size_t drop = static_cast<std::size_t>(
            static_cast<double>(values.size()) * clampValue(dropFraction, 0.0, 0.45));
        const std::size_t begin = std::min(drop, values.size() - 1);
        const std::size_t end = std::max(begin + 1, values.size() - drop);
        double sum = 0.0;
        for (std::size_t i = begin; i < end; ++i) {
            sum += values[i];
        }
        out[s] = sum / static_cast<double>(end - begin);
    }
}

void symmetricTrimmedMeanViews3(const std::vector<double>& field,
                                const std::vector<std::uint8_t>& valid, std::size_t S,
                                std::size_t V, double dropFraction,
                                std::vector<double>& out)
{
    out.assign(S * 3, 0.0);
    std::vector<double> values;
    values.reserve(V);
    for (std::size_t s = 0; s < S; ++s) {
        for (int c = 0; c < 3; ++c) {
            values.clear();
            for (std::size_t v = 0; v < V; ++v) {
                const std::size_t idx = s * V + v;
                if (valid[idx] != 0) {
                    values.push_back(field[idx * 3 + static_cast<std::size_t>(c)]);
                }
            }
            if (values.empty()) {
                continue;
            }
            std::sort(values.begin(), values.end());
            const std::size_t drop = static_cast<std::size_t>(
                static_cast<double>(values.size()) * clampValue(dropFraction, 0.0, 0.45));
            const std::size_t begin = std::min(drop, values.size() - 1);
            const std::size_t end = std::max(begin + 1, values.size() - drop);
            double sum = 0.0;
            for (std::size_t i = begin; i < end; ++i) {
                sum += values[i];
            }
            out[s * 3 + static_cast<std::size_t>(c)] = sum / static_cast<double>(end - begin);
        }
    }
}

// Per-view robust residual offset (exposure), recentred to mean zero.
void updateExposure(const std::vector<double>& residual, const std::vector<std::uint8_t>& valid,
                    std::size_t S, std::size_t V, std::vector<double>& exposure)
{
    exposure.assign(V, 0.0);
    std::vector<double> values;
    values.reserve(S);
    double mean = 0.0;
    for (std::size_t v = 0; v < V; ++v) {
        values.clear();
        for (std::size_t s = 0; s < S; ++s) {
            const std::size_t idx = s * V + v;
            if (valid[idx] != 0) {
                values.push_back(residual[idx]);
            }
        }
        if (values.empty()) {
            continue;
        }
        std::sort(values.begin(), values.end());
        const std::size_t keep =
            std::max<std::size_t>(1, static_cast<std::size_t>(
                                         static_cast<double>(values.size()) * 0.9));
        double sum = 0.0;
        for (std::size_t i = 0; i < std::min(keep, values.size()); ++i) {
            sum += values[i];
        }
        exposure[v] = sum / static_cast<double>(std::min(keep, values.size()));
        mean += exposure[v];
    }
    if (V > 0) {
        mean /= static_cast<double>(V);
        for (double& value : exposure) {
            value -= mean;
        }
    }
}

// Symmetric robust per-view exposure offset: removes view-level exposure drift
// without trimming one tail of the residual distribution.
void updateExposureSymmetric(const std::vector<double>& residual,
                             const std::vector<std::uint8_t>& valid, std::size_t S,
                             std::size_t V, std::vector<double>& exposure)
{
    exposure.assign(V, 0.0);
    std::vector<double> values;
    values.reserve(S);
    double mean = 0.0;
    for (std::size_t v = 0; v < V; ++v) {
        values.clear();
        for (std::size_t s = 0; s < S; ++s) {
            const std::size_t idx = s * V + v;
            if (valid[idx] != 0) {
                values.push_back(residual[idx]);
            }
        }
        if (values.empty()) {
            continue;
        }
        std::sort(values.begin(), values.end());
        const std::size_t drop = static_cast<std::size_t>(static_cast<double>(values.size()) * 0.1);
        const std::size_t begin = std::min(drop, values.size() - 1);
        const std::size_t end = std::max(begin + 1, values.size() - drop);
        double sum = 0.0;
        for (std::size_t i = begin; i < end; ++i) {
            sum += values[i];
        }
        exposure[v] = sum / static_cast<double>(end - begin);
        mean += exposure[v];
    }
    if (V > 0) {
        mean /= static_cast<double>(V);
        for (double& value : exposure) {
            value -= mean;
        }
    }
}

[[nodiscard]] double logFalloff(double vignette, double radialSquared)
{
    return std::log(clampValue(1.0 - vignette * radialSquared, 0.05, 2.0));
}

// Robust one-dimensional fit of the radial vignette coefficient. The residual
// must already exclude the falloff term.
[[nodiscard]] double fitVignette(const std::vector<double>& residual,
                                 const std::vector<std::uint8_t>& valid,
                                 const std::vector<double>& r2, std::size_t S, std::size_t V)
{
    // Collect a deterministic subset of valid observations (first 1200 samples).
    struct Entry {
        double residual;
        double radial;
    };
    std::vector<Entry> entries;
    entries.reserve(1200 * V);
    const std::size_t rows = std::min<std::size_t>(S, 1200);
    for (std::size_t s = 0; s < rows; ++s) {
        for (std::size_t v = 0; v < V; ++v) {
            const std::size_t idx = s * V + v;
            if (valid[idx] != 0) {
                entries.push_back({residual[idx], r2[idx]});
            }
        }
    }
    if (entries.empty()) {
        return 0.0;
    }
    std::vector<double> diffs(entries.size(), 0.0);
    const auto objective = [&entries, &diffs](double vignette) {
        for (std::size_t i = 0; i < entries.size(); ++i) {
            diffs[i] = entries[i].residual - logFalloff(vignette, entries[i].radial);
        }
        const std::size_t mid = diffs.size() / 2;
        std::vector<double> copy = diffs;
        std::nth_element(copy.begin(), copy.begin() + static_cast<std::ptrdiff_t>(mid), copy.end());
        double median = copy[mid];
        if (copy.size() % 2 == 0) {
            const double upper = median;
            std::nth_element(copy.begin(), copy.begin() + static_cast<std::ptrdiff_t>(mid - 1),
                             copy.end());
            median = 0.5 * (copy[mid - 1] + upper);
        }
        double total = 0.0;
        for (const double value : diffs) {
            total += std::min(std::fabs(value - median), 0.25);
        }
        return total / static_cast<double>(diffs.size());
    };
    // Golden-section search on [0, 0.6].
    double low = 0.0;
    double high = 0.6;
    const double ratio = 0.6180339887498949;
    double c = high - ratio * (high - low);
    double d = low + ratio * (high - low);
    double fc = objective(c);
    double fd = objective(d);
    for (int iteration = 0; iteration < 28; ++iteration) {
        if (fc < fd) {
            high = d;
            d = c;
            fd = fc;
            c = high - ratio * (high - low);
            fc = objective(c);
        } else {
            low = c;
            c = d;
            fc = fd;
            d = low + ratio * (high - low);
            fd = objective(d);
        }
    }
    const double best = 0.5 * (low + high);
    return clampValue(best, 0.0, 0.6);
}

void refreshFalloff(std::vector<double>& logfall, double vignette, const std::vector<double>& r2)
{
    logfall.resize(r2.size());
    for (std::size_t idx = 0; idx < r2.size(); ++idx) {
        logfall[idx] = logFalloff(vignette, r2[idx]);
    }
}

// ---------------------------------------------------------------------------------------
// World-fixed directional-light fits.
// ---------------------------------------------------------------------------------------
struct WorldFit {
    std::vector<double> logfUnit; // S
    double ambient = 0.0;
    double intensity1 = 0.0;
    double intensity2 = 0.0;
    Vec3 light1{};
    Vec3 light2{};
    double contrast = 0.0;
    double fitValue = std::numeric_limits<double>::infinity();
    double rawMax = 1.0;
    double share1 = 0.0;
    double share2 = 0.0;
    double mu = 0.0;
};

[[nodiscard]] WorldFit fitWorldOneLight(const std::vector<double>& yp,
                                        const std::vector<Vec3>& normals)
{
    const std::size_t S = yp.size();
    double meanYp = 0.0;
    for (const double value : yp) {
        meanYp += value;
    }
    meanYp = S > 0 ? meanYp / static_cast<double>(S) : 0.0;
    static const std::array<std::array<double, 2>, 14> starts = {{
        {0.9, 0.3}, {0.5, 0.0}, {0.9, 1.57}, {0.9, -1.57}, {0.9, 3.14}, {1.4, 0.8},
        {1.4, -0.8}, {1.4, 2.4}, {1.4, -2.4}, {2.2, 0.0}, {2.2, 1.57}, {2.2, -1.57},
        {2.6, 0.8}, {2.6, -0.8},
    }};
    const std::vector<double> lower = {-8.0, -4.0, -6.0, 0.05, -12.0};
    const std::vector<double> upper = {8.0, 1.5, 1.5, kPi - 0.05, 12.0};
    std::vector<double> residual(S, 0.0);
    const auto evaluate = [&](const std::vector<double>& x, std::vector<double>& r) {
        const double ambient = std::exp(x[1]);
        const double intensity = std::exp(x[2]);
        const Vec3 light = directionFromAngles(x[3], x[4]);
        for (std::size_t i = 0; i < S; ++i) {
            double shade = ambient + intensity * std::max(0.0, dot(normals[i], light));
            shade = std::max(shade, 1e-4);
            r[i] = yp[i] - (x[0] + std::log(shade));
        }
    };
    std::vector<double> bestX;
    double bestValue = std::numeric_limits<double>::infinity();
    for (const auto& start : starts) {
        std::vector<double> x = {meanYp - std::log(0.75), std::log(0.75), std::log(0.25),
                                 start[0], start[1]};
        x = lmOptimize(x, lower, upper, evaluate, S, 100, true, 0.5);
        evaluate(x, residual);
        double value = 0.0;
        for (const double r : residual) {
            value += std::min(std::fabs(r), 0.5);
        }
        value /= static_cast<double>(S);
        if (value < bestValue) {
            bestValue = value;
            bestX = x;
        }
    }
    WorldFit fit;
    fit.fitValue = bestValue;
    fit.mu = bestX[0];
    fit.ambient = std::exp(bestX[1]);
    fit.intensity1 = std::exp(bestX[2]);
    fit.light1 = directionFromAngles(bestX[3], bestX[4]);
    fit.contrast = fit.intensity1 / (fit.ambient + fit.intensity1);
    double maxShade = 0.0;
    for (const Vec3& direction : unitSphereDirections()) {
        maxShade = std::max(maxShade,
                            fit.ambient + fit.intensity1 * std::max(0.0, dot(direction, fit.light1)));
    }
    fit.rawMax = std::max(maxShade, 1e-6);
    fit.logfUnit.assign(S, 0.0);
    for (std::size_t i = 0; i < S; ++i) {
        const double shade =
            std::max(fit.ambient + fit.intensity1 * std::max(0.0, dot(normals[i], fit.light1)),
                     1e-5);
        fit.logfUnit[i] = std::log(shade) - std::log(fit.rawMax);
    }
    return fit;
}

[[nodiscard]] WorldFit fitWorldTwoLights(const std::vector<double>& yp,
                                         const std::vector<Vec3>& normals,
                                         const WorldFit& one)
{
    const std::size_t S = yp.size();
    constexpr double kThetaGrid[4] = {0.6, 1.2, 1.8, 2.5};
    double bestValue = std::numeric_limits<double>::infinity();
    double bestTheta2 = 1.0;
    double bestPhi2 = 0.0;
    const double shade1Base = one.ambient;
    for (const double theta2 : kThetaGrid) {
        for (int k = 0; k < 8; ++k) {
            const double phi2 = -kPi + static_cast<double>(k) * kPi / 4.0;
            const Vec3 light2 = directionFromAngles(theta2, phi2);
            double sum = 0.0;
            for (std::size_t i = 0; i < S; ++i) {
                const double shade =
                    std::max(shade1Base +
                                 one.intensity1 * std::max(0.0, dot(normals[i], one.light1)) +
                                 0.5 * one.intensity1 * std::max(0.0, dot(normals[i], light2)),
                             1e-4);
                sum += yp[i] - std::log(shade);
            }
            const double mu = S > 0 ? sum / static_cast<double>(S) : 0.0;
            double value = 0.0;
            for (std::size_t i = 0; i < S; ++i) {
                const double shade =
                    std::max(shade1Base +
                                 one.intensity1 * std::max(0.0, dot(normals[i], one.light1)) +
                                 0.5 * one.intensity1 * std::max(0.0, dot(normals[i], light2)),
                             1e-4);
                value += std::min(std::fabs(yp[i] - (mu + std::log(shade))), 0.5);
            }
            value /= static_cast<double>(S);
            if (value < bestValue) {
                bestValue = value;
                bestTheta2 = theta2;
                bestPhi2 = phi2;
            }
        }
    }
    const std::vector<double> lower = {-8.0, -4.0, -6.0, -6.0, 0.05, 0.05, -12.0, -12.0};
    const std::vector<double> upper = {8.0, 1.5, 1.5, 1.5, kPi - 0.05, kPi - 0.05, 12.0, 12.0};
    std::vector<double> x = {one.mu, std::log(one.ambient),
                             std::log(one.intensity1) - std::log(2.0),
                             std::log(one.intensity1) - std::log(2.0),
                             angleTheta(one.light1), bestTheta2, anglePhi(one.light1), bestPhi2};
    for (std::size_t p = 0; p < x.size(); ++p) {
        x[p] = clampValue(x[p], lower[p] + 1e-6, upper[p] - 1e-6);
    }
    std::vector<double> residual(S, 0.0);
    const auto evaluate = [&](const std::vector<double>& params, std::vector<double>& r) {
        const double ambient = std::exp(params[1]);
        const double intensity1 = std::exp(params[2]);
        const double intensity2 = std::exp(params[3]);
        const Vec3 light1 = directionFromAngles(params[4], params[6]);
        const Vec3 light2 = directionFromAngles(params[5], params[7]);
        for (std::size_t i = 0; i < S; ++i) {
            const double shade =
                std::max(ambient + intensity1 * std::max(0.0, dot(normals[i], light1)) +
                             intensity2 * std::max(0.0, dot(normals[i], light2)),
                         1e-4);
            r[i] = yp[i] - (params[0] + std::log(shade));
        }
    };
    x = lmOptimize(x, lower, upper, evaluate, S, 220, true, 0.5);
    evaluate(x, residual);
    WorldFit fit;
    fit.fitValue = 0.0;
    for (const double r : residual) {
        fit.fitValue += std::min(std::fabs(r), 0.5);
    }
    fit.fitValue /= static_cast<double>(S);
    fit.mu = x[0];
    fit.ambient = std::exp(x[1]);
    fit.intensity1 = std::exp(x[2]);
    fit.intensity2 = std::exp(x[3]);
    fit.light1 = directionFromAngles(x[4], x[6]);
    fit.light2 = directionFromAngles(x[5], x[7]);
    const double total = fit.ambient + fit.intensity1 + fit.intensity2;
    fit.contrast = (fit.intensity1 + fit.intensity2) / total;
    fit.share1 = fit.intensity1 / total;
    fit.share2 = fit.intensity2 / total;
    double maxShade = 0.0;
    for (const Vec3& direction : unitSphereDirections()) {
        const double shade = fit.ambient +
                             fit.intensity1 * std::max(0.0, dot(direction, fit.light1)) +
                             fit.intensity2 * std::max(0.0, dot(direction, fit.light2));
        maxShade = std::max(maxShade, shade);
    }
    fit.rawMax = std::max(maxShade, 1e-6);
    fit.logfUnit.assign(S, 0.0);
    for (std::size_t i = 0; i < S; ++i) {
        const double shade =
            std::max(fit.ambient + fit.intensity1 * std::max(0.0, dot(normals[i], fit.light1)) +
                         fit.intensity2 * std::max(0.0, dot(normals[i], fit.light2)),
                     1e-5);
        fit.logfUnit[i] = std::log(shade) - std::log(fit.rawMax);
    }
    return fit;
}

// ---------------------------------------------------------------------------------------
// Camera-relative and headlight fits (view-varying shading).
// ---------------------------------------------------------------------------------------
struct ObservationEntry {
    std::size_t s = 0;
    std::size_t v = 0;
    std::size_t idx = 0; // s*V+v
    double base = 0.0;   // y - albedo - exposure - logfalloff
    double nx = 0.0;
    double ny = 0.0;
    double nz = 0.0;
    double ndv = 0.0;
};

struct CameraFit {
    std::vector<double> logfUnit; // S*V (valid entries meaningful)
    double ambient = 0.0;
    double intensity = 0.0;
    Vec3 lightCam{};
    double contrast = 0.0;
    double rawMax = 1.0;
};

[[nodiscard]] CameraFit fitCameraModel(const std::vector<double>& y,
                                       const std::vector<std::uint8_t>& valid,
                                       const std::vector<double>& albedoLog,
                                       const std::vector<double>& exposure,
                                       const std::vector<double>& logfall,
                                       const std::vector<double>& cameraNormals,
                                       std::size_t S, std::size_t V)
{
    std::vector<ObservationEntry> entries;
    entries.reserve(S * V);
    for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t v = 0; v < V; ++v) {
            const std::size_t idx = s * V + v;
            if (valid[idx] == 0) {
                continue;
            }
            ObservationEntry entry;
            entry.s = s;
            entry.v = v;
            entry.idx = idx;
            entry.base = y[idx] - albedoLog[s] - exposure[v] - logfall[idx];
            entry.nx = cameraNormals[idx * 3 + 0];
            entry.ny = cameraNormals[idx * 3 + 1];
            entry.nz = cameraNormals[idx * 3 + 2];
            entries.push_back(entry);
        }
    }
    const std::size_t M = entries.size();
    static const std::array<std::array<double, 2>, 8> starts = {{
        {0.9, 0.3}, {0.7, 1.2}, {0.7, -1.2}, {1.2, 2.0},
        {1.2, -2.0}, {0.5, 0.0}, {1.3, 3.1}, {1.3, -3.1},
    }};
    const std::vector<double> lower = {-4.0, -6.0, 0.05, -12.0};
    const std::vector<double> upper = {1.5, 1.5, kPi - 0.05, 12.0};
    std::vector<double> residual(M, 0.0);
    const auto evaluate = [&](const std::vector<double>& x, std::vector<double>& r) {
        const double ambient = std::exp(x[0]);
        const double intensity = std::exp(x[1]);
        const double st = std::sin(x[2]);
        const Vec3 light = {st * std::cos(x[3]), std::cos(x[2]), st * std::sin(x[3])};
        for (std::size_t k = 0; k < M; ++k) {
            const double dotValue = entries[k].nx * light.x + entries[k].ny * light.y +
                                    entries[k].nz * light.z;
            const double shade = std::max(ambient + intensity * std::max(0.0, dotValue), 1e-4);
            r[k] = entries[k].base - std::log(shade);
        }
    };
    std::vector<double> bestX;
    double bestSquared = std::numeric_limits<double>::infinity();
    for (const auto& start : starts) {
        std::vector<double> x = {std::log(0.5), std::log(0.5), start[0], start[1]};
        x = lmOptimize(x, lower, upper, evaluate, M, 120, false, 1.0);
        evaluate(x, residual);
        double squared = 0.0;
        for (const double r : residual) {
            squared += r * r;
        }
        if (squared < bestSquared) {
            bestSquared = squared;
            bestX = x;
        }
    }
    CameraFit fit;
    fit.ambient = std::exp(bestX[0]);
    fit.intensity = std::exp(bestX[1]);
    const double st = std::sin(bestX[2]);
    fit.lightCam = {st * std::cos(bestX[3]), std::cos(bestX[2]), st * std::sin(bestX[3])};
    fit.rawMax = std::max(fit.ambient + fit.intensity, 1e-6);
    fit.contrast = fit.intensity / fit.rawMax;
    fit.logfUnit.assign(S * V, 0.0);
    for (const ObservationEntry& entry : entries) {
        const double dotValue = entry.nx * fit.lightCam.x + entry.ny * fit.lightCam.y +
                                entry.nz * fit.lightCam.z;
        const double shade = std::max(fit.ambient + fit.intensity * std::max(0.0, dotValue), 1e-5);
        fit.logfUnit[entry.idx] = std::log(shade) - std::log(fit.rawMax);
    }
    return fit;
}

struct HeadFit {
    std::vector<double> logfUnit; // S*V
    double ambient = 0.0;
    double intensity = 0.0;
    double contrast = 0.0;
    double rawMax = 1.0;
};

[[nodiscard]] HeadFit fitHeadModel(const std::vector<double>& y,
                                   const std::vector<std::uint8_t>& valid,
                                   const std::vector<double>& albedoLog,
                                   const std::vector<double>& exposure,
                                   const std::vector<double>& logfall,
                                   const std::vector<double>& ndv, std::size_t S, std::size_t V)
{
    std::vector<ObservationEntry> entries;
    entries.reserve(S * V);
    for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t v = 0; v < V; ++v) {
            const std::size_t idx = s * V + v;
            if (valid[idx] == 0) {
                continue;
            }
            ObservationEntry entry;
            entry.idx = idx;
            entry.base = y[idx] - albedoLog[s] - exposure[v] - logfall[idx];
            entry.ndv = ndv[idx];
            entries.push_back(entry);
        }
    }
    const std::size_t M = entries.size();
    const std::vector<double> lower = {-4.0, -6.0};
    const std::vector<double> upper = {1.5, 1.5};
    std::vector<double> residual(M, 0.0);
    const auto evaluate = [&](const std::vector<double>& x, std::vector<double>& r) {
        const double ambient = std::exp(x[0]);
        const double intensity = std::exp(x[1]);
        for (std::size_t k = 0; k < M; ++k) {
            const double shade = std::max(ambient + intensity * entries[k].ndv, 1e-4);
            r[k] = entries[k].base - std::log(shade);
        }
    };
    std::vector<double> x = {std::log(0.5), std::log(0.5)};
    x = lmOptimize(x, lower, upper, evaluate, M, 160, false, 1.0);
    HeadFit fit;
    fit.ambient = std::exp(x[0]);
    fit.intensity = std::exp(x[1]);
    fit.rawMax = std::max(fit.ambient + fit.intensity, 1e-6);
    fit.contrast = fit.intensity / fit.rawMax;
    fit.logfUnit.assign(S * V, 0.0);
    for (const ObservationEntry& entry : entries) {
        const double shade = std::max(fit.ambient + fit.intensity * entry.ndv, 1e-5);
        fit.logfUnit[entry.idx] = std::log(shade) - std::log(fit.rawMax);
    }
    return fit;
}

[[nodiscard]] double residualRms(const std::vector<double>& y,
                                 const std::vector<std::uint8_t>& valid,
                                 const std::vector<double>& albedoLog,
                                 const std::vector<double>& shading, // S*V (already broadcast per view)
                                 const std::vector<double>& exposure,
                                 const std::vector<double>& logfall, std::size_t S, std::size_t V)
{
    double sum = 0.0;
    std::size_t count = 0;
    for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t v = 0; v < V; ++v) {
            const std::size_t idx = s * V + v;
            if (valid[idx] == 0) {
                continue;
            }
            const double r = y[idx] - albedoLog[s] - shading[idx] - exposure[v] - logfall[idx];
            sum += r * r;
            ++count;
        }
    }
    return count > 0 ? std::sqrt(sum / static_cast<double>(count)) : -1.0;
}

} // namespace

const char* albedoShadingModelName(AlbedoShadingModel model)
{
    switch (model) {
    case AlbedoShadingModel::fallback:
        return "fallback";
    case AlbedoShadingModel::worldOneLight:
        return "world-one-light";
    case AlbedoShadingModel::worldTwoLights:
        return "world-two-lights";
    case AlbedoShadingModel::cameraRelative:
        return "camera-relative-key";
    case AlbedoShadingModel::headlight:
        return "headlight";
    }
    return "unknown";
}

AlbedoRecoveryResult fitAlbedoRecovery(const AlbedoRecoveryInput& input,
                                        const AlbedoRecoveryOptions& options)
{
    AlbedoRecoveryResult result;
    result.views = input.views;
    result.samples = input.samples;
    result.totalObservations = input.views * input.samples;
    result.exposureLog.assign(input.views, 0.0);
    result.chromaLogGain.assign(input.views, {0.0, 0.0, 0.0});
    const std::size_t S = input.samples;
    const std::size_t V = input.views;
    if (S < 16 || V < 3 || input.worldToCamera.size() != V ||
        input.sampleNormals.size() != S || input.observations.size() != S * V) {
        result.applied = false;
        result.reason = "insufficient or malformed surface observations; albedo recovery skipped";
        return result;
    }
    Prepared prepared;
    prepared.S = S;
    prepared.V = V;
    const std::size_t N = S * V;
    prepared.logO.assign(N * 3, 0.0);
    prepared.logOg.assign(N * 3, 0.0);
    prepared.y.assign(N, 0.0);
    prepared.r2.assign(N, 0.0);
    prepared.ndv.assign(N, 0.0);
    prepared.baseValid.assign(N, 0);
    prepared.cameraNormals.assign(N * 3, 0.0);
    prepared.chromaGain.assign(static_cast<std::size_t>(V) * 3, 0.0);
    std::size_t baseCount = 0;
    for (std::size_t s = 0; s < S; ++s) {
        Vec3 normal = input.sampleNormals[s];
        const double nLen = norm(normal);
        if (!(nLen > 1e-12) || !std::isfinite(nLen)) {
            normal = {0.0, 0.0, 1.0};
        } else {
            normal = normal / nLen;
        }
        for (std::size_t v = 0; v < V; ++v) {
            const std::size_t idx = s * V + v;
            const AlbedoObservation& obs = input.observations[idx];
            prepared.r2[idx] = obs.radialSquared;
            prepared.ndv[idx] = obs.ndv;
            double r = obs.rgb[0], g = obs.rgb[1], b = obs.rgb[2];
            const bool finite = std::isfinite(r) && std::isfinite(g) && std::isfinite(b);
            if (!finite) {
                r = g = b = 1e-6;
            }
            prepared.logO[idx * 3 + 0] = std::log(std::max(r, kMinLogValue));
            prepared.logO[idx * 3 + 1] = std::log(std::max(g, kMinLogValue));
            prepared.logO[idx * 3 + 2] = std::log(std::max(b, kMinLogValue));
            const double maxChannel = std::max(r, std::max(g, b));
            const double minChannel = std::min(r, std::min(g, b));
            const bool valid = obs.valid && finite && maxChannel < 0.985 && minChannel > 0.004 &&
                               (r + g + b) > 0.02;
            prepared.baseValid[idx] = valid ? 1 : 0;
            baseCount += valid ? 1 : 0;
            const std::array<double, 9>& rotation = input.worldToCamera[v];
            // cameraNormal = R * worldNormal (row-major R).
            prepared.cameraNormals[idx * 3 + 0] = rotation[0] * normal.x + rotation[1] * normal.y +
                                                  rotation[2] * normal.z;
            prepared.cameraNormals[idx * 3 + 1] = rotation[3] * normal.x + rotation[4] * normal.y +
                                                  rotation[5] * normal.z;
            prepared.cameraNormals[idx * 3 + 2] = rotation[6] * normal.x + rotation[7] * normal.y +
                                                  rotation[8] * normal.z;
        }
    }
    if (baseCount < std::max<std::size_t>(48, 4 * V)) {
        result.applied = false;
        result.reason = "too few valid colour observations; albedo recovery skipped";
        return result;
    }
    computeChromaGains(input, options, prepared);
    std::size_t samplesWithObservations = 0;
    for (std::size_t s = 0; s < S; ++s) {
        bool any = false;
        for (std::size_t v = 0; v < V; ++v) {
            any = any || prepared.valid[s * V + v] != 0;
        }
        samplesWithObservations += any ? 1 : 0;
    }
    for (const std::uint8_t flag : prepared.valid) {
        result.validObservations += flag != 0 ? 1 : 0;
    }
    result.samplesWithObservations = samplesWithObservations;
    if (result.validObservations < std::max<std::size_t>(48, 4 * V) || samplesWithObservations < 8) {
        result.applied = false;
        result.reason = "too few valid colour observations; albedo recovery skipped";
        return result;
    }

    const std::vector<double>& y = prepared.y;
    const std::vector<std::uint8_t>& valid = prepared.valid;
    const std::vector<double>& r2 = prepared.r2;
    const std::vector<double>& logOg = prepared.logOg;

    // ---------------- world-fixed one-light ----------------
    std::vector<double> exposure(V, 0.0);
    std::vector<double> logfall(N, 0.0);
    double vignette = 0.0;
    std::vector<double> shifted(N, 0.0);
    std::vector<double> yp(S, 0.0);
    std::vector<double> albedoLog(S, 0.0);
    std::vector<double> temp(N, 0.0);
    for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t v = 0; v < V; ++v) {
            temp[s * V + v] = y[s * V + v] - exposure[v] - logfall[s * V + v];
        }
    }
    trimmedMeanViews(temp, valid, S, V, 85, 100, yp);
    WorldFit world1 = fitWorldOneLight(yp, input.sampleNormals);
    for (int iteration = 0; iteration < 2; ++iteration) {
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t v = 0; v < V; ++v) {
                temp[s * V + v] =
                    y[s * V + v] - world1.logfUnit[s] - exposure[v] - logfall[s * V + v];
            }
        }
        trimmedMeanViews(temp, valid, S, V, 85, 100, albedoLog);
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t v = 0; v < V; ++v) {
                shifted[s * V + v] = y[s * V + v] - albedoLog[s] - world1.logfUnit[s] - logfall[s * V + v];
            }
        }
        updateExposure(shifted, valid, S, V, exposure);
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t v = 0; v < V; ++v) {
                shifted[s * V + v] = y[s * V + v] - albedoLog[s] - world1.logfUnit[s] - exposure[v];
            }
        }
        vignette = fitVignette(shifted, valid, r2, S, V);
        refreshFalloff(logfall, vignette, r2);
    }
    for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t v = 0; v < V; ++v) {
            temp[s * V + v] =
                y[s * V + v] - world1.logfUnit[s] - exposure[v] - logfall[s * V + v];
        }
    }
    trimmedMeanViews(temp, valid, S, V, 85, 100, albedoLog);
    std::vector<double> world1Shading(N, 0.0);
    for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t v = 0; v < V; ++v) {
            world1Shading[s * V + v] = world1.logfUnit[s];
        }
    }
    const double world1Residual =
        residualRms(y, valid, albedoLog, world1Shading, exposure, logfall, S, V);
    const std::vector<double> worldExposure = exposure;
    const double worldVignette = vignette;

    // ---------------- world-fixed two-lights (initialised from one) ----------------
    refreshFalloff(logfall, worldVignette, r2);
    for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t v = 0; v < V; ++v) {
            temp[s * V + v] =
                y[s * V + v] - worldExposure[v] - logfall[s * V + v];
        }
    }
    trimmedMeanViews(temp, valid, S, V, 85, 100, yp);
    WorldFit world2 = fitWorldTwoLights(yp, input.sampleNormals, world1);
    std::vector<double> world2Exposure(V, 0.0);
    for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t v = 0; v < V; ++v) {
            temp[s * V + v] =
                y[s * V + v] - world2.logfUnit[s] - worldExposure[v] - logfall[s * V + v];
        }
    }
    trimmedMeanViews(temp, valid, S, V, 85, 100, albedoLog);
    for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t v = 0; v < V; ++v) {
            shifted[s * V + v] =
                y[s * V + v] - albedoLog[s] - world2.logfUnit[s] - logfall[s * V + v];
        }
    }
    updateExposure(shifted, valid, S, V, world2Exposure);
    std::vector<double> world2Shading(N, 0.0);
    for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t v = 0; v < V; ++v) {
            world2Shading[s * V + v] = world2.logfUnit[s];
        }
    }
    const double world2Residual =
        residualRms(y, valid, albedoLog, world2Shading, world2Exposure, logfall, S, V);

    // ---------------- camera-relative key light ----------------
    std::vector<double> camExposure(V, 0.0);
    std::vector<double> camLogfall(N, 0.0);
    double camVignette = 0.0;
    std::vector<double> camLogf(N, 0.0);
    std::vector<double> camAlbedo(S, 0.0);
    trimmedMeanViews(y, valid, S, V, 85, 100, camAlbedo);
    CameraFit camFit;
    for (int iteration = 0; iteration < 3; ++iteration) {
        for (std::size_t idx = 0; idx < N; ++idx) {
            const std::size_t v = idx % V;
            shifted[idx] = y[idx] - camExposure[v] - camLogfall[idx];
        }
        // fitCameraModel expects albedoLog per sample; uses y - albedo - exposure - falloff.
        camFit = fitCameraModel(y, valid, camAlbedo, camExposure, camLogfall,
                                prepared.cameraNormals, S, V);
        camLogf = camFit.logfUnit;
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t v = 0; v < V; ++v) {
                const std::size_t idx = s * V + v;
                temp[idx] = y[idx] - camLogf[idx] - camExposure[v] - camLogfall[idx];
            }
        }
        trimmedMeanViews(temp, valid, S, V, 85, 100, camAlbedo);
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t v = 0; v < V; ++v) {
                const std::size_t idx = s * V + v;
                shifted[idx] = y[idx] - camAlbedo[s] - camLogf[idx] - camLogfall[idx];
            }
        }
        updateExposure(shifted, valid, S, V, camExposure);
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t v = 0; v < V; ++v) {
                const std::size_t idx = s * V + v;
                shifted[idx] = y[idx] - camAlbedo[s] - camLogf[idx] - camExposure[v];
            }
        }
        camVignette = fitVignette(shifted, valid, r2, S, V);
        refreshFalloff(camLogfall, camVignette, r2);
    }
    for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t v = 0; v < V; ++v) {
            const std::size_t idx = s * V + v;
            temp[idx] = y[idx] - camLogf[idx] - camExposure[v] - camLogfall[idx];
        }
    }
    trimmedMeanViews(temp, valid, S, V, 85, 100, camAlbedo);
    const double camResidual =
        residualRms(y, valid, camAlbedo, camLogf, camExposure, camLogfall, S, V);

    // ---------------- headlight ----------------
    std::vector<double> headExposure(V, 0.0);
    std::vector<double> headLogfall(N, 0.0);
    double headVignette = 0.0;
    std::vector<double> headLogf(N, 0.0);
    std::vector<double> headAlbedo(S, 0.0);
    trimmedMeanViews(y, valid, S, V, 85, 100, headAlbedo);
    HeadFit headFit;
    for (int iteration = 0; iteration < 3; ++iteration) {
        headFit = fitHeadModel(y, valid, headAlbedo, headExposure, headLogfall, prepared.ndv,
                               S, V);
        headLogf = headFit.logfUnit;
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t v = 0; v < V; ++v) {
                const std::size_t idx = s * V + v;
                temp[idx] = y[idx] - headLogf[idx] - headExposure[v] - headLogfall[idx];
            }
        }
        trimmedMeanViews(temp, valid, S, V, 85, 100, headAlbedo);
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t v = 0; v < V; ++v) {
                const std::size_t idx = s * V + v;
                shifted[idx] = y[idx] - headAlbedo[s] - headLogf[idx] - headLogfall[idx];
            }
        }
        updateExposure(shifted, valid, S, V, headExposure);
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t v = 0; v < V; ++v) {
                const std::size_t idx = s * V + v;
                shifted[idx] = y[idx] - headAlbedo[s] - headLogf[idx] - headExposure[v];
            }
        }
        headVignette = fitVignette(shifted, valid, r2, S, V);
        refreshFalloff(headLogfall, headVignette, r2);
    }
    for (std::size_t s = 0; s < S; ++s) {
        for (std::size_t v = 0; v < V; ++v) {
            const std::size_t idx = s * V + v;
            temp[idx] = y[idx] - headLogf[idx] - headExposure[v] - headLogfall[idx];
        }
    }
    trimmedMeanViews(temp, valid, S, V, 85, 100, headAlbedo);
    const double headResidual =
        residualRms(y, valid, headAlbedo, headLogf, headExposure, headLogfall, S, V);

    // ---------------- constant-illumination fallback ----------------
    // The fallback handles constant or weak illumination, where absolute
    // illumination scale is unobservable. It preserves the captured camera
    // exposure (global gain stays one) and removes only relative per-view
    // exposure/white-balance drift and radial vignette. Symmetric trimming keeps
    // noisy cross-view estimates unbiased instead of pulling the level down.
    std::vector<double> fallbackExposure(V, 0.0);
    std::vector<double> fallbackLogfall(N, 0.0);
    double fallbackVignette = 0.0;
    std::vector<double> fallbackAlbedo(S, 0.0);
    for (int iteration = 0; iteration < 3; ++iteration) {
        for (std::size_t idx = 0; idx < N; ++idx) {
            const std::size_t v = idx % V;
            temp[idx] = y[idx] - fallbackExposure[v] - fallbackLogfall[idx];
        }
        symmetricTrimmedMeanViews(temp, valid, S, V, 0.1, fallbackAlbedo);
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t v = 0; v < V; ++v) {
                const std::size_t idx = s * V + v;
                shifted[idx] = y[idx] - fallbackAlbedo[s] - fallbackExposure[v] - fallbackLogfall[idx];
            }
        }
        updateExposureSymmetric(shifted, valid, S, V, fallbackExposure);
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t v = 0; v < V; ++v) {
                const std::size_t idx = s * V + v;
                shifted[idx] = y[idx] - fallbackAlbedo[s] - fallbackExposure[v];
            }
        }
        fallbackVignette = fitVignette(shifted, valid, r2, S, V);
        refreshFalloff(fallbackLogfall, fallbackVignette, r2);
    }
    for (std::size_t idx = 0; idx < N; ++idx) {
        const std::size_t v = idx % V;
        temp[idx] = y[idx] - fallbackExposure[v] - fallbackLogfall[idx];
    }
    symmetricTrimmedMeanViews(temp, valid, S, V, 0.1, fallbackAlbedo);
    // Final per-channel robust albedo logs for the fallback mean diagnostic.
    std::vector<double> fallbackLogAlb(S * 3, 0.0);
    {
        std::vector<double> channelLog(N * 3, 0.0);
        for (std::size_t idx = 0; idx < N; ++idx) {
            const std::size_t v = idx % V;
            for (int c = 0; c < 3; ++c) {
                channelLog[idx * 3 + c] =
                    logOg[idx * 3 + c] - fallbackExposure[v] - fallbackLogfall[idx];
            }
        }
        symmetricTrimmedMeanViews3(channelLog, valid, S, V, 0.1, fallbackLogAlb);
    }
    double meanLuminance = 0.0;
    std::size_t usedSamples = 0;
    for (std::size_t s = 0; s < S; ++s) {
        bool any = false;
        for (std::size_t v = 0; v < V; ++v) {
            any = any || valid[s * V + v] != 0;
        }
        if (!any) {
            continue;
        }
        const double r = std::exp(std::clamp(fallbackLogAlb[s * 3 + 0], -20.0, 20.0));
        const double g = std::exp(std::clamp(fallbackLogAlb[s * 3 + 1], -20.0, 20.0));
        const double b = std::exp(std::clamp(fallbackLogAlb[s * 3 + 2], -20.0, 20.0));
        meanLuminance += kLumR * r + kLumG * g + kLumB * b;
        ++usedSamples;
    }
    meanLuminance = usedSamples > 0 ? meanLuminance / static_cast<double>(usedSamples) : 0.0;
    // Constant/weak illumination leaves absolute albedo scale unidentifiable.
    // Use the documented unexposed mid-grey mean convention (0.50 linear) with
    // the symmetric trimmed mean above; lit scenes use their fitted shading model
    // normalised to unit maximum instead.
    const double fallbackGlobalGain =
        meanLuminance > 1e-6 ? options.canonicalMeanLuminance / meanLuminance : 1.0;

    // ---------------- diagnostics and selection ----------------
    result.componentContrast = {world1.contrast, world2.contrast, camFit.contrast, headFit.contrast};
    result.componentResidualRms = {world1Residual, world2Residual, camResidual, headResidual};
    result.worldTwoLightShare = {world2.share1, world2.share2};
    result.fallbackMeanLuminance = meanLuminance;
    result.vignette = fallbackVignette;
    result.chromaLogGain.resize(V);
    for (std::size_t v = 0; v < V; ++v) {
        result.chromaLogGain[v] = {prepared.chromaGain[v * 3 + 0], prepared.chromaGain[v * 3 + 1],
                                   prepared.chromaGain[v * 3 + 2]};
    }
    result.exposureLog = fallbackExposure;
    result.globalGain = fallbackGlobalGain;
    result.model = AlbedoShadingModel::fallback;
    result.modelName = albedoShadingModelName(result.model);
    result.applied = true;
    result.reason = "constant-illumination fallback: mid-grey mean convention with relative view correction";

    AlbedoShadingModel chosen = AlbedoShadingModel::fallback;
    if (world1.contrast >= options.worldContrastMin) {
        chosen = AlbedoShadingModel::worldOneLight;
        if (std::min(world2.share1, world2.share2) >= options.worldSecondLightMinShare &&
            world2.fitValue < world1.fitValue * options.worldSecondLightFitGain) {
            chosen = AlbedoShadingModel::worldTwoLights;
        }
    }
    AlbedoShadingModel bestViewVarying = AlbedoShadingModel::worldOneLight;
    double bestViewContrast = options.viewContrastMin;
    double bestViewResidual = std::numeric_limits<double>::infinity();
    bool haveViewVarying = false;
    if (camFit.contrast >= bestViewContrast) {
        haveViewVarying = true;
        bestViewVarying = AlbedoShadingModel::cameraRelative;
        bestViewResidual = camResidual;
    }
    if (headFit.contrast >= bestViewContrast && (!haveViewVarying || headResidual < bestViewResidual)) {
        haveViewVarying = true;
        bestViewVarying = AlbedoShadingModel::headlight;
        bestViewResidual = headResidual;
    }
    if (haveViewVarying) {
        if (chosen == AlbedoShadingModel::worldOneLight ||
            chosen == AlbedoShadingModel::worldTwoLights) {
            const double worldResidual = chosen == AlbedoShadingModel::worldTwoLights ? world2Residual
                                                                                      : world1Residual;
            if (bestViewResidual < worldResidual * options.worldViewResidualGain) {
                chosen = bestViewVarying;
            }
        } else {
            chosen = bestViewVarying;
        }
    }
    if (!(std::isfinite(world1Residual) && std::isfinite(camResidual) && std::isfinite(headResidual))) {
        chosen = AlbedoShadingModel::fallback;
    }
    if (chosen == AlbedoShadingModel::worldOneLight) {
        result.model = chosen;
        result.modelName = albedoShadingModelName(chosen);
        result.ambient = world1.ambient / world1.rawMax;
        result.intensity1 = world1.intensity1 / world1.rawMax;
        result.intensity2 = 0.0;
        result.lightDirection1 = world1.light1;
        result.lightDirection2 = {};
        result.contrast = world1.contrast;
        result.vignette = worldVignette;
        result.exposureLog = worldExposure;
        result.globalGain = 1.0;
        result.reason = "world-fixed one-light shading model";
    } else if (chosen == AlbedoShadingModel::worldTwoLights) {
        result.model = chosen;
        result.modelName = albedoShadingModelName(chosen);
        result.ambient = world2.ambient / world2.rawMax;
        result.intensity1 = world2.intensity1 / world2.rawMax;
        result.intensity2 = world2.intensity2 / world2.rawMax;
        result.lightDirection1 = world2.light1;
        result.lightDirection2 = world2.light2;
        result.contrast = world2.contrast;
        result.vignette = worldVignette;
        result.exposureLog = world2Exposure;
        result.globalGain = 1.0;
        result.reason = "world-fixed two-light shading model";
    } else if (chosen == AlbedoShadingModel::cameraRelative) {
        result.model = chosen;
        result.modelName = albedoShadingModelName(chosen);
        result.ambient = camFit.ambient / camFit.rawMax;
        result.intensity1 = camFit.intensity / camFit.rawMax;
        result.intensity2 = 0.0;
        result.lightDirection1 = camFit.lightCam;
        result.vignette = camVignette;
        result.exposureLog = camExposure;
        result.globalGain = 1.0;
        result.contrast = camFit.contrast;
        result.reason = "camera-relative key-light shading model";
    } else if (chosen == AlbedoShadingModel::headlight) {
        result.model = chosen;
        result.modelName = albedoShadingModelName(chosen);
        result.ambient = headFit.ambient / headFit.rawMax;
        result.intensity1 = headFit.intensity / headFit.rawMax;
        result.intensity2 = 0.0;
        result.vignette = headVignette;
        result.exposureLog = headExposure;
        result.globalGain = 1.0;
        result.contrast = headFit.contrast;
        result.reason = "headlight shading model";
    }
    return result;
}

double evaluateLogShading(const AlbedoRecoveryResult& result, std::size_t view,
                          const Vec3& normalWorld, const Vec3& cameraNormal, double ndv)
{
    static_cast<void>(view);
    if (!result.applied || result.model == AlbedoShadingModel::fallback) {
        return 0.0;
    }
    const double nLength = norm(normalWorld);
    const Vec3 n = nLength > 1e-12 ? normalWorld / nLength : normalWorld;
    const double cLength = norm(cameraNormal);
    const Vec3 cn = cLength > 1e-12 ? cameraNormal / cLength : cameraNormal;
    double shade = result.ambient;
    switch (result.model) {
    case AlbedoShadingModel::worldOneLight:
        shade += result.intensity1 * std::max(0.0, dot(n, result.lightDirection1));
        break;
    case AlbedoShadingModel::worldTwoLights:
        shade += result.intensity1 * std::max(0.0, dot(n, result.lightDirection1));
        shade += result.intensity2 * std::max(0.0, dot(n, result.lightDirection2));
        break;
    case AlbedoShadingModel::cameraRelative:
        shade += result.intensity1 * std::max(0.0, dot(cn, result.lightDirection1));
        break;
    case AlbedoShadingModel::headlight:
        shade += result.intensity1 * std::max(0.0, ndv);
        break;
    case AlbedoShadingModel::fallback:
        return 0.0;
    }
    return std::log(std::max(shade, 1e-6));
}

PixelRecoveryResult fitPixelWorldRecovery(const PixelRecoveryInput& input,
                                           const PixelRecoveryOptions& options)
{
    PixelRecoveryResult output;
    output.result.views = input.views;
    output.result.exposureLog.assign(input.views, 0.0);
    output.result.chromaLogGain.assign(input.views, {0.0, 0.0, 0.0});
    const std::size_t V = input.views;
    if (V < 3 || input.worldToCamera.size() != V) {
        output.reason = "insufficient views; pixel photometric recovery skipped";
        return output;
    }
    std::vector<std::size_t> filtered;
    filtered.reserve(input.pixels.size());
    for (std::size_t index = 0; index < input.pixels.size(); ++index) {
        const PixelObservation& pixel = input.pixels[index];
        if (pixel.view >= V) {
            continue;
        }
        const double r = pixel.rgb[0], g = pixel.rgb[1], b = pixel.rgb[2];
        if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
            continue;
        }
        const double maxChannel = std::max(r, std::max(g, b));
        const double minChannel = std::min(r, std::min(g, b));
        if (maxChannel >= 0.985 || minChannel <= 0.004 || (r + g + b) <= 0.02) {
            continue;
        }
        if (!std::isfinite(pixel.normalWorld.x) || !std::isfinite(pixel.normalWorld.y) ||
            !std::isfinite(pixel.normalWorld.z) || !std::isfinite(pixel.radialSquared)) {
            continue;
        }
        filtered.push_back(index);
    }
    if (filtered.size() < std::max<std::size_t>(192, 8 * V)) {
        output.reason = "too few valid foreground pixels; pixel photometric recovery skipped";
        return output;
    }
    // Per-view white-balance gains from median chromaticity equalisation across views.
    std::vector<std::array<double, 3>> viewMedian(V, {0.0, 0.0, 0.0});
    std::vector<std::size_t> viewCounts(V, 0);
    for (std::size_t v = 0; v < V; ++v) {
        std::array<std::vector<double>, 3> channels;
        for (const std::size_t index : filtered) {
            const PixelObservation& pixel = input.pixels[index];
            if (pixel.view != v) {
                continue;
            }
            const double r = pixel.rgb[0], g = pixel.rgb[1], b = pixel.rgb[2];
            const double sum = std::max(r + g + b, 1e-9);
            channels[0].push_back(r / sum);
            channels[1].push_back(g / sum);
            channels[2].push_back(b / sum);
        }
        viewCounts[v] = channels[0].size();
        for (int c = 0; c < 3; ++c) {
            auto& values = channels[static_cast<std::size_t>(c)];
            if (values.empty()) {
                viewMedian[v][static_cast<std::size_t>(c)] = 1.0 / 3.0;
                continue;
            }
            const std::size_t mid = values.size() / 2;
            std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid),
                             values.end());
            double med = values[mid];
            if (values.size() % 2 == 0) {
                const double upper = med;
                std::nth_element(values.begin(),
                                 values.begin() + static_cast<std::ptrdiff_t>(mid - 1),
                                 values.end());
                med = 0.5 * (values[mid - 1] + upper);
            }
            viewMedian[v][static_cast<std::size_t>(c)] = med;
        }
    }
    std::array<double, 3> targetMedian{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
    for (int c = 0; c < 3; ++c) {
        std::vector<double> values;
        for (std::size_t v = 0; v < V; ++v) {
            if (viewCounts[v] >= 16) {
                values.push_back(viewMedian[v][static_cast<std::size_t>(c)]);
            }
        }
        if (!values.empty()) {
            std::sort(values.begin(), values.end());
            const std::size_t mid = values.size() / 2;
            targetMedian[static_cast<std::size_t>(c)] =
                values.size() % 2 == 1 ? values[mid]
                                       : 0.5 * (values[mid - 1] + values[mid]);
        }
    }
    for (std::size_t v = 0; v < V; ++v) {
        if (viewCounts[v] < 16) {
            continue;
        }
        double raw[3];
        double meanRaw = 0.0;
        for (int c = 0; c < 3; ++c) {
            const double med = std::max(viewMedian[v][static_cast<std::size_t>(c)], 1e-6);
            const double target = std::max(targetMedian[static_cast<std::size_t>(c)], 1e-6);
            raw[c] = std::log(med / target);
            meanRaw += raw[c];
        }
        meanRaw /= 3.0;
        for (int c = 0; c < 3; ++c) {
            output.result.chromaLogGain[v][static_cast<std::size_t>(c)] = raw[c] - meanRaw;
        }
    }

    // Deterministic subsample for the robust regression.
    const std::size_t maxPixels = std::max<std::size_t>(options.maxPixels, 1000);
    const std::size_t sampleCount = std::min(filtered.size(), maxPixels);
    struct Sample {
        double y = 0.0;
        double nx = 0.0, ny = 0.0, nz = 0.0; // world normal
        double cx = 0.0, cy = 0.0, cz = 0.0; // camera-frame normal
        double ndv = 0.0;
        double r2 = 0.0;
        std::uint32_t view = 0;
    };
    std::vector<Sample> samples;
    samples.reserve(sampleCount);
    for (std::size_t i = 0; i < sampleCount; ++i) {
        const std::size_t pick = filtered[(i * filtered.size()) / sampleCount];
        const PixelObservation& pixel = input.pixels[pick];
        const std::size_t v = pixel.view;
        double corrected[3];
        for (int c = 0; c < 3; ++c) {
            corrected[c] = static_cast<double>(pixel.rgb[c]) *
                           std::exp(-output.result.chromaLogGain[v][static_cast<std::size_t>(c)]);
        }
        const double luminance = std::max(kLumR * corrected[0] + kLumG * corrected[1] +
                                              kLumB * corrected[2],
                                          1e-6);
        Vec3 normal = pixel.normalWorld;
        const double length = norm(normal);
        if (!(length > 1e-12) || !std::isfinite(length)) {
            continue;
        }
        normal = normal / length;
        Vec3 cameraNormal = pixel.normalCamera;
        const double cameraLength = norm(cameraNormal);
        if (!(cameraLength > 1e-12) || !std::isfinite(cameraLength)) {
            continue;
        }
        cameraNormal = cameraNormal / cameraLength;
        Sample sample;
        sample.y = std::log(luminance);
        sample.nx = normal.x;
        sample.ny = normal.y;
        sample.nz = normal.z;
        sample.cx = cameraNormal.x;
        sample.cy = cameraNormal.y;
        sample.cz = cameraNormal.z;
        sample.ndv = std::max(0.0, static_cast<double>(pixel.ndv));
        sample.r2 = std::max(0.0, static_cast<double>(pixel.radialSquared));
        sample.view = static_cast<std::uint32_t>(v);
        samples.push_back(sample);
    }
    if (samples.size() < 192) {
        output.reason = "too few sampled pixels; pixel photometric recovery skipped";
        return output;
    }
    const std::size_t M = samples.size();
    std::vector<std::vector<double>> perViewValues(V);
    for (std::size_t i = 0; i < M; ++i) {
        perViewValues[samples[i].view].push_back(samples[i].y);
    }
    // Baseline residual variance: remove per-view median log luminance.
    std::vector<double> viewMedianLog(V, 0.0);
    for (std::size_t v = 0; v < V; ++v) {
        auto& values = perViewValues[v];
        if (values.empty()) {
            continue;
        }
        std::sort(values.begin(), values.end());
        const std::size_t mid = values.size() / 2;
        viewMedianLog[v] = values.size() % 2 == 1 ? values[mid]
                                                  : 0.5 * (values[mid - 1] + values[mid]);
    }
    std::vector<double> baselineResidual(M, 0.0);
    for (std::size_t i = 0; i < M; ++i) {
        baselineResidual[i] = samples[i].y - viewMedianLog[samples[i].view];
    }
    const auto varianceOf = [](const std::vector<double>& values) {
        if (values.empty()) {
            return 0.0;
        }
        double mean = 0.0;
        for (const double value : values) {
            mean += value;
        }
        mean /= static_cast<double>(values.size());
        double sum = 0.0;
        for (const double value : values) {
            sum += (value - mean) * (value - mean);
        }
        return sum / static_cast<double>(values.size());
    };
    const double baselineVariance = varianceOf(baselineResidual);
    output.baselineResidualVariance = baselineVariance;

    enum ModelKind : int { kWorldOne = 1, kWorldTwo = 2, kCamera = 3, kHead = 4 };
    struct Candidate {
        int kind = 0;
        std::vector<double> x;
        double cost = std::numeric_limits<double>::infinity();
        double rawMax = 1.0;
        double ambient = 0.0;
        double intensity1 = 0.0;
        double intensity2 = 0.0;
        Vec3 light1{};
        Vec3 light2{};
        double vignette = 0.0;
        double contrast = 0.0;
        double share1 = 0.0;
        double share2 = 0.0;
        std::vector<double> exposure;
        double residualVariance = 0.0;
        double residualRms = 0.0;
    };
    struct Unpacked {
        double ambient = 0.0;
        double intensity1 = 0.0;
        double intensity2 = 0.0;
        Vec3 light1{};
        Vec3 light2{};
        double vignette = 0.0;
    };
    const auto unpack = [](int kind, const std::vector<double>& x) {
        Unpacked value;
        value.ambient = std::exp(x[0]);
        value.intensity1 = std::exp(x[1]);
        if (kind == kWorldOne || kind == kCamera) {
            value.vignette = x[4];
            value.light1 = directionFromAngles(x[2], x[3]);
        } else if (kind == kWorldTwo) {
            value.intensity2 = std::exp(x[2]);
            value.light1 = directionFromAngles(x[3], x[5]);
            value.light2 = directionFromAngles(x[4], x[6]);
            value.vignette = x[7];
        } else {
            value.vignette = x[2];
        }
        return value;
    };
    const auto rawShade = [](int kind, const Unpacked& p, const Sample& s) {
        double shade = p.ambient;
        if (kind == kWorldOne) {
            shade += p.intensity1 * std::max(0.0, s.nx * p.light1.x + s.ny * p.light1.y +
                                                      s.nz * p.light1.z);
        } else if (kind == kWorldTwo) {
            shade += p.intensity1 * std::max(0.0, s.nx * p.light1.x + s.ny * p.light1.y +
                                                      s.nz * p.light1.z);
            shade += p.intensity2 * std::max(0.0, s.nx * p.light2.x + s.ny * p.light2.y +
                                                      s.nz * p.light2.z);
        } else if (kind == kCamera) {
            shade += p.intensity1 * std::max(0.0, s.cx * p.light1.x + s.cy * p.light1.y +
                                                      s.cz * p.light1.z);
        } else {
            shade += p.intensity1 * std::max(0.0, s.ndv);
        }
        return std::max(shade, 1e-4);
    };
    std::vector<double> residual(M, 0.0);
    std::vector<double> viewSums(V, 0.0);
    std::vector<std::size_t> viewSampleCounts(V, 0);
    const auto evaluateCentered = [&](int kind, const std::vector<double>& x,
                                      std::vector<double>& r) {
        const Unpacked p = unpack(kind, x);
        std::fill(viewSums.begin(), viewSums.end(), 0.0);
        std::fill(viewSampleCounts.begin(), viewSampleCounts.end(), 0);
        for (std::size_t i = 0; i < M; ++i) {
            const double shade = rawShade(kind, p, samples[i]);
            const double falloff =
                std::log(clampValue(1.0 - p.vignette * samples[i].r2, 0.05, 2.0));
            // Per-view exposure/log-albedo level is an additive intercept: remove
            // it from the residual so the fit sees only relative shading shape.
            const double value = samples[i].y - std::log(shade) - falloff;
            r[i] = value;
            viewSums[samples[i].view] += value;
            ++viewSampleCounts[samples[i].view];
        }
        for (std::size_t i = 0; i < M; ++i) {
            const std::size_t v = samples[i].view;
            const double mean =
                viewSampleCounts[v] > 0 ? viewSums[v] / static_cast<double>(viewSampleCounts[v])
                                        : 0.0;
            r[i] -= mean;
        }
    };
    const auto fitCandidate = [&](int kind) {
        Candidate best;
        best.kind = kind;
        std::vector<std::vector<double>> starts;
        std::vector<double> lower;
        std::vector<double> upper;
        if (kind == kWorldOne) {
            starts = {
                {-1.0, -1.0, 0.9, 0.3, 0.1}, {-1.0, -1.0, 0.5, 0.0, 0.1},
                {-1.0, -1.0, 0.9, 1.57, 0.1}, {-1.0, -1.0, 0.9, -1.57, 0.1},
                {-1.0, -1.0, 0.9, 3.14, 0.1}, {-1.0, -1.0, 1.4, 0.8, 0.1},
                {-1.0, -1.0, 1.4, -0.8, 0.1}, {-1.0, -1.0, 1.4, 2.4, 0.1},
                {-1.0, -1.0, 1.4, -2.4, 0.1}, {-1.0, -1.0, 2.2, 0.0, 0.1},
                {-1.0, -1.0, 2.2, 1.57, 0.1}, {-1.0, -1.0, 2.2, -1.57, 0.1},
                {-1.0, -1.0, 2.6, 0.8, 0.1}, {-1.0, -1.0, 2.6, -0.8, 0.1}};
            lower = {-6.0, -8.0, 0.05, -12.0, 0.0};
            upper = {2.0, 2.0, kPi - 0.05, 12.0, 0.6};
        } else if (kind == kWorldTwo) {
            starts = {
                {-1.0, -1.0, -1.0, 0.9, 0.3, 1.2, -1.0, 0.1},
                {-1.0, -1.0, -1.0, 1.1, 2.0, 1.5, -2.0, 0.1},
                {-1.0, -1.0, -1.0, 0.8, -1.0, 1.2, 2.5, 0.1},
                {-1.0, -1.0, -1.0, 2.0, 0.5, 1.0, -1.0, 0.2},
                {-1.0, -1.0, -1.0, 1.4, 2.5, 2.2, 0.0, 0.15},
                {-1.0, -1.0, -1.0, 1.3, 0.8, 1.8, -0.5, 0.1},
                {-1.0, -1.0, -1.0, 1.0, -2.5, 2.0, 2.5, 0.1},
                {-1.0, -1.0, -1.0, 2.4, 0.2, 1.2, 1.5, 0.1},
                {-1.0, -1.0, -1.0, 0.4, -0.4, 1.6, -2.8, 0.1}};
            lower = {-6.0, -8.0, -8.0, 0.05, 0.05, -12.0, -12.0, 0.0};
            upper = {2.0, 2.0, 2.0, kPi - 0.05, kPi - 0.05, 12.0, 12.0, 0.6};
        } else if (kind == kCamera) {
            starts = {
                {-1.0, -1.0, 0.9, 0.3, 0.1}, {-1.0, -1.0, 0.6, 1.5, 0.1},
                {-1.0, -1.0, 1.2, -1.0, 0.1}, {-1.0, -1.0, 1.8, 0.5, 0.1},
                {-1.0, -1.0, 2.2, -2.0, 0.1}, {-1.0, -1.0, 1.4, 2.5, 0.1},
                {-1.0, -1.0, 0.5, -0.5, 0.1}, {-1.0, -1.0, 1.0, 3.0, 0.1},
                {-1.0, -1.0, 1.6, -2.6, 0.1}, {-1.0, -1.0, 2.0, 1.2, 0.1},
                {-1.0, -1.0, 0.9, -1.8, 0.1}, {-1.0, -1.0, 2.6, 0.2, 0.1}};
            lower = {-6.0, -8.0, 0.05, -12.0, 0.0};
            upper = {2.0, 2.0, kPi - 0.05, 12.0, 0.6};
        } else {
            starts = {{-1.0, -1.0, 0.1}, {-1.0, 0.5, 0.2}};
            lower = {-6.0, -8.0, 0.0};
            upper = {2.0, 2.0, 0.6};
        }
        for (const auto& start : starts) {
            std::vector<double> x = lmOptimize(
                start, lower, upper,
                [&](const std::vector<double>& params, std::vector<double>& r) {
                    evaluateCentered(kind, params, r);
                },
                M, kind == kWorldTwo ? 100 : 85, true, options.huberDelta);
            evaluateCentered(kind, x, residual);
            double cost = 0.0;
            for (const double r : residual) {
                cost += r * r;
            }
            cost /= static_cast<double>(M);
            if (cost < best.cost) {
                best.cost = cost;
                best.x = std::move(x);
            }
        }
        const Unpacked p = unpack(kind, best.x);
        double maxShade = 0.0;
        if (kind == kWorldOne || kind == kWorldTwo) {
            for (const Vec3& direction : unitSphereDirections()) {
                double shade = p.ambient;
                shade += p.intensity1 * std::max(0.0, dot(direction, p.light1));
                if (kind == kWorldTwo) {
                    shade += p.intensity2 * std::max(0.0, dot(direction, p.light2));
                }
                maxShade = std::max(maxShade, shade);
            }
        } else {
            maxShade = p.intensity1 + p.ambient;
        }
        best.rawMax = std::max(maxShade, 1e-6);
        best.ambient = p.ambient;
        best.intensity1 = p.intensity1;
        best.intensity2 = p.intensity2;
        best.light1 = p.light1;
        best.light2 = p.light2;
        best.vignette = p.vignette;
        const double total = p.ambient + p.intensity1 + p.intensity2;
        best.contrast = (p.intensity1 + p.intensity2) / std::max(total, 1e-12);
        best.share1 = p.intensity1 / std::max(total, 1e-12);
        best.share2 = p.intensity2 / std::max(total, 1e-12);
        std::vector<double> rawResidual(M, 0.0);
        for (std::size_t i = 0; i < M; ++i) {
            const double shade = rawShade(kind, p, samples[i]);
            const double logShade = std::log(shade) - std::log(best.rawMax);
            const double falloff =
                std::log(clampValue(1.0 - p.vignette * samples[i].r2, 0.05, 2.0));
            rawResidual[i] = samples[i].y - logShade - falloff;
        }
        std::vector<double> exposure(V, 0.0);
        double exposureAccum = 0.0;
        std::size_t exposureViews = 0;
        for (std::size_t v = 0; v < V; ++v) {
            std::vector<double> values;
            for (std::size_t i = 0; i < M; ++i) {
                if (samples[i].view == v) {
                    values.push_back(rawResidual[i]);
                }
            }
            if (values.empty()) {
                exposure[v] = 0.0;
                continue;
            }
            std::sort(values.begin(), values.end());
            const std::size_t keep = std::max<std::size_t>(
                1, static_cast<std::size_t>(static_cast<double>(values.size()) * 0.9));
            double sum = 0.0;
            for (std::size_t i = 0; i < std::min(keep, values.size()); ++i) {
                sum += values[i];
            }
            exposure[v] = sum / static_cast<double>(std::min(keep, values.size()));
            exposureAccum += exposure[v];
            ++exposureViews;
        }
        const double exposureMean = exposureViews > 0
                                        ? exposureAccum / static_cast<double>(exposureViews)
                                        : 0.0;
        for (double& value : exposure) {
            value = clampValue(value - exposureMean, -1.5, 1.5);
        }
        double recenter = 0.0;
        for (const double value : exposure) {
            recenter += value;
        }
        recenter /= static_cast<double>(std::max<std::size_t>(V, 1));
        for (double& value : exposure) {
            value -= recenter;
        }
        best.exposure = exposure;
        std::vector<double> centered(M, 0.0);
        for (std::size_t i = 0; i < M; ++i) {
            centered[i] = rawResidual[i] - exposure[samples[i].view];
        }
        best.residualVariance = varianceOf(centered);
        double sumsq = 0.0;
        for (const double value : centered) {
            sumsq += value * value;
        }
        best.residualRms = std::sqrt(sumsq / static_cast<double>(M));
        return best;
    };
    const Candidate world1 = fitCandidate(kWorldOne);
    output.world1Contrast = world1.contrast;
    output.world1ResidualVariance = world1.residualVariance;
    output.world1ResidualRms = world1.residualRms;
    output.world1Reduction = baselineVariance > 1e-12
                                 ? (baselineVariance - world1.residualVariance) / baselineVariance
                                 : 0.0;
    const Candidate world2 = fitCandidate(kWorldTwo);
    output.world2Contrast = world2.contrast;
    output.world2ResidualVariance = world2.residualVariance;
    output.world2ResidualRms = world2.residualRms;
    output.world2Reduction = baselineVariance > 1e-12
                                 ? (baselineVariance - world2.residualVariance) / baselineVariance
                                 : 0.0;
    const Candidate camera = fitCandidate(kCamera);
    output.cameraContrast = camera.contrast;
    output.cameraResidualVariance = camera.residualVariance;
    output.cameraResidualRms = camera.residualRms;
    output.cameraReduction = baselineVariance > 1e-12
                                 ? (baselineVariance - camera.residualVariance) / baselineVariance
                                 : 0.0;
    const Candidate head = fitCandidate(kHead);
    output.headlightContrast = head.contrast;
    output.headlightResidualVariance = head.residualVariance;
    output.headlightResidualRms = head.residualRms;
    output.headlightReduction = baselineVariance > 1e-12
                                    ? (baselineVariance - head.residualVariance) / baselineVariance
                                    : 0.0;

    const Candidate* chosen = &world1;
    if (world2.residualVariance < chosen->residualVariance * 0.99) {
        chosen = &world2;
    }
    if (camera.residualVariance < chosen->residualVariance * 0.98) {
        chosen = &camera;
    }
    if (head.residualVariance < chosen->residualVariance * 0.99) {
        chosen = &head;
    }
    const double reduction =
        baselineVariance > 1e-12 ? (baselineVariance - chosen->residualVariance) / baselineVariance
                                 : 0.0;
    AlbedoRecoveryResult& result = output.result;
    result.componentContrast = {world1.contrast, world2.contrast, camera.contrast, head.contrast};
    result.componentResidualRms = {world1.residualRms, world2.residualRms, camera.residualRms,
                                   head.residualRms};
    result.worldTwoLightShare = {world2.share1, world2.share2};
    result.samples = M;
    result.views = V;
    result.totalObservations = input.pixels.size();
    result.validObservations = filtered.size();
    result.samplesWithObservations = M;
    const auto kindName = [](int kind) {
        switch (kind) {
        case kWorldOne:
            return "world-one-light";
        case kWorldTwo:
            return "world-two-lights";
        case kCamera:
            return "camera-relative-key";
        default:
            return "headlight";
        }
    };
    if (!(chosen->contrast >= options.minContrast &&
          reduction >= options.minResidualReduction &&
          std::isfinite(chosen->residualVariance))) {
        output.accepted = false;
        char reason[256];
        std::snprintf(reason, sizeof(reason),
                      "pixel photometric fit rejected: best %s contrast %.3f (< %.2f) or "
                      "residual reduction %.3f (< %.2f); constant-illumination fallback kept",
                      kindName(chosen->kind), chosen->contrast, options.minContrast, reduction,
                      options.minResidualReduction);
        output.reason = reason;
        return output;
    }
    output.accepted = true;
    output.reason = std::string("pixel ") + kindName(chosen->kind) + " shading model accepted";
    result.applied = true;
    switch (chosen->kind) {
    case kWorldOne:
        result.model = AlbedoShadingModel::worldOneLight;
        break;
    case kWorldTwo:
        result.model = AlbedoShadingModel::worldTwoLights;
        break;
    case kCamera:
        result.model = AlbedoShadingModel::cameraRelative;
        break;
    default:
        result.model = AlbedoShadingModel::headlight;
        break;
    }
    result.modelName = albedoShadingModelName(result.model);
    result.ambient = chosen->ambient / chosen->rawMax;
    result.intensity1 = chosen->intensity1 / chosen->rawMax;
    result.intensity2 = chosen->intensity2 / chosen->rawMax;
    result.lightDirection1 = chosen->light1;
    result.lightDirection2 = chosen->light2;
    result.contrast = chosen->contrast;
    result.vignette = chosen->vignette;
    result.exposureLog = chosen->exposure;
    result.globalGain = 1.0;
    result.reason = output.reason;
    return output;
}

} // namespace arcmesh::sfm
