#include "geometry/dense_workers.h"
#include "geometry/patchmatch.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

namespace arcmesh {
namespace {

// One pixel's plane hypothesis state: n . X = d in the reference camera
// frame; the camera-z depth at the pixel is d / dot(n, ray).
struct HypothesisState {
    Vec3 normal{0.0, 0.0, 1.0};
    double d = 1.0;
    double cost = std::numeric_limits<double>::infinity();
    double secondCost = std::numeric_limits<double>::infinity();
    std::uint32_t support = 0;
};

[[nodiscard]] std::uint64_t mix64(std::uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Deterministic counter RNG keyed by (seed, pixel, iteration, slot); the same
// key always yields the same uniform draw in [0, 1).
[[nodiscard]] double uniform01(std::uint64_t seed, std::uint64_t pixel, std::uint32_t iteration,
                               std::uint32_t slot)
{
    std::uint64_t h = mix64(seed ^ 0x123456789ABCDEFULL);
    h = mix64(h ^ mix64(pixel + 0x9E3779B97F4A7C15ULL));
    h = mix64(h ^ mix64(static_cast<std::uint64_t>(iteration) * 0x9E3779B97F4A7C15ULL + 1ULL));
    h = mix64(h ^ mix64(static_cast<std::uint64_t>(slot) * 0xBF58476D1CE4E5B9ULL + 2ULL));
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

// Undistorted pixel ray of the reference camera (z component exactly 1), the
// same ray unproject() scales by the camera-z depth.
[[nodiscard]] Vec3 pixelRay(const Camera& camera, std::uint32_t x, std::uint32_t y, bool& valid)
{
    const double distortedX = (static_cast<double>(x) - camera.intrinsics.cx) / camera.intrinsics.fx;
    const double distortedY = (static_cast<double>(y) - camera.intrinsics.cy) / camera.intrinsics.fy;
    if (camera.intrinsics.model == CameraModel::radialTangential) {
        bool undistortValid = false;
        const auto normalized = undistortNormalized(camera.intrinsics, {distortedX, distortedY},
                                                     undistortValid);
        valid = undistortValid;
        return {normalized.x, normalized.y, 1.0};
    }
    valid = true;
    return {distortedX, distortedY, 1.0};
}

[[nodiscard]] double clamp01(double value)
{
    return std::clamp(value, 0.0, 1.0);
}

// Rodrigues rotation of n around a unit axis by theta.
[[nodiscard]] Vec3 rotateAround(const Vec3& n, const Vec3& axis, double theta)
{
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    return normalized(n * c + cross(axis, n) * s + axis * (dot(axis, n) * (1.0 - c)));
}

void validatePatchMatchInputs(const Camera& reference, const SweepImage& referenceImage,
                              const std::vector<SweepSourceView>& sources,
                              const PatchMatchOptions& options, const SweepResult* sweepPrior)
{
    requireValidCamera(reference);
    if (referenceImage.pixels == nullptr) {
        throw std::invalid_argument("Reference image has no pixels.");
    }
    if (referenceImage.width != reference.width || referenceImage.height != reference.height) {
        throw std::invalid_argument("Reference image dimensions must match its camera.");
    }
    if (sources.empty()) {
        throw std::invalid_argument("At least one source view is required.");
    }
    for (const auto& source : sources) {
        requireValidCamera(source.camera);
        if (source.image.pixels == nullptr) {
            throw std::invalid_argument("Source image has no pixels.");
        }
        if (source.image.width != source.camera.width ||
            source.image.height != source.camera.height) {
            throw std::invalid_argument("Source image dimensions must match its camera.");
        }
    }
    if (!std::isfinite(options.minDepth) || options.minDepth <= 0.0) {
        throw std::invalid_argument("minDepth must be finite and positive.");
    }
    if (!std::isfinite(options.maxDepth) || options.maxDepth <= options.minDepth) {
        throw std::invalid_argument("maxDepth must be finite and greater than minDepth.");
    }
    if (options.patchRadius < 1) {
        throw std::invalid_argument("patchRadius must be at least 1.");
    }
    if (options.minSupport < 1) {
        throw std::invalid_argument("minSupport must be at least 1.");
    }
    if (!std::isfinite(options.flatVarianceEpsilon) || options.flatVarianceEpsilon < 0.0) {
        throw std::invalid_argument("flatVarianceEpsilon must be finite and non-negative.");
    }
    if (!std::isfinite(options.occlusionMargin) || options.occlusionMargin < 0.0 ||
        options.occlusionMargin >= 1.0) {
        throw std::invalid_argument("occlusionMargin must be finite and in [0, 1).");
    }
    if (options.iterations < 1) {
        throw std::invalid_argument("iterations must be at least 1.");
    }
    if (!std::isfinite(options.seedNormalTilt) || options.seedNormalTilt < 0.0) {
        throw std::invalid_argument("seedNormalTilt must be finite and non-negative.");
    }
    if (!std::isfinite(options.perturbationInverseDepth) || options.perturbationInverseDepth < 0.0 ||
        options.perturbationInverseDepth > 1.0) {
        throw std::invalid_argument("perturbationInverseDepth must be finite and in [0, 1].");
    }
    if (!std::isfinite(options.perturbationNormalAngle) || options.perturbationNormalAngle < 0.0) {
        throw std::invalid_argument("perturbationNormalAngle must be finite and non-negative.");
    }
    if (!std::isfinite(options.perturbationDecay) || options.perturbationDecay <= 0.0 ||
        options.perturbationDecay > 1.0) {
        throw std::invalid_argument("perturbationDecay must be finite and in (0, 1].");
    }
    if (!std::isfinite(options.globalProposalFraction) || options.globalProposalFraction < 0.0 ||
        options.globalProposalFraction > 1.0) {
        throw std::invalid_argument("globalProposalFraction must be finite and in [0, 1].");
    }
    if (!std::isfinite(options.ambiguityDepthFraction) || options.ambiguityDepthFraction <= 0.0 ||
        options.ambiguityDepthFraction > 1.0) {
        throw std::invalid_argument("ambiguityDepthFraction must be finite and in (0, 1].");
    }
    if (!std::isfinite(options.consistencyEpsilon) || options.consistencyEpsilon <= 0.0) {
        throw std::invalid_argument("consistencyEpsilon must be finite and positive.");
    }
    if (options.minConsistentViews < 1) {
        throw std::invalid_argument("minConsistentViews must be at least 1.");
    }
    if (!std::isfinite(options.convergenceTolerance) || options.convergenceTolerance < 0.0) {
        throw std::invalid_argument("convergenceTolerance must be finite and non-negative.");
    }
    if (sweepPrior != nullptr) {
        if (sweepPrior->width != reference.width || sweepPrior->height != reference.height ||
            sweepPrior->pixels.size() !=
                static_cast<std::size_t>(reference.width) * reference.height) {
            throw std::invalid_argument("sweepPrior dimensions must match the reference view.");
        }
    }
}

// Runs body(row) for every row, in parallel over rows when workers > 1.
// Rows are handed out through an atomic counter; each row body writes only
// row-local state, so the result is identical for any worker count. The
// first worker exception (in slot order) is rethrown after the join.
template <typename Body>
void parallelRowLoop(std::uint32_t rowCount, std::uint32_t workers, Body&& body)
{
    if (workers <= 1 || rowCount == 0) {
        for (std::uint32_t row = 0; row < rowCount; ++row) {
            body(row);
        }
        return;
    }
    std::atomic<std::uint32_t> nextRow{0};
    std::vector<std::exception_ptr> errors(workers);
    auto worker = [&](std::size_t slot) {
        try {
            for (;;) {
                const std::uint32_t row = nextRow.fetch_add(1);
                if (row >= rowCount) {
                    break;
                }
                body(row);
            }
        } catch (...) {
            errors[slot] = std::current_exception();
        }
    };
    detail::runDenseTeam(workers, worker);
    for (const auto& error : errors) {
        if (error != nullptr) {
            std::rethrow_exception(error);
        }
    }
}

// One checkerboard color pass. Pixels are processed row by row with a
// barrier between rows: within a row, same-color pixels are two apart and
// never read each other's state, while the diagonal neighbors in the row
// above must already hold their updated state and those in the row below
// their previous-pass state - exactly the serial scan-order semantics. The
// partition of each row across workers must not change results, and with
// the barrier it cannot. pixelBody(x, y) runs for every pixel of this color.
template <typename Body>
void parallelColorPass(std::uint32_t width, std::uint32_t height, std::uint32_t color,
                       std::uint32_t workers, Body&& pixelBody)
{
    if (workers <= 1) {
        for (std::uint32_t y = 0; y < height; ++y) {
            for (std::uint32_t x = 0; x < width; ++x) {
                if ((x + y) % 2 != color) {
                    continue;
                }
                pixelBody(x, y);
            }
        }
        return;
    }
    std::barrier sync{static_cast<std::ptrdiff_t>(workers)};
    std::vector<std::exception_ptr> errors(workers);
    auto worker = [&](std::size_t slot) {
        bool failed = false;
        for (std::uint32_t y = 0; y < height; ++y) {
            if (!failed) {
                try {
                    const std::uint32_t x0 = (color + y) % 2;
                    const std::uint32_t count = x0 < width ? (width - 1 - x0) / 2 + 1 : 0;
                    const std::uint32_t base = count / workers;
                    const std::uint32_t rem = count % workers;
                    const std::uint32_t begin =
                        static_cast<std::uint32_t>(slot) * base +
                        std::min(static_cast<std::uint32_t>(slot), rem);
                    const std::uint32_t length = base + (slot < rem ? 1 : 0);
                    for (std::uint32_t i = begin; i < begin + length; ++i) {
                        pixelBody(x0 + 2 * i, y);
                    }
                } catch (...) {
                    errors[slot] = std::current_exception();
                    failed = true;
                }
            }
            sync.arrive_and_wait();
        }
    };
    detail::runDenseTeam(workers, worker);
    for (const auto& error : errors) {
        if (error != nullptr) {
            std::rethrow_exception(error);
        }
    }
}

} // namespace

PatchMatchResult patchMatch(const Camera& reference, const SweepImage& referenceImage,
                            const std::vector<SweepSourceView>& sources,
                            const PatchMatchOptions& options, const SweepResult* sweepPrior)
{
    validatePatchMatchInputs(reference, referenceImage, sources, options, sweepPrior);

    // The scorer reuses the sweep's photometric rules verbatim.
    SweepOptions scoreOptions;
    scoreOptions.minDepth = options.minDepth;
    scoreOptions.maxDepth = options.maxDepth;
    scoreOptions.patchRadius = options.patchRadius;
    scoreOptions.minSupport = options.minSupport;
    scoreOptions.flatVarianceEpsilon = options.flatVarianceEpsilon;
    scoreOptions.occlusionCheck = options.occlusionCheck;
    scoreOptions.occlusionMargin = options.occlusionMargin;
    scoreOptions.planeFacingCheck = options.facingCheck;

    const std::uint32_t width = reference.width;
    const std::uint32_t height = reference.height;
    const std::size_t count = static_cast<std::size_t>(width) * height;
    const double rhoMin = 1.0 / options.maxDepth;
    const double rhoMax = 1.0 / options.minDepth;

    PatchMatchResult result;
    result.width = width;
    result.height = height;
    result.stats.pixelCount = count;
    result.pixels.assign(count, PatchMatchPixel{});
    const std::uint32_t workers = detail::denseWorkerCount(count);


    std::vector<ReferencePatch> patches(count);
    std::vector<Vec3> rays(count);
    std::vector<HypothesisState> state(count);
    std::vector<char> usable(count, 0); // interior and non-flat

    // Per-pixel initialization is independent per pixel (counter RNG keyed
    // by pixel index), so rows run in parallel; the border/flat/low-support
    // counts are integer tallies recomputed afterwards in index order.
    parallelRowLoop(height, workers, [&](std::uint32_t y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * width + x;
            patches[index] = makeReferencePatch(reference, referenceImage, options.patchRadius,
                                                options.flatVarianceEpsilon, x, y);
            if (patches[index].border) {
                continue;
            }
            if (patches[index].flat) {
                continue;
            }
            bool rayValid = false;
            rays[index] = pixelRay(reference, x, y, rayValid);
            if (!rayValid) {
                continue;
            }
            usable[index] = 1;
            HypothesisState& hypothesis = state[index];
            const bool priorValid =
                sweepPrior != nullptr && sweepPrior->pixels[index].valid;
            if (priorValid) {
                // Fronto-parallel plane at the sweep depth: n = +z, d = depth.
                hypothesis.normal = {0.0, 0.0, 1.0};
                hypothesis.d = std::clamp(sweepPrior->pixels[index].depth, options.minDepth,
                                          options.maxDepth);
            } else {
                const double rho =
                    rhoMin + (rhoMax - rhoMin) * uniform01(options.seed, index, 0, 0);
                const double a = 2.0 * uniform01(options.seed, index, 0, 1) - 1.0;
                const double b = 2.0 * uniform01(options.seed, index, 0, 2) - 1.0;
                const Vec3& dir = rays[index];
                hypothesis.normal =
                    normalized(Vec3{dir.x + options.seedNormalTilt * a,
                                    dir.y + options.seedNormalTilt * b, dir.z});
                hypothesis.d = dot(hypothesis.normal, dir) / rho;
            }
            const double depth = hypothesis.d / dot(hypothesis.normal, rays[index]);
            const HypothesisScore score =
                scorePlaneHypothesis(reference, patches[index], sources, scoreOptions,
                                     hypothesis.normal, hypothesis.d,
                                     options.trimWorstSource, options.bestSources);
            hypothesis.support = score.support;
            hypothesis.cost = score.support > 0 ? score.cost
                                                : std::numeric_limits<double>::infinity();
            // secondCost stays infinity until a distinct runner-up is seen.
            hypothesis.secondCost = std::numeric_limits<double>::infinity();
        }
    });
    for (std::size_t index = 0; index < count; ++index) {
        if (patches[index].border) {
            ++result.stats.borderCount;
        } else if (patches[index].flat) {
            ++result.stats.flatCount;
        } else if (usable[index] == 0) {
            ++result.stats.lowSupportCount;
        }
    }

    // Checkerboard propagation/refinement. Each iteration runs a red pass and
    // a black pass; a pixel reads only opposite-color neighbors, which hold
    // their latest state (no read/write race even on a parallel backend).
    const std::int32_t neighborOffsets[8][2] = {{1, 0},  {-1, 0}, {0, 1},  {0, -1},
                                                 {1, 1},  {-1, 1}, {1, -1}, {-1, -1}};
    double previousMeanCost = std::numeric_limits<double>::infinity();
    std::uint32_t iterationsRun = 0;
    for (std::uint32_t iteration = 0; iteration < options.iterations; ++iteration) {
        iterationsRun = iteration + 1;
        const double decay = std::pow(options.perturbationDecay, static_cast<double>(iteration));
        const double delta = options.perturbationInverseDepth * decay;
        const double alpha = options.perturbationNormalAngle * decay;
        for (std::uint32_t color = 0; color < 2; ++color) {
            parallelColorPass(width, height, color, workers,
                              [&](std::uint32_t x, std::uint32_t y) {
                    const std::size_t index = static_cast<std::size_t>(y) * width + x;
                    if (usable[index] == 0) {
                        return;
                    }
                    HypothesisState& current = state[index];
                    const Vec3& ray = rays[index];
                    const double rhoCurrent = dot(current.normal, ray) / current.d;

                    struct Candidate {
                        Vec3 normal;
                        double d;
                    };
                    std::array<Candidate, 13> candidates{};
                    std::size_t candidateCount = 0;
                    candidates[candidateCount++] = {current.normal, current.d};
                    // Propagate the neighbor planes (same plane in the
                    // reference camera frame; its depth here is re-evaluated).
                    for (const auto& offset : neighborOffsets) {
                        const std::int64_t nx = static_cast<std::int64_t>(x) + offset[0];
                        const std::int64_t ny = static_cast<std::int64_t>(y) + offset[1];
                        if (nx < 0 || ny < 0 || nx >= static_cast<std::int64_t>(width) ||
                            ny >= static_cast<std::int64_t>(height)) {
                            continue;
                        }
                        const std::size_t nIndex = static_cast<std::size_t>(ny) * width +
                                                   static_cast<std::size_t>(nx);
                        if (usable[nIndex] == 0) {
                            continue;
                        }
                        const HypothesisState& neighbor = state[nIndex];
                        const double denominator = dot(neighbor.normal, ray);
                        if (denominator <= 1e-9) {
                            continue;
                        }
                        const double rho = denominator / neighbor.d;
                        if (rho < rhoMin || rho > rhoMax) {
                            continue;
                        }
                        candidates[candidateCount++] = {neighbor.normal, neighbor.d};
                    }
                    std::uint32_t slot = 10; // seeds used slots 0..2 at init
                    // Decaying inverse-depth perturbations of the current plane.
                    for (int sign = -1; sign <= 1; sign += 2) {
                        const double rho = std::clamp(rhoCurrent * (1.0 + sign * delta), rhoMin,
                                                      rhoMax);
                        candidates[candidateCount++] =
                            {current.normal, dot(current.normal, ray) / rho};
                        ++slot;
                    }
                    // Decaying normal perturbation (plane offset d kept).
                    {
                        const double ax = 2.0 * uniform01(options.seed, index, iteration, slot++) - 1.0;
                        const double ay = 2.0 * uniform01(options.seed, index, iteration, slot++) - 1.0;
                        const double az = 2.0 * uniform01(options.seed, index, iteration, slot++) - 1.0;
                        const double theta =
                            (2.0 * uniform01(options.seed, index, iteration, slot++) - 1.0) * alpha;
                        const Vec3 axis{ax, ay, az};
                        if (norm(axis) > 1e-6) {
                            const Vec3 perturbed = rotateAround(current.normal, normalized(axis), theta);
                            if (dot(perturbed, ray) > 0.05) {
                                // Rotate the plane around the pixel's 3D point:
                                // keep this pixel's inverse depth fixed.
                                candidates[candidateCount++] =
                                    {perturbed, dot(perturbed, ray) / rhoCurrent};
                            }
                        }
                    }
                    // Occasional global random proposal to escape local minima.
                    if (uniform01(options.seed, index, iteration, slot++) <
                        options.globalProposalFraction) {
                        const double rho =
                            rhoMin + (rhoMax - rhoMin) * uniform01(options.seed, index, iteration, slot++);
                        const double a = 2.0 * uniform01(options.seed, index, iteration, slot++) - 1.0;
                        const double b = 2.0 * uniform01(options.seed, index, iteration, slot++) - 1.0;
                        const Vec3 normal = normalized(Vec3{ray.x + options.seedNormalTilt * a,
                                                           ray.y + options.seedNormalTilt * b,
                                                           ray.z});
                        candidates[candidateCount++] = {normal, dot(normal, ray) / rho};
                    }

                    // Score every candidate; the runner-up (secondCost) only
                    // counts candidates at a distinct inverse depth, so a tiny
                    // perturbation of the winning plane is not "ambiguity".
                    struct Scored {
                        double cost;
                        double rho;
                        std::uint32_t support;
                        Candidate candidate;
                    };
                    std::array<Scored, 13> scored{};
                    std::size_t scoredCount = 0;
                    for (std::size_t ci = 0; ci < candidateCount; ++ci) {
                        const auto& candidate = candidates[ci];
                        const double denominator = dot(candidate.normal, ray);
                        if (denominator <= 1e-9) {
                            continue;
                        }
                        const double depth = candidate.d / denominator;
                        if (!std::isfinite(depth) || depth <= minimumCameraDepth) {
                            continue;
                        }
                        const HypothesisScore score =
                            scorePlaneHypothesis(reference, patches[index], sources, scoreOptions,
                                                 candidate.normal, candidate.d,
                                                 options.trimWorstSource, options.bestSources);
                        scored[scoredCount++] = {score.support > 0 ? score.cost
                                                                             : std::numeric_limits<double>::infinity(),
                                                     denominator / candidate.d, score.support,
                                                     candidate};
                    }
                    double bestCost = current.cost;
                    double bestRho = rhoCurrent;
                    Candidate best = {current.normal, current.d};
                    std::uint32_t bestSupport = current.support;
                    for (std::size_t si = 0; si < scoredCount; ++si) {
                        const auto& entry = scored[si];
                        if (entry.cost < bestCost) {
                            bestCost = entry.cost;
                            bestRho = entry.rho;
                            best = entry.candidate;
                            bestSupport = entry.support;
                        }
                    }
                    double secondCost = std::numeric_limits<double>::infinity();
                    const double separation =
                        options.ambiguityDepthFraction * std::max(bestRho, 1e-12);
                    for (std::size_t si = 0; si < scoredCount; ++si) {
                        const auto& entry = scored[si];
                        if (std::fabs(entry.rho - bestRho) > separation && entry.cost < secondCost) {
                            secondCost = entry.cost;
                        }
                    }
                    if (bestCost < current.cost) {
                        current.normal = best.normal;
                        current.d = best.d;
                        current.cost = bestCost;
                        current.support = bestSupport;
                    }
                    // Keep the best distinct runner-up seen across all updates;
                    // infinity means no distinct alternative ever scored.
                    if (std::isfinite(secondCost)) {
                        current.secondCost = std::min(current.secondCost, secondCost);
                    }
                              });
        }
        // Convergence: stop when the mean finite cost barely moves.
        double meanCost = 0.0;
        std::size_t finiteCount = 0;
        for (std::size_t index = 0; index < count; ++index) {
            if (usable[index] != 0 && std::isfinite(state[index].cost)) {
                meanCost += state[index].cost;
                ++finiteCount;
            }
        }
        if (finiteCount > 0) {
            meanCost /= static_cast<double>(finiteCount);
        }
        if (iteration >= 1 && std::isfinite(previousMeanCost) && std::isfinite(meanCost) &&
            std::fabs(meanCost - previousMeanCost) <=
                options.convergenceTolerance * std::max(1.0, std::fabs(previousMeanCost))) {
            break;
        }
        previousMeanCost = meanCost;
    }
    result.stats.iterationsRun = iterationsRun;

    // Finalization: depth/normal from the winning plane, geometry-consistency
    // votes against the source depth maps, confidence, validity. Each pixel
    // is independent (reads only its own hypothesis state), so rows run in
    // parallel; the statistics are recomputed afterwards in row-major order
    // from the stored pixel fields, the serial accumulation order.
    parallelRowLoop(height, workers, [&](std::uint32_t y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const std::size_t index = static_cast<std::size_t>(y) * width + x;
            PatchMatchPixel& pixel = result.pixels[index];
            if (usable[index] == 0) {
                continue; // already counted as border / flat / low support
            }
            const HypothesisState& hypothesis = state[index];
            const Vec3& ray = rays[index];
            const double denominator = dot(hypothesis.normal, ray);
            const double depth = denominator > 1e-9 ? hypothesis.d / denominator : 0.0;
            if (!std::isfinite(depth) || depth < options.minDepth || depth > options.maxDepth ||
                hypothesis.support < options.minSupport) {
                continue;
            }

            std::uint32_t consistentViews = 0;
            std::uint32_t viewsWithMaps = 0;
            if (options.geometryCheck) {
                const auto unprojected =
                    unproject(reference, static_cast<double>(x), static_cast<double>(y), depth);
                if (unprojected.valid) {
                    for (const auto& source : sources) {
                        if (source.occlusionDepth == nullptr) {
                            continue;
                        }
                        ++viewsWithMaps;
                        const Vec3 cameraPoint =
                            source.camera.worldToCamera.apply(unprojected.world);
                        const auto projected = projectCamera(source.camera, cameraPoint);
                        if (!projected.valid ||
                            !inImage(source.camera, projected.u, projected.v)) {
                            continue;
                        }
                        bool known = false;
                        const double mapDepth =
                            sampleSourceDepth(source, projected.u, projected.v, known);
                        if (!known) {
                            continue;
                        }
                        // Forward: the mapped source depth must agree with the
                        // hypothesis depth in the source camera.
                        const bool forward =
                            std::fabs(mapDepth - cameraPoint.z) <=
                            options.consistencyEpsilon * cameraPoint.z;
                        // Reverse: the mapped source point must reproject to
                        // this pixel at the same reference depth.
                        bool reverse = false;
                        const auto sourcePoint =
                            unproject(source.camera, projected.u, projected.v, mapDepth);
                        if (sourcePoint.valid) {
                            const auto back = project(reference, sourcePoint.world);
                            reverse = back.valid &&
                                      std::fabs(back.depth - depth) <=
                                          options.consistencyEpsilon * depth;
                        }
                        if (forward && reverse) {
                            ++consistentViews;
                        }
                    }
                }
            }
            const bool consistent = !options.geometryCheck || viewsWithMaps == 0 ||
                                    consistentViews >= options.minConsistentViews;

            const double photo = clamp01(1.0 - hypothesis.cost / 2.0);
            const double ambiguity = std::isfinite(hypothesis.secondCost)
                                         ? clamp01((hypothesis.secondCost - hypothesis.cost) /
                                                   (hypothesis.secondCost + 1e-12))
                                         : 1.0;
            const double supportFactor =
                clamp01(static_cast<double>(hypothesis.support) / options.minSupport);
            const double consistencyFactor =
                options.geometryCheck && viewsWithMaps > 0
                    ? clamp01(static_cast<double>(consistentViews) / viewsWithMaps)
                    : 1.0;
            const double confidence =
                photo * (0.5 + 0.5 * ambiguity) * supportFactor * consistencyFactor;

            pixel.valid = true;
            pixel.depth = depth;
            pixel.inverseDepth = 1.0 / depth;
            pixel.normal = hypothesis.normal;
            pixel.cost = hypothesis.cost;
            pixel.secondCost = hypothesis.secondCost; // may stay infinity: no distinct alternative
            pixel.support = hypothesis.support;
            pixel.consistentViews = consistentViews;
            pixel.confidence = confidence;
            pixel.consistent = consistent;
        }
    });
    for (std::size_t index = 0; index < count; ++index) {
        if (usable[index] == 0) {
            continue;
        }
        const PatchMatchPixel& pixel = result.pixels[index];
        if (!pixel.valid) {
            ++result.stats.lowSupportCount;
            continue;
        }
        ++result.stats.validCount;
        result.stats.meanCost += pixel.cost;
        result.stats.meanSupport += static_cast<double>(pixel.support);
        result.stats.meanConfidence += pixel.confidence;
        if (!pixel.consistent) {
            ++result.stats.inconsistentCount;
        }
        if (pixel.confidence < 0.5) {
            ++result.stats.lowConfidenceCount;
        }
    }
    if (result.stats.validCount > 0) {
        result.stats.meanCost /= static_cast<double>(result.stats.validCount);
        result.stats.meanSupport /= static_cast<double>(result.stats.validCount);
        result.stats.meanConfidence /= static_cast<double>(result.stats.validCount);
    }
    return result;
}

PatchMatchComparison compareWithSweep(const PatchMatchResult& patchMatchResult,
                                      const SweepResult& sweep, double depthTolerance)
{
    if (patchMatchResult.width != sweep.width || patchMatchResult.height != sweep.height ||
        patchMatchResult.pixels.size() != sweep.pixels.size()) {
        throw std::invalid_argument("PatchMatch and sweep results are not comparable.");
    }
    if (!std::isfinite(depthTolerance) || depthTolerance < 0.0) {
        throw std::invalid_argument("depthTolerance must be finite and non-negative.");
    }
    PatchMatchComparison comparison;
    comparison.tolerance = depthTolerance;
    for (std::size_t index = 0; index < sweep.pixels.size(); ++index) {
        const PatchMatchPixel& pm = patchMatchResult.pixels[index];
        const SweepPixel& sw = sweep.pixels[index];
        if (pm.valid && sw.valid) {
            ++comparison.bothValid;
            const double diff = std::fabs(pm.depth - sw.depth);
            comparison.meanDepthDiff += diff;
            comparison.maxDepthDiff = std::max(comparison.maxDepthDiff, diff);
            if (diff <= depthTolerance) {
                ++comparison.agree;
            } else {
                ++comparison.disagree;
            }
        } else if (pm.valid) {
            ++comparison.patchMatchOnly;
        } else if (sw.valid) {
            ++comparison.sweepOnly;
        } else {
            ++comparison.bothInvalid;
        }
    }
    if (comparison.bothValid > 0) {
        comparison.meanDepthDiff /= static_cast<double>(comparison.bothValid);
    }
    return comparison;
}

} // namespace arcmesh
