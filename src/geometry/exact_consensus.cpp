#include "geometry/exact_consensus.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <stdexcept>
#include <utility>

namespace arcmesh {
namespace {

// Rec. 709 weights on linear-light RGB, identical to the sweep scorer's
// luminance so both estimators read the same photometric quantity.
constexpr double kLuminanceR = 0.2126;
constexpr double kLuminanceG = 0.7152;
constexpr double kLuminanceB = 0.0722;

[[nodiscard]] double luminanceAt(const float* rgb)
{
    return kLuminanceR * rgb[0] + kLuminanceG * rgb[1] + kLuminanceB * rgb[2];
}

struct ViewData {
    const ExactViewInput* input = nullptr;
    std::vector<float> grey;        // width * height luminance
    // Chromaticity mode only: channel-normalised RGB per pixel (3 floats).
    std::vector<float> chroma;
    std::vector<char> informative;  // mode-dependent vote eligibility
    std::vector<Vec3> rayWorld;     // per-pixel world ray direction (camera-z = 1)
    Vec3 centre;
    std::vector<double> planeDepths;
    std::vector<double> planeInverse;
    std::vector<std::uint32_t> labels; // ICM result, width * height
    std::vector<std::uint32_t> consistent; // cross-view agreement votes
    std::vector<char> seed;
};

void validateOptions(const ExactConsensusOptions& options)
{
    if (options.planeCount < 2) {
        throw std::invalid_argument("Exact consensus needs at least 2 depth planes.");
    }
    if (!std::isfinite(options.tolerance) || options.tolerance <= 0.0) {
        throw std::invalid_argument("Exact consensus tolerance must be positive and finite.");
    }
    if (options.agreementMode == ExactAgreementMode::Chromaticity) {
        if (!std::isfinite(options.chromaTolerance) || options.chromaTolerance <= 0.0 ||
            options.chromaTolerance > 0.5) {
            throw std::invalid_argument(
                "Exact consensus chromaticity tolerance must be in (0, 0.5].");
        }
        if (!std::isfinite(options.chromaSaturationFloor) || options.chromaSaturationFloor < 0.0 ||
            !std::isfinite(options.chromaSumFloor) || options.chromaSumFloor < 0.0) {
            throw std::invalid_argument(
                "Exact consensus chromaticity abstention floors must be finite and >= 0.");
        }
    }
    if (!std::isfinite(options.smoothnessLambda) || options.smoothnessLambda < 0.0) {
        throw std::invalid_argument("Exact consensus smoothness lambda must be finite and >= 0.");
    }
    if (!std::isfinite(options.smoothnessTau) || options.smoothnessTau <= 0.0) {
        throw std::invalid_argument("Exact consensus smoothness tau must be positive and finite.");
    }
    if (!std::isfinite(options.consistencyTolerance) || options.consistencyTolerance < 0.0) {
        throw std::invalid_argument("Exact consensus consistency tolerance must be finite and >= 0.");
    }
}

[[nodiscard]] std::vector<float> greyOf(const SweepImage& image)
{
    std::vector<float> grey(static_cast<std::size_t>(image.width) * image.height);
    for (std::size_t i = 0; i < grey.size(); ++i) {
        grey[i] = static_cast<float>(luminanceAt(image.pixels + i * 3));
    }
    return grey;
}

// Agreement volume: counts[label * pixels + pixel] = agreeing views
// (self included when the reference colour is informative).
[[nodiscard]] std::vector<std::uint8_t> agreementCounts(const ViewData& ref,
                                                        const std::vector<ViewData>& all,
                                                        std::size_t refIndex,
                                                        const ExactConsensusOptions& options)
{
    const Camera& cam = ref.input->camera;
    const std::size_t W = cam.width;
    const std::size_t H = cam.height;
    const std::size_t P = W * H;
    const std::size_t L = ref.planeDepths.size();
    std::vector<std::uint8_t> counts(L * P, 0);
    const double tol = options.tolerance;
    const std::size_t refPixels = P;
    for (std::size_t li = 0; li < L; ++li) {
        const double depth = ref.planeDepths[li];
        std::uint8_t* plane = counts.data() + li * P;
        for (std::size_t p = 0; p < refPixels; ++p) {
            if (!ref.informative[p]) {
                continue;
            }
            std::uint32_t count = 1;
            const double refGrey = ref.grey[p];
            const bool useChroma = options.agreementMode == ExactAgreementMode::Chromaticity;
            const float* refChroma = useChroma ? ref.chroma.data() + p * 3 : nullptr;
            const Vec3 world = ref.centre + ref.rayWorld[p] * depth;
            for (std::size_t sj = 0; sj < all.size(); ++sj) {
                if (sj == refIndex) {
                    continue;
                }
                const ViewData& src = all[sj];
                const ProjectedPoint proj = project(src.input->camera, world);
                if (!proj.valid) {
                    continue;
                }
                const long ui = std::lround(proj.u);
                const long vi = std::lround(proj.v);
                const long sw = static_cast<long>(src.input->camera.width);
                const long sh = static_cast<long>(src.input->camera.height);
                if (ui < 0 || ui >= sw || vi < 0 || vi >= sh) {
                    continue;
                }
                const std::size_t sp = static_cast<std::size_t>(vi) * static_cast<std::size_t>(sw) +
                                       static_cast<std::size_t>(ui);
                if (!src.informative[sp]) {
                    continue;
                }
                if (useChroma) {
                    const float* srcChroma = src.chroma.data() + sp * 3;
                    if (std::fabs(static_cast<double>(srcChroma[0]) - refChroma[0]) <=
                            options.chromaTolerance &&
                        std::fabs(static_cast<double>(srcChroma[1]) - refChroma[1]) <=
                            options.chromaTolerance &&
                        std::fabs(static_cast<double>(srcChroma[2]) - refChroma[2]) <=
                            options.chromaTolerance) {
                        ++count;
                    }
                } else if (std::fabs(static_cast<double>(src.grey[sp]) - refGrey) <= tol) {
                    ++count;
                }
            }
            plane[p] = static_cast<std::uint8_t>(count);
        }
    }
    return counts;
}

struct Level {
    std::uint32_t W = 0;
    std::uint32_t H = 0;
    std::vector<float> cost;      // labels * W * H (negated counts, pooled by mean)
    std::vector<char> valid;      // any informative subpixel
};

// One ICM level: checkerboard sweeps of exact per-pixel minimisation of
// data + truncated pairwise smoothness against current neighbour labels.
std::uint32_t icmLevel(const Level& level, const std::vector<double>& invPlanes,
                       const ExactConsensusOptions& options, std::vector<std::uint32_t>& labels)
{
    const std::size_t W = level.W;
    const std::size_t H = level.H;
    const std::size_t P = W * H;
    const std::size_t L = invPlanes.size();
    const double lam = options.smoothnessLambda;
    const double tau = options.smoothnessTau;
    std::vector<double> neighbourInv(4);
    std::vector<char> neighbourOk(4);
    std::uint32_t sweepsRun = 0;
    constexpr std::uint32_t kMaxSweeps = 64;
    for (std::uint32_t sweep = 0; sweep < kMaxSweeps; ++sweep) {
        sweepsRun = sweep + 1;
        std::uint32_t changed = 0;
        for (std::uint32_t parity = 0; parity < 2; ++parity) {
            for (std::uint32_t y = 0; y < H; ++y) {
                for (std::uint32_t x = 0; x < W; ++x) {
                    if (((x + y) & 1u) != parity) {
                        continue;
                    }
                    const std::size_t p = static_cast<std::size_t>(y) * W + x;
                    if (!level.valid[p]) {
                        continue;
                    }
                    // Neighbour inverse depths (4-neighbourhood, in-bounds + valid only).
                    const long nx[4] = {static_cast<long>(x) - 1, static_cast<long>(x) + 1,
                                        static_cast<long>(x), static_cast<long>(x)};
                    const long ny[4] = {static_cast<long>(y), static_cast<long>(y),
                                        static_cast<long>(y) - 1, static_cast<long>(y) + 1};
                    std::size_t nn = 0;
                    for (int k = 0; k < 4; ++k) {
                        neighbourOk[nn] = 0;
                        neighbourInv[nn] = 0.0;
                        if (nx[k] >= 0 && nx[k] < static_cast<long>(W) && ny[k] >= 0 &&
                            ny[k] < static_cast<long>(H)) {
                            const std::size_t q = static_cast<std::size_t>(ny[k]) * W +
                                                  static_cast<std::size_t>(nx[k]);
                            if (level.valid[q]) {
                                neighbourOk[nn] = 1;
                                neighbourInv[nn] = invPlanes[labels[q]];
                            }
                        }
                        ++nn;
                    }
                    double bestCost = std::numeric_limits<double>::infinity();
                    std::uint32_t bestLabel = labels[p];
                    for (std::size_t li = 0; li < L; ++li) {
                        double total = static_cast<double>(level.cost[li * P + p]);
                        const double inv = invPlanes[li];
                        for (std::size_t k = 0; k < nn; ++k) {
                            if (neighbourOk[k]) {
                                total += lam * std::min(std::fabs(inv - neighbourInv[k]), tau);
                            }
                        }
                        if (total < bestCost) {
                            bestCost = total;
                            bestLabel = static_cast<std::uint32_t>(li);
                        }
                    }
                    if (bestLabel != labels[p]) {
                        labels[p] = bestLabel;
                        ++changed;
                    }
                }
            }
        }
        if (changed == 0) {
            break;
        }
    }
    return sweepsRun;
}

[[nodiscard]] Level poolLevel(const Level& in, std::size_t labels)
{
    Level out;
    out.W = (in.W + 1) / 2;
    out.H = (in.H + 1) / 2;
    const std::size_t P = static_cast<std::size_t>(out.W) * out.H;
    out.cost.assign(labels * P, 0.0f);
    out.valid.assign(P, 0);
    const std::size_t inP = static_cast<std::size_t>(in.W) * in.H;
    for (std::uint32_t y = 0; y < out.H; ++y) {
        for (std::uint32_t x = 0; x < out.W; ++x) {
            const std::size_t op = static_cast<std::size_t>(y) * out.W + x;
            float sum = 0.0f;
            std::uint32_t n = 0;
            for (std::uint32_t dy = 0; dy < 2; ++dy) {
                for (std::uint32_t dx = 0; dx < 2; ++dx) {
                    const std::uint32_t sx = 2 * x + dx;
                    const std::uint32_t sy = 2 * y + dy;
                    if (sx >= in.W || sy >= in.H) {
                        continue;
                    }
                    const std::size_t sp = static_cast<std::size_t>(sy) * in.W + sx;
                    if (in.valid[sp]) {
                        out.valid[op] = 1;
                    }
                    ++n;
                    (void)inP;
                    for (std::size_t li = 0; li < labels; ++li) {
                        out.cost[li * P + op] += in.cost[li * inP + sp];
                    }
                }
            }
            if (n > 0) {
                for (std::size_t li = 0; li < labels; ++li) {
                    out.cost[li * P + op] /= static_cast<float>(n);
                }
            }
        }
    }
    return out;
}

// Nearest-neighbour upsample of labels from a pooled level to the finer dims.
[[nodiscard]] std::vector<std::uint32_t> upsampleLabels(const std::vector<std::uint32_t>& coarse,
                                                        std::uint32_t cw, std::uint32_t ch,
                                                        std::uint32_t fw, std::uint32_t fh)
{
    std::vector<std::uint32_t> fine(static_cast<std::size_t>(fw) * fh);
    for (std::uint32_t y = 0; y < fh; ++y) {
        const std::uint32_t cy = std::min(y / 2, ch - 1);
        for (std::uint32_t x = 0; x < fw; ++x) {
            const std::uint32_t cx = std::min(x / 2, cw - 1);
            fine[static_cast<std::size_t>(y) * fw + x] =
                coarse[static_cast<std::size_t>(cy) * cw + cx];
        }
    }
    return fine;
}

// Diffusion inpainting of inverse depth from fixed seeds: nearest-seed
// initialisation (multi-source BFS) then Jacobi neighbour-mean sweeps
// with fixed pixels clamped. Also returns each pixel's BFS distance to
// the nearest seed (0 at seeds).
void inpaintInverse(std::vector<double>& inv, const std::vector<char>& fixed, std::uint32_t W,
                    std::uint32_t H, std::size_t iterations, std::vector<std::uint32_t>& distance)
{
    const std::size_t P = static_cast<std::size_t>(W) * H;
    distance.assign(P, std::numeric_limits<std::uint32_t>::max());
    // BFS initialisation.
    std::vector<char> known(P, 0);
    std::deque<std::size_t> queue;
    for (std::size_t p = 0; p < P; ++p) {
        if (fixed[p]) {
            known[p] = 1;
            distance[p] = 0;
            queue.push_back(p);
        }
    }
    if (queue.empty()) {
        return;
    }
    const auto neighbours = [&](std::size_t p, auto&& fn) {
        const std::size_t x = p % W;
        const std::size_t y = p / W;
        if (x > 0) fn(p - 1);
        if (x + 1 < W) fn(p + 1);
        if (y > 0) fn(p - W);
        if (y + 1 < H) fn(p + W);
    };
    while (!queue.empty()) {
        const std::size_t p = queue.front();
        queue.pop_front();
        neighbours(p, [&](std::size_t q) {
            if (!known[q]) {
                known[q] = 1;
                distance[q] = distance[p] + 1;
                inv[q] = inv[p];
                queue.push_back(q);
            }
        });
    }
    std::vector<double> next = inv;
    for (std::size_t iter = 0; iter < iterations; ++iter) {
        double maxDelta = 0.0;
        for (std::size_t p = 0; p < P; ++p) {
            if (fixed[p]) {
                continue;
            }
            double sum = 0.0;
            std::uint32_t n = 0;
            neighbours(p, [&](std::size_t q) {
                sum += inv[q];
                ++n;
            });
            if (n > 0) {
                next[p] = sum / static_cast<double>(n);
                maxDelta = std::max(maxDelta, std::fabs(next[p] - inv[p]));
            }
        }
        inv.swap(next);
        if (maxDelta < 1e-7) {
            break;
        }
    }
}

} // namespace

ExactConsensusResult runExactConsensus(const std::vector<ExactViewInput>& views,
                                       const ExactConsensusOptions& options)
{
    validateOptions(options);
    if (views.size() < 2) {
        throw std::invalid_argument("Exact consensus needs at least two views.");
    }
    if (views.size() > 255) {
        throw std::invalid_argument("Exact consensus supports at most 255 views (vote count).");
    }

    std::vector<ViewData> data;
    data.reserve(views.size());
    for (const ExactViewInput& view : views) {
        if (!isFinite(view.camera)) {
            throw std::invalid_argument("Exact consensus got a non-finite camera.");
        }
        requireValidCamera(view.camera);
        if (view.image.width != view.camera.width || view.image.height != view.camera.height ||
            view.image.pixels == nullptr) {
            throw std::invalid_argument(
                "Exact consensus image does not cover its camera's pixel grid.");
        }
        if (!(view.minDepth > 0.0) || !(view.maxDepth > view.minDepth) ||
            !std::isfinite(view.minDepth) || !std::isfinite(view.maxDepth)) {
            throw std::invalid_argument("Exact consensus depth range must satisfy 0 < min < max.");
        }
        ViewData vd;
        vd.input = &view;
        vd.grey = greyOf(view.image);
        const std::size_t P = static_cast<std::size_t>(view.camera.width) * view.camera.height;
        vd.informative.assign(P, 0);
        if (options.agreementMode == ExactAgreementMode::Chromaticity) {
            vd.chroma.assign(P * 3, 0.0F);
            for (std::size_t p = 0; p < P; ++p) {
                const float* rgb = view.image.pixels + p * 3;
                const double sum = static_cast<double>(rgb[0]) + rgb[1] + rgb[2];
                const double hi = std::max({static_cast<double>(rgb[0]),
                                            static_cast<double>(rgb[1]),
                                            static_cast<double>(rgb[2])});
                const double lo = std::min({static_cast<double>(rgb[0]),
                                            static_cast<double>(rgb[1]),
                                            static_cast<double>(rgb[2])});
                const double denom = sum > 1e-12 ? sum : 1.0;
                vd.chroma[p * 3 + 0] = static_cast<float>(rgb[0] / denom);
                vd.chroma[p * 3 + 1] = static_cast<float>(rgb[1] / denom);
                vd.chroma[p * 3 + 2] = static_cast<float>(rgb[2] / denom);
                vd.informative[p] = (sum > options.chromaSumFloor &&
                                     (hi - lo) > options.chromaSaturationFloor)
                                        ? 1
                                        : 0;
            }
        } else {
            for (std::size_t p = 0; p < P; ++p) {
                vd.informative[p] = vd.grey[p] > static_cast<float>(options.tolerance) ? 1 : 0;
            }
        }
        vd.centre = view.camera.worldToCamera.center();
        vd.rayWorld.resize(P);
        for (std::uint32_t y = 0; y < view.camera.height; ++y) {
            for (std::uint32_t x = 0; x < view.camera.width; ++x) {
                const UnprojectedPoint up =
                    unproject(view.camera, static_cast<double>(x), static_cast<double>(y), 1.0);
                const std::size_t p = static_cast<std::size_t>(y) * view.camera.width + x;
                vd.rayWorld[p] = up.valid ? (up.world - vd.centre) : Vec3{0.0, 0.0, 0.0};
            }
        }
        const double invMax = 1.0 / view.minDepth;
        const double invMin = 1.0 / view.maxDepth;
        vd.planeDepths.reserve(options.planeCount);
        for (std::uint32_t k = 0; k < options.planeCount; ++k) {
            const double fraction = static_cast<double>(k) /
                                    static_cast<double>(options.planeCount - 1);
            const double inv = invMax + (invMin - invMax) * fraction;
            vd.planeInverse.push_back(inv);
            vd.planeDepths.push_back(1.0 / inv);
        }
        // inv descends from 1/minDepth to 1/maxDepth, so planeDepths ascends
        // (plane 0 = nearest), matching SweepResult's ordering.
        vd.labels.assign(P, 0);
        vd.consistent.assign(P, 0);
        vd.seed.assign(P, 0);
        data.push_back(std::move(vd));
    }

    const std::size_t L = options.planeCount;
    ExactConsensusResult result;
    result.views.resize(data.size());
    std::vector<std::uint32_t> finestSweeps(data.size(), 0);

    // Phase 1: per-view agreement volumes + multiscale ICM.
    for (std::size_t vi = 0; vi < data.size(); ++vi) {
        ViewData& vd = data[vi];
        const std::size_t W = vd.input->camera.width;
        const std::size_t H = vd.input->camera.height;
        const std::size_t P = W * H;
        if (options.budgetBytes > 0 &&
            static_cast<std::uint64_t>(L * P) > options.budgetBytes) {
            throw std::runtime_error(
                "Exact consensus agreement volume exceeds the byte budget; lower "
                "--exact-planes or the working scale, then run again.");
        }
        const std::vector<std::uint8_t> counts = agreementCounts(vd, data, vi, options);
        // Finest level.
        std::vector<Level> levels;
        Level finest;
        finest.W = static_cast<std::uint32_t>(W);
        finest.H = static_cast<std::uint32_t>(H);
        finest.cost.resize(L * P);
        for (std::size_t i = 0; i < L * P; ++i) {
            finest.cost[i] = -static_cast<float>(counts[i]);
        }
        finest.valid = vd.informative;
        levels.push_back(std::move(finest));
        while (levels.back().W >= 32 && levels.back().H >= 32 && levels.size() < 4) {
            levels.push_back(poolLevel(levels.back(), L));
        }
        // Coarsest -> finest.
        std::vector<std::uint32_t> labels;
        const Level& coarsest = levels.back();
        labels.assign(static_cast<std::size_t>(coarsest.W) * coarsest.H, 0);
        {
            const std::size_t CP = static_cast<std::size_t>(coarsest.W) * coarsest.H;
            for (std::size_t p = 0; p < CP; ++p) {
                float best = std::numeric_limits<float>::infinity();
                std::uint32_t bl = 0;
                for (std::size_t li = 0; li < L; ++li) {
                    const float c = coarsest.cost[li * CP + p];
                    if (c < best) {
                        best = c;
                        bl = static_cast<std::uint32_t>(li);
                    }
                }
                labels[p] = bl;
            }
        }
        for (std::size_t lvl = levels.size(); lvl-- > 0;) {
            const Level& level = levels[lvl];
            if (lvl + 1 < levels.size()) {
                labels = upsampleLabels(labels, levels[lvl + 1].W, levels[lvl + 1].H, level.W,
                                        level.H);
            }
            const std::uint32_t sweeps =
                icmLevel(level, vd.planeInverse, options, labels);
            if (lvl == 0) {
                finestSweeps[vi] = sweeps;
            }
        }
        vd.labels = std::move(labels);
    }

    // Phase 2: cross-view depth agreement + seed set.
    for (std::size_t vi = 0; vi < data.size(); ++vi) {
        ViewData& vd = data[vi];
        const std::size_t W = vd.input->camera.width;
        const std::size_t H = vd.input->camera.height;
        const std::size_t P = W * H;
        for (std::size_t p = 0; p < P; ++p) {
            if (!vd.informative[p]) {
                continue;
            }
            const double depth = vd.planeDepths[vd.labels[p]];
            const Vec3 world = vd.centre + vd.rayWorld[p] * depth;
            std::uint32_t agree = 0;
            for (std::size_t sj = 0; sj < data.size(); ++sj) {
                if (sj == vi) {
                    continue;
                }
                const ViewData& other = data[sj];
                const ProjectedPoint proj = project(other.input->camera, world);
                if (!proj.valid) {
                    continue;
                }
                const long ui = std::lround(proj.u);
                const long vi2 = std::lround(proj.v);
                const long sw = static_cast<long>(other.input->camera.width);
                const long sh = static_cast<long>(other.input->camera.height);
                if (ui < 0 || ui >= sw || vi2 < 0 || vi2 >= sh) {
                    continue;
                }
                const std::size_t q = static_cast<std::size_t>(vi2) *
                                          static_cast<std::size_t>(sw) +
                                      static_cast<std::size_t>(ui);
                if (!other.informative[q]) {
                    continue;
                }
                const double otherDepth = other.planeDepths[other.labels[q]];
                const double scale = std::max(proj.depth, otherDepth);
                if (std::fabs(proj.depth - otherDepth) <= options.consistencyTolerance * scale) {
                    ++agree;
                }
            }
            vd.consistent[p] = agree;
        }
    }

    // Phase 3: seeds, completion, assembly.
    for (std::size_t vi = 0; vi < data.size(); ++vi) {
        ViewData& vd = data[vi];
        const std::size_t W = vd.input->camera.width;
        const std::size_t H = vd.input->camera.height;
        const std::size_t P = W * H;
        const std::vector<std::uint8_t> counts = agreementCounts(vd, data, vi, options);
        const auto countAt = [&](std::size_t p, std::uint32_t label) -> std::uint32_t {
            return counts[static_cast<std::size_t>(label) * P + p];
        };
        std::size_t seedCount = 0;
        for (std::size_t p = 0; p < P; ++p) {
            vd.seed[p] = (vd.informative[p] && countAt(p, vd.labels[p]) >= options.minAgreeViews &&
                          vd.consistent[p] >= options.minConsistentViews)
                             ? 1
                             : 0;
            if (vd.seed[p]) {
                ++seedCount;
            }
        }
        std::vector<std::uint32_t> finalLabels = vd.labels;
        std::vector<char> filledFlag(P, 0);
        if (options.complete && seedCount > 0) {
            std::vector<double> inv(P);
            for (std::size_t p = 0; p < P; ++p) {
                inv[p] = vd.planeInverse[vd.labels[p]];
            }
            std::vector<std::uint32_t> seedDistance;
            inpaintInverse(inv, vd.seed, static_cast<std::uint32_t>(W),
                           static_cast<std::uint32_t>(H), options.inpaintIterations, seedDistance);
            for (std::size_t p = 0; p < P; ++p) {
                if (!vd.informative[p] || vd.seed[p]) {
                    continue;
                }
                // Nearest plane to the inpainted inverse depth.
                std::uint32_t bestLabel = 0;
                double bestDiff = std::numeric_limits<double>::infinity();
                for (std::size_t li = 0; li < L; ++li) {
                    const double d = std::fabs(vd.planeInverse[li] - inv[p]);
                    if (d < bestDiff) {
                        bestDiff = d;
                        bestLabel = static_cast<std::uint32_t>(li);
                    }
                }
                const bool corroborated = countAt(p, bestLabel) >= options.completionMinAgreeViews;
                const bool nearSeed = options.completionMaxDistancePx > 0 &&
                                      seedDistance[p] <= options.completionMaxDistancePx;
                if (corroborated || nearSeed) {
                    finalLabels[p] = bestLabel;
                    filledFlag[p] = 1;
                }
            }
        }
        ExactConsensusViewResult& out = result.views[vi];
        out.width = static_cast<std::uint32_t>(W);
        out.height = static_cast<std::uint32_t>(H);
        out.minDepth = vd.input->minDepth;
        out.maxDepth = vd.input->maxDepth;
        out.planeDepths = vd.planeDepths;
        out.planeInverseDepths = vd.planeInverse;
        out.pixels.resize(P);
        std::size_t informativeCount = 0;
        std::size_t filledCount = 0;
        std::size_t validCount = 0;
        for (std::size_t p = 0; p < P; ++p) {
            if (vd.informative[p]) {
                ++informativeCount;
            }
            ExactConsensusPixel& px = out.pixels[p];
            px.planeIndex = finalLabels[p];
            px.agreeViews = countAt(p, finalLabels[p]);
            px.consistentViews = vd.consistent[p];
            px.seed = vd.seed[p] != 0;
            px.filled = filledFlag[p] != 0;
            px.valid = px.seed || px.filled;
            if (px.valid) {
                px.depth = vd.planeDepths[finalLabels[p]];
                px.inverseDepth = vd.planeInverse[finalLabels[p]];
                ++validCount;
                if (px.filled) {
                    ++filledCount;
                }
            }
        }
        out.stats.pixels = P;
        out.stats.informative = informativeCount;
        out.stats.seeds = seedCount;
        out.stats.filled = filledCount;
        out.stats.valid = validCount;
        out.stats.icmSweeps = finestSweeps[vi];
    }
    return result;
}

} // namespace arcmesh
