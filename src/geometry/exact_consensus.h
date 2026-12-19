#pragma once

#include "geometry/camera.h"
#include "geometry/sweep.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace arcmesh {

// Multi-view exact photometric consensus depth.
//
// A materially different dense estimator from the plane-sweep / PatchMatch
// family: instead of scoring hypotheses by patch correlation (ZNCC), each
// candidate 3D point is scored by how many views sample the *same* colour
// at its projections (nearest texel, tolerance one quantization step).
// Point-colour equality is exact for a Lambertian surface point under any
// baseline, so wide-baseline views vote directly instead of through a
// patch statistic whose ghosts are offset by one texture cell. Per-view
// label fields (inverse-depth planes) are then optimised jointly with a
// truncated smoothness prior by coarse-to-fine iterated conditional modes
// (ICM), pixels surviving cross-view depth agreement become seeds, and
// the remaining pixels are completed by diffusion inpainting of inverse
// depth from those seeds, accepted only where the exact-agreement count
// at the filled label corroborates them.
//
// Sampling rules, deliberately mirror-checked against the sweep scorer's
// conventions where they overlap: pixel centres are integer coordinates,
// a projection is usable when it lands on a texel centre inside the
// image with positive camera-z, and luminance is the sweep's Rec. 709
// weights. The differences are the point: nearest-texel (not bilinear)
// sampling, an absolute colour tolerance (not correlation invariance),
// votes from every view (not a source subset), and quantization-floor
// abstention - a reference or source colour at or below the tolerance
// carries no colour identity, so it abstains and can never accumulate
// agreement. That abstention is what keeps uniform background (which
// agrees with itself at every depth) out of the result without any
// background model.
// Which photometric quantity an agreement vote compares.
// Luminance is the historical behaviour (exact-consensus-v3). Chromaticity
// compares channel-normalised RGB (r,g,b)/(r+g+b), which is invariant to a
// per-view scalar shading multiplier (Lambertian term): the same surface
// point under different view/light geometry keeps its chromaticity while
// its luminance changes, so luminance equality essentially never fires on
// shaded colour photographs, whereas chromaticity equality does. Grey
// texels carry no chromatic identity and abstain in chromaticity mode.
enum class ExactAgreementMode : std::uint8_t {
    Luminance = 0,
    Chromaticity = 1,
};

struct ExactConsensusOptions {
    std::uint32_t planeCount = 160;      // inverse-depth hypotheses per view
    // Absolute luminance tolerance for an exact-agreement vote. The default
    // is one 8-bit quantization step in the loaded (linear-light) units:
    // same-code-value texels differ by exactly zero, so the vote is an
    // equality test that tolerates +/-1 code value of resampling noise.
    // In Chromaticity mode this tolerance is unused for voting (the
    // chromaticity fields below govern) and only the option stays validated.
    double tolerance = 1.0 / 255.0;
    ExactAgreementMode agreementMode = ExactAgreementMode::Luminance;
    // Chromaticity mode: max per-channel |delta normalised RGB| for a vote.
    double chromaTolerance = 0.02;
    // Chromaticity mode abstention floors (linear-light units): a texel
    // votes only when its channel sum exceeds chromaSumFloor (not near
    // black) and its channel spread (max-min) exceeds
    // chromaSaturationFloor (not achromatic).
    double chromaSaturationFloor = 0.04;
    double chromaSumFloor = 0.05;
    // Smoothness prior weight in count units (one agreeing view = 1.0):
    // penalty per neighbour is lambda * min(|invA - invB|, tau).
    double smoothnessLambda = 64.0;
    double smoothnessTau = 0.1;          // inverse-depth truncation (1/world unit)
    // Cross-view depth agreement for the seed set: relative camera-z gap.
    double consistencyTolerance = 0.02;
    std::uint32_t minConsistentViews = 1; // other views that must agree for a seed
    std::uint32_t minAgreeViews = 2;      // agreeing views (incl. self) for a seed
    bool complete = true;                 // diffusion completion where seeds are absent
    // Agreeing views (incl. self) required at the filled label to accept a
    // completed pixel. 2 = at least one other view corroborates the fill.
    std::uint32_t completionMinAgreeViews = 2;
    // Additionally accept a completed pixel whose distance to the nearest
    // seed is at most this many working-image pixels, even without count
    // corroboration: diffusion inpainting over a short distance of a
    // locally smooth surface is reliable where the data term is merely
    // weak, and those pixels are exactly the silhouette-adjacent holes
    // that otherwise stay open in the fused field. The default (24 px at
    // the stage's working scale) was validated end-to-end on the decisive
    // wide-baseline scenes; 0 disables distance acceptance (count gate
    // only) and leaves those holes open.
    std::uint32_t completionMaxDistancePx = 24;
    std::size_t inpaintIterations = 300;  // Jacobi diffusion sweeps (early stop)
    // Hard cap on the transient agreement-volume bytes (labels * pixels,
    // one byte per count). 0 = unbounded (historical production pattern);
    // a nonzero budget refuses before allocating past it.
    std::uint64_t budgetBytes = 0;
};

struct ExactViewInput {
    Camera camera;
    SweepImage image;   // must cover camera.width * camera.height pixels
    double minDepth = 0.0; // camera-z sweep range for this view, both required
    double maxDepth = 0.0;
};

struct ExactConsensusPixel {
    double depth = 0.0;          // camera-z of the final label (0 when invalid)
    double inverseDepth = 0.0;   // exactly 1 / depth when valid
    std::uint32_t planeIndex = 0;
    std::uint32_t agreeViews = 0;      // exact-colour votes at the final label
    std::uint32_t consistentViews = 0; // other views whose depth agrees there
    bool valid = false;
    bool seed = false;   // survived cross-view agreement (not completed)
    bool filled = false; // accepted from diffusion completion
};

struct ExactConsensusViewStats {
    std::size_t pixels = 0;
    std::size_t informative = 0; // reference colour above the abstention floor
    std::size_t seeds = 0;
    std::size_t filled = 0;
    std::size_t valid = 0;
    std::uint32_t icmSweeps = 0; // sweeps run at the finest level
};

struct ExactConsensusViewResult {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    double minDepth = 0.0;
    double maxDepth = 0.0;
    std::vector<double> planeDepths;        // ascending camera-z hypotheses
    std::vector<double> planeInverseDepths; // uniform in inverse depth
    std::vector<ExactConsensusPixel> pixels; // row-major, width * height
    ExactConsensusViewStats stats;
};

struct ExactConsensusResult {
    std::vector<ExactConsensusViewResult> views; // input order
};

// Runs the estimator over every view. Throws std::invalid_argument for
// malformed inputs (fewer than two views, invalid camera or range,
// image/camera size mismatch) and std::runtime_error when the agreement
// volume would exceed a nonzero budgetBytes. Deterministic: no RNG, no
// threading; identical inputs give byte-identical outputs.
[[nodiscard]] ExactConsensusResult runExactConsensus(
    const std::vector<ExactViewInput>& views, const ExactConsensusOptions& options);

} // namespace arcmesh
