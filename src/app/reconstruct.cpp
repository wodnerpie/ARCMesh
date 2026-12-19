// T023 `arcmesh reconstruct`: RGB images and a COLMAP model to a textured mesh, through a
// stage graph that checkpoints, resumes and stops on budget.
//
// The runner in pipeline.cpp knows nothing about geometry; this file assembles the concrete
// stages and writes their artifacts. The stage bodies themselves are the shared surface stage
// (surface_stage.cpp), the same code `arcmesh texture` runs in one pass, so a change to how a
// view is loaded or a texel is chosen reaches both commands.
//
// Stage graph, in declaration order (the declaration order is the execution order):
//
//   load-model   model.json                    the resolved view set and its input digests
//   depth-<id>   depth/<id>.depth             one plane sweep per view, so a resume redoes one
//   fuse         field.tsdf                   every depth map into one sparse TSDF
//   extract      mesh.ply                     marching cubes over that field
//   atlas        atlas.json                   charts and packing, with the density search
//   bake         texture.amtex, texture.json  visibility-aware colour
//   export       model.glb                    glTF 2.0 with the embedded PNG
//   audit        audit.json                   mesh topology and volume statistics
//
// `--geometry-only` declares the same graph minus atlas/bake/export, so a dense-geometry
// experiment stops after the audited observed mesh. The geometry stages keep their exact
// fingerprints either way, a geometry-only run never touches the texture artifacts a full
// run left in the same directory, and `--freeze` works in both modes because the
// comparability config does not include the flag: the mesh stages are the same stages.
//
// --device cpu|gpu routes the dense sweep, the PatchMatch refinement and the TSDF fusion
// through the SYCL kernels (gpu/sweep.cpp, gpu/patchmatch.cpp, gpu/fusion.cpp) on one shared
// lazily-created DeviceContext; cpu is the default and the reference. Only a gpu run changes
// the sweep/fuse fingerprints (";device=gpu"), so earlier CPU records still skip while a gpu
// run invalidates the affected records and their dependants.
// PENDING PAIRING: the GPU sweep scorer token is split in dense_backend.h. CPU and GPU
// fingerprints already differed by device tag; this split separates old GPU history from
// new GPU history (CPU keeps warped-fronto-v2; GPU carries a legacy label until the
// corrected projected-offset kernel defines ARCMESH_GPU_SWEEP_PROJECTED_PATCHES in
// gpu/sweep.h, then a corrected label) so no legacy GPU sweep result is trusted under a
// corrected claim. See buildStages.
// --refine-occ is wired on both backends (the GPU kernel packs the first-pass occlusion
// maps; src/app/dense_backend.h owns the fail-closed admission list and the fingerprint
// tokens): best-k aggregation, the facing checks, --refine2 and --exact-consensus remain
// CPU-only and are refused on --device gpu before any device is touched, never dropped
// silently and never answered with a CPU fallback. Extraction/audit stay on the host in
// both modes.
// --budget-memory-mib bounds the runner's host stage peak records, the fuse stage's own
// census/field/publication preflight (CPU and GPU), AND, on --device gpu, the DeviceContext
// owned-bytes ceiling enforced before allocation (GpuError outOfBudget).
//
// One stage per view is the point of the graph: a sweep is the expensive part on real data, and
// a run that fails in fusion must not redo the sweeps.

#include "colmap/model.h"
#include "dense_backend.h"
#include "exact_feed_confidence.h"
#include "gpu/device_info.h"
#include "gpu/fusion.h"
#include "gpu/runtime.h"
// Direct consumer of the sweep pairing interface: the corrected-kernel
// patch defines ARCMESH_GPU_SWEEP_PROJECTED_PATCHES in this header; this
// translation unit must not rely on it arriving transitively.
#include "gpu/sweep.h"
#include "geometry/component_support.h"
#include "geometry/exact_consensus.h"
#include "geometry/mesh_audit.h"
#include "geometry/patchmatch.h"
#include "gpu/patchmatch.h"
#include "geometry/ply.h"
#include "json_escape.h"
#include "json_read.h"
#include "pipeline.h"
#include "atlas_record.h"
#include "photometric_bake.h"
#include "stage_artifacts.h"
#include "surface_stage.h"

// The shared stage bodies are their own translation unit (src/app/surface_stage.cpp,
// registered on the arcmesh target), so this file only needs the declarations.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <functional>
#include <memory>
#include <optional>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using arcmesh::app::PipelineOptions;
using arcmesh::app::PipelineResult;
using arcmesh::app::Stage;
using arcmesh::app::StageContext;
using arcmesh::app::StageOutcome;
using arcmesh::app::StageRecord;
using arcmesh::app::StageStatus;
namespace artifacts = arcmesh::app::artifacts;
namespace json = arcmesh::app::json_parse;
namespace surface = arcmesh::app::surface;
namespace dense = arcmesh::app::dense;
namespace dense_backend = arcmesh::app::dense_backend;
using arcmesh::app::AtlasRecord;
using arcmesh::app::atlasDocument;
using arcmesh::app::readAtlasRecord;
using arcmesh::app::writeExportAttemptRecord;

// Algorithm revision tokens carried by stage fingerprints. A fingerprint is
// the only evidence a resumed run has that its artifacts were produced by
// the semantics it is about to trust, so any semantic change to a stage's
// production algorithm must bump that stage's token here — otherwise an
// older build's artifacts skip silently under the new binary (the warped
// sweep scorer and the atlas overlap elimination both shipped exactly
// that way). Tokens are appended unconditionally, so records written by
// builds that predate a token rerun the bound stage once and then skip
// normally; compatible records are unaffected.
// Sweep scorer revisions live in dense_backend.h: the CPU token stays
// "warped-fronto-v2", while the GPU token splits into an honest legacy
// label and the corrected projected-kernel label (PENDING PAIRING - see
// dense_backend.h). The pairing flag is compile-time: the corrected SYCL
// sweep patch (src/gpu/sweep*, separate owner) must define
// ARCMESH_GPU_SWEEP_PROJECTED_PATCHES in src/gpu/sweep.h; until it lands,
// every GPU fingerprint minted here carries the legacy label, which no
// historical GPU record carries, so no legacy GPU result is trusted.
#if defined(ARCMESH_GPU_SWEEP_PROJECTED_PATCHES)
constexpr bool kGpuSweepKernelPaired = true;
#else
constexpr bool kGpuSweepKernelPaired = false;
#endif
constexpr const char* kAtlasOverlapRevision = "positive-area-rejected-v1";
constexpr const char* kBakeEvaluatorRevision = "zero-blend-geometric-v1";
constexpr std::uint32_t kMinimumAtlas = 64;
constexpr std::uint32_t kMaximumAtlas = 8192;
constexpr std::uint32_t kRecordSchemaVersion = 1;
// Preflight invalidation marker for a recorded export pair (see verifyExportPair below).
constexpr std::string_view kExportInvalidatedName = "export_invalidated.json";

struct Options {
    std::filesystem::path model;
    std::filesystem::path images;
    std::filesystem::path run;
    std::vector<std::uint64_t> views; // empty: every model image whose file exists
    std::uint32_t sourcesPerView = 2;
    std::uint32_t refineSources = 0; // 0 = sourcesPerView; refine-only multi-view source count
    bool refineTrimWorst = false;
    std::uint32_t refineBestSources = 0; // 0 = legacy mean/trim aggregation in refine scoring
    bool refineOcclusion = false; // CPU refine: attach first-pass source depth maps as occlusionDepth
    bool refineFacing = false; // CPU refine: hypothesis self-visibility (plane facing) check
    bool sweepFacing = false; // CPU sweep: fronto-centre facing check in the depth stages
    std::uint32_t planes = 64;
    std::uint32_t patch = 2;
    std::uint32_t minSupport = 1;
    std::uint32_t consistency = 0; // 0: off (default, fingerprints unchanged); >0: pre-fusion cross-view agreement filter
    bool consistencyLocalTol = false; // experimental: agreement tol = local inverse-depth plane spacing (v3)
    bool consistencySoft = false; // experimental: keep all valid depths, write per-pixel agreement-fraction weights for fusion
    double consistencySoftAbstainWeight = -1.0; // <0: 0 (current); >=0: soft-mode confidence for pixels with zero decisive votes
    bool consistencyCovisible = false; // experimental W33: denominator-aware distinct-centre admissions on top of the legacy rule (hard mode only)
    bool consistencyGeoIndependent = false; // experimental W34: triangulation-conditioned distinct-centre admissions on top of the legacy rule (hard mode only, separate from W33)
    std::uint32_t refine = 0; // 0: off (default); >0: experimental PatchMatch refinement iterations per view, pre-fusion
    std::uint32_t refine2 = 0; // 0: off; >0: second PatchMatch round seeded by round-1 output (requires --refine, CPU only)
    bool exactConsensus = false; // opt-in exact-agreement estimator (CPU only); preferred depth feed when on
    std::uint32_t exactPlanes = 160;
    double exactTolerance = 1.0 / 255.0; // one 8-bit quantization step in loaded units
    double exactLambda = 64.0;
    double exactTau = 0.1;
    double exactScale = 1.0; // stage working scale in (0, 1]; exact votes need full resolution
    std::uint32_t exactFillDistance = 24; // working-image px; 0: count-gated completion only
    bool exactChroma = false; // opt-in shading-invariant chromaticity agreement (requires --exact-consensus)
    double exactChromaTolerance = 0.02; // max per-channel normalised-RGB difference for a vote
    double extractMinWeight = -1.0; // <0: current behavior (1 in --consistency-soft mode, else 0); >=0: explicit marching-cubes minWeight
    double extractSeedWeight = -1.0; // <0: off (default, fingerprints unchanged); >=0: confidence-seeded extraction - seed voxels at this weight, grow 26-connected through gate-passing voxels, extract only the grown mask
    // Opt-in support-aware cleanup of disconnected extraction components. It
    // requires an explicit extraction min-weight gate (or --consistency-soft)
    // so the fusion-support floor is frozen with the command, not inferred.
    bool extractComponentSupport = false;
    // Opt-in tiny-component (debris) cleanup: remove non-largest components
    // with few faces and negligible area share. Recorded in extract-debris.json
    // and excluded from the default path so existing runs are unchanged.
    bool extractDebrisCleanup = false;
    // Opt-in single-object retention: keep only the largest connected component after
    // extraction/debris pruning. Observed detached fragments are dropped, never filled;
    // recorded in extract-debris.json and bound into the extract fingerprint.
    bool extractKeepLargest = false;
    double depthMin = 0.0;
    double depthMax = 0.0;
    // Opt-in W30 robust sparse-depth range. The default keeps the historical
    // per-view 5/95 quintiles exactly, so no existing fingerprint or result
    // changes unless the caller asks for the candidate policy.
    bool depthRangeRobust = false;
    // Opt-in full-cloud range: project every sparse model point into the view
    // (2/98, 12% margin) instead of only that image's own track depths. This is
    // the photos workflow's range policy, not a default.
    bool depthRangeCloud = false;
    double scale = 0.25;
    // `--scale auto` spends the source resolution up to the supported working
    // grid instead of the fixed 0.25; resolved after the preflight measures the
    // source image size, before any stage is declared.
    bool scaleAuto = false;
    double voxel = 0.0;
    double voxelScale = 1.0; // opt-in multiplier on the derived two-pixel voxel size
    std::uint32_t atlas = 2048;
    std::uint32_t gutter = 4;
    double texelsPerUnit = 0.0;
    bool resume = true;
    bool geometryOnly = false;
    std::string exportPolicy = "preserve"; // preserve (gaps kept) | watertight (labelled fill)
    // Opt-in photometric albedo recovery at the bake seam: the dense stages keep
    // reading --images (normalised working images), while the bake stage reads
    // the original linear-light captures from --bake-images and removes
    // exposure/WB/vignette/shading variation before the unchanged atlas bake.
    // Defaults leave every fingerprint, artifact and byte untouched.
    std::filesystem::path bakeImages;
    bool albedoRecovery = false;
    std::string device = "cpu"; // cpu (reference, default) | gpu (SYCL kernels on the Arc A770)
    bool deviceExplicit = false; // true only when --device appears on the line
    std::optional<double> budgetSeconds;
    std::uint64_t budgetBytes = 0;
    std::optional<std::filesystem::path> freeze;
    // One-shot geometry handoff: adopt a verified producer run's mesh instead of
    // re-running the geometry stages. CPU-only slice, fresh destination run only.
    std::optional<std::filesystem::path> adoptGeometry; // source run directory (read-only)
    std::optional<std::filesystem::path> adoptBaseline;  // explicit producer baseline JSON
    bool resumeExplicit = false; // true only when --resume appears on the command line
    bool json = false;
};

double secondsSince(const std::chrono::steady_clock::time_point& start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// Per-call GPU time attribution appended to a stage detail AFTER its
// "(<device>, device ... s, device peak N bytes)" parenthesis, so the
// paired-run comparator's device-seconds pattern keeps matching the prefix
// and the breakdown stays free text outside it. `seconds` in the parenthesis
// remains the whole-call wall time; compute is summed device time, transfer
// is summed copy time, hostWait is time blocked in waits and yield is the
// pacer's deliberate sleep. `complete 0` marks a bucket whose profiling
// timestamps were partly unavailable (its seconds are then a lower bound).
void appendGpuTelemetry(std::ostringstream& detail, const arcmesh::KernelTimeStats& telemetry)
{
    detail << ", telemetry compute " << telemetry.deviceComputeSeconds << " s, transfer "
           << telemetry.deviceTransferSeconds() << " s, wait " << telemetry.hostWaitSeconds
           << " s, yield " << telemetry.pacedYieldSeconds << " s, complete "
           << (telemetry.complete() ? 1 : 0);
    // Draft (instrumentation tranche, not built): decomposition counts
    // appended AFTER the legacy substring above, which stays byte-identical
    // (successor parsers anchor on it with an unanchored regex search).
    // Mean pacer sleep for arms from this instrumented binary =
    // pacedYieldSeconds / yieldSleeps (historical arms stay ambiguous).
    // Counts accompany complete=0 too: they remain lower-bound counts of
    // attempted work, exactly like the seconds beside them.
    detail << ", counts compute " << telemetry.computeMeasuredEvents << "/"
           << telemetry.computeEvents << " transfer " << telemetry.uploadMeasuredEvents << "/"
           << telemetry.uploadEvents << "," << telemetry.downloadMeasuredEvents << "/"
           << telemetry.downloadEvents << " sleeps " << telemetry.yieldSleeps << " sleepmax "
           << telemetry.yieldSleepMaxSeconds << " batches " << telemetry.batchWaits
           << " batchwaitmax " << telemetry.batchWaitMaxSeconds;
}

// Opt-in confidence-seeded extraction mask (--extract-seed-weight W). Seeds are the voxels whose
// accumulated integration weight reaches the seed threshold; the mask grows 26-connected from the
// seeds through voxels that pass the extraction gate (weight > 0 and weight >= gate - the exact
// rule sampleVoxel applies). Every gate-passing voxel outside the grown mask gets its integration
// weight cleared (free-space evidence is kept), so marching cubes extracts only the seeded region.
// With the flag absent this never runs and the field is never modified. The result is independent
// of iteration order: the mask is a set, so the grown region and the extracted mesh are deterministic.
struct SeededMaskStats {
    std::size_t seeds = 0;
    std::size_t grown = 0;
    std::size_t dropped = 0;
};

SeededMaskStats applySeededExtractionMask(arcmesh::FusionResult& field, float gate, float seedWeight)
{
    struct Coord {
        std::int64_t x = 0;
        std::int64_t y = 0;
        std::int64_t z = 0;
        bool operator==(const Coord& other) const
        {
            return x == other.x && y == other.y && z == other.z;
        }
    };
    struct CoordHash {
        std::size_t operator()(const Coord& c) const
        {
            std::size_t h = std::hash<std::int64_t>{}(c.x);
            h = h * 1000003u ^ std::hash<std::int64_t>{}(c.y);
            h = h * 1000003u ^ std::hash<std::int64_t>{}(c.z);
            return h;
        }
    };
    const std::size_t bs = static_cast<std::size_t>(field.blockSize);
    const float seed = std::max(seedWeight, gate);
    // Every gate-passing voxel by global coordinate, mapped to its (block, voxel) storage slot.
    std::unordered_map<Coord, std::pair<std::size_t, std::size_t>, CoordHash> allowed;
    for (std::size_t bi = 0; bi < field.blocks.size(); ++bi) {
        const arcmesh::FusionBlock& block = field.blocks[bi];
        const std::int64_t ox = block.key.x * static_cast<std::int64_t>(bs);
        const std::int64_t oy = block.key.y * static_cast<std::int64_t>(bs);
        const std::int64_t oz = block.key.z * static_cast<std::int64_t>(bs);
        for (std::size_t v = 0; v < block.voxels.size(); ++v) {
            const float weight = block.voxels[v].weight;
            if (weight > 0.0f && weight >= gate) {
                const std::int64_t lx = static_cast<std::int64_t>(v % bs);
                const std::int64_t ly = static_cast<std::int64_t>((v / bs) % bs);
                const std::int64_t lz = static_cast<std::int64_t>(v / (bs * bs));
                allowed[{ox + lx, oy + ly, oz + lz}] = {bi, v};
            }
        }
    }
    std::unordered_set<Coord, CoordHash> visited;
    std::queue<Coord> frontier;
    for (const auto& entry : allowed) {
        const arcmesh::FusionVoxel& voxel =
            field.blocks[entry.second.first].voxels[entry.second.second];
        if (voxel.weight >= seed) {
            visited.insert(entry.first);
            frontier.push(entry.first);
        }
    }
    SeededMaskStats stats;
    stats.seeds = visited.size();
    while (!frontier.empty()) {
        const Coord current = frontier.front();
        frontier.pop();
        for (std::int64_t dx = -1; dx <= 1; ++dx) {
            for (std::int64_t dy = -1; dy <= 1; ++dy) {
                for (std::int64_t dz = -1; dz <= 1; ++dz) {
                    if (dx == 0 && dy == 0 && dz == 0) {
                        continue;
                    }
                    const Coord neighbor{current.x + dx, current.y + dy, current.z + dz};
                    const auto found = allowed.find(neighbor);
                    if (found != allowed.end() && visited.insert(neighbor).second) {
                        frontier.push(neighbor);
                    }
                }
            }
        }
    }
    stats.grown = visited.size();
    stats.dropped = allowed.size() - visited.size();
    for (const auto& entry : allowed) {
        if (visited.find(entry.first) == visited.end()) {
            field.blocks[entry.second.first].voxels[entry.second.second].weight = 0.0f;
        }
    }
    return stats;
}

std::uint64_t parseId(std::wstring_view text, const wchar_t* flag)
{
    try {
        std::size_t used = 0;
        const auto value = std::stoull(std::wstring(text), &used);
        if (used != text.size() || value == 0) {
            throw std::invalid_argument("bad id");
        }
        return value;
    } catch (...) {
        std::wstring message = std::wstring(L"Invalid positive image id for ") + flag;
        throw std::invalid_argument(std::string(message.begin(), message.end()));
    }
}

std::uint32_t parseCount(std::wstring_view flag, const wchar_t* text)
{
    try {
        const std::wstring value(text);
        std::size_t used = 0;
        const auto parsed = std::stoull(value, &used);
        if (used != value.size() || parsed > 0xffffffffull) {
            throw std::invalid_argument("bad count");
        }
        return static_cast<std::uint32_t>(parsed);
    } catch (...) {
        std::wstring message =
            std::wstring(flag) + L" wants a non-negative integer, got " + std::wstring(text);
        throw std::invalid_argument(std::string(message.begin(), message.end()));
    }
}

double parseNumber(std::wstring_view flag, const wchar_t* text)
{
    try {
        const std::wstring value(text);
        std::size_t used = 0;
        const double parsed = std::stod(value, &used);
        if (used != value.size() || !std::isfinite(parsed)) {
            throw std::invalid_argument("bad number");
        }
        return parsed;
    } catch (...) {
        std::wstring message = std::wstring(flag) + L" wants a number, got " + std::wstring(text);
        throw std::invalid_argument(std::string(message.begin(), message.end()));
    }
}

std::vector<std::uint64_t> parseIdList(const wchar_t* text)
{
    const std::wstring value(text);
    std::vector<std::uint64_t> ids;
    std::size_t start = 0;
    while (start <= value.size()) {
        const auto comma = value.find(L',', start);
        const auto part = value.substr(start, comma == std::wstring::npos ? std::wstring::npos
                                                                         : comma - start);
        if (!part.empty()) {
            const std::uint64_t id = parseId(part, L"--views");
            if (std::find(ids.begin(), ids.end(), id) != ids.end()) {
                throw std::invalid_argument(
                    "--views names image id " + std::to_string(id) +
                    " twice: a view contributes once, and its depth and colour both come from "
                    "that one entry");
            }
            ids.push_back(id);
        }
        if (comma == std::wstring::npos) {
            break;
        }
        start = comma + 1;
    }
    return ids;
}

Options parse(int count, wchar_t* const args[])
{
    Options options;
    auto needValue = [&](int& index) -> const wchar_t* {
        if (++index == count) {
            throw std::invalid_argument("Reconstruct option missing its value.");
        }
        return args[index];
    };
    for (int index = 0; index < count; ++index) {
        const std::wstring_view flag = args[index];
        if (flag == L"--json") {
            options.json = true;
        } else if (flag == L"--model") {
            options.model = needValue(index);
        } else if (flag == L"--images") {
            options.images = needValue(index);
        } else if (flag == L"--run") {
            options.run = needValue(index);
        } else if (flag == L"--views") {
            options.views = parseIdList(needValue(index));
        } else if (flag == L"--sources-per-view") {
            options.sourcesPerView = parseCount(flag, needValue(index));
        } else if (flag == L"--refine-sources") {
            options.refineSources = parseCount(flag, needValue(index));
        } else if (flag == L"--refine-trim-worst") {
            options.refineTrimWorst = true;
        } else if (flag == L"--refine-best-sources") {
            options.refineBestSources = parseCount(flag, needValue(index));
        } else if (flag == L"--refine-occ") {
            options.refineOcclusion = true;
        } else if (flag == L"--refine-facing") {
            options.refineFacing = true;
        } else if (flag == L"--sweep-facing") {
            options.sweepFacing = true;
        } else if (flag == L"--planes") {
            options.planes = parseCount(flag, needValue(index));
        } else if (flag == L"--patch") {
            options.patch = parseCount(flag, needValue(index));
        } else if (flag == L"--min-support") {
            options.minSupport = parseCount(flag, needValue(index));
        } else if (flag == L"--consistency") {
            options.consistency = parseCount(flag, needValue(index));
        } else if (flag == L"--consistency-local-tol") {
            options.consistencyLocalTol = true;
        } else if (flag == L"--consistency-soft") {
            options.consistencySoft = true;
        } else if (flag == L"--consistency-soft-abstain-weight") {
            const double value = parseNumber(flag, needValue(index));
            if (value < 0.0 || value > 1.0) {
                throw std::invalid_argument("--consistency-soft-abstain-weight must be in [0, 1].");
            }
            options.consistencySoftAbstainWeight = value;
        } else if (flag == L"--consistency-covisible") {
            options.consistencyCovisible = true;
        } else if (flag == L"--consistency-geo-independent") {
            options.consistencyGeoIndependent = true;
        } else if (flag == L"--refine") {
            options.refine = parseCount(flag, needValue(index));
        } else if (flag == L"--refine2") {
            options.refine2 = parseCount(flag, needValue(index));
        } else if (flag == L"--exact-consensus") {
            options.exactConsensus = true;
        } else if (flag == L"--exact-planes") {
            options.exactPlanes = parseCount(flag, needValue(index));
        } else if (flag == L"--exact-tolerance") {
            options.exactTolerance = parseNumber(flag, needValue(index));
        } else if (flag == L"--exact-lambda") {
            options.exactLambda = parseNumber(flag, needValue(index));
        } else if (flag == L"--exact-tau") {
            options.exactTau = parseNumber(flag, needValue(index));
        } else if (flag == L"--exact-scale") {
            options.exactScale = parseNumber(flag, needValue(index));
        } else if (flag == L"--exact-fill-distance") {
            options.exactFillDistance = parseCount(flag, needValue(index));
        } else if (flag == L"--exact-chroma") {
            options.exactChroma = true;
        } else if (flag == L"--exact-chroma-tolerance") {
            options.exactChromaTolerance = parseNumber(flag, needValue(index));
        } else if (flag == L"--extract-min-weight") {
            const double value = parseNumber(flag, needValue(index));
            if (value < 0.0) {
                throw std::invalid_argument("--extract-min-weight must be in [0, 64].");
            }
            options.extractMinWeight = value;
        } else if (flag == L"--extract-seed-weight") {
            const double value = parseNumber(flag, needValue(index));
            if (value < 0.0) {
                throw std::invalid_argument("--extract-seed-weight must be in [0, 64].");
            }
            options.extractSeedWeight = value;
        } else if (flag == L"--extract-component-support") {
            options.extractComponentSupport = true;
        } else if (flag == L"--extract-debris-cleanup") {
            options.extractDebrisCleanup = true;
        } else if (flag == L"--extract-keep-largest") {
            options.extractKeepLargest = true;
        } else if (flag == L"--depth-min") {
            options.depthMin = parseNumber(flag, needValue(index));
        } else if (flag == L"--depth-max") {
            options.depthMax = parseNumber(flag, needValue(index));
        } else if (flag == L"--depth-range") {
            const std::wstring value(needValue(index));
            if (value == L"robust" || value == L"robust-v1") {
                options.depthRangeRobust = true;
                options.depthRangeCloud = false;
            } else if (value == L"cloud" || value == L"cloud-v1" ||
                       value == L"sparse-cloud") {
                options.depthRangeCloud = true;
                options.depthRangeRobust = false;
            } else if (value == L"sparse-quantile" || value == L"legacy") {
                options.depthRangeRobust = false;
                options.depthRangeCloud = false;
            } else {
                throw std::invalid_argument(
                    "--depth-range must be sparse-quantile (default), robust, or cloud.");
            }
        } else if (flag == L"--scale") {
            const std::wstring value(needValue(index));
            if (value == L"auto") {
                options.scaleAuto = true;
                options.scale = 1.0; // resolved from the source image size after preflight
            } else {
                options.scale = parseNumber(flag, value.c_str());
                options.scaleAuto = false;
            }
        } else if (flag == L"--voxel") {
            options.voxel = parseNumber(flag, needValue(index));
        } else if (flag == L"--voxel-scale") {
            const double value = parseNumber(flag, needValue(index));
            if (!(value >= 0.25 && value <= 8.0)) {
                throw std::invalid_argument("--voxel-scale must be in [0.25, 8].");
            }
            options.voxelScale = value;
        } else if (flag == L"--atlas") {
            options.atlas = parseCount(flag, needValue(index));
        } else if (flag == L"--gutter") {
            options.gutter = parseCount(flag, needValue(index));
        } else if (flag == L"--texels-per-unit") {
            options.texelsPerUnit = parseNumber(flag, needValue(index));
        } else if (flag == L"--resume") {
            options.resume = true;
            options.resumeExplicit = true;
        } else if (flag == L"--geometry-only") {
            options.geometryOnly = true;
        } else if (flag == L"--export-policy") {
            const std::wstring value(needValue(index));
            if (value != L"preserve" && value != L"watertight") {
                throw std::invalid_argument("--export-policy must be preserve or watertight.");
            }
            options.exportPolicy = std::string(value.begin(), value.end());
        } else if (flag == L"--device") {
            const std::wstring value(needValue(index));
            if (options.deviceExplicit) {
                throw std::invalid_argument(dense_backend::kRepeatedDeviceRefusal);
            }
            if (value != L"cpu" && value != L"gpu") {
                throw std::invalid_argument("--device must be cpu or gpu.");
            }
            options.deviceExplicit = true;
            options.device = std::string(value.begin(), value.end());
        } else if (flag == L"--budget-seconds") {
            options.budgetSeconds = parseNumber(flag, needValue(index));
        } else if (flag == L"--budget-memory-mib") {
            options.budgetBytes =
                static_cast<std::uint64_t>(parseNumber(flag, needValue(index))) * 1024ull * 1024ull;
        } else if (flag == L"--freeze") {
            options.freeze = needValue(index);
        } else if (flag == L"--adopt-geometry") {
            options.adoptGeometry = needValue(index);
        } else if (flag == L"--adopt-baseline") {
            options.adoptBaseline = needValue(index);
        } else if (flag == L"--bake-images") {
            options.bakeImages = needValue(index);
        } else if (flag == L"--albedo-recovery") {
            options.albedoRecovery = true;
        } else {
            throw std::invalid_argument("Unknown reconstruct option.");
        }
    }

    if (options.model.empty() || options.images.empty() || options.run.empty()) {
        throw std::invalid_argument(
            "Reconstruct requires --model DIRECTORY --images DIRECTORY --run DIRECTORY. "
            "Optional: [--views ID[,ID]] [--sources-per-view N] [--refine-sources N] "
            "[--refine-trim-worst] [--planes N] [--patch N] "
            "[--min-support N] [--consistency N] [--consistency-local-tol] [--consistency-soft] "
            "[--refine-best-sources N] [--refine-occ] [--refine-facing] [--sweep-facing] "
            "[--consistency-soft-abstain-weight W] [--consistency-covisible] [--consistency-geo-independent] "
            "[--refine N] [--refine2 N] [--exact-consensus] [--exact-planes N] "
            "[--exact-tolerance X] [--exact-lambda X] [--exact-tau X] [--exact-scale S] "
            "[--exact-fill-distance N] [--exact-chroma] [--exact-chroma-tolerance X] "
            "[--extract-min-weight W] [--extract-seed-weight W] "
            "[--extract-component-support] [--extract-debris-cleanup] [--extract-keep-largest] "
            "[--depth-min D] [--depth-max D] [--depth-range sparse-quantile|robust|cloud] "
            "[--scale S|auto] [--voxel V] "
            "[--atlas N] [--gutter N] [--texels-per-unit D] [--resume] [--geometry-only] "
            "[--export-policy preserve|watertight] "
            "[--bake-images DIR [--albedo-recovery]] "
            "[--device cpu|gpu] [--budget-seconds S] [--budget-memory-mib M] [--freeze PATH] "
            "[--adopt-geometry SRC_RUN [--adopt-baseline PATH]] [--json].");
    }
    if (options.planes < 2) {
        throw std::invalid_argument("--planes must be at least 2.");
    }
    if (options.patch > 8) {
        throw std::invalid_argument("--patch must be at most 8.");
    }
    if (!options.scaleAuto && (!(options.scale > 0.0) || options.scale > 1.0)) {
        throw std::invalid_argument("--scale must be in (0, 1] or auto: it is the fraction of "
                                    "the source resolution every stage works at, and auto picks "
                                    "the finest scale that fits the supported working grid.");
    }
    if (options.voxel < 0.0) {
        throw std::invalid_argument("--voxel must be positive, or zero to derive it from the "
                                    "depth range.");
    }
    if (options.atlas < kMinimumAtlas || options.atlas > kMaximumAtlas) {
        throw std::invalid_argument("--atlas must be between 64 and 8192 texels.");
    }
    if (options.gutter > 64) {
        throw std::invalid_argument("--gutter must be at most 64 texels.");
    }
    if (options.texelsPerUnit < 0.0) {
        throw std::invalid_argument(
            "--texels-per-unit must be positive, or zero to derive it from the depth maps.");
    }
    if (options.adoptBaseline.has_value() && !options.adoptGeometry.has_value()) {
        throw std::invalid_argument("--adopt-baseline requires --adopt-geometry.");
    }
    if (!options.bakeImages.empty()) {
        std::error_code error;
        if (!std::filesystem::is_directory(options.bakeImages, error) || error) {
            throw std::invalid_argument("--bake-images is not a directory: " +
                                        options.bakeImages.generic_string());
        }
    }
    if (options.albedoRecovery && options.bakeImages.empty()) {
        throw std::invalid_argument(
            "--albedo-recovery requires --bake-images DIR: the bake reads the original "
            "linear-light captures while the dense stages keep their normalised images.");
    }
    if (options.albedoRecovery && options.geometryOnly) {
        throw std::invalid_argument(
            "--albedo-recovery needs the atlas/bake/export stages and cannot be combined "
            "with --geometry-only.");
    }
    if (options.adoptGeometry.has_value()) {
        if (options.freeze.has_value()) {
            throw std::invalid_argument(
                "--adopt-geometry cannot be combined with --freeze: the one-shot handoff never "
                "writes a baseline, and an arbitrary --freeze path must not overwrite an old one "
                "(including the source run's baseline).");
        }
        if (options.resumeExplicit) {
            throw std::invalid_argument(
                "--adopt-geometry is one-shot into a NEW run directory and cannot be combined "
                "with an explicit --resume.");
        }
        if (options.geometryOnly) {
            throw std::invalid_argument(
                "--adopt-geometry cannot be combined with --geometry-only: adopting geometry "
                "is the texture/export handoff, not a geometry-only run.");
        }
        if (options.device != "cpu") {
            throw std::invalid_argument(
                "--adopt-geometry requires --device cpu (this handoff slice is CPU-only).");
        }
        if (!(options.texelsPerUnit > 0.0)) {
            throw std::invalid_argument(
                "--adopt-geometry requires an explicit positive --texels-per-unit: no source "
                "depth maps are copied, so the atlas density must be given, not derived.");
        }
    }
    if (options.sourcesPerView < 1 || options.sourcesPerView > 8) {
        throw std::invalid_argument("--sources-per-view must be between 1 and 8.");
    }
    if (options.refineSources > 8) {
        throw std::invalid_argument("--refine-sources must be between 1 and 8.");
    }
    if (options.refineSources > 0 && options.refine <= 0) {
        throw std::invalid_argument("--refine-sources requires --refine N");
    }
    if (options.refineTrimWorst && options.refine <= 0) {
        throw std::invalid_argument("--refine-trim-worst requires --refine N");
    }
    if (options.refineBestSources > 8) {
        throw std::invalid_argument("--refine-best-sources must be between 1 and 8.");
    }
    if (options.refineBestSources > 0 && options.refine <= 0) {
        throw std::invalid_argument("--refine-best-sources requires --refine N");
    }
    if (options.refineOcclusion && options.refine <= 0) {
        throw std::invalid_argument("--refine-occ requires --refine N");
    }
    if (options.refineFacing && options.refine <= 0) {
        throw std::invalid_argument("--refine-facing requires --refine N");
    }
    if (options.refine2 > 0 && options.refine <= 0) {
        throw std::invalid_argument("--refine2 requires --refine N");
    }
    // Fail-closed GPU admission (dense_backend.h): --refine-occ is wired on
    // the GPU refine path, so it is admitted; best-k aggregation, the facing
    // checks, --refine2 and --exact-consensus exist only on CPU and refuse
    // here, in parsing, before any device discovery.
    {
        dense_backend::ReconstructCombo combo;
        combo.device = options.device;
        combo.refineBestSources = options.refineBestSources;
        combo.refineFacing = options.refineFacing;
        combo.sweepFacing = options.sweepFacing;
        combo.refine2 = options.refine2;
        combo.exactConsensus = options.exactConsensus;
        if (const auto refusal = dense_backend::validateReconstructCombo(combo)) {
            throw std::invalid_argument(*refusal);
        }
    }
    if (options.exactPlanes < 2) {
        throw std::invalid_argument("--exact-planes must be at least 2.");
    }
    if (!(options.exactTolerance > 0.0) || !std::isfinite(options.exactTolerance)) {
        throw std::invalid_argument("--exact-tolerance must be positive and finite.");
    }
    if (!(options.exactLambda >= 0.0) || !std::isfinite(options.exactLambda)) {
        throw std::invalid_argument("--exact-lambda must be finite and >= 0.");
    }
    if (!(options.exactTau > 0.0) || !std::isfinite(options.exactTau)) {
        throw std::invalid_argument("--exact-tau must be positive and finite.");
    }
    if (!(options.exactScale > 0.0) || options.exactScale > 1.0) {
        throw std::invalid_argument("--exact-scale must be in (0, 1] (default 1.0).");
    }
    if (!(options.exactChromaTolerance > 0.0) || options.exactChromaTolerance > 0.5 ||
        !std::isfinite(options.exactChromaTolerance)) {
        throw std::invalid_argument("--exact-chroma-tolerance must be in (0, 0.5].");
    }
    if (!options.exactConsensus &&
        (options.exactPlanes != 160 || options.exactTolerance != 1.0 / 255.0 ||
         options.exactLambda != 64.0 || options.exactTau != 0.1 || options.exactScale != 1.0 ||
         options.exactFillDistance != 24 || options.exactChroma ||
         options.exactChromaTolerance != 0.02)) {
        throw std::invalid_argument(
            "--exact-planes/--exact-tolerance/--exact-lambda/--exact-tau/--exact-scale/"
            "--exact-fill-distance/--exact-chroma/--exact-chroma-tolerance require "
            "--exact-consensus.");
    }
    if (options.budgetSeconds.has_value() && !(*options.budgetSeconds > 0.0)) {
        throw std::invalid_argument("--budget-seconds must be positive.");
    }
    if (options.depthMax > 0.0 && options.depthMin > 0.0 &&
        options.depthMax <= options.depthMin) {
        throw std::invalid_argument("--depth-max must be greater than --depth-min.");
    }
    if (options.depthRangeRobust && options.depthRangeCloud) {
        throw std::invalid_argument(
            "--depth-range robust and cloud are separate policies; choose one.");
    }
    if (options.extractMinWeight > 64.0) {
        throw std::invalid_argument("--extract-min-weight must be in [0, 64] (the fusion weight cap).");
    }
    if (options.extractSeedWeight > 64.0) {
        throw std::invalid_argument("--extract-seed-weight must be in [0, 64] (the fusion weight cap).");
    }
    if (options.extractComponentSupport && options.extractMinWeight < 0.0 &&
        !options.consistencySoft) {
        throw std::invalid_argument(
            "--extract-component-support requires --extract-min-weight W (or --consistency-soft): "
            "the component test needs the frozen fusion-support floor, not an implicit zero.");
    }
    if (options.consistencySoftAbstainWeight >= 0.0 && !options.consistencySoft) {
        throw std::invalid_argument("--consistency-soft-abstain-weight requires --consistency-soft.");
    }
    if (options.consistencySoft && options.consistency == 0) {
        throw std::invalid_argument("--consistency-soft requires --consistency N > 0.");
    }
    if (options.consistencyCovisible && options.consistency == 0) {
        throw std::invalid_argument(
            "--consistency-covisible requires --consistency N > 0: it supplements the "
            "legacy agreement floor, it does not replace it.");
    }
    if (options.consistencyCovisible && options.consistencySoft) {
        throw std::invalid_argument(
            "--consistency-covisible cannot be combined with --consistency-soft in v1: "
            "soft mode keeps every depth with weights; the covisible rule is a hard "
            "admission rule.");
    }
    if (options.consistencyGeoIndependent && options.consistency == 0) {
        throw std::invalid_argument(
            "--consistency-geo-independent requires --consistency N > 0: it supplements "
            "the legacy agreement floor, it does not replace it.");
    }
    if (options.consistencyGeoIndependent && options.consistencySoft) {
        throw std::invalid_argument(
            "--consistency-geo-independent cannot be combined with --consistency-soft "
            "in v1: soft mode keeps every depth with weights; the geometric rule is a "
            "hard admission rule.");
    }
    if (options.consistencyGeoIndependent && options.consistencyCovisible) {
        throw std::invalid_argument(
            "--consistency-geo-independent cannot be combined with "
            "--consistency-covisible: W34 is a separate candidate rule on the legacy "
            "rule, never stacked on W33.");
    }
    return options;
}

// The options, in the groups the stages actually read. Each group is a stage fingerprint's
// text, so a command line that changes one group re-runs the stages that read that group and
// only those: changing --voxel after a four-minute sweep must not throw the sweeps away,
// because a sweep does not read the voxel size.
//
// The device backend is appended to the sweep/fuse fingerprints only when it is gpu: cpu
// keeps the exact historical fingerprint strings, so records written by earlier binaries
// still skip, while a gpu run gets a materially different fingerprint and invalidates the
// affected records and everything downstream of them.
std::string deviceTag(const Options& options)
{
    return options.device == "gpu" ? ";device=gpu" : "";
}

// One shared DeviceContext for the whole run, created lazily at the first GPU stage so a
// resumed CPU run never touches the device and a GPU resume recreates it in this process.
// One GPU job at a time is the stage graph's declaration order plus the paced kernels.
struct GpuRuntime {
    std::optional<arcmesh::DeviceContext> context;
    std::string deviceName;
    bool ensured = false;
    // Set only after a GPU kernel call returns successfully in this
    // invocation. Context creation alone (ensure() above, before any
    // sweep/refine/fuse work) must never be reported as device execution:
    // a stage that fails before or during its first kernel leaves this
    // false, and a fully-skipped resume never ensures at all.
    bool executedWork = false;
    // 0 keeps the runtime default. When set (from --budget-memory-mib), it is ALSO the
    // DeviceContext owned-bytes ceiling: allocateBytes refuses allocations beyond it
    // with GpuError(outOfBudget) before anything is allocated, so the same flag bounds
    // both the runner's host stage peak records and real device memory. The runner's
    // budget alone never bounds VRAM.
    std::uint64_t memoryBudgetBytes = 0;

    void ensure()
    {
        if (ensured) {
            return;
        }
        const arcmesh::DeviceDiscovery discovery = arcmesh::discoverArcDevices();
        if (!discovery.selected.has_value()) {
            throw std::runtime_error(
                "--device gpu requires the selected Arc A770 on Level Zero; discovery found no "
                "suitable device (run 'arcmesh doctor'). The CPU reference is not a silent "
                "fallback.");
        }
        arcmesh::MemoryLimits limits;
        if (memoryBudgetBytes > 0) {
            limits.ownedBytes = memoryBudgetBytes;
        }
        context.emplace(discovery.selected->device, limits);
        deviceName = discovery.devices[discovery.selected->index].name;
        ensured = true;
    }
};

std::string sweepConfiguration(const Options& options)
{
    std::ostringstream text;
    text << std::setprecision(12);
    text << "planes=" << options.planes << ";patch=" << options.patch
         << ";min_support=" << options.minSupport << ";depth_min=" << options.depthMin
         << ";depth_max=" << options.depthMax << ";scale=" << options.scale
         << ";sources_per_view=" << options.sourcesPerView;
    // Appended only when enabled so the historical default fingerprints stay
    // byte-identical. The plan digest is appended by buildStages once the
    // preflight has measured it.
    if (options.depthRangeRobust) {
        text << ";depth_range=robust-v1";
    }
    if (options.depthRangeCloud) {
        text << ";depth_range=cloud-v1";
    }
    if (options.sweepFacing) {
        text << ";facing=fronto-v1";
    }
    return text.str();
}

// Derived-voxel floor for the exact-consensus feed: 2.5 inverse-depth plane
// spacings at the mean depth. Exact depths are quantised to planes; a voxel
// finer than ~2.5 spacings leaves quantisation-scale slits and double walls
// (detached surface patches offset by ~3 spacings) in the fused band, while
// the gate's surface tolerances are several spacings wide at these ranges,
// so the coarser voxel costs no measurable accuracy. The factor is a
// property of the quantisation, not of any scene. 0 when the exact feed is
// off or the operator named --voxel (their size stands as given).
[[nodiscard]] double exactVoxelFloor(const Options& options, double minDepth, double maxDepth)
{
    if (!options.exactConsensus || options.voxel > 0.0 || options.exactPlanes < 2 ||
        !(minDepth > 0.0) || !(maxDepth > minDepth)) {
        return 0.0;
    }
    const double zMean = 0.5 * (minDepth + maxDepth);
    const double dInv = (1.0 / minDepth - 1.0 / maxDepth) /
                        static_cast<double>(options.exactPlanes - 1);
    return 2.5 * zMean * zMean * dInv;
}

std::string geometryConfiguration(const Options& options)
{
    std::ostringstream text;
    text << std::setprecision(12);
    text << sweepConfiguration(options) << ";voxel=" << options.voxel;
    if (options.voxelScale != 1.0) {
        std::ostringstream scaleTag;
        scaleTag << std::setprecision(12) << ";voxel_scale=" << options.voxelScale;
        text << scaleTag.str();
    }
    // Appended only when enabled so the default fingerprints stay byte-identical to
    // existing runs; a candidate run re-fuses and reruns dependants via this string.
    if (options.consistency > 0) {
        text << ";consistency=" << options.consistency;
        if (options.consistencyLocalTol) {
            text << ";tol=local-planes";
        }
        if (options.consistencyCovisible) {
            text << ";consistency_mode=covisible-v1";
        }
        if (options.consistencyGeoIndependent) {
            text << ";consistency_mode=geo-independent-v1";
        }
    }
    if (options.refine > 0) {
        text << ";refine=" << options.refine;
    }
    if (options.refine2 > 0) {
        text << ";refine2=" << options.refine2;
    }
    if (options.exactConsensus) {
        text << ";exact=exact-consensus-v3;planes=" << options.exactPlanes
             << ";tol=" << options.exactTolerance << ";lambda=" << options.exactLambda
             << ";tau=" << options.exactTau << ";exact_scale=" << options.exactScale
             << ";fill_dist=" << options.exactFillDistance;
        if (options.exactChroma) {
            text << ";chroma=chromaticity;chroma_tol=" << options.exactChromaTolerance;
        }
    }
    return text.str();
}

std::string atlasConfiguration(const Options& options)
{
    std::ostringstream text;
    text << std::setprecision(12);
    text << "atlas=" << options.atlas << ";gutter=" << options.gutter
         << ";texels_per_unit=" << options.texelsPerUnit;
    return text.str();
}

// The one string the report and the baseline print: every group, in one line.
std::string describeConfiguration(const Options& options)
{
    return geometryConfiguration(options) + ";" + atlasConfiguration(options);
}

// ---------------------------------------------------------------------------------------
// Preflight: the model, the resolved view set and the input digests.
//
// The runner needs every stage's fingerprint before the first stage runs, and a fingerprint
// cannot be computed from an artifact that does not exist yet. So the command resolves the view
// set and hashes its inputs once, up front; `load-model` records that preflight as its artifact
// instead of repeating the work. This is also where a bad model, or an image that is not where
// the model says it is, fails: before a run directory exists and before a stage has run.
// ---------------------------------------------------------------------------------------

struct ViewFacts {
    std::uint64_t id = 0;
    std::string name;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::string sha256;
    std::uint64_t cameraId = 0;
    double focal = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    std::string cameraIdentity; // canonical pose/intrinsics used in both digests
};

// Stored evidence that a copied run predates content identity: its model.json
// and manifest still use the path-inclusive digest. It is accepted only after
// the current bytes reproduce that digest and the manifest actually used it.
struct LegacyIdentity {
    std::string digest;
    std::string model;
    std::string images;
    std::string modelJsonSha256;
    std::string manifestSha256;
};

struct Preflight {
    arcmesh::ColmapModel model;
    std::vector<ViewFacts> views;
    std::vector<std::pair<std::string, std::string>> modelFiles; // name, sha256
    // Content identity: model file bytes, selected view names/image bytes and
    // cameras, with no directory names. New stage fingerprints use this.
    std::string contentDigest; // full SHA-256 hex
    // Legacy path-inclusive FNV identity, retained as stored provenance and for
    // migrating pre-content runs.
    std::string pathDigest; // 16 hex
    // The identity stage fingerprints actually use: contentDigest for new runs,
    // or a verified legacy digest when resuming an old copied run.
    std::string digest;
    std::string identityMode = "content";
    std::optional<LegacyIdentity> legacy;
    std::string identityNote; // why legacy adoption was or was not used
    std::string priorManifestSha256;
    std::uint64_t sourceBytes = 0;
    // W30 opt-in robust sparse-depth plan, computed from the model alone.
    std::optional<dense::SparseRangePlan> rangePlan;
    // Opt-in bake-only image directory: resolved file names per selected view (same
    // order as `views`) and a content digest bound into the bake fingerprint.
    std::string bakeImagesDigest;
    std::vector<std::string> bakeImageNames;
};

[[nodiscard]] std::string cameraDigest(const arcmesh::Camera& camera)
{
    std::ostringstream text;
    text << std::setprecision(17) << camera.id << ':' << camera.width << 'x' << camera.height
         << ':' << camera.intrinsics.fx << ',' << camera.intrinsics.fy << ','
         << camera.intrinsics.cx << ',' << camera.intrinsics.cy << ',' << camera.intrinsics.k1
         << ',' << camera.intrinsics.k2 << ',' << camera.intrinsics.p1 << ','
         << camera.intrinsics.p2 << ',' << camera.intrinsics.k3 << ':';
    for (const double value : camera.worldToCamera.rotation.m) {
        text << value << ',';
    }
    text << camera.worldToCamera.translation.x << ',' << camera.worldToCamera.translation.y << ','
         << camera.worldToCamera.translation.z;
    return text.str();
}

[[nodiscard]] std::string sha256OfText(const std::string& text)
{
    return arcmesh::sha256Hex(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
}

// The pre-content identity. It is deliberately exactly the old formula so a
// legacy model.json/manifest can be reproduced and migrated without guessing.
[[nodiscard]] std::string legacyDigestFor(const std::string& modelPath,
                                          const std::string& imagesPath,
                                          const std::vector<std::pair<std::string, std::string>>& files,
                                          const std::vector<ViewFacts>& views)
{
    std::ostringstream text;
    text << std::setprecision(17) << "model=" << modelPath << ";images=" << imagesPath << ';';
    for (const auto& file : files) {
        text << file.first << '=' << file.second << ';';
    }
    for (const ViewFacts& view : views) {
        text << view.id << ':' << view.name << ':' << view.sha256 << ':' << view.cameraIdentity
             << ';';
    }
    return artifacts::hex64(artifacts::fnv1a(text.str()));
}

// The new content identity: no directory names, but every model file byte,
// selected image name/byte hash and full camera pose/intrinsics.
[[nodiscard]] std::string contentDigestFor(
    const std::vector<std::pair<std::string, std::string>>& files,
    const std::vector<ViewFacts>& views)
{
    std::ostringstream text;
    text << std::setprecision(17) << "content=v1;";
    for (const auto& file : files) {
        text << file.first << '=' << file.second << ';';
    }
    for (const ViewFacts& view : views) {
        text << view.id << ':' << view.name << ':' << view.sha256 << ':' << view.cameraIdentity
             << ';';
    }
    return sha256OfText(text.str());
}

// A copied legacy run is reusable only when the bytes on disk still reproduce
// the digest stored in model.json AND the existing manifest used that digest in
// the load-model fingerprint. Anything malformed or mismatched falls back to the
// content identity, which makes the normal fingerprint mismatch rerun the stages.
void adoptLegacyIdentity(const Options& options, Preflight& facts)
{
    const std::filesystem::path modelJson = options.run / "model.json";
    const std::filesystem::path manifest = options.run / "manifest.json";
    std::error_code error;
    if (std::filesystem::is_regular_file(manifest, error) && !error) {
        try {
            facts.priorManifestSha256 = arcmesh::sha256FileHex(manifest);
        } catch (const std::exception& e) {
            facts.identityNote = std::string("prior manifest unreadable: ") + e.what();
        }
    }
    if (!std::filesystem::is_regular_file(modelJson, error) || error) {
        facts.identityNote = "no prior model.json; content identity";
        return;
    }
    json::JsonValue model;
    if (!arcmesh::app::readJsonFile(modelJson, model) ||
        model.kind != json::JsonValue::Kind::object) {
        facts.identityNote = "prior model.json malformed; content identity";
        return;
    }
    std::string loadFingerprint;
    for (const auto& record : arcmesh::app::readManifest(options.run)) {
        if (record.name == "load-model") {
            loadFingerprint = record.fingerprint;
            break;
        }
    }
    const std::string priorContent = arcmesh::app::jsonText(model.member("content_digest"));
    const std::string priorDigest = arcmesh::app::jsonText(model.member("digest"));
    const std::string priorModel = arcmesh::app::jsonText(model.member("model"));
    const std::string priorImages = arcmesh::app::jsonText(model.member("images"));
    if (!priorContent.empty()) {
        if (priorContent != facts.contentDigest) {
            facts.identityNote = "prior content identity differs; stages rerun";
            return;
        }
        if (loadFingerprint.find("model:" + facts.contentDigest + ";") != std::string::npos) {
            facts.identityNote = "prior content identity matches";
            return;
        }
        // A mixed state can exist if a legacy run's load-model ran once and wrote
        // the new model.json while the manifest still records the legacy digest.
        const std::string storedPath = arcmesh::app::jsonText(model.member("path_digest"));
        std::string legacyDigest;
        if (!storedPath.empty() &&
            loadFingerprint.find("model:" + storedPath + ";") != std::string::npos) {
            legacyDigest = storedPath;
        } else if (loadFingerprint.find("model:" + facts.pathDigest + ";") !=
                   std::string::npos) {
            legacyDigest = facts.pathDigest;
        } else if (priorDigest.size() == 16 &&
                   loadFingerprint.find("model:" + priorDigest + ";") != std::string::npos) {
            // A mixed state after a model.json rewrite retained the old digest.
            legacyDigest = priorDigest;
        }
        if (!legacyDigest.empty() && !priorModel.empty() && !priorImages.empty()) {
            try {
                facts.legacy = LegacyIdentity{legacyDigest, priorModel, priorImages,
                                              arcmesh::sha256FileHex(modelJson),
                                              facts.priorManifestSha256};
                facts.digest = legacyDigest;
                facts.identityMode = "legacy";
                facts.identityNote = "content matches; manifest still uses the verified legacy "
                                     "digest, so that digest is retained for this resume";
            } catch (const std::exception& e) {
                facts.identityNote = std::string("prior model.json unreadable: ") + e.what();
            }
            return;
        }
        facts.identityNote = "prior content identity matches; stages use content identity";
        return;
    }
    if (priorDigest.size() != 16 || priorModel.empty() || priorImages.empty()) {
        facts.identityNote = "prior model.json has no usable legacy digest";
        return;
    }
    if (loadFingerprint.find("model:" + priorDigest + ";") == std::string::npos) {
        facts.identityNote = "prior manifest did not use the model.json digest";
        return;
    }
    const json::JsonValue* storedViews = model.member("views");
    if (storedViews == nullptr ||
        storedViews->kind != json::JsonValue::Kind::array ||
        storedViews->items.size() != facts.views.size()) {
        facts.identityNote = "prior model.json view set is not comparable";
        return;
    }
    for (const ViewFacts& view : facts.views) {
        const json::JsonValue* match = nullptr;
        for (const json::JsonValue& item : storedViews->items) {
            if (item.kind == json::JsonValue::Kind::object &&
                arcmesh::app::jsonNumber(item.member("id")) ==
                    static_cast<double>(view.id)) {
                match = &item;
                break;
            }
        }
        if (match == nullptr ||
            arcmesh::app::jsonText(match->member("name")) != view.name ||
            arcmesh::app::jsonText(match->member("sha256")) != view.sha256) {
            facts.identityNote = "prior model.json view bytes changed";
            return;
        }
    }
    const std::string candidate =
        legacyDigestFor(priorModel, priorImages, facts.modelFiles, facts.views);
    if (candidate != priorDigest) {
        facts.identityNote = "current bytes do not reproduce the prior legacy digest";
        return;
    }
    try {
        facts.legacy = LegacyIdentity{priorDigest, priorModel, priorImages,
                                      arcmesh::sha256FileHex(modelJson),
                                      facts.priorManifestSha256};
    } catch (const std::exception& e) {
        facts.identityNote = std::string("prior model.json unreadable: ") + e.what();
        return;
    }
    facts.digest = priorDigest;
    facts.identityMode = "legacy";
    facts.identityNote = "verified legacy path digest accepted; current content matches";
}

[[nodiscard]] Preflight preflight(const Options& options)
{
    Preflight facts;
    facts.model = arcmesh::loadColmapTextModel(options.model);

    std::vector<std::uint64_t> selected = options.views;
    if (selected.empty()) {
        // Default view set: every model image whose file is where the model says it is. The
        // images directory of a real dataset usually holds more than one reconstruction, so the
        // selection is "what exists", sorted, and never extended past the model.
        for (const auto& entry : facts.model.images) {
            const std::filesystem::path path =
                arcmesh::resolveImagePath(options.images, entry.second.name);
            std::error_code error;
            if (std::filesystem::is_regular_file(path, error) && !error) {
                selected.push_back(entry.first);
            }
        }
        std::sort(selected.begin(), selected.end());
        if (selected.size() < 2) {
            throw std::invalid_argument(
                "Reconstruct found " + std::to_string(selected.size()) +
                " image file(s) for the model in " + options.images.generic_string() +
                ". A sweep needs at least two views: copy the images next to the model, or name "
                "them with --views ID[,ID].");
        }
    }
    if (selected.size() < 2) {
        throw std::invalid_argument("--views must name at least two views: a plane sweep needs a "
                                    "second view to compare against.");
    }

    for (const char* file : {"cameras.txt", "images.txt", "points3D.txt"}) {
        const std::filesystem::path path = options.model / file;
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error) || error) {
            throw std::invalid_argument("the model directory has no " + std::string(file));
        }
        facts.modelFiles.emplace_back(file, artifacts::fileSha256(path));
    }
    for (const std::uint64_t id : selected) {
        const auto imageIt = facts.model.images.find(id);
        if (imageIt == facts.model.images.end()) {
            throw std::invalid_argument("The model has no image with id " + std::to_string(id) +
                                        ".");
        }
        const arcmesh::ColmapImage& image = imageIt->second;
        const std::filesystem::path path = arcmesh::resolveImagePath(options.images, image.name);
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error) || error) {
            throw std::invalid_argument("missing image file " + path.generic_string() +
                                        " for view " + std::to_string(id));
        }
        const arcmesh::ImageProbe probe = arcmesh::probeImage(path);
        const arcmesh::Camera camera = arcmesh::cameraForImage(facts.model, image);
        // The camera's intrinsics belong to its declared pixel size. An
        // image file of any other size (stored, or EXIF-oriented) would be
        // reconstructed through the wrong intrinsics and silently produce
        // garbage, so preflight refuses by name before any stage runs.
        // Either size may match: EXIF rotation swaps the two.
        const bool dimensionsMatch =
            (probe.storedWidth == camera.width && probe.storedHeight == camera.height) ||
            (probe.width == camera.width && probe.height == camera.height);
        if (!dimensionsMatch) {
            throw std::invalid_argument(
                "image dimensions mismatch for view " + std::to_string(id) + " (" + image.name +
                "): the camera declares " + std::to_string(camera.width) + "x" +
                std::to_string(camera.height) + " but " + path.generic_string() + " is " +
                std::to_string(probe.storedWidth) + "x" + std::to_string(probe.storedHeight) +
                " stored (" + std::to_string(probe.width) + "x" + std::to_string(probe.height) +
                " oriented); re-export the images at the model size, or rebuild the model "
                "from these images");
        }
        ViewFacts view;
        view.id = id;
        view.name = image.name;
        view.width = probe.width;
        view.height = probe.height;
        view.sha256 = artifacts::fileSha256(path);
        view.cameraId = image.cameraId;
        view.focal = 0.5 * (camera.intrinsics.fx + camera.intrinsics.fy);
        view.cx = camera.intrinsics.cx;
        view.cy = camera.intrinsics.cy;
        view.cameraIdentity = cameraDigest(camera);
        facts.sourceBytes += artifacts::fileBytes(path);
        facts.views.push_back(std::move(view));
    }
    facts.contentDigest = contentDigestFor(facts.modelFiles, facts.views);
    facts.pathDigest = legacyDigestFor(options.model.generic_string(),
                                       options.images.generic_string(), facts.modelFiles,
                                       facts.views);
    facts.digest = facts.contentDigest;
    adoptLegacyIdentity(options, facts);
    if (options.depthRangeRobust &&
        !(options.depthMin > 0.0 && options.depthMax > options.depthMin)) {
        std::vector<std::uint64_t> ids;
        ids.reserve(facts.views.size());
        for (const ViewFacts& view : facts.views) {
            ids.push_back(view.id);
        }
        facts.rangePlan = dense::buildSparseRangePlan(facts.model, ids);
        if (facts.rangePlan->consensus.viewsWithSamples == 0) {
            throw std::invalid_argument(
                "The robust sparse-depth range found no finite positive in-image sparse "
                "point in any selected view; pass --depth-min/--depth-max or use "
                "--depth-range sparse-quantile|cloud.");
        }
        if (!(facts.rangePlan->consensus.globalMax >
              facts.rangePlan->consensus.globalMin)) {
            throw std::invalid_argument(
                "The robust sparse-depth range is degenerate after the cross-view "
                "consensus; pass --depth-min/--depth-max or use --depth-range "
                "sparse-quantile|cloud.");
        }
    }
    if (!options.bakeImages.empty()) {
        // Resolve one original image per selected view: exact model file name first,
        // otherwise a unique stem match (the photos workflow names normalised PNGs
        // after the source stem, so JPEG captures resolve by stem).
        std::map<std::string, std::vector<std::string>> byStem;
        std::error_code error;
        for (const auto& entry : std::filesystem::directory_iterator(options.bakeImages, error)) {
            if (error) {
                break;
            }
            if (!entry.is_regular_file(error) || error) {
                continue;
            }
            const std::string filename = entry.path().filename().string();
            std::string extension = entry.path().extension().string();
            std::transform(extension.begin(), extension.end(), extension.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (extension != ".png" && extension != ".jpg" && extension != ".jpeg" &&
                extension != ".bmp" && extension != ".tif" && extension != ".tiff") {
                continue;
            }
            byStem[entry.path().stem().string()].push_back(filename);
        }
        std::ostringstream digestText;
        digestText << std::setprecision(17);
        facts.bakeImageNames.reserve(facts.views.size());
        for (const ViewFacts& view : facts.views) {
            std::filesystem::path resolved;
            std::string chosenName;
            const std::filesystem::path exact = options.bakeImages / view.name;
            if (std::filesystem::is_regular_file(exact, error) && !error) {
                resolved = exact;
                chosenName = view.name;
            } else {
                const std::filesystem::path modelName(view.name);
                const auto found = byStem.find(modelName.stem().string());
                if (found == byStem.end() || found->second.empty()) {
                    throw std::invalid_argument(
                        "--bake-images has no image for view " + std::to_string(view.id) +
                        " (" + view.name + ") in " + options.bakeImages.generic_string());
                }
                if (found->second.size() > 1) {
                    throw std::invalid_argument(
                        "--bake-images image name for view " + std::to_string(view.id) +
                        " (" + view.name + ") is ambiguous: several files share the stem");
                }
                chosenName = found->second.front();
                resolved = options.bakeImages / chosenName;
                if (!std::filesystem::is_regular_file(resolved, error) || error) {
                    throw std::invalid_argument("--bake-images missing image " +
                                                resolved.generic_string());
                }
            }
            const arcmesh::ImageProbe probe = arcmesh::probeImage(resolved);
            const bool dimensionsMatch =
                (probe.storedWidth == view.width && probe.storedHeight == view.height) ||
                (probe.width == view.width && probe.height == view.height);
            if (!dimensionsMatch) {
                throw std::invalid_argument(
                    "--bake-images image " + resolved.generic_string() + " for view " +
                    std::to_string(view.id) + " does not match the model image size " +
                    std::to_string(view.width) + "x" + std::to_string(view.height));
            }
            facts.bakeImageNames.push_back(chosenName);
            digestText << view.id << ':' << chosenName << ':'
                       << artifacts::fileSha256(resolved) << ';';
        }
        facts.bakeImagesDigest = sha256OfText(digestText.str());
    }
    return facts;
}

// Sources for one view's sweep: the nearest other selected views by camera centre, ties broken
// by id. The sweep has no overlap model, so proximity is the cheap, deterministic, honest proxy
// for "sees the same surface"; the choice is written into the stage detail, so a reader can
// judge it instead of guessing it.
[[nodiscard]] std::vector<std::uint64_t> sourcesFor(const Preflight& facts, std::uint64_t viewId,
                                                    std::uint32_t count)
{
    const auto centre = [&facts](std::uint64_t id) {
        const auto imageIt = facts.model.images.find(id);
        if (imageIt == facts.model.images.end()) {
            throw std::invalid_argument("The model has no image with id " + std::to_string(id));
        }
        const arcmesh::Camera camera = arcmesh::cameraForImage(facts.model, imageIt->second);
        return camera.worldToCamera.applyInverse({0.0, 0.0, 0.0});
    };
    const arcmesh::Vec3 reference = centre(viewId);
    std::vector<std::pair<double, std::uint64_t>> candidates;
    for (const ViewFacts& view : facts.views) {
        if (view.id == viewId) {
            continue;
        }
        const arcmesh::Vec3 other = centre(view.id);
        const double dx = other.x - reference.x;
        const double dy = other.y - reference.y;
        const double dz = other.z - reference.z;
        candidates.emplace_back(std::sqrt(dx * dx + dy * dy + dz * dz), view.id);
    }
    std::sort(candidates.begin(), candidates.end());
    std::vector<std::uint64_t> sources;
    for (const auto& candidate : candidates) {
        if (sources.size() == count) {
            break;
        }
        sources.push_back(candidate.second);
    }
    return sources;
}

[[nodiscard]] std::string joinIds(const std::vector<std::uint64_t>& ids)
{
    std::string text;
    for (std::size_t index = 0; index < ids.size(); ++index) {
        if (index != 0) {
            text += ',';
        }
        text += std::to_string(ids[index]);
    }
    return text;
}

// ---------------------------------------------------------------------------------------
// Stage artifacts that are JSON: the model summary, the atlas record, the texture summary, the
// mesh audit and the baseline. They are small, and they are meant to be read both by a person
// and by the next stage, which is why they are JSON and not another binary format.
// ---------------------------------------------------------------------------------------

void writeTextFile(const std::filesystem::path& path, const std::string& text)
{
    if (!path.parent_path().empty()) {
        std::error_code error;
        std::filesystem::create_directories(path.parent_path(), error);
        if (error) {
            throw std::runtime_error("cannot create " + path.parent_path().generic_string() +
                                     ": " + error.message());
        }
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot write " + path.generic_string());
    }
    out << text;
    out.flush();
    if (!out) {
        throw std::runtime_error("cannot write " + path.generic_string());
    }
}

// The dense-backend provenance object shared by run-provenance.json, the
// JSON report and the frozen baseline. `executedDeviceName` is the device
// this invocation actually ensured, or empty (serialized as null) when no
// GPU stage ran in this invocation - a resumed run that skipped every GPU
// stage must not claim a device it never touched; the stage details in the
// manifest still carry the producing run's device name.
void writeDenseBackendJson(std::ostream& out, const dense_backend::Provenance& provenance,
                           const std::string& executedDeviceName)
{
    out << "{\"requested_device\":";
    arcmesh::app::writeJsonText(out, provenance.requestedDevice);
    out << ",\"sweep\":";
    arcmesh::app::writeJsonText(out, provenance.sweep);
    out << ",\"sweep_scorer\":";
    arcmesh::app::writeJsonText(out, provenance.sweepScorer);
    out << ",\"refine\":";
    arcmesh::app::writeJsonText(out, provenance.refine);
    out << ",\"fuse\":";
    arcmesh::app::writeJsonText(out, provenance.fuse);
    out << ",\"refine_occlusion\":" << (provenance.refineOcclusion ? "true" : "false")
        << ",\"refine_occlusion_token\":";
    arcmesh::app::writeJsonText(out, provenance.refineOcclusionToken);
    out << ",\"executed_device\":";
    if (executedDeviceName.empty()) {
        out << "null";
    } else {
        arcmesh::app::writeJsonText(out, executedDeviceName);
    }
    out << ",\"qualified\":" << (provenance.qualified ? "true" : "false")
        << ",\"qualification\":";
    arcmesh::app::writeJsonText(out, provenance.qualification);
    out << '}';
}

[[nodiscard]] std::string modelSummary(const Options& options, const Preflight& facts)
{
    std::ostringstream out;
    out << std::setprecision(12);
    out << "{\"schema_version\":" << kRecordSchemaVersion << ",\"stage\":\"load-model\","
        << "\"model\":";
    arcmesh::app::writeJsonText(out, options.model.generic_string());
    out << ",\"images\":";
    arcmesh::app::writeJsonText(out, options.images.generic_string());
    out << ",\"digest\":";
    arcmesh::app::writeJsonText(out, facts.digest);
    out << ",\"content_digest\":";
    arcmesh::app::writeJsonText(out, facts.contentDigest);
    out << ",\"path_digest\":";
    arcmesh::app::writeJsonText(out, facts.pathDigest);
    out << ",\"identity\":";
    arcmesh::app::writeJsonText(out, facts.identityMode);
    out << ",\"provenance\":{\"model\":";
    arcmesh::app::writeJsonText(out, options.model.generic_string());
    out << ",\"images\":";
    arcmesh::app::writeJsonText(out, options.images.generic_string());
    out << "},\"model_files\":[";
    for (std::size_t index = 0; index < facts.modelFiles.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << "{\"name\":";
        arcmesh::app::writeJsonText(out, facts.modelFiles[index].first);
        out << ",\"sha256\":";
        arcmesh::app::writeJsonText(out, facts.modelFiles[index].second);
        out << '}';
    }
    out << "],\"legacy\":";
    if (facts.legacy.has_value()) {
        out << "{\"digest\":";
        arcmesh::app::writeJsonText(out, facts.legacy->digest);
        out << ",\"model\":";
        arcmesh::app::writeJsonText(out, facts.legacy->model);
        out << ",\"images\":";
        arcmesh::app::writeJsonText(out, facts.legacy->images);
        out << ",\"model_json_sha256\":";
        arcmesh::app::writeJsonText(out, facts.legacy->modelJsonSha256);
        out << ",\"manifest_sha256\":";
        arcmesh::app::writeJsonText(out, facts.legacy->manifestSha256);
        out << '}';
    } else {
        out << "null";
    }
    out << ",\"source_bytes\":" << facts.sourceBytes << ",\"counts\":{\"cameras\":"
        << facts.model.cameras.size() << ",\"model_images\":" << facts.model.images.size()
        << ",\"points3D\":" << facts.model.points.size() << "},\"views\":[";
    for (std::size_t index = 0; index < facts.views.size(); ++index) {
        const ViewFacts& view = facts.views[index];
        if (index != 0) {
            out << ',';
        }
        out << "{\"id\":" << view.id << ",\"name\":";
        arcmesh::app::writeJsonText(out, view.name);
        out << ",\"width\":" << view.width << ",\"height\":" << view.height << ",\"sha256\":";
        arcmesh::app::writeJsonText(out, view.sha256);
        out << ",\"camera\":" << view.cameraId << ",\"camera_identity\":";
        arcmesh::app::writeJsonText(out, view.cameraIdentity);
        out << ",\"focal\":" << view.focal << ",\"principal\":["
            << view.cx << ',' << view.cy << "]}";
    }
    out << "]}";
    return out.str();
}

// The run-level input provenance. This is deliberately not a stage artifact:
// a copied run can keep its verified stage records while stating which paths
// this invocation actually read. It is deterministic (no timestamp) so a
// receipt can compare it byte-for-byte.
void writeRunProvenance(const Options& options, const Preflight& facts)
{
    std::ostringstream out;
    out << std::setprecision(17);
    out << "{\"schema_version\":" << kRecordSchemaVersion
        << ",\"kind\":\"arcmesh_reconstruct_input_provenance\","
        << "\"stage\":\"t023_reconstruct\",\"run\":";
    arcmesh::app::writeJsonText(out, options.run.generic_string());
    out << ",\"model\":";
    arcmesh::app::writeJsonText(out, options.model.generic_string());
    out << ",\"images\":";
    arcmesh::app::writeJsonText(out, options.images.generic_string());
    if (!options.bakeImages.empty()) {
        out << ",\"bake_images\":";
        arcmesh::app::writeJsonText(out, options.bakeImages.generic_string());
        out << ",\"bake_images_digest\":";
        arcmesh::app::writeJsonText(out, facts.bakeImagesDigest);
        out << ",\"bake_image_names\":[";
        for (std::size_t index = 0; index < facts.bakeImageNames.size(); ++index) {
            if (index != 0) {
                out << ',';
            }
            arcmesh::app::writeJsonText(out, facts.bakeImageNames[index]);
        }
        out << ']';
    }
    out << ",\"identity\":";
    arcmesh::app::writeJsonText(out, facts.identityMode);
    out << ",\"digest\":";
    arcmesh::app::writeJsonText(out, facts.digest);
    out << ",\"content_digest\":";
    arcmesh::app::writeJsonText(out, facts.contentDigest);
    out << ",\"path_digest\":";
    arcmesh::app::writeJsonText(out, facts.pathDigest);
    out << ",\"identity_note\":";
    arcmesh::app::writeJsonText(out, facts.identityNote);
    out << ",\"source_bytes\":" << facts.sourceBytes << ",\"prior_manifest_sha256\":";
    arcmesh::app::writeJsonText(out, facts.priorManifestSha256);
    out << ",\"model_files\":[";
    for (std::size_t index = 0; index < facts.modelFiles.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << "{\"name\":";
        arcmesh::app::writeJsonText(out, facts.modelFiles[index].first);
        out << ",\"sha256\":";
        arcmesh::app::writeJsonText(out, facts.modelFiles[index].second);
        out << '}';
    }
    out << "],\"views\":[";
    for (std::size_t index = 0; index < facts.views.size(); ++index) {
        const ViewFacts& view = facts.views[index];
        if (index != 0) {
            out << ',';
        }
        out << "{\"id\":" << view.id << ",\"name\":";
        arcmesh::app::writeJsonText(out, view.name);
        out << ",\"sha256\":";
        arcmesh::app::writeJsonText(out, view.sha256);
        out << ",\"camera_identity\":";
        arcmesh::app::writeJsonText(out, view.cameraIdentity);
        out << '}';
    }
    out << "],\"legacy\":";
    if (facts.legacy.has_value()) {
        out << "{\"digest\":";
        arcmesh::app::writeJsonText(out, facts.legacy->digest);
        out << ",\"model\":";
        arcmesh::app::writeJsonText(out, facts.legacy->model);
        out << ",\"images\":";
        arcmesh::app::writeJsonText(out, facts.legacy->images);
        out << ",\"model_json_sha256\":";
        arcmesh::app::writeJsonText(out, facts.legacy->modelJsonSha256);
        out << ",\"manifest_sha256\":";
        arcmesh::app::writeJsonText(out, facts.legacy->manifestSha256);
        out << '}';
    } else {
        out << "null";
    }
    // Requested dense backend, stated before any stage runs. Executed-device
    // evidence lives in the report and the per-stage details; this file is
    // rewritten per invocation, so it claims only what was requested here.
    out << ",\"dense_backend\":";
    writeDenseBackendJson(
        out, dense_backend::provenanceFor(options.device, options.refine > 0,
                                          options.refineOcclusion, kGpuSweepKernelPaired),
        "");
    out << "}\n";
    writeTextFile(options.run / "run-provenance.json", out.str());
}

// What the bake and the export need to rebuild the very same layout lives in atlas_record.h.

// Rebuilds the layout an atlas record describes and refuses to continue when it is not the one
// that was recorded: the bake and the export both need the layout, and a layout that differs
// from the recorded one would colour or export UVs nobody measured. Rebuilding it is also the
// check that charting the same mesh twice gives the same atlas.
[[nodiscard]] arcmesh::AtlasLayout rebuildAtlas(const std::filesystem::path& path,
                                                const arcmesh::Mesh& mesh, AtlasRecord& record)
{
    record = readAtlasRecord(path);
    surface::AtlasRequest request;
    request.atlas = record.atlas;
    request.gutter = record.gutter;
    request.texelsPerUnit = record.texelsPerUnit;
    // A derived density has to come back in as the measured value: rebuilding with zero would
    // chart the mesh at one texel per unit and produce a different atlas every time.
    request.derivedTexelsPerUnit = record.derivedTexelsPerUnit;
    const surface::AtlasResult rebuilt = surface::buildAtlasForMesh(mesh, request);
    const std::uint64_t digest = artifacts::layoutDigest(rebuilt.layout);
    if (digest != record.digest) {
        throw std::runtime_error(
            "the atlas rebuilt from " + path.generic_string() + " is " +
            std::to_string(rebuilt.layout.width) + "x" + std::to_string(rebuilt.layout.height) +
            " with digest " + artifacts::hex64(digest) + ", the recorded one is " +
            std::to_string(record.width) + "x" + std::to_string(record.height) + " with digest " +
            artifacts::hex64(record.digest) +
            "; charting is not reproducible here, so the texture cannot be trusted");
    }
    return rebuilt.layout;
}

// One atlas layout per run invocation, shared by the atlas/bake/export stages. The atlas
// stage populates it after durably writing the current v2 record; when atlas was skipped
// (a legacy resume) the first of bake/export populates it through the existing verified
// rebuild — at most one rebuild per invocation. Reuse requires exact identity of everything
// the rebuild would have read: the content digest of the parsed mesh itself (not the
// mesh.ply bytes, which may have changed on disk while the stage was loading or charting —
// the key must describe the mesh that was actually charted) and the sha256 of the exact
// atlas.json bytes the record was parsed from (so a changed request — requested or derived
// density, gutter, atlas size — misses even when it keeps the old digest and dimensions).
// Anything else falls back to the safe rebuild, which re-charts and digest-checks and
// throws on mismatch, so a mutated record or mesh fails closed and a stale UV is never
// paired with a texture. No state crosses jobs: the cache lives only in the shared_ptr held
// by this invocation's stage bodies.
struct AtlasLayoutCache {
    bool populated = false;
    std::uint64_t meshDigest = 0; // content digest of the parsed mesh (artifacts::meshDigest)
    std::string recordSha256;     // sha256 of the exact atlas.json bytes parsed into the record
    arcmesh::AtlasLayout layout;
};

[[nodiscard]] const arcmesh::AtlasLayout& atlasLayoutForStage(
    const std::filesystem::path& runDirectory, const std::shared_ptr<AtlasLayoutCache>& cache,
    const arcmesh::Mesh& mesh, AtlasRecord& record)
{
    const std::filesystem::path recordPath = runDirectory / "atlas.json";
    std::string recordSha256;
    record = readAtlasRecord(recordPath, recordSha256); // throws when unreadable: fail closed
    const std::uint64_t meshKey = artifacts::meshDigest(mesh);
    if (cache->populated && meshKey == cache->meshDigest &&
        recordSha256 == cache->recordSha256) {
        return cache->layout; // exact identity proved; one layout, no copies
    }
    // Atlas was skipped, or the mesh/record changed under the cached layout: the existing
    // verified rebuild re-charts and compares digests, throwing on mismatch (fail closed).
    cache->layout = rebuildAtlas(recordPath, mesh, record);
    cache->populated = true;
    cache->meshDigest = meshKey;
    cache->recordSha256 = std::move(recordSha256);
    return cache->layout;
}

[[nodiscard]] StageOutcome failure(std::string message, std::string nextStep)
{
    StageOutcome outcome;
    outcome.ok = false;
    outcome.message = std::move(message);
    outcome.nextStep = std::move(nextStep);
    return outcome;
}

// A native GPU refusal (allocation ceiling) is an operator-actionable stage failure, not a
// defect: the runner records it with this next step instead of the generic "treat this as a
// defect" that an escaping exception produces. outOfBudget is the user's --budget-memory-mib
// ceiling on device owned bytes; allocationFailed may be the device's single-allocation
// maximum, which the budget does not necessarily explain, so the two are not conflated.
[[nodiscard]] std::string gpuRefusalNextStep(arcmesh::GpuErrorCode code)
{
    if (code == arcmesh::GpuErrorCode::outOfBudget) {
        return "the device allocation ceiling (--budget-memory-mib) was hit before allocation: "
               "raise --budget-memory-mib, or reduce demand with a smaller --scale, fewer "
               "--views, or a coarser --voxel";
    }
    return "the device refused the allocation (possibly its maximum single allocation, which "
           "is not the user budget): reduce demand with a smaller --scale, fewer --views, or a "
           "coarser --voxel, and raise --budget-memory-mib only if the ceiling is the cause";
}

[[nodiscard]] StageOutcome gpuRefusal(const arcmesh::GpuError& error)
{
    StageOutcome outcome = failure(std::string("GPU allocation refused: ") + error.what(),
                                   gpuRefusalNextStep(error.code()));
    outcome.budgetExhausted = error.code() == arcmesh::GpuErrorCode::outOfBudget;
    return outcome;
}

// A run-level host budget refusal is operator-actionable and happens before the
// field is allocated, so it is not reported as an internal defect. Prior verified
// artifacts are deliberately left alone: the failed manifest record, not deletion,
// is what says this attempt did not publish.
[[nodiscard]] StageOutcome fusionBudgetRefusal(const std::length_error& error)
{
    StageOutcome outcome =
        failure(std::string("fusion budget refusal: ") + error.what(),
                "raise --budget-memory-mib, or reduce demand with fewer --views, a coarser "
                "--voxel, or a larger --scale divisor; no field or mesh was published for "
                "this attempt, and artifacts from an earlier successful run are kept");
    outcome.budgetExhausted = true;
    return outcome;
}

[[nodiscard]] StageOutcome success(StageContext& context, std::uint64_t peakBytes,
                                  std::string detail)
{
    // The counters go to the context, which the runner copies into the manifest record: an
    // outcome says whether the stage worked, not what it measured.
    context.detail = std::move(detail);
    StageOutcome outcome;
    outcome.ok = true;
    outcome.peakBytes = peakBytes;
    return outcome;
}

[[nodiscard]] std::string depthStageName(std::uint64_t viewId)
{
    return "depth-" + std::to_string(viewId);
}

[[nodiscard]] std::string consistentDepthArtifactPath(std::uint64_t viewId)
{
    return "depth-consistent/" + std::to_string(viewId) + ".depth";
}

// Soft-consistency per-pixel fusion weights (float32, one per depth pixel), written next to
// the consistent depth artifact. Absent outside --consistency-soft mode.
[[nodiscard]] std::string consistentConfidencePath(std::uint64_t viewId)
{
    return "depth-consistent/" + std::to_string(viewId) + ".conf.f32";
}

[[nodiscard]] std::string refinedDepthArtifactPath(std::uint64_t viewId)
{
    return "depth-refined/" + std::to_string(viewId) + ".depth";
}

[[nodiscard]] std::string refined2DepthArtifactPath(std::uint64_t viewId)
{
    return "depth-refined2/" + std::to_string(viewId) + ".depth";
}

[[nodiscard]] std::string exactDepthArtifactPath(std::uint64_t viewId)
{
    return "depth-exact/" + std::to_string(viewId) + ".depth";
}

[[nodiscard]] std::string depthArtifactPath(std::uint64_t viewId)
{
    return "depth/" + std::to_string(viewId) + ".depth";
}

// Loads views at the working scale. The images are decoded, not persisted: at the working scale
// a decode costs a fraction of a second, while the pyramid set of a real model is tens of
// gigabytes (the same reason `texture` refuses `--views all`). The depth map, which takes
// minutes, is what the depth stage persists.
[[nodiscard]] std::vector<surface::View> loadViews(const arcmesh::ColmapModel& model,
                                                   const std::filesystem::path& imagesDir,
                                                   const std::vector<std::uint64_t>& ids,
                                                   double scale)
{
    std::vector<surface::View> views;
    views.reserve(ids.size());
    for (const std::uint64_t id : ids) {
        const auto imageIt = model.images.find(id);
        if (imageIt == model.images.end()) {
            throw std::invalid_argument("The model has no image with id " + std::to_string(id));
        }
        views.push_back(surface::loadView(model, imageIt->second, imagesDir, scale));
    }
    return views;
}

// The depth artifacts of a completed set of depth stages, with the numbers the voxel-size rule
// and the density measurement read. `maps` points into `artifacts`, so the two travel together.
struct DepthSet {
    std::vector<artifacts::DepthArtifact> artifacts;
    std::vector<surface::DepthMap> maps;
    std::vector<std::vector<float>> confidenceStorage; // soft mode only; maps point into it
    double minDepth = 0.0;
    double maxDepth = 0.0;
    double focal = 0.0;
};

[[nodiscard]] DepthSet readDepthSet(const std::filesystem::path& runDirectory,
                                    const Preflight& facts, bool useConsistent = false,
                                    bool useRefined = false, bool loadConfidence = false,
                                    bool useRefined2 = false, bool useExact = false)
{
    DepthSet set;
    set.artifacts.reserve(facts.views.size());
    for (const ViewFacts& view : facts.views) {
        const std::string path = useConsistent  ? consistentDepthArtifactPath(view.id)
                                : useExact      ? exactDepthArtifactPath(view.id)
                                : useRefined2   ? refined2DepthArtifactPath(view.id)
                                : useRefined    ? refinedDepthArtifactPath(view.id)
                                                : depthArtifactPath(view.id);
        set.artifacts.push_back(artifacts::readDepth(runDirectory / path));
    }
    set.maps.reserve(set.artifacts.size());
    set.minDepth = set.artifacts.front().minDepth;
    set.maxDepth = set.artifacts.front().maxDepth;
    for (std::size_t index = 0; index < set.artifacts.size(); ++index) {
        const artifacts::DepthArtifact& depth = set.artifacts[index];
        const float* confidence = nullptr;
        if (loadConfidence) {
            const std::filesystem::path confPath =
                runDirectory / consistentConfidencePath(facts.views[index].id);
            std::ifstream in(confPath, std::ios::binary);
            if (!in) {
                throw std::runtime_error("missing consistency weight file " +
                                         confPath.string());
            }
            set.confidenceStorage.emplace_back(depth.pixels.size());
            std::vector<float>& storage = set.confidenceStorage.back();
            in.read(reinterpret_cast<char*>(storage.data()),
                    static_cast<std::streamsize>(storage.size() * sizeof(float)));
            if (!in || in.gcount() != static_cast<std::streamsize>(storage.size() * sizeof(float))) {
                throw std::runtime_error("truncated consistency weight file " + confPath.string());
            }
            confidence = storage.data();
        }
        set.maps.push_back(surface::DepthMap{depth.camera, depth.pixels.data(),
                                             depth.pixels.size(), confidence});
        set.minDepth = std::min(set.minDepth, depth.minDepth);
        set.maxDepth = std::max(set.maxDepth, depth.maxDepth);
    }
    set.focal =
        0.5 * (set.maps.front().camera.intrinsics.fx + set.maps.front().camera.intrinsics.fy);
    return set;
}

// `voxel.json`: the voxel-size decision of a run, as the fuse stage made it. It is a declared
// artifact for two reasons. A resume skips `fuse`, and the report and the baseline still have to
// state the size the field was fused at - reading this record is free where recomputing the plan
// would mean measuring every depth map again for a line of text. And it is the one place a reader
// can see the derived size, the used size and the block counts that chose between them.
[[nodiscard]] std::string voxelDocument(const surface::VoxelPlan& plan)
{
    std::ostringstream out;
    out << std::setprecision(17);
    out << "{\"schema_version\":" << kRecordSchemaVersion << ",\"stage\":\"fuse\""
        << ",\"requested\":" << plan.requested << ",\"derived\":" << plan.derived;
    if (plan.derivedScale != 1.0) {
        out << ",\"derived_scale\":" << plan.derivedScale;
    }
    out << ",\"used\":" << plan.voxelSize << ",\"blocks\":" << plan.blocks
        << ",\"blocks_at_derived\":" << plan.blocksAtDerived << ",\"ceiling\":" << plan.ceiling
        << ",\"coarsened\":" << (plan.coarsened ? "true" : "false") << ",\"warning\":";
    arcmesh::app::writeJsonText(out, plan.warning);
    if (plan.robustRange) {
        out << ",\"depth_range\":{\"policy\":\"robust-v1\",\"min\":" << plan.rangeMin
            << ",\"max\":" << plan.rangeMax << "}";
    }
    out << "}\n";
    return out.str();
}

// `depth-range.json`: the W30 robust sparse-depth decision, one record per view
// plus the cross-view consensus. It is evaluation-visible evidence and a
// resume/audit record: the chosen range and the sample/rejection counts are
// exactly what the sweeps used, not a reconstructed estimate.
[[nodiscard]] std::string sparseRangeDocument(const dense::SparseRangePlan& plan)
{
    std::ostringstream out;
    out << std::setprecision(12);
    out << "{\"schema_version\":1,\"stage\":\"depth-range\",\"policy\":";
    arcmesh::app::writeJsonText(out, plan.policy);
    out << ",\"consensus\":{\"weak\":" << (plan.consensus.weak ? "true" : "false")
        << ",\"admitted_views\":" << plan.consensus.admittedViews
        << ",\"views_with_samples\":" << plan.consensus.viewsWithSamples
        << ",\"retained_low_views\":" << plan.consensus.retainedLowViews
        << ",\"retained_high_views\":" << plan.consensus.retainedHighViews
        << ",\"global_core\":[" << plan.consensus.globalCoreMin << ","
        << plan.consensus.globalCoreMax << "],\"global\":[" << plan.consensus.globalMin
        << "," << plan.consensus.globalMax << "],\"fallback\":";
    arcmesh::app::writeJsonText(out, plan.consensus.fallback);
    out << "},\"views\":[";
    for (std::size_t index = 0; index < plan.views.size(); ++index) {
        const dense::ViewSparseRange& view = plan.views[index];
        if (index != 0) {
            out << ',';
        }
        out << "{\"view\":" << view.viewId << ",\"samples\":" << view.summary.samples
            << ",\"summary\":{\"min\":" << view.summary.minDepth
            << ",\"q05\":" << view.summary.q05 << ",\"q25\":" << view.summary.q25
            << ",\"q50\":" << view.summary.q50 << ",\"q75\":" << view.summary.q75
            << ",\"q95\":" << view.summary.q95 << ",\"max\":" << view.summary.maxDepth
            << "},\"core\":[" << view.robust.coreMin << "," << view.robust.coreMax
            << "],\"range\":[" << view.robust.range.minDepth << ","
            << view.robust.range.maxDepth << "],\"used\":" << view.robust.used
            << ",\"rejected_outside\":" << view.robust.rejectedOutside
            << ",\"coverage\":" << view.robust.coverage << ",\"rejected\":{\"non_finite\":"
            << view.rejectedNonFinite << ",\"non_positive\":" << view.rejectedNonPositive
            << ",\"projection\":" << view.rejectedProjection << ",\"out_of_image\":"
            << view.rejectedOutOfImage << "},\"source\":";
        arcmesh::app::writeJsonText(out, view.source);
        out << '}';
    }
    out << "],\"note\":";
    arcmesh::app::writeJsonText(
        out, "finite positive in-image sparse depths; per-view 5/95 quintiles; "
             "cross-view Tukey far-out fence on the quintile pools; 10% margin; "
             "per-view clamp to the global envelope; truth/reference inputs are "
             "never read");
    out << "}\n";
    return out.str();
}

[[nodiscard]] std::optional<surface::VoxelPlan> readVoxelPlan(const std::filesystem::path& path)
{
    json::JsonValue root;
    if (!arcmesh::app::readJsonFile(path, root) || root.kind != json::JsonValue::Kind::object) {
        return std::nullopt;
    }
    surface::VoxelPlan plan;
    plan.requested = arcmesh::app::jsonNumber(root.member("requested"));
    plan.derived = arcmesh::app::jsonNumber(root.member("derived"));
    plan.voxelSize = arcmesh::app::jsonNumber(root.member("used"));
    plan.blocks = static_cast<std::uint64_t>(arcmesh::app::jsonNumber(root.member("blocks")));
    plan.blocksAtDerived =
        static_cast<std::uint64_t>(arcmesh::app::jsonNumber(root.member("blocks_at_derived")));
    plan.ceiling = static_cast<std::uint64_t>(arcmesh::app::jsonNumber(
        root.member("ceiling"), static_cast<double>(surface::defaultBlockCeiling)));
    const json::JsonValue* coarsened = root.member("coarsened");
    plan.coarsened = coarsened != nullptr && coarsened->boolean;
    plan.warning = arcmesh::app::jsonText(root.member("warning"));
    if (!(plan.voxelSize > 0.0)) {
        return std::nullopt; // a record without a size is not a plan
    }
    return plan;
}


// ---------------------------------------------------------------------------------------
// Adopt-geometry handoff (one-shot, CPU-only slice).
//
// `--adopt-geometry SRC_RUN` imports the verified geometry of an existing producer run
// (a run that was frozen with `--freeze <run>/baseline.json`) into a NEW destination run
// and then runs only the existing atlas/bake/export/audit stages on it. No
// depth/refine/consistency/fuse/extract stage is declared at all in this mode, so the
// producer mesh is never recomputed or replaced. The source run is only ever READ; no
// lock is claimed, because a lock this command invented would not bind writers that do
// not honor it - what binds the import is re-hashing the source evidence (baseline,
// manifest, mesh) at preflight and again at import time.
// ---------------------------------------------------------------------------------------

struct AdoptSource {
    std::filesystem::path run;      // source run directory (read-only for this command)
    std::filesystem::path baseline; // typed producer baseline JSON (existing --freeze schema)
    std::string baselineSha256;
    std::string manifestSha256;
    std::string meshSha256;
    std::string auditSha256;
    std::uint64_t meshBytes = 0;
    std::uint64_t vertices = 0;
    std::uint64_t triangles = 0;
    std::string modelDigest;
    std::string contentDigest;
    std::vector<std::pair<std::uint64_t, std::string>> views; // id, image sha256, in order
};

[[nodiscard]] bool isHex64(const std::string& text)
{
    if (text.size() != 64) {
        return false;
    }
    for (const char ch : text) {
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] const json::JsonValue* jsonMember(const json::JsonValue& object, const char* name)
{
    return object.member(name);
}

[[nodiscard]] std::string jsonTextOf(const json::JsonValue* value)
{
    return value != nullptr && value->kind == json::JsonValue::Kind::string ? value->text
                                                                           : std::string();
}

[[nodiscard]] double jsonNumberOf(const json::JsonValue* value)
{
    return value != nullptr && value->kind == json::JsonValue::Kind::number ? value->number : -1.0;
}

// Reads and strictly verifies the producer baseline (the existing --freeze schema: kind,
// schema_version, comparability.model_digest, comparability.views[{id,sha256}], mesh, audit)
// against THIS run's normal preflight, plus the source manifest and the real mesh bytes.
// Throws (fail closed) on anything malformed, incomplete, mismatched or changed.
[[nodiscard]] std::string readWholeText(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot read " + path.generic_string());
    }
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// Hash of the exact bytes that are parsed: validation and the recorded hash can never
// disagree, because there is no second read.
[[nodiscard]] std::string sha256OfBytes(const std::string& bytes)
{
    return arcmesh::sha256Hex(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
}

[[nodiscard]] AdoptSource verifyAdoptSource(const Options& options, const Preflight& facts)
{
    AdoptSource source;
    source.run = *options.adoptGeometry;
    source.baseline = options.adoptBaseline.has_value() ? *options.adoptBaseline
                                                        : source.run / "baseline.json";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(source.baseline, ec) || ec) {
        throw std::invalid_argument(
            "--adopt-geometry: the producer baseline is missing: " +
            source.baseline.generic_string() +
            " (the source run must have been frozen with --freeze <run>/baseline.json, or pass "
            "--adopt-baseline PATH)");
    }
    // Each required evidence file is read ONCE; its sha256 is taken over the exact bytes that
    // are typed-parsed below.
    const std::string baselineBytes = readWholeText(source.baseline);
    source.baselineSha256 = sha256OfBytes(baselineBytes);
    json::JsonReader reader(baselineBytes);
    json::JsonValue doc;
    if (!reader.parse(doc) || doc.kind != json::JsonValue::Kind::object) {
        throw std::invalid_argument("--adopt-geometry: the producer baseline " +
                                    source.baseline.generic_string() + " is malformed JSON");
    }
    if (jsonTextOf(doc.member("kind")) != "arcmesh_geometry_baseline") {
        throw std::invalid_argument("--adopt-geometry: " + source.baseline.generic_string() +
                                    " is not an arcmesh_geometry_baseline record");
    }
    if (jsonNumberOf(doc.member("schema_version")) != static_cast<double>(kRecordSchemaVersion)) {
        throw std::invalid_argument("--adopt-geometry: unsupported baseline schema_version");
    }
    const json::JsonValue* comp = doc.member("comparability");
    if (comp == nullptr || comp->kind != json::JsonValue::Kind::object) {
        throw std::invalid_argument("--adopt-geometry: the baseline has no comparability object");
    }
    source.modelDigest = jsonTextOf(comp->member("model_digest"));
    source.contentDigest = jsonTextOf(comp->member("content_digest"));
    bool digestMatches = source.modelDigest == facts.digest ||
                         (!source.contentDigest.empty() &&
                          source.contentDigest == facts.contentDigest);
    if (!digestMatches) {
        // A pre-content baseline has the old path-inclusive digest. Accept it only
        // when the baseline's stored paths and this run's current bytes reproduce
        // exactly that digest; the baseline view hashes are checked below.
        const json::JsonValue* configuration = doc.member("configuration");
        const std::string baselineModel =
            configuration != nullptr ? jsonTextOf(configuration->member("model")) : std::string();
        const std::string baselineImages =
            configuration != nullptr ? jsonTextOf(configuration->member("images")) : std::string();
        if (!baselineModel.empty() && !baselineImages.empty() &&
            source.modelDigest == legacyDigestFor(baselineModel, baselineImages, facts.modelFiles,
                                                  facts.views)) {
            digestMatches = true;
            if (source.contentDigest.empty()) {
                source.contentDigest = facts.contentDigest;
            }
        }
    }
    if (!digestMatches) {
        throw std::invalid_argument(
            "--adopt-geometry: the baseline model_digest does not match this run's preflight "
            "content (different model, photos or view selection)");
    }
    const json::JsonValue* baselineViews = comp->member("views");
    if (baselineViews == nullptr || baselineViews->kind != json::JsonValue::Kind::array ||
        baselineViews->items.size() != facts.views.size()) {
        throw std::invalid_argument(
            "--adopt-geometry: the baseline view set does not match the selected views");
    }
    for (std::size_t index = 0; index < facts.views.size(); ++index) {
        const json::JsonValue& item = baselineViews->items[index];
        if (item.kind != json::JsonValue::Kind::object ||
            jsonNumberOf(item.member("id")) != static_cast<double>(facts.views[index].id) ||
            jsonTextOf(item.member("sha256")) != facts.views[index].sha256) {
            throw std::invalid_argument(
                "--adopt-geometry: view " + std::to_string(facts.views[index].id) +
                " differs from the producer baseline (id or photo hash); check --views/--images");
        }
        source.views.emplace_back(facts.views[index].id, facts.views[index].sha256);
    }
    const json::JsonValue* mesh = doc.member("mesh");
    if (mesh == nullptr || mesh->kind != json::JsonValue::Kind::object) {
        throw std::invalid_argument("--adopt-geometry: the baseline has no mesh object");
    }
    source.meshSha256 = jsonTextOf(mesh->member("sha256"));
    source.meshBytes = static_cast<std::uint64_t>(jsonNumberOf(mesh->member("bytes")));
    source.vertices = static_cast<std::uint64_t>(jsonNumberOf(mesh->member("vertices")));
    source.triangles = static_cast<std::uint64_t>(jsonNumberOf(mesh->member("triangles")));
    if (!isHex64(source.meshSha256) || source.meshBytes == 0 || source.vertices == 0 ||
        source.triangles == 0) {
        throw std::invalid_argument("--adopt-geometry: the baseline mesh record is incomplete");
    }
    const json::JsonValue* audit = doc.member("audit");
    if (audit == nullptr || audit->kind != json::JsonValue::Kind::object ||
        jsonNumberOf(audit->member("vertices")) != static_cast<double>(source.vertices) ||
        jsonNumberOf(audit->member("triangles")) != static_cast<double>(source.triangles)) {
        throw std::invalid_argument(
            "--adopt-geometry: the baseline audit block is missing or inconsistent with the mesh");
    }
    // Source manifest: hashed exact bytes, the root run.ok must be the real completed-result
    // marker, exactly one extract and one audit record (duplicates rejected), both finished,
    // and no pending/failed/not_started record anywhere (no partial producers).
    const std::filesystem::path manifestPath = source.run / "manifest.json";
    if (!std::filesystem::is_regular_file(manifestPath, ec) || ec) {
        throw std::invalid_argument("--adopt-geometry: the source run has no manifest.json");
    }
    const std::string manifestBytes = readWholeText(manifestPath);
    source.manifestSha256 = sha256OfBytes(manifestBytes);
    json::JsonReader manifestReader(manifestBytes);
    json::JsonValue manifestDoc;
    if (!manifestReader.parse(manifestDoc) || manifestDoc.kind != json::JsonValue::Kind::object) {
        throw std::invalid_argument("--adopt-geometry: the source manifest.json is malformed JSON");
    }
    const json::JsonValue* runBlock = manifestDoc.member("run");
    const json::JsonValue* runOk =
        runBlock != nullptr && runBlock->kind == json::JsonValue::Kind::object
            ? runBlock->member("ok")
            : nullptr;
    if (runOk == nullptr || runOk->kind != json::JsonValue::Kind::boolean || !runOk->boolean) {
        throw std::invalid_argument(
            "--adopt-geometry: the source run manifest has no completed run marker (run.ok is "
            "not true); only a completed producer run can be adopted");
    }
    const json::JsonValue* stages = manifestDoc.member("stages");
    if (stages == nullptr || stages->kind != json::JsonValue::Kind::array) {
        throw std::invalid_argument("--adopt-geometry: the source manifest has no stages array");
    }
    const json::JsonValue* extract = nullptr;
    const json::JsonValue* auditStage = nullptr;
    for (const json::JsonValue& record : stages->items) {
        if (record.kind != json::JsonValue::Kind::object) {
            throw std::invalid_argument(
                "--adopt-geometry: the source manifest has a malformed stage record");
        }
        const std::string name = jsonTextOf(record.member("name"));
        const std::string status = jsonTextOf(record.member("status"));
        if (status == "pending" || status == "failed" || status == "not_started") {
            throw std::invalid_argument(
                "--adopt-geometry: the source run has a " + status + " stage '" + name +
                "'; only a completed producer run can be adopted");
        }
        if (name == "extract" || name == "audit") {
            const json::JsonValue*& slot = name == "extract" ? extract : auditStage;
            if (slot != nullptr) {
                throw std::invalid_argument("--adopt-geometry: the source manifest has duplicate " +
                                            name + " records");
            }
            if (status != "succeeded" && status != "skipped") {
                throw std::invalid_argument("--adopt-geometry: the source " + name +
                                            " record is not finished");
            }
            const json::JsonValue* artifacts = record.member("artifacts");
            const char* wanted = name == "extract" ? "mesh.ply" : "audit.json";
            bool found = false;
            if (artifacts != nullptr && artifacts->kind == json::JsonValue::Kind::array) {
                for (const json::JsonValue& artifact : artifacts->items) {
                    if (jsonTextOf(&artifact) == wanted) {
                        found = true;
                        break;
                    }
                }
            }
            if (!found) {
                throw std::invalid_argument("--adopt-geometry: the source " + name +
                                            " record does not declare " + wanted);
            }
            slot = &record;
        }
    }
    if (extract == nullptr) {
        throw std::invalid_argument(
            "--adopt-geometry: the source run has no completed extract record with mesh.ply");
    }
    if (auditStage == nullptr) {
        throw std::invalid_argument(
            "--adopt-geometry: the source run has no completed audit record with audit.json");
    }
    // The real mesh/audit bytes, hashed once and checked against the baseline.
    const std::filesystem::path srcMesh = source.run / "mesh.ply";
    if (!std::filesystem::is_regular_file(srcMesh, ec) || ec) {
        throw std::invalid_argument("--adopt-geometry: the source run has no mesh.ply");
    }
    const std::string meshBytes = readWholeText(srcMesh);
    if (sha256OfBytes(meshBytes) != source.meshSha256 || meshBytes.size() != source.meshBytes) {
        throw std::invalid_argument(
            "--adopt-geometry: the source mesh.ply does not match the baseline mesh sha256/bytes "
            "(corrupt or changed producer geometry)");
    }
    const std::filesystem::path srcAudit = source.run / "audit.json";
    if (!std::filesystem::is_regular_file(srcAudit, ec) || ec) {
        throw std::invalid_argument("--adopt-geometry: the source run has no audit.json");
    }
    const std::string auditBytes = readWholeText(srcAudit);
    source.auditSha256 = sha256OfBytes(auditBytes);
    json::JsonReader auditReader(auditBytes);
    json::JsonValue auditDoc;
    if (!auditReader.parse(auditDoc) || auditDoc.kind != json::JsonValue::Kind::object ||
        jsonNumberOf(auditDoc.member("vertices")) != static_cast<double>(source.vertices) ||
        jsonNumberOf(auditDoc.member("triangles")) != static_cast<double>(source.triangles)) {
        throw std::invalid_argument(
            "--adopt-geometry: the source audit.json is malformed or inconsistent with the "
            "baseline");
    }
    return source;
}

// Claims the destination run directory exclusively for the one-shot adopt run: it must
// not exist yet, and it must not be the source or overlap it. Creates it with
// create_directory (fails if it exists), so a dirty/resumed/conflicting request fails
// before any stage or publication can write.
void claimAdoptDestination(const Options& options)
{
    // Windows path identity is case-insensitive per component: compare the canonical
    // component lists lowercased, so a case-variant alias or a case-variant descendant is
    // still detected (a plain string compare would miss "PROD" vs "prod").
    const auto components = [](const std::filesystem::path& p) {
        std::vector<std::wstring> out;
        for (const auto& part : std::filesystem::weakly_canonical(p)) {
            std::wstring w = part.wstring();
            std::transform(w.begin(), w.end(), w.begin(), ::towlower);
            out.push_back(std::move(w));
        }
        return out;
    };
    const std::vector<std::wstring> src = components(*options.adoptGeometry);
    const std::vector<std::wstring> dest = components(options.run);
    const auto isPrefix = [](const std::vector<std::wstring>& prefix,
                             const std::vector<std::wstring>& path) {
        return prefix.size() <= path.size() && std::equal(prefix.begin(), prefix.end(), path.begin());
    };
    if (src == dest) {
        throw std::invalid_argument(
            "--adopt-geometry: the source run and the --run destination are the same directory");
    }
    if (isPrefix(src, dest) || isPrefix(dest, src)) {
        throw std::invalid_argument(
            "--adopt-geometry: the source run and the --run destination overlap (source " +
            options.adoptGeometry->generic_string() + ", destination " +
            options.run.generic_string() + "); a parent under the source is not allowed either");
    }
    std::error_code ec;
    if (std::filesystem::exists(options.run, ec) || ec) {
        throw std::invalid_argument(
            "--adopt-geometry is one-shot into a NEW run directory, but " +
            options.run.generic_string() + " already exists");
    }
    if (!options.run.parent_path().empty()) {
        std::filesystem::create_directories(options.run.parent_path(), ec);
        if (ec) {
            throw std::runtime_error("cannot create " + options.run.parent_path().generic_string() +
                                     ": " + ec.message());
        }
    }
    if (!std::filesystem::create_directory(options.run, ec) || ec) {
        throw std::runtime_error("cannot exclusively create the destination run directory " +
                                 options.run.generic_string() + ": " + ec.message());
    }
}

// The single honest load/adopt stage. Its body re-verifies the source evidence (baseline,
// manifest, mesh hashes) at import time, copies the mesh atomically (tmp + rename) into
// the destination, re-hashes the copied bytes, and writes the SHA-bound producer
// evidence record geometry_source.json. It never writes into the source run.
[[nodiscard]] Stage makeAdoptStage(const Options& options, const Preflight& facts,
                                   const AdoptSource& source)
{
    Stage stage;
    stage.name = "adopt-geometry";
    stage.dependsOn = {"load-model"};
    stage.artifacts = {"mesh.ply", "geometry_source.json"};
    stage.fingerprint = "adopt:" + facts.digest + ";src=" + source.run.generic_string() +
                        ";baseline_sha256=" + source.baselineSha256 +
                        ";mesh_sha256=" + source.meshSha256 +
                        ";audit_sha256=" + source.auditSha256;
    stage.body = [&options, source](StageContext& context) -> StageOutcome {
        std::error_code ec;
        // The source run is only ever READ here; no lock is claimed, because a lock this
        // command invented would not bind writers that do not honor it. What binds the
        // import is re-hashing the exact evidence bytes at import time.
        const auto sourceUnchanged = [&source]() -> bool {
            std::error_code e;
            return std::filesystem::is_regular_file(source.run / "mesh.ply", e) && !e &&
                   sha256OfBytes(readWholeText(source.run / "mesh.ply")) == source.meshSha256 &&
                   sha256OfBytes(readWholeText(source.run / "manifest.json")) ==
                       source.manifestSha256 &&
                   sha256OfBytes(readWholeText(source.baseline)) == source.baselineSha256 &&
                   sha256OfBytes(readWholeText(source.run / "audit.json")) == source.auditSha256;
        };
        if (!sourceUnchanged()) {
            return failure("the source run evidence changed since preflight (baseline/manifest/"
                           "mesh/audit hash mismatch)",
                           "re-run with the same untouched source run; never edit a run that "
                           "was adopted from");
        }
        const std::filesystem::path srcMesh = source.run / "mesh.ply";
        const std::filesystem::path tmp = context.runDirectory / "mesh.ply.tmp";
        std::filesystem::copy_file(srcMesh, tmp, std::filesystem::copy_options::none, ec);
        if (ec) {
            return failure("cannot copy the source mesh: " + ec.message(),
                           "check the read/write permissions of both run directories");
        }
        // Re-check the source evidence AFTER copying and BEFORE publishing anything into
        // the destination: the destination mesh/evidence are installed only if the source is
        // still exactly the verified bytes. A failed .tmp is left in place as evidence.
        if (!sourceUnchanged()) {
            return failure("the source run changed during the copy (post-copy hash mismatch); "
                           "the destination was not published and the failed tmp is kept",
                           "re-run with the same untouched source run");
        }
        if (sha256OfBytes(readWholeText(tmp)) != source.meshSha256) {
            return failure("the copied mesh bytes do not match the verified source sha256; the "
                           "destination was not published and the failed tmp is kept",
                           "re-run; the source changed during the copy");
        }
        std::filesystem::rename(tmp, context.runDirectory / "mesh.ply", ec);
        if (ec) {
            return failure("cannot install the adopted mesh: " + ec.message(),
                           "check the destination run directory permissions");
        }
        std::ostringstream out;
        out << std::setprecision(12);
        out << "{\"schema_version\":" << kRecordSchemaVersion
            << ",\"kind\":\"arcmesh_geometry_source\",\"stage\":\"adopt-geometry\""
            << ",\"source_run\":";
        arcmesh::app::writeJsonText(out, source.run.generic_string());
        out << ",\"baseline\":";
        arcmesh::app::writeJsonText(out, source.baseline.generic_string());
        out << ",\"baseline_sha256\":";
        arcmesh::app::writeJsonText(out, source.baselineSha256);
        out << ",\"source_manifest_sha256\":";
        arcmesh::app::writeJsonText(out, source.manifestSha256);
        out << ",\"model_digest\":";
        arcmesh::app::writeJsonText(out, source.modelDigest);
        out << ",\"content_digest\":";
        arcmesh::app::writeJsonText(out, source.contentDigest);
        out << ",\"views\":[";
        for (std::size_t index = 0; index < source.views.size(); ++index) {
            if (index != 0) {
                out << ',';
            }
            out << "{\"id\":" << source.views[index].first << ",\"sha256\":";
            arcmesh::app::writeJsonText(out, source.views[index].second);
            out << '}';
        }
        out << "],\"mesh\":{\"artifact\":\"mesh.ply\",\"sha256\":";
        arcmesh::app::writeJsonText(out, source.meshSha256);
        out << ",\"bytes\":" << source.meshBytes << ",\"vertices\":" << source.vertices
            << ",\"triangles\":" << source.triangles << "},\"audit_sha256\":";
        arcmesh::app::writeJsonText(out, source.auditSha256);
        out << ",\"texels_per_unit\":" << options.texelsPerUnit
            << ",\"note\":\"geometry adopted read-only from the source run; no "
               "depth/refine/consistency/fuse/extract stage ran in this run; the atlas density "
               "is the explicit --texels-per-unit, not derived from source depth maps\"}";
        writeTextFile(context.runDirectory / "geometry_source.json", out.str());
        std::ostringstream detail;
        detail << "adopted verified geometry from " << source.run.generic_string()
               << " (baseline sha256 " << source.baselineSha256.substr(0, 12)
               << "…): mesh sha256 " << source.meshSha256.substr(0, 16) << "…, "
               << source.vertices << " vertices, " << source.triangles
               << " triangles, texels-per-unit given as " << options.texelsPerUnit;
        return success(context, source.meshBytes, detail.str());
    };
    return stage;
}

// ---------------------------------------------------------------------------------------
// Stage assembly.
//
// Every stage declares the artifacts it writes, depends on the stages whose artifacts it
// reads, and carries a fingerprint of everything its output depends on. The fingerprint
// includes the preflight digest, so a changed image or a moved camera re-runs the stages that
// used it, without anybody having to delete files by hand.
// ---------------------------------------------------------------------------------------

// `voxelPlan` is an output: the fuse stage is where the voxel size is decided (the two-pixel
// rule needs the depth maps, which do not exist before the run), and the report has to print the
// decision, so the stage hands the plan back here instead of the report parsing its own record.
[[nodiscard]] std::vector<Stage> buildStages(const Options& options, const Preflight& facts,
                                             std::optional<surface::VoxelPlan>& voxelPlan,
                                             GpuRuntime* gpu, const AdoptSource* adopt)
{
    std::vector<Stage> stages;
    std::string sweepConfig = sweepConfiguration(options);
    if (options.depthRangeRobust && facts.rangePlan.has_value()) {
        // The chosen ranges are part of what the depth maps depend on, so a
        // changed plan cannot resume a sweep/refine/consistency/fuse chain.
        sweepConfig += ";range_plan=" + facts.rangePlan->digest;
    }
    std::string geometryConfig = geometryConfiguration(options);
    if (options.depthRangeRobust && facts.rangePlan.has_value()) {
        geometryConfig += ";range_plan=" + facts.rangePlan->digest;
    }
    const std::string atlasConfig = atlasConfiguration(options);
    // Shared per-invocation atlas layout cache (see atlasLayoutForStage). Captured by value
    // so it lives exactly as long as this invocation's stage bodies — never across jobs.
    const auto atlasCache = std::make_shared<AtlasLayoutCache>();

    // load-model: the preflight this command already ran, recorded so the manifest states what
    // the run was based on.
    {
        Stage stage;
        stage.name = "load-model";
        stage.artifacts = {"model.json"};
        stage.fingerprint =
            "model:" + facts.digest + ";" + sweepConfig + ";atlas:" + atlasConfig;
        stage.body = [&options, &facts](StageContext& context) {
            writeTextFile(context.runDirectory / "model.json", modelSummary(options, facts));
            std::ostringstream detail;
            detail << facts.views.size() << " views, " << facts.model.cameras.size()
                   << " camera(s), " << facts.model.points.size() << " sparse points, "
                   << facts.sourceBytes << " source bytes, digest " << facts.digest;
            return success(context, 0, detail.str());
        };
        stages.push_back(std::move(stage));
    }

    // In adopt mode there is exactly one geometry stage - the honest import - and no
    // depth/refine/consistency/fuse/extract stage is declared at all.
    std::vector<std::string> depthStages;
    if (adopt != nullptr) {
        stages.push_back(makeAdoptStage(options, facts, *adopt));
    } else {

    // One depth stage per view.
    for (const ViewFacts& view : facts.views) {
        const std::vector<std::uint64_t> viewSources =
            sourcesFor(facts, view.id, options.sourcesPerView);
        Stage stage;
        stage.name = depthStageName(view.id);
        stage.dependsOn = {"load-model"};
        stage.artifacts = {depthArtifactPath(view.id)};
        // The scorer suffix is backend-split (dense_backend.h): CPU keeps
        // the historical warped-fronto-v2 string byte-for-byte, while GPU
        // carries either the honest legacy label or, once paired, the
        // corrected projected-kernel label - never the shared historical
        // token. Depth maps recorded under any other suffix rerun here
        // instead of being trusted.
        stage.fingerprint =
            "sweep:" + facts.digest + ";reference=" + std::to_string(view.id) +
            ";sources=" + joinIds(viewSources) + ";" + sweepConfig +
            dense_backend::sweepScorerFingerprintSuffix(options.device == "gpu",
                                                        kGpuSweepKernelPaired);
        // CPU depth bodies are independent per view (own model copy, own
        // source views, own artifact file): run them as a bounded parallel
        // group. GPU dispatch stays serial (device work is not parallelized).
        if (options.device != "gpu") {
            stage.parallelGroup = "depth";
        }
        const std::uint64_t viewId = view.id;
        const std::vector<std::uint64_t> stageSources = viewSources;
        stage.body = [&options, &facts, viewId, stageSources, gpu](StageContext& context) {
            const auto start = std::chrono::steady_clock::now();
            const arcmesh::ColmapModel model = arcmesh::loadColmapTextModel(options.model);
            const auto imageIt = model.images.find(viewId);
            if (imageIt == model.images.end()) {
                return failure("the model has no image with id " + std::to_string(viewId),
                               "the model changed under the run: check --model and run again");
            }
            const arcmesh::ColmapImage referenceImage = imageIt->second;
            std::vector<std::uint64_t> ordered;
            ordered.push_back(viewId);
            ordered.insert(ordered.end(), stageSources.begin(), stageSources.end());
            std::vector<surface::View> views =
                loadViews(model, options.images, ordered, options.scale);
            surface::SweepOptions sweepOptions;
            sweepOptions.planes = options.planes;
            sweepOptions.patch = options.patch;
            sweepOptions.minSupport = options.minSupport;
            sweepOptions.depthMin = options.depthMin;
            sweepOptions.depthMax = options.depthMax;
            sweepOptions.rangePlan =
                options.depthRangeRobust && facts.rangePlan.has_value()
                    ? &*facts.rangePlan
                    : nullptr;
            sweepOptions.depthRangeCloud = options.depthRangeCloud;
            sweepOptions.facing = options.sweepFacing;
            std::vector<const surface::View*> sourceViews;
            for (std::size_t index = 1; index < views.size(); ++index) {
                sourceViews.push_back(&views[index]);
            }
            const surface::DeviceBackend backend = options.device == "gpu"
                                                        ? surface::DeviceBackend::Gpu
                                                        : surface::DeviceBackend::Cpu;
            arcmesh::DeviceContext* gpuContext = nullptr;
            if (backend == surface::DeviceBackend::Gpu) {
                // Device discovery/creation failure must fail this stage closed via
                // StageOutcome, not escape the lambda (depth-1 defect, audit a083b760).
                try {
                    gpu->ensure();
                } catch (const std::exception& error) {
                    return failure(error.what(),
                                   "run 'arcmesh doctor' to check the selected Arc A770 on "
                                   "Level Zero, then run again with --resume (the CPU "
                                   "reference is not a silent fallback)");
                }
                gpuContext = &*gpu->context;
            }
            surface::DepthSweep depth;
            try {
                depth = surface::sweepViewDepth(model, referenceImage, views.front(), sourceViews,
                                                sweepOptions, backend, gpuContext,
                                                gpu->deviceName);
            } catch (const arcmesh::GpuError& error) {
                return gpuRefusal(error);
            } catch (const std::exception& error) {
                // An expected refusal (no sparse point projects into this
                // view and no explicit depth range was given) is this
                // stage's actionable failure, not an escaped exception:
                // the runner would otherwise report it with a defect note.
                return failure(error.what(),
                               "pass --depth-min/--depth-max when the model has no sparse "
                               "points projecting into this view (or fix the sparse model), "
                               "then run again with --resume");
            }
            // Reached only when the sweep returned (refusals return above):
            // this is the first point device work may be claimed.
            if (backend == surface::DeviceBackend::Gpu) {
                gpu->executedWork = true;
            }
            artifacts::DepthArtifact artifact;
            artifact.viewId = viewId;
            artifact.camera = views.front().camera;
            artifact.scale = views.front().scale;
            artifact.minDepth = depth.range.minDepth;
            artifact.maxDepth = depth.range.maxDepth;
            artifact.rangeFromSparse = depth.rangeFromSparse;
            artifact.pixels = depth.sweep.pixels;
            artifacts::writeDepth(context.runDirectory / depthArtifactPath(viewId), artifact);
            std::ostringstream detail;
            detail << std::setprecision(9) << "reference " << viewId << ", sources "
                   << joinIds(stageSources) << ", " << depth.sweep.stats.validCount << " of "
                   << depth.sweep.pixels.size() << " pixels valid, wide patches "
                   << depth.sweep.stats.widePatchCount << ", range ["
                   << depth.range.minDepth << ", " << depth.range.maxDepth << "] from "
                   << depth.rangeSource;
            if (options.depthRangeRobust) {
                detail << ", view samples " << depth.rangeUsed << "/" << depth.rangeSamples
                       << " coverage " << depth.rangeCoverage << ", outside "
                       << depth.rangeRejectedOutside << ", rejected (non-finite "
                       << depth.rangeRejectedNonFinite << ", non-positive "
                       << depth.rangeRejectedNonPositive << ", projection "
                       << depth.rangeRejectedProjection << ", out-of-image "
                       << depth.rangeRejectedOutOfImage << "), global ["
                       << depth.rangeGlobalMin << ", " << depth.rangeGlobalMax << "]";
            }
            detail << ", sweep " << depth.seconds << " s";
            if (depth.sparse.count != 0) {
                detail << ", sparse check on " << depth.sparse.count << " points: median "
                       << depth.sparse.median << ", p95 " << depth.sparse.p95
                       << ", mean relative " << depth.sparse.meanRelative;
            }
            detail << ", backend " << surface::deviceBackendName(depth.backend);
            if (depth.backend == surface::DeviceBackend::Gpu) {
                detail << " (" << depth.gpuDevice << ", device sweep " << depth.gpuSeconds
                       << " s, device peak " << depth.gpuPeakBytes << " bytes, scorer "
                       << dense_backend::sweepScorerRevision(true, kGpuSweepKernelPaired)
                       << ")";
                appendGpuTelemetry(detail, depth.gpuTelemetry);
            }
            detail << ", total " << secondsSince(start) << " s";
            return success(context, depth.sweep.pixels.size() * sizeof(arcmesh::SweepPixel), detail.str());
        };
        stages.push_back(std::move(stage));
    }

    for (const ViewFacts& view : facts.views) {
        depthStages.push_back(depthStageName(view.id));
    }

    // Optional experimental PatchMatch refinement (--refine N, default 0 = off): one
    // refine-<id> stage per view consumes the RAW depth artifact as the sweep prior and
    // runs the existing classical arcmesh::patchMatch (CPU) with the same source views;
    // the refined map is written to depth-refined/ and fuse reads it. Raw depth/ is never
    // modified. Fixed seed 0x9E3779B97F4A7C15 (the patchmatch.cpp default), iterations N
    // chosen on the command line before the run.
    std::vector<std::string> refineStages;
    if (options.refine > 0) {
        std::filesystem::create_directories(options.run / "depth-refined");
        for (const ViewFacts& view : facts.views) {
            const std::uint32_t refineSourceCount =
                options.refineSources > 0 ? options.refineSources : options.sourcesPerView;
            const std::vector<std::uint64_t> viewSources =
                sourcesFor(facts, view.id, refineSourceCount);
            Stage stage;
            stage.name = "refine-" + std::to_string(view.id);
            stage.dependsOn = {depthStageName(view.id)};
            if (options.refineOcclusion) {
                // The occlusion maps are the sources' first-pass artifacts:
                // a rerun of any of those depth stages must rerun this
                // refine stage instead of trusting maps built from them.
                for (const std::uint64_t sourceId : viewSources) {
                    stage.dependsOn.push_back(depthStageName(sourceId));
                }
            }
            stage.artifacts = {refinedDepthArtifactPath(view.id)};
            // The refinement device is part of the fingerprint: switching cpu<->gpu
            // invalidates this stage and everything downstream (never pretend identical).
            const std::string refineDevice = options.device == "gpu" ? "gpu" : "cpu";
            std::string refineExtraTag;
            if (options.refineBestSources > 0) {
                refineExtraTag += ";best_sources=" + std::to_string(options.refineBestSources);
            }
            if (options.refineOcclusion) {
                // The refine stage attaches the sources' first-pass depth
                // artifacts as occlusion maps (all valid pixels) on both
                // backends. The CPU token stays the historical pass1-v1 so
                // existing CPU records still skip; the GPU token is the
                // distinct pass1-gpu-v1 (dense_backend.h), so a GPU record
                // can never be trusted as CPU-scored or vice versa.
                refineExtraTag += dense_backend::refineOcclusionFingerprintSuffix(
                    options.device == "gpu", true);
            }
            if (options.refineFacing) {
                refineExtraTag += ";facing=normal-v1";
            }
            if (options.device == "gpu") {
                // Bind the sweep scorer generation into the refine
                // fingerprint: refinement consumes the sweep prior (and,
                // with --refine-occ, the sources' sweep maps), so a legacy
                // GPU sweep record must never feed a corrected-kernel run
                // or vice versa. CPU fingerprints carry no such suffix and
                // are unchanged; the stage dependencies on the depth
                // stages bind the same fact structurally.
                // Binding only: this fingerprint already carries
                // ";device=<backend>" exactly once above, so the suffix
                // must not repeat the device tag.
                refineExtraTag += dense_backend::sweepScorerBindingSuffix(
                    true, kGpuSweepKernelPaired);
            }
            stage.fingerprint = "refine:" + facts.digest + ";reference=" +
                                std::to_string(view.id) + ";sources=" + joinIds(viewSources) +
                                ";iters=" + std::to_string(options.refine) +
                                ";refine_sources=" + std::to_string(refineSourceCount) +
                                ";trim_worst=" + (options.refineTrimWorst ? "1" : "0") +
                                ";seed=9E3779B97F4A7C15;device=" + refineDevice + refineExtraTag +
                                ";" + sweepConfig;
            // CPU refine bodies are independent per view (own prior/depth
            // artifact reads, counter-hash RNG, own output file): parallel
            // group, CPU device only (GPU dispatch stays serial).
            if (options.device != "gpu") {
                stage.parallelGroup = "refine";
            }
            const std::uint64_t viewId = view.id;
            const std::vector<std::uint64_t> stageSources = viewSources;
            stage.body = [&options, viewId, stageSources, gpu](StageContext& context) {
                const auto start = std::chrono::steady_clock::now();
                const arcmesh::ColmapModel model = arcmesh::loadColmapTextModel(options.model);
                const auto imageIt = model.images.find(viewId);
                if (imageIt == model.images.end()) {
                    return failure("the model has no image with id " + std::to_string(viewId),
                                   "the model changed under the run: check --model and run again");
                }
                std::vector<std::uint64_t> ordered;
                ordered.push_back(viewId);
                ordered.insert(ordered.end(), stageSources.begin(), stageSources.end());
                std::vector<surface::View> views =
                    loadViews(model, options.images, ordered, options.scale);
                const artifacts::DepthArtifact raw =
                    artifacts::readDepth(context.runDirectory / depthArtifactPath(viewId));
                // rebuild the sweep prior exactly as sweepPlanes lays out the planes
                arcmesh::SweepResult prior;
                prior.width = raw.camera.width;
                prior.height = raw.camera.height;
                prior.pixels = raw.pixels;
                const double rhoMax = 1.0 / raw.minDepth;
                const double rhoMin = 1.0 / raw.maxDepth;
                for (std::uint32_t k = 0; k < options.planes; ++k) {
                    const double fraction =
                        static_cast<double>(k) / static_cast<double>(options.planes - 1);
                    const double rho = rhoMax - (rhoMax - rhoMin) * fraction;
                    prior.planeInverseDepths.push_back(rho);
                    prior.planeDepths.push_back(1.0 / rho);
                }
                // First-pass occlusion maps (--refine-occ, CPU refine): the
                // sources' own sweep artifacts, kept alive for the whole
                // scoring call. A map whose grid does not match its source
                // view at this scale is an internal inconsistency, not a
                // cue to score blindly: the stage fails actionably.
                std::vector<artifacts::DepthArtifact> occArtifacts;
                if (options.refineOcclusion) {
                    occArtifacts.reserve(stageSources.size());
                    for (const std::uint64_t sourceId : stageSources) {
                        occArtifacts.push_back(artifacts::readDepth(
                            context.runDirectory / depthArtifactPath(sourceId)));
                    }
                }
                std::vector<arcmesh::SweepSourceView> pmSources;
                for (std::size_t index = 1; index < views.size(); ++index) {
                    const arcmesh::SweepPixel* occDepth = nullptr;
                    if (options.refineOcclusion) {
                        const artifacts::DepthArtifact& occ = occArtifacts[index - 1];
                        const std::size_t want = static_cast<std::size_t>(views[index].camera.width) *
                                                 views[index].camera.height;
                        if (occ.pixels.size() != want ||
                            occ.camera.width != views[index].camera.width ||
                            occ.camera.height != views[index].camera.height) {
                            return failure(
                                "the first-pass occlusion map for source " +
                                    std::to_string(stageSources[index - 1]) +
                                    " does not match its source view at this scale",
                                "the depth artifacts and the images disagree (scale or model "
                                "changed under the run): check --model/--images/--scale, then "
                                "run again with --resume");
                        }
                        occDepth = occ.pixels.data();
                    }
                    pmSources.push_back(
                        {views[index].camera, views[index].image(), occDepth});
                }
                arcmesh::PatchMatchOptions pmOptions;
                pmOptions.minDepth = raw.minDepth;
                pmOptions.maxDepth = raw.maxDepth;
                pmOptions.patchRadius = options.patch;
                pmOptions.minSupport = options.minSupport;
                pmOptions.iterations = options.refine;
                pmOptions.seed = 0x9E3779B97F4A7C15ULL;
                // Occlusion maps drive scoring rejection; the geometry-check
                // confidence votes stay off exactly as before (they never
                // invalidated a pixel in this stage).
                pmOptions.geometryCheck = false;
                pmOptions.trimWorstSource = options.refineTrimWorst;
                pmOptions.bestSources = options.refineBestSources;
                pmOptions.facingCheck = options.refineFacing;
                std::vector<arcmesh::SweepPixel> refined;
                std::uint64_t valid = 0;
                std::uint32_t iterationsRun = options.refine;
                double deviceSeconds = 0.0;
                std::uint64_t devicePeak = 0;
                arcmesh::KernelTimeStats deviceTelemetry;
                const bool useGpu = options.device == "gpu";
                if (useGpu) {
                    try {
                        gpu->ensure();
                    } catch (const std::exception& error) {
                        return failure(error.what(),
                                       "run 'arcmesh doctor' to check the selected Arc A770 on "
                                       "Level Zero, then run again with --resume (the CPU "
                                       "reference is not a silent fallback)");
                    }
                    arcmesh::GpuPatchMatchOptions gpuOptions;
                    gpuOptions.minDepth = pmOptions.minDepth;
                    gpuOptions.maxDepth = pmOptions.maxDepth;
                    gpuOptions.patchRadius = pmOptions.patchRadius;
                    gpuOptions.minSupport = pmOptions.minSupport;
                    gpuOptions.iterations = pmOptions.iterations;
                    gpuOptions.seed = pmOptions.seed;
                    gpuOptions.geometryCheck = false;
                    gpuOptions.trimWorstSource = options.refineTrimWorst;
                    // Mirror the CPU scorer's occlusion settings explicitly
                    // instead of relying on coincidentally equal defaults.
                    gpuOptions.occlusionCheck = pmOptions.occlusionCheck;
                    gpuOptions.occlusionMargin = pmOptions.occlusionMargin;
                    std::vector<arcmesh::GpuPatchMatchSource> gpuSources;
                    for (std::size_t index = 1; index < views.size(); ++index) {
                        const arcmesh::SweepImage img = views[index].image();
                        // Same validated first-pass occlusion maps the CPU
                        // path uses (pmSources, built and dimension-checked
                        // above for both backends; occArtifacts owns the
                        // pixels and stays alive until after the call).
                        // nullptr only when --refine-occ is absent, exactly
                        // as on CPU. Never score occlusion-blind when the
                        // operator asked for occlusion-aware refinement.
                        gpuSources.push_back(
                            {views[index].camera, {img.pixels, img.width, img.height},
                             pmSources[index - 1].occlusionDepth});
                    }
                    const arcmesh::SweepImage refImg = views.front().image();
                    arcmesh::GpuPatchMatchResult pm;
                    try {
                        pm = arcmesh::patchMatchGpu(
                            *gpu->context, views.front().camera,
                            {refImg.pixels, refImg.width, refImg.height}, gpuSources, gpuOptions,
                            &prior);
                    } catch (const arcmesh::GpuError& error) {
                        return gpuRefusal(error);
                    }
                    refined.resize(pm.pixels.size());
                    for (std::size_t index = 0; index < pm.pixels.size(); ++index) {
                        const auto& p = pm.pixels[index];
                        arcmesh::SweepPixel& o = refined[index];
                        o.depth = p.depth;
                        o.inverseDepth = p.inverseDepth;
                        o.cost = p.cost;
                        o.secondCost = p.secondCost;
                        o.support = p.support;
                        o.valid = p.valid != 0 && p.depth > 0.0f;
                        if (o.valid) {
                            ++valid;
                        }
                    }
                    iterationsRun = pm.stats.iterationsRun;
                    deviceSeconds = pm.stats.seconds;
                    devicePeak = pm.stats.peakOwnedBytes;
                    deviceTelemetry = pm.stats.telemetry;
                    // The GPU PatchMatch call returned: device work completed.
                    gpu->executedWork = true;
                } else {
                    const arcmesh::PatchMatchResult pm =
                        arcmesh::patchMatch(views.front().camera, views.front().image(),
                                            pmSources, pmOptions, &prior);
                    refined.resize(pm.pixels.size());
                    for (std::size_t index = 0; index < pm.pixels.size(); ++index) {
                        const auto& p = pm.pixels[index];
                        arcmesh::SweepPixel& o = refined[index];
                        o.depth = p.depth;
                        o.inverseDepth = p.inverseDepth;
                        o.cost = p.cost;
                        o.secondCost = p.secondCost;
                        o.support = p.support;
                        o.valid = p.valid && p.depth > 0.0;
                        if (o.valid) {
                            ++valid;
                        }
                    }
                    iterationsRun = pm.stats.iterationsRun;
                }
                artifacts::DepthArtifact out = raw;
                out.pixels = std::move(refined);
                artifacts::writeDepth(context.runDirectory / refinedDepthArtifactPath(viewId),
                                     out);
                std::ostringstream detail;
                detail << std::setprecision(9) << "reference " << viewId << ", sources "
                       << joinIds(stageSources) << ", " << valid << " of " << out.pixels.size()
                       << " pixels valid after " << iterationsRun << " iterations, backend "
                       << (useGpu ? "gpu" : "cpu (classical patchMatch)");
                // GPU naming shape is load-bearing for the paired-run
                // comparator, which reads the device name and device seconds
                // out of this parenthesis (see appendGpuTelemetry): the name
                // must come first, immediately after "backend gpu (", with
                // the seconds/peak pattern and closing paren unbroken. The
                // CPU text above is byte-identical to the historical detail.
                if (useGpu) {
                    detail << " (" << gpu->deviceName << ", device " << deviceSeconds
                           << " s, device peak " << devicePeak << " bytes), SYCL patchMatch";
                }
                detail << (options.refineOcclusion
                               ? (useGpu ? ", occlusion pass1-gpu-v1" : ", occlusion pass1-v1")
                               : "")
                       << (options.refineBestSources > 0
                               ? ", best_sources " + std::to_string(options.refineBestSources)
                               : "")
                       << (options.refineFacing && !useGpu ? ", facing normal-v1" : "");
                if (useGpu) {
                    appendGpuTelemetry(detail, deviceTelemetry);
                }
                detail << ", " << secondsSince(start) << " s";
                return success(context, out.pixels.size() * sizeof(arcmesh::SweepPixel),
                               detail.str());
            };
            refineStages.push_back(stage.name);
            stages.push_back(std::move(stage));
        }
    }

    // Optional second PatchMatch round (--refine2 M, requires --refine N, CPU only):
    // one refine2-<id> stage per view consumes the round-1 refined artifact as its
    // prior and, when --refine-occ is set, the sources' round-1 maps as occlusion
    // maps; the result goes to depth-refined2/ and fuse/consistency read it there.
    // Round-1 artifacts are never modified. This is the bootstrapping round: the
    // round-1 maps are materially better estimates than the pass-1 sweep, so both
    // the seeds and the occlusion evidence are stronger than round 1 had.
    std::vector<std::string> refine2Stages;
    if (options.refine2 > 0) {
        std::filesystem::create_directories(options.run / "depth-refined2");
        for (const ViewFacts& view : facts.views) {
            const std::uint32_t refineSourceCount =
                options.refineSources > 0 ? options.refineSources : options.sourcesPerView;
            const std::vector<std::uint64_t> viewSources =
                sourcesFor(facts, view.id, refineSourceCount);
            Stage stage;
            stage.name = "refine2-" + std::to_string(view.id);
            stage.dependsOn = {"refine-" + std::to_string(view.id)};
            if (options.refineOcclusion) {
                for (const std::uint64_t sourceId : viewSources) {
                    stage.dependsOn.push_back("refine-" + std::to_string(sourceId));
                }
            }
            stage.artifacts = {refined2DepthArtifactPath(view.id)};
            std::string refine2Tag = ";prior=refine1-v1;device=cpu";
            if (options.refineBestSources > 0) {
                refine2Tag += ";best_sources=" + std::to_string(options.refineBestSources);
            }
            if (options.refineOcclusion) {
                refine2Tag += ";occ=refine1-v1";
            }
            if (options.refineFacing) {
                refine2Tag += ";facing=normal-v1";
            }
            stage.fingerprint = "refine2:" + facts.digest + ";reference=" +
                                std::to_string(view.id) + ";sources=" + joinIds(viewSources) +
                                ";iters=" + std::to_string(options.refine2) +
                                ";refine_sources=" + std::to_string(refineSourceCount) +
                                ";trim_worst=" + (options.refineTrimWorst ? "1" : "0") +
                                ";seed=9E3779B97F4A7C15" + refine2Tag + ";" + sweepConfig;
            // Round-2 refine is CPU-only and independent per view: same
            // bounded parallel-group treatment as round 1.
            stage.parallelGroup = "refine2";
            const std::uint64_t viewId = view.id;
            const std::vector<std::uint64_t> stageSources = viewSources;
            stage.body = [&options, viewId, stageSources](StageContext& context) {
                const auto start = std::chrono::steady_clock::now();
                const arcmesh::ColmapModel model = arcmesh::loadColmapTextModel(options.model);
                const auto imageIt = model.images.find(viewId);
                if (imageIt == model.images.end()) {
                    return failure("the model has no image with id " + std::to_string(viewId),
                                   "the model changed under the run: check --model and run again");
                }
                std::vector<std::uint64_t> ordered;
                ordered.push_back(viewId);
                ordered.insert(ordered.end(), stageSources.begin(), stageSources.end());
                std::vector<surface::View> views =
                    loadViews(model, options.images, ordered, options.scale);
                const artifacts::DepthArtifact priorArtifact = artifacts::readDepth(
                    context.runDirectory / refinedDepthArtifactPath(viewId));
                arcmesh::SweepResult prior;
                prior.width = priorArtifact.camera.width;
                prior.height = priorArtifact.camera.height;
                prior.pixels = priorArtifact.pixels;
                const double rhoMax = 1.0 / priorArtifact.minDepth;
                const double rhoMin = 1.0 / priorArtifact.maxDepth;
                for (std::uint32_t k = 0; k < options.planes; ++k) {
                    const double fraction =
                        static_cast<double>(k) / static_cast<double>(options.planes - 1);
                    const double rho = rhoMax - (rhoMax - rhoMin) * fraction;
                    prior.planeInverseDepths.push_back(rho);
                    prior.planeDepths.push_back(1.0 / rho);
                }
                std::vector<artifacts::DepthArtifact> occArtifacts;
                if (options.refineOcclusion) {
                    occArtifacts.reserve(stageSources.size());
                    for (const std::uint64_t sourceId : stageSources) {
                        occArtifacts.push_back(artifacts::readDepth(
                            context.runDirectory / refinedDepthArtifactPath(sourceId)));
                    }
                }
                std::vector<arcmesh::SweepSourceView> pmSources;
                for (std::size_t index = 1; index < views.size(); ++index) {
                    const arcmesh::SweepPixel* occDepth = nullptr;
                    if (options.refineOcclusion) {
                        const artifacts::DepthArtifact& occ = occArtifacts[index - 1];
                        const std::size_t want = static_cast<std::size_t>(views[index].camera.width) *
                                                 views[index].camera.height;
                        if (occ.pixels.size() != want ||
                            occ.camera.width != views[index].camera.width ||
                            occ.camera.height != views[index].camera.height) {
                            return failure(
                                "the round-1 occlusion map for source " +
                                    std::to_string(stageSources[index - 1]) +
                                    " does not match its source view at this scale",
                                "the depth artifacts and the images disagree (scale or model "
                                "changed under the run): check --model/--images/--scale, then "
                                "run again with --resume");
                        }
                        occDepth = occ.pixels.data();
                    }
                    pmSources.push_back(
                        {views[index].camera, views[index].image(), occDepth});
                }
                arcmesh::PatchMatchOptions pmOptions;
                pmOptions.minDepth = priorArtifact.minDepth;
                pmOptions.maxDepth = priorArtifact.maxDepth;
                pmOptions.patchRadius = options.patch;
                pmOptions.minSupport = options.minSupport;
                pmOptions.iterations = options.refine2;
                pmOptions.seed = 0x9E3779B97F4A7C15ULL;
                pmOptions.geometryCheck = false;
                pmOptions.trimWorstSource = options.refineTrimWorst;
                pmOptions.bestSources = options.refineBestSources;
                pmOptions.facingCheck = options.refineFacing;
                const arcmesh::PatchMatchResult pm =
                    arcmesh::patchMatch(views.front().camera, views.front().image(),
                                        pmSources, pmOptions, &prior);
                std::vector<arcmesh::SweepPixel> refined;
                refined.resize(pm.pixels.size());
                std::uint64_t valid = 0;
                for (std::size_t index = 0; index < pm.pixels.size(); ++index) {
                    const auto& p = pm.pixels[index];
                    arcmesh::SweepPixel& o = refined[index];
                    o.depth = p.depth;
                    o.inverseDepth = p.inverseDepth;
                    o.cost = p.cost;
                    o.secondCost = p.secondCost;
                    o.support = p.support;
                    o.valid = p.valid && p.depth > 0.0;
                    if (o.valid) {
                        ++valid;
                    }
                }
                artifacts::DepthArtifact out = priorArtifact;
                out.pixels = std::move(refined);
                artifacts::writeDepth(
                    context.runDirectory / refined2DepthArtifactPath(viewId), out);
                std::ostringstream detail;
                detail << std::setprecision(9) << "reference " << viewId << ", sources "
                       << joinIds(stageSources) << ", " << valid << " of " << out.pixels.size()
                       << " pixels valid after " << pm.stats.iterationsRun
                       << " iterations, backend cpu (classical patchMatch round 2)"
                       << (options.refineOcclusion ? ", occlusion refine1-v1" : "")
                       << (options.refineBestSources > 0
                               ? ", best_sources " + std::to_string(options.refineBestSources)
                               : "")
                       << (options.refineFacing ? ", facing normal-v1" : "")
                       << ", " << secondsSince(start) << " s";
                return success(context, out.pixels.size() * sizeof(arcmesh::SweepPixel),
                               detail.str());
            };
            refine2Stages.push_back(stage.name);
            stages.push_back(std::move(stage));
        }
    }

    // Optional exact-agreement consensus estimator (--exact-consensus, CPU only): one
    // multi-view stage consuming every view at its working scale and writing per-view
    // depth maps to depth-exact/. When enabled it is the preferred feed for the
    // consistency and fuse stages (ahead of refine2/refine/raw); the sweep and refine
    // artifacts are never modified, and with the flag absent no exact stage is declared
    // and every default fingerprint is unchanged. The estimator itself
    // (arcmesh::runExactConsensus) reads only the model cameras and the decoded images;
    // its depth range per view follows the same explicit-or-sparse rule as the sweep.
    std::vector<std::string> exactStages;
    if (options.exactConsensus) {
        std::filesystem::create_directories(options.run / "depth-exact");
        const double exactScale = options.exactScale;
        const std::uint32_t effFillPx = options.exactFillDistance;
        std::vector<std::uint64_t> allIds;
        for (const ViewFacts& view : facts.views) {
            allIds.push_back(view.id);
        }
        Stage stage;
        stage.name = "exact-consensus";
        stage.dependsOn = {"load-model"};
        for (const ViewFacts& view : facts.views) {
            stage.artifacts.push_back(exactDepthArtifactPath(view.id));
        }
        {
            std::ostringstream tag;
            tag << std::setprecision(12) << ";planes=" << options.exactPlanes
                << ";tol=" << options.exactTolerance << ";lambda=" << options.exactLambda
                << ";tau=" << options.exactTau << ";exact_scale=" << options.exactScale
                << ";fill_dist=" << effFillPx;
            if (options.exactChroma) {
                tag << ";chroma=chromaticity;chroma_tol=" << options.exactChromaTolerance;
            }
            stage.fingerprint = "exact:" + facts.digest + ";views=" + joinIds(allIds) +
                                ";algorithm=exact-consensus-v3;device=cpu" + tag.str() +
                                ";" + sweepConfig;
        }
        stage.body = [&options, &facts, effFillPx](StageContext& context) {
            const auto start = std::chrono::steady_clock::now();
            const arcmesh::ColmapModel model = arcmesh::loadColmapTextModel(options.model);
            std::vector<std::uint64_t> ids;
            for (const ViewFacts& view : facts.views) {
                if (model.images.find(view.id) == model.images.end()) {
                    return failure("the model has no image with id " + std::to_string(view.id),
                                   "the model changed under the run: check --model and run again");
                }
                ids.push_back(view.id);
            }
            const double effScale = options.exactScale;
            std::vector<surface::View> views = loadViews(model, options.images, ids, effScale);
            std::vector<arcmesh::ExactViewInput> inputs;
            std::vector<bool> rangeFromSparse;
            inputs.reserve(views.size());
            for (std::size_t i = 0; i < views.size(); ++i) {
                bool fromSparse = false;
                const arcmesh::DepthRange range = arcmesh::app::dense::resolveDepthRange(
                    model, model.images.at(ids[i]), options.depthMin, options.depthMax,
                    fromSparse,
                    options.depthRangeCloud
                        ? arcmesh::app::dense::DepthRangePolicy::CloudQuantile
                        : arcmesh::app::dense::DepthRangePolicy::SparseQuantile);
                arcmesh::ExactViewInput input;
                input.camera = views[i].camera;
                input.image = views[i].image();
                input.minDepth = range.minDepth;
                input.maxDepth = range.maxDepth;
                inputs.push_back(input);
                rangeFromSparse.push_back(fromSparse);
            }
            arcmesh::ExactConsensusOptions exactOptions;
            exactOptions.planeCount = options.exactPlanes;
            exactOptions.tolerance = options.exactTolerance;
            exactOptions.smoothnessLambda = options.exactLambda;
            exactOptions.smoothnessTau = options.exactTau;
            exactOptions.completionMaxDistancePx = effFillPx;
            exactOptions.budgetBytes = options.budgetBytes;
            if (options.exactChroma) {
                exactOptions.agreementMode = arcmesh::ExactAgreementMode::Chromaticity;
                exactOptions.chromaTolerance = options.exactChromaTolerance;
            }
            arcmesh::ExactConsensusResult exact;
            try {
                exact = arcmesh::runExactConsensus(inputs, exactOptions);
            } catch (const std::exception& error) {
                return failure(error.what(),
                               "lower --exact-planes or --exact-scale (or raise "
                               "--budget-memory-mib), then run again with --resume");
            }
            std::size_t totalValid = 0;
            std::size_t totalSeeds = 0;
            std::size_t totalFilled = 0;
            std::size_t totalPixels = 0;
            for (std::size_t i = 0; i < views.size(); ++i) {
                const arcmesh::ExactConsensusViewResult& ev = exact.views[i];
                artifacts::DepthArtifact artifact;
                artifact.viewId = ids[i];
                artifact.camera = views[i].camera;
                artifact.scale = effScale;
                artifact.minDepth = inputs[i].minDepth;
                artifact.maxDepth = inputs[i].maxDepth;
                artifact.rangeFromSparse = rangeFromSparse[i];
                artifact.pixels.resize(ev.pixels.size());
                for (std::size_t p = 0; p < ev.pixels.size(); ++p) {
                    const arcmesh::ExactConsensusPixel& px = ev.pixels[p];
                    arcmesh::SweepPixel& out = artifact.pixels[p];
                    out.depth = px.depth;
                    out.inverseDepth = px.inverseDepth;
                    out.cost = px.valid
                                   ? std::max(0.0, 1.0 - static_cast<double>(px.agreeViews) /
                                                          static_cast<double>(ids.size()))
                                   : 1.0;
                    out.secondCost = 1.0;
                    out.planeIndex = px.planeIndex;
                    out.support = px.agreeViews;
                    out.valid = px.valid;
                }
                artifacts::writeDepth(context.runDirectory / exactDepthArtifactPath(ids[i]),
                                      artifact);
                totalValid += ev.stats.valid;
                totalSeeds += ev.stats.seeds;
                totalFilled += ev.stats.filled;
                totalPixels += ev.pixels.size();
            }
            std::ostringstream detail;
            detail << std::setprecision(9) << views.size() << " views at scale " << effScale
                   << ", " << totalValid << " of " << totalPixels << " pixels valid (" << totalSeeds
                   << " seeds, " << totalFilled << " completed), range from "
                   << (options.depthMin > 0.0 && options.depthMax > 0.0 ? "explicit"
                                                                           : "sparse-quantiles")
                   << ", backend cpu (exact consensus), " << secondsSince(start) << " s";
            return success(context, totalPixels * sizeof(arcmesh::SweepPixel), detail.str());
        };
        exactStages.push_back(stage.name);
        stages.push_back(std::move(stage));
    }

    // Optional pre-fusion consistency filter (--consistency N, default 0 = off). Reads the
    // RAW depth maps, rejects pixels whose unprojected point disagrees with too many other
    // views, and writes filtered copies to depth-consistent/; the raw depth/ artifacts are
    // never modified and rejected pixels are invalidated (depth 0), never filled. Tolerance
    // is fixed at 2x the voxel the fuse stage will derive from the same inputs, so it scales
    // with resolution and is not fitted to any ground truth. Missing/occluded observations
    // (projection invalid, out of bounds, or no valid neighbor) are counted separately from
    // actual contradictions; a pixel is kept only when agree >= N AND agree > contradict,
    // so insufficient support can never pass.
    const std::vector<std::string> feedStages =
        !exactStages.empty()        ? exactStages
        : !refine2Stages.empty()    ? refine2Stages
                                    : refineStages;
    std::vector<std::string> fuseDependencies = feedStages.empty() ? depthStages : feedStages;
    if (options.consistency > 0) {
        Stage stage;
        stage.name = "consistency";
        // deterministic feed: the round-2 maps when --refine2 is on, else the
        // round-1 refined maps when --refine is on, else the raw maps
        stage.dependsOn = fuseDependencies;
        stage.artifacts = {"consistency.json"};
        for (const ViewFacts& view : facts.views) {
            stage.artifacts.push_back(consistentDepthArtifactPath(view.id));
            if (options.consistencySoft) {
                stage.artifacts.push_back(consistentConfidencePath(view.id));
            }
        }
        // v=2: vote semantics fixed (occlusion / visible mismatch / no observation
        // separated, unproject-invalid rejected); v=3: experimental local plane-spacing
        // agreement tolerance. Soft mode keeps every valid depth and writes agreement-
        // fraction weights instead of rejecting; it gets its own fingerprint mode.
        // Covisible-v1 (W33, experimental): denominator-aware distinct-centre
        // admissions on top of the legacy rule; its own fingerprint mode, and the
        // geometry config tag above re-fuses/re-extracts dependants. Absent flag
        // leaves every fingerprint unchanged.
        // Old candidate artifacts invalidate on version change. The abstain weight gets its
        // own tag so a resume re-runs this stage (and its dependants) instead of reusing
        // weights computed under the default 0; absent flag -> tag empty, fingerprint unchanged.
        std::string abstainTag;
        if (options.consistencySoftAbstainWeight >= 0.0) {
            std::ostringstream tag;
            tag << ";abstain-weight=" << std::setprecision(9) << options.consistencySoftAbstainWeight;
            abstainTag = tag.str();
        }
        // The vote tolerance is twice the voxel plan's size, and the plan
        // reads --voxel, so the voxel value is an input to this stage: a
        // resume that changes it must refilter instead of trusting depths
        // filtered under the old tolerance (fuse would otherwise integrate
        // them at the new size).
        std::string voxelTag;
        {
            std::ostringstream tag;
            tag << ";voxel=" << std::setprecision(12) << options.voxel;
            if (options.voxelScale != 1.0) {
                tag << ";voxel_scale=" << std::setprecision(12) << options.voxelScale;
            }
            voxelTag = tag.str();
        }
        stage.fingerprint = "consistency:" + facts.digest + ";min-agree=" +
                            std::to_string(options.consistency) + ";tol-voxels=2;v=" +
                            (options.consistencyLocalTol ? "3" : "2") +
                            (options.consistencyLocalTol ? ";tol=local-planes" : "") +
                            ";feed=" + (!refine2Stages.empty() ? std::string("refined2")
                                              : refineStages.empty() ? std::string("raw")
                                                                     : "refined") +
                            (options.refine > 0 ? ";refine=" + std::to_string(options.refine) : "") +
                            (options.refine2 > 0 ? ";refine2=" + std::to_string(options.refine2) : "") +
                            (options.consistencySoft ? ";mode=soft" : "") +
                            (options.consistencyCovisible ? ";mode=covisible-v1" : "") +
                            (options.consistencyGeoIndependent ? ";mode=geo-independent-v1" : "") +
                            abstainTag + voxelTag +
                            ";" + sweepConfig;
        stage.body = [&options, &facts](StageContext& context) {
            const auto start = std::chrono::steady_clock::now();
            const DepthSet depths =
                readDepthSet(context.runDirectory, facts, false, options.refine > 0, false,
                             options.refine2 > 0, options.exactConsensus);
            const surface::VoxelPlan plan = surface::planVoxelSize(
                depths.maps, depths.focal, depths.minDepth, depths.maxDepth, options.voxel,
                surface::defaultBlockCeiling, 0,
                exactVoxelFloor(options, depths.minDepth, depths.maxDepth),
                options.voxelScale);
            const double tol = 2.0 * plan.voxelSize; // fixed base tolerance (also the discontinuity guard)
            const bool localTol = options.consistencyLocalTol;
            std::filesystem::create_directories(context.runDirectory / "depth-consistent");
            const bool soft = options.consistencySoft;
            const bool covisible = options.consistencyCovisible;
            const bool geoIndependent = options.consistencyGeoIndependent;
            // Solved camera centres for the covisible distinct-centre rule,
            // aligned with depths.artifacts. Empty (unused) when v1 is off.
            std::vector<arcmesh::Vec3> centres;
            std::vector<surface::ConsistencyVoteRecord> records;
            // W34 geometric-independence records (centre + mean focal in
            // pixels), aligned with depths.artifacts the same way. Empty
            // (unused) when the flag is absent; never combined with W33.
            std::vector<double> focals;
            std::vector<surface::GeometricConsistencyVoteRecord> geoRecords;
            if (covisible || geoIndependent) {
                centres.reserve(depths.artifacts.size());
                focals.reserve(depths.artifacts.size());
                for (const artifacts::DepthArtifact& artifact : depths.artifacts) {
                    centres.push_back(artifact.camera.worldToCamera.center());
                    focals.push_back(0.5 * (artifact.camera.intrinsics.fx +
                                            artifact.camera.intrinsics.fy));
                }
                records.reserve(depths.artifacts.size());
                geoRecords.reserve(depths.artifacts.size());
            }
            std::ostringstream doc;
            doc << "{\"schema_version\":1,\"stage\":\"consistency\",\"min_agree\":"
                << options.consistency << ",\"mode\":\"" << (soft ? "soft" : "hard") << "\""
                << (covisible ? ",\"consistency_mode\":\"covisible-v1\"" : "")
                << (geoIndependent ? ",\"consistency_mode\":\"geo-independent-v1\"" : "")
                << ",\"tolerance\":" << std::setprecision(12) << tol
                << ",\"tolerance_mode\":\"" << (localTol ? "local-planes" : "fixed-2x-voxel")
                << "\",\"voxel\":" << plan.voxelSize << ",\"views\":[";
            std::uint64_t peak = 0;
            std::uint64_t kept = 0, rejSupport = 0, rejMismatch = 0, rejInvalid = 0, validBefore = 0;
            std::uint64_t votesAgree = 0, votesOccluded = 0, votesMismatch = 0, votesNone = 0;
            std::uint64_t candAdmitted = 0, candVeto = 0, candNoSupport = 0;
            std::uint64_t candAgreeCentres = 0, candMismatchCentres = 0;
            std::uint64_t geoAdmitted = 0, geoVeto = 0, geoNoSupport = 0, geoNotConditioned = 0;
            std::uint64_t geoConditionedCentres = 0, geoAgreeCentres = 0, geoMismatchCentres = 0;
            double geoBestRatio = std::numeric_limits<double>::infinity();
            double weightSum = 0.0;
            std::uint64_t weightZero = 0;
            for (std::size_t i = 0; i < depths.artifacts.size(); ++i) {
                const artifacts::DepthArtifact& raw = depths.artifacts[i];
                const arcmesh::Camera& cam = raw.camera;
                const std::uint32_t w = cam.width, h = cam.height;
                std::vector<arcmesh::SweepPixel> filtered = raw.pixels;
                std::vector<float> conf(soft ? filtered.size() : 0, 0.0f);
                std::uint64_t viewKept = 0, viewRejSupport = 0, viewRejMismatch = 0,
                              viewRejInvalid = 0, viewValid = 0;
                std::uint64_t viewCandAdmitted = 0, viewCandVeto = 0, viewCandNoSupport = 0,
                              viewCandAgreeCentres = 0, viewCandMismatchCentres = 0;
                std::uint64_t viewGeoAdmitted = 0, viewGeoVeto = 0, viewGeoNoSupport = 0,
                              viewGeoNotConditioned = 0, viewGeoConditionedCentres = 0;
                for (std::uint32_t y = 0; y < h; ++y) {
                    for (std::uint32_t x = 0; x < w; ++x) {
                        arcmesh::SweepPixel& pixel = filtered[y * w + x];
                        if (!pixel.valid || pixel.depth <= 0.0) {
                            continue;
                        }
                        ++viewValid;
                        // integer pixel coords, the same convention the sweep unprojects
                        const arcmesh::UnprojectedPoint point =
                            arcmesh::unproject(cam, static_cast<double>(x),
                                               static_cast<double>(y), pixel.depth);
                        if (!point.valid) {
                            // invalid input can never pass the filter
                            pixel.valid = false;
                            pixel.depth = 0.0;
                            ++viewRejInvalid;
                            continue;
                        }
                        std::uint64_t agree = 0, mismatch = 0;
                        if (covisible) {
                            records.clear();
                        }
                        if (geoIndependent) {
                            geoRecords.clear();
                        }
                        for (std::size_t j = 0; j < depths.artifacts.size(); ++j) {
                            if (j == i) {
                                continue;
                            }
                            const artifacts::DepthArtifact& other = depths.artifacts[j];
                            const arcmesh::ProjectedPoint pp =
                                arcmesh::project(other.camera, point.world);
                            if (!pp.valid || pp.depth <= 0.0 || pp.u < 0.0 ||
                                pp.u > other.camera.width - 1.0 || pp.v < 0.0 ||
                                pp.v > other.camera.height - 1.0) {
                                ++votesNone; // no observation: never votes
                                if (covisible) {
                                    records.push_back(
                                        {surface::ConsistencyVote::None, centres[j]});
                                }
                                if (geoIndependent) {
                                    geoRecords.push_back({surface::ConsistencyVote::None,
                                                          centres[j], focals[j]});
                                }
                                continue;
                            }
                            // bilinear camera-z over the valid entries of the other map
                            const std::uint32_t ow = other.camera.width,
                                               oh = other.camera.height;
                            const std::uint32_t x0 =
                                std::min(static_cast<std::uint32_t>(pp.u), ow - 1);
                            const std::uint32_t y0 =
                                std::min(static_cast<std::uint32_t>(pp.v), oh - 1);
                            const std::uint32_t x1 = std::min(x0 + 1, ow - 1);
                            const std::uint32_t y1 = std::min(y0 + 1, oh - 1);
                            const double fx = pp.u - x0, fy = pp.v - y0;
                            double sum = 0.0, wsum = 0.0, zmin = 0.0, zmax = 0.0;
                            bool first = true;
                            const std::uint32_t xs[2] = {x0, x1};
                            const std::uint32_t ys[2] = {y0, y1};
                            const double ws[2] = {1.0 - fx, fx};
                            const double hs[2] = {1.0 - fy, fy};
                            for (int a = 0; a < 2; ++a) {
                                for (int b = 0; b < 2; ++b) {
                                    const arcmesh::SweepPixel& np =
                                        other.pixels[ys[b] * ow + xs[a]];
                                    if (np.valid && np.depth > 0.0) {
                                        sum += ws[a] * hs[b] * np.depth;
                                        wsum += ws[a] * hs[b];
                                        if (first) {
                                            zmin = zmax = np.depth;
                                            first = false;
                                        } else {
                                            zmin = std::min(zmin, np.depth);
                                            zmax = std::max(zmax, np.depth);
                                        }
                                    }
                                }
                            }
                            if (wsum <= 0.0) {
                                ++votesNone; // no valid neighbor: never votes
                                if (covisible) {
                                    records.push_back(
                                        {surface::ConsistencyVote::None, centres[j]});
                                }
                                if (geoIndependent) {
                                    geoRecords.push_back({surface::ConsistencyVote::None,
                                                          centres[j], focals[j]});
                                }
                                continue;
                            }
                            // Discontinuity guard stays at the FIXED 2x-voxel tolerance,
                            // deliberately separate from the (possibly local) agreement
                            // tolerance: interpolating across a depth edge mixes near and
                            // far surfaces, so that sample abstains rather than votes.
                            if (zmax - zmin > tol) {
                                ++votesNone; // discontinuous neighbourhood abstains
                                if (covisible) {
                                    records.push_back(
                                        {surface::ConsistencyVote::None, centres[j]});
                                }
                                if (geoIndependent) {
                                    geoRecords.push_back({surface::ConsistencyVote::None,
                                                          centres[j], focals[j]});
                                }
                                continue;
                            }
                            // Agreement tolerance: fixed 2x voxel (v2) or, experimentally,
                            // the local inverse-depth plane spacing at the candidate's
                            // camera-z in the NEIGHBOR view, using the NEIGHBOR's own depth
                            // range (its map is the quantized one). 1st-order hypothesis.
                            const double agreeTol =
                                localTol ? surface::consistencyLocalPlaneTol(
                                               pp.depth, other.minDepth, other.maxDepth,
                                               options.planes, tol)
                                         : tol;
                            const surface::ConsistencyVote vote =
                                surface::classifyConsistencyVote(pp.depth, sum / wsum, agreeTol);
                            if (covisible) {
                                records.push_back({vote, centres[j]});
                            }
                            if (geoIndependent) {
                                geoRecords.push_back({vote, centres[j], focals[j]});
                            }
                            switch (vote) {
                                case surface::ConsistencyVote::Agreement:
                                    ++agree;
                                    ++votesAgree;
                                    break;
                                case surface::ConsistencyVote::Occluded:
                                    ++votesOccluded; // possible occlusion: never votes
                                    break;
                                case surface::ConsistencyVote::Mismatch:
                                    ++mismatch;
                                    ++votesMismatch;
                                    break;
                                default:
                                    ++votesNone;
                                    break;
                            }
                        }
                        // visible mismatches are the only contradictions; occluded and
                        // unobserved views abstain
                        bool keep = agree >= options.consistency && agree > mismatch;
                        if (covisible) {
                            // The seam recomputes legacyKeep from the same recorded
                            // per-view votes; its keep is legacy OR a vetoed,
                            // denominator-aware distinct-centre admission.
                            const surface::ConsistencyDecision decision =
                                surface::decideConsistencyVotes(records, centres[i], tol,
                                                                options.consistency);
                            keep = decision.keep;
                            viewCandAgreeCentres += decision.agreeCentres;
                            viewCandMismatchCentres += decision.mismatchCentres;
                            if (decision.admittedByCandidate) {
                                ++viewCandAdmitted;
                            } else if (!decision.legacyKeep) {
                                if (decision.reason ==
                                        surface::ConsistencyDecisionReason::RejectNoSupport) {
                                    ++viewCandNoSupport;
                                } else {
                                    ++viewCandVeto; // mismatch veto / per-view mismatch
                                }
                            }
                        }
                        if (geoIndependent) {
                            // The W34 seam recomputes legacyKeep from the same
                            // recorded per-view votes; its keep is legacy OR a
                            // triangulation-conditioned, vetoed admission. The
                            // candidate point is the unprojected world point of
                            // this pixel (native solved geometry only).
                            const surface::GeometricConsistencyDecision decision =
                                surface::decideGeometricConsistencyVotes(
                                    geoRecords, centres[i], point.world, tol,
                                    plan.voxelSize, options.consistency);
                            keep = decision.keep;
                            viewGeoConditionedCentres += decision.conditionedCentres;
                            geoAgreeCentres += decision.agreeCentres;
                            geoMismatchCentres += decision.mismatchCentres;
                            geoBestRatio = std::min(geoBestRatio, decision.bestRatio);
                            if (decision.admittedByCandidate) {
                                ++viewGeoAdmitted;
                            } else if (!decision.legacyKeep) {
                                using GeoReason = surface::GeometricConsistencyDecisionReason;
                                if (decision.reason == GeoReason::RejectNoSupport) {
                                    ++viewGeoNoSupport;
                                } else if (decision.reason == GeoReason::RejectNotConditioned) {
                                    ++viewGeoNotConditioned;
                                } else {
                                    ++viewGeoVeto; // mismatch veto / per-view mismatch
                                }
                            }
                        }
                        // soft mode: the depth stays valid; the pixel's fusion weight is the
                        // agreement fraction of the decisive votes (occluded/no-observation
                        // abstain, so they never inflate it), 0 when nothing decisive voted
                        // (or the opt-in --consistency-soft-abstain-weight W when set)
                        const float weight =
                            (agree + mismatch) > 0
                                ? static_cast<float>(agree) / static_cast<float>(agree + mismatch)
                                : (options.consistencySoftAbstainWeight >= 0.0
                                       ? static_cast<float>(options.consistencySoftAbstainWeight)
                                       : 0.0f);
                        if (soft) {
                            conf[y * w + x] = weight;
                            weightSum += weight;
                            if (weight <= 0.0f) {
                                ++weightZero;
                            }
                        }
                        if (keep) {
                            ++viewKept;
                        } else if (!soft) {
                            pixel.valid = false;
                            pixel.depth = 0.0;
                            if (agree >= options.consistency) {
                                ++viewRejMismatch;
                            } else {
                                ++viewRejSupport;
                            }
                        } else if (agree >= options.consistency) {
                            ++viewRejMismatch; // counted for the record; weight already set
                        } else {
                            ++viewRejSupport;
                        }
                    }
                }
                kept += viewKept;
                rejSupport += viewRejSupport;
                rejMismatch += viewRejMismatch;
                rejInvalid += viewRejInvalid;
                validBefore += viewValid;
                candAdmitted += viewCandAdmitted;
                candVeto += viewCandVeto;
                candNoSupport += viewCandNoSupport;
                candAgreeCentres += viewCandAgreeCentres;
                candMismatchCentres += viewCandMismatchCentres;
                geoAdmitted += viewGeoAdmitted;
                geoVeto += viewGeoVeto;
                geoNoSupport += viewGeoNoSupport;
                geoNotConditioned += viewGeoNotConditioned;
                geoConditionedCentres += viewGeoConditionedCentres;
                peak += filtered.size() * sizeof(arcmesh::SweepPixel);
                if (soft) {
                    peak += conf.size() * sizeof(float);
                    const std::filesystem::path confPath =
                        context.runDirectory / consistentConfidencePath(raw.viewId);
                    std::ofstream out(confPath, std::ios::binary);
                    out.write(reinterpret_cast<const char*>(conf.data()),
                              static_cast<std::streamsize>(conf.size() * sizeof(float)));
                    if (!out) {
                        return failure("could not write the consistency weight file " +
                                           confPath.string(),
                                       "check free space and permissions on the run directory, "
                                       "then run again with --resume");
                    }
                }
                artifacts::DepthArtifact out = raw;
                out.pixels = std::move(filtered);
                artifacts::writeDepth(context.runDirectory / consistentDepthArtifactPath(raw.viewId),
                                     out);
                if (i) {
                    doc << ",";
                }
                doc << "{\"view\":" << raw.viewId << ",\"valid_before\":" << viewValid
                    << ",\"kept\":" << viewKept << ",\"rejected_insufficient_agree\":"
                    << viewRejSupport << ",\"rejected_visible_mismatch\":" << viewRejMismatch
                    << ",\"rejected_unproject_invalid\":" << viewRejInvalid;
                if (covisible) {
                    doc << ",\"candidate_admitted\":" << viewCandAdmitted
                        << ",\"candidate_rejected_mismatch_veto\":" << viewCandVeto
                        << ",\"candidate_rejected_no_support\":" << viewCandNoSupport
                        << ",\"candidate_agree_centres\":" << viewCandAgreeCentres
                        << ",\"candidate_mismatch_centres\":" << viewCandMismatchCentres;
                }
                if (geoIndependent) {
                    doc << ",\"geo_admitted\":" << viewGeoAdmitted
                        << ",\"geo_rejected_mismatch_veto\":" << viewGeoVeto
                        << ",\"geo_rejected_no_support\":" << viewGeoNoSupport
                        << ",\"geo_rejected_not_conditioned\":" << viewGeoNotConditioned
                        << ",\"geo_conditioned_centres\":" << viewGeoConditionedCentres;
                }
                doc << "}";
            }
            doc << "],\"votes\":{\"agreement\":" << votesAgree
                << ",\"possible_occlusion\":" << votesOccluded
                << ",\"visible_mismatch\":" << votesMismatch << ",\"no_observation\":" << votesNone
                << "},\"totals\":{\"valid_before\":" << validBefore << ",\"kept\":" << kept
                << ",\"rejected_insufficient_agree\":" << rejSupport
                << ",\"rejected_visible_mismatch\":" << rejMismatch
                << ",\"rejected_unproject_invalid\":" << rejInvalid;
            if (covisible) {
                doc << ",\"candidate_admitted\":" << candAdmitted
                    << ",\"candidate_rejected_mismatch_veto\":" << candVeto
                    << ",\"candidate_rejected_no_support\":" << candNoSupport
                    << ",\"candidate_agree_centres\":" << candAgreeCentres
                    << ",\"candidate_mismatch_centres\":" << candMismatchCentres
                    << ",\"candidate_legacy_kept\":" << (kept - candAdmitted);
            }
            if (geoIndependent) {
                doc << ",\"geo_admitted\":" << geoAdmitted
                    << ",\"geo_rejected_mismatch_veto\":" << geoVeto
                    << ",\"geo_rejected_no_support\":" << geoNoSupport
                    << ",\"geo_rejected_not_conditioned\":" << geoNotConditioned
                    << ",\"geo_conditioned_centres\":" << geoConditionedCentres
                    << ",\"geo_agree_centres\":" << geoAgreeCentres
                    << ",\"geo_mismatch_centres\":" << geoMismatchCentres
                    << ",\"geo_legacy_kept\":" << (kept - geoAdmitted)
                    << ",\"geo_best_ratio\":" << (std::isfinite(geoBestRatio) ? geoBestRatio : -1.0);
            }
            if (soft) {
                doc << ",\"weight_mean\":" << (validBefore > 0 ? weightSum / validBefore : 0.0)
                    << ",\"weight_zero\":" << weightZero;
            }
            doc << ",\"seconds\":" << secondsSince(start) << "}}";
            writeTextFile(context.runDirectory / "consistency.json", doc.str());
            std::ostringstream detail;
            detail << std::setprecision(9) << "tolerance " << tol << " (2x voxel " << plan.voxelSize
                   << "), min agree " << options.consistency << ", mode " << (soft ? "soft" : "hard")
                   << ": " << kept << " of " << validBefore
                   << " valid pixels would pass the hard rule (" << rejSupport << " insufficient agree, "
                   << rejMismatch << " visible mismatch, " << rejInvalid << " unproject-invalid";
            if (soft) {
                detail << "; soft weights: mean " << (validBefore > 0 ? weightSum / validBefore : 0.0)
                       << ", zero-weight " << weightZero;
            }
            detail << "; votes agree " << votesAgree << ", occluded " << votesOccluded
                   << ", mismatch " << votesMismatch << ", none " << votesNone;
            if (covisible) {
                detail << "; covisible-v1 admitted " << candAdmitted << " (legacy kept "
                       << (kept - candAdmitted) << ", veto " << candVeto << ", no support "
                       << candNoSupport << ")";
            }
            if (geoIndependent) {
                detail << "; geo-independent-v1 admitted " << geoAdmitted << " (legacy kept "
                       << (kept - geoAdmitted) << ", veto " << geoVeto << ", no support "
                       << geoNoSupport << ", not conditioned " << geoNotConditioned << ")";
            }
            detail << ")";
            return success(context, peak, detail.str());
        };
        stages.push_back(std::move(stage));
        fuseDependencies.push_back("consistency");
    }

    // fuse: every depth map into one sparse field, in one place, so the voxel size used is the
    // size recorded.
    //
    // The size itself is a decision this stage has to explain, not just apply: the two-pixel
    // rule follows the depth range, so on fine views it can ask for a field larger than memory.
    // `planVoxelSize` measures the derived size against a block ceiling, coarsens it when it
    // does not fit, and hands back the warning that ends up in the record and in --json. The
    // ceiling is part of the fingerprint because it changes the field: raising it must re-fuse
    // rather than resume a field built under the old limit.
    {
        Stage stage;
        stage.name = "fuse";
        stage.dependsOn = fuseDependencies;
        stage.artifacts = {"field.tsdf", "voxel.json"};
        if (options.depthRangeRobust) {
            stage.artifacts.push_back("depth-range.json");
        }
        // census-budget: the voxel census is capped by the run's memory
        // budget, which can change the derived/coarsened plan (and the
        // voxel.json record) without any other fingerprint input moving.
        stage.fingerprint = "fuse:" + facts.digest + ";" + geometryConfig +
                            ";ceiling=" + std::to_string(surface::defaultBlockCeiling) +
                            ";census-budget=" + std::to_string(options.budgetBytes) +
                            (options.consistencySoft ? ";conf=agreement-fraction" : "") +
                            (options.exactConsensus ? ";exact_feed_weight=agree-fraction-v1" : "") +
                            deviceTag(options);
        stage.body = [&options, &facts, &voxelPlan, gpu](StageContext& context) {
            const auto start = std::chrono::steady_clock::now();
            // Non-const: the exact-feed confidence wiring below attaches per-pixel
            // fusion weights to the maps before the census and the fusion read them.
            DepthSet depths = readDepthSet(context.runDirectory, facts,
                                           options.consistency > 0, options.refine > 0,
                                           options.consistencySoft, options.refine2 > 0,
                                           options.exactConsensus);
            if (options.exactConsensus && !options.consistencySoft) {
                // The exact feed reports per-pixel agreeing-view support; weight fusion by
                // that fraction so the field follows the multi-view-agreeing surface instead
                // of integrating single-view outlier planes at full weight. Soft-consistency
                // runs keep their own agreement-fraction weights (its fingerprint token).
                arcmesh::app::applyExactSupportConfidence(
                    depths.maps, depths.confidenceStorage,
                    static_cast<std::size_t>(facts.views.size()));
            }
            if (options.depthRangeRobust && facts.rangePlan.has_value()) {
                // Written before fusion so the range decision survives a later
                // extract/fuse failure (the W29 failure left no such record).
                writeTextFile(context.runDirectory / "depth-range.json",
                              sparseRangeDocument(*facts.rangePlan));
            }
            std::size_t validPixels = 0;
            for (const surface::DepthMap& map : depths.maps) {
                for (std::size_t i = 0; i < map.pixels; ++i) {
                    if (map.depth[i].valid) {
                        ++validPixels;
                    }
                }
            }
            if (validPixels == 0) {
                // Every depth map is empty (e.g. an over-strict --consistency kept nothing):
                // there is no surface to fuse. Fail cleanly and drop any stale field so a
                // resume cannot mistake an earlier field for this run's output.
                std::error_code ignored;
                std::filesystem::remove(context.runDirectory / "field.tsdf", ignored);
                std::filesystem::remove(context.runDirectory / "voxel.json", ignored);
                std::filesystem::remove(context.runDirectory / "mesh.ply", ignored);
                return failure("all depth maps are empty: no voxels can be integrated",
                               "the sweep kept no valid depths (check the depth-* records and the "
                               "--depth-min/--depth-max range), or the --consistency filter "
                               "rejected every pixel (lower --consistency or widen its tolerance); "
                               "no field or mesh was published for this run");
            }
            surface::VoxelPlan plan;
            try {
                // The planning census is the first allocation the fuse stage makes; it
                // has to obey the fusion working budget too, not just the fusion call below.
                plan = surface::planVoxelSize(depths.maps, depths.focal, depths.minDepth,
                                              depths.maxDepth, options.voxel,
                                              surface::defaultBlockCeiling, options.budgetBytes,
                                              exactVoxelFloor(options, depths.minDepth,
                                                              depths.maxDepth),
                                              options.voxelScale);
            } catch (const std::length_error& error) {
                return fusionBudgetRefusal(error);
            }
            if (options.depthRangeRobust) {
                plan.robustRange = true;
                plan.rangeMin = depths.minDepth;
                plan.rangeMax = depths.maxDepth;
            }
            const surface::DeviceBackend backend = options.device == "gpu"
                                                        ? surface::DeviceBackend::Gpu
                                                        : surface::DeviceBackend::Cpu;
            arcmesh::DeviceContext* gpuContext = nullptr;
            if (backend == surface::DeviceBackend::Gpu) {
                // Device discovery/creation failure must fail this stage closed via
                // StageOutcome, not escape the lambda (depth-1 defect, audit a083b760).
                try {
                    gpu->ensure();
                } catch (const std::exception& error) {
                    return failure(error.what(),
                                   "run 'arcmesh doctor' to check the selected Arc A770 on "
                                   "Level Zero, then run again with --resume (the CPU "
                                   "reference is not a silent fallback)");
                }
                gpuContext = &*gpu->context;
            }
            surface::FuseRun fused;
            try {
                fused = surface::fuseDepthMapsDevice(depths.maps, plan.voxelSize, backend,
                                                     gpuContext, gpu->deviceName,
                                                     options.budgetBytes);
            } catch (const arcmesh::GpuError& error) {
                return gpuRefusal(error);
            } catch (const std::length_error& error) {
                return fusionBudgetRefusal(error);
            } catch (const std::exception& error) {
                return failure(std::string("fusion failed: ") + error.what(),
                               "the depth maps could not be fused: check that they are not all "
                               "empty (sweep/consistency detail) and that --voxel and the depth "
                               "range are sane; no field or mesh was published for this run");
            }
            // Reached only when fusion returned (refusals return above).
            if (backend == surface::DeviceBackend::Gpu) {
                gpu->executedWork = true;
            }
            arcmesh::FusionResult field = std::move(fused.field);
            // The field is the exact answer for the block count at the size that was used, so the
            // record takes it from there instead of paying for a second measuring pass.
            voxelPlan = plan;
            voxelPlan->blocks = static_cast<std::uint64_t>(field.blocks.size());
            writeTextFile(context.runDirectory / "voxel.json", voxelDocument(*voxelPlan));
            artifacts::writeField(context.runDirectory / "field.tsdf", field);
            std::uint64_t bytes = fused.hostPeakBytes;
            if (bytes == 0) {
                for (const arcmesh::FusionBlock& block : field.blocks) {
                    bytes += block.voxels.size() * sizeof(arcmesh::FusionVoxel);
                }
            }
            std::ostringstream detail;
            detail << std::setprecision(9) << "voxel " << plan.voxelSize
                   << (plan.requested > 0.0 ? " requested" : " derived") << ", "
                   << field.blocks.size() << " blocks in the field (two-pixel " << plan.derived;
            if (plan.blocksAtDerived == 0 && options.budgetBytes != 0 && plan.requested > 0.0) {
                detail << ", derived count not measured under the fusion working budget";
            } else {
                detail << ", which would need " << plan.blocksAtDerived << " blocks";
            }
            detail << "; ceiling " << plan.ceiling
                   << (plan.coarsened ? ", coarsened to fit)" : ", not reached)")
                   << ", " << field.stats.totalVoxels << " voxels, "
                   << field.stats.integratedVoxels << " integrated, " << field.stats.surfaceVoxels
                   << " surface, " << field.stats.freeVoxels << " free, " << field.stats.seconds
                   << " s of fusion, " << depths.maps.size() << " views, backend "
                   << surface::deviceBackendName(fused.backend);
            if (fused.backend == surface::DeviceBackend::Gpu) {
                detail << " (" << fused.gpuDevice << ", device fusion " << fused.gpuSeconds
                       << " s, device peak " << fused.gpuPeakBytes << " bytes)";
                appendGpuTelemetry(detail, fused.gpuTelemetry);
            }
            if (options.budgetBytes != 0) {
                detail << ", accounted host peak " << fused.hostPeakBytes << " bytes (fusion working budget "
                       << options.budgetBytes << " bytes)";
            }
            detail << ", total " << secondsSince(start) << " s";
            return success(context, bytes, detail.str());
        };
        stages.push_back(std::move(stage));
    }

    // extract: the field to a triangle mesh.
    {
        Stage stage;
        stage.name = "extract";
        stage.dependsOn = {"fuse"};
        stage.artifacts = {"mesh.ply"};
        if (options.extractComponentSupport) {
            // The support record is part of what this stage claims to have produced.
            stage.artifacts.push_back("extract-support.json");
        }
        if (options.extractDebrisCleanup || options.extractKeepLargest) {
            // Debris cleanup / largest-component retention is a measured mesh edit; its
            // record travels with the mesh.
            stage.artifacts.push_back("extract-debris.json");
        }
        std::string minWeightTag;
        if (options.extractMinWeight >= 0.0) {
            // explicit opt-in: its own fingerprint tag, so a resume re-extracts instead of
            // reusing a mesh built under the default gate
            std::ostringstream tag;
            tag << ";min-weight=" << std::setprecision(9) << options.extractMinWeight;
            minWeightTag = tag.str();
        } else if (options.consistencySoft) {
            minWeightTag = ";min-weight=1";
        }
        std::string seedWeightTag;
        if (options.extractSeedWeight >= 0.0) {
            // opt-in confidence-seeded mode: its own fingerprint tag, so a resume re-extracts
            // instead of reusing a mesh built without the seeded mask
            std::ostringstream tag;
            tag << ";seed-weight=" << std::setprecision(9) << options.extractSeedWeight;
            seedWeightTag = tag.str();
        }
        std::string componentSupportTag;
        if (options.extractComponentSupport) {
            const double supportWeight =
                options.extractMinWeight >= 0.0
                    ? options.extractMinWeight
                    : (options.consistencySoft ? 1.0 : 0.0);
            std::ostringstream tag;
            tag << ";component-support=min-views2,min-weight=" << std::setprecision(9)
                << supportWeight;
            componentSupportTag = tag.str();
        }
        std::string debrisTag;
        if (options.extractDebrisCleanup) {
            debrisTag = ";debris-cleanup=debris-v1";
        }
        if (options.extractKeepLargest) {
            debrisTag += ";keep-largest=1";
        }
        stage.fingerprint = "extract:" + facts.digest + ";" + geometryConfig + minWeightTag +
                            seedWeightTag + componentSupportTag + debrisTag;
        stage.body = [&options, &facts, minWeightTag](StageContext& context) {
            const auto start = std::chrono::steady_clock::now();
            arcmesh::Mesh mesh;
            arcmesh::ComponentSupportStats supportStats;
            arcmesh::DebrisCleanupStats debrisStats;
            const double supportMinWeight =
                options.extractMinWeight >= 0.0
                    ? options.extractMinWeight
                    : (options.consistencySoft ? 1.0 : 0.0);
            std::size_t seedCount = 0;
            std::size_t grownCount = 0;
            std::size_t droppedCount = 0;
            try {
                arcmesh::FusionResult field =
                    artifacts::readField(context.runDirectory / "field.tsdf");
                arcmesh::MarchingCubesOptions mcOptions;
                if (options.extractMinWeight >= 0.0) {
                    // explicit opt-in gate (default off: the historical rule below applies)
                    mcOptions.minWeight = static_cast<float>(options.extractMinWeight);
                } else if (options.consistencySoft) {
                    // soft mode: a voxel needs accumulated weight >= 1 (at least one
                    // full-confidence view-equivalent) to carry a surface sample, so
                    // single-view stray integrations cannot extract
                    mcOptions.minWeight = 1.0f;
                }
                if (options.extractSeedWeight >= 0.0) {
                    // seed the mask at the requested weight, grow 26-connected through voxels
                    // that pass the gate, and clear the weight of everything outside the mask
                    // so only the grown region can extract (the gate itself still applies)
                    const SeededMaskStats maskStats = applySeededExtractionMask(
                        field, mcOptions.minWeight, static_cast<float>(options.extractSeedWeight));
                    seedCount = maskStats.seeds;
                    grownCount = maskStats.grown;
                    droppedCount = maskStats.dropped;
                }
                mesh = surface::extractSurface(field, mcOptions);
                if (options.extractComponentSupport) {
                    // Same depth artifacts the fuse stage consumed: the support test
                    // measures independent view evidence, not the face count.
                    const DepthSet depths =
                        readDepthSet(context.runDirectory, facts, options.consistency > 0,
                                     options.refine > 0, false, options.refine2 > 0,
                                     options.exactConsensus);
                    std::vector<arcmesh::FusionView> supportViews;
                    supportViews.reserve(depths.maps.size());
                    for (const surface::DepthMap& map : depths.maps) {
                        supportViews.push_back({map.camera, map.depth, map.confidence});
                    }
                    arcmesh::ComponentSupportOptions supportOptions;
                    supportOptions.minWeight = static_cast<float>(supportMinWeight);
                    supportOptions.minDepthViews = 2;
                    arcmesh::pruneUnsupportedComponents(field, mesh, supportViews, supportOptions,
                                                        &supportStats);
                }
                if (options.extractDebrisCleanup || options.extractKeepLargest) {
                    arcmesh::DebrisCleanupOptions debrisOptions;
                    debrisOptions.keepLargestOnly = options.extractKeepLargest;
                    arcmesh::pruneDebrisComponents(mesh, debrisOptions, &debrisStats);
                }
            } catch (const std::exception& error) {
                // A field with no extractable surface is an input/options outcome, not a
                // defect: fail the stage cleanly and drop any stale mesh.ply so a resume or
                // audit cannot mistake an earlier mesh for this run's output.
                std::error_code ignored;
                std::filesystem::remove(context.runDirectory / "mesh.ply", ignored);
                return failure(std::string("surface extraction failed: ") + error.what(),
                               "the fused field produced no surface: widen the depth range, check "
                               "that the sweep kept valid depths (sweep/consistency detail), or "
                               "coarsen --voxel; no mesh was published for this run");
            }
            if (mesh.triangles.empty()) {
                std::error_code ignored;
                std::filesystem::remove(context.runDirectory / "mesh.ply", ignored);
                return failure("marching cubes produced no triangles",
                               "the fused field produced no surface: widen the depth range, check "
                               "that the sweep kept valid depths (sweep/consistency detail), or "
                               "coarsen --voxel; no mesh was published for this run");
            }
            arcmesh::writePly(context.runDirectory / "mesh.ply", mesh);
            if (options.extractComponentSupport) {
                std::ostringstream support;
                support << std::setprecision(12);
                support << "{\"schema_version\":" << kRecordSchemaVersion
                        << ",\"stage\":\"extract-support\",\"policy\":{\"least_support_weight\":"
                        << supportMinWeight
                        << ",\"least_depth_views\":2,\"largest_component\":\"kept\","
                        << "\"rule\":\"largest area kept; other components kept when the "
                           "area-weighted median fusion weight or median independent depth "
                           "support meets the frozen floor\"}"
                        << ",\"components_before\":" << supportStats.componentsBefore
                        << ",\"components_after\":" << supportStats.componentsAfter
                        << ",\"removed_components\":" << supportStats.removedComponents
                        << ",\"removed_faces\":" << supportStats.removedFaces
                        << ",\"removed_vertices\":" << supportStats.removedVertices
                        << ",\"removed_area\":" << supportStats.removedArea
                        << ",\"retained_by_depth\":" << supportStats.retainedByDepth
                        << ",\"retained_by_weight\":" << supportStats.retainedByWeight
                        << ",\"largest_component_faces\":"
                        << supportStats.largestComponentFaces
                        << ",\"largest_component_face_fraction\":"
                        << supportStats.largestComponentFaceFraction
                        << ",\"components\":[";
                for (std::size_t index = 0; index < supportStats.components.size(); ++index) {
                    const arcmesh::ComponentSupportRecord& component =
                        supportStats.components[index];
                    if (index != 0) {
                        support << ',';
                    }
                    support << "{\"faces\":" << component.faces
                            << ",\"vertices\":" << component.vertices
                            << ",\"area\":" << component.area
                            << ",\"median_weight\":" << component.medianWeight
                            << ",\"median_depth_views\":" << component.medianDepthViews
                            << ",\"largest\":" << (component.largest ? "true" : "false")
                            << ",\"depth_supported\":"
                            << (component.depthSupported ? "true" : "false")
                            << ",\"weight_supported\":"
                            << (component.weightSupported ? "true" : "false")
                            << ",\"retained\":" << (component.retained ? "true" : "false")
                            << '}';
                }
                support << "]}";
                writeTextFile(context.runDirectory / "extract-support.json", support.str());
            }
            if (options.extractDebrisCleanup || options.extractKeepLargest) {
                std::ostringstream debris;
                debris << std::setprecision(12);
                debris << "{\"schema_version\":" << kRecordSchemaVersion
                       << ",\"stage\":\"extract-debris\",\"policy\":{\"max_faces\":64,"
                       << "\"max_area_fraction_of_largest\":0.01,"
                       << "\"keep_largest_only\":"
                       << (options.extractKeepLargest ? "true" : "false")
                       << ",\"largest_component\":\"kept\",\"rule\":\"a non-largest component "
                          "is removed only when it has fewer than 64 faces AND less than 1% of "
                          "the largest component's surface area"
                       << (options.extractKeepLargest
                               ? "; with keep_largest_only every non-largest component is removed"
                               : "")
                       << "; removed geometry is debris, not inferred fill\"}"
                       << ",\"components_before\":" << debrisStats.componentsBefore
                       << ",\"components_after\":" << debrisStats.componentsAfter
                       << ",\"removed_components\":" << debrisStats.removedComponents
                       << ",\"removed_faces\":" << debrisStats.removedFaces
                       << ",\"removed_vertices\":" << debrisStats.removedVertices
                       << ",\"removed_area\":" << debrisStats.removedArea
                       << ",\"largest_area\":" << debrisStats.largestArea
                       << ",\"total_area\":" << debrisStats.totalArea
                       << ",\"components\":[";
                for (std::size_t index = 0; index < debrisStats.components.size(); ++index) {
                    const arcmesh::DebrisComponentRecord& component =
                        debrisStats.components[index];
                    if (index != 0) {
                        debris << ',';
                    }
                    debris << "{\"faces\":" << component.faces
                           << ",\"vertices\":" << component.vertices
                           << ",\"area\":" << component.area
                           << ",\"largest\":" << (component.largest ? "true" : "false")
                           << ",\"removed\":" << (component.removed ? "true" : "false")
                           << '}';
                }
                debris << "]}";
                writeTextFile(context.runDirectory / "extract-debris.json", debris.str());
            }
            std::ostringstream detail;
            detail << std::setprecision(9) << mesh.vertices.size() << " vertices, "
                   << mesh.triangles.size() << " triangles, min-weight "
                   << (options.extractMinWeight >= 0.0
                           ? options.extractMinWeight
                           : (options.consistencySoft ? 1.0 : 0.0));
            if (options.extractSeedWeight >= 0.0) {
                detail << ", seed-weight " << options.extractSeedWeight << " (" << seedCount
                       << " seeds, " << grownCount << " grown voxels, " << droppedCount
                       << " dropped)";
            }
            if (options.extractComponentSupport) {
                detail << ", component support: " << supportStats.componentsBefore
                       << " before, " << supportStats.componentsAfter << " retained, "
                       << supportStats.removedComponents << " removed ("
                       << supportStats.removedFaces << " faces, "
                       << supportStats.removedArea << " area; depth-supported "
                       << supportStats.retainedByDepth << ", weight-supported "
                       << supportStats.retainedByWeight << ')';
            }
            if (options.extractDebrisCleanup || options.extractKeepLargest) {
                detail << ", debris cleanup"
                       << (options.extractKeepLargest ? " (keep-largest)" : "")
                       << ": " << debrisStats.componentsBefore << " before, "
                       << debrisStats.componentsAfter << " retained, "
                       << debrisStats.removedComponents << " removed ("
                       << debrisStats.removedFaces << " faces, " << debrisStats.removedArea
                       << " area)";
            }
            detail << ", " << mesh.stats.cellsExtracted
                   << " cells extracted of " << mesh.stats.cellsVisited << ", "
                   << mesh.stats.cellsUnsupported << " unsupported, "
                   << mesh.stats.ambiguousFaces << " ambiguous faces resolved, "
                   << mesh.stats.seconds << " s of extraction";
            detail << ", total " << secondsSince(start) << " s";
            return success(context, mesh.vertices.size() * sizeof(arcmesh::MeshVertex) +
                               mesh.triangles.size() * sizeof(mesh.triangles.front()),
                           detail.str());
        };
        stages.push_back(std::move(stage));
    }

    } // non-adopt geometry section: no depth/refine/fuse/extract stages exist in adopt mode

    // atlas: charts and packing. The density is measured on the depth maps this run already
    // produced, so this stage does not decode the images again.
    //
    // This is deliberately not what `texture` measures. That command runs no sweep, so the only
    // depth it ever holds is the one it renders from its frozen mesh, and it derives density
    // from that. Here the sweep depth maps came first and are the evidence the mesh was built
    // from, so they are what the density is measured on - and reading them keeps a checkpointed
    // run from decoding every image a second time. Same unit, same median rule, different depth.
    // Neither number estimates the other, so the same mesh may legitimately get a different
    // derived density from the two commands, and a `texture` atlas and a `reconstruct` atlas of
    // that mesh are allowed to differ because of it.
    std::vector<std::string> atlasDependencies;
    if (adopt != nullptr) {
        // An adopt run holds no depth maps: the density is the mandatory explicit
        // --texels-per-unit, never derived from source depth.
        atlasDependencies = {"adopt-geometry"};
    } else {
        atlasDependencies = depthStages;
        if (!options.geometryOnly) {
            atlasDependencies.push_back("extract");
        }
    }
    // atlas/bake/export are declared only when the run asks for the textured product;
    // --geometry-only stops after the audited mesh and leaves their artifacts alone.
    if (!options.geometryOnly) {
        Stage stage;
        stage.name = "atlas";
        stage.dependsOn = atlasDependencies;
        stage.artifacts = {"atlas.json"};
        // record=v2 marks atlas records that serialize doubles at max_digits10; a run whose
        // atlas.json was written by an older 12-digit record re-runs this stage (the old file
        // is replaced atomically, never deleted by a check) instead of failing the bake on a
        // digest that could never match.
        // overlap=positive-area-rejected-v1: charting now rejects/merges
        // around positive-area within-chart UV overlap (exact pair test in
        // refineCharts/mergeSmallCharts/validateAtlas), so layouts change
        // for the same mesh. Records written before the detector carry no
        // token and rerun here (bake/export follow by dependency).
        stage.fingerprint = "atlas:" + facts.digest + ";" + atlasConfig + ";record=v2;overlap=" +
                            kAtlasOverlapRevision;
        if (options.albedoRecovery) {
            stage.fingerprint += ";albedo=albedo-recovery-v2";
        }
        stage.body = [&options, &facts, atlasCache](StageContext& context) {
            const auto start = std::chrono::steady_clock::now();
            const arcmesh::Mesh mesh = arcmesh::readPly(context.runDirectory / "mesh.ply").mesh;
            surface::AtlasRequest request;
            request.atlas = options.atlas;
            request.gutter = options.gutter;
            request.texelsPerUnit = options.texelsPerUnit;
            if (options.texelsPerUnit <= 0.0) {
                const DepthSet depths = readDepthSet(context.runDirectory, facts,
                                                     options.consistency > 0,
                                                     options.refine > 0, false,
                                                     options.refine2 > 0,
                                                     options.exactConsensus);
                request.derivedTexelsPerUnit =
                    surface::derivedTexelsPerUnit(depths.maps, request.densitySamples);
                // Opt-in albedo recovery bakes from full-resolution originals: match
                // the atlas density to the source resolution instead of the half-res
                // dense working grid so fine texture survives. Default path is unchanged.
                if (options.albedoRecovery) {
                    request.derivedTexelsPerUnit *= 2.0;
                }
            }
            const surface::AtlasResult atlas = surface::buildAtlasForMesh(mesh, request);
            writeTextFile(context.runDirectory / "atlas.json", atlasDocument(request, atlas, mesh));
            std::ostringstream detail;
            detail << std::setprecision(9) << atlas.layout.width << 'x' << atlas.layout.height
                   << ", " << atlas.layout.charts.size() << " charts, density "
                   << atlas.layout.texelsPerUnit << " texels per unit ("
                   << (atlas.densityDerived ? "derived from " : "given as ")
                   << atlas.wantedTexelsPerUnit << "), coverage " << atlas.layout.coverage
                   << ", distortion max " << atlas.layout.maxDistortion << " mean "
                   << atlas.layout.meanDistortion << ", digest "
                   << artifacts::hex64(artifacts::layoutDigest(atlas.layout)) << ", "
                   << atlas.seconds << " s of charting, total " << secondsSince(start) << " s";
            const std::size_t atlasPeak = atlas.layout.vertices.size() * sizeof(arcmesh::AtlasVertex);
            // Populate the per-invocation cache only after the v2 record is durably written
            // and reads back; the layout is moved (one copy total for the whole invocation).
            // The key is the parsed mesh's content plus the exact record bytes, so a later
            // stage reuses this layout only for the same rebuild inputs.
            std::string recordSha256;
            (void)readAtlasRecord(context.runDirectory / "atlas.json", recordSha256);
            atlasCache->populated = true;
            atlasCache->meshDigest = artifacts::meshDigest(mesh);
            atlasCache->recordSha256 = std::move(recordSha256);
            atlasCache->layout = std::move(atlas.layout);
            return success(context, atlasPeak, detail.str());
        };
        stages.push_back(std::move(stage));
    }

    // bake: colour, from every selected view. No view is held out: every view also contributed
    // depth, so holding one out here would say nothing the `texture` command's held-out
    // comparison does not already say.
    if (!options.geometryOnly) {
        Stage stage;
        stage.name = "bake";
        stage.dependsOn = {"atlas"};
        stage.artifacts = {"texture.amtex", "texture.json"};
        if (options.albedoRecovery) {
            stage.artifacts.push_back("photometric-fit.json");
        }
        // pixelcentre=v2: the bake's mesh-depth maps (View::finalise) and the
        // held-out metrics in texture.json are rasterised, so the integer
        // pixel-centre rasteriser must invalidate a cached bake. The atlas
        // fingerprint above is unchanged: the layout is raster-independent.
        // evaluator=zero-blend-geometric-v1: evaluateTexture's locateSurface
        // now applies the bake's exact-zero-blend geometric-normal fallback,
        // so texture.json metrics (a bake artifact) change for the same
        // texture. Records written before the parity fix carry no token.
        stage.fingerprint = "bake:" + facts.digest + ";" + atlasConfig + ";scale=" +
                            std::to_string(options.scale) + ";pixelcentre=v2;evaluator=" +
                            kBakeEvaluatorRevision;
        if (!options.bakeImages.empty()) {
            stage.fingerprint += ";bake_images=" + facts.bakeImagesDigest;
        }
        if (options.albedoRecovery) {
            stage.fingerprint += ";albedo=albedo-recovery-v2";
        }
        stage.body = [&options, &facts, atlasCache](StageContext& context) {
            const auto start = std::chrono::steady_clock::now();
            const arcmesh::Mesh mesh = arcmesh::readPly(context.runDirectory / "mesh.ply").mesh;
            AtlasRecord record;
            const arcmesh::AtlasLayout& layout =
                atlasLayoutForStage(context.runDirectory, atlasCache, mesh, record);
            std::vector<std::uint64_t> ids;
            for (const ViewFacts& view : facts.views) {
                ids.push_back(view.id);
            }
            const arcmesh::ColmapModel bakeModel = arcmesh::loadColmapTextModel(options.model);
            std::vector<surface::View> views;
            if (options.bakeImages.empty()) {
                views = loadViews(bakeModel, options.images, ids, options.scale);
            } else {
                views.reserve(ids.size());
                for (std::size_t index = 0; index < ids.size(); ++index) {
                    const auto imageIt = bakeModel.images.find(ids[index]);
                    if (imageIt == bakeModel.images.end()) {
                        return failure("the model has no image with id " +
                                           std::to_string(ids[index]),
                                       "the model changed under the run: check --model");
                    }
                    arcmesh::ColmapImage image = imageIt->second;
                    image.name = facts.bakeImageNames[index];
                    // Opt-in albedo recovery bakes from the full-resolution original
                    // captures so fine albedo detail is not lost to the dense working
                    // resolution; the dense stages above remain at --scale.
                    const double bakeLoadScale = options.albedoRecovery ? 1.0 : options.scale;
                    views.push_back(surface::loadView(bakeModel, image, options.bakeImages,
                                                      bakeLoadScale));
                }
            }
            if (options.albedoRecovery) {
                const arcmesh::app::PhotometricBakeReport photometric =
                    arcmesh::app::applyPhotometricAlbedoRecovery(mesh, views);
                writeTextFile(context.runDirectory / "photometric-fit.json",
                              photometric.toJson());
            }
            std::uint64_t pyramidBytes = 0;
            for (surface::View& view : views) {
                view.finalise(mesh);
                pyramidBytes += view.pyramidBytes +
                                view.depthMap.size() * sizeof(arcmesh::SweepPixel);
            }
            surface::BakeRequest bakeRequest;
            bakeRequest.gutter = options.gutter;
            bakeRequest.firstView = 0;
            if (options.albedoRecovery) {
                bakeRequest.maxViewsPerTexel = 2;
            }
            const surface::BakeResult bake = surface::bakeAtlas(mesh, layout, views, bakeRequest);
            const surface::EvaluationRequest evaluationRequest;
            const surface::Evaluation evaluation = surface::evaluateAtlas(
                mesh, layout, bake.texture, bake.sources, evaluationRequest);
            artifacts::writeTexture(context.runDirectory / "texture.amtex", bake.texture);

            std::ostringstream out;
            out << std::setprecision(12);
            out << "{\"schema_version\":" << kRecordSchemaVersion
                << ",\"stage\":\"bake\",\"atlas_digest\":";
            arcmesh::app::writeJsonText(out, artifacts::hex64(artifacts::layoutDigest(layout)));
            out << ",\"texture\":{\"width\":" << bake.texture.width
                << ",\"height\":" << bake.texture.height << ",\"atlas_wanted_texels_per_unit\":"
                << record.wantedTexelsPerUnit << "},\"bake\":{\"texels\":" << bake.stats.texels
                << ",\"valid_texels\":" << bake.stats.validTexels
                << ",\"gutter_texels\":" << bake.stats.gutterTexels
                << ",\"no_view_texels\":" << bake.stats.noViewTexels
                << ",\"rejected_frustum\":" << bake.stats.rejectedFrustum
                << ",\"rejected_backface\":" << bake.stats.rejectedBackface
                << ",\"rejected_occluded\":" << bake.stats.rejectedOccluded
                << ",\"rejected_disagreement\":" << bake.stats.rejectedDisagreement
                << ",\"mean_sample_count\":" << bake.stats.meanSampleCount
                << ",\"mean_texel_footprint\":" << bake.stats.meanTexelFootprint
                << ",\"seam_colour_error\":" << bake.stats.seamColourError
                << ",\"seam_colour_error_before\":" << bake.stats.seamColourErrorBefore
                << "},\"metrics\":{\"coverage\":"
                << evaluation.metrics.coverage << ",\"triangle_coverage_fraction\":"
                << evaluation.metrics.coverageFractionOfTexelsInsideTriangles
                << ",\"rect_fill_fraction\":" << evaluation.metrics.rectFillFraction
                << ",\"observed_texels\":" << evaluation.metrics.observedTexels
                << ",\"triangle_texels\":" << evaluation.metrics.triangleTexels
                << ",\"mean_sample_count\":" << evaluation.metrics.meanSampleCount
                << ",\"mean_texel_footprint\":" << evaluation.metrics.meanTexelFootprint
                << ",\"chart_distortion_max\":" << evaluation.metrics.chartDistortionMax
                << ",\"chart_distortion_mean\":" << evaluation.metrics.chartDistortionMean
                << ",\"seam_samples\":" << evaluation.metrics.seamSamples
                << ",\"seam_error_mean\":" << evaluation.metrics.seamErrorMean
                << ",\"seam_error_p95\":" << evaluation.metrics.seamErrorP95
                << ",\"seam_error_max\":" << evaluation.metrics.seamErrorMax
                << ",\"leaked_texels\":" << evaluation.metrics.leakedTexels
                << ",\"leakage_fraction\":" << evaluation.metrics.leakageFraction
                << ",\"sharpness_ratio\":" << evaluation.metrics.sharpnessRatio
                << ",\"sharpness_pairs\":" << evaluation.metrics.sharpnessPairs
                << "},\"views\":{\"count\":"
                << views.size() << ",\"visibility_stride\":" << evaluation.visibilityStride
                << "}}";
            writeTextFile(context.runDirectory / "texture.json", out.str());

            std::ostringstream detail;
            detail << std::setprecision(9) << bake.texture.width << 'x' << bake.texture.height
                   << " texels, " << bake.stats.validTexels << " observed, "
                   << bake.stats.gutterTexels << " gutter, " << bake.stats.noViewTexels
                   << " with no view, triangle coverage "
                   << evaluation.metrics.coverageFractionOfTexelsInsideTriangles
                   << ", seam error " << evaluation.metrics.seamErrorMean << " over "
                   << evaluation.metrics.seamSamples << " pairs, leakage "
                   << evaluation.metrics.leakedTexels << ", sharpness "
                   << evaluation.metrics.sharpnessRatio << ", total " << secondsSince(start)
                   << " s";
            return success(context, pyramidBytes + bake.texture.rgb.size() * sizeof(float), detail.str());
        };
        stages.push_back(std::move(stage));
    }

    // export: the GLB.
    if (!options.geometryOnly) {
        Stage stage;
        stage.name = "export";
        stage.dependsOn = {"bake"};
        // model.glb + export.json are the published pair (declared artifacts, hash-checked
        // by the preflight verifyExportPair). The last attempt, refusal included, is the
        // export_attempt.json sidecar, deliberately not declared here - like
        // export_invalidated.json it is a record about the stage, not an output a resume
        // must find on disk.
        stage.artifacts = {"model.glb", "export.json"};
        // The policy is part of the fingerprint, so switching --export-policy on a
        // resumed run redoes exactly this stage and nothing upstream of it. The v3
        // revision invalidates every export recorded by an older validation code, so a
        // stale cached GLB is re-made instead of trusted. pixelcentre=v2 likewise
        // invalidates GLBs baked from a half-pixel-centre texture; the ;v3 token is
        // retained because verifyExportPair and export_revision:3 key on it.
        // indexwidth=v2 likewise invalidates GLBs written under the old capacity
        // rule (vertexCount <= 65536), which could emit the reserved UINT16 index
        // 65535 or force UINT32 for trailing unused vertices; it is export-only, so
        // upstream stages (including bake, still ;pixelcentre=v2) keep their
        // fingerprints and a resume redoes exactly this stage.
        // normalrepair=v1 likewise invalidates GLBs written before the localized
        // packed-normal split at the export seam; it is export-only and keeps the
        // W94 ;v3;pixelcentre=v2;indexwidth=v2 tokens (and bake) unchanged.
        stage.fingerprint = "export:" + facts.digest + ";" + atlasConfig + ";gutter=" +
                                    std::to_string(options.gutter) + ";policy=" +
                                    options.exportPolicy +
                                    ";v3;pixelcentre=v2;indexwidth=v2;normalrepair=v1";
        stage.body = [&facts, &options, atlasCache](StageContext& context) {
            const arcmesh::Mesh mesh = arcmesh::readPly(context.runDirectory / "mesh.ply").mesh;
            AtlasRecord record;
            const arcmesh::AtlasLayout& layout =
                atlasLayoutForStage(context.runDirectory, atlasCache, mesh, record);
            const arcmesh::Texture texture =
                artifacts::readTexture(context.runDirectory / "texture.amtex");
            surface::GlbRequest request;
            // Written to a temp name and renamed into place, so an interrupted export
            // never leaves a partial model.glb that a resume could mistake for output.
            request.output = context.runDirectory / "model.glb.tmp";
            // Nothing here is metric: a COLMAP model without a calibration is unitless, so the
            // export must not claim metres.
            request.metricScale = false;
            request.exportPolicy = options.exportPolicy;
            for (const ViewFacts& view : facts.views) {
                request.textureSourceIds.push_back(view.id);
            }
            surface::ExportResult exported;
            try {
                exported = surface::exportGlbChecked(mesh, layout, texture, request);
            } catch (const std::exception& error) {
                // A hard export error (unreadable inputs) is an actionable failure; no
                // GLB is written and the attempt record carries the reason.
                exported.ok = false;
                exported.policy = options.exportPolicy;
                exported.refusal = error.what();
            }
            if (!exported.ok) {
                // A refused watertight fill is an actionable failure, never a published
                // watertight-looking GLB: model.glb keeps the previous policy's bytes and
                // export.json keeps the last PUBLISHED SUCCESS pair intact, so the pair on
                // disk stays verifiable. The refusal itself is recorded in the separate
                // attempt sidecar export_attempt.json, written atomically, so it stays
                // readable as the last attempt without being mistaken for a published
                // result and an interrupted write leaves no partial record.
                std::ostringstream failOut;
                failOut << std::setprecision(12)
                        << "{\"schema_version\":" << kRecordSchemaVersion
                        << ",\"export_revision\":3"
                        << ",\"stage\":\"export\",\"policy\":\"" << exported.policy
                        << "\",\"ok\":false,\"refusal\":";
                arcmesh::app::writeJsonText(failOut, exported.refusal);
                failOut << ",\"orientation\":{\"flipped_faces\":"
                        << exported.orientation.flippedFaces
                        << ",\"misoriented_edges_before\":"
                        << exported.orientation.misorientedEdgesBefore
                        << ",\"misoriented_edges_after\":"
                        << exported.orientation.misorientedEdgesAfter
                        << ",\"non_manifold_edges\":" << exported.orientation.nonManifoldEdges
                        << ",\"components\":" << exported.orientation.components << "}}";
                writeExportAttemptRecord(context.runDirectory, failOut.str());
                return failure("export failed: " + exported.refusal,
                               "fix the mesh (or its boundary loops) and run again with "
                               "--resume, or export with --export-policy preserve");
            }
            const arcmesh::GlbReport& report = exported.report;
            // Durable success pair: the GLB is complete on disk (tmp + rename) before the
            // sidecar records its sha256, so a reader can always verify the pair.
            const std::string glbHash = artifacts::fileSha256(context.runDirectory / "model.glb.tmp");
            std::filesystem::rename(context.runDirectory / "model.glb.tmp",
                                      context.runDirectory / "model.glb");
            // The fresh pair is verifiable, so a preflight invalidation marker from an
            // earlier attempt no longer applies.
            std::error_code markerError;
            std::filesystem::remove(context.runDirectory / kExportInvalidatedName, markerError);
            std::ostringstream out;
            out << std::setprecision(12);
            out << "{\"schema_version\":" << kRecordSchemaVersion
                << ",\"export_revision\":3"
                << ",\"stage\":\"export\",\"policy\":\"" << exported.policy
                << "\",\"ok\":true"
                << ",\"glb_sha256\":";
            arcmesh::app::writeJsonText(out, glbHash);
            out << ",\"glb_bytes\":" << report.bytes << ",\"vertices\":" << report.vertices
                << ",\"triangles\":" << report.triangles
                << ",\"inferred_faces\":" << report.inferredFaces
                << ",\"orientation\":{\"flipped_faces\":" << exported.orientation.flippedFaces
                << ",\"misoriented_edges_before\":" << exported.orientation.misorientedEdgesBefore
                << ",\"misoriented_edges_after\":" << exported.orientation.misorientedEdgesAfter
                << ",\"non_manifold_edges\":" << exported.orientation.nonManifoldEdges
                << ",\"components\":" << exported.orientation.components << "}";
            if (exported.policy == "watertight") {
                out << ",\"fill\":{\"ok\":true,\"boundary_loops\":" << exported.fill.boundaryLoops
                    << ",\"filled_loops\":" << exported.fill.filledLoops
                    << ",\"inferred_faces\":" << exported.fill.inferredFaces
                    << ",\"inferred_area\":" << exported.fill.inferredArea
                    << ",\"observed_area\":" << exported.fill.observedArea
                    << ",\"boundary_edges_after\":" << exported.fill.boundaryEdgesAfter
                    << ",\"misoriented_edges_after\":" << exported.fill.misorientedEdgesAfter
                    << ",\"cap_intersections\":" << exported.fill.capIntersections << "}";
            }
            out << "}";
            // export.json is the authoritative sidecar of the published pair: it is
            // written only here, after the GLB is complete on disk and its sha256 is
            // recorded in the same document, so a mismatched or incomplete pair can never
            // advertise success (verifyExportPair re-checks exactly this on the next run).
            writeTextFile(context.runDirectory / "export.json", out.str());
            // The attempt sidecar mirrors the last attempt, success included, so a reader
            // can show "last attempt" without touching the authoritative pair.
            writeExportAttemptRecord(context.runDirectory, out.str());
            std::ostringstream detail;
            detail << std::setprecision(9) << "policy " << exported.policy << ", "
                   << report.bytes << " bytes, " << report.vertices << " vertices, "
                   << report.triangles << " triangles, " << report.inferredFaces
                   << " inferred, PNG " << report.pngBytes << " bytes, "
                   << (report.indicesUint16 ? "uint16" : "uint32") << " indices, orientation "
                   << exported.orientation.misorientedEdgesBefore << "->"
                   << exported.orientation.misorientedEdgesAfter << " misoriented edges ("
                   << exported.orientation.flippedFaces << " faces flipped)";
            for (const std::string& warning : report.warnings) {
                detail << "; warning: " << warning;
            }
            return success(context, report.bytes, detail.str());
        };
        stages.push_back(std::move(stage));
    }

    // audit: what the geometry is, in numbers a later change can be compared against.
    {
        Stage stage;
        stage.name = "audit";
        stage.dependsOn = {adopt != nullptr ? "adopt-geometry" : "extract"};
        stage.artifacts = {"audit.json"};
        stage.fingerprint = "audit:" + facts.digest + ";v1";
        stage.body = [](StageContext& context) {
            const arcmesh::Mesh mesh = arcmesh::readPly(context.runDirectory / "mesh.ply").mesh;
            if (mesh.vertices.empty()) {
                return failure("mesh.ply holds no vertices",
                               "the extract stage produced an empty mesh: check the fuse detail "
                               "and run again with a larger --voxel");
            }
            const arcmesh::MeshAudit audit = arcmesh::auditMesh(mesh);
            arcmesh::Vec3 minimum = mesh.vertices.front().position;
            arcmesh::Vec3 maximum = minimum;
            for (const arcmesh::MeshVertex& vertex : mesh.vertices) {
                minimum.x = std::min(minimum.x, vertex.position.x);
                minimum.y = std::min(minimum.y, vertex.position.y);
                minimum.z = std::min(minimum.z, vertex.position.z);
                maximum.x = std::max(maximum.x, vertex.position.x);
                maximum.y = std::max(maximum.y, vertex.position.y);
                maximum.z = std::max(maximum.z, vertex.position.z);
            }
            std::ostringstream out;
            out << std::setprecision(12);
            out << "{\"schema_version\":" << kRecordSchemaVersion << ",\"stage\":\"audit\","
                << "\"vertices\":" << audit.vertices << ",\"triangles\":" << audit.triangles
                << ",\"edges\":" << audit.edges << ",\"boundary_edges\":" << audit.boundaryEdges
                << ",\"non_manifold_edges\":" << audit.nonManifoldEdges
                << ",\"misoriented_edges\":" << audit.misorientedEdges
                << ",\"repeated_index_triangles\":" << audit.repeatedIndexTriangles
                << ",\"euler_characteristic\":" << audit.eulerCharacteristic
                << ",\"components\":" << audit.components
                << ",\"largest_component_faces\":" << audit.largestComponentFaces
                << ",\"largest_component_face_fraction\":" << audit.largestComponentFaceFraction
                << ",\"components_le_8_faces\":" << audit.componentsLe8Faces
                << ",\"signed_volume\":" << audit.signedVolume << ",\"watertight\":"
                << (audit.boundaryEdges == 0 && audit.nonManifoldEdges == 0 ? "true" : "false")
                << ",\"bounds\":{\"min\":[" << minimum.x << ',' << minimum.y << ',' << minimum.z
                << "],\"max\":[" << maximum.x << ',' << maximum.y << ',' << maximum.z
                << "],\"size\":[" << (maximum.x - minimum.x) << ',' << (maximum.y - minimum.y)
                << ',' << (maximum.z - minimum.z) << "]}}";
            writeTextFile(context.runDirectory / "audit.json", out.str());
            std::ostringstream detail;
            detail << std::setprecision(9) << audit.vertices << " vertices, " << audit.triangles
                   << " triangles, " << audit.components << " components, " << audit.boundaryEdges
                   << " boundary edges, " << audit.nonManifoldEdges << " non-manifold, euler "
                   << audit.eulerCharacteristic << ", signed volume " << audit.signedVolume
                   << ", size [" << (maximum.x - minimum.x) << ", " << (maximum.y - minimum.y)
                   << ", " << (maximum.z - minimum.z) << ']';
            return success(context, 0, detail.str());
        };
        stages.push_back(std::move(stage));
    }
    return stages;
}

// ---------------------------------------------------------------------------------------
// The geometry-only baseline.
//
// A baseline is only useful if a later reader can tell whether a change in the mesh hash is a
// change in the code or a change in the inputs, so the record carries a `comparability` block:
// every field there has to be equal for two baselines to be comparable. It covers the model
// files, the selected views and their image bytes, the options that reach the geometry, and the
// compiler and build type. When the comparability fields are equal and the mesh hash differs,
// the geometry changed; when they differ, the hash differs for a reason nobody can attribute.
// ---------------------------------------------------------------------------------------

[[nodiscard]] std::filesystem::path writeBaseline(const Options& options, const Preflight& facts,
                                                  const std::filesystem::path& runDirectory,
                                                  const std::optional<surface::VoxelPlan>& voxelPlan,
                                                  const std::string& executedGpuDevice = "")
{
    const std::filesystem::path meshPath = runDirectory / "mesh.ply";
    const std::filesystem::path auditPath = runDirectory / "audit.json";
    if (!std::filesystem::is_regular_file(meshPath) ||
        !std::filesystem::is_regular_file(auditPath)) {
        throw std::runtime_error(
            "cannot freeze a baseline: the run left no mesh.ply or audit.json");
    }
    const arcmesh::Mesh mesh = arcmesh::readPly(meshPath).mesh;
    json::JsonValue audit;
    if (!arcmesh::app::readJsonFile(auditPath, audit) ||
        audit.kind != json::JsonValue::Kind::object) {
        throw std::runtime_error("cannot freeze a baseline: audit.json is unreadable");
    }
    std::ostringstream out;
    out << std::setprecision(17);
    out << "{\"schema_version\":" << kRecordSchemaVersion
        << ",\"kind\":\"arcmesh_geometry_baseline\",\"stage\":\"t023_reconstruct\","
        << "\"compiler\":";
    arcmesh::app::writeJsonText(out, ARCMESH_COMPILER);
    out << ",\"build_type\":";
    arcmesh::app::writeJsonText(out, ARCMESH_BUILD_TYPE);
    out << ",\"configuration\":{\"model\":";
    arcmesh::app::writeJsonText(out, options.model.generic_string());
    out << ",\"images\":";
    arcmesh::app::writeJsonText(out, options.images.generic_string());
    out << ",\"config\":";
    arcmesh::app::writeJsonText(out, describeConfiguration(options));
    out << ",\"views\":[";
    for (std::size_t index = 0; index < facts.views.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << facts.views[index].id;
    }
    out << "]},\"comparability\":{\"model_digest\":";
    arcmesh::app::writeJsonText(out, facts.digest);
    out << ",\"content_digest\":";
    arcmesh::app::writeJsonText(out, facts.contentDigest);
    out << ",\"path_digest\":";
    arcmesh::app::writeJsonText(out, facts.pathDigest);
    out << ",\"identity\":";
    arcmesh::app::writeJsonText(out, facts.identityMode);
    out << ",\"views\":[";
    for (std::size_t index = 0; index < facts.views.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << "{\"id\":" << facts.views[index].id << ",\"sha256\":";
        arcmesh::app::writeJsonText(out, facts.views[index].sha256);
        out << '}';
    }
    out << "],\"config\":";
    arcmesh::app::writeJsonText(out, describeConfiguration(options));
    // The producing backend is comparability input: a CPU-frozen and a
    // GPU-frozen baseline must never compare as equals, and a GPU baseline
    // must never read as qualified CPU geometry.
    out << ",\"dense_backend\":";
    writeDenseBackendJson(
        out, dense_backend::provenanceFor(options.device, options.refine > 0,
                                          options.refineOcclusion, kGpuSweepKernelPaired),
        executedGpuDevice);
    // The field the mesh came out of is the baseline's input, and a coarsened voxel size changes
    // it while the command line stays the same, so the decision is part of comparability.
    out << ",\"voxel\":";
    if (voxelPlan.has_value()) {
        const surface::VoxelPlan& plan = *voxelPlan;
        out << "{\"used\":" << plan.voxelSize << ",\"derived\":" << plan.derived
            << ",\"blocks\":" << plan.blocks << ",\"blocks_at_derived\":" << plan.blocksAtDerived
            << ",\"ceiling\":" << plan.ceiling
            << ",\"coarsened\":" << (plan.coarsened ? "true" : "false") << '}';
    } else {
        out << "null";
    }
    out << ",\"compiler\":";
    arcmesh::app::writeJsonText(out, ARCMESH_COMPILER);
    out << ",\"build_type\":";
    arcmesh::app::writeJsonText(out, ARCMESH_BUILD_TYPE);
    out << ",\"rule\":";
    arcmesh::app::writeJsonText(
        out,
        "Two geometry baselines are comparable only when every field of this block is equal: "
        "the same model content (content_digest; model_digest is the stage identity and "
        "path_digest records the legacy path-inclusive identity), the same selected views and "
        "image bytes, the same geometry options (config), the same dense backend "
        "(dense_backend), the same voxel plan (voxel: the size fusion used and the "
        "block ceiling that allowed it, which a changed ceiling can move while the command line "
        "stays the same), and the same compiler and build type, because an "
        "optimisation level can change floating-point contraction. With equal comparability "
        "fields, an equal mesh sha256 means the geometry did not change and a different one "
        "means it did. With unequal fields the hash difference cannot be attributed.");
    out << "},\"mesh\":{\"artifact\":\"mesh.ply\",\"sha256\":";
    arcmesh::app::writeJsonText(out, artifacts::fileSha256(meshPath));
    out << ",\"bytes\":" << artifacts::fileBytes(meshPath) << ",\"vertices\":"
        << mesh.vertices.size() << ",\"triangles\":" << mesh.triangles.size()
        << "},\"audit\":{";
    const char* keys[] = {"vertices",          "triangles",
                          "edges",             "boundary_edges",
                          "non_manifold_edges", "misoriented_edges",
                          "euler_characteristic", "components",
                          "signed_volume",     "watertight"};
    for (std::size_t index = 0; index < sizeof(keys) / sizeof(keys[0]); ++index) {
        const json::JsonValue* value = audit.member(keys[index]);
        if (value == nullptr) {
            throw std::runtime_error(std::string("cannot freeze a baseline: audit.json has no ") +
                                     keys[index]);
        }
        if (index != 0) {
            out << ',';
        }
        out << '"' << keys[index] << "\":";
        if (value->kind == json::JsonValue::Kind::number) {
            out << value->number;
        } else if (value->kind == json::JsonValue::Kind::boolean) {
            out << (value->boolean ? "true" : "false");
        } else {
            arcmesh::app::writeJsonText(out, value->text);
        }
    }
    out << "}}\n";
    const std::filesystem::path path = *options.freeze;
    writeTextFile(path, out.str());
    return path;
}

// ---------------------------------------------------------------------------------------
// Reporting.
// ---------------------------------------------------------------------------------------

struct ArtifactLine {
    std::string path;
    std::uint64_t bytes = 0;
    std::string sha256;
};

[[nodiscard]] std::vector<ArtifactLine> describeArtifacts(const std::filesystem::path& runDirectory,
                                                         const StageRecord& record)
{
    std::vector<ArtifactLine> lines;
    for (const std::filesystem::path& artifact : record.artifacts) {
        const std::filesystem::path path = runDirectory / artifact;
        std::error_code error;
        if (!std::filesystem::is_regular_file(path, error) || error) {
            lines.push_back({artifact.generic_string(), 0, ""});
            continue;
        }
        lines.push_back(
            {artifact.generic_string(), artifacts::fileBytes(path), artifacts::fileSha256(path)});
    }
    return lines;
}

void writeJsonReport(const Options& options, const Preflight& facts, const PipelineResult& result,
                     const std::optional<std::filesystem::path>& freezePath,
                     const std::optional<surface::VoxelPlan>& voxelPlan,
                     const std::string& executedGpuDevice = "")
{
    using arcmesh::app::writeJsonText;
    std::ostringstream out;
    out << std::setprecision(12);
    out << "{\"schema_version\":1,\"stage\":\"t023_reconstruct\",\"compiler\":";
    writeJsonText(out, ARCMESH_COMPILER);
    out << ",\"build_type\":";
    writeJsonText(out, ARCMESH_BUILD_TYPE);
    out << ",\"run\":";
    writeJsonText(out, options.run.generic_string());
    out << ",\"ok\":" << (result.ok ? "true" : "false") << ",\"seconds\":" << result.seconds
        << ",\"budget_exhausted\":" << (result.budgetExhausted ? "true" : "false")
        << ",\"failed_stage\":";
    writeJsonText(out, result.failedStage);
    out << ",\"failure_reason\":";
    writeJsonText(out, result.failureReason);
    out << ",\"next_step\":";
    writeJsonText(out, result.nextStep);
    out << ",\"configuration\":{\"model\":";
    writeJsonText(out, options.model.generic_string());
    out << ",\"images\":";
    writeJsonText(out, options.images.generic_string());
    out << ",\"views\":[";
    for (std::size_t index = 0; index < facts.views.size(); ++index) {
        if (index != 0) {
            out << ',';
        }
        out << facts.views[index].id;
    }
    out << "],\"config\":";
    writeJsonText(out, describeConfiguration(options));
    out << ",\"geometry_only\":" << (options.geometryOnly ? "true" : "false");
    out << ",\"device\":";
    writeJsonText(out, options.device);
    out << ",\"dense_backend\":";
    writeDenseBackendJson(
        out, dense_backend::provenanceFor(options.device, options.refine > 0,
                                          options.refineOcclusion, kGpuSweepKernelPaired),
        executedGpuDevice);
    out << ",\"model_digest\":";
    writeJsonText(out, facts.digest);
    out << ",\"content_digest\":";
    writeJsonText(out, facts.contentDigest);
    out << ",\"path_digest\":";
    writeJsonText(out, facts.pathDigest);
    out << ",\"identity\":";
    writeJsonText(out, facts.identityMode);
    // Both voxel numbers, because the run has to be able to explain why it fused at the size it
    // did: the two-pixel rule's answer and the size the block ceiling allowed are different
    // facts, and only the second one shaped the mesh.
    out << "},\"voxel\":";
    if (voxelPlan.has_value()) {
        const surface::VoxelPlan& plan = *voxelPlan;
        out << "{\"requested\":" << plan.requested << ",\"derived\":" << plan.derived
            << ",\"used\":" << plan.voxelSize << ",\"blocks\":" << plan.blocks
            << ",\"blocks_at_derived\":" << plan.blocksAtDerived << ",\"ceiling\":"
            << plan.ceiling << ",\"coarsened\":" << (plan.coarsened ? "true" : "false")
            << ",\"warning\":";
        writeJsonText(out, plan.warning);
        out << '}';
    } else {
        out << "null"; // the run stopped before the fuse stage, so no size was chosen
    }
    out << ",\"stages\":[";
    std::size_t ran = 0;
    std::size_t skipped = 0;
    for (std::size_t index = 0; index < result.records.size(); ++index) {
        const StageRecord& record = result.records[index];
        ran += record.status == StageStatus::succeeded ? 1 : 0;
        skipped += record.status == StageStatus::skipped ? 1 : 0;
        if (index != 0) {
            out << ',';
        }
        out << "{\"name\":";
        writeJsonText(out, record.name);
        out << ",\"status\":";
        writeJsonText(out, arcmesh::app::stageStatusName(record.status));
        out << ",\"seconds\":" << record.seconds << ",\"peak_bytes\":" << record.peakBytes
            << ",\"message\":";
        writeJsonText(out, record.message);
        out << ",\"detail\":";
        writeJsonText(out, record.detail);
        out << ",\"artifacts\":[";
        const std::vector<ArtifactLine> lines = describeArtifacts(options.run, record);
        for (std::size_t artifact = 0; artifact < lines.size(); ++artifact) {
            if (artifact != 0) {
                out << ',';
            }
            out << "{\"path\":";
            writeJsonText(out, lines[artifact].path);
            out << ",\"bytes\":" << lines[artifact].bytes << ",\"sha256\":";
            writeJsonText(out, lines[artifact].sha256);
            out << '}';
        }
        out << "]}";
    }
    out << "],\"totals\":{\"stages\":" << result.records.size() << ",\"ran\":" << ran
        << ",\"skipped\":" << skipped << "},\"freeze\":";
    if (freezePath.has_value()) {
        writeJsonText(out, freezePath->generic_string());
    } else {
        out << "null";
    }
    out << "}\n";
    std::cout << out.str() << std::flush;
}

void writeTextReport(const Options& options, const Preflight& facts, const PipelineResult& result,
                     const std::optional<std::filesystem::path>& freezePath,
                     const std::optional<surface::VoxelPlan>& voxelPlan)
{
    std::cout << std::setprecision(9);
    std::cout << "Reconstruct: model " << options.model.generic_string() << ", images "
              << options.images.generic_string() << "\n  Working scale " << options.scale << ", "
              << options.planes << " planes, atlas cap " << options.atlas << ", voxel "
              << (options.voxel > 0.0 ? std::to_string(options.voxel) : "derived") << "\n  Views ("
              << facts.views.size() << "):";
    for (const ViewFacts& view : facts.views) {
        std::cout << ' ' << view.id;
    }
    std::cout << "\n  Model digest " << facts.digest << " (" << facts.identityMode
              << "), content " << facts.contentDigest << ", run "
              << options.run.generic_string() << "\n";
    if (options.geometryOnly) {
        std::cout << "  Geometry-only run: atlas/bake/export are not declared; the audited mesh "
                     "is the last stage\n";
    }
    std::cout << "  Device backend: " << options.device
              << (options.device == "gpu"
                      ? " (unqualified experimental dense sweep/refine/fusion on the Arc A770 "
                         "via SYCL, occlusion-aware refinement included; CPU reference preserved "
                         "as --device cpu)"
                      : " (CPU reference)")
              << "\n";
    if (voxelPlan.has_value()) {
        const surface::VoxelPlan& plan = *voxelPlan;
        std::cout << "  Voxel " << plan.voxelSize
                  << (plan.requested > 0.0 ? " requested" : " derived") << ", " << plan.blocks
                  << " blocks (ceiling " << plan.ceiling << "; the two-pixel rule asks for "
                  << plan.derived << ", which would need " << plan.blocksAtDerived << ")\n";
        if (!plan.warning.empty()) {
            std::cout << "  Warning: " << plan.warning << '\n';
        }
    }
    for (const StageRecord& record : result.records) {
        std::cout << "  " << std::left << std::setw(14) << record.name << std::right << ' '
                  << std::setw(11) << arcmesh::app::stageStatusName(record.status) << ' '
                  << std::setw(9) << record.seconds << " s";
        if (!record.artifacts.empty()) {
            std::cout << "  " << record.artifacts.front().generic_string();
        }
        std::cout << '\n';
        if (record.status != StageStatus::succeeded && !record.message.empty()) {
            std::cout << "      " << record.message << '\n';
            if (!record.nextStep.empty()) {
                std::cout << "      next: " << record.nextStep << '\n';
            }
        }
    }
    std::size_t ran = 0;
    std::size_t skipped = 0;
    for (const StageRecord& record : result.records) {
        ran += record.status == StageStatus::succeeded ? 1 : 0;
        skipped += record.status == StageStatus::skipped ? 1 : 0;
    }
    std::cout << "  Time " << result.seconds << " s (" << ran << " stages ran, " << skipped
              << " skipped)\n";
    const StageRecord* fuse = result.find("fuse");
    if (fuse != nullptr && !fuse->detail.empty()) {
        std::cout << "  Fuse: " << fuse->detail << '\n';
    }
    const StageRecord* audit = result.find("audit");
    if (audit != nullptr && !audit->detail.empty()) {
        std::cout << "  Mesh: " << audit->detail << '\n';
    }
    const StageRecord* exportStage = result.find("export");
    if (exportStage != nullptr && !exportStage->detail.empty()) {
        std::cout << "  Export: " << exportStage->detail << '\n';
    }
    if (!result.ok) {
        std::cout << "  Failed: " << result.failedStage << ": " << result.failureReason << '\n';
        if (!result.nextStep.empty()) {
            std::cout << "  Next: " << result.nextStep << '\n';
        }
    }
    if (freezePath.has_value()) {
        std::cout << "  Baseline written to " << freezePath->generic_string() << '\n';
    }
    std::cout << std::flush;
}

} // namespace

// Durable, NON-DESTRUCTIVE export-pair validation before the pipeline runs: a
// succeeded export record whose sidecar claims ok:true must pair with a model.glb
// whose sha256 matches the recorded glb_sha256. A valid pair is left untouched and any
// stale invalidation marker is cleared, so a resume skips the stage. An invalid pair
// (malformed or incomplete sidecar, ok:false next to a succeeded record, missing or
// hash-mismatched GLB) is invalidated by writing a separate marker record,
// export_invalidated.json, which makes the pipeline re-run the export stage instead of
// trusting the record. The last export (model.glb + export.json) is NEVER deleted here:
// a failed preflight and a normal refusal both preserve usable prior output, and a
// successful re-export replaces the GLB atomically (tmp + rename).
void writeExportInvalidated(const std::filesystem::path& run, const std::string& reason,
                            const std::string& recordedHash)
{
    std::ostringstream out;
    out << "{\"schema_version\":1,\"export_revision\":3,\"stage\":\"export\",\"ok\":false"
        << ",\"reason\":";
    arcmesh::app::writeJsonText(out, reason);
    if (!recordedHash.empty()) {
        out << ",\"recorded_glb_sha256\":";
        arcmesh::app::writeJsonText(out, recordedHash);
    }
    out << '}';
    writeTextFile(run / kExportInvalidatedName, out.str());
}

void verifyExportPair(const std::filesystem::path& run)
{
    std::error_code error;
    const auto manifestPath = run / "manifest.json";
    if (!std::filesystem::is_regular_file(manifestPath, error)) {
        return;
    }
    bool exportSucceeded = false;
    for (const StageRecord& record : arcmesh::app::readManifest(run)) {
        if (record.name == "export" && record.status == StageStatus::succeeded &&
            record.fingerprint.find(";v3") != std::string::npos) {
            exportSucceeded = true;
        }
    }
    const auto markerPath = run / kExportInvalidatedName;
    if (!exportSucceeded) {
        return; // no succeeded current-revision export record: nothing to pair-check
    }
    const auto sidecarPath = run / "export.json";
    const auto glbPath = run / "model.glb";
    std::string recordedHash;
    bool valid = false;
    std::string invalidReason;
    if (!std::filesystem::is_regular_file(sidecarPath, error)) {
        invalidReason = "the sidecar export.json is missing although the manifest records a "
                        "succeeded export";
    } else {
        std::ifstream in(sidecarPath);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        json::JsonReader reader(text);
        json::JsonValue doc;
        if (!reader.parse(doc) || doc.kind != json::JsonValue::Kind::object) {
            invalidReason = "the sidecar export.json is malformed although the manifest records "
                            "a succeeded export";
        } else {
            const auto* okValue = doc.member("ok");
            const auto* hashValue = doc.member("glb_sha256");
            if (okValue == nullptr || okValue->kind != json::JsonValue::Kind::boolean) {
                invalidReason = "the sidecar export.json has no usable ok flag although the "
                                "manifest records a succeeded export";
            } else if (!okValue->boolean) {
                invalidReason = "the sidecar export.json records ok:false although the manifest "
                                "records a succeeded export";
            } else if (hashValue == nullptr || hashValue->kind != json::JsonValue::Kind::string) {
                invalidReason = "the sidecar export.json has no usable glb_sha256 although the "
                                "manifest records a succeeded export";
            } else {
                recordedHash = hashValue->text;
                if (!std::filesystem::is_regular_file(glbPath, error)) {
                    invalidReason = "model.glb is missing although the sidecar records sha256 " +
                                    recordedHash;
                } else if (artifacts::fileSha256(glbPath) != recordedHash) {
                    invalidReason = "model.glb on disk does not match the recorded glb_sha256 " +
                                    recordedHash;
                } else {
                    valid = true;
                }
            }
        }
    }
    if (valid) {
        // Valid cache: clear any stale invalidation marker so a resume may skip the stage.
        std::filesystem::remove(markerPath, error);
        return;
    }
    writeExportInvalidated(run, invalidReason, recordedHash);
    std::cerr << "Reconstruct: the recorded export pair is not verifiable (" << invalidReason
              << "); it was invalidated via " << kExportInvalidatedName
              << " so the export stage re-runs; the existing model.glb and export.json were "
                 "left in place.\n";
}

int runReconstruct(int count, wchar_t* const args[])
{
    try {
        Options options = parse(count, args);
        // One-shot adopt mode validates everything read-only BEFORE the destination is
        // claimed, so a reused/dirty/aliased destination or a bad source fails before any
        // file is written; the normal path keeps its exact verifyExportPair-first order.
        std::optional<AdoptSource> adopt;
        if (!options.adoptGeometry.has_value()) {
            verifyExportPair(options.run);
        }
        // The stage fingerprints and the view set come from the preflight, and a fingerprint has
        // to exist before the first stage runs, so a bad model or a missing image fails here -
        // before a run directory is created and before any stage can record a start.
        const Preflight facts = preflight(options);
        // `--scale auto` is a resolution policy, not a number: it can only be resolved once
        // the preflight has measured the source grid. Resolving here keeps one scale for every
        // stage and fingerprint in the run, exactly as an explicit number would.
        if (options.scaleAuto) {
            std::uint32_t width = 0;
            std::uint32_t height = 0;
            for (const ViewFacts& view : facts.views) {
                width = std::max(width, view.width);
                height = std::max(height, view.height);
            }
            options.scale = surface::supportedResolutionScale(width, height);
        }
        // The GPU fusion cap is a preflight property, not something to discover
        // after 65 depth sweeps and a census. Refuse before any depth stage runs.
        if (options.device == "gpu" && facts.views.size() > arcmesh::kMaxGpuFusionViews) {
            throw std::invalid_argument(
                "--device gpu supports at most " + std::to_string(arcmesh::kMaxGpuFusionViews) +
                " views; " + std::to_string(facts.views.size()) +
                " were selected. Refusing before any depth stage or fusion census.");
        }
        if (options.adoptGeometry.has_value()) {
            adopt = verifyAdoptSource(options, facts);
            claimAdoptDestination(options);
        }
        {
            std::error_code error;
            std::filesystem::create_directories(options.run, error);
            if (error) {
                throw std::runtime_error("cannot create the run directory " +
                                         options.run.generic_string() + ": " + error.message());
            }
            writeRunProvenance(options, facts);
        }
        // The fuse stage fills this in: the voxel size is only known once the depth maps exist,
        // and the report and the baseline both have to state it.
        std::optional<surface::VoxelPlan> voxelPlan;
        GpuRuntime gpuRuntime;
        gpuRuntime.memoryBudgetBytes = options.budgetBytes;
        const std::vector<Stage> stages =
            buildStages(options, facts, voxelPlan, &gpuRuntime, adopt ? &*adopt : nullptr);
        PipelineOptions pipelineOptions;
        pipelineOptions.runDirectory = options.run;
        // Adopt is one-shot into a freshly claimed run directory, never a resume.
        pipelineOptions.resume = adopt.has_value() ? false : options.resume;
        pipelineOptions.budgetSeconds = options.budgetSeconds;
        pipelineOptions.budgetBytes = options.budgetBytes;
        pipelineOptions.verbose = !options.json;
        const PipelineResult result = arcmesh::app::runPipeline(stages, pipelineOptions);
        // A resumed run skips `fuse`, so the stage does not hand the plan back. The report and the
        // baseline still have to state the size the field was fused at, and reading the record the
        // fuse stage wrote states it exactly; recomputing it would measure every depth map again
        // (about forty seconds here) to print one line, and a resume that costs as much as a run
        // is not a resume.
        if (!voxelPlan.has_value() && result.ok) {
            voxelPlan = readVoxelPlan(options.run / "voxel.json");
        }
        std::optional<std::filesystem::path> freezePath;
        // Honest execution claim: the device name is asserted only when a
        // kernel call completed in this invocation - not on context
        // creation alone (a sweep may fail before any device work), and
        // not on a fully-skipped resume (nothing was ensured).
        const std::string executedGpuDevice =
            dense_backend::executedDeviceName(gpuRuntime.ensured, gpuRuntime.executedWork,
                                              gpuRuntime.deviceName)
                .value_or("");
        if (result.ok && options.freeze.has_value()) {
            freezePath = writeBaseline(options, facts, options.run, voxelPlan,
                                       executedGpuDevice);
        }
        if (options.json) {
            writeJsonReport(options, facts, result, freezePath, voxelPlan,
                            executedGpuDevice);
        } else {
            writeTextReport(options, facts, result, freezePath, voxelPlan);
        }
        return result.ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Reconstruct: " << error.what() << '\n';
        return 1;
    }
}
