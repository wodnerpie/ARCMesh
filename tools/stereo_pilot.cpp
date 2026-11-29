// T032 stereo refiner pilot: one bounded training pair, a bounded prediction path.
//
//   arcmesh_stereo_pilot train MODEL_DIR IMAGES BASELINE_DEPTH PRIOR_DEPTH SOURCE_ID
//                              NEW_RUN_DIR STEPS MAX_TRAIN_SECONDS
//   arcmesh_stereo_pilot predict MODEL_DIR IMAGES BASELINE_DEPTH SOURCE_ID WEIGHTS NEW_RUN_DIR
//
// BASELINE_DEPTH and PRIOR_DEPTH are the native AMDP files written by the sweep and
// the prior filter (app/stage_artifacts.h): the baseline is this view's classical
// camera-z depth, the prior is the filtered pseudo label derived from it. Both name
// their own camera and scale, and neither is ground truth. SOURCE_ID selects the
// second view whose linear-light RGB the evidence warps into the reference grid.
//
// The refiner itself is not in this file: the two padded convolutions run on the
// A770 (gpu/stereo_refiner.h) and the recurrence is the shared host update
// (nn/stereo_refiner.h), exactly as the CPU reference defines them. This tool owns the
// pilot, not the network: tiles, labels, the objective, the run directory, the weight
// snapshot and the report.
//
// Limits this file enforces, because a pilot that quietly grows is not a pilot: one
// training pair, 400 optimizer steps, 90 seconds of training, 64 MiB of owned device
// memory, a 24x24 core with a 2-pixel halo (28x28, the reach of two padded 3x3
// convolutions), and a conservative cap on the level grid it is willing to load. There
// is no ground-truth input, no relabelling and no independent geometry claim here:
// holdout labels are scored by a separate tool, never in this process.

#include "app/dense_common.h"
#include "app/json_read.h"
#include "app/stage_artifacts.h"
#include "colmap/model.h"
#include "gpu/runtime.h"
#include "gpu/stereo_refiner.h"
#include "nn/ops.h"
#include "nn/optim.h"
#include "nn/stereo_evidence.h"
#include "nn/stereo_refiner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace artifacts = arcmesh::app::artifacts;
namespace dense = arcmesh::app::dense;
namespace fs = std::filesystem;
namespace json = arcmesh::app::json_parse;

using arcmesh::Camera;
using arcmesh::SweepPixel;
using arcmesh::nn::Shape;
using arcmesh::nn::StereoRefiner;
using arcmesh::nn::Tensor;
using Clock = std::chrono::steady_clock;

// The pilot window: a core the two padded convolutions see without reaching outside
// their halo. 28 is inside the refiner's own 32-pixel bound.
constexpr std::int64_t kCoreExtent = 24;
constexpr std::int64_t kHalo = 2;
constexpr std::int64_t kTileExtent = kCoreExtent + 2 * kHalo;
static_assert(kTileExtent <= StereoRefiner::kMaximumExtent);

constexpr std::uint32_t kTrainingSeed = 47;
constexpr std::size_t kMinimumPriorPixels = 16;
constexpr std::uint32_t kMaximumSteps = 400;
constexpr std::uint32_t kMaximumTrainSeconds = 90;
constexpr float kLearningRate = 1e-3f;
// The refiner's own recurrence refuses a zero or negative depth, so unsupported pixels
// hand it a positive placeholder. The evidence never sees this value and it is never
// written to an artifact.
constexpr float kPlaceholderDepth = 1.0f;
// The same three inverse-depth hypotheses the evidence uses, as a bounded proposal
// perturbation: a correction is what is taught, not a copy of the same depth.
constexpr float kProposalScales[3] = {0.92f, 1.0f, 1.08f};
constexpr std::uint64_t kMaximumArtifactBytes = 16u << 20;
constexpr std::uint64_t kMaximumWeightsBytes = 4u << 20;
constexpr std::uint64_t kMaximumLevelPixels = 2'000'000;
constexpr std::uint32_t kMaximumLevelExtent = 4096;
constexpr std::uint32_t kWeightsSchemaVersion = 1;
constexpr std::string_view kWeightsFormat = "arcmesh_stereo_weights";
// StereoRefiner::parameters() order: evidence weight, evidence bias, update weight,
// update bias. The schema names the shapes, so a reader checks lengths rather than
// trusting a count.
constexpr std::int64_t kParameterLengths[4] = {
    StereoRefiner::kHiddenChannels * StereoRefiner::kEvidenceChannels *
        StereoRefiner::kKernelExtent * StereoRefiner::kKernelExtent,
    StereoRefiner::kHiddenChannels,
    1 * StereoRefiner::kHiddenChannels * StereoRefiner::kKernelExtent *
        StereoRefiner::kKernelExtent,
    1,
};

void usage()
{
    std::cerr << "Usage:\n"
                 "  arcmesh_stereo_pilot train MODEL_DIR IMAGES BASELINE_DEPTH PRIOR_DEPTH "
                 "SOURCE_ID NEW_RUN_DIR STEPS MAX_TRAIN_SECONDS\n"
                 "  arcmesh_stereo_pilot predict MODEL_DIR IMAGES BASELINE_DEPTH SOURCE_ID "
                 "WEIGHTS NEW_RUN_DIR\n";
}

std::uint32_t boundedInteger(std::wstring_view text, std::uint32_t maximum)
{
    if (text.empty()) {
        throw std::invalid_argument("Expected a bounded positive integer.");
    }
    std::uint32_t value = 0;
    for (const wchar_t digit : text) {
        if (digit < L'0' || digit > L'9' || value > maximum / 10) {
            throw std::invalid_argument("Expected a bounded positive integer.");
        }
        value = 10 * value + static_cast<std::uint32_t>(digit - L'0');
    }
    if (value == 0 || value > maximum) {
        throw std::invalid_argument("Pilot steps or time limit is outside its bounds.");
    }
    return value;
}

std::uint64_t imageId(std::wstring_view text)
{
    std::uint64_t value = 0;
    for (const wchar_t digit : text) {
        if (digit < L'0' || digit > L'9' ||
            value > (std::numeric_limits<std::uint64_t>::max() - (digit - L'0')) / 10) {
            throw std::invalid_argument("Expected a positive integer view ID.");
        }
        value = value * 10 + static_cast<std::uint64_t>(digit - L'0');
    }
    if (value == 0) {
        throw std::invalid_argument("Expected a positive integer view ID.");
    }
    return value;
}

std::ofstream output(const fs::path& file)
{
    std::ofstream stream(file, std::ios::binary);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream << std::setprecision(std::numeric_limits<float>::max_digits10);
    return stream;
}

// One host gap after every device batch, so a display client waiting on this adapter
// gets a turn between steps. The value is the measured one from gpu/runtime.h.
void pauseForDesktop()
{
    std::this_thread::sleep_for(arcmesh::LaunchPacing{}.yieldPerBatch);
}

bool sameValue(double left, double right)
{
    return std::fabs(left - right) <=
           1e-9 * std::max(1.0, std::max(std::fabs(left), std::fabs(right)));
}

// The artifact carries the camera that produced it; the model is what an edit would
// change. A pilot that refined one grid against another grid's pose would produce a
// plausible number about nothing, so the full geometry has to agree.
void requireMatchingCamera(const Camera& artifact, const Camera& loaded, const char* what)
{
    const std::string name = what;
    if (artifact.id != loaded.id) {
        throw std::runtime_error("The " + name + " camera ID does not match the artifact.");
    }
    if (artifact.width != loaded.width || artifact.height != loaded.height) {
        throw std::runtime_error("The " + name + " grid " + std::to_string(loaded.width) + "x" +
                                 std::to_string(loaded.height) + " does not match the artifact " +
                                 std::to_string(artifact.width) + "x" +
                                 std::to_string(artifact.height) + ".");
    }
    if (artifact.intrinsics.model != loaded.intrinsics.model) {
        throw std::runtime_error("The " + name + " camera model does not match the artifact.");
    }
    const double artifactIntrinsics[8] = {artifact.intrinsics.fx, artifact.intrinsics.fy,
                                          artifact.intrinsics.cx, artifact.intrinsics.cy,
                                          artifact.intrinsics.k1, artifact.intrinsics.k2,
                                          artifact.intrinsics.p1, artifact.intrinsics.p2};
    const double loadedIntrinsics[8] = {loaded.intrinsics.fx,  loaded.intrinsics.fy,
                                        loaded.intrinsics.cx,  loaded.intrinsics.cy,
                                        loaded.intrinsics.k1,  loaded.intrinsics.k2,
                                        loaded.intrinsics.p1,  loaded.intrinsics.p2};
    for (int index = 0; index < 8; ++index) {
        if (!sameValue(artifactIntrinsics[index], loadedIntrinsics[index])) {
            throw std::runtime_error("The " + name +
                                     " intrinsics do not match the artifact; the model and the "
                                     "depth file describe different cameras.");
        }
    }
    if (!sameValue(artifact.intrinsics.k3, loaded.intrinsics.k3)) {
        throw std::runtime_error("The " + name + " k3 does not match the artifact.");
    }
    for (int index = 0; index < 9; ++index) {
        if (!sameValue(artifact.worldToCamera.rotation.m[index],
                       loaded.worldToCamera.rotation.m[index])) {
            throw std::runtime_error("The " + name + " rotation does not match the artifact.");
        }
    }
    if (!sameValue(artifact.worldToCamera.translation.x, loaded.worldToCamera.translation.x) ||
        !sameValue(artifact.worldToCamera.translation.y, loaded.worldToCamera.translation.y) ||
        !sameValue(artifact.worldToCamera.translation.z, loaded.worldToCamera.translation.z)) {
        throw std::runtime_error("The " + name + " translation does not match the artifact.");
    }
}

// A core plus the halo the convolutions reach into. The padded window is the evidence
// grid; the core is the part whose depth is kept.
struct Tile {
    std::int64_t x0 = 0; // core origin in the level grid
    std::int64_t y0 = 0;
    std::int64_t coreWidth = 0;
    std::int64_t coreHeight = 0;

    [[nodiscard]] std::int64_t paddedX() const { return x0 - kHalo; }
    [[nodiscard]] std::int64_t paddedY() const { return y0 - kHalo; }
    [[nodiscard]] std::int64_t width() const { return coreWidth + 2 * kHalo; }
    [[nodiscard]] std::int64_t height() const { return coreHeight + 2 * kHalo; }
};

// The interior between the halo and the far edge is partitioned exactly: no core overlaps
// another, no pixel inside it is skipped, and no core is wider than the 24-pixel target.
// The two-pixel frame is the part a padded convolution cannot reach, so it keeps its
// baseline depth and is reported as uncovered rather than silently invented.
std::vector<Tile> planTiles(std::int64_t levelWidth, std::int64_t levelHeight)
{
    if (levelWidth <= 2 * kHalo || levelHeight <= 2 * kHalo) {
        throw std::runtime_error("The reference level is too small for a 2-pixel halo.");
    }
    const std::int64_t spanX = levelWidth - 2 * kHalo;
    const std::int64_t spanY = levelHeight - 2 * kHalo;
    const std::int64_t countX = (spanX + kCoreExtent - 1) / kCoreExtent;
    const std::int64_t countY = (spanY + kCoreExtent - 1) / kCoreExtent;
    std::vector<Tile> tiles;
    for (std::int64_t row = 0; row < countY; ++row) {
        const std::int64_t y0 = kHalo + (row * spanY) / countY;
        const std::int64_t y1 = kHalo + ((row + 1) * spanY) / countY;
        for (std::int64_t column = 0; column < countX; ++column) {
            const std::int64_t x0 = kHalo + (column * spanX) / countX;
            const std::int64_t x1 = kHalo + ((column + 1) * spanX) / countX;
            Tile tile;
            tile.x0 = x0;
            tile.y0 = y0;
            tile.coreWidth = x1 - x0;
            tile.coreHeight = y1 - y0;
            tiles.push_back(tile);
        }
    }
    return tiles;
}

// Interleaved linear-light RGB from app::dense::LevelView, as the evidence builder's
// channel-planar (3, H, W) input.
std::vector<float> planarRgb(const dense::LevelView& view)
{
    const std::int64_t width = view.camera.width;
    const std::int64_t height = view.camera.height;
    const auto expected = static_cast<std::size_t>(width * height * 3);
    if (view.rgb.size() != expected) {
        throw std::runtime_error("The level view of " + view.name +
                                 " does not hold 3 floats per pixel.");
    }
    std::vector<float> values(expected);
    for (std::int64_t channel = 0; channel < 3; ++channel) {
        for (std::int64_t y = 0; y < height; ++y) {
            for (std::int64_t x = 0; x < width; ++x) {
                values[static_cast<std::size_t>((channel * height + y) * width + x)] =
                    view.rgb[static_cast<std::size_t>((y * width + x) * 3 + channel)];
            }
        }
    }
    return values;
}

struct Loaded {
    arcmesh::ColmapModel model;
    artifacts::DepthArtifact baseline;
    dense::LevelView reference;
    dense::LevelView source;
    Tensor sourceRgb; // (3, Hs, Ws), no tape: the evidence copies it only if it must
    std::vector<Tile> tiles;
};

Loaded loadInputs(const fs::path& modelDirectory, const fs::path& imagesDirectory,
                  const fs::path& baselinePath, std::uint64_t sourceId)
{
    if (artifacts::fileBytes(baselinePath) > kMaximumArtifactBytes) {
        throw std::runtime_error("The baseline depth exceeds the 16 MiB pilot limit.");
    }
    Loaded loaded;
    loaded.baseline = artifacts::readDepth(baselinePath);
    if (!std::isfinite(loaded.baseline.scale) || !(loaded.baseline.scale > 0.0)) {
        throw std::runtime_error("The baseline depth has no usable pyramid scale.");
    }
    if (loaded.baseline.camera.id != loaded.baseline.viewId) {
        throw std::runtime_error("The baseline depth artifact does not match its own view ID.");
    }
    // The nearest depth a valid classical pixel can carry is the camera's projectable
    // floor; anything at or below it could not survive the refiner's recurrence.
    for (const SweepPixel& pixel : loaded.baseline.pixels) {
        if (!pixel.valid) {
            continue;
        }
        if (!std::isfinite(pixel.depth) || !(pixel.depth > arcmesh::minimumCameraDepth)) {
            throw std::runtime_error("The baseline depth holds a valid pixel without a positive "
                                     "finite camera-z depth; refusing to guess.");
        }
    }

    loaded.model = arcmesh::loadColmapTextModel(modelDirectory);
    const auto referenceIt = loaded.model.images.find(loaded.baseline.viewId);
    if (referenceIt == loaded.model.images.end()) {
        throw std::runtime_error("The model has no image " +
                                 std::to_string(loaded.baseline.viewId) +
                                 " for the baseline depth.");
    }
    loaded.reference =
        dense::loadLevelView(loaded.model, referenceIt->second, imagesDirectory,
                             loaded.baseline.scale);
    requireMatchingCamera(loaded.baseline.camera, loaded.reference.camera, "reference level view");
    if (std::fabs(loaded.reference.scale - loaded.baseline.scale) > 1e-9) {
        throw std::runtime_error("The reference level scale " +
                                 std::to_string(loaded.reference.scale) +
                                 " is not the artifact scale " +
                                 std::to_string(loaded.baseline.scale) + ".");
    }
    const auto levelWidth = static_cast<std::int64_t>(loaded.reference.camera.width);
    const auto levelHeight = static_cast<std::int64_t>(loaded.reference.camera.height);
    if (levelWidth > static_cast<std::int64_t>(kMaximumLevelExtent) ||
        levelHeight > static_cast<std::int64_t>(kMaximumLevelExtent) ||
        static_cast<std::uint64_t>(levelWidth * levelHeight) > kMaximumLevelPixels) {
        throw std::runtime_error("The reference level " + std::to_string(levelWidth) + "x" +
                                 std::to_string(levelHeight) +
                                 " exceeds the pilot's input cap; use a coarser pyramid level.");
    }

    if (sourceId == loaded.baseline.viewId) {
        throw std::runtime_error("The source view must differ from the reference view.");
    }
    const auto sourceIt = loaded.model.images.find(sourceId);
    if (sourceIt == loaded.model.images.end()) {
        throw std::runtime_error("The model has no image " + std::to_string(sourceId) +
                                 " for the requested source view.");
    }
    loaded.source = dense::loadLevelView(loaded.model, sourceIt->second, imagesDirectory,
                                         loaded.baseline.scale);
    const auto sourceWidth = static_cast<std::uint64_t>(loaded.source.camera.width);
    const auto sourceHeight = static_cast<std::uint64_t>(loaded.source.camera.height);
    if (sourceWidth > kMaximumLevelExtent || sourceHeight > kMaximumLevelExtent ||
        sourceWidth * sourceHeight > kMaximumLevelPixels) {
        throw std::runtime_error("The source level exceeds the pilot's input cap.");
    }
    // The source may be a full scaled image; the evidence warps it, so it only needs to
    // be a finite in-range RGB grid on its own camera.
    loaded.sourceRgb = Tensor::fromData(
        Shape{3, static_cast<std::int64_t>(sourceHeight), static_cast<std::int64_t>(sourceWidth)},
        planarRgb(loaded.source));
    loaded.tiles = planTiles(levelWidth, levelHeight);
    return loaded;
}

// The prior is the filtered label set derived from this very baseline; a prior from
// another sweep, another grid or another camera would train the pilot on a claim the
// baseline cannot support.
void requirePriorMatchesBaseline(const artifacts::DepthArtifact& baseline,
                                 const artifacts::DepthArtifact& prior)
{
    if (prior.viewId != baseline.viewId) {
        throw std::runtime_error("The prior belongs to view " + std::to_string(prior.viewId) +
                                 ", not to the baseline view " +
                                 std::to_string(baseline.viewId) + ".");
    }
    requireMatchingCamera(baseline.camera, prior.camera, "prior");
    if (std::fabs(prior.scale - baseline.scale) > 1e-9) {
        throw std::runtime_error("The prior scale does not match the baseline scale.");
    }
    std::size_t retained = 0;
    for (std::size_t index = 0; index < prior.pixels.size(); ++index) {
        const SweepPixel& label = prior.pixels[index];
        if (!label.valid) {
            continue;
        }
        ++retained;
        const SweepPixel& pixel = baseline.pixels[index];
        if (!pixel.valid) {
            throw std::runtime_error("The prior retains a label at element " +
                                     std::to_string(index) +
                                     " where the baseline has no depth; it was not derived from "
                                     "this baseline.");
        }
        if (!std::isfinite(label.depth) ||
            std::fabs(label.depth - pixel.depth) > 1e-6 * std::max(1.0, std::fabs(pixel.depth))) {
            throw std::runtime_error("The prior label at element " + std::to_string(index) +
                                     " does not match the baseline depth.");
        }
    }
    if (retained == 0) {
        throw std::runtime_error("The prior retains no labels, so there is nothing to train on.");
    }
}

std::size_t corePriorPixels(const Tile& tile, const std::vector<SweepPixel>& prior,
                            std::int64_t levelWidth)
{
    std::size_t count = 0;
    for (std::int64_t y = 0; y < tile.coreHeight; ++y) {
        for (std::int64_t x = 0; x < tile.coreWidth; ++x) {
            const auto index = static_cast<std::size_t>((tile.y0 + y) * levelWidth + (tile.x0 + x));
            count += prior[index].valid ? 1 : 0;
        }
    }
    return count;
}

struct TileTensors {
    Tensor evidence;      // (6, h, w), unsupported samples read zero
    Tensor refinerDepth;  // (h, w), strictly positive for the recurrence
};

TileTensors buildTileTensors(const Tile& tile, const dense::LevelView& reference,
                             const std::vector<SweepPixel>& baseline, const Tensor& sourceRgb,
                             const Camera& sourceCamera, float proposalScale)
{
    const std::int64_t levelWidth = reference.camera.width;
    const std::int64_t width = tile.width();
    const std::int64_t height = tile.height();
    const std::int64_t paddedX = tile.paddedX();
    const std::int64_t paddedY = tile.paddedY();
    std::vector<float> referenceChw(static_cast<std::size_t>(3 * width * height));
    std::vector<float> observation(static_cast<std::size_t>(width * height));
    std::vector<float> proposal(static_cast<std::size_t>(width * height));
    for (std::int64_t channel = 0; channel < 3; ++channel) {
        for (std::int64_t y = 0; y < height; ++y) {
            for (std::int64_t x = 0; x < width; ++x) {
                const auto level = static_cast<std::size_t>(
                    ((paddedY + y) * levelWidth + (paddedX + x)) * 3 + channel);
                referenceChw[static_cast<std::size_t>((channel * height + y) * width + x)] =
                    reference.rgb[level];
            }
        }
    }
    for (std::int64_t y = 0; y < height; ++y) {
        for (std::int64_t x = 0; x < width; ++x) {
            const auto level = static_cast<std::size_t>((paddedY + y) * levelWidth + (paddedX + x));
            const SweepPixel& pixel = baseline[level];
            const auto local = static_cast<std::size_t>(y * width + x);
            // A missing baseline depth stays a zero here, which is what the warp masks;
            // only the refiner's own input gets the positive placeholder, and the result
            // of that pixel is discarded when the core is written back.
            observation[local] = pixel.valid ? static_cast<float>(pixel.depth) : 0.0f;
            proposal[local] = pixel.valid ? static_cast<float>(pixel.depth) * proposalScale
                                          : kPlaceholderDepth;
        }
    }
    Camera tileCamera = reference.camera;
    tileCamera.intrinsics = arcmesh::croppedIntrinsics(
        reference.camera.intrinsics, static_cast<double>(paddedX), static_cast<double>(paddedY));
    tileCamera.width = static_cast<std::uint32_t>(width);
    tileCamera.height = static_cast<std::uint32_t>(height);

    TileTensors tensors;
    tensors.evidence = arcmesh::nn::buildStereoEvidence(
        Tensor::fromData(Shape{3, height, width}, std::move(referenceChw)), sourceRgb,
        Tensor::fromData(Shape{height, width}, std::move(observation)), tileCamera, sourceCamera);
    tensors.refinerDepth = Tensor::fromData(Shape{height, width}, std::move(proposal));
    return tensors;
}

struct LabelTensors {
    Tensor labels; // (h, w) positive wherever the mask is one
    Tensor mask;   // (h, w) 1 inside the labelled core
    std::size_t pixels = 0;
};

LabelTensors buildLabelTensors(const Tile& tile, const std::vector<SweepPixel>& prior,
                               std::int64_t levelWidth)
{
    const std::int64_t width = tile.width();
    const std::int64_t height = tile.height();
    std::vector<float> labels(static_cast<std::size_t>(width * height), kPlaceholderDepth);
    std::vector<float> mask(static_cast<std::size_t>(width * height), 0.0f);
    LabelTensors tensors;
    for (std::int64_t y = 0; y < tile.coreHeight; ++y) {
        for (std::int64_t x = 0; x < tile.coreWidth; ++x) {
            const auto level = static_cast<std::size_t>((tile.y0 + y) * levelWidth + (tile.x0 + x));
            const SweepPixel& label = prior[level];
            if (!label.valid) {
                continue;
            }
            const auto local = static_cast<std::size_t>(((y + kHalo) * width) + x + kHalo);
            labels[local] = static_cast<float>(label.depth);
            mask[local] = 1.0f;
            ++tensors.pixels;
        }
    }
    if (tensors.pixels < kMinimumPriorPixels) {
        throw std::runtime_error("A training core lost its pseudo labels.");
    }
    tensors.labels = Tensor::fromData(Shape{height, width}, std::move(labels));
    tensors.mask = Tensor::fromData(Shape{height, width}, std::move(mask));
    return tensors;
}

// Mean squared relative depth residual over the selected core's filtered pseudo labels,
// built from the existing op set so the gradient is the tensor core's. The residual is
// bounded by construction - the recurrence moves log-depth by at most 0.2 and the
// proposal by 8% - so no clamp stands between the label and the loss.
arcmesh::nn::Tensor labelObjective(const Tensor& refined, const Tensor& labels,
                                   const Tensor& mask, std::size_t pixels)
{
    const Tensor relative = arcmesh::nn::div(refined, labels);
    const Tensor residual = arcmesh::nn::sub(relative, 1.0f);
    const Tensor squared = arcmesh::nn::mul(residual, residual);
    return arcmesh::nn::div(arcmesh::nn::sum(arcmesh::nn::mul(squared, mask)),
                            static_cast<float>(pixels));
}

void writeWeights(const fs::path& file, const std::vector<Tensor*>& parameters,
                  std::uint64_t completedSteps)
{
    const fs::path temporary = fs::path(file).concat(L".tmp");
    {
        auto stream = output(temporary);
        stream << "{\"format\":\"" << kWeightsFormat << "\",\"schema_version\":"
               << kWeightsSchemaVersion << ",\"evidence_channels\":"
               << StereoRefiner::kEvidenceChannels << ",\"hidden_channels\":"
               << StereoRefiner::kHiddenChannels << ",\"kernel_extent\":"
               << StereoRefiner::kKernelExtent << ",\"update_steps\":"
               << StereoRefiner::kUpdateSteps << ",\"completed_steps\":" << completedSteps
               << ",\"parameters\":[";
        for (std::size_t index = 0; index < parameters.size(); ++index) {
            const Tensor& parameter = *parameters[index];
            if (parameter.numel() != kParameterLengths[index]) {
                throw std::runtime_error("A refiner parameter does not have its schema length.");
            }
            if (index != 0) {
                stream << ',';
            }
            stream << '[';
            for (std::int64_t element = 0; element < parameter.numel(); ++element) {
                const float value = parameter.atLinear(element);
                if (!std::isfinite(value)) {
                    throw std::runtime_error("Refusing to write a non-finite weight.");
                }
                if (element != 0) {
                    stream << ',';
                }
                stream << value;
            }
            stream << ']';
        }
        stream << "]}\n";
        stream.close();
    }
    std::filesystem::rename(temporary, file);
}

// Reads the snapshot back strictly: one complete JSON document, the schema this build
// understands, every parameter array at its schema length, every value finite. A
// truncated or foreign file is an error naming the file, never a partial network.
std::uint64_t readWeights(const fs::path& file, const std::vector<Tensor*>& parameters)
{
    if (artifacts::fileBytes(file) > kMaximumWeightsBytes) {
        throw std::runtime_error("The weight snapshot exceeds the 4 MiB pilot limit.");
    }
    std::ifstream stream(file, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot read " + file.generic_string());
    }
    const std::string text((std::istreambuf_iterator<char>(stream)),
                           std::istreambuf_iterator<char>());
    if (stream.bad()) {
        throw std::runtime_error("cannot read " + file.generic_string());
    }
    json::JsonValue document;
    json::JsonReader reader(text);
    if (!reader.parse(document)) {
        throw std::runtime_error("Corrupt weights: " + file.generic_string() +
                                 " is not one complete JSON document.");
    }
    using Kind = json::JsonValue::Kind;
    if (document.kind != Kind::object) {
        throw std::runtime_error("Corrupt weights: the document is not an object.");
    }
    const auto number = [&document](std::string_view name, double expected, const char* what) {
        const json::JsonValue* member = document.member(name);
        if (member == nullptr || member->kind != Kind::number || member->number != expected) {
            throw std::runtime_error(std::string("Corrupt weights: ") + what +
                                     " does not match this build's schema.");
        }
    };
    const json::JsonValue* format = document.member("format");
    if (format == nullptr || format->kind != Kind::string ||
        format->text != std::string(kWeightsFormat)) {
        throw std::runtime_error("Corrupt weights: the format tag is not " +
                                 std::string(kWeightsFormat) + ".");
    }
    number("schema_version", static_cast<double>(kWeightsSchemaVersion), "the schema version");
    number("evidence_channels", static_cast<double>(StereoRefiner::kEvidenceChannels),
           "the evidence channel count");
    number("hidden_channels", static_cast<double>(StereoRefiner::kHiddenChannels),
           "the hidden channel count");
    number("kernel_extent", static_cast<double>(StereoRefiner::kKernelExtent),
           "the kernel extent");
    number("update_steps", static_cast<double>(StereoRefiner::kUpdateSteps), "the update steps");
    const json::JsonValue* completed = document.member("completed_steps");
    if (completed == nullptr || completed->kind != Kind::number ||
        !std::isfinite(completed->number) || completed->number < 1.0 ||
        completed->number > static_cast<double>(std::numeric_limits<std::uint64_t>::max())) {
        throw std::runtime_error("Corrupt weights: the completed step count is not usable.");
    }
    const json::JsonValue* arrays = document.member("parameters");
    if (arrays == nullptr || arrays->kind != Kind::array ||
        arrays->items.size() != parameters.size()) {
        throw std::runtime_error("Corrupt weights: the parameter list is not the four tensors this "
                                 "build expects.");
    }
    for (std::size_t index = 0; index < parameters.size(); ++index) {
        const json::JsonValue& values = arrays->items[index];
        if (values.kind != Kind::array ||
            values.items.size() != static_cast<std::size_t>(parameters[index]->numel()) ||
            parameters[index]->numel() != kParameterLengths[index]) {
            throw std::runtime_error("Corrupt weights: parameter " + std::to_string(index) +
                                     " does not have its schema length.");
        }
        for (std::size_t element = 0; element < values.items.size(); ++element) {
            const json::JsonValue& value = values.items[element];
            if (value.kind != Kind::number || !std::isfinite(value.number) ||
                std::fabs(value.number) > static_cast<double>(std::numeric_limits<float>::max())) {
                throw std::runtime_error("Corrupt weights: parameter " + std::to_string(index) +
                                         " holds a value that is not a finite float.");
            }
            parameters[index]->atMutableLinear(static_cast<std::int64_t>(element)) =
                static_cast<float>(value.number);
        }
    }
    return static_cast<std::uint64_t>(completed->number);
}

int runTrain(const fs::path& modelDirectory, const fs::path& imagesDirectory,
             const fs::path& baselinePath, const fs::path& priorPath, std::uint64_t sourceId,
             const fs::path& runDirectory, std::uint32_t requestedSteps,
             std::uint32_t maximumSeconds)
{
    if (!fs::create_directory(runDirectory)) {
        throw std::runtime_error("The pilot run directory must be new.");
    }
    Loaded loaded = loadInputs(modelDirectory, imagesDirectory, baselinePath, sourceId);
    if (artifacts::fileBytes(priorPath) > kMaximumArtifactBytes) {
        throw std::runtime_error("The prior depth exceeds the 16 MiB pilot limit.");
    }
    const artifacts::DepthArtifact prior = artifacts::readDepth(priorPath);
    requirePriorMatchesBaseline(loaded.baseline, prior);

    const auto levelWidth = static_cast<std::int64_t>(loaded.reference.camera.width);
    std::size_t priorPixels = 0;
    for (const SweepPixel& pixel : prior.pixels) {
        priorPixels += pixel.valid ? 1 : 0;
    }
    std::vector<std::size_t> eligible;
    std::size_t eligiblePixels = 0;
    for (std::size_t index = 0; index < loaded.tiles.size(); ++index) {
        const std::size_t count = corePriorPixels(loaded.tiles[index], prior.pixels, levelWidth);
        if (count >= kMinimumPriorPixels) {
            eligible.push_back(index);
            eligiblePixels += count;
        }
    }
    if (eligible.empty()) {
        throw std::runtime_error("No " + std::to_string(kCoreExtent) + "x" +
                                 std::to_string(kCoreExtent) + " core holds " +
                                 std::to_string(kMinimumPriorPixels) + " valid prior pixels.");
    }

    const arcmesh::DeviceDiscovery discovery = arcmesh::discoverArcDevices();
    if (!discovery.selected) {
        throw std::runtime_error("Stereo refiner training requires exactly one Arc A770 on Level "
                                 "Zero; discovery found none or more than one candidate.");
    }
    arcmesh::DeviceContext context(discovery.selected->device,
                                   arcmesh::MemoryLimits{.ownedBytes = 64u << 20});
    StereoRefiner refiner(kTrainingSeed);
    const std::vector<Tensor*> parameters = refiner.parameters();
    arcmesh::nn::AdamW optimizer(
        arcmesh::nn::AdamWOptions{.learningRate = kLearningRate, .weightDecay = 0.0f});

    // A fixed permutation of the eligible cores, walked once per pass: deterministic from
    // the seed, and no core is sampled more often than another.
    std::mt19937 engine(kTrainingSeed);
    std::shuffle(eligible.begin(), eligible.end(), engine);

    auto losses = output(runDirectory / "train.csv");
    losses << "seed,step,proposal_scale,wall_seconds,peak_owned_bytes,eligible_cores,cores,loss\n";
    const auto start = Clock::now();
    const auto deadline = start + std::chrono::seconds(maximumSeconds);
    double firstLoss = 0.0;
    double lastLoss = 0.0;
    for (std::uint32_t step = 0; step < requestedSteps && Clock::now() < deadline; ++step) {
        const Tile& tile = loaded.tiles[eligible[step % eligible.size()]];
        const float proposalScale = kProposalScales[step % 3];
        TileTensors tensors =
            buildTileTensors(tile, loaded.reference, loaded.baseline.pixels, loaded.sourceRgb,
                             loaded.source.camera, proposalScale);
        const LabelTensors labels = buildLabelTensors(tile, prior.pixels, levelWidth);
        arcmesh::nn::zeroGrad(parameters);
        const float loss = arcmesh::differentiateStereoGpu(
            context, tensors.evidence, tensors.refinerDepth, refiner,
            [&labels](const Tensor& refined) {
                return labelObjective(refined, labels.labels, labels.mask, labels.pixels);
            });
        if (!std::isfinite(loss)) {
            throw std::runtime_error("Non-finite stereo loss; the step was not applied.");
        }
        optimizer.step(parameters);
        if (optimizer.steps() == 1) {
            firstLoss = loss;
        }
        lastLoss = loss;
        const double wall = std::chrono::duration<double>(Clock::now() - start).count();
        const auto memory = context.memoryStats();
        losses << kTrainingSeed << ',' << optimizer.steps() << ',' << proposalScale << ',' << wall
               << ',' << memory.peakOwnedBytes << ',' << eligible.size() << ','
               << loaded.tiles.size() << ',' << loss << '\n';
        pauseForDesktop();
    }
    const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    losses.close();
    const auto memory = context.memoryStats();
    if (optimizer.steps() == 0) {
        throw std::runtime_error("The wall cap expired before one optimizer step; no snapshot was "
                                 "written.");
    }
    const fs::path weights = runDirectory / "weights.json";
    writeWeights(weights, parameters, optimizer.steps());

    auto summary = output(runDirectory / "summary.json");
    summary << "{\"schema_version\":1,\"mode\":\"train\",\"seed\":" << kTrainingSeed
            << ",\"learning_rate\":" << kLearningRate << ",\"proposal_scales\":["
            << kProposalScales[0] << ',' << kProposalScales[1] << ',' << kProposalScales[2] << ']'
            << ",\"core_extent\":" << kCoreExtent << ",\"halo\":" << kHalo
            << ",\"tile_extent\":" << kTileExtent << ",\"samples_per_core\":"
            << kMinimumPriorPixels << ",\"requested_steps\":" << requestedSteps
            << ",\"completed_steps\":" << optimizer.steps() << ",\"wall_seconds\":" << elapsed
            << ",\"peak_owned_bytes\":" << memory.peakOwnedBytes
            << ",\"owned_budget_bytes\":" << (64u << 20) << ",\"cores\":" << loaded.tiles.size()
            << ",\"eligible_cores\":" << eligible.size() << ",\"eligible_core_fraction\":"
            << (static_cast<double>(eligible.size()) / static_cast<double>(loaded.tiles.size()))
            << ",\"baseline_valid\":"
            << std::count_if(loaded.baseline.pixels.begin(), loaded.baseline.pixels.end(),
                             [](const SweepPixel& pixel) { return pixel.valid; })
            << ",\"prior_valid\":" << priorPixels << ",\"eligible_prior_pixels\":" << eligiblePixels
            << ",\"first_loss\":" << firstLoss << ",\"last_loss\":" << lastLoss
            << ",\"reference_view\":" << loaded.baseline.viewId << ",\"source_view\":" << sourceId
            << ",\"level_scale\":" << loaded.baseline.scale
            << ",\"level_width\":" << loaded.reference.camera.width
            << ",\"level_height\":" << loaded.reference.camera.height
            << ",\"weights\":\"weights.json\",\"weights_sha256\":\""
            << artifacts::fileSha256(weights) << "\""
            << ",\"limits\":[\"one training pair\",\"513-parameter refiner\","
               "\"no relabelling\",\"holdout scored externally\"]}\n";
    summary.close();

    std::cout << "T032 stereo pilot: " << optimizer.steps() << '/' << requestedSteps
              << " steps on view " << loaded.baseline.viewId << " from view " << sourceId
              << ", eligible cores " << eligible.size() << '/' << loaded.tiles.size()
              << ", loss " << firstLoss << " -> " << lastLoss << ", " << elapsed << " s, peak "
              << memory.peakOwnedBytes << " bytes owned.\n";
    return optimizer.steps() == requestedSteps ? 0 : 3;
}

int runPredict(const fs::path& modelDirectory, const fs::path& imagesDirectory,
               const fs::path& baselinePath, std::uint64_t sourceId, const fs::path& weightsPath,
               const fs::path& runDirectory)
{
    if (!fs::create_directory(runDirectory)) {
        throw std::runtime_error("The pilot run directory must be new.");
    }
    Loaded loaded = loadInputs(modelDirectory, imagesDirectory, baselinePath, sourceId);

    const arcmesh::DeviceDiscovery discovery = arcmesh::discoverArcDevices();
    if (!discovery.selected) {
        throw std::runtime_error("Stereo refiner prediction requires exactly one Arc A770 on Level "
                                 "Zero; discovery found none or more than one candidate.");
    }
    arcmesh::DeviceContext context(discovery.selected->device,
                                   arcmesh::MemoryLimits{.ownedBytes = 64u << 20});
    StereoRefiner refiner(kTrainingSeed);
    const std::vector<Tensor*> parameters = refiner.parameters();
    const std::uint64_t trainedSteps = readWeights(weightsPath, parameters);

    const auto start = Clock::now();
    std::size_t baselineValid = 0;
    std::size_t refinedValid = 0;
    std::size_t refinedPixels = 0;
    std::size_t holesPreserved = 0;
    const std::int64_t levelWidth = loaded.reference.camera.width;
    artifacts::DepthArtifact refined = loaded.baseline;
    for (const Tile& tile : loaded.tiles) {
        TileTensors tensors = buildTileTensors(tile, loaded.reference, loaded.baseline.pixels,
                                               loaded.sourceRgb, loaded.source.camera, 1.0f);
        const Tensor result =
            arcmesh::refineStereoGpu(context, tensors.evidence, tensors.refinerDepth, refiner);
        for (std::int64_t y = 0; y < tile.coreHeight; ++y) {
            for (std::int64_t x = 0; x < tile.coreWidth; ++x) {
                const auto index =
                    static_cast<std::size_t>((tile.y0 + y) * levelWidth + (tile.x0 + x));
                const SweepPixel& pixel = loaded.baseline.pixels[index];
                if (!pixel.valid) {
                    ++holesPreserved; // the placeholder result is never written back
                    continue;
                }
                const auto local =
                    static_cast<std::size_t>(((y + kHalo) * tile.width()) + x + kHalo);
                const float value = result.atLinear(static_cast<std::int64_t>(local));
                if (!std::isfinite(value) || !(value > 0.0f)) {
                    throw std::runtime_error("The refiner produced a depth that is not a positive "
                                             "camera-z value at element " +
                                             std::to_string(index) + ".");
                }
                refined.pixels[index].depth = static_cast<double>(value);
                refined.pixels[index].inverseDepth = 1.0 / static_cast<double>(value);
                ++refinedPixels;
            }
        }
        pauseForDesktop();
    }
    for (const SweepPixel& pixel : loaded.baseline.pixels) {
        baselineValid += pixel.valid ? 1 : 0;
    }
    for (const SweepPixel& pixel : refined.pixels) {
        refinedValid += pixel.valid ? 1 : 0;
    }
    // The validity flags are copied, never decided here: a classical hole stays a hole,
    // and the tile frame the two padded convolutions cannot reach keeps the baseline
    // depth it already had. Both are reported rather than papered over.
    if (refinedValid != baselineValid || refinedPixels > baselineValid) {
        throw std::logic_error("The refined map changed a pixel's validity; the pilot must not "
                               "fill a classical hole.");
    }
    const std::size_t holesFilled = 0;
    const std::size_t framePixels = baselineValid - refinedPixels;
    const std::uint64_t gridPixels =
        static_cast<std::uint64_t>(loaded.baseline.camera.width) * loaded.baseline.camera.height;
    const std::uint64_t baselineInvalid = gridPixels - baselineValid;
    if (baselineValid == 0) {
        throw std::runtime_error("The baseline has no valid depth, so there is nothing to refine.");
    }

    artifacts::writeDepth(runDirectory / "refined.depth", refined);
    {
        auto csv = output(runDirectory / "depth.csv");
        csv << "x,y,baseline_z,refined_z,valid\n";
        for (std::uint32_t y = 0; y < loaded.baseline.camera.height; ++y) {
            for (std::uint32_t x = 0; x < loaded.baseline.camera.width; ++x) {
                const auto index = static_cast<std::size_t>(y) * loaded.baseline.camera.width + x;
                const SweepPixel& base = loaded.baseline.pixels[index];
                const SweepPixel& value = refined.pixels[index];
                csv << x << ',' << y << ',' << base.depth << ',' << value.depth << ','
                    << (base.valid ? 1 : 0) << '\n';
            }
        }
        csv.close();
    }
    const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    const auto memory = context.memoryStats();

    auto summary = output(runDirectory / "summary.json");
    summary << "{\"schema_version\":1,\"mode\":\"predict\",\"trained_steps\":" << trainedSteps
            << ",\"reference_view\":" << loaded.baseline.viewId << ",\"source_view\":" << sourceId
            << ",\"level_scale\":" << loaded.baseline.scale
            << ",\"level_width\":" << loaded.baseline.camera.width
            << ",\"level_height\":" << loaded.baseline.camera.height
            << ",\"cores\":" << loaded.tiles.size() << ",\"pixels\":"
            << static_cast<std::uint64_t>(loaded.baseline.camera.width) *
                   loaded.baseline.camera.height
            << ",\"baseline_invalid\":" << baselineInvalid
            << ",\"baseline_valid\":" << baselineValid << ",\"refined_valid\":" << refinedValid
            << ",\"refined_pixels\":" << refinedPixels << ",\"frame_pixels\":" << framePixels
            << ",\"holes\":" << holesPreserved << ",\"holes_preserved\":" << holesPreserved
            << ",\"holes_filled\":" << holesFilled << ",\"coverage\":"
            << (static_cast<double>(refinedPixels) / static_cast<double>(baselineValid))
            << ",\"wall_seconds\":" << elapsed << ",\"peak_owned_bytes\":" << memory.peakOwnedBytes
            << ",\"owned_budget_bytes\":" << (64u << 20) << ",\"weights_sha256\":\""
            << artifacts::fileSha256(weightsPath) << "\",\"refined_sha256\":\""
            << artifacts::fileSha256(runDirectory / "refined.depth") << "\""
            << ",\"limits\":[\"one training pair\",\"513-parameter refiner\","
               "\"no relabelling\",\"no independent geometry claim\","
               "\"2-pixel frame left at the baseline depth\",\"holdout scored externally\"]}\n";
    summary.close();

    std::cout << "T032 stereo prediction: view " << loaded.baseline.viewId << " from view "
              << sourceId << ", " << refinedPixels << '/' << baselineValid
              << " baseline-valid pixels refined (coverage "
              << (static_cast<double>(refinedPixels) / static_cast<double>(baselineValid))
              << "), " << framePixels << " frame pixels left at baseline, " << holesPreserved
              << " holes preserved and " << holesFilled << " filled, " << elapsed << " s, peak "
              << memory.peakOwnedBytes << " bytes owned.\n";
    return 0;
}

} // namespace

int wmain(int argc, wchar_t* argv[])
{
    if (argc < 2) {
        usage();
        return 2;
    }
    const std::wstring_view mode(argv[1]);
    try {
        if (mode == L"train") {
            if (argc != 10) {
                usage();
                return 2;
            }
            return runTrain(fs::path(argv[2]), fs::path(argv[3]), fs::path(argv[4]),
                            fs::path(argv[5]), imageId(argv[6]), fs::path(argv[7]),
                            boundedInteger(argv[8], kMaximumSteps),
                            boundedInteger(argv[9], kMaximumTrainSeconds));
        }
        if (mode == L"predict") {
            if (argc != 8) {
                usage();
                return 2;
            }
            return runPredict(fs::path(argv[2]), fs::path(argv[3]), fs::path(argv[4]),
                              imageId(argv[5]), fs::path(argv[6]), fs::path(argv[7]));
        }
        usage();
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "Stereo pilot: " << error.what() << '\n';
        return 1;
    }
}
