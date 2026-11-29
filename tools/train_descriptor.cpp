#include "colmap/model.h"
#include "gpu/descriptor.h"
#include "nn/descriptor_data.h"
#include "nn/optim.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {

using namespace arcmesh;
using namespace arcmesh::nn;
using Clock = std::chrono::steady_clock;

constexpr std::uint32_t trainingSeed = 47;
constexpr std::uint32_t evaluationSeed = 173;
constexpr std::size_t batchSize = 16;
// Cover enough view pairs for mapping, rather than only descriptor retrieval.
constexpr std::uint32_t evaluationBatches = 384;
constexpr float temperature = 0.15f;
constexpr float learningRate = 3e-4f;

std::uint32_t boundedInteger(std::wstring_view text, std::uint32_t maximum)
{
    std::uint32_t value = 0;
    for (const wchar_t digit : text) {
        if (digit < L'0' || digit > L'9' || value > maximum / 10) {
            throw std::invalid_argument("Expected a bounded positive integer.");
        }
        value = 10 * value + static_cast<std::uint32_t>(digit - L'0');
    }
    if (value == 0 || value > maximum) {
        throw std::invalid_argument("Pilot step count or time limit is outside its bounds.");
    }
    return value;
}

struct Evaluation {
    double meanLoss = 0;
    std::size_t correct = 0;
    std::size_t queries = 0;
};

float similarity(const Tensor& a, const Tensor& b, std::size_t i, std::size_t j)
{
    constexpr auto width = RgbPatchEncoder::kDescriptorWidth;
    const float* left = a.data() + i * width;
    const float* right = b.data() + j * width;
    float value = 0;
    for (std::int64_t c = 0; c < width; ++c) {
        value += left[c] * right[c];
    }
    return value;
}

Evaluation evaluate(DeviceContext& device, RgbPatchEncoder& encoder,
                    const DescriptorCorpus& corpus, std::ostream& rows, const char* phase)
{
    Evaluation result;
    for (std::uint32_t step = 0; step < evaluationBatches; ++step) {
        const auto batch = corpus.batch(evaluationSeed, step, batchSize);
        const auto first = encodeRgbPatchesGpu(device, batch.first, encoder);
        const auto second = encodeRgbPatchesGpu(device, batch.second, encoder);
        result.meanLoss += symmetricInfoNce(first, second, temperature).item() / evaluationBatches;

        for (std::size_t i = 0; i < batchSize; ++i) {
            const float positive = similarity(first, second, i, i);
            bool firstBest = true;
            bool secondBest = true;
            for (std::size_t j = 0; j < batchSize; ++j) {
                if (i != j) {
                    firstBest &= positive > similarity(first, second, i, j);
                    secondBest &= positive > similarity(first, second, j, i);
                }
            }
            result.correct += static_cast<std::size_t>(firstBest) + static_cast<std::size_t>(secondBest);
            result.queries += 2;

            const auto& [left, right] = batch.keypoints[i];
            rows << phase << ',' << step << ',' << i << ',' << left.imageId << ','
                 << left.point2DIndex << ',' << right.imageId << ',' << right.point2DIndex;
            for (const auto* descriptors : {&first, &second}) {
                for (std::int64_t c = 0; c < RgbPatchEncoder::kDescriptorWidth; ++c) {
                    rows << ',' << descriptors->data()[i * RgbPatchEncoder::kDescriptorWidth + c];
                }
            }
            rows << '\n';
        }
    }
    return result;
}

std::ofstream output(const std::filesystem::path& file)
{
    std::ofstream stream(file, std::ios::binary);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream << std::setprecision(std::numeric_limits<float>::max_digits10);
    return stream;
}

void printEvaluation(std::ostream& out, const Evaluation& value)
{
    out << "{\"mean_loss\":" << value.meanLoss << ",\"rank1_correct\":" << value.correct
        << ",\"queries\":" << value.queries << '}';
}

void saveWeights(const std::filesystem::path& run, const std::vector<Tensor*>& parameters,
                 std::uint64_t completedSteps)
{
    const auto temporary = run / "weights.json.tmp";
    auto file = output(temporary);
    file << "{\"format\":1,\"encoder\":\"rgb_patch_3_8_16\",\"completed_steps\":" << completedSteps
         << ",\"parameters\":[";
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const Tensor& parameter = *parameters[i];
        if (i != 0) {
            file << ',';
        }
        file << '[';
        for (std::int64_t j = 0; j < parameter.numel(); ++j) {
            if (j != 0) {
                file << ',';
            }
            file << parameter.atLinear(j);
        }
        file << ']';
    }
    file << "]}\n";
    file.close();
    std::filesystem::rename(temporary, run / "weights.json");
}

} // namespace

int wmain(int argc, wchar_t* argv[])
{
    if (argc != 8) {
        std::cerr << "Usage: arcmesh_descriptor_pilot TRAIN_MODEL TRAIN_IMAGES DEV_MODEL DEV_IMAGES "
                     "NEW_RUN_DIR STEPS MAX_TRAIN_SECONDS\n";
        return 2;
    }
    try {
        const auto steps = boundedInteger(argv[6], 1000);
        const auto seconds = boundedInteger(argv[7], 180);
        if (std::filesystem::equivalent(argv[1], argv[3]) ||
            std::filesystem::equivalent(argv[2], argv[4])) {
            throw std::invalid_argument("Training and development must use separate captures.");
        }
        const std::filesystem::path run(argv[5]);
        if (!std::filesystem::create_directory(run)) {
            throw std::runtime_error("The pilot run directory must be new.");
        }

        const DescriptorCorpus train(loadColmapTextModel(argv[1]), argv[2]);
        const DescriptorCorpus dev(loadColmapTextModel(argv[3]), argv[4]);
        if (train.imagePairCount(batchSize) == 0 || dev.imagePairCount(batchSize) == 0) {
            throw std::runtime_error("Both captures must have eligible 16-track image pairs.");
        }
        const auto discovery = discoverArcDevices();
        if (!discovery.selected) {
            throw std::runtime_error("Descriptor training requires the A770 on Level Zero.");
        }
        DeviceContext context(discovery.selected->device, MemoryLimits{.ownedBytes = 64u << 20});
        RgbPatchEncoder encoder(trainingSeed);
        auto parameters = encoder.parameters();
        AdamW optimizer(AdamWOptions{.learningRate = learningRate});

        auto pairs = output(run / "dev-descriptors.csv");
        pairs << "phase,batch,row,first_image,first_keypoint,second_image,second_keypoint";
        for (const char* prefix : {"first", "second"}) {
            for (std::int64_t channel = 0; channel < RgbPatchEncoder::kDescriptorWidth; ++channel) {
                pairs << ',' << prefix << '_' << channel;
            }
        }
        pairs << '\n';
        const auto before = evaluate(context, encoder, dev, pairs, "untrained");
        pairs.flush();
        auto losses = output(run / "loss.csv");
        losses << "step,loss\n";

        const auto start = Clock::now();
        const auto deadline = start + std::chrono::seconds(seconds);
        for (std::uint32_t step = 0; step < steps && Clock::now() < deadline; ++step) {
            const auto batch = train.batch(trainingSeed, step, batchSize);
            zeroGrad(parameters);
            const float loss = differentiateRgbPatchPairsGpu(
                context, batch.first, batch.second, encoder, temperature);
            if (!std::isfinite(loss)) {
                throw std::runtime_error("Non-finite descriptor loss.");
            }
            optimizer.step(parameters);
            losses << optimizer.steps() << ',' << loss << '\n';
            if (optimizer.steps() % 25 == 0) {
                losses.flush();
            }
            // The GPU gradient call has drained its queue. Leave a host gap
            // before beginning another step on the display adapter.
            std::this_thread::sleep_for(LaunchPacing{}.yieldPerBatch);
        }
        const auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        losses.close();

        const auto after = evaluate(context, encoder, dev, pairs, "trained");
        pairs.close();
        if (optimizer.steps() == steps) {
            saveWeights(run, parameters, optimizer.steps());
        }
        auto report = output(run / "summary.json");
        const auto memory = context.memoryStats();
        report << "{\"training_seed\":" << trainingSeed << ",\"evaluation_seed\":" << evaluationSeed
               << ",\"batch_size\":" << batchSize << ",\"evaluation_batches\":" << evaluationBatches
               << ",\"temperature\":" << temperature << ",\"learning_rate\":" << learningRate
               << ",\"requested_steps\":" << steps << ",\"completed_steps\":" << optimizer.steps()
               << ",\"train_seconds\":" << elapsed << ",\"peak_owned_bytes\":" << memory.peakOwnedBytes
               << ",\"train_tracks\":" << train.eligibleTrackCount()
               << ",\"train_image_pairs\":" << train.imagePairCount(batchSize)
               << ",\"dev_tracks\":" << dev.eligibleTrackCount()
               << ",\"dev_image_pairs\":" << dev.imagePairCount(batchSize)
               << ",\"untrained\":";
        printEvaluation(report, before);
        report << ",\"trained\":";
        printEvaluation(report, after);
        report << "}\n";
        report.close();
        std::cout << "A770 optimizer steps: " << optimizer.steps() << '/' << steps
                  << " in " << elapsed << " s. Development rank-1: " << before.correct << '/'
                  << before.queries << " -> " << after.correct << '/' << after.queries << '\n';
        return optimizer.steps() == steps ? 0 : 3;
    } catch (const std::exception& error) {
        std::cerr << "Descriptor pilot: " << error.what() << '\n';
        return 1;
    }
}
