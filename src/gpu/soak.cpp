#include "soak.h"
#include "runtime.h"

namespace arcmesh {
namespace {

using Word = std::uint32_t;
constexpr std::size_t baseCount = 1 << 20;
constexpr Word rounds = 6;

sycl::device selectDevice()
{
    auto inventory = discoverArcDevices();
    if (!inventory.selected) {
        throw std::runtime_error("GPU soak requires one visible Arc A770 on Level Zero.");
    }
    return inventory.selected->device;
}

Word mix(Word value, Word neighbor, Word round)
{
    return (value ^ (neighbor + 0x9e3779b9U + round)) * 1664525U + 1013904223U;
}

} // namespace

struct SoakGpu::Impl {
    DeviceContext context{selectDevice()};
    std::vector<Word> input;
    std::vector<Word> expected;
    std::vector<Word> scratch;
    std::vector<Word> actual;
};

SoakGpu::SoakGpu() : impl_(std::make_unique<Impl>()) {}
SoakGpu::~SoakGpu() = default;

SoakWork SoakGpu::step(std::uint32_t index, std::uint64_t digest)
{
    auto& [context, input, expected, scratch, actual] = *impl_;
    const auto count = baseCount + (index % 4) * (baseCount / 2) + 3;
    input.resize(count);
    expected.resize(count);
    scratch.resize(count);
    actual.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        input[i] = static_cast<Word>(i) * 2654435761U + index * 2246822519U;
    }
    expected = input;
    for (Word round = 0; round < rounds; ++round) {
        for (std::size_t i = 0; i < count; ++i) {
            const auto neighbor = i + 1 == count ? 0 : i + 1;
            scratch[i] = mix(expected[i], expected[neighbor], round);
        }
        expected.swap(scratch);
    }
    {
        auto source = context.allocate<Word>(count);
        auto destination = context.allocate<Word>(count);
        context.submit([&](sycl::handler& command, Word* data) {
            command.copy(input.data(), data, count);
        }, source);
        for (Word round = 0; round < rounds; ++round) {
            context.submit([=](sycl::handler& command, const Word* in, Word* out) {
                command.parallel_for(sycl::range<1>{count}, [=](sycl::id<1> id) {
                    const auto i = id[0];
                    const auto neighbor = i + 1 == count ? 0 : i + 1;
                    out[i] = mix(in[i], in[neighbor], round);
                });
            }, source, destination);
            std::swap(source, destination);
        }
        auto readback = context.submit([&](sycl::handler& command, const Word* data) {
            command.copy(data, actual.data(), count);
        }, source);
        context.wait(readback);
    }
    context.checkpoint();
    const auto memory = context.memoryStats();
    if (memory.ownedBytes != 0) {
        throw std::runtime_error("GPU soak allocation ledger did not return to zero.");
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (actual[i] != expected[i]) {
            throw std::runtime_error("GPU soak CPU mismatch at step " + std::to_string(index) +
                                     ", element " + std::to_string(i) + ".");
        }
        digest = (digest ^ actual[i]) * 1099511628211ULL;
    }
    return {digest, memory};
}

} // namespace arcmesh
