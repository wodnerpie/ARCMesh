#include "bench_detail.h"

#include <sycl/ext/intel/esimd.hpp>

#include <numeric>

namespace arcmesh {
namespace {

using bench::Events;
using Word = std::uint32_t;

void runCopies(DeviceContext& context, BenchReport& report)
{
    constexpr std::size_t count = 1 << 22;
    constexpr std::uint64_t bytes = count * sizeof(Word);
    std::vector<Word> input(count), readback(count);
    for (std::size_t i = 0; i < count; ++i) {
        input[i] = static_cast<Word>(i) * 2654435761U + 1U;
    }
    auto source = context.allocate<Word>(count);
    auto destination = context.allocate<Word>(count);

    auto& upload = report.cases.emplace_back("copy_h2d", "sycl_usm", std::vector{count}, bytes, 0);
    bench::measure(context, upload, [&] {
        auto event = bench::upload(context, input.data(), source);
        return Events{event, event};
    });
    context.wait(bench::download(context, source, readback.data()));
    bench::check<Word>(upload, input, readback);
    std::ranges::fill(readback, 0);

    auto& download = report.cases.emplace_back("copy_d2h", "sycl_usm", std::vector{count}, bytes, 0);
    bench::measure(context, download, [&] {
        auto event = bench::download(context, source, readback.data());
        return Events{event, event};
    });
    bench::check<Word>(download, input, readback);
    std::ranges::fill(readback, 0);

    auto& copy = report.cases.emplace_back("copy_d2d", "sycl_usm", std::vector{count}, bytes, 0);
    bench::measure(context, copy, [&] {
        auto event = context.submit([&](sycl::handler& command, const Word* from, Word* to) {
            command.copy(from, to, count);
        }, source, destination);
        return Events{event, event};
    });
    context.wait(bench::download(context, destination, readback.data()));
    bench::check<Word>(copy, input, readback);
}

void runReduction(DeviceContext& context, BenchReport& report)
{
    constexpr std::size_t count = (1 << 20) + 3;
    std::vector<Word> input(count);
    for (std::size_t i = 0; i < count; ++i) {
        input[i] = static_cast<Word>(i % 19);
    }
    const Word expected = std::accumulate(input.begin(), input.end(), Word{0});
    Word actual = 0;
    auto data = context.allocate<Word>(count);
    auto output = context.allocate<Word>(1);
    bench::upload(context, input.data(), data);

    auto& result = report.cases.emplace_back("reduce_sum", "sycl_reduction", std::vector{count},
                                             0, count - 1);
    bench::measure(context, result, [&] {
        auto event = context.submit([](sycl::handler& command, const Word* values, Word* sum) {
            auto reduction = sycl::reduction(sum, sycl::plus<Word>{},
                                              sycl::property::reduction::initialize_to_identity{});
            command.parallel_for(sycl::range<1>{count}, reduction,
                [=](sycl::id<1> index, auto& accumulator) { accumulator += values[index]; });
        }, data, output);
        return Events{event, event};
    });
    context.wait(bench::download(context, output, &actual));
    bench::check<Word>(result, {&expected, 1}, {&actual, 1});
}

void runScan(DeviceContext& context, BenchReport& report)
{
    constexpr std::size_t groupSize = 128;
    constexpr std::size_t count = 16381;
    constexpr std::size_t groups = (count + groupSize - 1) / groupSize;
    static_assert(groups <= groupSize);
    std::vector<Word> input(count), expected(count), actual(count);
    for (std::size_t i = 0; i < count; ++i) {
        input[i] = 1 + static_cast<Word>(i % 7);
    }
    std::inclusive_scan(input.begin(), input.end(), expected.begin());
    auto data = context.allocate<Word>(count);
    auto output = context.allocate<Word>(count);
    auto blockTotals = context.allocate<Word>(groups);
    bench::upload(context, input.data(), data);

    auto& result = report.cases.emplace_back("inclusive_scan", "sycl_group_scan",
                                             std::vector{count}, 0, 0);
    bench::measure(context, result, [&] {
        auto first = context.submit([](sycl::handler& command, const Word* values, Word* sums,
                                        Word* totals) {
            command.parallel_for(sycl::nd_range<1>{groups * groupSize, groupSize},
                [=](sycl::nd_item<1> item) {
                    const auto index = item.get_global_linear_id();
                    const Word value = index < count ? values[index] : 0;
                    const auto sum = sycl::inclusive_scan_over_group(item.get_group(), value,
                                                                    sycl::plus<Word>{});
                    if (index < count) {
                        sums[index] = sum;
                    }
                    if (item.get_local_linear_id() == groupSize - 1) {
                        totals[item.get_group_linear_id()] = sum;
                    }
                });
        }, data, output, blockTotals);
        context.submit([](sycl::handler& command, Word* totals) {
            command.parallel_for(sycl::nd_range<1>{groupSize, groupSize},
                [=](sycl::nd_item<1> item) {
                    const auto index = item.get_local_linear_id();
                    const Word value = index < groups ? totals[index] : 0;
                    const auto offset = sycl::exclusive_scan_over_group(item.get_group(), value,
                                                                        sycl::plus<Word>{});
                    if (index < groups) {
                        totals[index] = offset;
                    }
                });
        }, blockTotals);
        auto last = context.submit([](sycl::handler& command, Word* sums, const Word* offsets) {
            command.parallel_for(sycl::range<1>{count}, [=](sycl::id<1> index) {
                sums[index] += offsets[index[0] / groupSize];
            });
        }, output, blockTotals);
        return Events{first, last};
    });
    context.wait(bench::download(context, output, actual.data()));
    bench::check<Word>(result, expected, actual);
}

void runEsimd(DeviceContext& context, const sycl::device& device, BenchReport& report)
{
    if (!device.has(sycl::aspect::ext_intel_esimd)) {
        throw std::runtime_error("The device did not advertise ESIMD support.");
    }
    namespace esimd = sycl::ext::intel::esimd;
    constexpr std::size_t width = 32;
    constexpr std::size_t count = 1 << 20;
    constexpr std::uint64_t traffic = 2 * count * sizeof(Word);
    std::vector<Word> input(count), expected(count), actual(count);
    for (std::size_t i = 0; i < count; ++i) {
        input[i] = static_cast<Word>(i) * 65537U;
        expected[i] = (input[i] ^ 0xA5A5A5A5U) + 17U;
    }
    auto data = context.allocate<Word>(count);
    auto output = context.allocate<Word>(count);
    bench::upload(context, input.data(), data);

    auto& plain = report.cases.emplace_back("block_transform", "sycl_scalar", std::vector{count},
                                            traffic, 0);
    bench::measure(context, plain, [&] {
        auto event = context.submit([](sycl::handler& command, const Word* from, Word* to) {
            command.parallel_for(sycl::range<1>{count}, [=](sycl::id<1> id) {
                to[id] = (from[id] ^ 0xA5A5A5A5U) + 17U;
            });
        }, data, output);
        return Events{event, event};
    });
    context.wait(bench::download(context, output, actual.data()));
    bench::check<Word>(plain, expected, actual);

    // Use a fresh destination so validation cannot read the scalar result.
    output = context.allocate<Word>(count);
    auto& vector = report.cases.emplace_back("block_transform", "esimd_block32",
                                             std::vector{count}, traffic, 0);
    bench::measure(context, vector, [&] {
        auto event = context.submit([](sycl::handler& command, const Word* from, Word* to) {
            command.parallel_for(sycl::range<1>{count / width}, [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
                const auto offset = id[0] * width;
                auto values = esimd::block_load<Word, width>(from + offset, esimd::element_aligned);
                values = (values ^ 0xA5A5A5A5U) + 17U;
                esimd::block_store<Word, width>(to + offset, values, esimd::element_aligned);
            });
        }, data, output);
        return Events{event, event};
    });
    context.wait(bench::download(context, output, actual.data()));
    bench::check<Word>(vector, expected, actual);
}

} // namespace

BenchReport runGpuBenchmarks()
{
    BenchReport report;
    try {
        auto inventory = discoverArcDevices();
        if (!inventory.selected) {
            report.error = "GPU benchmarks require one visible Arc A770 16 GiB on Level Zero; run doctor.";
            return report;
        }
        const auto& device = inventory.selected->device;
        report.device = std::move(inventory.devices[inventory.selected->index]);
        DeviceContext context(device);
        runCopies(context, report);
        runReduction(context, report);
        runScan(context, report);
        runEsimd(context, device, report);
        bench::runMatrixCases(context, device, report);
        context.checkpoint();
        report.memory = context.memoryStats();
        if (report.error.empty() && std::ranges::any_of(report.cases, [](const BenchCase& result) {
                return !result.passed;
            })) {
            report.error = "One or more GPU results did not match the CPU reference.";
        }
    } catch (const std::exception& error) {
        report.error = error.what();
    }
    return report;
}

} // namespace arcmesh
