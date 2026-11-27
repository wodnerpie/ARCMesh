#pragma once

#include "bench.h"
#include "runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace arcmesh::bench {

struct Events {
    sycl::event first;
    sycl::event last;
};

template<class Launch>
void measure(DeviceContext& context, BenchCase& result, Launch launch)
{
    using Clock = std::chrono::steady_clock;
    for (int run = -benchWarmups; run < benchSamples; ++run) {
        const auto wallStart = Clock::now();
        const Events events = launch();
        context.wait(events.last);
        const auto wallTime = std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now() - wallStart).count();
        if (run >= 0) {
            const auto start = events.first.get_profiling_info<
                sycl::info::event_profiling::command_start>();
            const auto end = events.last.get_profiling_info<sycl::info::event_profiling::command_end>();
            if (end <= start || wallTime <= 0) {
                throw std::runtime_error("Benchmark returned an invalid profiling interval.");
            }
            result.samples.push_back({end - start, static_cast<std::uint64_t>(wallTime)});
        }
    }
}

template<class T>
sycl::event upload(DeviceContext& context, const T* input, Buffer<T>& buffer)
{
    return context.submit([&](sycl::handler& command, T* destination) {
        command.copy(input, destination, buffer.size());
    }, buffer);
}

template<class T>
sycl::event download(DeviceContext& context, Buffer<T>& buffer, T* output)
{
    return context.submit([&](sycl::handler& command, const T* source) {
        command.copy(source, output, buffer.size());
    }, buffer);
}

template<class T>
void check(BenchCase& result, std::span<const T> expected, std::span<const T> actual)
{
    result.checkedValues = expected.size();
    result.passed = true;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto error = std::abs(static_cast<double>(expected[i]) - actual[i]);
        if (!std::isfinite(error)) {
            result.passed = false;
        } else {
            result.maxAbsError = std::max(result.maxAbsError, error);
            result.passed = result.passed && error == 0;
        }
    }
}

void runMatrixCases(DeviceContext& context, const sycl::device& device, BenchReport& report);

} // namespace arcmesh::bench
