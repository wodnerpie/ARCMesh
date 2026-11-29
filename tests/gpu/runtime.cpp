#include "gpu/runtime.h"

#include <iostream>
#include <latch>
#include <string_view>
#include <thread>

namespace {

using arcmesh::DeviceContext;
using arcmesh::GpuError;
using arcmesh::GpuErrorCode;
using arcmesh::MemoryLimits;

void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<class Error, class Action>
void expectThrow(Action action)
{
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Expected exception was not thrown.");
}

template<class Action>
void expectGpuError(GpuErrorCode code, Action action, std::string_view message = {})
{
    try {
        action();
    } catch (const GpuError& error) {
        require(error.code() == code, error.what());
        require(std::string_view(error.what()).find(message) != std::string_view::npos, error.what());
        return;
    }
    throw std::runtime_error("Expected GPU error was not thrown.");
}

void testBuffers(const sycl::device& device)
{
    constexpr std::size_t bytesPerPair = 2 * sizeof(int);
    DeviceContext context(device, MemoryLimits{.ownedBytes = bytesPerPair});
    const auto initial = context.memoryStats();
    require(initial.availableBytes == bytesPerPair && initial.wddmBudgetBytes > 0,
            "Failed to sample the local WDDM memory budget.");

    expectThrow<std::invalid_argument>([&] { (void)context.allocate<int>(0); });
    expectThrow<std::overflow_error>([&] {
        (void)context.allocate<int>(std::numeric_limits<std::size_t>::max() / sizeof(int) + 1);
    });
    require(context.memoryStats().peakOwnedBytes == 0, "Invalid allocations changed the ledger.");

    int firstReadback = 0;
    int lastReadback = 0;
    {
        auto source = context.allocate<int>(1);
        auto destination = context.allocate<int>(1);
        expectGpuError(GpuErrorCode::outOfBudget, [&] { (void)context.allocate<int>(1); });
        require(context.memoryStats().ownedBytes == bytesPerPair, "Rejected allocation changed the ledger.");

        context.submit([](sycl::handler& command, int* input) {
            command.fill(input, 23, 1);
        }, source);
        context.submit([](sycl::handler& command, const int* input, int* output) {
            command.single_task([=] { *output = *input * 2; });
        }, source, destination);
        context.submit([&](sycl::handler& command, const int* output) {
            command.copy(output, &firstReadback, 1);
        }, destination);
        context.submit([](sycl::handler& command, int* output) {
            command.single_task([=] { *output += 1; });
        }, destination);
        context.submit([&](sycl::handler& command, const int* output) {
            command.copy(output, &lastReadback, 1);
        }, destination);

        // Replacing the destination must finish all of its work before free.
        destination = std::move(source);
        require(firstReadback == 46 && lastReadback == 47,
                "Replacing an in-flight buffer did not finish its two readbacks.");
        require(source.size() == 0 && destination.size() == 1, "Buffer move did not transfer ownership.");
        expectThrow<std::invalid_argument>([&] {
            context.submit([](sycl::handler& command, int* input) { command.fill(input, 0, 1); }, source);
        });
        auto replacement = context.allocate<int>(1);
        require(context.memoryStats().ownedBytes == bytesPerPair, "Freed budget could not be reused.");
    }

    const auto final = context.memoryStats();
    require(final.ownedBytes == 0 && final.peakOwnedBytes == bytesPerPair, "Incorrect final allocation ledger.");
}

void testWddmLimit(const sycl::device& device)
{
    DeviceContext context(device, MemoryLimits{
        .ownedBytes = 4096, .wddmMarginBytes = std::numeric_limits<std::uint64_t>::max()
    });
    require(context.memoryStats().availableBytes == 0, "WDDM margin underflowed.");
    expectGpuError(GpuErrorCode::outOfBudget, [&] { (void)context.allocate<int>(1); });
    require(context.memoryStats().peakOwnedBytes == 0, "WDDM rejection changed the ledger.");
}

void testConcurrentBudget(const sycl::device& device)
{
    DeviceContext context(device, MemoryLimits{.ownedBytes = sizeof(int)});
    std::latch bothAttempted(2);
    std::array<bool, 2> succeeded{};
    std::array<std::exception_ptr, 2> unexpected{};
    const auto allocate = [&](std::size_t index) {
        std::optional<arcmesh::Buffer<int>> value;
        try {
            value.emplace(context.allocate<int>(1));
            succeeded[index] = true;
        } catch (const GpuError& error) {
            if (error.code() != GpuErrorCode::outOfBudget) {
                unexpected[index] = std::current_exception();
            }
        } catch (...) {
            unexpected[index] = std::current_exception();
        }
        // Hold successful allocations until both threads have tried.
        bothAttempted.count_down();
        bothAttempted.wait();
    };
    // If the second thread cannot start, release the first before joining it.
    std::jthread first(allocate, 0);
    std::jthread second;
    try {
        second = std::jthread(allocate, 1);
    } catch (...) {
        bothAttempted.count_down();
        throw;
    }
    first.join();
    second.join();
    for (const auto& error : unexpected) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
    require(succeeded[0] != succeeded[1], "Concurrent allocations oversubscribed the budget.");
    require(context.memoryStats().ownedBytes == 0, "Concurrent allocation leaked budget.");
}

void testOwnership(const sycl::device& device)
{
    int readback = 0;
    {
        auto buffer = [&] {
            DeviceContext source(device);
            auto value = source.allocate<int>(1);
            source.submit([](sycl::handler& command, int* address) {
                command.fill(address, 19, 1);
            }, value);
            source.submit([&](sycl::handler& command, const int* address) {
                command.copy(address, &readback, 1);
            }, value);
            return value;
        }();
        DeviceContext other(device);
        expectThrow<std::invalid_argument>([&] {
            other.submit([](sycl::handler& command, int* address) { command.fill(address, 0, 1); }, buffer);
        });
    }
    require(readback == 19, "Buffer did not keep its queue alive through destruction.");
}

void testCancellation(const sycl::device& device)
{
    std::stop_source stop;
    DeviceContext context(device, {}, stop.get_token());
    int readback = 0;
    {
        auto value = context.allocate<int>(1);
        context.submit([](sycl::handler& command, int* address) {
            command.fill(address, 41, 1);
        }, value);
        auto copy = context.submit([&](sycl::handler& command, const int* address) {
            command.copy(address, &readback, 1);
        }, value);
        stop.request_stop();

        expectGpuError(GpuErrorCode::cancelled, [&] { context.wait(copy); });
        require(readback == 41, "Cancellation interrupted already-submitted work.");
        expectGpuError(GpuErrorCode::cancelled, [&] { (void)context.allocate<int>(1); });
        expectGpuError(GpuErrorCode::cancelled, [&] {
            context.submit([](sycl::handler& command, int* address) { command.fill(address, 0, 1); }, value);
        });
    }
    require(context.memoryStats().ownedBytes == 0, "Cancelled context leaked a buffer.");
}

void testYieldDrainsBatches(const sycl::device& device)
{
    DeviceContext context(device);
    auto value = context.allocate<int>(1);
    arcmesh::LaunchPacing pacing;
    pacing.maxInflight = 2;
    pacing.yieldPerBatch = std::chrono::microseconds{1500};
    arcmesh::LaunchPacer pacer(64, pacing);

    for (std::size_t submitted = 1; submitted <= 4; ++submitted) {
        require(pacer.next().has_value(), "Expected at least two full paced batches.");
        const int result = static_cast<int>(submitted);
        pacer.complete(context, context.submit([result](sycl::handler& command, int* address) {
            command.single_task([=] { *address = result; });
        }, value));
        if (submitted % pacing.maxInflight == 0) {
            require(context.pacingStats().launches == submitted,
                    "A yielded batch must retire and record all its launches before returning.");
        }
    }
    pacer.drain(context);
}

void testAsyncFailure(const sycl::device& device)
{
    std::stop_source stop;
    DeviceContext context(device, {}, stop.get_token());
    {
        auto buffer = context.allocate<int>(1);
        const auto failed = context.submit([](sycl::handler& command, int*) {
            command.host_task([] { throw std::runtime_error("injected async fault"); });
        }, buffer);
        stop.request_stop();

        expectGpuError(GpuErrorCode::deviceFailed, [&] { context.wait(failed); }, "injected async fault");
    }
    require(context.memoryStats().ownedBytes == 0, "Async error prevented completed buffer cleanup.");
    expectGpuError(GpuErrorCode::deviceFailed, [&] { (void)context.allocate<int>(1); });
    expectGpuError(GpuErrorCode::deviceFailed, [&] {
        context.submit([](sycl::handler& command) { command.host_task([] {}); });
    });
    expectGpuError(GpuErrorCode::deviceFailed, [&] { context.checkpoint(); });
}

} // namespace

int main()
{
    try {
        const auto inventory = arcmesh::discoverArcDevices();
        require(inventory.selected.has_value(), "The runtime test requires a unique A770 on Level Zero.");
        const auto& device = inventory.selected->device;
        testBuffers(device);
        testWddmLimit(device);
        testConcurrentBudget(device);
        testOwnership(device);
        testCancellation(device);
        testYieldDrainsBatches(device);
        testAsyncFailure(device);
        std::cout << "GPU runtime: USM lifetime, budget, overflow, cancellation and async failure passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
