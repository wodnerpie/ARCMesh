#include "gpu/soak.h"
#include "json.h"
#include "soak_checkpoint.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace {

std::uint32_t parsePositive(std::wstring_view value, std::uint32_t limit)
{
    std::uint32_t number = 0;
    for (const auto character : value) {
        if (character < L'0' || character > L'9') {
            throw std::invalid_argument("Expected a positive integer.");
        }
        const auto digit = static_cast<std::uint32_t>(character - L'0');
        if (number > limit / 10 || (number == limit / 10 && digit > limit % 10)) {
            throw std::invalid_argument("GPU soak argument exceeds its limit.");
        }
        number = number * 10 + digit;
    }
    if (number == 0) {
        throw std::invalid_argument("Expected a positive integer.");
    }
    return number;
}

struct Options {
    std::filesystem::path directory;
    std::uint32_t steps = 0;
    std::uint32_t interval = 16;
    std::uint32_t maxNewSteps = 100000;
    bool resume = false;
};

Options parse(int count, wchar_t* const args[])
{
    Options options;
    for (int index = 0; index < count; ++index) {
        const std::wstring_view flag = args[index];
        if (flag == L"--resume") {
            options.resume = true;
            continue;
        }
        if (++index == count) {
            throw std::invalid_argument("Missing GPU soak option value.");
        }
        if (flag == L"--run") {
            options.directory = args[index];
        } else if (flag == L"--steps") {
            options.steps = parsePositive(args[index], 100000);
        } else if (flag == L"--checkpoint-every") {
            options.interval = parsePositive(args[index], 1000);
        } else if (flag == L"--stop-after") {
            options.maxNewSteps = parsePositive(args[index], 100000);
        } else {
            throw std::invalid_argument("Unknown GPU soak option.");
        }
    }
    if (options.directory.empty() || options.steps == 0) {
        throw std::invalid_argument("GPU soak requires --run DIRECTORY and --steps N.");
    }
    return options;
}

void execute(const Options& options)
{
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    arcmesh::SoakCheckpoint checkpoint(options.directory, options.steps, options.resume);
    auto progress = checkpoint.progress();
    const auto resumedFrom = progress.completed;
    const auto end = resumedFrom + std::min(options.steps - resumedFrom, options.maxNewSteps);
    std::optional<arcmesh::MemoryStats> lastMemory;
    std::uint64_t minBudget = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t maxUsage = 0;
    if (resumedFrom < end) {
        arcmesh::SoakGpu gpu;
        while (progress.completed < end) {
            const auto work = gpu.step(progress.completed, progress.digest);
            progress = {progress.completed + 1, work.digest};
            lastMemory = work.memory;
            minBudget = std::min(minBudget, work.memory.wddmBudgetBytes);
            maxUsage = std::max(maxUsage, work.memory.wddmUsageBytes);
            if (progress.completed % options.interval == 0 || progress.completed == end) {
                checkpoint.save(progress);
            }
        }
    }

    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
    std::cout << "{\"schema_version\":1,\"status\":\""
              << (progress.completed == options.steps ? "complete" : "paused")
              << "\",\"target_steps\":" << options.steps << ",\"resumed_from\":" << resumedFrom
              << ",\"completed_steps\":" << progress.completed
              << ",\"corrupt_slots\":" << checkpoint.corruptSlots() << ",\"digest\":\""
              << std::hex << progress.digest << std::dec
              << "\",\"elapsed_ms\":" << elapsed << ",\"memory\":";
    if (lastMemory) {
        arcmesh::app::writeJsonMemory(std::cout, *lastMemory);
        std::cout << ",\"min_wddm_budget_bytes_after_steps\":" << minBudget
                  << ",\"max_wddm_usage_bytes_after_steps\":" << maxUsage;
    } else {
        std::cout << "null";
    }
    std::cout << "}\n" << std::flush;
    if (!std::cout) {
        throw std::runtime_error("Could not write GPU soak result.");
    }
}

} // namespace

int runGpuSoak(int count, wchar_t* const args[])
{
    try {
        execute(parse(count, args));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GPU soak: " << error.what() << '\n';
        return 1;
    }
}
