// Bounded T036 slice: a resident FP32 training step on the Arc A770 through
// DeviceContext's oneDNN interop seam. One matmul forward, dX and dW via
// oneDNN on the context's own queue (all three executed with SRC/WEIGHTS/DST,
// as in the audited T004 probe), plus a device residual dY = Y - target and a
// device AdamW update, repeated for a fixed number of steps on synthetic data
// uploaded once. No tensor, gradient or optimizer state is read back or
// re-uploaded between steps; every transfer is explicit and counted, steps are
// drained one at a time with a positive yield, and the final state is checked
// against an independent FP64 CPU reference.
//
// Compile-verified only until the parent releases the sole A770 lease. Ready
// monitored command once released (W5 desktop-probe monitor, isolated copy
// under D:\ARCMesh-t036-monitor; the pinned tools/run_desktop_probe.ps1 bytes
// are untouched, ONEDNN_VERBOSE=1 adds the oneDNN GPU-execution report):
//   powershell -NoProfile -ExecutionPolicy Bypass -File ^
//     D:\ARCMesh-t036-monitor\run_desktop_probe_t036.ps1 -BuildDir ^
//     D:\ARCMesh-t036-slice-build -RunRoot D:\ARCMesh-t036-monitor\runs ^
//     -Workload ResidentTrain -WorkerTimeoutSeconds 120
//   set ONEDNN_VERBOSE=1 before the same run for the oneDNN verbose report.

#include "resident_adapter.h"

#include "gpu/runtime.h"

#include <oneapi/dnnl/dnnl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using dnnl::memory;
using Type = memory::data_type;
using Tag = memory::format_tag;

constexpr int rows = 64, inner = 64, columns = 64;
constexpr int steps = 8;
constexpr float learningRate = 0.01f, beta1 = 0.9f, beta2 = 0.999f;
constexpr float epsilon = 1e-8f, weightDecay = 0.01f;
// Positive host yield after every drained step, matching the pacing default:
// the A770 also drives the display, so each step leaves a gap for other work.
constexpr auto stepYield = std::chrono::microseconds(1500);

std::vector<float> fixture(std::size_t count, int seed)
{
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count; ++i) {
        const int sample = static_cast<int>((i * 17 + i / 11 + seed) % 19) - 9;
        values[i] = static_cast<float>(sample / 16.0);
    }
    return values;
}

std::vector<double> toDouble(const std::vector<float>& values)
{
    std::vector<double> result(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        result[i] = values[i];
    }
    return result;
}

// Algebraic fixture: the regression target is X times an independent weight
// matrix plus a small deterministic perturbation, so the device-computed
// residual dY = Y - target is a genuine function of the current weights and
// the steps are not independent.
std::vector<float> makeTarget(const std::vector<float>& x, const std::vector<float>& wTrue)
{
    std::vector<float> target(rows * columns);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            double value = 0.0;
            for (int k = 0; k < inner; ++k) {
                value += static_cast<double>(x[row * inner + k]) * wTrue[k * columns + column];
            }
            const int noise = static_cast<int>((row * 7 + column * 13) % 5) - 2;
            target[row * columns + column] = static_cast<float>(value + noise / 64.0);
        }
    }
    return target;
}

// One independent FP64 CPU step: forward, residual, both gradients, then the
// same AdamW update the device kernel applies, all in double precision.
struct CpuStep {
    std::vector<double> y, dy, dx, dw;
};

CpuStep cpuStep(const std::vector<double>& x, const std::vector<double>& target,
                std::vector<double>& w, std::vector<double>& m, std::vector<double>& v, int step)
{
    CpuStep out;
    out.y.assign(rows * columns, 0.0);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            for (int k = 0; k < inner; ++k) {
                out.y[row * columns + column] += x[row * inner + k] * w[k * columns + column];
            }
        }
    }
    out.dy.assign(rows * columns, 0.0);
    out.dx.assign(rows * inner, 0.0);
    out.dw.assign(inner * columns, 0.0);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            const double upstream = out.y[row * columns + column] - target[row * columns + column];
            out.dy[row * columns + column] = upstream;
            for (int k = 0; k < inner; ++k) {
                out.dx[row * inner + k] += upstream * w[k * columns + column];
                out.dw[k * columns + column] += x[row * inner + k] * upstream;
            }
        }
    }
    const double bc1 = 1.0 - std::pow(static_cast<double>(beta1), step);
    const double bc2 = 1.0 - std::pow(static_cast<double>(beta2), step);
    for (std::size_t i = 0; i < w.size(); ++i) {
        const double g = out.dw[i];
        m[i] = beta1 * m[i] + (1.0 - beta1) * g;
        v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
        const double mHat = m[i] / bc1;
        const double vHat = v[i] / bc2;
        w[i] -= learningRate * (mHat / (std::sqrt(vHat) + epsilon) + weightDecay * w[i]);
    }
    return out;
}

double check(const char* name, const std::vector<float>& actual, const std::vector<double>& expected)
{
    double maxError = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double gpu = actual[i];
        const double reference = expected[i];
        const double error = std::abs(gpu - reference);
        if (!std::isfinite(gpu) || error > 1e-4 + 1e-4 * std::abs(reference)) {
            std::cerr << name << ": index=" << i << " expected=" << reference << " got=" << gpu << '\n';
            throw std::runtime_error("Device result does not match the independent FP64 CPU reference.");
        }
        maxError = std::max(maxError, error);
    }
    std::cout << name << ": checked=" << actual.size() << " max_abs_error=" << maxError << '\n';
    return maxError;
}

std::chrono::nanoseconds deviceTime(const sycl::event& event)
{
    const auto start = event.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto finish = event.get_profiling_info<sycl::info::event_profiling::command_end>();
    return finish > start ? std::chrono::nanoseconds(finish - start) : std::chrono::nanoseconds{0};
}

} // namespace

int main()
{
    try {
        const auto inventory = arcmesh::discoverArcDevices();
        if (!inventory.selected) {
            throw std::runtime_error("The resident training probe requires one visible Arc A770 on Level Zero.");
        }
        const auto* version = dnnl::version();
        if (version->major != 3 || version->minor != 11 || version->patch != 2) {
            throw std::runtime_error("Loaded oneDNN DLL does not match the pinned 3.11.2 package.");
        }
        const auto& device = inventory.devices[inventory.selected->index];
        std::cout << "oneDNN " << version->major << '.' << version->minor << '.' << version->patch << ' '
                  << version->hash << "; device=" << device.name << "; backend=" << device.backend
                  << "; driver=" << device.driver << '\n';

        arcmesh::DeviceContext context(inventory.selected->device);
        arcmesh::probe::DnnlAdapter dnnl(context, inventory.selected->device);
        const auto before = context.memoryStats();
        std::cout << "memory_before: owned_bytes=" << before.ownedBytes
                  << " peak_owned_bytes=" << before.peakOwnedBytes
                  << " wddm_budget_bytes=" << before.wddmBudgetBytes << '\n';

        // Resident state: allocated once as device USM, never moved between steps.
        auto x = context.allocate<float>(rows * inner);
        auto w = context.allocate<float>(inner * columns);
        auto target = context.allocate<float>(rows * columns);
        auto y = context.allocate<float>(rows * columns);
        auto dy = context.allocate<float>(rows * columns);
        auto dx = context.allocate<float>(rows * inner);
        auto dw = context.allocate<float>(inner * columns);
        auto m = context.allocate<float>(inner * columns);
        auto v = context.allocate<float>(inner * columns);

        const memory::desc sourceDesc({rows, inner}, Type::f32, Tag::ab);
        const memory::desc weightsDesc({inner, columns}, Type::f32, Tag::ab);
        const memory::desc weightsTranspose({columns, inner}, Type::f32, {1, columns});
        const memory::desc sourceTranspose({inner, rows}, Type::f32, {1, inner});
        const memory::desc dstDesc({rows, columns}, Type::f32, Tag::ab);
        const memory::desc diffSourceDesc({rows, inner}, Type::f32, Tag::ab);
        const memory::desc diffWeightsDesc({inner, columns}, Type::f32, Tag::ab);

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        const dnnl::matmul::primitive_desc forwardDesc(dnnl.engine(), sourceDesc, weightsDesc,
                                                       dstDesc, attr);
        const dnnl::matmul::primitive_desc backwardDataDesc(dnnl.engine(), dstDesc,
                                                            weightsTranspose, diffSourceDesc, attr);
        const dnnl::matmul::primitive_desc backwardWeightsDesc(dnnl.engine(), sourceTranspose,
                                                               dstDesc, diffWeightsDesc, attr);
        // Each primitive binds its own queried scratchpad descriptor; all of
        // them share one sufficiently aligned context-owned buffer.
        const memory::desc forwardScratch = forwardDesc.scratchpad_desc();
        const memory::desc backwardDataScratch = backwardDataDesc.scratchpad_desc();
        const memory::desc backwardWeightsScratch = backwardWeightsDesc.scratchpad_desc();
        const std::size_t scratchBytes = std::max({forwardScratch.get_size(),
                                                   backwardDataScratch.get_size(),
                                                   backwardWeightsScratch.get_size()});
        struct alignas(64) ScratchByte { std::uint8_t value; };
        auto scratch = context.allocate<ScratchByte>(std::max<std::size_t>(scratchBytes, 1));
        std::cout << "scratchpad_bytes=" << scratchBytes << '\n';

        const dnnl::matmul forward(forwardDesc);
        const dnnl::matmul backwardData(backwardDataDesc);
        const dnnl::matmul backwardWeights(backwardWeightsDesc);

        // The only uploads of the whole run: inputs, the regression target and
        // the zeroed optimizer slots. dY is computed on the device each step.
        const auto xHost = fixture(rows * inner, 1);
        const auto wHost = fixture(inner * columns, 5);
        const auto wTrueHost = fixture(inner * columns, 11);
        const auto targetHost = makeTarget(xHost, wTrueHost);
        dnnl.upload(x, xHost);
        dnnl.upload(w, wHost);
        dnnl.upload(target, targetHost);
        dnnl.upload(m, std::vector<float>(inner * columns, 0.0f));
        dnnl.upload(v, std::vector<float>(inner * columns, 0.0f));

        std::vector<std::array<sycl::event, 5>> stepEvents;
        stepEvents.reserve(steps);
        for (int step = 1; step <= steps; ++step) {
            // One step in flight at most: each step is drained before the next
            // is submitted, and drained steps leave a positive host yield.
            const std::vector<sycl::event> previous =
                stepEvents.empty() ? std::vector<sycl::event>{}
                                   : std::vector<sycl::event>{stepEvents.back()[4]};

            const auto eventForward = dnnl.execute(forward, previous,
                [&](std::span<const sycl::event>, float* xp, float* wp, float* yp, ScratchByte* sp) {
                    std::unordered_map<int, memory> args;
                    args[DNNL_ARG_SRC] = dnnl.bindUsm(sourceDesc, xp);
                    args[DNNL_ARG_WEIGHTS] = dnnl.bindUsm(weightsDesc, wp);
                    args[DNNL_ARG_DST] = dnnl.bindUsm(dstDesc, yp);
                    if (scratchBytes != 0) {
                        args[DNNL_ARG_SCRATCHPAD] = dnnl.bindUsm(forwardScratch, sp);
                    }
                    return args;
                }, x, w, y, scratch);

            // Residual dY = Y - target on the device, so the gradients below
            // depend on the current weights and the steps are coupled.
            const auto eventResidual = context.submit(
                [](sycl::handler& handler, const float* yp, const float* tp, float* dyp) {
                    handler.parallel_for(sycl::range<1>{static_cast<std::size_t>(rows * columns)},
                        [=](sycl::id<1> index) {
                            const std::size_t i = static_cast<std::size_t>(index[0]);
                            dyp[i] = yp[i] - tp[i];
                        });
                }, y, target, dy);

            const std::vector<sycl::event> gradDeps{eventForward, eventResidual};
            const auto eventBackwardData = dnnl.execute(backwardData, gradDeps,
                [&](std::span<const sycl::event>, float* dyp, float* wp, float* dxp, ScratchByte* sp) {
                    std::unordered_map<int, memory> args;
                    args[DNNL_ARG_SRC] = dnnl.bindUsm(dstDesc, dyp);
                    args[DNNL_ARG_WEIGHTS] = dnnl.bindUsm(weightsTranspose, wp);
                    args[DNNL_ARG_DST] = dnnl.bindUsm(diffSourceDesc, dxp);
                    if (scratchBytes != 0) {
                        args[DNNL_ARG_SCRATCHPAD] = dnnl.bindUsm(backwardDataScratch, sp);
                    }
                    return args;
                }, dy, w, dx, scratch);

            const auto eventBackwardWeights = dnnl.execute(backwardWeights, gradDeps,
                [&](std::span<const sycl::event>, float* xp, float* dyp, float* dwp, ScratchByte* sp) {
                    std::unordered_map<int, memory> args;
                    args[DNNL_ARG_SRC] = dnnl.bindUsm(sourceTranspose, xp);
                    args[DNNL_ARG_WEIGHTS] = dnnl.bindUsm(dstDesc, dyp);
                    args[DNNL_ARG_DST] = dnnl.bindUsm(diffWeightsDesc, dwp);
                    if (scratchBytes != 0) {
                        args[DNNL_ARG_SCRATCHPAD] = dnnl.bindUsm(backwardWeightsScratch, sp);
                    }
                    return args;
                }, x, dy, dw, scratch);

            // Native device AdamW on the resident slots; the in-order queue
            // runs it after the gradients of this step.
            const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
            const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
            const auto eventOptimizer = context.submit(
                [=](sycl::handler& handler, float* wp, const float* dwp, float* mp, float* vp) {
                    handler.parallel_for(sycl::range<1>{static_cast<std::size_t>(inner * columns)},
                        [=](sycl::id<1> index) {
                            const std::size_t i = static_cast<std::size_t>(index[0]);
                            const float g = dwp[i];
                            mp[i] = beta1 * mp[i] + (1.0f - beta1) * g;
                            vp[i] = beta2 * vp[i] + (1.0f - beta2) * g * g;
                            const float mHat = mp[i] / bc1;
                            const float vHat = vp[i] / bc2;
                            wp[i] -= learningRate *
                                (mHat / (sycl::sqrt(vHat) + epsilon) + weightDecay * wp[i]);
                        });
                }, w, dw, m, v);

            stepEvents.push_back({eventForward, eventResidual, eventBackwardData,
                                  eventBackwardWeights, eventOptimizer});
            context.wait(eventOptimizer);
            std::this_thread::sleep_for(stepYield);
        }

        // The only readbacks of the whole run: final outputs, weights and
        // optimizer moments for CPU parity.
        std::vector<float> yGpu(rows * columns), dyGpu(rows * columns), dxGpu(rows * inner),
            dwGpu(inner * columns), wGpu(inner * columns), mGpu(inner * columns), vGpu(inner * columns);
        dnnl.download(y, yGpu);
        dnnl.download(dy, dyGpu);
        dnnl.download(dx, dxGpu);
        dnnl.download(dw, dwGpu);
        dnnl.download(w, wGpu);
        dnnl.download(m, mGpu);
        dnnl.download(v, vGpu);

        const auto& transfers = dnnl.transfers();
        std::cout << "transfers: h2d_ops=" << transfers.hostToDeviceOps
                  << " h2d_bytes=" << transfers.hostToDeviceBytes
                  << " d2h_ops=" << transfers.deviceToHostOps
                  << " d2h_bytes=" << transfers.deviceToHostBytes << '\n';
        if (transfers.hostToDeviceOps != 5 || transfers.deviceToHostOps != 7) {
            throw std::runtime_error("Unexpected transfer count: state must move exactly once per direction.");
        }

        // Independent FP64 CPU reference over the same steps and hyperparameters.
        auto xRef = toDouble(xHost);
        auto targetRef = toDouble(targetHost);
        auto wRef = toDouble(wHost);
        std::vector<double> mRef(inner * columns, 0.0), vRef(inner * columns, 0.0);
        CpuStep reference = cpuStep(xRef, targetRef, wRef, mRef, vRef, 1);
        for (int step = 2; step <= steps; ++step) {
            reference = cpuStep(xRef, targetRef, wRef, mRef, vRef, step);
        }
        check("forward", yGpu, reference.y);
        check("residual", dyGpu, reference.dy);
        check("backward_data", dxGpu, reference.dx);
        check("backward_weights", dwGpu, reference.dw);
        check("adamw_weights", wGpu, wRef);
        check("adamw_momentum", mGpu, mRef);
        check("adamw_variance", vGpu, vRef);

        std::chrono::nanoseconds totalDevice{0};
        for (const auto& step : stepEvents) {
            std::chrono::nanoseconds stepTime{0};
            for (const auto& event : step) {
                stepTime += deviceTime(event);
            }
            totalDevice += stepTime;
            std::cout << "step_device_us="
                      << std::chrono::duration_cast<std::chrono::microseconds>(stepTime).count() << '\n';
        }
        std::cout << "total_device_us="
                  << std::chrono::duration_cast<std::chrono::microseconds>(totalDevice).count() << '\n';

        const auto after = context.memoryStats();
        std::cout << "memory_after: owned_bytes=" << after.ownedBytes
                  << " peak_owned_bytes=" << after.peakOwnedBytes
                  << " wddm_budget_bytes=" << after.wddmBudgetBytes
                  << " available_bytes=" << after.availableBytes << '\n';
        return 0;
    } catch (const dnnl::error& error) {
        std::cerr << "oneDNN status=" << static_cast<int>(error.status) << ": " << error.what() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
    }
    return 1;
}
