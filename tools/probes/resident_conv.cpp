// Bounded T036 convolution slice: a representative T031/T032-shaped FP32
// convolution training step on the Arc A770 through DeviceContext's oneDNN
// interop seam, using the audited T004 conventions (NHWC activations, OIHW
// weights, direct convolution, user scratchpad). Per step: conv forward,
// device residual dY = Y - target, conv backward-data and backward-weights
// (+bias), then a device AdamW update on weights and bias — all on the
// context's single queue, resident buffers, one shared tracked scratch buffer.
// Independent FP64 CPU parity covers outputs, distinct input gradient, weight
// and bias gradients, weights and both optimizer moments. Allocation, event
// and cooperative-cancellation invariants are checked in-process.
//
// Monitored run (sole A770 lease, owned job, W5 monitor copy):
//   powershell -NoProfile -ExecutionPolicy Bypass -File ^
//     D:\ARCMesh-t036-monitor\run_desktop_probe_t036.ps1 -BuildDir ^
//     <build> -RunRoot <runs> -Workload ResidentConv -WorkerTimeoutSeconds 180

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
#include <stop_token>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using dnnl::memory;
using Type = memory::data_type;
using Tag = memory::format_tag;

// Audited T004 shape: batch x channels x height x width, 3x3 kernel, stride 1, pad 1.
constexpr int batch = 2, channels = 32, height = 17, width = 19, kernel = 3;
constexpr std::size_t activations = static_cast<std::size_t>(batch) * channels * height * width;
constexpr std::size_t weights = static_cast<std::size_t>(channels) * channels * kernel * kernel;
constexpr int steps = 8;
constexpr float learningRate = 0.005f, beta1 = 0.9f, beta2 = 0.999f;
constexpr float epsilon = 1e-8f, weightDecay = 0.01f;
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

inline std::size_t pixel(int n, int y, int x, int c)
{
    return ((static_cast<std::size_t>(n) * height + y) * width + x) * channels + c;
}

// Independent FP64 CPU step: conv forward, residual, dX, dW, dB, AdamW.
struct CpuStep {
    std::vector<double> y, dy, dx, dw, db;
};

CpuStep cpuStep(const std::vector<double>& x, std::vector<double>& b,
                const std::vector<double>& target, std::vector<double>& w,
                std::vector<double>& mW, std::vector<double>& vW,
                std::vector<double>& mB, std::vector<double>& vB, int step)
{
    CpuStep out;
    out.y.assign(activations, 0.0);
    out.dx.assign(activations, 0.0);
    out.dw.assign(weights, 0.0);
    out.db.assign(channels, 0.0);
    for (int n = 0; n < batch; ++n) {
        for (int yy = 0; yy < height; ++yy) {
            for (int xx = 0; xx < width; ++xx) {
                for (int oc = 0; oc < channels; ++oc) {
                    const auto o = pixel(n, yy, xx, oc);
                    double value = b[oc];
                    for (int ky = 0; ky < kernel; ++ky) {
                        for (int kx = 0; kx < kernel; ++kx) {
                            const int sy = yy + ky - 1, sx = xx + kx - 1;
                            if (sy < 0 || sy >= height || sx < 0 || sx >= width) {
                                continue;
                            }
                            for (int ic = 0; ic < channels; ++ic) {
                                const auto in = pixel(n, sy, sx, ic);
                                const auto weight =
                                    ((static_cast<std::size_t>(oc) * channels + ic) * kernel + ky) * kernel + kx;
                                value += x[in] * w[weight];
                            }
                        }
                    }
                    out.y[o] = value;
                }
            }
        }
    }
    out.dy.assign(activations, 0.0);
    for (std::size_t i = 0; i < activations; ++i) {
        out.dy[i] = out.y[i] - target[i];
    }
    for (int n = 0; n < batch; ++n) {
        for (int yy = 0; yy < height; ++yy) {
            for (int xx = 0; xx < width; ++xx) {
                for (int oc = 0; oc < channels; ++oc) {
                    const auto o = pixel(n, yy, xx, oc);
                    const double upstream = out.dy[o];
                    out.db[oc] += upstream;
                    for (int ky = 0; ky < kernel; ++ky) {
                        for (int kx = 0; kx < kernel; ++kx) {
                            const int sy = yy + ky - 1, sx = xx + kx - 1;
                            if (sy < 0 || sy >= height || sx < 0 || sx >= width) {
                                continue;
                            }
                            for (int ic = 0; ic < channels; ++ic) {
                                const auto in = pixel(n, sy, sx, ic);
                                const auto weight =
                                    ((static_cast<std::size_t>(oc) * channels + ic) * kernel + ky) * kernel + kx;
                                out.dx[in] += upstream * w[weight];
                                out.dw[weight] += upstream * x[in];
                            }
                        }
                    }
                }
            }
        }
    }
    const double bc1 = 1.0 - std::pow(static_cast<double>(beta1), step);
    const double bc2 = 1.0 - std::pow(static_cast<double>(beta2), step);
    const auto update = [&](std::vector<double>& p, const std::vector<double>& g,
                            std::vector<double>& m, std::vector<double>& v) {
        for (std::size_t i = 0; i < p.size(); ++i) {
            m[i] = beta1 * m[i] + (1.0 - beta1) * g[i];
            v[i] = beta2 * v[i] + (1.0 - beta2) * g[i] * g[i];
            p[i] -= learningRate * ((m[i] / bc1) / (std::sqrt(v[i] / bc2) + epsilon) +
                                     weightDecay * p[i]);
        }
    };
    update(w, out.dw, mW, vW);
    update(b, out.db, mB, vB);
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
            throw std::runtime_error("The resident conv probe requires one visible Arc A770 on Level Zero.");
        }
        const auto* version = dnnl::version();
        if (version->major != 3 || version->minor != 11 || version->patch != 2) {
            throw std::runtime_error("Loaded oneDNN DLL does not match the pinned 3.11.2 package.");
        }
        const auto& device = inventory.devices[inventory.selected->index];
        std::cout << "oneDNN " << version->major << '.' << version->minor << '.' << version->patch << ' '
                  << version->hash << "; device=" << device.name << "; backend=" << device.backend
                  << "; driver=" << device.driver << '\n';

        // Cooperative cancellation is exercised after the resident loop.
        std::stop_source stopSource;
        arcmesh::DeviceContext context(inventory.selected->device, {}, stopSource.get_token());
        arcmesh::probe::DnnlAdapter dnnl(context, inventory.selected->device);
        std::cout << "memory_baseline: owned_bytes=" << context.memoryStats().ownedBytes << '\n';

        const memory::dims tensorDims{batch, channels, height, width};
        const memory::dims filterDims{channels, channels, kernel, kernel};
        const memory::dims stride{1, 1}, pad{1, 1};
        const memory::desc tensorDesc(tensorDims, Type::f32, Tag::nhwc);
        const memory::desc filterDesc(filterDims, Type::f32, Tag::oihw);
        const memory::desc biasDesc({channels}, Type::f32, Tag::x);
        const memory::desc diffFilterDesc(filterDims, Type::f32, Tag::oihw);
        const memory::desc diffBiasDesc({channels}, Type::f32, Tag::x);
        const memory::desc diffTensorDesc(tensorDims, Type::f32, Tag::nhwc);

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        constexpr auto algorithm = dnnl::algorithm::convolution_direct;
        const dnnl::convolution_forward::primitive_desc forwardDesc(dnnl.engine(),
            dnnl::prop_kind::forward_training, algorithm, tensorDesc, filterDesc, biasDesc,
            tensorDesc, stride, pad, pad, attr);
        const dnnl::convolution_backward_data::primitive_desc backwardDataDesc(dnnl.engine(),
            algorithm, diffTensorDesc, filterDesc, tensorDesc, stride, pad, pad, forwardDesc, attr);
        const dnnl::convolution_backward_weights::primitive_desc backwardWeightsDesc(dnnl.engine(),
            algorithm, tensorDesc, diffFilterDesc, diffBiasDesc, tensorDesc, stride, pad, pad,
            forwardDesc, attr);
        // Each primitive binds its own queried scratchpad descriptor; all share
        // one sufficiently aligned, context-tracked workspace buffer.
        const memory::desc forwardScratch = forwardDesc.scratchpad_desc();
        const memory::desc backwardDataScratch = backwardDataDesc.scratchpad_desc();
        const memory::desc backwardWeightsScratch = backwardWeightsDesc.scratchpad_desc();
        const std::size_t scratchBytes = std::max({forwardScratch.get_size(),
                                                   backwardDataScratch.get_size(),
                                                   backwardWeightsScratch.get_size()});
        struct alignas(64) ScratchByte { std::uint8_t value; };

        const dnnl::convolution_forward forward(forwardDesc);
        const dnnl::convolution_backward_data backwardData(backwardDataDesc);
        const dnnl::convolution_backward_weights backwardWeights(backwardWeightsDesc);

        const auto xHost = fixture(activations, 3);
        const auto wHost = fixture(weights, 2);
        const auto bHost = fixture(channels, 15);
        // Algebraic fixture: target from an independent weight set + perturbation.
        std::vector<float> targetHost(activations);
        {
            const auto wTrue = toDouble(fixture(weights, 23));
            const auto xD = toDouble(xHost);
            auto bWarm = toDouble(bHost);
            std::vector<double> wWarm = wTrue, mW0(weights, 0.0), vW0(weights, 0.0),
                mB0(channels, 0.0), vB0(channels, 0.0);
            const CpuStep warm = cpuStep(xD, bWarm,
                                         std::vector<double>(activations, 0.0),
                                         wWarm, mW0, vW0, mB0, vB0, 1);
            for (std::size_t i = 0; i < activations; ++i) {
                const int noise = static_cast<int>((i * 7) % 5) - 2;
                targetHost[i] = static_cast<float>(warm.y[i] + noise / 64.0);
            }
        }

        {
            // Resident scope: every buffer is allocated once and freed at scope
            // end, after the final wait, which exercises the last-use event path.
            auto x = context.allocate<float>(activations);
            auto w = context.allocate<float>(weights);
            auto b = context.allocate<float>(channels);
            auto target = context.allocate<float>(activations);
            auto y = context.allocate<float>(activations);
            auto dy = context.allocate<float>(activations);
            auto dx = context.allocate<float>(activations);
            auto dw = context.allocate<float>(weights);
            auto db = context.allocate<float>(channels);
            auto mW = context.allocate<float>(weights);
            auto vW = context.allocate<float>(weights);
            auto mB = context.allocate<float>(channels);
            auto vB = context.allocate<float>(channels);
            auto scratch = context.allocate<ScratchByte>(std::max<std::size_t>(scratchBytes, 1));
            std::cout << "scratchpad_bytes=" << scratchBytes << '\n';
            std::cout << "memory_resident: owned_bytes=" << context.memoryStats().ownedBytes
                      << " peak_owned_bytes=" << context.memoryStats().peakOwnedBytes << '\n';

            // The only uploads of the whole run.
            dnnl.upload(x, xHost);
            dnnl.upload(w, wHost);
            dnnl.upload(b, bHost);
            dnnl.upload(target, targetHost);
            dnnl.upload(mW, std::vector<float>(weights, 0.0f));
            dnnl.upload(vW, std::vector<float>(weights, 0.0f));
            dnnl.upload(mB, std::vector<float>(channels, 0.0f));
            dnnl.upload(vB, std::vector<float>(channels, 0.0f));

            std::vector<std::array<sycl::event, 6>> stepEvents;
            std::vector<std::chrono::nanoseconds> stepWall, stepDevice;
            stepEvents.reserve(steps);
            for (int step = 1; step <= steps; ++step) {
                const std::vector<sycl::event> previous =
                    stepEvents.empty() ? std::vector<sycl::event>{}
                                       : std::vector<sycl::event>{stepEvents.back()[5]};
                const auto wallStart = std::chrono::steady_clock::now();

                const auto eventForward = dnnl.execute(forward, previous,
                    [&](std::span<const sycl::event>, float* xp, float* wp, float* bp, float* yp,
                        ScratchByte* sp) {
                        std::unordered_map<int, memory> args;
                        args[DNNL_ARG_SRC] = dnnl.bindUsm(tensorDesc, xp);
                        args[DNNL_ARG_WEIGHTS] = dnnl.bindUsm(filterDesc, wp);
                        args[DNNL_ARG_BIAS] = dnnl.bindUsm(biasDesc, bp);
                        args[DNNL_ARG_DST] = dnnl.bindUsm(tensorDesc, yp);
                        if (scratchBytes != 0) {
                            args[DNNL_ARG_SCRATCHPAD] = dnnl.bindUsm(forwardScratch, sp);
                        }
                        return args;
                    }, x, w, b, y, scratch);

                const auto eventResidual = context.submit(
                    [](sycl::handler& handler, const float* yp, const float* tp, float* dyp) {
                        handler.parallel_for(sycl::range<1>{activations},
                            [=](sycl::id<1> index) {
                                const std::size_t i = static_cast<std::size_t>(index[0]);
                                dyp[i] = yp[i] - tp[i];
                            });
                    }, y, target, dy);

                const std::vector<sycl::event> gradDeps{eventForward, eventResidual};
                const auto eventBackwardData = dnnl.execute(backwardData, gradDeps,
                    [&](std::span<const sycl::event>, float* dyp, float* wp, float* dxp,
                        ScratchByte* sp) {
                        std::unordered_map<int, memory> args;
                        args[DNNL_ARG_DIFF_SRC] = dnnl.bindUsm(diffTensorDesc, dxp);
                        args[DNNL_ARG_WEIGHTS] = dnnl.bindUsm(filterDesc, wp);
                        args[DNNL_ARG_DIFF_DST] = dnnl.bindUsm(tensorDesc, dyp);
                        if (scratchBytes != 0) {
                            args[DNNL_ARG_SCRATCHPAD] = dnnl.bindUsm(backwardDataScratch, sp);
                        }
                        return args;
                    }, dy, w, dx, scratch);

                const auto eventBackwardWeights = dnnl.execute(backwardWeights, gradDeps,
                    [&](std::span<const sycl::event>, float* xp, float* dyp, float* dwp, float* dbp,
                        ScratchByte* sp) {
                        std::unordered_map<int, memory> args;
                        args[DNNL_ARG_SRC] = dnnl.bindUsm(tensorDesc, xp);
                        args[DNNL_ARG_DIFF_WEIGHTS] = dnnl.bindUsm(diffFilterDesc, dwp);
                        args[DNNL_ARG_DIFF_BIAS] = dnnl.bindUsm(diffBiasDesc, dbp);
                        args[DNNL_ARG_DIFF_DST] = dnnl.bindUsm(tensorDesc, dyp);
                        if (scratchBytes != 0) {
                            args[DNNL_ARG_SCRATCHPAD] = dnnl.bindUsm(backwardWeightsScratch, sp);
                        }
                        return args;
                    }, x, dy, dw, db, scratch);

                const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
                const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
                // One kernel per command group: weights and bias update separately.
                const auto eventOptimizerW = context.submit(
                    [=](sycl::handler& handler, float* wp, const float* dwp, float* mw, float* vw) {
                        handler.parallel_for(sycl::range<1>{weights}, [=](sycl::id<1> index) {
                            const std::size_t i = static_cast<std::size_t>(index[0]);
                            const float g = dwp[i];
                            mw[i] = beta1 * mw[i] + (1.0f - beta1) * g;
                            vw[i] = beta2 * vw[i] + (1.0f - beta2) * g * g;
                            wp[i] -= learningRate * ((mw[i] / bc1) / (sycl::sqrt(vw[i] / bc2) + epsilon) +
                                                      weightDecay * wp[i]);
                        });
                    }, w, dw, mW, vW);
                const auto eventOptimizerB = context.submit(
                    [=](sycl::handler& handler, float* bp, const float* dbp, float* mb, float* vb) {
                        handler.parallel_for(sycl::range<1>{static_cast<std::size_t>(channels)},
                            [=](sycl::id<1> index) {
                                const std::size_t i = static_cast<std::size_t>(index[0]);
                                const float g = dbp[i];
                                mb[i] = beta1 * mb[i] + (1.0f - beta1) * g;
                                vb[i] = beta2 * vb[i] + (1.0f - beta2) * g * g;
                                bp[i] -= learningRate * ((mb[i] / bc1) / (sycl::sqrt(vb[i] / bc2) + epsilon) +
                                                          weightDecay * bp[i]);
                            });
                    }, b, db, mB, vB);

                stepEvents.push_back({eventForward, eventResidual, eventBackwardData,
                                      eventBackwardWeights, eventOptimizerW, eventOptimizerB});
                // One step in flight at most: drain, measure wall, positive yield.
                context.wait(eventOptimizerB);
                stepWall.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - wallStart));
                std::this_thread::sleep_for(stepYield);
            }
            for (std::size_t s = 0; s < stepEvents.size(); ++s) {
                std::chrono::nanoseconds sum{0};
                for (const auto& event : stepEvents[s]) {
                    sum += deviceTime(event);
                }
                stepDevice.push_back(sum);
                // Note: the oneDNN-returned event may mark a barrier rather than the
                // sum of internal kernels, so wall and event time are reported apart.
                std::cout << "step=" << (s + 1) << " wall_us="
                          << std::chrono::duration_cast<std::chrono::microseconds>(stepWall[s]).count()
                          << " event_device_us="
                          << std::chrono::duration_cast<std::chrono::microseconds>(sum).count()
                          << (s == 0 ? " warm" : " steady") << '\n';
            }

            // The only readbacks of the whole run.
            std::vector<float> yGpu(activations), dyGpu(activations), dxGpu(activations),
                dwGpu(weights), dbGpu(channels), wGpu(weights), bGpu(channels),
                mWGpu(weights), vWGpu(weights), mBGpu(channels), vBGpu(channels);
            dnnl.download(y, yGpu);
            dnnl.download(dy, dyGpu);
            dnnl.download(dx, dxGpu);
            dnnl.download(dw, dwGpu);
            dnnl.download(db, dbGpu);
            dnnl.download(w, wGpu);
            dnnl.download(b, bGpu);
            dnnl.download(mW, mWGpu);
            dnnl.download(vW, vWGpu);
            dnnl.download(mB, mBGpu);
            dnnl.download(vB, vBGpu);

            const auto& transfers = dnnl.transfers();
            std::cout << "transfers: h2d_ops=" << transfers.hostToDeviceOps
                      << " h2d_bytes=" << transfers.hostToDeviceBytes
                      << " d2h_ops=" << transfers.deviceToHostOps
                      << " d2h_bytes=" << transfers.deviceToHostBytes << '\n';
            if (transfers.hostToDeviceOps != 8 || transfers.deviceToHostOps != 11) {
                throw std::runtime_error("Unexpected transfer count: state must move exactly once per direction.");
            }

            auto xRef = toDouble(xHost);
            auto wRef = toDouble(wHost);
            auto bRef = toDouble(bHost);
            auto targetRef = toDouble(targetHost);
            std::vector<double> mWRef(weights, 0.0), vWRef(weights, 0.0),
                mBRef(channels, 0.0), vBRef(channels, 0.0);
            CpuStep reference = cpuStep(xRef, bRef, targetRef, wRef, mWRef, vWRef, mBRef, vBRef, 1);
            for (int step = 2; step <= steps; ++step) {
                reference = cpuStep(xRef, bRef, targetRef, wRef, mWRef, vWRef, mBRef, vBRef, step);
            }
            check("conv_forward", yGpu, reference.y);
            check("residual", dyGpu, reference.dy);
            check("backward_data", dxGpu, reference.dx);
            check("backward_weights", dwGpu, reference.dw);
            check("backward_bias", dbGpu, reference.db);
            check("adamw_weights", wGpu, wRef);
            check("adamw_bias", bGpu, bRef);
            check("adamw_m_weights", mWGpu, mWRef);
            check("adamw_v_weights", vWGpu, vWRef);
            check("adamw_m_bias", mBGpu, mBRef);
            check("adamw_v_bias", vBGpu, vBRef);
        }
        // Allocation invariant: resident scope ended after the final wait, so the
        // tracked bytes must be back to baseline (last-use events held until then).
        const auto after = context.memoryStats();
        std::cout << "memory_after_scope: owned_bytes=" << after.ownedBytes
                  << " peak_owned_bytes=" << after.peakOwnedBytes << '\n';
        if (after.ownedBytes != 0) {
            throw std::runtime_error("Resident buffers were not released after their last-use events.");
        }

        // Cancellation invariant: request stop, then checkpoint and a submission
        // must both report cooperative cancellation.
        stopSource.request_stop();
        bool cancelSeen = false;
        try {
            context.checkpoint();
        } catch (const arcmesh::GpuError& error) {
            cancelSeen = error.code() == arcmesh::GpuErrorCode::cancelled;
        }
        std::cout << "cancel_checkpoint_seen=" << cancelSeen << '\n';
        bool submitBlocked = false;
        try {
            auto scratch = context.allocate<float>(1);
            context.submit([](sycl::handler&, float*) {}, scratch);
        } catch (const arcmesh::GpuError& error) {
            submitBlocked = error.code() == arcmesh::GpuErrorCode::cancelled;
        }
        std::cout << "cancel_submit_blocked=" << submitBlocked << '\n';
        if (!cancelSeen || !submitBlocked) {
            throw std::runtime_error("Cooperative cancellation invariant failed.");
        }
        return 0;
    } catch (const dnnl::error& error) {
        std::cerr << "oneDNN status=" << static_cast<int>(error.status) << ": " << error.what() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
    }
    return 1;
}
