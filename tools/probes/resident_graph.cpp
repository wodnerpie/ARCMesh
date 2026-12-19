// Bounded T036 multi-op resident graph slice (T032-refiner-shaped):
//   x (1,6,H,W) -> conv2d(w1,b1,3x3,pad1) -> tanh -> conv2d(w2,b2,3x3,pad1)
//   -> flatten (1,H*W) -> matmul(wh) + bh -> logits (1,4)
//   -> loss = mean((logits - target)^2) -> backward -> AdamW on all six params.
//
// Modes:
//   --cpu-only  CPU parity harness (no GPU): the real T030 graph (src/nn) on the
//               matched fixture vs an independent FP64 reference, plus a
//               finite-difference gradient control. Run before any A770 lease.
//   default     resident device run on the A770 through DeviceContext's oneDNN
//               seam (oneDNN convs + matmul, SYCL tanh/loss/AdamW kernels),
//               warm/steady wall+event evidence, explicit transfer counters and a
//               hidden-copy trace plan, final-state parity vs the T030 CPU oracle.
//               Requires the supervisor-assigned sole A770 lease.

#include "resident_adapter.h"

#ifdef ARCMESH_PTI_TRACE
#include "pti_trace.h"
#endif

#include "gpu/runtime.h"
#include "nn/conv.h"
#include "nn/ops.h"
#include "nn/optim.h"
#include "nn/tensor.h"

#include <oneapi/dnnl/dnnl.hpp>

#include <algorithm>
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
namespace nn = arcmesh::nn;

// Matched fixture shared by the T030 CPU oracle, the FP64 reference and the device run.
constexpr int height = 8, width = 8, channelsIn = 6, channelsMid = 8, headOut = 4;
constexpr int kernel = 3, padding = 1;
constexpr std::size_t xCount = static_cast<std::size_t>(channelsIn) * height * width;
constexpr std::size_t w1Count =
    static_cast<std::size_t>(channelsMid) * channelsIn * kernel * kernel;
constexpr std::size_t w2Count = static_cast<std::size_t>(channelsMid) * kernel * kernel;
constexpr std::size_t flatCount = static_cast<std::size_t>(height) * width;
constexpr std::size_t headCount = flatCount * headOut;
constexpr std::size_t midCount = static_cast<std::size_t>(channelsMid) * height * width;
constexpr float learningRate = 0.005f, beta1 = 0.9f, beta2 = 0.999f;
constexpr float epsilon = 1e-8f, weightDecay = 0.01f;
constexpr auto stepYield = std::chrono::microseconds(1500);

struct Fixture {
    std::vector<float> x, w1, b1, w2, b2, wh, bh, target;
};

std::vector<float> fixture(std::size_t count, int seed)
{
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count; ++i) {
        const int sample = static_cast<int>((i * 17 + i / 11 + seed) % 19) - 9;
        values[i] = static_cast<float>(sample / 16.0);
    }
    return values;
}

Fixture makeFixture()
{
    Fixture f;
    f.x = fixture(xCount, 3);
    f.w1 = fixture(w1Count, 2);
    f.b1 = fixture(channelsMid, 15);
    f.w2 = fixture(w2Count, 7);
    f.b2 = fixture(1, 9);
    f.wh = fixture(headCount, 11);
    f.bh = fixture(headOut, 13);
    f.target = fixture(headOut, 21);
    return f;
}

std::vector<double> toDouble(const std::vector<float>& v)
{
    return std::vector<double>(v.begin(), v.end());
}

std::vector<float> tensorValues(const nn::Tensor& t);

// ---------------------------------------------------------------------------
// T030 CPU oracle: one graph step with the real src/nn graph.
// ---------------------------------------------------------------------------
struct Oracle {
    nn::Tensor x, w1, b1, w2, b2, wh, bh, target;
    std::vector<nn::Tensor*> parameters;
    nn::AdamW optimizer;
    std::vector<float> lastLogits;

    explicit Oracle(const Fixture& f)
        : x(nn::Tensor::fromData({1, channelsIn, height, width}, f.x)),
          w1(nn::Tensor::fromData({channelsMid, channelsIn, kernel, kernel}, f.w1, true)),
          b1(nn::Tensor::fromData({channelsMid}, f.b1, true)),
          w2(nn::Tensor::fromData({1, channelsMid, kernel, kernel}, f.w2, true)),
          b2(nn::Tensor::fromData({1}, f.b2, true)),
          wh(nn::Tensor::fromData({static_cast<std::int64_t>(flatCount), headOut}, f.wh, true)),
          bh(nn::Tensor::fromData({headOut}, f.bh, true)),
          target(nn::Tensor::fromData({1, headOut}, f.target)),
          optimizer(nn::AdamWOptions{.learningRate = learningRate, .beta1 = beta1,
                                      .beta2 = beta2, .epsilon = epsilon,
                                      .weightDecay = weightDecay})
    {
        parameters = {&w1, &b1, &w2, &b2, &wh, &bh};
    }

    float step()
    {
        nn::zeroGrad(parameters);
        const nn::Conv2dOptions options{.stride = 1, .padding = padding, .dilation = 1};
        const nn::Tensor features = nn::tanh(nn::conv2d(x, w1, b1, options));
        const nn::Tensor signal = nn::conv2d(features, w2, b2, options);
        const nn::Tensor flat =
            nn::reshape(signal, {1, static_cast<std::int64_t>(flatCount)});
        const nn::Tensor logits = nn::matmul(flat, wh) + bh;
        lastLogits = tensorValues(logits);
        nn::Tensor loss = nn::mean((logits - target) * (logits - target));
        const float value = loss.item();
        loss.backward();
        optimizer.step(parameters);
        return value;
    }

    // Step-1 graph without the optimizer update, for the gradient control.
    float lossOnly() const
    {
        const nn::Conv2dOptions options{.stride = 1, .padding = padding, .dilation = 1};
        const nn::Tensor features = nn::tanh(nn::conv2d(x, w1, b1, options));
        const nn::Tensor signal = nn::conv2d(features, w2, b2, options);
        const nn::Tensor flat =
            nn::reshape(signal, {1, static_cast<std::int64_t>(flatCount)});
        const nn::Tensor logits = nn::matmul(flat, wh) + bh;
        return nn::mean((logits - target) * (logits - target)).item();
    }
};

// ---------------------------------------------------------------------------
// Independent FP64 reference of the same graph, loss and AdamW update.
// ---------------------------------------------------------------------------
struct RefParams {
    std::vector<double> w1, b1, w2, b2, wh, bh;
    std::vector<double> mW1, vW1, mB1, vB1, mW2, vW2, mB2, vB2, mWh, vWh, mBh, vBh;
};

struct RefOut {
    double loss = 0.0;
    std::vector<double> dW1, dB1, dW2, dB2, dWh, dBh;
};

RefOut refForward(const std::vector<double>& x, const std::vector<double>& target,
                  const RefParams& p)
{
    RefOut out;
    std::vector<double> pre1(midCount), f(midCount);
    for (int oc = 0; oc < channelsMid; ++oc) {
        for (int y = 0; y < height; ++y) {
            for (int xx = 0; xx < width; ++xx) {
                double value = p.b1[oc];
                for (int ic = 0; ic < channelsIn; ++ic) {
                    for (int ky = 0; ky < kernel; ++ky) {
                        for (int kx = 0; kx < kernel; ++kx) {
                            const int sy = y + ky - padding, sx = xx + kx - padding;
                            if (sy < 0 || sy >= height || sx < 0 || sx >= width) {
                                continue;
                            }
                            value += x[(ic * height + sy) * width + sx] *
                                     p.w1[((oc * channelsIn + ic) * kernel + ky) * kernel + kx];
                        }
                    }
                }
                pre1[(oc * height + y) * width + xx] = value;
            }
        }
    }
    for (std::size_t i = 0; i < midCount; ++i) {
        f[i] = std::tanh(pre1[i]);
    }
    std::vector<double> flat(flatCount);
    for (int y = 0; y < height; ++y) {
        for (int xx = 0; xx < width; ++xx) {
            double value = p.b2[0];
            for (int ic = 0; ic < channelsMid; ++ic) {
                for (int ky = 0; ky < kernel; ++ky) {
                    for (int kx = 0; kx < kernel; ++kx) {
                        const int sy = y + ky - padding, sx = xx + kx - padding;
                        if (sy < 0 || sy >= height || sx < 0 || sx >= width) {
                            continue;
                        }
                        value += f[(ic * height + sy) * width + sx] *
                                 p.w2[(ic * kernel + ky) * kernel + kx];
                    }
                }
            }
            flat[y * width + xx] = value;
        }
    }
    std::vector<double> logits(headOut);
    for (int o = 0; o < headOut; ++o) {
        double value = p.bh[o];
        for (int k = 0; k < static_cast<int>(flatCount); ++k) {
            value += flat[k] * p.wh[k * headOut + o];
        }
        logits[o] = value;
    }
    std::vector<double> dLogits(headOut);
    for (int o = 0; o < headOut; ++o) {
        out.loss += (logits[o] - target[o]) * (logits[o] - target[o]);
        dLogits[o] = 2.0 * (logits[o] - target[o]) / headOut;
    }
    out.loss /= headOut;

    out.dWh.assign(headCount, 0.0);
    out.dBh = dLogits;
    std::vector<double> dFlat(flatCount, 0.0);
    for (int k = 0; k < static_cast<int>(flatCount); ++k) {
        for (int o = 0; o < headOut; ++o) {
            out.dWh[k * headOut + o] = flat[k] * dLogits[o];
            dFlat[k] += p.wh[k * headOut + o] * dLogits[o];
        }
    }
    out.dW2.assign(w2Count, 0.0);
    out.dB2.assign(1, 0.0);
    std::vector<double> dF(midCount, 0.0);
    for (int y = 0; y < height; ++y) {
        for (int xx = 0; xx < width; ++xx) {
            const double upstream = dFlat[y * width + xx];
            out.dB2[0] += upstream;
            for (int ic = 0; ic < channelsMid; ++ic) {
                for (int ky = 0; ky < kernel; ++ky) {
                    for (int kx = 0; kx < kernel; ++kx) {
                        const int sy = y + ky - padding, sx = xx + kx - padding;
                        if (sy < 0 || sy >= height || sx < 0 || sx >= width) {
                            continue;
                        }
                        out.dW2[(ic * kernel + ky) * kernel + kx] += upstream * f[(ic * height + sy) * width + sx];
                        dF[(ic * height + sy) * width + sx] += upstream * p.w2[(ic * kernel + ky) * kernel + kx];
                    }
                }
            }
        }
    }
    std::vector<double> dPre1(midCount);
    for (std::size_t i = 0; i < midCount; ++i) {
        dPre1[i] = dF[i] * (1.0 - f[i] * f[i]);
    }
    out.dW1.assign(w1Count, 0.0);
    out.dB1.assign(channelsMid, 0.0);
    for (int oc = 0; oc < channelsMid; ++oc) {
        for (int y = 0; y < height; ++y) {
            for (int xx = 0; xx < width; ++xx) {
                const double upstream = dPre1[(oc * height + y) * width + xx];
                out.dB1[oc] += upstream;
                for (int ic = 0; ic < channelsIn; ++ic) {
                    for (int ky = 0; ky < kernel; ++ky) {
                        for (int kx = 0; kx < kernel; ++kx) {
                            const int sy = y + ky - padding, sx = xx + kx - padding;
                            if (sy < 0 || sy >= height || sx < 0 || sx >= width) {
                                continue;
                            }
                            out.dW1[((oc * channelsIn + ic) * kernel + ky) * kernel + kx] +=
                                upstream * x[(ic * height + sy) * width + sx];
                        }
                    }
                }
            }
        }
    }
    return out;
}

void refAdamW(std::vector<double>& p, const std::vector<double>& g,
              std::vector<double>& m, std::vector<double>& v, int step)
{
    const double bc1 = 1.0 - std::pow(static_cast<double>(beta1), step);
    const double bc2 = 1.0 - std::pow(static_cast<double>(beta2), step);
    for (std::size_t i = 0; i < p.size(); ++i) {
        m[i] = beta1 * m[i] + (1.0 - beta1) * g[i];
        v[i] = beta2 * v[i] + (1.0 - beta2) * g[i] * g[i];
        p[i] -= learningRate * ((m[i] / bc1) / (std::sqrt(v[i] / bc2) + epsilon) +
                                 weightDecay * p[i]);
    }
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
            throw std::runtime_error("Result does not match the independent FP64 reference.");
        }
        maxError = std::max(maxError, error);
    }
    std::cout << name << ": checked=" << actual.size() << " max_abs_error=" << maxError << '\n';
    return maxError;
}

std::vector<float> tensorValues(const nn::Tensor& t)
{
    const float* data = t.data();
    return std::vector<float>(data, data + t.numel());
}

// CPU-only parity harness: T030 oracle vs FP64 reference + finite-difference control.
int runCpuOnly()
{
    const Fixture f = makeFixture();
    constexpr int steps = 4;

    std::cout << "harness: fixture ready" << std::endl;
    Oracle oracle(f);
    std::cout << "harness: oracle ready" << std::endl;
    std::vector<float> losses;
    for (int s = 0; s < steps; ++s) {
        losses.push_back(oracle.step());
        std::cout << "harness: step " << (s + 1) << " loss=" << losses.back() << std::endl;
    }
    std::cout << "t030_losses:";
    for (const float loss : losses) {
        std::cout << ' ' << loss;
    }
    std::cout << std::endl;
    std::cout << "harness: t030 loop done" << std::endl;

    RefParams ref{toDouble(f.w1), toDouble(f.b1), toDouble(f.w2), toDouble(f.b2),
                  toDouble(f.wh), toDouble(f.bh),
                  std::vector<double>(w1Count, 0.0), std::vector<double>(w1Count, 0.0),
                  std::vector<double>(channelsMid, 0.0), std::vector<double>(channelsMid, 0.0),
                  std::vector<double>(w2Count, 0.0), std::vector<double>(w2Count, 0.0),
                  std::vector<double>(1, 0.0), std::vector<double>(1, 0.0),
                  std::vector<double>(headCount, 0.0), std::vector<double>(headCount, 0.0),
                  std::vector<double>(headOut, 0.0), std::vector<double>(headOut, 0.0)};
    const auto xRef = toDouble(f.x);
    const auto targetRef = toDouble(f.target);
    std::vector<double> refLosses;
    for (int s = 1; s <= steps; ++s) {
        const RefOut out = refForward(xRef, targetRef, ref);
        refLosses.push_back(out.loss);
        refAdamW(ref.w1, out.dW1, ref.mW1, ref.vW1, s);
        refAdamW(ref.b1, out.dB1, ref.mB1, ref.vB1, s);
        refAdamW(ref.w2, out.dW2, ref.mW2, ref.vW2, s);
        refAdamW(ref.b2, out.dB2, ref.mB2, ref.vB2, s);
        refAdamW(ref.wh, out.dWh, ref.mWh, ref.vWh, s);
        refAdamW(ref.bh, out.dBh, ref.mBh, ref.vBh, s);
    }
    std::cout << "fp64_losses:";
    for (const double loss : refLosses) {
        std::cout << ' ' << loss;
    }
    std::cout << std::endl;
    std::cout << "harness: fp64 loop done" << std::endl;
    std::cout << "harness: checks start" << std::endl;
    check("loss_trajectory", losses, refLosses);
    std::cout << "harness: loss check done" << std::endl;
    check("oracle_w1", tensorValues(oracle.w1), ref.w1);
    check("oracle_b1", tensorValues(oracle.b1), ref.b1);
    check("oracle_w2", tensorValues(oracle.w2), ref.w2);
    check("oracle_b2", tensorValues(oracle.b2), ref.b2);
    check("oracle_wh", tensorValues(oracle.wh), ref.wh);
    check("oracle_bh", tensorValues(oracle.bh), ref.bh);

    // Finite-difference control on the head weight at the stopped (step-1) state:
    // central differences of the loss vs the backward gradient.
    std::cout << "harness: fd start" << std::endl;
    Oracle control(f);
    nn::zeroGrad(control.parameters);
    {
        const nn::Conv2dOptions options{.stride = 1, .padding = padding, .dilation = 1};
        const nn::Tensor features = nn::tanh(nn::conv2d(control.x, control.w1, control.b1, options));
        const nn::Tensor signal = nn::conv2d(features, control.w2, control.b2, options);
        const nn::Tensor flat =
            nn::reshape(signal, {1, static_cast<std::int64_t>(flatCount)});
        const nn::Tensor logits = nn::matmul(flat, control.wh) + control.bh;
        nn::mean((logits - control.target) * (logits - control.target)).backward();
    }
    // Copy: reassigning control.wh below replaces the node the reference would point into.
    const std::vector<float> grad = control.wh.grad();
    const float delta = 1e-3f;
    double maxRel = 0;
    const std::size_t probes[] = {0, headCount / 3, headCount / 2, headCount - 1};
    for (const std::size_t index : probes) {
        std::vector<float> saved = tensorValues(control.wh);
        saved[index] += delta;
        control.wh = nn::Tensor::fromData(control.wh.shape(), saved, true);
        control.parameters = {&control.w1, &control.b1, &control.w2, &control.b2, &control.wh, &control.bh};
        const double plus = control.lossOnly();
        saved[index] -= 2 * delta;
        control.wh = nn::Tensor::fromData(control.wh.shape(), saved, true);
        const double minus = control.lossOnly();
        const double fd = (plus - minus) / (2.0 * delta);
        const double rel = std::abs(fd - grad[index]) /
                           std::max(1e-6, static_cast<double>(std::abs(grad[index])));
        maxRel = std::max(maxRel, rel);
        std::cout << "fd_probe index=" << index << " backward=" << grad[index] << " fd=" << fd
                  << " rel=" << rel << '\n';
    }
    std::cout << "fd_max_rel_error=" << maxRel << std::endl;

    // Asymmetric (forward-difference) control on a conv1 weight at the stopped
    // step-1 state, against the T030 gradient: forward differences carry O(delta)
    // error, so the threshold is looser than the central-difference one above.
    {
        Oracle asym(f);
        nn::zeroGrad(asym.parameters);
        {
            const nn::Conv2dOptions options{.stride = 1, .padding = padding, .dilation = 1};
            const nn::Tensor features = nn::tanh(nn::conv2d(asym.x, asym.w1, asym.b1, options));
            const nn::Tensor signal = nn::conv2d(features, asym.w2, asym.b2, options);
            const nn::Tensor flat =
                nn::reshape(signal, {1, static_cast<std::int64_t>(flatCount)});
            const nn::Tensor logits = nn::matmul(flat, asym.wh) + asym.bh;
            nn::mean((logits - asym.target) * (logits - asym.target)).backward();
        }
        const std::vector<float> grad = asym.w1.grad(); // copy: node reassigned below
        const float delta = 1e-2f;
        double maxRelAsym = 0;
        const std::size_t probes[] = {0, w1Count / 3, w1Count / 2, w1Count - 1};
        for (const std::size_t index : probes) {
            std::vector<float> saved = tensorValues(asym.w1);
            const double base = asym.lossOnly();
            saved[index] += delta;
            asym.w1 = nn::Tensor::fromData(asym.w1.shape(), saved, true);
            asym.parameters = {&asym.w1, &asym.b1, &asym.w2, &asym.b2, &asym.wh, &asym.bh};
            const double fd = (asym.lossOnly() - base) / delta;
            const double rel = std::abs(fd - grad[index]) /
                               std::max(1e-6, static_cast<double>(std::abs(grad[index])));
            maxRelAsym = std::max(maxRelAsym, rel);
            std::cout << "fd_asym_probe index=" << index << " backward=" << grad[index]
                      << " fd_forward=" << fd << " rel=" << rel << '\n';
        }
        std::cout << "fd_asym_max_rel_error=" << maxRelAsym << std::endl;
        if (!(maxRelAsym < 1e-1)) {
            throw std::runtime_error("Asymmetric finite-difference control failed.");
        }
    }
    std::cout << "harness: fd control done" << std::endl;
    if (!(maxRel < 5e-2)) {
        throw std::runtime_error("Finite-difference gradient control failed.");
    }
    std::cout << "CPU-ONLY PARITY HARNESS PASS\n";
    return 0;
}

std::chrono::nanoseconds deviceTime(const sycl::event& event)
{
    const auto start = event.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto finish = event.get_profiling_info<sycl::info::event_profiling::command_end>();
    return finish > start ? std::chrono::nanoseconds(finish - start) : std::chrono::nanoseconds{0};
}

// Device resident runner (requires the sole A770 lease; compiled now, executed
// only after the parent assigns it). OneDNN convs + matmul on the context queue
// via the seam; tanh, loss gradient and AdamW are single-kernel SYCL submits.

int runDevice(int paritySteps, int soakSteps, double maxSeconds)
{
    const auto inventory = arcmesh::discoverArcDevices();
    if (!inventory.selected) {
        throw std::runtime_error("The resident graph probe requires one visible Arc A770 on Level Zero.");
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

#ifdef ARCMESH_PTI_TRACE
    // Opt-in PTI copy trace. Phases sample raw direction/bytes separately:
    // known-upload / warmup / steady / known-readback / soak. The steady and soak
    // phases are host-silent: any host-involving copy there is an evidence failure.
    arcmesh::probe::PtiCopyTracer ptiTracer;
    if (!ptiTracer.enabled()) {
        throw std::runtime_error("ARCMESH_PTI_TRACE build but PTI View unavailable.");
    }
#endif

    const Fixture f = makeFixture();

    // Logical dims {N,C,H,W}: nn::Tensor storage is NCHW-contiguous and the raw
    // uploads below are byte-copies, so the device descriptors must use nchw
    // (the previous {N,H,W,C}+nhwc ordering mismatched src C vs weights I and
    // made the conv-forward descriptor uncreatable on L0, status=2).
    const memory::desc xDesc({1, channelsIn, height, width}, Type::f32, Tag::nchw);
    const memory::desc midDesc({1, channelsMid, height, width}, Type::f32, Tag::nchw);
    const memory::desc outDesc({1, 1, height, width}, Type::f32, Tag::nchw);
    const memory::desc w1Desc({channelsMid, channelsIn, kernel, kernel}, Type::f32, Tag::oihw);
    const memory::desc w2Desc({1, channelsMid, kernel, kernel}, Type::f32, Tag::oihw);
    const memory::desc b1Desc({channelsMid}, Type::f32, Tag::x);
    const memory::desc b2Desc({1}, Type::f32, Tag::x);
    const memory::desc flatDesc({1, static_cast<dnnl::memory::dim>(flatCount)}, Type::f32, Tag::ab);
    const memory::desc flatTDesc({static_cast<dnnl::memory::dim>(flatCount), 1}, Type::f32,
                                 {1, static_cast<dnnl::memory::dim>(flatCount)});
    const memory::desc whDesc({static_cast<dnnl::memory::dim>(flatCount), headOut}, Type::f32, Tag::ab);
    const memory::desc whTDesc({headOut, static_cast<dnnl::memory::dim>(flatCount)}, Type::f32,
                               {1, headOut});
    const memory::desc logitsDesc({1, headOut}, Type::f32, Tag::ab);

    dnnl::primitive_attr attr;
    attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
    const memory::dims stride{1, 1}, pad{padding, padding};
    // Query support instead of assuming an algorithm: try the audited direct
    // convolution first; if oneDNN reports it uncreatable on this backend, let
    // oneDNN choose (algorithm::convolution_auto). Log the chosen descriptor either way.
    auto chooseAlgo = [&](const char* what) {
        try {
            const dnnl::convolution_forward::primitive_desc pd(dnnl.engine(),
                dnnl::prop_kind::forward_training, dnnl::algorithm::convolution_direct,
                xDesc, w1Desc, b1Desc, midDesc, stride, pad, pad, attr);
            std::cout << what << ": algorithm=direct is creatable on this backend\n";
            return dnnl::algorithm::convolution_direct;
        } catch (const dnnl::error& e) {
            std::cout << what << ": algorithm=direct NOT creatable (status=" << e.status
                      << "); choosing algorithm::convolution_auto\n";
            return dnnl::algorithm::convolution_auto;
        }
    };
    const dnnl::algorithm algorithm = chooseAlgo("conv1");
    const dnnl::convolution_forward::primitive_desc conv1Desc(dnnl.engine(),
        dnnl::prop_kind::forward_training, algorithm, xDesc, w1Desc, b1Desc, midDesc,
        stride, pad, pad, attr);
    const dnnl::convolution_forward::primitive_desc conv2Desc(dnnl.engine(),
        dnnl::prop_kind::forward_training, algorithm, midDesc, w2Desc, b2Desc, outDesc,
        stride, pad, pad, attr);
    std::cout << "chosen conv descriptors: requested_algorithm="
              << (algorithm == dnnl::algorithm::convolution_direct ? "direct" : "any")
              << " actual_algorithm="
              << (conv1Desc.get_algorithm() == dnnl::algorithm::convolution_direct ? "direct" : "other")
              << " src=nchw wei=oihw dst=nchw"
              << " conv1_scratchpad_bytes=" << conv1Desc.scratchpad_desc().get_size()
              << " conv2_scratchpad_bytes=" << conv2Desc.scratchpad_desc().get_size() << '\n';
    const dnnl::convolution_backward_data::primitive_desc conv1BwdDataDesc(dnnl.engine(),
        algorithm, xDesc, w1Desc, midDesc, stride, pad, pad, conv1Desc, attr);
    const dnnl::convolution_backward_data::primitive_desc conv2BwdDataDesc(dnnl.engine(),
        algorithm, midDesc, w2Desc, outDesc, stride, pad, pad, conv2Desc, attr);
    const dnnl::convolution_backward_weights::primitive_desc conv1BwdWDesc(dnnl.engine(),
        algorithm, xDesc, w1Desc, b1Desc, midDesc, stride, pad, pad, conv1Desc, attr);
    const dnnl::convolution_backward_weights::primitive_desc conv2BwdWDesc(dnnl.engine(),
        algorithm, midDesc, w2Desc, b2Desc, outDesc, stride, pad, pad, conv2Desc, attr);
    const dnnl::matmul::primitive_desc headDesc(dnnl.engine(), flatDesc, whDesc, logitsDesc, attr);
    const dnnl::matmul::primitive_desc headBwdWDesc(dnnl.engine(), flatTDesc, logitsDesc, whDesc, attr);
    const dnnl::matmul::primitive_desc headBwdDataDesc(dnnl.engine(), logitsDesc, whTDesc, flatDesc, attr);

    const memory::desc conv1Scratch = conv1Desc.scratchpad_desc();
    const memory::desc conv2Scratch = conv2Desc.scratchpad_desc();
    const memory::desc conv1BwdDataScratch = conv1BwdDataDesc.scratchpad_desc();
    const memory::desc conv2BwdDataScratch = conv2BwdDataDesc.scratchpad_desc();
    const memory::desc conv1BwdWScratch = conv1BwdWDesc.scratchpad_desc();
    const memory::desc conv2BwdWScratch = conv2BwdWDesc.scratchpad_desc();
    const memory::desc headScratch = headDesc.scratchpad_desc();
    const memory::desc headBwdWScratch = headBwdWDesc.scratchpad_desc();
    const memory::desc headBwdDataScratch = headBwdDataDesc.scratchpad_desc();
    const std::size_t scratchBytes = std::max({conv1Scratch.get_size(), conv2Scratch.get_size(),
        conv1BwdDataScratch.get_size(), conv2BwdDataScratch.get_size(), conv1BwdWScratch.get_size(),
        conv2BwdWScratch.get_size(), headScratch.get_size(), headBwdWScratch.get_size(),
        headBwdDataScratch.get_size()});
    struct alignas(64) ScratchByte { std::uint8_t value; };

    const dnnl::convolution_forward conv1(conv1Desc), conv2(conv2Desc);
    const dnnl::convolution_backward_data conv1BwdData(conv1BwdDataDesc), conv2BwdData(conv2BwdDataDesc);
    const dnnl::convolution_backward_weights conv1BwdW(conv1BwdWDesc), conv2BwdW(conv2BwdWDesc);
    const dnnl::matmul head(headDesc), headBwdW(headBwdWDesc), headBwdData(headBwdDataDesc);

    {
        auto x = context.allocate<float>(xCount);
        auto w1 = context.allocate<float>(w1Count);
        auto b1 = context.allocate<float>(channelsMid);
        auto fBuf = context.allocate<float>(midCount);
        auto w2 = context.allocate<float>(w2Count);
        auto b2 = context.allocate<float>(1);
        auto s = context.allocate<float>(flatCount);
        auto wh = context.allocate<float>(headCount);
        auto bh = context.allocate<float>(headOut);
        auto logits = context.allocate<float>(headOut);
        auto target = context.allocate<float>(headOut);
        auto dF = context.allocate<float>(midCount);
        auto dS = context.allocate<float>(flatCount);
        auto dLogits = context.allocate<float>(headOut);
        auto dx = context.allocate<float>(xCount);
        auto dw1 = context.allocate<float>(w1Count);
        auto db1 = context.allocate<float>(channelsMid);
        auto dw2 = context.allocate<float>(w2Count);
        auto db2 = context.allocate<float>(1);
        auto dwh = context.allocate<float>(headCount);
        auto dbh = context.allocate<float>(headOut);
        auto mW1 = context.allocate<float>(w1Count), vW1 = context.allocate<float>(w1Count);
        auto mB1 = context.allocate<float>(channelsMid), vB1 = context.allocate<float>(channelsMid);
        auto mW2 = context.allocate<float>(w2Count), vW2 = context.allocate<float>(w2Count);
        auto mB2 = context.allocate<float>(1), vB2 = context.allocate<float>(1);
        auto mWh = context.allocate<float>(headCount), vWh = context.allocate<float>(headCount);
        auto mBh = context.allocate<float>(headOut), vBh = context.allocate<float>(headOut);
        auto scratch = context.allocate<ScratchByte>(std::max<std::size_t>(scratchBytes, 1));
        std::cout << "scratchpad_bytes=" << scratchBytes << '\n';
        std::cout << "memory_resident: owned_bytes=" << context.memoryStats().ownedBytes << '\n';

#ifdef ARCMESH_PTI_TRACE
        ptiTracer.beginPhase("known-upload", false);
#endif
        // Explicit transfer phase 1: the only uploads of the whole run.
        dnnl.upload(x, f.x);
        dnnl.upload(w1, f.w1);
        dnnl.upload(b1, f.b1);
        dnnl.upload(w2, f.w2);
        dnnl.upload(b2, f.b2);
        dnnl.upload(wh, f.wh);
        dnnl.upload(bh, f.bh);
        dnnl.upload(target, f.target);
        dnnl.upload(mW1, std::vector<float>(w1Count, 0.0f));
        dnnl.upload(vW1, std::vector<float>(w1Count, 0.0f));
        dnnl.upload(mB1, std::vector<float>(channelsMid, 0.0f));
        dnnl.upload(vB1, std::vector<float>(channelsMid, 0.0f));
        dnnl.upload(mW2, std::vector<float>(w2Count, 0.0f));
        dnnl.upload(vW2, std::vector<float>(w2Count, 0.0f));
        dnnl.upload(mB2, std::vector<float>(1, 0.0f));
        dnnl.upload(vB2, std::vector<float>(1, 0.0f));
        dnnl.upload(mWh, std::vector<float>(headCount, 0.0f));
        dnnl.upload(vWh, std::vector<float>(headCount, 0.0f));
        dnnl.upload(mBh, std::vector<float>(headOut, 0.0f));
        dnnl.upload(vBh, std::vector<float>(headOut, 0.0f));
#ifdef ARCMESH_PTI_TRACE
        ptiTracer.flush();
        ptiTracer.print("pti_known_upload");
#endif

        // One step: 19 launches; ALL returned events are summed for device time
        // (the oneDNN event may mark a barrier, so wall and event time are apart).
        sycl::event lastEvent;
        auto submitStep = [&](int t, std::vector<sycl::event>& events) {
            const std::vector<sycl::event> previous =
                t == 1 ? std::vector<sycl::event>{} : std::vector<sycl::event>{lastEvent};
            events.push_back(dnnl.execute(conv1, previous,
                [&](std::span<const sycl::event>, float* xp, float* w1p, float* b1p, float* fp,
                    ScratchByte* sp) {
                    std::unordered_map<int, memory> args;
                    args[DNNL_ARG_SRC] = dnnl.bindUsm(xDesc, xp);
                    args[DNNL_ARG_WEIGHTS] = dnnl.bindUsm(w1Desc, w1p);
                    args[DNNL_ARG_BIAS] = dnnl.bindUsm(b1Desc, b1p);
                    args[DNNL_ARG_DST] = dnnl.bindUsm(midDesc, fp);
                    if (scratchBytes != 0) {
                        args[DNNL_ARG_SCRATCHPAD] = dnnl.bindUsm(conv1Scratch, sp);
                    }
                    return args;
                }, x, w1, b1, fBuf, scratch));
            events.push_back(context.submit(
                [](sycl::handler& handler, float* fp) {
                    handler.parallel_for(sycl::range<1>{midCount}, [=](sycl::id<1> i) {
                        const std::size_t k = static_cast<std::size_t>(i[0]);
                        fp[k] = sycl::tanh(fp[k]);
                    });
                }, fBuf));
            events.push_back(dnnl.execute(conv2, std::vector<sycl::event>{events[0], events[1]},
                [&](std::span<const sycl::event>, float* fp, float* w2p, float* b2p, float* sp_,
                    ScratchByte* sp) {
                    std::unordered_map<int, memory> args;
                    args[DNNL_ARG_SRC] = dnnl.bindUsm(midDesc, fp);
                    args[DNNL_ARG_WEIGHTS] = dnnl.bindUsm(w2Desc, w2p);
                    args[DNNL_ARG_BIAS] = dnnl.bindUsm(b2Desc, b2p);
                    args[DNNL_ARG_DST] = dnnl.bindUsm(outDesc, sp_);
                    if (scratchBytes != 0) {
                        args[DNNL_ARG_SCRATCHPAD] = dnnl.bindUsm(conv2Scratch, sp);
                    }
                    return args;
                }, fBuf, w2, b2, s, scratch));
            events.push_back(dnnl.execute(head, std::vector<sycl::event>{events[2]},
                [&](std::span<const sycl::event>, float* sp_, float* whp, float* lp,
                    ScratchByte* sp) {
                    std::unordered_map<int, memory> args;
                    args[DNNL_ARG_SRC] = dnnl.bindUsm(flatDesc, sp_);
                    args[DNNL_ARG_WEIGHTS] = dnnl.bindUsm(whDesc, whp);
                    args[DNNL_ARG_DST] = dnnl.bindUsm(logitsDesc, lp);
                    if (scratchBytes != 0) {
                        args[DNNL_ARG_SCRATCHPAD] = dnnl.bindUsm(headScratch, sp);
                    }
                    return args;
                }, s, wh, logits, scratch));
            events.push_back(context.submit(
                [](sycl::handler& handler, const float* bhp, float* lp) {
                    handler.parallel_for(sycl::range<1>{static_cast<std::size_t>(headOut)},
                        [=](sycl::id<1> i) {
                            const std::size_t k = static_cast<std::size_t>(i[0]);
                            lp[k] += bhp[k];
                        });
                }, bh, logits));
            events.push_back(context.submit(
                [](sycl::handler& handler, const float* lp, const float* tp, float* dlp, float* dbhp) {
                    handler.parallel_for(sycl::range<1>{static_cast<std::size_t>(headOut)},
                        [=](sycl::id<1> i) {
                            const std::size_t k = static_cast<std::size_t>(i[0]);
                            dlp[k] = 2.0f * (lp[k] - tp[k]) / static_cast<float>(headOut);
                            dbhp[k] = dlp[k];
                        });
                }, logits, target, dLogits, dbh));
            const std::vector<sycl::event> bwdDeps{events[3], events[4], events[5]};
            events.push_back(dnnl.execute(headBwdW, bwdDeps,
                [&](std::span<const sycl::event>, float* sp_, float* dlp, float* dwhp,
                    ScratchByte* sp) {
                    std::unordered_map<int, memory> args;
                    args[DNNL_ARG_SRC] = dnnl.bindUsm(flatTDesc, sp_);
                    args[DNNL_ARG_WEIGHTS] = dnnl.bindUsm(logitsDesc, dlp);
                    args[DNNL_ARG_DST] = dnnl.bindUsm(whDesc, dwhp);
                    if (scratchBytes != 0) {
                        args[DNNL_ARG_SCRATCHPAD] = dnnl.bindUsm(headBwdWScratch, sp);
                    }
                    return args;
                }, s, dLogits, dwh, scratch));
            events.push_back(dnnl.execute(headBwdData, bwdDeps,
                [&](std::span<const sycl::event>, float* dlp, float* whp, float* dsp,
                    ScratchByte* sp) {
                    std::unordered_map<int, memory> args;
                    args[DNNL_ARG_SRC] = dnnl.bindUsm(logitsDesc, dlp);
                    args[DNNL_ARG_WEIGHTS] = dnnl.bindUsm(whTDesc, whp);
                    args[DNNL_ARG_DST] = dnnl.bindUsm(flatDesc, dsp);
                    if (scratchBytes != 0) {
                        args[DNNL_ARG_SCRATCHPAD] = dnnl.bindUsm(headBwdDataScratch, sp);
                    }
                    return args;
                }, dLogits, wh, dS, scratch));
            const std::vector<sycl::event> conv2Deps{events[2], events[7]};
            events.push_back(dnnl.execute(conv2BwdData, conv2Deps,
                [&](std::span<const sycl::event>, float* dFp, float* w2p, float* dSp,
                    ScratchByte* sp) {
                    std::unordered_map<int, memory> args;
                    args[DNNL_ARG_DIFF_SRC] = dnnl.bindUsm(midDesc, dFp);
                    args[DNNL_ARG_WEIGHTS] = dnnl.bindUsm(w2Desc, w2p);
                    args[DNNL_ARG_DIFF_DST] = dnnl.bindUsm(outDesc, dSp);
                    if (scratchBytes != 0) {
                        args[DNNL_ARG_SCRATCHPAD] = dnnl.bindUsm(conv2BwdDataScratch, sp);
                    }
                    return args;
                }, dF, w2, dS, scratch));
            events.push_back(context.submit(
                [](sycl::handler& handler, const float* fp, float* dFp) {
                    handler.parallel_for(sycl::range<1>{midCount}, [=](sycl::id<1> i) {
                        const std::size_t k = static_cast<std::size_t>(i[0]);
                        dFp[k] *= 1.0f - fp[k] * fp[k];
                    });
                }, fBuf, dF));
            const std::vector<sycl::event> conv1Deps{events[0], events[9]};
            events.push_back(dnnl.execute(conv2BwdW, conv2Deps,
                [&](std::span<const sycl::event>, float* fp, float* dSp, float* dw2p, float* db2p,
                    ScratchByte* sp) {
                    std::unordered_map<int, memory> args;
                    args[DNNL_ARG_SRC] = dnnl.bindUsm(midDesc, fp);
                    args[DNNL_ARG_DIFF_DST] = dnnl.bindUsm(outDesc, dSp);
                    args[DNNL_ARG_DIFF_WEIGHTS] = dnnl.bindUsm(w2Desc, dw2p);
                    args[DNNL_ARG_DIFF_BIAS] = dnnl.bindUsm(b2Desc, db2p);
                    if (scratchBytes != 0) {
                        args[DNNL_ARG_SCRATCHPAD] = dnnl.bindUsm(conv2BwdWScratch, sp);
                    }
                    return args;
                }, fBuf, dS, dw2, db2, scratch));
            events.push_back(dnnl.execute(conv1BwdData, conv1Deps,
                [&](std::span<const sycl::event>, float* dxp, float* w1p, float* dFp,
                    ScratchByte* sp) {
                    std::unordered_map<int, memory> args;
                    args[DNNL_ARG_DIFF_SRC] = dnnl.bindUsm(xDesc, dxp);
                    args[DNNL_ARG_WEIGHTS] = dnnl.bindUsm(w1Desc, w1p);
                    args[DNNL_ARG_DIFF_DST] = dnnl.bindUsm(midDesc, dFp);
                    if (scratchBytes != 0) {
                        args[DNNL_ARG_SCRATCHPAD] = dnnl.bindUsm(conv1BwdDataScratch, sp);
                    }
                    return args;
                }, dx, w1, dF, scratch));
            events.push_back(dnnl.execute(conv1BwdW, conv1Deps,
                [&](std::span<const sycl::event>, float* xp, float* dFp, float* dw1p, float* db1p,
                    ScratchByte* sp) {
                    std::unordered_map<int, memory> args;
                    args[DNNL_ARG_SRC] = dnnl.bindUsm(xDesc, xp);
                    args[DNNL_ARG_DIFF_DST] = dnnl.bindUsm(midDesc, dFp);
                    args[DNNL_ARG_DIFF_WEIGHTS] = dnnl.bindUsm(w1Desc, dw1p);
                    args[DNNL_ARG_DIFF_BIAS] = dnnl.bindUsm(b1Desc, db1p);
                    if (scratchBytes != 0) {
                        args[DNNL_ARG_SCRATCHPAD] = dnnl.bindUsm(conv1BwdWScratch, sp);
                    }
                    return args;
                }, x, dF, dw1, db1, scratch));

            const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(t));
            const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(t));
            const auto adamW = [&](auto& p, auto& g, auto& m, auto& v, std::size_t count) {
                return context.submit(
                    [=](sycl::handler& handler, float* pp, const float* gp, float* mp, float* vp) {
                        handler.parallel_for(sycl::range<1>{count}, [=](sycl::id<1> i) {
                            const std::size_t k = static_cast<std::size_t>(i[0]);
                            const float gv = gp[k];
                            mp[k] = beta1 * mp[k] + (1.0f - beta1) * gv;
                            vp[k] = beta2 * vp[k] + (1.0f - beta2) * gv * gv;
                            pp[k] -= learningRate * ((mp[k] / bc1) /
                                (sycl::sqrt(vp[k] / bc2) + epsilon) + weightDecay * pp[k]);
                        });
                    }, p, g, m, v);
            };
            events.push_back(adamW(w1, dw1, mW1, vW1, w1Count));
            events.push_back(adamW(b1, db1, mB1, vB1, channelsMid));
            events.push_back(adamW(w2, dw2, mW2, vW2, w2Count));
            events.push_back(adamW(b2, db2, mB2, vB2, 1));
            events.push_back(adamW(wh, dwh, mWh, vWh, headCount));
            lastEvent = adamW(bh, dbh, mBh, vBh, headOut);
            events.push_back(lastEvent);
        };

        auto runTimedStep = [&](int t, const char* label) {
            std::vector<sycl::event> events;
            const auto wallStart = std::chrono::steady_clock::now();
            submitStep(t, events);
            context.wait(lastEvent);
            const auto wall = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - wallStart);
            std::chrono::nanoseconds deviceSum{0};
            for (const auto& event : events) { // ALL events, incl. all six AdamW launches
                deviceSum += deviceTime(event);
            }
            std::cout << "step=" << t << " wall_us="
                      << std::chrono::duration_cast<std::chrono::microseconds>(wall).count()
                      << " event_device_us="
                      << std::chrono::duration_cast<std::chrono::microseconds>(deviceSum).count()
                      << ' ' << label << '\n';
            std::this_thread::sleep_for(stepYield);
        };

        // --- Parity phase: exact fixed step count, aligned with the CPU oracle ---
#ifdef ARCMESH_PTI_TRACE
        ptiTracer.beginPhase("warmup", true);
#endif
        arcmesh::probe::TransferLog parityTransfers;
        for (int t = 1; t <= paritySteps; ++t) {
#ifdef ARCMESH_PTI_TRACE
            if (t == 2) {
                ptiTracer.beginPhase("steady", true);
            }
#endif
            runTimedStep(t, t == 1 ? "warm" : "steady-parity");
            if (t == 1) {
                parityTransfers = dnnl.transfers();
            }
        }
        std::cout << "parity_steps=" << paritySteps << std::endl;
        if (dnnl.transfers().hostToDeviceOps != parityTransfers.hostToDeviceOps ||
            dnnl.transfers().deviceToHostOps != parityTransfers.deviceToHostOps) {
            throw std::runtime_error("Hidden host-visible transfer during the parity phase.");
        }

        // --- Known readback phase: the only downloads, at the aligned parity step ---
#ifdef ARCMESH_PTI_TRACE
        ptiTracer.beginPhase("known-readback", false);
#endif
        std::vector<float> logitsGpu(headOut);
        std::vector<float> w1Gpu(w1Count), b1Gpu(channelsMid), w2Gpu(w2Count), b2Gpu(1),
            whGpu(headCount), bhGpu(headOut);
        std::vector<float> dW1Gpu(w1Count), dB1Gpu(channelsMid), dW2Gpu(w2Count), dB2Gpu(1),
            dWhGpu(headCount), dBhGpu(headOut);
        std::vector<float> mW1Gpu(w1Count), vW1Gpu(w1Count), mB1Gpu(channelsMid), vB1Gpu(channelsMid),
            mW2Gpu(w2Count), vW2Gpu(w2Count), mB2Gpu(1), vB2Gpu(1),
            mWhGpu(headCount), vWhGpu(headCount), mBhGpu(headOut), vBhGpu(headOut);
        dnnl.download(logits, logitsGpu);
        dnnl.download(w1, w1Gpu);
        dnnl.download(b1, b1Gpu);
        dnnl.download(w2, w2Gpu);
        dnnl.download(b2, b2Gpu);
        dnnl.download(wh, whGpu);
        dnnl.download(bh, bhGpu);
        dnnl.download(dw1, dW1Gpu);
        dnnl.download(db1, dB1Gpu);
        dnnl.download(dw2, dW2Gpu);
        dnnl.download(db2, dB2Gpu);
        dnnl.download(dwh, dWhGpu);
        dnnl.download(dbh, dBhGpu);
        dnnl.download(mW1, mW1Gpu);
        dnnl.download(vW1, vW1Gpu);
        dnnl.download(mB1, mB1Gpu);
        dnnl.download(vB1, vB1Gpu);
        dnnl.download(mW2, mW2Gpu);
        dnnl.download(vW2, vW2Gpu);
        dnnl.download(mB2, mB2Gpu);
        dnnl.download(vB2, vB2Gpu);
        dnnl.download(mWh, mWhGpu);
        dnnl.download(vWh, vWhGpu);
        dnnl.download(mBh, mBhGpu);
        dnnl.download(vBh, vBhGpu);
#ifdef ARCMESH_PTI_TRACE
        ptiTracer.flush();
        ptiTracer.print("pti_parity_phases");
#endif

        const auto& transfers1 = dnnl.transfers();
        std::cout << "transfers_after_parity: h2d_ops=" << transfers1.hostToDeviceOps
                  << " d2h_ops=" << transfers1.deviceToHostOps << std::endl;
        if (transfers1.hostToDeviceOps != 20 || transfers1.deviceToHostOps != 25) {
            throw std::runtime_error("Unexpected transfer count after parity phase.");
        }

        // Finite checks on every read-back array.
        const std::vector<std::pair<const char*, std::vector<float>>> allReadbacks{
            {"logits", logitsGpu}, {"w1", w1Gpu}, {"b1", b1Gpu}, {"w2", w2Gpu}, {"b2", b2Gpu},
            {"wh", whGpu}, {"bh", bhGpu}, {"dw1", dW1Gpu}, {"db1", dB1Gpu}, {"dw2", dW2Gpu},
            {"db2", dB2Gpu}, {"dwh", dWhGpu}, {"dbh", dBhGpu}, {"mW1", mW1Gpu}, {"vW1", vW1Gpu},
            {"mB1", mB1Gpu}, {"vB1", vB1Gpu}, {"mW2", mW2Gpu}, {"vW2", vW2Gpu}, {"mB2", mB2Gpu},
            {"vB2", vB2Gpu}, {"mWh", mWhGpu}, {"vWh", vWhGpu}, {"mBh", mBhGpu}, {"vBh", vBhGpu}};
        for (const auto& [name, values] : allReadbacks) {
            for (const float value : values) {
                if (!std::isfinite(value)) {
                    throw std::runtime_error(std::string("Non-finite value in readback ") + name);
                }
            }
        }
        std::cout << "finite_checks=25 PASS" << std::endl;

        // T030 CPU oracle at the SAME aligned parity step count: params, logits, grads.
        Oracle oracle(f);
        for (int t = 0; t < paritySteps; ++t) {
            oracle.step();
        }
        check("device_logits_vs_t030", logitsGpu, toDouble(oracle.lastLogits));
        check("device_w1_vs_t030", w1Gpu, toDouble(tensorValues(oracle.w1)));
        check("device_b1_vs_t030", b1Gpu, toDouble(tensorValues(oracle.b1)));
        check("device_w2_vs_t030", w2Gpu, toDouble(tensorValues(oracle.w2)));
        check("device_b2_vs_t030", b2Gpu, toDouble(tensorValues(oracle.b2)));
        check("device_wh_vs_t030", whGpu, toDouble(tensorValues(oracle.wh)));
        check("device_bh_vs_t030", bhGpu, toDouble(tensorValues(oracle.bh)));
        check("device_dw1_vs_t030", dW1Gpu, toDouble(oracle.w1.grad()));
        check("device_db1_vs_t030", dB1Gpu, toDouble(oracle.b1.grad()));
        check("device_dw2_vs_t030", dW2Gpu, toDouble(oracle.w2.grad()));
        check("device_db2_vs_t030", dB2Gpu, toDouble(oracle.b2.grad()));
        check("device_dwh_vs_t030", dWhGpu, toDouble(oracle.wh.grad()));
        check("device_dbh_vs_t030", dBhGpu, toDouble(oracle.bh.grad()));

        // FP64 reference over the same parity steps: all 12 optimizer moment arrays.
        RefParams ref{toDouble(f.w1), toDouble(f.b1), toDouble(f.w2), toDouble(f.b2),
                      toDouble(f.wh), toDouble(f.bh),
                      std::vector<double>(w1Count, 0.0), std::vector<double>(w1Count, 0.0),
                      std::vector<double>(channelsMid, 0.0), std::vector<double>(channelsMid, 0.0),
                      std::vector<double>(w2Count, 0.0), std::vector<double>(w2Count, 0.0),
                      std::vector<double>(1, 0.0), std::vector<double>(1, 0.0),
                      std::vector<double>(headCount, 0.0), std::vector<double>(headCount, 0.0),
                      std::vector<double>(headOut, 0.0), std::vector<double>(headOut, 0.0)};
        const auto xRef = toDouble(f.x);
        const auto targetRef = toDouble(f.target);
        for (int t = 1; t <= paritySteps; ++t) {
            const RefOut out = refForward(xRef, targetRef, ref);
            refAdamW(ref.w1, out.dW1, ref.mW1, ref.vW1, t);
            refAdamW(ref.b1, out.dB1, ref.mB1, ref.vB1, t);
            refAdamW(ref.w2, out.dW2, ref.mW2, ref.vW2, t);
            refAdamW(ref.b2, out.dB2, ref.mB2, ref.vB2, t);
            refAdamW(ref.wh, out.dWh, ref.mWh, ref.vWh, t);
            refAdamW(ref.bh, out.dBh, ref.mBh, ref.vBh, t);
        }
        check("device_mW1_vs_fp64", mW1Gpu, ref.mW1);
        check("device_vW1_vs_fp64", vW1Gpu, ref.vW1);
        check("device_mB1_vs_fp64", mB1Gpu, ref.mB1);
        check("device_vB1_vs_fp64", vB1Gpu, ref.vB1);
        check("device_mW2_vs_fp64", mW2Gpu, ref.mW2);
        check("device_vW2_vs_fp64", vW2Gpu, ref.vW2);
        check("device_mB2_vs_fp64", mB2Gpu, ref.mB2);
        check("device_vB2_vs_fp64", vB2Gpu, ref.vB2);
        check("device_mWh_vs_fp64", mWhGpu, ref.mWh);
        check("device_vWh_vs_fp64", vWhGpu, ref.vWh);
        check("device_mBh_vs_fp64", mBhGpu, ref.mBh);
        check("device_vBh_vs_fp64", vBhGpu, ref.vBh);

        // --- Sustained soak: same resident state, capped by steps AND seconds ---
        const auto soakStart = std::chrono::steady_clock::now();
#ifdef ARCMESH_PTI_TRACE
        ptiTracer.beginPhase("soak", true);
#endif
        int soakDone = 0;
        for (int t = paritySteps + 1; t <= paritySteps + soakSteps; ++t) {
            runTimedStep(t, "steady-soak");
            ++soakDone;
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - soakStart).count()
                    >= maxSeconds) {
                break;
            }
        }
        std::cout << "soak_steps=" << soakDone
                  << " soak_seconds="
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - soakStart).count()
                  << std::endl;
        if (dnnl.transfers().hostToDeviceOps != transfers1.hostToDeviceOps ||
            dnnl.transfers().deviceToHostOps != transfers1.deviceToHostOps) {
            throw std::runtime_error("Hidden host-visible transfer during the soak.");
        }
        std::cout << "soak_transfers_unchanged=true" << std::endl;
#ifdef ARCMESH_PTI_TRACE
        ptiTracer.flush();
        ptiTracer.print("pti_all_phases");
        if (ptiTracer.total().failures != 0) {
            throw std::runtime_error("PTI evidence failure (status/unknown/host-involving in silent phase).");
        }
#endif
    }
    std::cout << "memory_after_scope: owned_bytes=" << context.memoryStats().ownedBytes << '\n';
    if (context.memoryStats().ownedBytes != 0) {
        throw std::runtime_error("Resident buffers were not released after their last-use events.");
    }

    // Cooperative cancellation, documented accurately: this is a PRE-SUBMIT
    // control on a fresh context whose stop was already requested — it validates
    // that checkpoint() and submit() refuse with GpuErrorCode::cancelled. It does
    // NOT test in-flight kernel cancellation (the T002 contract allows in-flight
    // kernels to finish; that path is not measured here).
    std::stop_source stopSource;
    arcmesh::DeviceContext cancelContext(inventory.selected->device, {}, stopSource.get_token());
    stopSource.request_stop();
    bool cancelSeen = false;
    try {
        cancelContext.checkpoint();
    } catch (const arcmesh::GpuError& error) {
        cancelSeen = error.code() == arcmesh::GpuErrorCode::cancelled;
    }
    bool submitBlocked = false;
    try {
        auto scratch = cancelContext.allocate<float>(1);
        cancelContext.submit([](sycl::handler&, float*) {}, scratch);
    } catch (const arcmesh::GpuError& error) {
        submitBlocked = error.code() == arcmesh::GpuErrorCode::cancelled;
    }
    std::cout << "cancel_checkpoint_seen=" << cancelSeen << " cancel_submit_blocked=" << submitBlocked
              << std::endl;
    if (!cancelSeen || !submitBlocked) {
        throw std::runtime_error("Cooperative cancellation invariant failed.");
    }

    std::cout << "not_measured: XMX utilization, per-kernel times inside oneDNN primitives "
                 "(returned event may mark a barrier), driver-internal migrations, power, p99 "
                 "latencies, coverage beyond the soak cap" << std::endl;
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    // Unbuffered stdout: redirected capture (monitor workload.log) must receive
    // every line as it is produced, not lose the buffer at exit.
    std::cout << std::unitbuf;
    bool cpuOnly = false;
    int paritySteps = 8;        // exact GPU-vs-T030 parity step count (aligned both sides)
    int soakSteps = 1000000;    // high cap so the wall clock binds, not the step cap
    double maxSeconds = 30.0;   // sustained-window wall cap (measured after step 1)
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--cpu-only") {
            cpuOnly = true;
        } else if (arg == "--parity-steps" && i + 1 < argc) {
            paritySteps = std::stoi(argv[++i]);
        } else if (arg == "--soak-steps" && i + 1 < argc) {
            soakSteps = std::stoi(argv[++i]);
        } else if (arg == "--max-seconds" && i + 1 < argc) {
            maxSeconds = std::stod(argv[++i]);
        }
    }
    try {
        if (cpuOnly) {
            return runCpuOnly();
        }
        return runDevice(paritySteps, soakSteps, maxSeconds);
    } catch (const dnnl::error& error) {
        std::cerr << "oneDNN status=" << static_cast<int>(error.status) << ": " << error.what() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
    }
    return 1;
}
