#include "gpu/runtime.h"

#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <iostream>
#include <mutex>
#include <string_view>
#include <unordered_map>

namespace {

using dnnl::memory;
using dnnl::primitive;
using dnnl::primitive_desc_base;
using Type = memory::data_type;
using Tag = memory::format_tag;
using Bf16 = sycl::ext::oneapi::bfloat16;

template<class T>
std::vector<T> fixture(std::size_t count, int seed)
{
    std::vector<T> values(count);
    for (std::size_t i = 0; i < count; ++i) {
        const int sample = static_cast<int>((i * 17 + i / 11 + seed) % 19) - 9;
        values[i] = static_cast<T>(sample / 16.0f);
    }
    return values;
}

class Probe {
public:
    explicit Probe(const sycl::device& device)
        : queue_(device, [this](sycl::exception_list errors) {
              const std::lock_guard lock(mutex_);
              if (!error_ && errors.begin() != errors.end()) {
                  error_ = *errors.begin();
              }
          }, sycl::property::queue::in_order{}),
          engine_(dnnl::sycl_interop::make_engine(device, queue_.get_context())),
          stream_(dnnl::sycl_interop::make_stream(engine_, queue_))
    {
        if (engine_.get_kind() != dnnl::engine::kind::gpu ||
            dnnl::sycl_interop::get_device(engine_) != device ||
            dnnl::sycl_interop::get_context(engine_) != queue_.get_context() ||
            dnnl::sycl_interop::get_queue(stream_) != queue_) {
            throw std::runtime_error("oneDNN did not retain the selected GPU, context and queue.");
        }
    }

    [[nodiscard]] const dnnl::engine& engine() const { return engine_; }

    [[nodiscard]] memory allocate(const memory::desc& desc) const
    {
        return dnnl::sycl_interop::make_memory(desc, engine_, dnnl::sycl_interop::memory_kind::usm);
    }

    template<class T>
    void upload(const memory& target, const std::vector<T>& values)
    {
        if (target.get_desc().get_size() != values.size() * sizeof(T)) {
            throw std::runtime_error("Host fixture and oneDNN memory sizes differ.");
        }
        queue_.memcpy(target.get_data_handle(), values.data(), values.size() * sizeof(T));
        wait();
    }

    void run(std::string_view name, const primitive_desc_base& desc, const primitive& operation,
             std::unordered_map<int, memory> args)
    {
        auto scratchpad = desc.scratchpad_desc();
        if (scratchpad.get_size() != 0) {
            args.emplace(DNNL_ARG_SCRATCHPAD, allocate(scratchpad));
        }
        const auto start = std::chrono::steady_clock::now();
        try {
            dnnl::sycl_interop::execute(operation, stream_, args);
            wait();
        } catch (...) {
            queue_.wait();
            throw;
        }
        const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count();
        std::cout << name << ": implementation=" << desc.impl_info_str()
                  << " scratchpad_bytes=" << scratchpad.get_size() << " wall_us=" << micros << '\n';
    }

    template<class T>
    void verify(std::string_view name, const memory& output, const std::vector<double>& expected)
    {
        std::vector<T> actual(expected.size());
        if (output.get_desc().get_size() != actual.size() * sizeof(T)) {
            throw std::runtime_error("CPU reference and oneDNN output sizes differ.");
        }
        queue_.memcpy(actual.data(), output.get_data_handle(), actual.size() * sizeof(T));
        wait();
        double maxError = 0;
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const auto gpu = static_cast<double>(static_cast<float>(actual[i]));
            const auto reference = static_cast<float>(static_cast<T>(static_cast<float>(expected[i])));
            const auto error = std::abs(gpu - reference);
            if (!std::isfinite(gpu) || error > 1e-5) {
                std::cerr << name << ": index=" << i << " expected=" << reference << " got=" << gpu << '\n';
                throw std::runtime_error("oneDNN result does not match the CPU reference.");
            }
            maxError = std::max(maxError, error);
        }
        std::cout << name << ": checked=" << actual.size() << " max_abs_error=" << maxError << '\n';
    }

private:
    void wait()
    {
        queue_.wait_and_throw();
        const std::lock_guard lock(mutex_);
        if (error_) {
            std::rethrow_exception(error_);
        }
    }

    std::mutex mutex_;
    std::exception_ptr error_;
    sycl::queue queue_;
    dnnl::engine engine_;
    dnnl::stream stream_;
};

template<class T>
void matmul(Probe& probe, Type type, std::string_view label)
{
    constexpr int rows = 31, inner = 32, columns = 48;
    const memory::desc source({rows, inner}, type, Tag::ab);
    const memory::desc weights({inner, columns}, type, Tag::ab);
    const memory::desc weightTranspose({columns, inner}, type, {1, columns});
    const memory::desc sourceTranspose({inner, rows}, type, {1, inner});
    const memory::desc upstream({rows, columns}, type, Tag::ab);
    const memory::desc destination({rows, columns}, Type::f32, Tag::ab);
    const memory::desc diffSource({rows, inner}, Type::f32, Tag::ab);
    const memory::desc diffWeights({inner, columns}, Type::f32, Tag::ab);
    const auto x = fixture<T>(rows * inner, 1);
    const auto w = fixture<T>(inner * columns, 5);
    const auto dy = fixture<T>(rows * columns, 7);
    auto input = probe.allocate(source);
    auto filter = probe.allocate(weights);
    auto gradient = probe.allocate(upstream);
    auto output = probe.allocate(destination);
    auto dx = probe.allocate(diffSource);
    auto dw = probe.allocate(diffWeights);
    probe.upload(input, x);
    probe.upload(filter, w);
    probe.upload(gradient, dy);
    const auto xt = dnnl::sycl_interop::make_memory(sourceTranspose, probe.engine(),
        dnnl::sycl_interop::memory_kind::usm, input.get_data_handle());
    const auto wt = dnnl::sycl_interop::make_memory(weightTranspose, probe.engine(),
        dnnl::sycl_interop::memory_kind::usm, filter.get_data_handle());

    std::vector<double> expected(rows * columns), expectedDx(rows * inner), expectedDw(inner * columns);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            for (int k = 0; k < inner; ++k) {
                const double a = static_cast<float>(x[row * inner + k]);
                const double b = static_cast<float>(w[k * columns + column]);
                const double upstreamValue = static_cast<float>(dy[row * columns + column]);
                expected[row * columns + column] += a * b;
                expectedDx[row * inner + k] += upstreamValue * b;
                expectedDw[k * columns + column] += a * upstreamValue;
            }
        }
    }
    dnnl::primitive_attr attr;
    attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
    const auto run = [&](std::string_view operation, const memory& a, const memory& b,
                         const memory& c, const std::vector<double>& reference) {
        const std::string name = std::string(label) + "." + std::string(operation);
        const dnnl::matmul::primitive_desc desc(
            probe.engine(), a.get_desc(), b.get_desc(), c.get_desc(), attr);
        probe.run(name, desc, dnnl::matmul(desc), {{DNNL_ARG_SRC, a}, {DNNL_ARG_WEIGHTS, b}, {DNNL_ARG_DST, c}});
        probe.verify<float>(name, c, reference);
    };
    run("forward", input, filter, output, expected);
    run("backward_data", gradient, wt, dx, expectedDx);
    run("backward_weights", xt, gradient, dw, expectedDw);
}

template<class T>
void convolution(Probe& probe, Type type, std::string_view label)
{
    constexpr int batch = 2, channels = 32, height = 17, width = 19, kernel = 3;
    const memory::dims tensor{batch, channels, height, width};
    const memory::dims filter{channels, channels, kernel, kernel};
    const memory::dims stride{1, 1}, pad{1, 1};
    const memory::desc tensorDesc(tensor, type, Tag::nhwc);
    const memory::desc filterDesc(filter, type, Tag::oihw);
    const memory::desc diffFilterDesc(filter, Type::f32, Tag::oihw);
    const memory::desc biasDesc({channels}, Type::f32, Tag::x);
    constexpr auto algorithm = dnnl::algorithm::convolution_direct;
    const auto x = fixture<T>(batch * channels * height * width, 3);
    const auto w = fixture<T>(channels * channels * kernel * kernel, 2);
    const auto bias = fixture<float>(channels, 15);
    const auto dy = fixture<T>(x.size(), 9);
    std::vector<double> expected(x.size()), expectedDx(x.size()), expectedDw(w.size()), expectedDb(channels);
    const auto pixel = [](int n, int y, int x, int c) {
        return ((n * height + y) * width + x) * channels + c;
    };
    for (int n = 0; n < batch; ++n) {
        for (int y = 0; y < height; ++y) {
            for (int col = 0; col < width; ++col) {
                for (int oc = 0; oc < channels; ++oc) {
                    const auto out = pixel(n, y, col, oc);
                    const double upstream = static_cast<float>(dy[out]);
                    expected[out] = bias[oc];
                    expectedDb[oc] += upstream;
                    for (int ky = 0; ky < kernel; ++ky) {
                        for (int kx = 0; kx < kernel; ++kx) {
                            const int sy = y + ky - 1, sx = col + kx - 1;
                            if (sy < 0 || sy >= height || sx < 0 || sx >= width) {
                                continue;
                            }
                            for (int ic = 0; ic < channels; ++ic) {
                                const auto in = pixel(n, sy, sx, ic);
                                const auto weight = ((oc * channels + ic) * kernel + ky) * kernel + kx;
                                const double a = static_cast<float>(x[in]);
                                const double b = static_cast<float>(w[weight]);
                                expected[out] += a * b;
                                expectedDx[in] += upstream * b;
                                expectedDw[weight] += upstream * a;
                            }
                        }
                    }
                }
            }
        }
    }

    auto input = probe.allocate(tensorDesc);
    auto weights = probe.allocate(filterDesc);
    auto biases = probe.allocate(biasDesc);
    auto output = probe.allocate(tensorDesc);
    auto gradient = probe.allocate(tensorDesc);
    auto dx = probe.allocate(tensorDesc);
    auto dw = probe.allocate(diffFilterDesc);
    auto db = probe.allocate(biasDesc);
    probe.upload(input, x);
    probe.upload(weights, w);
    probe.upload(biases, bias);
    probe.upload(gradient, dy);
    dnnl::primitive_attr attr;
    attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

    const auto prefix = std::string(label) + ".";
    const dnnl::convolution_forward::primitive_desc forward(probe.engine(),
        dnnl::prop_kind::forward_training, algorithm, tensorDesc, filterDesc, biasDesc,
        tensorDesc, stride, pad, pad, attr);
    probe.run(prefix + "forward", forward, dnnl::convolution_forward(forward),
              {{DNNL_ARG_SRC, input}, {DNNL_ARG_WEIGHTS, weights}, {DNNL_ARG_BIAS, biases}, {DNNL_ARG_DST, output}});
    probe.verify<T>(prefix + "forward", output, expected);

    const dnnl::convolution_backward_data::primitive_desc backwardData(probe.engine(),
        algorithm, tensorDesc, filterDesc, tensorDesc, stride, pad, pad, forward, attr);
    probe.run(prefix + "backward_data", backwardData, dnnl::convolution_backward_data(backwardData),
              {{DNNL_ARG_DIFF_SRC, dx}, {DNNL_ARG_WEIGHTS, weights}, {DNNL_ARG_DIFF_DST, gradient}});
    probe.verify<T>(prefix + "backward_data", dx, expectedDx);

    const dnnl::convolution_backward_weights::primitive_desc backwardWeights(probe.engine(),
        algorithm, tensorDesc, diffFilterDesc, biasDesc, tensorDesc, stride, pad, pad, forward, attr);
    probe.run(prefix + "backward_weights", backwardWeights, dnnl::convolution_backward_weights(backwardWeights),
              {{DNNL_ARG_SRC, input}, {DNNL_ARG_DIFF_WEIGHTS, dw}, {DNNL_ARG_DIFF_BIAS, db}, {DNNL_ARG_DIFF_DST, gradient}});
    probe.verify<float>(prefix + "backward_weights", dw, expectedDw);
    probe.verify<float>(prefix + "backward_bias", db, expectedDb);
}

} // namespace

int main()
{
    try {
        const auto inventory = arcmesh::discoverArcDevices();
        if (!inventory.selected) {
            throw std::runtime_error("The oneDNN probe requires one visible Arc A770 on Level Zero.");
        }
        const auto* version = dnnl::version();
        if (version->major != 3 || version->minor != 11 || version->patch != 2) {
            throw std::runtime_error("Loaded oneDNN DLL does not match the pinned 3.11.2 package.");
        }
        const auto& device = inventory.devices[inventory.selected->index];
        std::cout << "oneDNN " << version->major << '.' << version->minor << '.' << version->patch << ' '
                  << version->hash << "; device=" << device.name << "; backend=" << device.backend << '\n';
        Probe probe(inventory.selected->device);
        matmul<float>(probe, Type::f32, "matmul_f32");
        matmul<Bf16>(probe, Type::bf16, "matmul_bf16");
        convolution<float>(probe, Type::f32, "conv_f32");
        convolution<Bf16>(probe, Type::bf16, "conv_bf16");
        return 0;
    } catch (const dnnl::error& error) {
        std::cerr << "oneDNN status=" << static_cast<int>(error.status) << ": " << error.what() << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
    }
    return 1;
}
