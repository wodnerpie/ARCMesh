#pragma once

// Bounded T036 oneDNN training adapter. Binds a oneDNN engine/stream to a
// DeviceContext's single in-order queue and executes primitives by borrowing
// the context's named buffers through DeviceContext::submitInterop. A device
// pointer exists only inside the execute callback; nothing raw is retained,
// and every host/device transfer is explicit and counted in TransferLog.

#include "gpu/runtime.h"

#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>

#include <cstdint>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace arcmesh::probe {

struct TransferLog {
    std::uint64_t hostToDeviceBytes = 0;
    std::uint64_t deviceToHostBytes = 0;
    std::size_t hostToDeviceOps = 0;
    std::size_t deviceToHostOps = 0;
};

class DnnlAdapter {
public:
    DnnlAdapter(DeviceContext& context, const sycl::device& device)
        : context_(context),
          queue_(context.interopQueue()),
          engine_(dnnl::sycl_interop::make_engine(device, queue_.get_context())),
          stream_(dnnl::sycl_interop::make_stream(engine_, queue_))
    {
        if (engine_.get_kind() != dnnl::engine::kind::gpu ||
            dnnl::sycl_interop::get_device(engine_) != device ||
            dnnl::sycl_interop::get_context(engine_) != queue_.get_context() ||
            dnnl::sycl_interop::get_queue(stream_) != queue_) {
            throw std::runtime_error("oneDNN did not retain the context's GPU, context and queue.");
        }
    }

    [[nodiscard]] DeviceContext& context() noexcept { return context_; }
    [[nodiscard]] const dnnl::engine& engine() const noexcept { return engine_; }
    [[nodiscard]] const dnnl::stream& stream() const noexcept { return stream_; }
    [[nodiscard]] TransferLog& transfers() noexcept { return transfers_; }

    // Wraps a borrowed USM pointer as a oneDNN memory for use inside a
    // buildArgs callback; the memory object must not outlive the call.
    [[nodiscard]] dnnl::memory bindUsm(const dnnl::memory::desc& desc, void* handle) const
    {
        return dnnl::sycl_interop::make_memory(desc, engine_,
                                               dnnl::sycl_interop::memory_kind::usm, handle);
    }

    // Executes `primitive` on the context's queue, borrowing `buffers` for the
    // duration of the call. `buildArgs(queue, deps, pointers...)` must build
    // the DNNL_ARG_* map by binding the borrowed pointers with bindUsm —
    // including DNNL_ARG_SCRATCHPAD when the primitive queries a scratchpad —
    // and must not retain the pointers. The returned event marks the
    // primitive's completion and is recorded as the buffers' last use.
    template<class BuildArgs, class... T>
    sycl::event execute(const dnnl::primitive& primitive,
                        std::span<const sycl::event> dependencies,
                        BuildArgs&& buildArgs, Buffer<T>&... buffers)
    {
        return context_.submitInterop(
            [&](sycl::queue&, std::span<const sycl::event> deps, T*... pointers) {
                auto args = std::invoke(buildArgs, deps, pointers...);
                return dnnl::sycl_interop::execute(primitive, stream_, std::move(args),
                    std::vector<sycl::event>(deps.begin(), deps.end()));
            },
            dependencies, buffers...);
    }

    // Explicit, counted transfers on the context's queue. The host range must
    // outlive the call; both helpers wait, so the transfer is complete on return.
    template<class T>
    void upload(Buffer<T>& buffer, const std::vector<T>& host)
    {
        if (buffer.size() != host.size()) {
            throw std::invalid_argument("Upload size does not match the buffer.");
        }
        const auto bytes = host.size() * sizeof(T);
        const auto event = context_.submit(
            [&](sycl::handler& handler, T* dst) { handler.memcpy(dst, host.data(), bytes); },
            buffer);
        context_.wait(event);
        transfers_.hostToDeviceBytes += bytes;
        ++transfers_.hostToDeviceOps;
    }

    template<class T>
    void download(Buffer<T>& buffer, std::vector<T>& host)
    {
        if (buffer.size() != host.size()) {
            throw std::invalid_argument("Download size does not match the buffer.");
        }
        const auto bytes = host.size() * sizeof(T);
        const auto event = context_.submit(
            [&](sycl::handler& handler, const T* src) { handler.memcpy(host.data(), src, bytes); },
            buffer);
        context_.wait(event);
        transfers_.deviceToHostBytes += bytes;
        ++transfers_.deviceToHostOps;
    }

private:
    DeviceContext& context_;
    sycl::queue queue_; // Copy of the context's queue handle; same underlying queue.
    dnnl::engine engine_;
    dnnl::stream stream_;
    TransferLog transfers_;
};

} // namespace arcmesh::probe
