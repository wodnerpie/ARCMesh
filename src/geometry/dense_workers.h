#pragma once

#include <atomic>
#include <algorithm>
#include <cstddef>
#include <thread>
#include <utility>
#include <vector>

namespace arcmesh::detail {

// Keep tiny tiles serial. Each full worker gets at least 1024 pixels of
// scoring work; cap the team (including the calling thread) at four.
inline unsigned denseWorkerCount(std::size_t pixels)
{
    const unsigned limit = static_cast<unsigned>(std::min<std::size_t>(4, pixels / 1024));
    return std::max(1u, std::min(limit, std::thread::hardware_concurrency()));
}

// Workers catch body exceptions themselves (a failed participant must still
// attend every row barrier). Never admit a partial team to the first barrier.
template<class Worker, class Launch>
void runDenseTeam(std::size_t count, Worker& worker, Launch launch)
{
    enum class State { pending, ready, cancelled };
    std::atomic<State> state{State::pending};
    std::vector<std::jthread> threads;
    threads.reserve(count - 1);
    try {
        for (std::size_t slot = 1; slot < count; ++slot) {
            threads.push_back(launch([&, slot] {
                state.wait(State::pending);
                if (state.load() == State::ready) {
                    worker(slot);
                }
            }));
        }
    } catch (...) {
        state.store(State::cancelled);
        state.notify_all();
        throw; // jthreads join before state goes out of scope
    }
    state.store(State::ready);
    state.notify_all();
    worker(0);
}

template<class Worker>
void runDenseTeam(std::size_t count, Worker& worker)
{
    runDenseTeam(count, worker, [](auto task) { return std::jthread(std::move(task)); });
}

} // namespace arcmesh::detail
