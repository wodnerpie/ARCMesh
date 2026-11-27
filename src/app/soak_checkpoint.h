#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>

namespace arcmesh {

struct SoakProgress {
    std::uint32_t completed = 0;
    std::uint64_t digest = 14695981039346656037ULL;
};

class SoakCheckpoint {
public:
    SoakCheckpoint(const std::filesystem::path& directory, std::uint32_t steps, bool resume);
    ~SoakCheckpoint();
    SoakCheckpoint(const SoakCheckpoint&) = delete;
    SoakCheckpoint& operator=(const SoakCheckpoint&) = delete;

    [[nodiscard]] SoakProgress progress() const;
    [[nodiscard]] unsigned corruptSlots() const;
    void save(SoakProgress progress);

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace arcmesh
