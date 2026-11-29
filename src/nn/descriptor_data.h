#pragma once

#include "nn/tensor.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace arcmesh {
struct ColmapModel;
}

namespace arcmesh::nn {

struct DescriptorKeypoint {
    std::uint64_t imageId;
    std::uint32_t point2DIndex;
};

struct DescriptorPairBatch {
    Tensor first;
    Tensor second;
    // COLMAP observation keys in tensor row order, for same-keypoint comparisons.
    std::vector<std::array<DescriptorKeypoint, 2>> keypoints;
};

// A bounded, single-capture T031 corpus. Each batch samples distinct tracks
// from the same two images, with non-overlapping patches within each image.
class DescriptorCorpus {
public:
    static constexpr std::size_t patchExtent = 9;
    static constexpr std::size_t maxBatchSize = 16;

    DescriptorCorpus(const ColmapModel& model, const std::filesystem::path& images);

    // Sampling is reproducible for a (seed, step) on the same toolchain.
    // Throws if no image pair can supply the requested 2..16 tracks.
    [[nodiscard]] DescriptorPairBatch batch(std::uint32_t seed, std::uint32_t step,
                                            std::size_t count) const;
    [[nodiscard]] std::size_t eligibleTrackCount() const { return eligibleTracks_; }
    [[nodiscard]] std::size_t imagePairCount(std::size_t minTracks) const;

private:
    static constexpr std::size_t patchValues = 3 * patchExtent * patchExtent;
    using Patch = std::array<float, patchValues>;
    using Pair = std::array<std::size_t, 2>;
    std::vector<Patch> patches_;
    std::vector<DescriptorKeypoint> keypoints_;
    std::vector<std::vector<Pair>> pairsByView_;
    std::size_t eligibleTracks_ = 0;
};

} // namespace arcmesh::nn
