#include "exact_feed_confidence.h"

#include "geometry/sweep.h"

#include <stdexcept>

namespace arcmesh::app {

void applyExactSupportConfidence(std::vector<arcmesh::app::surface::DepthMap>& maps,
                                 std::vector<std::vector<float>>& storage,
                                 std::size_t viewCount)
{
    if (viewCount == 0) {
        throw std::invalid_argument("applyExactSupportConfidence: viewCount must be positive");
    }
    storage.clear();
    storage.resize(maps.size());
    for (std::size_t index = 0; index < maps.size(); ++index) {
        arcmesh::app::surface::DepthMap& map = maps[index];
        if (map.depth == nullptr || map.pixels == 0) {
            throw std::invalid_argument(
                "applyExactSupportConfidence: a depth map carries no pixels");
        }
        std::vector<float>& confidence = storage[index];
        confidence.resize(map.pixels);
        for (std::size_t pixel = 0; pixel < map.pixels; ++pixel) {
            const arcmesh::SweepPixel& entry = map.depth[pixel];
            confidence[pixel] =
                entry.valid
                    ? static_cast<float>(static_cast<double>(entry.support) /
                                         static_cast<double>(viewCount))
                    : 0.0F;
        }
        map.confidence = confidence.data();
    }
}

} // namespace arcmesh::app
