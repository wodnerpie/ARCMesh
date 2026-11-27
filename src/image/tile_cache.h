#pragma once

#include "image/pyramid.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace arcmesh {

struct TileKey {
    std::uint64_t imageId = 0;
    std::uint32_t level = 0;
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::uint32_t photometricVersion = 1;

    bool operator==(const TileKey&) const = default;
};

struct TileKeyHash {
    std::size_t operator()(const TileKey& key) const noexcept;
};

struct Tile {
    TileKey key;
    std::uint32_t coreWidth = 0;
    std::uint32_t coreHeight = 0;
    std::uint32_t halo = 0;
    std::int32_t originX = 0; // Data origin in level pixels, after clipping.
    std::int32_t originY = 0;
    LinearImage data; // Core plus available halo, clipped to the level bounds.
    std::uint64_t checksum = 0;

    [[nodiscard]] std::size_t bytes() const
    {
        return data.rgba.size() * sizeof(float);
    }
};

[[nodiscard]] std::uint64_t checksumTile(const Tile& tile);

// Extracts the core tile at key.x/key.y with a clipped halo. The key's imageId
// and photometricVersion are copied into the result but are not checked against
// the pyramid; the caller owns that association.
[[nodiscard]] Tile extractTile(const Pyramid& pyramid, const TileKey& key, std::uint32_t tileSize,
                               std::uint32_t halo);

class TileCache {
public:
    explicit TileCache(std::size_t byteBudget);

    // Counts a miss before calling loader. The loader runs without the cache
    // lock so it can do I/O or tile extraction, and a concurrent insertion for
    // the same key wins over the redundant result.
    [[nodiscard]] std::shared_ptr<const Tile> getOrLoad(
        const TileKey& key, const std::function<Tile(const TileKey&)>& loader);

    [[nodiscard]] bool contains(const TileKey& key) const;
    [[nodiscard]] std::size_t bytes() const;
    [[nodiscard]] std::size_t entries() const;
    [[nodiscard]] std::size_t hits() const;
    [[nodiscard]] std::size_t misses() const;
    [[nodiscard]] std::size_t evictions() const;

    void clear();

private:
    struct Entry {
        std::shared_ptr<const Tile> tile;
        std::list<TileKey>::iterator order;
    };

    void evictOne();

    std::size_t byteBudget_;
    std::size_t bytes_ = 0;
    std::size_t hits_ = 0;
    std::size_t misses_ = 0;
    std::size_t evictions_ = 0;
    std::list<TileKey> order_; // Front is most recently used.
    std::unordered_map<TileKey, Entry, TileKeyHash> entries_;
    mutable std::mutex mutex_;
};

} // namespace arcmesh
