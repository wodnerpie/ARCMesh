#include "image/tile_cache.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace arcmesh {
namespace {

constexpr std::uint64_t fnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t fnvPrime = 1099511628211ULL;

void hashBytes(std::uint64_t& hash, const void* data, std::size_t size)
{
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t index = 0; index < size; ++index) {
        hash = (hash ^ bytes[index]) * fnvPrime;
    }
}

void hashValue(std::uint64_t& hash, std::uint64_t value)
{
    for (unsigned shift = 0; shift < 64; shift += 8) {
        const auto byte = static_cast<unsigned char>((value >> shift) & 0xffU);
        hash = (hash ^ byte) * fnvPrime;
    }
}

std::size_t hashKey(const TileKey& key)
{
    std::uint64_t hash = fnvOffset;
    hashValue(hash, key.imageId);
    hashValue(hash, key.level);
    hashValue(hash, key.x);
    hashValue(hash, key.y);
    hashValue(hash, key.photometricVersion);
    return static_cast<std::size_t>(hash);
}

} // namespace

std::size_t TileKeyHash::operator()(const TileKey& key) const noexcept
{
    return hashKey(key);
}

std::uint64_t checksumTile(const Tile& tile)
{
    std::uint64_t hash = fnvOffset;
    hashValue(hash, tile.key.imageId);
    hashValue(hash, tile.key.level);
    hashValue(hash, tile.key.x);
    hashValue(hash, tile.key.y);
    hashValue(hash, tile.key.photometricVersion);
    hashValue(hash, tile.coreWidth);
    hashValue(hash, tile.coreHeight);
    hashValue(hash, tile.halo);
    hashValue(hash, static_cast<std::uint64_t>(static_cast<std::uint32_t>(tile.originX)));
    hashValue(hash, static_cast<std::uint64_t>(static_cast<std::uint32_t>(tile.originY)));
    hashValue(hash, tile.data.width);
    hashValue(hash, tile.data.height);
    for (const auto value : tile.data.rgba) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        hashBytes(hash, &bits, sizeof(bits));
    }
    return hash;
}

Tile extractTile(const Pyramid& pyramid, const TileKey& key, std::uint32_t tileSize,
                 std::uint32_t halo)
{
    if (tileSize == 0) {
        throw std::invalid_argument("Tile size must be positive.");
    }
    if (key.level >= pyramid.levels.size()) {
        throw std::out_of_range("Tile pyramid level does not exist.");
    }
    const auto& image = pyramid.levels[key.level].image;
    if (image.width == 0 || image.height == 0 ||
        image.rgba.size() != image.pixelCount() * 4) {
        throw std::invalid_argument("Pyramid level dimensions do not match its RGBA buffer.");
    }
    const auto tilesX = (static_cast<std::uint64_t>(image.width) + tileSize - 1) / tileSize;
    const auto tilesY = (static_cast<std::uint64_t>(image.height) + tileSize - 1) / tileSize;
    if (key.x >= tilesX || key.y >= tilesY) {
        throw std::out_of_range("Tile coordinate is outside the pyramid level.");
    }

    const auto coreX64 = static_cast<std::uint64_t>(key.x) * tileSize;
    const auto coreY64 = static_cast<std::uint64_t>(key.y) * tileSize;
    const auto coreWidth = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(tileSize, image.width - coreX64));
    const auto coreHeight = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(tileSize, image.height - coreY64));
    const auto dataX0 = static_cast<std::uint32_t>(coreX64 > halo ? coreX64 - halo : 0);
    const auto dataY0 = static_cast<std::uint32_t>(coreY64 > halo ? coreY64 - halo : 0);
    const auto dataX1 = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(image.width, coreX64 + coreWidth + halo));
    const auto dataY1 = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(image.height, coreY64 + coreHeight + halo));
    if (dataX0 > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        dataY0 > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("Tile origin exceeds the signed cache coordinate range.");
    }

    Tile tile;
    tile.key = key;
    tile.coreWidth = coreWidth;
    tile.coreHeight = coreHeight;
    tile.halo = halo;
    tile.originX = static_cast<std::int32_t>(dataX0);
    tile.originY = static_cast<std::int32_t>(dataY0);
    tile.data.width = dataX1 - dataX0;
    tile.data.height = dataY1 - dataY0;
    tile.data.rgba.resize(tile.data.pixelCount() * 4);
    for (std::uint32_t y = 0; y < tile.data.height; ++y) {
        const auto* source = image.pixel(dataX0, dataY0 + y);
        auto* destination = tile.data.pixel(0, y);
        std::memcpy(destination, source, static_cast<std::size_t>(tile.data.width) * 4 * sizeof(float));
    }
    tile.checksum = checksumTile(tile);
    return tile;
}

TileCache::TileCache(std::size_t byteBudget) : byteBudget_(byteBudget)
{
    if (byteBudget_ == 0) {
        throw std::invalid_argument("Tile cache byte budget must be positive.");
    }
}

std::shared_ptr<const Tile> TileCache::getOrLoad(
    const TileKey& key, const std::function<Tile(const TileKey&)>& loader)
{
    {
        std::lock_guard lock(mutex_);
        if (const auto it = entries_.find(key); it != entries_.end()) {
            ++hits_;
            order_.splice(order_.begin(), order_, it->second.order);
            return it->second.tile;
        }
        ++misses_;
    }

    auto loaded = std::make_shared<const Tile>(loader(key));
    if (!(loaded->key == key)) {
        throw std::runtime_error("Tile loader returned a tile for a different key.");
    }
    const auto tileBytes = loaded->bytes();
    if (tileBytes > byteBudget_) {
        throw std::runtime_error("Tile of " + std::to_string(tileBytes) +
                                 " bytes exceeds the cache budget of " +
                                 std::to_string(byteBudget_) + " bytes.");
    }

    std::lock_guard lock(mutex_);
    if (const auto it = entries_.find(key); it != entries_.end()) {
        return it->second.tile;
    }
    while (bytes_ + tileBytes > byteBudget_ && !order_.empty()) {
        evictOne();
    }
    order_.push_front(key);
    entries_.emplace(key, Entry{loaded, order_.begin()});
    bytes_ += tileBytes;
    return loaded;
}

bool TileCache::contains(const TileKey& key) const
{
    std::lock_guard lock(mutex_);
    return entries_.find(key) != entries_.end();
}

std::size_t TileCache::bytes() const
{
    std::lock_guard lock(mutex_);
    return bytes_;
}

std::size_t TileCache::entries() const
{
    std::lock_guard lock(mutex_);
    return entries_.size();
}

std::size_t TileCache::hits() const
{
    std::lock_guard lock(mutex_);
    return hits_;
}

std::size_t TileCache::misses() const
{
    std::lock_guard lock(mutex_);
    return misses_;
}

std::size_t TileCache::evictions() const
{
    std::lock_guard lock(mutex_);
    return evictions_;
}

void TileCache::clear()
{
    std::lock_guard lock(mutex_);
    entries_.clear();
    order_.clear();
    bytes_ = 0;
    hits_ = 0;
    misses_ = 0;
    evictions_ = 0;
}

void TileCache::evictOne()
{
    const auto victim = order_.back();
    order_.pop_back();
    const auto it = entries_.find(victim);
    if (it == entries_.end()) {
        return;
    }
    bytes_ -= it->second.tile->bytes();
    entries_.erase(it);
    ++evictions_;
}

} // namespace arcmesh
