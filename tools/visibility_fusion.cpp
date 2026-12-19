// CPU-first visibility-constrained cell fusion on cached depth artifacts.
//
// This is a scratch mechanism, not the production fusion path. It reads the
// hard and soft retained depth maps from a completed reconstruct run, builds a
// per-voxel support / free-space / occlusion evidence grid, rejects any voxel
// contradicted by a closer observed surface, and extracts a mesh with the
// existing marching-cubes contract. Unknown voxels are never zero.

#include "geometry/camera.h"
#include "geometry/fusion.h"
#include "geometry/marching_cubes.h"
#include "geometry/ply.h"
#include "geometry/sweep.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <queue>
#include <sstream>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::FusionBlock;
using arcmesh::FusionBlockKey;
using arcmesh::FusionResult;
using arcmesh::FusionVoxel;
using arcmesh::Mesh;
using arcmesh::Vec3;

constexpr std::uint32_t kDepthVersion = 1;
constexpr std::uint32_t kFieldVersion = 1;
constexpr std::size_t kDepthStride = sizeof(double) * 4 + sizeof(std::uint32_t) * 2 + 1;

struct DepthView {
    std::uint64_t viewId = 0;
    Camera camera;
    std::vector<float> depth;
    std::vector<std::uint8_t> valid;
};

struct Evidence {
    std::uint8_t hardSupport = 0;
    std::uint8_t softSupport = 0;
    std::uint8_t free = 0;
    std::uint8_t occluded = 0;
    std::uint8_t missing = 0;
};

struct FieldLayout {
    double voxelSize = 0.0;
    std::uint32_t blockSize = 0;
    double truncation = 0.0;
    std::vector<FusionBlockKey> keys;
};

struct KeyHash {
    std::size_t operator()(const FusionBlockKey& key) const
    {
        std::uint64_t h = 14695981039346656037ull;
        const std::int64_t values[3] = {key.x, key.y, key.z};
        for (const std::int64_t value : values) {
            std::uint64_t v = static_cast<std::uint64_t>(value);
            for (int byte = 0; byte < 8; ++byte) {
                h ^= (v >> (byte * 8)) & 0xffu;
                h *= 1099511628211ull;
            }
        }
        return static_cast<std::size_t>(h);
    }
};

struct KeyEqual {
    bool operator()(const FusionBlockKey& a, const FusionBlockKey& b) const
    {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }
};

class Reader {
public:
    explicit Reader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}
    explicit Reader(const std::vector<std::uint8_t>& bytes) : bytes_(bytes) {}
    std::size_t position() const { return position_; }
    void seek(std::size_t position) { position_ = position; }
    void skip(std::size_t count)
    {
        if (position_ + count > bytes_.size()) {
            throw std::runtime_error("artifact is truncated");
        }
        position_ += count;
    }
    template <class T>
    T get()
    {
        static_assert(std::is_trivially_copyable_v<T>);
        if (position_ + sizeof(T) > bytes_.size()) {
            throw std::runtime_error("artifact is truncated");
        }
        T value{};
        std::memcpy(&value, bytes_.data() + position_, sizeof(T));
        position_ += sizeof(T);
        return value;
    }
    std::span<const std::uint8_t> take(std::size_t count)
    {
        if (position_ + count > bytes_.size()) {
            throw std::runtime_error("artifact is truncated");
        }
        const auto result = std::span<const std::uint8_t>(bytes_.data() + position_, count);
        position_ += count;
        return result;
    }
    std::size_t remaining() const { return bytes_.size() - position_; }

private:
    std::span<const std::uint8_t> bytes_;
    std::size_t position_ = 0;
};

std::uint64_t fnv1a(std::span<const std::uint8_t> bytes)
{
    std::uint64_t h = 14695981039346656037ull;
    for (const std::uint8_t byte : bytes) {
        h ^= byte;
        h *= 1099511628211ull;
    }
    return h;
}

std::vector<std::uint8_t> readWhole(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot read " + path.string());
    }
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
    if (in.bad()) {
        throw std::runtime_error("cannot read " + path.string());
    }
    return bytes;
}

Camera readCamera(Reader& reader)
{
    Camera camera;
    camera.id = reader.get<std::uint64_t>();
    camera.width = reader.get<std::uint32_t>();
    camera.height = reader.get<std::uint32_t>();
    camera.intrinsics.model = static_cast<arcmesh::CameraModel>(reader.get<std::uint32_t>());
    camera.intrinsics.fx = reader.get<double>();
    camera.intrinsics.fy = reader.get<double>();
    camera.intrinsics.cx = reader.get<double>();
    camera.intrinsics.cy = reader.get<double>();
    camera.intrinsics.k1 = reader.get<double>();
    camera.intrinsics.k2 = reader.get<double>();
    camera.intrinsics.p1 = reader.get<double>();
    camera.intrinsics.p2 = reader.get<double>();
    camera.intrinsics.k3 = reader.get<double>();
    for (double& value : camera.worldToCamera.rotation.m) {
        value = reader.get<double>();
    }
    camera.worldToCamera.translation.x = reader.get<double>();
    camera.worldToCamera.translation.y = reader.get<double>();
    camera.worldToCamera.translation.z = reader.get<double>();
    camera.calibrationVersion = reader.get<std::uint64_t>();
    return camera;
}

DepthView readDepth(const std::filesystem::path& path)
{
    const std::vector<std::uint8_t> bytes = readWhole(path);
    if (bytes.size() < 16) {
        throw std::runtime_error("depth artifact is truncated: " + path.string());
    }
    if (std::memcmp(bytes.data(), "AMDP", 4) != 0) {
        throw std::runtime_error("depth artifact has wrong magic: " + path.string());
    }
    Reader reader(bytes);
    reader.skip(4);
    const std::uint32_t version = reader.get<std::uint32_t>();
    if (version != kDepthVersion) {
        throw std::runtime_error("depth artifact has unsupported version: " + path.string());
    }
    DepthView view;
    view.viewId = reader.get<std::uint64_t>();
    view.camera = readCamera(reader);
    reader.get<double>(); // scale
    reader.get<double>(); // minDepth
    reader.get<double>(); // maxDepth
    reader.get<std::uint8_t>(); // rangeFromSparse
    const std::uint64_t count = reader.get<std::uint64_t>();
    const std::size_t expected = static_cast<std::size_t>(count) * kDepthStride;
    if (reader.remaining() != expected + sizeof(std::uint64_t)) {
        throw std::runtime_error("depth artifact payload size mismatch: " + path.string());
    }
    const auto payload = reader.take(expected);
    const std::uint64_t stored = reader.get<std::uint64_t>();
    if (fnv1a(payload) != stored) {
        throw std::runtime_error("depth artifact checksum mismatch: " + path.string());
    }
    if (count != static_cast<std::uint64_t>(view.camera.width) * view.camera.height) {
        throw std::runtime_error("depth artifact camera/pixel count mismatch: " + path.string());
    }
    view.depth.resize(static_cast<std::size_t>(count));
    view.valid.resize(static_cast<std::size_t>(count));
    Reader pixels(payload);
    for (std::size_t index = 0; index < count; ++index) {
        view.depth[index] = static_cast<float>(pixels.get<double>());
        pixels.get<double>(); // inverse depth
        pixels.get<double>(); // cost
        pixels.get<double>(); // second cost
        pixels.get<std::uint32_t>(); // plane index
        pixels.get<std::uint32_t>(); // support
        view.valid[index] = pixels.get<std::uint8_t>() != 0 ? 1 : 0;
    }
    return view;
}

FieldLayout readFieldLayout(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot read field " + path.string());
    }
    char magic[4]{};
    in.read(magic, 4);
    if (std::memcmp(magic, "AMTS", 4) != 0) {
        throw std::runtime_error("field has wrong magic: " + path.string());
    }
    std::uint32_t version = 0;
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    if (version != kFieldVersion) {
        throw std::runtime_error("field has unsupported version: " + path.string());
    }
    FieldLayout layout;
    in.read(reinterpret_cast<char*>(&layout.voxelSize), sizeof(layout.voxelSize));
    in.read(reinterpret_cast<char*>(&layout.blockSize), sizeof(layout.blockSize));
    in.read(reinterpret_cast<char*>(&layout.truncation), sizeof(layout.truncation));
    std::uint64_t blockCount = 0;
    in.read(reinterpret_cast<char*>(&blockCount), sizeof(blockCount));
    if (layout.blockSize == 0 || layout.blockSize > 64 || blockCount == 0 || blockCount > 2'000'000) {
        throw std::runtime_error("field header is invalid: " + path.string());
    }
    layout.keys.reserve(static_cast<std::size_t>(blockCount));
    const std::streamoff voxelBytes =
        static_cast<std::streamoff>(layout.blockSize) * layout.blockSize * layout.blockSize * 12;
    for (std::uint64_t index = 0; index < blockCount; ++index) {
        FusionBlockKey key;
        in.read(reinterpret_cast<char*>(&key.x), sizeof(key.x));
        in.read(reinterpret_cast<char*>(&key.y), sizeof(key.y));
        in.read(reinterpret_cast<char*>(&key.z), sizeof(key.z));
        if (!in) {
            throw std::runtime_error("field block table is truncated: " + path.string());
        }
        layout.keys.push_back(key);
        in.seekg(voxelBytes, std::ios::cur);
        if (!in) {
            throw std::runtime_error("field block payload is truncated: " + path.string());
        }
    }
    return layout;
}

std::vector<DepthView> loadViews(const std::filesystem::path& directory)
{
    std::vector<DepthView> views;
    if (!std::filesystem::is_directory(directory)) {
        throw std::runtime_error("not a depth directory: " + directory.string());
    }
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (entry.is_regular_file() && entry.path().extension() == ".depth") {
            views.push_back(readDepth(entry.path()));
        }
    }
    std::sort(views.begin(), views.end(), [](const DepthView& a, const DepthView& b) {
        return a.viewId < b.viewId;
    });
    if (views.empty()) {
        throw std::runtime_error("no .depth files in " + directory.string());
    }
    return views;
}

std::int64_t floorDiv(std::int64_t value, std::int64_t divisor)
{
    std::int64_t quotient = value / divisor;
    const std::int64_t remainder = value % divisor;
    if (remainder != 0 && ((remainder < 0) != (divisor < 0))) {
        --quotient;
    }
    return quotient;
}

struct EvidenceCounts {
    std::size_t supported = 0;
    std::size_t free = 0;
    std::size_t occluded = 0;
    std::size_t missing = 0;
    std::size_t unknown = 0;
};

enum class VoxelState { supported, free, occluded, missing, unknown };

VoxelState classify(const Evidence& evidence, std::uint32_t minHard = 1,
                    std::uint32_t minSoft = 2)
{
    const bool support = evidence.hardSupport >= minHard || evidence.softSupport >= minSoft;
    if (support && evidence.free == 0) {
        return VoxelState::supported;
    }
    if (evidence.free > 0) {
        return VoxelState::free;
    }
    if (evidence.occluded > 0) {
        return VoxelState::occluded;
    }
    if (evidence.missing > 0) {
        return VoxelState::missing;
    }
    return VoxelState::unknown;
}

struct Options {
    std::filesystem::path hardDepth;
    std::filesystem::path softDepth;
    std::filesystem::path field;
    std::filesystem::path outputMesh;
    std::filesystem::path outputJson;
    double tauVoxels = 2.0;
    std::uint32_t minHardSupport = 1;
    std::uint32_t minSoftSupport = 2;
    std::uint32_t dilationLayers = 2;
    bool selfTest = false;
};

std::string jsonEscape(const std::string& value)
{
    std::ostringstream out;
    for (const char c : value) {
        if (c == '"' || c == '\\') {
            out << '\\' << c;
        } else if (c == '\n') {
            out << "\\n";
        } else {
            out << c;
        }
    }
    return out.str();
}

bool selfTest(std::string& detail)
{
    struct Case {
        const char* name;
        Evidence evidence;
        VoxelState expected;
    };
    const Case cases[] = {
        {"hard_supported", {2, 0, 0, 0, 0}, VoxelState::supported},
        {"soft_supported", {0, 2, 0, 0, 0}, VoxelState::supported},
        {"single_soft_rejected", {0, 1, 0, 0, 0}, VoxelState::unknown},
        {"contradicted_support_rejected", {2, 0, 1, 0, 0}, VoxelState::free},
        {"unsupported_bridge_rejected", {0, 0, 1, 0, 0}, VoxelState::free},
        {"hidden_bridge_not_surface", {0, 0, 0, 2, 0}, VoxelState::occluded},
        {"missing_not_surface", {0, 0, 0, 0, 3}, VoxelState::missing},
    };
    std::ostringstream report;
    bool ok = true;
    report << "[";
    for (std::size_t index = 0; index < std::size(cases); ++index) {
        const Case& test = cases[index];
        const VoxelState actual = classify(test.evidence);
        const bool pass = actual == test.expected;
        ok = ok && pass;
        if (index != 0) report << ",";
        report << "{\"name\":\"" << test.name << "\",\"pass\":" << (pass ? "true" : "false") << "}";
    }
    report << "]";
    detail = report.str();
    return ok;
}

struct VertexHardAudit {
    std::uint32_t hardSupport = 0;
    std::uint32_t free = 0;
    std::uint32_t occluded = 0;
    std::uint32_t missing = 0;
};

VertexHardAudit auditHard(const Vec3& position,
                          const std::vector<std::pair<const DepthView*, const DepthView*>>& pairs,
                          double tau)
{
    VertexHardAudit audit;
    for (const auto& [hardView, softView] : pairs) {
        (void)softView;
        const auto projection = arcmesh::project(hardView->camera, position);
        if (!projection.valid || !arcmesh::inImage(hardView->camera, projection.u, projection.v)) {
            ++audit.missing;
            continue;
        }
        const int u = std::clamp(static_cast<int>(std::llround(projection.u)), 0,
                                 static_cast<int>(hardView->camera.width) - 1);
        const int v = std::clamp(static_cast<int>(std::llround(projection.v)), 0,
                                 static_cast<int>(hardView->camera.height) - 1);
        const std::size_t pixel = static_cast<std::size_t>(v) * hardView->camera.width + u;
        if (!hardView->valid[pixel]) {
            ++audit.missing;
            continue;
        }
        const double delta = hardView->depth[pixel] - projection.depth;
        if (std::fabs(delta) <= tau) ++audit.hardSupport;
        else if (delta > tau) ++audit.free;
        else ++audit.occluded;
    }
    return audit;
}

int run(const Options& options)
{
    if (options.minHardSupport == 0 || options.minSoftSupport == 0 || options.dilationLayers > 8) {
        throw std::runtime_error("support minima must be positive and dilation layers <= 8");
    }
    if (options.selfTest) {
        std::string detail;
        const bool ok = selfTest(detail);
        const std::string json = std::string("{\"self_test\":") + (ok ? "true" : "false") +
                                 ",\"cases\":" + detail + "}\n";
        if (!options.outputJson.empty()) {
            std::ofstream out(options.outputJson, std::ios::binary | std::ios::trunc);
            if (!out) throw std::runtime_error("cannot write " + options.outputJson.string());
            out << json;
        }
        std::cout << json;
        return ok ? 0 : 1;
    }
    if (options.hardDepth.empty() || options.softDepth.empty() || options.field.empty() ||
        options.outputMesh.empty()) {
        throw std::runtime_error("--hard-depth, --soft-depth, --field and --output-mesh are required");
    }

    const auto start = std::chrono::steady_clock::now();
    const FieldLayout layout = readFieldLayout(options.field);
    const std::vector<DepthView> hard = loadViews(options.hardDepth);
    const std::vector<DepthView> soft = loadViews(options.softDepth);
    std::unordered_map<std::uint64_t, std::size_t> softById;
    for (std::size_t index = 0; index < soft.size(); ++index) {
        softById[soft[index].viewId] = index;
    }
    std::vector<std::pair<const DepthView*, const DepthView*>> pairs;
    for (const DepthView& hardView : hard) {
        const auto it = softById.find(hardView.viewId);
        if (it == softById.end()) {
            throw std::runtime_error("soft depth is missing view " + std::to_string(hardView.viewId));
        }
        pairs.emplace_back(&hardView, &soft[it->second]);
    }
    const double tau = std::max(1e-9, options.tauVoxels * layout.voxelSize);

    const std::size_t blockSize = layout.blockSize;
    const std::size_t voxelsPerBlock = blockSize * blockSize * blockSize;
    std::vector<FusionBlock> blocks;
    blocks.reserve(layout.keys.size());
    std::unordered_map<FusionBlockKey, std::size_t, KeyHash, KeyEqual> blockIndex;
    blockIndex.reserve(layout.keys.size() * 2);
    for (const FusionBlockKey& key : layout.keys) {
        const std::size_t index = blocks.size();
        FusionBlock block;
        block.key = key;
        block.voxels.resize(voxelsPerBlock);
        blocks.push_back(std::move(block));
        blockIndex.emplace(key, index);
    }
    const std::size_t totalVoxels = blocks.size() * voxelsPerBlock;
    std::vector<Evidence> evidence(totalVoxels);
    std::vector<std::int8_t> occupancy(totalVoxels, -1);

    auto localIndex = [&](std::size_t block, std::size_t lx, std::size_t ly, std::size_t lz) {
        return block * voxelsPerBlock + (lz * blockSize + ly) * blockSize + lx;
    };

    for (std::size_t block = 0; block < blocks.size(); ++block) {
        const FusionBlockKey key = blocks[block].key;
        for (std::size_t lz = 0; lz < blockSize; ++lz) {
            for (std::size_t ly = 0; ly < blockSize; ++ly) {
                for (std::size_t lx = 0; lx < blockSize; ++lx) {
                    const std::int64_t gx = key.x * static_cast<std::int64_t>(blockSize) +
                                            static_cast<std::int64_t>(lx);
                    const std::int64_t gy = key.y * static_cast<std::int64_t>(blockSize) +
                                            static_cast<std::int64_t>(ly);
                    const std::int64_t gz = key.z * static_cast<std::int64_t>(blockSize) +
                                            static_cast<std::int64_t>(lz);
                    const Vec3 center{(static_cast<double>(gx) + 0.5) * layout.voxelSize,
                                      (static_cast<double>(gy) + 0.5) * layout.voxelSize,
                                      (static_cast<double>(gz) + 0.5) * layout.voxelSize};
                    Evidence& ev = evidence[localIndex(block, lx, ly, lz)];
                    for (const auto& [hardView, softView] : pairs) {
                        const auto hardProjection = arcmesh::project(hardView->camera, center);
                        if (hardProjection.valid && arcmesh::inImage(hardView->camera, hardProjection.u,
                                                                      hardProjection.v)) {
                            const int u = std::clamp(static_cast<int>(std::llround(hardProjection.u)), 0,
                                                     static_cast<int>(hardView->camera.width) - 1);
                            const int v = std::clamp(static_cast<int>(std::llround(hardProjection.v)), 0,
                                                     static_cast<int>(hardView->camera.height) - 1);
                            const std::size_t pixel =
                                static_cast<std::size_t>(v) * hardView->camera.width + u;
                            if (hardView->valid[pixel]) {
                                const double delta = hardView->depth[pixel] - hardProjection.depth;
                                if (std::fabs(delta) <= tau) {
                                    ++ev.hardSupport;
                                } else if (delta > tau) {
                                    ++ev.free;
                                } else {
                                    ++ev.occluded;
                                }
                                continue;
                            }
                        }
                        const auto softProjection = arcmesh::project(softView->camera, center);
                        if (softProjection.valid && arcmesh::inImage(softView->camera, softProjection.u,
                                                                      softProjection.v)) {
                            const int u = std::clamp(static_cast<int>(std::llround(softProjection.u)), 0,
                                                     static_cast<int>(softView->camera.width) - 1);
                            const int v = std::clamp(static_cast<int>(std::llround(softProjection.v)), 0,
                                                     static_cast<int>(softView->camera.height) - 1);
                            const std::size_t pixel =
                                static_cast<std::size_t>(v) * softView->camera.width + u;
                            if (softView->valid[pixel]) {
                                const double delta = softView->depth[pixel] - softProjection.depth;
                                if (std::fabs(delta) <= tau) {
                                    ++ev.softSupport;
                                } else if (delta > tau) {
                                    ++ev.free;
                                } else {
                                    ++ev.occluded;
                                }
                                continue;
                            }
                        }
                        ++ev.missing;
                    }
                }
            }
        }
    }

    EvidenceCounts counts;
    for (std::size_t index = 0; index < totalVoxels; ++index) {
        const VoxelState state = classify(evidence[index], options.minHardSupport, options.minSoftSupport);
        switch (state) {
            case VoxelState::supported: occupancy[index] = 1; ++counts.supported; break;
            case VoxelState::free: occupancy[index] = 0; ++counts.free; break;
            case VoxelState::occluded: ++counts.occluded; break;
            case VoxelState::missing: ++counts.missing; break;
            default: ++counts.unknown; break;
        }
    }

    // Inward closure: occluded voxels within two six-neighbour layers of a supported
    // voxel become inside evidence. Free and missing voxels are never filled.
    std::vector<std::size_t> current;
    for (std::size_t index = 0; index < totalVoxels; ++index) {
        if (occupancy[index] == 1) current.push_back(index);
    }
    for (std::uint32_t layer = 0; layer < options.dilationLayers; ++layer) {
        std::vector<std::size_t> next;
        for (const std::size_t index : current) {
            const std::size_t block = index / voxelsPerBlock;
            const std::size_t local = index % voxelsPerBlock;
            const std::size_t lx = local % blockSize;
            const std::size_t ly = (local / blockSize) % blockSize;
            const std::size_t lz = local / (blockSize * blockSize);
            const FusionBlockKey key = blocks[block].key;
            const std::int64_t gx = key.x * static_cast<std::int64_t>(blockSize) + lx;
            const std::int64_t gy = key.y * static_cast<std::int64_t>(blockSize) + ly;
            const std::int64_t gz = key.z * static_cast<std::int64_t>(blockSize) + lz;
            const std::int64_t neighbors[6][3] = {
                {gx - 1, gy, gz}, {gx + 1, gy, gz}, {gx, gy - 1, gz},
                {gx, gy + 1, gz}, {gx, gy, gz - 1}, {gx, gy, gz + 1},
            };
            for (const auto& neighbor : neighbors) {
                const FusionBlockKey neighborKey{
                    floorDiv(neighbor[0], static_cast<std::int64_t>(blockSize)),
                    floorDiv(neighbor[1], static_cast<std::int64_t>(blockSize)),
                    floorDiv(neighbor[2], static_cast<std::int64_t>(blockSize))};
                const auto it = blockIndex.find(neighborKey);
                if (it == blockIndex.end()) continue;
                const std::size_t nlx = static_cast<std::size_t>(
                    neighbor[0] - neighborKey.x * static_cast<std::int64_t>(blockSize));
                const std::size_t nly = static_cast<std::size_t>(
                    neighbor[1] - neighborKey.y * static_cast<std::int64_t>(blockSize));
                const std::size_t nlz = static_cast<std::size_t>(
                    neighbor[2] - neighborKey.z * static_cast<std::int64_t>(blockSize));
                const std::size_t neighborIndex = localIndex(it->second, nlx, nly, nlz);
                if (occupancy[neighborIndex] == -1 && evidence[neighborIndex].free == 0 &&
                    evidence[neighborIndex].occluded > 0 &&
                    evidence[neighborIndex].hardSupport < options.minHardSupport &&
                    evidence[neighborIndex].softSupport < options.minSoftSupport) {
                    occupancy[neighborIndex] = 1;
                    next.push_back(neighborIndex);
                }
            }
        }
        current.swap(next);
        if (current.empty()) break;
    }

    FusionResult field;
    field.voxelSize = layout.voxelSize;
    field.blockSize = layout.blockSize;
    field.truncation = layout.voxelSize;
    field.blocks = std::move(blocks);
    for (std::size_t block = 0; block < field.blocks.size(); ++block) {
        FusionBlock& outBlock = field.blocks[block];
        for (std::size_t local = 0; local < voxelsPerBlock; ++local) {
            const std::size_t index = block * voxelsPerBlock + local;
            FusionVoxel& voxel = outBlock.voxels[local];
            if (occupancy[index] == 1) {
                voxel.tsdf = -1.0f;
                voxel.weight = 1.0f;
                voxel.freeCount = 0;
            } else if (occupancy[index] == 0) {
                voxel.tsdf = 1.0f;
                voxel.weight = 1.0f;
                voxel.freeCount = std::max<std::uint32_t>(1, evidence[index].free);
            } else {
                voxel.tsdf = 0.0f;
                voxel.weight = 0.0f;
                voxel.freeCount = 0;
            }
        }
    }

    arcmesh::MarchingCubesOptions extraction;
    extraction.iso = 0.0;
    extraction.minFreeCount = 1;
    extraction.freeSpaceAsOutside = true;
    extraction.minWeight = 0.0f;
    extraction.asymptoticDecider = true;
    Mesh mesh = arcmesh::extractSurface(field, extraction);

    // Connected-surface support filter: reject components that are not reproducibly
    // anchored in the conservative hard depths. This is the connected-surface level
    // evidence the cell field alone cannot express; it is not a mesh simplification.
    const double componentTau = 4.0 * layout.voxelSize;
    const std::size_t minComponentFaces = 100;
    const double minHardSupportFraction = 0.5;
    const double maxContradictionFraction = 0.05;
    const std::size_t vertexCount = mesh.vertices.size();
    std::vector<int> parent(vertexCount);
    for (std::size_t index = 0; index < vertexCount; ++index) parent[index] = static_cast<int>(index);
    auto findRoot = [&](int value) {
        int root = value;
        while (parent[root] != root) root = parent[root];
        while (parent[value] != value) {
            const int next = parent[value];
            parent[value] = root;
            value = next;
        }
        return root;
    };
    auto unite = [&](int a, int b) {
        const int ra = findRoot(a);
        const int rb = findRoot(b);
        if (ra != rb) parent[rb] = ra;
    };
    for (const auto& triangle : mesh.triangles) {
        unite(static_cast<int>(triangle[0]), static_cast<int>(triangle[1]));
        unite(static_cast<int>(triangle[1]), static_cast<int>(triangle[2]));
    }
    struct ComponentStats {
        std::size_t vertices = 0;
        std::size_t faces = 0;
        std::size_t hardSupported = 0;
        std::size_t contradicted = 0;
    };
    std::unordered_map<int, ComponentStats> componentStats;
    for (std::size_t index = 0; index < vertexCount; ++index) {
        const int root = findRoot(static_cast<int>(index));
        ComponentStats& stats = componentStats[root];
        ++stats.vertices;
        const VertexHardAudit audit = auditHard(mesh.vertices[index].position, pairs, componentTau);
        if (audit.hardSupport >= 1 && audit.free == 0) ++stats.hardSupported;
        if (audit.free > 0) ++stats.contradicted;
    }
    for (const auto& triangle : mesh.triangles) {
        ++componentStats[findRoot(static_cast<int>(triangle[0]))].faces;
    }
    std::unordered_map<int, bool> keepComponent;
    std::size_t componentsKept = 0;
    std::size_t componentsRejected = 0;
    for (const auto& [root, stats] : componentStats) {
        const double supportFraction = stats.vertices == 0
                                           ? 0.0
                                           : static_cast<double>(stats.hardSupported) /
                                                 static_cast<double>(stats.vertices);
        const double contradictionFraction = stats.vertices == 0
                                                 ? 1.0
                                                 : static_cast<double>(stats.contradicted) /
                                                       static_cast<double>(stats.vertices);
        const bool keep = stats.faces >= minComponentFaces &&
                          supportFraction >= minHardSupportFraction &&
                          contradictionFraction <= maxContradictionFraction;
        keepComponent[root] = keep;
        if (keep) ++componentsKept; else ++componentsRejected;
    }
    Mesh filtered;
    filtered.stats = mesh.stats;
    std::vector<int> remap(vertexCount, -1);
    for (const auto& triangle : mesh.triangles) {
        if (!keepComponent[findRoot(static_cast<int>(triangle[0]))]) continue;
        std::array<std::uint32_t, 3> out{};
        for (int corner = 0; corner < 3; ++corner) {
            const int oldIndex = static_cast<int>(triangle[corner]);
            if (remap[oldIndex] < 0) {
                remap[oldIndex] = static_cast<int>(filtered.vertices.size());
                filtered.vertices.push_back(mesh.vertices[oldIndex]);
            }
            out[corner] = static_cast<std::uint32_t>(remap[oldIndex]);
        }
        filtered.triangles.push_back(out);
    }
    mesh = std::move(filtered);
    if (!options.outputMesh.parent_path().empty()) {
        std::filesystem::create_directories(options.outputMesh.parent_path());
    }
    arcmesh::writePly(options.outputMesh, mesh);

    std::size_t supportedVertices = 0;
    std::size_t contradictedVertices = 0;
    std::size_t missingVertices = 0;
    for (const arcmesh::MeshVertex& vertex : mesh.vertices) {
        const VertexHardAudit audit = auditHard(vertex.position, pairs, tau);
        if (audit.hardSupport >= 1 && audit.free == 0) ++supportedVertices;
        if (audit.free > 0) ++contradictedVertices;
        if (audit.missing == pairs.size()) ++missingVertices;
    }

    std::size_t boundaryEdges = 0;
    std::size_t nonManifoldEdges = 0;
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> edgeCounts;
    for (const auto& triangle : mesh.triangles) {
        const std::uint32_t corners[3] = {triangle[0], triangle[1], triangle[2]};
        for (int edge = 0; edge < 3; ++edge) {
            std::uint32_t a = corners[edge];
            std::uint32_t b = corners[(edge + 1) % 3];
            if (a > b) std::swap(a, b);
            ++edgeCounts[{a, b}];
        }
    }
    for (const auto& [edge, count] : edgeCounts) {
        (void)edge;
        if (count == 1) ++boundaryEdges;
        if (count > 2) ++nonManifoldEdges;
    }

    const auto end = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(end - start).count();
    std::ostringstream json;
    json << std::setprecision(10);
    json << "{";
    json << "\"schema_version\":1,";
    json << "\"method\":\"cell-level visibility fusion: hard-authoritative per view, soft only when hard missing, support hard>=1 or soft>=2, reject free>=1, two-layer inward occlusion closure, binary marching cubes\",";
    json << "\"hard_depth\":\"" << jsonEscape(options.hardDepth.string()) << "\",";
    json << "\"soft_depth\":\"" << jsonEscape(options.softDepth.string()) << "\",";
    json << "\"field\":\"" << jsonEscape(options.field.string()) << "\",";
    json << "\"voxel_size\":" << layout.voxelSize << ",";
    json << "\"block_size\":" << layout.blockSize << ",";
    json << "\"tau_voxels\":" << options.tauVoxels << ",";
    json << "\"min_hard_support\":" << options.minHardSupport << ",";
    json << "\"min_soft_support\":" << options.minSoftSupport << ",";
    json << "\"dilation_layers\":" << options.dilationLayers << ",";
    json << "\"pairs\":" << pairs.size() << ",";
    json << "\"blocks\":" << field.blocks.size() << ",";
    json << "\"voxels\":" << totalVoxels << ",";
    json << "\"evidence\":{\"supported\":" << counts.supported << ",\"free\":" << counts.free
         << ",\"occluded\":" << counts.occluded << ",\"missing\":" << counts.missing
         << ",\"unknown\":" << counts.unknown << "},";
    json << "\"mesh\":{\"vertices\":" << mesh.vertices.size() << ",\"faces\":" << mesh.triangles.size()
         << ",\"boundary_edges\":" << boundaryEdges << ",\"non_manifold_edges\":" << nonManifoldEdges
         << ",\"supported_vertices\":" << supportedVertices
         << ",\"contradicted_vertices\":" << contradictedVertices
         << ",\"missing_vertices\":" << missingVertices << "},"
         << "\"component_filter\":{\"total\":" << componentStats.size()
         << ",\"kept\":" << componentsKept << ",\"rejected\":" << componentsRejected
         << ",\"min_faces\":" << minComponentFaces
         << ",\"min_hard_support_fraction\":" << minHardSupportFraction
         << ",\"max_contradiction_fraction\":" << maxContradictionFraction
         << ",\"tau_voxels\":" << (componentTau / layout.voxelSize) << "},";
    json << "\"extraction\":{\"cells_visited\":" << mesh.stats.cellsVisited
         << ",\"cells_extracted\":" << mesh.stats.cellsExtracted
         << ",\"cells_unsupported\":" << mesh.stats.cellsUnsupported
         << ",\"ambiguous_faces\":" << mesh.stats.ambiguousFaces << "},";
    json << "\"seconds\":" << seconds;
    json << "}\n";
    if (!options.outputJson.empty()) {
        std::ofstream out(options.outputJson, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("cannot write " + options.outputJson.string());
        out << json.str();
    }
    std::cout << json.str();
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    Options options;
    try {
        for (int index = 1; index < argc; ++index) {
            const std::string flag = argv[index];
            auto value = [&]() -> std::string {
                if (++index >= argc) throw std::runtime_error(flag + " needs a value");
                return argv[index];
            };
            if (flag == "--hard-depth") options.hardDepth = value();
            else if (flag == "--soft-depth") options.softDepth = value();
            else if (flag == "--field") options.field = value();
            else if (flag == "--output-mesh") options.outputMesh = value();
            else if (flag == "--output-json") options.outputJson = value();
            else if (flag == "--tau-voxels") options.tauVoxels = std::stod(value());
            else if (flag == "--min-hard-support") options.minHardSupport = std::stoul(value());
            else if (flag == "--min-soft-support") options.minSoftSupport = std::stoul(value());
            else if (flag == "--dilation-layers") options.dilationLayers = std::stoul(value());
            else if (flag == "--self-test") options.selfTest = true;
            else if (flag == "--help" || flag == "-h") {
                std::cout << "usage: arcmesh_visibility_fusion --hard-depth DIR --soft-depth DIR "
                             "--field FIELD.tsdf --output-mesh MESH.ply [--output-json JSON] "
                             "[--tau-voxels 2] [--min-hard-support 1] [--min-soft-support 2] "
                             "[--dilation-layers 2] [--self-test]\n";
                return 0;
            } else {
                throw std::runtime_error("unknown argument " + flag);
            }
        }
        return run(options);
    } catch (const std::exception& error) {
        std::cerr << "visibility fusion failed: " << error.what() << "\n";
        return 2;
    }
}
