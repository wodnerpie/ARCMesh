#pragma once

// Files a staged reconstruction persists between its stages.
//
// A stage boundary is a process boundary: `arcmesh reconstruct` can be interrupted between a
// sweep and a bake, so everything a later stage reads has to exist on disk in a format that
// can say no. Every format here is little-endian, starts with a magic and a schema version,
// states its element counts before anything is allocated, carries a 64-bit checksum over its
// payload, and is read back strictly: a truncated, mis-versioned or corrupt artifact is an
// error naming the file, never a silently shorter volume. That is the difference between
// "this stage has to run again" and "this run wrote a mesh with a hole in it".
//
// Fields are written one at a time. Nothing here copies a C++ struct's bytes, so struct
// padding and layout cannot leak into a file that outlives the build that wrote it.
//
// This header is included by reconstruct.cpp alone; the formats are that command's artifacts,
// not part of the shared surface stage.

#include "geometry/atlas.h"
#include "geometry/camera.h"
#include "geometry/fusion.h"
#include "geometry/sweep.h"
#include "geometry/texture.h"
#include "image/decode.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace arcmesh::app::artifacts {

// FNV-1a 64. A checksum is here to catch a truncated or half-written file, not to resist
// tampering: the manifest, not this number, is what decides whether work is redone.
[[nodiscard]] inline std::uint64_t fnv1a(std::span<const std::uint8_t> bytes,
                                         std::uint64_t seed = 14695981039346656037ULL)
{
    std::uint64_t hash = seed;
    for (const std::uint8_t byte : bytes) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

[[nodiscard]] inline std::uint64_t fnv1a(std::string_view text)
{
    return fnv1a(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
}

[[nodiscard]] inline std::string hex64(std::uint64_t value)
{
    constexpr std::string_view digits = "0123456789abcdef";
    std::string text(16, '0');
    for (int index = 15; index >= 0; --index) {
        text[static_cast<std::size_t>(index)] = digits[value & 0xf];
        value >>= 4;
    }
    return text;
}

namespace detail {

constexpr std::uint64_t kMaximumPixels = 1ull << 28; // 268 M: a 16384 x 16384 map
constexpr std::uint64_t kMaximumBlocks = 1ull << 26;
constexpr std::uint32_t kMaximumVoxelsPerBlock = 64 * 64 * 64;

class Bytes {
public:
    template <class Value>
    void put(const Value& value)
    {
        static_assert(std::is_trivially_copyable_v<Value>);
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(&value);
        buffer_.insert(buffer_.end(), bytes, bytes + sizeof(Value));
    }

    [[nodiscard]] const std::vector<std::uint8_t>& data() const { return buffer_; }
    [[nodiscard]] std::size_t size() const { return buffer_.size(); }

private:
    std::vector<std::uint8_t> buffer_;
};

class Cursor {
public:
    Cursor(std::span<const std::uint8_t> data, std::filesystem::path path)
        : data_(data), path_(std::move(path))
    {
    }

    template <class Value>
    [[nodiscard]] Value get()
    {
        static_assert(std::is_trivially_copyable_v<Value>);
        if (at_ + sizeof(Value) > data_.size()) {
            throw std::runtime_error("corrupt artifact: " + path_.generic_string() +
                                     " ends before its data does");
        }
        Value result{};
        std::memcpy(&result, data_.data() + at_, sizeof(Value));
        at_ += sizeof(Value);
        return result;
    }

    [[nodiscard]] std::size_t remaining() const { return data_.size() - at_; }
    [[nodiscard]] std::span<const std::uint8_t> take(std::size_t bytes)
    {
        if (bytes > remaining()) {
            throw std::runtime_error("corrupt artifact: " + path_.generic_string() +
                                     " ends before its data does");
        }
        const std::span<const std::uint8_t> slice = data_.subspan(at_, bytes);
        at_ += bytes;
        return slice;
    }

private:
    std::span<const std::uint8_t> data_;
    std::filesystem::path path_;
    std::size_t at_ = 0;
};

inline std::ofstream openForWrite(const std::filesystem::path& path)
{
    if (!path.parent_path().empty()) {
        std::error_code error;
        std::filesystem::create_directories(path.parent_path(), error);
        if (error) {
            throw std::runtime_error("cannot create " + path.parent_path().generic_string() +
                                     ": " + error.message());
        }
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot write " + path.generic_string());
    }
    return out;
}

inline void finishWrite(std::ostream& out, const std::filesystem::path& path)
{
    out.flush();
    if (!out) {
        throw std::runtime_error("cannot write " + path.generic_string());
    }
}

template <class Value>
void writePod(std::ostream& out, const Value& value)
{
    static_assert(std::is_trivially_copyable_v<Value>);
    out.write(reinterpret_cast<const char*>(&value), sizeof(Value));
}

inline void writeMagic(std::ostream& out, const char* magic)
{
    out.write(magic, 4);
}

inline void writePayload(std::ostream& out, const Bytes& payload)
{
    out.write(reinterpret_cast<const char*>(payload.data().data()),
              static_cast<std::streamsize>(payload.size()));
    const std::uint64_t checksum = fnv1a(payload.data());
    writePod(out, checksum);
}

inline std::vector<std::uint8_t> readWhole(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot read " + path.generic_string());
    }
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                    std::istreambuf_iterator<char>());
    if (in.bad()) {
        throw std::runtime_error("cannot read " + path.generic_string());
    }
    return bytes;
}

// One open artifact: magic and version already checked, a cursor over the header and payload,
// and the checksum that followed them. The cursor borrows `bytes`, which the caller keeps alive;
// the whole file is in memory, so a checked payload cannot be read out of a buffer that has
// already been released.
struct FileReader {
    FileReader(Cursor position, std::uint64_t sum) : cursor(std::move(position)), checksum(sum) {}

    Cursor cursor;
    std::uint64_t checksum = 0;
};

inline FileReader openForRead(const std::vector<std::uint8_t>& bytes,
                              const std::filesystem::path& path, const char* magic,
                              std::uint32_t expectedVersion)
{
    // 4 magic + 4 version + at least 4 bytes of header + 8 checksum.
    if (bytes.size() < 20) {
        throw std::runtime_error("corrupt artifact: " + path.generic_string() + " is only " +
                                 std::to_string(bytes.size()) + " bytes");
    }
    if (std::memcmp(bytes.data(), magic, 4) != 0) {
        throw std::runtime_error("corrupt artifact: " + path.generic_string() + " is not a " +
                                 std::string(magic, 4) + " file");
    }
    std::uint32_t version = 0;
    std::memcpy(&version, bytes.data() + 4, sizeof(version));
    if (version != expectedVersion) {
        throw std::runtime_error("artifact " + path.generic_string() + " is schema version " +
                                 std::to_string(version) + ", this build reads version " +
                                 std::to_string(expectedVersion) + "; delete it and run again");
    }
    std::uint64_t checksum = 0;
    std::memcpy(&checksum, bytes.data() + bytes.size() - sizeof(std::uint64_t),
                sizeof(std::uint64_t));
    return FileReader(
        Cursor(std::span<const std::uint8_t>(bytes.data() + 8,
                                            bytes.size() - 8 - sizeof(std::uint64_t)),
               path),
        checksum);
}

// Everything after the header is the payload, and its checksum is the one stored after it.
inline std::span<const std::uint8_t> takePayload(FileReader& reader,
                                                const std::filesystem::path& path)
{
    const std::span<const std::uint8_t> payload = reader.cursor.take(reader.cursor.remaining());
    if (fnv1a(payload) != reader.checksum) {
        throw std::runtime_error("corrupt artifact: " + path.generic_string() +
                                 " does not match its checksum; delete it and run again");
    }
    return payload;
}

inline void writeCamera(Bytes& out, const arcmesh::Camera& camera)
{
    out.put(camera.id);
    out.put(camera.width);
    out.put(camera.height);
    out.put(static_cast<std::uint32_t>(camera.intrinsics.model));
    out.put(camera.intrinsics.fx);
    out.put(camera.intrinsics.fy);
    out.put(camera.intrinsics.cx);
    out.put(camera.intrinsics.cy);
    out.put(camera.intrinsics.k1);
    out.put(camera.intrinsics.k2);
    out.put(camera.intrinsics.p1);
    out.put(camera.intrinsics.p2);
    out.put(camera.intrinsics.k3);
    for (const double value : camera.worldToCamera.rotation.m) {
        out.put(value);
    }
    out.put(camera.worldToCamera.translation.x);
    out.put(camera.worldToCamera.translation.y);
    out.put(camera.worldToCamera.translation.z);
    out.put(camera.calibrationVersion);
}

inline arcmesh::Camera readCamera(Cursor& cursor)
{
    arcmesh::Camera camera;
    camera.id = cursor.get<std::uint64_t>();
    camera.width = cursor.get<std::uint32_t>();
    camera.height = cursor.get<std::uint32_t>();
    camera.intrinsics.model = static_cast<arcmesh::CameraModel>(cursor.get<std::uint32_t>());
    camera.intrinsics.fx = cursor.get<double>();
    camera.intrinsics.fy = cursor.get<double>();
    camera.intrinsics.cx = cursor.get<double>();
    camera.intrinsics.cy = cursor.get<double>();
    camera.intrinsics.k1 = cursor.get<double>();
    camera.intrinsics.k2 = cursor.get<double>();
    camera.intrinsics.p1 = cursor.get<double>();
    camera.intrinsics.p2 = cursor.get<double>();
    camera.intrinsics.k3 = cursor.get<double>();
    for (double& value : camera.worldToCamera.rotation.m) {
        value = cursor.get<double>();
    }
    camera.worldToCamera.translation.x = cursor.get<double>();
    camera.worldToCamera.translation.y = cursor.get<double>();
    camera.worldToCamera.translation.z = cursor.get<double>();
    camera.calibrationVersion = cursor.get<std::uint64_t>();
    return camera;
}

} // namespace detail

// ---------------------------------------------------------------------------------------
// Depth map: the sweep's per-pixel result plus the camera it belongs to.
// ---------------------------------------------------------------------------------------

inline constexpr char kDepthMagic[4] = {'A', 'M', 'D', 'P'};
inline constexpr std::uint32_t kDepthVersion = 1;

struct DepthArtifact {
    std::uint64_t viewId = 0;
    arcmesh::Camera camera;
    double scale = 1.0;
    double minDepth = 0.0;
    double maxDepth = 0.0;
    bool rangeFromSparse = false;
    std::vector<arcmesh::SweepPixel> pixels;
};

// The file carries its camera, so fusion merges with the pose that produced the depth instead
// of re-deriving one from a model that may have been edited since.
inline void writeDepth(const std::filesystem::path& path, const DepthArtifact& artifact)
{
    using namespace detail;
    Bytes payload;
    for (const arcmesh::SweepPixel& pixel : artifact.pixels) {
        payload.put(pixel.depth);
        payload.put(pixel.inverseDepth);
        payload.put(pixel.cost);
        payload.put(pixel.secondCost);
        payload.put(pixel.planeIndex);
        payload.put(pixel.support);
        payload.put(static_cast<std::uint8_t>(pixel.valid ? 1 : 0));
    }
    Bytes header;
    header.put(artifact.viewId);
    writeCamera(header, artifact.camera);
    header.put(artifact.scale);
    header.put(artifact.minDepth);
    header.put(artifact.maxDepth);
    header.put(static_cast<std::uint8_t>(artifact.rangeFromSparse ? 1 : 0));
    header.put(static_cast<std::uint64_t>(artifact.pixels.size()));

    std::ofstream out = openForWrite(path);
    writeMagic(out, kDepthMagic);
    writePod(out, kDepthVersion);
    out.write(reinterpret_cast<const char*>(header.data().data()),
              static_cast<std::streamsize>(header.size()));
    writePayload(out, payload);
    finishWrite(out, path);
}

inline DepthArtifact readDepth(const std::filesystem::path& path)
{
    using namespace detail;
    const std::vector<std::uint8_t> bytes = readWhole(path);
    FileReader reader = openForRead(bytes, path, kDepthMagic, kDepthVersion);
    Cursor& cursor = reader.cursor;
    DepthArtifact artifact;
    artifact.viewId = cursor.get<std::uint64_t>();
    artifact.camera = readCamera(cursor);
    artifact.scale = cursor.get<double>();
    artifact.minDepth = cursor.get<double>();
    artifact.maxDepth = cursor.get<double>();
    artifact.rangeFromSparse = cursor.get<std::uint8_t>() != 0;
    const std::uint64_t count = cursor.get<std::uint64_t>();
    if (count == 0 || count > kMaximumPixels) {
        throw std::runtime_error("corrupt artifact: " + path.generic_string() + " claims " +
                                 std::to_string(count) + " depth pixels");
    }
    if (count != static_cast<std::uint64_t>(artifact.camera.width) * artifact.camera.height) {
        throw std::runtime_error("corrupt artifact: " + path.generic_string() + " holds " +
                                 std::to_string(count) + " depth pixels for a " +
                                 std::to_string(artifact.camera.width) + "x" +
                                 std::to_string(artifact.camera.height) + " camera");
    }
    const std::span<const std::uint8_t> payload = takePayload(reader, path);
    constexpr std::size_t kStride = sizeof(double) * 4 + sizeof(std::uint32_t) * 2 + 1;
    if (payload.size() != count * kStride) {
        throw std::runtime_error("corrupt artifact: " + path.generic_string() + " holds " +
                                 std::to_string(payload.size()) + " payload bytes for " +
                                 std::to_string(count) + " depth pixels");
    }
    artifact.pixels.resize(static_cast<std::size_t>(count));
    Cursor pixels(payload, path);
    for (arcmesh::SweepPixel& pixel : artifact.pixels) {
        pixel.depth = pixels.get<double>();
        pixel.inverseDepth = pixels.get<double>();
        pixel.cost = pixels.get<double>();
        pixel.secondCost = pixels.get<double>();
        pixel.planeIndex = pixels.get<std::uint32_t>();
        pixel.support = pixels.get<std::uint32_t>();
        pixel.valid = pixels.get<std::uint8_t>() != 0;
    }
    return artifact;
}

// ---------------------------------------------------------------------------------------
// Fused TSDF field: the sparse blocks marching cubes reads.
// ---------------------------------------------------------------------------------------

inline constexpr char kFieldMagic[4] = {'A', 'M', 'T', 'S'};
inline constexpr std::uint32_t kFieldVersion = 1;

inline void writeField(const std::filesystem::path& path, const arcmesh::FusionResult& field)
{
    using namespace detail;
    Bytes payload;
    for (const arcmesh::FusionBlock& block : field.blocks) {
        payload.put(block.key.x);
        payload.put(block.key.y);
        payload.put(block.key.z);
        for (const arcmesh::FusionVoxel& voxel : block.voxels) {
            payload.put(voxel.tsdf);
            payload.put(voxel.weight);
            payload.put(voxel.freeCount);
        }
    }
    Bytes header;
    header.put(field.voxelSize);
    header.put(field.blockSize);
    header.put(field.truncation);
    header.put(static_cast<std::uint64_t>(field.blocks.size()));

    std::ofstream out = openForWrite(path);
    writeMagic(out, kFieldMagic);
    writePod(out, kFieldVersion);
    out.write(reinterpret_cast<const char*>(header.data().data()),
              static_cast<std::streamsize>(header.size()));
    writePayload(out, payload);
    finishWrite(out, path);
}

// Restores voxel size, block size, truncation and the blocks. The statistics of the fusion are
// not stored: they describe the run that produced the field, and the extract stage reports
// what it measured itself.
inline arcmesh::FusionResult readField(const std::filesystem::path& path)
{
    using namespace detail;
    const std::vector<std::uint8_t> bytes = readWhole(path);
    FileReader reader = openForRead(bytes, path, kFieldMagic, kFieldVersion);
    Cursor& cursor = reader.cursor;
    arcmesh::FusionResult field;
    field.voxelSize = cursor.get<double>();
    field.blockSize = cursor.get<std::uint32_t>();
    field.truncation = cursor.get<double>();
    const std::uint64_t blockCount = cursor.get<std::uint64_t>();
    if (field.blockSize == 0 ||
        static_cast<std::uint64_t>(field.blockSize) * field.blockSize * field.blockSize >
            kMaximumVoxelsPerBlock) {
        throw std::runtime_error("corrupt artifact: " + path.generic_string() +
                                 " claims block size " + std::to_string(field.blockSize));
    }
    if (blockCount > kMaximumBlocks) {
        throw std::runtime_error("corrupt artifact: " + path.generic_string() + " claims " +
                                 std::to_string(blockCount) + " blocks");
    }
    const std::span<const std::uint8_t> payload = takePayload(reader, path);
    const std::size_t voxelBytes = sizeof(float) * 2 + sizeof(std::uint32_t);
    const std::size_t blockBytes =
        sizeof(std::int64_t) * 3 +
        static_cast<std::size_t>(field.blockSize) * field.blockSize * field.blockSize * voxelBytes;
    if (payload.size() != blockCount * blockBytes) {
        throw std::runtime_error("corrupt artifact: " + path.generic_string() + " holds " +
                                 std::to_string(payload.size()) + " payload bytes for " +
                                 std::to_string(blockCount) + " blocks");
    }
    field.blocks.resize(static_cast<std::size_t>(blockCount));
    Cursor blocks(payload, path);
    for (arcmesh::FusionBlock& block : field.blocks) {
        block.key.x = blocks.get<std::int64_t>();
        block.key.y = blocks.get<std::int64_t>();
        block.key.z = blocks.get<std::int64_t>();
        const std::size_t voxels =
            static_cast<std::size_t>(field.blockSize) * field.blockSize * field.blockSize;
        block.voxels.resize(voxels);
        for (arcmesh::FusionVoxel& voxel : block.voxels) {
            voxel.tsdf = blocks.get<float>();
            voxel.weight = blocks.get<float>();
            voxel.freeCount = blocks.get<std::uint32_t>();
        }
    }
    return field;
}

// ---------------------------------------------------------------------------------------
// Baked texture: linear-light RGB plus the per-texel observation flags.
// ---------------------------------------------------------------------------------------

inline constexpr char kTextureMagic[4] = {'A', 'M', 'T', 'X'};
inline constexpr std::uint32_t kTextureVersion = 1;

inline void writeTexture(const std::filesystem::path& path, const arcmesh::Texture& texture)
{
    using namespace detail;
    const std::size_t texels = texture.texelCount();
    Bytes payload;
    payload.put(static_cast<std::uint64_t>(texels));
    for (std::size_t index = 0; index < texels; ++index) {
        payload.put(texture.rgb[index * 3 + 0]);
        payload.put(texture.rgb[index * 3 + 1]);
        payload.put(texture.rgb[index * 3 + 2]);
        payload.put(texture.valid[index]);
        payload.put(texture.gutter[index]);
        payload.put(texture.sourceView[index]);
        payload.put(texture.sampleCount[index]);
    }
    Bytes header;
    header.put(texture.width);
    header.put(texture.height);

    std::ofstream out = openForWrite(path);
    writeMagic(out, kTextureMagic);
    writePod(out, kTextureVersion);
    out.write(reinterpret_cast<const char*>(header.data().data()),
              static_cast<std::streamsize>(header.size()));
    writePayload(out, payload);
    finishWrite(out, path);
}

inline arcmesh::Texture readTexture(const std::filesystem::path& path)
{
    using namespace detail;
    const std::vector<std::uint8_t> bytes = readWhole(path);
    FileReader reader = openForRead(bytes, path, kTextureMagic, kTextureVersion);
    Cursor& cursor = reader.cursor;
    arcmesh::Texture texture;
    texture.width = cursor.get<std::uint32_t>();
    texture.height = cursor.get<std::uint32_t>();
    const std::uint64_t texels = texture.texelCount();
    if (texels == 0 || texels > kMaximumPixels) {
        throw std::runtime_error("corrupt artifact: " + path.generic_string() + " claims " +
                                 std::to_string(texels) + " texels");
    }
    const std::span<const std::uint8_t> payload = takePayload(reader, path);
    Cursor body(payload, path);
    if (body.get<std::uint64_t>() != texels) {
        throw std::runtime_error("corrupt artifact: " + path.generic_string() +
                                 " denies its own texel count");
    }
    constexpr std::size_t kStride = sizeof(float) * 3 + 1 + 1 + sizeof(std::int32_t) + 1;
    if (body.remaining() != texels * kStride) {
        throw std::runtime_error("corrupt artifact: " + path.generic_string() + " holds " +
                                 std::to_string(body.remaining()) + " payload bytes for " +
                                 std::to_string(texels) + " texels");
    }
    texture.resize(texture.width, texture.height);
    for (std::size_t index = 0; index < texels; ++index) {
        texture.rgb[index * 3 + 0] = body.get<float>();
        texture.rgb[index * 3 + 1] = body.get<float>();
        texture.rgb[index * 3 + 2] = body.get<float>();
        texture.valid[index] = body.get<std::uint8_t>();
        texture.gutter[index] = body.get<std::uint8_t>();
        texture.sourceView[index] = body.get<std::int32_t>();
        texture.sampleCount[index] = body.get<std::uint8_t>();
    }
    return texture;
}

// ---------------------------------------------------------------------------------------
// Digests and file hashes.
// ---------------------------------------------------------------------------------------

// Identity of a charting result: canvas size, gutter, every vertex (source vertex and both
// UVs) and every triangle. A stage that rebuilds a layout from the mesh compares this digest
// with the one recorded when the layout was built, so "the same inputs give the same UV atlas"
// is a checked claim rather than an assumption.
[[nodiscard]] inline std::uint64_t layoutDigest(const arcmesh::AtlasLayout& layout)
{
    std::uint64_t hash = 14695981039346656037ULL;
    const auto mix = [&hash](const void* data, std::size_t bytes) {
        hash = fnv1a(std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(data), bytes),
                     hash);
    };
    mix(&layout.width, sizeof(layout.width));
    mix(&layout.height, sizeof(layout.height));
    mix(&layout.gutter, sizeof(layout.gutter));
    for (const arcmesh::AtlasVertex& vertex : layout.vertices) {
        mix(&vertex.sourceVertex, sizeof(vertex.sourceVertex));
        mix(&vertex.uv.u, sizeof(vertex.uv.u));
        mix(&vertex.uv.v, sizeof(vertex.uv.v));
    }
    for (const auto& triangle : layout.triangles) {
        mix(triangle.data(), sizeof(triangle));
    }
    return hash;
}

// Identity of a parsed mesh: every vertex (position, normal, confidence) and every triangle.
// Keyed on the parsed content, not the file bytes, so a result can only be reused for the
// mesh that was actually loaded — a mesh.ply that changed on disk during the load or the
// charting cannot be accepted under a key that does not match the parsed vertices.
[[nodiscard]] inline std::uint64_t meshDigest(const arcmesh::Mesh& mesh)
{
    std::uint64_t hash = 14695981039346656037ULL;
    const auto mix = [&hash](const void* data, std::size_t bytes) {
        hash = fnv1a(std::span<const std::uint8_t>(static_cast<const std::uint8_t*>(data), bytes),
                     hash);
    };
    for (const arcmesh::MeshVertex& vertex : mesh.vertices) {
        mix(&vertex.position.x, sizeof(vertex.position.x));
        mix(&vertex.position.y, sizeof(vertex.position.y));
        mix(&vertex.position.z, sizeof(vertex.position.z));
        mix(&vertex.normal.x, sizeof(vertex.normal.x));
        mix(&vertex.normal.y, sizeof(vertex.normal.y));
        mix(&vertex.normal.z, sizeof(vertex.normal.z));
        mix(&vertex.confidence, sizeof(vertex.confidence));
    }
    for (const auto& triangle : mesh.triangles) {
        mix(triangle.data(), sizeof(triangle));
    }
    return hash;
}

[[nodiscard]] inline std::string fileSha256(const std::filesystem::path& path)
{
    const std::vector<std::uint8_t> bytes = detail::readWhole(path);
    return arcmesh::sha256Hex(bytes);
}

[[nodiscard]] inline std::uint64_t fileBytes(const std::filesystem::path& path)
{
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (error) {
        throw std::runtime_error("cannot measure " + path.generic_string() + ": " +
                                 error.message());
    }
    return static_cast<std::uint64_t>(size);
}

} // namespace arcmesh::app::artifacts
