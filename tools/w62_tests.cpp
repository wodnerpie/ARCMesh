// W62 streaming-loader native tests (evaluation only).
// Usage: w62_tests <workdir>   (workdir must exist; test files are
// CREATE_NEW with unique names and are never deleted).
// Prints one line per check and a final "w62stream checks=N failures=M".
#include "w62_stream_load.hpp"
#include "w59_bounded.hpp"

#include "geometry/analytic_field.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void expect(bool cond, const char* name)
{
    ++g_checks;
    if (!cond) ++g_failures;
    std::cout << (cond ? "ok " : "notok ") << name << "\n";
}

std::uint64_t fnv1a(const std::uint8_t* data, std::size_t size)
{
    std::uint64_t hash = 14695981039346656037ull;
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

template <class T>
void appendPod(std::vector<std::uint8_t>& bytes, const T& value)
{
    const auto* raw = reinterpret_cast<const std::uint8_t*>(&value);
    bytes.insert(bytes.end(), raw, raw + sizeof(T));
}

std::vector<std::uint8_t> encodeField(const arcmesh::FusionResult& field)
{
    std::vector<std::uint8_t> bytes;
    const char magic[4] = {'A', 'M', 'T', 'S'};
    bytes.insert(bytes.end(), magic, magic + 4);
    appendPod<std::uint32_t>(bytes, 1u);
    appendPod<double>(bytes, field.voxelSize);
    appendPod<std::uint32_t>(bytes, field.blockSize);
    appendPod<double>(bytes, field.truncation);
    appendPod<std::uint64_t>(bytes, static_cast<std::uint64_t>(field.blocks.size()));
    const std::size_t payloadBegin = bytes.size();
    for (const auto& block : field.blocks) {
        appendPod<std::int64_t>(bytes, block.key.x);
        appendPod<std::int64_t>(bytes, block.key.y);
        appendPod<std::int64_t>(bytes, block.key.z);
        for (const auto& voxel : block.voxels) {
            appendPod<float>(bytes, voxel.tsdf);
            appendPod<float>(bytes, voxel.weight);
            appendPod<std::uint32_t>(bytes, voxel.freeCount);
        }
    }
    appendPod<std::uint64_t>(bytes, fnv1a(bytes.data() + payloadBegin, bytes.size() - payloadBegin));
    return bytes;
}

// Full-buffer reference decoder (independent replica of the W59 reader
// semantics; used only on well-formed inputs in these tests).
arcmesh::FusionResult referenceDecode(const std::vector<std::uint8_t>& bytes)
{
    if (bytes.size() < 44 || std::memcmp(bytes.data(), "AMTS", 4) != 0)
        throw std::runtime_error("bad magic");
    std::uint32_t version = 0;
    std::memcpy(&version, bytes.data() + 4, 4);
    if (version != 1) throw std::runtime_error("bad version");
    std::uint64_t checksum = 0;
    std::memcpy(&checksum, bytes.data() + bytes.size() - 8, 8);
    if (fnv1a(bytes.data() + 36, bytes.size() - 36 - 8) != checksum)
        throw std::runtime_error("checksum");
    std::size_t at = 8;
    auto pod = [&](auto& dst) {
        std::memcpy(&dst, bytes.data() + at, sizeof(dst));
        at += sizeof(dst);
    };
    arcmesh::FusionResult field;
    pod(field.voxelSize);
    pod(field.blockSize);
    pod(field.truncation);
    std::uint64_t count = 0;
    pod(count);
    const std::size_t voxPer = static_cast<std::size_t>(field.blockSize) * field.blockSize *
                               field.blockSize;
    field.blocks.resize(static_cast<std::size_t>(count));
    for (auto& block : field.blocks) {
        pod(block.key.x);
        pod(block.key.y);
        pod(block.key.z);
        block.voxels.resize(voxPer);
        for (auto& voxel : block.voxels) {
            pod(voxel.tsdf);
            pod(voxel.weight);
            pod(voxel.freeCount);
        }
    }
    return field;
}

bool bitsEqual(double a, double b) { return std::memcmp(&a, &b, 8) == 0; }
bool bitsEqual(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

bool fieldsEqual(const arcmesh::FusionResult& a, const arcmesh::FusionResult& b)
{
    if (!bitsEqual(a.voxelSize, b.voxelSize) || a.blockSize != b.blockSize ||
        !bitsEqual(a.truncation, b.truncation) || a.blocks.size() != b.blocks.size())
        return false;
    for (std::size_t i = 0; i < a.blocks.size(); ++i) {
        const auto& ba = a.blocks[i];
        const auto& bb = b.blocks[i];
        if (ba.key.x != bb.key.x || ba.key.y != bb.key.y || ba.key.z != bb.key.z ||
            ba.voxels.size() != bb.voxels.size())
            return false;
        for (std::size_t j = 0; j < ba.voxels.size(); ++j) {
            const auto& va = ba.voxels[j];
            const auto& vb = bb.voxels[j];
            if (!bitsEqual(va.tsdf, vb.tsdf) || !bitsEqual(va.weight, vb.weight) ||
                va.freeCount != vb.freeCount)
                return false;
        }
    }
    return true;
}

arcmesh::FusionResult sentinelField()
{
    arcmesh::FusionResult f;
    f.voxelSize = 123.5;
    f.blockSize = 7;
    f.truncation = 9.5;
    arcmesh::FusionBlock block;
    block.key = {7, 8, 9};
    block.voxels = {arcmesh::FusionVoxel{42.0f, -42.0f, 99u}};
    f.blocks.push_back(block);
    return f;
}

bool sentinelIntact(const arcmesh::FusionResult& f)
{
    return f.voxelSize == 123.5 && f.blockSize == 7 && f.truncation == 9.5 && f.blocks.size() == 1 &&
           f.blocks[0].key.x == 7 && f.blocks[0].key.y == 8 && f.blocks[0].key.z == 9 &&
           f.blocks[0].voxels.size() == 1 && f.blocks[0].voxels[0].tsdf == 42.0f &&
           f.blocks[0].voxels[0].weight == -42.0f && f.blocks[0].voxels[0].freeCount == 99u;
}

std::filesystem::path g_work;
int g_counter = 0;

bool writeNew(const std::filesystem::path& path, const std::uint8_t* data, std::size_t size)
{
    HANDLE h = ::CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL,
                             nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    std::size_t left = size;
    const char* p = reinterpret_cast<const char*>(data);
    bool ok = true;
    while (left > 0) {
        DWORD wrote = 0;
        if (!::WriteFile(h, p, static_cast<DWORD>(left), &wrote, nullptr) || wrote == 0) {
            ok = false;
            break;
        }
        p += wrote;
        left -= wrote;
    }
    ::CloseHandle(h);
    return ok;
}

std::filesystem::path freshPath(const char* tag)
{
    ++g_counter;
    return g_work / ("w62t-" + std::to_string(::GetCurrentProcessId()) + "-" +
                     std::to_string(g_counter) + "-" + tag + ".tsdf");
}

std::string shaOf(const std::vector<std::uint8_t>& bytes)
{
    return w59::Sha256::hashBytesHex(bytes.data(), bytes.size());
}

enum class FailKind { None, HashMismatch, Runtime, BadAlloc, Other };

FailKind tryLoad(const std::filesystem::path& path, const std::string& expected,
                 arcmesh::FusionResult& out, w62stream::StreamStats* stats = nullptr,
                 const std::function<void()>& hold = {})
{
    w62stream::StreamStats local;
    w62stream::StreamStats& st = stats ? *stats : local;
    try {
        w62stream::loadFieldFile(path, expected, out, st, hold);
        return FailKind::None;
    } catch (const w62stream::HashMismatchError&) {
        return FailKind::HashMismatch;
    } catch (const std::bad_alloc&) {
        return FailKind::BadAlloc;
    } catch (const std::runtime_error&) {
        return FailKind::Runtime;
    } catch (...) {
        return FailKind::Other;
    }
}

template <class T>
void patchPod(std::vector<std::uint8_t>& bytes, std::size_t offset, const T& value)
{
    std::memcpy(bytes.data() + offset, &value, sizeof(T));
}

arcmesh::FusionResult smallField()
{
    arcmesh::FusionResult field;
    field.voxelSize = 0.05;
    field.blockSize = 2;
    field.truncation = 0.10;
    const std::int64_t keys[2][3] = {{0, 0, 0}, {-1, 2, 3}};
    for (int b = 0; b < 2; ++b) {
        arcmesh::FusionBlock block;
        block.key = {keys[b][0], keys[b][1], keys[b][2]};
        block.voxels.resize(8);
        for (int i = 0; i < 8; ++i) {
            block.voxels[static_cast<std::size_t>(i)].tsdf = -1.25f + 0.5f * static_cast<float>(b * 8 + i);
            block.voxels[static_cast<std::size_t>(i)].weight = 2.0f;
            block.voxels[static_cast<std::size_t>(i)].freeCount = static_cast<std::uint32_t>(i + b);
        }
        field.blocks.push_back(std::move(block));
    }
    return field;
}

arcmesh::FusionResult generatedField()
{
    arcmesh::SampleOptions so;
    so.voxelSize = 0.034;
    arcmesh::FusionResult field = arcmesh::sampleField(
        arcmesh::sphereField({0.1, -0.2, 0.05}, 0.60),
        arcmesh::centeredWindow({0.1, -0.2, 0.05}, 92, 0.034), so);
    for (auto& block : field.blocks)
        for (auto& voxel : block.voxels)
            if (voxel.weight > 0.0f) voxel.weight *= 2.0f;
    return field;
}

void expectReject(const char* name, const std::vector<std::uint8_t>& bytes, bool wantHash = false)
{
    const auto path = freshPath("rej");
    expect(writeNew(path, bytes.data(), bytes.size()), (std::string(name) + ":written").c_str());
    arcmesh::FusionResult out = sentinelField();
    const FailKind kind = tryLoad(path, shaOf(bytes), out);
    const bool kindOk = wantHash ? (kind == FailKind::HashMismatch)
                                 : (kind == FailKind::Runtime || kind == FailKind::HashMismatch);
    expect(kindOk && sentinelIntact(out), name);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: w62_tests <existing-workdir>\n";
        return 2;
    }
    g_work = argv[1];

    // SHA-256 known answers through the streaming hasher.
    {
        const auto emptyPath = freshPath("empty");
        expect(writeNew(emptyPath, nullptr, 0), "shaEmpty:written");
        HANDLE h = w62stream::openStableReadHandle(emptyPath);
        std::uint64_t total = 999;
        const std::string hex = w62stream::streamingSha256Hex(h, total);
        ::CloseHandle(h);
        expect(total == 0 &&
                   hex == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
               "shaEmptyKnownAnswer");
    }
    {
        const auto abcPath = freshPath("abc");
        const std::uint8_t abc[3] = {'a', 'b', 'c'};
        expect(writeNew(abcPath, abc, 3), "shaAbc:written");
        HANDLE h = w62stream::openStableReadHandle(abcPath);
        std::uint64_t total = 0;
        const std::string hex = w62stream::streamingSha256Hex(h, total);
        ::CloseHandle(h);
        expect(total == 3 &&
                   hex == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
               "shaAbcKnownAnswer");
    }

    // Valid small crafted field: stream == reference, re-encode == bytes.
    const std::vector<std::uint8_t> smallBytes = encodeField(smallField());
    const std::string smallSha = shaOf(smallBytes);
    const auto smallPath = freshPath("small");
    expect(writeNew(smallPath, smallBytes.data(), smallBytes.size()), "smallValid:written");
    {
        arcmesh::FusionResult streamed;
        w62stream::StreamStats stats;
        const FailKind kind = tryLoad(smallPath, smallSha, streamed, &stats);
        expect(kind == FailKind::None, "smallValidStreamOk");
        expect(kind == FailKind::None && fieldsEqual(streamed, referenceDecode(smallBytes)),
               "smallValidParity");
        expect(kind == FailKind::None && encodeField(streamed) == smallBytes, "smallValidReEncode");
    }

    // Valid generated field larger than one chunk (crosses 64 KiB reads).
    const arcmesh::FusionResult gen = generatedField();
    const std::vector<std::uint8_t> bigBytes = encodeField(gen);
    const std::string bigSha = shaOf(bigBytes);
    const auto bigPath = freshPath("big");
    expect(writeNew(bigPath, bigBytes.data(), bigBytes.size()), "bigValid:written");
    expect(bigBytes.size() > w62stream::kChunkBytes, "bigValidCrossesChunk");
    w62stream::StreamStats bigStats;
    {
        arcmesh::FusionResult streamed;
        const FailKind kind = tryLoad(bigPath, bigSha, streamed, &bigStats);
        expect(kind == FailKind::None, "bigValidStreamOk");
        expect(kind == FailKind::None && fieldsEqual(streamed, referenceDecode(bigBytes)),
               "bigValidParity");
        expect(kind == FailKind::None && encodeField(streamed) == bigBytes, "bigValidReEncode");
        expect(bigStats.shaPass1Hex == bigSha && bigStats.shaPass2Hex == bigSha && bigStats.fnvOk &&
                   bigStats.chunkBytes == w62stream::kChunkBytes,
               "bigValidStatsPassEquality");
    }

    // Empty field (zero blocks) is well-formed.
    {
        arcmesh::FusionResult empty;
        empty.voxelSize = 0.05;
        empty.blockSize = 8;
        empty.truncation = 0.1;
        const auto bytes = encodeField(empty);
        const auto path = freshPath("emptyfield");
        expect(writeNew(path, bytes.data(), bytes.size()), "emptyField:written");
        arcmesh::FusionResult streamed = sentinelField();
        const FailKind kind = tryLoad(path, shaOf(bytes), streamed);
        expect(kind == FailKind::None && streamed.blocks.empty() && streamed.blockSize == 8 &&
                   sentinelIntact(streamed) == false,
               "emptyFieldStreamOk");
    }

    // Malformed matrix: each rejects and leaves the sentinel untouched.
    {
        auto b = smallBytes;
        b[0] = 'X';
        expectReject("rejectBadMagic", b);
    }
    {
        auto b = smallBytes;
        patchPod<std::uint32_t>(b, 4, 2u);
        expectReject("rejectBadVersion", b);
    }
    {
        std::vector<std::uint8_t> b(smallBytes.begin(), smallBytes.begin() + 10);
        expectReject("rejectShort10", b);
    }
    {
        std::vector<std::uint8_t> b(smallBytes.begin(), smallBytes.end() - 20);
        expectReject("rejectTruncatedPayload", b);
    }
    {
        auto b = smallBytes;
        b.push_back(0xAB);
        expectReject("rejectTrailingByte", b);
    }
    {
        auto b = smallBytes;
        b[100] ^= 0xFF;
        expectReject("rejectFnvMismatch", b);
    }
    {
        const auto path = freshPath("badsha");
        expect(writeNew(path, smallBytes.data(), smallBytes.size()), "rejectShaMismatch:written");
        arcmesh::FusionResult out = sentinelField();
        const FailKind kind = tryLoad(path, std::string(64, '0'), out);
        expect(kind == FailKind::HashMismatch && sentinelIntact(out), "rejectShaMismatch");
    }
    {
        auto b = smallBytes;
        patchPod<std::uint32_t>(b, 16, 0u);
        expectReject("rejectBlockSizeZero", b);
    }
    {
        auto b = smallBytes;
        patchPod<std::uint32_t>(b, 16, 0x01000000u);
        expectReject("rejectBlockSizeOverflow", b);
    }
    {
        auto b = smallBytes;
        patchPod<std::uint64_t>(b, 28, 1ull << 60);
        expectReject("rejectBlockCountHuge", b);
    }
    {
        auto b = smallBytes;
        patchPod<std::uint64_t>(b, 28, static_cast<std::uint64_t>(smallField().blocks.size()) + 1);
        expectReject("rejectBlockCountPlusOne", b);
    }
    {
        auto b = smallBytes;
        const double nan = std::nan("");
        patchPod<double>(b, 8, nan);
        expectReject("rejectVoxelNaN", b);
    }
    {
        auto b = smallBytes;
        patchPod<double>(b, 8, 0.0);
        expectReject("rejectVoxelZero", b);
    }
    {
        auto b = smallBytes;
        patchPod<double>(b, 8, -0.05);
        expectReject("rejectVoxelNegative", b);
    }
    {
        auto b = smallBytes;
        const double nan = std::nan("");
        patchPod<double>(b, 20, nan);
        expectReject("rejectTruncNaN", b);
    }
    {
        auto b = smallBytes;
        patchPod<double>(b, 20, -0.5);
        expectReject("rejectTruncNegative", b);
    }

    // Concurrent change prevention while the loader holds the handle.
    {
        bool writeDenied = false, deleteDenied = false, renameDenied = false, readOk = false;
        const std::filesystem::path sibling = freshPath("renamed");
        const std::function<void()> probe = [&]() {
            HANDLE hw = ::CreateFileW(bigPath.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                                      FILE_ATTRIBUTE_NORMAL, nullptr);
            writeDenied = (hw == INVALID_HANDLE_VALUE);
            if (hw != INVALID_HANDLE_VALUE) ::CloseHandle(hw);
            HANDLE hrw = ::CreateFileW(bigPath.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ,
                                       nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (hrw != INVALID_HANDLE_VALUE) ::CloseHandle(hrw);
            writeDenied = writeDenied && (hrw == INVALID_HANDLE_VALUE);
            deleteDenied = (::DeleteFileW(bigPath.c_str()) == FALSE);
            renameDenied = (::MoveFileW(bigPath.c_str(), sibling.c_str()) == FALSE);
            HANDLE hr = ::CreateFileW(bigPath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            readOk = (hr != INVALID_HANDLE_VALUE);
            if (hr != INVALID_HANDLE_VALUE) ::CloseHandle(hr);
        };
        arcmesh::FusionResult streamed;
        const FailKind kind = tryLoad(bigPath, bigSha, streamed, nullptr, probe);
        expect(writeDenied, "concurrentWriteDenied");
        expect(deleteDenied && renameDenied && readOk, "concurrentDeleteRenameDeniedReadOk");
        expect(kind == FailKind::None && fieldsEqual(streamed, gen), "concurrentLoadStillOkParity");
    }

    // Checked demand estimator + preflight window.
    {
        const std::uint64_t demand = w62stream::loadDemandLowerBoundBytes(bigPath);
        const std::uint64_t perBlock = static_cast<std::uint64_t>(sizeof(arcmesh::FusionBlock)) +
                                       static_cast<std::uint64_t>(gen.blocks.empty() ? 0 : gen.blocks[0].voxels.size()) *
                                           sizeof(arcmesh::FusionVoxel);
        const std::uint64_t decodedPart =
            static_cast<std::uint64_t>(gen.blocks.size()) * perBlock;
        const std::uint64_t expected = decodedPart + w62stream::kChunkBytes;
        expect(demand == expected, "estimatorValidDemand");
        const std::uint64_t oldDemand = static_cast<std::uint64_t>(bigBytes.size()) + decodedPart;
        expect(oldDemand - demand == bigBytes.size() - w62stream::kChunkBytes, "estimatorSavesFileMinusChunk");
        const std::uint64_t base = 1ull << 22;
        const std::uint64_t reserve = w59::kReserveBytes;
        const std::uint64_t capMid = base + oldDemand + reserve - 1;
        expect(!w59::preflightRefuses(base, capMid, demand, reserve) &&
                   w59::preflightRefuses(base, capMid, oldDemand, reserve),
               "preflightRefusesOldNotNew");
    }
    {
        auto b = smallBytes;
        patchPod<std::uint32_t>(b, 16, 0x01000000u);
        const auto path = freshPath("ovf");
        expect(writeNew(path, b.data(), b.size()), "estimatorOverflow:written");
        expect(w62stream::loadDemandLowerBoundBytes(path) ==
                   std::numeric_limits<std::uint64_t>::max(),
               "estimatorOverflowSaturates");
    }

    std::cout << "w62stream checks=" << g_checks << " failures=" << g_failures << "\n";
    return g_failures == 0 ? 0 : 1;
}
