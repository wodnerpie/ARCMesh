// W62 isolated streaming AMTS v1 loader (evaluation only).
//
// Replaces the W59 worker's full-buffer field load ("read every file byte
// into a vector, hash it, then decode the already-read bytes") with a
// bounded-memory sequence over ONE stable open handle:
//
//   1. OpenCreateFileW(GENERIC_READ, FILE_SHARE_READ) -- no write/delete
//      sharing, so no other open can write, delete, rename or replace the
//      file while the handle is held (concurrent-change prevention).
//   2. Streaming SHA-256 pass over the file in fixed 64 KiB chunks;
//      compared against the expected hash BEFORE any decode/allocation.
//   3. Optional hold callback (control only; the handle stays open).
//   4. Rewind the SAME handle (SetFilePointerEx FILE_BEGIN) and stream-
//      decode: header scalars are validated (magic/version, finite
//      voxelSize>0, finite truncation>=0, blockSize>=1) and every size
//      product is overflow-checked against the actual file size
//      (trailing bytes rejected) BEFORE any allocation sized by header
//      lengths. Blocks/voxels are then filled through a 64 KiB buffered
//      reader. The reader simultaneously rehashes (pass-2 SHA-256 over
//      exactly the bytes consumed) and recomputes the format FNV-1a
//      payload checksum; both must match (expected SHA / file trailer)
//      before the decoded field is handed to the caller. The output
//      FusionResult is assigned only on full success, so a failed load
//      leaves a caller sentinel untouched.
//
// Live demand during load is therefore decoded-field bytes + one 64 KiB
// chunk (times passes, sequentially), never fileBytes + decodedField.
// loadDemandLowerBoundBytes() is the matching advisory preflight peek
// (allocates nothing; the decode pass revalidates everything from the
// SHA-verified stable handle). Field format, block order and voxel layout
// are byte-identical to the W59 replica reader; FusionVoxel is exactly
// three 32-bit fields (static-asserted), so bulk voxel reads reproduce
// the baseline field-wise memcpy decode bit for bit.
#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "w59_sha256.hpp"

#include "geometry/fusion.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace w62stream {

inline constexpr std::size_t kChunkBytes = 65536; // matches W60 hashHandle buffer
inline constexpr std::uint64_t kHeaderBytes = 36;
inline constexpr std::uint64_t kTrailerBytes = 8;
inline constexpr std::uint64_t kFixedOverheadBytes = kHeaderBytes + kTrailerBytes; // 44
inline constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ull;
inline constexpr std::uint64_t kFnvPrime = 1099511628211ull;

static_assert(sizeof(arcmesh::FusionVoxel) == 12, "AMTS voxel is 3x32-bit");
static_assert(offsetof(arcmesh::FusionVoxel, tsdf) == 0, "voxel layout");
static_assert(offsetof(arcmesh::FusionVoxel, weight) == 4, "voxel layout");
static_assert(offsetof(arcmesh::FusionVoxel, freeCount) == 8, "voxel layout");

struct HashMismatchError : std::runtime_error {
    std::string gotHex;
    HashMismatchError(const std::string& msg, std::string got)
        : std::runtime_error(msg), gotHex(std::move(got))
    {
    }
};

struct HeaderInfo {
    bool magicVersionOk = false;
    bool valid = false;          // scalars sane and no size overflow
    bool sizeConsistent = false; // expected file size == actual file size
    bool overflow = false;       // a size product overflowed uint64
    double voxelSize = 0.0;
    std::uint32_t blockSize = 0;
    double truncation = 0.0;
    std::uint64_t blockCount = 0;
    std::uint64_t voxelsPerBlock = 0;
    std::uint64_t blockBytes = 0; // 24 key bytes + voxelsPerBlock*12
    std::uint64_t payloadBytes = 0;
    std::uint64_t expectedFileBytes = 0;
    std::uint64_t fileSize = 0;
};

struct StreamStats {
    std::string loadVariant = "w62-streaming";
    std::uint64_t fileBytes = 0;
    std::string shaPass1Hex;
    std::string shaPass2Hex;
    std::uint64_t fnvComputed = 0;
    std::uint64_t fnvTrailer = 0;
    bool fnvOk = false;
    std::uint64_t decodedDemandBytes = 0; // checked live demand incl. chunk
    std::uint64_t chunkBytes = kChunkBytes;
    std::uint64_t blockCount = 0;
    std::uint64_t voxelsPerBlock = 0;
};

inline bool mulU64(std::uint64_t a, std::uint64_t b, std::uint64_t& out)
{
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool addU64(std::uint64_t a, std::uint64_t b, std::uint64_t& out)
{
    if (b > std::numeric_limits<std::uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

inline std::uint64_t satAddU64(std::uint64_t a, std::uint64_t b)
{
    std::uint64_t out = 0;
    return addU64(a, b, out) ? out : std::numeric_limits<std::uint64_t>::max();
}

inline std::uint64_t satMulU64(std::uint64_t a, std::uint64_t b)
{
    std::uint64_t out = 0;
    return mulU64(a, b, out) ? out : std::numeric_limits<std::uint64_t>::max();
}

// Checked decoded-field live demand: blocks array + voxel arrays + the
// single fixed stream chunk. Saturates instead of wrapping.
inline std::uint64_t decodedDemandBytes(const HeaderInfo& h)
{
    const std::uint64_t voxBytes =
        satMulU64(h.voxelsPerBlock, static_cast<std::uint64_t>(sizeof(arcmesh::FusionVoxel)));
    const std::uint64_t perBlock =
        satAddU64(static_cast<std::uint64_t>(sizeof(arcmesh::FusionBlock)), voxBytes);
    const std::uint64_t decoded = satMulU64(h.blockCount, perBlock);
    return satAddU64(decoded, static_cast<std::uint64_t>(kChunkBytes));
}

// Scalar + size validation shared by the peek and the streaming decode.
// Sets valid/sizeConsistent/overflow; returns true iff valid && consistent.
inline bool validateHeaderScalars(HeaderInfo& h, std::string& err)
{
    h.valid = false;
    h.sizeConsistent = false;
    h.overflow = false;
    if (!std::isfinite(h.voxelSize) || h.voxelSize <= 0.0) {
        err = "invalid voxelSize (must be finite and > 0)";
        return false;
    }
    if (!std::isfinite(h.truncation) || h.truncation < 0.0) {
        err = "invalid truncation (must be finite and >= 0)";
        return false;
    }
    if (h.blockSize == 0) {
        err = "invalid blockSize (must be >= 1)";
        return false;
    }
    std::uint64_t vox = 0, vox3 = 0, voxBytes12 = 0, blockBytes = 0, payload = 0, expected = 0;
    const std::uint64_t bs = h.blockSize;
    if (!mulU64(bs, bs, vox) || !mulU64(vox, bs, vox3) || !mulU64(vox3, 12, voxBytes12) ||
        !addU64(24, voxBytes12, blockBytes) || !mulU64(h.blockCount, blockBytes, payload) ||
        !addU64(payload, kFixedOverheadBytes, expected)) {
        h.overflow = true;
        err = "field size overflow (blockSize/blockCount products overflow uint64)";
        return false;
    }
    h.voxelsPerBlock = vox3;
    h.blockBytes = blockBytes;
    h.payloadBytes = payload;
    h.expectedFileBytes = expected;
    h.valid = true;
    h.sizeConsistent = (expected == h.fileSize);
    if (!h.sizeConsistent) {
        err = "field size mismatch (expected " + std::to_string(expected) + " bytes for claimed " +
              "counts, file has " + std::to_string(h.fileSize) + " bytes)";
        return false;
    }
    return true;
}

inline bool parseHeaderBytes(const std::uint8_t* hdr36, std::uint64_t fileSize, HeaderInfo& out,
                             std::string& err)
{
    out = HeaderInfo{};
    out.fileSize = fileSize;
    err.clear();
    if (fileSize < kFixedOverheadBytes) {
        err = "short field (smaller than header+trailer)";
        return false;
    }
    if (std::memcmp(hdr36, "AMTS", 4) != 0) {
        err = "bad field magic";
        return false;
    }
    std::uint32_t version = 0;
    std::memcpy(&version, hdr36 + 4, 4);
    if (version != 1) {
        err = "bad field version";
        return false;
    }
    out.magicVersionOk = true;
    std::memcpy(&out.voxelSize, hdr36 + 8, 8);
    std::memcpy(&out.blockSize, hdr36 + 16, 4);
    std::memcpy(&out.truncation, hdr36 + 20, 8);
    std::memcpy(&out.blockCount, hdr36 + 28, 8);
    return validateHeaderScalars(out, err);
}

// ---- Stable handle -------------------------------------------------------------

class StableFile {
public:
    StableFile() = default;
    StableFile(const StableFile&) = delete;
    StableFile& operator=(const StableFile&) = delete;
    ~StableFile() { close(); }
    HANDLE get() const { return h_; }
    void close()
    {
        if (h_ != nullptr && h_ != INVALID_HANDLE_VALUE) ::CloseHandle(h_);
        h_ = INVALID_HANDLE_VALUE;
    }

private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
};

inline HANDLE openStableReadHandle(const std::filesystem::path& path)
{
    // FILE_SHARE_READ only: concurrent writers/deleters/renamers are denied
    // for as long as this handle is open. Readers are still allowed.
    HANDLE h = ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("w62 stream load: cannot open field file '" + path.string() +
                                 "' gle=" + std::to_string(::GetLastError()));
    }
    return h;
}

inline std::uint64_t fileSizeOfHandle(HANDLE h)
{
    LARGE_INTEGER li{};
    if (!::GetFileSizeEx(h, &li)) {
        throw std::runtime_error("w62 stream load: GetFileSizeEx gle=" +
                                 std::to_string(::GetLastError()));
    }
    return static_cast<std::uint64_t>(li.QuadPart);
}

inline void seekBegin(HANDLE h)
{
    LARGE_INTEGER zero{};
    if (!::SetFilePointerEx(h, zero, nullptr, FILE_BEGIN)) {
        throw std::runtime_error("w62 stream load: seek-to-begin gle=" +
                                 std::to_string(::GetLastError()));
    }
}

// Reads up to `want` bytes; returns bytes read (short only at EOF).
inline std::size_t readUpTo(HANDLE h, void* dst, std::size_t want)
{
    std::size_t gotTotal = 0;
    while (gotTotal < want) {
        const DWORD chunk = static_cast<DWORD>(want - gotTotal);
        DWORD got = 0;
        if (!::ReadFile(h, static_cast<char*>(dst) + gotTotal, chunk, &got, nullptr)) {
            throw std::runtime_error("w62 stream load: ReadFile gle=" +
                                     std::to_string(::GetLastError()));
        }
        if (got == 0) break;
        gotTotal += got;
    }
    return gotTotal;
}

inline std::string streamingSha256Hex(HANDLE h, std::uint64_t& totalOut)
{
    seekBegin(h);
    w59::Sha256 hasher;
    std::vector<std::uint8_t> buf(kChunkBytes);
    std::uint64_t total = 0;
    for (;;) {
        DWORD got = 0;
        if (!::ReadFile(h, buf.data(), static_cast<DWORD>(buf.size()), &got, nullptr)) {
            throw std::runtime_error("w62 stream load: ReadFile (sha pass) gle=" +
                                     std::to_string(::GetLastError()));
        }
        if (got == 0) break;
        hasher.update(buf.data(), got);
        total += got;
    }
    totalOut = total;
    return w59::Sha256::hexOf(hasher.finish());
}

// Advisory header peek (fixed 36-byte stack buffer; allocates nothing).
inline bool peekHeader(HANDLE h, std::uint64_t fileSize, HeaderInfo& out, std::string& err)
{
    out = HeaderInfo{};
    out.fileSize = fileSize;
    err.clear();
    if (fileSize < kHeaderBytes) {
        err = "short field (no complete header)";
        return false;
    }
    seekBegin(h);
    std::uint8_t hdr[kHeaderBytes] = {};
    const std::size_t got = readUpTo(h, hdr, static_cast<std::size_t>(kHeaderBytes));
    if (got < kHeaderBytes) {
        err = "short field (header truncated)";
        return false;
    }
    return parseHeaderBytes(hdr, fileSize, out, err);
}

// Advisory load preflight demand (no allocation; never throws).
// Valid+consistent header -> checked decoded demand (decoded + chunk).
// Overflowed sizes -> saturating max (preflight refuses under any cap).
// Other unreadable/invalid headers -> file size, matching the W59
// fallback (the verified decode then refuses with a load exception).
inline std::uint64_t loadDemandLowerBoundBytes(const std::filesystem::path& path)
{
    const std::uint64_t satMax = std::numeric_limits<std::uint64_t>::max();
    try {
        StableFile f;
        f.close(); // ensure INVALID sentinel state is replaced below
        HANDLE h = openStableReadHandle(path);
        // Adopt without a double-close: wrap manually.
        struct Adopt {
            HANDLE h;
            ~Adopt() { if (h && h != INVALID_HANDLE_VALUE) ::CloseHandle(h); }
        } adopt{h};
        (void)f;
        const std::uint64_t fileSize = fileSizeOfHandle(h);
        HeaderInfo hi;
        std::string err;
        const bool ok = peekHeader(h, fileSize, hi, err);
        if (hi.overflow) return satMax;
        if (ok) return decodedDemandBytes(hi);
        return fileSize;
    } catch (...) {
        std::error_code ec;
        const std::uint64_t fs = std::filesystem::file_size(path, ec);
        return ec ? 0 : fs;
    }
}

// ---- Buffered streaming reader (pass-2 rehash + FNV) ----------------------------

class BufferedReader {
public:
    BufferedReader(HANDLE h, std::uint64_t fileSize)
        : h_(h), fileSize_(fileSize), payloadEnd_(fileSize >= kTrailerBytes ? fileSize - kTrailerBytes : 0),
          buf_(new std::uint8_t[kChunkBytes])
    {
        seekBegin(h_);
    }

    void readExact(void* dst, std::size_t n)
    {
        auto* d = static_cast<std::uint8_t*>(dst);
        std::size_t left = n;
        while (left > 0) {
            if (bufPos_ >= bufLen_ && !refill()) {
                throw std::runtime_error("w62 stream load: truncated field (unexpected EOF)");
            }
            const std::size_t take = left < (bufLen_ - bufPos_) ? left : (bufLen_ - bufPos_);
            std::memcpy(d, buf_.get() + bufPos_, take);
            bufPos_ += take;
            d += take;
            left -= take;
            logical_ += take;
        }
    }

    template <class T>
    T readPod()
    {
        T value{};
        readExact(&value, sizeof(T));
        return value;
    }

    std::uint64_t fnv() const { return fnv_; }
    std::uint64_t logicalConsumed() const { return logical_; }

    // Drains any unread file bytes into the pass-2 hash, then finalizes.
    // Must be called exactly once.
    std::string finishPass2Sha256()
    {
        while (refill()) {
        }
        return w59::Sha256::hexOf(sha2_.finish());
    }

private:
    bool refill()
    {
        if (nextOffset_ >= fileSize_) {
            bufLen_ = 0;
            bufPos_ = 0;
            return false;
        }
        std::uint64_t remain = fileSize_ - nextOffset_;
        DWORD want = remain > kChunkBytes ? static_cast<DWORD>(kChunkBytes) : static_cast<DWORD>(remain);
        DWORD got = 0;
        if (!::ReadFile(h_, buf_.get(), want, &got, nullptr)) {
            throw std::runtime_error("w62 stream load: ReadFile (decode) gle=" +
                                     std::to_string(::GetLastError()));
        }
        if (got == 0) return false;
        sha2_.update(buf_.get(), got);
        const std::uint64_t chunkBegin = nextOffset_;
        const std::uint64_t chunkEnd = chunkBegin + got;
        const std::uint64_t lo = chunkBegin > kHeaderBytes ? chunkBegin : kHeaderBytes;
        const std::uint64_t hi = chunkEnd < payloadEnd_ ? chunkEnd : payloadEnd_;
        for (std::uint64_t at = lo; at < hi; ++at) {
            fnv_ ^= buf_[static_cast<std::size_t>(at - chunkBegin)];
            fnv_ *= kFnvPrime;
        }
        nextOffset_ = chunkEnd;
        bufLen_ = got;
        bufPos_ = 0;
        return true;
    }

    HANDLE h_;
    std::uint64_t fileSize_;
    std::uint64_t payloadEnd_;
    std::unique_ptr<std::uint8_t[]> buf_;
    std::size_t bufLen_ = 0;
    std::size_t bufPos_ = 0;
    std::uint64_t nextOffset_ = 0;
    std::uint64_t logical_ = 0;
    w59::Sha256 sha2_;
    std::uint64_t fnv_ = kFnvOffsetBasis;
};

// Streaming decode over an already SHA-verified handle. Rewinds the same
// handle. Validates header/sizes before allocating; assigns `out` only
// after FNV + pass-2 rehash + exact-consumption checks all pass.
inline void decodeStreaming(HANDLE h, const std::string& expectedShaHex, arcmesh::FusionResult& out,
                            StreamStats& stats)
{
    const std::uint64_t fileSize = fileSizeOfHandle(h);
    BufferedReader reader(h, fileSize);

    char magic[4] = {};
    reader.readExact(magic, 4);
    if (std::memcmp(magic, "AMTS", 4) != 0) throw std::runtime_error("w62 stream load: bad field magic");
    const std::uint32_t version = reader.readPod<std::uint32_t>();
    if (version != 1) throw std::runtime_error("w62 stream load: bad field version");

    HeaderInfo hi;
    hi.fileSize = fileSize;
    hi.magicVersionOk = true;
    hi.voxelSize = reader.readPod<double>();
    hi.blockSize = reader.readPod<std::uint32_t>();
    hi.truncation = reader.readPod<double>();
    hi.blockCount = reader.readPod<std::uint64_t>();

    std::string err;
    if (!validateHeaderScalars(hi, err)) {
        throw std::runtime_error("w62 stream load: " + err);
    }
    if (hi.blockCount > std::numeric_limits<std::size_t>::max() ||
        hi.voxelsPerBlock > std::numeric_limits<std::size_t>::max()) {
        throw std::runtime_error("w62 stream load: field counts exceed addressable size");
    }

    stats.fileBytes = fileSize;
    stats.blockCount = hi.blockCount;
    stats.voxelsPerBlock = hi.voxelsPerBlock;
    stats.decodedDemandBytes = decodedDemandBytes(hi);

    arcmesh::FusionResult tmp;
    tmp.voxelSize = hi.voxelSize;
    tmp.blockSize = hi.blockSize;
    tmp.truncation = hi.truncation;
    tmp.blocks.resize(static_cast<std::size_t>(hi.blockCount));
    for (auto& block : tmp.blocks) {
        block.key.x = reader.readPod<std::int64_t>();
        block.key.y = reader.readPod<std::int64_t>();
        block.key.z = reader.readPod<std::int64_t>();
        block.voxels.resize(static_cast<std::size_t>(hi.voxelsPerBlock));
        if (hi.voxelsPerBlock > 0) {
            reader.readExact(block.voxels.data(),
                             static_cast<std::size_t>(hi.voxelsPerBlock * sizeof(arcmesh::FusionVoxel)));
        }
    }

    const std::uint64_t trailer = reader.readPod<std::uint64_t>();
    stats.fnvTrailer = trailer;
    stats.fnvComputed = reader.fnv();
    stats.fnvOk = (stats.fnvComputed == trailer);
    if (!stats.fnvOk) {
        throw std::runtime_error("w62 stream load: field checksum mismatch (FNV-1a over payload)");
    }
    if (reader.logicalConsumed() != fileSize) {
        throw std::runtime_error("w62 stream load: trailing/short bytes (consumed " +
                                 std::to_string(reader.logicalConsumed()) + " of " +
                                 std::to_string(fileSize) + ")");
    }
    const std::string pass2 = reader.finishPass2Sha256();
    stats.shaPass2Hex = pass2;
    if (pass2 != expectedShaHex) {
        throw HashMismatchError("w62 stream load: decode-pass rehash mismatch (expected " +
                                    expectedShaHex + ", got " + pass2 + ")",
                                pass2);
    }
    out = std::move(tmp);
}

// Full verified streaming load: stable handle -> SHA pass 1 (before any
// decode) -> optional hold -> rewind same handle -> streaming decode
// with pass-2 rehash + FNV verification before use.
inline void loadFieldFile(const std::filesystem::path& path, const std::string& expectedShaHex,
                          arcmesh::FusionResult& out, StreamStats& stats,
                          const std::function<void()>& holdCallback = {})
{
    stats = StreamStats{};
    StableFile file;
    HANDLE h = openStableReadHandle(path);
    file.close(); // placeholder no-op (INVALID); real close via Adopt below
    struct Adopt {
        HANDLE h;
        ~Adopt() { if (h && h != INVALID_HANDLE_VALUE) ::CloseHandle(h); }
    } adopt{h};

    const std::uint64_t fileSize = fileSizeOfHandle(h);
    stats.fileBytes = fileSize;

    std::uint64_t total = 0;
    const std::string sha1 = streamingSha256Hex(h, total);
    stats.shaPass1Hex = sha1;
    if (total != fileSize) {
        throw std::runtime_error("w62 stream load: short read during SHA pass");
    }
    if (sha1 != expectedShaHex) {
        throw HashMismatchError("field SHA-256 mismatch (expected " + expectedShaHex + ", got " + sha1 +
                                    "); refusing before decode",
                                sha1);
    }
    if (holdCallback) holdCallback();
    decodeStreaming(h, expectedShaHex, out, stats);
}

} // namespace w62stream
