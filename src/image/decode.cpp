#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
#include <bcrypt.h>
#include <objbase.h>
#include <wincodec.h>
#include <wrl/client.h>

#include "image/color.h"
#include "image/decode.h"
#include "image/orientation.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

using Microsoft::WRL::ComPtr;

[[noreturn]] void failHr(const char* operation, HRESULT result)
{
    std::ostringstream text;
    text << operation << " failed (HRESULT 0x" << std::hex << std::uppercase
         << std::setw(8) << std::setfill('0') << static_cast<std::uint32_t>(result) << ')';
    throw std::runtime_error(text.str());
}

void checkHr(HRESULT result, const char* operation)
{
    if (FAILED(result)) {
        failHr(operation, result);
    }
}

class ComScope {
public:
    ComScope()
    {
        const auto result = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (result == RPC_E_CHANGED_MODE) {
            return; // Another apartment already initialized this thread.
        }
        if (FAILED(result)) {
            failHr("CoInitializeEx", result);
        }
        owned_ = true;
    }

    ~ComScope()
    {
        if (owned_) {
            CoUninitialize();
        }
    }

    ComScope(const ComScope&) = delete;
    ComScope& operator=(const ComScope&) = delete;

private:
    bool owned_ = false;
};

class PropVariant {
public:
    PropVariant() { PropVariantInit(&value_); }
    ~PropVariant() { PropVariantClear(&value_); }
    PropVariant(const PropVariant&) = delete;
    PropVariant& operator=(const PropVariant&) = delete;

    [[nodiscard]] PROPVARIANT& get() { return value_; }

private:
    PROPVARIANT value_{};
};

ComPtr<IWICImagingFactory> createFactory()
{
    ComPtr<IWICImagingFactory> factory;
    checkHr(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                             IID_PPV_ARGS(factory.GetAddressOf())),
            "CoCreateInstance(WIC)");
    return factory;
}

std::vector<std::uint8_t> readFile(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("Cannot open image: " + path.string());
    }
    const auto end = file.tellg();
    if (end <= 0) {
        throw std::runtime_error("Image is empty: " + path.string());
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end));
    file.seekg(0, std::ios::beg);
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!file) {
        throw std::runtime_error("Cannot read image: " + path.string());
    }
    return bytes;
}

std::string hexDigest(const std::array<std::uint8_t, 32>& digest)
{
    static constexpr char digits[] = "0123456789abcdef";
    std::string text;
    text.reserve(64);
    for (const auto byte : digest) {
        text.push_back(digits[byte >> 4]);
        text.push_back(digits[byte & 0x0f]);
    }
    return text;
}

std::uint16_t readBig16(std::span<const std::uint8_t> bytes, std::size_t offset)
{
    return static_cast<std::uint16_t>((bytes[offset] << 8) | bytes[offset + 1]);
}

std::uint32_t readBig32(std::span<const std::uint8_t> bytes, std::size_t offset)
{
    return (static_cast<std::uint32_t>(bytes[offset]) << 24) |
           (static_cast<std::uint32_t>(bytes[offset + 1]) << 16) |
           (static_cast<std::uint32_t>(bytes[offset + 2]) << 8) | bytes[offset + 3];
}

std::uint16_t readTiff16(std::span<const std::uint8_t> bytes, std::size_t offset, bool little)
{
    return little ? static_cast<std::uint16_t>(bytes[offset] | (bytes[offset + 1] << 8))
                  : readBig16(bytes, offset);
}

std::uint32_t readTiff32(std::span<const std::uint8_t> bytes, std::size_t offset, bool little)
{
    return little ? (static_cast<std::uint32_t>(bytes[offset]) |
                     (static_cast<std::uint32_t>(bytes[offset + 1]) << 8) |
                     (static_cast<std::uint32_t>(bytes[offset + 2]) << 16) |
                     (static_cast<std::uint32_t>(bytes[offset + 3]) << 24))
                  : readBig32(bytes, offset);
}

std::optional<bool> tiffLittleEndian(std::span<const std::uint8_t> bytes)
{
    if (bytes.size() < 8) {
        return std::nullopt;
    }
    if (bytes[0] == 'I' && bytes[1] == 'I') {
        if (readTiff16(bytes, 2, true) == 42) {
            return true;
        }
    } else if (bytes[0] == 'M' && bytes[1] == 'M') {
        if (readTiff16(bytes, 2, false) == 42) {
            return false;
        }
    }
    return std::nullopt;
}

std::optional<std::uint16_t> tiffOrientation(std::span<const std::uint8_t> bytes)
{
    const auto little = tiffLittleEndian(bytes);
    if (!little) {
        return std::nullopt;
    }
    const auto directory = readTiff32(bytes, 4, *little);
    if (directory > bytes.size() - 2) {
        return std::nullopt;
    }
    const auto count = readTiff16(bytes, directory, *little);
    for (std::uint16_t index = 0; index < count; ++index) {
        const auto entry = static_cast<std::size_t>(directory) + 2 +
                           static_cast<std::size_t>(index) * 12;
        if (entry + 12 > bytes.size()) {
            return std::nullopt;
        }
        const auto tag = readTiff16(bytes, entry, *little);
        const auto type = readTiff16(bytes, entry + 2, *little);
        const auto number = readTiff32(bytes, entry + 4, *little);
        if (tag == 274 && type == 3 && number >= 1) {
            const auto value = readTiff16(bytes, entry + 8, *little);
            if (value >= 1 && value <= 8) {
                return value;
            }
        }
    }
    return std::nullopt;
}

bool tiffHasTag(std::span<const std::uint8_t> bytes, std::uint16_t wanted)
{
    const auto little = tiffLittleEndian(bytes);
    if (!little) {
        return false;
    }
    const auto directory = readTiff32(bytes, 4, *little);
    if (directory > bytes.size() - 2) {
        return false;
    }
    const auto count = readTiff16(bytes, directory, *little);
    for (std::uint16_t index = 0; index < count; ++index) {
        const auto entry = static_cast<std::size_t>(directory) + 2 +
                           static_cast<std::size_t>(index) * 12;
        if (entry + 12 > bytes.size()) {
            return false;
        }
        if (readTiff16(bytes, entry, *little) == wanted) {
            return true;
        }
    }
    return false;
}

bool isPng(std::span<const std::uint8_t> bytes)
{
    static constexpr std::array<std::uint8_t, 8> signature{137, 80, 78, 71, 13, 10, 26, 10};
    return bytes.size() >= signature.size() &&
           std::equal(signature.begin(), signature.end(), bytes.begin());
}

bool isJpeg(std::span<const std::uint8_t> bytes)
{
    return bytes.size() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8;
}

std::optional<std::uint16_t> pngOrientation(std::span<const std::uint8_t> bytes)
{
    if (!isPng(bytes)) {
        return std::nullopt;
    }
    std::size_t position = 8;
    while (position + 12 <= bytes.size()) {
        const auto length = readBig32(bytes, position);
        if (length > bytes.size() - position - 12) {
            return std::nullopt;
        }
        const auto* type = bytes.data() + position + 4;
        if (std::memcmp(type, "eXIf", 4) == 0) {
            return tiffOrientation(bytes.subspan(position + 8, length));
        }
        position += 12 + length;
    }
    return std::nullopt;
}

std::optional<std::uint16_t> jpegOrientation(std::span<const std::uint8_t> bytes)
{
    if (!isJpeg(bytes)) {
        return std::nullopt;
    }
    std::size_t position = 2;
    while (position + 1 < bytes.size()) {
        if (bytes[position] != 0xFF) {
            ++position;
            continue;
        }
        while (position < bytes.size() && bytes[position] == 0xFF) {
            ++position;
        }
        if (position >= bytes.size()) {
            break;
        }
        const auto marker = bytes[position++];
        if (marker == 0xD9 || marker == 0xDA) {
            break;
        }
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
            continue;
        }
        if (position + 2 > bytes.size()) {
            break;
        }
        const auto length = readBig16(bytes, position);
        if (length < 2 || position + length > bytes.size()) {
            break;
        }
        const auto payload = bytes.subspan(position + 2, length - 2);
        if (marker == 0xE1 && payload.size() >= 6 &&
            std::memcmp(payload.data(), "Exif\0\0", 6) == 0) {
            if (const auto orientation = tiffOrientation(payload.subspan(6))) {
                return orientation;
            }
        }
        position += length;
    }
    return std::nullopt;
}

std::optional<std::uint16_t> rawOrientation(std::span<const std::uint8_t> bytes)
{
    if (isPng(bytes)) {
        return pngOrientation(bytes);
    }
    if (isJpeg(bytes)) {
        return jpegOrientation(bytes);
    }
    return tiffOrientation(bytes);
}

bool hasIccProfile(std::span<const std::uint8_t> bytes)
{
    if (isPng(bytes)) {
        std::size_t position = 8;
        while (position + 12 <= bytes.size()) {
            const auto length = readBig32(bytes, position);
            if (length > bytes.size() - position - 12) {
                return false;
            }
            if (std::memcmp(bytes.data() + position + 4, "iCCP", 4) == 0) {
                return true;
            }
            position += 12 + length;
        }
        return false;
    }
    if (isJpeg(bytes)) {
        std::size_t position = 2;
        while (position + 1 < bytes.size()) {
            if (bytes[position] != 0xFF) {
                ++position;
                continue;
            }
            while (position < bytes.size() && bytes[position] == 0xFF) {
                ++position;
            }
            if (position >= bytes.size()) {
                return false;
            }
            const auto marker = bytes[position++];
            if (marker == 0xD9 || marker == 0xDA) {
                return false;
            }
            if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
                continue;
            }
            if (position + 2 > bytes.size()) {
                return false;
            }
            const auto length = readBig16(bytes, position);
            if (length < 2 || position + length > bytes.size()) {
                return false;
            }
            if (marker == 0xE2 && length >= 2 + 12 &&
                std::memcmp(bytes.data() + position + 2, "ICC_PROFILE\0", 12) == 0) {
                return true;
            }
            position += length;
        }
        return false;
    }
    return tiffHasTag(bytes, 34675);
}

// ---------------------------------------------------------------------------------------
// Strict container validation.
//
// WIC's PNG and JPEG decoders tolerate truncated files: missing IDAT data
// and missing scan rows are filled, CopyPixels succeeds, and downstream
// stages publish a GLB built partly from invented pixels. That is exactly
// the failure a 1,000-byte truncation of a capture PNG produced in the
// shipped workflow. So the container must prove its own completeness
// before WIC sees it: every PNG chunk length and CRC, a terminating IEND,
// and a zlib stream that inflates to exactly the byte count the IHDR
// geometry implies (Adler-32 verified, final block reached, stream ending
// flush with the last IDAT byte); for JPEG, a marker walk whose entropy
// scans terminate at the next marker and end in EOI. Errors name the file
// and the structural defect so the fix (re-copy/re-export the image) is
// actionable.

[[noreturn]] void failContainer(const std::filesystem::path& path, const std::string& problem)
{
    throw std::runtime_error("Invalid image " + path.generic_string() + ": " + problem +
                             "; re-copy or re-export the image file complete, then run again");
}

std::uint32_t pngChunkCrc(std::span<const std::uint8_t> bytes)
{
    std::uint32_t crc = 0xFFFFFFFFu;
    for (const std::uint8_t byte : bytes) {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 1u) != 0 ? (crc >> 1) ^ 0xEDB88320u : crc >> 1;
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

std::string chunkName(std::span<const std::uint8_t> type)
{
    std::string name;
    for (const std::uint8_t byte : type) {
        name.push_back(byte >= 32 && byte < 127 ? static_cast<char>(byte) : '?');
    }
    return name;
}

// Bit reader and canonical-Huffman decoder for the IDAT zlib stream. The
// output is materialised because LZ77 distance copies read it back; the
// caller has already bounded its exact size from the IHDR geometry.
class InflateReader {
public:
    explicit InflateReader(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}

    [[nodiscard]] std::size_t bytePosition() const { return bitPosition_ / 8; }
    [[nodiscard]] bool atEnd() const { return bitPosition_ >= bytes_.size() * 8; }

    void alignToByte() { bitPosition_ = (bitPosition_ + 7) / 8 * 8; }

    [[nodiscard]] std::uint32_t bits(std::uint32_t count)
    {
        std::uint32_t value = 0;
        for (std::uint32_t index = 0; index < count; ++index) {
            value |= bit() << index;
        }
        return value;
    }

    [[nodiscard]] std::uint8_t byteAt(std::size_t index) const { return bytes_[index]; }
    [[nodiscard]] std::size_t size() const { return bytes_.size(); }

private:
    [[nodiscard]] std::uint32_t bit()
    {
        if (atEnd()) {
            overflow_ = true;
            return 0;
        }
        const std::uint32_t value =
            static_cast<std::uint32_t>((bytes_[bitPosition_ / 8] >> (bitPosition_ % 8)) & 1u);
        ++bitPosition_;
        return value;
    }

public:
    bool overflow() const { return overflow_; }

private:
    std::span<const std::uint8_t> bytes_;
    std::size_t bitPosition_ = 0;
    bool overflow_ = false;
};

struct HuffmanCode {
    std::array<std::uint16_t, 16> counts{};
    std::vector<std::uint16_t> symbols;
};

bool buildHuffman(const std::vector<std::uint8_t>& lengths, HuffmanCode& code)
{
    code.counts.fill(0);
    std::size_t total = 0;
    for (const std::uint8_t length : lengths) {
        if (length > 15) {
            return false;
        }
        code.counts[length] = static_cast<std::uint16_t>(code.counts[length] + 1);
        if (length != 0) {
            ++total;
        }
    }
    code.counts[0] = 0;
    // Over-subscription check (the Kraft sum must never go negative).
    std::int32_t left = 1;
    for (std::size_t length = 1; length <= 15; ++length) {
        left <<= 1;
        left -= code.counts[length];
        if (left < 0) {
            return false;
        }
    }
    std::array<std::uint16_t, 16> offsets{};
    for (std::size_t length = 1; length < 15; ++length) {
        offsets[length + 1] = static_cast<std::uint16_t>(offsets[length] + code.counts[length]);
    }
    code.symbols.assign(total, 0);
    for (std::size_t symbol = 0; symbol < lengths.size(); ++symbol) {
        if (lengths[symbol] != 0) {
            code.symbols[offsets[lengths[symbol]]++] = static_cast<std::uint16_t>(symbol);
        }
    }
    return true;
}

std::int32_t decodeSymbol(InflateReader& reader, const HuffmanCode& code)
{
    std::int32_t value = 0;
    std::int32_t first = 0;
    std::size_t index = 0;
    for (std::size_t length = 1; length <= 15; ++length) {
        value |= static_cast<std::int32_t>(reader.bits(1));
        const std::int32_t count = code.counts[length];
        if (value - first < count) {
            return code.symbols[index + static_cast<std::size_t>(value - first)];
        }
        index += static_cast<std::size_t>(count);
        first = (first + count) << 1;
        value <<= 1;
    }
    return -1;
}

void inflateZlibStrict(std::span<const std::uint8_t> stream, std::uint64_t expectedBytes,
                       const std::filesystem::path& path)
{
    const auto fail = [&](const std::string& problem) -> void {
        failContainer(path, "PNG IDAT zlib stream: " + problem);
    };
    if (stream.size() < 2 + 4) {
        fail("the stream is shorter than a zlib header and Adler-32 trailer");
    }
    const std::uint8_t cmf = stream[0];
    const std::uint8_t flg = stream[1];
    if ((cmf & 0x0Fu) != 8 || (cmf >> 4) > 7) {
        fail("the zlib header method/window is not deflate");
    }
    if ((static_cast<std::uint32_t>(cmf) * 256 + flg) % 31 != 0) {
        fail("the zlib header check bits do not match");
    }
    if ((flg & 0x20u) != 0) {
        fail("the zlib stream needs a preset dictionary, which PNG does not use");
    }

    InflateReader reader(stream);
    (void)reader.bits(16); // header consumed above

    std::vector<std::uint8_t> out;
    out.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(expectedBytes, 1u << 26)));
    std::uint64_t adlerA = 1;
    std::uint64_t adlerB = 0;
    std::uint64_t sinceMod = 0;
    const auto emit = [&](std::uint8_t byte) {
        out.push_back(byte);
        adlerA += byte;
        adlerB += adlerA;
        if (++sinceMod == 5552) {
            adlerA %= 65521;
            adlerB %= 65521;
            sinceMod = 0;
        }
        if (out.size() > expectedBytes) {
            fail("the stream decompresses to more bytes than the IHDR geometry implies (" +
                 std::to_string(expectedBytes) + ")");
        }
    };
    const auto overflowed = [&]() { return reader.overflow(); };

    static constexpr std::uint16_t kLengthBase[] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static constexpr std::uint8_t kLengthExtra[] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1,
                                                    2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static constexpr std::uint16_t kDistanceBase[] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static constexpr std::uint8_t kDistanceExtra[] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
                                                      7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

    bool finalBlock = false;
    while (!finalBlock) {
        finalBlock = (reader.bits(1) & 1u) != 0;
        const std::uint32_t type = reader.bits(2);
        if (overflowed()) {
            fail("the stream ends inside a block header");
        }
        if (type == 0) {
            reader.alignToByte();
            const std::size_t at = reader.bytePosition();
            if (at + 4 > reader.size()) {
                fail("a stored block runs past the end of the stream");
            }
            const std::uint32_t length =
                static_cast<std::uint32_t>(reader.byteAt(at)) |
                (static_cast<std::uint32_t>(reader.byteAt(at + 1)) << 8);
            const std::uint32_t inverse =
                static_cast<std::uint32_t>(reader.byteAt(at + 2)) |
                (static_cast<std::uint32_t>(reader.byteAt(at + 3)) << 8);
            if ((length ^ inverse) != 0xFFFFu) {
                fail("a stored block length does not match its complement");
            }
            if (at + 4 + length > reader.size()) {
                fail("a stored block declares " + std::to_string(length) +
                     " bytes but the stream ends early");
            }
            for (std::uint32_t index = 0; index < length; ++index) {
                emit(reader.byteAt(at + 4 + index));
            }
            // Advance the bit reader past the stored bytes.
            const std::size_t consumed = (at + 4 + length) * 8;
            while (reader.bytePosition() * 8 < consumed) {
                (void)reader.bits(8);
            }
            continue;
        }
        if (type == 3) {
            fail("the block type is reserved");
        }
        HuffmanCode literalCode;
        HuffmanCode distanceCode;
        if (type == 1) {
            std::vector<std::uint8_t> literalLengths(288);
            for (std::size_t symbol = 0; symbol < 288; ++symbol) {
                literalLengths[symbol] = static_cast<std::uint8_t>(
                    symbol < 144 ? 8 : symbol < 256 ? 9 : symbol < 280 ? 7 : 8);
            }
            if (!buildHuffman(literalLengths, literalCode) ||
                !buildHuffman(std::vector<std::uint8_t>(32, 5), distanceCode)) {
                fail("the fixed Huffman codes are oversubscribed");
            }
        } else {
            const std::uint32_t literalCount = reader.bits(5) + 257;
            const std::uint32_t distanceCount = reader.bits(5) + 1;
            const std::uint32_t codeLengthCount = reader.bits(4) + 4;
            static constexpr std::size_t kOrder[] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
            std::vector<std::uint8_t> codeLengths(19, 0);
            for (std::uint32_t index = 0; index < codeLengthCount; ++index) {
                codeLengths[kOrder[index]] = static_cast<std::uint8_t>(reader.bits(3));
            }
            HuffmanCode codeLengthCode;
            if (!buildHuffman(codeLengths, codeLengthCode)) {
                fail("the dynamic Huffman code lengths are oversubscribed");
            }
            std::vector<std::uint8_t> lengths(literalCount + distanceCount, 0);
            std::size_t filled = 0;
            while (filled < lengths.size()) {
                const std::int32_t symbol = decodeSymbol(reader, codeLengthCode);
                if (overflowed() || symbol < 0) {
                    fail("the dynamic Huffman code lengths run past the end of the stream");
                }
                if (symbol < 16) {
                    lengths[filled++] = static_cast<std::uint8_t>(symbol);
                } else if (symbol == 16) {
                    if (filled == 0) {
                        fail("a repeat code has no previous length to copy");
                    }
                    const std::uint8_t previous = lengths[filled - 1];
                    const std::size_t repeat = 3 + reader.bits(2);
                    if (filled + repeat > lengths.size()) {
                        fail("a length repeat overruns the code length table");
                    }
                    for (std::size_t index = 0; index < repeat; ++index) {
                        lengths[filled++] = previous;
                    }
                } else {
                    const std::size_t repeat = static_cast<std::size_t>(
                        symbol == 17 ? 3 + reader.bits(3) : 11 + reader.bits(7));
                    if (filled + repeat > lengths.size()) {
                        fail("a zero-length repeat overruns the code length table");
                    }
                    filled += repeat; // lengths are zero-initialised
                }
            }
            if (lengths[256] == 0) {
                fail("the literal/length code has no end-of-block code");
            }
            if (!buildHuffman(std::vector<std::uint8_t>(lengths.begin(),
                                                        lengths.begin() + literalCount),
                              literalCode) ||
                !buildHuffman(std::vector<std::uint8_t>(lengths.begin() + literalCount,
                                                        lengths.end()),
                              distanceCode)) {
                fail("the dynamic Huffman codes are oversubscribed");
            }
        }
        for (;;) {
            const std::int32_t symbol = decodeSymbol(reader, literalCode);
            if (overflowed() || symbol < 0) {
                fail("the compressed data runs past the end of the stream (no end-of-block code)");
            }
            if (symbol < 256) {
                emit(static_cast<std::uint8_t>(symbol));
            } else if (symbol == 256) {
                break;
            } else {
                const std::size_t slot = static_cast<std::size_t>(symbol - 257);
                if (slot >= 29) {
                    fail("a length symbol is out of range");
                }
                const std::uint32_t length =
                    kLengthBase[slot] + reader.bits(kLengthExtra[slot]);
                const std::int32_t distanceSymbol = decodeSymbol(reader, distanceCode);
                if (overflowed() || distanceSymbol < 0 || distanceSymbol >= 30) {
                    fail("a distance symbol is out of range or the stream ends early");
                }
                const std::uint32_t distance = kDistanceBase[distanceSymbol] +
                                               reader.bits(kDistanceExtra[distanceSymbol]);
                if (distance > out.size()) {
                    fail("a distance copy reaches before the start of the output");
                }
                for (std::uint32_t index = 0; index < length; ++index) {
                    emit(out[out.size() - distance]);
                }
            }
        }
    }

    reader.alignToByte();
    const std::size_t at = reader.bytePosition();
    if (at + 4 > reader.size()) {
        fail("the stream ends before its Adler-32 trailer");
    }
    if (at + 4 != reader.size()) {
        fail("the zlib stream has " + std::to_string(reader.size() - at - 4) +
             " trailing bytes after its Adler-32 trailer");
    }
    const std::uint32_t storedAdler = (static_cast<std::uint32_t>(reader.byteAt(at)) << 24) |
                                      (static_cast<std::uint32_t>(reader.byteAt(at + 1)) << 16) |
                                      (static_cast<std::uint32_t>(reader.byteAt(at + 2)) << 8) |
                                      reader.byteAt(at + 3);
    const std::uint32_t computedAdler =
        static_cast<std::uint32_t>(((adlerB % 65521) << 16) | (adlerA % 65521));
    if (storedAdler != computedAdler) {
        fail("the Adler-32 checksum does not match the decompressed data");
    }
    if (out.size() != expectedBytes) {
        fail("the stream decompresses to " + std::to_string(out.size()) +
             " bytes but the IHDR geometry implies " + std::to_string(expectedBytes));
    }
}

std::uint64_t pngExpectedDecompressedBytes(std::uint32_t width, std::uint32_t height,
                                           std::uint32_t bitsPerPixel, std::uint32_t interlace,
                                           const std::filesystem::path& path)
{
    constexpr std::uint64_t kCap = 1ull << 32; // 4 GiB of raw scanlines is beyond any capture
    const auto multiplyCapped = [&](std::uint64_t a, std::uint64_t b) {
        if (a != 0 && b > kCap / a) {
            failContainer(path, "the IHDR dimensions imply an implausible decompressed size");
        }
        return a * b;
    };
    const auto rowBytes = [&](std::uint64_t pixels) {
        return (multiplyCapped(pixels, bitsPerPixel) + 7) / 8;
    };
    std::uint64_t total = 0;
    const auto addPass = [&](std::uint64_t passWidth, std::uint64_t passHeight) {
        if (passWidth == 0 || passHeight == 0) {
            return;
        }
        const std::uint64_t pass = multiplyCapped(passHeight, 1 + rowBytes(passWidth));
        if (pass > kCap || total > kCap - pass) {
            failContainer(path, "the IHDR dimensions imply an implausible decompressed size");
        }
        total += pass;
    };
    if (interlace == 0) {
        addPass(width, height);
    } else {
        static constexpr std::uint32_t kOriginX[] = {0, 4, 0, 2, 0, 1, 0};
        static constexpr std::uint32_t kOriginY[] = {0, 0, 4, 0, 2, 0, 1};
        static constexpr std::uint32_t kStepX[] = {8, 8, 4, 4, 2, 2, 1};
        static constexpr std::uint32_t kStepY[] = {8, 8, 8, 4, 4, 2, 2};
        for (std::size_t pass = 0; pass < 7; ++pass) {
            const std::uint64_t passWidth = width > kOriginX[pass]
                                                ? (width - kOriginX[pass] + kStepX[pass] - 1) / kStepX[pass]
                                                : 0;
            const std::uint64_t passHeight = height > kOriginY[pass]
                                                 ? (height - kOriginY[pass] + kStepY[pass] - 1) / kStepY[pass]
                                                 : 0;
            addPass(passWidth, passHeight);
        }
    }
    return total;
}

void validatePngContainer(std::span<const std::uint8_t> bytes, const std::filesystem::path& path)
{
    bool seenIhdr = false;
    bool seenIdat = false;
    bool seenIend = false;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t bitsPerPixel = 0;
    std::uint32_t interlace = 0;
    std::vector<std::uint8_t> idat;
    std::size_t position = 8;
    bool first = true;
    while (position < bytes.size() && !seenIend) {
        if (bytes.size() - position < 12) {
            failContainer(path, "the file ends inside a chunk header (" +
                                    std::to_string(bytes.size() - position) +
                                    " bytes left, 12 needed for length, type and CRC)");
        }
        const std::uint32_t length = readBig32(bytes, position);
        const auto type = bytes.subspan(position + 4, 4);
        const std::string name = chunkName(type);
        if (length > bytes.size() - position - 12) {
            failContainer(path, "chunk '" + name + "' declares " + std::to_string(length) +
                                    " data bytes but only " +
                                    std::to_string(bytes.size() - position - 12) +
                                    " remain in the file (truncated PNG)");
        }
        const std::uint32_t storedCrc = readBig32(bytes, position + 8 + length);
        const std::uint32_t computedCrc = pngChunkCrc(bytes.subspan(position + 4, 4 + length));
        if (storedCrc != computedCrc) {
            failContainer(path, "chunk '" + name +
                                    "' fails its CRC-32 (stored " + std::to_string(storedCrc) +
                                    ", computed " + std::to_string(computedCrc) +
                                    "): the bytes are corrupt");
        }
        if (first && std::memcmp(type.data(), "IHDR", 4) != 0) {
            failContainer(path, "the first chunk is '" + name + "', not IHDR");
        }
        first = false;
        if (std::memcmp(type.data(), "IHDR", 4) == 0) {
            if (seenIhdr) {
                failContainer(path, "the file has two IHDR chunks");
            }
            if (length != 13) {
                failContainer(path, "the IHDR chunk declares " + std::to_string(length) +
                                        " bytes, not 13");
            }
            seenIhdr = true;
            const auto* data = bytes.data() + position + 8;
            width = readBig32(bytes, position + 8);
            height = readBig32(bytes, position + 12);
            const std::uint32_t bitDepth = data[8];
            const std::uint32_t colourType = data[9];
            if (data[10] != 0 || data[11] != 0) {
                failContainer(path, "the IHDR compression/filter methods are not the PNG standard values");
            }
            interlace = data[12];
            if (interlace > 1) {
                failContainer(path, "the IHDR interlace method " + std::to_string(interlace) +
                                        " is not defined by PNG");
            }
            if (width == 0 || height == 0) {
                failContainer(path, "the IHDR dimensions are zero");
            }
            std::uint32_t channels = 0;
            bool depthOk = false;
            switch (colourType) {
            case 0:
                channels = 1;
                depthOk = bitDepth == 1 || bitDepth == 2 || bitDepth == 4 || bitDepth == 8 || bitDepth == 16;
                break;
            case 2:
                channels = 3;
                depthOk = bitDepth == 8 || bitDepth == 16;
                break;
            case 3:
                channels = 1;
                depthOk = bitDepth == 1 || bitDepth == 2 || bitDepth == 4 || bitDepth == 8;
                break;
            case 4:
                channels = 2;
                depthOk = bitDepth == 8 || bitDepth == 16;
                break;
            case 6:
                channels = 4;
                depthOk = bitDepth == 8 || bitDepth == 16;
                break;
            default:
                break;
            }
            if (channels == 0 || !depthOk) {
                failContainer(path, "the IHDR colour type/bit depth combination (" +
                                        std::to_string(colourType) + "/" +
                                        std::to_string(bitDepth) + ") is not defined by PNG");
            }
            bitsPerPixel = channels * bitDepth;
        } else if (std::memcmp(type.data(), "IDAT", 4) == 0) {
            seenIdat = true;
            const auto* data = bytes.data() + position + 8;
            idat.insert(idat.end(), data, data + length);
        } else if (std::memcmp(type.data(), "IEND", 4) == 0) {
            if (length != 0) {
                failContainer(path, "the IEND chunk declares " + std::to_string(length) +
                                        " bytes, not 0");
            }
            seenIend = true;
        }
        position += 12 + length;
    }
    if (!seenIhdr) {
        failContainer(path, "the file has no IHDR chunk");
    }
    if (!seenIdat) {
        failContainer(path, "the file has no IDAT chunk (no pixel data)");
    }
    if (!seenIend) {
        failContainer(path, "the file ends without an IEND chunk (truncated PNG)");
    }
    const std::uint64_t expected =
        pngExpectedDecompressedBytes(width, height, bitsPerPixel, interlace, path);
    inflateZlibStrict(idat, expected, path);
}

void validateJpegContainer(std::span<const std::uint8_t> bytes, const std::filesystem::path& path)
{
    bool sawSof = false;
    bool sawScan = false;
    std::size_t position = 2; // SOI verified by isJpeg
    const auto failTruncated = [&](const std::string& where) {
        failContainer(path, "the JPEG ends " + where + " without an EOI marker (truncated JPEG)");
    };
    while (position < bytes.size()) {
        if (bytes[position] != 0xFFu) {
            failContainer(path, "the JPEG marker structure is corrupt at offset " +
                                    std::to_string(position) + " (expected a marker prefix)");
        }
        while (position < bytes.size() && bytes[position] == 0xFFu) {
            ++position; // fill bytes before the marker code
        }
        if (position >= bytes.size()) {
            failTruncated("inside marker padding");
        }
        const std::uint8_t marker = bytes[position++];
        if (marker == 0x00u) {
            failContainer(path, "a stuffed zero byte appears outside an entropy scan");
        }
        if (marker == 0xD9u) { // EOI
            if (!sawScan) {
                failContainer(path, "the JPEG reaches EOI before any entropy-coded scan");
            }
            if (!sawSof) {
                failContainer(path, "the JPEG reaches EOI with no frame header");
            }
            return; // trailing bytes after EOI are tolerated, as decoders allow
        }
        if (marker == 0x01u || (marker >= 0xD0u && marker <= 0xD8u)) {
            continue; // TEM / RSTn / SOI carry no segment
        }
        if (position + 2 > bytes.size()) {
            failTruncated("inside a segment length");
        }
        const std::uint32_t length = readBig16(bytes, position);
        if (length < 2 || position + length > bytes.size()) {
            failTruncated("inside a segment (declared length " + std::to_string(length) + ")");
        }
        const bool isSof = (marker >= 0xC0u && marker <= 0xCFu && marker != 0xC4u &&
                            marker != 0xC8u && marker != 0xCCu);
        if (isSof) {
            sawSof = true;
        }
        position += length;
        if (marker != 0xDAu) { // not SOS: the next marker follows the segment
            continue;
        }
        sawScan = true;
        // Entropy-coded data: FF00 is a stuffed data byte, FFD0-FFD7 are
        // restart markers, runs of FF are fill, and any other FFxx starts
        // the next marker segment.
        bool foundMarker = false;
        while (position < bytes.size()) {
            if (bytes[position] != 0xFFu) {
                ++position;
                continue;
            }
            std::size_t markerAt = position;
            while (markerAt < bytes.size() && bytes[markerAt] == 0xFFu) {
                ++markerAt;
            }
            if (markerAt >= bytes.size()) {
                break;
            }
            const std::uint8_t next = bytes[markerAt];
            if (next == 0x00u) {
                position = markerAt + 1;
                continue;
            }
            if (next >= 0xD0u && next <= 0xD7u) {
                position = markerAt + 1;
                continue;
            }
            position = markerAt - 1;
            foundMarker = true;
            break;
        }
        if (!foundMarker) {
            failTruncated("inside an entropy-coded scan");
        }
    }
    failTruncated("before an EOI marker");
}

void validateImageContainer(std::span<const std::uint8_t> bytes, const std::filesystem::path& path)
{
    if (isPng(bytes)) {
        validatePngContainer(bytes, path);
    } else if (isJpeg(bytes)) {
        validateJpegContainer(bytes, path);
    }
    // Other formats keep relying on WIC's own hard failures.
}

std::uint16_t readOrientation(IWICBitmapFrameDecode* frame)
{
    ComPtr<IWICMetadataQueryReader> reader;
    if (FAILED(frame->GetMetadataQueryReader(reader.GetAddressOf()))) {
        return 1;
    }
    static constexpr const wchar_t* paths[] = {
        L"/app1/ifd/{ushort=274}",
        L"/ifd/{ushort=274}",
        L"/eXIf/{ushort=274}",
        L"/eXIf/ifd/{ushort=274}",
    };
    for (const auto* path : paths) {
        PropVariant value;
        if (FAILED(reader->GetMetadataByName(path, &value.get()))) {
            continue;
        }
        std::uint32_t orientation = 0;
        switch (value.get().vt) {
        case VT_UI2:
            orientation = value.get().uiVal;
            break;
        case VT_UI4:
            orientation = value.get().ulVal;
            break;
        case VT_I2:
            if (value.get().iVal > 0) {
                orientation = static_cast<std::uint32_t>(value.get().iVal);
            }
            break;
        case VT_I4:
            if (value.get().lVal > 0) {
                orientation = static_cast<std::uint32_t>(value.get().lVal);
            }
            break;
        default:
            break;
        }
        if (orientation >= 1 && orientation <= 8) {
            return static_cast<std::uint16_t>(orientation);
        }
    }
    return 1;
}

struct SourceInfo {
    bool sixteenBit = false;
    bool hasAlpha = false;
};

SourceInfo inspectFormat(IWICImagingFactory* factory, REFWICPixelFormatGUID format)
{
    SourceInfo info;
    ComPtr<IWICComponentInfo> component;
    if (FAILED(factory->CreateComponentInfo(format, component.GetAddressOf()))) {
        return info;
    }
    ComPtr<IWICPixelFormatInfo> pixelInfo;
    if (FAILED(component.As(&pixelInfo))) {
        return info;
    }
    UINT bitsPerPixel = 0;
    UINT channelCount = 0;
    if (SUCCEEDED(pixelInfo->GetBitsPerPixel(&bitsPerPixel)) &&
        SUCCEEDED(pixelInfo->GetChannelCount(&channelCount))) {
        info.sixteenBit = bitsPerPixel > 32 || (channelCount == 1 && bitsPerPixel > 8);
    }
    ComPtr<IWICPixelFormatInfo2> pixelInfo2;
    if (SUCCEEDED(pixelInfo.As(&pixelInfo2))) {
        BOOL alpha = FALSE;
        if (SUCCEEDED(pixelInfo2->SupportsTransparency(&alpha))) {
            info.hasAlpha = alpha != FALSE;
        }
    }
    return info;
}

template <typename Pixel>
std::vector<Pixel> copyPixels(IWICBitmapSource* source, std::uint32_t width,
                              std::uint32_t height)
{
    const auto stride = static_cast<std::uint64_t>(width) * 4 * sizeof(Pixel);
    const auto size = stride * height;
    if (stride > std::numeric_limits<UINT>::max() ||
        size > std::numeric_limits<UINT>::max()) {
        throw std::runtime_error("Decoded image is too large for a single WIC readback.");
    }
    std::vector<Pixel> pixels(static_cast<std::size_t>(width) * height * 4);
    checkHr(source->CopyPixels(nullptr, static_cast<UINT>(stride), static_cast<UINT>(size),
                               reinterpret_cast<BYTE*>(pixels.data())),
            "Copy WIC pixels");
    return pixels;
}

float linearChannel(std::uint8_t value) { return srgb8ToLinear(value); }
float linearChannel(std::uint16_t value) { return srgb16ToLinear(value); }

template <typename Pixel>
LinearImage orientAndLinearize(const std::vector<Pixel>& encoded, std::uint32_t width,
                               std::uint32_t height, std::uint16_t orientation, bool sourceAlpha,
                               bool& hasAlpha)
{
    static_assert(std::is_same_v<Pixel, std::uint8_t> || std::is_same_v<Pixel, std::uint16_t>);
    constexpr auto maximum = static_cast<Pixel>(std::is_same_v<Pixel, std::uint8_t> ? 255 : 65535);

    std::uint32_t outWidth = 0;
    std::uint32_t outHeight = 0;
    orientedSize(width, height, orientation, outWidth, outHeight);
    LinearImage result;
    result.width = outWidth;
    result.height = outHeight;
    result.rgba.resize(result.pixelCount() * 4);
    hasAlpha = sourceAlpha;

    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            std::uint32_t outX = 0;
            std::uint32_t outY = 0;
            mapOrientedPixel(orientation, width, height, x, y, outX, outY);
            const auto* input = encoded.data() + (static_cast<std::size_t>(y) * width + x) * 4;
            auto* output = result.pixel(outX, outY);
            output[0] = linearChannel(input[0]);
            output[1] = linearChannel(input[1]);
            output[2] = linearChannel(input[2]);
            output[3] = static_cast<float>(input[3]) / static_cast<float>(maximum);
            if (input[3] != maximum) {
                hasAlpha = true;
            }
        }
    }
    return result;
}

} // namespace

std::array<std::uint8_t, 32> sha256Digest(std::span<const std::uint8_t> bytes)
{
    if (bytes.size() > std::numeric_limits<ULONG>::max()) {
        throw std::length_error("SHA-256 input exceeds the Windows CNG size limit.");
    }
    BCRYPT_ALG_HANDLE algorithm = nullptr;
    auto status = BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0);
    if (!BCRYPT_SUCCESS(status)) {
        std::ostringstream text;
        text << "BCryptOpenAlgorithmProvider failed (NTSTATUS 0x" << std::hex << status << ')';
        throw std::runtime_error(text.str());
    }

    std::array<std::uint8_t, 32> digest{};
    status = BCryptHash(algorithm, nullptr, 0, const_cast<PUCHAR>(bytes.data()),
                        static_cast<ULONG>(bytes.size()), digest.data(),
                        static_cast<ULONG>(digest.size()));
    BCryptCloseAlgorithmProvider(algorithm, 0);
    if (!BCRYPT_SUCCESS(status)) {
        std::ostringstream text;
        text << "BCryptHash failed (NTSTATUS 0x" << std::hex << status << ')';
        throw std::runtime_error(text.str());
    }
    return digest;
}

std::string sha256Hex(std::span<const std::uint8_t> bytes)
{
    return hexDigest(sha256Digest(bytes));
}

std::string sha256FileHex(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot read " + path.generic_string());
    }
    BCRYPT_ALG_HANDLE algorithm = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    const auto cleanup = [&]() {
        if (hash != nullptr) {
            BCryptDestroyHash(hash);
            hash = nullptr;
        }
        if (algorithm != nullptr) {
            BCryptCloseAlgorithmProvider(algorithm, 0);
            algorithm = nullptr;
        }
    };
    try {
        auto status = BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0);
        if (!BCRYPT_SUCCESS(status)) {
            throw std::runtime_error("BCryptOpenAlgorithmProvider failed");
        }
        DWORD objectLength = 0;
        DWORD written = 0;
        status = BCryptGetProperty(algorithm, BCRYPT_OBJECT_LENGTH,
                                   reinterpret_cast<PUCHAR>(&objectLength), sizeof(objectLength),
                                   &written, 0);
        if (!BCRYPT_SUCCESS(status) || objectLength == 0) {
            throw std::runtime_error("BCryptGetProperty(BCRYPT_OBJECT_LENGTH) failed");
        }
        std::vector<UCHAR> object(objectLength);
        status = BCryptCreateHash(algorithm, &hash, object.data(), objectLength, nullptr, 0, 0);
        if (!BCRYPT_SUCCESS(status)) {
            throw std::runtime_error("BCryptCreateHash failed");
        }
        std::vector<char> buffer(1 << 20);
        while (in) {
            in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            const std::streamsize count = in.gcount();
            if (count > 0) {
                status = BCryptHashData(hash, reinterpret_cast<PUCHAR>(buffer.data()),
                                        static_cast<ULONG>(count), 0);
                if (!BCRYPT_SUCCESS(status)) {
                    throw std::runtime_error("BCryptHashData failed");
                }
            }
        }
        if (!in.eof() && in.bad()) {
            throw std::runtime_error("cannot read " + path.generic_string());
        }
        std::array<UCHAR, 32> digest{};
        status = BCryptFinishHash(hash, digest.data(), static_cast<ULONG>(digest.size()), 0);
        if (!BCRYPT_SUCCESS(status)) {
            throw std::runtime_error("BCryptFinishHash failed");
        }
        cleanup();
        return hexDigest(digest);
    } catch (...) {
        cleanup();
        throw;
    }
}

ImageProbe probeImage(const std::filesystem::path& path)
{
    const auto bytes = readFile(path);
    validateImageContainer(bytes, path);
    ComScope com;
    const auto factory = createFactory();

    ComPtr<IWICStream> stream;
    checkHr(factory->CreateStream(stream.GetAddressOf()), "Create WIC stream");
    if (bytes.size() > std::numeric_limits<DWORD>::max()) {
        throw std::runtime_error("Image exceeds the WIC memory stream size limit.");
    }
    checkHr(stream->InitializeFromMemory(const_cast<BYTE*>(bytes.data()),
                                         static_cast<DWORD>(bytes.size())),
            "Initialize WIC stream");
    ComPtr<IWICBitmapDecoder> decoder;
    checkHr(factory->CreateDecoderFromStream(stream.Get(), nullptr, WICDecodeMetadataCacheOnDemand,
                                             decoder.GetAddressOf()),
            "Create WIC decoder");
    ComPtr<IWICBitmapFrameDecode> frame;
    checkHr(decoder->GetFrame(0, frame.GetAddressOf()), "Read WIC frame");
    UINT storedWidth = 0;
    UINT storedHeight = 0;
    checkHr(frame->GetSize(&storedWidth, &storedHeight), "Read WIC dimensions");
    if (storedWidth == 0 || storedHeight == 0 ||
        storedWidth > static_cast<UINT>(std::numeric_limits<std::int32_t>::max()) ||
        storedHeight > static_cast<UINT>(std::numeric_limits<std::int32_t>::max())) {
        throw std::runtime_error("Image dimensions are outside the supported range.");
    }
    const auto parsedOrientation = rawOrientation(bytes);
    const auto orientation =
        parsedOrientation ? *parsedOrientation : readOrientation(frame.Get());
    ImageProbe probe;
    probe.storedWidth = storedWidth;
    probe.storedHeight = storedHeight;
    probe.orientation = orientation;
    orientedSize(storedWidth, storedHeight, orientation, probe.width, probe.height);
    return probe;
}

DecodedImage decodeImage(const std::filesystem::path& path)
{
    const auto bytes = readFile(path);
    validateImageContainer(bytes, path);
    const auto digest = sha256Digest(bytes);

    ComScope com;
    const auto factory = createFactory();

    ComPtr<IWICStream> stream;
    checkHr(factory->CreateStream(stream.GetAddressOf()), "Create WIC stream");
    if (bytes.size() > std::numeric_limits<DWORD>::max()) {
        throw std::runtime_error("Image exceeds the WIC memory stream size limit.");
    }
    checkHr(stream->InitializeFromMemory(const_cast<BYTE*>(bytes.data()),
                                         static_cast<DWORD>(bytes.size())),
            "Initialize WIC stream");

    ComPtr<IWICBitmapDecoder> decoder;
    checkHr(factory->CreateDecoderFromStream(stream.Get(), nullptr, WICDecodeMetadataCacheOnDemand,
                                             decoder.GetAddressOf()),
            "Create WIC decoder");
    UINT frameCount = 0;
    checkHr(decoder->GetFrameCount(&frameCount), "Read WIC frame count");
    if (frameCount == 0) {
        throw std::runtime_error("Image contains no frames.");
    }
    ComPtr<IWICBitmapFrameDecode> frame;
    checkHr(decoder->GetFrame(0, frame.GetAddressOf()), "Read WIC frame");

    UINT storedWidth = 0;
    UINT storedHeight = 0;
    checkHr(frame->GetSize(&storedWidth, &storedHeight), "Read WIC dimensions");
    if (storedWidth == 0 || storedHeight == 0) {
        throw std::runtime_error("Image has zero dimensions.");
    }
    if (storedWidth > static_cast<UINT>(std::numeric_limits<std::int32_t>::max()) ||
        storedHeight > static_cast<UINT>(std::numeric_limits<std::int32_t>::max())) {
        throw std::runtime_error("Image dimensions exceed the supported coordinate range.");
    }

    // WIC reads JPEG and TIFF orientation but not PNG eXIf on the tested Windows
    // build, so parse the container directly and fall back to WIC metadata.
    const auto parsedOrientation = rawOrientation(bytes);
    const auto orientation =
        parsedOrientation ? *parsedOrientation : readOrientation(frame.Get());
    WICPixelFormatGUID sourceFormat{};
    checkHr(frame->GetPixelFormat(&sourceFormat), "Read WIC pixel format");
    const auto sourceInfo = inspectFormat(factory.Get(), sourceFormat);

    const WICPixelFormatGUID targetFormat =
        sourceInfo.sixteenBit ? GUID_WICPixelFormat64bppRGBA : GUID_WICPixelFormat32bppRGBA;
    ComPtr<IWICFormatConverter> converter;
    checkHr(factory->CreateFormatConverter(converter.GetAddressOf()),
            "Create WIC format converter");
    checkHr(converter->Initialize(frame.Get(), targetFormat, WICBitmapDitherTypeNone, nullptr, 0.0,
                                  WICBitmapPaletteTypeCustom),
            "Initialize WIC format converter");

    bool hasAlpha = sourceInfo.hasAlpha;
    LinearImage pixels;
    if (sourceInfo.sixteenBit) {
        const auto encoded = copyPixels<std::uint16_t>(converter.Get(), storedWidth, storedHeight);
        pixels = orientAndLinearize(encoded, storedWidth, storedHeight, orientation,
                                    sourceInfo.hasAlpha, hasAlpha);
    } else {
        const auto encoded = copyPixels<std::uint8_t>(converter.Get(), storedWidth, storedHeight);
        pixels = orientAndLinearize(encoded, storedWidth, storedHeight, orientation,
                                    sourceInfo.hasAlpha, hasAlpha);
    }

    DecodedImage decoded;
    decoded.metadata.sha256 = hexDigest(digest);
    for (std::size_t index = 0; index < 8; ++index) {
        decoded.metadata.id = (decoded.metadata.id << 8) | digest[index];
    }
    decoded.metadata.storedWidth = storedWidth;
    decoded.metadata.storedHeight = storedHeight;
    decoded.metadata.width = pixels.width;
    decoded.metadata.height = pixels.height;
    decoded.metadata.orientation = orientation;
    decoded.metadata.bitsPerChannel = static_cast<std::uint16_t>(sourceInfo.sixteenBit ? 16 : 8);
    decoded.metadata.hasAlpha = hasAlpha;
    decoded.metadata.embeddedColorProfile = hasIccProfile(bytes);
    decoded.metadata.colorConverted = false;
    decoded.pixels = std::move(pixels);
    return decoded;
}

} // namespace arcmesh
