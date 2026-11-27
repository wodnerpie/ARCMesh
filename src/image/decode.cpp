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

ImageProbe probeImage(const std::filesystem::path& path)
{
    const auto bytes = readFile(path);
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
