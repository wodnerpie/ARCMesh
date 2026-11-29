#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
#include <objbase.h>
#include <wincodec.h>
#include <wrl/client.h>

#include "image/color.h"
#include "image/encode.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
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

ComPtr<IWICImagingFactory> createFactory()
{
    ComPtr<IWICImagingFactory> factory;
    checkHr(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                             IID_PPV_ARGS(factory.GetAddressOf())),
            "CoCreateInstance(WIC)");
    return factory;
}

[[nodiscard]] std::uint32_t readBig32(const std::uint8_t* bytes)
{
    return (static_cast<std::uint32_t>(bytes[0]) << 24) |
           (static_cast<std::uint32_t>(bytes[1]) << 16) |
           (static_cast<std::uint32_t>(bytes[2]) << 8) | bytes[3];
}

void appendBig32(std::vector<std::uint8_t>& out, std::uint32_t value)
{
    out.push_back(static_cast<std::uint8_t>((value >> 24) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((value >> 16) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>(value & 0xFFu));
}

// PNG chunk CRC: the ISO 3309/ITU-T V.42 polynomial in reflected form, computed
// over the four type bytes followed by the data.
[[nodiscard]] std::uint32_t pngCrc32(const std::uint8_t* data, std::size_t size)
{
    std::uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t index = 0; index < size; ++index) {
        crc ^= data[index];
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc & 1u) != 0 ? (crc >> 1) ^ 0xEDB88320u : crc >> 1;
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

void appendChunk(std::vector<std::uint8_t>& out, const char* type, const std::uint8_t* data,
                 std::size_t size)
{
    appendBig32(out, static_cast<std::uint32_t>(size));
    const auto typeOffset = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), data, data + size);
    appendBig32(out, pngCrc32(out.data() + typeOffset, size + 4));
}

[[nodiscard]] bool isColorTagChunk(const std::uint8_t* type)
{
    // WIC's own colour tagging is dropped so the file carries exactly the one
    // transfer function the caller declared, and the bytes stay deterministic
    // across encoder versions.
    static constexpr std::array<const char*, 5> names{"sRGB", "gAMA", "iCCP", "cHRM", "cICP"};
    for (const auto* name : names) {
        if (std::memcmp(type, name, 4) == 0) {
            return true;
        }
    }
    return false;
}

// Inserts the transfer tag directly after IHDR. WIC has no interface to set the
// PNG colour chunks, and the tag has to be visible in the bytes we hand to the
// GLB writer and to other readers, so the container is rewritten here.
[[nodiscard]] std::vector<std::uint8_t> tagTransfer(const std::vector<std::uint8_t>& png,
                                                    PngTransfer transfer)
{
    static constexpr std::array<std::uint8_t, 8> signature{137, 80, 78, 71, 13, 10, 26, 10};
    if (png.size() < signature.size() + 25 ||
        !std::equal(signature.begin(), signature.end(), png.begin())) {
        throw std::runtime_error("WIC produced a stream that is not a PNG.");
    }

    std::vector<std::uint8_t> tagged;
    tagged.reserve(png.size() + 16);
    tagged.insert(tagged.end(), signature.begin(), signature.end());

    bool inserted = false;
    std::size_t offset = signature.size();
    while (offset + 12 <= png.size()) {
        const auto length = readBig32(png.data() + offset);
        if (length > png.size() - offset - 12) {
            throw std::runtime_error("WIC produced a PNG with a truncated chunk.");
        }
        const auto* type = png.data() + offset + 4;
        const bool isIhdr = std::memcmp(type, "IHDR", 4) == 0;
        if (isIhdr) {
            tagged.insert(tagged.end(), png.begin() + offset, png.begin() + offset + 12 + length);
            if (transfer == PngTransfer::sRGB) {
                static constexpr std::uint8_t perceptual = 0;
                appendChunk(tagged, "sRGB", &perceptual, 1);
            } else {
                // gAMA is gamma * 100000, and a linear transfer is gamma 1.0.
                const std::array<std::uint8_t, 4> gamma{0x00, 0x01, 0x86, 0xA0};
                appendChunk(tagged, "gAMA", gamma.data(), gamma.size());
            }
            inserted = true;
        } else if (!isColorTagChunk(type)) {
            tagged.insert(tagged.end(), png.begin() + offset, png.begin() + offset + 12 + length);
        }
        offset += 12 + static_cast<std::size_t>(length);
        if (std::memcmp(type, "IEND", 4) == 0) {
            break;
        }
    }
    if (!inserted) {
        throw std::runtime_error("WIC produced a PNG without an IHDR chunk.");
    }
    return tagged;
}

[[nodiscard]] std::vector<std::uint8_t> readStream(IStream* stream)
{
    LARGE_INTEGER start{};
    checkHr(stream->Seek(start, STREAM_SEEK_SET, nullptr), "Rewind encoded stream");
    std::vector<std::uint8_t> bytes;
    std::array<std::uint8_t, 64 * 1024> buffer{};
    while (true) {
        ULONG read = 0;
        const auto result = stream->Read(buffer.data(), static_cast<ULONG>(buffer.size()), &read);
        if (FAILED(result)) {
            failHr("Read encoded stream", result);
        }
        if (read == 0) {
            break;
        }
        bytes.insert(bytes.end(), buffer.begin(), buffer.begin() + read);
    }
    return bytes;
}

[[nodiscard]] std::vector<std::uint8_t> encodePngBytes(std::uint32_t width, std::uint32_t height,
                                                       const std::uint8_t* bgr,
                                                       std::uint32_t stride, PngTransfer transfer)
{
    ComScope com;
    const auto factory = createFactory();

    ComPtr<IStream> memory;
    checkHr(CreateStreamOnHGlobal(nullptr, TRUE, memory.GetAddressOf()),
            "CreateStreamOnHGlobal");

    ComPtr<IWICBitmapEncoder> encoder;
    checkHr(factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, encoder.GetAddressOf()),
            "Create PNG encoder");
    checkHr(encoder->Initialize(memory.Get(), WICBitmapEncoderNoCache), "Initialize PNG encoder");

    ComPtr<IWICBitmapFrameEncode> frame;
    ComPtr<IPropertyBag2> properties;
    checkHr(encoder->CreateNewFrame(frame.GetAddressOf(), properties.GetAddressOf()),
            "Create PNG frame");
    checkHr(frame->Initialize(properties.Get()), "Initialize PNG frame");
    checkHr(frame->SetSize(width, height), "Set PNG size");

    // 24bppBGR is the only native 8-bit RGB format of the PNG encoder; asking for
    // it is what drops alpha instead of writing a fully opaque alpha channel.
    WICPixelFormatGUID format = GUID_WICPixelFormat24bppBGR;
    checkHr(frame->SetPixelFormat(&format), "Set PNG pixel format");
    if (!IsEqualGUID(format, GUID_WICPixelFormat24bppBGR)) {
        throw std::runtime_error("WIC PNG encoder refused 8-bit RGB (24bpp BGR).");
    }

    const auto byteCount = static_cast<std::uint64_t>(stride) * height;
    if (byteCount > std::numeric_limits<UINT>::max()) {
        throw std::length_error("PNG image exceeds the single-pass WIC write limit.");
    }
    checkHr(frame->WritePixels(height, stride, static_cast<UINT>(byteCount),
                               const_cast<BYTE*>(bgr)),
            "Write PNG pixels");
    checkHr(frame->Commit(), "Commit PNG frame");
    checkHr(encoder->Commit(), "Commit PNG stream");

    return tagTransfer(readStream(memory.Get()), transfer);
}

// The ingest decoder in decode.cpp takes a file path, normalizes EXIF
// orientation and always applies the sRGB transfer; none of that is shareable
// from here, and an exported base-colour texture is authored by this project, so
// it carries no orientation tag and it may be linear-tagged.
struct FormatInfo {
    bool sixteenBit = false;
};

[[nodiscard]] FormatInfo inspectFormat(IWICImagingFactory* factory, REFWICPixelFormatGUID format)
{
    FormatInfo info;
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
    return info;
}

template <typename Pixel>
[[nodiscard]] std::vector<Pixel> copyPixels(IWICBitmapSource* source, std::uint32_t width,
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

[[nodiscard]] float linearChannel(std::uint8_t value) { return srgb8ToLinear(value); }
[[nodiscard]] float linearChannel(std::uint16_t value) { return srgb16ToLinear(value); }

// Transfer of the stored samples, as declared by the file's colour chunks.
enum class StoredTransfer { sRGB, linear };

// Reads the colour chunks of a PNG. sRGB wins over gAMA, as the specification
// requires, and gAMA 1.0 (100000 in the chunk's 1/100000 units) is the only
// gamma this project writes for linear storage.
//
// Default for an untagged file: sRGB. 8-bit albedo is stored sRGB-encoded
// throughout this project, and every other image path here treats untagged
// samples that way, so an untagged PNG must not decode differently from the
// ingest decoder. A gAMA that is neither 1.0 nor absent is also read as sRGB:
// the two states this project writes are the two states this decoder
// distinguishes, and approximating a foreign gamma with a power curve would be a
// second, untested colour path.
[[nodiscard]] StoredTransfer readStoredTransfer(const std::vector<std::uint8_t>& bytes)
{
    auto transfer = StoredTransfer::sRGB;
    std::size_t offset = 8; // signature
    while (offset + 12 <= bytes.size()) {
        const auto length = readBig32(bytes.data() + offset);
        if (length > bytes.size() - offset - 12) {
            break;
        }
        const auto* type = bytes.data() + offset + 4;
        if (std::memcmp(type, "sRGB", 4) == 0) {
            return StoredTransfer::sRGB;
        }
        if (std::memcmp(type, "gAMA", 4) == 0 && length == 4) {
            const auto gamma = readBig32(bytes.data() + offset + 8);
            transfer = gamma == 100000 ? StoredTransfer::linear : StoredTransfer::sRGB;
        }
        offset += 12 + static_cast<std::size_t>(length);
    }
    return transfer;
}

template <typename Pixel>
[[nodiscard]] LinearImage linearize(const std::vector<Pixel>& encoded, std::uint32_t width,
                                    std::uint32_t height, StoredTransfer transfer)
{
    static_assert(std::is_same_v<Pixel, std::uint8_t> || std::is_same_v<Pixel, std::uint16_t>);
    constexpr auto maximum =
        static_cast<float>(std::is_same_v<Pixel, std::uint8_t> ? 255 : 65535);

    LinearImage result;
    result.width = width;
    result.height = height;
    result.rgba.resize(result.pixelCount() * 4);
    for (std::size_t index = 0; index < result.pixelCount(); ++index) {
        const auto* input = encoded.data() + index * 4;
        auto* output = result.rgba.data() + index * 4;
        if (transfer == StoredTransfer::linear) {
            // gAMA 1.0: the samples already are linear light, only the 8- or
            // 16-bit range needs normalizing.
            output[0] = static_cast<float>(input[0]) / maximum;
            output[1] = static_cast<float>(input[1]) / maximum;
            output[2] = static_cast<float>(input[2]) / maximum;
        } else {
            output[0] = linearChannel(input[0]);
            output[1] = linearChannel(input[1]);
            output[2] = linearChannel(input[2]);
        }
        output[3] = static_cast<float>(input[3]) / maximum;
    }
    return result;
}

} // namespace

std::vector<std::uint8_t> encodePngRgb(std::uint32_t width, std::uint32_t height,
                                       const float* rgb, PngTransfer transfer,
                                       std::size_t* clamped)
{
    if (clamped != nullptr) {
        *clamped = 0;
    }
    if (width == 0 || height == 0) {
        throw std::invalid_argument("PNG width and height must be non-zero.");
    }
    if (rgb == nullptr) {
        throw std::invalid_argument("PNG pixel buffer is null.");
    }

    // Rows are padded to 4 bytes because that is the layout WIC copies fastest;
    // the pixel values themselves are unaffected.
    const auto rowBytes = static_cast<std::size_t>(width) * 3;
    const auto stride = (rowBytes + 3) & ~std::size_t(3);
    if (static_cast<std::uint64_t>(stride) * height > std::numeric_limits<UINT>::max()) {
        throw std::length_error("PNG image exceeds the single-pass WIC write limit.");
    }
    std::vector<std::uint8_t> bgr(stride * height, 0);

    std::size_t clampedCount = 0;
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const auto* source = rgb + (static_cast<std::size_t>(y) * width + x) * 3;
            auto* target = bgr.data() + static_cast<std::size_t>(y) * stride +
                           static_cast<std::size_t>(x) * 3;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                float value = source[channel];
                // Counted per channel, because a caller reporting "the bake went
                // out of range" needs the magnitude, not the count of pixels.
                if (!(value >= 0.0f)) { // also catches NaN
                    value = 0.0f;
                    ++clampedCount;
                } else if (!(value <= 1.0f)) {
                    value = 1.0f;
                    ++clampedCount;
                }
                const auto sample = transfer == PngTransfer::sRGB
                                        ? linearToSrgb8(value)
                                        : static_cast<std::uint8_t>(
                                              std::clamp(std::lround(value * 255.0f), 0L, 255L));
                // 24bppBGR stores blue first, so channel 0 (red) lands at +2.
                target[2 - channel] = sample;
            }
        }
    }
    if (clamped != nullptr) {
        *clamped = clampedCount;
    }
    return encodePngBytes(width, height, bgr.data(), static_cast<std::uint32_t>(stride), transfer);
}

void writePngRgb(const std::filesystem::path& path, std::uint32_t width, std::uint32_t height,
                 const float* rgb, PngTransfer transfer, std::size_t* clamped)
{
    const auto bytes = encodePngRgb(width, height, rgb, transfer, clamped);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Could not open " + path.string() + " for writing.");
    }
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.close();
    if (!out) {
        throw std::runtime_error("Could not write " + path.string() + ".");
    }
}

void writePng(const std::filesystem::path& path, const LinearImage& image, PngTransfer transfer,
              std::size_t* clamped)
{
    if (image.rgba.size() < image.pixelCount() * 4) {
        throw std::invalid_argument("LinearImage has fewer than width * height RGBA texels.");
    }
    std::vector<float> rgb(image.pixelCount() * 3);
    for (std::size_t index = 0; index < image.pixelCount(); ++index) {
        rgb[index * 3 + 0] = image.rgba[index * 4 + 0];
        rgb[index * 3 + 1] = image.rgba[index * 4 + 1];
        rgb[index * 3 + 2] = image.rgba[index * 4 + 2];
    }
    writePngRgb(path, image.width, image.height, rgb.data(), transfer, clamped);
}

LinearImage readPng(const std::filesystem::path& path)
{
    // Deliberately not decodeImage: that path applies the sRGB transfer to every
    // 8-bit sample and normalizes EXIF orientation, which would undo the transfer
    // this writer declared. An exported PNG carries no orientation tag, so the
    // bytes go through the same tag-aware memory decode as a GLB's embedded image
    // and readPng therefore agrees with decodePngBytes by construction.
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open image: " + path.string());
    }
    const std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(in),
                                          std::istreambuf_iterator<char>()};
    if (bytes.empty()) {
        throw std::runtime_error("Image is empty: " + path.string());
    }
    return decodePngBytes(bytes);
}

LinearImage decodePngBytes(const std::vector<std::uint8_t>& bytes)
{
    if (bytes.empty()) {
        throw std::runtime_error("PNG bytes are empty.");
    }
    static constexpr std::array<std::uint8_t, 8> signature{137, 80, 78, 71, 13, 10, 26, 10};
    if (bytes.size() < signature.size() ||
        !std::equal(signature.begin(), signature.end(), bytes.begin())) {
        throw std::runtime_error("PNG bytes do not start with the PNG signature.");
    }
    const auto transfer = readStoredTransfer(bytes);

    ComScope com;
    const auto factory = createFactory();

    ComPtr<IStream> stream;
    checkHr(CreateStreamOnHGlobal(nullptr, TRUE, stream.GetAddressOf()),
            "CreateStreamOnHGlobal");
    ULONG written = 0;
    if (bytes.size() > std::numeric_limits<ULONG>::max()) {
        throw std::length_error("PNG bytes exceed the single stream write limit.");
    }
    checkHr(stream->Write(bytes.data(), static_cast<ULONG>(bytes.size()), &written),
            "Write PNG stream");
    if (written != bytes.size()) {
        throw std::runtime_error("Short write to the PNG memory stream.");
    }
    LARGE_INTEGER start{};
    checkHr(stream->Seek(start, STREAM_SEEK_SET, nullptr), "Rewind PNG stream");

    ComPtr<IWICBitmapDecoder> decoder;
    checkHr(factory->CreateDecoderFromStream(stream.Get(), nullptr, WICDecodeMetadataCacheOnDemand,
                                             decoder.GetAddressOf()),
            "Create WIC decoder");
    ComPtr<IWICBitmapFrameDecode> frame;
    checkHr(decoder->GetFrame(0, frame.GetAddressOf()), "Read WIC frame");
    UINT width = 0;
    UINT height = 0;
    checkHr(frame->GetSize(&width, &height), "Read WIC dimensions");
    if (width == 0 || height == 0) {
        throw std::runtime_error("PNG has zero dimensions.");
    }

    WICPixelFormatGUID sourceFormat{};
    checkHr(frame->GetPixelFormat(&sourceFormat), "Read WIC pixel format");
    const auto info = inspectFormat(factory.Get(), sourceFormat);
    const WICPixelFormatGUID targetFormat =
        info.sixteenBit ? GUID_WICPixelFormat64bppRGBA : GUID_WICPixelFormat32bppRGBA;
    ComPtr<IWICFormatConverter> converter;
    checkHr(factory->CreateFormatConverter(converter.GetAddressOf()),
            "Create WIC format converter");
    checkHr(converter->Initialize(frame.Get(), targetFormat, WICBitmapDitherTypeNone, nullptr, 0.0,
                                  WICBitmapPaletteTypeCustom),
            "Initialize WIC format converter");

    if (info.sixteenBit) {
        const auto encoded = copyPixels<std::uint16_t>(converter.Get(), width, height);
        return linearize(encoded, width, height, transfer);
    }
    const auto encoded = copyPixels<std::uint8_t>(converter.Get(), width, height);
    return linearize(encoded, width, height, transfer);
}

} // namespace arcmesh
