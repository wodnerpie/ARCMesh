#include "geometry/atlas.h"
#include "geometry/glb.h"
#include "geometry/marching_cubes.h"
#include "geometry/texture.h"
#include "image/color.h"
#include "image/encode.h"
#include "image/linear_image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::AtlasLayout;
using arcmesh::AtlasVertex;
using arcmesh::GlbExportOptions;
using arcmesh::GlbGeometry;
using arcmesh::GlbReport;
using arcmesh::GlbValidation;
using arcmesh::LinearImage;
using arcmesh::Mesh;
using arcmesh::MeshVertex;
using arcmesh::PngTransfer;
using arcmesh::Texture;
using arcmesh::Uv;
using arcmesh::Vec3;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void requireEqual(long long actual, long long expected, std::string_view message)
{
    if (actual != expected) {
        throw std::runtime_error(std::string(message) + " (actual " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected) + ")");
    }
}

void requireNear(double actual, double expected, double tolerance, std::string_view message)
{
    if (!(std::fabs(actual - expected) <= tolerance)) {
        throw std::runtime_error(std::string(message) + " (actual " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected) + ")");
    }
}

void requireContains(const std::string& haystack, std::string_view needle, std::string_view message)
{
    if (haystack.find(needle) == std::string::npos) {
        throw std::runtime_error(std::string(message) + " (missing \"" + std::string(needle) +
                                 "\" in: " + haystack + ')');
    }
}

// Scratch files live under the build tree, never in the repository.
const std::filesystem::path& scratchDir()
{
    static const std::filesystem::path directory = [] {
        const auto path = std::filesystem::current_path() / "glb_scratch";
        std::filesystem::create_directories(path);
        return path;
    }();
    return directory;
}

std::filesystem::path scratchPath(std::string_view name)
{
    return scratchDir() / std::filesystem::path(std::string(name));
}

std::vector<std::uint8_t> readAll(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open " + path.string());
    }
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in),
                                     std::istreambuf_iterator<char>());
}

void writeAll(const std::filesystem::path& path, const std::vector<std::uint8_t>& bytes)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot write " + path.string());
    }
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.close();
    require(static_cast<bool>(out), "short write");
}

std::uint32_t readLittle32(const std::vector<std::uint8_t>& bytes, std::size_t offset)
{
    require(offset + 4 <= bytes.size(), "readLittle32 is inside the file");
    return static_cast<std::uint32_t>(bytes[offset]) |
           (static_cast<std::uint32_t>(bytes[offset + 1]) << 8) |
           (static_cast<std::uint32_t>(bytes[offset + 2]) << 16) |
           (static_cast<std::uint32_t>(bytes[offset + 3]) << 24);
}

void pushLittle32(std::vector<std::uint8_t>& bytes, std::uint32_t value)
{
    bytes.push_back(static_cast<std::uint8_t>(value & 0xFFu));
    bytes.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFFu));
    bytes.push_back(static_cast<std::uint8_t>((value >> 16) & 0xFFu));
    bytes.push_back(static_cast<std::uint8_t>((value >> 24) & 0xFFu));
}

std::uint32_t readBig32(const std::vector<std::uint8_t>& bytes, std::size_t offset)
{
    require(offset + 4 <= bytes.size(), "readBig32 is inside the file");
    return (static_cast<std::uint32_t>(bytes[offset]) << 24) |
           (static_cast<std::uint32_t>(bytes[offset + 1]) << 16) |
           (static_cast<std::uint32_t>(bytes[offset + 2]) << 8) | bytes[offset + 3];
}

std::size_t findOrThrow(const std::vector<std::uint8_t>& bytes, std::string_view needle)
{
    const auto found = std::search(bytes.begin(), bytes.end(), needle.begin(), needle.end());
    if (found == bytes.end()) {
        throw std::runtime_error("byte sequence \"" + std::string(needle) + "\" is missing");
    }
    return static_cast<std::size_t>(found - bytes.begin());
}

bool hasBytes(const std::vector<std::uint8_t>& bytes, std::string_view needle)
{
    return std::search(bytes.begin(), bytes.end(), needle.begin(), needle.end()) != bytes.end();
}

std::uint32_t pngCrc32(const std::uint8_t* data, std::size_t size)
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

// Colour type of the IHDR, at signature + length + type + width + height + depth.
std::uint8_t pngColorType(const std::vector<std::uint8_t>& bytes)
{
    requireEqual(readBig32(bytes, 8), 13, "IHDR length");
    require(bytes.size() > 25, "PNG long enough for IHDR");
    return bytes[25];
}

std::string joinErrors(const std::vector<std::string>& errors)
{
    std::string text;
    for (const auto& error : errors) {
        text += error;
        text += '\n';
    }
    return text;
}

GlbValidation validateOk(const std::filesystem::path& path)
{
    const auto validation = arcmesh::validateGlb(path);
    if (!validation.ok) {
        throw std::runtime_error("GLB validation failed for " + path.string() + ":\n" +
                                 joinErrors(validation.errors));
    }
    return validation;
}

// Every corruption must produce its own message, so a test asserts on the reason
// and not only on ok == false.
std::string requireInvalid(const std::filesystem::path& path, std::string_view label)
{
    const auto validation = arcmesh::validateGlb(path);
    if (validation.ok) {
        throw std::runtime_error(std::string(label) + ": a corrupted GLB validated clean");
    }
    return joinErrors(validation.errors);
}

template <class Error, class Action>
void requireThrow(Action action, std::string_view message)
{
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(std::string(message));
}

// A fabricated fixture: the exporter only reads plain structs, so the export path
// is checked without depending on the charting or baking modules.
struct Fixture {
    Mesh mesh;
    AtlasLayout layout;
    Texture texture;
};

Fixture makeCube()
{
    Fixture fixture;
    fixture.mesh.vertices.resize(8);
    for (std::size_t index = 0; index < 8; ++index) {
        const double x = (index & 1u) != 0 ? 0.5 : -0.5;
        const double y = (index & 2u) != 0 ? 0.5 : -0.5;
        const double z = (index & 4u) != 0 ? 0.5 : -0.5;
        const auto scale = 1.0 / std::sqrt(3.0);
        fixture.mesh.vertices[index].position = Vec3{x, y, z};
        fixture.mesh.vertices[index].normal =
            Vec3{(x / 0.5) * scale, (y / 0.5) * scale, (z / 0.5) * scale};
        fixture.mesh.vertices[index].confidence = 1.0f;
    }

    // Twelve triangles wound counter-clockwise as seen from outside, so the face
    // normals agree with the corner normals.
    static constexpr std::array<std::array<std::uint32_t, 3>, 12> triangles{{
        {0, 2, 3}, {0, 3, 1}, {4, 5, 7}, {4, 7, 6}, {0, 1, 5}, {0, 5, 4},
        {2, 6, 7}, {2, 7, 3}, {0, 4, 6}, {0, 6, 2}, {1, 3, 7}, {1, 7, 5},
    }};
    fixture.layout.width = 4;
    fixture.layout.height = 4;
    fixture.layout.vertices.resize(8);
    for (std::size_t index = 0; index < 8; ++index) {
        // Texel centres of a 4x4 atlas, one per corner, all distinct.
        const auto column = static_cast<std::uint32_t>(index % 4u);
        const auto row = static_cast<std::uint32_t>(index / 4u);
        fixture.layout.vertices[index] = AtlasVertex{
            static_cast<std::uint32_t>(index),
            Uv{(static_cast<float>(column) + 0.5f) / 4.0f,
               (static_cast<float>(row) + 0.5f) / 4.0f}};
    }
    fixture.layout.triangles.assign(triangles.begin(), triangles.end());

    fixture.texture.resize(4, 4);
    for (std::size_t texel = 0; texel < fixture.texture.texelCount(); ++texel) {
        fixture.texture.rgb[texel * 3 + 0] = static_cast<float>(texel % 5) / 5.0f;
        fixture.texture.rgb[texel * 3 + 1] = static_cast<float>(texel % 3) / 3.0f;
        fixture.texture.rgb[texel * 3 + 2] = static_cast<float>(texel % 7) / 7.0f;
        fixture.texture.valid[texel] = 1;
        fixture.texture.sourceView[texel] = 0;
        fixture.texture.sampleCount[texel] = 1;
    }
    return fixture;
}

// A UV sphere: (rows + 1) * (columns + 1) vertices, which is how a real
// reconstruction exceeds the 65536-vertex budget of UINT16 indices.
Fixture makeSphere(std::uint32_t columns, std::uint32_t rows)
{
    constexpr double pi = 3.14159265358979323846;
    Fixture fixture;
    const auto stride = static_cast<std::size_t>(columns) + 1;
    const auto vertexCount = stride * (static_cast<std::size_t>(rows) + 1);
    fixture.mesh.vertices.resize(vertexCount);
    fixture.layout.width = 2;
    fixture.layout.height = 2;
    fixture.layout.vertices.resize(vertexCount);
    for (std::uint32_t row = 0; row <= rows; ++row) {
        const auto theta = pi * static_cast<double>(row) / rows;
        for (std::uint32_t column = 0; column <= columns; ++column) {
            const auto phi = 2.0 * pi * static_cast<double>(column) / columns;
            const auto index = static_cast<std::size_t>(row) * stride + column;
            const Vec3 position{std::sin(theta) * std::cos(phi), std::cos(theta),
                                std::sin(theta) * std::sin(phi)};
            fixture.mesh.vertices[index].position = position;
            fixture.mesh.vertices[index].normal = position;
            fixture.mesh.vertices[index].confidence = 1.0f;
            fixture.layout.vertices[index] = AtlasVertex{
                static_cast<std::uint32_t>(index),
                Uv{static_cast<float>(column) / static_cast<float>(columns),
                   static_cast<float>(row) / static_cast<float>(rows)}};
        }
    }
    fixture.layout.triangles.reserve(static_cast<std::size_t>(rows) * columns * 2);
    for (std::uint32_t row = 0; row < rows; ++row) {
        for (std::uint32_t column = 0; column < columns; ++column) {
            const auto a = static_cast<std::uint32_t>(row) * (columns + 1) + column;
            const auto b = a + 1;
            const auto c = a + columns + 1;
            const auto d = c + 1;
            fixture.layout.triangles.push_back({a, b, c});
            fixture.layout.triangles.push_back({b, d, c});
        }
    }
    fixture.texture.resize(2, 2);
    for (std::size_t texel = 0; texel < fixture.texture.texelCount(); ++texel) {
        fixture.texture.rgb[texel * 3 + 0] = 0.25f;
        fixture.texture.rgb[texel * 3 + 1] = 0.5f;
        fixture.texture.rgb[texel * 3 + 2] = 0.75f;
        fixture.texture.valid[texel] = 1;
        fixture.texture.sampleCount[texel] = 1;
    }
    return fixture;
}

void testPngGradientRoundTrip()
{
    constexpr std::uint32_t width = 16;
    constexpr std::uint32_t height = 8;
    std::vector<float> rgb(static_cast<std::size_t>(width) * height * 3);
    std::vector<std::uint8_t> samples(rgb.size());
    for (std::size_t index = 0; index < samples.size(); ++index) {
        samples[index] = static_cast<std::uint8_t>((index * 37u + 11u) % 256u);
        // Exactly representable sRGB grid values, so the round trip can be exact.
        rgb[index] = arcmesh::srgb8ToLinear(samples[index]);
    }
    const auto path = scratchPath("gradient.png");
    std::size_t clamped = 1;
    arcmesh::writePngRgb(path, width, height, rgb.data(), PngTransfer::sRGB, &clamped);
    requireEqual(static_cast<long long>(clamped), 0, "a gradient inside [0, 1] clamps nothing");

    const auto file = arcmesh::readPng(path);
    requireEqual(file.width, width, "decoded width");
    requireEqual(file.height, height, "decoded height");
    const auto bytes = readAll(path);
    const auto memory = arcmesh::decodePngBytes(bytes);
    requireEqual(memory.width, file.width, "byte decode width");
    requireEqual(memory.height, file.height, "byte decode height");

    std::size_t mismatches = 0;
    std::size_t memoryMismatches = 0;
    for (std::size_t pixel = 0; pixel < samples.size() / 3; ++pixel) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto expected = arcmesh::srgb8ToLinear(samples[pixel * 3 + channel]);
            if (file.rgba[pixel * 4 + channel] != expected) {
                ++mismatches;
            }
            if (memory.rgba[pixel * 4 + channel] != file.rgba[pixel * 4 + channel]) {
                ++memoryMismatches;
            }
        }
    }
    requireEqual(static_cast<long long>(mismatches), 0,
                 "every 8-bit grid value survives the round trip exactly");
    requireEqual(static_cast<long long>(memoryMismatches), 0,
                 "decoding the bytes equals decoding the file");
    std::cout << "  gradient " << width << 'x' << height << ": " << samples.size()
              << " samples exact, " << bytes.size() << " PNG bytes, byte/file mismatches "
              << memoryMismatches << '\n';
}

void testPngClamping()
{
    const std::array<float, 9> rgb{-0.5f, 0.0f, 0.25f, 0.5f, 1.0f, 1.5f, 2.0f, -1.0f,
                                   std::numeric_limits<float>::quiet_NaN()};
    const auto path = scratchPath("clamped.png");
    std::size_t clamped = 0;
    arcmesh::writePngRgb(path, 3, 1, rgb.data(), PngTransfer::sRGB, &clamped);
    requireEqual(static_cast<long long>(clamped), 5,
                 "three values above 1, one below 0 and one NaN are clamped");

    const auto decoded = arcmesh::readPng(path);
    requireNear(decoded.rgba[0], 0.0, 1e-6, "negative clamps to black");
    requireNear(decoded.rgba[4], arcmesh::srgb8ToLinear(188), 1e-6,
                "linear 0.5 stores as 188");
    requireNear(decoded.rgba[8], arcmesh::srgb8ToLinear(255), 1e-6,
                "above 1 clamps to white");
    requireNear(decoded.rgba[10], 0.0, 1e-6, "NaN clamps to black");
    std::cout << "  clamping: " << clamped << " of 9 channels counted, white sample "
              << static_cast<int>(arcmesh::linearToSrgb8(1.5f)) << '\n';
}

void testPngSizes()
{
    // 1x1.
    const std::array<float, 3> single{0.5f, 0.5f, 0.5f};
    const auto singlePath = scratchPath("single.png");
    arcmesh::writePngRgb(singlePath, 1, 1, single.data(), PngTransfer::sRGB, nullptr);
    const auto singleBytes = readAll(singlePath);
    requireEqual(readBig32(singleBytes, 16), 1, "1x1 IHDR width");
    requireEqual(readBig32(singleBytes, 20), 1, "1x1 IHDR height");
    const auto singleImage = arcmesh::readPng(singlePath);
    requireEqual(singleImage.pixelCount(), 1, "1x1 decodes one texel");
    requireNear(singleImage.rgba[1], arcmesh::srgb8ToLinear(188), 1e-6,
                "1x1 keeps the sRGB value");

    // 7x5, odd on both axes.
    constexpr std::uint32_t width = 7;
    constexpr std::uint32_t height = 5;
    std::vector<float> rgb(static_cast<std::size_t>(width) * height * 3);
    for (std::size_t index = 0; index < rgb.size(); ++index) {
        rgb[index] = arcmesh::srgb8ToLinear(static_cast<std::uint8_t>((index * 23u) % 256u));
    }
    const auto oddPath = scratchPath("odd.png");
    arcmesh::writePngRgb(oddPath, width, height, rgb.data(), PngTransfer::sRGB, nullptr);
    const auto oddBytes = readAll(oddPath);
    requireEqual(readBig32(oddBytes, 16), width, "odd IHDR width");
    requireEqual(readBig32(oddBytes, 20), height, "odd IHDR height");
    const auto oddImage = arcmesh::readPng(oddPath);
    requireEqual(oddImage.width, width, "odd decoded width");
    requireEqual(oddImage.height, height, "odd decoded height");
    requireEqual(static_cast<long long>(oddImage.rgba.size()),
                 static_cast<long long>(width * height * 4), "odd RGBA size");
    std::cout << "  1x1 and 7x5 PNGs: " << singleBytes.size() << " and " << oddBytes.size()
              << " bytes\n";
}

void testPngAlphaDropped()
{
    LinearImage image;
    image.width = 3;
    image.height = 2;
    image.rgba.assign(image.pixelCount() * 4, 0.0f);
    for (std::size_t pixel = 0; pixel < image.pixelCount(); ++pixel) {
        image.rgba[pixel * 4 + 0] = arcmesh::srgb8ToLinear(static_cast<std::uint8_t>(40 + pixel));
        image.rgba[pixel * 4 + 1] = 0.5f;
        image.rgba[pixel * 4 + 2] = 1.0f;
        image.rgba[pixel * 4 + 3] = 0.25f; // must not reach the file
    }
    const auto path = scratchPath("alpha.png");
    arcmesh::writePng(path, image, PngTransfer::sRGB);
    const auto bytes = readAll(path);
    requireEqual(pngColorType(bytes), 2, "IHDR colour type 2 is 8-bit RGB, with no alpha");
    const auto decoded = arcmesh::readPng(path);
    requireNear(decoded.rgba[3], 1.0, 1e-9, "alpha comes back opaque, not 0.25");
    requireNear(decoded.rgba[1], arcmesh::srgb8ToLinear(188), 1e-6, "green survives alpha loss");
    std::cout << "  alpha dropped: colour type " << static_cast<int>(pngColorType(bytes))
              << ", decoded alpha " << decoded.rgba[3] << '\n';
}

void testPngTransferTags()
{
    const std::array<float, 3> half{0.5f, 0.5f, 0.5f};
    const auto srgbPath = scratchPath("tagged_srgb.png");
    arcmesh::writePngRgb(srgbPath, 1, 1, half.data(), PngTransfer::sRGB, nullptr);
    const auto srgbBytes = readAll(srgbPath);
    require(hasBytes(srgbBytes, "sRGB"), "the sRGB transfer is tagged with an sRGB chunk");
    require(!hasBytes(srgbBytes, "gAMA"), "an sRGB-tagged file carries no gAMA conflict");
    const auto srgbOffset = findOrThrow(srgbBytes, "sRGB");
    requireEqual(readBig32(srgbBytes, srgbOffset - 4), 1, "sRGB chunk length is one byte");
    requireEqual(srgbBytes[srgbOffset + 4], 0, "sRGB rendering intent is perceptual");
    requireEqual(readBig32(srgbBytes, srgbOffset + 5),
                 pngCrc32(srgbBytes.data() + srgbOffset, 5), "sRGB chunk CRC");
    requireEqual(srgbOffset, 37, "the transfer chunk sits directly after the 33-byte IHDR");

    const auto decodedSrgb = arcmesh::readPng(srgbPath);
    const auto storedSrgb =
        static_cast<int>(std::lround(arcmesh::linearToSrgb(0.5) * 255.0));
    requireEqual(storedSrgb, 188, "linear 0.5 encodes to 188 in sRGB");
    requireNear(decodedSrgb.rgba[0], arcmesh::srgb8ToLinear(188), 1e-6,
                "the sRGB file stores 188/255");

    const auto linearPath = scratchPath("tagged_linear.png");
    arcmesh::writePngRgb(linearPath, 1, 1, half.data(), PngTransfer::linear, nullptr);
    const auto linearBytes = readAll(linearPath);
    require(hasBytes(linearBytes, "gAMA"), "the linear transfer is tagged with a gAMA chunk");
    require(!hasBytes(linearBytes, "sRGB"), "a linear-tagged file carries no sRGB chunk");
    const auto gammaOffset = findOrThrow(linearBytes, "gAMA");
    requireEqual(readBig32(linearBytes, gammaOffset - 4), 4, "gAMA chunk length");
    requireEqual(readBig32(linearBytes, gammaOffset + 4), 100000, "gAMA records gamma 1.0");
    requireEqual(readBig32(linearBytes, gammaOffset + 8),
                 pngCrc32(linearBytes.data() + gammaOffset, 8), "gAMA chunk CRC");

    // gAMA 1.0 means the sample already is linear light, so it comes back as
    // 128/255 and not as the sRGB decoding of byte 128.
    const auto fromLinearBytes = arcmesh::decodePngBytes(linearBytes);
    requireNear(fromLinearBytes.rgba[0], 128.0 / 255.0, 1e-6,
                "a gAMA 1.0 file returns its sample unchanged");
    requireNear(fromLinearBytes.rgba[0], 0.5, 1.0 / 255.0,
                "a linear-tagged write/read round trip stays within one 8-bit step");
    require(fromLinearBytes.rgba[0] > arcmesh::srgb8ToLinear(128) + 0.1f,
            "the linear decode is not the sRGB decode of the same byte");
    const auto linearFromFile = arcmesh::readPng(linearPath);
    requireNear(linearFromFile.rgba[0], fromLinearBytes.rgba[0], 0.0,
                "readPng and decodePngBytes agree on a linear-tagged file");
    std::cout << "  transfer tags: sRGB sample 188 (" << srgbBytes.size()
              << " bytes), linear sample 128 (" << linearBytes.size() << " bytes), linear "
                 "decode "
              << fromLinearBytes.rgba[0] << '\n';
}

// The other half of the contract: a linear write must come back as the value that
// was written, within the 8-bit step, for every channel of a whole gradient.
void testPngLinearRoundTrip()
{
    constexpr std::uint32_t width = 11;
    constexpr std::uint32_t height = 6;
    std::vector<float> rgb(static_cast<std::size_t>(width) * height * 3);
    for (std::size_t index = 0; index < rgb.size(); ++index) {
        // Values well away from both ends, where the two transfers differ most.
        rgb[index] = 0.05f + 0.9f * static_cast<float>(index % 97u) / 96.0f;
    }
    const auto path = scratchPath("linear_gradient.png");
    std::size_t clamped = 1;
    arcmesh::writePngRgb(path, width, height, rgb.data(), PngTransfer::linear, &clamped);
    requireEqual(static_cast<long long>(clamped), 0, "a gradient inside [0, 1] clamps nothing");

    const auto bytes = readAll(path);
    require(hasBytes(bytes, "gAMA"), "the linear transfer is visible in the file bytes");
    require(!hasBytes(bytes, "sRGB"), "a linear-tagged file carries no sRGB chunk");
    const auto gammaOffset = findOrThrow(bytes, "gAMA");
    requireEqual(readBig32(bytes, gammaOffset + 4), 100000, "gAMA records gamma 1.0");

    const auto fromFile = arcmesh::readPng(path);
    const auto fromBytes = arcmesh::decodePngBytes(bytes);
    requireEqual(fromFile.width, width, "linear round trip width");
    requireEqual(fromFile.height, height, "linear round trip height");
    std::size_t beyondOneStep = 0;
    std::size_t recoveredMismatches = 0;
    double worst = 0.0;
    for (std::size_t texel = 0; texel < static_cast<std::size_t>(width) * height; ++texel) {
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto original = rgb[texel * 3 + channel];
            const auto actual = fromFile.rgba[texel * 4 + channel];
            worst = std::max(worst, std::fabs(static_cast<double>(actual) - original));
            if (std::fabs(static_cast<double>(actual) - original) > 1.0 / 255.0) {
                ++beyondOneStep;
            }
            // gAMA 1.0 samples come back as the stored byte over 255, so scaling
            // back must land on the byte the encoder quantized to. This is the
            // assertion that proves the sample was not passed through the sRGB
            // table: that would recover a different byte by a wide margin.
            const auto stored = static_cast<long>(std::lround(original * 255.0f));
            if (static_cast<long>(std::lround(actual * 255.0f)) != stored) {
                ++recoveredMismatches;
            }
            if (fromBytes.rgba[texel * 4 + channel] != actual) {
                throw std::runtime_error("byte and file decode disagree on the linear file");
            }
        }
    }
    requireEqual(static_cast<long long>(recoveredMismatches), 0,
                 "every sample comes back as the stored linear byte over 255");
    requireEqual(static_cast<long long>(beyondOneStep), 0,
                 "every channel comes back within one 8-bit step of the linear value written");
    std::cout << "  linear round trip: " << rgb.size() << " channels within 1/255, worst error "
              << worst << ", one quantisation step " << 1.0 / 255.0 << '\n';
}

// An untagged PNG must decode the way the rest of the project reads untagged
// 8-bit samples: as sRGB.
void testPngUntaggedDefault()
{
    const std::array<float, 3> half{0.5f, 0.5f, 0.5f};
    const auto srcPath = scratchPath("tagged_for_strip.png");
    arcmesh::writePngRgb(srcPath, 1, 1, half.data(), PngTransfer::sRGB, nullptr);
    const auto tagged = readAll(srcPath);
    const auto taggedOffset = findOrThrow(tagged, "sRGB");
    const auto length = readBig32(tagged, taggedOffset - 4);
    const auto chunkStart = taggedOffset - 4;
    const auto chunkEnd = chunkStart + 12 + static_cast<std::size_t>(length);
    require(chunkEnd <= tagged.size(), "the sRGB chunk fits in the file");
    std::vector<std::uint8_t> untagged(tagged.begin(), tagged.begin() + chunkStart);
    untagged.insert(untagged.end(), tagged.begin() + chunkEnd, tagged.end());
    require(!hasBytes(untagged, "sRGB"), "the stripped file has no sRGB chunk");

    const auto untaggedPath = scratchPath("untagged.png");
    writeAll(untaggedPath, untagged);
    const auto taggedImage = arcmesh::readPng(srcPath);
    const auto untaggedImage = arcmesh::readPng(untaggedPath);
    requireNear(untaggedImage.rgba[0], taggedImage.rgba[0], 0.0,
                "an untagged file decodes as sRGB, like every other untagged sample here");
    requireNear(untaggedImage.rgba[0], arcmesh::srgb8ToLinear(188), 1e-6,
                "the untagged default is the sRGB table");
    std::cout << "  untagged default: sample decodes to " << untaggedImage.rgba[0]
              << ", equal to the sRGB-tagged file\n";
}

// Splits a written GLB into its JSON text and BIN payload so a test can rebuild
// the container with one deliberate fault.
struct GlbParts {
    std::string json;
    std::vector<std::uint8_t> bin;
};

GlbParts splitGlb(const std::vector<std::uint8_t>& bytes)
{
    requireEqual(readLittle32(bytes, 0), 0x46546C67u, "split: magic");
    requireEqual(readLittle32(bytes, 4), 2, "split: version");
    requireEqual(readLittle32(bytes, 8), static_cast<long long>(bytes.size()), "split: length");
    const auto jsonLength = readLittle32(bytes, 12);
    requireEqual(readLittle32(bytes, 16), 0x4E4F534Au, "split: JSON chunk type");
    GlbParts parts;
    parts.json.assign(reinterpret_cast<const char*>(bytes.data()) + 20, jsonLength);
    while (!parts.json.empty() && parts.json.back() == ' ') {
        parts.json.pop_back();
    }
    const auto binHeader = 20 + static_cast<std::size_t>(jsonLength);
    const auto binLength = readLittle32(bytes, binHeader);
    requireEqual(readLittle32(bytes, binHeader + 4), 0x004E4942u, "split: BIN chunk type");
    parts.bin.assign(bytes.begin() + static_cast<std::ptrdiff_t>(binHeader + 8),
                     bytes.begin() + static_cast<std::ptrdiff_t>(binHeader + 8 + binLength));
    requireEqual(static_cast<long long>(binHeader + 8 + binLength),
                 static_cast<long long>(bytes.size()), "split: BIN chunk ends the file");
    return parts;
}

std::vector<std::uint8_t> frameGlb(const std::string& json, const std::vector<std::uint8_t>& bin,
                                   std::size_t jsonPadding, std::uint8_t jsonPadByte)
{
    const auto jsonLength = json.size() + jsonPadding;
    const auto binLength = (bin.size() + 3) & ~static_cast<std::size_t>(3);
    std::vector<std::uint8_t> bytes;
    pushLittle32(bytes, 0x46546C67u);
    pushLittle32(bytes, 2);
    pushLittle32(bytes, static_cast<std::uint32_t>(12 + 8 + jsonLength + 8 + binLength));
    pushLittle32(bytes, static_cast<std::uint32_t>(jsonLength));
    pushLittle32(bytes, 0x4E4F534Au);
    bytes.insert(bytes.end(), json.begin(), json.end());
    bytes.resize(bytes.size() + jsonPadding, jsonPadByte);
    pushLittle32(bytes, static_cast<std::uint32_t>(binLength));
    pushLittle32(bytes, 0x004E4942u);
    bytes.insert(bytes.end(), bin.begin(), bin.end());
    bytes.resize(bytes.size() + (binLength - bin.size()), 0);
    return bytes;
}

std::size_t findLastBefore(const std::string& text, std::string_view needle, std::size_t before)
{
    const auto found = text.rfind(needle, before);
    if (found == std::string::npos) {
        throw std::runtime_error("missing \"" + std::string(needle) + "\" before offset " +
                                 std::to_string(before));
    }
    return found;
}

long long readIntegerAt(const std::string& text, std::size_t position)
{
    std::size_t end = position;
    while (end < text.size() && text[end] >= '0' && text[end] <= '9') {
        ++end;
    }
    if (end == position) {
        throw std::runtime_error("no integer at offset " + std::to_string(position));
    }
    return std::stoll(text.substr(position, end - position));
}

std::string replaceIntegerAt(const std::string& text, std::size_t position, long long value)
{
    std::size_t end = position;
    while (end < text.size() && text[end] >= '0' && text[end] <= '9') {
        ++end;
    }
    if (end == position) {
        throw std::runtime_error("no integer at offset " + std::to_string(position));
    }
    return text.substr(0, position) + std::to_string(value) + text.substr(end);
}

std::vector<std::uint8_t> frameValidGlb(const std::string& json,
                                        const std::vector<std::uint8_t>& bin)
{
    return frameGlb(json, bin, (4 - json.size() % 4) % 4, 0x20);
}

void testGlbCubeValidates()
{
    const auto fixture = makeCube();
    const auto path = scratchPath("cube.glb");
    GlbExportOptions options;
    options.generator = "ARCMesh test";
    options.metricScale = true;
    options.metresPerUnit = 0.001;
    options.textureSourceIds = {"7", "9"};
    GlbReport report;
    arcmesh::writeGlb(path, fixture.mesh, fixture.layout, fixture.texture, options, &report);

    const auto bytes = readAll(path);
    requireEqual(report.vertices, 8, "report vertices");
    requireEqual(report.triangles, 12, "report triangles");
    requireEqual(report.textureWidth, 4, "report texture width");
    requireEqual(report.textureHeight, 4, "report texture height");
    requireEqual(static_cast<long long>(report.bytes), static_cast<long long>(bytes.size()),
                 "report byte count is the file size");
    require(report.indicesUint16, "12 triangles over 8 vertices fit UINT16 indices");
    require(report.pngBytes != 0 && report.pngBytes < report.bytes, "the PNG is embedded");
    require(report.warnings.empty(), "a complete metric export warns about nothing");

    requireEqual(readLittle32(bytes, 0), 0x46546C67u, "magic");
    requireEqual(readLittle32(bytes, 4), 2, "container version");
    requireEqual(readLittle32(bytes, 8), static_cast<long long>(bytes.size()), "total length");
    requireEqual(readLittle32(bytes, 12) % 4, 0, "JSON chunk length is a multiple of 4");
    requireEqual(readLittle32(bytes, 16), 0x4E4F534Au, "JSON chunk type");

    const auto parts = splitGlb(bytes);
    const auto jsonLength = readLittle32(bytes, 12);
    const auto jsonEnd = 20 + static_cast<std::size_t>(jsonLength);
    std::size_t padding = 0;
    for (std::size_t index = 20 + parts.json.size(); index < jsonEnd; ++index) {
        if (bytes[index] != 0x20) {
            throw std::runtime_error("JSON chunk padding byte " + std::to_string(index) +
                                     " is not a space");
        }
        ++padding;
    }
    require(padding <= 3, "JSON padding stays below one 4-byte word");
    const auto binHeader = jsonEnd;
    const auto binLength = readLittle32(bytes, binHeader);
    requireEqual(binLength % 4, 0, "BIN chunk length is a multiple of 4");
    requireEqual(readLittle32(bytes, binHeader + 4), 0x004E4942u, "BIN chunk type");
    requireEqual(static_cast<long long>(binHeader + 8 + binLength),
                 static_cast<long long>(bytes.size()), "the BIN chunk ends the file");

    requireContains(parts.json, "\"version\":\"2.0\"", "asset version");
    requireContains(parts.json, "\"generator\":\"ARCMesh test\"", "generator is recorded");
    requireContains(parts.json, "\"metric\":true", "the metric flag is recorded");
    requireContains(parts.json, "\"metresPerUnit\":0.001", "metres per unit is recorded");
    requireContains(parts.json, "\"textureSourceIds\":[\"7\",\"9\"]",
                    "texture source ids are recorded");
    requireContains(parts.json, "\"metallicFactor\":0", "albedo is dielectric");
    requireContains(parts.json, "\"roughnessFactor\":1", "albedo roughness");
    requireContains(parts.json, "\"mimeType\":\"image/png\"", "the embedded image is a PNG");
    requireContains(parts.json, "\"wrapS\":33071", "the atlas clamps at the edge");
    requireContains(parts.json, "\"componentType\":5123", "UINT16 indices for a small mesh");
    requireContains(parts.json, "\"mode\":4", "the primitive is a triangle list");

    const auto validation = validateOk(path);
    requireEqual(validation.vertices, 8, "validated vertices");
    requireEqual(validation.triangles, 12, "validated triangles");
    requireEqual(validation.textureWidth, 4, "validated texture width");
    requireEqual(validation.textureHeight, 4, "validated texture height");
    requireEqual(validation.nonFiniteValues, 0, "no non-finite values");
    requireEqual(validation.uvOutOfRange, 0, "no UV leaves [0, 1]");
    requireEqual(static_cast<long long>(validation.majorityOnlyTriangles), 0,
                 "the cube has no majority-only faces");
    require(validation.maxNormalError < 1.0e-6, "normals stay unit in float32");
    std::cout << "  cube GLB: " << bytes.size() << " bytes, " << report.pngBytes
              << " embedded PNG bytes, JSON " << jsonLength << " bytes, padding " << padding
              << ", max normal error " << validation.maxNormalError << '\n';
}

void testGlbGeometryRoundTrip()
{
    const auto fixture = makeCube();
    const auto path = scratchPath("cube_roundtrip.glb");
    arcmesh::writeGlb(path, fixture.mesh, fixture.layout, fixture.texture, {}, nullptr);
    const auto geometry = arcmesh::readGlbGeometry(path);
    requireEqual(static_cast<long long>(geometry.positions.size()), 8, "round-trip vertices");
    requireEqual(static_cast<long long>(geometry.normals.size()), 8, "round-trip normals");
    requireEqual(static_cast<long long>(geometry.uvs.size()), 8, "round-trip UVs");
    requireEqual(static_cast<long long>(geometry.indices.size()), 36, "round-trip indices");

    std::size_t positionMismatches = 0;
    std::size_t uvMismatches = 0;
    double worstNormal = 0.0;
    for (std::size_t index = 0; index < 8; ++index) {
        const auto& atlasVertex = fixture.layout.vertices[index];
        const auto& source = fixture.mesh.vertices[atlasVertex.sourceVertex];
        const auto& position = geometry.positions[index];
        const std::array<double, 3> expected{static_cast<float>(source.position.x),
                                             static_cast<float>(source.position.y),
                                             static_cast<float>(source.position.z)};
        if (position.x != expected[0] || position.y != expected[1] || position.z != expected[2]) {
            ++positionMismatches;
        }
        const auto length = std::sqrt(source.normal.x * source.normal.x +
                                     source.normal.y * source.normal.y +
                                     source.normal.z * source.normal.z);
        const auto& normal = geometry.normals[index];
        worstNormal = std::max(worstNormal, std::fabs(normal.x - source.normal.x / length));
        worstNormal = std::max(worstNormal, std::fabs(normal.y - source.normal.y / length));
        worstNormal = std::max(worstNormal, std::fabs(normal.z - source.normal.z / length));
        if (geometry.uvs[index].u != atlasVertex.uv.u ||
            geometry.uvs[index].v != atlasVertex.uv.v) {
            ++uvMismatches;
        }
    }
    requireEqual(static_cast<long long>(positionMismatches), 0,
                 "positions come back exactly as stored");
    requireEqual(static_cast<long long>(uvMismatches), 0, "UVs come back exactly as stored");
    require(worstNormal < 1.0e-7, "normals come back to float32 precision");

    std::size_t indexMismatches = 0;
    for (std::size_t triangle = 0; triangle < fixture.layout.triangles.size(); ++triangle) {
        for (std::size_t corner = 0; corner < 3; ++corner) {
            if (geometry.indices[triangle * 3 + corner] !=
                fixture.layout.triangles[triangle][corner]) {
                ++indexMismatches;
            }
        }
    }
    requireEqual(static_cast<long long>(indexMismatches), 0, "indices come back exactly");

    const auto referencePath = scratchPath("cube_reference.png");
    arcmesh::writePngRgb(referencePath, fixture.texture.width, fixture.texture.height,
                         fixture.texture.rgb.data(), PngTransfer::sRGB, nullptr);
    const auto reference = readAll(referencePath);
    require(geometry.png == reference, "the embedded PNG is byte-identical to the encoded bake");
    const auto decoded = arcmesh::decodePngBytes(geometry.png);
    requireEqual(decoded.width, 4, "embedded PNG width");
    requireNear(decoded.rgba[0],
                arcmesh::srgb8ToLinear(arcmesh::linearToSrgb8(fixture.texture.rgb[0])), 1e-6,
                "embedded PNG colour");
    std::cout << "  round trip: 8 positions, 36 indices, " << geometry.png.size()
              << " PNG bytes identical, worst normal delta " << worstNormal << '\n';
}

void testGlbUint32Indices()
{
    const auto fixture = makeSphere(320, 220);
    const auto path = scratchPath("sphere.glb");
    GlbExportOptions options;
    options.metricScale = true;
    GlbReport report;
    arcmesh::writeGlb(path, fixture.mesh, fixture.layout, fixture.texture, options, &report);
    requireEqual(static_cast<long long>(report.vertices), 70941, "sphere vertex count");
    requireEqual(static_cast<long long>(report.triangles), 140800, "sphere triangle count");
    require(!report.indicesUint16, "70941 vertices need UINT32 indices");

    const auto bytes = readAll(path);
    const auto parts = splitGlb(bytes);
    requireContains(parts.json, "\"componentType\":5125", "index accessor is UINT32");
    requireContains(parts.json, "\"componentType\":5126", "the vertex accessors stay float32");

    const auto validation = validateOk(path);
    requireEqual(static_cast<long long>(validation.vertices), 70941, "validated vertices");
    requireEqual(static_cast<long long>(validation.triangles), 140800, "validated triangles");
    requireEqual(static_cast<long long>(validation.majorityOnlyTriangles), 0,
                 "the sphere has no majority-only faces under the full scan");
    const auto geometry = arcmesh::readGlbGeometry(path);
    requireEqual(static_cast<long long>(geometry.indices.size()), 422400, "index count");
    requireEqual(geometry.indices[422399], fixture.layout.triangles[140799][2],
                 "the last index round-trips");
    std::cout << "  sphere GLB: " << bytes.size() << " bytes, 70941 vertices, 140800 triangles, "
              << "UINT32 indices\n";
}

// A texel with neither flag is a bake hole, not a gutter texel: it must still be
// reported, and the message must say which of the two states it is.
void testGlbHoleTexelsReported()
{
    auto fixture = makeCube();
    // Vertices 2 and 5 both map to texel (1, 1) of the 4x4 atlas. Clearing valid
    // and leaving gutter at zero makes that texel a hole: the bake observed
    // nothing there and never dilated into it.
    fixture.layout.vertices[2].uv = Uv{0.375f, 0.375f};
    const auto texel = static_cast<std::size_t>(1) * 4 + 1;
    fixture.texture.valid[texel] = 0;
    fixture.texture.gutter[texel] = 0;
    fixture.texture.sampleCount[texel] = 0;
    fixture.texture.rgb[texel * 3 + 0] = 1.0f;
    fixture.texture.rgb[texel * 3 + 1] = 1.0f;
    fixture.texture.rgb[texel * 3 + 2] = 1.0f;

    const auto path = scratchPath("hole.glb");
    GlbExportOptions options;
    options.metricScale = true;
    GlbReport report;
    arcmesh::writeGlb(path, fixture.mesh, fixture.layout, fixture.texture, options, &report);
    requireEqual(static_cast<long long>(report.warnings.size()), 1,
                 "the only warning is the hole");
    requireContains(report.warnings[0], "neither observed nor gutter-filled",
                    "the warning names the hole, not the gutter");
    requireContains(report.warnings[0], "2 of 8 vertices", "the warning counts the vertices");
    requireContains(report.warnings[0], "8 of 12 triangles", "the warning counts the triangles");

    const auto geometry = arcmesh::readGlbGeometry(path);
    const auto decoded = arcmesh::decodePngBytes(geometry.png);
    requireNear(decoded.rgba[texel * 4 + 0], 0.0, 1e-9, "the hole texel is black");
    require(decoded.rgba[2 * 4 + 0] > 0.0f, "an observed texel keeps its colour");
    validateOk(path);
    std::cout << "  hole texel: " << report.warnings[0] << '\n';
}

void testGlbClampWarning()
{
    auto fixture = makeCube();
    fixture.texture.rgb[1] = 2.5f; // one channel of one texel is out of range
    const auto path = scratchPath("clamped.glb");
    GlbReport report;
    arcmesh::writeGlb(path, fixture.mesh, fixture.layout, fixture.texture, {}, &report);
    bool sawClampWarning = false;
    for (const auto& warning : report.warnings) {
        if (warning.find("clamped") != std::string::npos) {
            sawClampWarning = true;
            requireContains(warning, "1 base-colour channel", "the clamp is counted");
        }
    }
    require(sawClampWarning, "an out-of-range bake is reported, not hidden");
    validateOk(path);
    std::cout << "  clamp warning: " << report.warnings.front() << '\n';
}

void testGlbBadMagic()
{
    const auto fixture = makeCube();
    const auto source = scratchPath("magic_source.glb");
    arcmesh::writeGlb(source, fixture.mesh, fixture.layout, fixture.texture, {}, nullptr);
    auto bytes = readAll(source);
    bytes[0] = 'X';
    const auto corrupt = scratchPath("bad_magic.glb");
    writeAll(corrupt, bytes);

    const auto message = requireInvalid(corrupt, "bad magic");
    requireContains(message, "bad magic", "the message names the magic");
    bool threw = false;
    try {
        (void)arcmesh::readGlbGeometry(corrupt);
    } catch (const std::runtime_error& error) {
        threw = true;
        requireContains(std::string(error.what()), "bad magic",
                        "the reader reports the magic instead of returning zeros");
    }
    require(threw, "readGlbGeometry throws on a bad magic");
    std::cout << "  bad magic: " << message.substr(0, message.find('\n')) << '\n';
}

void testGlbUnpaddedJson()
{
    const auto fixture = makeCube();
    const auto source = scratchPath("padding_source.glb");
    arcmesh::writeGlb(source, fixture.mesh, fixture.layout, fixture.texture, {}, nullptr);
    const auto parts = splitGlb(readAll(source));
    // Four zero bytes instead of the spaces the format requires, with the chunk
    // length still a multiple of 4, so only the padding rule can catch it.
    const auto natural = (4 - parts.json.size() % 4) % 4;
    const auto corrupt = scratchPath("unpadded.glb");
    writeAll(corrupt, frameGlb(parts.json, parts.bin, natural + 4, 0x00));
    const auto message = requireInvalid(corrupt, "zero-padded JSON chunk");
    requireContains(message, "JSON chunk padding", "the message names the JSON padding");
    requireContains(message, "0x20", "the message says what was expected");
    std::cout << "  unpadded JSON: " << message.substr(0, message.find('\n')) << '\n';
}

void testGlbAccessorOverflow()
{
    const auto fixture = makeCube();
    const auto source = scratchPath("overflow_source.glb");
    arcmesh::writeGlb(source, fixture.mesh, fixture.layout, fixture.texture, {}, nullptr);
    const auto parts = splitGlb(readAll(source));
    const auto target = parts.json.find("\"target\":34962");
    require(target != std::string::npos, "the POSITION bufferView has a target");
    const auto field = findLastBefore(parts.json, "\"byteLength\":", target);
    const auto json = replaceIntegerAt(parts.json, field + 13, 8);
    const auto corrupt = scratchPath("accessor_overflow.glb");
    writeAll(corrupt, frameValidGlb(json, parts.bin));
    const auto message = requireInvalid(corrupt, "accessor overflow");
    requireContains(message, "overflows its bufferView",
                    "the message names the overflow, not a generic bounds fault");
    std::cout << "  accessor overflow: " << message.substr(0, message.find('\n')) << '\n';
}

void testGlbIndexOutOfRange()
{
    const auto fixture = makeCube();
    const auto source = scratchPath("index_source.glb");
    arcmesh::writeGlb(source, fixture.mesh, fixture.layout, fixture.texture, {}, nullptr);
    const auto parts = splitGlb(readAll(source));
    const auto target = parts.json.find("\"target\":34963");
    require(target != std::string::npos, "the index bufferView has a target");
    const auto field = findLastBefore(parts.json, "\"byteOffset\":", target);
    const auto indexOffset = readIntegerAt(parts.json, field + 13);
    auto bin = parts.bin;
    require(static_cast<std::size_t>(indexOffset) + 2 <= bin.size(),
            "the index block is inside the BIN chunk");
    bin[static_cast<std::size_t>(indexOffset)] = 200;
    bin[static_cast<std::size_t>(indexOffset) + 1] = 0;
    const auto corrupt = scratchPath("index_range.glb");
    writeAll(corrupt, frameValidGlb(parts.json, bin));
    const auto message = requireInvalid(corrupt, "index out of range");
    requireContains(message, "index 200", "the message names the offending index");
    requireContains(message, "out of range", "the message names the fault");
    std::cout << "  index out of range: " << message.substr(0, message.find('\n')) << '\n';
}

void testGlbPngTruncated()
{
    const auto fixture = makeCube();
    const auto source = scratchPath("png_source.glb");
    arcmesh::writeGlb(source, fixture.mesh, fixture.layout, fixture.texture, {}, nullptr);
    const auto parts = splitGlb(readAll(source));
    const auto views = parts.json.find("\"bufferViews\":[");
    require(views != std::string::npos, "the document has bufferViews");
    const auto field = parts.json.find("\"byteLength\":", views);
    const auto pngLength = readIntegerAt(parts.json, field + 13);
    require(pngLength > 60, "the PNG is long enough to cut");
    const auto json = replaceIntegerAt(parts.json, field + 13, pngLength - 40);
    const auto corrupt = scratchPath("png_truncated.glb");
    writeAll(corrupt, frameValidGlb(json, parts.bin));
    const auto message = requireInvalid(corrupt, "truncated PNG bufferView");
    requireContains(message, "image bufferView", "the message names the image");
    requireContains(message, "truncated", "the message names the truncation");
    std::cout << "  truncated PNG: " << message.substr(0, message.find('\n')) << '\n';
}

void testGlbInferredFillPrimitive()
{
    // The watertight policy's labelled fill: the observed cube plus two inferred
    // triangles appended to the mesh, flagged per face, exported as a second primitive.
    auto fixture = makeCube();
    fixture.mesh.triangles = fixture.layout.triangles; // the cube's faces, per the layout
    fixture.mesh.triangles.push_back({0, 1, 2});
    fixture.mesh.triangles.push_back({0, 2, 3});
    std::vector<std::uint8_t> inferred(fixture.mesh.triangles.size(), 0);
    inferred[12] = 1;
    inferred[13] = 1;

    const auto path = scratchPath("fill.glb");
    GlbExportOptions options;
    options.generator = "ARCMesh test";
    options.inferredFaces = &inferred;
    GlbReport report;
    arcmesh::writeGlb(path, fixture.mesh, fixture.layout, fixture.texture, options, &report);
    requireEqual(report.triangles, 12, "the observed primitive keeps 12 triangles");
    requireEqual(report.inferredFaces, 2, "two inferred faces are reported");

    const auto validation = arcmesh::validateGlb(path);
    require(validation.ok, "a two-primitive GLB with a labelled fill validates: " +
                               [&] {
                                   std::string all;
                                   for (const auto& e : validation.errors) {
                                       all += e + "; ";
                                   }
                                   return all;
                               }());

    const auto bytes = readAll(path);
    const auto parts = splitGlb(bytes);
    requireContains(parts.json, "ARCMeshInferredFill", "the fill material is named");
    requireContains(parts.json, "\"inferredFaces\":2", "inferred count is in asset.extras");
    requireContains(parts.json, "\"material\":1", "the fill primitive references material 1");

    // The observed primitive still round-trips exactly.
    const GlbGeometry geometry = arcmesh::readGlbGeometry(path);
    requireEqual(geometry.positions.size(), 8, "observed vertices round trip");
    requireEqual(geometry.indices.size() / 3, 12, "observed triangles round trip");
    // The fill primitive is validated first-class: present, and every fill index
    // inside its own POSITION range.
    require(validation.hasFillPrimitive, "validator reports the fill primitive");
    requireEqual(validation.fillTriangles, 2, "validator counts the fill triangles");
    requireEqual(validation.fillVertices, 6, "fill primitive has 6 cap-local vertices");
    requireEqual(validation.fillIndexOutOfRange, 0, "no fill index out of range");
}

void testGlbFillWithHighSourceIndexValidates()
{
    // Regression for the Blender-caught bug: the fill primitive's indices must be
    // cap-local, so a fill face referencing a source vertex far beyond the fill
    // primitive's own vertex count must still validate (and round-trip).
    auto fixture = makeCube();
    fixture.mesh.vertices.resize(1000, MeshVertex{Vec3{9, 9, 9}, Vec3{0, 0, 1}, 1.0f});
    fixture.mesh.triangles = fixture.layout.triangles;
    fixture.mesh.triangles.push_back({999, 998, 997}); // high source corner indices
    std::vector<std::uint8_t> inferred(fixture.mesh.triangles.size(), 0);
    inferred.back() = 1;
    const auto path = scratchPath("fill-high-index.glb");
    GlbExportOptions options;
    options.inferredFaces = &inferred;
    GlbReport report;
    arcmesh::writeGlb(path, fixture.mesh, fixture.layout, fixture.texture, options, &report);
    requireEqual(report.inferredFaces, 1, "one inferred face");
    const auto validation = arcmesh::validateGlb(path);
    require(validation.ok, "high source index still validates with cap-local fill indices: " +
                               [&] {
                                   std::string all;
                                   for (const auto& e : validation.errors) {
                                       all += e + "; ";
                                   }
                                   return all;
                               }());
    require(validation.hasFillPrimitive, "fill primitive present");
    requireEqual(validation.fillVertices, 3, "one cap triangle = 3 cap vertices");
    requireEqual(validation.fillTriangles, 1, "one cap triangle");
}

void testGlbCorruptFillIndexRejected()
{
    // Corruption regression: a fill index pointing outside the fill primitive's own
    // POSITION range must be rejected natively (Blender's importer fails on it too).
    auto fixture = makeCube();
    fixture.mesh.triangles = fixture.layout.triangles;
    fixture.mesh.triangles.push_back({0, 1, 2});
    std::vector<std::uint8_t> inferred(fixture.mesh.triangles.size(), 0);
    inferred.back() = 1;
    const auto path = scratchPath("fill-corrupt.glb");
    GlbExportOptions options;
    options.inferredFaces = &inferred;
    arcmesh::writeGlb(path, fixture.mesh, fixture.layout, fixture.texture, options, nullptr);
    auto bytes = readAll(path);
    // The fill index buffer is the last bufferView; overwrite its first index with a
    // value far outside the 3-vertex fill POSITION accessor. Resolve the payload
    // offset from the GLB framing (padded JSON chunk length) and the last bufferView's
    // byteOffset.
    const auto parts = splitGlb(bytes);
    const auto doc = parts.json;
    const auto viewsPos = doc.find("\"bufferViews\":[");
    const auto buffersPos = doc.find("\"buffers\":[");
    require(viewsPos != std::string::npos && buffersPos != std::string::npos &&
                viewsPos < buffersPos,
            "bufferViews section present");
    const auto viewsSection = doc.substr(viewsPos, buffersPos - viewsPos);
    const auto lastOff = viewsSection.rfind("\"byteOffset\":");
    require(lastOff != std::string::npos, "last bufferView byteOffset present");
    const auto offBegin = lastOff + 13; // strlen("\"byteOffset\":") == 13
    const auto offEnd = viewsSection.find_first_of(",}", offBegin);
    const auto fillOffset = std::stoull(viewsSection.substr(offBegin, offEnd - offBegin));
    const auto jsonLength = readLittle32(bytes, 12); // padded JSON chunk length
    const auto binHeader = 20 + static_cast<std::size_t>(jsonLength);
    requireEqual(readLittle32(bytes, binHeader + 4), 0x004E4942u, "BIN chunk type at binHeader");
    const auto absolute = binHeader + 8 + fillOffset;
    bytes[absolute + 0] = 0xFF;
    bytes[absolute + 1] = 0xFF;
    bytes[absolute + 2] = 0xFF;
    bytes[absolute + 3] = 0x7F; // 0x7FFFFFFF, way outside 3 vertices
    const auto corruptPath = scratchPath("fill-corrupt-rejected.glb");
    {
        std::ofstream out(corruptPath, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    const auto validation = arcmesh::validateGlb(corruptPath);
    require(!validation.ok, "corrupted fill index must fail validation");
    std::string allErrors;
    for (const auto& e : validation.errors) {
        allErrors += e + "; ";
    }
    require(allErrors.find("primitive 1") != std::string::npos &&
                allErrors.find("outside its POSITION range") != std::string::npos,
            (std::string("the error names primitive 1 and the POSITION range, got: ") +
             allErrors).c_str());
}

void testGlbDeterministic()
{
    const auto fixture = makeCube();
    const auto first = scratchPath("deterministic_a.glb");
    const auto second = scratchPath("deterministic_b.glb");
    arcmesh::writeGlb(first, fixture.mesh, fixture.layout, fixture.texture, {}, nullptr);
    arcmesh::writeGlb(second, fixture.mesh, fixture.layout, fixture.texture, {}, nullptr);
    const auto firstBytes = readAll(first);
    const auto secondBytes = readAll(second);
    require(firstBytes == secondBytes, "the same input writes the same bytes");

    // The embedded PNG must be reproducible on its own too, because the GLB then
    // inherits that stability.
    const auto pngFirst = scratchPath("deterministic_a.png");
    const auto pngSecond = scratchPath("deterministic_b.png");
    arcmesh::writePngRgb(pngFirst, fixture.texture.width, fixture.texture.height,
                         fixture.texture.rgb.data(), PngTransfer::sRGB, nullptr);
    arcmesh::writePngRgb(pngSecond, fixture.texture.width, fixture.texture.height,
                         fixture.texture.rgb.data(), PngTransfer::sRGB, nullptr);
    require(readAll(pngFirst) == readAll(pngSecond), "PNG bytes are deterministic");
    require(firstBytes.size() == secondBytes.size(), "the lengths agree");
    std::cout << "  deterministic: two 1852-byte GLBs and two PNGs byte-identical\n";
}

void testGlbRejectsInvalidInput()
{
    const auto fixture = makeCube();

    auto wrongTexture = fixture;
    wrongTexture.texture.resize(8, 8);
    requireThrow<std::invalid_argument>(
        [&wrongTexture] {
            arcmesh::writeGlb(scratchPath("invalid_size.glb"), wrongTexture.mesh,
                              wrongTexture.layout, wrongTexture.texture, {}, nullptr);
        },
        "a texture whose size does not match the atlas layout is refused");

    auto zeroNormal = fixture;
    zeroNormal.mesh.vertices[0].normal = Vec3{0.0, 0.0, 0.0};
    requireThrow<std::invalid_argument>(
        [&zeroNormal] {
            arcmesh::writeGlb(scratchPath("invalid_normal.glb"), zeroNormal.mesh,
                              zeroNormal.layout, zeroNormal.texture, {}, nullptr);
        },
        "a zero-length normal is refused instead of exported as a unit normal");

    auto strayUv = fixture;
    strayUv.layout.vertices[0].uv = Uv{1.5f, 0.5f};
    requireThrow<std::invalid_argument>(
        [&strayUv] {
            arcmesh::writeGlb(scratchPath("invalid_uv.glb"), strayUv.mesh, strayUv.layout,
                              strayUv.texture, {}, nullptr);
        },
        "a UV outside [0, 1] is refused");

    auto empty = fixture;
    empty.layout.triangles.clear();
    requireThrow<std::invalid_argument>(
        [&empty] {
            arcmesh::writeGlb(scratchPath("invalid_empty.glb"), empty.mesh, empty.layout,
                              empty.texture, {}, nullptr);
        },
        "an empty layout is refused");
    std::cout << "  invalid export inputs: 4 of 4 refused with std::invalid_argument\n";
}

// Two charted quads with a seam between them: chart A's UV rectangle stops before
// the gutter column, chart B's starts after it, and the two boundary vertices that
// meet in space have UVs that land on gutter texels - the arrangement a bake
// produces at every chart seam, because the texel centre under a boundary UV falls
// outside both UV triangles and is therefore padding, not an observation.
struct ChartedPatches {
    Mesh mesh;
    AtlasLayout layout;
    Texture texture;
};

ChartedPatches makeChartedPatches()
{
    ChartedPatches fixture;
    const std::array<Vec3, 8> positions{{{ -1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0},
                                         {-1.0, 1.0, 0.0}, {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
                                         {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0}}};
    fixture.mesh.vertices.resize(positions.size());
    for (std::size_t index = 0; index < positions.size(); ++index) {
        fixture.mesh.vertices[index].position = positions[index];
        fixture.mesh.vertices[index].normal = Vec3{0.0, 0.0, 1.0};
        fixture.mesh.vertices[index].confidence = 1.0f;
    }

    fixture.layout.width = 8;
    fixture.layout.height = 8;
    // Vertex 1 and vertex 4 are the same point in space with different UVs: the
    // duplicated seam vertex the atlas is allowed to make.
    const std::array<Uv, 8> uvs{{Uv{0.05f, 0.05f}, Uv{0.40f, 0.05f}, Uv{0.40f, 0.40f},
                                 Uv{0.05f, 0.40f}, Uv{0.55f, 0.05f}, Uv{0.95f, 0.05f},
                                 Uv{0.95f, 0.40f}, Uv{0.55f, 0.40f}}};
    fixture.layout.vertices.resize(uvs.size());
    for (std::size_t index = 0; index < uvs.size(); ++index) {
        fixture.layout.vertices[index] = AtlasVertex{static_cast<std::uint32_t>(index), uvs[index]};
    }
    fixture.layout.triangles = {{{0, 1, 2}}, {{0, 2, 3}}, {{4, 5, 6}}, {{4, 6, 7}}};
    fixture.layout.triangleArea = {1.0f, 0.5f, 1.0f, 0.5f};
    fixture.layout.charts.resize(2);
    fixture.layout.charts[0].firstTriangle = 0;
    fixture.layout.charts[0].triangleCount = 2;
    fixture.layout.charts[0].rect = {0, 0, 3, 3};
    fixture.layout.charts[0].seedNormal = Vec3{0.0, 0.0, 1.0};
    fixture.layout.charts[1].firstTriangle = 2;
    fixture.layout.charts[1].triangleCount = 2;
    fixture.layout.charts[1].rect = {5, 0, 3, 3};
    fixture.layout.charts[1].seedNormal = Vec3{0.0, 0.0, 1.0};
    fixture.layout.chartTriangles = {0, 1, 2, 3};
    fixture.layout.sourceChart = {0, 0, 1, 1};
    fixture.layout.gutter = 1;
    fixture.layout.duplicateVertices = 2;

    // Observed texels inside the two chart rectangles, one ring of dilation around
    // them, and a hole nowhere.
    fixture.texture.resize(8, 8);
    for (std::uint32_t y = 0; y < 8; ++y) {
        for (std::uint32_t x = 0; x < 8; ++x) {
            const auto texel = fixture.texture.index(x, y);
            const bool inChartA = x < 3 && y < 3;
            const bool inChartB = x > 4 && y < 3;
            const bool inGapColumn = (x == 3 || x == 4) && y < 4;
            const bool inGapRow = y == 3;
            fixture.texture.valid[texel] = (inChartA || inChartB) ? 1 : 0;
            fixture.texture.gutter[texel] =
                (!inChartA && !inChartB && (inGapColumn || inGapRow)) ? 1 : 0;
            // Distinct, never black, and already on the sRGB grid.
            fixture.texture.rgb[texel * 3 + 0] =
                arcmesh::srgb8ToLinear(static_cast<std::uint8_t>(32 + (texel * 7) % 200));
            fixture.texture.rgb[texel * 3 + 1] =
                arcmesh::srgb8ToLinear(static_cast<std::uint8_t>(32 + (texel * 11) % 200));
            fixture.texture.rgb[texel * 3 + 2] =
                arcmesh::srgb8ToLinear(static_cast<std::uint8_t>(32 + (texel * 13) % 200));
            fixture.texture.sourceView[texel] = 0;
            fixture.texture.sampleCount[texel] = fixture.texture.valid[texel];
        }
    }
    return fixture;
}

std::size_t texelUnderUv(const Texture& texture, const Uv& uv)
{
    const auto x = std::min(static_cast<std::uint32_t>(uv.u * static_cast<float>(texture.width)),
                            texture.width - 1);
    const auto y = std::min(static_cast<std::uint32_t>(uv.v * static_cast<float>(texture.height)),
                            texture.height - 1);
    return texture.index(x, y);
}

// A mesh whose vertices only ever land in gutter texels is fine: the dilated colour
// is the right colour, and black would destroy the seam.
void testGlbSeamVerticesKeepGutterColour()
{
    const auto fixture = makeChartedPatches();
    const auto path = scratchPath("gutter_seam.glb");
    GlbExportOptions options;
    options.metricScale = true;
    GlbReport report;
    arcmesh::writeGlb(path, fixture.mesh, fixture.layout, fixture.texture, options, &report);

    requireEqual(static_cast<long long>(report.warnings.size()), 1,
                 "a gutter-only atlas produces one warning, and it is not a hole");
    requireContains(report.warnings[0], "sample a gutter texel",
                    "the warning names the gutter");
    requireContains(report.warnings[0], "6 of 8 vertices", "six of eight vertices are gutter");
    requireContains(report.warnings[0], "4 of 4 triangles touch one", "every triangle touches one");
    for (const auto& warning : report.warnings) {
        if (warning.find("neither observed nor gutter-filled") != std::string::npos) {
            throw std::runtime_error("a gutter texel was reported as a hole: " + warning);
        }
    }

    validateOk(path);
    const auto geometry = arcmesh::readGlbGeometry(path);
    const auto decoded = arcmesh::decodePngBytes(geometry.png);
    requireEqual(static_cast<long long>(decoded.width), 8, "embedded PNG width");
    std::size_t colourMismatches = 0;
    std::size_t blackSamples = 0;
    std::size_t gutterSamples = 0;
    std::size_t observedSamples = 0;
    for (std::size_t vertex = 0; vertex < fixture.layout.vertices.size(); ++vertex) {
        const auto& uv = fixture.layout.vertices[vertex].uv;
        const auto texel = texelUnderUv(fixture.texture, uv);
        require(fixture.texture.valid[texel] != 0 || fixture.texture.gutter[texel] != 0,
                "no vertex of the seam fixture samples a hole");
        if (fixture.texture.valid[texel] != 0) {
            ++observedSamples;
        } else {
            ++gutterSamples;
        }
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const auto expected =
                arcmesh::srgb8ToLinear(arcmesh::linearToSrgb8(fixture.texture.rgb[texel * 3 +
                                                                            channel]));
            if (std::fabs(static_cast<double>(decoded.rgba[texel * 4 + channel]) - expected) >
                1e-6) {
                ++colourMismatches;
            }
            if (decoded.rgba[texel * 4 + channel] == 0.0f) {
                ++blackSamples;
            }
        }
    }
    requireEqual(static_cast<long long>(gutterSamples), 6,
                 "six of the eight vertices land in a gutter texel, seam vertices included");
    requireEqual(static_cast<long long>(observedSamples), 2,
                 "the two interior corners land in observed texels");
    requireEqual(static_cast<long long>(colourMismatches), 0,
                 "every gutter colour survives the export and the read back");
    requireEqual(static_cast<long long>(blackSamples), 0,
                 "no sampled channel is black, so no triangle is exported black");

    // The seam vertices specifically: vertex 1 and vertex 4 are one point in space
    // with two UVs, and both keep a colour.
    const auto seamTexelA = texelUnderUv(fixture.texture, fixture.layout.vertices[1].uv);
    const auto seamTexelB = texelUnderUv(fixture.texture, fixture.layout.vertices[4].uv);
    require(decoded.rgba[seamTexelA * 4 + 0] > 0.01f, "the seam texel of chart A keeps colour");
    require(decoded.rgba[seamTexelB * 4 + 0] > 0.01f, "the seam texel of chart B keeps colour");
    std::cout << "  gutter seam: " << gutterSamples << " gutter-sampled vertices, 0 black "
                 "triangles, 0 colour mismatches\n";
}

// A hole is the other state and must stay distinguishable: the two counts have to
// be readable from the report, not merged into one.
void testGlbGutterAndHoleAreDistinct()
{
    auto fixture = makeChartedPatches();
    // Clear both flags under vertex 6's UV: observed nowhere and never dilated.
    const auto holeTexel = texelUnderUv(fixture.texture, fixture.layout.vertices[6].uv);
    fixture.texture.valid[holeTexel] = 0;
    fixture.texture.gutter[holeTexel] = 0;
    fixture.texture.sampleCount[holeTexel] = 0;
    fixture.texture.rgb[holeTexel * 3 + 0] = 1.0f;
    fixture.texture.rgb[holeTexel * 3 + 1] = 1.0f;
    fixture.texture.rgb[holeTexel * 3 + 2] = 1.0f;

    const auto path = scratchPath("gutter_and_hole.glb");
    GlbExportOptions options;
    options.metricScale = true;
    GlbReport report;
    arcmesh::writeGlb(path, fixture.mesh, fixture.layout, fixture.texture, options, &report);
    requireEqual(static_cast<long long>(report.warnings.size()), 2,
                 "a gutter and a hole are two facts and two warnings");

    std::string gutterWarning;
    std::string holeWarning;
    for (const auto& warning : report.warnings) {
        if (warning.find("sample a gutter texel") != std::string::npos) {
            gutterWarning = warning;
        }
        if (warning.find("neither observed nor gutter-filled") != std::string::npos) {
            holeWarning = warning;
        }
    }
    require(!gutterWarning.empty(), "the gutter count is reported on its own");
    require(!holeWarning.empty(), "the hole count is reported on its own");
    requireContains(gutterWarning, "5 of 8 vertices", "five vertices keep a dilated colour");
    requireContains(holeWarning, "1 of 8 vertices", "one vertex has no colour");
    requireContains(holeWarning, "2 of 4 triangles", "two triangles carry the hole");
    require(gutterWarning != holeWarning, "the two reports are not the same sentence");

    validateOk(path);
    const auto geometry = arcmesh::readGlbGeometry(path);
    const auto decoded = arcmesh::decodePngBytes(geometry.png);
    requireNear(decoded.rgba[holeTexel * 4 + 0], 0.0, 1e-9, "the hole is exported black");
    const auto gutterTexel = texelUnderUv(fixture.texture, fixture.layout.vertices[1].uv);
    require(decoded.rgba[gutterTexel * 4 + 0] > 0.01f,
            "the gutter texel next to it keeps its colour");
    std::cout << "  gutter vs hole: \"" << gutterWarning << "\" / \"" << holeWarning << "\"\n";
}

// One triangle leaves the BIN payload at an offset that is not a multiple of 4,
// so the chunk needs its zero padding and buffer.byteLength must exclude it.
void testGlbBinPadding()
{
    Mesh mesh;
    mesh.vertices.resize(3);
    mesh.vertices[0].position = Vec3{0.0, 0.0, 0.0};
    mesh.vertices[1].position = Vec3{1.0, 0.0, 0.0};
    mesh.vertices[2].position = Vec3{0.0, 1.0, 0.0};
    for (auto& vertex : mesh.vertices) {
        vertex.normal = Vec3{0.0, 0.0, 1.0};
        vertex.confidence = 1.0f;
    }
    AtlasLayout layout;
    layout.width = 2;
    layout.height = 2;
    layout.vertices = {AtlasVertex{0, Uv{0.25f, 0.25f}}, AtlasVertex{1, Uv{0.75f, 0.25f}},
                       AtlasVertex{2, Uv{0.25f, 0.75f}}};
    layout.triangles = {{{0, 1, 2}}};
    Texture texture;
    texture.resize(2, 2);
    for (std::size_t texel = 0; texel < texture.texelCount(); ++texel) {
        texture.rgb[texel * 3 + 0] = 0.2f;
        texture.rgb[texel * 3 + 1] = 0.4f;
        texture.rgb[texel * 3 + 2] = 0.6f;
        texture.valid[texel] = 1;
        texture.sampleCount[texel] = 1;
    }

    const auto path = scratchPath("triangle.glb");
    GlbReport report;
    arcmesh::writeGlb(path, mesh, layout, texture, {}, &report);
    require(report.indicesUint16, "three vertices fit UINT16 indices");
    const auto bytes = readAll(path);
    const auto parts = splitGlb(bytes);
    const std::string_view bufferNeedle = "\"buffers\":[{\"byteLength\":";
    const auto bufferField = parts.json.find(bufferNeedle);
    require(bufferField != std::string::npos, "the document declares its buffer length");
    const auto bufferLength =
        readIntegerAt(parts.json, bufferField + static_cast<std::size_t>(bufferNeedle.size()));
    const auto expectedPadding = (4 - static_cast<std::size_t>(bufferLength) % 4) % 4;
    require(expectedPadding != 0, "this fixture leaves the BIN payload off a 4-byte boundary");
    requireEqual(static_cast<long long>(parts.bin.size()),
                 static_cast<long long>(bufferLength + expectedPadding),
                 "the BIN chunk is the buffer plus its zero padding");
    for (std::size_t index = static_cast<std::size_t>(bufferLength); index < parts.bin.size();
         ++index) {
        requireEqual(parts.bin[index], 0, "BIN padding bytes are zeros");
    }
    const auto validation = validateOk(path);
    requireEqual(validation.triangles, 1, "one validated triangle");
    const auto geometry = arcmesh::readGlbGeometry(path);
    requireEqual(static_cast<long long>(geometry.indices.size()), 3, "three indices");
    requireEqual(geometry.indices[1], 1, "the second index round-trips");
    std::cout << "  BIN padding: payload " << parts.bin.size() << " bytes, buffer "
              << bufferLength << " bytes, " << expectedPadding
              << " zero bytes of chunk padding\n";
}

// --- W68 POSITION min/max float-precision regression ----------------------
// The writer prints POSITION min/max with jsonFloat (9 significant digits).
// Nine digits round-trip a float32, but the decimal parsed as double is not
// the widened float value, so validateGlb must compare extrema after
// rounding the declared JSON number to float (the glTF FLOAT accessor
// precision), with no epsilon. The cube fixtures above cannot catch a
// mismatch there because +/-0.5 and +/-1 are exact in both precisions.

std::string formatFloat9(float value)
{
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::setprecision(9) << value;
    return text.str();
}

Fixture makeOffsetCube(const std::array<double, 3>& centre, const std::array<double, 3>& half)
{
    auto fixture = makeCube();
    for (auto& vertex : fixture.mesh.vertices) {
        const std::array<double, 3> signs{vertex.position.x < 0.0 ? -1.0 : 1.0,
                                          vertex.position.y < 0.0 ? -1.0 : 1.0,
                                          vertex.position.z < 0.0 ? -1.0 : 1.0};
        vertex.position = Vec3{centre[0] + signs[0] * half[0], centre[1] + signs[1] * half[1],
                               centre[2] + signs[2] * half[2]};
    }
    return fixture;
}

std::string replaceExtremumComponent(const std::string& json, bool maximum, std::size_t component,
                                     const std::string& replacement)
{
    const std::string key = maximum ? "\"max\":[" : "\"min\":[";
    auto position = json.find(key);
    require(position != std::string::npos, "the POSITION accessor declares min/max");
    position += key.size();
    for (std::size_t index = 0; index < component; ++index) {
        const auto comma = json.find(',', position);
        require(comma != std::string::npos, "extremum component separator");
        position = comma + 1;
    }
    auto end = position;
    while (end < json.size() &&
           std::string("-0123456789.eE+").find(json[end]) != std::string::npos) {
        ++end;
    }
    require(end > position, "extremum component is a number");
    return json.substr(0, position) + replacement + json.substr(end);
}

std::filesystem::path writeReframed(const std::string& json, const std::vector<std::uint8_t>& bin,
                                    std::string_view name)
{
    const auto path = scratchPath(name);
    writeAll(path, frameValidGlb(json, bin));
    return path;
}

void testGlbNonExactBoundsValidate()
{
    const std::array<double, 3> centre{0.211, -0.173, 0.097};
    const std::array<double, 3> half{0.337, 0.289, 0.413};
    const auto fixture = makeOffsetCube(centre, half);
    const auto path = scratchPath("bounds_nonexact.glb");
    arcmesh::writeGlb(path, fixture.mesh, fixture.layout, fixture.texture, {}, nullptr);

    const auto parts = splitGlb(readAll(path));
    std::string expectedMin = "\"min\":[";
    std::string expectedMax = "\"max\":[";
    bool anyNonExact = false;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const float lo = static_cast<float>(centre[axis] - half[axis]);
        const float hi = static_cast<float>(centre[axis] + half[axis]);
        if (std::stod(formatFloat9(lo)) != static_cast<double>(lo) ||
            std::stod(formatFloat9(hi)) != static_cast<double>(hi)) {
            anyNonExact = true;
        }
        expectedMin += (axis == 0 ? "" : ",") + formatFloat9(lo);
        expectedMax += (axis == 0 ? "" : ",") + formatFloat9(hi);
    }
    expectedMin += ']';
    expectedMax += ']';
    require(anyNonExact, "the fixture extrema are not double-exact, so the test can catch the bug");
    requireContains(parts.json, expectedMin, "writer prints min at 9-digit float precision");
    requireContains(parts.json, expectedMax, "writer prints max at 9-digit float precision");
    validateOk(path);
    std::cout << "  non-exact bounds: " << expectedMin << " / " << expectedMax
              << " validate in float precision\n";
}

void testGlbExtremaTamperRejected()
{
    const std::array<double, 3> centre{0.211, -0.173, 0.097};
    const std::array<double, 3> half{0.337, 0.289, 0.413};
    const auto fixture = makeOffsetCube(centre, half);
    const auto source = scratchPath("bounds_tamper_source.glb");
    arcmesh::writeGlb(source, fixture.mesh, fixture.layout, fixture.texture, {}, nullptr);
    validateOk(source);
    const auto parts = splitGlb(readAll(source));
    const float inf = std::numeric_limits<float>::infinity();
    const float min0 = static_cast<float>(centre[0] - half[0]);
    const float max0 = static_cast<float>(centre[0] + half[0]);
    const float min2 = static_cast<float>(centre[2] - half[2]);
    const float max2 = static_cast<float>(centre[2] + half[2]);
    struct TamperCase {
        bool maximum;
        std::size_t component;
        std::string replacement;
        std::string_view file;
        std::string_view label;
    };
    const std::array<TamperCase, 4> cases{{
        {false, 0, formatFloat9(std::nextafter(min0, inf)), "bounds_min0_ulp.glb",
         "min axis 0 moved one float ULP"},
        {true, 0, formatFloat9(std::nextafter(max0, -inf)), "bounds_max0_ulp.glb",
         "max axis 0 moved one float ULP"},
        {false, 2, formatFloat9(std::nextafter(min2, -inf)), "bounds_min2_ulp.glb",
         "min axis 2 moved one float ULP"},
        {true, 2, formatFloat9(std::nextafter(max2, inf)), "bounds_max2_ulp.glb",
         "max axis 2 moved one float ULP"},
    }};
    for (const auto& tamper : cases) {
        const auto json = replaceExtremumComponent(parts.json, tamper.maximum, tamper.component,
                                                   tamper.replacement);
        const auto corrupt = writeReframed(json, parts.bin, tamper.file);
        const auto message = requireInvalid(corrupt, tamper.label);
        requireContains(message, "POSITION min/max does not match",
                        "the message names the extremum mismatch");
    }
    std::cout << "  extremum tampering: 4 of 4 one-ULP moves rejected\n";
}

void testGlbExtremeBoundsValidate()
{
    const double extent = static_cast<double>(std::numeric_limits<float>::max());
    const auto huge = makeOffsetCube({0.0, 0.0, 0.0}, {extent, extent, extent});
    const auto hugePath = scratchPath("bounds_fltmax.glb");
    arcmesh::writeGlb(hugePath, huge.mesh, huge.layout, huge.texture, {}, nullptr);
    const auto hugeParts = splitGlb(readAll(hugePath));
    const auto top = formatFloat9(std::numeric_limits<float>::max());
    const auto bottom = formatFloat9(-std::numeric_limits<float>::max());
    requireContains(hugeParts.json, "\"min\":[" + bottom + ',' + bottom + ',' + bottom + "]",
                    "writer prints -FLT_MAX at 9-digit float precision");
    requireContains(hugeParts.json, "\"max\":[" + top + ',' + top + ',' + top + "]",
                    "writer prints FLT_MAX at 9-digit float precision");
    validateOk(hugePath);

    const auto tiny = makeOffsetCube({0.0, 0.0, 0.0}, {1.0e-30, 1.0e-30, 1.0e-30});
    const auto tinyPath = scratchPath("bounds_tiny.glb");
    arcmesh::writeGlb(tinyPath, tiny.mesh, tiny.layout, tiny.texture, {}, nullptr);
    validateOk(tinyPath);
    std::cout << "  extreme bounds: FLT_MAX extrema (" << bottom << " .. " << top
              << ") and 1e-30 cube validate\n";
}

void testGlbMalformedExtremaRejected()
{
    const std::array<double, 3> centre{0.211, -0.173, 0.097};
    const std::array<double, 3> half{0.337, 0.289, 0.413};
    const auto fixture = makeOffsetCube(centre, half);
    const auto source = scratchPath("bounds_malformed_source.glb");
    arcmesh::writeGlb(source, fixture.mesh, fixture.layout, fixture.texture, {}, nullptr);
    const auto parts = splitGlb(readAll(source));

    const auto huge = writeReframed(replaceExtremumComponent(parts.json, false, 0, "1e300"),
                                    parts.bin, "bounds_min_1e300.glb");
    requireContains(requireInvalid(huge, "min declared as 1e300"),
                    "POSITION min/max does not match", "a double far beyond float range is rejected");

    const auto unrepresentable =
        writeReframed(replaceExtremumComponent(parts.json, false, 0, "1e999"), parts.bin,
                      "bounds_min_1e999.glb");
    requireContains(requireInvalid(unrepresentable, "min declared as 1e999"),
                    "not representable as a double", "an unrepresentable JSON number is rejected");

    const auto stringy =
        writeReframed(replaceExtremumComponent(parts.json, false, 0, "\"0\""), parts.bin,
                      "bounds_min_string.glb");
    requireContains(requireInvalid(stringy, "min declared as a string"),
                    "not a 3-component number array", "a non-number extremum is rejected");

    const auto underflow =
        writeReframed(replaceExtremumComponent(parts.json, true, 0, "1e-999"), parts.bin,
                      "bounds_max_1e-999.glb");
    requireInvalid(underflow, "max declared as 1e-999");

    const double extent = static_cast<double>(std::numeric_limits<float>::max());
    const auto topFixture = makeOffsetCube({0.0, 0.0, 0.0}, {extent, extent, extent});
    const auto topSource = scratchPath("bounds_top_source.glb");
    arcmesh::writeGlb(topSource, topFixture.mesh, topFixture.layout, topFixture.texture, {},
                      nullptr);
    const auto topParts = splitGlb(readAll(topSource));
    const auto beyond = writeReframed(replaceExtremumComponent(topParts.json, true, 0, "3.5e38"),
                                      topParts.bin, "bounds_max_beyond_fltmax.glb");
    requireContains(requireInvalid(beyond, "max declared beyond the float rounding midpoint"),
                    "POSITION min/max does not match",
                    "a value that rounds to float infinity is rejected, not wrapped to FLT_MAX");
    std::cout << "  malformed extrema: 1e300, 1e999, string, 1e-999 and beyond-FLT_MAX rejected\n";
}

// --- W94 referenced-maximum index width / reserved-value regressions -------
// glTF 2.0 section 3.7.2: an indices accessor MUST NOT contain the component
// type's maximum value (65535 for UINT16, 4294967295 for UINT32; primitive
// restart). Width therefore follows the maximum index actually referenced by
// the triangles, not the atlas capacity: trailing unreferenced vertices must
// not force UINT32, and a referenced 65535 must never be emitted as UINT16.

Fixture makeWideIndexFixture(std::size_t vertexCount, std::uint32_t maxReferenced)
{
    Fixture fixture;
    fixture.mesh.vertices.resize(vertexCount);
    for (std::size_t index = 0; index < vertexCount; ++index) {
        fixture.mesh.vertices[index].position =
            Vec3{10000.0 + static_cast<double>(index % 256u),
                 10000.0 + static_cast<double>(index / 256u), -50.0};
        fixture.mesh.vertices[index].normal = Vec3{0.0, 0.0, 1.0};
        fixture.mesh.vertices[index].confidence = 1.0f;
    }
    fixture.mesh.vertices[0].position = Vec3{0.0, 0.0, 0.0};
    fixture.mesh.vertices[1].position = Vec3{1.0, 0.0, 0.0};
    fixture.mesh.vertices[2].position = Vec3{0.0, 1.0, 0.0};
    fixture.layout.width = 2;
    fixture.layout.height = 2;
    fixture.layout.vertices.resize(vertexCount);
    for (std::size_t index = 0; index < vertexCount; ++index) {
        fixture.layout.vertices[index] = AtlasVertex{
            static_cast<std::uint32_t>(index),
            Uv{(static_cast<float>(index % 251u) + 0.5f) / 251.0f,
               (static_cast<float>(index % 241u) + 0.5f) / 241.0f}};
    }
    fixture.layout.triangles.push_back({0, 1, 2});
    if (maxReferenced >= 3) {
        fixture.mesh.vertices[maxReferenced - 2].position = Vec3{20000.0, 20000.0, 60.0};
        fixture.mesh.vertices[maxReferenced - 1].position = Vec3{20002.0, 20000.0, 60.0};
        fixture.mesh.vertices[maxReferenced].position = Vec3{20001.0, 20002.0, 60.0};
        fixture.layout.triangles.push_back({maxReferenced - 2, maxReferenced - 1, maxReferenced});
    }
    fixture.mesh.triangles = fixture.layout.triangles;
    fixture.texture.resize(2, 2);
    for (std::size_t texel = 0; texel < fixture.texture.texelCount(); ++texel) {
        fixture.texture.rgb[texel * 3 + 0] = 0.25f;
        fixture.texture.rgb[texel * 3 + 1] = 0.5f;
        fixture.texture.rgb[texel * 3 + 2] = 0.75f;
        fixture.texture.valid[texel] = 1;
        fixture.texture.sampleCount[texel] = 1;
    }
    return fixture;
}

void requireReaderThrows(const std::filesystem::path& path, std::string_view needle,
                         std::string_view label)
{
    try {
        (void)arcmesh::readGlbGeometry(path);
    } catch (const std::runtime_error& error) {
        requireContains(std::string(error.what()), needle, label);
        return;
    }
    throw std::runtime_error(std::string(label) + ": readGlbGeometry accepted an invalid GLB");
}

std::size_t primaryIndexByteOffset(const std::string& json)
{
    const auto target = json.find("\"target\":34963");
    require(target != std::string::npos, "the index bufferView has a target");
    const auto field = findLastBefore(json, "\"byteOffset\":", target);
    return static_cast<std::size_t>(readIntegerAt(json, field + 13));
}

std::filesystem::path writePatchedPrimaryIndex(const std::filesystem::path& source,
                                               std::size_t element, std::uint32_t value,
                                               bool uint16, std::string_view name)
{
    const auto parts = splitGlb(readAll(source));
    auto bin = parts.bin;
    const auto offset = primaryIndexByteOffset(parts.json);
    const auto width = uint16 ? std::size_t{2} : std::size_t{4};
    require(offset + element * width + width <= bin.size(),
            "the patched index element is inside the BIN chunk");
    for (std::size_t byte = 0; byte < width; ++byte) {
        bin[offset + element * width + byte] =
            static_cast<std::uint8_t>((value >> (8u * byte)) & 0xFFu);
    }
    return writeReframed(parts.json, bin, name);
}

void testGlbIndexWidthReferencedMaximum()
{
    struct WidthCase {
        std::size_t vertexCount;
        std::uint32_t maxReferenced;
        bool expectUint16;
    };
    const std::array<WidthCase, 7> cases{{
        {65535, 65534, true},   // largest value-safe count
        {65536, 65534, true},   // last vertex unused: still UINT16
        {65536, 65535, false},  // reserved value referenced: UINT32
        {65537, 65535, false},  // reserved value, count past UINT16 range
        {65537, 65536, false},  // index 65536 cannot fit UINT16
        {70000, 65534, true},   // large unused capacity stays UINT16
        {70000, 65535, false},  // large capacity, reserved value referenced
    }};
    for (const auto& widthCase : cases) {
        const auto fixture = makeWideIndexFixture(widthCase.vertexCount, widthCase.maxReferenced);
        const std::string name = "width_" + std::to_string(widthCase.vertexCount) + "_" +
                                 std::to_string(widthCase.maxReferenced) + ".glb";
        const auto path = scratchPath(name);
        GlbReport report;
        arcmesh::writeGlb(path, fixture.mesh, fixture.layout, fixture.texture, {}, &report);
        const std::string label = "count " + std::to_string(widthCase.vertexCount) +
                                  " maxRef " + std::to_string(widthCase.maxReferenced);
        require(report.indicesUint16 == widthCase.expectUint16, label + ": reported index width");
        requireEqual(static_cast<long long>(report.vertices),
                     static_cast<long long>(widthCase.vertexCount), label + ": vertices");
        const auto parts = splitGlb(readAll(path));
        requireContains(parts.json,
                        widthCase.expectUint16 ? "\"componentType\":5123" : "\"componentType\":5125",
                        label + ": index accessor component type");
        validateOk(path);
        const auto geometry = arcmesh::readGlbGeometry(path);
        requireEqual(static_cast<long long>(geometry.positions.size()),
                     static_cast<long long>(widthCase.vertexCount), label + ": round-trip vertices");
        std::size_t mismatches = 0;
        std::size_t reserved = 0;
        for (std::size_t triangle = 0; triangle < fixture.layout.triangles.size(); ++triangle) {
            for (std::size_t corner = 0; corner < 3; ++corner) {
                const auto value = geometry.indices[triangle * 3 + corner];
                if (value != fixture.layout.triangles[triangle][corner]) {
                    ++mismatches;
                }
                if (widthCase.expectUint16 && value == 65535u) {
                    ++reserved;
                }
            }
        }
        requireEqual(static_cast<long long>(mismatches), 0, label + ": indices round-trip");
        requireEqual(static_cast<long long>(reserved), 0,
                     label + ": no reserved value in a UINT16 accessor");
        requireEqual(geometry.indices.back(), widthCase.maxReferenced,
                     label + ": last index is the referenced maximum");
    }
    std::cout << "  index width: 7 count/maxRef cases follow the referenced maximum\n";
}

void testGlbReservedUint16Rejected()
{
    // First element: the unused last vertex duplicates corner 0, so patching
    // element 0 to 65535 is within range and geometry-identical.
    auto fixture = makeWideIndexFixture(65536, 65534);
    fixture.mesh.vertices[65535] = fixture.mesh.vertices[0];
    const auto source = scratchPath("reserved16_source.glb");
    arcmesh::writeGlb(source, fixture.mesh, fixture.layout, fixture.texture, {}, nullptr);
    validateOk(source);
    const auto first = writePatchedPrimaryIndex(source, 0, 65535u, true, "reserved16_first.glb");
    const auto firstMessage = requireInvalid(first, "reserved UINT16 at element 0");
    requireContains(firstMessage, "reserved UINT16", "the message names the reserved value");
    requireContains(firstMessage, "element 0", "the message names the element");
    requireReaderThrows(first, "reserved UINT16", "reader rejects reserved UINT16 at element 0");

    // Late element beyond the first-64 winding window (slot 89, element 267):
    // reserved rejection must cover every element, not only the winding check.
    auto strip = makeWideIndexFixture(65536, 65534);
    strip.layout.triangles.clear();
    for (std::uint32_t triangle = 0; triangle < 90; ++triangle) {
        const auto base = static_cast<double>(triangle) * 4.0;
        const auto a = 3u * triangle;
        strip.mesh.vertices[a + 0].position = Vec3{base, 0.0, 0.0};
        strip.mesh.vertices[a + 1].position = Vec3{base + 1.0, 0.0, 0.0};
        strip.mesh.vertices[a + 2].position = Vec3{base, 1.0, 0.0};
        strip.layout.triangles.push_back({a, a + 1, a + 2});
    }
    strip.mesh.triangles = strip.layout.triangles;
    strip.mesh.vertices[65535] = strip.mesh.vertices[3u * 89u];
    const auto stripSource = scratchPath("reserved16_late_source.glb");
    arcmesh::writeGlb(stripSource, strip.mesh, strip.layout, strip.texture, {}, nullptr);
    validateOk(stripSource);
    const auto late = writePatchedPrimaryIndex(stripSource, 267, 65535u, true,
                                               "reserved16_late.glb");
    const auto lateMessage = requireInvalid(late, "reserved UINT16 at element 267");
    requireContains(lateMessage, "reserved UINT16", "the late message names the reserved value");
    requireContains(lateMessage, "element 267", "the late message names the element");
    requireReaderThrows(late, "reserved UINT16", "reader rejects reserved UINT16 at element 267");
    std::cout << "  reserved UINT16: rejected at elements 0 and 267 by validator and reader\n";
}

void testGlbReservedUint32Rejected()
{
    const auto fixture = makeWideIndexFixture(65537, 65536);
    const auto source = scratchPath("reserved32_source.glb");
    GlbReport report;
    arcmesh::writeGlb(source, fixture.mesh, fixture.layout, fixture.texture, {}, &report);
    require(!report.indicesUint16, "maxRef 65536 uses UINT32 indices");
    validateOk(source);
    const auto corrupt =
        writePatchedPrimaryIndex(source, 0, 4294967295u, false, "reserved32_max.glb");
    const auto message = requireInvalid(corrupt, "reserved UINT32 maximum");
    requireContains(message, "reserved UINT32", "the message names the reserved UINT32 value");
    requireContains(message, "4294967295", "the message names the maximum");
    requireReaderThrows(corrupt, "reserved UINT32", "reader rejects reserved UINT32 maximum");
    std::cout << "  reserved UINT32: 4294967295 rejected by validator and reader\n";
}

void testGlbIndexComponentTypeAgreement()
{
    // A float index accessor: the validator rejects the component type, and
    // the reader must reject it too instead of reading the bits as integers.
    const auto wide = makeWideIndexFixture(65537, 65536);
    const auto wideSource = scratchPath("component_type_source.glb");
    arcmesh::writeGlb(wideSource, wide.mesh, wide.layout, wide.texture, {}, nullptr);
    validateOk(wideSource);
    const auto wideParts = splitGlb(readAll(wideSource));
    const std::string primaryNeedle = "{\"bufferView\":4,\"componentType\":";
    const auto primaryField = wideParts.json.find(primaryNeedle);
    require(primaryField != std::string::npos, "the primary index accessor is present");
    const auto floatJson = replaceIntegerAt(wideParts.json, primaryField + primaryNeedle.size(),
                                            5126);
    const auto floatPath = writeReframed(floatJson, wideParts.bin, "index_float_component.glb");
    const auto floatMessage = requireInvalid(floatPath, "float index component type");
    requireContains(floatMessage, "neither UINT16 nor UINT32",
                    "the message names the permitted index component types");
    requireReaderThrows(floatPath, "neither UINT16 nor UINT32",
                        "reader rejects a float index accessor");

    // The inferred-fill primitive keeps its own contract in both paths: its
    // indices are a SCALAR uint32 accessor (the writer emits cap-local uint32
    // fill indices regardless of the main primitive width).
    auto fillFixture = makeCube();
    fillFixture.mesh.triangles = fillFixture.layout.triangles;
    fillFixture.mesh.triangles.push_back({0, 1, 2});
    std::vector<std::uint8_t> inferred(fillFixture.mesh.triangles.size(), 0);
    inferred.back() = 1;
    const auto fillSource = scratchPath("component_fill_source.glb");
    GlbExportOptions options;
    options.inferredFaces = &inferred;
    arcmesh::writeGlb(fillSource, fillFixture.mesh, fillFixture.layout, fillFixture.texture,
                      options, nullptr);
    validateOk(fillSource);
    const auto fillParts = splitGlb(readAll(fillSource));
    const std::string fillNeedle = "{\"bufferView\":7,\"componentType\":";
    const auto fillField = fillParts.json.find(fillNeedle);
    require(fillField != std::string::npos, "the fill index accessor is present");
    const auto fill16Json = replaceIntegerAt(fillParts.json, fillField + fillNeedle.size(), 5123);
    const auto fill16Path = writeReframed(fill16Json, fillParts.bin, "fill_uint16_component.glb");
    const auto fillMessage = requireInvalid(fill16Path, "uint16 fill component type");
    requireContains(fillMessage, "primitive 1 indices must be a SCALAR uint32",
                    "the fill message names its uint32 contract");
    requireReaderThrows(fill16Path, "primitive 1 indices must be a SCALAR uint32",
                        "reader rejects a uint16 fill index accessor");
    std::cout << "  component types: float primary and uint16 fill rejected by both paths\n";
}

void testGlbWideIndicesWithInferredFill()
{
    // Main primitive crosses to UINT32 at maxRef 65535; the labelled fill is
    // unaffected (cap-local uint32 indices over its own 3 vertices).
    auto fixture = makeWideIndexFixture(65536, 65535);
    fixture.mesh.triangles.push_back({65535, 65534, 65533});
    std::vector<std::uint8_t> inferred(fixture.mesh.triangles.size(), 0);
    inferred.back() = 1;
    const auto path = scratchPath("wide_fill.glb");
    GlbExportOptions options;
    options.inferredFaces = &inferred;
    GlbReport report;
    arcmesh::writeGlb(path, fixture.mesh, fixture.layout, fixture.texture, options, &report);
    require(!report.indicesUint16, "maxRef 65535 crosses the main primitive to UINT32");
    requireEqual(static_cast<long long>(report.inferredFaces), 1, "one inferred fill face");
    const auto validation = validateOk(path);
    require(validation.hasFillPrimitive, "validator reports the fill primitive");
    requireEqual(static_cast<long long>(validation.fillVertices), 3, "fill cap vertices");
    requireEqual(static_cast<long long>(validation.fillTriangles), 1, "fill cap triangles");
    const auto geometry = arcmesh::readGlbGeometry(path);
    requireEqual(geometry.indices[5], 65535,
                 "65535 is a legitimate index value in a UINT32 accessor");
    const auto parts = splitGlb(readAll(path));
    requireContains(parts.json, "\"bufferView\":7,\"componentType\":5125",
                    "the fill indices stay uint32");

    // Unused-large main primitive stays UINT16 and its fill is still labelled.
    auto unused = makeWideIndexFixture(70000, 65534);
    unused.mesh.triangles.push_back({69999, 69998, 69997});
    std::vector<std::uint8_t> unusedInferred(unused.mesh.triangles.size(), 0);
    unusedInferred.back() = 1;
    const auto unusedPath = scratchPath("wide_unused_fill.glb");
    GlbExportOptions unusedOptions;
    unusedOptions.inferredFaces = &unusedInferred;
    GlbReport unusedReport;
    arcmesh::writeGlb(unusedPath, unused.mesh, unused.layout, unused.texture, unusedOptions,
                      &unusedReport);
    require(unusedReport.indicesUint16, "unused-large main primitive stays UINT16");
    requireEqual(static_cast<long long>(unusedReport.inferredFaces), 1,
                 "one inferred fill face over a wide atlas");
    const auto unusedValidation = validateOk(unusedPath);
    require(unusedValidation.hasFillPrimitive, "validator reports the wide fill primitive");
    requireEqual(static_cast<long long>(unusedValidation.fillTriangles), 1,
                 "wide fill cap triangles");
    (void)arcmesh::readGlbGeometry(unusedPath);
    std::cout << "  wide fill: UINT32-crossing and unused-large UINT16 fills validate\n";
}

// --- W96 full-scan winding / majority diagnostic / malformed-count regressions ---
// The validator previously checked summed winding only in the first 64 primary
// triangles, so a sum-failing face at slot 64 or the last slot validated clean.
// Majority-only faces (fewer than 2 positive packed dots, sum > 0) are the
// W95 repair's second predicate: a legacy file carrying one is structurally
// valid, so it must stay ok and be reported only through the majority-only
// diagnostic count. Degenerate faces are skipped entirely.

Vec3 w96NormalWithDotZ(double z)
{
    const double x = std::sqrt(std::max(0.0, 1.0 - z * z));
    return Vec3{(z == 1.0 || z == -1.0) ? 0.0 : x, 0.0, z};
}

enum class W96FaceKind { pass, sumFail, majorityOnly, degenerateOpposed, passingOneNegative };

Fixture makeW96Strip(std::size_t triangleCount, std::size_t specialSlot, W96FaceKind kind)
{
    Fixture fixture;
    fixture.layout.width = 2;
    fixture.layout.height = 2;
    for (std::size_t slot = 0; slot < triangleCount; ++slot) {
        const double x = static_cast<double>(slot) * 4.0;
        std::array<Vec3, 3> positions{Vec3{x, 0.0, 0.0}, Vec3{x + 1.0, 0.0, 0.0},
                                      Vec3{x, 1.0, 0.0}};
        std::array<Vec3, 3> normals{Vec3{0.0, 0.0, 1.0}, Vec3{0.0, 0.0, 1.0},
                                    Vec3{0.0, 0.0, 1.0}};
        if (slot == specialSlot) {
            switch (kind) {
            case W96FaceKind::sumFail:
                normals = {Vec3{0.0, 0.0, -1.0}, Vec3{0.0, 0.0, -1.0}, Vec3{0.0, 0.0, -1.0}};
                break;
            case W96FaceKind::majorityOnly:
                normals = {w96NormalWithDotZ(-0.1), w96NormalWithDotZ(-0.1), Vec3{0.0, 0.0, 1.0}};
                break;
            case W96FaceKind::degenerateOpposed:
                positions = {Vec3{x, 0.0, 0.0}, Vec3{x + 1.0, 0.0, 0.0}, Vec3{x + 2.0, 0.0, 0.0}};
                normals = {Vec3{0.0, 0.0, -1.0}, Vec3{0.0, 0.0, -1.0}, Vec3{0.0, 0.0, -1.0}};
                break;
            case W96FaceKind::passingOneNegative:
                normals = {w96NormalWithDotZ(-0.2), w96NormalWithDotZ(0.2), Vec3{0.0, 0.0, 1.0}};
                break;
            case W96FaceKind::pass:
                break;
            }
        }
        const auto base = static_cast<std::uint32_t>(fixture.mesh.vertices.size());
        for (std::size_t corner = 0; corner < 3; ++corner) {
            const auto index = fixture.mesh.vertices.size();
            fixture.mesh.vertices.push_back(MeshVertex{positions[corner], normals[corner], 1.0f});
            fixture.layout.vertices.push_back(AtlasVertex{
                static_cast<std::uint32_t>(index),
                Uv{(static_cast<float>(index % 251u) + 0.5f) / 251.0f,
                   (static_cast<float>((index / 251u) % 241u) + 0.5f) / 241.0f}});
        }
        fixture.layout.triangles.push_back({base, base + 1, base + 2});
    }
    fixture.mesh.triangles = fixture.layout.triangles;
    fixture.texture.resize(2, 2);
    for (std::size_t texel = 0; texel < fixture.texture.texelCount(); ++texel) {
        fixture.texture.rgb[texel * 3 + 0] = 0.25f;
        fixture.texture.rgb[texel * 3 + 1] = 0.5f;
        fixture.texture.rgb[texel * 3 + 2] = 0.75f;
        fixture.texture.valid[texel] = 1;
        fixture.texture.sampleCount[texel] = 1;
    }
    return fixture;
}

std::filesystem::path writeW96Strip(std::string_view name, std::size_t triangleCount,
                                    std::size_t specialSlot, W96FaceKind kind)
{
    const auto fixture = makeW96Strip(triangleCount, specialSlot, kind);
    const auto path = scratchPath(name);
    arcmesh::writeGlb(path, fixture.mesh, fixture.layout, fixture.texture, {}, nullptr);
    return path;
}

void testGlbWindingSlot63()
{
    const auto path = writeW96Strip("w96_slot63.glb", 70, 63, W96FaceKind::sumFail);
    const auto message = requireInvalid(path, "sum-failing triangle at slot 63");
    requireContains(message, "triangle 63 winds against its vertex normals",
                    "the message names slot 63");
}

void testGlbWindingSlot64()
{
    const auto path = writeW96Strip("w96_slot64.glb", 70, 64, W96FaceKind::sumFail);
    const auto message = requireInvalid(path, "sum-failing triangle at slot 64");
    requireContains(message, "triangle 64 winds against its vertex normals",
                    "the message names slot 64 outside the old first-64 window");
}

void testGlbWindingLastSlot()
{
    const auto path = writeW96Strip("w96_last.glb", 93, 92, W96FaceKind::sumFail);
    const auto message = requireInvalid(path, "sum-failing triangle at the last slot");
    requireContains(message, "triangle 92 winds against its vertex normals",
                    "the message names the last slot");
}

void testGlbMajorityOnlyValidates()
{
    const auto path = writeW96Strip("w96_majority_only.glb", 3, 1, W96FaceKind::majorityOnly);
    const auto validation = validateOk(path);
    requireEqual(static_cast<long long>(validation.triangles), 3, "majority-only triangles");
    requireEqual(static_cast<long long>(validation.majorityOnlyTriangles), 1,
                 "one majority-only face is counted as a diagnostic, not an error");
    (void)arcmesh::readGlbGeometry(path);
    std::cout << "  majority-only legacy face: structurally valid, validator ok\n";
}

void testGlbMajorityOnlyLateCounted()
{
    const auto path = writeW96Strip("w96_majority_late.glb", 75, 70, W96FaceKind::majorityOnly);
    const auto validation = validateOk(path);
    requireEqual(static_cast<long long>(validation.majorityOnlyTriangles), 1,
                 "a majority-only face past slot 64 is counted and still validates");
}

void testGlbPassingOneNegativeNotCounted()
{
    const auto path =
        writeW96Strip("w96_passing_negative.glb", 5, 2, W96FaceKind::passingOneNegative);
    const auto validation = validateOk(path);
    requireEqual(static_cast<long long>(validation.majorityOnlyTriangles), 0,
                 "a passing face with one negative corner is not majority-only");
}

void testGlbSumFailureStillCountsMajorityOnly()
{
    // Slot 0 fails the summed predicate (the error, first failing slot);
    // slot 2 is majority-only. The diagnostic count is completed over the
    // whole scan, so it still reports the majority-only face.
    auto fixture = makeW96Strip(5, 0, W96FaceKind::sumFail);
    fixture.mesh.vertices[6].normal = w96NormalWithDotZ(-0.1);
    fixture.mesh.vertices[7].normal = w96NormalWithDotZ(-0.1);
    fixture.mesh.vertices[8].normal = Vec3{0.0, 0.0, 1.0};
    const auto path = scratchPath("w96_sum_and_majority.glb");
    arcmesh::writeGlb(path, fixture.mesh, fixture.layout, fixture.texture, {}, nullptr);
    const auto validation = arcmesh::validateGlb(path);
    require(!validation.ok, "a summed-winding failure rejects the file");
    requireContains(joinErrors(validation.errors), "triangle 0 winds against its vertex normals",
                    "the first summed failure is the error");
    requireEqual(static_cast<long long>(validation.majorityOnlyTriangles), 1,
                 "the majority-only diagnostic is counted despite the summed failure");
}

void testGlbDegenerateLateSkipped()
{
    const auto path = writeW96Strip("w96_degenerate_late.glb", 70, 69, W96FaceKind::degenerateOpposed);
    const auto validation = validateOk(path);
    requireEqual(static_cast<long long>(validation.majorityOnlyTriangles), 0,
                 "a degenerate face is counted by neither predicate");
    std::cout << "  degenerate opposed face at slot 69: skipped, validator ok\n";
}

std::filesystem::path writePatchedPrimaryIndexCount(const std::filesystem::path& source,
                                                    long long newCount, bool patchFirstBad,
                                                    std::string_view name)
{
    const auto parts = splitGlb(readAll(source));
    const auto accessor = parts.json.find("{\"bufferView\":4,\"componentType\":");
    require(accessor != std::string::npos, "the primary index accessor is present");
    const auto countField = parts.json.find("\"count\":", accessor);
    require(countField != std::string::npos, "the primary index count is present");
    const auto json = replaceIntegerAt(parts.json, countField + 8, newCount);
    auto bin = parts.bin;
    if (patchFirstBad) {
        const auto offset = primaryIndexByteOffset(parts.json);
        require(offset + 2 <= bin.size(), "the patched first index is inside the BIN chunk");
        bin[offset + 0] = 200;
        bin[offset + 1] = 0;
    }
    return writeReframed(json, bin, name);
}

void testGlbMalformedPrimaryCounts()
{
    const auto fixture = makeCube();
    const auto source = scratchPath("w96_count_source.glb");
    arcmesh::writeGlb(source, fixture.mesh, fixture.layout, fixture.texture, {}, nullptr);
    validateOk(source);

    const auto trailing1 = writePatchedPrimaryIndexCount(source, 34, false, "w96_count34.glb");
    const auto message34 = requireInvalid(trailing1, "index count 34 (one trailing index)");
    requireContains(message34, "index count 34 is not a multiple of 3",
                    "the message names the malformed count 34");
    requireReaderThrows(trailing1, "index count 34 is not a multiple of 3",
                        "reader rejects one trailing index");

    const auto trailing2 = writePatchedPrimaryIndexCount(source, 35, false, "w96_count35.glb");
    const auto message35 = requireInvalid(trailing2, "index count 35 (two trailing indices)");
    requireContains(message35, "index count 35 is not a multiple of 3",
                    "the message names the malformed count 35");
    requireReaderThrows(trailing2, "index count 35 is not a multiple of 3",
                        "reader rejects two trailing indices");

    const auto empty = writePatchedPrimaryIndexCount(source, 0, false, "w96_count0.glb");
    const auto message0 = requireInvalid(empty, "zero primary indices");
    requireContains(message0, "the primitive has no triangles",
                    "the message names the empty primitive");
    requireReaderThrows(empty, "the primitive has no triangles",
                        "reader rejects an empty primitive");

    // Count precedence: the malformed count is reported before any index-value
    // error, in both paths (the first element is also out of range here).
    const auto badBoth = writePatchedPrimaryIndexCount(source, 34, true, "w96_count34_bad.glb");
    const auto messageBoth = requireInvalid(badBoth, "malformed count plus bad first index");
    requireContains(messageBoth, "index count 34 is not a multiple of 3",
                    "the count error precedes the index-value error");
    require(messageBoth.find("index 200") == std::string::npos,
            "the count error is not masked by the index-value error");
    requireReaderThrows(badBoth, "index count 34 is not a multiple of 3",
                        "reader reports the count before the index value");
    std::cout << "  malformed primary counts: 34, 35 and 0 rejected by validator and reader\n";
}

template <class Action>
void run(std::string_view name, Action action)
{
    action();
    std::cout << "PASS " << name << std::endl;
}

} // namespace

int main()
{
    try {
        run("png gradient round trip, byte and file decode agree", testPngGradientRoundTrip);
        run("png clamping is counted", testPngClamping);
        run("png 1x1 and odd sizes", testPngSizes);
        run("png alpha dropped", testPngAlphaDropped);
        run("png transfer tags sRGB and gAMA", testPngTransferTags);
        run("png linear round trip within 1/255", testPngLinearRoundTrip);
        run("png untagged default is sRGB", testPngUntaggedDefault);
        run("glb cube validates", testGlbCubeValidates);
        run("glb geometry round trip", testGlbGeometryRoundTrip);
        run("glb UINT32 indices", testGlbUint32Indices);
        run("glb hole texels are reported", testGlbHoleTexelsReported);
        run("glb seam vertices keep their gutter colour", testGlbSeamVerticesKeepGutterColour);
        run("glb gutter and hole counts are distinct", testGlbGutterAndHoleAreDistinct);
        run("glb clamped bake is reported", testGlbClampWarning);
        run("glb inferred fill primitive validates and is labelled", testGlbInferredFillPrimitive);
        run("glb fill with high source index validates (cap-local)", testGlbFillWithHighSourceIndexValidates);
        run("glb corrupt fill index rejected natively", testGlbCorruptFillIndexRejected);
        run("glb output is byte-identical when written twice", testGlbDeterministic);
        run("glb refuses invalid export inputs", testGlbRejectsInvalidInput);
        run("glb BIN chunk padding", testGlbBinPadding);
        run("glb non-exact float bounds validate (W68)", testGlbNonExactBoundsValidate);
        run("glb 1-ULP extremum tampering rejected (W68)", testGlbExtremaTamperRejected);
        run("glb FLT_MAX and tiny bounds validate (W68)", testGlbExtremeBoundsValidate);
        run("glb malformed extrema rejected (W68)", testGlbMalformedExtremaRejected);
        run("glb index width follows referenced maximum (W94)", testGlbIndexWidthReferencedMaximum);
        run("glb reserved UINT16 rejected first and late (W94)", testGlbReservedUint16Rejected);
        run("glb reserved UINT32 maximum rejected (W94)", testGlbReservedUint32Rejected);
        run("glb index component types agree validator/reader (W94)", testGlbIndexComponentTypeAgreement);
        run("glb wide indices with inferred fill (W94)", testGlbWideIndicesWithInferredFill);
        run("glb malformed primary index counts (W96)", testGlbMalformedPrimaryCounts);
        run("glb summed winding at slot 63 (W96)", testGlbWindingSlot63);
        run("glb summed winding at slot 64 (W96)", testGlbWindingSlot64);
        run("glb summed winding at last slot (W96)", testGlbWindingLastSlot);
        run("glb majority-only legacy face validates (W96)", testGlbMajorityOnlyValidates);
        run("glb majority-only late face counted (W96)", testGlbMajorityOnlyLateCounted);
        run("glb passing one-negative face not counted (W96)", testGlbPassingOneNegativeNotCounted);
        run("glb summed failure still counts majority-only (W96)", testGlbSumFailureStillCountsMajorityOnly);
        run("glb degenerate late face skipped (W96)", testGlbDegenerateLateSkipped);
        run("corruption: bad magic", testGlbBadMagic);
        run("corruption: JSON chunk not padded", testGlbUnpaddedJson);
        run("corruption: accessor overflows its bufferView", testGlbAccessorOverflow);
        run("corruption: index out of range", testGlbIndexOutOfRange);
        run("corruption: PNG bufferView truncated", testGlbPngTruncated);
        std::cout << "All GLB export tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "GLB export test failed: " << error.what() << '\n';
        return 1;
    }
}
