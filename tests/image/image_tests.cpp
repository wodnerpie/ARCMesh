#include "image/color.h"
#include "image/decode.h"
#include "image/orientation.h"
#include "image/pyramid.h"
#include "image/tile_cache.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::DecodedImage;
using arcmesh::LinearImage;
using arcmesh::Pyramid;
using arcmesh::Tile;
using arcmesh::TileCache;
using arcmesh::TileKey;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void requireNear(float actual, float expected, float tolerance, std::string_view message)
{
    if (std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error(std::string(message) + " (actual " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected) + ")");
    }
}

template <class Error, class Action>
void expectThrow(Action action, std::string_view message)
{
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(std::string(message));
}

LinearImage makeImage(std::uint32_t width, std::uint32_t height)
{
    LinearImage image;
    image.width = width;
    image.height = height;
    image.rgba.resize(image.pixelCount() * 4);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            auto* pixel = image.pixel(x, y);
            pixel[0] = static_cast<float>(x + 10 * y);
            pixel[1] = 0.0f;
            pixel[2] = 0.0f;
            pixel[3] = 1.0f;
        }
    }
    return image;
}

void testColor()
{
    require(arcmesh::srgb8ToLinear(0) == 0.0f, "sRGB black must map to zero.");
    require(arcmesh::srgb8ToLinear(255) == 1.0f, "sRGB white must map to one.");
    requireNear(arcmesh::srgb8ToLinear(128), 0.2158605f, 1e-6f, "sRGB 128 linear value.");
    requireNear(arcmesh::srgbToLinear(0.04045f), 0.0031308f, 1e-7f, "sRGB toe boundary.");
    requireNear(arcmesh::linearToSrgb(0.5f), 0.735357f, 1e-5f, "linear 0.5 encoded value.");
    requireNear(arcmesh::srgb16ToLinear(65535), 1.0f, 0.0f, "16-bit sRGB white.");
    for (int value = 0; value <= 255; ++value) {
        require(arcmesh::linearToSrgb8(arcmesh::srgb8ToLinear(static_cast<std::uint8_t>(value))) ==
                    value,
                "8-bit sRGB round trip changed a code value.");
    }
    for (const std::uint16_t value : {std::uint16_t{0}, std::uint16_t{1}, std::uint16_t{32768},
                                      std::uint16_t{65535}}) {
        require(arcmesh::linearToSrgb16(arcmesh::srgb16ToLinear(value)) == value,
                "16-bit sRGB round trip changed a code value.");
    }
    for (const float value : {0.01f, 0.1f, 0.45f, 0.9f}) {
        requireNear(arcmesh::srgbToLinear(arcmesh::linearToSrgb(value)), value, 1e-5f,
                    "sRGB transfer round trip.");
    }
}

void testOrientation()
{
    LinearImage source;
    source.width = 3;
    source.height = 2;
    source.rgba.resize(source.pixelCount() * 4);
    for (std::uint32_t y = 0; y < source.height; ++y) {
        for (std::uint32_t x = 0; x < source.width; ++x) {
            auto* pixel = source.pixel(x, y);
            pixel[0] = static_cast<float>(y * source.width + x);
            pixel[1] = 0.0f;
            pixel[2] = 0.0f;
            pixel[3] = 1.0f;
        }
    }
    const std::array<std::vector<std::vector<std::uint32_t>>, 8> expected = {{
        {{0, 1, 2}, {3, 4, 5}},
        {{2, 1, 0}, {5, 4, 3}},
        {{5, 4, 3}, {2, 1, 0}},
        {{3, 4, 5}, {0, 1, 2}},
        {{0, 3}, {1, 4}, {2, 5}},
        {{3, 0}, {4, 1}, {5, 2}},
        {{5, 2}, {4, 1}, {3, 0}},
        {{2, 5}, {1, 4}, {0, 3}},
    }};

    for (std::uint16_t orientation = 1; orientation <= 8; ++orientation) {
        const auto& rows = expected[orientation - 1];
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        arcmesh::orientedSize(3, 2, orientation, width, height);
        require(width == rows[0].size() && height == rows.size(),
                "Oriented dimensions are wrong.");
        const auto image = arcmesh::applyOrientation(source, orientation);
        require(image.width == width && image.height == height,
                "Oriented image dimensions are wrong.");
        for (std::uint32_t y = 0; y < height; ++y) {
            for (std::uint32_t x = 0; x < width; ++x) {
                requireNear(image.pixel(x, y)[0], static_cast<float>(rows[y][x]), 0.0f,
                            "EXIF orientation pixel mapping is wrong.");
            }
        }
    }

    expectThrow<std::invalid_argument>(
        [] { (void)arcmesh::applyOrientation(makeImage(2, 2), 0); },
        "Orientation 0 must be rejected.");
    expectThrow<std::invalid_argument>(
        [] { (void)arcmesh::applyOrientation(makeImage(2, 2), 9); },
        "Orientation 9 must be rejected.");
}

void testPyramid()
{
    auto base = makeImage(7, 5);
    auto pyramid = arcmesh::buildPyramid(std::move(base));
    require(pyramid.levels.size() == 4, "7x5 image should have four pyramid levels.");
    require(pyramid.levels[0].image.width == 7 && pyramid.levels[0].image.height == 5,
            "Pyramid level zero size.");
    require(pyramid.levels[1].image.width == 4 && pyramid.levels[1].image.height == 3,
            "Pyramid level one size.");
    require(pyramid.levels[2].image.width == 2 && pyramid.levels[2].image.height == 2,
            "Pyramid level two size.");
    require(pyramid.levels[3].image.width == 1 && pyramid.levels[3].image.height == 1,
            "Pyramid level three size.");
    requireNear(static_cast<float>(pyramid.levels[1].scaleX), 7.0f / 4.0f, 1e-6f,
                "Pyramid x scale.");
    requireNear(static_cast<float>(pyramid.levels[1].scaleY), 5.0f / 3.0f, 1e-6f,
                "Pyramid y scale.");
    requireNear(pyramid.levels[1].image.pixel(0, 0)[0], 5.5f, 1e-6f,
                "2x2 area average at level one.");
    requireNear(pyramid.levels[1].image.pixel(3, 0)[0], 11.0f, 1e-6f,
                "Odd right edge average at level one.");
    requireNear(pyramid.levels[1].image.pixel(0, 2)[0], 40.5f, 1e-6f,
                "Odd bottom edge average at level one.");

    auto odd = makeImage(3, 1);
    auto oddLevel = arcmesh::downsample2x(odd);
    require(oddLevel.width == 2 && oddLevel.height == 1, "Odd downsample dimensions.");
    requireNear(oddLevel.pixel(0, 0)[0], 0.5f, 1e-6f, "Odd downsample first average.");
    requireNear(oddLevel.pixel(1, 0)[0], 2.0f, 1e-6f, "Odd downsample trailing average.");

    LinearImage broken;
    broken.width = 2;
    broken.height = 2;
    broken.rgba.resize(3);
    expectThrow<std::invalid_argument>(
        [&] { (void)arcmesh::buildPyramid(broken); },
        "A malformed image must be rejected.");
    expectThrow<std::invalid_argument>(
        [] { (void)arcmesh::buildPyramid(makeImage(2, 2), 0); },
        "Pyramid minimum size zero must be rejected.");
}

void testTileCache()
{
    const auto pyramid = arcmesh::buildPyramid(makeImage(7, 5));
    const TileKey keyA{42, 0, 0, 0, 1};
    const auto tileA = arcmesh::extractTile(pyramid, keyA, 3, 1);
    require(tileA.coreWidth == 3 && tileA.coreHeight == 3, "Interior core size.");
    require(tileA.data.width == 4 && tileA.data.height == 4, "Interior tile halo size.");
    require(tileA.originX == 0 && tileA.originY == 0, "Interior tile origin.");
    for (std::uint32_t y = 0; y < tileA.data.height; ++y) {
        for (std::uint32_t x = 0; x < tileA.data.width; ++x) {
            requireNear(tileA.data.pixel(x, y)[0],
                        pyramid.levels[0].image.pixel(x, y)[0], 0.0f,
                        "Interior tile copies the source.");
        }
    }

    const TileKey edge{42, 0, 2, 1, 1};
    const auto tileEdge = arcmesh::extractTile(pyramid, edge, 3, 1);
    require(tileEdge.coreWidth == 1 && tileEdge.coreHeight == 2, "Edge core size.");
    require(tileEdge.data.width == 2 && tileEdge.data.height == 3, "Edge tile halo size.");
    require(tileEdge.originX == 5 && tileEdge.originY == 2, "Edge tile origin.");
    for (std::uint32_t y = 0; y < tileEdge.data.height; ++y) {
        for (std::uint32_t x = 0; x < tileEdge.data.width; ++x) {
            requireNear(tileEdge.data.pixel(x, y)[0],
                        pyramid.levels[0].image.pixel(5 + x, 2 + y)[0], 0.0f,
                        "Edge tile copies the source.");
        }
    }
    expectThrow<std::out_of_range>(
        [&] { (void)arcmesh::extractTile(pyramid, TileKey{42, 0, 3, 0, 1}, 3, 1); },
        "Out-of-range tile must be rejected.");

    auto changed = tileA;
    changed.data.rgba[0] += 1.0f;
    require(arcmesh::checksumTile(changed) != tileA.checksum, "Tile checksum must cover pixel data.");

    const TileKey keyB{42, 0, 1, 0, 1};
    const TileKey keyC{42, 0, 0, 1, 1};
    const auto tileB = arcmesh::extractTile(pyramid, keyB, 3, 1);
    const auto tileC = arcmesh::extractTile(pyramid, keyC, 3, 1);
    TileCache cache(tileA.bytes() + tileB.bytes());
    std::size_t loads = 0;
    const auto loader = [&](const TileKey& key) {
        ++loads;
        return arcmesh::extractTile(pyramid, key, 3, 1);
    };
    (void)cache.getOrLoad(keyA, loader);
    (void)cache.getOrLoad(keyB, loader);
    (void)cache.getOrLoad(keyA, loader);
    (void)cache.getOrLoad(keyC, loader);
    require(cache.hits() == 1 && cache.misses() == 3 && cache.evictions() == 1,
            "Tile cache hit, miss or eviction counts.");
    require(cache.entries() == 2 && cache.bytes() == tileA.bytes() + tileC.bytes(),
            "Tile cache byte accounting.");
    require(cache.contains(keyA) && !cache.contains(keyB) && cache.contains(keyC),
            "Tile cache must evict the least recently used tile.");
    require(loads == 3, "Tile cache must not reload a hit or evicted tile unexpectedly.");

    TileCache tooSmall(tileA.bytes() - 1);
    expectThrow<std::runtime_error>(
        [&] { (void)tooSmall.getOrLoad(keyA, loader); },
        "A tile larger than the budget must be rejected.");

    TileCache versions(tileA.bytes() * 4);
    auto version2 = keyA;
    version2.photometricVersion = 2;
    (void)versions.getOrLoad(keyA, loader);
    (void)versions.getOrLoad(version2, loader);
    require(versions.entries() == 2 && versions.contains(keyA) && versions.contains(version2),
            "Photometric version must be part of the tile key.");
    versions.clear();
    require(versions.entries() == 0 && versions.bytes() == 0 && versions.hits() == 0 &&
                versions.misses() == 0 && versions.evictions() == 0,
            "Tile cache clear must reset entries and counters.");
}

std::filesystem::path fixture(std::string_view name)
{
    return std::filesystem::path(ARCMESH_IMAGE_FIXTURE_DIR) / std::string(name);
}

class TempDir {
public:
    TempDir()
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = std::filesystem::temp_directory_path() /
                ("arcmesh-image-" + std::to_string(stamp));
        std::filesystem::create_directories(path_);
    }

    ~TempDir()
    {
        std::error_code error;
        std::filesystem::remove_all(path_, error);
    }

    [[nodiscard]] const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

void testDecode()
{
    const std::array<std::uint8_t, 3> abc{'a', 'b', 'c'};
    require(arcmesh::sha256Hex(abc) ==
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "SHA-256 known vector changed.");

    const auto probe = arcmesh::probeImage(fixture("orientation6.tiff"));
    require(probe.storedWidth == 4 && probe.storedHeight == 3, "Probe stored dimensions.");
    require(probe.width == 3 && probe.height == 4 && probe.orientation == 6,
            "Probe must normalize orientation.");

    const auto odd = arcmesh::decodeImage(fixture("odd.png"));
    require(odd.metadata.storedWidth == 7 && odd.metadata.storedHeight == 5,
            "PNG stored dimensions.");
    require(odd.metadata.width == 7 && odd.metadata.height == 5, "PNG normalized dimensions.");
    require(odd.metadata.orientation == 1, "PNG orientation.");
    require(odd.metadata.bitsPerChannel == 8, "PNG bit depth.");
    require(odd.metadata.hasAlpha, "RGBA PNG should report an alpha channel.");
    require(odd.metadata.sha256.size() == 64, "SHA-256 hex length.");
    require(odd.metadata.id == std::stoull(odd.metadata.sha256.substr(0, 16), nullptr, 16),
            "Cache id must come from the first SHA-256 bytes.");
    requireNear(odd.pixels.pixel(0, 0)[0], arcmesh::srgb8ToLinear(1), 0.0f, "PNG red.");
    requireNear(odd.pixels.pixel(0, 0)[1], arcmesh::srgb8ToLinear(2), 0.0f, "PNG green.");
    requireNear(odd.pixels.pixel(0, 0)[2], arcmesh::srgb8ToLinear(0), 0.0f, "PNG blue.");
    requireNear(odd.pixels.pixel(0, 0)[3], 1.0f, 0.0f, "PNG alpha.");
    requireNear(odd.pixels.pixel(6, 4)[0], arcmesh::srgb8ToLinear(103), 0.0f, "PNG corner red.");
    requireNear(odd.pixels.pixel(6, 4)[1], arcmesh::srgb8ToLinear(126), 0.0f, "PNG corner green.");
    requireNear(odd.pixels.pixel(6, 4)[2], arcmesh::srgb8ToLinear(86), 0.0f, "PNG corner blue.");

    const auto alpha = arcmesh::decodeImage(fixture("alpha.png"));
    const float expectedAlpha[] = {0.0f, 64.0f / 255.0f, 128.0f / 255.0f,
                                   192.0f / 255.0f, 1.0f, 32.0f / 255.0f};
    for (std::uint32_t index = 0; index < 6; ++index) {
        const auto* pixel = alpha.pixels.pixel(index % 3, index / 3);
        requireNear(pixel[0], arcmesh::srgb8ToLinear(200), 0.0f, "Alpha fixture red.");
        requireNear(pixel[1], arcmesh::srgb8ToLinear(100), 0.0f, "Alpha fixture green.");
        requireNear(pixel[2], arcmesh::srgb8ToLinear(50), 0.0f, "Alpha fixture blue.");
        requireNear(pixel[3], expectedAlpha[index], 1e-6f, "Alpha fixture coverage.");
    }

    const auto wide = arcmesh::decodeImage(fixture("odd16.png"));
    require(wide.metadata.bitsPerChannel == 16, "16-bit PNG precision.");
    require(wide.metadata.width == 5 && wide.metadata.height == 3, "16-bit PNG dimensions.");
    requireNear(wide.pixels.pixel(0, 0)[0], arcmesh::srgb16ToLinear(1000), 0.0f,
                "16-bit PNG red.");
    requireNear(wide.pixels.pixel(0, 0)[1], arcmesh::srgb16ToLinear(2000), 0.0f,
                "16-bit PNG green.");
    requireNear(wide.pixels.pixel(0, 0)[2], arcmesh::srgb16ToLinear(30000), 0.0f,
                "16-bit PNG blue.");
    requireNear(wide.pixels.pixel(4, 2)[0], arcmesh::srgb16ToLinear(41200), 0.0f,
                "16-bit PNG corner red.");
    requireNear(wide.pixels.pixel(4, 2)[1], arcmesh::srgb16ToLinear(20400), 0.0f,
                "16-bit PNG corner green.");
    requireNear(wide.pixels.pixel(4, 2)[2], arcmesh::srgb16ToLinear(35000), 0.0f,
                "16-bit PNG corner blue.");

    const auto tiff = arcmesh::decodeImage(fixture("orientation6.tiff"));
    require(tiff.metadata.storedWidth == 4 && tiff.metadata.storedHeight == 3,
            "TIFF stored dimensions.");
    require(tiff.metadata.width == 3 && tiff.metadata.height == 4, "TIFF normalized dimensions.");
    require(tiff.metadata.orientation == 6, "TIFF orientation tag.");
    requireNear(tiff.pixels.pixel(0, 0)[0], 1.0f, 0.0f, "TIFF top-left red.");
    requireNear(tiff.pixels.pixel(0, 0)[1], 0.0f, 0.0f, "TIFF top-left green.");
    requireNear(tiff.pixels.pixel(0, 0)[2], 1.0f, 0.0f, "TIFF top-left blue.");
    requireNear(tiff.pixels.pixel(1, 0)[0] + tiff.pixels.pixel(1, 0)[1] +
                    tiff.pixels.pixel(1, 0)[2],
                0.0f, 0.0f, "TIFF second pixel should be black.");
    requireNear(tiff.pixels.pixel(2, 0)[0], 1.0f, 0.0f, "TIFF third pixel red.");
    requireNear(tiff.pixels.pixel(2, 0)[2], 0.0f, 0.0f, "TIFF third pixel blue.");

    const auto png = arcmesh::decodeImage(fixture("orientation6.png"));
    require(png.metadata.storedWidth == 4 && png.metadata.storedHeight == 3,
            "PNG stored dimensions.");
    require(png.metadata.width == 3 && png.metadata.height == 4, "PNG normalized dimensions.");
    require(png.metadata.orientation == 6, "PNG eXIf orientation tag.");
    requireNear(png.pixels.pixel(0, 0)[0], 1.0f, 0.0f, "PNG top-left red.");
    requireNear(png.pixels.pixel(0, 0)[1], 0.0f, 0.0f, "PNG top-left green.");
    requireNear(png.pixels.pixel(0, 0)[2], 1.0f, 0.0f, "PNG top-left blue.");
    requireNear(png.pixels.pixel(1, 0)[0] + png.pixels.pixel(1, 0)[1] +
                    png.pixels.pixel(1, 0)[2],
                0.0f, 0.0f, "PNG second pixel should be black.");
    requireNear(png.pixels.pixel(2, 0)[0], 1.0f, 0.0f, "PNG third pixel red.");

    require(!odd.metadata.embeddedColorProfile, "Plain PNG should not claim an ICC profile.");
    const auto profilePng = arcmesh::decodeImage(fixture("profile.png"));
    require(profilePng.metadata.embeddedColorProfile, "PNG iCCP presence must be detected.");
    require(!profilePng.metadata.colorConverted, "ICC conversion is not implemented yet.");
    const auto profileJpeg = arcmesh::decodeImage(fixture("profile.jpg"));
    require(profileJpeg.metadata.embeddedColorProfile, "JPEG APP2 ICC presence must be detected.");
    require(!profileJpeg.metadata.colorConverted, "ICC conversion is not implemented yet.");
    const auto profileTiff = arcmesh::decodeImage(fixture("profile.tiff"));
    require(profileTiff.metadata.embeddedColorProfile,
            "TIFF ICC tag presence must be detected.");
    require(!profileTiff.metadata.colorConverted, "ICC conversion is not implemented yet.");

    const auto jpeg = arcmesh::decodeImage(fixture("orientation6.jpg"));
    require(jpeg.metadata.orientation == 6, "JPEG orientation tag.");
    require(jpeg.metadata.width == 8 && jpeg.metadata.height == 8, "JPEG normalized dimensions.");
    const auto* blue = jpeg.pixels.pixel(1, 1);
    require(blue[2] > 0.5f && blue[0] < 0.1f, "JPEG bottom-left quadrant should become blue.");
    const auto* green = jpeg.pixels.pixel(6, 6);
    require(green[1] > 0.4f && green[0] < 0.1f,
            "JPEG top-right quadrant should become green.");

    TempDir temp;
    std::ifstream input(fixture("odd.png"), std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(input)),
                            std::istreambuf_iterator<char>());
    require(bytes.size() > 32, "Fixture is unexpectedly small.");
    std::ofstream broken(temp.path() / "broken.png", std::ios::binary);
    broken.write(bytes.data(), 24);
    broken.close();
    expectThrow<std::runtime_error>(
        [&] { (void)arcmesh::decodeImage(temp.path() / "broken.png"); },
        "Truncated PNG must be rejected.");

    // A PNG cut mid-IDAT (the shipped-workflow failure: a 1,000-byte copy of
    // a 15,114-byte capture published a GLB) must be rejected by both decode
    // and probe. WIC alone tolerates this and fills the missing rows, so the
    // container itself has to prove completeness before decoding.
    const auto writeBytes = [&](const char* name, const std::vector<std::uint8_t>& data) {
        std::ofstream out(temp.path() / name, std::ios::binary);
        out.write(reinterpret_cast<const char*>(data.data()),
                  static_cast<std::streamsize>(data.size()));
        out.close();
        return temp.path() / name;
    };
    const std::vector<std::uint8_t> oddBytes(bytes.begin(), bytes.end());
    const std::vector<std::uint8_t> midCut(oddBytes.begin(), oddBytes.begin() + 48);
    expectThrow<std::runtime_error>(
        [&] { (void)arcmesh::decodeImage(writeBytes("midcut.png", midCut)); },
        "Mid-IDAT truncated PNG must be rejected by decode.");
    expectThrow<std::runtime_error>(
        [&] { (void)arcmesh::probeImage(writeBytes("midcut.png", midCut)); },
        "Mid-IDAT truncated PNG must be rejected by probe (the preflight seam).");

    // One flipped byte inside IDAT data breaks the chunk CRC (and the zlib
    // Adler-32): the file must be refused, not decoded with wrong pixels.
    std::size_t idatPayload = 8;
    std::uint32_t idatLength = 0;
    bool foundIdat = false;
    for (std::size_t at = 8; at + 12 <= oddBytes.size();) {
        const std::uint32_t length = (static_cast<std::uint32_t>(oddBytes[at]) << 24) |
                                     (static_cast<std::uint32_t>(oddBytes[at + 1]) << 16) |
                                     (static_cast<std::uint32_t>(oddBytes[at + 2]) << 8) |
                                     oddBytes[at + 3];
        if (std::memcmp(oddBytes.data() + at + 4, "IDAT", 4) == 0) {
            idatPayload = at + 8;
            idatLength = length;
            foundIdat = true;
            break;
        }
        at += 12 + length;
    }
    require(foundIdat && idatLength > 4, "The odd.png fixture has a usable IDAT chunk.");
    std::vector<std::uint8_t> flipped = oddBytes;
    flipped[idatPayload + 2] = static_cast<std::uint8_t>(flipped[idatPayload + 2] ^ 0xFFu);
    expectThrow<std::runtime_error>(
        [&] { (void)arcmesh::decodeImage(writeBytes("flip.png", flipped)); },
        "CRC-corrupt PNG must be rejected.");

    // A crafted PNG whose chunks are structurally complete (lengths and CRCs
    // repaired, IEND present) but whose zlib stream ends early must also be
    // refused: completeness of the pixel stream is the contract, not just
    // container bookkeeping. The test rebuilds the fixture with a truncated
    // IDAT payload and a correct CRC32 (ISO 3309, reflected 0xEDB88320).
    const auto crc32 = [](const std::uint8_t* data, std::size_t size) {
        std::uint32_t crc = 0xFFFFFFFFu;
        for (std::size_t index = 0; index < size; ++index) {
            crc ^= data[index];
            for (int bit = 0; bit < 8; ++bit) {
                crc = (crc & 1u) != 0 ? (crc >> 1) ^ 0xEDB88320u : crc >> 1;
            }
        }
        return crc ^ 0xFFFFFFFFu;
    };
    const auto chunk = [&](const char* type, const std::uint8_t* data, std::size_t size) {
        std::vector<std::uint8_t> out;
        const auto length = static_cast<std::uint32_t>(size);
        out.push_back(static_cast<std::uint8_t>(length >> 24));
        out.push_back(static_cast<std::uint8_t>(length >> 16));
        out.push_back(static_cast<std::uint8_t>(length >> 8));
        out.push_back(static_cast<std::uint8_t>(length));
        const std::size_t crcStart = out.size();
        for (int index = 0; index < 4; ++index) {
            out.push_back(static_cast<std::uint8_t>(type[index]));
        }
        out.insert(out.end(), data, data + size);
        const std::uint32_t crc = crc32(out.data() + crcStart, 4 + size);
        out.push_back(static_cast<std::uint8_t>(crc >> 24));
        out.push_back(static_cast<std::uint8_t>(crc >> 16));
        out.push_back(static_cast<std::uint8_t>(crc >> 8));
        out.push_back(static_cast<std::uint8_t>(crc));
        return out;
    };
    {
        std::vector<std::uint8_t> crafted(oddBytes.begin(), oddBytes.begin() + 8);
        // IHDR copied verbatim from the fixture (first chunk after signature).
        const std::uint32_t ihdrLength = (static_cast<std::uint32_t>(oddBytes[8]) << 24) |
                                         (static_cast<std::uint32_t>(oddBytes[9]) << 16) |
                                         (static_cast<std::uint32_t>(oddBytes[10]) << 8) |
                                         oddBytes[11];
        require(std::memcmp(oddBytes.data() + 12, "IHDR", 4) == 0 && ihdrLength == 13,
                "The odd.png fixture starts with a 13-byte IHDR.");
        const std::vector<std::uint8_t> ihdr =
            chunk("IHDR", oddBytes.data() + 16, ihdrLength);
        crafted.insert(crafted.end(), ihdr.begin(), ihdr.end());
        const std::vector<std::uint8_t> shortIdat =
            chunk("IDAT", oddBytes.data() + idatPayload, idatLength / 2);
        crafted.insert(crafted.end(), shortIdat.begin(), shortIdat.end());
        const std::vector<std::uint8_t> iend = chunk("IEND", nullptr, 0);
        crafted.insert(crafted.end(), iend.begin(), iend.end());
        expectThrow<std::runtime_error>(
            [&] { (void)arcmesh::decodeImage(writeBytes("shortstream.png", crafted)); },
            "PNG with an incomplete zlib stream must be rejected even with valid CRCs.");
    }

    // A JPEG cut in half reaches EOF inside a segment or entropy scan with
    // no EOI: it must be refused rather than decoded with filled rows.
    {
        std::ifstream jpegIn(fixture("orientation6.jpg"), std::ios::binary);
        const std::vector<std::uint8_t> jpeg((std::istreambuf_iterator<char>(jpegIn)),
                                             std::istreambuf_iterator<char>());
        require(jpeg.size() > 100, "The JPEG fixture is unexpectedly small.");
        // Cut at 90%, inside the entropy scan, past the SOS header: WIC
        // tolerates this ("premature end of data segment") and fills the
        // missing block rows, so only the missing EOI proves truncation.
        const std::vector<std::uint8_t> cutJpeg(jpeg.begin(),
                                                jpeg.begin() + jpeg.size() * 9 / 10);
        expectThrow<std::runtime_error>(
            [&] { (void)arcmesh::decodeImage(writeBytes("cut.jpg", cutJpeg)); },
            "Truncated JPEG must be rejected.");
    }
    std::ofstream empty(temp.path() / "empty.png", std::ios::binary);
    empty.close();
    expectThrow<std::runtime_error>(
        [&] { (void)arcmesh::decodeImage(temp.path() / "empty.png"); },
        "Empty image must be rejected.");
    expectThrow<std::runtime_error>(
        [&] { (void)arcmesh::decodeImage(temp.path() / "missing.png"); },
        "Missing image must be rejected.");
}

template <class Action>
void run(std::string_view name, Action action)
{
    action();
    std::cout << "PASS " << name << '\n';
}

} // namespace

int main()
{
    try {
        run("color", testColor);
        run("orientation", testOrientation);
        run("pyramid", testPyramid);
        run("tile cache", testTileCache);
        run("decode", testDecode);
        std::cout << "All image ingestion tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Image ingestion test failed: " << error.what() << '\n';
        return 1;
    }
}
