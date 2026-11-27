#include "image/decode.h"
#include "image/pyramid.h"
#include "json.h"

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

struct Options {
    std::filesystem::path input;
    bool json = false;
};

Options parse(int count, wchar_t* const args[])
{
    Options options;
    for (int index = 0; index < count; ++index) {
        const std::wstring_view flag = args[index];
        if (flag == L"--json") {
            options.json = true;
            continue;
        }
        if (flag != L"--input" || ++index == count) {
            throw std::invalid_argument("Image requires --input PATH [--json].");
        }
        options.input = args[index];
    }
    if (options.input.empty()) {
        throw std::invalid_argument("Image requires --input PATH [--json].");
    }
    return options;
}

void writeJson(const Options& options, const arcmesh::DecodedImage& decoded,
               const arcmesh::Pyramid& pyramid)
{
    std::cout << "{\"schema_version\":1,\"path\":";
    arcmesh::app::writeJsonString(std::cout, options.input.string());
    std::cout << ",\"sha256\":";
    arcmesh::app::writeJsonString(std::cout, decoded.metadata.sha256);
    std::cout << ",\"id\":" << decoded.metadata.id
              << ",\"stored_width\":" << decoded.metadata.storedWidth
              << ",\"stored_height\":" << decoded.metadata.storedHeight
              << ",\"width\":" << decoded.metadata.width
              << ",\"height\":" << decoded.metadata.height
              << ",\"orientation\":" << decoded.metadata.orientation
              << ",\"bits_per_channel\":" << decoded.metadata.bitsPerChannel
              << ",\"has_alpha\":" << (decoded.metadata.hasAlpha ? "true" : "false")
              << ",\"embedded_color_profile\":"
              << (decoded.metadata.embeddedColorProfile ? "true" : "false")
              << ",\"color_converted\":" << (decoded.metadata.colorConverted ? "true" : "false")
              << ",\"levels\":[";
    for (std::size_t index = 0; index < pyramid.levels.size(); ++index) {
        const auto& level = pyramid.levels[index];
        if (index != 0) {
            std::cout << ',';
        }
        std::cout << "{\"width\":" << level.image.width << ",\"height\":" << level.image.height
                  << ",\"scale_x\":" << level.scaleX << ",\"scale_y\":" << level.scaleY << '}';
    }
    std::cout << "]}\n" << std::flush;
    if (!std::cout) {
        throw std::runtime_error("Could not write image result.");
    }
}

void writeText(const Options& options, const arcmesh::DecodedImage& decoded,
               const arcmesh::Pyramid& pyramid)
{
    std::cout << "Image: " << options.input.string() << '\n'
              << "  SHA-256: " << decoded.metadata.sha256 << '\n'
              << "  ID: 0x" << std::hex << std::setw(16) << std::setfill('0')
              << decoded.metadata.id << std::dec << std::setfill(' ') << '\n'
              << "  Stored: " << decoded.metadata.storedWidth << 'x'
              << decoded.metadata.storedHeight << ", orientation "
              << decoded.metadata.orientation << ", " << decoded.metadata.bitsPerChannel
              << "-bit" << (decoded.metadata.hasAlpha ? ", alpha" : "") << '\n'
              << "  Normalized: " << decoded.metadata.width << 'x'
              << decoded.metadata.height << '\n'
              << "  Color: "
              << (decoded.metadata.embeddedColorProfile ? "embedded profile" : "sRGB assumed")
              << (decoded.metadata.colorConverted ? ", converted" : "") << '\n'
              << "  Pyramid: " << pyramid.levels.size() << " levels\n";
    for (std::size_t index = 0; index < pyramid.levels.size(); ++index) {
        const auto& level = pyramid.levels[index];
        std::cout << "    " << index << ": " << level.image.width << 'x' << level.image.height
                  << " (scale " << level.scaleX << 'x' << level.scaleY << ")\n";
    }
    std::cout << std::flush;
    if (!std::cout) {
        throw std::runtime_error("Could not write image result.");
    }
}

} // namespace

int runImage(int count, wchar_t* const args[])
{
    try {
        const auto options = parse(count, args);
        auto decoded = arcmesh::decodeImage(options.input);
        auto pyramid = arcmesh::buildPyramid(std::move(decoded.pixels));
        if (options.json) {
            writeJson(options, decoded, pyramid);
        } else {
            writeText(options, decoded, pyramid);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Image: " << error.what() << '\n';
        return 1;
    }
}
