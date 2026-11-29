#include "image/encode.h"

#include <stdexcept>

namespace arcmesh {

void writePng(const std::filesystem::path&, const LinearImage&, PngTransfer, std::size_t*)
{
    throw std::runtime_error("T022 encode: writePng is not implemented yet");
}

void writePngRgb(const std::filesystem::path&, std::uint32_t, std::uint32_t, const float*,
                 PngTransfer, std::size_t*)
{
    throw std::runtime_error("T022 encode: writePngRgb is not implemented yet");
}

LinearImage readPng(const std::filesystem::path&)
{
    throw std::runtime_error("T022 encode: readPng is not implemented yet");
}

LinearImage decodePngBytes(const std::vector<std::uint8_t>&)
{
    throw std::runtime_error("T022 encode: decodePngBytes is not implemented yet");
}

} // namespace arcmesh
