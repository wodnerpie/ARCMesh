#include "geometry/ply.h"

#include "geometry/mesh_audit.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace arcmesh {
namespace {

void appendU8(std::vector<char>& out, std::uint8_t value)
{
    out.push_back(static_cast<char>(value));
}

void appendU32(std::vector<char>& out, std::uint32_t value)
{
    out.push_back(static_cast<char>(value & 0xFFu));
    out.push_back(static_cast<char>((value >> 8) & 0xFFu));
    out.push_back(static_cast<char>((value >> 16) & 0xFFu));
    out.push_back(static_cast<char>((value >> 24) & 0xFFu));
}

void appendFloat(std::vector<char>& out, float value)
{
    static_assert(sizeof(float) == sizeof(std::uint32_t), "PLY stores float32");
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    appendU32(out, bits);
}

[[nodiscard]] std::uint32_t readU32(const char* data)
{
    const auto* bytes = reinterpret_cast<const unsigned char*>(data);
    return static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8) |
           (static_cast<std::uint32_t>(bytes[2]) << 16) |
           (static_cast<std::uint32_t>(bytes[3]) << 24);
}

[[nodiscard]] float readFloat(const char* data)
{
    const std::uint32_t bits = readU32(data);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

[[nodiscard]] std::string trim(const std::string& text)
{
    const auto first = text.find_first_not_of(" \t\r");
    if (first == std::string::npos) {
        return {};
    }
    const auto last = text.find_last_not_of(" \t\r");
    return text.substr(first, last - first + 1);
}

struct VertexProperty {
    std::string name;
    std::size_t offset = 0;
};

struct Header {
    std::size_t vertexCount = 0;
    std::size_t faceCount = 0;
    std::size_t vertexStride = 0;
    std::size_t faceCountBytes = 0;
    std::size_t bodyOffset = 0;
    std::vector<VertexProperty> properties;
};

// Minimal binary little-endian header parser: vertex properties must be float32,
// the face element must be a list of 32-bit indices.
[[nodiscard]] bool parseHeader(const std::vector<char>& data, Header& header,
                              std::string& error)
{
    std::size_t offset = 0;
    bool sawFormat = false;
    bool sawVertex = false;
    bool sawFace = false;
    bool inVertex = false;
    bool inFace = false;
    std::size_t stride = 0;
    while (offset < data.size()) {
        const auto* begin = data.data() + offset;
        const auto* end = std::find(begin, data.data() + data.size(), '\n');
        if (end == data.data() + data.size()) {
            error = "no end_header";
            return false;
        }
        const std::string text = trim(std::string(begin, end));
        offset = static_cast<std::size_t>(end - data.data()) + 1;
        std::istringstream stream(text);
        std::string keyword;
        stream >> keyword;
        if (keyword == "end_header") {
            header.bodyOffset = offset;
            if (!sawFormat || !sawVertex || !sawFace) {
                error = "missing format, vertex or face element";
                return false;
            }
            header.vertexStride = stride;
            return true;
        }
        if (keyword == "format") {
            std::string format;
            std::string version;
            stream >> format >> version;
            if (format != "binary_little_endian" || version != "1.0") {
                error = "only binary_little_endian 1.0 is supported";
                return false;
            }
            sawFormat = true;
        } else if (keyword == "element") {
            std::string name;
            std::size_t count = 0;
            stream >> name >> count;
            inVertex = name == "vertex";
            inFace = name == "face";
            if (inVertex) {
                sawVertex = true;
                header.vertexCount = count;
            } else if (inFace) {
                sawFace = true;
                header.faceCount = count;
            }
        } else if (keyword == "property") {
            if (inVertex) {
                std::string type;
                std::string name;
                stream >> type >> name;
                if (type != "float" && type != "float32") {
                    error = "vertex property '" + name + "' is not float32";
                    return false;
                }
                header.properties.push_back({name, stride});
                stride += 4;
            } else if (inFace) {
                std::string list;
                std::string countType;
                std::string indexType;
                std::string name;
                stream >> list >> countType >> indexType >> name;
                if (list != "list") {
                    error = "face property '" + name + "' is not a list";
                    return false;
                }
                if (countType == "uchar" || countType == "uint8") {
                    header.faceCountBytes = 1;
                } else if (countType == "uint" || countType == "uint32") {
                    header.faceCountBytes = 4;
                } else {
                    error = "unsupported face count type";
                    return false;
                }
                if (indexType != "uint" && indexType != "uint32") {
                    error = "face indices must be uint32";
                    return false;
                }
            }
        }
    }
    error = "no end_header";
    return false;
}

[[nodiscard]] const VertexProperty* findProperty(const Header& header, const char* name)
{
    for (const auto& property : header.properties) {
        if (property.name == name) {
            return &property;
        }
    }
    return nullptr;
}

} // namespace

void writePly(const std::filesystem::path& path, const Mesh& mesh)
{
    if (mesh.vertices.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("PLY vertex count exceeds uint32.");
    }
    for (const auto& vertex : mesh.vertices) {
        if (!isFinite(vertex.position) || !isFinite(vertex.normal)) {
            throw std::invalid_argument("PLY requires finite positions and normals.");
        }
    }
    std::vector<char> body;
    body.reserve(mesh.triangles.size() * 13 + mesh.vertices.size() * 28);
    for (const auto& vertex : mesh.vertices) {
        appendFloat(body, static_cast<float>(vertex.position.x));
        appendFloat(body, static_cast<float>(vertex.position.y));
        appendFloat(body, static_cast<float>(vertex.position.z));
        appendFloat(body, static_cast<float>(vertex.normal.x));
        appendFloat(body, static_cast<float>(vertex.normal.y));
        appendFloat(body, static_cast<float>(vertex.normal.z));
        appendFloat(body, vertex.confidence);
    }
    for (const auto& triangle : mesh.triangles) {
        for (const auto index : triangle) {
            if (index >= mesh.vertices.size()) {
                throw std::invalid_argument("PLY triangle index is out of range.");
            }
        }
        appendU8(body, 3u); // list count, uchar in the header
        appendU32(body, triangle[0]);
        appendU32(body, triangle[1]);
        appendU32(body, triangle[2]);
    }

    std::ostringstream header;
    header << "ply\n"
           << "format binary_little_endian 1.0\n"
           << "comment ARC Mesh T021 streamed Marching Cubes\n"
           << "element vertex " << mesh.vertices.size() << "\n"
           << "property float x\n"
           << "property float y\n"
           << "property float z\n"
           << "property float nx\n"
           << "property float ny\n"
           << "property float nz\n"
           << "property float confidence\n"
           << "element face " << mesh.triangles.size() << "\n"
           << "property list uchar uint vertex_indices\n"
           << "end_header\n";
    const std::string text = header.str();

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Could not open " + path.string() + " for writing.");
    }
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    out.write(body.data(), static_cast<std::streamsize>(body.size()));
    out.close();
    if (!out) {
        throw std::runtime_error("Could not write " + path.string() + ".");
    }
}

PlyReadResult readPly(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Could not open " + path.string() + " for reading.");
    }
    const std::vector<char> data{std::istreambuf_iterator<char>(in),
                                 std::istreambuf_iterator<char>()};
    in.close();

    Header header;
    std::string error;
    if (!parseHeader(data, header, error)) {
        throw std::runtime_error("Invalid PLY header in " + path.string() + ": " + error);
    }
    const VertexProperty* px = findProperty(header, "x");
    const VertexProperty* py = findProperty(header, "y");
    const VertexProperty* pz = findProperty(header, "z");
    if (px == nullptr || py == nullptr || pz == nullptr) {
        throw std::runtime_error("PLY is missing vertex positions.");
    }
    const VertexProperty* pnx = findProperty(header, "nx");
    const VertexProperty* pny = findProperty(header, "ny");
    const VertexProperty* pnz = findProperty(header, "nz");
    const bool hasNormals = pnx != nullptr && pny != nullptr && pnz != nullptr;
    if (!hasNormals && (pnx != nullptr || pny != nullptr || pnz != nullptr)) {
        throw std::runtime_error("PLY has an incomplete normal triple.");
    }
    const VertexProperty* pconfidence = findProperty(header, "confidence");

    const std::size_t bodyStart = header.bodyOffset;
    const std::size_t vertexBytes = header.vertexCount * header.vertexStride;
    if (data.size() < bodyStart || data.size() - bodyStart < vertexBytes) {
        throw std::runtime_error("PLY vertex block is truncated.");
    }
    PlyReadResult result;
    result.mesh.vertices.resize(header.vertexCount);
    for (std::size_t index = 0; index < header.vertexCount; ++index) {
        const char* record = data.data() + bodyStart + index * header.vertexStride;
        auto& vertex = result.mesh.vertices[index];
        vertex.position.x = static_cast<double>(readFloat(record + px->offset));
        vertex.position.y = static_cast<double>(readFloat(record + py->offset));
        vertex.position.z = static_cast<double>(readFloat(record + pz->offset));
        if (hasNormals) {
            vertex.normal.x = static_cast<double>(readFloat(record + pnx->offset));
            vertex.normal.y = static_cast<double>(readFloat(record + pny->offset));
            vertex.normal.z = static_cast<double>(readFloat(record + pnz->offset));
        }
        if (pconfidence != nullptr) {
            vertex.confidence = readFloat(record + pconfidence->offset);
        }
        if (!isFinite(vertex.position) || !isFinite(vertex.normal) ||
            !std::isfinite(vertex.confidence)) {
            throw std::runtime_error("PLY vertex is not finite.");
        }
    }

    std::size_t offset = bodyStart + vertexBytes;
    const std::size_t vertexCount = header.vertexCount;
    result.mesh.triangles.reserve(header.faceCount);
    for (std::size_t face = 0; face < header.faceCount; ++face) {
        if (offset + header.faceCountBytes > data.size()) {
            throw std::runtime_error("PLY face block is truncated.");
        }
        std::size_t count = 0;
        if (header.faceCountBytes == 1) {
            count = static_cast<unsigned char>(data[offset]);
        } else {
            count = readU32(data.data() + offset);
        }
        offset += header.faceCountBytes;
        if (count != 3) {
            throw std::runtime_error("PLY face is not a triangle.");
        }
        if (offset + 12 > data.size()) {
            throw std::runtime_error("PLY face block is truncated.");
        }
        std::array<std::uint32_t, 3> triangle{};
        for (auto& index : triangle) {
            index = readU32(data.data() + offset);
            offset += 4;
        }
        for (const auto index : triangle) {
            if (index >= vertexCount) {
                throw std::runtime_error("PLY face index is out of range.");
            }
        }
        if (triangle[0] == triangle[1] || triangle[1] == triangle[2] ||
            triangle[0] == triangle[2]) {
            throw std::runtime_error("PLY face repeats a vertex index.");
        }
        result.mesh.triangles.push_back(triangle);
    }

    const MeshAudit audit = auditMesh(result.mesh);
    result.boundaryEdges = audit.boundaryEdges;
    result.nonManifoldEdges = audit.nonManifoldEdges;
    result.misorientedEdges = audit.misorientedEdges;
    return result;
}

} // namespace arcmesh
