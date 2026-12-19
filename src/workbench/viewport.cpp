// W4 desktop workbench: software-rendered viewport. CPU only, bounded work.
// The scene carries real content: a mesh read with the project's own PLY
// reader and registered cameras read with the project's own COLMAP reader.

#include "workbench.h"

#include "app/json_read.h"
#include "colmap/model.h"
#include "geometry/ply.h"
#include "image/encode.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <ostream>
#include <stdexcept>

namespace wb {

namespace {

// Upper bound on triangles rasterized per frame. A large mesh is shown with a
// stride (every Nth triangle) instead of stalling the UI thread; the status
// line says so. 120k triangles is a few milliseconds of CPU fill.
constexpr std::size_t kMaxDisplayTriangles = 120000;

constexpr std::uint32_t kBackground = 0xFF17181Cu;
constexpr std::uint32_t kMeshShadeHi = 0xFFB9C0CCu;
constexpr std::uint32_t kAccent = 0xFF4C8DFFu;
constexpr std::uint32_t kDimLine = 0xFF3A3D46u;

arcmesh::Vec3 scaled(const arcmesh::Vec3& v, double s)
{
    return {v.x * s, v.y * s, v.z * s};
}

} // namespace

void Viewport::finishLoad()
{
    sourceTriangles = tris_.size();
    displayedTriangles = std::min<std::size_t>(sourceTriangles, kMaxDisplayTriangles);
    hasBounds_ = false;
    if (!verts_.empty()) {
        boundsMin_ = boundsMax_ = verts_.front();
        for (const auto& v : verts_) {
            boundsMin_.x = std::min(boundsMin_.x, v.x);
            boundsMin_.y = std::min(boundsMin_.y, v.y);
            boundsMin_.z = std::min(boundsMin_.z, v.z);
            boundsMax_.x = std::max(boundsMax_.x, v.x);
            boundsMax_.y = std::max(boundsMax_.y, v.y);
            boundsMax_.z = std::max(boundsMax_.z, v.z);
        }
        hasBounds_ = true;
    }
    fit();
}

bool Viewport::loadMesh(const std::filesystem::path& plyPath, std::wstring& error)
{
    try {
        const arcmesh::PlyReadResult result = arcmesh::readPly(plyPath);
        verts_.clear();
        tris_.clear();
        uvs_.clear();
        triTexture_.clear();
        textures_.clear();
        hasTexture_ = false;
        texturedTriangles = 0;
        textureWidth = textureHeight = 0;
        verts_.reserve(result.mesh.vertices.size());
        for (const auto& vertex : result.mesh.vertices) {
            verts_.push_back(vertex.position);
        }
        tris_ = result.mesh.triangles;
        finishLoad();
        return true;
    } catch (const std::exception& e) {
        error = toWide(e.what());
        return false;
    }
}

namespace {

[[nodiscard]] std::uint32_t readLe32(const std::vector<std::uint8_t>& bytes, std::size_t off)
{
    return static_cast<std::uint32_t>(bytes[off]) |
           (static_cast<std::uint32_t>(bytes[off + 1]) << 8) |
           (static_cast<std::uint32_t>(bytes[off + 2]) << 16) |
           (static_cast<std::uint32_t>(bytes[off + 3]) << 24);
}

[[nodiscard]] bool jsonIntMember(const arcmesh::app::json_parse::JsonValue& obj, const char* name,
                                 long long& value)
{
    const arcmesh::app::json_parse::JsonValue* m = obj.member(name);
    if (m == nullptr || m->kind != arcmesh::app::json_parse::JsonValue::Kind::number) {
        return false;
    }
    value = static_cast<long long>(m->number);
    return true;
}

[[nodiscard]] std::uint8_t linearToSrgbByte(float linear)
{
    const double c = std::clamp(static_cast<double>(linear), 0.0, 1.0);
    const double s = c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
    return static_cast<std::uint8_t>(std::lround(std::clamp(s, 0.0, 1.0) * 255.0));
}

struct GlbAccessor {
    std::size_t byteOffset = 0;
    long long bufferView = -1;
    std::uint32_t componentType = 0;
    std::size_t count = 0;
    int components = 0;
};

struct GlbBufferView {
    std::size_t byteOffset = 0;
    std::size_t byteLength = 0;
    std::size_t byteStride = 0; // 0 = tightly packed
};

} // namespace

bool Viewport::loadGlb(const std::filesystem::path& glbPath, std::wstring& error)
{
    using namespace arcmesh::app::json_parse;
    try {
        std::ifstream in(glbPath, std::ios::binary);
        if (!in) {
            error = L"cannot open GLB: " + glbPath.wstring();
            return false;
        }
        const std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                              std::istreambuf_iterator<char>());
        const auto fail = [&](const std::string& why) {
            error = L"GLB preview: " + toWide(why);
            return false;
        };
        if (bytes.size() < 20 || readLe32(bytes, 0) != 0x46546C67u) { // "glTF"
            return fail("not a binary glTF file");
        }
        if (readLe32(bytes, 4) != 2u) {
            return fail("unsupported GLB version");
        }
        const std::size_t total = readLe32(bytes, 8);
        if (total > bytes.size()) {
            return fail("truncated GLB");
        }
        std::string jsonText;
        std::vector<std::uint8_t> bin;
        for (std::size_t off = 12; off + 8 <= total;) {
            const std::size_t chunkLen = readLe32(bytes, off);
            const std::uint32_t chunkType = readLe32(bytes, off + 4);
            if (off + 8 + chunkLen > total) {
                return fail("chunk overruns file");
            }
            if (chunkType == 0x4E4F534Au) { // JSON
                jsonText.assign(reinterpret_cast<const char*>(bytes.data() + off + 8), chunkLen);
            } else if (chunkType == 0x004E4942u) { // BIN\0
                bin.assign(bytes.begin() + static_cast<std::ptrdiff_t>(off + 8),
                           bytes.begin() + static_cast<std::ptrdiff_t>(off + 8 + chunkLen));
            }
            off += 8 + chunkLen;
        }
        JsonValue doc;
        if (jsonText.empty() || !JsonReader(jsonText).parse(doc) ||
            doc.kind != JsonValue::Kind::object) {
            return fail("malformed glTF JSON chunk");
        }
        const auto memberArray = [&](const char* name) -> const JsonValue* {
            const JsonValue* m = doc.member(name);
            return (m != nullptr && m->kind == JsonValue::Kind::array) ? m : nullptr;
        };
        const JsonValue* bufferViews = memberArray("bufferViews");
        const JsonValue* accessors = memberArray("accessors");
        const JsonValue* meshes = memberArray("meshes");
        if (bufferViews == nullptr || accessors == nullptr || meshes == nullptr ||
            meshes->items.empty()) {
            return fail("GLB has no meshes/accessors");
        }
        std::vector<GlbBufferView> views;
        for (const auto& item : bufferViews->items) {
            GlbBufferView bv;
            long long v = 0;
            if (jsonIntMember(item, "byteLength", v) && v >= 0) {
                bv.byteLength = static_cast<std::size_t>(v);
            }
            if (jsonIntMember(item, "byteOffset", v) && v >= 0) {
                bv.byteOffset = static_cast<std::size_t>(v);
            }
            if (jsonIntMember(item, "byteStride", v) && v > 0) {
                bv.byteStride = static_cast<std::size_t>(v);
            }
            if (bv.byteOffset + bv.byteLength > bin.size()) {
                return fail("bufferView overruns BIN chunk");
            }
            views.push_back(bv);
        }
        std::vector<GlbAccessor> accs;
        for (const auto& item : accessors->items) {
            GlbAccessor a;
            long long v = 0;
            if (jsonIntMember(item, "bufferView", v)) {
                a.bufferView = v;
            }
            if (jsonIntMember(item, "byteOffset", v) && v >= 0) {
                a.byteOffset = static_cast<std::size_t>(v);
            }
            if (jsonIntMember(item, "componentType", v) && v > 0) {
                a.componentType = static_cast<std::uint32_t>(v);
            }
            if (jsonIntMember(item, "count", v) && v >= 0) {
                a.count = static_cast<std::size_t>(v);
            }
            const JsonValue* type = item.member("type");
            if (type != nullptr && type->kind == JsonValue::Kind::string) {
                if (type->text == "VEC3") {
                    a.components = 3;
                } else if (type->text == "VEC2") {
                    a.components = 2;
                } else if (type->text == "SCALAR") {
                    a.components = 1;
                }
            }
            accs.push_back(a);
        }
        const auto packedStride = [&](const GlbAccessor& a, std::size_t componentBytes) {
            const GlbBufferView& bv = views[static_cast<std::size_t>(a.bufferView)];
            return bv.byteStride != 0
                       ? bv.byteStride
                       : componentBytes * static_cast<std::size_t>(a.components);
        };
        const auto readFloats = [&](const GlbAccessor& a, std::vector<double>& out) -> bool {
            if (a.bufferView < 0 || static_cast<std::size_t>(a.bufferView) >= views.size() ||
                a.componentType != 5126u) {
                return false;
            }
            const GlbBufferView& bv = views[static_cast<std::size_t>(a.bufferView)];
            const std::size_t stride = packedStride(a, 4);
            out.assign(a.count * static_cast<std::size_t>(a.components), 0.0);
            for (std::size_t i = 0; i < a.count; ++i) {
                const std::size_t base = bv.byteOffset + a.byteOffset + i * stride;
                for (int c = 0; c < a.components; ++c) {
                    const std::size_t at = base + static_cast<std::size_t>(c) * 4;
                    if (at + 4 > bin.size()) {
                        return false;
                    }
                    const float f = std::bit_cast<float>(readLe32(bin, at));
                    out[i * static_cast<std::size_t>(a.components) + static_cast<std::size_t>(c)] = f;
                }
            }
            return true;
        };
        const auto readIndices = [&](const GlbAccessor& a,
                                     std::vector<std::uint32_t>& out) -> bool {
            if (a.bufferView < 0 || static_cast<std::size_t>(a.bufferView) >= views.size() ||
                a.components != 1) {
                return false;
            }
            const GlbBufferView& bv = views[static_cast<std::size_t>(a.bufferView)];
            std::size_t compBytes = 0;
            if (a.componentType == 5121u) {
                compBytes = 1;
            } else if (a.componentType == 5123u) {
                compBytes = 2;
            } else if (a.componentType == 5125u) {
                compBytes = 4;
            } else {
                return false;
            }
            const std::size_t stride =
                bv.byteStride != 0 ? bv.byteStride : compBytes;
            out.assign(a.count, 0);
            for (std::size_t i = 0; i < a.count; ++i) {
                const std::size_t at = bv.byteOffset + a.byteOffset + i * stride;
                if (at + compBytes > bin.size()) {
                    return false;
                }
                if (compBytes == 1) {
                    out[i] = bin[at];
                } else if (compBytes == 2) {
                    out[i] = static_cast<std::uint32_t>(bin[at]) |
                             (static_cast<std::uint32_t>(bin[at + 1]) << 8);
                } else {
                    out[i] = readLe32(bin, at);
                }
            }
            return true;
        };

        // Embedded textures (PNG only; external URIs are not followed).
        std::vector<Viewport::TextureImage> decoded;
        std::vector<int> imageToTexture;
        if (const JsonValue* images = memberArray("images")) {
            for (const auto& image : images->items) {
                long long bvIndex = -1;
                const JsonValue* mime = image.member("mimeType");
                const bool png = mime != nullptr && mime->kind == JsonValue::Kind::string &&
                                 mime->text == "image/png";
                if (!png || !jsonIntMember(image, "bufferView", bvIndex) || bvIndex < 0 ||
                    static_cast<std::size_t>(bvIndex) >= views.size()) {
                    imageToTexture.push_back(-1);
                    continue;
                }
                const GlbBufferView& bv = views[static_cast<std::size_t>(bvIndex)];
                std::vector<std::uint8_t> pngBytes(
                    bin.begin() + static_cast<std::ptrdiff_t>(bv.byteOffset),
                    bin.begin() + static_cast<std::ptrdiff_t>(bv.byteOffset + bv.byteLength));
                try {
                    const arcmesh::LinearImage tex = arcmesh::decodePngBytes(pngBytes);
                    if (tex.width == 0 || tex.height == 0 ||
                        tex.rgba.size() != static_cast<std::size_t>(tex.width) * tex.height * 4) {
                        imageToTexture.push_back(-1);
                        continue;
                    }
                    Viewport::TextureImage ti;
                    ti.width = tex.width;
                    ti.height = tex.height;
                    ti.rgba.reserve(static_cast<std::size_t>(tex.width) * tex.height);
                    for (std::size_t p = 0; p < static_cast<std::size_t>(tex.width) * tex.height;
                         ++p) {
                        const std::uint8_t r = linearToSrgbByte(tex.rgba[p * 4 + 0]);
                        const std::uint8_t g = linearToSrgbByte(tex.rgba[p * 4 + 1]);
                        const std::uint8_t b = linearToSrgbByte(tex.rgba[p * 4 + 2]);
                        ti.rgba.push_back(0xFF000000u | (static_cast<std::uint32_t>(b) << 16) |
                                          (static_cast<std::uint32_t>(g) << 8) | r);
                    }
                    imageToTexture.push_back(static_cast<int>(decoded.size()));
                    decoded.push_back(std::move(ti));
                } catch (const std::exception&) {
                    imageToTexture.push_back(-1);
                }
            }
        }
        const auto textureForMaterial = [&](long long materialIndex) -> int {
            const JsonValue* materials = memberArray("materials");
            if (materials == nullptr || materialIndex < 0 ||
                static_cast<std::size_t>(materialIndex) >= materials->items.size()) {
                return -1;
            }
            const JsonValue& mat = materials->items[static_cast<std::size_t>(materialIndex)];
            const JsonValue* pbr = mat.member("pbrMetallicRoughness");
            if (pbr == nullptr) {
                return -1;
            }
            const JsonValue* bct = pbr->member("baseColorTexture");
            long long texIndex = -1;
            if (bct == nullptr || !jsonIntMember(*bct, "index", texIndex)) {
                return -1;
            }
            const JsonValue* textures = memberArray("textures");
            if (textures == nullptr || texIndex < 0 ||
                static_cast<std::size_t>(texIndex) >= textures->items.size()) {
                return -1;
            }
            long long source = -1;
            if (!jsonIntMember(textures->items[static_cast<std::size_t>(texIndex)], "source",
                               source) ||
                source < 0 || static_cast<std::size_t>(source) >= imageToTexture.size()) {
                return -1;
            }
            return imageToTexture[static_cast<std::size_t>(source)];
        };

        verts_.clear();
        tris_.clear();
        uvs_.clear();
        triTexture_.clear();
        textures_.clear();
        hasTexture_ = false;
        texturedTriangles = 0;
        textureWidth = textureHeight = 0;
        std::vector<int> localOfDecoded(decoded.size(), -1); // decoded slot -> textures_ slot

        for (const auto& mesh : meshes->items) {
            const JsonValue* prims = mesh.member("primitives");
            if (prims == nullptr || prims->kind != JsonValue::Kind::array) {
                continue;
            }
            for (const auto& prim : prims->items) {
                const JsonValue* attrs = prim.member("attributes");
                long long posIdx = -1;
                if (attrs == nullptr || !jsonIntMember(*attrs, "POSITION", posIdx) ||
                    posIdx < 0 || static_cast<std::size_t>(posIdx) >= accs.size()) {
                    return fail("primitive without a POSITION accessor");
                }
                std::vector<double> positions;
                if (!readFloats(accs[static_cast<std::size_t>(posIdx)], positions) ||
                    accs[static_cast<std::size_t>(posIdx)].components != 3) {
                    return fail("POSITION accessor is not VEC3 float");
                }
                const std::size_t baseVertex = verts_.size();
                const std::size_t vertexCount = positions.size() / 3;
                for (std::size_t i = 0; i < vertexCount; ++i) {
                    verts_.push_back({positions[i * 3 + 0], positions[i * 3 + 1],
                                      positions[i * 3 + 2]});
                }
                // UVs (optional): kept per-vertex only when counts agree.
                std::vector<double> uvs;
                bool haveUv = false;
                long long uvIdx = -1;
                if (jsonIntMember(*attrs, "TEXCOORD_0", uvIdx) && uvIdx >= 0 &&
                    static_cast<std::size_t>(uvIdx) < accs.size() &&
                    accs[static_cast<std::size_t>(uvIdx)].components == 2 &&
                    readFloats(accs[static_cast<std::size_t>(uvIdx)], uvs) &&
                    uvs.size() == vertexCount * 2) {
                    haveUv = true;
                }
                for (std::size_t i = 0; i < vertexCount; ++i) {
                    uvs_.push_back(haveUv ? std::array<double, 2>{uvs[i * 2 + 0], uvs[i * 2 + 1]}
                                          : std::array<double, 2>{0.0, 0.0});
                }
                long long matIdx = -1;
                jsonIntMember(prim, "material", matIdx);
                const int texSlot = haveUv ? textureForMaterial(matIdx) : -1;
                int localTex = -1;
                if (texSlot >= 0 &&
                    static_cast<std::size_t>(texSlot) < decoded.size()) {
                    int& slot = localOfDecoded[static_cast<std::size_t>(texSlot)];
                    if (slot < 0) {
                        slot = static_cast<int>(textures_.size());
                        textures_.push_back(decoded[static_cast<std::size_t>(texSlot)]);
                    }
                    localTex = slot;
                }
                std::vector<std::uint32_t> indices;
                const JsonValue* idxMember = prim.member("indices");
                long long idxAcc = -1;
                bool indexed = idxMember != nullptr && jsonIntMember(prim, "indices", idxAcc) &&
                               idxAcc >= 0 && static_cast<std::size_t>(idxAcc) < accs.size() &&
                               readIndices(accs[static_cast<std::size_t>(idxAcc)], indices);
                const std::size_t triCount =
                    indexed ? indices.size() / 3 : vertexCount / 3;
                std::size_t appended = 0;
                const auto triAt = [&](const std::array<std::uint32_t, 3>& t) {
                    tris_.push_back({baseVertex + t[0], baseVertex + t[1], baseVertex + t[2]});
                    triTexture_.push_back(localTex);
                    ++appended;
                };
                if (indexed) {
                    for (std::size_t i = 0; i + 2 < indices.size(); i += 3) {
                        if (indices[i] >= vertexCount || indices[i + 1] >= vertexCount ||
                            indices[i + 2] >= vertexCount) {
                            return fail("index accessor references a missing vertex");
                        }
                        triAt({indices[i], indices[i + 1], indices[i + 2]});
                    }
                } else {
                    for (std::size_t i = 0; i + 2 < vertexCount; i += 3) {
                        triAt({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(i + 1),
                               static_cast<std::uint32_t>(i + 2)});
                    }
                }
                if (localTex >= 0) {
                    texturedTriangles += appended;
                }
                static_cast<void>(triCount);
            }
        }
        if (tris_.empty()) {
            return fail("GLB contains no triangles");
        }
        hasTexture_ = texturedTriangles > 0 && !textures_.empty();
        if (hasTexture_) {
            textureWidth = textures_.front().width;
            textureHeight = textures_.front().height;
        }
        finishLoad();
        return true;
    } catch (const std::exception& e) {
        error = L"GLB preview: " + toWide(e.what());
        return false;
    }
}

bool Viewport::loadCameras(const std::filesystem::path& colmapDir, std::wstring& error)
{
    try {
        const arcmesh::ColmapModel model = arcmesh::loadColmapTextModel(colmapDir);
        frustums_.clear();
        for (const auto& [id, image] : model.images) {
            const arcmesh::Camera camera = arcmesh::cameraForImage(model, image);
            const arcmesh::Rigid3 worldToCamera = image.worldToCamera;
            const arcmesh::Vec3 center = worldToCamera.center();
            const arcmesh::Rigid3 cameraToWorld = worldToCamera.inverse();
            const double w = static_cast<double>(camera.width);
            const double h = static_cast<double>(camera.height);
            const double fx = camera.intrinsics.fx;
            const double fy = camera.intrinsics.fy;
            const double cx = camera.intrinsics.cx;
            const double cy = camera.intrinsics.cy;
            const double depth = (w + h) / (fx + fy) * 0.35; // display-only frustum depth
            if (!(fx > 0.0) || !(fy > 0.0) || !std::isfinite(depth)) {
                continue;
            }
            Frustum frustum;
            frustum.label = toWide(image.name);
            frustum.apex = center;
            const double xs[2] = {(0.0 - cx) / fx * depth, (w - cx) / fx * depth};
            const double ys[2] = {(0.0 - cy) / fy * depth, (h - cy) / fy * depth};
            int index = 0;
            for (const double y : ys) {
                for (const double x : xs) {
                    frustum.corners[static_cast<std::size_t>(index++)] =
                        cameraToWorld.apply({x, y, depth});
                }
            }
            frustums_.push_back(frustum);
        }
        if (frustums_.empty()) {
            error = L"COLMAP model contains no usable images";
            return false;
        }
        if (!hasBounds_) {
            // Fit to the cameras when there is no mesh.
            boundsMin_ = boundsMax_ = frustums_.front().apex;
            for (const auto& f : frustums_) {
                for (const auto& c : f.corners) {
                    boundsMin_.x = std::min(boundsMin_.x, c.x);
                    boundsMin_.y = std::min(boundsMin_.y, c.y);
                    boundsMin_.z = std::min(boundsMin_.z, c.z);
                    boundsMax_.x = std::max(boundsMax_.x, c.x);
                    boundsMax_.y = std::max(boundsMax_.y, c.y);
                    boundsMax_.z = std::max(boundsMax_.z, c.z);
                }
            }
            hasBounds_ = true;
            fit();
        }
        return true;
    } catch (const std::exception& e) {
        error = toWide(e.what());
        return false;
    }
}

void Viewport::clearScene()
{
    verts_.clear();
    tris_.clear();
    uvs_.clear();
    triTexture_.clear();
    textures_.clear();
    hasTexture_ = false;
    texturedTriangles = 0;
    textureWidth = textureHeight = 0;
    frustums_.clear();
    hasBounds_ = false;
    sourceTriangles = 0;
    displayedTriangles = 0;
    invalidate();
}

void Viewport::fit()
{
    if (!hasBounds_) {
        target_ = {};
        distance_ = 5.0;
        invalidate();
        return;
    }
    target_ = scaled(boundsMin_ + boundsMax_, 0.5);
    const arcmesh::Vec3 extent = boundsMax_ - boundsMin_;
    const double radius = std::max({norm(extent), 1e-6});
    distance_ = radius / std::tan(fovY_ * 0.5) * 1.15;
    invalidate();
}

void Viewport::projectView(double right[3], double up[3], double fwd[3]) const
{
    const double cy = std::cos(yaw_), sy = std::sin(yaw_);
    const double cp = std::cos(pitch_), sp = std::sin(pitch_);
    // Orthonormal camera basis. fwd is the view direction (eye -> target).
    fwd[0] = sy * cp;
    fwd[1] = sp;
    fwd[2] = cy * cp;
    // right = normalize(cross(fwd, worldUp))
    double r[3] = {-fwd[2], 0.0, fwd[0]};
    const double rn = std::sqrt(r[0] * r[0] + r[2] * r[2]);
    if (rn > 1e-9) {
        r[0] /= rn;
        r[2] /= rn;
    }
    right[0] = r[0];
    right[1] = 0.0;
    right[2] = r[2];
    // up = cross(right, fwd)
    up[0] = right[1] * fwd[2] - right[2] * fwd[1];
    up[1] = right[2] * fwd[0] - right[0] * fwd[2];
    up[2] = right[0] * fwd[1] - right[1] * fwd[0];
}

void Viewport::onMouseDown(int x, int y, bool leftButton)
{
    lastX_ = x;
    lastY_ = y;
    dragging_ = leftButton;
    panning_ = !leftButton;
}

void Viewport::onMouseMove(int x, int y)
{
    if (!dragging_ && !panning_) {
        return;
    }
    const int dx = x - lastX_;
    const int dy = y - lastY_;
    lastX_ = x;
    lastY_ = y;
    if (dragging_) {
        yaw_ -= dx * 0.008;
        pitch_ = std::clamp(pitch_ + dy * 0.008, -1.5, 1.5);
    } else {
        double right[3], up[3], fwd[3];
        projectView(right, up, fwd);
        const double scale = distance_ * 0.0016;
        target_.x += (-dx * right[0] + dy * up[0]) * scale;
        target_.y += (-dx * right[1] + dy * up[1]) * scale;
        target_.z += (-dx * right[2] + dy * up[2]) * scale;
    }
    invalidate();
}

void Viewport::onMouseUp()
{
    dragging_ = false;
    panning_ = false;
}

void Viewport::onMouseWheel(int, int, int delta)
{
    const double factor = std::pow(1.0012, -static_cast<double>(delta));
    distance_ = std::clamp(distance_ * factor, 1e-4, 1e7);
    invalidate();
}

bool Viewport::onKeyDown(WPARAM vk)
{
    if (vk == 'F') {
        fit();
        return true;
    }
    return false;
}

std::wstring Viewport::viewNote() const
{
    std::wstring note = L"LMB orbit · RMB pan · wheel zoom · F fit";
    if (hasTexture_) {
        note += L" · textured GLB preview " + std::to_wstring(textureWidth) + L"x" +
                std::to_wstring(textureHeight) + L" (embedded texture)";
    }
    if (sourceTriangles > displayedTriangles) {
        const std::size_t stride = (sourceTriangles + displayedTriangles - 1) / displayedTriangles;
        note += L" · display 1/" + std::to_wstring(stride) + L" of " +
                std::to_wstring(sourceTriangles) + L" tris (bounded CPU)";
    }
    return note;
}

void Viewport::render(std::uint32_t width, std::uint32_t height,
                      std::vector<std::uint32_t>& pixels) const
{
    pixels.assign(static_cast<std::size_t>(width) * height, kBackground);
    if (width == 0 || height == 0) {
        return;
    }
    std::vector<float> zbuf(static_cast<std::size_t>(width) * height,
                            std::numeric_limits<float>::infinity());

    double right[3], up[3], fwd[3];
    projectView(right, up, fwd);
    const arcmesh::Vec3 eye = target_ - scaled({fwd[0], fwd[1], fwd[2]}, distance_);

    const double tanHalf = std::tan(fovY_ * 0.5);
    const double aspect = static_cast<double>(width) / static_cast<double>(height);

    auto project = [&](const arcmesh::Vec3& world, double& sx, double& sy, double& sz) {
        const arcmesh::Vec3 rel = world - eye;
        const double x = rel.x * right[0] + rel.y * right[1] + rel.z * right[2];
        const double y = rel.x * up[0] + rel.y * up[1] + rel.z * up[2];
        // fwd is the view direction (eye -> target): positive depth in front.
        const double z = rel.x * fwd[0] + rel.y * fwd[1] + rel.z * fwd[2];
        if (z < 1e-6) {
            return false;
        }
        sx = (x / (z * tanHalf * aspect) * 0.5 + 0.5) * width;
        sy = (0.5 - y / (z * tanHalf) * 0.5) * height;
        sz = z;
        return true;
    };

    // Flat-shaded triangles, strided when the mesh is large (bounded CPU).
    const std::size_t stride =
        sourceTriangles > kMaxDisplayTriangles
            ? (sourceTriangles + kMaxDisplayTriangles - 1) / kMaxDisplayTriangles
            : 1;
    const arcmesh::Vec3 light = arcmesh::normalized({-0.4, 0.8, 0.45});

    lastStats = {};
    for (std::size_t t = 0; t < tris_.size(); t += stride) {
        const auto& tri = tris_[t];
        double xs[3], ys[3], zs[3];
        bool ok = true;
        for (int k = 0; k < 3; ++k) {
            ok = project(verts_[tri[static_cast<std::size_t>(k)]], xs[k], ys[k], zs[k]) && ok;
        }
        if (t < 3 && debugSample) {
            *debugSample << "tri " << t << " xs=" << xs[0] << "," << xs[1] << "," << xs[2]
                         << " ys=" << ys[0] << "," << ys[1] << "," << ys[2] << " zs=" << zs[0]
                         << "," << zs[1] << "," << zs[2] << "\n";
        }
        if (!ok) {
            continue;
        }
        const arcmesh::Vec3& a = verts_[tri[0]];
        const arcmesh::Vec3& b = verts_[tri[1]];
        const arcmesh::Vec3& c = verts_[tri[2]];
        const arcmesh::Vec3 n = arcmesh::normalized(arcmesh::cross(b - a, c - a));
        const double shade = std::clamp(0.22 + 0.78 * std::abs(arcmesh::dot(n, light)), 0.0, 1.0);
        const std::uint8_t r = static_cast<std::uint8_t>(0xB9 * shade + 40);
        const std::uint8_t g = static_cast<std::uint8_t>(0xC0 * shade + 40);
        const std::uint8_t bl = static_cast<std::uint8_t>(0xCC * shade + 44);
        const std::uint32_t color = 0xFF000000u | (static_cast<std::uint32_t>(bl) << 16) |
                                    (static_cast<std::uint32_t>(g) << 8) | r;

        // Textured triangles sample the GLB's embedded base-colour texture
        // (perspective-correct UVs); the rest keep the flat PLY shading.
        int texIndex = -1;
        if (hasTexture_ && triTexture_.size() == tris_.size() &&
            uvs_.size() == verts_.size()) {
            const int candidate = triTexture_[t];
            if (candidate >= 0 &&
                static_cast<std::size_t>(candidate) < textures_.size()) {
                texIndex = candidate;
            }
        }
        const double minX = std::min({xs[0], xs[1], xs[2]});
        const double maxX = std::max({xs[0], xs[1], xs[2]});
        const double minY = std::min({ys[0], ys[1], ys[2]});
        const double maxY = std::max({ys[0], ys[1], ys[2]});
        const int x0 = std::max(0, static_cast<int>(std::floor(minX)));
        const int x1 = std::min(static_cast<int>(width) - 1, static_cast<int>(std::ceil(maxX)));
        const int y0 = std::max(0, static_cast<int>(std::floor(minY)));
        const int y1 = std::min(static_cast<int>(height) - 1, static_cast<int>(std::ceil(maxY)));
        const double area = (xs[1] - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (ys[1] - ys[0]);
        if (std::abs(area) < 1e-9) {
            continue;
        }
        ++lastStats.trianglesRasterized;
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const double px = x + 0.5;
                const double py = y + 0.5;
                const double w0 = ((xs[1] - px) * (ys[2] - py) - (xs[2] - px) * (ys[1] - py)) / area;
                const double w1 = ((xs[2] - px) * (ys[0] - py) - (xs[0] - px) * (ys[2] - py)) / area;
                const double w2 = 1.0 - w0 - w1;
                if (w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6) {
                    continue;
                }
                const double z = w0 * zs[0] + w1 * zs[1] + w2 * zs[2];
                const std::size_t idx = static_cast<std::size_t>(y) * width + x;
                if (z < zbuf[idx]) {
                    zbuf[idx] = static_cast<float>(z);
                    if (texIndex >= 0) {
                        const TextureImage& tex = textures_[static_cast<std::size_t>(texIndex)];
                        const double denom = w0 / zs[0] + w1 / zs[1] + w2 / zs[2];
                        double u = 0.0, v = 0.0;
                        if (std::abs(denom) > 1e-12) {
                            const auto& uvA = uvs_[tri[0]];
                            const auto& uvB = uvs_[tri[1]];
                            const auto& uvC = uvs_[tri[2]];
                            u = (w0 * uvA[0] / zs[0] + w1 * uvB[0] / zs[1] +
                                 w2 * uvC[0] / zs[2]) /
                                denom;
                            v = (w0 * uvA[1] / zs[0] + w1 * uvB[1] / zs[1] +
                                 w2 * uvC[1] / zs[2]) /
                                denom;
                        }
                        const double uu = u - std::floor(u);
                        const double vv = v - std::floor(v);
                        const std::size_t tx =
                            std::min<std::size_t>(tex.width - 1,
                                                  static_cast<std::size_t>(uu * tex.width));
                        const std::size_t ty =
                            std::min<std::size_t>(tex.height - 1,
                                                  static_cast<std::size_t>(vv * tex.height));
                        const std::uint32_t texel =
                            tex.rgba[ty * static_cast<std::size_t>(tex.width) + tx];
                        const double factor = 0.82 + 0.18 * shade;
                        const auto scaled = [factor](std::uint32_t channel) {
                            return static_cast<std::uint32_t>(
                                std::clamp(static_cast<double>(channel) * factor, 0.0, 255.0));
                        };
                        pixels[idx] = 0xFF000000u |
                                      (scaled((texel >> 16) & 0xFFu) << 16) |
                                      (scaled((texel >> 8) & 0xFFu) << 8) |
                                      scaled(texel & 0xFFu);
                        ++lastStats.texturedPixels;
                    } else {
                        pixels[idx] = color;
                    }
                    ++lastStats.pixelsWritten;
                }
            }
        }
    }

    // Registered camera frustums as accent wireframes.
    auto plotLine = [&](double x0, double y0, double x1, double y1, std::uint32_t color) {
        const int steps = static_cast<int>(std::max(std::abs(x1 - x0), std::abs(y1 - y0))) + 1;
        for (int i = 0; i <= steps; ++i) {
            const double t = steps ? static_cast<double>(i) / steps : 0.0;
            const int x = static_cast<int>(std::lround(x0 + (x1 - x0) * t));
            const int y = static_cast<int>(std::lround(y0 + (y1 - y0) * t));
            if (x >= 0 && x < static_cast<int>(width) && y >= 0 && y < static_cast<int>(height)) {
                pixels[static_cast<std::size_t>(y) * width + x] = color;
            }
        }
    };
    for (const auto& f : frustums_) {
        double ax, ay, az;
        const bool apexOk = project(f.apex, ax, ay, az);
        double cx[4], cy2[4], cz[4];
        bool cornersOk = true;
        for (int k = 0; k < 4; ++k) {
            cornersOk = project(f.corners[k], cx[k], cy2[k], cz[k]) && cornersOk;
        }
        if (!apexOk || !cornersOk) {
            continue;
        }
        for (int k = 0; k < 4; ++k) {
            plotLine(ax, ay, cx[k], cy2[k], kAccent);
            plotLine(cx[k], cy2[k], cx[(k + 1) % 4], cy2[(k + 1) % 4], kAccent);
        }
    }

    // Border grid hint: none (kept minimal, low-motion).
    (void)kMeshShadeHi;
    (void)kDimLine;
}

} // namespace wb
