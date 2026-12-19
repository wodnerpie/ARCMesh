#include "geometry/glb.h"

#include "image/encode.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <locale>
#include <sstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

// GLB container: a 12-byte header, then chunks of a length, a type and a payload
// whose length is a multiple of 4.
constexpr std::uint32_t kMagic = 0x46546C67u;     // 'glTF'
constexpr std::uint32_t kVersion = 2u;
constexpr std::uint32_t kChunkJson = 0x4E4F534Au; // 'JSON'
constexpr std::uint32_t kChunkBin = 0x004E4942u;  // 'BIN\0'

constexpr std::uint32_t kComponentFloat = 5126u;
constexpr std::uint32_t kComponentUint16 = 5123u;
constexpr std::uint32_t kComponentUint32 = 5125u;
constexpr std::uint32_t kModeTriangles = 4u;
constexpr std::uint32_t kFilterLinear = 9729u;
constexpr std::uint32_t kFilterLinearMipmapLinear = 9987u;
constexpr std::uint32_t kWrapClampToEdge = 33071u;
constexpr std::uint32_t kTargetArrayBuffer = 34962u;
constexpr std::uint32_t kTargetElementArrayBuffer = 34963u;

[[nodiscard]] std::uint16_t readU16(const std::uint8_t* bytes)
{
    return static_cast<std::uint16_t>(bytes[0] | (bytes[1] << 8));
}

[[nodiscard]] std::uint32_t readU32(const std::uint8_t* bytes)
{
    return static_cast<std::uint32_t>(bytes[0]) | (static_cast<std::uint32_t>(bytes[1]) << 8) |
           (static_cast<std::uint32_t>(bytes[2]) << 16) |
           (static_cast<std::uint32_t>(bytes[3]) << 24);
}

[[nodiscard]] std::uint32_t readBig32(const std::uint8_t* bytes)
{
    return (static_cast<std::uint32_t>(bytes[0]) << 24) |
           (static_cast<std::uint32_t>(bytes[1]) << 16) |
           (static_cast<std::uint32_t>(bytes[2]) << 8) | bytes[3];
}

[[nodiscard]] float readFloat(const std::uint8_t* bytes)
{
    const auto bits = readU32(bytes);
    static_assert(sizeof(float) == sizeof(std::uint32_t), "glTF stores float32");
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void appendU32(std::vector<std::uint8_t>& out, std::uint32_t value)
{
    out.push_back(static_cast<std::uint8_t>(value & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((value >> 16) & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((value >> 24) & 0xFFu));
}

void appendU16(std::vector<std::uint8_t>& out, std::uint16_t value)
{
    out.push_back(static_cast<std::uint8_t>(value & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((value >> 8) & 0xFFu));
}

// JSON text formatting. std::to_string is locale dependent and rounds to six
// decimals, which would quietly change a metres-per-unit value, so numbers go
// through a classic-locale stream at round-trip precision instead.
[[nodiscard]] std::string jsonNumber(double value)
{
    if (!std::isfinite(value)) {
        throw std::invalid_argument("A GLB metadata number is not finite.");
    }
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::setprecision(17) << value;
    return text.str();
}

[[nodiscard]] std::string jsonFloat(float value)
{
    if (!std::isfinite(value)) {
        throw std::invalid_argument("A GLB vertex value is not finite.");
    }
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::setprecision(9) << value;
    return text.str();
}

[[nodiscard]] std::string jsonString(std::string_view text)
{
    std::string out;
    out.reserve(text.size() + 2);
    out.push_back('"');
    static constexpr char digits[] = "0123456789abcdef";
    for (const char raw : text) {
        const auto byte = static_cast<unsigned char>(raw);
        switch (raw) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (byte < 0x20) {
                out += "\\u00";
                out.push_back(digits[byte >> 4]);
                out.push_back(digits[byte & 0x0F]);
            } else {
                // Bytes above 0x7F are already UTF-8 from the caller and JSON
                // strings are UTF-8, so they pass through untouched.
                out.push_back(raw);
            }
            break;
        }
    }
    out.push_back('"');
    return out;
}

// ---------------------------------------------------------------------------
// Strict JSON reader for the subset this exporter emits.
// ---------------------------------------------------------------------------

struct JsonValue {
    enum class Kind { null, boolean, number, string, array, object };

    Kind kind = Kind::null;
    bool boolean = false;
    double number = 0.0;
    std::string text;
    std::vector<JsonValue> items;
    std::vector<std::pair<std::string, JsonValue>> members;

    [[nodiscard]] const JsonValue* find(std::string_view key) const
    {
        if (kind != Kind::object) {
            return nullptr;
        }
        for (const auto& member : members) {
            if (member.first == key) {
                return &member.second;
            }
        }
        return nullptr;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view text) : text_(text) {}

    // Parses one value and reports where it ended, so the caller can check the
    // chunk padding itself instead of guessing what trailing bytes mean.
    JsonValue parse(std::size_t& valueEnd)
    {
        skipWhitespace();
        auto value = parseValue(0);
        valueEnd = position_;
        return value;
    }

private:
    [[noreturn]] void fail(const std::string& message) const
    {
        throw std::runtime_error("at offset " + std::to_string(position_) + ": " + message);
    }

    void skipWhitespace()
    {
        while (position_ < text_.size()) {
            const auto character = text_[position_];
            if (character != ' ' && character != '\t' && character != '\n' && character != '\r') {
                break;
            }
            ++position_;
        }
    }

    [[nodiscard]] bool atEnd() const { return position_ >= text_.size(); }
    [[nodiscard]] char peek() const { return text_[position_]; }

    JsonValue parseValue(std::size_t depth)
    {
        if (depth > 32) {
            fail("nesting is deeper than the 32 levels a glTF document may use");
        }
        if (atEnd()) {
            fail("unexpected end of the JSON chunk");
        }
        switch (peek()) {
        case '{':
            return parseObject(depth);
        case '[':
            return parseArray(depth);
        case '"': {
            JsonValue value;
            value.kind = JsonValue::Kind::string;
            value.text = parseString();
            return value;
        }
        case 't':
            return parseKeyword("true", true);
        case 'f':
            return parseKeyword("false", false);
        case 'n':
            parseKeyword("null", false);
            return JsonValue{};
        default:
            if (peek() == '-' || (peek() >= '0' && peek() <= '9')) {
                return parseNumber();
            }
            fail(std::string("unexpected character '") + peek() + "'");
        }
    }

    JsonValue parseKeyword(const char* word, bool boolean)
    {
        const std::string_view literal(word);
        if (text_.compare(position_, literal.size(), literal) != 0) {
            fail(std::string("unknown literal, expected '") + word + "'");
        }
        position_ += literal.size();
        JsonValue value;
        value.kind = JsonValue::Kind::boolean;
        value.boolean = boolean;
        return value;
    }

    JsonValue parseObject(std::size_t depth)
    {
        ++position_; // '{'
        JsonValue value;
        value.kind = JsonValue::Kind::object;
        skipWhitespace();
        if (!atEnd() && peek() == '}') {
            ++position_;
            return value;
        }
        while (true) {
            skipWhitespace();
            if (atEnd() || peek() != '"') {
                fail("expected a quoted member name");
            }
            auto name = parseString();
            skipWhitespace();
            if (atEnd() || peek() != ':') {
                fail("expected ':' after the member name");
            }
            ++position_;
            skipWhitespace();
            for (const auto& member : value.members) {
                if (member.first == name) {
                    fail("duplicate member name \"" + name + "\"");
                }
            }
            value.members.emplace_back(std::move(name), parseValue(depth + 1));
            skipWhitespace();
            if (atEnd()) {
                fail("unterminated object");
            }
            if (peek() == ',') {
                ++position_;
                continue;
            }
            if (peek() == '}') {
                ++position_;
                return value;
            }
            fail("expected ',' or '}' in the object");
        }
    }

    JsonValue parseArray(std::size_t depth)
    {
        ++position_; // '['
        JsonValue value;
        value.kind = JsonValue::Kind::array;
        skipWhitespace();
        if (!atEnd() && peek() == ']') {
            ++position_;
            return value;
        }
        while (true) {
            skipWhitespace();
            value.items.push_back(parseValue(depth + 1));
            skipWhitespace();
            if (atEnd()) {
                fail("unterminated array");
            }
            if (peek() == ',') {
                ++position_;
                continue;
            }
            if (peek() == ']') {
                ++position_;
                return value;
            }
            fail("expected ',' or ']' in the array");
        }
    }

    [[nodiscard]] std::string parseString()
    {
        ++position_; // '"'
        std::string out;
        while (true) {
            if (atEnd()) {
                fail("unterminated string");
            }
            const auto character = static_cast<unsigned char>(text_[position_++]);
            if (character == '"') {
                return out;
            }
            if (character < 0x20) {
                fail("control character in a string");
            }
            if (character != '\\') {
                out.push_back(static_cast<char>(character));
                continue;
            }
            if (atEnd()) {
                fail("unterminated escape sequence");
            }
            const auto escape = text_[position_++];
            switch (escape) {
            case '"':
                out.push_back('"');
                break;
            case '\\':
                out.push_back('\\');
                break;
            case '/':
                out.push_back('/');
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u':
                appendCodePoint(out, parseCodePoint());
                break;
            default:
                fail(std::string("unknown escape '\\") + escape + "'");
            }
        }
    }

    [[nodiscard]] std::uint32_t parseCodePoint()
    {
        auto code = 0u;
        for (int index = 0; index < 4; ++index) {
            if (atEnd()) {
                fail("truncated \\u escape");
            }
            const auto character = static_cast<unsigned char>(text_[position_++]);
            code <<= 4;
            if (character >= '0' && character <= '9') {
                code |= static_cast<std::uint32_t>(character - '0');
            } else if (character >= 'a' && character <= 'f') {
                code |= static_cast<std::uint32_t>(character - 'a' + 10);
            } else if (character >= 'A' && character <= 'F') {
                code |= static_cast<std::uint32_t>(character - 'A' + 10);
            } else {
                fail("non-hexadecimal digit in a \\u escape");
            }
        }
        return code;
    }

    void appendCodePoint(std::string& out, std::uint32_t code)
    {
        if (code >= 0xD800 && code <= 0xDBFF) {
            if (text_.compare(position_, 2, "\\u") != 0) {
                fail("high surrogate without a low surrogate");
            }
            position_ += 2;
            const auto low = parseCodePoint();
            if (low < 0xDC00 || low > 0xDFFF) {
                fail("high surrogate followed by a non-surrogate");
            }
            code = 0x10000u + ((code - 0xD800u) << 10) + (low - 0xDC00u);
        } else if (code >= 0xDC00 && code <= 0xDFFF) {
            fail("lone low surrogate");
        }
        if (code < 0x80) {
            out.push_back(static_cast<char>(code));
        } else if (code < 0x800) {
            out.push_back(static_cast<char>(0xC0u | (code >> 6)));
            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
        } else if (code < 0x10000) {
            out.push_back(static_cast<char>(0xE0u | (code >> 12)));
            out.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (code >> 18)));
            out.push_back(static_cast<char>(0x80u | ((code >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
        }
    }

    JsonValue parseNumber()
    {
        const auto start = position_;
        if (peek() == '-') {
            ++position_;
        }
        if (atEnd()) {
            fail("truncated number");
        }
        if (peek() == '0') {
            ++position_;
        } else if (peek() >= '1' && peek() <= '9') {
            while (!atEnd() && peek() >= '0' && peek() <= '9') {
                ++position_;
            }
        } else {
            fail("expected a digit");
        }
        if (!atEnd() && peek() == '.') {
            ++position_;
            if (atEnd() || peek() < '0' || peek() > '9') {
                fail("expected a digit after '.'");
            }
            while (!atEnd() && peek() >= '0' && peek() <= '9') {
                ++position_;
            }
        }
        if (!atEnd() && (peek() == 'e' || peek() == 'E')) {
            ++position_;
            if (!atEnd() && (peek() == '+' || peek() == '-')) {
                ++position_;
            }
            if (atEnd() || peek() < '0' || peek() > '9') {
                fail("expected a digit in the exponent");
            }
            while (!atEnd() && peek() >= '0' && peek() <= '9') {
                ++position_;
            }
        }
        double value = 0.0;
        const auto result = std::from_chars(text_.data() + start, text_.data() + position_, value);
        if (result.ec != std::errc{} || result.ptr != text_.data() + position_) {
            fail("number is not representable as a double");
        }
        JsonValue out;
        out.kind = JsonValue::Kind::number;
        out.number = value;
        return out;
    }

    std::string_view text_;
    std::size_t position_ = 0;
};

// Member readers. Every field this exporter writes has exactly one type, so a
// mismatched type is reported instead of being coerced.
[[nodiscard]] bool jsonInt(const JsonValue* value, std::string_view name, std::int64_t& out,
                           std::string& error)
{
    if (value == nullptr) {
        error = "missing \"" + std::string(name) + '"';
        return false;
    }
    if (value->kind != JsonValue::Kind::number) {
        error = "\"" + std::string(name) + "\" is not a number";
        return false;
    }
    const auto rounded = std::floor(value->number);
    if (rounded != value->number || std::fabs(value->number) > 9.0e15) {
        error = "\"" + std::string(name) + "\" is not an integer";
        return false;
    }
    out = static_cast<std::int64_t>(value->number);
    return true;
}

[[nodiscard]] bool jsonReal(const JsonValue* value, std::string_view name, double& out,
                            std::string& error)
{
    if (value == nullptr) {
        error = "missing \"" + std::string(name) + '"';
        return false;
    }
    if (value->kind != JsonValue::Kind::number) {
        error = "\"" + std::string(name) + "\" is not a number";
        return false;
    }
    out = value->number;
    return true;
}

[[nodiscard]] bool jsonText(const JsonValue* value, std::string_view name, std::string& out,
                            std::string& error)
{
    if (value == nullptr) {
        error = "missing \"" + std::string(name) + '"';
        return false;
    }
    if (value->kind != JsonValue::Kind::string) {
        error = "\"" + std::string(name) + "\" is not a string";
        return false;
    }
    out = value->text;
    return true;
}

// ---------------------------------------------------------------------------
// Container
// ---------------------------------------------------------------------------

struct GlbFile {
    std::vector<std::uint8_t> bytes;
    JsonValue json;
    std::size_t jsonOffset = 0;
    std::size_t jsonLength = 0;
    std::size_t binOffset = 0;
    std::size_t binLength = 0;
};

[[nodiscard]] bool readFileBytes(const std::filesystem::path& path,
                                 std::vector<std::uint8_t>& bytes, std::string& error)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "cannot open " + path.string();
        return false;
    }
    bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    if (in.bad()) {
        error = "cannot read " + path.string();
        return false;
    }
    return true;
}

// Framing and JSON parse. Everything a later check would otherwise take on faith
// (chunk bounds, the JSON padding) is established here, so a true return leaves
// consistent offsets behind.
[[nodiscard]] bool loadGlb(const std::filesystem::path& path, GlbFile& file,
                           std::vector<std::string>& errors)
{
    std::string readError;
    if (!readFileBytes(path, file.bytes, readError)) {
        errors.push_back(readError);
        return false;
    }
    const auto& bytes = file.bytes;
    if (bytes.size() < 12) {
        errors.push_back("file is " + std::to_string(bytes.size()) +
                         " bytes, shorter than the 12-byte GLB header");
        return false;
    }
    if (readU32(bytes.data()) != kMagic) {
        errors.push_back("bad magic: a GLB starts with 'glTF'");
        return false;
    }
    const auto version = readU32(bytes.data() + 4);
    if (version != kVersion) {
        errors.push_back("container version " + std::to_string(version) + " is not 2");
        return false;
    }
    const auto declaredLength = readU32(bytes.data() + 8);
    if (declaredLength != bytes.size()) {
        errors.push_back("header length " + std::to_string(declaredLength) +
                         " does not match the file size " + std::to_string(bytes.size()));
        return false;
    }

    std::size_t offset = 12;
    std::size_t chunkIndex = 0;
    while (offset + 8 <= bytes.size()) {
        const auto length = readU32(bytes.data() + offset);
        const auto type = readU32(bytes.data() + offset + 4);
        if (length % 4 != 0) {
            errors.push_back("chunk " + std::to_string(chunkIndex) + " length " +
                             std::to_string(length) + " is not a multiple of 4");
            return false;
        }
        if (length > bytes.size() - offset - 8) {
            errors.push_back("chunk " + std::to_string(chunkIndex) + " length " +
                             std::to_string(length) + " overruns the file (truncated GLB)");
            return false;
        }
        if (chunkIndex == 0) {
            if (type != kChunkJson) {
                errors.push_back("the first chunk must be JSON");
                return false;
            }
            file.jsonOffset = offset + 8;
            file.jsonLength = length;
        } else if (chunkIndex == 1 && type == kChunkBin) {
            file.binOffset = offset + 8;
            file.binLength = length;
        } else {
            std::ostringstream message;
            message << "unexpected chunk " << chunkIndex << " of type 0x" << std::hex
                    << std::uppercase << std::setw(8) << std::setfill('0') << type
                    << ": only one JSON chunk followed by one BIN chunk is valid";
            errors.push_back(message.str());
            return false;
        }
        offset += 8 + static_cast<std::size_t>(length);
        ++chunkIndex;
    }
    if (offset != bytes.size()) {
        errors.push_back("chunk walk ended at byte " + std::to_string(offset) + " of " +
                         std::to_string(bytes.size()) + ": trailing bytes are not a chunk");
        return false;
    }
    if (file.jsonLength == 0) {
        errors.push_back("no JSON chunk");
        return false;
    }
    if (file.binLength == 0) {
        errors.push_back("no BIN chunk: the embedded base-colour PNG has nowhere to live");
        return false;
    }

    std::size_t valueEnd = 0;
    try {
        JsonParser parser(std::string_view(
            reinterpret_cast<const char*>(bytes.data()) + file.jsonOffset, file.jsonLength));
        file.json = parser.parse(valueEnd);
    } catch (const std::exception& error) {
        errors.push_back("JSON chunk: " + std::string(error.what()));
        return false;
    }

    const auto payloadEnd = file.jsonOffset + file.jsonLength;
    for (std::size_t index = file.jsonOffset + valueEnd; index < payloadEnd; ++index) {
        if (bytes[index] != 0x20) {
            std::ostringstream message;
            message << "JSON chunk padding: byte " << (index - file.jsonOffset) << " is 0x"
                    << std::hex << std::uppercase << std::setw(2) << std::setfill('0')
                    << static_cast<unsigned>(bytes[index])
                    << ", expected a space (0x20)";
            errors.push_back(message.str());
            return false;
        }
    }
    const auto padding = payloadEnd - file.jsonOffset - valueEnd;
    if (padding > 3) {
        errors.push_back("JSON chunk has " + std::to_string(padding) +
                         " padding bytes; padding to a multiple of 4 needs at most 3");
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Document resolution
// ---------------------------------------------------------------------------

struct ViewInfo {
    std::size_t byteOffset = 0;
    std::size_t byteLength = 0;
    std::size_t stride = 0; // 0 when the bufferView has no byteStride
};

struct AccessorInfo {
    std::uint32_t componentType = 0;
    std::size_t componentSize = 0;
    std::size_t components = 0;
    std::size_t count = 0;
    std::size_t stride = 0;
    std::size_t offset = 0; // absolute offset of element 0 in the file
};

struct GlbMesh {
    AccessorInfo position;
    AccessorInfo normal;
    AccessorInfo uv;
    AccessorInfo indices;
    const JsonValue* positionMin = nullptr;
    const JsonValue* positionMax = nullptr;
    std::size_t pngOffset = 0;
    std::size_t pngLength = 0;
};

[[nodiscard]] bool componentsOf(const std::string& type, std::size_t& components)
{
    if (type == "SCALAR") {
        components = 1;
    } else if (type == "VEC2") {
        components = 2;
    } else if (type == "VEC3") {
        components = 3;
    } else {
        return false;
    }
    return true;
}

[[nodiscard]] std::size_t componentSizeOf(std::uint32_t componentType)
{
    switch (componentType) {
    case kComponentFloat:
    case kComponentUint32:
        return 4;
    case kComponentUint16:
        return 2;
    default:
        return 0;
    }
}

[[nodiscard]] bool isPermittedIndexComponentType(std::uint32_t componentType)
{
    return componentType == kComponentUint16 || componentType == kComponentUint32;
}

// glTF 2.0 (3.7.2): an indices accessor MUST NOT contain the component type's
// maximum value (65535 for UINT16, 4294967295 for UINT32), because that value
// triggers primitive restart. validateGlb and readGlbGeometry share this
// per-element check, applied inside their existing all-elements index scans,
// so a reserved value at any element is rejected by both.
[[nodiscard]] std::string primaryIndexValueError(std::uint32_t componentType, std::uint32_t value,
                                                 std::size_t element, std::size_t vertexCount)
{
    if (componentType == kComponentUint16 && value == 65535u) {
        return "index 65535 at element " + std::to_string(element) +
               " is the reserved UINT16 primitive-restart value "
               "(glTF indices accessors MUST NOT contain 65535)";
    }
    if (componentType == kComponentUint32 && value == 4294967295u) {
        return "index 4294967295 at element " + std::to_string(element) +
               " is the reserved UINT32 primitive-restart value "
               "(glTF indices accessors MUST NOT contain 4294967295)";
    }
    if (value >= vertexCount) {
        return "index " + std::to_string(value) + " at element " + std::to_string(element) +
               " is out of range for " + std::to_string(vertexCount) + " vertices";
    }
    return {};
}

[[nodiscard]] const std::vector<JsonValue>* arrayMember(const JsonValue& object,
                                                        std::string_view name,
                                                        std::string& error)
{
    const auto* value = object.find(name);
    if (value == nullptr || value->kind != JsonValue::Kind::array) {
        error = "missing \"" + std::string(name) + "\" array";
        return nullptr;
    }
    return &value->items;
}

[[nodiscard]] bool resolveAccessor(const GlbFile& file, const std::vector<JsonValue>& accessors,
                                   const std::vector<ViewInfo>& views, std::size_t index,
                                   AccessorInfo& info, std::string& error)
{
    const std::string prefix = "accessor " + std::to_string(index);
    if (index >= accessors.size()) {
        error = prefix + " does not exist (" + std::to_string(accessors.size()) + " accessors)";
        return false;
    }
    const auto& accessor = accessors[index];
    if (accessor.kind != JsonValue::Kind::object) {
        error = prefix + " is not an object";
        return false;
    }
    std::int64_t viewIndex = -1;
    std::int64_t byteOffset = 0;
    std::int64_t count = 0;
    std::int64_t componentType = 0;
    std::string type;
    if (!jsonText(accessor.find("type"), "type", type, error) ||
        !jsonInt(accessor.find("componentType"), "componentType", componentType, error) ||
        !jsonInt(accessor.find("count"), "count", count, error) ||
        !jsonInt(accessor.find("bufferView"), "bufferView", viewIndex, error) ||
        (accessor.find("byteOffset") != nullptr &&
         !jsonInt(accessor.find("byteOffset"), "byteOffset", byteOffset, error))) {
        error = prefix + ": " + error;
        return false;
    }

    std::size_t components = 0;
    if (!componentsOf(type, components)) {
        error = prefix + " has unsupported type \"" + type + "\"";
        return false;
    }
    const auto componentSize = componentSizeOf(static_cast<std::uint32_t>(componentType));
    if (componentSize == 0) {
        error = prefix + " has unsupported componentType " + std::to_string(componentType);
        return false;
    }
    if (count < 0 || byteOffset < 0) {
        error = prefix + " has a negative count or byteOffset";
        return false;
    }
    if (viewIndex < 0 || static_cast<std::size_t>(viewIndex) >= views.size()) {
        error = prefix + " references bufferView " + std::to_string(viewIndex) + " of " +
                std::to_string(views.size());
        return false;
    }
    const auto& view = views[static_cast<std::size_t>(viewIndex)];
    const auto elementSize = components * componentSize;
    const auto stride = view.stride != 0 ? view.stride : elementSize;
    if (stride < elementSize) {
        error = prefix + ": bufferView " + std::to_string(viewIndex) + " stride " +
                std::to_string(stride) + " is smaller than the " +
                std::to_string(elementSize) + "-byte element";
        return false;
    }
    const auto accessorOffset = static_cast<std::size_t>(byteOffset);
    const auto elementCount = static_cast<std::size_t>(count);
    const auto needed = elementCount == 0 ? 0 : (elementCount - 1) * stride + elementSize;
    if (accessorOffset > view.byteLength || needed > view.byteLength - accessorOffset) {
        error = prefix + " overflows its bufferView " + std::to_string(viewIndex) +
                ": byteOffset " + std::to_string(accessorOffset) + " + " +
                std::to_string(elementCount) + " elements of " + std::to_string(elementSize) +
                " bytes at stride " + std::to_string(stride) + " needs " +
                std::to_string(needed) + " bytes of " + std::to_string(view.byteLength);
        return false;
    }
    if ((view.byteOffset + accessorOffset) % componentSize != 0) {
        error = prefix + " is misaligned: bufferView offset " + std::to_string(view.byteOffset) +
                " + accessor offset " + std::to_string(accessorOffset) +
                " is not a multiple of the " + std::to_string(componentSize) + "-byte component";
        return false;
    }

    info.componentType = static_cast<std::uint32_t>(componentType);
    info.componentSize = componentSize;
    info.components = components;
    info.count = elementCount;
    info.stride = stride;
    info.offset = file.binOffset + view.byteOffset + accessorOffset;
    if (info.offset > file.bytes.size()) {
        error = prefix + " starts past the end of the file";
        return false;
    }
    return true;
}

// Resolves the one-mesh, one-primitive, one-material document this exporter
// writes and checks every bufferView and accessor bound on the way. validateGlb
// and readGlbGeometry both start here, so they agree on structure.
[[nodiscard]] bool resolveMesh(const GlbFile& file, GlbMesh& mesh,
                               std::vector<std::string>& errors,
                               GlbValidation* validation = nullptr)
{
    const auto& root = file.json;
    if (root.kind != JsonValue::Kind::object) {
        errors.push_back("glTF root must be a JSON object");
        return false;
    }

    const auto* asset = root.find("asset");
    std::string version;
    std::string ignored;
    if (asset == nullptr || asset->kind != JsonValue::Kind::object) {
        errors.push_back("missing \"asset\" object");
        return false;
    }
    if (!jsonText(asset->find("version"), "version", version, ignored) || version != "2.0") {
        errors.push_back("asset.version must be \"2.0\"");
        return false;
    }
    // The export contract puts the provenance block in asset.extras: a consumer
    // that ignores extras still gets a generator name, one that reads them gets
    // the scale status as well.
    if (asset->find("generator") == nullptr || asset->find("extras") == nullptr) {
        errors.push_back("asset must record a generator and extras provenance");
        return false;
    }

    std::string error;
    const auto* buffers = arrayMember(root, "buffers", error);
    if (buffers == nullptr) {
        errors.push_back(error);
        return false;
    }
    if (buffers->size() != 1) {
        errors.push_back("exactly one buffer is allowed, found " +
                         std::to_string(buffers->size()));
        return false;
    }
    const auto& buffer = (*buffers)[0];
    if (buffer.kind != JsonValue::Kind::object) {
        errors.push_back("buffer 0 is not an object");
        return false;
    }
    if (buffer.find("uri") != nullptr) {
        errors.push_back("buffer 0 must not have a uri: the payload is embedded in the BIN chunk");
        return false;
    }
    std::int64_t bufferLength = 0;
    if (!jsonInt(buffer.find("byteLength"), "byteLength", bufferLength, error) ||
        bufferLength <= 0) {
        errors.push_back("buffer 0 byteLength is missing or not positive");
        return false;
    }
    if (static_cast<std::uint64_t>(bufferLength) > file.binLength) {
        errors.push_back("buffer 0 byteLength " + std::to_string(bufferLength) +
                         " exceeds the BIN chunk length " + std::to_string(file.binLength));
        return false;
    }
    const auto binPadding = file.binLength - static_cast<std::size_t>(bufferLength);
    if (binPadding > 3) {
        errors.push_back("buffer 0 byteLength " + std::to_string(bufferLength) + " leaves " +
                         std::to_string(binPadding) +
                         " padding bytes in the BIN chunk; at most 3 are allowed");
        return false;
    }
    for (std::size_t index = 0; index < binPadding; ++index) {
        if (file.bytes[file.binOffset + static_cast<std::size_t>(bufferLength) + index] != 0) {
            errors.push_back("BIN chunk padding byte " + std::to_string(index) +
                             " is not zero");
            return false;
        }
    }

    const auto* views = arrayMember(root, "bufferViews", error);
    if (views == nullptr) {
        errors.push_back(error);
        return false;
    }
    if (views->size() < 5) {
        errors.push_back("expected at least 5 bufferViews (image, POSITION, NORMAL, TEXCOORD_0, "
                         "indices), found " +
                         std::to_string(views->size()));
        return false;
    }
    std::vector<ViewInfo> viewInfo(views->size());
    for (std::size_t index = 0; index < views->size(); ++index) {
        const auto& view = (*views)[index];
        const std::string prefix = "bufferView " + std::to_string(index);
        if (view.kind != JsonValue::Kind::object) {
            errors.push_back(prefix + " is not an object");
            return false;
        }
        std::int64_t bufferIndex = 0;
        std::int64_t byteOffset = 0;
        std::int64_t byteLength = 0;
        std::int64_t stride = 0;
        if (!jsonInt(view.find("buffer"), "buffer", bufferIndex, error) || bufferIndex != 0) {
            errors.push_back(prefix + " must reference buffer 0");
            return false;
        }
        if (view.find("byteOffset") != nullptr &&
            !jsonInt(view.find("byteOffset"), "byteOffset", byteOffset, error)) {
            errors.push_back(prefix + ": " + error);
            return false;
        }
        if (!jsonInt(view.find("byteLength"), "byteLength", byteLength, error) ||
            byteLength <= 0) {
            errors.push_back(prefix + " byteLength is missing or not positive");
            return false;
        }
        if (view.find("byteStride") != nullptr &&
            (!jsonInt(view.find("byteStride"), "byteStride", stride, error) || stride < 4 ||
             stride % 4 != 0)) {
            errors.push_back(prefix + " byteStride must be a positive multiple of 4");
            return false;
        }
        if (byteOffset < 0 || static_cast<std::uint64_t>(byteOffset) +
                                      static_cast<std::uint64_t>(byteLength) >
                                  static_cast<std::uint64_t>(bufferLength)) {
            errors.push_back(prefix + " [" + std::to_string(byteOffset) + ", " +
                             std::to_string(byteOffset + byteLength) +
                             ") exceeds the buffer byteLength " + std::to_string(bufferLength));
            return false;
        }
        if (byteOffset % 4 != 0) {
            errors.push_back(prefix + " byteOffset " + std::to_string(byteOffset) +
                             " is not 4-byte aligned");
            return false;
        }
        viewInfo[index].byteOffset = static_cast<std::size_t>(byteOffset);
        viewInfo[index].byteLength = static_cast<std::size_t>(byteLength);
        viewInfo[index].stride = static_cast<std::size_t>(stride);
    }

    const auto* accessors = arrayMember(root, "accessors", error);
    if (accessors == nullptr) {
        errors.push_back(error);
        return false;
    }
    if (accessors->size() < 4) {
        errors.push_back("expected at least 4 accessors, found " +
                         std::to_string(accessors->size()));
        return false;
    }

    const auto* meshes = arrayMember(root, "meshes", error);
    if (meshes == nullptr) {
        errors.push_back(error);
        return false;
    }
    if (meshes->size() != 1) {
        errors.push_back("exactly one mesh is allowed, found " + std::to_string(meshes->size()));
        return false;
    }
    const auto& meshObject = (*meshes)[0];
    if (meshObject.kind != JsonValue::Kind::object) {
        errors.push_back("mesh 0 is not an object");
        return false;
    }
    const auto* primitives = arrayMember(meshObject, "primitives", error);
    if (primitives == nullptr) {
        errors.push_back(error);
        return false;
    }
    if (primitives->size() < 1 || primitives->size() > 2) {
        errors.push_back("one primitive (two when a labelled inferred-fill primitive is "
                         "present) is allowed, found " +
                         std::to_string(primitives->size()));
        return false;
    }
    const auto& primitive = (*primitives)[0];
    if (primitive.kind != JsonValue::Kind::object) {
        errors.push_back("primitive 0 is not an object");
        return false;
    }
    std::int64_t mode = kModeTriangles;
    if (primitive.find("mode") != nullptr &&
        !jsonInt(primitive.find("mode"), "mode", mode, error)) {
        errors.push_back("primitive 0: " + error);
        return false;
    }
    if (mode != kModeTriangles) {
        errors.push_back("primitive 0 mode " + std::to_string(mode) + " is not TRIANGLES (4)");
        return false;
    }
    const auto* attributes = primitive.find("attributes");
    if (attributes == nullptr || attributes->kind != JsonValue::Kind::object) {
        errors.push_back("primitive 0 has no attributes object");
        return false;
    }
    std::int64_t positionIndex = -1;
    std::int64_t normalIndex = -1;
    std::int64_t uvIndex = -1;
    std::int64_t indexIndex = -1;
    if (!jsonInt(attributes->find("POSITION"), "POSITION", positionIndex, error) ||
        !jsonInt(attributes->find("NORMAL"), "NORMAL", normalIndex, error) ||
        !jsonInt(attributes->find("TEXCOORD_0"), "TEXCOORD_0", uvIndex, error) ||
        !jsonInt(primitive.find("indices"), "indices", indexIndex, error)) {
        errors.push_back("primitive 0: " + error);
        return false;
    }

    if (!resolveAccessor(file, *accessors, viewInfo, static_cast<std::size_t>(positionIndex),
                         mesh.position, error) ||
        !resolveAccessor(file, *accessors, viewInfo, static_cast<std::size_t>(normalIndex),
                         mesh.normal, error) ||
        !resolveAccessor(file, *accessors, viewInfo, static_cast<std::size_t>(uvIndex), mesh.uv,
                         error) ||
        !resolveAccessor(file, *accessors, viewInfo, static_cast<std::size_t>(indexIndex),
                         mesh.indices, error)) {
        errors.push_back(error);
        return false;
    }
    if (mesh.position.components != 3 || mesh.position.componentType != kComponentFloat) {
        errors.push_back("POSITION must be a VEC3 float accessor");
        return false;
    }
    if (mesh.normal.components != 3 || mesh.normal.componentType != kComponentFloat) {
        errors.push_back("NORMAL must be a VEC3 float accessor");
        return false;
    }
    if (mesh.uv.components != 2 || mesh.uv.componentType != kComponentFloat) {
        errors.push_back("TEXCOORD_0 must be a VEC2 float accessor");
        return false;
    }
    if (mesh.indices.components != 1) {
        errors.push_back("the index accessor must be SCALAR");
        return false;
    }
    if (!isPermittedIndexComponentType(mesh.indices.componentType)) {
        errors.push_back("the index accessor is neither UINT16 nor UINT32");
        return false;
    }
    if (mesh.normal.count != mesh.position.count || mesh.uv.count != mesh.position.count) {
        errors.push_back("attribute counts differ: POSITION " +
                         std::to_string(mesh.position.count) + ", NORMAL " +
                         std::to_string(mesh.normal.count) + ", TEXCOORD_0 " +
                         std::to_string(mesh.uv.count));
        return false;
    }
    const auto& positionAccessor = (*accessors)[static_cast<std::size_t>(positionIndex)];
    mesh.positionMin = positionAccessor.find("min");
    mesh.positionMax = positionAccessor.find("max");

    // Material and texture wiring: exactly one base-colour texture sourced from
    // the embedded PNG, with the sampler an atlas albedo needs.
    std::int64_t materialIndex = -1;
    if (!jsonInt(primitive.find("material"), "material", materialIndex, error) ||
        materialIndex != 0) {
        errors.push_back("primitive 0 must reference material 0");
        return false;
    }
    const auto* materials = arrayMember(root, "materials", error);
    if (materials == nullptr || materials->size() < 1 || materials->size() > 2) {
        errors.push_back("one material (two when a labelled inferred-fill primitive is "
                         "present) is allowed");
        return false;
    }
    // A second primitive may only be the labelled inferred fill: positions and normals,
    // no UVs (no view observed those faces), on a second material with no base-colour
    // texture of its own.
    if (primitives->size() == 2) {
        const auto& fillPrimitive = (*primitives)[1];
        const auto* fillAttributes = fillPrimitive.kind == JsonValue::Kind::object
                                         ? fillPrimitive.find("attributes")
                                         : nullptr;
        std::int64_t fillMaterial = -1;
        if (fillAttributes == nullptr || fillAttributes->kind != JsonValue::Kind::object ||
            fillAttributes->find("POSITION") == nullptr ||
            fillAttributes->find("NORMAL") == nullptr ||
            fillAttributes->find("TEXCOORD_0") != nullptr ||
            !jsonInt(fillPrimitive.find("indices"), "indices", indexIndex, error) ||
            !jsonInt(fillPrimitive.find("material"), "material", fillMaterial, error) ||
            fillMaterial != 1) {
            errors.push_back("primitive 1 must be the inferred-fill primitive: POSITION and "
                             "NORMAL only, indices, material 1");
            return false;
        }
        if (materials->size() != 2) {
            errors.push_back("two primitives need two materials");
            return false;
        }
        const auto& fillMaterialValue = (*materials)[1];
        const auto* fillPbr = fillMaterialValue.kind == JsonValue::Kind::object
                                  ? fillMaterialValue.find("pbrMetallicRoughness")
                                  : nullptr;
        if (fillPbr == nullptr || fillPbr->kind != JsonValue::Kind::object ||
            fillPbr->find("baseColorTexture") != nullptr) {
            errors.push_back("material 1 (inferred fill) must not carry a baseColorTexture");
            return false;
        }
        // First-class validation of the fill primitive: its three accessors must exist,
        // have the declared types, and every fill index must address the fill
        // primitive's own POSITION accessor (Blender rejects out-of-range indices).
        const auto* fillAttrs = fillPrimitive.kind == JsonValue::Kind::object
                                    ? fillPrimitive.find("attributes")
                                    : nullptr;
        std::int64_t fillPos = -1, fillNrm = -1, fillIdx = -1;
        if (fillAttrs == nullptr ||
            !jsonInt(fillAttrs->find("POSITION"), "POSITION", fillPos, error) ||
            !jsonInt(fillAttrs->find("NORMAL"), "NORMAL", fillNrm, error) ||
            !jsonInt(fillPrimitive.find("indices"), "indices", fillIdx, error)) {
            errors.push_back("primitive 1: " + error);
            return false;
        }
        AccessorInfo posInfo, nrmInfo, idxInfo;
        if (!resolveAccessor(file, *accessors, viewInfo, static_cast<std::size_t>(fillPos),
                             posInfo, error) ||
            !resolveAccessor(file, *accessors, viewInfo, static_cast<std::size_t>(fillNrm),
                             nrmInfo, error) ||
            !resolveAccessor(file, *accessors, viewInfo, static_cast<std::size_t>(fillIdx),
                             idxInfo, error)) {
            errors.push_back("primitive 1: " + error);
            return false;
        }
        if (posInfo.components != 3 || posInfo.componentType != kComponentFloat ||
            nrmInfo.components != 3 || nrmInfo.componentType != kComponentFloat) {
            errors.push_back("primitive 1 POSITION/NORMAL must be VEC3 float accessors");
            return false;
        }
        if (idxInfo.components != 1 || idxInfo.componentType != kComponentUint32) {
            errors.push_back("primitive 1 indices must be a SCALAR uint32 accessor");
            return false;
        }
        if (posInfo.count != nrmInfo.count) {
            errors.push_back("primitive 1 POSITION/NORMAL counts differ");
            return false;
        }
        if (idxInfo.count % 3 != 0) {
            errors.push_back("primitive 1 index count is not a multiple of 3");
            return false;
        }
        const auto* bin = file.bytes.data();
        std::size_t outOfRange = 0;
        for (std::size_t i = 0; i < idxInfo.count; ++i) {
            const auto value = readU32(bin + idxInfo.offset + i * idxInfo.stride);
            if (value == 4294967295u) {
                errors.push_back("primitive 1 index 4294967295 at element " + std::to_string(i) +
                                 " is the reserved UINT32 primitive-restart value "
                                 "(glTF indices accessors MUST NOT contain 4294967295)");
                return false;
            }
            if (value >= posInfo.count) {
                ++outOfRange;
            }
        }
        if (outOfRange != 0) {
            errors.push_back("primitive 1 has " + std::to_string(outOfRange) +
                             " indices outside its POSITION range of " +
                             std::to_string(posInfo.count));
            return false;
        }
        if (validation != nullptr) {
            validation->hasFillPrimitive = true;
            validation->fillVertices = posInfo.count;
            validation->fillTriangles = idxInfo.count / 3;
        }
    }
    const auto& material = (*materials)[0];
    const auto* pbr =
        material.kind == JsonValue::Kind::object ? material.find("pbrMetallicRoughness") : nullptr;
    if (pbr == nullptr || pbr->kind != JsonValue::Kind::object) {
        errors.push_back("material 0 has no pbrMetallicRoughness object");
        return false;
    }
    const auto* baseColor = pbr->find("baseColorTexture");
    std::int64_t textureIndex = -1;
    if (baseColor == nullptr || baseColor->kind != JsonValue::Kind::object ||
        !jsonInt(baseColor->find("index"), "index", textureIndex, error)) {
        errors.push_back("material 0 has no baseColorTexture index");
        return false;
    }
    if (textureIndex != 0) {
        errors.push_back("material 0 baseColorTexture must reference texture 0");
        return false;
    }
    double metallic = -1.0;
    double roughness = -1.0;
    if (!jsonReal(pbr->find("metallicFactor"), "metallicFactor", metallic, error) ||
        !jsonReal(pbr->find("roughnessFactor"), "roughnessFactor", roughness, error)) {
        errors.push_back("material 0: " + error);
        return false;
    }
    if (metallic != 0.0 || roughness != 1.0) {
        errors.push_back("material 0 must be metallic 0 and roughness 1 for a photogrammetry "
                         "albedo, got " +
                         jsonNumber(metallic) + " and " + jsonNumber(roughness));
        return false;
    }

    const auto* textures = arrayMember(root, "textures", error);
    if (textures == nullptr || textures->size() != 1) {
        errors.push_back("exactly one texture is allowed");
        return false;
    }
    const auto& texture = (*textures)[0];
    std::int64_t sourceIndex = -1;
    std::int64_t samplerIndex = -1;
    if (texture.kind != JsonValue::Kind::object ||
        !jsonInt(texture.find("source"), "source", sourceIndex, error) ||
        !jsonInt(texture.find("sampler"), "sampler", samplerIndex, error)) {
        errors.push_back("texture 0 needs a source and a sampler");
        return false;
    }
    if (sourceIndex != 0 || samplerIndex != 0) {
        errors.push_back("texture 0 must use image 0 and sampler 0");
        return false;
    }

    const auto* samplers = arrayMember(root, "samplers", error);
    if (samplers == nullptr || samplers->size() != 1) {
        errors.push_back("exactly one sampler is allowed");
        return false;
    }
    const auto& sampler = (*samplers)[0];
    std::int64_t wrapS = 0;
    std::int64_t wrapT = 0;
    std::int64_t magFilter = 0;
    std::int64_t minFilter = 0;
    if (sampler.kind != JsonValue::Kind::object ||
        !jsonInt(sampler.find("wrapS"), "wrapS", wrapS, error) ||
        !jsonInt(sampler.find("wrapT"), "wrapT", wrapT, error) ||
        !jsonInt(sampler.find("magFilter"), "magFilter", magFilter, error) ||
        !jsonInt(sampler.find("minFilter"), "minFilter", minFilter, error)) {
        errors.push_back("sampler 0 needs wrapS, wrapT, magFilter and minFilter");
        return false;
    }
    if (wrapS != kWrapClampToEdge || wrapT != kWrapClampToEdge) {
        errors.push_back("sampler 0 must clamp to edge: an atlas is not a tiling texture");
        return false;
    }
    if (magFilter != kFilterLinear) {
        errors.push_back("sampler 0 magFilter must be LINEAR (9729)");
        return false;
    }
    if (minFilter != kFilterLinearMipmapLinear && minFilter != kFilterLinear) {
        errors.push_back("sampler 0 minFilter must be linear (9987 or 9729)");
        return false;
    }

    const auto* images = arrayMember(root, "images", error);
    if (images == nullptr || images->size() != 1) {
        errors.push_back("exactly one image is allowed");
        return false;
    }
    const auto& image = (*images)[0];
    std::string mimeType;
    std::int64_t imageView = -1;
    if (image.kind != JsonValue::Kind::object ||
        !jsonText(image.find("mimeType"), "mimeType", mimeType, error) ||
        !jsonInt(image.find("bufferView"), "bufferView", imageView, error)) {
        errors.push_back("image 0 needs a mimeType and a bufferView");
        return false;
    }
    if (mimeType != "image/png") {
        errors.push_back("image 0 mimeType must be \"image/png\", got \"" + mimeType + '"');
        return false;
    }
    if (image.find("uri") != nullptr) {
        errors.push_back("image 0 must not have a uri: the PNG lives in the BIN chunk");
        return false;
    }
    if (imageView < 0 || static_cast<std::size_t>(imageView) >= viewInfo.size()) {
        errors.push_back("image 0 references bufferView " + std::to_string(imageView) + " of " +
                         std::to_string(viewInfo.size()));
        return false;
    }
    mesh.pngOffset = file.binOffset + viewInfo[static_cast<std::size_t>(imageView)].byteOffset;
    mesh.pngLength = viewInfo[static_cast<std::size_t>(imageView)].byteLength;

    std::int64_t sceneIndex = -1;
    if (!jsonInt(root.find("scene"), "scene", sceneIndex, error) || sceneIndex != 0) {
        errors.push_back("the default scene must be 0");
        return false;
    }
    const auto* scenes = arrayMember(root, "scenes", error);
    if (scenes == nullptr || scenes->size() != 1) {
        errors.push_back("exactly one scene is allowed");
        return false;
    }
    const auto& scene = (*scenes)[0];
    if (scene.kind != JsonValue::Kind::object) {
        errors.push_back("scene 0 is not an object");
        return false;
    }
    const auto* sceneNodes = arrayMember(scene, "nodes", error);
    if (sceneNodes == nullptr) {
        errors.push_back("scene 0 has no nodes array");
        return false;
    }
    if (sceneNodes->size() != 1) {
        errors.push_back("scene 0 must reference exactly one node, found " +
                         std::to_string(sceneNodes->size()));
        return false;
    }
    const auto& sceneNode = (*sceneNodes)[0];
    if (sceneNode.kind != JsonValue::Kind::number || sceneNode.number != 0.0) {
        errors.push_back("scene 0 must reference node 0");
        return false;
    }
    const auto* nodes = arrayMember(root, "nodes", error);
    if (nodes == nullptr || nodes->size() != 1) {
        errors.push_back("exactly one node is allowed");
        return false;
    }
    const auto& node = (*nodes)[0];
    std::int64_t nodeMesh = -1;
    if (node.kind != JsonValue::Kind::object ||
        !jsonInt(node.find("mesh"), "mesh", nodeMesh, error) || nodeMesh != 0) {
        errors.push_back("node 0 must reference mesh 0");
        return false;
    }
    // Triangle-list shape, common to validateGlb and readGlbGeometry: one or
    // two trailing indices past the last complete triangle (or none at all)
    // is malformed in both paths. The count error keeps its precedence over
    // per-element index-value errors, which both callers scan only after
    // resolveMesh succeeds; the inferred-fill count check above is unchanged.
    if (mesh.indices.count % 3 != 0) {
        errors.push_back("index count " + std::to_string(mesh.indices.count) +
                         " is not a multiple of 3");
        return false;
    }
    if (mesh.indices.count == 0) {
        errors.push_back("the primitive has no triangles");
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// PNG checks
// ---------------------------------------------------------------------------

struct PngHeader {
    bool ok = false;
    std::string error;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
};

[[nodiscard]] PngHeader parsePngHeader(std::span<const std::uint8_t> bytes)
{
    PngHeader header;
    static constexpr std::array<std::uint8_t, 8> signature{137, 80, 78, 71, 13, 10, 26, 10};
    if (bytes.size() < signature.size() ||
        !std::equal(signature.begin(), signature.end(), bytes.begin())) {
        header.error = "does not start with the PNG signature";
        return header;
    }
    std::size_t offset = signature.size();
    bool sawIhdr = false;
    while (offset + 12 <= bytes.size()) {
        const auto length = readBig32(bytes.data() + offset);
        if (length > bytes.size() - offset - 12) {
            header.error = "chunk of " + std::to_string(length) + " bytes at offset " +
                           std::to_string(offset) +
                           " runs past the end of the bufferView (truncated PNG)";
            return header;
        }
        const auto* type = bytes.data() + offset + 4;
        if (!sawIhdr) {
            if (std::memcmp(type, "IHDR", 4) != 0) {
                header.error = "does not start with an IHDR chunk";
                return header;
            }
            if (length != 13) {
                header.error = "has an IHDR of " + std::to_string(length) + " bytes, not 13";
                return header;
            }
            header.width = readBig32(bytes.data() + offset + 8);
            header.height = readBig32(bytes.data() + offset + 12);
            if (header.width == 0 || header.height == 0) {
                header.error = "has a zero IHDR dimension";
                return header;
            }
            sawIhdr = true;
        }
        const bool isEnd = std::memcmp(type, "IEND", 4) == 0;
        offset += 12 + static_cast<std::size_t>(length);
        if (isEnd) {
            if (offset != bytes.size()) {
                header.error = "has " + std::to_string(bytes.size() - offset) +
                               " bytes after IEND inside the bufferView";
                return header;
            }
            header.ok = true;
            return header;
        }
    }
    header.error = "does not end with an IEND chunk (truncated PNG)";
    return header;
}

[[noreturn]] void throwErrors(const std::filesystem::path& path,
                              const std::vector<std::string>& errors)
{
    std::string message = "Invalid GLB " + path.string() + ":";
    for (const auto& error : errors) {
        message += "\n  " + error;
    }
    throw std::runtime_error(message);
}

} // namespace

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

void writeGlb(const std::filesystem::path& path, const Mesh& mesh, const AtlasLayout& layout,
              const Texture& texture, const GlbExportOptions& options, GlbReport* report)
{
    if (layout.vertices.empty() || layout.triangles.empty()) {
        throw std::invalid_argument("GLB export needs a non-empty atlas layout.");
    }
    if (texture.width == 0 || texture.height == 0) {
        throw std::invalid_argument("GLB export needs a baked base-colour texture.");
    }
    if (texture.width != layout.width || texture.height != layout.height) {
        throw std::invalid_argument("Baked texture is " + std::to_string(texture.width) + "x" +
                                    std::to_string(texture.height) +
                                    " texels but the atlas layout is " +
                                    std::to_string(layout.width) + "x" +
                                    std::to_string(layout.height) + ".");
    }
    const std::size_t texelCount = texture.texelCount();
    if (texture.rgb.size() < texelCount * 3 || texture.valid.size() < texelCount ||
        texture.gutter.size() < texelCount) {
        throw std::invalid_argument("Baked texture buffers are smaller than its dimensions.");
    }
    if (layout.vertices.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("GLB vertex count exceeds uint32.");
    }

    const std::size_t vertexCount = layout.vertices.size();
    const std::size_t triangleCount = layout.triangles.size();
    std::vector<float> positions(vertexCount * 3);
    std::vector<float> normals(vertexCount * 3);
    std::vector<float> uvValues(vertexCount * 2);
    std::array<float, 3> positionMin{};
    std::array<float, 3> positionMax{};
    for (std::size_t index = 0; index < vertexCount; ++index) {
        const auto& atlasVertex = layout.vertices[index];
        if (atlasVertex.sourceVertex >= mesh.vertices.size()) {
            throw std::invalid_argument("Atlas vertex " + std::to_string(index) +
                                        " references source vertex " +
                                        std::to_string(atlasVertex.sourceVertex) + " of " +
                                        std::to_string(mesh.vertices.size()) + ".");
        }
        if (!(atlasVertex.uv.u >= 0.0f) || !(atlasVertex.uv.u <= 1.0f) ||
            !(atlasVertex.uv.v >= 0.0f) || !(atlasVertex.uv.v <= 1.0f)) {
            throw std::invalid_argument("Atlas vertex " + std::to_string(index) +
                                        " has a UV outside [0, 1].");
        }
        const auto& source = mesh.vertices[atlasVertex.sourceVertex];
        if (!isFinite(source.position) || !isFinite(source.normal)) {
            throw std::invalid_argument("Source vertex " +
                                        std::to_string(atlasVertex.sourceVertex) +
                                        " is not finite.");
        }
        // glTF requires unit normals. Marching cubes normals are unit in double
        // precision; normalizing once more keeps the float32 form on the sphere.
        const auto length = norm(source.normal);
        if (!(length > 0.0)) {
            throw std::invalid_argument("Source vertex " +
                                        std::to_string(atlasVertex.sourceVertex) +
                                        " has a zero-length normal.");
        }
        const std::array<float, 3> position{static_cast<float>(source.position.x),
                                            static_cast<float>(source.position.y),
                                            static_cast<float>(source.position.z)};
        const std::array<double, 3> normal{source.normal.x / length, source.normal.y / length,
                                          source.normal.z / length};
        for (std::size_t axis = 0; axis < 3; ++axis) {
            positions[index * 3 + axis] = position[axis];
            normals[index * 3 + axis] = static_cast<float>(normal[axis]);
            if (index == 0 || position[axis] < positionMin[axis]) {
                positionMin[axis] = position[axis];
            }
            if (index == 0 || position[axis] > positionMax[axis]) {
                positionMax[axis] = position[axis];
            }
        }
        uvValues[index * 2 + 0] = atlasVertex.uv.u;
        uvValues[index * 2 + 1] = atlasVertex.uv.v;
    }

    // A Texture texel has three states and this exporter must not collapse them:
    // observed (valid), padded by the bake's dilation from an observed neighbour
    // (gutter), and a hole. A gutter texel holds the right colour - that is what
    // the dilation exists for - and it is what a seam vertex lands on whenever its
    // UV sits on a chart boundary and the texel centre falls outside every UV
    // triangle, so painting it black would destroy exactly the seam colour the
    // atlas was built to preserve. Only a texel with neither flag is a hole, and
    // only a hole is painted black.
    std::vector<std::uint8_t> gutterSampled(vertexCount, 0);
    std::vector<std::uint8_t> holeSampled(vertexCount, 0);
    std::size_t gutterVertices = 0;
    std::size_t holeVertices = 0;
    auto texelUnder = [&texture](const Uv& uv) {
        const auto x = static_cast<std::uint32_t>(uv.u * static_cast<float>(texture.width));
        const auto y = static_cast<std::uint32_t>(uv.v * static_cast<float>(texture.height));
        return texture.index(std::min(x, texture.width - 1), std::min(y, texture.height - 1));
    };
    for (std::size_t index = 0; index < vertexCount; ++index) {
        const auto texel = texelUnder(layout.vertices[index].uv);
        if (texture.valid[texel] != 0) {
            continue;
        }
        if (texture.gutter[texel] != 0) {
            gutterSampled[index] = 1;
            ++gutterVertices;
            continue;
        }
        holeSampled[index] = 1;
        ++holeVertices;
    }
    std::size_t gutterTriangles = 0;
    std::size_t holeTriangles = 0;
    std::uint32_t maxReferencedIndex = 0;
    for (const auto& triangle : layout.triangles) {
        for (const auto corner : triangle) {
            if (corner >= vertexCount) {
                throw std::invalid_argument("Atlas triangle index is out of range.");
            }
            maxReferencedIndex = std::max(maxReferencedIndex, corner);
        }
        if (gutterSampled[triangle[0]] != 0 || gutterSampled[triangle[1]] != 0 ||
            gutterSampled[triangle[2]] != 0) {
            ++gutterTriangles;
        }
        if (holeSampled[triangle[0]] != 0 || holeSampled[triangle[1]] != 0 ||
            holeSampled[triangle[2]] != 0) {
            ++holeTriangles;
        }
    }

    std::vector<float> paintedRgb;
    const float* pngRgb = texture.rgb.data();
    if (holeVertices != 0) {
        paintedRgb = texture.rgb; // a copy: the caller's bake is not touched
        for (std::size_t index = 0; index < vertexCount; ++index) {
            if (holeSampled[index] == 0) {
                continue;
            }
            const auto texel = texelUnder(layout.vertices[index].uv);
            paintedRgb[texel * 3 + 0] = 0.0f;
            paintedRgb[texel * 3 + 1] = 0.0f;
            paintedRgb[texel * 3 + 2] = 0.0f;
        }
        pngRgb = paintedRgb.data();
    }

    std::size_t clampedValues = 0;
    const auto png = encodePngRgb(texture.width, texture.height, pngRgb,
                                  options.sRGBTexture ? PngTransfer::sRGB : PngTransfer::linear,
                                  &clampedValues);

    // Width follows the maximum index actually referenced above, not the atlas
    // capacity: a referenced 65535 would emit the reserved UINT16 value, while
    // trailing unreferenced vertices must not force UINT32.
    const bool indicesUint16 = maxReferencedIndex < 65535u;
    std::vector<std::uint8_t> indexBytes;
    indexBytes.reserve(3 * triangleCount * (indicesUint16 ? 2 : 4));
    for (std::size_t triangle = 0; triangle < triangleCount; ++triangle) {
        for (std::size_t corner = 0; corner < 3; ++corner) {
            const auto value = layout.triangles[triangle][corner];
            if (indicesUint16) {
                appendU16(indexBytes, static_cast<std::uint16_t>(value));
            } else {
                appendU32(indexBytes, value);
            }
        }
    }

    // Inferred fill faces (flagged per mesh triangle) go into a second primitive of the
    // same mesh with positions and normals only: no atlas slot and no UV exist for them,
    // because no view observed them. Their vertex indices address the source mesh, so the
    // fill primitive always uses uint32 indices regardless of the main primitive's width.
    std::vector<float> fillPositions;
    std::vector<float> fillNormals;
    std::vector<std::uint8_t> fillIndexBytes;
    if (options.inferredFaces != nullptr) {
        if (options.inferredFaces->size() != mesh.triangles.size()) {
            throw std::invalid_argument("inferredFaces has " +
                                        std::to_string(options.inferredFaces->size()) +
                                        " flags but the mesh has " +
                                        std::to_string(mesh.triangles.size()) + " triangles.");
        }
        for (std::size_t face = 0; face < mesh.triangles.size(); ++face) {
            if ((*options.inferredFaces)[face] == 0) {
                continue;
            }
            // One vertex per corner in the fill primitive's own accessors; the indices
            // are cap-local (0, 1, 2 per triangle), as glTF requires, while the
            // positions/normals still come from the source mesh vertices.
            const std::uint32_t base = static_cast<std::uint32_t>(fillPositions.size() / 3);
            for (int corner = 0; corner < 3; ++corner) {
                const std::uint32_t sourceIndex = mesh.triangles[face][corner];
                if (sourceIndex >= mesh.vertices.size()) {
                    throw std::invalid_argument("Inferred face references a vertex out of range.");
                }
                const auto& source = mesh.vertices[sourceIndex];
                if (!isFinite(source.position) || !isFinite(source.normal)) {
                    throw std::invalid_argument("Inferred face vertex is not finite.");
                }
                const auto length = norm(source.normal);
                if (!(length > 0.0)) {
                    throw std::invalid_argument("Inferred face vertex has a zero-length normal.");
                }
                fillPositions.push_back(static_cast<float>(source.position.x));
                fillPositions.push_back(static_cast<float>(source.position.y));
                fillPositions.push_back(static_cast<float>(source.position.z));
                fillNormals.push_back(static_cast<float>(source.normal.x / length));
                fillNormals.push_back(static_cast<float>(source.normal.y / length));
                fillNormals.push_back(static_cast<float>(source.normal.z / length));
                appendU32(fillIndexBytes, base + static_cast<std::uint32_t>(corner));
            }
        }
    }
    const std::size_t fillTriangleCount = fillIndexBytes.size() / 12;
    const std::size_t fillVertexCount = fillPositions.size() / 3;

    std::vector<std::uint8_t> bin;
    bin.reserve(png.size() + positions.size() * 4 + normals.size() * 4 + uvValues.size() * 4 +
                indexBytes.size() + 32);
    // Every accessor starts on a 4-byte boundary, which satisfies the component
    // alignment rule for float32, uint16 and uint32 alike.
    auto appendAligned = [&bin](const std::uint8_t* data, std::size_t size) {
        while (bin.size() % 4 != 0) {
            bin.push_back(0);
        }
        const auto offset = static_cast<std::uint32_t>(bin.size());
        bin.insert(bin.end(), data, data + size);
        return offset;
    };
    const auto pngOffset = appendAligned(png.data(), png.size());
    const auto positionOffset = appendAligned(
        reinterpret_cast<const std::uint8_t*>(positions.data()), positions.size() * sizeof(float));
    const auto normalOffset = appendAligned(reinterpret_cast<const std::uint8_t*>(normals.data()),
                                            normals.size() * sizeof(float));
    const auto uvOffset = appendAligned(reinterpret_cast<const std::uint8_t*>(uvValues.data()),
                                        uvValues.size() * sizeof(float));
    const auto indexOffset = appendAligned(indexBytes.data(), indexBytes.size());
    std::uint32_t fillPositionOffset = 0;
    std::uint32_t fillNormalOffset = 0;
    std::uint32_t fillIndexOffset = 0;
    if (fillTriangleCount != 0) {
        fillPositionOffset = appendAligned(
            reinterpret_cast<const std::uint8_t*>(fillPositions.data()),
            fillPositions.size() * sizeof(float));
        fillNormalOffset = appendAligned(
            reinterpret_cast<const std::uint8_t*>(fillNormals.data()),
            fillNormals.size() * sizeof(float));
        fillIndexOffset =
            appendAligned(fillIndexBytes.data(), fillIndexBytes.size());
    }
    if (bin.size() > std::numeric_limits<std::uint32_t>::max() - 16) {
        throw std::length_error("GLB binary payload exceeds the 4 GiB chunk limit.");
    }
    if (pngOffset != 0) {
        throw std::logic_error("The embedded PNG must be the first BIN chunk block.");
    }

    // The document is written in one fixed order and with fixed number formats so
    // the same input gives the same bytes, which is what makes the export
    // reproducible and diffable.
    std::ostringstream jsonText;
    jsonText.imbue(std::locale::classic());
    jsonText << "{\"asset\":{\"version\":\"2.0\",\"generator\":"
             << jsonString(options.generator) << ",\"extras\":{\"generator\":"
             << jsonString(options.generator)
             << ",\"metric\":" << (options.metricScale ? "true" : "false")
             << ",\"metresPerUnit\":" << jsonNumber(options.metresPerUnit)
             << ",\"textureSourceIds\":[";
    for (std::size_t index = 0; index < options.textureSourceIds.size(); ++index) {
        if (index != 0) {
            jsonText << ',';
        }
        jsonText << jsonString(options.textureSourceIds[index]);
    }
    jsonText << "],\"textureWidth\":" << texture.width << ",\"textureHeight\":" << texture.height
             << ",\"vertices\":" << vertexCount << ",\"triangles\":" << triangleCount
             << ",\"inferredFaces\":" << fillTriangleCount << "}}"
             << ",\"scene\":0"
             << ",\"scenes\":[{\"nodes\":[0]}]"
             << ",\"nodes\":[{\"mesh\":0}]"
             << ",\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,"
                "\"TEXCOORD_0\":2},\"indices\":3,\"material\":0,\"mode\":4}";
    if (fillTriangleCount != 0) {
        // The inferred fill rides along as a second primitive with its own untextured
        // material, so the labelled faces are visible and selectable in any consumer.
        jsonText << ",{\"attributes\":{\"POSITION\":4,\"NORMAL\":5},\"indices\":6,"
                    "\"material\":1,\"mode\":4}";
    }
    jsonText << "]}]"
             << ",\"materials\":[{\"name\":\"ARCMeshBaseColor\",\"pbrMetallicRoughness\":{"
                "\"baseColorTexture\":{\"index\":0},\"metallicFactor\":0,\"roughnessFactor\":1}}";
    if (fillTriangleCount != 0) {
        jsonText << ",{\"name\":\"ARCMeshInferredFill\",\"pbrMetallicRoughness\":{"
                    "\"baseColorFactor\":[1,0.35,0,1],\"metallicFactor\":0,"
                    "\"roughnessFactor\":1}}";
    }
    jsonText << "]"
             << ",\"textures\":[{\"sampler\":0,\"source\":0}]"
             << ",\"samplers\":[{\"magFilter\":" << kFilterLinear << ",\"minFilter\":"
             << kFilterLinearMipmapLinear << ",\"wrapS\":" << kWrapClampToEdge << ",\"wrapT\":"
             << kWrapClampToEdge << "}]"
             << ",\"images\":[{\"name\":\"baseColor\",\"mimeType\":\"image/png\","
                "\"bufferView\":0}]"
             << ",\"accessors\":[{\"bufferView\":1,\"componentType\":" << kComponentFloat
             << ",\"count\":" << vertexCount << ",\"type\":\"VEC3\",\"min\":["
             << jsonFloat(positionMin[0]) << ',' << jsonFloat(positionMin[1]) << ','
             << jsonFloat(positionMin[2]) << "],\"max\":[" << jsonFloat(positionMax[0]) << ','
             << jsonFloat(positionMax[1]) << ',' << jsonFloat(positionMax[2]) << "]}"
             << ",{\"bufferView\":2,\"componentType\":" << kComponentFloat
             << ",\"count\":" << vertexCount << ",\"type\":\"VEC3\"}"
             << ",{\"bufferView\":3,\"componentType\":" << kComponentFloat
             << ",\"count\":" << vertexCount << ",\"type\":\"VEC2\"}"
             << ",{\"bufferView\":4,\"componentType\":"
             << (indicesUint16 ? kComponentUint16 : kComponentUint32) << ",\"count\":"
             << triangleCount * 3 << ",\"type\":\"SCALAR\"}";
    if (fillTriangleCount != 0) {
        jsonText << ",{\"bufferView\":5,\"componentType\":" << kComponentFloat
                 << ",\"count\":" << fillVertexCount << ",\"type\":\"VEC3\"}"
                 << ",{\"bufferView\":6,\"componentType\":" << kComponentFloat
                 << ",\"count\":" << fillVertexCount << ",\"type\":\"VEC3\"}"
                 << ",{\"bufferView\":7,\"componentType\":" << kComponentUint32 << ",\"count\":"
                 << fillTriangleCount * 3 << ",\"type\":\"SCALAR\"}";
    }
    jsonText << "]"
             << ",\"bufferViews\":[{\"buffer\":0,\"byteOffset\":" << pngOffset
             << ",\"byteLength\":" << png.size() << "},{\"buffer\":0,\"byteOffset\":"
             << positionOffset << ",\"byteLength\":" << positions.size() * sizeof(float)
             << ",\"target\":" << kTargetArrayBuffer << "},{\"buffer\":0,\"byteOffset\":"
             << normalOffset << ",\"byteLength\":" << normals.size() * sizeof(float)
             << ",\"target\":" << kTargetArrayBuffer << "},{\"buffer\":0,\"byteOffset\":"
             << uvOffset << ",\"byteLength\":" << uvValues.size() * sizeof(float)
             << ",\"target\":" << kTargetArrayBuffer << "},{\"buffer\":0,\"byteOffset\":"
             << indexOffset << ",\"byteLength\":" << indexBytes.size()
             << ",\"target\":" << kTargetElementArrayBuffer << "}";
    if (fillTriangleCount != 0) {
        jsonText << ",{\"buffer\":0,\"byteOffset\":" << fillPositionOffset
                 << ",\"byteLength\":" << fillPositions.size() * sizeof(float)
                 << ",\"target\":" << kTargetArrayBuffer << "},{\"buffer\":0,\"byteOffset\":"
                 << fillNormalOffset << ",\"byteLength\":" << fillNormals.size() * sizeof(float)
                 << ",\"target\":" << kTargetArrayBuffer << "},{\"buffer\":0,\"byteOffset\":"
                 << fillIndexOffset << ",\"byteLength\":" << fillIndexBytes.size()
                 << ",\"target\":" << kTargetElementArrayBuffer << "}";
    }
    jsonText << "]"
             << ",\"buffers\":[{\"byteLength\":" << bin.size() << "}]}";
    const auto document = jsonText.str();

    // The JSON chunk pads with spaces and the BIN chunk with zeros, both to a
    // multiple of 4, and the declared lengths include the padding.
    const std::size_t jsonPadded = (document.size() + 3) & ~std::size_t(3);
    const std::size_t binPadded = (bin.size() + 3) & ~std::size_t(3);
    const std::uint64_t total = 12 + 8 + jsonPadded + 8 + binPadded;
    if (total > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("GLB exceeds the 4 GiB container limit.");
    }

    std::vector<std::uint8_t> file;
    file.reserve(static_cast<std::size_t>(total));
    appendU32(file, kMagic);
    appendU32(file, kVersion);
    appendU32(file, static_cast<std::uint32_t>(total));
    appendU32(file, static_cast<std::uint32_t>(jsonPadded));
    appendU32(file, kChunkJson);
    file.insert(file.end(), document.begin(), document.end());
    file.resize(file.size() + (jsonPadded - document.size()), 0x20); // spaces
    appendU32(file, static_cast<std::uint32_t>(binPadded));
    appendU32(file, kChunkBin);
    file.insert(file.end(), bin.begin(), bin.end());
    file.resize(file.size() + (binPadded - bin.size()), 0); // zeros
    if (file.size() != total) {
        throw std::logic_error("GLB framing length does not match the bytes written.");
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Could not open " + path.string() + " for writing.");
    }
    out.write(reinterpret_cast<const char*>(file.data()),
              static_cast<std::streamsize>(file.size()));
    out.close();
    if (!out) {
        throw std::runtime_error("Could not write " + path.string() + ".");
    }

    GlbReport local;
    auto& result = report != nullptr ? *report : local;
    result = GlbReport{};
    result.bytes = file.size();
    result.vertices = vertexCount;
    result.triangles = triangleCount;
    result.textureWidth = texture.width;
    result.textureHeight = texture.height;
    result.pngBytes = static_cast<std::uint32_t>(png.size());
    result.indicesUint16 = indicesUint16;
    result.inferredFaces = fillTriangleCount;
    if (clampedValues != 0) {
        result.warnings.push_back(std::to_string(clampedValues) +
                                  " base-colour channel values were outside [0, 1] and were "
                                  "clamped");
    }
    // Two separate facts, because they mean different things: a gutter-sampled
    // vertex keeps a colour the bake copied from an observed neighbour and the mesh
    // is fine, whereas a hole vertex has no colour at all and the atlas has a gap.
    if (gutterVertices != 0) {
        result.warnings.push_back(std::to_string(gutterVertices) + " of " +
                                  std::to_string(vertexCount) +
                                  " vertices sample a gutter texel; the dilated colour is "
                                  "exported unchanged (" +
                                  std::to_string(gutterTriangles) + " of " +
                                  std::to_string(triangleCount) + " triangles touch one)");
    }
    if (holeVertices != 0) {
        result.warnings.push_back(std::to_string(holeVertices) + " of " +
                                  std::to_string(vertexCount) +
                                  " vertices sample a texel that is neither observed nor "
                                  "gutter-filled; those texels are exported black (" +
                                  std::to_string(holeTriangles) + " of " +
                                  std::to_string(triangleCount) + " triangles)");
    }
    if (!options.metricScale) {
        result.warnings.push_back("geometry is uncalibrated: asset.extras.metric is false, so a "
                                  "consumer must not assume metres");
    }
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

GlbValidation validateGlb(const std::filesystem::path& path)
{
    GlbValidation result;
    GlbFile file;
    if (!loadGlb(path, file, result.errors)) {
        return result;
    }
    GlbMesh mesh;
    if (!resolveMesh(file, mesh, result.errors, &result)) {
        return result;
    }

    const auto vertexCount = mesh.position.count;
    // The index component type was judged in resolveMesh, shared with
    // readGlbGeometry. UINT16 capacity is judged by the index values in the
    // all-elements scan below (reserved 65535 and the range check via
    // primaryIndexValueError), not by POSITION count alone: a UINT16 accessor
    // may address a subset of a larger vertex array.
    // The triangle-list count checks (multiple of 3, non-empty) live in
    // resolveMesh, shared with readGlbGeometry, so they fire here with the
    // same precedence as before: before the index-value scan below.
    const auto triangleCount = mesh.indices.count / 3;
    result.vertices = vertexCount;
    result.triangles = triangleCount;

    const auto* positionBytes = file.bytes.data() + mesh.position.offset;
    const auto* normalBytes = file.bytes.data() + mesh.normal.offset;
    const auto* uvBytes = file.bytes.data() + mesh.uv.offset;
    std::vector<std::array<float, 3>> positions(vertexCount);
    std::vector<std::array<float, 3>> normals(vertexCount);
    std::vector<std::array<float, 2>> uvs(vertexCount);
    for (std::size_t index = 0; index < vertexCount; ++index) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            positions[index][axis] =
                readFloat(positionBytes + index * mesh.position.stride + axis * 4);
            normals[index][axis] =
                readFloat(normalBytes + index * mesh.normal.stride + axis * 4);
            if (!std::isfinite(positions[index][axis]) || !std::isfinite(normals[index][axis])) {
                ++result.nonFiniteValues;
            }
        }
        for (std::size_t axis = 0; axis < 2; ++axis) {
            uvs[index][axis] = readFloat(uvBytes + index * mesh.uv.stride + axis * 4);
            if (!std::isfinite(uvs[index][axis])) {
                ++result.nonFiniteValues;
            }
            if (!(uvs[index][axis] >= -1.0e-6f) || !(uvs[index][axis] <= 1.0f + 1.0e-6f)) {
                ++result.uvOutOfRange;
            }
        }
    }
    if (result.nonFiniteValues != 0) {
        result.errors.push_back(std::to_string(result.nonFiniteValues) +
                                " vertex values are not finite");
        return result;
    }
    if (result.uvOutOfRange != 0) {
        result.errors.push_back(std::to_string(result.uvOutOfRange) +
                                " UV components are outside [0, 1]");
        return result;
    }

    // POSITION min/max is what a viewer uses for framing and culling, so it has
    // to agree with the stored float32 values exactly, not approximately.
    if (mesh.positionMin == nullptr || mesh.positionMax == nullptr) {
        result.errors.push_back("POSITION accessor has no min/max (glTF requires both)");
        return result;
    }
    std::array<float, 3> expectedMin = positions[0];
    std::array<float, 3> expectedMax = positions[0];
    for (std::size_t index = 1; index < vertexCount; ++index) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            expectedMin[axis] = std::min(expectedMin[axis], positions[index][axis]);
            expectedMax[axis] = std::max(expectedMax[axis], positions[index][axis]);
        }
    }
    if (mesh.positionMin->items.size() != 3 || mesh.positionMax->items.size() != 3) {
        result.errors.push_back("POSITION min/max is not a 3-component number array");
        return result;
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
        double declaredMin = 0.0;
        double declaredMax = 0.0;
        std::string error;
        if (!jsonReal(&mesh.positionMin->items[axis], "min", declaredMin, error) ||
            !jsonReal(&mesh.positionMax->items[axis], "max", declaredMax, error)) {
            result.errors.push_back("POSITION min/max is not a 3-component number array");
            return result;
        }
        // glTF POSITION min/max are the extrema of a FLOAT accessor, so the
        // declared JSON numbers must match after rounding to float32 (the
        // writer's 9-significant-digit text round-trips as float, not as
        // double). No epsilon: a one-ULP float difference still fails. The
        // declared doubles are range-checked before the cast so a value at
        // or beyond the float rounding midpoint (which would round to
        // infinity) is a clean mismatch, never an overflowing conversion;
        // a non-finite declaration cannot match the finite data extrema
        // (non-finite vertices were rejected above).
        const double floatOverflow = std::ldexp(2.0 - std::ldexp(1.0, -24), 127);
        const bool minMatches = std::isfinite(declaredMin) &&
                                std::fabs(declaredMin) < floatOverflow &&
                                static_cast<float>(declaredMin) == expectedMin[axis];
        const bool maxMatches = std::isfinite(declaredMax) &&
                                std::fabs(declaredMax) < floatOverflow &&
                                static_cast<float>(declaredMax) == expectedMax[axis];
        if (!minMatches || !maxMatches) {
            const auto declaredText = [](double value) {
                return std::isfinite(value)
                           ? jsonNumber(value)
                           : std::string(std::isnan(value) ? "nan"
                                                           : (value < 0.0 ? "-inf" : "inf"));
            };
            result.errors.push_back("POSITION min/max does not match the vertex data on axis " +
                                    std::to_string(axis) + ": declared [" +
                                    declaredText(declaredMin) + ", " + declaredText(declaredMax) +
                                    "], data [" + jsonFloat(expectedMin[axis]) + ", " +
                                    jsonFloat(expectedMax[axis]) + "]");
            return result;
        }
    }

    for (std::size_t index = 0; index < vertexCount; ++index) {
        const auto square = static_cast<double>(normals[index][0]) * normals[index][0] +
                            static_cast<double>(normals[index][1]) * normals[index][1] +
                            static_cast<double>(normals[index][2]) * normals[index][2];
        result.maxNormalError = std::max(result.maxNormalError, std::fabs(1.0 - std::sqrt(square)));
    }
    if (result.maxNormalError > 1.0e-3) {
        result.errors.push_back("a normal is not unit length (max |1 - |n|| = " +
                                jsonNumber(result.maxNormalError) + ")");
        return result;
    }

    const auto* indexData = file.bytes.data() + mesh.indices.offset;
    std::vector<std::uint32_t> indices(mesh.indices.count);
    for (std::size_t index = 0; index < mesh.indices.count; ++index) {
        const auto* element = indexData + index * mesh.indices.stride;
        indices[index] = mesh.indices.componentType == kComponentUint16 ? readU16(element)
                                                                       : readU32(element);
        if (const auto error = primaryIndexValueError(mesh.indices.componentType, indices[index],
                                                      index, vertexCount);
            !error.empty()) {
            result.errors.push_back(error);
            return result;
        }
    }

    // Winding: a triangle whose geometric normal opposes its vertex normals means
    // reversed faces, which no viewer can repair. Degenerate faces are skipped,
    // because a UV sphere legitimately pinches to a point at its poles. The scan
    // covers every nondegenerate primary triangle, in the packed arithmetic of
    // the production normal repair (float32 positions widened to double, the
    // unit geometric normal formed in double from those positions, corner dots
    // against double(float32 normals)): the first triangle whose dot sum is
    // not > 0 is reported with the original precise error. Majority-only
    // triangles (sum > 0 but fewer than 2 positive dots) are counted over the
    // whole scan in majorityOnlyTriangles and are not errors, so a
    // structurally valid legacy file carrying one still validates.
    bool sumFailureFound = false;
    std::size_t firstSumFailure = 0;
    for (std::size_t triangle = 0; triangle < triangleCount; ++triangle) {
        const auto& a = positions[indices[triangle * 3 + 0]];
        const auto& b = positions[indices[triangle * 3 + 1]];
        const auto& c = positions[indices[triangle * 3 + 2]];
        const std::array<double, 3> p0{static_cast<double>(a[0]), static_cast<double>(a[1]),
                                       static_cast<double>(a[2])};
        const std::array<double, 3> p1{static_cast<double>(b[0]), static_cast<double>(b[1]),
                                       static_cast<double>(b[2])};
        const std::array<double, 3> p2{static_cast<double>(c[0]), static_cast<double>(c[1]),
                                       static_cast<double>(c[2])};
        const std::array<double, 3> edge1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        const std::array<double, 3> edge2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        const std::array<double, 3> face{edge1[1] * edge2[2] - edge1[2] * edge2[1],
                                         edge1[2] * edge2[0] - edge1[0] * edge2[2],
                                         edge1[0] * edge2[1] - edge1[1] * edge2[0]};
        const auto area = std::sqrt(face[0] * face[0] + face[1] * face[1] + face[2] * face[2]);
        if (!(area > 0.0)) {
            continue;
        }
        const std::array<double, 3> geometric{face[0] / area, face[1] / area, face[2] / area};
        std::size_t agree = 0;
        double sum = 0.0;
        for (std::size_t corner = 0; corner < 3; ++corner) {
            const auto& normal = normals[indices[triangle * 3 + corner]];
            const double dot = geometric[0] * static_cast<double>(normal[0]) +
                               geometric[1] * static_cast<double>(normal[1]) +
                               geometric[2] * static_cast<double>(normal[2]);
            agree += dot > 0.0 ? 1 : 0;
            sum += dot;
        }
        if (!(sum > 0.0)) {
            if (!sumFailureFound) {
                sumFailureFound = true;
                firstSumFailure = triangle;
            }
            continue;
        }
        if (agree < 2) {
            ++result.majorityOnlyTriangles;
        }
    }
    if (sumFailureFound) {
        result.errors.push_back("triangle " + std::to_string(firstSumFailure) +
                                " winds against its vertex normals");
        return result;
    }

    if (mesh.pngOffset + mesh.pngLength > file.bytes.size()) {
        result.errors.push_back("the image bufferView runs past the end of the file");
        return result;
    }
    const auto header =
        parsePngHeader(std::span<const std::uint8_t>(file.bytes.data() + mesh.pngOffset,
                                                     mesh.pngLength));
    if (!header.ok) {
        result.errors.push_back("image bufferView " + header.error);
        return result;
    }
    result.textureWidth = header.width;
    result.textureHeight = header.height;

    // The document's own record of the texture size has to agree with the bytes,
    // otherwise a consumer sizing mip chains from extras allocates the wrong
    // amount of memory.
    const auto* asset = file.json.find("asset");
    const auto* extras = asset != nullptr ? asset->find("extras") : nullptr;
    if (extras != nullptr && extras->kind == JsonValue::Kind::object) {
        std::int64_t declaredWidth = 0;
        std::int64_t declaredHeight = 0;
        std::string error;
        if (jsonInt(extras->find("textureWidth"), "textureWidth", declaredWidth, error) &&
            jsonInt(extras->find("textureHeight"), "textureHeight", declaredHeight, error) &&
            (declaredWidth != static_cast<std::int64_t>(header.width) ||
             declaredHeight != static_cast<std::int64_t>(header.height))) {
            result.errors.push_back("PNG IHDR is " + std::to_string(header.width) + "x" +
                                    std::to_string(header.height) +
                                    " but asset.extras records " + std::to_string(declaredWidth) +
                                    "x" + std::to_string(declaredHeight));
            return result;
        }
    }

    result.ok = result.errors.empty();
    return result;
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

GlbGeometry readGlbGeometry(const std::filesystem::path& path)
{
    GlbFile file;
    std::vector<std::string> errors;
    if (!loadGlb(path, file, errors)) {
        throwErrors(path, errors);
    }
    GlbMesh mesh;
    if (!resolveMesh(file, mesh, errors)) {
        throwErrors(path, errors);
    }

    GlbGeometry geometry;
    const auto vertexCount = mesh.position.count;
    geometry.positions.resize(vertexCount);
    geometry.normals.resize(vertexCount);
    geometry.uvs.resize(vertexCount);
    for (std::size_t index = 0; index < vertexCount; ++index) {
        const auto* position =
            file.bytes.data() + mesh.position.offset + index * mesh.position.stride;
        const auto* normal = file.bytes.data() + mesh.normal.offset + index * mesh.normal.stride;
        const auto* uv = file.bytes.data() + mesh.uv.offset + index * mesh.uv.stride;
        geometry.positions[index] =
            Vec3{readFloat(position), readFloat(position + 4), readFloat(position + 8)};
        geometry.normals[index] =
            Vec3{readFloat(normal), readFloat(normal + 4), readFloat(normal + 8)};
        geometry.uvs[index] = Uv{readFloat(uv), readFloat(uv + 4)};
        if (!isFinite(geometry.positions[index]) || !isFinite(geometry.normals[index])) {
            errors.push_back("vertex " + std::to_string(index) + " is not finite");
            throwErrors(path, errors);
        }
    }

    geometry.indices.resize(mesh.indices.count);
    for (std::size_t index = 0; index < mesh.indices.count; ++index) {
        const auto* element =
            file.bytes.data() + mesh.indices.offset + index * mesh.indices.stride;
        const auto value = mesh.indices.componentType == kComponentUint16 ? readU16(element)
                                                                         : readU32(element);
        if (const auto error = primaryIndexValueError(mesh.indices.componentType, value, index,
                                                      vertexCount);
            !error.empty()) {
            errors.push_back(error);
            throwErrors(path, errors);
        }
        geometry.indices[index] = value;
    }

    if (mesh.pngOffset + mesh.pngLength > file.bytes.size()) {
        errors.push_back("the image bufferView runs past the end of the file");
        throwErrors(path, errors);
    }
    geometry.png.assign(file.bytes.begin() + static_cast<std::ptrdiff_t>(mesh.pngOffset),
                        file.bytes.begin() +
                            static_cast<std::ptrdiff_t>(mesh.pngOffset + mesh.pngLength));
    return geometry;
}

} // namespace arcmesh
