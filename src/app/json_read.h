#pragma once

// A small, strict JSON reader for the documents this project writes itself: the run manifest
// and the per-stage summaries a resumed run reads back.
//
// Strict because a resume that misreads a record either redoes an hour of work or, worse,
// skips a stage that never succeeded: anything the parser does not understand is reported as a
// parse failure and the caller decides what that means (for the manifest, "nothing has been
// done yet"). Complete enough for what is written here: objects, arrays, strings with the six
// escapes and \u form including surrogate pairs, numbers via strtod, and the three literals.

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace arcmesh::app {

namespace json_parse {

// The manifest is a small document. The limit exists so a corrupt file cannot turn a resume
// into an unbounded allocation.
inline constexpr std::size_t maximumBytes = 16u * 1024u * 1024u;
inline constexpr std::size_t maximumDepth = 64;

struct JsonValue {
    enum class Kind {
        null,
        boolean,
        number,
        string,
        array,
        object,
    };

    Kind kind = Kind::null;
    bool boolean = false;
    double number = 0.0;
    std::string text;
    std::vector<JsonValue> items;
    std::vector<std::pair<std::string, JsonValue>> members;

    [[nodiscard]] const JsonValue* member(std::string_view name) const
    {
        for (const auto& entry : members) {
            if (entry.first == name) {
                return &entry.second;
            }
        }
        return nullptr;
    }
};

class JsonReader {
public:
    explicit JsonReader(std::string_view text) : text_(text) {}

    [[nodiscard]] bool parse(JsonValue& out)
    {
        skipSpace();
        if (!parseValue(out, 0)) {
            return false;
        }
        skipSpace();
        return at_ == text_.size();
    }

private:
    [[nodiscard]] bool atEnd() const { return at_ >= text_.size(); }

    [[nodiscard]] char peek() const { return text_[at_]; }

    void skipSpace()
    {
        while (!atEnd()) {
            const char character = peek();
            if (character == ' ' || character == '\t' || character == '\n' || character == '\r') {
                ++at_;
            } else {
                break;
            }
        }
    }

    [[nodiscard]] bool consume(std::string_view word)
    {
        if (text_.compare(at_, word.size(), word) != 0) {
            return false;
        }
        at_ += word.size();
        return true;
    }

    [[nodiscard]] bool parseValue(JsonValue& out, std::size_t depth)
    {
        if (depth > maximumDepth || atEnd()) {
            return false;
        }
        if (consume("true")) {
            out.kind = JsonValue::Kind::boolean;
            out.boolean = true;
            return true;
        }
        if (consume("false")) {
            out.kind = JsonValue::Kind::boolean;
            out.boolean = false;
            return true;
        }
        if (consume("null")) {
            out.kind = JsonValue::Kind::null;
            return true;
        }
        const char character = peek();
        if (character == '"') {
            out.kind = JsonValue::Kind::string;
            return parseString(out.text);
        }
        if (character == '[') {
            return parseArray(out, depth);
        }
        if (character == '{') {
            return parseObject(out, depth);
        }
        return parseNumber(out);
    }

    [[nodiscard]] bool parseNumber(JsonValue& out)
    {
        const std::size_t start = at_;
        while (!atEnd()) {
            const char character = peek();
            const bool part = (character >= '0' && character <= '9') || character == '-' ||
                              character == '+' || character == '.' || character == 'e' ||
                              character == 'E';
            if (!part) {
                break;
            }
            ++at_;
        }
        if (at_ == start) {
            return false;
        }
        const std::string token(text_.substr(start, at_ - start));
        char* end = nullptr;
        const double value = std::strtod(token.c_str(), &end);
        if (end == nullptr || *end != '\0') {
            return false;
        }
        out.kind = JsonValue::Kind::number;
        out.number = value;
        return true;
    }

    [[nodiscard]] bool parseArray(JsonValue& out, std::size_t depth)
    {
        ++at_; // '['
        out.kind = JsonValue::Kind::array;
        skipSpace();
        if (!atEnd() && peek() == ']') {
            ++at_;
            return true;
        }
        while (true) {
            skipSpace();
            JsonValue item;
            if (!parseValue(item, depth + 1)) {
                return false;
            }
            out.items.push_back(std::move(item));
            skipSpace();
            if (atEnd()) {
                return false;
            }
            if (peek() == ',') {
                ++at_;
                continue;
            }
            if (peek() == ']') {
                ++at_;
                return true;
            }
            return false;
        }
    }

    [[nodiscard]] bool parseObject(JsonValue& out, std::size_t depth)
    {
        ++at_; // '{'
        out.kind = JsonValue::Kind::object;
        skipSpace();
        if (!atEnd() && peek() == '}') {
            ++at_;
            return true;
        }
        while (true) {
            skipSpace();
            std::string name;
            if (atEnd() || peek() != '"' || !parseString(name)) {
                return false;
            }
            skipSpace();
            if (atEnd() || peek() != ':') {
                return false;
            }
            ++at_;
            skipSpace();
            JsonValue value;
            if (!parseValue(value, depth + 1)) {
                return false;
            }
            out.members.emplace_back(std::move(name), std::move(value));
            skipSpace();
            if (atEnd()) {
                return false;
            }
            if (peek() == ',') {
                ++at_;
                continue;
            }
            if (peek() == '}') {
                ++at_;
                return true;
            }
            return false;
        }
    }

    [[nodiscard]] bool parseString(std::string& out)
    {
        ++at_; // '"'
        while (true) {
            if (atEnd()) {
                return false;
            }
            const char character = peek();
            ++at_;
            if (character == '"') {
                return true;
            }
            if (character != '\\') {
                out.push_back(character);
                continue;
            }
            if (atEnd()) {
                return false;
            }
            const char escape = peek();
            ++at_;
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
            case 'u': {
                std::uint32_t codePoint = 0;
                if (!parseHex4(codePoint)) {
                    return false;
                }
                if (codePoint >= 0xd800 && codePoint <= 0xdbff) {
                    if (!consume("\\u")) {
                        return false;
                    }
                    std::uint32_t low = 0;
                    if (!parseHex4(low) || low < 0xdc00 || low > 0xdfff) {
                        return false;
                    }
                    codePoint = 0x10000u + ((codePoint - 0xd800u) << 10) + (low - 0xdc00u);
                } else if (codePoint >= 0xdc00 && codePoint <= 0xdfff) {
                    return false;
                }
                appendUtf8(out, codePoint);
                break;
            }
            default:
                return false;
            }
        }
    }

    [[nodiscard]] bool parseHex4(std::uint32_t& out)
    {
        if (at_ + 4 > text_.size()) {
            return false;
        }
        out = 0;
        for (int index = 0; index < 4; ++index) {
            const char character = text_[at_ + static_cast<std::size_t>(index)];
            std::uint32_t digit = 0;
            if (character >= '0' && character <= '9') {
                digit = static_cast<std::uint32_t>(character - '0');
            } else if (character >= 'a' && character <= 'f') {
                digit = static_cast<std::uint32_t>(character - 'a') + 10u;
            } else if (character >= 'A' && character <= 'F') {
                digit = static_cast<std::uint32_t>(character - 'A') + 10u;
            } else {
                return false;
            }
            out = (out << 4) | digit;
        }
        at_ += 4;
        return true;
    }

    static void appendUtf8(std::string& out, std::uint32_t codePoint)
    {
        if (codePoint < 0x80) {
            out.push_back(static_cast<char>(codePoint));
        } else if (codePoint < 0x800) {
            out.push_back(static_cast<char>(0xc0 | (codePoint >> 6)));
            out.push_back(static_cast<char>(0x80 | (codePoint & 0x3f)));
        } else if (codePoint < 0x10000) {
            out.push_back(static_cast<char>(0xe0 | (codePoint >> 12)));
            out.push_back(static_cast<char>(0x80 | ((codePoint >> 6) & 0x3f)));
            out.push_back(static_cast<char>(0x80 | (codePoint & 0x3f)));
        } else {
            out.push_back(static_cast<char>(0xf0 | (codePoint >> 18)));
            out.push_back(static_cast<char>(0x80 | ((codePoint >> 12) & 0x3f)));
            out.push_back(static_cast<char>(0x80 | ((codePoint >> 6) & 0x3f)));
            out.push_back(static_cast<char>(0x80 | (codePoint & 0x3f)));
        }
    }

    std::string_view text_;
    std::size_t at_ = 0;
};
} // namespace json_parse

[[nodiscard]] inline std::string jsonText(const json_parse::JsonValue* value,
                                          std::string fallback = {})
{
    if (value == nullptr || value->kind != json_parse::JsonValue::Kind::string) {
        return fallback;
    }
    return value->text;
}

[[nodiscard]] inline double jsonNumber(const json_parse::JsonValue* value, double fallback = 0.0)
{
    if (value == nullptr || value->kind != json_parse::JsonValue::Kind::number) {
        return fallback;
    }
    return value->number;
}

// Parses a whole file. False means the file is missing, unreadable, too large or not JSON: all
// four mean the caller has nothing to read.
[[nodiscard]] inline bool readJsonFile(const std::filesystem::path& path,
                                       json_parse::JsonValue& out)
{
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (error || size > json_parse::maximumBytes) {
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) {
        return false;
    }
    json_parse::JsonReader reader(text);
    return reader.parse(out);
}

} // namespace arcmesh::app
