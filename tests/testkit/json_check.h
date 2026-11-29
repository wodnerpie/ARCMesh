#pragma once

// T022 testkit: a small strict JSON reader, enough to prove that what the texture command
// writes is a document a tool can load. It is deliberately unforgiving: every byte has to
// be consumed by the grammar, strings have to be valid UTF-8 with only the escapes JSON
// allows, numbers have to be finite, and a control character inside a string is an error
// rather than something to tolerate.
//
// The point is the assertion the report needs: `parse` succeeds on the command's output,
// and `stringAt` returns exactly the value that went in, so escaping a quote, a backslash
// or a newline can be checked instead of assumed.

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace arcmesh::testkit {

struct JsonValue {
    enum class Kind { null, boolean, number, string, array, object } kind = Kind::null;
    bool boolean = false;
    double number = 0.0;
    std::string text;
    std::vector<JsonValue> elements;
    std::map<std::string, JsonValue> members;

    [[nodiscard]] const JsonValue* find(std::string_view key) const
    {
        const auto found = members.find(std::string(key));
        return found == members.end() ? nullptr : &found->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view text) : text_(text) {}

    [[nodiscard]] JsonValue parse()
    {
        skipSpace();
        JsonValue value = parseValue(0);
        skipSpace();
        if (position_ != text_.size()) {
            fail("trailing bytes after the document");
        }
        return value;
    }

private:
    static constexpr int kMaximumDepth = 64;

    std::string_view text_;
    std::size_t position_ = 0;

    [[noreturn]] void fail(const char* what) const
    {
        throw std::runtime_error("JSON at byte " + std::to_string(position_) + ": " + what);
    }

    [[nodiscard]] bool atEnd() const { return position_ >= text_.size(); }
    [[nodiscard]] char peek() const { return atEnd() ? '\0' : text_[position_]; }

    void skipSpace()
    {
        while (!atEnd()) {
            const char character = text_[position_];
            if (character != ' ' && character != '\t' && character != '\n' && character != '\r') {
                break;
            }
            ++position_;
        }
    }

    void expect(char character)
    {
        if (atEnd() || text_[position_] != character) {
            fail("unexpected character");
        }
        ++position_;
    }

    void expectWord(std::string_view word)
    {
        if (text_.compare(position_, word.size(), word) != 0) {
            fail("unexpected literal");
        }
        position_ += word.size();
    }

    [[nodiscard]] JsonValue parseValue(int depth)
    {
        if (depth > kMaximumDepth) {
            fail("nesting is too deep");
        }
        if (atEnd()) {
            fail("document ends where a value was expected");
        }
        JsonValue value;
        const char character = peek();
        if (character == '{') {
            value.kind = JsonValue::Kind::object;
            ++position_;
            skipSpace();
            if (peek() == '}') {
                ++position_;
                return value;
            }
            while (true) {
                skipSpace();
                const std::string key = parseString();
                skipSpace();
                expect(':');
                skipSpace();
                if (value.members.count(key) != 0) {
                    fail("duplicate member name");
                }
                value.members.emplace(key, parseValue(depth + 1));
                skipSpace();
                if (peek() == ',') {
                    ++position_;
                    continue;
                }
                expect('}');
                return value;
            }
        }
        if (character == '[') {
            value.kind = JsonValue::Kind::array;
            ++position_;
            skipSpace();
            if (peek() == ']') {
                ++position_;
                return value;
            }
            while (true) {
                skipSpace();
                value.elements.push_back(parseValue(depth + 1));
                skipSpace();
                if (peek() == ',') {
                    ++position_;
                    continue;
                }
                expect(']');
                return value;
            }
        }
        if (character == '"') {
            value.kind = JsonValue::Kind::string;
            value.text = parseString();
            return value;
        }
        if (character == 't') {
            expectWord("true");
            value.kind = JsonValue::Kind::boolean;
            value.boolean = true;
            return value;
        }
        if (character == 'f') {
            expectWord("false");
            value.kind = JsonValue::Kind::boolean;
            return value;
        }
        if (character == 'n') {
            expectWord("null");
            return value;
        }
        return parseNumber();
    }

    [[nodiscard]] JsonValue parseNumber()
    {
        const std::size_t start = position_;
        if (peek() == '-') {
            ++position_;
        }
        if (!std::isdigit(static_cast<unsigned char>(peek()))) {
            fail("a value must start with {, [, \", a digit, - or a literal");
        }
        while (std::isdigit(static_cast<unsigned char>(peek()))) {
            ++position_;
        }
        if (peek() == '.') {
            ++position_;
            if (!std::isdigit(static_cast<unsigned char>(peek()))) {
                fail("a fraction needs at least one digit");
            }
            while (std::isdigit(static_cast<unsigned char>(peek()))) {
                ++position_;
            }
        }
        if (peek() == 'e' || peek() == 'E') {
            ++position_;
            if (peek() == '+' || peek() == '-') {
                ++position_;
            }
            if (!std::isdigit(static_cast<unsigned char>(peek()))) {
                fail("an exponent needs at least one digit");
            }
            while (std::isdigit(static_cast<unsigned char>(peek()))) {
                ++position_;
            }
        }
        JsonValue value;
        value.kind = JsonValue::Kind::number;
        value.text = std::string(text_.substr(start, position_ - start));
        value.number = std::stod(value.text);
        if (!(value.number == value.number) || value.number > 1e308 || value.number < -1e308) {
            fail("a number must be finite");
        }
        return value;
    }

    [[nodiscard]] std::uint32_t parseHex4()
    {
        std::uint32_t value = 0;
        for (int digit = 0; digit < 4; ++digit) {
            if (atEnd()) {
                fail("truncated \\u escape");
            }
            const char character = text_[position_++];
            value <<= 4;
            if (character >= '0' && character <= '9') {
                value |= static_cast<std::uint32_t>(character - '0');
            } else if (character >= 'a' && character <= 'f') {
                value |= static_cast<std::uint32_t>(character - 'a' + 10);
            } else if (character >= 'A' && character <= 'F') {
                value |= static_cast<std::uint32_t>(character - 'A' + 10);
            } else {
                fail("\\u escape needs four hex digits");
            }
        }
        return value;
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

    [[nodiscard]] std::string parseString()
    {
        expect('"');
        std::string out;
        while (true) {
            if (atEnd()) {
                fail("unterminated string");
            }
            const auto character = static_cast<unsigned char>(text_[position_]);
            if (character == '"') {
                ++position_;
                return out;
            }
            if (character < 0x20) {
                fail("a raw control character is not allowed in a string");
            }
            if (character == '\\') {
                ++position_;
                if (atEnd()) {
                    fail("unterminated escape");
                }
                const char escape = text_[position_++];
                switch (escape) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    const std::uint32_t first = parseHex4();
                    if (first >= 0xd800 && first <= 0xdbff) {
                        if (text_.compare(position_, 2, "\\u") != 0) {
                            fail("a high surrogate needs its low surrogate");
                        }
                        position_ += 2;
                        const std::uint32_t second = parseHex4();
                        if (second < 0xdc00 || second > 0xdfff) {
                            fail("bad low surrogate");
                        }
                        appendUtf8(out, 0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00));
                    } else if (first >= 0xdc00 && first <= 0xdfff) {
                        fail("a lone low surrogate is not a character");
                    } else {
                        appendUtf8(out, first);
                    }
                    break;
                }
                default: fail("unknown escape");
                }
                continue;
            }
            // A multi-byte character has to be valid UTF-8: a JSON file is UTF-8 text.
            std::size_t length = 0;
            if (character < 0x80) {
                length = 1;
            } else if ((character & 0xe0) == 0xc0) {
                length = 2;
            } else if ((character & 0xf0) == 0xe0) {
                length = 3;
            } else if ((character & 0xf8) == 0xf0) {
                length = 4;
            } else {
                fail("a byte that is not UTF-8");
            }
            if (position_ + length > text_.size()) {
                fail("truncated multi-byte character");
            }
            out.append(text_.substr(position_, length));
            position_ += length;
        }
    }
};

// Throws with the parser's message when the document is not strictly valid JSON.
[[nodiscard]] inline JsonValue parseJson(std::string_view document)
{
    JsonParser parser(document);
    return parser.parse();
}

// The string a member path names, throwing when a step is missing or is not a string. The
// path is written as "a/b/c" so a test can say what it looked at.
[[nodiscard]] inline std::string stringAt(const JsonValue& root, std::string_view path)
{
    const JsonValue* current = &root;
    std::size_t start = 0;
    while (start <= path.size()) {
        const auto slash = path.find('/', start);
        const std::string_view step =
            path.substr(start, slash == std::string_view::npos ? std::string_view::npos
                                                               : slash - start);
        if (!step.empty()) {
            if (current->kind != JsonValue::Kind::object) {
                throw std::runtime_error("JSON path " + std::string(path) + ": not an object");
            }
            current = current->find(step);
            if (current == nullptr) {
                throw std::runtime_error("JSON path " + std::string(path) + ": missing \"" +
                                         std::string(step) + "\"");
            }
        }
        if (slash == std::string_view::npos) {
            break;
        }
        start = slash + 1;
    }
    if (current->kind != JsonValue::Kind::string) {
        throw std::runtime_error("JSON path " + std::string(path) + ": not a string");
    }
    return current->text;
}

} // namespace arcmesh::testkit
