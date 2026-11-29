#pragma once

// The only way a string enters a `texture` report. Module text, file paths and image
// names all arrive here, so the escaping has to be complete in one place: a quote from a
// charting note, a backslash in a Windows path or a control character in a file name must
// not be able to break the document, and a byte that is not valid UTF-8 must not be able
// to make the file unreadable to a JSON parser, because a report a tool cannot load is a
// report that does not exist.
//
// src/app/json.h has a writer with the same job for the other commands; it escapes the
// quote, the backslash and the control characters but copies every byte at or above 0x80
// straight through, which is only safe when the caller already holds UTF-8. This one is
// used by texture.cpp alone and adds that validation. The two should end up as one.

#include <cstdint>
#include <ostream>
#include <string_view>

namespace arcmesh::app {

namespace json_escape_detail {

// Length of the valid UTF-8 sequence starting at text[at], or zero when the bytes there
// are not a valid sequence. Overlong forms, surrogates and code points above U+10FFFF are
// invalid, which is what a JSON reader will reject the whole file for.
[[nodiscard]] inline std::size_t utf8Length(std::string_view text, std::size_t at)
{
    const auto first = static_cast<unsigned char>(text[at]);
    std::size_t length = 0;
    std::uint32_t codePoint = 0;
    if (first < 0x80) {
        return 1;
    }
    if ((first & 0xe0) == 0xc0) {
        length = 2;
        codePoint = first & 0x1fu;
    } else if ((first & 0xf0) == 0xe0) {
        length = 3;
        codePoint = first & 0x0fu;
    } else if ((first & 0xf8) == 0xf0) {
        length = 4;
        codePoint = first & 0x07u;
    } else {
        return 0;
    }
    if (at + length > text.size()) {
        return 0;
    }
    for (std::size_t index = 1; index < length; ++index) {
        const auto next = static_cast<unsigned char>(text[at + index]);
        if ((next & 0xc0) != 0x80) {
            return 0;
        }
        codePoint = (codePoint << 6) | (next & 0x3fu);
    }
    if ((length == 2 && codePoint < 0x80) || (length == 3 && codePoint < 0x800) ||
        (length == 4 && codePoint < 0x10000)) {
        return 0; // overlong
    }
    if (codePoint > 0x10ffff || (codePoint >= 0xd800 && codePoint <= 0xdfff)) {
        return 0; // outside Unicode, or a surrogate half
    }
    return length;
}

} // namespace json_escape_detail

// Writes `text` as a JSON string value: quotation marks around it, " and \ escaped, every
// control character as \u00XX (which covers the newline, tab and carriage return a note
// might carry), DEL escaped for the parsers that reject it, and each byte that is not a
// valid UTF-8 sequence replaced by U+FFFD rather than passed through.
inline void writeJsonText(std::ostream& out, std::string_view text)
{
    constexpr std::string_view hex = "0123456789abcdef";
    constexpr std::string_view replacement = "\xef\xbf\xbd"; // U+FFFD
    const auto escape = [&out, hex](unsigned char character) {
        out << "\\u00" << hex[character >> 4] << hex[character & 0x0f];
    };
    out << '"';
    std::size_t at = 0;
    while (at < text.size()) {
        const auto character = static_cast<unsigned char>(text[at]);
        if (character < 0x80) {
            if (character == '"' || character == '\\') {
                out << '\\' << static_cast<char>(character);
            } else if (character < 0x20 || character == 0x7f) {
                escape(character);
            } else {
                out << static_cast<char>(character);
            }
            ++at;
            continue;
        }
        const std::size_t length = json_escape_detail::utf8Length(text, at);
        if (length == 0) {
            out << replacement;
            ++at;
            continue;
        }
        out.write(text.data() + at, static_cast<std::streamsize>(length));
        at += length;
    }
    out << '"';
}

} // namespace arcmesh::app
