// W60 publication-hardening primitives (evaluation only, isolated
// successor to W59). Reuses W59 components by inclusion (w59_bounded.hpp:
// Job queries, PublicationInputs/decidePublication, SHA-256 via
// w59_sha256.hpp) and adds the staging/publication safety layer W59
// lacked: W59's launcher trusted a caller-supplied --stage-out (or the
// fixed "<final>.w59stage") and deleted that path and "<path>.w59tmp"
// on refusal without proving it had created them; two W59 failed
// controls demonstrably removed staging they did not own. W60 rules:
//   * staging is created by the launcher only: a fresh, exclusive,
//     per-attempt directory on the same volume as the destination,
//     never a caller-supplied path (--stage-out is rejected);
//   * no preexisting file is ever overwritten or deleted by the
//     launcher: destination/report must be absent, stale siblings
//     refuse, publication is a no-replace move, report copies are
//     CREATE_NEW, and there is no delete call anywhere in W60;
//   * failed attempts are preserved in the attempt directory with a
//     manifest (status, staged size/SHA-256/file identity) outside
//     the published namespace;
//   * publication requires the W59 affirmative-zero proof (parent Job
//     handle open, accounting zero AND empty PID list) PLUS verified
//     current worker output: staged file identity/size/hash recorded
//     before the move and re-verified on the published file after it,
//     attempt contents exactly as expected, destination still absent.
#pragma once

#include "w59_bounded.hpp"
#include "w59_sha256.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace w60 {

// ---- File identity (volume serial + file index) -----------------------------

struct FileId {
    std::uint64_t volume = 0;
    std::uint64_t index = 0;
    bool valid = false;
    bool operator==(const FileId& o) const
    {
        return valid && o.valid && volume == o.volume && index == o.index;
    }
    bool operator!=(const FileId& o) const { return !(*this == o); }
    std::string str() const
    {
        if (!valid) return "invalid";
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%llu:%llu",
                      static_cast<unsigned long long>(volume),
                      static_cast<unsigned long long>(index));
        return buf;
    }
};

inline HANDLE openPathHandle(const std::filesystem::path& p, bool directoryHint, unsigned long& gleOut)
{
    gleOut = 0;
    HANDLE h = ::CreateFileW(p.wstring().c_str(), GENERIC_READ,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_EXISTING,
                             directoryHint ? FILE_FLAG_BACKUP_SEMANTICS : FILE_ATTRIBUTE_NORMAL,
                             nullptr);
    if (h == nullptr || h == INVALID_HANDLE_VALUE) {
        gleOut = ::GetLastError();
        return nullptr;
    }
    return h;
}

inline FileId identityOfHandle(HANDLE h)
{
    FileId id;
    if (h == nullptr || h == INVALID_HANDLE_VALUE) return id;
    BY_HANDLE_FILE_INFORMATION info{};
    if (!::GetFileInformationByHandle(h, &info)) return id;
    id.volume = static_cast<std::uint64_t>(info.dwVolumeSerialNumber);
    id.index = (static_cast<std::uint64_t>(info.nFileIndexHigh) << 32) |
               static_cast<std::uint64_t>(info.nFileIndexLow);
    id.valid = true;
    return id;
}

inline FileId identityOfPath(const std::filesystem::path& p, unsigned long& gleOut)
{
    gleOut = 0;
    DWORD attrs = ::GetFileAttributesW(p.wstring().c_str());
    const bool isDir = attrs != INVALID_FILE_ATTRIBUTES &&
                       (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0;
    HANDLE h = openPathHandle(p, isDir, gleOut);
    if (h == nullptr) return FileId{};
    FileId id = identityOfHandle(h);
    ::CloseHandle(h);
    return id;
}

inline bool existsAny(const std::filesystem::path& p)
{
    return ::GetFileAttributesW(p.wstring().c_str()) != INVALID_FILE_ATTRIBUTES;
}

inline bool isDirectoryPath(const std::filesystem::path& p)
{
    const DWORD attrs = ::GetFileAttributesW(p.wstring().c_str());
    return attrs != INVALID_FILE_ATTRIBUTES &&
           (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

inline bool isRegularFilePath(const std::filesystem::path& p)
{
    const DWORD attrs = ::GetFileAttributesW(p.wstring().c_str());
    return attrs != INVALID_FILE_ATTRIBUTES &&
           (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0 &&
           (attrs & FILE_ATTRIBUTE_REPARSE_POINT) == 0;
}

// Volume serial of the path itself (existing file/dir) or of its nearest
// existing parent (for not-yet-created destinations).
inline std::uint64_t volumeSerialOfPath(const std::filesystem::path& p)
{
    for (std::filesystem::path cur = p; !cur.empty(); cur = cur.parent_path()) {
        if (existsAny(cur)) {
            unsigned long gle = 0;
            const FileId id = identityOfPath(cur, gle);
            if (id.valid) return id.volume;
            return 0;
        }
        if (cur == cur.parent_path()) break;
    }
    return 0;
}

// ---- Path resolution / alias detection ---------------------------------------

inline std::wstring finalPathOfHandle(HANDLE h)
{
    wchar_t buf[32768] = {};
    const DWORD n = ::GetFinalPathNameByHandleW(h, buf, 32768, FILE_NAME_NORMALIZED);
    if (n == 0 || n >= 32768) return L"";
    std::wstring s(buf, n);
    const std::wstring prefix = L"\\\\?\\";
    if (s.rfind(prefix, 0) == 0) s = s.substr(prefix.size());
    return s;
}

inline std::wstring lowerWide(std::wstring s)
{
    for (wchar_t& c : s) {
        if (c >= L'A' && c <= L'Z') c = static_cast<wchar_t>(c - L'A' + L'a');
    }
    return s;
}

// Absolute, normalized comparison key: resolve the nearest existing
// ancestor through its final (handle) path, append the remaining
// lexical suffix. Catches ".", "..", case, short/long-name and symlink
// spellings of the same location for existing prefixes.
inline std::wstring resolvedKey(const std::filesystem::path& p)
{
    std::error_code ec;
    std::filesystem::path abs = std::filesystem::absolute(p, ec).lexically_normal();
    if (ec) abs = p;
    for (std::filesystem::path anc = abs;; anc = anc.parent_path()) {
        if (existsAny(anc)) {
            unsigned long gle = 0;
            HANDLE h = openPathHandle(anc, isDirectoryPath(anc), gle);
            std::wstring base;
            if (h != nullptr) {
                base = finalPathOfHandle(h);
                ::CloseHandle(h);
            }
            if (!base.empty()) {
                std::filesystem::path suffix = abs.lexically_relative(anc);
                std::filesystem::path joined(base);
                if (!suffix.empty() && suffix != ".") joined /= suffix;
                return lowerWide(joined.lexically_normal().wstring());
            }
            break;
        }
        if (anc == anc.parent_path() || anc.empty()) break;
    }
    return lowerWide(abs.wstring());
}

// True if a and b denote the same file system object: same resolved
// key, or (both existing) the same volume+file-index identity (covers
// hardlinks, whose resolved keys differ).
inline bool pathsAlias(const std::filesystem::path& a, const std::filesystem::path& b)
{
    if (resolvedKey(a) == resolvedKey(b)) return true;
    unsigned long ga = 0, gb = 0;
    const FileId ia = identityOfPath(a, ga);
    const FileId ib = identityOfPath(b, gb);
    return ia.valid && ib.valid && ia == ib;
}

inline bool pathIsInsideDir(const std::filesystem::path& child, const std::filesystem::path& dir)
{
    const std::wstring c = resolvedKey(child);
    const std::wstring d = resolvedKey(dir);
    if (c.size() <= d.size()) return false;
    return c.compare(0, d.size(), d) == 0 && (c[d.size()] == L'\\' || c[d.size()] == L'/');
}

// ---- Exclusive creation -------------------------------------------------------

inline bool writeBytesExclusive(const std::filesystem::path& p, const void* data,
                                std::size_t size, std::string& error)
{
    HANDLE h = ::CreateFileW(p.wstring().c_str(), GENERIC_WRITE, 0, nullptr,
                             CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == nullptr || h == INVALID_HANDLE_VALUE) {
        error = "CreateFileW(CREATE_NEW) gle=" + std::to_string(::GetLastError()) +
                " path=" + p.string();
        return false;
    }
    const char* bytes = static_cast<const char*>(data);
    std::size_t done = 0;
    bool ok = true;
    while (done < size) {
        DWORD written = 0;
        if (!::WriteFile(h, bytes + done, static_cast<DWORD>(size - done), &written, nullptr) ||
            written == 0) {
            error = "WriteFile gle=" + std::to_string(::GetLastError()) + " path=" + p.string();
            ok = false;
            break;
        }
        done += written;
    }
    if (ok) ::FlushFileBuffers(h);
    ::CloseHandle(h);
    return ok;
}

inline bool writeTextExclusive(const std::filesystem::path& p, const std::string& text,
                               std::string& error)
{
    return writeBytesExclusive(p, text.data(), text.size(), error);
}

// Stream copy with CREATE_NEW destination (never overwrites). Returns
// the destination identity when identityOut is requested.
inline bool copyExclusive(const std::filesystem::path& src, const std::filesystem::path& dst,
                          std::string& error, FileId* identityOut = nullptr)
{
    unsigned long gle = 0;
    HANDLE in = openPathHandle(src, false, gle);
    if (in == nullptr) {
        error = "copyExclusive open src gle=" + std::to_string(gle) + " path=" + src.string();
        return false;
    }
    HANDLE out = ::CreateFileW(dst.wstring().c_str(), GENERIC_WRITE, 0, nullptr,
                               CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (out == nullptr || out == INVALID_HANDLE_VALUE) {
        error = "copyExclusive CreateFileW(CREATE_NEW) gle=" +
                std::to_string(::GetLastError()) + " path=" + dst.string();
        ::CloseHandle(in);
        return false;
    }
    bool ok = true;
    char buf[65536];
    for (;;) {
        DWORD got = 0;
        if (!::ReadFile(in, buf, sizeof(buf), &got, nullptr)) {
            error = "copyExclusive ReadFile gle=" + std::to_string(::GetLastError());
            ok = false;
            break;
        }
        if (got == 0) break;
        DWORD put = 0;
        const char* at = buf;
        DWORD left = got;
        while (left > 0) {
            if (!::WriteFile(out, at, left, &put, nullptr) || put == 0) {
                error = "copyExclusive WriteFile gle=" + std::to_string(::GetLastError());
                ok = false;
                break;
            }
            at += put;
            left -= put;
        }
        if (!ok) break;
    }
    if (ok) ::FlushFileBuffers(out);
    if (identityOut != nullptr) *identityOut = identityOfHandle(out);
    ::CloseHandle(out);
    ::CloseHandle(in);
    return ok;
}

inline std::string sanitizeLeaf(const std::string& leaf)
{
    std::string out;
    for (char c : leaf) {
        const bool keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                          (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        out += keep ? c : '_';
        if (out.size() >= 40) break;
    }
    if (out.empty()) out = "item";
    return out;
}

// Create a fresh exclusive per-attempt directory directly under
// parentDir (hence on the destination's volume): CreateDirectoryW
// fails if the name exists, a fresh random suffix is drawn per try,
// and any collision is retried with a new name (bounded) rather than
// ever reusing or clearing an existing directory.
inline bool createFreshAttemptDir(const std::filesystem::path& parentDir,
                                  const std::string& leafHint,
                                  std::filesystem::path& outDir, std::string& error)
{
    static std::atomic<std::uint64_t> counter{0};
    std::random_device rd;
    unsigned long lastGle = 0;
    for (int attempt = 0; attempt < 64; ++attempt) {
        const std::uint64_t seq = counter.fetch_add(1);
        const std::uint64_t rnd =
            (static_cast<std::uint64_t>(rd()) << 32) | static_cast<std::uint64_t>(rd());
        char suffix[128];
        std::snprintf(suffix, sizeof(suffix), "-%lu-%llx-%llu",
                      static_cast<unsigned long>(::GetCurrentProcessId()),
                      static_cast<unsigned long long>(rnd ^ (seq * 0x9e3779b97f4a7c15ull)),
                      static_cast<unsigned long long>(seq));
        const std::string name = ".w60attempt-" + sanitizeLeaf(leafHint) + suffix;
        const std::filesystem::path candidate = parentDir / name;
        if (::CreateDirectoryW(candidate.wstring().c_str(), nullptr)) {
            if (isDirectoryPath(candidate)) {
                outDir = candidate;
                return true;
            }
            // Created but not a directory (cannot happen for CreateDirectory).
            lastGle = ERROR_INVALID_HANDLE;
            continue;
        }
        lastGle = ::GetLastError();
        if (lastGle != ERROR_ALREADY_EXISTS && lastGle != ERROR_FILE_EXISTS) {
            // Retry a bounded number of times on transient failures too,
            // but never fall back to an existing directory.
            continue;
        }
    }
    error = "createFreshAttemptDir exhausted gle=" + std::to_string(lastGle) +
            " parent=" + parentDir.string();
    return false;
}

// ---- Hashing ------------------------------------------------------------------

inline bool hashHandle(HANDLE h, std::string& hexOut, std::uint64_t& sizeOut)
{
    LARGE_INTEGER zero{};
    if (!::SetFilePointerEx(h, zero, nullptr, FILE_BEGIN)) return false;
    w59::Sha256 hasher;
    char buf[65536];
    std::uint64_t total = 0;
    for (;;) {
        DWORD got = 0;
        if (!::ReadFile(h, buf, sizeof(buf), &got, nullptr)) return false;
        if (got == 0) break;
        hasher.update(reinterpret_cast<const std::uint8_t*>(buf), got);
        total += got;
    }
    hexOut = w59::Sha256::hexOf(hasher.finish());
    sizeOut = total;
    return true;
}

inline bool hashPath(const std::filesystem::path& p, std::string& hexOut,
                     std::uint64_t& sizeOut, FileId& idOut)
{
    unsigned long gle = 0;
    HANDLE h = openPathHandle(p, false, gle);
    if (h == nullptr) return false;
    idOut = identityOfHandle(h);
    const bool ok = hashHandle(h, hexOut, sizeOut);
    ::CloseHandle(h);
    return ok;
}

// ---- Attempt-dir inventory -----------------------------------------------------

inline std::vector<std::string> listEntryNames(const std::filesystem::path& dir, bool& okOut)
{
    okOut = true;
    std::vector<std::string> names;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        okOut = false;
        return names;
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) {
            okOut = false;
            return names;
        }
        names.push_back(entry.path().filename().generic_string());
    }
    std::sort(names.begin(), names.end());
    return names;
}

inline bool entriesExactly(const std::vector<std::string>& actual,
                           const std::vector<std::string>& expected)
{
    std::vector<std::string> e = expected;
    std::sort(e.begin(), e.end());
    return actual == e;
}

// ---- Stale-sibling and destination guards --------------------------------------

// Sibling names a previous (W59-era or W60) run could have left next
// to the destination. Any of them existing refuses the launch: W60
// never adopts, overwrites or deletes them.
inline const std::array<const char*, 4>& staleSuffixes()
{
    static const std::array<const char*, 4> suffixes = {
        {".w59stage", ".w59tmp", ".w60stage", ".w60tmp"}};
    return suffixes;
}

inline bool staleSiblingExists(const std::filesystem::path& finalPath, std::string& whichOut)
{
    for (const char* suffix : staleSuffixes()) {
        const std::filesystem::path cand(finalPath.string() + suffix);
        if (existsAny(cand)) {
            whichOut = cand.string();
            return true;
        }
    }
    whichOut.clear();
    return false;
}

// Atomic publication move: no REPLACE_EXISTING. Fails (gle recorded)
// if the destination appeared in the meantime; the source staging
// file is untouched on failure and remains in the attempt directory.
inline bool moveNoReplace(const std::filesystem::path& src, const std::filesystem::path& dst,
                          unsigned long& gleOut)
{
    gleOut = 0;
    const BOOL ok = ::MoveFileExW(src.wstring().c_str(), dst.wstring().c_str(),
                                  MOVEFILE_WRITE_THROUGH);
    gleOut = ok ? 0 : ::GetLastError();
    return ok != FALSE;
}

// ---- Extended publication decision ----------------------------------------------
// W59 decidePublication (worker exit 0, not timed out, clean exit,
// affirmative zero while the Job handle was open, queries ok, no
// injected query failure, counters ok) PLUS W60 staging proofs:
// current worker output verified before the move (identity/size/hash
// of the exact staged file), attempt contents exactly the expected
// set, destination still absent at the decision, no injected publish
// failure, no unexpected output.

struct Publication2Inputs {
    w59::PublicationInputs base;
    bool stagedVerified = false;
    bool attemptContentsExact = false;
    bool destinationAbsentAtDecision = false;
    bool publishInjectedFailure = false;
    bool unexpectedOutput = false;
};

inline bool decidePublication2(const Publication2Inputs& in)
{
    return w59::decidePublication(in.base) && in.stagedVerified && in.attemptContentsExact &&
           in.destinationAbsentAtDecision && !in.publishInjectedFailure && !in.unexpectedOutput;
}

} // namespace w60
