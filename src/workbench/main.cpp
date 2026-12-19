// W4 desktop workbench: native Win32 main window, panels, actions and the
// replayable self-test. New W4 code only; the CLI remains the independent
// supported entry point and is driven as an owned child process.

#include "workbench.h"

#include "app/json_read.h"
#include "colmap/model.h"
#include "image/encode.h"

#include <bcrypt.h>
#include <comdef.h>
#include <commdlg.h>
#include <ole2.h>
#include <shellapi.h>
#include <shlobj.h>
#include <windowsx.h>
#include <tlhelp32.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <functional>
#include <set>
#include <sstream>

namespace wb {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

std::wstring toWide(const std::string& utf8)
{
    if (utf8.empty()) {
        return {};
    }
    const int len = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()),
                                        nullptr, 0);
    std::wstring out(static_cast<std::size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), len);
    return out;
}

std::string toUtf8(const std::wstring& wide)
{
    if (wide.empty()) {
        return {};
    }
    const int len = WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()),
                                        nullptr, 0, nullptr, nullptr);
    std::string out(static_cast<std::size_t>(len), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), out.data(), len,
                        nullptr, nullptr);
    return out;
}

// Whitespace-tolerant scrapers: real PowerShell ConvertTo-Json emits pretty JSON
// ("key": value with a space), so match the key, skip ws, ':', skip ws, then value.
namespace {
std::size_t jsonValuePos(const std::string& text, const std::string& key)
{
    const std::string needle = "\"" + key + "\"";
    std::size_t pos = text.find(needle);
    while (pos != std::string::npos) {
        std::size_t i = pos + needle.size();
        while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) {
            ++i;
        }
        if (i < text.size() && text[i] == ':') {
            ++i;
            while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) {
                ++i;
            }
            return i;
        }
        pos = text.find(needle, pos + 1);
    }
    return std::string::npos;
}
} // namespace

std::wstring jsonStringField(const std::string& text, const std::string& key)
{
    const std::size_t start = jsonValuePos(text, key);
    if (start == std::string::npos || start >= text.size() || text[start] != '"') {
        return {};
    }
    std::size_t i = start + 1;
    std::string out;
    while (i < text.size()) {
        const char c = text[i];
        if (c == '\\' && i + 1 < text.size()) {
            out += text[i + 1];
            i += 2;
            continue;
        }
        if (c == '"') {
            break;
        }
        out += c;
        ++i;
    }
    return toWide(out);
}

double jsonNumberField(const std::string& text, const std::string& key, double fallback)
{
    const std::size_t start = jsonValuePos(text, key);
    if (start == std::string::npos) {
        return fallback;
    }
    std::size_t end = start;
    while (end < text.size() &&
           (std::isdigit(static_cast<unsigned char>(text[end])) || text[end] == '-' ||
            text[end] == '+' || text[end] == '.' || text[end] == 'e' || text[end] == 'E')) {
        ++end;
    }
    try {
        return std::stod(text.substr(start, end - start));
    } catch (...) {
        return fallback;
    }
}

bool jsonBoolField(const std::string& text, const std::string& key, bool fallback)
{
    const std::size_t start = jsonValuePos(text, key);
    if (start == std::string::npos) {
        return fallback;
    }
    if (text.compare(start, 4, "true") == 0) {
        return true;
    }
    if (text.compare(start, 5, "false") == 0) {
        return false;
    }
    return fallback;
}

bool readManifest(const std::filesystem::path& runDir, ProjectState& state)
{
    state.stages.clear();
    state.manifestOk = false;
    const std::filesystem::path manifestPath = runDir / "manifest.json";
    std::ifstream in(manifestPath, std::ios::binary);
    if (!in) {
        state.manifestError = L"manifest.json not present (run has not started or wrote nothing)";
        return false;
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();

    // Accept both the CLI's compact record and pretty-printed manifests. The
    // totals block also has a "stages" count, so scan occurrences and take the
    // first whose value is an array (whitespace allowed before '[').
    std::size_t stagesOpen = std::string::npos;
    for (std::size_t search = 0;;) {
        const std::size_t stagesKey = text.find("\"stages\"", search);
        if (stagesKey == std::string::npos) {
            break;
        }
        const std::size_t stagesColon = text.find(':', stagesKey + 8);
        if (stagesColon == std::string::npos) {
            break;
        }
        std::size_t candidate = stagesColon + 1;
        while (candidate < text.size() &&
               (text[candidate] == ' ' || text[candidate] == '\t' ||
                text[candidate] == '\r' || text[candidate] == '\n')) {
            ++candidate;
        }
        if (candidate < text.size() && text[candidate] == '[') {
            stagesOpen = candidate;
            break;
        }
        search = stagesKey + 8;
    }
    if (stagesOpen == std::string::npos) {
        state.manifestError = L"manifest.json has no stages array (incomplete manifest)";
        return false;
    }
    std::size_t i = stagesOpen + 1;
    while (i < text.size()) {
        const std::size_t open = text.find('{', i);
        if (open == std::string::npos) {
            break;
        }
        // Brace-match, respecting strings.
        std::size_t close = open;
        int depth = 0;
        bool inString = false;
        for (; close < text.size(); ++close) {
            const char c = text[close];
            if (inString) {
                if (c == '\\') {
                    ++close;
                } else if (c == '"') {
                    inString = false;
                }
                continue;
            }
            if (c == '"') {
                inString = true;
            } else if (c == '{') {
                ++depth;
            } else if (c == '}') {
                --depth;
                if (depth == 0) {
                    break;
                }
            }
        }
        if (depth != 0) {
            state.manifestError = L"manifest.json stages array is truncated";
            return false;
        }
        const std::string object = text.substr(open, close - open + 1);
        StageInfo stage;
        stage.name = jsonStringField(object, "name");
        stage.status = jsonStringField(object, "status");
        stage.detail = jsonStringField(object, "detail");
        state.stages.push_back(std::move(stage));
        i = close + 1;
        const std::size_t comma = text.find(',', i);
        const std::size_t bracket = text.find(']', i);
        if (bracket != std::string::npos && (comma == std::string::npos || bracket < comma)) {
            break;
        }
        i = comma + 1;
    }
    state.manifestOk = true;
    state.manifestError.clear();
    return true;
}

namespace {
std::wstring jsonEscape(const std::wstring& in); // defined below with the UI helpers
std::string readTextFile(const std::filesystem::path& path, bool& ok)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        ok = false;
        return {};
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    ok = true;
    return buffer.str();
}
} // namespace

void writeExportState(const std::filesystem::path& runDir, const ProjectState& state)
{
    const auto& s = state.exportState;
    std::ostringstream out;
    out << "{\"schema_version\":1,\"verified\":{\"present\":" << (s.hasVerified ? "true" : "false");
    if (s.hasVerified) {
        out << ",\"policy\":\"" << toUtf8(jsonEscape(s.verifiedPolicy))
            << "\",\"glb_sha256\":\"" << s.verifiedGlbSha256 << "\"";
    }
    out << "},\"last_attempt\":{\"present\":" << (s.hasAttempt ? "true" : "false");
    if (s.hasAttempt) {
        out << ",\"policy\":\"" << toUtf8(jsonEscape(s.attemptPolicy)) << "\",\"ok\":"
            << (s.attemptOk ? "true" : "false");
        if (!s.attemptOk) {
            out << ",\"refusal\":\"" << toUtf8(jsonEscape(s.attemptRefusal)) << "\"";
        }
        if (s.inferredFaces >= 0) {
            out << ",\"inferred_faces\":" << s.inferredFaces;
        }
    }
    out << "}}";
    std::ofstream f(runDir / "workbench-state.json", std::ios::trunc);
    f << out.str();
}

namespace {

// Typed JSON helpers over the pipeline's strict reader (app/json_read.h, already linked):
// a record counts as "typed" only when the WHOLE document parses as an object and the
// expected members have the expected kinds - never via substring search, so a truncated
// document that happens to contain "ok":true and a complete hash field still fails.
using arcmesh::app::json_parse::JsonReader;
using arcmesh::app::json_parse::JsonValue;

[[nodiscard]] bool parseObject(const std::string& text, JsonValue& out)
{
    if (text.empty() || text.size() > arcmesh::app::json_parse::maximumBytes) {
        return false;
    }
    return JsonReader(text).parse(out) && out.kind == JsonValue::Kind::object;
}

[[nodiscard]] bool boolMember(const JsonValue& object, const char* name, bool& value)
{
    const JsonValue* m = object.member(name);
    if (!m || m->kind != JsonValue::Kind::boolean) {
        return false;
    }
    value = m->boolean;
    return true;
}

[[nodiscard]] std::string stringMember(const JsonValue& object, const char* name)
{
    const JsonValue* m = object.member(name);
    return (m && m->kind == JsonValue::Kind::string) ? m->text : std::string();
}

[[nodiscard]] bool numberMember(const JsonValue& object, const char* name, double& value)
{
    const JsonValue* m = object.member(name);
    if (!m || m->kind != JsonValue::Kind::number) {
        return false;
    }
    value = m->number;
    return true;
}

// A supported export policy label (the W3 contract: preserve | watertight).
[[nodiscard]] bool isSupportedPolicy(const std::string& policy)
{
    return policy == "preserve" || policy == "watertight";
}

// A recorded GLB sha256: a 64-char hex string.
[[nodiscard]] bool isSha256Text(const std::string& text)
{
    if (text.size() != 64) {
        return false;
    }
    for (const char c : text) {
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!hex) {
            return false;
        }
    }
    return true;
}

// Presence of the PATH ITSELF, not its target: symlink_status does not follow links, so a
// dangling symlink still counts as present. Definitely absent = not_found with no error
// (the normal Windows behavior for a missing path); a stat error is treated as present
// (fail closed) rather than as absence.
enum class PathPresence { absent, present };

[[nodiscard]] PathPresence presenceOf(const std::filesystem::path& path)
{
    std::error_code ec;
    const std::filesystem::file_status st = std::filesystem::symlink_status(path, ec);
    if (ec) {
        return ec == std::errc::no_such_file_or_directory ? PathPresence::absent
                                                          : PathPresence::present;
    }
    return st.type() == std::filesystem::file_type::not_found ? PathPresence::absent
                                                               : PathPresence::present;
}

// Numeric guards: a malformed inferred count must never reach a narrowing cast
// (out-of-range/negative/fractional values report "unknown" instead).
[[nodiscard]] long long safeFaceCount(double value)
{
    if (!std::isfinite(value) || value < 0.0 || value > 9.0e15 || value != std::floor(value)) {
        return -1;
    }
    return static_cast<long long>(value);
}

[[nodiscard]] double safeArea(double value)
{
    return (std::isfinite(value) && value >= 0.0) ? value : 0.0;
}

// Honest inspector note: never imply a verified GLB exists when none does; when a
// failed attempt sits next to a still-verified previous pair, say that explicitly.
[[nodiscard]] std::wstring exportNoteText(const ProjectState::ExportResultState& s)
{
    std::wstring note;
    if (s.invalidated) {
        note = L"Export record invalidated (export_invalidated.json): " + s.invalidatedReason +
               L" — not trusted until arcmesh reconstruct revalidates or re-publishes it.";
    } else if (s.hasVerified) {
        note = L"Verified export: " + s.verifiedPolicy + L" · model.glb sha256 " +
               toWide(s.verifiedGlbSha256.substr(0, 12)) + L"… (hash re-checked on disk)";
    } else {
        note = L"No verified export GLB on disk.";
    }
    if (s.hasAttempt) {
        if (s.attemptOk) {
            note += L" Last attempt: " + s.attemptPolicy + L" succeeded.";
        } else {
            note += L" Last attempt: " + s.attemptPolicy + L" REFUSED — " + s.attemptRefusal +
                    (s.hasVerified ? L" (verified GLB above is unchanged)"
                                   : L" (no verified GLB on disk)");
        }
    }
    return note;
}

// The inspector fill label belongs to the asset it describes. The PUBLISHED pair's
// count is authoritative whenever a verified GLB exists; a refused attempt never
// hides or relabels the previous published fill. An attempt count is shown only
// when that success is not published, and is labelled unverified.
[[nodiscard]] std::wstring inferredFillLabel(const ProjectState& state)
{
    const auto& s = state.exportState;
    if (s.hasVerified && state.publishedInferredFaces >= 0) {
        return L"inferred fill (published): " + std::to_wstring(state.publishedInferredFaces) +
               L" faces";
    }
    if (!s.hasVerified && s.hasAttempt && s.attemptOk && state.inferredFaces >= 0) {
        return L"inferred fill (last attempt, unverified): " +
               std::to_wstring(state.inferredFaces) + L" faces";
    }
    return {};
}

// Reads the facts the inspector shows. A CPU adopt handoff separates the two: a
// refused destination owns only export_attempt.json, while the previous verified
// GLB stays in its own published run. When the destination is not the approved
// publication, keep that previous verified pair visible and overlay this attempt.
// Both runs are re-hashed; a missing/mismatched GLB drops the verified claim.
void showExportFacts(const std::filesystem::path& attemptRun,
                     const std::filesystem::path& publishedRun, bool attemptPublished,
                     ProjectState& state)
{
    if (attemptPublished || publishedRun.empty() || publishedRun == attemptRun) {
        readExportFacts(attemptRun, state);
        return;
    }
    ProjectState published;
    published.runDir = publishedRun;
    readExportFacts(publishedRun, published);
    if (!published.exportState.hasVerified || !published.exportState.glbOnDiskMatchesVerified) {
        readExportFacts(attemptRun, state);
        return;
    }
    ProjectState attempt;
    attempt.runDir = attemptRun;
    readExportFacts(attemptRun, attempt);

    state.exportState = published.exportState;
    state.exportState.hasAttempt = attempt.exportState.hasAttempt;
    state.exportState.attemptPolicy = attempt.exportState.attemptPolicy;
    state.exportState.attemptOk = attempt.exportState.attemptOk;
    state.exportState.attemptRefusal = attempt.exportState.attemptRefusal;
    state.exportState.inferredFaces = attempt.exportState.inferredFaces;
    state.exportState.inferredArea = attempt.exportState.inferredArea;
    state.exportKnown = published.exportKnown || attempt.exportKnown;
    state.exportPolicy = attempt.exportState.hasAttempt ? attempt.exportState.attemptPolicy
                                                        : published.exportState.verifiedPolicy;
    state.inferredFaces = attempt.inferredFaces;
    state.inferredArea = attempt.inferredArea;
    state.publishedInferredFaces = published.publishedInferredFaces;
    state.publishedInferredArea = published.publishedInferredArea;
    state.exportNote = exportNoteText(state.exportState);
}

} // namespace

void readExportFacts(const std::filesystem::path& runDir, ProjectState& state)
{
    auto& s = state.exportState;
    s = ProjectState::ExportResultState{};
    state.exportKnown = false;
    state.inferredFaces = -1;
    state.inferredArea = 0.0;
    state.publishedInferredFaces = -1;
    state.publishedInferredArea = 0.0;
    s.verifiedRunDir.clear();
    state.exportNote = L"No export artifact loaded.";

    const std::filesystem::path glb = runDir / "model.glb";
    std::error_code ec;
    const bool glbExists = std::filesystem::is_regular_file(glb, ec) && !ec;
    const std::string diskSha = glbExists ? sha256File(glb) : std::string();

    // The modern authoritative publication record: the WHOLE export.json must parse as a
    // JSON object with a boolean "ok", a supported policy string, and on success a 64-hex
    // glb_sha256 string. A missing, unreadable, truncated or otherwise malformed document
    // is not authoritative - even if it happens to contain the text "ok":true plus a
    // complete-looking hash field after the truncation point.
    bool exportRead = false;
    const std::string exportText = readTextFile(runDir / "export.json", exportRead);
    JsonValue exportDoc;
    const bool exportParsed = exportRead && parseObject(exportText, exportDoc);
    bool exportOk = false;
    const bool exportOkBool = exportParsed && boolMember(exportDoc, "ok", exportOk);
    const std::string exportPolicyText = exportParsed ? stringMember(exportDoc, "policy") : std::string();
    const bool exportPolicyOk = isSupportedPolicy(exportPolicyText);
    const bool sidecarSuccess = exportOkBool && exportOk && exportPolicyOk;
    const bool sidecarRefusal = exportOkBool && !exportOk && exportPolicyOk;
    std::string recordedSha;
    if (sidecarSuccess) {
        recordedSha = stringMember(exportDoc, "glb_sha256");
        if (!isSha256Text(recordedSha)) {
            recordedSha.clear();
        }
    }

    // The attempt sidecar: distinguish a DEFINITELY ABSENT path (not_found) from a
    // present-but-nonregular/unreadable/stat-error one. Only definite absence may enable
    // the legacy fallback below; anything else present fails closed.
    const std::filesystem::path attemptPath = runDir / "export_attempt.json";
    const bool attemptPathPresent = presenceOf(attemptPath) == PathPresence::present;
    bool attemptRead = false;
    const std::string attemptText = attemptPathPresent ? readTextFile(attemptPath, attemptRead)
                                                        : std::string();
    JsonValue attemptDoc;
    const bool attemptParsed = attemptRead && parseObject(attemptText, attemptDoc);
    bool attemptOk = false;
    const bool attemptTyped = attemptParsed && boolMember(attemptDoc, "ok", attemptOk) &&
                              isSupportedPolicy(stringMember(attemptDoc, "policy"));

    // Cached UI state: parsed as a whole object; the "verified" member must be an object
    // with boolean present:true, a supported policy string and a 64-hex glb_sha256 string.
    // It is evidence ONLY for the old refusal format below; it can never establish a
    // verified claim on its own and never overrides a missing/corrupt modern export.json.
    bool cacheRead = false;
    const std::string stateText = readTextFile(runDir / "workbench-state.json", cacheRead);
    JsonValue stateDoc;
    bool cachePresent = false;
    std::string cachedPolicy;
    std::string cachedSha;
    if (cacheRead && parseObject(stateText, stateDoc)) {
        const JsonValue* v = stateDoc.member("verified");
        if (v && v->kind == JsonValue::Kind::object) {
            bool present = false;
            const std::string p = stringMember(*v, "policy");
            const std::string h = stringMember(*v, "glb_sha256");
            if (boolMember(*v, "present", present) && present && isSupportedPolicy(p) &&
                isSha256Text(h)) {
                cachePresent = true;
                cachedPolicy = p;
                cachedSha = h;
            }
        }
    }

    // Preflight invalidation marker: the whole object must parse and "stage" must be a
    // string; only stage "export" marks this record. An unreadable or malformed marker
    // path fails SAFE: the record is treated as invalidated, never trusted. Reading never
    // mutates the marker.
    {
        const std::filesystem::path markerPath = runDir / "export_invalidated.json";
        // Present-but-nonregular/unreadable marker path fails safe (invalidated), same as
        // definite absence only when the path is really not_found.
        if (presenceOf(markerPath) == PathPresence::present) {
            bool markerRead = false;
            const std::string markerText = readTextFile(markerPath, markerRead);
            JsonValue markerDoc;
            if (!markerRead || !parseObject(markerText, markerDoc)) {
                s.invalidated = true;
                s.invalidatedReason = L"unreadable or malformed export_invalidated.json";
            } else {
                const std::string stage = stringMember(markerDoc, "stage");
                if (stage.empty()) {
                    s.invalidated = true;
                    s.invalidatedReason = L"malformed export_invalidated.json (no stage string)";
                } else if (stage == "export") {
                    s.invalidated = true;
                    s.invalidatedReason = toWide(stringMember(markerDoc, "reason"));
                }
            }
        }
    }

    // 1) The exact last attempt: a fully typed modern attempt sidecar when present and
    //    parseable; otherwise a typed export.json (a success sidecar doubles as its own
    //    attempt record; a typed FAILED export.json is the pre-sidecar refusal format and
    //    is honored only as legacy evidence: sidecar path absent + typed failed sidecar +
    //    typed verified cache).
    const bool legacyRefusalFormat = sidecarRefusal && !attemptPathPresent && cachePresent;
    const JsonValue* attemptSource = nullptr;
    if (attemptTyped) {
        attemptSource = &attemptDoc;
    } else if (sidecarSuccess) {
        attemptSource = &exportDoc;
    } else if (legacyRefusalFormat) {
        attemptSource = &exportDoc;
    }
    if (attemptSource != nullptr) {
        bool ok = false;
        boolMember(*attemptSource, "ok", ok);
        state.exportKnown = true;
        s.hasAttempt = true;
        s.attemptPolicy = toWide(stringMember(*attemptSource, "policy"));
        s.attemptOk = ok;
        s.attemptRefusal = toWide(stringMember(*attemptSource, "refusal"));
        // Any typed attempt keeps the supported policy state, refusal included - not only
        // when an inferred_faces number happens to be present.
        state.exportPolicy = s.attemptPolicy;
        double faces = -1.0;
        if (numberMember(*attemptSource, "inferred_faces", faces)) {
            s.inferredFaces = safeFaceCount(faces);
            state.inferredFaces = s.inferredFaces;
            if (s.inferredFaces >= 0) {
                const JsonValue* fill = attemptSource->member("fill");
                if (fill && fill->kind == JsonValue::Kind::object) {
                    double area = 0.0;
                    if (numberMember(*fill, "inferred_area", area)) {
                        s.inferredArea = safeArea(area);
                        state.inferredArea = s.inferredArea;
                    }
                }
            }
        }
    }

    // 2) The safe published result. Authoritative: a fully typed, hash-verified current
    //    export.json — boolean ok:true, supported policy, 64-hex glb_sha256 equal to the
    //    actual model.glb bytes on disk (the pair the CLI publishes). Legacy exception:
    //    the old refusal format may pair with the cache ONLY when the cached 64-hex hash
    //    still equals the actual GLB bytes. A missing/malformed/mismatched export.json
    //    yields no verified claim at all, whatever the cache says.
    if (sidecarSuccess && !recordedSha.empty() && !diskSha.empty() && recordedSha == diskSha) {
        s.hasVerified = true;
        s.verifiedPolicy = toWide(exportPolicyText);
        s.verifiedGlbSha256 = diskSha;
        s.verifiedRunDir = runDir;
        s.glbOnDiskMatchesVerified = true;
        double faces = -1.0;
        if (numberMember(exportDoc, "inferred_faces", faces)) {
            s.publishedInferredFaces = safeFaceCount(faces);
            state.publishedInferredFaces = s.publishedInferredFaces;
        }
        const JsonValue* fill = exportDoc.member("fill");
        if (fill && fill->kind == JsonValue::Kind::object) {
            double area = 0.0;
            if (numberMember(*fill, "inferred_area", area)) {
                s.publishedInferredArea = safeArea(area);
                state.publishedInferredArea = s.publishedInferredArea;
            }
        }
    } else if (legacyRefusalFormat && !cachedSha.empty() && !diskSha.empty() && cachedSha == diskSha) {
        // Old refusal format with cached verified state that still matches the actual GLB.
        s.hasVerified = true;
        s.verifiedPolicy = toWide(cachedPolicy);
        s.verifiedGlbSha256 = cachedSha;
        s.verifiedRunDir = runDir;
        s.glbOnDiskMatchesVerified = true;
    }

    // 3) A preflight marker fails closed: the record is reported as invalidated, never as
    //    verified, until the CLI revalidates/re-publishes. The marker itself is untouched.
    if (s.invalidated) {
        s.hasVerified = false;
    }

    // 4) Honest, readable note: never imply a verified GLB exists when none does.
    state.exportNote = exportNoteText(s);
}

std::size_t countPhotos(const std::filesystem::path& dir, std::wstring& error)
{
    error.clear();
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        error = L"not a directory: " + dir.wstring();
        return 0;
    }
    std::size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) {
            error = L"read failed: " + toWide(ec.message());
            return count;
        }
        if (!entry.is_regular_file()) {
            continue;
        }
        std::wstring ext = entry.path().extension().wstring();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::towlower);
        if (ext == L".png" || ext == L".jpg" || ext == L".jpeg" || ext == L".tif" ||
            ext == L".tiff" || ext == L".bmp") {
            ++count;
        }
    }
    if (count == 0 && error.empty()) {
        error = L"no supported images in folder";
    }
    return count;
}

std::string sha256File(const std::filesystem::path& path)
{
    BCRYPT_ALG_HANDLE alg = nullptr;
    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0) {
        return {};
    }
    DWORD hashLen = 0, cbData = 0;
    BCryptGetProperty(alg, BCRYPT_HASH_LENGTH, reinterpret_cast<PUCHAR>(&hashLen),
                      sizeof(hashLen), &cbData, 0);
    std::vector<BYTE> hash(hashLen);
    BCRYPT_HASH_HANDLE hashHandle = nullptr;
    if (BCryptCreateHash(alg, &hashHandle, nullptr, 0, nullptr, 0, 0) != 0) {
        BCryptCloseAlgorithmProvider(alg, 0);
        return {};
    }
    std::ifstream in(path, std::ios::binary);
    char buffer[65536];
    while (in) {
        in.read(buffer, sizeof(buffer));
        const std::streamsize got = in.gcount();
        if (got > 0) {
            BCryptHashData(hashHandle, reinterpret_cast<PUCHAR>(buffer),
                           static_cast<ULONG>(got), 0);
        }
    }
    BCryptFinishHash(hashHandle, hash.data(), hashLen, 0);
    BCryptDestroyHash(hashHandle);
    BCryptCloseAlgorithmProvider(alg, 0);
    static const char* digits = "0123456789abcdef";
    std::string out;
    out.reserve(hashLen * 2);
    for (const BYTE b : hash) {
        out += digits[b >> 4];
        out += digits[b & 0xf];
    }
    return out;
}

} // namespace wb

// ---------------------------------------------------------------------------
// Application
// ---------------------------------------------------------------------------

namespace wb {

namespace {

constexpr int kStripH = 54;
constexpr int kLeftW = 264;
constexpr int kRightW = 324;
constexpr int kStatusH = 26;

const COLORREF kBg = RGB(23, 24, 28);
const COLORREF kPanel = RGB(31, 33, 39);
const COLORREF kStrip = RGB(35, 37, 44);
const COLORREF kBorder = RGB(46, 48, 56);
const COLORREF kText = RGB(215, 218, 224);
const COLORREF kDim = RGB(138, 143, 154);
const COLORREF kAccent = RGB(76, 141, 255);
const COLORREF kOk = RGB(63, 185, 111);
const COLORREF kWarn = RGB(224, 168, 60);
const COLORREF kErr = RGB(224, 92, 92);

// The approved production monitor source is tools/run_desktop_probe.ps1 at
// HEAD 150833f plus its uncommitted production changes. Its exact bytes are
// pinned here so executable-relative default discovery can never accept a test
// stub or an unrelated same-named script. Updating the monitor requires
// updating this pin deliberately (and re-running the default-resolution test).
constexpr const char* kApprovedMonitorScriptSha256 =
    "e5c43c4380fe53b96faa0bcdbdfc7f7a0c99e16337324049f9af55ff7bc5f259";

enum ButtonId {
    BtnPhotos = 1, BtnModel, BtnOpenRun, BtnAlign, BtnMesh, BtnTexture, BtnExport,
    BtnReadiness, BtnCancel, BtnExportPreserve, BtnExportWatertight, BtnGpuMonitored,
    BtnGpuMonitoredAlign, BtnPhotosBuild
};

struct Button {
    RECT rect{};
    int id = 0;
    std::wstring label;
    bool enabled = true;
};

struct App {
    HWND hwnd = nullptr;
    HFONT fontUi = nullptr;
    HFONT fontBold = nullptr;
    HFONT fontMono = nullptr;
    HFONT fontHeader = nullptr;

    int clientW = 1360, clientH = 860;
    RECT rcStrip{}, rcLeft{}, rcRight{}, rcView{}, rcStatus{};

    ProjectState proj;
    Viewport viewport;
    JobRunner job;

    std::vector<Button> buttons;
    std::vector<RECT> stageRows;
    std::vector<std::wstring> logLines;

    std::wstring statusLeft = L"Ready";
    std::wstring statusJob = L"no job";
    std::wstring statusProgress = L"ETA: unknown";
    std::wstring statusRight = L"0 photos · 0 tris · 0 cams";

    std::filesystem::path cliExe;
    std::filesystem::path defaultRunRoot = L"D:/ARCMesh-w4-workbench/runs";
    bool destroyed = false;

    // One persistent DC owning the frame bitmap: rendering and capturing both
    // go through it, and the bitmap is never selected into two DCs at once.
    HDC frameDC = nullptr;

    // Last job's output, so a successful Align publishes its model into the UI.
    std::wstring lastJobKind;
    std::filesystem::path lastJobOutputDir;
    std::filesystem::path lastJobAdoptDest; // non-empty: the IN-FLIGHT job is a CPU adopt handoff
    std::filesystem::path lastCompletedAdoptDest; // adopt dest of the last COMPLETED adopt job
    std::vector<std::wstring> lastJobArgs;   // argv of the last accepted job (routing evidence)
    std::filesystem::path lastJobModel;    // model dir pinned at launch, for handoff checks
    std::filesystem::path lastJobPhotosOutput; // photos --output root pinned at launch
    std::filesystem::path lastJobPhotosImages; // photos --images dir pinned at launch

    // Probed CLI capabilities of the configured arcmesh binary (the pinned
    // Dec-2 build predates --export-policy; the W3 revision-3 build has it).
    bool cliProbed = false;    // probe completed (not stalled)
    bool cliUsable = false;    // probe finished and the CLI speaks reconstruct
    bool cliHasExportPolicy = false;
    bool cliHasGeometryOnly = false;
    bool cliHasDevice = false;
    bool cliHasAdoptGeometry = false; // probed: CLI accepts --adopt-geometry
    bool cliHasPhotos = false;        // probed: CLI accepts the `photos` workflow command
    std::wstring lastPhotosProbeOutput;
    unsigned long lastProbeExitCode = 0;
    std::size_t lastProbeOutputBytes = 0;
    std::wstring lastProbeOutput;
    bool probeOverflow = false;
    int probeDeadlineMs = 10000;

    // Opt-in monitored A770 path (lease-gated; OFF by default). Reuses the
    // existing independent dual-lane monitor contract (tools/run_desktop_probe.ps1
    // -> summary.json with lanes ui/graphics + worker), never a second monitor.
    bool gpuMonitoredEnabled = false;
    // Empty = resolve the approved tools/run_desktop_probe.ps1 relative to this
    // executable (bin/../tools, root/tools, or build/<config>/../../tools).
    // --monitor-script sets an explicit path and bypasses default discovery.
    std::filesystem::path monitorScript;
    std::filesystem::path monitorRunRoot = L"D:/ARCMesh-w4-workbench/monitor-runs";
    std::filesystem::path monitorLauncherOverride; // fixture substitute in tests
    std::wstring fixtureMonitorMode;               // fixture outcome to fake
    int gpuWorkerTimeoutSeconds = 300;

    struct MonitorOutcome {
        bool parsed = false;
        bool ok = false;
        int workerExit = -1;
        bool workerTimedOut = false;
        int samplerExit = -1;
        bool samplerTimedOut = true;
        int launcherExit = -1; // top-level launcher (powershell) exit status
        std::wstring samplerSha;
        std::wstring workerSha, workload, stopReason;
        std::wstring uiLane = L"?", graphicsLane = L"?";
        double uiCoverage = -1.0, gfxCoverage = -1.0;
        std::wstring summaryPath;
        std::wstring detail;
    };
    MonitorOutcome lastMonitor;
    std::filesystem::path activeMonitorRoot; // fresh per-job binding (no stale reads)
    std::filesystem::path monitorScriptOverride; // stub substitute in seam tests
    // Set ONLY by the internal test modes (runMonitorTest/runSeamTest). Fixture
    // simulation (launcher/script overrides, stub sampler pin) is allowed only
    // when this is true; production never enters the fixture seam.
    bool fixtureSeamAllowed = false;
    // Machine/session-wide named OS lease (authority for owned ARC Mesh monitored
    // jobs). Held for the whole process lifecycle (dry and live); JSON files are
    // per-run EVIDENCE only, never authority. Distinct from the closed W5 runner
    // lease Global\ARCMeshW5RunnerLease-<digest> (no runner changes).
    HANDLE monitorLeaseMutex = nullptr;
    bool monitorDryRun = false; // dev driver: write manifests, never launch
    bool witnessOk = false;     // in-session healthy -NoWorkload witness seen
    double witnessEpoch = 0.0;  // when the in-session witness was verified
    std::wstring witnessDetail;
    int monitorJobCounter = 0;
    // Immutable per-launch pins (written to launch.json before the job starts,
    // read back for receipt validation): expected worker/workload/args/hashes.
    std::wstring pinnedWorkload, pinnedWorkerArgs;
    std::string pinnedWorkerSha, pinnedSamplerSha;
    int pinnedWorkerTimeout = 0; // exact per-stage monitor bound pinned at launch
    std::filesystem::path lastJobImages; // inputs pinned at launch, for publish checks
    int lastJobExitCode = -1;             // top-level launcher exit of the last job
    bool lastJobCancelled = false;        // last job ended via owned cancellation (not a clean exit)
    // Optional bounded-view overrides used by the export test.
    std::wstring optViews;   // empty = all model views
    std::wstring optPlanes = L"32";
    double optTexelsPerUnit = 0.0; // explicit atlas density; 0 = unset (adopt refuses without it)
    long long optAdoptBudgetSeconds = 0; // live dev driver only: CLI --budget-seconds for the
                                          // CPU adopt stage (1200); 0 = do not pass the flag

    // Persistent frame DIB (whole client area) and viewport DIB.
    HBITMAP frameDib = nullptr;
    void* frameBits = nullptr;
    int frameW = 0, frameH = 0;
    HBITMAP viewDib = nullptr;
    void* viewBits = nullptr;
    int viewW = 0, viewH = 0;
    std::vector<std::uint32_t> viewPixels;
};

App g;

// Directory containing this executable, independent of the launch CWD.
std::filesystem::path executableDirectory()
{
    std::wstring buffer(MAX_PATH, L'\0');
    for (;;) {
        const DWORD n = GetModuleFileNameW(nullptr, buffer.data(),
                                           static_cast<DWORD>(buffer.size()));
        if (n == 0) {
            return {};
        }
        if (n < buffer.size()) {
            buffer.resize(n);
            break;
        }
        if (buffer.size() >= 32768) {
            return {};
        }
        buffer.resize(buffer.size() * 2);
    }
    return std::filesystem::path(buffer).parent_path();
}

// Deterministic, NARROW executable-relative discovery. Only the three documented
// installation layouts are tried, always with the canonical filename; the first
// existing candidate with that filename is authoritative. If it does not match
// the approved pin the default fails closed instead of falling through to some
// other directory (a stub cannot be skipped past to a later approved copy).
bool resolveMonitorScriptInLayout(const std::filesystem::path& exeDir,
                                  std::filesystem::path& script, std::wstring& detail)
{
    script.clear();
    if (exeDir.empty()) {
        detail = L"executable directory unavailable";
        return false;
    }
    const std::vector<std::filesystem::path> candidates = {
        exeDir / L"tools" / L"run_desktop_probe.ps1",
        exeDir / L".." / L"tools" / L"run_desktop_probe.ps1",
        exeDir / L".." / L".." / L"tools" / L"run_desktop_probe.ps1",
    };
    for (const auto& candidate : candidates) {
        std::error_code ec;
        const auto normalized = std::filesystem::weakly_canonical(candidate, ec);
        if (ec) {
            ec.clear();
            continue;
        }
        if (!std::filesystem::is_regular_file(normalized, ec) || ec) {
            ec.clear();
            continue;
        }
        const std::string sha = sha256File(normalized);
        if (sha != kApprovedMonitorScriptSha256) {
            detail = L"unapproved monitor script beside executable: " + normalized.wstring() +
                     L" (sha256 " +
                     toWide(sha.empty() ? std::string("<unreadable>") : sha) +
                     L" != approved " + toWide(kApprovedMonitorScriptSha256) + L")";
            return false;
        }
        script = normalized;
        detail = L"approved monitor script resolved beside executable: " + script.wstring();
        return true;
    }
    detail = L"no approved tools/run_desktop_probe.ps1 beside executable (" +
             exeDir.wstring() + L")";
    return false;
}

bool resolveDefaultMonitorScript(std::filesystem::path& script, std::wstring& detail)
{
    return resolveMonitorScriptInLayout(executableDirectory(), script, detail);
}

// Explicit --monitor-script always wins (internal tests use it for stubs).
// Otherwise the executable-relative approved default is resolved on demand.
std::filesystem::path activeMonitorScript(std::wstring& detail)
{
    if (!g.monitorScriptOverride.empty()) {
        detail = L"fixture monitor script override";
        return g.monitorScriptOverride;
    }
    if (!g.monitorScript.empty()) {
        detail = L"explicit monitor script";
        return g.monitorScript;
    }
    std::filesystem::path script;
    if (!resolveDefaultMonitorScript(script, detail)) {
        return {};
    }
    return script;
}

std::wstring jsonEscape(const std::wstring& in)
{
    std::wstring out;
    for (const wchar_t c : in) {
        switch (c) {
        case L'"': out += L"\\\""; break;
        case L'\\': out += L"\\\\"; break;
        case L'\n': out += L"\\n"; break;
        case L'\r': out += L"\\r"; break;
        case L'\t': out += L"\\t"; break;
        default:
            if (c < 0x20) {
                wchar_t buf[8];
                swprintf(buf, 8, L"\\u%04x", c);
                out += buf;
            } else {
                out += c;
            }
        }
    }
    return out;
}

std::wstring fitText(HDC dc, const std::wstring& text, int maxWidth)
{
    if (text.empty()) {
        return text;
    }
    SIZE size{};
    GetTextExtentPoint32W(dc, text.c_str(), static_cast<int>(text.size()), &size);
    if (size.cx <= maxWidth) {
        return text;
    }
    std::wstring out = text;
    while (!out.empty()) {
        out.pop_back();
        if (out.empty()) {
            break;
        }
        GetTextExtentPoint32W(dc, (out + L"…").c_str(), static_cast<int>(out.size() + 1), &size);
        if (size.cx <= maxWidth) {
            return out + L"…";
        }
    }
    return L"…";
}

void layout()
{
    g.rcStrip = {0, 0, g.clientW, kStripH};
    g.rcStatus = {0, g.clientH - kStatusH, g.clientW, g.clientH};
    g.rcLeft = {0, kStripH, kLeftW, g.clientH - kStatusH};
    g.rcRight = {g.clientW - kRightW, kStripH, g.clientW, g.clientH - kStatusH};
    g.rcView = {kLeftW, kStripH, g.clientW - kRightW, g.clientH - kStatusH};

    g.buttons.clear();
    const std::pair<int, const wchar_t*> defs[] = {
        {BtnPhotos, L"Photos…"}, {BtnPhotosBuild, L"Build from photos"},
        {BtnModel, L"Model…"},   {BtnOpenRun, L"Open Run…"},
        {BtnAlign, L"Align"},     {BtnMesh, L"Mesh"},     {BtnTexture, L"Texture"},
        {BtnExport, L"Export"},   {BtnReadiness, L"Readiness"},
        {BtnCancel, L"Cancel"},   {BtnGpuMonitored, L"GPU rec"},
        {BtnGpuMonitoredAlign, L"GPU align"},
    };
    int x = 10;
    for (const auto& [id, label] : defs) {
        const int w = id == BtnPhotosBuild ? 132
                          : id == BtnOpenRun
                              ? 100
                              : (id == BtnGpuMonitored || id == BtnGpuMonitoredAlign ? 84 : 82);
        Button b;
        b.rect = {x, 10, x + w, 44};
        b.id = id;
        b.label = label;
        b.enabled = !g.job.running() || id == BtnCancel;
        if (id == BtnReadiness) {
            // Advisory preview: needs a usable CLI and both selected inputs; it
            // never gates Mesh/Texture/Export.
            b.enabled = g.cliUsable && !g.job.running() && !g.proj.imagesDir.empty() &&
                        !g.proj.modelDir.empty();
        }
        if (id == BtnPhotosBuild) {
            // Primary journey: the tested `arcmesh photos` workflow (CPU-only).
            // Enabled only against a probed backend that accepts `photos`;
            // the handler itself prompts for photos/output when needed.
            b.enabled = g.cliUsable && g.cliHasPhotos && !g.job.running();
        }
        if (id == BtnGpuMonitored || id == BtnGpuMonitoredAlign) {
            // Opt-in only, lease-gated: enabled solely when explicitly turned on
            // and the CLI is usable; CPU actions are unaffected either way.
            // GPU Align works from Photos alone; GPU rec needs a published model.
            b.enabled = g.gpuMonitoredEnabled && g.cliUsable && !g.job.running() &&
                        !g.proj.imagesDir.empty() &&
                        (id == BtnGpuMonitoredAlign || !g.proj.modelDir.empty());
        }
        g.buttons.push_back(b);
        x += w + 6;
    }
}

void ensureFrameDib()
{
    if (g.frameDib && g.frameW == g.clientW && g.frameH == g.clientH) {
        return;
    }
    if (!g.frameDC) {
        g.frameDC = CreateCompatibleDC(nullptr);
    }
    if (g.frameDib) {
        DeleteObject(g.frameDib);
    }
    BITMAPINFO info{};
    info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth = g.clientW;
    info.bmiHeader.biHeight = -g.clientH; // top-down
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    info.bmiHeader.biCompression = BI_RGB;
    g.frameDib = CreateDIBSection(nullptr, &info, DIB_RGB_COLORS, &g.frameBits, nullptr, 0);
    SelectObject(g.frameDC, g.frameDib); // the only DC this bitmap is ever selected into
    g.frameW = g.clientW;
    g.frameH = g.clientH;
}

void ensureViewDib()
{
    const int w = std::max(1L, static_cast<long>(g.rcView.right - g.rcView.left));
    const int h = std::max(1L, static_cast<long>(g.rcView.bottom - g.rcView.top));
    if (g.viewDib && g.viewW == w && g.viewH == h) {
        return;
    }
    if (g.viewDib) {
        DeleteObject(g.viewDib);
    }
    BITMAPINFO info{};
    info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth = w;
    info.bmiHeader.biHeight = -h;
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    info.bmiHeader.biCompression = BI_RGB;
    g.viewDib = CreateDIBSection(nullptr, &info, DIB_RGB_COLORS, &g.viewBits, nullptr, 0);
    g.viewW = w;
    g.viewH = h;
    g.viewport.invalidate();
}

void drawText(HDC dc, int x, int y, const std::wstring& text, HFONT font, COLORREF color,
              int maxWidth = 10000)
{
    SelectObject(dc, font);
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, color);
    TextOutW(dc, x, y, fitText(dc, text, maxWidth).c_str(),
             static_cast<int>(fitText(dc, text, maxWidth).size()));
}

void drawHeader(HDC dc, int x, int y, const wchar_t* text)
{
    drawText(dc, x, y, text, g.fontHeader, kDim);
}

void drawStatusDot(HDC dc, int x, int y, COLORREF color)
{
    HBRUSH brush = CreateSolidBrush(color);
    RECT r{x - 4, y + 4, x + 4, y + 12};
    FillRect(dc, &r, brush);
    DeleteObject(brush);
}

COLORREF statusColor(const std::wstring& status)
{
    if (status == L"succeeded") {
        return kOk;
    }
    if (status == L"failed") {
        return kErr;
    }
    if (status == L"running") {
        return kAccent;
    }
    return kWarn;
}

// Renders the whole workbench into the owned frame bitmap (via g.frameDC).
// Presenting (WM_PAINT) and capturing (capturePng) only read from it.
[[nodiscard]] COLORREF readinessColor(const std::wstring& status);

void drawFrame()
{
    ensureFrameDib();
    HDC mem = g.frameDC;

    RECT all{0, 0, g.clientW, g.clientH};
    HBRUSH bg = CreateSolidBrush(kBg);
    FillRect(mem, &all, bg);
    DeleteObject(bg);

    // --- action strip ---
    RECT strip = g.rcStrip;
    HBRUSH stripBrush = CreateSolidBrush(kStrip);
    FillRect(mem, &strip, stripBrush);
    DeleteObject(stripBrush);
    HPEN border = CreatePen(PS_SOLID, 1, kBorder);
    HBRUSH hollow = static_cast<HBRUSH>(GetStockObject(NULL_BRUSH));
    SelectObject(mem, border);
    SelectObject(mem, hollow); // outlines must not fill over content
    MoveToEx(mem, 0, kStripH - 1, nullptr);
    LineTo(mem, g.clientW, kStripH - 1);
    for (const auto& b : g.buttons) {
        Button copy = b;
        copy.enabled = b.enabled;
        // Draw on the frame DC directly.
        RECT r = copy.rect;
        HBRUSH brush = CreateSolidBrush(copy.enabled ? RGB(48, 51, 60) : RGB(38, 40, 46));
        FillRect(mem, &r, brush);
        DeleteObject(brush);
        HPEN pen = CreatePen(PS_SOLID, 1, copy.enabled ? kBorder : RGB(40, 42, 48));
        HPEN oldPen = static_cast<HPEN>(SelectObject(mem, pen));
        SelectObject(mem, hollow);
        Rectangle(mem, r.left, r.top, r.right, r.bottom);
        SelectObject(mem, oldPen);
        DeleteObject(pen);
        SetBkMode(mem, TRANSPARENT);
        SetTextColor(mem, copy.enabled ? kText : RGB(90, 93, 102));
        SelectObject(mem, g.fontUi);
        SIZE size{};
        GetTextExtentPoint32W(mem, copy.label.c_str(), static_cast<int>(copy.label.size()), &size);
        TextOutW(mem, r.left + (r.right - r.left - size.cx) / 2,
                 r.top + (r.bottom - r.top - size.cy) / 2, copy.label.c_str(),
                 static_cast<int>(copy.label.size()));
    }

    // --- left panel ---
    RECT left = g.rcLeft;
    HBRUSH panel = CreateSolidBrush(kPanel);
    FillRect(mem, &left, panel);
    SelectObject(mem, border);
    MoveToEx(mem, kLeftW, kStripH, nullptr);
    LineTo(mem, kLeftW, g.clientH - kStatusH);

    int y = kStripH + 12;
    drawHeader(mem, 12, y, L"PROJECT");
    y += 18;
    drawText(mem, 12, y, g.proj.projectName, g.fontBold, kText, kLeftW - 24);
    y += 20;
    drawText(mem, 12, y, g.proj.photoError.empty()
                             ? std::to_wstring(g.proj.photoCount) + L" photos · " +
                                   std::to_wstring(g.proj.viewCount) + L" model views"
                             : g.proj.photoError,
             g.fontUi, g.proj.photoError.empty() ? kDim : kErr, kLeftW - 24);
    y += 18;
    drawText(mem, 12, y,
             g.proj.imagesDir.empty() ? L"images: -" : L"images: " + g.proj.imagesDir.wstring(),
             g.fontUi, kDim, kLeftW - 24);
    y += 18;
    drawText(mem, 12, y,
             g.proj.runDir.empty() ? L"run: -" : L"run: " + g.proj.runDir.wstring(), g.fontUi,
             kDim, kLeftW - 24);
    y += 26;

    drawHeader(mem, 12, y, L"WORKFLOW");
    y += 18;
    g.stageRows.clear();
    if (g.proj.stages.empty()) {
        drawText(mem, 12, y, g.proj.manifestOk ? L"(no stages)" : g.proj.manifestError, g.fontUi,
                 kDim, kLeftW - 24);
        y += 20;
    }
    for (std::size_t i = 0; i < g.proj.stages.size(); ++i) {
        const auto& stage = g.proj.stages[i];
        if (y > g.clientH - kStatusH - 160) {
            break;
        }
        RECT row{4, y - 2, kLeftW - 4, y + 22};
        if (static_cast<int>(i) == g.proj.selectedStage) {
            HBRUSH sel = CreateSolidBrush(RGB(42, 60, 92));
            FillRect(mem, &row, sel);
            DeleteObject(sel);
        }
        g.stageRows.push_back(row);
        drawStatusDot(mem, 14, y + 4, statusColor(stage.status));
        drawText(mem, 26, y, stage.name, g.fontUi, kText, 120);
        drawText(mem, 150, y, stage.status, g.fontUi, statusColor(stage.status), kLeftW - 160);
        y += 26;
    }
    y += 8;

    drawHeader(mem, 12, y, L"DATA");
    y += 18;
    std::error_code ec;
    if (!g.proj.runDir.empty() && std::filesystem::is_directory(g.proj.runDir, ec)) {
        int shown = 0;
        for (const auto& entry : std::filesystem::directory_iterator(g.proj.runDir, ec)) {
            if (shown >= 8 || y > g.clientH - kStatusH - 20) {
                break;
            }
            if (!entry.is_regular_file()) {
                continue;
            }
            std::wstring label = entry.path().filename().wstring() + L"  " +
                                 std::to_wstring(entry.file_size(ec) / 1024) + L" KiB";
            drawText(mem, 12, y, label, g.fontUi, kDim, kLeftW - 24);
            y += 18;
            ++shown;
        }
    }

    // --- right panel ---
    RECT right = g.rcRight;
    FillRect(mem, &right, panel);
    SelectObject(mem, border);
    MoveToEx(mem, g.clientW - kRightW, kStripH, nullptr);
    LineTo(mem, g.clientW - kRightW, g.clientH - kStatusH);

    int rx = g.clientW - kRightW + 12;
    int rw = kRightW - 24;
    y = kStripH + 12;
    drawHeader(mem, rx, y, L"INSPECTOR");
    y += 18;
    if (g.proj.selectedStage >= 0 &&
        g.proj.selectedStage < static_cast<int>(g.proj.stages.size())) {
        const auto& stage = g.proj.stages[static_cast<std::size_t>(g.proj.selectedStage)];
        drawText(mem, rx, y, stage.name, g.fontBold, kText, rw);
        y += 18;
        drawText(mem, rx, y, L"status: " + stage.status, g.fontUi, statusColor(stage.status), rw);
        y += 18;
        // Wrap detail over up to 5 lines.
        std::wstring detail = stage.detail;
        for (int line = 0; line < 6 && !detail.empty(); ++line) {
            std::wstring piece = fitText(mem, detail, rw);
            drawText(mem, rx, y, piece, g.fontUi, kDim, rw);
            y += 16;
            if (piece.size() >= detail.size()) {
                break;
            }
            detail = detail.substr(piece.size() > 1 ? piece.size() - 1 : piece.size());
        }
    } else {
        drawText(mem, rx, y, L"Select a workflow stage.", g.fontUi, kDim, rw);
        y += 18;
    }
    y += 8;

    drawHeader(mem, rx, y, L"READINESS");
    y += 18;
    {
        const auto& rd = g.proj.readiness;
        if (rd.known) {
            drawText(mem, rx, y, L"status: " + rd.status, g.fontUi,
                     readinessColor(rd.status), rw);
            y += 18;
            std::wstring reason = rd.reason;
            for (int line = 0; line < 3 && !reason.empty(); ++line) {
                std::wstring piece = fitText(mem, reason, rw);
                drawText(mem, rx, y, piece, g.fontUi, kDim, rw);
                y += 16;
                if (piece.size() >= reason.size()) {
                    break;
                }
                reason = reason.substr(piece.size() > 1 ? piece.size() - 1 : piece.size());
            }
            drawText(mem, rx, y, L"advisory only · Mesh remains available", g.fontUi, kDim, rw);
            y += 18;
        } else if (!rd.note.empty()) {
            std::wstring note = L"unavailable: " + rd.note;
            for (int line = 0; line < 2 && !note.empty(); ++line) {
                std::wstring piece = fitText(mem, note, rw);
                drawText(mem, rx, y, piece, g.fontUi, kWarn, rw);
                y += 16;
                if (piece.size() >= note.size()) {
                    break;
                }
                note = note.substr(piece.size() > 1 ? piece.size() - 1 : piece.size());
            }
            drawText(mem, rx, y, L"advisory only · Mesh remains available", g.fontUi, kDim, rw);
            y += 18;
        } else {
            drawText(mem, rx, y, L"not run · advisory only", g.fontUi, kDim, rw);
            y += 18;
            drawText(mem, rx, y, L"Mesh remains available", g.fontUi, kDim, rw);
            y += 18;
        }
    }
    y += 6;

    drawHeader(mem, rx, y, L"EXPORT");
    y += 18;
    const auto& es = g.proj.exportState;
    if (es.hasVerified) {
        drawText(mem, rx, y,
                 L"verified: " + es.verifiedPolicy + L" · sha " +
                     toWide(es.verifiedGlbSha256.substr(0, 10)) + L"…",
                 g.fontUi, kOk, rw);
        y += 18;
        if (!es.verifiedRunDir.empty()) {
            // The verified asset can live in a different run than the producer shown
            // on the left (CPU adopt destinations); name it so a later refusal is
            // never mistaken for the publication.
            drawText(mem, rx, y, L"published run: " + es.verifiedRunDir.filename().wstring(),
                     g.fontUi, kDim, rw);
            y += 18;
        }
    } else {
        drawText(mem, rx, y, L"verified: none on disk", g.fontUi, kWarn, rw);
        y += 18;
    }
    if (es.hasAttempt) {
        drawText(mem, rx, y,
                 L"last attempt: " + es.attemptPolicy + (es.attemptOk ? L" · ok" : L" · REFUSED"),
                 g.fontUi, es.attemptOk ? kOk : kErr, rw);
        y += 18;
    }
    {
        const std::wstring fill = inferredFillLabel(g.proj);
        if (!fill.empty()) {
            drawText(mem, rx, y, fill, g.fontUi, es.hasVerified ? kAccent : kWarn, rw);
            y += 18;
        }
    }
    if (g.proj.bakeViews >= 0) {
        drawText(mem, rx, y, L"bake views: " + std::to_wstring(g.proj.bakeViews), g.fontUi, kDim,
                 rw);
        y += 18;
    }
    if (g.proj.triCoverage >= 0.0 && g.proj.triTexels > 0) {
        wchar_t buf[128];
        swprintf(buf, 128, L"surface coverage: %.1f%% (%lld/%lld tri texels)",
                 100.0 * g.proj.triCoverage, g.proj.triObservedTexels, g.proj.triTexels);
        drawText(mem, rx, y, buf, g.fontUi, kAccent, rw);
        y += 18;
    }
    {
        std::wstring note = g.proj.exportNote;
        for (int line = 0; line < 5 && !note.empty(); ++line) {
            std::wstring piece = fitText(mem, note, rw);
            drawText(mem, rx, y, piece, g.fontUi, kDim, rw);
            y += 16;
            if (piece.size() >= note.size()) {
                break;
            }
            note = note.substr(piece.size() > 1 ? piece.size() - 1 : piece.size());
        }
    }
    y += 6;
    const bool busy = g.job.running();
    const std::pair<int, const wchar_t*> expDefs[] = {
        {BtnExportPreserve, L"Preserve gaps"}, {BtnExportWatertight, L"Make watertight"}};
    for (const auto& [id, label] : expDefs) {
        Button b;
        b.rect = {rx, y, rx + rw, y + 26};
        b.id = id;
        b.label = label;
        // Watertight is enabled only for a probed --export-policy backend.
        b.enabled = (id == BtnExportPreserve || g.cliHasExportPolicy) && !busy &&
                    !g.proj.imagesDir.empty() && !g.proj.modelDir.empty();
        g.buttons.push_back(b);
        y += 30;
    }
    drawText(mem, rx, y,
             g.cliHasExportPolicy
                 ? L"Make watertight: W3 rev-3 backend (labelled inferred fill)"
                 : L"Make watertight: unavailable with this CLI build",
             g.fontUi, g.cliHasExportPolicy ? kAccent : kWarn, rw);
    y += 20;
    drawText(mem, rx, y,
             g.gpuMonitoredEnabled
                 ? L"A770 monitored: opt-in ON (dual-lane monitor, lease-gated)"
                 : L"A770 monitored: OFF (opt-in, lease-gated); CPU actions normal",
             g.fontUi, g.gpuMonitoredEnabled ? kAccent : kDim, rw);
    y += 20;
    if (g.lastMonitor.parsed) {
        drawText(mem, rx, y, L"last monitored: " + g.lastMonitor.detail, g.fontUi,
                 g.lastMonitor.ok ? kOk : kErr, rw);
        y += 18;
    }

    // Primary photos journey: the latest `arcmesh photos` attempt, kept distinct
    // from any previously verified export above. A refusal names its stage and
    // measured reason; it never relabels the earlier published GLB.
    drawHeader(mem, rx, y, L"PHOTOS BUILD (arcmesh photos, CPU)");
    y += 18;
    {
        const auto& pb = g.proj.photosBuild;
        std::wstring line;
        COLORREF color = kDim;
        if (!g.cliProbed) {
            line = L"photos capability not probed yet";
        } else if (!g.cliHasPhotos) {
            line = L"unavailable with this CLI build (no `photos` command)";
            color = kWarn;
        } else if (!pb.known) {
            line = L"no photos build yet — Build from photos runs the tested CPU workflow";
        } else if (pb.published) {
            line = L"published " + pb.policy + L" · GLB sha256 " +
                   toWide(pb.glbSha256.substr(0, 12)) + L"… (hash verified)";
            color = kOk;
        } else {
            line = L"REFUSED at " + pb.failedStage + L" — " + pb.reason;
            color = kErr;
        }
        std::wstring rest = line;
        for (int wrapped = 0; wrapped < 4 && !rest.empty(); ++wrapped) {
            std::wstring piece = fitText(mem, rest, rw);
            drawText(mem, rx, y, piece, g.fontUi, color, rw);
            y += 16;
            if (piece.size() >= rest.size()) {
                break;
            }
            rest = rest.substr(piece.size() > 1 ? piece.size() - 1 : piece.size());
        }
        if (pb.known && !pb.outputDir.empty()) {
            drawText(mem, rx, y, L"output: " + pb.outputDir.wstring(), g.fontMono, kDim, rw);
            y += 16;
        }
    }

    drawHeader(mem, rx, y, L"LOG");
    y += 18;
    SelectObject(mem, g.fontMono);
    const int logTop = y;
    const int logBottom = g.clientH - kStatusH - 8;
    int ly = logBottom;
    const std::size_t maxLines =
        std::min<std::size_t>(g.logLines.size(), static_cast<std::size_t>((logBottom - logTop) / 14));
    for (std::size_t i = g.logLines.size() - maxLines; i < g.logLines.size(); ++i) {
        SetBkMode(mem, TRANSPARENT);
        SetTextColor(mem, kDim);
        const std::wstring line = fitText(mem, g.logLines[i], rw);
        TextOutW(mem, rx, ly - 14, line.c_str(), static_cast<int>(line.size()));
        ly -= 14;
    }

    // --- viewport ---
    ensureViewDib();
    if (g.viewport.dirty()) {
        g.viewPixels.assign(static_cast<std::size_t>(g.viewW) * g.viewH, 0);
        g.viewport.render(static_cast<std::uint32_t>(g.viewW), static_cast<std::uint32_t>(g.viewH),
                           g.viewPixels);
        std::memcpy(g.viewBits, g.viewPixels.data(),
                    g.viewPixels.size() * sizeof(std::uint32_t));
        g.viewport.clearDirty();
    }
    HDC viewDc = CreateCompatibleDC(mem);
    HBITMAP oldView = static_cast<HBITMAP>(SelectObject(viewDc, g.viewDib));
    BitBlt(mem, g.rcView.left, g.rcView.top, g.viewW, g.viewH, viewDc, 0, 0, SRCCOPY);
    SelectObject(viewDc, oldView);
    DeleteDC(viewDc);
    SelectObject(mem, border);
    SelectObject(mem, hollow);
    Rectangle(mem, g.rcView.left, g.rcView.top, g.rcView.right, g.rcView.bottom);
    if (g.proj.meshTriangles == 0 && g.proj.cameraCount == 0) {
        drawText(mem, g.rcView.left + 14, g.rcView.top + 12,
                 L"Empty workbench — pick Photos…/Open Run… to load a project", g.fontUi, kDim);
    }
    drawText(mem, g.rcView.left + 10, g.rcView.bottom - 22, g.viewport.viewNote(), g.fontUi,
             RGB(110, 114, 124), g.viewW - 20);

    // --- status bar ---
    RECT status = g.rcStatus;
    HBRUSH statusBrush = CreateSolidBrush(kStrip);
    FillRect(mem, &status, statusBrush);
    DeleteObject(statusBrush);
    SelectObject(mem, border);
    MoveToEx(mem, 0, g.clientH - kStatusH, nullptr);
    LineTo(mem, g.clientW, g.clientH - kStatusH);
    drawText(mem, 10, g.clientH - kStatusH + 5, g.statusLeft, g.fontUi, kText, 300);
    drawText(mem, 320, g.clientH - kStatusH + 5, g.statusJob + L" · " + g.statusProgress,
             g.fontUi, kDim, 500);
    {
        SIZE size{};
        SelectObject(mem, g.fontUi);
        GetTextExtentPoint32W(mem, g.statusRight.c_str(), static_cast<int>(g.statusRight.size()),
                              &size);
        drawText(mem, g.clientW - size.cx - 12, g.clientH - kStatusH + 5, g.statusRight,
                 g.fontUi, kDim);
    }

    DeleteObject(border);
    DeleteObject(panel);
    GdiFlush(); // flush GDI ops on the DIB before anyone reads/blits the bits
}

bool capturePng(const std::filesystem::path& path)
{
    drawFrame(); // renders into the owned frame bitmap via g.frameDC
    GdiFlush();

    const std::size_t count = static_cast<std::size_t>(g.frameW) * g.frameH;
    std::vector<float> rgb(count * 3);
    const auto* px = static_cast<const std::uint32_t*>(g.frameBits);
    for (std::size_t i = 0; i < count; ++i) {
        rgb[i * 3 + 0] = static_cast<float>((px[i] & 0xFFu)) / 255.0f;
        rgb[i * 3 + 1] = static_cast<float>((px[i] >> 8 & 0xFFu)) / 255.0f;
        rgb[i * 3 + 2] = static_cast<float>((px[i] >> 16 & 0xFFu)) / 255.0f;
    }
    const std::vector<std::uint8_t> png = arcmesh::encodePngRgb(
        static_cast<std::uint32_t>(g.frameW), static_cast<std::uint32_t>(g.frameH), rgb.data(),
        arcmesh::PngTransfer::sRGB);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    return out.good();
}

bool pickFolder(std::filesystem::path& out)
{
    HRESULT hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    const bool didInit = SUCCEEDED(hr);
    IFileOpenDialog* dlg = nullptr;
    hr = CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_ALL, IID_PPV_ARGS(&dlg));
    if (FAILED(hr)) {
        if (didInit) {
            CoUninitialize();
        }
        return false;
    }
    DWORD options = 0;
    dlg->GetOptions(&options);
    dlg->SetOptions(options | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM);
    bool ok = false;
    if (SUCCEEDED(dlg->Show(g.hwnd))) {
        IShellItem* item = nullptr;
        if (SUCCEEDED(dlg->GetResult(&item))) {
            PWSTR path = nullptr;
            if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path))) {
                out = path;
                ok = true;
                CoTaskMemFree(path);
            }
            item->Release();
        }
    }
    dlg->Release();
    if (didInit) {
        CoUninitialize();
    }
    return ok;
}

// The supported CLI links the oneAPI runtime; make sure the owned worker can
// load it by prepending the pinned toolkit's bin dir to this process's PATH
// (inherited by the child). Process-local only.
void ensureCliRuntimeOnPath()
{
    const std::filesystem::path oneApiBin =
        L"C:/Program Files (x86)/Intel/oneAPI/2026.1/bin";
    if (!std::filesystem::exists(oneApiBin / "sycl9.dll")) {
        return;
    }
    wchar_t current[32767];
    const DWORD len = GetEnvironmentVariableW(L"PATH", current, 32767);
    std::wstring path = len ? std::wstring(current, len) : L"";
    if (path.find(oneApiBin.wstring()) != std::wstring::npos) {
        return;
    }
    SetEnvironmentVariableW(L"PATH", (oneApiBin.wstring() + L";" + path).c_str());
}

std::filesystem::path findCli(const std::wstring& overridePath)
{
    ensureCliRuntimeOnPath();
    if (!overridePath.empty()) {
        return overridePath;
    }
    wchar_t exePath[MAX_PATH];
    GetModuleFileNameW(nullptr, exePath, MAX_PATH);
    std::filesystem::path nextToExe = std::filesystem::path(exePath).parent_path() / "arcmesh.exe";
    if (std::filesystem::exists(nextToExe)) {
        return nextToExe;
    }
    const std::filesystem::path repoCli =
        L"E:/AI/ARCMesh/build/windows-relwithdebinfo/arcmesh.exe";
    if (std::filesystem::exists(repoCli)) {
        return repoCli;
    }
    return nextToExe;
}

std::filesystem::path ensureRunDir()
{
    if (!g.proj.runDir.empty()) {
        return g.proj.runDir;
    }
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    wchar_t stamp[32];
    std::tm tm{};
    localtime_s(&tm, &t);
    swprintf(stamp, 32, L"wb-%04d%02d%02d-%02d%02d%02d", tm.tm_year + 1900, tm.tm_mon + 1,
             tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
    std::filesystem::path dir = g.defaultRunRoot / stamp;
    std::filesystem::create_directories(dir);
    g.proj.runDir = dir;
    return dir;
}

// Reads asset view/bake metrics from a run dir. Missing records are reset to
// unknown first, so a previous run's coverage can never masquerade as this one's.
void readSceneMetrics(const std::filesystem::path& runDir, ProjectState& state)
{
    state.viewCount = 0;
    state.bakeViews = -1;
    state.triCoverage = -1.0;
    state.triObservedTexels = -1;
    state.triTexels = -1;
    bool ok = false;
    const std::string modelText = readTextFile(runDir / "model.json", ok);
    if (ok) {
        state.viewCount = static_cast<std::size_t>(
            jsonNumberField(modelText, "model_images", 0.0));
    }
    const std::string texText = readTextFile(runDir / "texture.json", ok);
    if (ok) {
        // Bake view count and requested-surface coverage come from the metrics
        // block: triangle_coverage_fraction = observed triangle texels / triangle
        // texels (NOT the whole-atlas denominator).
        const std::size_t vpos = texText.find("\"views\":{");
        if (vpos != std::string::npos) {
            state.bakeViews = static_cast<long long>(
                jsonNumberField(texText.substr(vpos), "count", -1.0));
        }
        const std::size_t mpos = texText.find("\"metrics\":{");
        if (mpos != std::string::npos) {
            const std::string metrics = texText.substr(mpos);
            state.triCoverage = jsonNumberField(metrics, "triangle_coverage_fraction", -1.0);
            state.triObservedTexels =
                static_cast<long long>(jsonNumberField(metrics, "observed_texels", -1.0));
            state.triTexels =
                static_cast<long long>(jsonNumberField(metrics, "triangle_texels", -1.0));
        }
    }
}

void updateSceneStatus()
{
    g.statusRight = std::to_wstring(g.proj.photoCount) + L" photos · " +
                    std::to_wstring(g.proj.viewCount) + L" views · " +
                    std::to_wstring(g.viewport.displayedTriangles) + L"/" +
                    std::to_wstring(g.viewport.sourceTriangles) + L" tris · " +
                    std::to_wstring(g.proj.cameraCount) + L" cams";
}

void refreshSceneFromRun()
{
    std::wstring error;
    if (!g.proj.runDir.empty()) {
        readManifest(g.proj.runDir, g.proj);
        readExportFacts(g.proj.runDir, g.proj);
        readSceneMetrics(g.proj.runDir, g.proj);
        const std::filesystem::path meshPath = g.proj.runDir / "mesh.ply";
        const std::filesystem::path glbPath = g.proj.runDir / "model.glb";
        // Prefer the published GLB so the preview shows the actual exported
        // texture; fall back to the measured PLY (flat shading) when the GLB
        // is absent or cannot be previewed. A GLB failure is reported, never
        // silently presented as textured.
        bool sceneLoaded = false;
        if (std::filesystem::exists(glbPath)) {
            if (g.viewport.loadGlb(glbPath, error)) {
                sceneLoaded = true;
            } else {
                g.statusLeft = L"GLB preview unavailable (" + error +
                               L"); showing mesh.ply flat shading";
            }
        }
        if (!sceneLoaded && std::filesystem::exists(meshPath)) {
            if (g.viewport.loadMesh(meshPath, error)) {
                sceneLoaded = true;
            } else if (g.statusLeft.empty() ||
                       g.statusLeft.find(L"GLB preview unavailable") == std::wstring::npos) {
                g.statusLeft = L"mesh read failed: " + error;
            }
        }
        if (sceneLoaded) {
            g.proj.meshTriangles = g.viewport.sourceTriangles;
        }
        if (!g.proj.modelDir.empty()) {
            std::wstring camError;
            if (g.viewport.loadCameras(g.proj.modelDir, camError)) {
                // camera count tracked via scene note
            }
        }
    }
    // Scene statistics for the status bar.
    updateSceneStatus();
    InvalidateRect(g.hwnd, nullptr, FALSE);
}

void reloadProjectViews()
{
    std::wstring error;
    g.proj.photoCount = 0;
    if (!g.proj.imagesDir.empty()) {
        g.proj.photoCount = countPhotos(g.proj.imagesDir, g.proj.photoError);
    }
    g.proj.cameraCount = 0;
    if (!g.proj.modelDir.empty()) {
        std::wstring camError;
        if (g.viewport.loadCameras(g.proj.modelDir, camError)) {
            // count cameras by reloading the model quietly
            try {
                const arcmesh::ColmapModel model =
                    arcmesh::loadColmapTextModel(g.proj.modelDir);
                g.proj.cameraCount = model.images.size();
            } catch (...) {
            }
        } else {
            g.statusLeft = L"camera load failed: " + camError;
        }
    }
    refreshSceneFromRun();
}

// Readiness is advisory and bound to the selected model/images. Any accepted
// input change clears it; a stale report is never shown as current advice.
void clearReadiness()
{
    g.proj.readiness = ProjectState::ReadinessState{};
}

void appendLog(const std::wstring& line)
{
    g.logLines.push_back(line);
    if (g.logLines.size() > 400) {
        g.logLines.erase(g.logLines.begin(), g.logLines.begin() + 100);
    }
    // Stage progress comes from the pipeline's own JSONL records.
    const std::string utf8 = toUtf8(line);
    const std::wstring stage = jsonStringField(utf8, "stage");
    if (!stage.empty() && utf8.find("\"status\":\"succeeded\"") != std::string::npos) {
        g.statusProgress = L"last stage: " + stage + L" · ETA: unknown";
    } else if (!stage.empty()) {
        g.statusProgress = L"stage: " + stage + L" · ETA: unknown";
    }
    InvalidateRect(g.hwnd, nullptr, FALSE);
}

bool runJob(const std::wstring& label, const std::vector<std::wstring>& args,
            const std::filesystem::path& logPath,
            const std::filesystem::path& launcherOverride = {})
{
    if (g.job.running()) {
        g.statusLeft = L"a job is already running (duplicate refused)";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return false;
    }
    if (!g.cliUsable && launcherOverride.empty()) {
        // The capability probe failed or stalled: refuse the job honestly
        // instead of launching against an unknown backend.
        g.statusLeft = L"CLI unusable (probe failed or stalled); job refused";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return false;
    }
    const std::filesystem::path launcher =
        launcherOverride.empty() ? g.cliExe : launcherOverride;
    if (!g.job.start(g.hwnd, launcher, args, logPath, label)) {
        g.statusLeft = L"failed to start worker for " + g.cliExe.wstring();
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return false;
    }
    g.statusLeft = L"Running: " + label;
    g.statusJob = label;
    g.lastJobArgs = args;
    g.statusProgress = L"starting… · ETA: unknown";
    layout(); // refresh button enabled states
    InvalidateRect(g.hwnd, nullptr, FALSE);
    return true;
}

// Defined with the other handoff helpers below (before onAlign).
void openRunDir(const std::filesystem::path& dir);
void noteInputsChanged();

void onPhotos()
{
    std::filesystem::path dir;
    if (!pickFolder(dir)) {
        return;
    }
    g.proj.imagesDir = dir;
    g.proj.projectName = dir.filename().wstring();
    if (g.proj.projectName.empty()) {
        g.proj.projectName = dir.wstring();
    }
    g.proj.photoCount = countPhotos(dir, g.proj.photoError);
    // Development fixtures keep the COLMAP model next to the images.
    const std::filesystem::path siblingModel = dir / "model";
    if (std::filesystem::is_directory(siblingModel)) {
        g.proj.modelDir = siblingModel;
    }
    clearReadiness(); // advisory is bound to the previous model/images
    g.statusLeft = g.proj.photoError.empty()
                       ? L"Loaded " + std::to_wstring(g.proj.photoCount) + L" photos"
                       : L"photo folder: " + g.proj.photoError;
    noteInputsChanged(); // accepted Photos action may invalidate a monitored handoff
    reloadProjectViews();
}

void onModel()
{
    std::filesystem::path dir;
    if (!pickFolder(dir)) {
        return;
    }
    g.proj.modelDir = dir;
    g.statusLeft = L"Model: " + dir.wstring();
    clearReadiness(); // advisory is bound to the previous model/images
    noteInputsChanged(); // accepted Model action may invalidate a monitored handoff
    reloadProjectViews();
}

void onOpenRun()
{
    std::filesystem::path dir;
    if (!pickFolder(dir)) {
        return;
    }
    openRunDir(dir);
}

// Probes the configured CLI's reconstruct usage once: `arcmesh reconstruct`
// with missing args exits 1 and prints the reconstruct-specific flag list (the
// global --help omits flags such as --geometry-only on both known builds, so it
// is NOT a valid capability source). Every read is bounded by the deadline,
// output is capped, and the expected exit status (1) with "reconstruct" in the
// output is required; a stalled or wrong-status probe marks the CLI unusable so
// jobs are refused instead of hanging. Returns probe wall time in ms, or -1.
// probeArgs selects what is appended after the exe (default: bare `reconstruct`,
// whose missing-args usage exits 1 and lists the reconstruct flags). One deadline
// is checked on EVERY loop iteration and before EVERY ReadFile; only bytes
// confirmed by PeekNamedPipe are ever read (a blocking ReadFile after parent
// exit on an inherited pipe is impossible); output is capped and overflow fails
// closed; only this probe's own child is ever terminated; handles are always
// closed. Returns wall ms, or -1 when stalled/overflowed.
double probeCliCapabilities(const std::wstring& probeArgs = L"reconstruct")
{
    g.cliProbed = false;
    g.cliUsable = false;
    g.cliHasExportPolicy = g.cliHasGeometryOnly = g.cliHasDevice = false;
    g.cliHasAdoptGeometry = false;
    g.cliHasPhotos = false;
    g.probeOverflow = false;
    const auto t0 = std::chrono::steady_clock::now();
    const auto deadline = t0 + std::chrono::milliseconds(g.probeDeadlineMs);
    constexpr std::size_t kMaxProbeOutput = 256 * 1024;
    auto pastDeadline = [&] {
        return std::chrono::steady_clock::now() >= deadline;
    };
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE read = nullptr, write = nullptr;
    if (!CreatePipe(&read, &write, &sa, 0)) {
        return -1.0;
    }
    SetHandleInformation(read, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = write;
    si.hStdError = write;
    std::wstring cmd = L"\"" + g.cliExe.wstring() + L"\" " + probeArgs;
    std::vector<wchar_t> buf(cmd.begin(), cmd.end());
    buf.push_back(L'\0');
    PROCESS_INFORMATION pi{};
    if (!CreateProcessW(nullptr, buf.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                        nullptr, nullptr, &si, &pi)) {
        CloseHandle(read);
        CloseHandle(write);
        return -1.0;
    }
    CloseHandle(write); // parent keeps only the read end
    std::string out;
    char chunk[4096];
    DWORD got = 0;
    bool stalled = false;
    for (;;) {
        if (pastDeadline()) { // checked every iteration
            stalled = true;
            break;
        }
        DWORD avail = 0;
        if (!PeekNamedPipe(read, nullptr, 0, nullptr, &avail, nullptr)) {
            break; // pipe broken: writer side fully closed
        }
        if (avail == 0) {
            if (WaitForSingleObject(pi.hProcess, 50) == WAIT_OBJECT_0) {
                // Drain only PeekNamedPipe-confirmed bytes, deadline- and
                // cap-checked before each read (an inherited grandchild writer
                // keeps the pipe open after our child exits: no blocking read).
                for (;;) {
                    if (pastDeadline()) {
                        stalled = true;
                        break;
                    }
                    DWORD left = 0;
                    if (!PeekNamedPipe(read, nullptr, 0, nullptr, &left, nullptr) || left == 0) {
                        break;
                    }
                    if (out.size() >= kMaxProbeOutput) {
                        g.probeOverflow = true;
                        break;
                    }
                    const DWORD toRead = std::min({left, static_cast<DWORD>(sizeof(chunk)),
                                                   static_cast<DWORD>(kMaxProbeOutput - out.size())});
                    if (!ReadFile(read, chunk, toRead, &got, nullptr) || got == 0) {
                        break;
                    }
                    out.append(chunk, got);
                }
                break;
            }
            continue;
        }
        // Read only what PeekNamedPipe confirmed, and only before the deadline.
        if (pastDeadline()) {
            stalled = true;
            break;
        }
        if (out.size() >= kMaxProbeOutput) {
            g.probeOverflow = true; // fail closed on output overflow
            break;
        }
        const DWORD toRead = std::min({avail, static_cast<DWORD>(sizeof(chunk)),
                                       static_cast<DWORD>(kMaxProbeOutput - out.size())});
        if (!ReadFile(read, chunk, toRead, &got, nullptr) || got == 0) {
            break;
        }
        out.append(chunk, got);
    }
    if (stalled || g.probeOverflow) {
        TerminateProcess(pi.hProcess, 1); // only this probe's own child process
    }
    WaitForSingleObject(pi.hProcess, 5000);
    DWORD exitCode = 0;
    GetExitCodeProcess(pi.hProcess, &exitCode);
    g.lastProbeExitCode = exitCode;
    g.lastProbeOutputBytes = out.size();
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    CloseHandle(read);
    const auto t1 = std::chrono::steady_clock::now();
    if (stalled || g.probeOverflow) {
        return -1.0; // probe did not complete cleanly
    }
    g.cliProbed = true;
    const std::wstring usage = toWide(out);
    g.lastProbeOutput = usage.substr(0, 600);
    // Expected status for the missing-args probe: exit 1 with the reconstruct
    // usage text. Anything else is not a usable backend.
    g.cliUsable = exitCode == 1 && usage.find(L"--model") != std::wstring::npos;
    g.cliHasExportPolicy = usage.find(L"--export-policy") != std::wstring::npos;
    g.cliHasGeometryOnly = usage.find(L"--geometry-only") != std::wstring::npos;
    g.cliHasDevice = usage.find(L"--device") != std::wstring::npos;
    g.cliHasAdoptGeometry = usage.find(L"--adopt-geometry") != std::wstring::npos;
    // Photos capability: only on the reconstruct probe path (the fixture probes
    // pass other args and are unaffected). A backend with the photos workflow
    // answers bare `photos` with exit 1 and its "--images ... --output ..."
    // requirement; a backend without the command prints only the generic
    // invalid-arguments line. The photos verdict is ORTHOGONAL: it never marks
    // the reconstruct CLI unusable, and the reconstruct probe's own receipt
    // (exit code/output/flags) is restored exactly afterwards.
    if (probeArgs == L"reconstruct" && g.cliUsable) {
        const bool savedUsable = g.cliUsable;
        const bool savedExport = g.cliHasExportPolicy;
        const bool savedGeom = g.cliHasGeometryOnly;
        const bool savedDevice = g.cliHasDevice;
        const bool savedAdopt = g.cliHasAdoptGeometry;
        const unsigned long savedExit = g.lastProbeExitCode;
        const std::size_t savedBytes = g.lastProbeOutputBytes;
        const std::wstring savedOutput = g.lastProbeOutput;
        const bool savedOverflow = g.probeOverflow;
        probeCliCapabilities(L"photos"); // bounded, same deadline/cap machinery
        g.cliHasPhotos =
            g.lastProbeExitCode == 1 && g.lastProbeOutput.find(L"--images") != std::wstring::npos &&
            g.lastProbeOutput.find(L"--output") != std::wstring::npos;
        g.lastPhotosProbeOutput = g.lastProbeOutput;
        g.cliUsable = savedUsable;
        g.cliHasExportPolicy = savedExport;
        g.cliHasGeometryOnly = savedGeom;
        g.cliHasDevice = savedDevice;
        g.cliHasAdoptGeometry = savedAdopt;
        g.lastProbeExitCode = savedExit;
        g.lastProbeOutputBytes = savedBytes;
        g.lastProbeOutput = savedOutput;
        g.probeOverflow = savedOverflow;
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
            .count();
    }
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::vector<std::wstring> reconstructArgs(const std::wstring& policy, bool resume,
                                           bool geometryOnly)
{
    const std::filesystem::path runDir = ensureRunDir();
    // CPU only (--device cpu, no GPU activation). --export-policy is passed only
    // when the probed backend accepts it; otherwise the CLI default (preserve)
    // applies and Make watertight stays disabled.
    std::vector<std::wstring> args = {L"reconstruct", L"--model", g.proj.modelDir.wstring(),
                                       L"--images", g.proj.imagesDir.wstring(), L"--run",
                                       runDir.wstring()};
    // CPU only, always explicit on the compatible path: no GPU activation.
    args.push_back(L"--device");
    args.push_back(L"cpu");
    if (!g.optViews.empty()) {
        args.push_back(L"--views");
        args.push_back(g.optViews);
    }
    args.push_back(L"--planes");
    args.push_back(g.optPlanes);
    args.push_back(L"--patch");
    args.push_back(L"2");
    args.push_back(L"--sources-per-view");
    args.push_back(L"2");
    args.push_back(L"--budget-seconds");
    args.push_back(L"240");
    if (g.cliHasExportPolicy) {
        args.push_back(L"--export-policy");
        args.push_back(policy);
    }
    args.push_back(L"--json");
    if (resume) {
        args.push_back(L"--resume");
    }
    if (geometryOnly && g.cliHasGeometryOnly) {
        args.push_back(L"--geometry-only");
    }
    return args;
}


// A fresh, unique adopt destination as a SIBLING of the producer run (never inside
// the source: the CLI rejects overlap). The CLI claims it exclusively at launch.
std::filesystem::path freshAdoptDestination(const std::wstring& label)
{
    const std::filesystem::path base = g.proj.runDir.empty() ? g.defaultRunRoot : g.proj.runDir;
    for (unsigned i = 1;; ++i) {
        const std::filesystem::path cand =
            base.parent_path() /
            (base.filename().wstring() + L"-cpu-" + label + L"-" + std::to_wstring(i));
        std::error_code ec;
        if (!std::filesystem::exists(cand, ec) && !ec) {
            return cand;
        }
    }
}

// CPU-only adopt handoff from the verified monitored producer: explicit --device cpu,
// immutable source run + typed baseline, fresh destination (claimed exclusively by
// the CLI), the producer's default view set (no --views), an explicit atlas density,
// and NO --resume (adopt mode is one-shot and rejects it). No CPU remesh fallback.
std::vector<std::wstring> reconstructAdoptArgs(const std::wstring& policy,
                                                const std::filesystem::path& destRun)
{
    std::vector<std::wstring> args = {L"reconstruct", L"--model", g.proj.modelDir.wstring(),
                                      L"--images", g.proj.imagesDir.wstring(), L"--run",
                                      destRun.wstring(), L"--device", L"cpu", L"--texels-per-unit",
                                      std::to_wstring(g.optTexelsPerUnit), L"--adopt-geometry",
                                      g.proj.geometryHandoff.sourceRun.wstring(), L"--adopt-baseline",
                                      g.proj.geometryHandoff.baseline.wstring(), L"--export-policy",
                                      policy, L"--json"};
    // The producer's exact view selection, so the adopt preflight digest matches.
    if (!g.proj.geometryHandoff.viewsArg.empty()) {
        args.push_back(L"--views");
        args.push_back(g.proj.geometryHandoff.viewsArg);
    }
    // Live dev driver only: propagate the documented internal adopt budget to the CLI.
    if (g.optAdoptBudgetSeconds > 0) {
        args.push_back(L"--budget-seconds");
        args.push_back(std::to_wstring(g.optAdoptBudgetSeconds));
    }
    return args;
}

// Verifies the monitored producer run against the exact pinned model/images/run/job
// and its artifacts/baseline before a handoff is declared. Any mismatch (timeout,
// invalid receipt, incompatible worker, CPU restoration, model/photo change, missing
// or mutated evidence) returns an INVALID handoff with the reason.
ProjectState::GeometryHandoff verifyGeometryProducer(const std::filesystem::path& runDir,
                                                      const std::filesystem::path& pinnedImages,
                                                      const std::filesystem::path& pinnedModel,
                                                      const std::filesystem::path& jobRoot,
                                                      const App::MonitorOutcome& m,
                                                      const std::string& workerShaPin)
{
    ProjectState::GeometryHandoff h;
    h.sourceRun = runDir;
    h.baseline = runDir / "baseline.json";
    const auto fail = [&h](const std::wstring& why) {
        h.valid = false;
        h.state = ProjectState::GeometryHandoff::State::Invalid;
        h.invalidReason = why;
        return h;
    };
    std::error_code ec;
    if (!g.cliHasAdoptGeometry) {
        h.state = ProjectState::GeometryHandoff::State::Unsupported;
        h.invalidReason = L"worker lacks --adopt-geometry (incompatible worker; no handoff)";
        return h;
    }
    if (pinnedImages != g.proj.imagesDir) {
        return fail(L"pinned images changed since launch (model/photo change)");
    }
    if (pinnedModel != g.proj.modelDir) {
        return fail(L"pinned model changed since launch (model/photo change)");
    }
    if (g.proj.runDir != runDir) {
        return fail(L"run dir changed since launch");
    }
    if (m.summaryPath.find(jobRoot.wstring()) != 0) {
        return fail(L"receipt not bound to this job's own root");
    }
    if (workerShaPin != sha256File(g.cliExe)) {
        return fail(L"worker binary changed since launch");
    }
    if (!std::filesystem::is_regular_file(runDir / "mesh.ply", ec) || ec) {
        return fail(L"producer mesh.ply missing");
    }
    if (!std::filesystem::is_regular_file(h.baseline, ec) || ec) {
        return fail(L"producer baseline.json missing (monitored job did not freeze)");
    }
    // The producer run's own model.json pins the exact model/images paths and the
    // selected view ids; both must match the current project (model/photo change).
    bool ok = false;
    const std::string modelJsonText = readTextFile(runDir / "model.json", ok);
    JsonValue modelDoc;
    if (!ok || !parseObject(modelJsonText, modelDoc)) {
        return fail(L"producer model.json malformed");
    }
    if (stringMember(modelDoc, "model") != g.proj.modelDir.generic_string() ||
        stringMember(modelDoc, "images") != g.proj.imagesDir.generic_string()) {
        return fail(L"producer model.json paths differ from the current model/images "
                    L"(model/photo change)");
    }
    {
        const JsonValue* views = modelDoc.member("views");
        if (views != nullptr && views->kind == JsonValue::Kind::array) {
            std::wstring ids;
            for (const JsonValue& v : views->items) {
                const JsonValue* idv = v.member("id");
                if (idv != nullptr && idv->kind == JsonValue::Kind::number) {
                    if (!ids.empty()) {
                        ids += L',';
                    }
                    ids += std::to_wstring(static_cast<std::uint64_t>(idv->number));
                }
            }
            h.viewsArg = ids;
        }
    }
    const std::string bt = readTextFile(h.baseline, ok);
    JsonValue bdoc;
    if (!ok || !parseObject(bt, bdoc)) {
        return fail(L"producer baseline malformed");
    }
    if (stringMember(bdoc, "kind") != "arcmesh_geometry_baseline") {
        return fail(L"producer baseline is not an arcmesh_geometry_baseline");
    }
    const JsonValue* mesh = bdoc.member("mesh");
    const std::string meshSha = mesh != nullptr ? stringMember(*mesh, "sha256") : std::string();
    if (!isSha256Text(meshSha) || meshSha != sha256File(runDir / "mesh.ply")) {
        return fail(L"producer mesh hash does not match the baseline");
    }
    const std::string mt = readTextFile(runDir / "manifest.json", ok);
    JsonValue mdoc;
    if (!ok || !parseObject(mt, mdoc)) {
        return fail(L"producer manifest malformed");
    }
    bool runOk = false;
    const JsonValue* runBlock = mdoc.member("run");
    const bool runOkBool = runBlock != nullptr && boolMember(*runBlock, "ok", runOk);
    if (!runOkBool || !runOk) {
        return fail(L"producer run has no completed run marker (run.ok != true)");
    }
    const JsonValue* stages = mdoc.member("stages");
    bool extractOk = false, auditOk = false;
    if (stages != nullptr && stages->kind == JsonValue::Kind::array) {
        for (const JsonValue& rec : stages->items) {
            const std::string name = rec.member("name") ? stringMember(rec, "name") : std::string();
            const std::string status =
                rec.member("status") ? stringMember(rec, "status") : std::string();
            if (name == "extract" && (status == "succeeded" || status == "skipped")) {
                extractOk = true;
            }
            if (name == "audit" && (status == "succeeded" || status == "skipped")) {
                auditOk = true;
            }
        }
    }
    if (!extractOk || !auditOk) {
        return fail(L"producer extract/audit not completed in the manifest");
    }
    h.valid = true;
    h.state = ProjectState::GeometryHandoff::State::Valid;
    h.meshSha256 = meshSha;
    return h;
}

// Case- and slash-insensitive path equality for provenance pins (JSON records use
// forward slashes; Windows paths may differ in case).
bool pathEqualInsensitive(const std::string& a, const std::filesystem::path& b)
{
    std::string na = a, nb = toUtf8(b.wstring());
    for (char& ch : na)
        ch = (ch == '/') ? '\\' : char(std::tolower(static_cast<unsigned char>(ch)));
    for (char& ch : nb)
        ch = (ch == '/') ? '\\' : char(std::tolower(static_cast<unsigned char>(ch)));
    return na == nb;
}

// ---------------------------------------------------------------------------
// Primary photos journey (`arcmesh photos`, photos-v6 CPU policy)
// ---------------------------------------------------------------------------
// The workbench delegates the whole unordered-photos -> textured-object build
// to the tested CLI command and only publishes its result after strict checks:
// the WHOLE photos.json must parse as a typed object with the v6 contract
// (schema 1, policy photos-v6, publication surface-quality-v1, device cpu, no
// truth/reference calibration), paths.model/run must be exactly this output's
// model/run, surface_quality must have passed, the artifact hashes must match
// the bytes on disk, the run's export.json/GLB pair must verify as a Preserve
// publication, and the COLMAP model must hold exactly the registered views.
// Any refusal is recorded with its named stage and measured reason and leaves
// any previously published run/export untouched.

struct PhotosEvaluation {
    ProjectState::PhotosBuildState state;
};

[[nodiscard]] PhotosEvaluation evaluatePhotosOutput(const std::filesystem::path& outputRoot,
                                                    const std::filesystem::path& pinnedImages,
                                                    int exitCode, bool cancelled,
                                                    bool reopenMode)
{
    PhotosEvaluation ev;
    auto& st = ev.state;
    st.outputDir = outputRoot;
    st.imagesDir = pinnedImages;
    const auto refuse = [&](const std::wstring& stage, const std::wstring& reason) {
        st.known = true;
        st.published = false;
        st.failedStage = stage;
        st.reason = reason;
        st.runDir.clear();
        st.glbSha256.clear();
        return ev;
    };

    if (cancelled) {
        return refuse(L"cancelled",
                      L"photos build was cancelled; the owned worker was stopped and "
                      L"nothing was published");
    }

    bool readOk = false;
    const std::string text = readTextFile(outputRoot / "photos.json", readOk);
    JsonValue doc;
    if (!readOk || !parseObject(text, doc)) {
        std::wstring why = L"arcmesh photos produced no valid photos.json report";
        if (!reopenMode && exitCode >= 0) {
            why += L" (worker exit " + std::to_wstring(exitCode) + L")";
        }
        return refuse(L"photos", why + L"; nothing was published");
    }

    double schema = 0.0;
    bool okFlag = false;
    bool truthUsed = true;
    bool refUsed = true;
    const std::string policy = stringMember(doc, "policy");
    const std::string command = stringMember(doc, "command");
    const bool typedContract =
        numberMember(doc, "schema_version", schema) && schema == 1.0 && command == "photos" &&
        stringMember(doc, "publication_policy") == "surface-quality-v1" &&
        boolMember(doc, "ok", okFlag) && stringMember(doc, "device") == "cpu" &&
        boolMember(doc, "truth_used", truthUsed) && !truthUsed &&
        boolMember(doc, "reference_calibration_used", refUsed) && !refUsed && !policy.empty();
    st.policy = toWide(policy);
    const std::string jsonImages = stringMember(doc, "images");
    if (st.imagesDir.empty() && !jsonImages.empty()) {
        st.imagesDir = std::filesystem::path(toWide(jsonImages));
    }
    if (!typedContract) {
        return refuse(L"photos",
                      L"photos.json failed the workbench contract checks "
                      L"(schema/policy/publication policy/device/provenance)");
    }
    if (!pinnedImages.empty() && !jsonImages.empty() &&
        !pathEqualInsensitive(jsonImages, pinnedImages)) {
        return refuse(L"photos",
                      L"photos.json input folder does not match the pinned photos folder");
    }

    const JsonValue* paths = doc.member("paths");
    const std::string modelPath = paths != nullptr ? stringMember(*paths, "model") : std::string();
    const std::string runPath = paths != nullptr ? stringMember(*paths, "run") : std::string();
    const std::filesystem::path expectedModel = outputRoot / "model";
    const std::filesystem::path expectedRun = outputRoot / "run";
    if (!pathEqualInsensitive(modelPath, expectedModel) ||
        !pathEqualInsensitive(runPath, expectedRun)) {
        return refuse(L"photos",
                      L"photos.json paths do not match this output directory "
                      L"(model/run provenance)");
    }

    if (!okFlag) {
        std::wstring stage = toWide(stringMember(doc, "failed_stage"));
        std::wstring reason = toWide(stringMember(doc, "reason"));
        if (stage.empty()) {
            stage = L"photos";
        }
        if (reason.empty()) {
            reason = L"photos workflow refused (no measured reason recorded)";
        }
        return refuse(stage, reason);
    }

    // A success report is publishable only through every remaining gate.
    if (!reopenMode && exitCode != 0) {
        return refuse(L"photos",
                      L"photos.json reports success but the worker exit was " +
                          std::to_wstring(exitCode) + L"; not published");
    }
    if (policy != "photos-v6") {
        return refuse(L"photos",
                      L"unexpected photos policy '" + toWide(policy) +
                          L"'; the workbench publishes only the qualified photos-v6 "
                          L"default (experimental policies stay CLI-only)");
    }
    const JsonValue* surface = doc.member("surface_quality");
    bool surfacePassed = false;
    if (surface == nullptr || surface->kind != JsonValue::Kind::object ||
        !boolMember(*surface, "passed", surfacePassed) || !surfacePassed) {
        return refuse(L"surface-quality",
                      L"photos.json has no passed surface_quality verdict; not published");
    }
    const JsonValue* align = doc.member("align");
    double usedViews = 0.0, registeredViews = 0.0;
    if (align == nullptr || align->kind != JsonValue::Kind::object ||
        !numberMember(*align, "used", usedViews) || !numberMember(*align, "registered", registeredViews) ||
        usedViews <= 0.0 || registeredViews != usedViews) {
        return refuse(L"align",
                      L"photos.json does not prove every view registered; not published");
    }

    // Artifact hashes recorded by the CLI must match the bytes on disk.
    const JsonValue* artifacts = doc.member("artifacts");
    const auto artifactOk = [&](const char* name, const std::filesystem::path& file) -> bool {
        if (artifacts == nullptr || artifacts->kind != JsonValue::Kind::object) {
            return false;
        }
        const JsonValue* a = artifacts->member(name);
        if (a == nullptr || a->kind != JsonValue::Kind::object) {
            return false;
        }
        bool exists = false;
        double bytes = -1.0;
        if (!boolMember(*a, "exists", exists) || !exists ||
            !numberMember(*a, "bytes", bytes) || bytes < 0.0) {
            return false;
        }
        const std::string sha = stringMember(*a, "sha256");
        if (!isSha256Text(sha)) {
            return false;
        }
        std::error_code ec;
        if (!std::filesystem::is_regular_file(file, ec) || ec ||
            static_cast<double>(std::filesystem::file_size(file, ec)) != bytes || ec) {
            return false;
        }
        return sha256File(file) == sha;
    };
    if (!artifactOk("model.glb", expectedRun / "model.glb") ||
        !artifactOk("mesh.ply", expectedRun / "mesh.ply")) {
        return refuse(L"publication",
                      L"published artifact hashes in photos.json do not match the "
                      L"bytes on disk; not published");
    }

    // The run's own export pair is the publication authority (typed + hashed).
    ProjectState probe;
    probe.runDir = expectedRun;
    readExportFacts(expectedRun, probe);
    if (!probe.exportState.hasVerified || !probe.exportState.glbOnDiskMatchesVerified ||
        probe.exportState.invalidated || probe.exportState.verifiedPolicy != L"preserve") {
        return refuse(L"publication",
                      L"run/export.json has no verified Preserve GLB pair; not published");
    }

    // The model must hold exactly the views alignment reported.
    try {
        const arcmesh::ColmapModel model = arcmesh::loadColmapTextModel(expectedModel);
        if (static_cast<double>(model.images.size()) != registeredViews) {
            return refuse(L"publication",
                          L"model camera count does not match the registered views "
                          L"in photos.json; not published");
        }
    } catch (const std::exception& e) {
        return refuse(L"publication",
                      L"model/ is not a readable COLMAP text model (" + toWide(e.what()) +
                          L"); not published");
    }

    st.known = true;
    st.published = true;
    st.failedStage.clear();
    st.reason = L"published textured object (Preserve gaps, unitless scale)";
    st.runDir = expectedRun;
    st.glbSha256 = probe.exportState.verifiedGlbSha256;
    return ev;
}

// True when `child` is `parent` or nested inside it (weakly-canonical, so a
// not-yet-created output path compares correctly against existing inputs).
[[nodiscard]] bool pathInsideOrEqual(const std::filesystem::path& parent,
                                     const std::filesystem::path& child)
{
    std::error_code ec;
    const std::filesystem::path p = std::filesystem::weakly_canonical(parent, ec);
    ec.clear();
    const std::filesystem::path c = std::filesystem::weakly_canonical(child, ec);
    auto pi = p.begin();
    auto ci = c.begin();
    for (; pi != p.end(); ++pi, ++ci) {
        if (ci == c.end()) {
            return false;
        }
        std::wstring a = pi->wstring(), b = ci->wstring();
        const auto lowerAscii = [](std::wstring& s) {
            for (wchar_t& ch : s) {
                if (ch >= L'A' && ch <= L'Z') {
                    ch = static_cast<wchar_t>(ch - L'A' + L'a');
                }
            }
        };
        lowerAscii(a);
        lowerAscii(b);
        if (a != b) {
            return false;
        }
    }
    return true;
}

// Starts the primary photos journey against preflight checks. The output must
// be a FRESH directory (the CLI refuses to mix attempts): any preflight refusal
// sets an honest status and launches nothing. Returns true only when the owned
// job actually started, with its output/images pinned for completion checks.
bool startPhotosBuild(const std::filesystem::path& images,
                      const std::filesystem::path& output)
{
    const auto refuse = [&](const std::wstring& why) {
        g.statusLeft = L"Photos build refused: " + why;
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return false;
    };
    if (g.job.running()) {
        return refuse(L"a job is already running (duplicate refused)");
    }
    if (!g.cliUsable) {
        return refuse(L"CLI unusable (probe failed or stalled)");
    }
    if (!g.cliHasPhotos) {
        return refuse(L"this CLI build has no `photos` command (capability probe)");
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(images, ec) || ec) {
        return refuse(L"photos folder is not a readable directory: " + images.wstring());
    }
    std::wstring photoError;
    if (countPhotos(images, photoError) == 0) {
        return refuse(L"no supported photos in folder: " + images.wstring());
    }
    if (output.empty() || output.filename().empty()) {
        return refuse(L"output directory has no usable name");
    }
    if (presenceOf(output) == PathPresence::present) {
        return refuse(L"output already exists (" + output.wstring() +
                      L"); choose a fresh directory so attempts never mix");
    }
    if (pathInsideOrEqual(images, output) || pathInsideOrEqual(output, images)) {
        return refuse(L"output must not be inside, or contain, the photos folder");
    }
    const std::filesystem::path parent = output.parent_path();
    if (parent.empty() || !std::filesystem::is_directory(parent, ec) || ec) {
        return refuse(L"output parent folder does not exist: " + parent.wstring());
    }

    g.proj.imagesDir = images;
    g.proj.projectName = images.filename().wstring();
    if (g.proj.projectName.empty()) {
        g.proj.projectName = images.wstring();
    }
    g.proj.photoCount = countPhotos(images, g.proj.photoError);
    noteInputsChanged(); // an accepted photos action may stale a monitored handoff
    const std::filesystem::path log = parent / (output.filename().wstring() + L".photos.log");
    // The tested workflow itself: unordered RGB directory -> photos-v6 CPU build
    // -> typed photos.json. No experimental flags, no device choice: the CLI
    // contract is the boundary and --device cpu is explicit.
    if (!runJob(L"photos-build",
                {L"photos", L"--images", images.wstring(), L"--output", output.wstring(),
                 L"--device", L"cpu", L"--json"},
                log)) {
        return false; // runJob already set the honest status
    }
    g.lastJobKind = L"photos-build";
    g.lastJobOutputDir = output;
    g.lastJobPhotosOutput = output;
    g.lastJobPhotosImages = images;
    g.lastJobAdoptDest.clear();
    return true;
}

void onPhotosBuild()
{
    if (g.proj.imagesDir.empty()) {
        onPhotos(); // ordinary picker; a cancel leaves the folder empty
        if (g.proj.imagesDir.empty()) {
            g.statusLeft = L"pick Photos… first";
            InvalidateRect(g.hwnd, nullptr, FALSE);
            return;
        }
    }
    std::filesystem::path parent;
    if (!pickFolder(parent)) {
        return; // cancelled: nothing launched, nothing created
    }
    // Suggest a fresh timestamped output inside the chosen parent; the handler
    // re-verifies freshness at launch, so a collision can only refuse, never mix.
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    wchar_t stamp[32];
    std::tm tm{};
    localtime_s(&tm, &t);
    swprintf(stamp, 32, L"arcmesh-photos-%04d%02d%02d-%02d%02d%02d", tm.tm_year + 1900,
             tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
    std::filesystem::path output = parent / stamp;
    for (unsigned suffix = 2; presenceOf(output) == PathPresence::present; ++suffix) {
        output = parent / (std::wstring(stamp) + L"-" + std::to_wstring(suffix));
    }
    startPhotosBuild(g.proj.imagesDir, output);
}

// Strict readiness report: whole-JSON parse, typed kind/schema/status/reason and
// an input identity that must match the currently selected model/images. A
// missing/malformed/stale report yields no advisory, never a guessed status.
struct ReadinessReport {
    bool valid = false;
    std::wstring status;
    std::wstring reason;
    std::wstring advice;
    std::wstring note;
};

[[nodiscard]] ReadinessReport readReadinessReport(const std::filesystem::path& runDir,
                                                  const ProjectState& state)
{
    ReadinessReport report;
    const std::filesystem::path path = runDir / "readiness.json";
    if (presenceOf(path) == PathPresence::absent) {
        report.note = L"no readiness report";
        return report;
    }
    bool ok = false;
    const std::string text = readTextFile(path, ok);
    JsonValue doc;
    if (!ok || !parseObject(text, doc)) {
        report.note = L"malformed readiness report";
        return report;
    }
    double schema = 0.0;
    if (!numberMember(doc, "schema_version", schema) || schema != 1.0 ||
        stringMember(doc, "kind") != "arcmesh_reconstruction_readiness") {
        report.note = L"not an arcmesh readiness report";
        return report;
    }
    const std::string status = stringMember(doc, "status");
    if (status != "proceed" && status != "warn" && status != "inconclusive") {
        report.note = L"invalid readiness status";
        return report;
    }
    const std::string reason = stringMember(doc, "reason");
    if (reason.empty()) {
        report.note = L"readiness report has no reason";
        return report;
    }
    const std::string model = stringMember(doc, "model");
    const std::string images = stringMember(doc, "images");
    if (model.empty() || images.empty()) {
        report.note = L"readiness report has no input identity";
        return report;
    }
    if (state.modelDir.empty() || state.imagesDir.empty()) {
        report.note = L"readiness report is not bound to selected inputs";
        return report;
    }
    if (!pathEqualInsensitive(model, state.modelDir) ||
        !pathEqualInsensitive(images, state.imagesDir)) {
        report.note = L"stale readiness report (model/photos changed)";
        return report;
    }
    report.valid = true;
    report.status = toWide(status);
    report.reason = toWide(reason);
    report.advice = toWide(stringMember(doc, "advice"));
    return report;
}

void applyReadinessReport(const ReadinessReport& report, ProjectState& state)
{
    state.readiness = ProjectState::ReadinessState{};
    if (report.valid) {
        state.readiness.known = true;
        state.readiness.status = report.status;
        state.readiness.reason = report.reason;
        state.readiness.advice = report.advice;
    } else {
        state.readiness.note = report.note;
    }
}

[[nodiscard]] std::wstring readinessSummary(const ProjectState::ReadinessState& state)
{
    if (state.known) {
        return L"Readiness: " + state.status +
               (state.reason.empty() ? L"" : L" - " + state.reason);
    }
    if (!state.note.empty()) {
        return L"Readiness unavailable - " + state.note;
    }
    return {};
}

[[nodiscard]] COLORREF readinessColor(const std::wstring& status)
{
    if (status == L"proceed") {
        return kOk;
    }
    if (status == L"warn") {
        return kWarn;
    }
    return kDim;
}

// A run dir is treated as a monitored GPU producer ONLY on actual evidence: a
// readable baseline.json typed arcmesh_geometry_baseline inside it. Anything else
// (all legacy CPU runs) keeps the normal writable CPU flow.
bool runLooksLikeMonitoredProducer(const std::filesystem::path& runDir)
{
    std::error_code ec;
    const std::filesystem::path b = runDir / "baseline.json";
    if (!std::filesystem::is_regular_file(b, ec) || ec) {
        return false;
    }
    bool ok = false;
    const std::string t = readTextFile(b, ok);
    JsonValue doc;
    return ok && parseObject(t, doc) && stringMember(doc, "kind") == "arcmesh_geometry_baseline";
}

// Opens a run dir. A known producer run is marked monitored-origin and gets an
// INVALID handoff (no verified in-session receipt): Texture/Export refuse rather
// than returning to the writable CPU flow. Legacy CPU runs are untouched.
void openRunDir(const std::filesystem::path& dir)
{
    // Photos journey reopen: the picked folder may be a photos output root
    // (holding photos.json) or that output's published run/ subdir. The typed
    // photos.json is re-evaluated exactly as at job completion: a published
    // build rebinds model/run/export; a refusal is recorded as a refusal and
    // never replaces the currently displayed run/export.
    {
        std::filesystem::path photosRoot;
        std::error_code ec;
        if (std::filesystem::is_regular_file(dir / "photos.json", ec) && !ec) {
            photosRoot = dir;
        } else if (dir.filename() == L"run" &&
                   std::filesystem::is_regular_file(dir.parent_path() / "photos.json", ec) && !ec) {
            photosRoot = dir.parent_path();
        }
        if (!photosRoot.empty()) {
            const PhotosEvaluation ev =
                evaluatePhotosOutput(photosRoot, {}, -1, false, true);
            g.proj.photosBuild = ev.state;
            g.lastJobAdoptDest.clear();
            if (ev.state.published) {
                if (!ev.state.imagesDir.empty()) {
                    g.proj.imagesDir = ev.state.imagesDir;
                    g.proj.photoCount = countPhotos(g.proj.imagesDir, g.proj.photoError);
                }
                g.proj.modelDir = photosRoot / "model";
                g.proj.runDir = photosRoot / "run";
                g.proj.geometryOrigin = ProjectState::GeometryOrigin::Cpu;
                g.proj.geometryHandoff = ProjectState::GeometryHandoff{};
                g.proj.exportRunDir = g.proj.runDir;
                clearReadiness();
                g.statusLeft = L"Opened photos build (published " + ev.state.policy +
                               L"): " + g.proj.runDir.wstring();
            } else {
                if (!ev.state.imagesDir.empty()) {
                    g.proj.imagesDir = ev.state.imagesDir;
                    g.proj.photoCount = countPhotos(g.proj.imagesDir, g.proj.photoError);
                }
                g.statusLeft = L"Opened photos output: REFUSED at " + ev.state.failedStage +
                               L" — " + ev.state.reason;
            }
            reloadProjectViews();
            const ReadinessReport readiness = readReadinessReport(g.proj.runDir, g.proj);
            applyReadinessReport(readiness, g.proj);
            return;
        }
    }
    g.proj.runDir = dir;
    g.lastJobAdoptDest.clear();
    if (runLooksLikeMonitoredProducer(dir)) {
        g.proj.geometryOrigin = ProjectState::GeometryOrigin::Monitored;
        g.proj.geometryHandoff = ProjectState::GeometryHandoff{};
        g.proj.geometryHandoff.state = ProjectState::GeometryHandoff::State::Invalid;
        g.proj.geometryHandoff.sourceRun = dir;
        g.proj.geometryHandoff.baseline = dir / "baseline.json";
        g.proj.geometryHandoff.invalidReason =
            L"reopened producer run: no verified monitored receipt in this session; "
            L"Texture/Export refused (adopt needs a verified handoff)";
    } else {
        g.proj.geometryOrigin = ProjectState::GeometryOrigin::Cpu;
        g.proj.geometryHandoff = ProjectState::GeometryHandoff{};
    }
    g.statusLeft = L"Opened run " + dir.wstring();
    reloadProjectViews();
    // A reusable report is shown only when it is bound to the currently selected
    // model/photos; otherwise the inspector says why it is unavailable.
    const ReadinessReport readiness = readReadinessReport(dir, g.proj);
    applyReadinessReport(readiness, g.proj);
}

// Called only after an ACCEPTED Photos/Model action: if a verified monitored
// handoff existed, the input change invalidates it (fail safe, no silent reuse).
void noteInputsChanged()
{
    if (g.proj.geometryOrigin == ProjectState::GeometryOrigin::Monitored &&
        g.proj.geometryHandoff.valid) {
        g.proj.geometryHandoff = ProjectState::GeometryHandoff{};
        g.proj.geometryHandoff.state = ProjectState::GeometryHandoff::State::Invalid;
        g.proj.geometryHandoff.invalidReason =
            L"model/photos changed after the monitored producer (accepted action); "
            L"handoff invalidated";
    }
}

// Gates displayed publication of an adopt destination on: typed hash-verified
// export pair AND geometry provenance pinned to the verified producer
// (geometry_source.source_run + mesh sha256, and the dest mesh bytes themselves).
bool verifyAdoptPublication(const std::filesystem::path& dest,
                            const ProjectState::GeometryHandoff& h, std::wstring& why)
{
    ProjectState tmp;
    tmp.runDir = dest;
    readExportFacts(dest, tmp);
    if (!tmp.exportState.hasVerified) {
        why = L"adopt dest has no typed verified export.json";
        return false;
    }
    if (!tmp.exportState.glbOnDiskMatchesVerified) {
        why = L"adopt dest GLB on disk does not match the verified hash";
        return false;
    }
    bool ok = false;
    const std::string gs = readTextFile(dest / "geometry_source.json", ok);
    JsonValue doc;
    if (!ok || !parseObject(gs, doc)) {
        why = L"geometry_source.json missing or malformed";
        return false;
    }
    if (stringMember(doc, "kind") != "arcmesh_geometry_source") {
        why = L"geometry_source.json kind mismatch";
        return false;
    }
    if (!pathEqualInsensitive(stringMember(doc, "source_run"), h.sourceRun)) {
        why = L"geometry_source source_run is not the verified producer";
        return false;
    }
    const JsonValue* mesh = doc.member("mesh");
    const std::string msha = mesh != nullptr ? stringMember(*mesh, "sha256") : std::string();
    if (!isSha256Text(msha) || msha != h.meshSha256) {
        why = L"geometry_source mesh sha256 is not the producer mesh";
        return false;
    }
    if (sha256File(dest / "mesh.ply") != h.meshSha256) {
        why = L"adopt dest mesh.ply bytes differ from the producer mesh";
        return false;
    }
    return true;
}

// Monitored-origin Texture/Export: consume the verified producer geometry via the
// CPU --adopt-geometry mode into a fresh destination, or refuse. Pending, invalid,
// unsupported-worker and missing-density states ALL refuse — there is never a CPU
// remesh/resume fallback that would write the producer run.
void textureExportMonitored(const wchar_t* action, const std::wstring& policy,
                            const wchar_t* destLabel, const std::wstring& jobKind)
{
    const ProjectState::GeometryHandoff& h = g.proj.geometryHandoff;
    if (!g.cliHasAdoptGeometry) {
        g.statusLeft = std::wstring(action) +
                       L" refused: worker lacks --adopt-geometry (incompatible worker); "
                       L"monitored-origin run — CPU remesh/resume fallback not allowed";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }
    if (!h.valid) {
        const std::wstring why =
            h.invalidReason.empty() ? L"handoff still pending" : h.invalidReason;
        g.statusLeft = std::wstring(action) +
                       L" refused: monitored GPU-origin run has no verified handoff (" + why +
                       L"); CPU remesh/resume fallback not allowed";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }
    if (!(std::isfinite(g.optTexelsPerUnit) && g.optTexelsPerUnit > 0.0)) {
        g.statusLeft = std::wstring(action) +
                       L" refused: GPU-origin handoff needs an explicit atlas density "
                       L"(--texels-per-unit); none is set — no silent default";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }
    const std::filesystem::path dest = freshAdoptDestination(destLabel);
    const std::filesystem::path log =
        dest.parent_path() / (dest.filename().wstring() + L".log");
    if (runJob(jobKind, reconstructAdoptArgs(policy, dest), log)) {
        if (jobKind != L"texture") {
            g.proj.exportPolicy = policy; // pinned only when the job actually starts
        }
        g.lastJobKind = jobKind;
        g.lastJobOutputDir = dest;
        g.lastJobAdoptDest = dest;
    }
}

void onAlign()
{
    if (g.proj.imagesDir.empty()) {
        g.statusLeft = L"pick Photos… first";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }
    g.lastJobAdoptDest.clear(); // a new accepted action invalidates a stale adopt completion
    const std::filesystem::path runDir = ensureRunDir();
    const std::filesystem::path out = runDir / "align";
    const std::filesystem::path log = runDir / "align.log";
    // Frozen W1 CPU candidate policy (Docs/09_roadmap/w1_a770_alignment_spec.md):
    // opencv extractor/verifier/pnp on the CPU device, no GPU activation, and no
    // --joint-calib-pp (the unguarded post-pass known to regress).
    // The owned result context is pinned only if the job actually starts (a
    // duplicate refusal must not mutate it).
    if (runJob(L"align", {L"align", L"--images", g.proj.imagesDir.wstring(), L"--output",
                          out.wstring(), L"--device", L"cpu", L"--extractor", L"opencv",
                          L"--verifier", L"opencv", L"--pnp-solver", L"opencv",
                          L"--deferred-triangulation", L"--joint-calib",
                          L"--rank-common", L"--focal-list", L"0.9,1.2,2.0", L"--json"},
               log)) {
        g.lastJobKind = L"align";
        g.lastJobOutputDir = out;
        g.lastJobImages = g.proj.imagesDir;
    }
}

void onReadiness()
{
    if (g.proj.imagesDir.empty() || g.proj.modelDir.empty()) {
        g.statusLeft = L"pick Photos... and Model... first";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }
    g.lastJobAdoptDest.clear();
    clearReadiness(); // no previous advisory is current for this attempt
    const std::filesystem::path runDir = ensureRunDir();
    const std::filesystem::path out = runDir / "readiness.json";
    // The report is reusable at a fixed path. Remove a previous report before
    // launching so a successful worker that writes nothing can never expose stale
    // advice. A present path that cannot be cleared refuses before any launch.
    if (presenceOf(out) == PathPresence::present) {
        std::error_code ec;
        std::filesystem::remove(out, ec);
        if (ec) {
            g.statusLeft = L"Readiness refused: cannot clear previous readiness.json";
            InvalidateRect(g.hwnd, nullptr, FALSE);
            return;
        }
    }
    if (runJob(L"readiness",
               {L"readiness", L"--model", g.proj.modelDir.wstring(), L"--images",
                g.proj.imagesDir.wstring(), L"--out", out.wstring(), L"--json"},
               runDir / "readiness.log")) {
        g.lastJobKind = L"readiness";
        g.lastJobOutputDir = runDir;
        g.lastJobImages = g.proj.imagesDir;
    }
}

void onMesh()
{
    if (!g.cliHasGeometryOnly) {
        // Refuse honestly: never silently fall back to texture/export stages.
        g.statusLeft = L"Mesh refused: this CLI build has no --geometry-only";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }
    if (g.proj.imagesDir.empty() || g.proj.modelDir.empty()) {
        g.statusLeft = L"pick Photos… and Model… first";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }
    g.proj.geometryHandoff = ProjectState::GeometryHandoff{}; // CPU-origin mesh: no GPU handoff
    g.proj.geometryOrigin = ProjectState::GeometryOrigin::Cpu; // accepted CPU Mesh: legacy writable flow
    g.lastJobAdoptDest.clear();
    const std::filesystem::path runDir = ensureRunDir();
    if (runJob(L"mesh", reconstructArgs(L"preserve", true, true), runDir / "mesh.log")) {
        g.lastJobKind = L"mesh";
        g.lastJobOutputDir = runDir;
    }
}

void onTexture()
{
    if (g.proj.imagesDir.empty() || g.proj.modelDir.empty()) {
        g.statusLeft = L"pick Photos… and Model… first";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }
    g.lastJobAdoptDest.clear(); // a new accepted action invalidates a stale adopt completion
    // Monitored-origin run (GPU producer launch, or a reopened producer run):
    // Texture/Export may ONLY consume a verified handoff via the CPU adopt mode —
    // pending/invalid/unsupported states refuse; never a CPU --resume fallback
    // that would write the producer run.
    if (g.proj.geometryOrigin == ProjectState::GeometryOrigin::Monitored) {
        textureExportMonitored(L"Texture", L"preserve", L"texture", L"texture");
        return;
    }
    const std::filesystem::path runDir = ensureRunDir();
    if (runJob(L"texture", reconstructArgs(L"preserve", true, false), runDir / "texture.log")) {
        g.lastJobKind = L"texture";
        g.lastJobOutputDir = runDir;
    }
}

void onExport(const std::wstring& policy)
{
    if (policy == L"watertight" && !g.cliHasExportPolicy) {
        // Only a backend that accepts --export-policy (the verified W3
        // revision-3 build) gets the watertight action; otherwise it stays
        // honestly unavailable.
        g.statusLeft = L"Make watertight: unavailable with this CLI build";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }
    if (g.proj.imagesDir.empty() || g.proj.modelDir.empty()) {
        g.statusLeft = L"pick Photos… and Model… first";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }
    g.lastJobAdoptDest.clear(); // a new accepted action invalidates a stale adopt completion
    // Monitored-origin run: every policy switch adopts from the ORIGINAL producer
    // into a fresh destination — never from an adoption result, never a CPU remesh.
    if (g.proj.geometryOrigin == ProjectState::GeometryOrigin::Monitored) {
        textureExportMonitored(L"Export", policy, (L"export-" + policy).c_str(), L"export");
        return;
    }
    const std::filesystem::path runDir = ensureRunDir();
    if (runJob(L"export:" + policy, reconstructArgs(policy, true, false),
               runDir / "export.log")) {
        g.proj.exportPolicy = policy; // pinned only when the job actually starts
        g.lastJobKind = L"export";
        g.lastJobOutputDir = runDir;
    }
}

// Parses THIS job's monitor receipt only (jobRoot is a fresh per-job directory,
// so a stale success can never qualify another job). Real ConvertTo-Json shape is
// pretty-printed; only load-phase stats qualify; each lane must appear exactly
// once; missing/malformed/partial summaries, sampler errors and stop reasons fail.
// Strict receipt validation with the project's own typed JSON reader
// (src/app/json_read.h). Bound to THIS job's freshly created receipt root, so a
// stale success can never qualify another job. launch.json pins are MANDATORY:
// a missing launch.json fails the receipt. The receipt must carry worker
// workload/arguments/sha256 matching the pins exactly, a real null-or-empty
// stop_reason, healthy sampler, both load lanes exactly once, and the top-level
// launcher exit must be 0.
void parseMonitorOutcome(const std::filesystem::path& jobRoot, App::MonitorOutcome& out,
                         int launcherExit)
{
    using arcmesh::app::json_parse::JsonReader;
    using arcmesh::app::json_parse::JsonValue;
    auto stripBom = [](std::string& s) {
        if (s.size() >= 3 && static_cast<unsigned char>(s[0]) == 0xef &&
            static_cast<unsigned char>(s[1]) == 0xbb && static_cast<unsigned char>(s[2]) == 0xbf) {
            s.erase(0, 3);
        }
    };
    out = App::MonitorOutcome{};
    out.launcherExit = launcherExit;

    std::error_code ec;
    std::vector<std::filesystem::path> summaries;
    if (std::filesystem::is_directory(jobRoot, ec)) {
        for (const auto& e : std::filesystem::recursive_directory_iterator(jobRoot, ec)) {
            if (e.is_regular_file() && e.path().filename() == "summary.json") {
                summaries.push_back(e.path());
            }
        }
    }
    if (summaries.empty()) {
        out.detail = L"no summary.json in this job's monitor output (missing receipt)";
        return;
    }
    if (summaries.size() > 1) {
        out.detail = L"multiple summary.json in this job's monitor output (ambiguous)";
        return;
    }
    bool rok = false;
    std::string text = readTextFile(summaries[0], rok);
    if (!rok) {
        out.detail = L"summary.json unreadable";
        return;
    }
    stripBom(text); // PowerShell Set-Content -Encoding UTF8 writes a BOM

    // Mandatory launch pins.
    bool lok = false;
    std::string ltext = readTextFile(jobRoot / "launch.json", lok);
    stripBom(ltext);
    if (!lok) {
        out.detail = L"missing launch.json (launch pins mandatory)";
        return;
    }
    JsonValue lv;
    if (!JsonReader(ltext).parse(lv) || lv.kind != JsonValue::Kind::object) {
        out.detail = L"launch.json malformed (strict parse failed)";
        return;
    }
    auto memberStr = [](const JsonValue& o, const char* k) -> std::string {
        const JsonValue* m = o.member(k);
        return (m && m->kind == JsonValue::Kind::string) ? m->text : std::string();
    };
    const std::string pinWorkerSha = memberStr(lv, "worker_sha256");
    const std::string pinSamplerSha = memberStr(lv, "sampler_sha256");
    const std::string pinWorkload = memberStr(lv, "workload");
    const std::string pinArgs = memberStr(lv, "worker_args");
    const JsonValue* pinTimeout = lv.member("worker_timeout_seconds");
    if (pinWorkerSha.empty() || pinSamplerSha.empty() || pinWorkload.empty() || pinArgs.empty()) {
        out.detail = L"launch.json pins incomplete (worker/sampler sha, workload, args mandatory)";
        return;
    }
    if (!pinTimeout || pinTimeout->kind != JsonValue::Kind::number ||
        std::floor(pinTimeout->number) != pinTimeout->number || pinTimeout->number <= 0) {
        out.detail = L"launch.json worker_timeout_seconds pin missing/not a positive integer";
        return;
    }
    const double pinnedTimeout = pinTimeout->number;

    JsonValue sv;
    if (!JsonReader(text).parse(sv) || sv.kind != JsonValue::Kind::object) {
        out.parsed = true;
        out.summaryPath = summaries[0].wstring();
        out.detail = L"summary.json malformed (strict parse failed)";
        return;
    }
    out.parsed = true;
    out.summaryPath = summaries[0].wstring();

    auto num = [](const JsonValue& o, const char* k, double d) -> double {
        const JsonValue* m = o.member(k);
        return (m && m->kind == JsonValue::Kind::number) ? m->number : d;
    };
    auto boolean = [](const JsonValue& o, const char* k, bool d) -> bool {
        const JsonValue* m = o.member(k);
        return (m && m->kind == JsonValue::Kind::boolean) ? m->boolean : d;
    };
    auto str = [&](const JsonValue& o, const char* k) -> std::wstring {
        return toWide(memberStr(o, k));
    };

    out.samplerExit = static_cast<int>(num(sv, "sampler_exit_code", -1.0));
    out.samplerTimedOut = boolean(sv, "sampler_timed_out", true);
    out.samplerSha = str(sv, "sampler_sha256");

    const JsonValue* worker = sv.member("worker");
    if (!worker || worker->kind != JsonValue::Kind::object) {
        out.detail = L"summary.json has no worker object (partial receipt)";
        return;
    }
    out.workerExit = static_cast<int>(num(*worker, "exit_code", -1.0));
    out.workerTimedOut = boolean(*worker, "timed_out", true);
    out.workerSha = str(*worker, "sha256");
    out.workload = str(*worker, "workload");
    out.stopReason = str(*worker, "stop_reason");

    // Mandatory field checks against the launch pins.
    if (toUtf8(out.workerSha) != pinWorkerSha) {
        out.detail = L"worker sha256 mismatch (receipt vs launch pin)";
        return;
    }
    if (toUtf8(out.samplerSha) != pinSamplerSha) {
        out.detail = L"sampler sha256 mismatch (receipt vs launch pin)";
        return;
    }
    if (out.workload != toWide(pinWorkload)) {
        out.detail = L"workload mismatch (receipt vs launch pin)";
        return;
    }
    if (memberStr(*worker, "arguments") != pinArgs) {
        out.detail = L"worker arguments mismatch (receipt vs launch pin)";
        return;
    }
    {
        const JsonValue* sr = worker->member("stop_reason");
        const bool stopOk = sr && (sr->kind == JsonValue::Kind::null ||
                                   (sr->kind == JsonValue::Kind::string && sr->text.empty()));
        if (!stopOk) {
            out.detail = L"stop_reason set: " + out.stopReason;
            return;
        }
    }
    // Exact timeout pin: the receipt's worker.timeout_seconds must equal the
    // bound pinned at launch.
    {
        const JsonValue* ts = worker->member("timeout_seconds");
        if (!ts || ts->kind != JsonValue::Kind::number ||
            std::floor(ts->number) != ts->number || ts->number != pinnedTimeout) {
            out.detail = L"worker timeout_seconds missing or != pinned bound (" +
                         std::to_wstring(static_cast<long long>(pinnedTimeout)) + L")";
            return;
        }
    }
    // exit_code/timed_out must be well-typed: integer exit, boolean flag.
    {
        const JsonValue* ec = worker->member("exit_code");
        if (!ec || ec->kind != JsonValue::Kind::number || std::floor(ec->number) != ec->number) {
            out.detail = L"worker exit_code absent/fractional/wrong type";
            return;
        }
        const JsonValue* to = worker->member("timed_out");
        if (!to || to->kind != JsonValue::Kind::boolean) {
            out.detail = L"worker timed_out absent/wrong type";
            return;
        }
    }

    // Load-phase lane stats, each lane exactly once. Lane counts (samples,
    // timeouts, errors) must be present, numeric, integral and non-negative,
    // with samples >= 1 — absent, fractional, wrong-typed or nonsensical
    // counts fail the receipt closed.
    auto intCount = [&](const JsonValue& o, const char* k, double& v) -> bool {
        const JsonValue* m = o.member(k);
        if (!m || m->kind != JsonValue::Kind::number || std::floor(m->number) != m->number ||
            m->number < 0) {
            return false;
        }
        v = m->number;
        return true;
    };
    const JsonValue* stats = sv.member("stats");
    if (!stats || stats->kind != JsonValue::Kind::array) {
        out.detail = L"summary.json has no stats array (partial receipt)";
        return;
    }
    int uiLoad = 0, gfxLoad = 0;
    for (const auto& item : stats->items) {
        if (item.kind != JsonValue::Kind::object) {
            out.detail = L"stats array has non-object entry (malformed)";
            return;
        }
        if (memberStr(item, "phase") != "load") {
            continue; // idle/recovery phases never qualify
        }
        const std::string lane = memberStr(item, "lane");
        double samples = -1, timeouts = -1, errors = -1, coverage = -1;
        if (!intCount(item, "samples", samples) || !intCount(item, "timeouts", timeouts) ||
            !intCount(item, "errors", errors)) {
            out.detail = L"load lane '" + toWide(lane) +
                         L"' samples/timeouts/errors absent, fractional, or wrong type";
            return;
        }
        if (samples < 1) {
            out.detail = L"load lane '" + toWide(lane) + L"' has nonsensical samples count";
            return;
        }
        const JsonValue* sc = item.member("sufficient_coverage");
        const JsonValue* cov = item.member("sampled_span_fraction");
        if (!sc || sc->kind != JsonValue::Kind::boolean) {
            out.detail = L"load lane '" + toWide(lane) + L"' sufficient_coverage absent/wrong type";
            return;
        }
        if (!cov || cov->kind != JsonValue::Kind::number || cov->number <= 0.0 ||
            cov->number > 1.0) {
            out.detail = L"load lane '" + toWide(lane) + L"' sampled_span_fraction nonsensical";
            return;
        }
        coverage = cov->number;
        const bool sufficient = sc->boolean;
        std::wstring state = sufficient && timeouts == 0 && errors == 0
                                 ? L"healthy"
                                 : (timeouts > 0 ? L"lane_timeout"
                                                 : (errors > 0 ? L"lane_error" : L"coverage_lost"));
        if (lane == "ui") {
            ++uiLoad;
            out.uiLane = state;
            out.uiCoverage = coverage;
        } else if (lane == "graphics") {
            ++gfxLoad;
            out.graphicsLane = state;
            out.gfxCoverage = coverage;
        }
    }
    if (uiLoad != 1 || gfxLoad != 1) {
        out.detail = L"load-phase lane stats missing or duplicated (ui=" +
                     std::to_wstring(uiLoad) + L", graphics=" + std::to_wstring(gfxLoad) + L")";
        return;
    }
    out.ok = launcherExit == 0 && out.samplerExit == 0 && !out.samplerTimedOut &&
             out.workerExit == 0 && !out.workerTimedOut && out.uiLane == L"healthy" &&
             out.graphicsLane == L"healthy";
    out.detail = L"ui=" + out.uiLane + L" graphics=" + out.graphicsLane + L" workerExit=" +
                 std::to_wstring(out.workerExit) + (out.workerTimedOut ? L" (timed out)" : L"") +
                 L" samplerExit=" + std::to_wstring(out.samplerExit) +
                 L" launcherExit=" + std::to_wstring(out.launcherExit);
}

// Strict validation of an Align output with the project's own COLMAP reader
// (handles the real two-line images.txt records with interleaved POINTS2D
// tracks, Unicode and spaces). True only when the model loads strictly and
// every registered image name exists in the pinned input folder. Eligible
// inputs = the regular files in the pinned folder (what the align CLI can
// consume); `omitted` reports eligible inputs the aligner did not register,
// distinctly from the registered set — never silently treated as a fresh full
// result, and a prior model is never reused in place of a failed fresh one.
bool validateAlignOutput(const std::filesystem::path& modelDir,
                         const std::filesystem::path& imagesDir, std::size_t& registered,
                         std::size_t& eligible, std::size_t& omitted, std::wstring& error)
{
    registered = 0;
    eligible = 0;
    omitted = 0;
    try {
        const arcmesh::ColmapModel model = arcmesh::loadColmapTextModel(modelDir);
        registered = model.images.size();
        if (registered == 0) {
            error = L"model has 0 registered images";
            return false;
        }
        std::error_code ec;
        std::size_t missing = 0;
        for (const auto& [id, image] : model.images) {
            if (!std::filesystem::exists(imagesDir / image.name, ec)) {
                ++missing;
            }
        }
        if (missing > 0) {
            error = std::to_wstring(missing) + L"/" + std::to_wstring(registered) +
                    L" registered names missing from the input folder (partial result)";
            return false;
        }
        for (const auto& e : std::filesystem::directory_iterator(imagesDir, ec)) {
            if (e.is_regular_file()) {
                ++eligible;
            }
        }
        omitted = eligible > registered ? eligible - registered : 0;
        return true;
    } catch (const std::exception& e) {
        error = toWide(e.what());
        return false;
    }
}
struct MonitorPreflight {
    bool ok = false;
    std::string workerSha, samplerSha, powershellSha, scriptSha, oneApiLibSha;
    unsigned long long idleSeconds = 0;
    bool leaseAcquired = false, recoveredStaleLease = false;
    std::wstring detail;
};

bool pidAlive(unsigned long pid)
{
    if (pid == 0) {
        return false;
    }
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) {
        return false;
    }
    DWORD code = 0;
    const bool alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
    CloseHandle(h);
    return alive;
}

// Machine/session-wide named OS lease. Scope: the Global\ namespace of THIS
// machine/session — NOT scoped to any caller-selected --out, so two sessions with
// different --out roots cannot overlap. Contention fails closed; the OS releases
// the mutex automatically when the owning process dies (no delete/recover race is
// used as device authority). Enumeration before live: handle.exe -a -p
// arcmesh_workbench.exe ARCMeshW4MonitoredJobLease, or PowerShell
// [Diagnostics.Process]::GetProcessesByName('arcmesh_workbench') plus a mutex open
// probe of the same name.
const wchar_t* kMonitorLeaseName = L"Global\\ARCMeshW4MonitoredJobLease";

bool acquireNamedMonitorLease(std::wstring& detail)
{
    if (g.monitorLeaseMutex) {
        return true; // already held by this process for its whole lifecycle
    }
    HANDLE h = CreateMutexW(nullptr, TRUE, kMonitorLeaseName);
    if (!h) {
        detail = L"CreateMutexW failed (err " + std::to_wstring(GetLastError()) + L")";
        return false;
    }
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        // The name existed: distinguish a LIVE foreign owner (fail closed) from an
        // ABANDONED mutex whose owner died (the OS hands us ownership — that is
        // the only recovery path; no delete/takeover race is used as authority).
        const DWORD w = WaitForSingleObject(h, 0);
        if (w == WAIT_TIMEOUT) {
            CloseHandle(h);
            detail = L"machine-wide lease " + std::wstring(kMonitorLeaseName) +
                     L" is owned by another live ARCMesh monitored-job process "
                     L"(contention; fail closed)";
            return false;
        }
        // WAIT_OBJECT_0 / WAIT_ABANDONED: we now own the mutex (recovered if abandoned).
        detail = (w == WAIT_ABANDONED) ? L"acquired after abandoned owner (OS recovery)"
                                        : L"acquired";
    }
    g.monitorLeaseMutex = h;
    return true;
}

void releaseNamedMonitorLease()
{
    if (g.monitorLeaseMutex) {
        ReleaseMutex(g.monitorLeaseMutex);
        CloseHandle(g.monitorLeaseMutex);
        g.monitorLeaseMutex = nullptr;
    }
}

// Per-run JSON evidence ONLY (never authority): records the named-lease state and
// the pin hashes inside the job's own receipt root.
void writeLeaseEvidence(const std::filesystem::path& receiptRoot, const std::string& workerSha,
                        const std::string& samplerSha)
{
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    localtime_s(&tm, &tt);
    wchar_t stamp[64];
    swprintf(stamp, 64, L"%04d-%02d-%02dT%02d:%02d:%02d", tm.tm_year + 1900, tm.tm_mon + 1,
             tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
    std::ostringstream j;
    j << "{\"schema_version\":1,\"kind\":\"arcmesh_monitor_lease_evidence\",\"pid\":"
      << GetCurrentProcessId() << ",\"time_local\":\"" << toUtf8(stamp)
      << "\",\"os_lease\":\"" << toUtf8(jsonEscape(std::wstring(kMonitorLeaseName)))
      << "\",\"os_lease_acquired\":true,\"scope\":\"machine-wide Global namespace\""
      << ",\"worker_sha256\":\"" << workerSha << "\",\"sampler_sha256\":\"" << samplerSha
      << "\",\"note\":\"evidence only; the named mutex is the authority\"}";
    std::ofstream f(receiptRoot / "lease.json", std::ios::trunc);
    f << j.str();
}

// Independent desktop idle check (CPU-only, no GPU): how long since the last
// user input. Production monitored launches require a quiet desktop.
bool desktopIdleSeconds(unsigned long long& idleSec, std::wstring& err)
{
    LASTINPUTINFO li{};
    li.cbSize = sizeof(li);
    if (!GetLastInputInfo(&li)) {
        err = L"GetLastInputInfo failed";
        return false;
    }
    idleSec = (GetTickCount64() - li.dwTime) / 1000;
    return true;
}

// Production preflight under the launch pins: real present worker / sampler /
// PowerShell / monitor script / oneAPI runtime — every identity fully hashed and
// recorded in <receiptRoot>/preflight.json — plus the no-other-owned-workload
// lease and the independent idle check. Fails closed on any missing piece.
bool runMonitorPreflight(const std::filesystem::path& receiptRoot, bool enforceIdle,
                         MonitorPreflight& pf)
{
    pf = MonitorPreflight{};
    std::error_code ec;
    const std::filesystem::path samplerExe = g.cliExe.parent_path() / "arcmesh_desktop_probe.exe";
    const std::filesystem::path powershell =
        L"C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe";
    const std::filesystem::path oneApiBin = L"C:/Program Files (x86)/Intel/oneAPI/2026.1/bin";
    std::wstring scriptDetail;
    const std::filesystem::path script = activeMonitorScript(scriptDetail);
    if (script.empty()) {
        pf.detail = scriptDetail.empty() ? L"missing monitor script" : scriptDetail;
        return false;
    }
    auto needFile = [&](const std::filesystem::path& p, const wchar_t* what,
                        std::string& sha) -> bool {
        if (!std::filesystem::is_regular_file(p, ec) || ec) {
            pf.detail = std::wstring(L"missing ") + what;
            return false;
        }
        sha = sha256File(p);
        if (!isSha256Text(sha)) {
            pf.detail = std::wstring(L"cannot hash ") + what;
            return false;
        }
        return true;
    };
    if (!needFile(g.cliExe, L"worker (arcmesh.exe)", pf.workerSha) ||
        !needFile(samplerExe, L"sampler (arcmesh_desktop_probe.exe)", pf.samplerSha) ||
        !needFile(powershell, L"PowerShell", pf.powershellSha) ||
        !needFile(script, L"monitor script", pf.scriptSha) ||
        !needFile(oneApiBin / "svml_dispmd.dll", L"oneAPI runtime (svml_dispmd.dll)",
                  pf.oneApiLibSha)) {
        return false;
    }
    if (!desktopIdleSeconds(pf.idleSeconds, pf.detail)) {
        return false;
    }
    if (enforceIdle && pf.idleSeconds < 1) {
        pf.detail = L"desktop not idle (independent idle check) — monitored launch refused";
        return false;
    }
    if (!acquireNamedMonitorLease(pf.detail)) {
        return false;
    }
    pf.leaseAcquired = true;
    pf.recoveredStaleLease = false; // the OS releases a dead owner's mutex; no takeover race
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    localtime_s(&tm, &tt);
    wchar_t stamp[64];
    swprintf(stamp, 64, L"%04d-%02d-%02dT%02d:%02d:%02d", tm.tm_year + 1900, tm.tm_mon + 1,
             tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
    {
        std::ostringstream j;
        j << "{\"schema_version\":1,\"kind\":\"arcmesh_monitor_preflight\",\"time_local\":\""
          << toUtf8(stamp) << "\",\"worker\":\"" << toUtf8(jsonEscape(g.cliExe.wstring()))
          << "\",\"worker_sha256\":\"" << pf.workerSha << "\",\"sampler\":\""
          << toUtf8(jsonEscape(samplerExe.wstring())) << "\",\"sampler_sha256\":\""
          << pf.samplerSha << "\",\"powershell_sha256\":\"" << pf.powershellSha
          << "\",\"monitor_script\":\"" << toUtf8(jsonEscape(script.wstring()))
          << "\",\"monitor_script_sha256\":\"" << pf.scriptSha
          << "\",\"oneapi_svml_sha256\":\"" << pf.oneApiLibSha
          << "\",\"idle_seconds\":" << pf.idleSeconds << ",\"lease_acquired\":true"
          << ",\"os_lease\":\"" << toUtf8(jsonEscape(std::wstring(kMonitorLeaseName)))
          << "\",\"os_lease_scope\":\"machine-wide Global namespace\""
          << ",\"recovered_stale_lease\":" << (pf.recoveredStaleLease ? "true" : "false")
          << "}";
        std::ofstream f(receiptRoot / "preflight.json", std::ios::trunc);
        f << j.str();
    }
    pf.ok = true;
    return true;
}

// ---------------------------------------------------------------------------
// -NoWorkload witness: the only accepted two-lane idle/recovery witness for a
// fresh production monitored job. GetLastInputInfo alone is NOT sufficient.
// ---------------------------------------------------------------------------

// Leftover ARCMesh worker/probe processes (this process excluded). -1 on error.
int countRemainingArcmeshProcesses()
{
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) {
        return -1;
    }
    int n = 0;
    PROCESSENTRY32W pe{};
    pe.dwSize = sizeof(pe);
    const unsigned long self = GetCurrentProcessId();
    if (Process32FirstW(snap, &pe)) {
        do {
            if (pe.th32ProcessID == self) {
                continue;
            }
            const std::wstring name = pe.szExeFile;
            if (name == L"arcmesh.exe" || name == L"arcmesh_desktop_probe.exe") {
                ++n;
            }
        } while (Process32NextW(snap, &pe));
    }
    CloseHandle(snap);
    return n;
}

// Parses a -NoWorkload witness receipt: strict launch pins, owned launcher/sampler
// exit 0, NO worker object (absent or typed null), and stats containing exactly one
// idle and one recovery phase whose ui+graphics lanes are both healthy. When
// requireGlobalZero is true (live/plan — the real protection) the global ARCMesh
// process count must also be zero; CPU-only offline stub self-checks pass false and
// rely on the caller's own checked Job Object accounting instead, so a concurrent
// unrelated CPU worker is never miscounted as this workflow's leftover.
bool parseWitnessOutcome(const std::filesystem::path& jobRoot, int launcherExit,
                         bool& idleHealthy, bool& recoveryHealthy, std::wstring& detail,
                         bool requireGlobalZero = true)
{
    using arcmesh::app::json_parse::JsonReader;
    using arcmesh::app::json_parse::JsonValue;
    idleHealthy = false;
    recoveryHealthy = false;
    auto stripBom = [](std::string& s) {
        if (s.size() >= 3 && static_cast<unsigned char>(s[0]) == 0xef &&
            static_cast<unsigned char>(s[1]) == 0xbb && static_cast<unsigned char>(s[2]) == 0xbf) {
            s.erase(0, 3);
        }
    };
    auto memberStr = [](const JsonValue& o, const char* k) -> std::string {
        const JsonValue* m = o.member(k);
        return (m && m->kind == JsonValue::Kind::string) ? m->text : std::string();
    };
    std::error_code ec;
    std::vector<std::filesystem::path> summaries;
    if (std::filesystem::is_directory(jobRoot, ec)) {
        for (const auto& e : std::filesystem::recursive_directory_iterator(jobRoot, ec)) {
            if (e.is_regular_file() && e.path().filename() == "summary.json") {
                summaries.push_back(e.path());
            }
        }
    }
    if (summaries.size() != 1) {
        detail = L"witness: expected exactly one summary.json";
        return false;
    }
    bool lok = false;
    std::string ltext = readTextFile(jobRoot / "launch.json", lok);
    stripBom(ltext);
    JsonValue lv;
    if (!lok || !JsonReader(ltext).parse(lv) || lv.kind != JsonValue::Kind::object) {
        detail = L"witness: launch.json missing/malformed";
        return false;
    }
    const std::string pinSampler = memberStr(lv, "sampler_sha256");
    const std::string pinWorker = memberStr(lv, "worker_sha256");
    bool rok = false;
    std::string text = readTextFile(summaries[0], rok);
    stripBom(text);
    JsonValue sv;
    if (!rok || !JsonReader(text).parse(sv) || sv.kind != JsonValue::Kind::object) {
        detail = L"witness: summary.json malformed";
        return false;
    }
    auto num = [](const JsonValue& o, const char* k, double d) -> double {
        const JsonValue* m = o.member(k);
        return (m && m->kind == JsonValue::Kind::number) ? m->number : d;
    };
    auto boolean = [](const JsonValue& o, const char* k, bool d) -> bool {
        const JsonValue* m = o.member(k);
        return (m && m->kind == JsonValue::Kind::boolean) ? m->boolean : d;
    };
    if (launcherExit != 0) {
        detail = L"witness: launcher exit " + std::to_wstring(launcherExit);
        return false;
    }
    if (static_cast<int>(num(sv, "sampler_exit_code", -1.0)) != 0 ||
        boolean(sv, "sampler_timed_out", true)) {
        detail = L"witness: sampler did not exit 0 without timeout";
        return false;
    }
    if (memberStr(sv, "sampler_sha256") != pinSampler || pinSampler.empty() ||
        pinWorker.empty()) {
        detail = L"witness: sampler sha mismatch vs launch pin or pins incomplete";
        return false;
    }
    // -NoWorkload receipts carry NO worker: the real pinned monitor serializes a
    // typed JSON null ("worker": null); legacy stubs omit the key entirely. Both
    // are accepted; any non-null worker member (object/false/string/number) is a
    // workload receipt and is rejected.
    if (const JsonValue* worker = sv.member("worker")) {
        if (worker->kind != JsonValue::Kind::null) {
            detail = L"witness: non-null worker member in a -NoWorkload receipt";
            return false;
        }
    }
    const JsonValue* stats = sv.member("stats");
    if (!stats || stats->kind != JsonValue::Kind::array) {
        detail = L"witness: no stats array";
        return false;
    }
    auto intCount = [&](const JsonValue& o, const char* k, double& v) -> bool {
        const JsonValue* m = o.member(k);
        if (!m || m->kind != JsonValue::Kind::number || std::floor(m->number) != m->number ||
            m->number < 0) {
            return false;
        }
        v = m->number;
        return true;
    };
    int idlePhases = 0, recoveryPhases = 0;
    bool idleOk = true, recoveryOk = true;
    for (const auto& item : stats->items) {
        if (item.kind != JsonValue::Kind::object) {
            detail = L"witness: non-object stats entry";
            return false;
        }
        const std::string phase = memberStr(item, "phase");
        if (phase != "idle" && phase != "recovery") {
            continue;
        }
        const std::string lane = memberStr(item, "lane");
        double samples = -1, timeouts = -1, errors = -1;
        if (!intCount(item, "samples", samples) || !intCount(item, "timeouts", timeouts) ||
            !intCount(item, "errors", errors) || samples < 1) {
            detail = L"witness: lane counts absent/fractional/nonsensical";
            return false;
        }
        const JsonValue* sc = item.member("sufficient_coverage");
        const JsonValue* cov = item.member("sampled_span_fraction");
        if (!sc || sc->kind != JsonValue::Kind::boolean || !cov ||
            cov->kind != JsonValue::Kind::number || cov->number <= 0.0 || cov->number > 1.0) {
            detail = L"witness: lane coverage fields absent/nonsensical";
            return false;
        }
        const bool healthy = sc->boolean && timeouts == 0 && errors == 0;
        if (lane != "ui" && lane != "graphics") {
            continue;
        }
        if (phase == "idle") {
            ++idlePhases;
            if (!healthy) {
                idleOk = false;
            }
        } else {
            ++recoveryPhases;
            if (!healthy) {
                recoveryOk = false;
            }
        }
    }
    // Each lane exactly once per phase: 2 lanes (ui+graphics) per phase.
    if (idlePhases != 2 || recoveryPhases != 2 || !idleOk || !recoveryOk) {
        detail = L"witness: idle/recovery lanes not both present and healthy (idle=" +
                 std::to_wstring(idlePhases) + L" recovery=" + std::to_wstring(recoveryPhases) +
                 L")";
        return false;
    }
    if (requireGlobalZero) {
        const int remaining = countRemainingArcmeshProcesses();
        if (remaining != 0) {
            detail = L"witness: " + std::to_wstring(remaining) +
                     L" ARCMesh worker/probe processes remain (zero required)";
            return false;
        }
    }
    idleHealthy = true;
    recoveryHealthy = true;
    detail = requireGlobalZero
                 ? L"witness ok (idle+recovery healthy, owned exit, zero remaining)"
                 : L"witness ok (idle+recovery healthy, owned exit; offline self-check: own "
                   L"job accounting verified by caller, global count not required)";
    return true;
}

// A fresh production monitored job is admitted ONLY by an in-session healthy
// -NoWorkload witness (g.witnessOk, <= 600 s old). A reusable self-asserted JSON
// witness record on disk is NEVER admission for actual GPU.
bool witnessAdmitsJob(std::wstring& detail)
{
    const auto nowEpoch =
        static_cast<double>(std::chrono::duration_cast<std::chrono::seconds>(
                                std::chrono::system_clock::now().time_since_epoch())
                                .count());
    if (g.witnessOk && nowEpoch - g.witnessEpoch <= 600.0) {
        return true;
    }
    detail = L"no fresh in-session -NoWorkload witness (idle+recovery lanes healthy, "
             L"owned exit, zero remaining); run the witness stage first in this session";
    return false;
}

// Exact -NoWorkload witness argv under the real monitor contract (shared by the
// live --run-witness mode and the offline dry-run manifest).
std::vector<std::wstring> witnessArgv(const std::filesystem::path& receiptRoot)
{
    const std::filesystem::path powershell =
        L"C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe";
    std::wstring scriptDetail;
    const std::filesystem::path script = activeMonitorScript(scriptDetail);
    if (script.empty()) {
        return {};
    }
    // NOTE: no -Workload flag — the monitor's DEFAULT workload (PatchMatch) is used,
    // so the early Reconstruct guard in the pinned script never fires for a witness.
    return {L"-NoProfile", L"-NonInteractive", L"-File", script.wstring(),
            L"-BuildDir", g.cliExe.parent_path().wstring(), L"-RunRoot",
            receiptRoot.wstring(), L"-NoWorkload", L"-WorkerTimeoutSeconds", L"300"};
}

void onGpuMonitored(bool align)
{
    if (!g.gpuMonitoredEnabled) {
        g.statusLeft = L"A770 monitored path is opt-in and OFF (lease-gated); CPU actions unaffected";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }
    if (!g.cliUsable) {
        g.statusLeft = L"A770 launch rejected: CLI unusable (probe failed); fail closed, no CPU fallback";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }
    // GPU Align starts from Photos alone (it produces the model); GPU
    // Reconstruct consumes a published model and refuses without one.
    if (g.proj.imagesDir.empty()) {
        g.statusLeft = L"pick Photos… first (Align works from Photos alone)";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }
    if (!align && g.proj.modelDir.empty()) {
        g.statusLeft = L"GPU reconstruct needs a model: run Align first (CPU or GPU)";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }
    // Fixture simulation is allowed ONLY in explicit internal test modes. Any
    // launcher/script override outside those modes is refused: production always
    // runs the real monitor contract with fully hashed identities.
    if (!g.fixtureSeamAllowed &&
        (!g.monitorLauncherOverride.empty() || !g.monitorScriptOverride.empty())) {
        g.statusLeft = L"A770 launch rejected: monitor launcher/script override requires an "
                       L"internal test mode; fail closed";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }
    // Resolve the default monitor BEFORE any per-job write. An explicit
    // --monitor-script (or fixture override) is used as supplied; otherwise the
    // approved script must be found executable-relative and match its pin.
    std::wstring monitorScriptDetail;
    std::filesystem::path resolvedMonitorScript;
    if (g.monitorLauncherOverride.empty()) {
        resolvedMonitorScript = activeMonitorScript(monitorScriptDetail);
        if (resolvedMonitorScript.empty()) {
            g.statusLeft = L"A770 launch rejected: " + monitorScriptDetail + L"; fail closed";
            InvalidateRect(g.hwnd, nullptr, FALSE);
            return;
        }
    }
    const std::filesystem::path runDir = ensureRunDir();

    // Unique, exclusively created per-job receipt root: the receipt parsed after
    // this job is bound to this job alone (a stale success cannot qualify it).
    std::filesystem::path candidate;
    {
        const auto now = std::chrono::system_clock::now();
        const std::time_t t = std::chrono::system_clock::to_time_t(now);
        std::tm tm{};
        localtime_s(&tm, &t);
        wchar_t stamp[64];
        swprintf(stamp, 64, L"job-%04d%02d%02d-%02d%02d%02d-%d", tm.tm_year + 1900,
                 tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec,
                 ++g.monitorJobCounter);
        candidate = g.monitorRunRoot / stamp;
        std::error_code ec;
        if (std::filesystem::exists(candidate, ec)) {
            g.statusLeft = L"receipt dir collision; launch refused";
            InvalidateRect(g.hwnd, nullptr, FALSE);
            return;
        }
        if (!std::filesystem::create_directories(candidate, ec)) {
            g.statusLeft = L"could not create receipt dir; launch refused";
            InvalidateRect(g.hwnd, nullptr, FALSE);
            return;
        }
    }

    std::filesystem::path launcher;
    std::vector<std::wstring> args;
    std::wstring workerArgsPin; // what the receipt's worker.arguments must equal
    std::wstring workerArgs;
    if (!g.monitorLauncherOverride.empty()) {
        // Test fixture substitute for the monitor launcher (fake receipts).
        if (!std::filesystem::exists(g.monitorLauncherOverride)) {
            g.statusLeft = L"A770 launch rejected: monitor runtime unavailable; fail closed";
            InvalidateRect(g.hwnd, nullptr, FALSE);
            return;
        }
        launcher = g.monitorLauncherOverride;
        const std::filesystem::path fakeOut =
            candidate / (L"desktop-probe-fake-" + g.fixtureMonitorMode);
        args = {L"--fixture-monitor=" + g.fixtureMonitorMode,
                L"--fixture-monitor-out=" + fakeOut.wstring()};
        workerArgsPin = L"fixture-monitor:" + g.fixtureMonitorMode;
        g.pinnedWorkerTimeout = g.gpuWorkerTimeoutSeconds; // explicit fixture bound
    } else {
        // The existing independent dual-lane monitor contract, unmodified (or a
        // stub script substituted at the same seam in the seam test).
        const std::filesystem::path powershell =
            L"C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe";
        const std::filesystem::path script = resolvedMonitorScript;
        if (!std::filesystem::exists(script)) {
            g.statusLeft = L"A770 launch rejected: monitor script unavailable; fail closed, no CPU fallback";
            InvalidateRect(g.hwnd, nullptr, FALSE);
            return;
        }
        if (!std::filesystem::exists(powershell)) {
            g.statusLeft = L"A770 launch rejected: PowerShell runtime unavailable; fail closed, no CPU fallback";
            InvalidateRect(g.hwnd, nullptr, FALSE);
            return;
        }
        launcher = powershell;
        std::wstring workload = L"Reconstruct";
        // Exact per-stage qualified A770 geometry profile from
        // D:/ARCMesh-w5-native-pacing/receipts/supervisor-geometry-qualification.json
        // (supervisor-verified 2026-12-02): only the path args differ from the
        // receipt; Align bound 600 s, geometry-only Reconstruct bound 1260 s
        // with a 1200 s worker budget inside the args.
        int workerTimeout = 0;
        if (align) {
            workload = L"Align";
            workerTimeout = 600;
            workerArgs = L"align --images \"" + g.proj.imagesDir.wstring() + L"\" --output \"" +
                         (runDir / "align-gpu").wstring() +
                         L"\" --device gpu --extractor opencv --verifier opencv --pnp-solver opencv"
                         L" --deferred-triangulation --joint-calib --rank-common"
                         L" --focal-list 0.9,1.2,2.0 --joint-calib-pp --joint-calib-pp-guard"
                         L" --max-images 64 --json";
        } else {
            workerTimeout = 1260;
            workerArgs =
                L"reconstruct --model \"" + g.proj.modelDir.wstring() + L"\" --images \"" +
                g.proj.imagesDir.wstring() + L"\" --run \"" + runDir.wstring() +
                L"\" --device gpu --planes 64 --patch 2 --min-support 1 --scale 0.25"
                L" --sources-per-view 2 --refine 8 --consistency 2 --consistency-local-tol"
                L" --consistency-soft --geometry-only --budget-seconds 1200"
                L" --budget-memory-mib 12288 --json"
                // Producer-side baseline for the CPU handoff, scoped to this exact run.
                L" --freeze \"" + (runDir / "baseline.json").wstring() + L"\"";
        }
        args = {L"-NoProfile", L"-NonInteractive", L"-File", script.wstring(), L"-BuildDir",
                g.cliExe.parent_path().wstring(), L"-RunRoot", candidate.wstring(),
                L"-Workload", workload};
        if (align) {
            args.push_back(L"-AlignArgs");
        } else {
            args.push_back(L"-ReconstructArgs");
        }
        args.push_back(workerArgs);
        args.push_back(L"-WorkerTimeoutSeconds");
        args.push_back(std::to_wstring(workerTimeout));
        workerArgsPin = workerArgs;
        g.pinnedWorkerTimeout = workerTimeout;
    }
    const std::wstring kind = align ? L"gpu-monitored-align" : L"gpu-monitored-reconstruct";

    // Immutable launch state, pinned in the receipt root BEFORE the job starts:
    // the receipt is validated against these (worker args + expected hashes).
    const std::string workerSha = sha256File(g.cliExe);
    const std::filesystem::path samplerExe = g.cliExe.parent_path() / "arcmesh_desktop_probe.exe";
    // Fixture simulation only when an internal test mode explicitly allowed it;
    // production runs the full preflight (hashed worker/sampler/PowerShell/script/
    // oneAPI + lease + idle) and fails closed on any gap.
    const bool fixtureSeam =
        g.fixtureSeamAllowed &&
        (!g.monitorLauncherOverride.empty() || !g.monitorScriptOverride.empty());
    std::string samplerSha;
    if (fixtureSeam) {
        // The stub monitor receipt always reports the synthetic sampler id, so the
        // fixture pin is always that id; real sampler hashing is production-only.
        samplerSha = std::string("stubSamplerSha256");
        std::wstring leaseErr;
        if (!acquireNamedMonitorLease(leaseErr)) {
            g.statusLeft = L"A770 launch rejected (lease): " + leaseErr + L"; fail closed";
            InvalidateRect(g.hwnd, nullptr, FALSE);
            return;
        }
        writeLeaseEvidence(candidate, workerSha, samplerSha);
    } else {
        MonitorPreflight pf;
        if (!runMonitorPreflight(candidate, true, pf)) {
            g.statusLeft = L"A770 launch rejected (preflight): " + pf.detail + L"; fail closed";
            InvalidateRect(g.hwnd, nullptr, FALSE);
            return;
        }
        samplerSha = pf.samplerSha;
        // A fresh production monitored job requires a separate healthy -NoWorkload
        // witness under the SAME real monitor/sampler pins (both idle and recovery
        // lanes healthy, owned exit, zero remaining worker processes) before
        // Align or Reconstruct is permitted. GetLastInputInfo alone is NOT a
        // two-lane witness. Fail closed without it.
        if (!witnessAdmitsJob(g.witnessDetail)) {
            g.statusLeft = L"A770 launch rejected (witness): " + g.witnessDetail +
                           L"; fail closed";
            InvalidateRect(g.hwnd, nullptr, FALSE);
            return;
        }
    }
    {
        std::ostringstream lj;
        lj << "{\"workload\":\"" << toUtf8(jsonEscape(align ? L"Align" : L"Reconstruct"))
           << "\",\"worker_args\":\"" << toUtf8(jsonEscape(workerArgsPin))
           << "\",\"worker_sha256\":\"" << workerSha << "\",\"sampler_sha256\":\"" << samplerSha
           << "\",\"worker_timeout_seconds\":" << g.pinnedWorkerTimeout
           << ",\"images\":\"" << toUtf8(jsonEscape(g.proj.imagesDir.wstring())) << "\"}";
        std::ofstream f(candidate / "launch.json", std::ios::trunc);
        f << lj.str();
    }

    if (g.monitorDryRun && !fixtureSeam) {
        // Bounded offline dev driver: write the exact argv/flag/hash manifest and
        // launch NOTHING (no worker, no probe, no GPU).
        std::ostringstream mj;
        mj << "{\"schema_version\":1,\"kind\":\"arcmesh_monitored_dry_run\",\"kind_label\":\""
           << toUtf8(kind) << "\",\"launcher\":\"" << toUtf8(jsonEscape(launcher.wstring()))
           << "\",\"argv\":[";
        for (std::size_t i = 0; i < args.size(); ++i) {
            if (i) {
                mj << ",";
            }
            mj << "\"" << toUtf8(jsonEscape(args[i])) << "\"";
        }
        mj << "],\"worker_args\":\"" << toUtf8(jsonEscape(workerArgsPin))
           << "\",\"worker_sha256\":\"" << workerSha << "\",\"sampler_sha256\":\""
           << samplerSha << "\",\"worker_timeout_seconds\":" << g.pinnedWorkerTimeout
           << ",\"witness_ok\":true,\"launched\":false}";
        std::ofstream f(candidate / "dry-run-manifest.json", std::ios::trunc);
        f << mj.str();
        g.statusLeft = L"dry-run: argv/flag/hash manifest written to " +
                       (candidate / "dry-run-manifest.json").wstring() + L"; nothing launched";
        InvalidateRect(g.hwnd, nullptr, FALSE);
        return;
    }

    if (runJob(kind, args, runDir / "gpu-monitored.log", launcher)) {
        // Mutable app fields are pinned only after the launch actually happened.
        g.lastJobKind = kind;
        g.lastJobOutputDir = align ? runDir / "align-gpu" : runDir;
        g.activeMonitorRoot = candidate;
        g.lastJobImages = g.proj.imagesDir;
        g.lastJobModel = g.proj.modelDir;
        g.pinnedWorkload = align ? L"Align" : L"Reconstruct";
        g.pinnedWorkerSha = workerSha;
        g.pinnedSamplerSha = samplerSha;
        g.lastJobAdoptDest.clear();
        if (align) {
            // An accepted monitored Align will publish a new model: any previous
            // monitored producer becomes stale.
            g.proj.geometryOrigin = ProjectState::GeometryOrigin::Cpu;
            g.proj.geometryHandoff = ProjectState::GeometryHandoff{};
        } else {
            // A monitored GPU producer is now pending: Texture/Export refuse until
            // its own receipt verifies (never a CPU remesh/resume into the run).
            g.proj.geometryOrigin = ProjectState::GeometryOrigin::Monitored;
            g.proj.geometryHandoff = ProjectState::GeometryHandoff{};
            g.proj.geometryHandoff.state = ProjectState::GeometryHandoff::State::Pending;
        }
    }
}

void onButton(int id)
{
    switch (id) {
    case BtnPhotos: onPhotos(); break;
    case BtnModel: onModel(); break;
    case BtnOpenRun: onOpenRun(); break;
    case BtnAlign: onAlign(); break;
    case BtnMesh: onMesh(); break;
    case BtnTexture: onTexture(); break;
    case BtnExport: onExport(L"preserve"); break;
    case BtnReadiness: onReadiness(); break;
    case BtnCancel: g.job.cancel(); g.statusLeft = L"cancelling owned worker…"; break;
    case BtnExportPreserve: onExport(L"preserve"); break;
    case BtnExportWatertight: onExport(L"watertight"); break;
    case BtnGpuMonitored: onGpuMonitored(false); break;
    case BtnGpuMonitoredAlign: onGpuMonitored(true); break;
    case BtnPhotosBuild: onPhotosBuild(); break;
    }
}

bool pointIn(const RECT& r, int x, int y)
{
    return x >= r.left && x < r.right && y >= r.top && y < r.bottom;
}

LRESULT CALLBACK wndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
    switch (msg) {
    case WM_CREATE: {
        g.hwnd = hwnd;
        g.fontUi = CreateFontW(-13, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                               OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                               DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
        g.fontBold = CreateFontW(-13, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                                 OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                                 DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
        g.fontHeader = CreateFontW(-11, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                                   OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                                   DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
        g.fontMono = CreateFontW(-12, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                                 OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                                 DEFAULT_PITCH | FF_DONTCARE, L"Consolas");
        RECT rc{};
        GetClientRect(hwnd, &rc);
        g.clientW = rc.right;
        g.clientH = rc.bottom;
        layout();
        SetTimer(hwnd, 1, 33, nullptr);
        return 0;
    }
    case WM_SIZE: {
        g.clientW = LOWORD(lParam);
        g.clientH = HIWORD(lParam);
        layout();
        g.viewport.invalidate();
        InvalidateRect(hwnd, nullptr, FALSE);
        return 0;
    }
    case WM_TIMER: {
        if (g.viewport.dirty()) {
            InvalidateRect(hwnd, &g.rcView, FALSE);
        }
        return 0;
    }
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(hwnd, &ps);
        drawFrame();
        BitBlt(dc, 0, 0, g.clientW, g.clientH, g.frameDC, 0, 0, SRCCOPY);
        EndPaint(hwnd, &ps);
        return 0;
    }
    case WM_LBUTTONDOWN: {
        const int x = GET_X_LPARAM(lParam), y = GET_Y_LPARAM(lParam);
        if (pointIn(g.rcView, x, y)) {
            SetCapture(hwnd);
            g.viewport.onMouseDown(x - g.rcView.left, y - g.rcView.top, true);
        }
        return 0;
    }
    case WM_RBUTTONDOWN: {
        const int x = GET_X_LPARAM(lParam), y = GET_Y_LPARAM(lParam);
        if (pointIn(g.rcView, x, y)) {
            SetCapture(hwnd);
            g.viewport.onMouseDown(x - g.rcView.left, y - g.rcView.top, false);
        }
        return 0;
    }
    case WM_LBUTTONUP:
    case WM_RBUTTONUP: {
        const int x = GET_X_LPARAM(lParam), y = GET_Y_LPARAM(lParam);
        if (GetCapture() == hwnd) {
            g.viewport.onMouseUp();
            ReleaseCapture();
            return 0;
        }
        if (msg == WM_LBUTTONUP) {
            for (const auto& b : g.buttons) {
                if (b.enabled && pointIn(b.rect, x, y)) {
                    onButton(b.id);
                    return 0;
                }
            }
            for (std::size_t i = 0; i < g.stageRows.size(); ++i) {
                if (pointIn(g.stageRows[i], x, y)) {
                    g.proj.selectedStage = static_cast<int>(i);
                    InvalidateRect(hwnd, nullptr, FALSE);
                    return 0;
                }
            }
        }
        return 0;
    }
    case WM_MOUSEMOVE: {
        if (GetCapture() == hwnd) {
            const int x = GET_X_LPARAM(lParam), y = GET_Y_LPARAM(lParam);
            g.viewport.onMouseMove(x - g.rcView.left, y - g.rcView.top);
            if (g.viewport.dirty()) {
                InvalidateRect(hwnd, &g.rcView, FALSE);
            }
        }
        return 0;
    }
    case WM_MOUSEWHEEL: {
        const int x = GET_X_LPARAM(lParam), y = GET_Y_LPARAM(lParam);
        POINT pt{x, y};
        ScreenToClient(hwnd, &pt);
        if (pointIn(g.rcView, pt.x, pt.y)) {
            g.viewport.onMouseWheel(pt.x - g.rcView.left, pt.y - g.rcView.top,
                                     GET_WHEEL_DELTA_WPARAM(wParam));
            InvalidateRect(hwnd, &g.rcView, FALSE);
        }
        return 0;
    }
    case WM_KEYDOWN: {
        if (g.viewport.onKeyDown(wParam)) {
            InvalidateRect(hwnd, &g.rcView, FALSE);
        }
        return 0;
    }
    case WM_WB_JOB_LINE: {
        auto* line = reinterpret_cast<std::wstring*>(lParam);
        appendLog(*line);
        delete line;
        return 0;
    }
    case WM_WB_JOB_DONE: {
        auto* result = reinterpret_cast<JobResult*>(lParam);
        if (result->cancelled) {
            g.statusLeft = L"Cancelled: " + result->label;
            g.statusProgress = L"cancelled · ETA: unknown";
        } else if (result->exitCode == 0) {
            g.statusLeft = L"Completed: " + result->label;
            g.statusProgress = L"done · ETA: unknown";
        } else {
            g.statusLeft = L"Failed (exit " + std::to_wstring(result->exitCode) + L"): " +
                           result->label;
            g.statusProgress = L"failed · ETA: unknown";
        }
        g.statusJob = L"no job";
        // Readiness is advisory and bound to the current model/photos. A failed or
        // cancelled worker exposes no previous advisory; a successful worker must
        // produce a fresh, typed report for these exact inputs or the UI says why
        // the advisory is unavailable. The Mesh action is never gated by this.
        std::wstring readinessStatus;
        if (g.lastJobKind == L"readiness") {
            if (result->cancelled) {
                g.proj.readiness = ProjectState::ReadinessState{};
                g.proj.readiness.note = L"cancelled";
            } else if (result->exitCode != 0) {
                g.proj.readiness = ProjectState::ReadinessState{};
                g.proj.readiness.note =
                    L"worker failed (exit " + std::to_wstring(result->exitCode) + L")";
                readinessStatus =
                    L"Readiness unavailable - worker failed (exit " +
                    std::to_wstring(result->exitCode) + L"); Mesh remains available";
            } else {
                const std::filesystem::path readinessRun =
                    g.lastJobOutputDir.empty() ? g.proj.runDir : g.lastJobOutputDir;
                const ReadinessReport report = readReadinessReport(readinessRun, g.proj);
                applyReadinessReport(report, g.proj);
                readinessStatus = readinessSummary(g.proj.readiness);
                if (readinessStatus.empty()) {
                    readinessStatus = L"Readiness unavailable - no advisory; Mesh remains available";
                }
            }
        }
        // Compute the outcome status first; reloadProjectViews() may set its own
        // error text, so the job outcome must be assigned AFTER the reload.
        std::wstring outcomeStatus;
        if (result->cancelled) {
            outcomeStatus = L"Cancelled: " + result->label;
        } else if (result->exitCode == 0) {
            outcomeStatus = L"Completed: " + result->label;
        } else {
            outcomeStatus = L"Failed (exit " + std::to_wstring(result->exitCode) + L"): " +
                            result->label;
        }
        // Monitored A770 outcome is parsed FIRST: publish decisions below must
        // never run before the strict per-job receipt is verified.
        const bool wasCancelled = result->cancelled;
        g.lastJobExitCode = result->exitCode;
        g.lastJobCancelled = wasCancelled;
        std::wstring monitoredStatus;
        const bool isMonitored = g.lastJobKind == L"gpu-monitored-reconstruct" ||
                                 g.lastJobKind == L"gpu-monitored-align" ||
                                 g.lastJobKind == L"gpu-monitored";
        if (isMonitored && !wasCancelled) {
            parseMonitorOutcome(g.activeMonitorRoot, g.lastMonitor, result->exitCode);
            const auto& m = g.lastMonitor;
            const std::string workerSha = sha256File(g.cliExe).substr(0, 12);
            const std::wstring hashes = L" samplerSha=" + m.samplerSha.substr(0, 8) +
                                        L" workerSha=" + toWide(workerSha);
            if (!m.parsed) {
                monitoredStatus = L"GPU monitored FAILED (missing/malformed receipt: " + m.detail +
                                  L"); prior model/export preserved";
            } else if (m.ok) {
                monitoredStatus = L"GPU monitored OK: " + m.detail + hashes +
                                  L" backend=dual-lane-monitor";
            } else {
                monitoredStatus = L"GPU monitored FAILED: " + m.detail + hashes +
                                  L" backend=dual-lane-monitor (fail closed; no CPU fallback)";
            }
            // Report the Mesh output of a verified monitored geometry-only
            // reconstruct; the run dir already backs normal Texture/Export.
            if (g.lastJobKind == L"gpu-monitored-reconstruct" && m.ok) {
                std::error_code ec;
                const auto meshPath = g.lastJobOutputDir / "mesh.ply";
                if (std::filesystem::exists(meshPath, ec)) {
                    monitoredStatus += L" | Mesh: " + meshPath.wstring() + L" (" +
                                       std::to_wstring(std::filesystem::file_size(meshPath, ec)) +
                                       L" bytes) — Texture/Export apply to this run";
                } else {
                    monitoredStatus += L" | Mesh output missing: " + meshPath.wstring();
                }
            }
        }
        // A successful Align (CPU or monitored GPU) publishes its own fresh
        // model into the UI — only after verified success (monitored: strict
        // receipt ok; CPU: exit 0), and only when the strict COLMAP reader
        // accepts the output and every registered image name exists in the
        // pinned input folder (exact inputs). A partial/invalid output keeps
        // the previous model, shown distinctly — no stale reuse.
        const bool isAlign = g.lastJobKind == L"align" || g.lastJobKind == L"gpu-monitored-align";
        bool alignPublished = false;
        std::wstring alignNote;
        if (isAlign && result->exitCode == 0 && !result->cancelled &&
            !(isMonitored && !g.lastMonitor.ok) && !g.lastJobImages.empty()) {
            std::size_t registered = 0, eligible = 0, omitted = 0;
            std::wstring vErr;
            if (validateAlignOutput(g.lastJobOutputDir, g.lastJobImages, registered, eligible,
                                    omitted, vErr)) {
                alignPublished = true;
                alignNote = L"Align published fresh model (" + std::to_wstring(registered) +
                            L"/" + std::to_wstring(eligible) + L" inputs registered";
                if (omitted > 0) {
                    alignNote += L", " + std::to_wstring(omitted) +
                                 L" eligible inputs omitted by the aligner";
                }
                alignNote += L")";
            } else {
                alignNote = L"Align output rejected (" + vErr +
                            L") — previous model kept (partial result, not reused)";
            }
        } else if (isAlign && !result->cancelled && result->exitCode == 0) {
            alignNote = L"Align not published (monitored receipt not ok or no pinned inputs)";
        }
        if (!alignNote.empty()) {
            monitoredStatus = monitoredStatus.empty() ? alignNote : monitoredStatus + L" | " + alignNote;
        }
        // Primary photos journey outcome: evaluated strictly from the pinned
        // output's photos.json (plus artifact/export/model verification)
        // BEFORE any project state moves. A verified publication rebinds
        // images/model/run to the new build; a refusal records its stage and
        // reason and leaves the previous run and verified export untouched.
        std::wstring photosStatus;
        if (g.lastJobKind == L"photos-build") {
            const PhotosEvaluation ev = evaluatePhotosOutput(
                g.lastJobPhotosOutput, g.lastJobPhotosImages, result->exitCode,
                result->cancelled, false);
            g.proj.photosBuild = ev.state;
            if (ev.state.published) {
                g.proj.imagesDir = g.lastJobPhotosImages;
                g.proj.modelDir = g.lastJobPhotosOutput / "model";
                g.proj.runDir = ev.state.runDir;
                g.proj.geometryOrigin = ProjectState::GeometryOrigin::Cpu;
                g.proj.geometryHandoff = ProjectState::GeometryHandoff{};
                g.proj.exportRunDir = ev.state.runDir;
                clearReadiness(); // readiness was tied to the previous inputs
                photosStatus = L"Photos build published (" + ev.state.policy +
                               L", CPU): textured object at " + ev.state.runDir.wstring() +
                               L" · GLB sha256 " +
                               toWide(ev.state.glbSha256.substr(0, 12)) + L"…";
            } else {
                photosStatus = L"Photos refused at " + ev.state.failedStage + L": " +
                               ev.state.reason;
                if (g.proj.exportState.hasVerified &&
                    g.proj.exportState.glbOnDiskMatchesVerified) {
                    photosStatus +=
                        L" (previous verified GLB unchanged at " +
                        g.proj.exportState.verifiedRunDir.wstring() + L")";
                } else {
                    photosStatus += L" (no GLB published)";
                }
            }
            g.lastJobPhotosOutput.clear(); // consumed: a stale completion cannot misread later
            g.lastJobPhotosImages.clear();
        }
        if (alignPublished) {
            g.proj.modelDir = g.lastJobOutputDir; // fresh matching model, exact inputs
            clearReadiness(); // readiness was tied to the old model
            // An accepted Align published a new model: any monitored producer is stale.
            g.proj.geometryOrigin = ProjectState::GeometryOrigin::Cpu;
            g.proj.geometryHandoff = ProjectState::GeometryHandoff{};
        }
        // Monitored-geometry handoff: declared ONLY from this job's own successful
        // monitored receipt with the producer artifacts/baseline verified against the
        // exact pinned model/images/run/job. Timeout, invalid receipt, incompatible
        // worker, CPU restoration, or model/photo changes leave it invalid.
        if (g.lastJobKind == L"gpu-monitored-reconstruct") {
            if (wasCancelled || result->exitCode != 0 || !g.lastMonitor.ok) {
                g.proj.geometryHandoff = ProjectState::GeometryHandoff{};
                g.proj.geometryHandoff.state = ProjectState::GeometryHandoff::State::Invalid;
                g.proj.geometryHandoff.invalidReason =
                    L"monitored receipt not ok or job did not complete (timeout/invalid receipt)";
            } else {
                g.proj.geometryHandoff =
                    verifyGeometryProducer(g.lastJobOutputDir, g.lastJobImages, g.lastJobModel,
                                           g.activeMonitorRoot, g.lastMonitor, g.pinnedWorkerSha);
            }
            if (!monitoredStatus.empty()) {
                if (g.proj.geometryHandoff.valid) {
                    monitoredStatus += L" | handoff: verified producer geometry " +
                                       toWide(g.proj.geometryHandoff.meshSha256.substr(0, 12)) +
                                       L"…";
                } else if (!g.proj.geometryHandoff.invalidReason.empty()) {
                    monitoredStatus += L" | handoff refused: " + g.proj.geometryHandoff.invalidReason;
                }
            }
        }
        delete result;
        reloadProjectViews();
        // Typed export result state: applied AFTER the scene/manifest reload, because
        // refreshSceneFromRun() re-reads the producer run and would otherwise clobber
        // an adopt destination's facts. Re-read the sidecar, re-hash the GLB, and
        // persist workbench-state.json so refusal/cancel/restart keep the exact
        // attempt next to the verified previous successful GLB. A monitored
        // reconstruct persists ONLY from its own verified attempt. An adopt job
        // reads/writes the facts of ITS OWN fresh destination, never the source.
        const bool adoptJob = !g.lastJobAdoptDest.empty();
        const std::filesystem::path adoptDest = g.lastJobAdoptDest;
        const std::filesystem::path factsRun = adoptJob ? adoptDest : g.proj.runDir;
        if (((g.lastJobKind == L"export" || g.lastJobKind == L"gpu-monitored" ||
              (adoptJob && g.lastJobKind == L"texture")) ||
             (g.lastJobKind == L"gpu-monitored-reconstruct" && g.lastMonitor.ok) ||
             (g.lastJobKind == L"photos-build" && g.proj.photosBuild.published)) &&
            !factsRun.empty()) {
            readExportFacts(factsRun, g.proj);
            writeExportState(factsRun, g.proj); // the destination's own attempt cache
            // Advance the displayed published result only on owned process success
            // + typed hash-verified pair + provenance pinned to the verified producer
            // (geometry_source/mesh). A refusal or mismatch leaves the previous
            // verified GLB in place.
            bool attemptPublished = !adoptJob;
            if (adoptJob) {
                attemptPublished = false;
                std::wstring why;
                if (g.proj.exportState.hasVerified && g.proj.exportState.glbOnDiskMatchesVerified &&
                    verifyAdoptPublication(adoptDest, g.proj.geometryHandoff, why)) {
                    g.proj.exportRunDir = adoptDest;
                    attemptPublished = true;
                } else if (!why.empty() && g.proj.exportState.hasVerified) {
                    // A hash-valid pair whose provenance is not this producer: keep
                    // the previous publication and say why this one is gated. A plain
                    // refusal has no verified pair and keeps the job-failure status.
                    monitoredStatus = monitoredStatus.empty()
                                          ? (L"adopt publication gated: " + why)
                                          : monitoredStatus + L" | adopt publication gated: " + why;
                }
                g.lastCompletedAdoptDest = adoptDest;
            }
            // A fresh dest that did not publish (refusal or gated pair) must not hide
            // the earlier verified asset: keep its policy/hash/fill visible and
            // overlay this destination's typed attempt.
            if (!attemptPublished && !g.proj.exportRunDir.empty()) {
                showExportFacts(factsRun, g.proj.exportRunDir, false, g.proj);
            }
        }
        if (adoptJob && !factsRun.empty()) {
            // Show the scene metrics of the asset the export inspector names: the
            // approved published destination when one exists, else this attempt's
            // destination. Never the producer's absent/previous bake numbers.
            const std::filesystem::path displayed =
                (g.proj.exportState.hasVerified && !g.proj.exportRunDir.empty())
                    ? g.proj.exportRunDir
                    : factsRun;
            readSceneMetrics(displayed, g.proj);
            std::wstring meshError;
            if (g.viewport.loadMesh(displayed / "mesh.ply", meshError)) {
                g.proj.meshTriangles = g.viewport.sourceTriangles;
            }
            updateSceneStatus();
        }
        // Job outcome is assigned after the reload so refresh errors cannot
        // clobber it; a monitored outcome replaces it when present.
        g.statusLeft = !monitoredStatus.empty()
                           ? monitoredStatus
                           : (!photosStatus.empty()
                                  ? photosStatus
                                  : (readinessStatus.empty() ? outcomeStatus : readinessStatus));
        g.lastJobAdoptDest.clear(); // consumed: a stale completion cannot misread later
        // NOTE: the named OS lease is held for the whole process lifecycle and is
        // released only at WM_DESTROY — one monitored-job process at a time.
        if (g.lastJobKind == L"gpu-monitored-align" ||
            g.lastJobKind == L"gpu-monitored-reconstruct") {
            g.witnessOk = false; // witness is single-use: next stage needs a new one
            g.witnessEpoch = 0.0;
        }
        layout();
        InvalidateRect(hwnd, nullptr, FALSE);
        return 0;
    }
    case WM_DESTROY: {
        releaseNamedMonitorLease();
        KillTimer(hwnd, 1);
        g.destroyed = true;
        PostQuitMessage(0);
        return 0;
    }
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

HWND createMainWindow(bool showNoActivate)
{
    WNDCLASSW wc{};
    wc.lpfnWndProc = wndProc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"ARCMeshW4Workbench";
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.hbrBackground = static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
    RegisterClassW(&wc);
    HWND hwnd = CreateWindowExW(0, wc.lpszClassName, L"ARC Mesh Workbench (W4)",
                                WS_OVERLAPPEDWINDOW, 40, 40, 1400, 900,
                                nullptr, nullptr, wc.hInstance, nullptr);
    if (hwnd && showNoActivate) {
        ShowWindow(hwnd, SW_SHOWNOACTIVATE);
    } else if (hwnd) {
        ShowWindow(hwnd, SW_SHOW);
    }
    return hwnd;
}

void pumpUntil(const std::function<bool()>& pred, int timeoutMs)
{
    MSG msg{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    while (!pred() && std::chrono::steady_clock::now() < deadline) {
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        Sleep(5);
    }
    while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
}

void pumpFor(int ms)
{
    pumpUntil([] { return false; }, ms);
}

// Full-chain product verification (opt-in test mode --fullchain-test): ONE fresh
// session from unordered RGB with NO loaded model, through the ordinary
// Photos/Align -> Mesh -> Texture -> Preserve gaps handlers, to a published
// GLB, plus a true reopen. Product handlers are used unchanged; workflow
// stages are never invoked as direct CLI calls from here. Test-mode only:
// explicit fresh --out, validated inputs before any dir creation or probe,
// checked copies, typed JSON readers, and bounded cancellation of the owned
// job on any stage timeout.
int runFullchainTest(const std::filesystem::path& outDir, const std::filesystem::path& cli,
                     const std::filesystem::path& imagesSrc)
{
    // Explicit fresh --out under caller authority: no hidden default root, and
    // a reused/non-empty output directory fails early without being touched.
    if (outDir.empty()) {
        std::fprintf(stderr, "--fullchain-test requires an explicit fresh --out directory\n");
        return 1;
    }
    {
        std::error_code ec;
        const bool exists = std::filesystem::exists(outDir, ec);
        if (ec) {
            std::fprintf(stderr, "--fullchain-test: cannot stat --out: %s\n", ec.message().c_str());
            return 1;
        }
        if (exists) {
            if (!std::filesystem::is_directory(outDir, ec) || ec) {
                std::fprintf(stderr, "--fullchain-test: --out is not a directory\n");
                return 1;
            }
            std::error_code ec2;
            const bool empty = std::filesystem::directory_iterator(outDir, ec2) ==
                               std::filesystem::directory_iterator();
            if (ec2 || !empty) {
                std::fprintf(stderr,
                             "--fullchain-test: --out exists and is not empty (refusing to reuse "
                             "or overwrite): %s\n",
                             toUtf8(outDir.wstring()).c_str());
                return 1;
            }
        }
    }
    // Input validation BEFORE creating output dirs or probing the CLI: select
    // eight real supported photo files (same extension set as countPhotos).
    std::vector<std::filesystem::path> photos;
    auto failReceipt = [&](const char* error) -> int {
        std::filesystem::create_directories(outDir);
        std::ofstream out(outDir / "fullchain-test.json", std::ios::trunc);
        out << "{\"fullchain_test\":\"arcmesh_workbench w4 fullchain\",\"checks\":[],\"passed\":0,"
               "\"total\":0,\"error\":\""
            << error << "\"}";
        return 1;
    };
    {
        std::error_code ec;
        if (imagesSrc.empty() || !std::filesystem::is_directory(imagesSrc, ec) || ec) {
            return failReceipt("--images <unordered RGB dir> required and must be a directory");
        }
        for (const auto& e : std::filesystem::directory_iterator(imagesSrc, ec)) {
            if (ec) {
                break;
            }
            if (!e.is_regular_file()) {
                continue;
            }
            std::wstring ext = e.path().extension().wstring();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::towlower);
            if (ext == L".png" || ext == L".jpg" || ext == L".jpeg" || ext == L".tif" ||
                ext == L".tiff" || ext == L".bmp") {
                photos.push_back(e.path());
            }
        }
        if (ec) {
            return failReceipt("--images directory read failed");
        }
        std::sort(photos.begin(), photos.end());
        if (photos.size() < 8) {
            return failReceipt("fewer than 8 supported photos in --images");
        }
        photos.resize(8);
    }

    ensureCliRuntimeOnPath();
    std::filesystem::create_directories(outDir / "shots");
    std::filesystem::create_directories(outDir / "runs");
    g.cliExe = cli;
    g.defaultRunRoot = outDir / "runs";
    g.optViews = L"1,2";   // bounded dev views keep the CPU run short
    g.optPlanes = L"16";
    probeCliCapabilities();

    std::vector<std::string> checks;
    int passed = 0;
    auto flushJson = [&] {
        std::ostringstream json;
        json << "{\"fullchain_test\":\"arcmesh_workbench w4 fullchain\",\"cli\":\""
             << toUtf8(jsonEscape(cli.wstring())) << "\",\"checks\":[";
        for (std::size_t i = 0; i < checks.size(); ++i) {
            if (i) {
                json << ",";
            }
            json << checks[i];
        }
        json << "],\"passed\":" << passed << ",\"total\":" << checks.size() << "}";
        std::ofstream out(outDir / "fullchain-test.json", std::ios::trunc);
        out << json.str(); // rewritten after every check: partial evidence survives a crash
    };
    auto check = [&](const char* name, bool ok, const std::string& detail) {
        std::ostringstream c;
        c << "{\"name\":\"" << name << "\",\"ok\":" << (ok ? "true" : "false")
          << ",\"detail\":\"" << toUtf8(jsonEscape(toWide(detail))) << "\"}";
        checks.push_back(c.str());
        if (ok) {
            ++passed;
        }
        flushJson();
    };
    // Bounded stage wait: on timeout, cancel the owned job and drain it before
    // any later stage may start.
    auto waitJob = [&](int timeoutMs) -> bool {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        while (g.job.running() && std::chrono::steady_clock::now() < deadline) {
            pumpFor(20);
        }
        if (g.job.running()) {
            g.job.cancel();
            pumpUntil([&] { return !g.job.running(); }, 30000);
            return false;
        }
        return true;
    };
    auto stageSucceeded = [&](const wchar_t* name) -> bool {
        for (const auto& st : g.proj.stages) {
            if (st.name == name && st.status == L"succeeded") {
                return true;
            }
        }
        return false;
    };

    // Checked copies of the eight selected photos into a fresh photos8
    // (copy_options::none: never overwrite an existing file).
    const std::filesystem::path photos8 = outDir / "photos8";
    std::filesystem::create_directories(photos8);
    {
        bool copiesOk = true;
        std::string copyErr;
        for (const auto& src : photos) {
            std::error_code ec;
            std::filesystem::copy_file(src, photos8 / src.filename(),
                                       std::filesystem::copy_options::none, ec);
            if (ec) {
                copiesOk = false;
                copyErr += toUtf8(src.filename().wstring()) + ": " + ec.message() + "; ";
            }
        }
        check("photos-copied-checked", copiesOk,
              "copied=" + std::to_string(photos.size()) + " into fresh photos8" +
                  (copyErr.empty() ? "" : " err=" + copyErr));
    }

    HWND hwnd = createMainWindow(true);
    check("window-created", hwnd != nullptr,
          hwnd ? "SW_SHOWNOACTIVATE window" : "CreateWindowEx failed");
    pumpFor(300);
    capturePng(outDir / "shots" / "01-empty.png");
    check("cli-cpu-capabilities",
          g.cliUsable && g.cliHasDevice && g.cliHasGeometryOnly && g.cliHasExportPolicy,
          std::string("cliUsable=") + (g.cliUsable ? "1" : "0") + " device=" +
              (g.cliHasDevice ? "1" : "0") + " geometryOnly=" + (g.cliHasGeometryOnly ? "1" : "0") +
              " exportPolicy=" + (g.cliHasExportPolicy ? "1" : "0"));

    // Fresh session: unordered RGB only, NO loaded model.
    check("session-starts-without-model", g.proj.modelDir.empty(),
          "modelDir empty at session start");
    g.proj.imagesDir = photos8;
    g.proj.projectName = photos8.filename().wstring();
    g.proj.photoCount = countPhotos(photos8, g.proj.photoError);
    reloadProjectViews();
    pumpFor(200);
    capturePng(outDir / "shots" / "02-photos-only.png");
    check("photos-loaded-no-model",
          g.proj.photoCount == 8 && g.proj.photoError.empty() && g.proj.modelDir.empty(),
          "photos=" + std::to_string(g.proj.photoCount) + " photoError=\"" +
              toUtf8(jsonEscape(g.proj.photoError)) + "\" modelDirEmpty=" +
              std::string(g.proj.modelDir.empty() ? "1" : "0"));

    // Ordinary Align handler: frozen CPU policy (opencv extractor/verifier/pnp,
    // deferred triangulation, joint-calib, rank-common focal search).
    onAlign();
    check("align-action-started", g.job.running(), "Align handler started the owned CPU worker");
    const bool alignDone = waitJob(240000);
    const std::filesystem::path runDir = g.proj.runDir;
    const std::filesystem::path alignOut = g.lastJobOutputDir;
    const bool alignOk = alignDone && !runDir.empty() &&
                         std::filesystem::exists(alignOut / "cameras.txt") &&
                         std::filesystem::exists(alignOut / "images.txt") &&
                         std::filesystem::exists(alignOut / "points3D.txt");
    check("align-completed-artifacts", alignOk,
          "cameras.txt sha256=" +
              (std::filesystem::exists(alignOut / "cameras.txt")
                   ? sha256File(alignOut / "cameras.txt").substr(0, 16)
                   : std::string("none")) +
              " runDir=" + toUtf8(runDir.wstring()) + " status=\"" +
              toUtf8(jsonEscape(g.statusLeft)) + "\"" + (alignDone ? "" : " TIMEOUT-CANCELLED"));
    // Exactly eight registered image records with names matching the pinned
    // input folder, through the native COLMAP model loader.
    bool eightRegistered = false;
    std::string regDetail;
    {
        std::size_t registered = 0, eligible = 0, omitted = 0;
        std::wstring vErr;
        const bool v = validateAlignOutput(alignOut, photos8, registered, eligible, omitted, vErr);
        bool namesOk = false;
        std::size_t modelImages = 0;
        try {
            const arcmesh::ColmapModel m = arcmesh::loadColmapTextModel(alignOut);
            modelImages = m.images.size();
            namesOk = modelImages == 8;
            std::error_code ec;
            for (const auto& [id, image] : m.images) {
                if (namesOk && !std::filesystem::exists(photos8 / image.name, ec)) {
                    namesOk = false;
                }
            }
        } catch (...) {
            namesOk = false;
        }
        eightRegistered = v && registered == 8 && eligible == 8 && omitted == 0 && namesOk;
        regDetail = "validate=" + std::string(v ? "1" : "0") + " registered=" +
                    std::to_string(registered) + " eligible=" + std::to_string(eligible) +
                    " omitted=" + std::to_string(omitted) + " modelImages=" +
                    std::to_string(modelImages) + " namesInInputFolder=" +
                    std::string(namesOk ? "1" : "0") + " err=\"" + toUtf8(jsonEscape(vErr)) + "\"";
    }
    check("align-publishes-own-model-8of8",
          eightRegistered && g.proj.modelDir == alignOut && g.proj.cameraCount == 8,
          regDetail + " modelDir=" + toUtf8(g.proj.modelDir.wstring()) + " cams=" +
              std::to_string(g.proj.cameraCount));
    pumpFor(200);
    capturePng(outDir / "shots" / "03-align-done.png");

    // Ordinary Mesh handler (reconstruct --device cpu --geometry-only).
    onMesh();
    check("mesh-action-started", g.job.running(), "Mesh handler started worker");
    const bool meshDone = waitJob(240000);
    const std::filesystem::path meshArtifact = runDir / "mesh.ply";
    const bool meshOk = std::filesystem::exists(meshArtifact) &&
                        std::filesystem::file_size(meshArtifact) > 0;
    readManifest(runDir, g.proj);
    std::wstring meshErr;
    const bool viewOk = meshOk && g.viewport.loadMesh(meshArtifact, meshErr);
    reloadProjectViews();
    pumpFor(200);
    capturePng(outDir / "shots" / "04-mesh-done.png");
    // Conclusive transition: worker exited Completed AND the manifest records
    // the extract stage as succeeded.
    check("mesh-cpu-success",
          meshDone && meshOk && g.proj.manifestOk && stageSucceeded(L"extract") &&
              g.statusLeft.find(L"Completed") == 0,
          "mesh.ply bytes=" +
              std::to_string(std::filesystem::exists(meshArtifact)
                                 ? std::filesystem::file_size(meshArtifact)
                                 : 0) +
              " sha256=" +
              (meshOk ? sha256File(meshArtifact).substr(0, 16) : std::string("none")) +
              " stages=" + std::to_string(g.proj.stages.size()) + " manifestOk=" +
              std::string(g.proj.manifestOk ? "1" : "0") + " extractSucceeded=" +
              std::string(stageSucceeded(L"extract") ? "1" : "0") + " status=\"" +
              toUtf8(jsonEscape(g.statusLeft)) + "\"" + (meshDone ? "" : " TIMEOUT-CANCELLED"));
    check("mesh-viewport-preview", viewOk && g.viewport.sourceTriangles > 0,
          "sourceTris=" + std::to_string(g.viewport.sourceTriangles) + " displayedTris=" +
              std::to_string(g.viewport.displayedTriangles) +
              " (viewport display cap kMaxDisplayTriangles=120000)");

    // Ordinary Texture handler (full pipeline, preserve policy, CPU).
    onTexture();
    check("texture-action-started", g.job.running(), "Texture handler started worker");
    const bool texDone = waitJob(280000);
    const std::filesystem::path glb = runDir / "model.glb";
    const std::filesystem::path exportJson = runDir / "export.json";
    const bool glbOk = std::filesystem::exists(glb) && std::filesystem::file_size(glb) > 0;
    const std::string glbSha = glbOk ? sha256File(glb) : std::string();
    readManifest(runDir, g.proj);
    readExportFacts(runDir, g.proj);
    // Typed export.json: whole-object parse, boolean ok, supported policy,
    // 64-hex glb_sha256 equal to the on-disk GLB hash.
    bool exportTypedOk = false;
    {
        bool rok = false;
        const std::string et = readTextFile(exportJson, rok);
        JsonValue doc;
        bool ok = false;
        if (rok && parseObject(et, doc) && boolMember(doc, "ok", ok)) {
            const std::string pol = stringMember(doc, "policy");
            const std::string sha = stringMember(doc, "glb_sha256");
            exportTypedOk = ok && isSupportedPolicy(pol) && isSha256Text(sha) && sha == glbSha;
        }
    }
    // Typed texture.json metrics (actual count-derived coverage).
    double coverage = -1.0;
    long long obsTex = -1, triTex = -1, bakeViews = -1;
    {
        bool rok = false;
        const std::string t = readTextFile(runDir / "texture.json", rok);
        JsonValue doc;
        if (rok && parseObject(t, doc)) {
            if (const JsonValue* m = doc.member("metrics")) {
                if (const JsonValue* c = m->member("triangle_coverage_fraction");
                    c && c->kind == JsonValue::Kind::number) {
                    coverage = c->number;
                }
                if (const JsonValue* c = m->member("observed_texels");
                    c && c->kind == JsonValue::Kind::number) {
                    obsTex = static_cast<long long>(c->number);
                }
                if (const JsonValue* c = m->member("triangle_texels");
                    c && c->kind == JsonValue::Kind::number) {
                    triTex = static_cast<long long>(c->number);
                }
            }
            if (const JsonValue* v = doc.member("views")) {
                if (const JsonValue* c = v->member("count"); c && c->kind == JsonValue::Kind::number) {
                    bakeViews = static_cast<long long>(c->number);
                }
            }
        }
    }
    // Own-model identity: typed model.json must reference THIS session's align.
    std::string modelPath, modelDigest;
    {
        bool rok = false;
        const std::string mt = readTextFile(runDir / "model.json", rok);
        JsonValue doc;
        if (rok && parseObject(mt, doc)) {
            modelPath = stringMember(doc, "model");
            modelDigest = stringMember(doc, "digest");
        }
        std::string b = toUtf8(alignOut.wstring());
        for (auto& ch : modelPath) if (ch == '\\') ch = '/';
        for (auto& ch : b) if (ch == '\\') ch = '/';
        if (modelPath != b) {
            modelDigest.clear();
        }
    }
    reloadProjectViews();
    pumpFor(200);
    capturePng(outDir / "shots" / "05-texture-done.png");
    check("texture-glb-artifact",
          texDone && glbOk && exportTypedOk && g.proj.manifestOk && stageSucceeded(L"bake") &&
              stageSucceeded(L"atlas") && stageSucceeded(L"export") &&
              g.statusLeft.find(L"Completed") == 0,
          "glb_bytes=" +
              std::to_string(std::filesystem::exists(glb) ? std::filesystem::file_size(glb) : 0) +
              " sha256=" + glbSha.substr(0, 16) + " export.json typedOk=" +
              std::string(exportTypedOk ? "1" : "0") + " shaMatchesDisk=" +
              std::string(glbSha.size() == 64 && exportTypedOk ? "1" : "0") + " bake/atlas/export=" +
              std::string(stageSucceeded(L"bake") && stageSucceeded(L"atlas") &&
                                  stageSucceeded(L"export")
                              ? "succeeded"
                              : "not-succeeded") +
              " status=\"" + toUtf8(jsonEscape(g.statusLeft)) + "\"" +
              (texDone ? "" : " TIMEOUT-CANCELLED"));
    check("real-observed-texture-coverage", coverage > 0.0 && obsTex > 0 && triTex > 0,
          "triangle_coverage=" + std::to_string(coverage) + " observed_texels=" +
              std::to_string(obsTex) + "/" + std::to_string(triTex) +
              " bakeViews=" + std::to_string(bakeViews));
    check("own-model-identity", !modelDigest.empty(),
          "model.json model=" + modelPath + " digest=" + modelDigest +
              " (matches this session's align output)");
    check("nonblocking-deferred-status", !g.job.running() && !g.statusLeft.empty(),
          "worker joined; status=\"" + toUtf8(jsonEscape(g.statusLeft)) +
              "\" (outcomes surface deferred in the status line, no modal block)");

    // Ordinary Preserve gaps export handler on the same run.
    onExport(L"preserve");
    check("preserve-action-started", g.job.running(), "Preserve gaps handler started worker");
    const bool expDone = waitJob(150000);
    const std::string glbSha2 = sha256File(glb);
    bool exportTypedOk2 = false;
    {
        bool rok = false;
        const std::string et = readTextFile(exportJson, rok);
        JsonValue doc;
        bool ok = false;
        if (rok && parseObject(et, doc) && boolMember(doc, "ok", ok)) {
            const std::string pol = stringMember(doc, "policy");
            const std::string sha = stringMember(doc, "glb_sha256");
            exportTypedOk2 = ok && pol == "preserve" && isSha256Text(sha) && sha == glbSha2;
        }
    }
    readExportFacts(runDir, g.proj);
    reloadProjectViews();
    pumpFor(200);
    capturePng(outDir / "shots" / "06-preserve-gaps.png");
    check("preserve-publishes-matching-pair",
          expDone && glbOk && glbSha2 == glbSha && exportTypedOk2 &&
              g.proj.exportState.hasVerified && g.proj.exportState.glbOnDiskMatchesVerified &&
              g.statusLeft.find(L"Completed") == 0,
          "glb sha256=" + glbSha2 + " stableAcrossExport=" + (glbSha2 == glbSha ? "1" : "0") +
              " export.json typed preserve/ok/sha==disk=" + std::string(exportTypedOk2 ? "1" : "0") +
              " hasVerified=" + std::string(g.proj.exportState.hasVerified ? "1" : "0") +
              " glbOnDiskMatchesVerified=" +
              std::string(g.proj.exportState.glbOnDiskMatchesVerified ? "1" : "0") + " status=\"" +
              toUtf8(jsonEscape(g.statusLeft)) + "\"" + (expDone ? "" : " TIMEOUT-CANCELLED"));

    // True reopen (process-restart equivalent): fresh ProjectState, manifest +
    // persisted workbench-state.json, GLB re-hashed against the verified record.
    ProjectState reopened;
    reopened.runDir = runDir;
    const bool manifestOk = readManifest(runDir, reopened);
    readExportFacts(runDir, reopened);
    bool stateFileOk = false;
    {
        bool ok = false;
        const std::string st = readTextFile(runDir / "workbench-state.json", ok);
        stateFileOk = ok && st.find("\"present\":true") != std::string::npos;
    }
    reloadProjectViews();
    pumpFor(200);
    capturePng(outDir / "shots" / "07-reopened.png");
    check("reopen-verifies-published-pair",
          manifestOk && reopened.exportKnown && !reopened.stages.empty() &&
              reopened.exportState.hasVerified &&
              reopened.exportState.glbOnDiskMatchesVerified &&
              !reopened.exportState.invalidated && stateFileOk &&
              reopened.exportState.verifiedGlbSha256 == glbSha2,
          "stages=" + std::to_string(reopened.stages.size()) + " verifiedPolicy=" +
              toUtf8(reopened.exportState.verifiedPolicy) + " verifiedSha=" +
              reopened.exportState.verifiedGlbSha256.substr(0, 12) +
              " glbMatches=1 invalidated=0 stateFile=" + std::string(stateFileOk ? "1" : "0"));

    SendMessageW(hwnd, WM_CLOSE, 0, 0);
    pumpFor(300);
    check("window-close-clean", g.destroyed, g.destroyed ? "WM_DESTROY ran" : "WM_DESTROY missing");
    flushJson();
    return passed == static_cast<int>(checks.size()) ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Self-test: independently replayable build/fixture/self-test evidence.
// ---------------------------------------------------------------------------

int runSelfTest(const std::filesystem::path& outDir, const std::filesystem::path& cli,
                const std::filesystem::path& fixture, const std::filesystem::path& meshPly)
{
    ensureCliRuntimeOnPath();
    std::filesystem::create_directories(outDir / "shots");
    std::filesystem::create_directories(outDir / "runs");
    g.cliExe = cli;
    g.defaultRunRoot = outDir / "runs";
    probeCliCapabilities(); // jobs are refused until the CLI is proven usable

    std::vector<std::string> checks;
    int passed = 0;
    auto flushJson = [&] {
        std::ostringstream json;
        json << "{\"self_test\":\"arcmesh_workbench w4\",\"checks\":[";
        for (std::size_t i = 0; i < checks.size(); ++i) {
            if (i) {
                json << ",";
            }
            json << checks[i];
        }
        json << "],\"passed\":" << passed << ",\"total\":" << checks.size() << "}";
        std::ofstream out(outDir / "self-test.json", std::ios::trunc);
        out << json.str(); // rewritten after every check: partial evidence survives a crash
    };
    auto check = [&](const char* name, bool ok, const std::string& detail) {
        std::ostringstream c;
        c << "{\"name\":\"" << name << "\",\"ok\":" << (ok ? "true" : "false")
          << ",\"detail\":\"" << toUtf8(jsonEscape(toWide(detail))) << "\"}";
        checks.push_back(c.str());
        if (ok) {
            ++passed;
        }
        flushJson();
    };

    HWND hwnd = createMainWindow(true);
    check("window-created", hwnd != nullptr, hwnd ? "SW_SHOWNOACTIVATE window" : "CreateWindowEx failed");
    pumpFor(300);
    capturePng(outDir / "shots" / "01-empty.png");
    check("shot-empty", std::filesystem::exists(outDir / "shots" / "01-empty.png"), "01-empty.png");

    // Real RGB development fixture (W2 dev): registered cameras from its model.
    g.proj.imagesDir = fixture / "images";
    g.proj.modelDir = fixture / "model";
    g.proj.projectName = fixture.filename().wstring();
    std::wstring camError;
    const bool cams = g.viewport.loadCameras(g.proj.modelDir, camError);
    try {
        const arcmesh::ColmapModel model = arcmesh::loadColmapTextModel(g.proj.modelDir);
        g.proj.cameraCount = model.images.size();
    } catch (...) {
    }
    g.proj.photoCount = countPhotos(g.proj.imagesDir, g.proj.photoError);
    reloadProjectViews();
    pumpFor(200);
    capturePng(outDir / "shots" / "02-cameras.png");
    check("registered-cameras", cams && g.proj.cameraCount > 0,
          "cameras=" + std::to_string(g.proj.cameraCount) + " photos=" +
              std::to_string(g.proj.photoCount));

    // Real mesh artifact (W1 dev run) in the viewport.
    bool meshOk = false;
    if (!meshPly.empty() && std::filesystem::exists(meshPly)) {
        std::wstring meshError;
        meshOk = g.viewport.loadMesh(meshPly, meshError);
        pumpFor(200);
        capturePng(outDir / "shots" / "03-mesh.png");
        check("mesh-loaded", meshOk,
              "sourceTris=" + std::to_string(g.viewport.sourceTriangles) +
                  " displayedTris=" + std::to_string(g.viewport.displayedTriangles) +
                  (meshOk ? "" : " err=" + toUtf8(meshError)));
    } else {
        check("mesh-loaded", false, "no mesh fixture path given");
    }

    // Blank-viewport gate: raw Viewport::render output, no GDI involved. The
    // render must rasterize triangles and write a real number of pixels.
    {
        const int vw = std::max(1L, static_cast<long>(g.rcView.right - g.rcView.left));
        const int vh = std::max(1L, static_cast<long>(g.rcView.bottom - g.rcView.top));
        std::vector<std::uint32_t> raw;
        g.viewport.render(static_cast<std::uint32_t>(vw), static_cast<std::uint32_t>(vh), raw);
        std::size_t nonBg = 0;
        for (const std::uint32_t px : raw) {
            if (px != 0xFF17181Cu) {
                ++nonBg;
            }
        }
        check("viewport-render-pixels",
              g.viewport.lastStats.trianglesRasterized > 0 && nonBg > 500,
              "trisRasterized=" + std::to_string(g.viewport.lastStats.trianglesRasterized) +
                  " pixelsWritten=" + std::to_string(g.viewport.lastStats.pixelsWritten) +
                  " nonBg=" + std::to_string(nonBg) + " displayed=" +
                  std::to_string(g.viewport.displayedTriangles) + "/" +
                  std::to_string(g.viewport.sourceTriangles));
    }

    // Resize, keyboard focus, fit key.
    const double distBefore = g.viewport.distance();
    SetWindowPos(hwnd, nullptr, 40, 40, 1000, 640, SWP_NOZORDER | SWP_NOACTIVATE);
    pumpFor(200);
    capturePng(outDir / "shots" / "04-resized.png");
    SetFocus(hwnd);
    const bool focused = GetFocus() == hwnd;
    SendMessageW(hwnd, WM_KEYDOWN, 'F', 0);
    pumpFor(100);
    const double distAfter = g.viewport.distance();
    // SetWindowPos used the outer 1000 px; the client area shrinks by the frame.
    check("resize", g.clientW > 900 && g.clientW < 1000,
          "clientW=" + std::to_string(g.clientW) + " (outer 1000)");
    check("keyboard-focus", focused, focused ? "GetFocus==hwnd" : "focus elsewhere");
    check("fit-key", distAfter > 0.0,
          "dist " + std::to_string(distBefore) + " -> " + std::to_string(distAfter));
    SetWindowPos(hwnd, nullptr, 40, 40, 1400, 900, SWP_NOZORDER | SWP_NOACTIVATE);
    pumpFor(200);

    // Bounded CPU job #1 and #2 via the supported CLI (sequential reuse of the
    // single owned worker slot): analytic fixture mesh, native Windows exit 0.
    const std::filesystem::path meshOut = outDir / "runs" / "fixture-sphere.ply";
    const std::filesystem::path log1 = outDir / "runs" / "extract1.log";
    const std::vector<std::wstring> extractArgs = {L"extract", L"--shape", L"sphere",
                                                    L"--resolution", L"24", L"--output",
                                                    meshOut.wstring(), L"--json"};
    const bool started = g.job.start(hwnd, g.cliExe, extractArgs, log1, L"extract");
    check("job-start", started,
          std::string("started=") + (started ? "1" : "0") + " lastError=" +
              std::to_string(g.job.lastError()) + " cli=" + toUtf8(g.cliExe.wstring()));
    const bool dup = g.job.start(hwnd, g.cliExe, {L"doctor"}, outDir / "runs" / "dup.log", L"dup");
    check("duplicate-job-refused", started && !dup,
          dup ? "duplicate was started" : "second start refused while running");
    pumpUntil([&] { return !g.job.running(); }, 60000);
    const bool extractOk = std::filesystem::exists(meshOut) &&
                           std::filesystem::file_size(meshOut) > 0;
    check("job-completed-artifacts", extractOk,
          "ply sha256=" + sha256File(meshOut).substr(0, 16) + " bytes=" +
              std::to_string(std::filesystem::file_size(meshOut)) + " logBytes=" +
              std::to_string(std::filesystem::file_size(log1)) + " status=\"" +
              toUtf8(g.statusLeft) + "\"");
    const std::filesystem::path log1b = outDir / "runs" / "extract2.log";
    const bool startedB = g.job.start(hwnd, g.cliExe, extractArgs, log1b, L"extract#2");
    pumpUntil([&] { return !g.job.running(); }, 60000);
    check("job-twice-sequential", startedB && extractOk,
          "second run after join, status=\"" + toUtf8(g.statusLeft) + "\"");
    capturePng(outDir / "shots" / "05-job-done.png");

    // Real normal action chain on an 8-image subset of the real RGB W2 fixture
    // (fresh copy under the D: evidence dir): the Align button handler runs the
    // frozen CPU policy and publishes its own model into the UI.
    const std::filesystem::path photos8 = outDir / "photos8";
    std::filesystem::create_directories(photos8);
    {
        std::vector<std::filesystem::path> images;
        std::error_code ec;
        for (const auto& e : std::filesystem::directory_iterator(g.proj.imagesDir, ec)) {
            if (e.is_regular_file()) {
                images.push_back(e.path());
            }
        }
        std::sort(images.begin(), images.end());
        for (std::size_t i = 0; i < images.size() && i < 8; ++i) {
            std::filesystem::copy_file(images[i], photos8 / images[i].filename(),
                                       std::filesystem::copy_options::overwrite_existing, ec);
        }
    }
    g.proj.imagesDir = photos8;
    g.proj.photoCount = countPhotos(photos8, g.proj.photoError);
    onAlign(); // the real Align action
    check("align-job-start", g.job.running(), "Align action started the frozen CPU worker");
    const bool dup2 = g.job.start(hwnd, g.cliExe, {L"doctor"}, outDir / "runs" / "dup2.log", L"dup");
    check("duplicate-job-refused-2", !dup2, "refused while align running");
    pumpFor(4000);
    capturePng(outDir / "shots" / "06-align-running.png");
    pumpUntil([&] { return !g.job.running(); }, 220000);
    const std::filesystem::path alignOut = g.lastJobOutputDir;
    const std::filesystem::path alignLog = g.proj.runDir / "align.log";
    const bool alignOk = std::filesystem::exists(alignOut / "cameras.txt") &&
                         std::filesystem::exists(alignOut / "images.txt");
    check("align-completed-artifacts", alignOk,
          "cameras.txt sha256=" + sha256File(alignOut / "cameras.txt").substr(0, 16) +
              " logBytes=" + std::to_string(std::filesystem::file_size(alignLog)) +
              " status=" + toUtf8(jsonEscape(g.statusLeft)));
    const bool published = g.proj.modelDir == alignOut && g.proj.cameraCount > 0;
    check("align-publishes-model", published,
          "modelDir=" + toUtf8(g.proj.modelDir.wstring()) + " cams=" +
              std::to_string(g.proj.cameraCount));
    capturePng(outDir / "shots" / "07-align-done.png");

    // Mesh action on the published model: genuine CPU reconstruct, bounded.
    onMesh(); // the real Mesh action (reconstruct --device cpu --geometry-only)
    pumpUntil([&] { return !g.job.running(); }, 240000);
    const std::filesystem::path meshArtifact = g.proj.runDir / "mesh.ply";
    const bool meshJobOk = std::filesystem::exists(meshArtifact) &&
                           std::filesystem::file_size(meshArtifact) > 0;
    readManifest(g.proj.runDir, g.proj);
    check("mesh-cpu-success", meshJobOk && g.proj.manifestOk,
          "mesh.ply bytes=" +
              std::to_string(std::filesystem::exists(meshArtifact)
                                 ? std::filesystem::file_size(meshArtifact)
                                 : 0) +
              " sha256=" + sha256File(meshArtifact).substr(0, 16) + " stages=" +
              std::to_string(g.proj.stages.size()) + " status=" + toUtf8(jsonEscape(g.statusLeft)));
    reloadProjectViews();
    pumpFor(200);
    capturePng(outDir / "shots" / "07b-mesh-done.png");

    // Failure path: align against a missing folder must report Failed, with the
    // log file present even when the worker wrote nothing.
    const std::filesystem::path badLog = outDir / "runs" / "align-fail.log";
    const bool failStarted = g.job.start(hwnd, g.cliExe,
                                         {L"align", L"--images", (outDir / "no-such-dir").wstring(),
                                          L"--output", (outDir / "runs" / "align-fail").wstring(),
                                          L"--device", L"cpu", L"--json"},
                                         badLog, L"align(fail)");
    pumpUntil([&] { return !g.job.running(); }, 60000);
    const bool failSeen = failStarted && g.statusLeft.find(L"Failed") == 0;
    check("failure-status-honest", failSeen,
          "status=\"" + toUtf8(g.statusLeft) + "\" logExists=" +
              (std::filesystem::exists(badLog) ? "1" : "0") + " logBytes=" +
              std::to_string(std::filesystem::exists(badLog) ? std::filesystem::file_size(badLog) : 0));

    // Cancellation scoped to the owned worker (a second frozen align run).
    const std::filesystem::path cancelOut = outDir / "runs" / "align-cancel";
    const std::filesystem::path cancelLog = outDir / "runs" / "align-cancel.log";
    const bool cancelStarted = g.job.start(hwnd, g.cliExe,
                                           {L"align", L"--images", photos8.wstring(),
                                            L"--output", cancelOut.wstring(), L"--device", L"cpu",
                                            L"--extractor", L"opencv", L"--verifier", L"opencv",
                                            L"--pnp-solver", L"opencv", L"--deferred-triangulation",
                                            L"--joint-calib", L"--rank-common",
                                            L"--focal-list", L"0.9,1.2,2.0", L"--json"},

                                           cancelLog, L"align(cancel)");
    check("cancel-job-start", cancelStarted, "second align worker started");
    pumpFor(4000);
    g.job.cancel();
    pumpUntil([&] { return !g.job.running(); }, 30000);
    const bool cancelSeen = g.statusLeft.find(L"Cancelled") == 0;
    capturePng(outDir / "shots" / "08-cancelled.png");
    check("job-cancelled", cancelSeen,
          "status=\"" + toUtf8(g.statusLeft) + "\" logBytes=" +
              std::to_string(std::filesystem::exists(cancelLog)
                                 ? std::filesystem::file_size(cancelLog)
                                 : 0));

    // Window close must run the WM_DESTROY path and let the process exit.
    SendMessageW(hwnd, WM_CLOSE, 0, 0);
    pumpFor(300);
    check("window-close-clean", g.destroyed, g.destroyed ? "WM_DESTROY ran" : "WM_DESTROY missing");

    flushJson();
    return passed == static_cast<int>(checks.size()) ? 0 : 1;
}

// Quick render replay: loads mesh + cameras, renders the raw viewport and full
// window at two sizes, and gates on actual rasterized pixel counts. No CLI job,
// no alignment — a targeted check for the viewport alone.
int runRenderTest(const std::filesystem::path& outDir, const std::filesystem::path& meshPly,
                  const std::filesystem::path& modelDir)
{
    ensureCliRuntimeOnPath();
    std::filesystem::create_directories(outDir / "shots");
    g.defaultRunRoot = outDir / "runs";

    HWND hwnd = createMainWindow(true);
    pumpFor(300);
    std::wstring meshErr, camErr;
    g.proj.modelDir = modelDir;
    g.proj.imagesDir = modelDir.empty() ? std::filesystem::path{} : modelDir.parent_path() / "images";
    const bool meshOk = !meshPly.empty() && std::filesystem::exists(meshPly) &&
                        g.viewport.loadMesh(meshPly, meshErr);
    const bool camOk = !modelDir.empty() && g.viewport.loadCameras(modelDir, camErr);
    if (meshOk) {
        g.proj.meshTriangles = g.viewport.sourceTriangles;
    }
    if (camOk) {
        try {
            g.proj.cameraCount = arcmesh::loadColmapTextModel(modelDir).images.size();
        } catch (...) {
        }
    }
    reloadProjectViews(); // must preserve the loaded mesh
    const bool meshPreserved = g.viewport.sourceTriangles > 0;
    pumpFor(200);

    auto rawRenderStats = [&](std::vector<std::uint32_t>& raw, Viewport::RenderStats& stats) {
        const int vw = std::max(1L, static_cast<long>(g.rcView.right - g.rcView.left));
        const int vh = std::max(1L, static_cast<long>(g.rcView.bottom - g.rcView.top));
        g.viewport.render(static_cast<std::uint32_t>(vw), static_cast<std::uint32_t>(vh), raw);
        stats = g.viewport.lastStats;
    };
    auto nonBackground = [](const std::vector<std::uint32_t>& raw) {
        std::size_t n = 0;
        for (const std::uint32_t px : raw) {
            if (px != 0xFF17181Cu) {
                ++n;
            }
        }
        return n;
    };
    auto writeRawPng = [&](const std::vector<std::uint32_t>& raw, int w, int h,
                           const std::filesystem::path& path) {
        std::vector<float> rgb(raw.size() * 3);
        for (std::size_t i = 0; i < raw.size(); ++i) {
            rgb[i * 3 + 0] = static_cast<float>((raw[i] & 0xFFu)) / 255.0f;
            rgb[i * 3 + 1] = static_cast<float>((raw[i] >> 8 & 0xFFu)) / 255.0f;
            rgb[i * 3 + 2] = static_cast<float>((raw[i] >> 16 & 0xFFu)) / 255.0f;
        }
        const std::vector<std::uint8_t> png = arcmesh::encodePngRgb(
            static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h), rgb.data(),
            arcmesh::PngTransfer::sRGB);
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(png.data()),
                  static_cast<std::streamsize>(png.size()));
        return out.good();
    };

    std::vector<std::uint32_t> raw1;
    Viewport::RenderStats st1;
    std::ostringstream dbg;
    g.viewport.debugSample = &dbg;
    rawRenderStats(raw1, st1);
    g.viewport.debugSample = nullptr;
    std::ofstream dbgOut(outDir / "projection-debug.txt", std::ios::trunc);
    dbgOut << "eye-distance=" << g.viewport.distance() << "\n" << dbg.str();
    const std::size_t nonBg1 = nonBackground(raw1);
    const int vw1 = std::max(1L, static_cast<long>(g.rcView.right - g.rcView.left));
    const int vh1 = std::max(1L, static_cast<long>(g.rcView.bottom - g.rcView.top));
    const bool rawPng = writeRawPng(raw1, vw1, vh1, outDir / "shots" / "viewport-only.png");
    capturePng(outDir / "shots" / "full-loaded.png");

    SetWindowPos(hwnd, nullptr, 40, 40, 1000, 640, SWP_NOZORDER | SWP_NOACTIVATE);
    pumpFor(300);
    std::vector<std::uint32_t> raw2;
    Viewport::RenderStats st2;
    rawRenderStats(raw2, st2);
    const std::size_t nonBg2 = nonBackground(raw2);
    capturePng(outDir / "shots" / "full-resized.png");

    const bool pass = meshOk && camOk && st1.trianglesRasterized > 0 && nonBg1 > 500 &&
                      st2.trianglesRasterized > 0 && nonBg2 > 500 && rawPng;

    std::ostringstream json;
    json << "{\"render_test\":\"arcmesh_workbench w4 viewport\",\"pass\":" << (pass ? "true" : "false")
         << ",\"mesh_ok\":" << (meshOk ? "true" : "false")
         << ",\"cameras_ok\":" << (camOk ? "true" : "false")
         << ",\"mesh_preserved_across_refresh\":" << (meshPreserved ? "true" : "false")
         << ",\"source_triangles\":" << g.viewport.sourceTriangles
         << ",\"displayed_triangles\":" << g.viewport.displayedTriangles
         << ",\"cameras\":" << g.proj.cameraCount
         << ",\"full_size\":{\"w\":" << vw1 << ",\"h\":" << vh1
         << ",\"tris_rasterized\":" << st1.trianglesRasterized
         << ",\"pixels_written\":" << st1.pixelsWritten << ",\"non_background\":" << nonBg1 << "}"
         << ",\"resized\":{\"w\":" << g.clientW
         << ",\"tris_rasterized\":" << st2.trianglesRasterized
         << ",\"non_background\":" << nonBg2 << "}"
         << ",\"mesh_error\":\"" << toUtf8(jsonEscape(meshErr)) << "\""
         << ",\"camera_error\":\"" << toUtf8(jsonEscape(camErr)) << "\"}";
    std::ofstream out(outDir / "render-test.json", std::ios::trunc);
    out << json.str();

    SendMessageW(hwnd, WM_CLOSE, 0, 0);
    pumpFor(200);
    return pass ? 0 : 1;
}

// Export follow-up test: drives the real Texture / Preserve gaps / Make
// watertight actions through the button handlers against the current W3
// revision-3 CLI (--device cpu), on a fresh run under the D: evidence dir.
int runExportTest(const std::filesystem::path& outDir, const std::filesystem::path& cli,
                  const std::filesystem::path& modelDir, const std::filesystem::path& imagesDir)
{
    ensureCliRuntimeOnPath();
    std::filesystem::create_directories(outDir / "shots");
    std::filesystem::create_directories(outDir / "runs");
    g.cliExe = cli;
    g.defaultRunRoot = outDir / "runs";
    g.proj.imagesDir = imagesDir;
    g.proj.modelDir = modelDir;
    g.proj.projectName = imagesDir.filename().wstring();
    g.proj.photoCount = countPhotos(imagesDir, g.proj.photoError);
    g.optViews = L"1,2";   // bounded dev views keep the CPU run short
    g.optPlanes = L"16";
    probeCliCapabilities();

    std::vector<std::string> checks;
    int passed = 0;
    auto flushJson = [&] {
        std::ostringstream json;
        json << "{\"export_test\":\"arcmesh_workbench w4 w3-export\",\"cli\":\""
             << toUtf8(jsonEscape(cli.wstring())) << "\",\"checks\":[";
        for (std::size_t i = 0; i < checks.size(); ++i) {
            if (i) {
                json << ",";
            }
            json << checks[i];
        }
        json << "],\"passed\":" << passed << ",\"total\":" << checks.size() << "}";
        std::ofstream out(outDir / "export-test.json", std::ios::trunc);
        out << json.str();
    };
    auto check = [&](const char* name, bool ok, const std::string& detail) {
        std::ostringstream c;
        c << "{\"name\":\"" << name << "\",\"ok\":" << (ok ? "true" : "false")
          << ",\"detail\":\"" << toUtf8(jsonEscape(toWide(detail))) << "\"}";
        checks.push_back(c.str());
        if (ok) {
            ++passed;
        }
        flushJson();
    };

    HWND hwnd = createMainWindow(true);
    pumpFor(300);
    check("window-created", hwnd != nullptr, "SW_SHOWNOACTIVATE");
    check("cli-export-policy-supported", g.cliHasExportPolicy,
          g.cliHasExportPolicy ? "backend accepts --export-policy (W3 rev-3)"
                              : "backend predates --export-policy");
    if (!g.cliHasExportPolicy) {
        flushJson();
        return 1;
    }

    // Bounded stalled --help: point the probe at this very exe (its --help runs
    // the demo loop and never exits); the probe must kill it at the deadline
    // and mark the CLI unusable instead of blocking forever.
    {
        wchar_t selfPath[MAX_PATH];
        GetModuleFileNameW(nullptr, selfPath, MAX_PATH);
        const std::filesystem::path savedCli = g.cliExe;
        g.cliExe = selfPath;
        const double ms = probeCliCapabilities();
        check("probe-bounded-stall", ms < 0.0 && !g.cliUsable && !g.cliProbed,
              "stalled --help terminated at deadline, cliUsable=false");
        g.cliExe = savedCli;
        probeCliCapabilities();
        check("probe-real-cli-restored", g.cliUsable && g.cliHasExportPolicy,
              "w3 rev-3 usable after re-probe");
    }

    // Short mock CLI job (ping): duplicate refusal + cancellation, CPU only.
    {
        const std::filesystem::path ping = L"C:/Windows/System32/ping.exe";
        const bool m = g.job.start(hwnd, ping, {L"-n", L"30", L"127.0.0.1"},
                                   outDir / "runs" / "mock.log", L"mock");
        const bool mdup = g.job.start(hwnd, ping, {L"-n", L"30", L"127.0.0.1"},
                                      outDir / "runs" / "mock2.log", L"mock2");
        check("mock-duplicate-refused", m && !mdup, "second start refused while mock runs");
        pumpFor(500);
        g.job.cancel();
        pumpUntil([&] { return !g.job.running(); }, 15000);
        check("mock-cancel", g.statusLeft.find(L"Cancelled") == 0,
              "status=" + toUtf8(jsonEscape(g.statusLeft)));
    }

    const std::filesystem::path runDir = ensureRunDir();

    // Mesh-only action first: geometry-only must emit mesh.ply and ZERO
    // atlas/bake/export artifacts (never silently textured/exported).
    onMesh();
    check("mesh-action-started", g.job.running(), "Mesh handler started worker");
    {
        const std::wstring savedPolicy = g.proj.exportPolicy;
        const std::wstring savedKind = g.lastJobKind;
        onExport(L"preserve");
        check("duplicate-real-action-refused",
              g.job.running() && g.lastJobKind == savedKind && g.proj.exportPolicy == savedPolicy,
              "lastJobKind=" + toUtf8(savedKind) + " unchanged, exportPolicy unchanged");
    }
    pumpUntil([&] { return !g.job.running(); }, 200000);
    {
        std::error_code ec;
        const bool meshOnly = std::filesystem::exists(runDir / "mesh.ply", ec) &&
                              !std::filesystem::exists(runDir / "atlas.json", ec) &&
                              !std::filesystem::exists(runDir / "texture.json", ec) &&
                              !std::filesystem::exists(runDir / "texture.amtex", ec) &&
                              !std::filesystem::exists(runDir / "model.glb", ec) &&
                              !std::filesystem::exists(runDir / "export.json", ec) &&
                              !std::filesystem::exists(runDir / "export_attempt.json", ec);
        check("mesh-only-zero-export-artifacts", meshOnly,
              "mesh.ply=" +
                  std::to_string(std::filesystem::exists(runDir / "mesh.ply", ec)
                                     ? std::filesystem::file_size(runDir / "mesh.ply", ec)
                                     : 0) +
                  "B atlas/bake/export absent=" + std::string(meshOnly ? "1" : "0") +
                  " status=" + toUtf8(jsonEscape(g.statusLeft)));
    }

    // Texture action: full pipeline, preserve policy, CPU.
    onTexture();
    check("texture-action-started", g.job.running(), "Texture handler started worker");
    pumpUntil([&] { return !g.job.running(); }, 280000);
    const std::filesystem::path glb = runDir / "model.glb";
    const std::filesystem::path exportJson = runDir / "export.json";
    const bool glbOk = std::filesystem::exists(glb) && std::filesystem::file_size(glb) > 0;
    std::string exportText;
    {
        std::ifstream in(exportJson, std::ios::binary);
        std::ostringstream b;
        b << in.rdbuf();
        exportText = b.str();
    }
    const std::string glbSha = sha256File(glb);
    readManifest(runDir, g.proj);
    readExportFacts(runDir, g.proj);
    reloadProjectViews();
    pumpFor(200);
    capturePng(outDir / "shots" / "01-texture-done.png");
    check("texture-glb-artifact", glbOk && exportText.find("\"ok\":true") != std::string::npos,
          "glb_bytes=" + std::to_string(std::filesystem::file_size(glb)) + " sha256=" +
              glbSha.substr(0, 16) + " export.json sha256=" + sha256File(exportJson).substr(0, 16));
    check("preserve-policy-metadata",
          exportText.find("\"policy\":\"preserve\"") != std::string::npos &&
              exportText.find("\"inferred_faces\":0") != std::string::npos && g.proj.exportKnown,
          "policy=preserve inferred_faces=0 exportKnown=" +
              std::to_string(g.proj.exportKnown ? 1 : 0) + " stages=" +
              std::to_string(g.proj.stages.size()));

    // Preserve gaps export action on the same run (resume).
    onExport(L"preserve");
    pumpUntil([&] { return !g.job.running(); }, 150000);
    const std::string glbShaPreserve = sha256File(glb);
    readExportFacts(runDir, g.proj);
    reloadProjectViews();
    pumpFor(200);
    capturePng(outDir / "shots" / "02-preserve-gaps.png");
    check("preserve-gaps-export-ok", glbShaPreserve == glbSha,
          "glb sha256 stable " + glbShaPreserve.substr(0, 16) + " status=" +
              toUtf8(jsonEscape(g.statusLeft)));

    // Make watertight on the real dev mesh: expect a fail-closed refusal that leaves the
    // previous preserve GLB bytes AND the published export.json success pair untouched;
    // the refusal is recorded in the attempt sidecar export_attempt.json.
    onExport(L"watertight");
    pumpUntil([&] { return !g.job.running(); }, 150000);
    {
        std::ifstream in(exportJson, std::ios::binary);
        std::ostringstream b;
        b << in.rdbuf();
        exportText = b.str();
    }
    std::string attemptText;
    {
        bool aok = false;
        attemptText = readTextFile(runDir / "export_attempt.json", aok);
        if (!aok) {
            attemptText.clear();
        }
    }
    const std::string glbShaAfterWt = sha256File(glb);
    const bool pairIntact = exportText.find("\"ok\":true") != std::string::npos &&
                            exportText.find("\"policy\":\"preserve\"") != std::string::npos;
    const bool refused = attemptText.find("\"ok\":false") != std::string::npos &&
                         attemptText.find("\"refusal\"") != std::string::npos;
    readExportFacts(runDir, g.proj);
    reloadProjectViews();
    pumpFor(200);
    capturePng(outDir / "shots" / "03-watertight-refused.png");
    check("watertight-fail-closed-refusal",
          refused && pairIntact && glbShaAfterWt == glbShaPreserve && g.statusLeft.find(L"Failed") == 0,
          "export_attempt.json ok=false refusal present, export.json still the preserve success pair=" +
              std::string(pairIntact ? "1" : "0") +
              ", glb sha256 unchanged=" + std::string(glbShaAfterWt == glbShaPreserve ? "1" : "0") +
              " status=" + toUtf8(jsonEscape(g.statusLeft)) + " note=" +
              toUtf8(jsonEscape(g.proj.exportNote)).substr(0, 120));

    // Reopen state (process-restart equivalent): fresh ProjectState, manifest +
    // persisted workbench-state.json, GLB re-hashed against the verified record.
    ProjectState reopened;
    const bool manifestOk = readManifest(runDir, reopened);
    readExportFacts(runDir, reopened);
    reloadProjectViews();
    pumpFor(200);
    capturePng(outDir / "shots" / "04-reopened.png");
    bool stateFileOk = false;
    {
        bool ok = false;
        const std::string st = readTextFile(runDir / "workbench-state.json", ok);
        stateFileOk = ok && st.find("\"present\":true") != std::string::npos;
    }
    check("reopen-state",
          manifestOk && reopened.exportKnown && !reopened.stages.empty() &&
              reopened.exportState.hasVerified &&
              reopened.exportState.glbOnDiskMatchesVerified && stateFileOk,
          "stages=" + std::to_string(reopened.stages.size()) + " verifiedPolicy=" +
              toUtf8(reopened.exportState.verifiedPolicy) + " verifiedSha=" +
              reopened.exportState.verifiedGlbSha256.substr(0, 12) +
              "… glbMatches=" + std::to_string(reopened.exportState.glbOnDiskMatchesVerified ? 1 : 0) +
              " attemptPolicy=" + toUtf8(reopened.exportState.attemptPolicy) +
              " attemptOk=" + std::to_string(reopened.exportState.attemptOk ? 1 : 0));

    SendMessageW(hwnd, WM_CLOSE, 0, 0);
    pumpFor(200);
    check("window-close-clean", g.destroyed, "WM_DESTROY ran");
    flushJson();
    return passed == static_cast<int>(checks.size()) ? 0 : 1;
}

// Targeted W3/W4 integration reproducer for the accepted bounded watertight policy.
// Drives the ordinary monitored-producer -> CPU adopt -> Texture/Export handlers over
// (a) a copied prepared scan6 control whose one deliberate gap is fillable and
// (b) a copied real scan6 dev run whose mesh watertight-refuses. The source fixtures
// are read-only; only the copies under --out are written. No GPU is launched: the
// monitor receipt is the existing stub seam, and the CLI adopt/export work is CPU.
int runWatertightTest(const std::filesystem::path& outDir, const std::filesystem::path& cli,
                      const std::filesystem::path& modelDir,
                      const std::filesystem::path& imagesDir,
                      const std::filesystem::path& controlProducer,
                      const std::filesystem::path& controlModelJson,
                      const std::filesystem::path& refusedRun,
                      const std::filesystem::path& stubMonitor)
{
    ensureCliRuntimeOnPath();
    std::filesystem::create_directories(outDir / "shots");
    std::filesystem::create_directories(outDir / "runs");
    std::filesystem::create_directories(outDir / "monitor-runs");
    g.cliExe = cli;
    g.defaultRunRoot = outDir / "runs";
    g.monitorRunRoot = outDir / "monitor-runs";
    g.gpuMonitoredEnabled = true;
    g.fixtureSeamAllowed = true; // internal test mode only: receipt stub is a fixture
    g.monitorScriptOverride = stubMonitor;
    probeCliCapabilities();
    g.proj.imagesDir = imagesDir;
    g.proj.modelDir = modelDir;
    g.proj.projectName = imagesDir.filename().wstring();
    g.proj.photoCount = countPhotos(imagesDir, g.proj.photoError);
    g.optTexelsPerUnit = 200.0; // explicit adopt density (no silent default)

    std::vector<std::string> checks;
    int passed = 0;
    auto flushJson = [&] {
        std::ostringstream json;
        json << "{\"watertight_test\":\"arcmesh_workbench w4 w3-control\",\"cli\":\""
             << toUtf8(jsonEscape(cli.wstring())) << "\",\"control_source\":\""
             << toUtf8(jsonEscape(controlProducer.wstring())) << "\",\"control_model_json\":\""
             << toUtf8(jsonEscape(controlModelJson.wstring())) << "\",\"refused_source\":\""
             << toUtf8(jsonEscape(refusedRun.wstring())) << "\",\"stub\":\""
             << toUtf8(jsonEscape(stubMonitor.wstring())) << "\",\"checks\":[";
        for (std::size_t i = 0; i < checks.size(); ++i) {
            if (i) {
                json << ",";
            }
            json << checks[i];
        }
        json << "],\"passed\":" << passed << ",\"total\":" << checks.size() << "}";
        std::ofstream out(outDir / "watertight-test.json", std::ios::trunc);
        out << json.str();
    };
    auto check = [&](const char* name, bool ok, const std::string& detail) {
        std::ostringstream c;
        c << "{\"name\":\"" << name << "\",\"ok\":" << (ok ? "true" : "false")
          << ",\"detail\":\"" << toUtf8(jsonEscape(toWide(detail))) << "\"}";
        checks.push_back(c.str());
        if (ok) {
            ++passed;
        }
        flushJson();
    };

    const std::string kControlMeshSha =
        "5e4aff5a8774ab27f0a90c703d6bec4e3c9f89deeb472933bcae2b86eec56ef4";
    const std::string kControlGlbSha =
        "5a64f2a2d414aa0d99c1a828e9f40e6de5cec66fcb82679bb8be565e2a2f3059";
    const std::string kRefusedMeshSha =
        "ba3fc16aee21227eafc29fb3009a55a3c5d4049a1a13516f668b9106ce764ea3";

    auto copyTree = [](const std::filesystem::path& src, const std::filesystem::path& dst) {
        std::error_code ec;
        std::filesystem::remove_all(dst, ec);
        std::filesystem::create_directories(dst.parent_path(), ec);
        std::filesystem::copy(src, dst,
                              std::filesystem::copy_options::recursive |
                                  std::filesystem::copy_options::overwrite_existing,
                              ec);
        return !ec && std::filesystem::is_directory(dst, ec);
    };
    auto typed = [](const std::filesystem::path& run, const char* name, JsonValue& doc) {
        bool ok = false;
        const std::string text = readTextFile(run / name, ok);
        return ok && parseObject(text, doc);
    };
    auto policyOf = [&](const std::filesystem::path& run) {
        JsonValue doc;
        if (!typed(run, "export.json", doc)) {
            return std::string();
        }
        bool ok = false;
        return boolMember(doc, "ok", ok) && ok ? stringMember(doc, "policy") : std::string();
    };
    auto inferredOf = [&](const std::filesystem::path& run) {
        JsonValue doc;
        double faces = -1.0;
        if (!typed(run, "export.json", doc) || !numberMember(doc, "inferred_faces", faces)) {
            return -1LL;
        }
        return safeFaceCount(faces);
    };
    auto attemptOf = [&](const std::filesystem::path& run, bool& present, bool& ok,
                         std::string& policy, std::string& refusal) {
        JsonValue doc;
        present = typed(run, "export_attempt.json", doc);
        if (!present) {
            return;
        }
        if (!boolMember(doc, "ok", ok)) {
            present = false;
            return;
        }
        policy = stringMember(doc, "policy");
        refusal = stringMember(doc, "refusal");
    };
    auto manifestRunOk = [](const std::filesystem::path& run) {
        JsonValue doc;
        bool ok = false;
        const std::string text = readTextFile(run / "manifest.json", ok);
        if (!ok || !parseObject(text, doc)) {
            return false;
        }
        const JsonValue* r = doc.member("run");
        bool runOk = false;
        return r != nullptr && boolMember(*r, "ok", runOk) && runOk;
    };

    HWND hwnd = createMainWindow(true);
    pumpFor(300);
    check("window-created", hwnd != nullptr, "SW_SHOWNOACTIVATE");
    check("cli-adopt-capable", g.cliUsable && g.cliHasAdoptGeometry && g.cliHasExportPolicy,
          "usable=" + std::to_string(g.cliUsable ? 1 : 0) + " adopt=" +
              std::to_string(g.cliHasAdoptGeometry ? 1 : 0) + " exportPolicy=" +
              std::to_string(g.cliHasExportPolicy ? 1 : 0));

    // Prepared control producer: the accepted scan6 closed-component mesh with one
    // deliberate 4-face fan removed. model.json is the real load-model record from
    // the accepted adopt run for the same model/views (the producer predates the CLI
    // stage list); provenance.json keeps the control disclosure intact.
    const std::filesystem::path control = outDir / "producers" / "control";
    const std::filesystem::path refused = outDir / "producers" / "refused";
    const bool controlCopied = copyTree(controlProducer, control);
    std::error_code copyEc;
    std::filesystem::copy_file(controlModelJson, control / "model.json",
                               std::filesystem::copy_options::overwrite_existing, copyEc);
    check("control-producer-prepared",
          controlCopied && !copyEc &&
              std::filesystem::exists(control / "mesh.ply") &&
              std::filesystem::exists(control / "baseline.json") &&
              std::filesystem::exists(control / "audit.json") &&
              std::filesystem::exists(control / "manifest.json") &&
              std::filesystem::exists(control / "model.json"),
          "copied=" + std::string(controlCopied ? "1" : "0") + " modelJson=" +
              std::string(!copyEc ? "1" : "0") + " dir=" + toUtf8(control.wstring()));
    check("control-producer-mesh-pinned", sha256File(control / "mesh.ply") == kControlMeshSha,
          "sha256=" + sha256File(control / "mesh.ply").substr(0, 16) + " (prepared control, not a "
          "natural capture gap)");

    // Immutable refused real fixture copy: the real scan6 dev mesh that watertight-
    // refuses (non-manifold 8). Drop the unrelated export pair so the producer run
    // cannot masquerade as a published asset; the source run is untouched.
    const bool refusedCopied = copyTree(refusedRun, refused);
    for (const char* f : {"model.glb", "export.json", "export_attempt.json",
                          "workbench-state.json", "export.log"}) {
        std::filesystem::remove(refused / f, copyEc);
        std::filesystem::remove(control / f, copyEc);
    }
    check("refused-producer-copied",
          refusedCopied && std::filesystem::exists(refused / "mesh.ply") &&
              std::filesystem::exists(refused / "manifest.json") &&
              !std::filesystem::exists(refused / "model.glb") &&
              !std::filesystem::exists(refused / "export.json"),
          "copied=" + std::string(refusedCopied ? "1" : "0") + " dir=" +
              toUtf8(refused.wstring()));
    check("refused-producer-mesh-pinned", sha256File(refused / "mesh.ply") == kRefusedMeshSha,
          "sha256=" + sha256File(refused / "mesh.ply").substr(0, 16));

    // Freeze the copied real run as a producer through the real CLI (geometry-only
    // resume + --freeze). No mesh is recomputed: the recorded stages are reused.
    std::vector<std::wstring> freezeArgs = {
        L"reconstruct", L"--model", modelDir.wstring(), L"--images", imagesDir.wstring(),
        L"--run", refused.wstring(), L"--device", L"cpu", L"--views", L"1,2", L"--planes",
        L"16", L"--patch", L"2", L"--sources-per-view", L"2", L"--budget-seconds",
        L"240", L"--geometry-only", L"--freeze", (refused / "baseline.json").wstring(),
        L"--json", L"--resume"};
    const bool freezeStarted =
        g.job.start(hwnd, cli, freezeArgs, outDir / "runs" / "freeze-refused.log",
                    L"freeze-refused");
    pumpUntil([&] { return !g.job.running(); }, 180000);
    check("refused-producer-frozen",
          freezeStarted && g.lastJobExitCode == 0 &&
              std::filesystem::exists(refused / "baseline.json") && manifestRunOk(refused) &&
              sha256File(refused / "mesh.ply") == kRefusedMeshSha,
          "started=" + std::string(freezeStarted ? "1" : "0") + " exit=" +
              std::to_string(g.lastJobExitCode) + " baseline=" +
              std::string(std::filesystem::exists(refused / "baseline.json") ? "1" : "0") +
              " runOk=" + std::string(manifestRunOk(refused) ? "1" : "0") +
              " meshUnchanged=" +
              std::string(sha256File(refused / "mesh.ply") == kRefusedMeshSha ? "1" : "0"));

    auto monitoredSuccess = [&](const std::filesystem::path& producer) {
        g.proj.runDir = producer;
        g.proj.modelDir = modelDir;
        g.proj.imagesDir = imagesDir;
        SetEnvironmentVariableW(L"ARCMESH_STUB_MODE", L"success");
        onGpuMonitored(false);
        pumpUntil([&] { return !g.job.running(); }, 60000);
        parseMonitorOutcome(g.activeMonitorRoot, g.lastMonitor, g.lastJobExitCode);
    };

    // --- refusal WITHOUT a prior valid export: real refused producer -> fresh
    // adopt destination. No exported GLB may appear there, and the inspector must
    // not claim a verified asset. ---
    monitoredSuccess(refused);
    check("refused-no-prior-handoff-verified",
          g.lastMonitor.ok && g.proj.geometryHandoff.valid &&
              g.proj.geometryHandoff.sourceRun == refused &&
              g.proj.geometryHandoff.meshSha256 == kRefusedMeshSha,
          "monitorOk=" + std::to_string(g.lastMonitor.ok ? 1 : 0) + " handoff=" +
              std::to_string(g.proj.geometryHandoff.valid ? 1 : 0) + " meshSha=" +
              g.proj.geometryHandoff.meshSha256.substr(0, 12));
    onExport(L"watertight");
    const bool refused1Started = g.job.running();
    pumpUntil([&] { return !g.job.running(); }, 180000);
    const std::filesystem::path refused1 = g.lastCompletedAdoptDest;
    bool refused1Attempt = false, refused1Ok = true;
    std::string refused1Policy, refused1Text;
    attemptOf(refused1, refused1Attempt, refused1Ok, refused1Policy, refused1Text);
    check("refused-no-prior-refusal-recorded",
          refused1Started && !refused1.empty() && refused1 != refused && refused1Attempt &&
              !refused1Ok && refused1Policy == "watertight" &&
              refused1Text.find("non-manifold 8") != std::string::npos,
          "dest=" + toUtf8(refused1.wstring()) + " attempt=" +
              std::string(refused1Attempt ? "1" : "0") + " ok=" +
              std::string(refused1Ok ? "1" : "0") + " policy=" + refused1Policy);
    check("refused-no-prior-no-unowned-glb",
          !std::filesystem::exists(refused1 / "model.glb") &&
              !std::filesystem::exists(refused1 / "export.json"),
          "model.glb/export.json absent in the refused destination");
    check("refused-no-prior-display-honest",
          !g.proj.exportState.hasVerified && g.proj.exportRunDir.empty() &&
              g.proj.publishedInferredFaces < 0 && inferredFillLabel(g.proj).empty() &&
              g.proj.exportNote.find(L"No verified export GLB on disk") != std::wstring::npos &&
              g.proj.exportNote.find(L"REFUSED") != std::wstring::npos &&
              g.statusLeft.find(L"Failed") == 0,
          "verified=" + std::to_string(g.proj.exportState.hasVerified ? 1 : 0) +
              " exportRunDirEmpty=" + std::to_string(g.proj.exportRunDir.empty() ? 1 : 0) +
              " status=" + toUtf8(jsonEscape(g.statusLeft)) + " note=" +
              toUtf8(jsonEscape(g.proj.exportNote)).substr(0, 140));
    check("refused-no-prior-scene-metrics",
          g.proj.viewCount == 12 && g.proj.bakeViews == 2 && g.proj.triObservedTexels == 21604 &&
              g.proj.triTexels == 46010 &&
              std::abs(g.proj.triCoverage - 0.469550097805) < 1e-9,
          "views=" + std::to_string(g.proj.viewCount) + " bakeViews=" +
              std::to_string(g.proj.bakeViews) + " coverage=" +
              std::to_string(g.proj.triCoverage) + " texels=" +
              std::to_string(g.proj.triObservedTexels) + "/" +
              std::to_string(g.proj.triTexels));
    capturePng(outDir / "shots" / "01-refused-no-prior.png");

    // --- control producer: Preserve gaps publishes, then Make watertight publishes
    // the accepted 560-observed + 2-inferred GLB. The inspector must label the
    // published inferred count and name the published destination. ---
    monitoredSuccess(control);
    check("control-handoff-verified",
          g.lastMonitor.ok && g.proj.geometryHandoff.valid &&
              g.proj.geometryHandoff.sourceRun == control &&
              g.proj.geometryHandoff.meshSha256 == kControlMeshSha,
          "monitorOk=" + std::to_string(g.lastMonitor.ok ? 1 : 0) + " handoff=" +
              std::to_string(g.proj.geometryHandoff.valid ? 1 : 0) + " meshSha=" +
              g.proj.geometryHandoff.meshSha256.substr(0, 12));
    onTexture();
    const bool preserveStarted = g.job.running();
    pumpUntil([&] { return !g.job.running(); }, 180000);
    const std::filesystem::path destP = g.lastCompletedAdoptDest;
    const std::string preserveGlbSha = sha256File(destP / "model.glb");
    check("control-preserve-published",
          preserveStarted && !destP.empty() && destP != control && policyOf(destP) == "preserve" &&
              inferredOf(destP) == 0 && g.proj.exportRunDir == destP &&
              g.proj.exportState.hasVerified && g.proj.exportState.verifiedRunDir == destP &&
              g.proj.exportState.verifiedPolicy == L"preserve" &&
              g.proj.publishedInferredFaces == 0 &&
              g.statusLeft.find(L"Completed") == 0,
          "dest=" + toUtf8(destP.wstring()) + " policy=" + policyOf(destP) + " inferred=" +
              std::to_string(inferredOf(destP)) + " status=" +
              toUtf8(jsonEscape(g.statusLeft)));
    check("control-preserve-fill-label",
          inferredFillLabel(g.proj) == L"inferred fill (published): 0 faces",
          "label=" + toUtf8(inferredFillLabel(g.proj)));
    check("control-preserve-scene-metrics",
          g.proj.viewCount == 12 && g.proj.bakeViews == 12 && g.proj.triObservedTexels == 236 &&
              g.proj.triTexels == 407 &&
              std::abs(g.proj.triCoverage - 0.579852579853) < 1e-9,
          "views=" + std::to_string(g.proj.viewCount) + " bakeViews=" +
              std::to_string(g.proj.bakeViews) + " coverage=" +
              std::to_string(g.proj.triCoverage) + " texels=" +
              std::to_string(g.proj.triObservedTexels) + "/" +
              std::to_string(g.proj.triTexels));
    capturePng(outDir / "shots" / "02-preserve-published.png");

    onExport(L"watertight");
    const bool watertightStarted = g.job.running();
    pumpUntil([&] { return !g.job.running(); }, 180000);
    const std::filesystem::path destW = g.lastCompletedAdoptDest;
    const std::string watertightGlbSha = sha256File(destW / "model.glb");
    check("control-watertight-published",
          watertightStarted && !destW.empty() && destW != destP &&
              policyOf(destW) == "watertight" && inferredOf(destW) == 2 &&
              watertightGlbSha == kControlGlbSha && g.proj.exportRunDir == destW &&
              g.proj.exportState.hasVerified && g.proj.exportState.verifiedRunDir == destW &&
              g.proj.exportState.verifiedPolicy == L"watertight" &&
              g.proj.exportState.verifiedGlbSha256 == kControlGlbSha &&
              g.proj.publishedInferredFaces == 2 &&
              g.proj.exportNote.find(L"Verified export: watertight") != std::wstring::npos &&
              g.proj.exportNote.find(L"Last attempt: watertight succeeded") !=
                  std::wstring::npos,
          "dest=" + toUtf8(destW.wstring()) + " policy=" + policyOf(destW) + " inferred=" +
              std::to_string(inferredOf(destW)) + " glb=" + watertightGlbSha.substr(0, 16) +
              " status=" + toUtf8(jsonEscape(g.statusLeft)));
    check("control-watertight-fill-label",
          inferredFillLabel(g.proj) == L"inferred fill (published): 2 faces" &&
              g.proj.exportState.verifiedRunDir == destW,
          "label=" + toUtf8(inferredFillLabel(g.proj)) + " publishedRun=" +
              toUtf8(g.proj.exportState.verifiedRunDir.wstring()));
    check("control-watertight-scene-metrics",
          g.proj.viewCount == 12 && g.proj.bakeViews == 12 && g.proj.triObservedTexels == 236 &&
              g.proj.triTexels == 407 &&
              std::abs(g.proj.triCoverage - 0.579852579853) < 1e-9,
          "views=" + std::to_string(g.proj.viewCount) + " bakeViews=" +
              std::to_string(g.proj.bakeViews) + " coverage=" +
              std::to_string(g.proj.triCoverage) + " texels=" +
              std::to_string(g.proj.triObservedTexels) + "/" +
              std::to_string(g.proj.triTexels));
    check("control-preserve-pair-intact",
          policyOf(destP) == "preserve" && sha256File(destP / "model.glb") == preserveGlbSha,
          "previous preserve dest still has its own policy/bytes");
    check("control-producer-unchanged",
          sha256File(control / "mesh.ply") == kControlMeshSha &&
              sha256File(control / "baseline.json") ==
                  "2d8a5beb2bc03947c8e71a9a2d737ab71b058efe9679c2d91ae3abda70fa1fac",
          "the copied producer is read-only through both adopts");
    capturePng(outDir / "shots" / "03-watertight-published.png");

    // Reopen the watertight publication with a fresh state (manifest + sidecars +
    // a fresh GLB hash): the published count/label must come from disk.
    ProjectState reW;
    reW.runDir = destW;
    const bool reWManifest = readManifest(destW, reW);
    readExportFacts(destW, reW);
    check("control-watertight-reopen",
          reWManifest && reW.exportState.hasVerified &&
              reW.exportState.glbOnDiskMatchesVerified &&
              reW.exportState.verifiedPolicy == L"watertight" &&
              reW.exportState.verifiedRunDir == destW && reW.publishedInferredFaces == 2 &&
              inferredFillLabel(reW) == L"inferred fill (published): 2 faces" &&
              !reW.exportState.invalidated,
          "manifest=" + std::string(reWManifest ? "1" : "0") + " verified=" +
              std::to_string(reW.exportState.hasVerified ? 1 : 0) + " inferred=" +
              std::to_string(reW.publishedInferredFaces) + " label=" +
              toUtf8(inferredFillLabel(reW)));

    // --- refusal WITH a prior valid export: the fresh refused destination must not
    // replace the control publication; the inspector keeps watertight + 2 inferred
    // and names the retained asset, while the destination has no GLB/export.json. ---
    monitoredSuccess(refused);
    check("refused-with-prior-handoff-verified",
          g.lastMonitor.ok && g.proj.geometryHandoff.valid &&
              g.proj.geometryHandoff.sourceRun == refused,
          "monitorOk=" + std::to_string(g.lastMonitor.ok ? 1 : 0) + " handoff=" +
              std::to_string(g.proj.geometryHandoff.valid ? 1 : 0));
    onExport(L"watertight");
    const bool refused2Started = g.job.running();
    pumpUntil([&] { return !g.job.running(); }, 180000);
    const std::filesystem::path refused2 = g.lastCompletedAdoptDest;
    bool refused2Attempt = false, refused2Ok = true;
    std::string refused2Policy, refused2Text;
    attemptOf(refused2, refused2Attempt, refused2Ok, refused2Policy, refused2Text);
    check("refused-with-prior-refusal-recorded",
          refused2Started && !refused2.empty() && refused2 != destW && refused2Attempt &&
              !refused2Ok && refused2Policy == "watertight" &&
              refused2Text.find("non-manifold 8") != std::string::npos,
          "dest=" + toUtf8(refused2.wstring()) + " attempt=" +
              std::string(refused2Attempt ? "1" : "0") + " ok=" +
              std::string(refused2Ok ? "1" : "0") + " policy=" + refused2Policy);
    check("refused-with-prior-no-unowned-glb",
          !std::filesystem::exists(refused2 / "model.glb") &&
              !std::filesystem::exists(refused2 / "export.json"),
          "model.glb/export.json absent in the refused destination");
    check("refused-with-prior-keeps-published-asset",
          g.proj.exportRunDir == destW && g.proj.exportState.hasVerified &&
              g.proj.exportState.glbOnDiskMatchesVerified &&
              g.proj.exportState.verifiedRunDir == destW &&
              g.proj.exportState.verifiedPolicy == L"watertight" &&
              g.proj.exportState.verifiedGlbSha256 == kControlGlbSha &&
              g.proj.exportState.hasAttempt &&
              g.proj.exportState.attemptPolicy == L"watertight" &&
              !g.proj.exportState.attemptOk && g.proj.publishedInferredFaces == 2 &&
              inferredFillLabel(g.proj) == L"inferred fill (published): 2 faces" &&
              g.proj.exportNote.find(L"Verified export: watertight") != std::wstring::npos &&
              g.proj.exportNote.find(L"Last attempt: watertight REFUSED") !=
                  std::wstring::npos &&
              g.proj.exportNote.find(L"verified GLB above is unchanged") !=
                  std::wstring::npos &&
              g.statusLeft.find(L"Failed") == 0,
          "exportRunDirIsPrior=" + std::to_string(g.proj.exportRunDir == destW ? 1 : 0) +
              " verified=" + std::to_string(g.proj.exportState.hasVerified ? 1 : 0) +
              " label=" + toUtf8(inferredFillLabel(g.proj)) + " status=" +
              toUtf8(jsonEscape(g.statusLeft)) + " note=" +
              toUtf8(jsonEscape(g.proj.exportNote)).substr(0, 180));
    check("refused-with-prior-published-bytes-unchanged",
          sha256File(destW / "model.glb") == kControlGlbSha &&
              policyOf(destW) == "watertight" && inferredOf(destW) == 2,
          "prior watertight pair re-hashed after the refusal");
    bool refusedBaselineBindsMesh = false;
    {
        bool ok = false;
        const std::string baselineText = readTextFile(refused / "baseline.json", ok);
        JsonValue baseline;
        if (ok && parseObject(baselineText, baseline) &&
            stringMember(baseline, "kind") == "arcmesh_geometry_baseline") {
            const JsonValue* mesh = baseline.member("mesh");
            refusedBaselineBindsMesh =
                mesh != nullptr && stringMember(*mesh, "sha256") == kRefusedMeshSha;
        }
    }
    check("refused-producer-unchanged",
          sha256File(refused / "mesh.ply") == kRefusedMeshSha && refusedBaselineBindsMesh,
          "meshUnchanged=" +
              std::string(sha256File(refused / "mesh.ply") == kRefusedMeshSha ? "1" : "0") +
              " baselineBindsMesh=" + std::string(refusedBaselineBindsMesh ? "1" : "0") +
              " (the current --freeze baseline schema may differ from the prior fixture)");
    check("refused-with-prior-scene-metrics-from-published",
          g.proj.viewCount == 12 && g.proj.bakeViews == 12 && g.proj.triObservedTexels == 236 &&
              g.proj.triTexels == 407 &&
              std::abs(g.proj.triCoverage - 0.579852579853) < 1e-9,
          "views=" + std::to_string(g.proj.viewCount) + " bakeViews=" +
              std::to_string(g.proj.bakeViews) + " coverage=" +
              std::to_string(g.proj.triCoverage) + " texels=" +
              std::to_string(g.proj.triObservedTexels) + "/" +
              std::to_string(g.proj.triTexels));
    capturePng(outDir / "shots" / "04-refused-with-prior.png");

    // Reopen both destinations: the refused destination must not inherit the
    // published GLB; the published destination must still verify on its own.
    ProjectState reR;
    reR.runDir = refused2;
    const bool reRManifest = readManifest(refused2, reR);
    readExportFacts(refused2, reR);
    check("refused-with-prior-reopen-dest-honest",
          reRManifest && !reR.exportState.hasVerified && reR.exportState.hasAttempt &&
              !reR.exportState.attemptOk && reR.exportState.verifiedRunDir.empty() &&
              reR.publishedInferredFaces < 0 && inferredFillLabel(reR).empty() &&
              reR.exportNote.find(L"No verified export GLB on disk") != std::wstring::npos &&
              !std::filesystem::exists(refused2 / "model.glb") &&
              !std::filesystem::exists(refused2 / "export.json"),
          "manifest=" + std::string(reRManifest ? "1" : "0") + " verified=" +
              std::to_string(reR.exportState.hasVerified ? 1 : 0) + " attemptOk=" +
              std::to_string(reR.exportState.attemptOk ? 1 : 0));
    ProjectState reW2;
    reW2.runDir = destW;
    const bool reW2Manifest = readManifest(destW, reW2);
    readExportFacts(destW, reW2);
    check("refused-with-prior-reopen-published-verified",
          reW2Manifest && reW2.exportState.hasVerified &&
              reW2.exportState.glbOnDiskMatchesVerified &&
              reW2.exportState.verifiedRunDir == destW && reW2.publishedInferredFaces == 2 &&
              inferredFillLabel(reW2) == L"inferred fill (published): 2 faces",
          "manifest=" + std::string(reW2Manifest ? "1" : "0") + " verified=" +
              std::to_string(reW2.exportState.hasVerified ? 1 : 0) + " inferred=" +
              std::to_string(reW2.publishedInferredFaces));

    check("source-fixtures-unchanged",
          sha256File(controlProducer / "mesh.ply") == kControlMeshSha &&
              sha256File(controlProducer / "baseline.json") ==
                  "2d8a5beb2bc03947c8e71a9a2d737ab71b058efe9679c2d91ae3abda70fa1fac" &&
              sha256File(refusedRun / "mesh.ply") == kRefusedMeshSha,
          "the read-only source fixtures were not written by the replay");

    SendMessageW(hwnd, WM_CLOSE, 0, 0);
    pumpFor(200);
    check("window-close-clean", g.destroyed, "WM_DESTROY ran");
    flushJson();
    return passed == static_cast<int>(checks.size()) ? 0 : 1;
}

// Focused advisory-readiness acceptance: same real onReadiness handler and job
// completion path, headless CPU only. Uses completed scan1 models (no new photo
// round), the real CLI, and a completed reconstruction fixture for export/handoff
// preservation. Crafted report files exercise the typed stale/missing/malformed
// reader and the pre-launch stale-report clear.
int runReadinessTest(const std::filesystem::path& outDir, const std::filesystem::path& cli,
                     const std::filesystem::path& imagesDir,
                     const std::filesystem::path& fixturesDir,
                     const std::filesystem::path& oldCli,
                     const std::filesystem::path& exportFixture)
{
    ensureCliRuntimeOnPath();
    std::filesystem::create_directories(outDir / "shots");
    std::filesystem::create_directories(outDir / "runs");
    g.cliExe = cli;
    g.defaultRunRoot = outDir / "runs";
    g.proj.imagesDir = imagesDir;
    probeCliCapabilities();

    wchar_t self[MAX_PATH];
    GetModuleFileNameW(nullptr, self, MAX_PATH);
    const std::string selfSha = sha256File(self);

    std::vector<std::string> checks;
    int passed = 0;
    auto flushJson = [&] {
        std::ostringstream json;
        json << "{\"readiness_test\":\"arcmesh_workbench w4 advisory\",\"cli\":\""
             << toUtf8(jsonEscape(cli.wstring())) << "\",\"workbench\":\""
             << toUtf8(jsonEscape(std::wstring(self))) << "\",\"fixtures\":\""
             << toUtf8(jsonEscape(fixturesDir.wstring())) << "\",\"images\":\""
             << toUtf8(jsonEscape(imagesDir.wstring())) << "\",\"checks\":[";
        for (std::size_t i = 0; i < checks.size(); ++i) {
            if (i) {
                json << ",";
            }
            json << checks[i];
        }
        json << "],\"passed\":" << passed << ",\"total\":" << checks.size() << "}";
        std::ofstream out(outDir / "readiness-test.json", std::ios::trunc);
        out << json.str();
    };
    auto check = [&](const char* name, bool ok, const std::string& detail) {
        std::ostringstream c;
        c << "{\"name\":\"" << name << "\",\"ok\":" << (ok ? "true" : "false")
          << ",\"detail\":\"" << toUtf8(jsonEscape(toWide(detail))) << "\"}";
        checks.push_back(c.str());
        if (ok) {
            ++passed;
        }
        flushJson();
    };

    auto copyTree = [](const std::filesystem::path& src, const std::filesystem::path& dst) {
        std::error_code ec;
        std::filesystem::remove_all(dst, ec);
        std::filesystem::create_directories(dst.parent_path(), ec);
        std::filesystem::copy(src, dst,
                              std::filesystem::copy_options::recursive |
                                  std::filesystem::copy_options::overwrite_existing,
                              ec);
        return !ec && std::filesystem::is_directory(dst, ec);
    };
    auto writeReport = [&](const std::filesystem::path& dir, const std::string& text) {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        std::ofstream out(dir / "readiness.json", std::ios::trunc);
        out << text;
        return !ec && static_cast<bool>(out);
    };
    const std::filesystem::path receipts = outDir / "receipts";
    std::filesystem::create_directories(receipts);

    const std::filesystem::path model12 = fixturesDir / "scan1-12v";
    const std::filesystem::path model4 = fixturesDir / "scan1-4v";
    const std::filesystem::path inconclusive = fixturesDir / "trackless";
    const std::filesystem::path readinessRun = outDir / "runs" / "readiness";
    const std::filesystem::path crafted = outDir / "crafted";
    std::filesystem::create_directories(readinessRun);
    std::filesystem::create_directories(crafted);
    auto saveReceipt = [&](const char* name) {
        std::error_code ec;
        const std::filesystem::path report = receipts / (std::string(name) + ".json");
        const std::filesystem::path log = receipts / (std::string(name) + ".log");
        std::filesystem::copy_file(readinessRun / "readiness.json", report,
                                   std::filesystem::copy_options::overwrite_existing, ec);
        std::filesystem::copy_file(readinessRun / "readiness.log", log,
                                   std::filesystem::copy_options::overwrite_existing, ec);
        return !ec && std::filesystem::exists(report);
    };

    HWND hwnd = createMainWindow(true);
    pumpFor(300);
    check("readiness-window-created", hwnd != nullptr, "SW_SHOWNOACTIVATE");
    check("readiness-cli-usable", g.cliUsable && g.cliHasGeometryOnly,
          "usable=" + std::to_string(g.cliUsable ? 1 : 0) + " geometryOnly=" +
              std::to_string(g.cliHasGeometryOnly ? 1 : 0));
    check("readiness-fixtures-present",
          std::filesystem::is_directory(model12) && std::filesystem::is_directory(model4) &&
              std::filesystem::is_directory(inconclusive) &&
              std::filesystem::is_directory(exportFixture),
          "scan1-12v/scan1-4v/trackless/export-fixture");

    auto runReadiness = [&](const std::filesystem::path& model, int timeoutMs) {
        g.proj.modelDir = model;
        g.proj.imagesDir = imagesDir;
        g.proj.runDir = readinessRun;
        onReadiness();
        const bool started = g.job.running();
        pumpUntil([&] { return !g.job.running(); }, timeoutMs);
        return started;
    };

    // Proceed: the completed 12-view scan1 reconstruction model.
    const bool proceedStarted = runReadiness(model12, 180000);
    check("readiness-proceed-job", proceedStarted && !g.job.running() &&
                                      std::filesystem::exists(readinessRun / "readiness.json"),
          "started=" + std::to_string(proceedStarted ? 1 : 0) + " status=" +
              toUtf8(jsonEscape(g.statusLeft)));
    check("readiness-proceed-advisory",
          g.proj.readiness.known && g.proj.readiness.status == L"proceed" &&
              g.proj.readiness.reason.find(L"decisive") != std::wstring::npos &&
              g.statusLeft.find(L"Readiness: proceed") == 0 &&
              g.statusLeft.find(L"decisive") != std::wstring::npos,
          "status=" + toUtf8(g.proj.readiness.status) + " reason=" +
              toUtf8(g.proj.readiness.reason) + " line=" +
              toUtf8(jsonEscape(g.statusLeft)));
    {
        const ReadinessReport report = readReadinessReport(readinessRun, g.proj);
        check("readiness-proceed-report-typed", report.valid && report.status == L"proceed",
              "valid=" + std::to_string(report.valid ? 1 : 0) + " note=" +
                  toUtf8(report.note));
    }
    check("readiness-proceed-receipt-saved", saveReceipt("proceed"),
          "receipts/proceed.json + .log");
    capturePng(outDir / "shots" / "01-proceed.png");

    // A report from another input set must not be shown as current advice.
    {
        ProjectState changed;
        changed.runDir = readinessRun;
        changed.modelDir = model4;
        changed.imagesDir = imagesDir;
        const ReadinessReport report = readReadinessReport(readinessRun, changed);
        check("readiness-stale-report-rejected",
              !report.valid && report.note.find(L"stale") != std::wstring::npos,
              "valid=" + std::to_string(report.valid ? 1 : 0) + " note=" +
                  toUtf8(report.note));
    }
    // Missing record.
    {
        ProjectState current;
        current.runDir = outDir / "runs" / "no-readiness";
        current.modelDir = model12;
        current.imagesDir = imagesDir;
        const ReadinessReport report = readReadinessReport(current.runDir, current);
        check("readiness-missing-report-no-advisory",
              !report.valid && report.note.find(L"no readiness report") != std::wstring::npos,
              "valid=" + std::to_string(report.valid ? 1 : 0) + " note=" +
                  toUtf8(report.note));
    }
    // Malformed / wrong status / substring-only impostor records.
    {
        const std::string modelText = model12.generic_string();
        const std::string imagesText = imagesDir.generic_string();
        check("readiness-malformed-fixture-written",
              writeReport(crafted / "malformed",
                          "{\"schema_version\":1,\"kind\":\"arcmesh_reconstruction_readiness\","
                          "\"status\":\"proceed\",\"reason\":\"truncated\""),
              "truncated JSON");
        check("readiness-wrong-status-fixture-written",
              writeReport(crafted / "wrong-status",
                          "{\"schema_version\":1,\"kind\":\"arcmesh_reconstruction_readiness\","
                          "\"status\":\"maybe\",\"reason\":\"crafted\",\"model\":\"" +
                              modelText + "\",\"images\":\"" + imagesText + "\"}"),
              "status=maybe");
        check("readiness-substring-fixture-written",
              writeReport(crafted / "substring",
                          "{\"schema_version\":1,\"kind\":\"arcmesh_reconstruction_readiness\","
                          "\"reason\":\"status: proceed\",\"model\":\"" +
                              modelText + "\",\"images\":\"" + imagesText + "\"}"),
              "no status member");
        ProjectState current;
        current.modelDir = model12;
        current.imagesDir = imagesDir;
        const ReadinessReport malformed = readReadinessReport(crafted / "malformed", current);
        const ReadinessReport wrong = readReadinessReport(crafted / "wrong-status", current);
        const ReadinessReport substring = readReadinessReport(crafted / "substring", current);
        check("readiness-malformed-rejected",
              !malformed.valid && malformed.note.find(L"malformed") != std::wstring::npos,
              "note=" + toUtf8(malformed.note));
        check("readiness-wrong-status-rejected",
              !wrong.valid && wrong.note.find(L"invalid readiness status") != std::wstring::npos,
              "note=" + toUtf8(wrong.note));
        check("readiness-substring-impostor-rejected",
              !substring.valid && substring.note.find(L"invalid readiness status") !=
                                      std::wstring::npos,
              "note=" + toUtf8(substring.note));
    }

    // Warn: the completed 4-view scan1 model.
    const bool warnStarted = runReadiness(model4, 180000);
    check("readiness-warn-job", warnStarted && !g.job.running(),
          "started=" + std::to_string(warnStarted ? 1 : 0));
    check("readiness-warn-advisory",
          g.proj.readiness.known && g.proj.readiness.status == L"warn" &&
              g.proj.readiness.reason.find(L"too few") != std::wstring::npos &&
              g.statusLeft.find(L"Readiness: warn") == 0,
          "status=" + toUtf8(g.proj.readiness.status) + " reason=" +
              toUtf8(g.proj.readiness.reason) + " line=" +
              toUtf8(jsonEscape(g.statusLeft)));
    check("readiness-report-follows-inputs",
          readReadinessReport(readinessRun, g.proj).valid,
          "the warn report is bound to the currently selected model/photos");
    check("readiness-warn-receipt-saved", saveReceipt("warn"), "receipts/warn.json + .log");
    capturePng(outDir / "shots" / "02-warn.png");

    // Inconclusive: a model that cannot be loaded; the real CLI reports why.
    const bool inconclusiveStarted = runReadiness(inconclusive, 180000);
    check("readiness-inconclusive-job", inconclusiveStarted && !g.job.running(),
          "started=" + std::to_string(inconclusiveStarted ? 1 : 0));
    check("readiness-inconclusive-advisory",
          g.proj.readiness.known && g.proj.readiness.status == L"inconclusive" &&
              !g.proj.readiness.reason.empty() &&
              g.statusLeft.find(L"Readiness: inconclusive") == 0,
          "status=" + toUtf8(g.proj.readiness.status) + " reason=" +
              toUtf8(g.proj.readiness.reason) + " line=" +
              toUtf8(jsonEscape(g.statusLeft)));
    check("readiness-inconclusive-receipt-saved", saveReceipt("inconclusive"),
          "receipts/inconclusive.json + .log");
    capturePng(outDir / "shots" / "03-inconclusive.png");

    // Older CLI + a planted stale report: onReadiness clears the report before
    // launch; the failed worker leaves no advisory and no stale file.
    {
        const std::string modelText = model12.generic_string();
        const std::string imagesText = imagesDir.generic_string();
        check("readiness-stale-planted",
              writeReport(readinessRun, "{\"schema_version\":1,"
                                        "\"kind\":\"arcmesh_reconstruction_readiness\","
                                        "\"status\":\"proceed\",\"reason\":\"stale planted\","
                                        "\"model\":\"" + modelText + "\",\"images\":\"" +
                                            imagesText + "\"}"),
              "valid report for scan1-12v planted while the selected model is scan1-4v");
        g.cliExe = oldCli;
        probeCliCapabilities();
        g.proj.modelDir = model4;
        g.proj.imagesDir = imagesDir;
        g.proj.runDir = readinessRun;
        onReadiness();
        const bool oldStarted = g.job.running();
        pumpUntil([&] { return !g.job.running(); }, 60000);
        check("readiness-older-cli-unavailable",
              oldStarted && !g.job.running() && !g.proj.readiness.known &&
                  g.proj.readiness.note.find(L"worker failed") != std::wstring::npos &&
                  g.statusLeft.find(L"Readiness unavailable") == 0 &&
                  g.statusLeft.find(L"Mesh remains available") != std::wstring::npos,
              "started=" + std::to_string(oldStarted ? 1 : 0) + " note=" +
                  toUtf8(g.proj.readiness.note) + " line=" +
                  toUtf8(jsonEscape(g.statusLeft)));
        check("readiness-older-cli-cleared-stale",
              presenceOf(readinessRun / "readiness.json") == PathPresence::absent,
              "the previous report was removed before the failed launch");
        capturePng(outDir / "shots" / "04-older-cli.png");
        g.cliExe = cli;
        probeCliCapabilities();
    }

    // Cancel a real readiness job: no advisory from the cancelled attempt.
    {
        g.proj.modelDir = model12;
        g.proj.imagesDir = imagesDir;
        g.proj.runDir = readinessRun;
        onReadiness();
        const bool started = g.job.running();
        pumpFor(500);
        g.job.cancel();
        pumpUntil([&] { return !g.job.running(); }, 30000);
        check("readiness-cancel-no-advisory",
              started && g.statusLeft.find(L"Cancelled") == 0 && !g.proj.readiness.known &&
                  g.proj.readiness.note == L"cancelled",
              "started=" + std::to_string(started ? 1 : 0) + " status=" +
                  toUtf8(jsonEscape(g.statusLeft)) + " note=" +
                  toUtf8(g.proj.readiness.note));
        capturePng(outDir / "shots" / "05-cancel.png");
    }

    // A completed reconstruction fixture: readiness must not alter its verified
    // export pair, workbench state or the verified geometry handoff.
    {
        const std::filesystem::path exportCopy = outDir / "export-fixture";
        const bool copied = copyTree(exportFixture, exportCopy);
        check("readiness-export-fixture-copied", copied, "copied completed reconstruction fixture");
        g.proj.runDir = exportCopy;
        g.proj.modelDir = model12;
        g.proj.imagesDir = imagesDir;
        readExportFacts(exportCopy, g.proj);
        g.proj.exportRunDir = exportCopy;
        bool gsOk = false;
        const std::string gs = readTextFile(exportCopy / "geometry_source.json", gsOk);
        JsonValue gsDoc;
        const bool gsParsed = gsOk && parseObject(gs, gsDoc);
        const JsonValue* gsMesh = gsParsed ? gsDoc.member("mesh") : nullptr;
        const std::string handoffSource =
            gsParsed ? stringMember(gsDoc, "source_run") : std::string();
        const std::string handoffBaseline =
            gsParsed ? stringMember(gsDoc, "baseline") : std::string();
        const std::string handoffMesh =
            gsMesh != nullptr ? stringMember(*gsMesh, "sha256") : std::string();
        ProjectState::GeometryHandoff handoff;
        handoff.valid = gsParsed && !handoffSource.empty() && isSha256Text(handoffMesh);
        handoff.state = handoff.valid ? ProjectState::GeometryHandoff::State::Valid
                                      : ProjectState::GeometryHandoff::State::Invalid;
        handoff.sourceRun = toWide(handoffSource);
        handoff.baseline = toWide(handoffBaseline);
        handoff.meshSha256 = handoffMesh;
        handoff.viewsArg = L"1,2,3,4,5,6,7,8,9,10,11,12";
        g.proj.geometryHandoff = handoff;
        const bool verifiedBefore =
            g.proj.exportState.hasVerified && g.proj.exportState.glbOnDiskMatchesVerified;
        const std::string hExport = sha256File(exportCopy / "export.json");
        const std::string hGlb = sha256File(exportCopy / "model.glb");
        const std::string hState = sha256File(exportCopy / "workbench-state.json");
        const std::string hGeom = sha256File(exportCopy / "geometry_source.json");
        const std::string hMesh = sha256File(exportCopy / "mesh.ply");
        onReadiness();
        const bool started = g.job.running();
        pumpUntil([&] { return !g.job.running(); }, 180000);
        ProjectState after;
        after.runDir = exportCopy;
        readExportFacts(exportCopy, after);
        const bool exportSame = sha256File(exportCopy / "export.json") == hExport &&
                                sha256File(exportCopy / "model.glb") == hGlb &&
                                sha256File(exportCopy / "workbench-state.json") == hState &&
                                sha256File(exportCopy / "geometry_source.json") == hGeom &&
                                sha256File(exportCopy / "mesh.ply") == hMesh;
        check("readiness-preserves-export",
              started && verifiedBefore && exportSame && after.exportState.hasVerified &&
                  after.exportState.glbOnDiskMatchesVerified && g.proj.exportRunDir == exportCopy,
              "exportPairSame=" + std::string(exportSame ? "1" : "0") + " verified=" +
                  std::to_string(after.exportState.hasVerified ? 1 : 0) + " glbMatch=" +
                  std::to_string(after.exportState.glbOnDiskMatchesVerified ? 1 : 0) +
                  " runDirSame=" + std::to_string(g.proj.exportRunDir == exportCopy ? 1 : 0));
        check("readiness-preserves-geometry-handoff",
              handoff.valid && g.proj.geometryHandoff.valid &&
                  g.proj.geometryHandoff.sourceRun == handoff.sourceRun &&
                  g.proj.geometryHandoff.baseline == handoff.baseline &&
                  g.proj.geometryHandoff.meshSha256 == handoff.meshSha256,
              "handoffValid=" + std::to_string(g.proj.geometryHandoff.valid ? 1 : 0) +
                  " sourceKept=" +
                  std::to_string(g.proj.geometryHandoff.sourceRun == handoff.sourceRun ? 1 : 0));
    }

    // Advisory only: a warn/inconclusive readiness never hard-blocks Mesh.
    {
        g.proj.runDir = outDir / "runs" / "mesh-check";
        std::filesystem::create_directories(g.proj.runDir);
        g.proj.modelDir = model12;
        g.proj.imagesDir = imagesDir;
        g.cliExe = cli;
        probeCliCapabilities();
        onMesh();
        const bool meshStarted = g.job.running();
        check("readiness-does-not-block-mesh", meshStarted,
              "started=" + std::to_string(meshStarted ? 1 : 0) + " status=" +
                  toUtf8(jsonEscape(g.statusLeft)));
        if (meshStarted) {
            g.job.cancel();
            pumpUntil([&] { return !g.job.running(); }, 30000);
        }
    }

    SendMessageW(hwnd, WM_CLOSE, 0, 0);
    pumpFor(200);
    check("readiness-window-close-clean", g.destroyed, "WM_DESTROY ran");
    flushJson();
    return passed == static_cast<int>(checks.size()) ? 0 : 1;
}

// Fake monitor fixture: writes a summary.json in the existing dual-lane
// contract shape (lanes ui/graphics + worker) and exits 0 (success) or 1.
// mode: success | ui-fail | graphics-fail | coverage-loss | slow (30 s lease)
int fixtureMonitor(const std::wstring& mode, const std::filesystem::path& outDir)
{
    if (mode == L"slow") {
        Sleep(30000); // self-capping lease; the job object kills it on cancel
        return 0;
    }
    std::filesystem::create_directories(outDir);
    auto lane = [](const char* name, bool ok, double cov) {
        std::ostringstream o;
        o << "{\"phase\":\"load\",\"lane\":\"" << name
          << "\",\"samples\":1757,\"sufficient_coverage\":" << (ok ? "true" : "false")
          << ",\"timeouts\":" << (ok ? 0 : 2) << ",\"errors\":0,\"sampled_span_fraction\":" << cov
          << "}";
        return o.str();
    };
    const bool success = mode == L"success";
    const bool uiOk = success || (mode != L"ui-fail" && mode != L"coverage-loss");
    const bool gfxOk = success || mode != L"graphics-fail";
    // Contract-faithful worker block: echo the pinned hashes/args/timeout from
    // launch.json (parent of outDir) so receipt validation compares real values.
    std::string pinWorkerSha = "fakeWorkerSha256", pinSamplerSha = "fakeSamplerSha256";
    std::wstring pinWorkload = L"Reconstruct", pinArgs = L"fixture";
    long long pinTimeout = 300;
    {
        bool ok = false;
        const std::string lj = readTextFile(outDir.parent_path() / "launch.json", ok);
        if (ok) {
            pinWorkerSha = toUtf8(jsonStringField(lj, "worker_sha256"));
            pinSamplerSha = toUtf8(jsonStringField(lj, "sampler_sha256"));
            pinWorkload = jsonStringField(lj, "workload");
            pinArgs = jsonStringField(lj, "worker_args");
            arcmesh::app::json_parse::JsonValue lv;
            if (arcmesh::app::json_parse::JsonReader(lj).parse(lv)) {
                const auto* t = lv.member("worker_timeout_seconds");
                if (t && t->kind == arcmesh::app::json_parse::JsonValue::Kind::number) {
                    pinTimeout = static_cast<long long>(t->number);
                }
            }
        }
    }
    std::ostringstream json;
    json << "{\"sampler_sha256\":\"" << pinSamplerSha << "\",\"sampler_exit_code\":0"
         << ",\"sampler_timed_out\":false,\"worker\":{\"workload\":\""
         << toUtf8(jsonEscape(pinWorkload)) << "\",\"arguments\":\"" << toUtf8(jsonEscape(pinArgs))
         << "\",\"stop_reason\":\"\",\"sha256\":\"" << pinWorkerSha << "\",\"exit_code\":"
         << (success ? 0 : 1) << ",\"timed_out\":false,\"timeout_seconds\":" << pinTimeout
         << "},\"phases\":[{\"name\":\"load\"}],\"stats\":[" << lane("ui", uiOk, uiOk ? 0.95 : 0.31)
         << "," << lane("graphics", gfxOk, gfxOk ? 0.93 : 0.9) << "]}";
    std::ofstream f(outDir / "summary.json", std::ios::trunc);
    f << json.str();
    return success ? 0 : 1;
}

// Bounded synthetic probe fixtures (this owned exe used as a test child):
//   --fixture-stream   prints a 4 KB line forever (constant streaming)
//   --fixture-stall    prints nothing, never exits (quiet stall)
//   --fixture-inherit  spawns --fixture-lease holding the inherited stdout pipe,
//                      then exits immediately (inherited pipe after parent exit)
//   --fixture-lease    self-terminating after 30 s (protects against leftovers)
int fixtureMain(const std::wstring& mode)
{
    if (mode == L"--fixture-stream") {
        std::string line(64 * 1024, 'x'); // exceeds the 256 KB probe cap almost at once
        line += '\n';
        for (;;) {
            std::fwrite(line.data(), 1, line.size(), stdout);
            std::fflush(stdout);
            Sleep(1);
        }
    }
    if (mode == L"--fixture-stall") {
        Sleep(INFINITE);
        return 0;
    }
    if (mode == L"--fixture-lease") {
        Sleep(30000); // process-lifetime lease: never outlives 30 s
        return 0;
    }
    if (mode == L"--fixture-inherit") {
        wchar_t self[MAX_PATH];
        GetModuleFileNameW(nullptr, self, MAX_PATH);
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE); // grandchild inherits the pipe
        si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
        std::wstring cmd = L"\"" + std::wstring(self) + L"\" --fixture-lease";
        std::vector<wchar_t> buf(cmd.begin(), cmd.end());
        buf.push_back(L'\0');
        PROCESS_INFORMATION pi{};
        CreateProcessW(nullptr, buf.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                       nullptr, nullptr, &si, &pi);
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
        return 0; // parent exits at once; the pipe stays open via the grandchild
    }
    return -1;
}

// Probe fixture test: bounded synthetic children for the three failure shapes,
// plus both real compatible-CLI capability receipts.
int runProbeFixtureTest(const std::filesystem::path& outDir, const std::filesystem::path& cli)
{
    ensureCliRuntimeOnPath();
    std::filesystem::create_directories(outDir);
    wchar_t self[MAX_PATH];
    GetModuleFileNameW(nullptr, self, MAX_PATH);

    std::vector<std::string> checks;
    int passed = 0;
    auto flushJson = [&] {
        std::ostringstream json;
        json << "{\"probe_fixture_test\":\"arcmesh_workbench w4\",\"checks\":[";
        for (std::size_t i = 0; i < checks.size(); ++i) {
            if (i) {
                json << ",";
            }
            json << checks[i];
        }
        json << "],\"passed\":" << passed << ",\"total\":" << checks.size() << "}";
        std::ofstream out(outDir / "probe-fixture-test.json", std::ios::trunc);
        out << json.str();
    };
    auto check = [&](const char* name, bool ok, const std::string& detail) {
        std::ostringstream c;
        c << "{\"name\":\"" << name << "\",\"ok\":" << (ok ? "true" : "false")
          << ",\"detail\":\"" << toUtf8(jsonEscape(toWide(detail))) << "\"}";
        checks.push_back(c.str());
        if (ok) {
            ++passed;
        }
        flushJson();
    };
    auto timedProbe = [&](const std::wstring& args, double& ms, double& wallMs) {
        const auto t0 = std::chrono::steady_clock::now();
        ms = probeCliCapabilities(args);
        wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                     .count();
    };

    g.cliExe = self;
    g.probeDeadlineMs = 3000; // short lease for the synthetic children

    double ms = 0, wall = 0;
    timedProbe(L"--fixture-stream", ms, wall);
    check("fixture-stream-overflow-fail-closed",
          ms < 0.0 && g.probeOverflow && wall < 8000.0,
          "wallMs=" + std::to_string(static_cast<long long>(wall)) + " overflow=" +
              std::to_string(g.probeOverflow ? 1 : 0) + " bytes=" +
              std::to_string(g.lastProbeOutputBytes));

    timedProbe(L"--fixture-stall", ms, wall);
    check("fixture-quiet-stall-bounded",
          ms < 0.0 && !g.probeOverflow && wall >= 2500.0 && wall < 8000.0,
          "wallMs=" + std::to_string(static_cast<long long>(wall)) + " (deadline 3000)");

    timedProbe(L"--fixture-inherit", ms, wall);
    // Parent exits 0 while a grandchild holds the inherited pipe: the probe must
    // return promptly (no blocking ReadFile after parent exit) and mark the CLI
    // unusable (exit 0 is not the expected probe status).
    check("fixture-inherited-pipe-no-hang",
          wall < 8000.0 && !g.cliUsable,
          "wallMs=" + std::to_string(static_cast<long long>(wall)) + " ms=" +
              std::to_string(static_cast<long long>(ms)) +
              " parentExit=" + std::to_string(g.lastProbeExitCode) + " usable=0");

    g.probeDeadlineMs = 10000;
    g.cliExe = cli;
    timedProbe(L"reconstruct", ms, wall);
    check("real-cli-w3-rev3-receipt",
          g.cliUsable && g.cliHasExportPolicy && g.cliHasGeometryOnly && g.cliHasDevice,
          "usable=1 exportPolicy=1 geometryOnly=1 device=1 exit=" +
              std::to_string(g.lastProbeExitCode) + " wallMs=" +
              std::to_string(static_cast<long long>(wall)));

    // Portable second-binary probe: the historical pinned path may be absent
    // or may have been rebuilt with newer flags, so assert only that a real
    // second CLI answers the bounded probe coherently (usable receipt), and
    // RECORD its actual capability flags instead of pinning stale values.
    {
        const std::filesystem::path pinnedCli =
            L"E:/AI/ARCMesh/build/windows-relwithdebinfo/arcmesh.exe";
        std::error_code ec;
        if (!std::filesystem::is_regular_file(pinnedCli, ec) || ec) {
            check("pinned-cli-probe-completes", true,
                  "pinned cli absent at recorded path; bounded probe skipped (portable)");
        } else {
            g.cliExe = pinnedCli;
            timedProbe(L"reconstruct", ms, wall);
            check("pinned-cli-probe-completes", g.cliProbed && g.cliUsable,
                  std::string("usable=") + (g.cliUsable ? "1" : "0") +
                      " exportPolicy=" + (g.cliHasExportPolicy ? "1" : "0") +
                      " geometryOnly=" + (g.cliHasGeometryOnly ? "1" : "0") +
                      " photos=" + (g.cliHasPhotos ? "1" : "0") +
                      " exit=" + std::to_string(g.lastProbeExitCode) +
                      " wallMs=" + std::to_string(static_cast<long long>(wall)));
        }
    }

    flushJson();
    return passed == static_cast<int>(checks.size()) ? 0 : 1;
}

// Monitored-path test with fake monitor receipts (no GPU, no live probes):
// success, taskbar(ui) lane fail, graphics lane fail, lost coverage, preserved
// export on failure, cancellation without orphan, monitor-missing fail-closed.
int runMonitorTest(const std::filesystem::path& outDir, const std::filesystem::path& cli,
                   const std::filesystem::path& modelDirArg,
                   const std::filesystem::path& imagesDirArg)
{
    const std::filesystem::path& modelDir = modelDirArg;
    const std::filesystem::path& imagesDir = imagesDirArg;
    ensureCliRuntimeOnPath();
    std::filesystem::create_directories(outDir / "shots");
    std::filesystem::create_directories(outDir / "runs");
    g.cliExe = cli;
    g.defaultRunRoot = outDir / "runs";
    g.monitorRunRoot = outDir / "monitor-runs";
    g.gpuMonitoredEnabled = true;
    wchar_t self[MAX_PATH];
    GetModuleFileNameW(nullptr, self, MAX_PATH);
    g.fixtureSeamAllowed = true; // internal test mode only: fixture seam permitted
    g.monitorLauncherOverride = self;
    // The monitored launcher bypasses the CLI-usable gate only via override; the
    // real CLI is still probed for receipts.
    probeCliCapabilities();
    g.proj.imagesDir = !imagesDir.empty() ? imagesDir : outDir / "runs";
    g.proj.modelDir = !modelDir.empty() ? modelDir : outDir / "runs";

    std::vector<std::string> checks;
    int passed = 0;
    auto flushJson = [&] {
        std::ostringstream json;
        json << "{\"monitor_test\":\"arcmesh_workbench w4 fake-monitor\",\"checks\":[";
        for (std::size_t i = 0; i < checks.size(); ++i) {
            if (i) {
                json << ",";
            }
            json << checks[i];
        }
        json << "],\"passed\":" << passed << ",\"total\":" << checks.size() << "}";
        std::ofstream out(outDir / "monitor-test.json", std::ios::trunc);
        out << json.str();
    };
    auto check = [&](const char* name, bool ok, const std::string& detail) {
        std::ostringstream c;
        c << "{\"name\":\"" << name << "\",\"ok\":" << (ok ? "true" : "false")
          << ",\"detail\":\"" << toUtf8(jsonEscape(toWide(detail))) << "\"}";
        checks.push_back(c.str());
        if (ok) {
            ++passed;
        }
        flushJson();
    };

    HWND hwnd = createMainWindow(true);
    pumpFor(200);

    auto runCase = [&](const wchar_t* caseName, const std::wstring& mode) {
        g.proj.runDir = outDir / "runs" / caseName;
        std::filesystem::create_directories(g.proj.runDir);
        g.fixtureMonitorMode = mode;
        onGpuMonitored(false);
        pumpUntil([&] { return !g.job.running(); }, 30000);
        parseMonitorOutcome(g.activeMonitorRoot, g.lastMonitor, g.lastJobExitCode);
    };

    runCase(L"success", L"success");
    check("monitor-success", g.lastMonitor.parsed && g.lastMonitor.ok &&
                                  g.lastMonitor.uiLane == L"healthy" &&
                                  g.lastMonitor.graphicsLane == L"healthy",
          toUtf8(g.lastMonitor.detail) + " status=" + toUtf8(jsonEscape(g.statusLeft)));

    runCase(L"ui-fail", L"ui-fail");
    check("monitor-taskbar-lane-fail",
          g.lastMonitor.parsed && !g.lastMonitor.ok && g.lastMonitor.uiLane != L"healthy",
          toUtf8(g.lastMonitor.detail) + " status=" + toUtf8(jsonEscape(g.statusLeft)));

    runCase(L"graphics-fail", L"graphics-fail");
    check("monitor-graphics-lane-fail",
          g.lastMonitor.parsed && !g.lastMonitor.ok && g.lastMonitor.graphicsLane != L"healthy",
          toUtf8(g.lastMonitor.detail));

    runCase(L"coverage-loss", L"coverage-loss");
    check("monitor-lost-coverage",
          g.lastMonitor.parsed && !g.lastMonitor.ok &&
              (g.lastMonitor.uiLane == L"coverage_lost" || g.lastMonitor.uiCoverage < 0.7),
          toUtf8(g.lastMonitor.detail));

    // Preserved export on monitored failure: plant a verified preserve export in
    // the run dir, run a failing monitored job, re-read: verified GLB must stay.
    {
        g.proj.runDir = outDir / "runs" / "preserved";
        std::filesystem::create_directories(g.proj.runDir);
        {
            std::ofstream glb(g.proj.runDir / "model.glb", std::ios::binary);
            glb << "FAKE-PRESERVE-GLB";
            glb.close();
        }
        const std::string plantedSha = sha256File(g.proj.runDir / "model.glb");
        {
            std::ofstream ex(g.proj.runDir / "export.json", std::ios::trunc);
            ex << "{\"policy\":\"preserve\",\"ok\":true,\"inferred_faces\":0,\"glb_sha256\":\""
               << plantedSha << "\"}";
        }
        readExportFacts(g.proj.runDir, g.proj);
        writeExportState(g.proj.runDir, g.proj);
        const std::string shaBefore = sha256File(g.proj.runDir / "model.glb");
        g.fixtureMonitorMode = L"graphics-fail";
        onGpuMonitored(false);
        pumpUntil([&] { return !g.job.running(); }, 30000);
        ProjectState re;
        re.runDir = g.proj.runDir;
        readExportFacts(g.proj.runDir, re);
        const std::string shaAfter = sha256File(g.proj.runDir / "model.glb");
        check("monitor-failure-preserves-verified-export",
              re.exportState.hasVerified && re.exportState.glbOnDiskMatchesVerified &&
                  shaBefore == shaAfter && re.exportState.verifiedPolicy == L"preserve",
              "verifiedPolicy=" + toUtf8(re.exportState.verifiedPolicy) + " shaStable=" +
                  std::string(shaBefore == shaAfter ? "1" : "0") + " glbMatches=" +
                  std::to_string(re.exportState.glbOnDiskMatchesVerified ? 1 : 0));
    }

    // Cancellation: slow fake monitor; cancel must kill the owned child via the
    // job object — verify the pid is gone (no orphan).
    {
        g.proj.runDir = outDir / "runs" / "cancel";
        std::filesystem::create_directories(g.proj.runDir);
        g.fixtureMonitorMode = L"slow";
        onGpuMonitored(false);
        pumpFor(600);
        const unsigned long pid = g.job.childPid();
        const bool wasRunning = g.job.running() && pid != 0;
        g.job.cancel();
        pumpUntil([&] { return !g.job.running(); }, 15000);
        HANDLE h = pid ? OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid) : nullptr;
        DWORD code = 0;
        bool alive = false;
        if (h) {
            alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
            CloseHandle(h);
        }
        check("monitor-cancel-no-orphan",
              wasRunning && g.statusLeft.find(L"Cancelled") == 0 && !alive,
              "pid=" + std::to_string(pid) + " aliveAfterCancel=" + std::string(alive ? "1" : "0") +
                  " status=" + toUtf8(jsonEscape(g.statusLeft)));
    }

    // Monitor/runtime unavailable -> fail closed, job refused, no CPU fallback.
    {
        g.monitorLauncherOverride = L"D:/ARCMesh-w4-workbench/no-such-monitor.exe";
        g.proj.runDir = outDir / "runs" / "nomonitor";
        std::filesystem::create_directories(g.proj.runDir);
        onGpuMonitored(false);
        check("monitor-missing-fail-closed",
              !g.job.running() && g.statusLeft.find(L"fail closed") != std::wstring::npos,
              "status=" + toUtf8(jsonEscape(g.statusLeft)));
        g.monitorLauncherOverride = self;
    }

    // CPU actions remain usable alongside.
    {
        g.proj.runDir = outDir / "runs" / "cpu-still-ok";
        std::filesystem::create_directories(g.proj.runDir);
        const bool cpu = g.job.start(hwnd, g.cliExe,
                                     {L"extract", L"--shape", L"sphere", L"--resolution", L"24",
                                      L"--output", (g.proj.runDir / "s.ply").wstring(), L"--json"},
                                     g.proj.runDir / "cpu.log", L"cpu-extract");
        pumpUntil([&] { return !g.job.running(); }, 30000);
        check("cpu-actions-still-work",
              cpu && std::filesystem::exists(g.proj.runDir / "s.ply"),
              "start=" + std::to_string(cpu ? 1 : 0) + " lastError=" +
                  std::to_string(g.job.lastError()) + " ply=" +
                  std::to_string(std::filesystem::exists(g.proj.runDir / "s.ply") ? 1 : 0));
    }

    capturePng(outDir / "shots" / "monitor-test.png");
    SendMessageW(hwnd, WM_CLOSE, 0, 0);
    pumpFor(200);
    flushJson();
    return passed == static_cast<int>(checks.size()) ? 0 : 1;
}

// Executable-relative default monitor contract (no GPU, no worker launches).
// Proves that a foreign CWD cannot change the resolved script; that installed,
// root and development build layouts find the approved pin; that a stub is
// rejected (even when an approved copy exists in a fallback directory); that
// the production preflight hashes the packaged worker/sampler/script; and that
// the normal GUI handler refuses cleanly with zero Job members when the script
// is missing or when the mandatory witness is absent.
int runMonitorDefaultTest(const std::filesystem::path& outDir,
                          const std::filesystem::path& cli)
{
    ensureCliRuntimeOnPath();
    std::error_code ec;
    std::filesystem::create_directories(outDir / "runs", ec);
    std::filesystem::create_directories(outDir / "monitor-runs", ec);
    g.cliExe = cli;
    g.defaultRunRoot = outDir / "runs";
    g.monitorRunRoot = outDir / "monitor-runs";
    g.gpuMonitoredEnabled = true;
    g.fixtureSeamAllowed = false;
    g.monitorScript.clear();
    g.monitorScriptOverride.clear();
    g.monitorLauncherOverride.clear();

    std::vector<std::string> checks;
    int passed = 0;
    auto flushJson = [&] {
        std::ostringstream json;
        json << "{\"monitor_default_test\":\"arcmesh_workbench executable-relative monitor\","
                "\"checks\":[";
        for (std::size_t i = 0; i < checks.size(); ++i) {
            if (i) {
                json << ",";
            }
            json << checks[i];
        }
        json << "],\"passed\":" << passed << ",\"total\":" << checks.size() << "}";
        std::ofstream out(outDir / "monitor-default-test.json", std::ios::trunc);
        out << json.str();
    };
    auto check = [&](const char* name, bool ok, const std::string& detail) {
        std::ostringstream c;
        c << "{\"name\":\"" << name << "\",\"ok\":" << (ok ? "true" : "false")
          << ",\"detail\":\"" << toUtf8(jsonEscape(toWide(detail))) << "\"}";
        checks.push_back(c.str());
        if (ok) {
            ++passed;
        }
        flushJson();
    };

    HWND hwnd = createMainWindow(true);
    check("default-window-created", hwnd != nullptr, hwnd ? "SW_SHOWNOACTIVATE" : "failed");
    pumpFor(200);

    const std::filesystem::path exeDir = executableDirectory();
    const std::filesystem::path packageRoot = exeDir.parent_path();
    const std::filesystem::path installedScript =
        std::filesystem::weakly_canonical(exeDir / L".." / L"tools" /
                                              L"run_desktop_probe.ps1",
                                          ec);
    std::filesystem::path resolved;
    std::wstring detail;
    const bool resolvedOk = resolveDefaultMonitorScript(resolved, detail);
    check("default-resolves-approved-packaged-tools",
          resolvedOk && resolved == installedScript && sha256File(resolved) ==
              kApprovedMonitorScriptSha256,
          "exeDir=" + toUtf8(exeDir.wstring()) + " resolved=" + toUtf8(resolved.wstring()) +
              " detail=" + toUtf8(detail));

    const std::filesystem::path cwd = std::filesystem::current_path(ec);
    std::error_code relEc;
    const std::filesystem::path rel = std::filesystem::relative(cwd, packageRoot, relEc);
    const bool cwdInsidePackage =
        !relEc && !rel.empty() && !rel.is_absolute() &&
        rel.native().rfind(L"..", 0) != 0;
    check("default-cwd-independent-foreign-launch",
          !ec && !cwdInsidePackage,
          "cwd=" + toUtf8(cwd.wstring()) + " packageRoot=" + toUtf8(packageRoot.wstring()) +
              " insidePackage=" + std::to_string(cwdInsidePackage ? 1 : 0));

    const std::filesystem::path approvedBytes = resolvedOk ? resolved : installedScript;

    auto writeStub = [&](const std::filesystem::path& path) {
        std::filesystem::create_directories(path.parent_path(), ec);
        std::ofstream stub(path, std::ios::binary | std::ios::trunc);
        stub << "# stub monitor, deliberately not the approved contract\n"
                "Write-Output 'stub'\n";
    };
    auto copyApproved = [&](const std::filesystem::path& path) {
        std::filesystem::create_directories(path.parent_path(), ec);
        std::filesystem::copy_file(approvedBytes, path,
                                   std::filesystem::copy_options::overwrite_existing, ec);
        return !ec && sha256File(path) == kApprovedMonitorScriptSha256;
    };

    // (a) installed layout: <root>/bin/arcmesh_workbench.exe, <root>/tools/script
    {
        const auto root = outDir / "layout-installed";
        const auto bin = root / "bin";
        std::filesystem::create_directories(bin, ec);
        const bool copied = copyApproved(root / "tools" / "run_desktop_probe.ps1");
        std::filesystem::path got;
        std::wstring d;
        const bool ok = resolveMonitorScriptInLayout(bin, got, d);
        check("default-installed-layout-bin-parent-tools",
              copied && ok &&
                  got == std::filesystem::weakly_canonical(
                             root / "tools" / "run_desktop_probe.ps1", ec),
              "got=" + toUtf8(got.wstring()) + " detail=" + toUtf8(d));
    }
    // (b) root layout: <root>/arcmesh_workbench.exe, <root>/tools/script
    {
        const auto root = outDir / "layout-root";
        std::filesystem::create_directories(root, ec);
        const bool copied = copyApproved(root / "tools" / "run_desktop_probe.ps1");
        std::filesystem::path got;
        std::wstring d;
        const bool ok = resolveMonitorScriptInLayout(root, got, d);
        check("default-root-layout-tools",
              copied && ok &&
                  got == std::filesystem::weakly_canonical(
                             root / "tools" / "run_desktop_probe.ps1", ec),
              "got=" + toUtf8(got.wstring()) + " detail=" + toUtf8(d));
    }
    // (c) development build layout: <root>/build/<config>/exe, <root>/tools/script
    {
        const auto root = outDir / "layout-dev";
        const auto build = root / "build" / "windows-relwithdebinfo";
        std::filesystem::create_directories(build, ec);
        const bool copied = copyApproved(root / "tools" / "run_desktop_probe.ps1");
        std::filesystem::path got;
        std::wstring d;
        const bool ok = resolveMonitorScriptInLayout(build, got, d);
        check("default-dev-build-layout-grandparent-tools",
              copied && ok &&
                  got == std::filesystem::weakly_canonical(
                             root / "tools" / "run_desktop_probe.ps1", ec),
              "got=" + toUtf8(got.wstring()) + " detail=" + toUtf8(d));
    }
    // (d) missing dependency fails closed.
    {
        const auto bin = outDir / "layout-missing" / "bin";
        std::filesystem::create_directories(bin, ec);
        std::filesystem::path got;
        std::wstring d;
        check("default-missing-script-fails-closed",
              !resolveMonitorScriptInLayout(bin, got, d) && got.empty(),
              "detail=" + toUtf8(d));
    }
    // (e) a same-named stub at the first candidate is rejected, not used.
    {
        const auto root = outDir / "layout-stub";
        const auto bin = root / "bin";
        std::filesystem::create_directories(bin, ec);
        writeStub(root / "tools" / "run_desktop_probe.ps1");
        std::filesystem::path got;
        std::wstring d;
        check("default-stub-script-fails-closed",
              !resolveMonitorScriptInLayout(bin, got, d) && got.empty() &&
                  d.find(L"unapproved") != std::wstring::npos,
              "detail=" + toUtf8(d));
    }
    // (f) a stub in <bin>/tools must not fall through to an approved copy in
    // <root>/tools: the first canonical candidate is authoritative.
    {
        const auto root = outDir / "layout-near-stub";
        const auto bin = root / "bin";
        std::filesystem::create_directories(bin, ec);
        writeStub(bin / "tools" / "run_desktop_probe.ps1");
        copyApproved(root / "tools" / "run_desktop_probe.ps1");
        std::filesystem::path got;
        std::wstring d;
        check("default-near-stub-does-not-fall-through",
              !resolveMonitorScriptInLayout(bin, got, d) && got.empty() &&
                  d.find(L"unapproved") != std::wstring::npos &&
                  d.find(L"layout-near-stub") != std::wstring::npos,
              "detail=" + toUtf8(d));
    }

    g.fixtureSeamAllowed = false;
    g.monitorScript.clear();
    g.monitorScriptOverride.clear();
    g.monitorLauncherOverride.clear();
    g.cliExe = cli;
    MonitorPreflight pf;
    const std::filesystem::path pfRoot = outDir / "preflight-real";
    std::filesystem::create_directories(pfRoot, ec);
    const bool pfOk = runMonitorPreflight(pfRoot, false, pf);
    bool pjOk = false;
    const std::string pj = readTextFile(pfRoot / "preflight.json", pjOk);
    const std::filesystem::path samplerExe =
        cli.parent_path() / "arcmesh_desktop_probe.exe";
    check("default-preflight-hashes-packaged-identities",
          pfOk && pf.leaseAcquired && pjOk &&
              pf.scriptSha == kApprovedMonitorScriptSha256 &&
              pf.samplerSha == sha256File(samplerExe) &&
              pf.workerSha == sha256File(cli) && isSha256Text(pf.powershellSha) &&
              isSha256Text(pf.oneApiLibSha) &&
              pj.find("\"monitor_script_sha256\":\"" + std::string(kApprovedMonitorScriptSha256) +
                      "\"") != std::string::npos,
          "pfOk=" + std::to_string(pfOk ? 1 : 0) + " detail=" + toUtf8(pf.detail) +
              " scriptSha=" + pf.scriptSha.substr(0, 12) + " samplerSha=" +
              pf.samplerSha.substr(0, 12));
    releaseNamedMonitorLease();

    // Normal handler, production mode, default resolution, but no witness: it
    // must fail closed after preflight and own zero children.
    g.cliUsable = true; // resolution/preflight contract only; no worker is launched
    g.gpuMonitoredEnabled = true;
    g.fixtureSeamAllowed = false;
    g.monitorScript.clear();
    g.monitorScriptOverride.clear();
    g.monitorLauncherOverride.clear();
    g.witnessOk = false;
    std::filesystem::create_directories(outDir / "images", ec);
    std::filesystem::create_directories(outDir / "model", ec);
    g.proj.imagesDir = outDir / "images";
    g.proj.modelDir = outDir / "model";
    g.proj.runDir = outDir / "runs" / "handler-default-no-witness";
    std::filesystem::create_directories(g.proj.runDir, ec);
    onGpuMonitored(false);
    const int handlerRemaining = countRemainingArcmeshProcesses();
    check("default-handler-preflight-then-witness-refusal-zero-children",
          !g.job.running() && g.job.childPid() == 0 && handlerRemaining == 0 &&
              g.statusLeft.find(L"witness") != std::wstring::npos,
          "status=" + toUtf8(jsonEscape(g.statusLeft)) + " childPid=" +
              std::to_string(g.job.childPid()) + " remaining=" +
              std::to_string(handlerRemaining));
    releaseNamedMonitorLease();

    // Missing explicit script: refusal before any worker, zero children.
    g.monitorScript = outDir / "no-such-monitor.ps1";
    g.proj.runDir = outDir / "runs" / "handler-missing-script";
    std::filesystem::create_directories(g.proj.runDir, ec);
    onGpuMonitored(false);
    const int missingRemaining = countRemainingArcmeshProcesses();
    check("default-handler-missing-script-zero-children",
          !g.job.running() && g.job.childPid() == 0 && missingRemaining == 0 &&
              g.statusLeft.find(L"monitor script") != std::wstring::npos,
          "status=" + toUtf8(jsonEscape(g.statusLeft)) + " childPid=" +
              std::to_string(g.job.childPid()) + " remaining=" +
              std::to_string(missingRemaining));

    SendMessageW(hwnd, WM_CLOSE, 0, 0);
    pumpFor(200);
    flushJson();
    return passed == static_cast<int>(checks.size()) ? 0 : 1;
}

// Seam test: drives the monitored actions through the REAL launcher seam
// (powershell -File <script> -BuildDir … -RunRoot … -Workload … -ReconstructArgs …)
// with a stub monitor script at that same seam, asserting argv round-trip
// (paths with spaces, single explicit --device gpu, leading workload token),
// lane outcomes, per-job receipt binding, malformed/missing receipts, and
// cancellation of the spawned grandchild via the job object.
int runSeamTest(const std::filesystem::path& outDir, const std::filesystem::path& cli,
                const std::filesystem::path& stub, const std::filesystem::path& modelDir,
                const std::filesystem::path& imagesDir)
{
    ensureCliRuntimeOnPath();
    std::filesystem::create_directories(outDir / "shots");
    std::filesystem::create_directories(outDir / "runs");
    g.cliExe = cli;
    g.defaultRunRoot = outDir / "runs";
    g.monitorRunRoot = outDir / "monitor-runs";
    g.gpuMonitoredEnabled = true;
    g.fixtureSeamAllowed = true; // internal test mode only: stub script is a fixture
    g.monitorScriptOverride = stub;
    probeCliCapabilities();
    g.proj.imagesDir = imagesDir;
    g.proj.modelDir = modelDir;

    std::vector<std::string> checks;
    int passed = 0;
    auto flushJson = [&] {
        std::ostringstream json;
        json << "{\"seam_test\":\"arcmesh_workbench w4 stub-monitor seam\",\"stub\":\""
             << toUtf8(jsonEscape(stub.wstring())) << "\",\"checks\":[";
        for (std::size_t i = 0; i < checks.size(); ++i) {
            if (i) {
                json << ",";
            }
            json << checks[i];
        }
        json << "],\"passed\":" << passed << ",\"total\":" << checks.size() << "}";
        std::ofstream out(outDir / "seam-test.json", std::ios::trunc);
        out << json.str();
    };
    auto check = [&](const char* name, bool ok, const std::string& detail) {
        std::ostringstream c;
        c << "{\"name\":\"" << name << "\",\"ok\":" << (ok ? "true" : "false")
          << ",\"detail\":\"" << toUtf8(jsonEscape(toWide(detail))) << "\"}";
        checks.push_back(c.str());
        if (ok) {
            ++passed;
        }
        flushJson();
    };

    HWND hwnd = createMainWindow(true);
    pumpFor(200);

    auto runStub = [&](const wchar_t* caseName, const std::wstring& mode, bool align) {
        g.proj.runDir = outDir / "runs" / caseName; // names contain spaces on purpose
        std::filesystem::create_directories(g.proj.runDir);
        SetEnvironmentVariableW(L"ARCMESH_STUB_MODE", mode.c_str());
        onGpuMonitored(align);
        pumpUntil([&] { return !g.job.running(); }, 40000);
        parseMonitorOutcome(g.activeMonitorRoot, g.lastMonitor, g.lastJobExitCode);
    };
    auto readArgv = [&](std::string& argvText) {
        std::error_code ec;
        for (const auto& e :
             std::filesystem::recursive_directory_iterator(g.activeMonitorRoot, ec)) {
            if (e.is_regular_file() && e.path().filename() == "argv.txt") {
                bool ok = false;
                argvText = readTextFile(e.path(), ok);
                return ok;
            }
        }
        return false;
    };

    // 1) success, reconstruct, run dir with a space in the path
    runStub(L"case success", L"success", false);
    {
        std::string argv;
        const bool gotArgv = readArgv(argv);
        int deviceCount = 0;
        for (std::size_t p = argv.find("--device"); p != std::string::npos;
             p = argv.find("--device", p + 1)) {
            ++deviceCount;
        }
        const bool firstToken = argv.find("ARGS=reconstruct ") != std::string::npos;
        const bool gpuOnce = deviceCount == 1 && argv.find("--device gpu") != std::string::npos;
        const bool spacedPath = argv.find("case success") != std::string::npos;
        check("seam-reconstruct-success-argv-roundtrip",
              g.lastMonitor.parsed && g.lastMonitor.ok && gotArgv && firstToken && gpuOnce &&
                  spacedPath,
              toUtf8(g.lastMonitor.detail) + " firstToken=" + std::to_string(firstToken ? 1 : 0) +
                  " deviceCount=" + std::to_string(deviceCount) + " spacedPath=" +
                  std::to_string(spacedPath ? 1 : 0));
    }

    // 2) monitored Align through the same seam
    runStub(L"case align", L"success", true);
    {
        std::string argv;
        const bool gotArgv = readArgv(argv);
        check("seam-align-success",
              g.lastMonitor.ok && gotArgv && argv.find("WORKLOAD=Align") != std::string::npos &&
                  argv.find("ARGS=align ") != std::string::npos,
              toUtf8(g.lastMonitor.detail));
    }

    runStub(L"case ui fail", L"ui-fail", false);
    check("seam-taskbar-lane-fail", g.lastMonitor.parsed && !g.lastMonitor.ok &&
                                        g.lastMonitor.uiLane != L"healthy",
          toUtf8(g.lastMonitor.detail));

    runStub(L"case gfx fail", L"graphics-fail", false);
    check("seam-graphics-lane-fail", g.lastMonitor.parsed && !g.lastMonitor.ok &&
                                         g.lastMonitor.graphicsLane != L"healthy",
          toUtf8(g.lastMonitor.detail));

    runStub(L"case cov loss", L"coverage-loss", false);
    check("seam-lost-coverage", g.lastMonitor.parsed && !g.lastMonitor.ok,
          toUtf8(g.lastMonitor.detail));

    // per-job receipt binding: this job's summary must live under ITS OWN root,
    // and a previous success must not qualify this failure.
    {
        const std::wstring ownRoot = g.activeMonitorRoot.wstring();
        const bool bound = g.lastMonitor.summaryPath.find(ownRoot) == 0;
        check("seam-per-job-receipt-binding", bound && !g.lastMonitor.ok,
              "summaryUnderOwnRoot=" + std::string(bound ? "1" : "0") + " ok=" +
                  std::to_string(g.lastMonitor.ok ? 1 : 0));
    }

    runStub(L"case malformed", L"malformed", false);
    check("seam-malformed-receipt-fails", !g.lastMonitor.ok,
          toUtf8(g.lastMonitor.detail));

    runStub(L"case nosummary", L"nosummary", false);
    check("seam-missing-receipt-fails-closed", !g.lastMonitor.parsed && !g.lastMonitor.ok,
          toUtf8(g.lastMonitor.detail));

    runStub(L"case badhash", L"badhash", false);
    check("seam-wrong-worker-hash-fails",
          g.lastMonitor.parsed && !g.lastMonitor.ok &&
              g.lastMonitor.detail.find(L"sha256") != std::wstring::npos,
          toUtf8(g.lastMonitor.detail));

    runStub(L"case nofields", L"nofields", false);
    check("seam-missing-worker-fields-fail", g.lastMonitor.parsed && !g.lastMonitor.ok,
          toUtf8(g.lastMonitor.detail));

    runStub(L"case badexit", L"badexit", false);
    check("seam-ok-receipt-bad-launcher-exit-fails",
          g.lastMonitor.parsed && !g.lastMonitor.ok && g.lastMonitor.launcherExit != 0,
          toUtf8(g.lastMonitor.detail));

    runStub(L"case truncated", L"truncated", false);
    check("seam-truncated-receipt-fails", !g.lastMonitor.ok, toUtf8(g.lastMonitor.detail));

    // Worker arguments in the receipt must match the launch pin exactly.
    runStub(L"case wrongargs", L"wrongargs", false);
    check("seam-wrong-worker-arguments-fail",
          g.lastMonitor.parsed && !g.lastMonitor.ok &&
              g.lastMonitor.detail.find(L"arguments") != std::wstring::npos,
          toUtf8(g.lastMonitor.detail));

    // Malformed numeric receipt controls: absent, fractional, wrong-typed and
    // nonsensical lane counts must all fail closed; a wrong timeout pin fails.
    runStub(L"case frac samples", L"fracsamples", false);
    check("seam-fractional-lane-count-fails",
          g.lastMonitor.parsed && !g.lastMonitor.ok &&
              g.lastMonitor.detail.find(L"fractional") != std::wstring::npos,
          toUtf8(g.lastMonitor.detail));
    runStub(L"case no samples", L"nosamples", false);
    check("seam-absent-lane-count-fails",
          g.lastMonitor.parsed && !g.lastMonitor.ok &&
              g.lastMonitor.detail.find(L"absent") != std::wstring::npos,
          toUtf8(g.lastMonitor.detail));
    runStub(L"case str samples", L"strsamples", false);
    check("seam-wrong-type-lane-count-fails",
          g.lastMonitor.parsed && !g.lastMonitor.ok &&
              g.lastMonitor.detail.find(L"wrong type") != std::wstring::npos,
          toUtf8(g.lastMonitor.detail));
    runStub(L"case zero samples", L"zerosamples", false);
    check("seam-nonsensical-lane-count-fails",
          g.lastMonitor.parsed && !g.lastMonitor.ok &&
              g.lastMonitor.detail.find(L"nonsensical") != std::wstring::npos,
          toUtf8(g.lastMonitor.detail));
    runStub(L"case wrong timeout", L"wrongtimeout", false);
    check("seam-wrong-timeout-pin-fails",
          g.lastMonitor.parsed && !g.lastMonitor.ok &&
              g.lastMonitor.detail.find(L"timeout") != std::wstring::npos,
          toUtf8(g.lastMonitor.detail));

    // An invalid receipt must not alter the pinned model: monitored Align with
    // a bad worker hash keeps the previous modelDir (no stale reuse, no clobber).
    {
        g.proj.modelDir = modelDir.empty() ? outDir / "sentinel-model" : modelDir;
        const std::filesystem::path before = g.proj.modelDir;
        SetEnvironmentVariableW(L"ARCMESH_STUB_IMAGES", g.proj.imagesDir.c_str());
        runStub(L"case badhash align", L"badhash", true);
        check("seam-invalid-receipt-keeps-previous-model",
              !g.lastMonitor.ok && g.proj.modelDir == before,
              "modelDirBefore=" + toUtf8(before.wstring()) + " modelDirAfter=" +
                  toUtf8(g.proj.modelDir.wstring()) + " monitor=" + toUtf8(g.lastMonitor.detail));
        g.proj.modelDir = modelDir;
    }

    // Real native Align handoff: strict COLMAP validation of an actual worker
    // output (copied native scan1 model) against the pinned images folder.
    {
        const std::filesystem::path srcModel = modelDir;
        const std::filesystem::path realModel = outDir / "real-align-model";
        std::error_code ec;
        if (std::filesystem::exists(srcModel, ec) && !g.proj.imagesDir.empty()) {
            std::filesystem::remove_all(realModel, ec);
            std::filesystem::create_directories(realModel, ec);
            for (const char* f : {"cameras.txt", "images.txt", "points3D.txt"}) {
                std::filesystem::copy_file(srcModel / f, realModel / f,
                                           std::filesystem::copy_options::overwrite_existing, ec);
            }
            std::size_t registered = 0, eligible = 0, omitted = 0;
            std::wstring vErr;
            const bool ok = validateAlignOutput(realModel, g.proj.imagesDir, registered, eligible,
                                                omitted, vErr);
            check("seam-real-native-align-handoff-valid",
                  ok && registered == 12 && eligible == 12 && omitted == 0,
                  "registered=" + std::to_string(registered) + " eligible=" +
                      std::to_string(eligible) + " omitted=" + std::to_string(omitted) +
                      " err=" + toUtf8(vErr));
            // Negative control: a name that is not in the input folder must be
            // rejected as partial (distinct from a stale silent reuse).
            std::size_t regBad = 0, eligBad = 0, omitBad = 0;
            std::wstring vErr2;
            const bool bad = validateAlignOutput(realModel, outDir / "empty-images", regBad,
                                                 eligBad, omitBad, vErr2);
            check("seam-partial-align-rejected-distinctly", !bad && regBad == 12,
                  "rejected=" + std::string(bad ? "0" : "1") + " err=" + toUtf8(vErr2));
            // Omitted inputs are reported distinctly: a model registering only a
            // subset of the eligible inputs stays valid but reports the omission.
            {
                const std::filesystem::path subModel = outDir / "real-align-model-subset";
                std::filesystem::remove_all(subModel, ec);
                std::filesystem::create_directories(subModel, ec);
                std::filesystem::copy_file(realModel / "cameras.txt", subModel / "cameras.txt",
                                           std::filesystem::copy_options::overwrite_existing, ec);
                {
                    // subset has no 3D points: tracks would reference omitted images
                    std::ofstream pts(subModel / "points3D.txt", std::ios::trunc);
                    pts << "# no points in the subset model\n";
                }
                std::ifstream in(realModel / "images.txt");
                std::ostringstream kept;
                std::string header, points;
                int images = 0;
                while (images < 8 && std::getline(in, header)) {
                    if (header.empty() || header[0] == '#') {
                        continue;
                    }
                    do {
                        if (!std::getline(in, points)) {
                            points.clear();
                        }
                    } while (points.empty() || points[0] == '#');
                    kept << header << "\n\n"; // header + empty POINTS2D line (no 3D refs)
                    ++images;
                }
                {
                    std::ofstream out(subModel / "images.txt", std::ios::trunc);
                    out << kept.str();
                } // closed+flushed before validateAlignOutput reads it back
                std::size_t regSub = 0, eligSub = 0, omitSub = 0;
                std::wstring vErr3;
                const bool okSub = validateAlignOutput(subModel, g.proj.imagesDir, regSub,
                                                       eligSub, omitSub, vErr3);
                check("seam-omitted-inputs-reported-distinctly",
                      okSub && regSub == 8 && eligSub == 12 && omitSub == 4,
                      "registered=" + std::to_string(regSub) + " eligible=" +
                          std::to_string(eligSub) + " omitted=" + std::to_string(omitSub) +
                          " err=" + toUtf8(vErr3));
            }
        } else {
            check("seam-real-native-align-handoff-valid", false,
                  "source model or images dir missing");
            check("seam-partial-align-rejected-distinctly", false,
                  "source model or images dir missing");
        }
    }

    // GPU Align from Photos only (no model dir): publishes a fresh model.
    {
        g.proj.modelDir.clear();
        SetEnvironmentVariableW(L"ARCMESH_STUB_IMAGES", g.proj.imagesDir.c_str());
        runStub(L"case galign", L"success", true);
        const bool published = g.lastMonitor.ok &&
                               g.proj.modelDir.filename() == L"align-gpu" &&
                               std::filesystem::exists(g.proj.modelDir / "cameras.txt");
        check("seam-gpu-align-photos-only-publishes-model", published,
              "modelDir=" + toUtf8(g.proj.modelDir.wstring()) + " monitor=" +
                  toUtf8(g.lastMonitor.detail));
    }

    // GPU Reconstruct must consume that freshly published model.
    {
        runStub(L"case grecon", L"success", false);
        std::string argv;
        const bool gotArgv = readArgv(argv);
        check("seam-gpu-recon-consumes-published-model",
              g.lastMonitor.ok && gotArgv && argv.find("align-gpu") != std::string::npos,
              "argvHasAlignGpu=" +
                  std::string((gotArgv && argv.find("align-gpu") != std::string::npos) ? "1" : "0"));
    }

    // No competing launch: a second monitored action while one runs is refused.
    {
        g.proj.runDir = outDir / "runs" / "case slow2";
        std::filesystem::create_directories(g.proj.runDir);
        SetEnvironmentVariableW(L"ARCMESH_STUB_MODE", L"slow");
        onGpuMonitored(false);
        pumpFor(800);
        const unsigned long pid1 = g.job.childPid();
        const std::wstring before = g.statusLeft;
        onGpuMonitored(false); // must be refused as duplicate
        check("seam-no-competing-launch",
              pid1 != 0 && g.job.childPid() == pid1 &&
                  g.statusLeft.find(L"duplicate refused") != std::wstring::npos,
              "pidStable=" + std::string(g.job.childPid() == pid1 ? "1" : "0") + " status=" +
                  toUtf8(jsonEscape(g.statusLeft)) + " (before: " +
                  toUtf8(jsonEscape(before)) + ")");
        g.job.cancel();
        pumpUntil([&] { return !g.job.running(); }, 15000);
    }

    // cancellation: stub spawns a grandchild worker; the job object must kill the
    // whole tree (powershell + grandchild), leaving no orphan.
    {
        g.proj.runDir = outDir / "runs" / "case cancel";
        std::filesystem::create_directories(g.proj.runDir);
        SetEnvironmentVariableW(L"ARCMESH_STUB_MODE", L"slow");
        onGpuMonitored(false);
        pumpFor(1500);
        const unsigned long psPid = g.job.childPid();
        unsigned long grandPid = 0;
        {
            std::error_code ec;
            for (const auto& e :
                 std::filesystem::recursive_directory_iterator(g.activeMonitorRoot, ec)) {
                if (e.is_regular_file() && e.path().filename() == "worker.pid") {
                    bool ok = false;
                    const std::string t = readTextFile(e.path(), ok);
                    if (ok) {
                        grandPid = std::stoul(t);
                    }
                }
            }
        }
        g.job.cancel();
        pumpUntil([&] { return !g.job.running(); }, 15000);
        auto alive = [](unsigned long pid) {
            HANDLE h = pid ? OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid) : nullptr;
            if (!h) {
                return false;
            }
            DWORD code = 0;
            const bool a = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
            CloseHandle(h);
            return a;
        };
        check("seam-cancel-kills-tree-no-orphan",
              psPid != 0 && !alive(psPid) && (grandPid == 0 || !alive(grandPid)) &&
                  g.statusLeft.find(L"Cancelled") == 0,
              "psPid=" + std::to_string(psPid) + " psAlive=" + std::to_string(alive(psPid) ? 1 : 0) +
                  " grandPid=" + std::to_string(grandPid) + " grandAlive=" +
                  std::to_string(alive(grandPid) ? 1 : 0) + " status=" +
                  toUtf8(jsonEscape(g.statusLeft)));
    }


    // --- monitored-geometry handoff + CPU adopt seam (synthetic receipt, real
    // frozen producer fixture; no GPU/monitor is touched) ---
    if (!cli.empty() && !modelDir.empty() && !imagesDir.empty() && g.cliUsable) {
        std::error_code ec;
        // Real producer fixture: the actual CLI, geometry-only, frozen into its run.
        const std::filesystem::path prod = outDir / "runs" / "prod-fixture";
        std::filesystem::create_directories(prod, ec);
        const std::vector<std::wstring> prodArgs = {
            L"reconstruct", L"--model", modelDir.wstring(), L"--images", imagesDir.wstring(),
            L"--run", prod.wstring(), L"--device", L"cpu", L"--views", L"1,2", L"--planes",
            L"16", L"--geometry-only", L"--freeze", (prod / "baseline.json").wstring(),
            L"--budget-seconds", L"240", L"--json"};
        g.job.start(hwnd, cli, prodArgs, outDir / "runs" / "prod-fixture.log", L"producer-fixture");
        pumpUntil([&] { return !g.job.running(); }, 200000);
        const bool frozen = std::filesystem::exists(prod / "mesh.ply", ec) &&
                            std::filesystem::exists(prod / "baseline.json", ec);
        check("seam-producer-fixture-frozen", frozen,
              "mesh.ply=" + std::string(std::filesystem::exists(prod / "mesh.ply", ec) ? "1" : "0") +
                  " baseline.json=" +
                  std::string(std::filesystem::exists(prod / "baseline.json", ec) ? "1" : "0"));
        const std::string prodMeshSha = sha256File(prod / "mesh.ply");
        const std::string prodBaselineSha = sha256File(prod / "baseline.json");
        const std::string prodManifestSha = sha256File(prod / "manifest.json");

        auto stubOnProd = [&](const wchar_t* mode) {
            g.proj.runDir = prod;
            g.proj.modelDir = modelDir;
            g.proj.imagesDir = imagesDir;
            SetEnvironmentVariableW(L"ARCMESH_STUB_MODE", mode);
            onGpuMonitored(false);
            pumpUntil([&] { return !g.job.running(); }, 40000);
            parseMonitorOutcome(g.activeMonitorRoot, g.lastMonitor, g.lastJobExitCode);
        };
        // Valid synthetic monitored receipt over the real frozen producer run.
        stubOnProd(L"success");
        {
            std::string argv;
            const bool gotArgv = readArgv(argv);
            check("seam-monitored-producer-requests-run-scoped-freeze",
                  gotArgv && argv.find("--freeze") != std::string::npos &&
                      argv.find("baseline.json") != std::string::npos &&
                      argv.find("prod-fixture") != std::string::npos,
                  "freezeInArgv=" + std::string(argv.find("--freeze") != std::string::npos ? "1" : "0"));
            check("seam-handoff-published-on-valid-receipt",
                  g.lastMonitor.ok && g.proj.geometryHandoff.valid &&
                      g.proj.geometryHandoff.meshSha256 == prodMeshSha &&
                      g.proj.geometryHandoff.sourceRun == prod &&
                      g.proj.geometryHandoff.baseline == prod / "baseline.json",
                  "monitorOk=" + std::to_string(g.lastMonitor.ok ? 1 : 0) + " handoffValid=" +
                      std::to_string(g.proj.geometryHandoff.valid ? 1 : 0) + " meshShaMatch=" +
                      std::to_string(g.proj.geometryHandoff.meshSha256 == prodMeshSha ? 1 : 0));
        }
        // Invalid receipt on the same producer run: no handoff.
        stubOnProd(L"ui-fail");
        check("seam-handoff-refused-on-invalid-receipt",
              !g.lastMonitor.ok && !g.proj.geometryHandoff.valid &&
                  !g.proj.geometryHandoff.invalidReason.empty(),
              "reason=" + toUtf8(g.proj.geometryHandoff.invalidReason));
        // Successful receipt but missing producer artifacts: no handoff.
        {
            g.proj.runDir = outDir / "runs" / "case emptyprod";
            std::filesystem::create_directories(g.proj.runDir, ec);
            g.proj.modelDir = modelDir;
            g.proj.imagesDir = imagesDir;
            SetEnvironmentVariableW(L"ARCMESH_STUB_MODE", L"success");
            onGpuMonitored(false);
            pumpUntil([&] { return !g.job.running(); }, 40000);
            parseMonitorOutcome(g.activeMonitorRoot, g.lastMonitor, g.lastJobExitCode);
            check("seam-handoff-refused-on-missing-producer-artifacts",
                  g.lastMonitor.ok && !g.proj.geometryHandoff.valid,
                  "reason=" + toUtf8(g.proj.geometryHandoff.invalidReason));
        }
        // Model/photo change after launch: no handoff.
        stubOnProd(L"success");
        {
            g.proj.imagesDir = outDir; // different existing folder than the pinned images
            SetEnvironmentVariableW(L"ARCMESH_STUB_MODE", L"success");
            onGpuMonitored(false);
            pumpUntil([&] { return !g.job.running(); }, 40000);
            parseMonitorOutcome(g.activeMonitorRoot, g.lastMonitor, g.lastJobExitCode);
            check("seam-handoff-refused-on-photo-change",
                  g.lastMonitor.ok && !g.proj.geometryHandoff.valid &&
                      g.proj.geometryHandoff.invalidReason.find(L"images") != std::wstring::npos,
                  "reason=" + toUtf8(g.proj.geometryHandoff.invalidReason));
            g.proj.imagesDir = imagesDir;
            stubOnProd(L"success"); // restore a valid handoff for the adopt checks
        }

        // --- entry-point safety: a monitored-origin run NEVER falls back to the
        // writable CPU --resume flow; pending/invalid/unsupported all refuse ---
        auto runsListing = [&]() {
            std::vector<std::string> names;
            std::error_code lec;
            for (const auto& e : std::filesystem::directory_iterator(outDir / "runs", lec)) {
                names.push_back(toUtf8(e.path().filename().wstring()));
            }
            std::sort(names.begin(), names.end());
            return names;
        };
        // (a) invalid monitored attempt (ui-fail receipt): Texture AND Export
        // refuse, start no job, and write nothing anywhere.
        {
            stubOnProd(L"ui-fail");
            const auto before = runsListing();
            const std::string manBefore = sha256File(prod / "manifest.json");
            onTexture();
            const bool tRefused = !g.job.running() &&
                                  g.statusLeft.find(L"refused") != std::wstring::npos &&
                                  g.statusLeft.find(L"monitored") != std::wstring::npos;
            onExport(L"preserve");
            const bool eRefused = !g.job.running() &&
                                  g.statusLeft.find(L"refused") != std::wstring::npos;
            check("seam-invalid-monitored-attempt-refuses-texture-export",
                  g.proj.geometryOrigin == ProjectState::GeometryOrigin::Monitored &&
                      !g.proj.geometryHandoff.valid && tRefused && eRefused &&
                      runsListing() == before && sha256File(prod / "manifest.json") == manBefore,
                  "originMonitored=" +
                      std::to_string(g.proj.geometryOrigin ==
                                             ProjectState::GeometryOrigin::Monitored
                                         ? 1
                                         : 0) +
                      " tRefused=" + std::to_string(tRefused ? 1 : 0) + " eRefused=" +
                      std::to_string(eRefused ? 1 : 0) + " runsUnchanged=" +
                      std::to_string(runsListing() == before ? 1 : 0) + " status=" +
                      toUtf8(jsonEscape(g.statusLeft)));
        }
        // (b) incompatible worker (probe lacks --adopt-geometry) even with an ok
        // receipt: handoff Unsupported, Texture refuses, no writes.
        {
            stubOnProd(L"success");
            const bool savedAdopt = g.cliHasAdoptGeometry;
            g.cliHasAdoptGeometry = false;
            stubOnProd(L"success");
            const auto before = runsListing();
            const std::string manBefore = sha256File(prod / "manifest.json");
            onTexture();
            const bool refused = !g.job.running() &&
                                 g.statusLeft.find(L"--adopt-geometry") != std::wstring::npos &&
                                 g.statusLeft.find(L"refused") != std::wstring::npos;
            check("seam-incompatible-worker-refuses-no-writes",
                  !g.proj.geometryHandoff.valid && refused && runsListing() == before &&
                      sha256File(prod / "manifest.json") == manBefore,
                  "state=" +
                      std::to_string(static_cast<int>(g.proj.geometryHandoff.state)) +
                      " refused=" + std::to_string(refused ? 1 : 0) + " status=" +
                      toUtf8(jsonEscape(g.statusLeft)));
            g.cliHasAdoptGeometry = savedAdopt;
            stubOnProd(L"success"); // restore verified handoff
        }
        // (c) accepted Photos change after a VERIFIED handoff invalidates it;
        // Texture then refuses with no writes.
        {
            const bool wasValid = g.proj.geometryHandoff.valid;
            g.proj.imagesDir = outDir; // accepted input change…
            noteInputsChanged();       // …announced by the Photos handler
            const auto before = runsListing();
            onTexture();
            const bool refused = !g.job.running() &&
                                 g.statusLeft.find(L"refused") != std::wstring::npos;
            check("seam-photo-change-after-verified-handoff-refuses",
                  wasValid && !g.proj.geometryHandoff.valid && refused &&
                      runsListing() == before,
                  "wasValid=" + std::to_string(wasValid ? 1 : 0) + " refused=" +
                      std::to_string(refused ? 1 : 0) + " status=" +
                      toUtf8(jsonEscape(g.statusLeft)));
            g.proj.imagesDir = imagesDir;
            stubOnProd(L"success"); // restore verified handoff
        }
        // (d) reopening a known producer run fails safe (monitored-origin, refuse);
        // reopening a legacy CPU run keeps the normal --resume flow.
        {
            const auto before = runsListing();
            openRunDir(prod);
            const bool prodOrigin =
                g.proj.geometryOrigin == ProjectState::GeometryOrigin::Monitored &&
                !g.proj.geometryHandoff.valid;
            onTexture();
            const bool refused = !g.job.running() &&
                                 g.statusLeft.find(L"refused") != std::wstring::npos;
            check("seam-reopen-known-producer-refuses-cpu-flow",
                  prodOrigin && refused && runsListing() == before,
                  "prodOrigin=" + std::to_string(prodOrigin ? 1 : 0) + " refused=" +
                      std::to_string(refused ? 1 : 0) + " status=" +
                      toUtf8(jsonEscape(g.statusLeft)));
            const std::filesystem::path legacy = outDir / "runs" / "case success";
            openRunDir(legacy);
            const bool cpuOrigin =
                g.proj.geometryOrigin == ProjectState::GeometryOrigin::Cpu &&
                !g.proj.geometryHandoff.valid;
            onTexture();
            pumpFor(1200);
            bool hasResume = false, hasAdopt = false;
            for (const auto& a : g.lastJobArgs) {
                if (a == L"--resume") {
                    hasResume = true;
                }
                if (a == L"--adopt-geometry") {
                    hasAdopt = true;
                }
            }
            check("seam-legacy-cpu-run-keeps-resume-flow",
                  g.job.running() && cpuOrigin && hasResume && !hasAdopt,
                  "running=" + std::to_string(g.job.running() ? 1 : 0) + " cpuOrigin=" +
                      std::to_string(cpuOrigin ? 1 : 0) + " resume=" +
                      std::to_string(hasResume ? 1 : 0) + " adopt=" +
                      std::to_string(hasAdopt ? 1 : 0));
            g.job.cancel();
            pumpUntil([&] { return !g.job.running(); }, 30000);
            stubOnProd(L"success"); // restore monitored origin + verified handoff
        }
        // (e) launch-level density validation: invalid values exit 2 before any
        // write; a valid value reaches the option and is reported by --probe-only.
        {
            wchar_t self[MAX_PATH];
            GetModuleFileNameW(nullptr, self, MAX_PATH);
            auto spawnExit = [&](const std::wstring& extra, const std::filesystem::path& o,
                                 int timeoutMs) -> long {
                std::wstring cmd = L"\"" + std::wstring(self) + L"\" " + extra + L" --out \"" +
                                   o.wstring() + L"\"";
                STARTUPINFOW si{};
                si.cb = sizeof(si);
                PROCESS_INFORMATION pi{};
                if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, 0, nullptr,
                                    nullptr, &si, &pi)) {
                    return -100;
                }
                const DWORD w = WaitForSingleObject(pi.hProcess, timeoutMs);
                DWORD code = 0;
                if (w == WAIT_TIMEOUT) {
                    TerminateProcess(pi.hProcess, 9);
                    code = 9;
                } else {
                    GetExitCodeProcess(pi.hProcess, &code);
                }
                CloseHandle(pi.hProcess);
                CloseHandle(pi.hThread);
                return static_cast<long>(code);
            };
            std::error_code ec;
            const std::filesystem::path badA = outDir / "launch-bad-density-a";
            const std::filesystem::path badB = outDir / "launch-bad-density-b";
            const long c1 = spawnExit(L"--texels-per-unit banana", badA, 20000);
            const long c2 = spawnExit(L"--texels-per-unit -5", badB, 20000);
            const bool noWrites =
                !std::filesystem::exists(badA, ec) && !std::filesystem::exists(badB, ec);
            check("seam-invalid-density-launch-refused-no-writes",
                  c1 == 2 && c2 == 2 && noWrites,
                  "exitA=" + std::to_string(c1) + " exitB=" + std::to_string(c2) +
                      " dirsCreated=" + std::to_string(noWrites ? 0 : 1));
            // --probe-only treats --out as the output FILE path.
            const std::filesystem::path okFile = outDir / "launch-probe-ok.json";
            const long c3 = spawnExit(L"--texels-per-unit 200 --probe-only --cli \"" +
                                         cli.wstring() + L"\"",
                                     okFile, 60000);
            bool pok = false;
            const std::string pj = readTextFile(okFile, pok);
            check("seam-valid-density-launch-probe",
                  c3 == 0 && pok && pj.find("\"texelsPerUnit\":200") != std::string::npos,
                  "exit=" + std::to_string(c3) + " probe=" + pj.substr(0, 140));
        }
        // Actual CPU adopt through the ordinary Texture handler.
        g.optTexelsPerUnit = 200.0;
        onTexture();
        check("seam-adopt-texture-started", g.job.running(), toUtf8(g.statusLeft));
        pumpUntil([&] { return !g.job.running(); }, 280000);
        const std::filesystem::path adopt1 = g.lastCompletedAdoptDest;
        {
            bool mok = false;
            const std::string mt = readTextFile(adopt1 / "manifest.json", mok);
            const bool hasAdopt = mt.find("\"adopt-geometry\"") != std::string::npos;
            const bool noGeometry = mt.find("\"depth-1\"") == std::string::npos &&
                                    mt.find("\"fuse\"") == std::string::npos &&
                                    mt.find("\"extract\"") == std::string::npos;
            const bool meshSame = sha256File(adopt1 / "mesh.ply") == prodMeshSha;
            ProjectState re;
            re.runDir = adopt1;
            readManifest(adopt1, re);
            readExportFacts(adopt1, re);
            check("seam-adopt-texture-run",
                  !adopt1.empty() && hasAdopt && noGeometry && meshSame && re.exportState.hasVerified &&
                      re.exportState.glbOnDiskMatchesVerified && g.proj.exportRunDir == adopt1,
                      std::to_string(re.exportState.hasVerified ? 1 : 0) + " glbMatch=" +
                      std::to_string(re.exportState.glbOnDiskMatchesVerified ? 1 : 0));
            std::wstring why;
            const bool pubOk = verifyAdoptPublication(adopt1, g.proj.geometryHandoff, why);
            check("seam-adopt-publication-pinned-to-producer", pubOk,
                  "why=" + toUtf8(why));
            check("seam-adopt-completion-clears-inflight-dest",
                  g.lastJobAdoptDest.empty() && g.lastCompletedAdoptDest == adopt1,
                  "inflightEmpty=" + std::to_string(g.lastJobAdoptDest.empty() ? 1 : 0) +
                      " completed=" + toUtf8(adopt1.wstring()));
            onAlign(); // a new accepted action keeps the stale adopt dest cleared
            const bool clearedOnLaunch = g.lastJobAdoptDest.empty();
            if (g.job.running()) {
                g.job.cancel();
                pumpUntil([&] { return !g.job.running(); }, 30000);
            }
            check("seam-new-launch-keeps-stale-dest-cleared", clearedOnLaunch,
                  "inflightEmptyAfterAlign=" + std::to_string(clearedOnLaunch ? 1 : 0));
        }
        // Producer run untouched by the adopt.
        check("seam-adopt-leaves-producer-unchanged",
              sha256File(prod / "mesh.ply") == prodMeshSha &&
                  sha256File(prod / "baseline.json") == prodBaselineSha &&
                  sha256File(prod / "manifest.json") == prodManifestSha,
              "mesh/baseline/manifest hashes re-checked after adopt");
        // Export policy switch: reuses the ORIGINAL producer into another fresh dest.
        const std::string glb1 = sha256File(adopt1 / "model.glb");
        onExport(L"watertight");
        pumpUntil([&] { return !g.job.running(); }, 280000);
        const std::filesystem::path adopt2 = g.lastCompletedAdoptDest;
        {
            bool aok = false;
            const std::string at = readTextFile(adopt2 / "export_attempt.json", aok);
            bool gsOk = false;
            const std::string gst = readTextFile(adopt2 / "geometry_source.json", gsOk);
            bool e1ok = false;
            const std::string e1 = readTextFile(adopt1 / "export.json", e1ok);
            // JSON records use forward slashes; normalize the Windows path before matching.
            std::string prodSlash = toUtf8(prod.wstring());
            for (char& ch : prodSlash)
                if (ch == '\\')
                    ch = '/';
            check("seam-adopt-export-switch-reuses-original-producer",
                  !adopt2.empty() && adopt2 != adopt1 &&
                      gst.find(prodSlash) != std::string::npos &&
                      at.find("\"ok\":false") != std::string::npos &&
                      e1.find("\"ok\":true") != std::string::npos &&
                      sha256File(adopt1 / "model.glb") == glb1 && g.proj.exportRunDir == adopt1,
                  "dest2!=dest1=" + std::string(adopt2 != adopt1 ? "1" : "0") + " srcIsProducer=" +
                      std::to_string(gst.find(prodSlash) != std::string::npos ? 1 : 0) +
                      " refusalRecorded=" + std::to_string(at.find("\"ok\":false") != std::string::npos ? 1 : 0) +
                      " priorPairIntact=" +
                      std::to_string(e1.find("\"ok\":true") != std::string::npos &&
                                             sha256File(adopt1 / "model.glb") == glb1
                                         ? 1
                                         : 0) +
                      " exportRunDirStillFirst=" +
                      std::to_string(g.proj.exportRunDir == adopt1 ? 1 : 0));
            std::wstring why2;
            const bool refusedPub = verifyAdoptPublication(adopt2, g.proj.geometryHandoff, why2);
            check("seam-refused-adopt-dest-not-published",
                  !refusedPub && g.proj.exportRunDir == adopt1,
                  "why=" + toUtf8(why2) + " exportRunDirStillFirst=" +
                      std::to_string(g.proj.exportRunDir == adopt1 ? 1 : 0));
        }
        // Explicit density is mandatory in adopt mode: refused, no job, no silent default.
        {
            g.optTexelsPerUnit = 0.0;
            onTexture();
            check("seam-adopt-needs-explicit-density",
                  !g.job.running() && g.statusLeft.find(L"texels-per-unit") != std::wstring::npos,
                  "status=" + toUtf8(jsonEscape(g.statusLeft)));
            g.optTexelsPerUnit = 200.0;
        }
        // Independent reopen of the adopt result (fresh ProjectState, re-hash).
        {
            ProjectState re;
            re.runDir = adopt1;
            const bool mok = readManifest(adopt1, re);
            readExportFacts(adopt1, re);
            check("seam-adopt-reopen-verified",
                  mok && re.exportKnown && re.exportState.hasVerified &&
                      re.exportState.glbOnDiskMatchesVerified && !re.exportState.invalidated,
                  "manifestOk=" + std::to_string(mok ? 1 : 0) + " verified=" +
                      std::to_string(re.exportState.hasVerified ? 1 : 0) + " glbMatch=" +
                      std::to_string(re.exportState.glbOnDiskMatchesVerified ? 1 : 0));
        }
    } else {
        check("seam-handoff-block-needs-cli-model-images", false, "cli/model/images missing");
    }

    // --- admission safety: overrides outside internal test modes are refused,
    // production preflight records fully hashed identities, lease serializes ---
    {
        std::error_code ec;
        const bool savedFlag = g.fixtureSeamAllowed;
        const auto savedScriptOverride = g.monitorScriptOverride;
        const auto savedCli = g.cliExe;
        // (1) a script override in production mode (flag off) is NOT a fixture.
        g.fixtureSeamAllowed = false;
        g.monitorScriptOverride = stub;
        g.proj.runDir = outDir / "runs" / "case prodoverride";
        std::filesystem::create_directories(g.proj.runDir, ec);
        onGpuMonitored(false);
        check("seam-production-script-override-refused",
              !g.job.running() &&
                  g.statusLeft.find(L"internal test mode") != std::wstring::npos,
              "status=" + toUtf8(jsonEscape(g.statusLeft)));
        g.monitorScriptOverride = savedScriptOverride;
        // (2) production mode with a missing sampler fails closed.
        g.fixtureSeamAllowed = false;
        g.monitorScriptOverride.clear();
        g.monitorLauncherOverride.clear();
        g.monitorScript.clear(); // resolve the approved default beside this package
        g.cliExe = stub; // stub's dir has no arcmesh_desktop_probe.exe next to it
        g.proj.runDir = outDir / "runs" / "case nosampler";
        std::filesystem::create_directories(g.proj.runDir, ec);
        onGpuMonitored(false);
        check("seam-production-missing-sampler-refused",
              !g.job.running() && g.statusLeft.find(L"sampler") != std::wstring::npos,
              "status=" + toUtf8(jsonEscape(g.statusLeft)));
        g.cliExe = savedCli;
        // (2b) production mode with a missing monitor script fails closed before
        // any child exists (zero Job members), even with a valid worker/sampler.
        g.fixtureSeamAllowed = false;
        g.monitorScriptOverride.clear();
        g.monitorLauncherOverride.clear();
        g.monitorScript = outDir / "no-such-monitor.ps1";
        g.proj.runDir = outDir / "runs" / "case nomonitorscript";
        std::filesystem::create_directories(g.proj.runDir, ec);
        onGpuMonitored(false);
        check("seam-production-missing-script-refused-zero-children",
              !g.job.running() &&
                  g.statusLeft.find(L"monitor script") != std::wstring::npos &&
                  g.job.jobObjectMemberCount() == 0,
              "status=" + toUtf8(jsonEscape(g.statusLeft)) + " jobMembers=" +
                  std::to_string(g.job.jobObjectMemberCount()));
        g.monitorScript.clear(); // back to executable-relative approved default
        // (3) offline environment proof of the production preflight itself: a
        // bundle-style dir with the real CLI + the packaged sampler passes and
        // records fully hashed identities in preflight.json (no job launched).
        {
            const std::filesystem::path samplerSource =
                savedCli.parent_path() / "arcmesh_desktop_probe.exe";
            const std::string expectedSamplerSha = sha256File(samplerSource);
            const std::filesystem::path bundleCli = outDir / "bundle-cli";
            std::filesystem::create_directories(bundleCli, ec);
            std::filesystem::copy_file(cli, bundleCli / "arcmesh.exe",
                                       std::filesystem::copy_options::none, ec);
            std::filesystem::copy_file(
                samplerSource, bundleCli / "arcmesh_desktop_probe.exe",
                std::filesystem::copy_options::none, ec);
            const auto savedCli2 = g.cliExe;
            g.cliExe = bundleCli / "arcmesh.exe";
            g.monitorScript.clear();
            g.monitorScriptOverride.clear();
            MonitorPreflight pf;
            const std::filesystem::path pfRoot = outDir / "runs" / "case preflight";
            std::filesystem::create_directories(pfRoot, ec);
            const bool pfOk = runMonitorPreflight(pfRoot, false, pf);
            bool pjOk = false;
            const std::string pj = readTextFile(pfRoot / "preflight.json", pjOk);
            check("seam-production-preflight-hashed-identities",
                  pfOk && pf.leaseAcquired && pjOk && isSha256Text(expectedSamplerSha) &&
                      pf.samplerSha == expectedSamplerSha &&
                      pf.workerSha == sha256File(cli) && isSha256Text(pf.powershellSha) &&
                      isSha256Text(pf.scriptSha) && isSha256Text(pf.oneApiLibSha) &&
                      pf.scriptSha == kApprovedMonitorScriptSha256 &&
                      pj.find("\"sampler_sha256\":\"" + expectedSamplerSha + "\"") !=
                          std::string::npos &&
                      pj.find("\"lease_acquired\":true") != std::string::npos,
                  "pfOk=" + std::to_string(pfOk ? 1 : 0) + " sampler=" + pf.samplerSha.substr(0, 12) +
                      " idle=" + std::to_string(pf.idleSeconds) + " detail=" + toUtf8(pf.detail));
            releaseNamedMonitorLease();
            g.cliExe = savedCli2;
            // negative: same layout without the sampler fails closed
            const std::filesystem::path noSamp = outDir / "bundle-cli-nosampler";
            std::filesystem::create_directories(noSamp, ec);
            std::filesystem::copy_file(cli, noSamp / "arcmesh.exe",
                                       std::filesystem::copy_options::none, ec);
            g.cliExe = noSamp / "arcmesh.exe";
            MonitorPreflight pf2;
            const bool pf2Ok = runMonitorPreflight(pfRoot, false, pf2);
            check("seam-preflight-missing-sampler-fails-closed",
                  !pf2Ok && pf2.detail.find(L"sampler") != std::wstring::npos,
                  "detail=" + toUtf8(pf2.detail));
            g.cliExe = savedCli;
        }
        // (4) named machine-wide OS lease: a second PROCESS holding the mutex
        // (spawned with a DIFFERENT --out, proving the scope is not per---out)
        // blocks the launch; when that owner exits, the OS releases the mutex and
        // the launch proceeds (no delete/recover race; JSON is evidence only).
        g.fixtureSeamAllowed = true; // back to the internal fixture seam
        g.monitorScriptOverride = stub; // block (2) cleared it; restore the fixture
        {
            wchar_t self[MAX_PATH];
            GetModuleFileNameW(nullptr, self, MAX_PATH);
            releaseNamedMonitorLease(); // drop our own hold so the child can take it
            const std::filesystem::path otherRoot = outDir / "other-root";
            std::filesystem::create_directories(otherRoot, ec);
            const std::filesystem::path leaseB = otherRoot / "leaseB.json";
            std::wstring cmd = L"\"" + std::wstring(self) + L"\" --lease-hold 9000 --out \"" +
                               leaseB.wstring() + L"\"";
            STARTUPINFOW si{};
            si.cb = sizeof(si);
            PROCESS_INFORMATION pi{};
            HANDLE child = nullptr;
            if (CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr,
                               &si, &pi)) {
                child = pi.hProcess;
                CloseHandle(pi.hThread);
            }
            pumpFor(1500); // let the child acquire the named mutex
            g.proj.runDir = outDir / "runs" / "case leaseblock";
            std::filesystem::create_directories(g.proj.runDir, ec);
            onGpuMonitored(false);
            check("seam-named-lease-contention-blocks-launch",
                  !g.job.running() && child != nullptr &&
                      g.statusLeft.find(L"lease") != std::wstring::npos,
                  "childHeld=1 status=" + toUtf8(jsonEscape(g.statusLeft)));
            if (child) {
                TerminateProcess(child, 9); // owner dies: OS releases the mutex
                WaitForSingleObject(child, 15000);
                CloseHandle(child);
            }
            pumpFor(300);
            g.proj.runDir = outDir / "runs" / "prod-fixture";
            g.proj.modelDir = modelDir;
            g.proj.imagesDir = imagesDir;
            SetEnvironmentVariableW(L"ARCMESH_STUB_MODE", L"success");
            onGpuMonitored(false);
            pumpUntil([&] { return !g.job.running(); }, 40000);
            parseMonitorOutcome(g.activeMonitorRoot, g.lastMonitor, g.lastJobExitCode);
            // per-run JSON evidence (not authority) exists in the receipt root
            bool evOk = false;
            std::string ev;
            for (const auto& e :
                 std::filesystem::recursive_directory_iterator(g.activeMonitorRoot, ec)) {
                if (e.is_regular_file() && e.path().filename() == "lease.json") {
                    ev = readTextFile(e.path(), evOk);
                }
            }
            check("seam-named-lease-os-release-launch-completes",
                  g.lastMonitor.ok && evOk &&
                      ev.find("arcmesh_monitor_lease_evidence") != std::string::npos &&
                      ev.find("machine-wide") != std::string::npos,
                  "monitorOk=" + std::to_string(g.lastMonitor.ok ? 1 : 0) + " evidenceJson=" +
                      std::to_string(evOk ? 1 : 0));
        }
        g.fixtureSeamAllowed = savedFlag;
    }

    capturePng(outDir / "shots" / "seam-test.png");
    SendMessageW(hwnd, WM_CLOSE, 0, 0);
    pumpFor(200);
    flushJson();
    return passed == static_cast<int>(checks.size()) ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Photos journey test fixtures: a stub `arcmesh photos` CLI and headless drivers
// ---------------------------------------------------------------------------
// The stub lives in this same binary: when ARCMESH_WB_PHOTOS_STUB_MODE is set
// and argv[1] is `photos`/`reconstruct`, wWinMain dispatches here instead of
// opening the GUI. It reproduces the CLI's photos contract faithfully (typed
// photos.json with artifact hashes, model/ + run/ or rejected-run/ layout,
// exit codes) for success and every refusal shape, so --photos-test exercises
// the REAL handlers, job runner, evaluator and viewport with no GPU and no
// long CPU build. --photos-real-test runs the same handler against a real
// arcmesh.exe on a tiny fresh synthetic set whose expected outcome is a named
// refusal; it never touches historical captures.

namespace {

bool stubWriteText(const std::filesystem::path& path, const std::string& text)
{
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out << text;
    return out.good();
}

std::string stubJsonPath(const std::filesystem::path& path)
{
    return "\"" + toUtf8(jsonEscape(path.wstring())) + "\"";
}

std::string stubArtifactJson(const std::filesystem::path& file)
{
    std::error_code ec;
    const bool exists = std::filesystem::is_regular_file(file, ec) && !ec;
    std::ostringstream out;
    out << "{\"exists\":" << (exists ? "true" : "false") << ",\"bytes\":"
        << (exists ? static_cast<long long>(std::filesystem::file_size(file, ec)) : 0)
        << ",\"sha256\":\"" << (exists ? sha256File(file) : std::string()) << "\"}";
    return out.str();
}

void stubWriteBinaryPly(const std::filesystem::path& path)
{
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << "ply\nformat binary_little_endian 1.0\nelement vertex 3\n"
           "property float x\nproperty float y\nproperty float z\n"
           "element face 1\nproperty list uchar uint32 vertex_indices\nend_header\n";
    const float verts[9] = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
    out.write(reinterpret_cast<const char*>(verts), sizeof(verts));
    const unsigned char count = 3;
    const int idx[3] = {0, 1, 2};
    out.write(reinterpret_cast<const char*>(&count), 1);
    out.write(reinterpret_cast<const char*>(idx), sizeof(idx));
}

// Writes a minimal but real binary GLB: one textured triangle whose PNG
// base-colour texture (8x8 distinct texels) is EMBEDDED in the BIN chunk,
// mirroring the production exporter's layout (POSITION/NORMAL/TEXCOORD_0
// float accessors, uint32 indices, image bufferView).
void stubWriteGlb(const std::filesystem::path& path)
{
    constexpr std::uint32_t tw = 8, th = 8;
    std::vector<float> rgb(static_cast<std::size_t>(tw) * th * 3);
    for (std::uint32_t y = 0; y < th; ++y) {
        for (std::uint32_t x = 0; x < tw; ++x) {
            const std::size_t i = (static_cast<std::size_t>(y) * tw + x) * 3;
            rgb[i + 0] = static_cast<float>(x * 36) / 255.0f;
            rgb[i + 1] = static_cast<float>(y * 36) / 255.0f;
            rgb[i + 2] = static_cast<float>(((x + y) % 8) * 36) / 255.0f;
        }
    }
    const std::vector<std::uint8_t> png =
        arcmesh::encodePngRgb(tw, th, rgb.data(), arcmesh::PngTransfer::sRGB);

    std::vector<std::uint8_t> bin;
    const auto align4 = [&] {
        while (bin.size() % 4 != 0) {
            bin.push_back(0);
        }
    };
    struct Section {
        std::size_t offset, length;
    };
    const auto append = [&](const void* data, std::size_t bytes) {
        align4();
        Section s{bin.size(), bytes};
        const auto* p = reinterpret_cast<const std::uint8_t*>(data);
        bin.insert(bin.end(), p, p + bytes);
        return s;
    };
    const float positions[9] = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
    const float normals[9] = {0.f, 0.f, 1.f, 0.f, 0.f, 1.f, 0.f, 0.f, 1.f};
    const float uvs[6] = {0.f, 0.f, 1.f, 0.f, 0.f, 1.f};
    const std::uint32_t indices[3] = {0, 1, 2};
    const Section pos = append(positions, sizeof(positions));
    const Section nor = append(normals, sizeof(normals));
    const Section uv = append(uvs, sizeof(uvs));
    const Section idx = append(indices, sizeof(indices));
    align4();
    const Section img{bin.size(), png.size()};
    bin.insert(bin.end(), png.begin(), png.end());

    const std::size_t binLength = (img.offset + img.length + 3) & ~std::size_t(3);
    std::ostringstream json;
    json << "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"byteLength\":" << binLength << "}],"
         << "\"bufferViews\":["
         << "{\"buffer\":0,\"byteOffset\":" << pos.offset << ",\"byteLength\":" << pos.length << "},"
         << "{\"buffer\":0,\"byteOffset\":" << nor.offset << ",\"byteLength\":" << nor.length << "},"
         << "{\"buffer\":0,\"byteOffset\":" << uv.offset << ",\"byteLength\":" << uv.length << "},"
         << "{\"buffer\":0,\"byteOffset\":" << idx.offset << ",\"byteLength\":" << idx.length << "},"
         << "{\"buffer\":0,\"byteOffset\":" << img.offset << ",\"byteLength\":" << img.length << "}],"
         << "\"accessors\":["
         << "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
         << "{\"bufferView\":1,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
         << "{\"bufferView\":2,\"componentType\":5126,\"count\":3,\"type\":\"VEC2\"},"
         << "{\"bufferView\":3,\"componentType\":5125,\"count\":3,\"type\":\"SCALAR\"}],"
         << "\"images\":[{\"bufferView\":4,\"mimeType\":\"image/png\"}],"
         << "\"textures\":[{\"source\":0}],"
         << "\"materials\":[{\"pbrMetallicRoughness\":{\"baseColorTexture\":{\"index\":0}}}],"
         << "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,"
            "\"TEXCOORD_0\":2},\"indices\":3,\"material\":0}]}],"
         << "\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0}]}";
    std::string jsonText = json.str();
    while (jsonText.size() % 4 != 0) {
        jsonText.push_back(' ');
    }
    while (bin.size() % 4 != 0) {
        bin.push_back(0);
    }
    const std::uint32_t total = static_cast<std::uint32_t>(12 + 8 + jsonText.size() + 8 + bin.size());
    const auto put32 = [](std::ofstream& out, std::uint32_t v) {
        out.write(reinterpret_cast<const char*>(&v), 4);
    };
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write("glTF", 4);
    put32(out, 2);
    put32(out, total);
    put32(out, static_cast<std::uint32_t>(jsonText.size()));
    out.write("JSON", 4);
    out.write(jsonText.data(), static_cast<std::streamsize>(jsonText.size()));
    put32(out, static_cast<std::uint32_t>(bin.size()));
    out.write("BIN\0", 4);
    out.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
}

void stubWriteModel(const std::filesystem::path& modelDir, std::size_t views)
{
    stubWriteText(modelDir / "cameras.txt",
                  "# Camera list\n1 PINHOLE 64 64 50 50 32 32\n");
    std::ostringstream images;
    images << "# Image list with two lines per image:\n";
    for (std::size_t i = 0; i < views; ++i) {
        images << (i + 1) << " 1 0 0 0 0 0 3.5 1 img" << (i < 10 ? "0" : "") << i << ".png\n\n";
    }
    stubWriteText(modelDir / "images.txt", images.str());
    stubWriteText(modelDir / "points3D.txt", "# Number of points: 0\n");
}

std::string stubPhotosJson(const std::filesystem::path& output,
                           const std::filesystem::path& images, bool ok,
                           const std::string& stage, const std::string& reason, bool surfacePassed,
                           long long used, long long registered)
{
    const std::filesystem::path run = output / "run";
    std::ostringstream out;
    out << "{\"schema_version\":1,\"command\":\"photos\",\"policy\":\"photos-v6\","
           "\"publication_policy\":\"surface-quality-v1\",\"ok\":"
        << (ok ? "true" : "false") << ",\"failed_stage\":\"" << stage << "\",\"reason\":\""
        << reason << "\",\"images\":" << stubJsonPath(images) << ",\"output\":"
        << stubJsonPath(output)
        << ",\"device\":\"cpu\",\"inference_input\":\"unordered RGB images only\","
           "\"truth_used\":false,\"reference_calibration_used\":false,\"masks_used\":false,"
           "\"fixture_metadata_used\":false"
        << ",\"align\":{\"rc\":" << (ok || stage == "capture-envelope" ? 0 : 1)
        << ",\"used\":" << used << ",\"registered\":" << registered
        << ",\"failure\":\"\",\"auto_policy\":null}"
        << ",\"capture_envelope\":{\"passed\":" << (stage == "capture-envelope" ? "false" : "true")
        << ",\"views\":" << used
        << ",\"nearest_neighbor_max_deg\":5,\"covering_radius_deg\":"
        << (stage == "capture-envelope" ? "69.18" : "20")
        << ",\"minimum_views\":24,\"maximum_nearest_neighbor_deg\":35,"
           "\"maximum_covering_radius_deg\":35,\"reason\":\"\"}"
        << ",\"reconstruct\":{\"rc\":" << (ok ? 0 : 1) << ",\"ok\":" << (ok ? "true" : "false")
        << ",\"failure\":\"\",\"scale\":0.5,\"planes\":128,\"refine\":8,\"refine_occ\":true,"
           "\"consistency\":2,\"depth_range\":\"cloud-v1\",\"extract_min_weight\":0.1,"
           "\"voxel_scale\":1.75,\"debris_cleanup\":\"debris-v1\",\"keep_largest_component\":false,"
           "\"export_policy\":\"preserve\"}"
        << ",\"surface_quality\":{\"checked\":true,\"passed\":" << (surfacePassed ? "true" : "false")
        << ",\"components\":1,\"largest_component_face_fraction\":1,\"boundary_edges\":0,"
           "\"non_manifold_edges\":0,\"triangles\":1,\"reason\":\"\"}"
        << ",\"artifacts\":{\"mesh.ply\":" << stubArtifactJson(run / "mesh.ply")
        << ",\"model.glb\":" << stubArtifactJson(run / "model.glb")
        << ",\"audit.json\":" << stubArtifactJson(run / "audit.json")
        << ",\"export.json\":" << stubArtifactJson(run / "export.json")
        << ",\"extract-debris.json\":" << stubArtifactJson(run / "extract-debris.json") << "}"
        << ",\"paths\":{\"model\":" << stubJsonPath(output / "model")
        << ",\"run\":" << stubJsonPath(run) << "}"
        << ",\"logs\":{\"align_stdout\":\"\",\"align_stderr\":\"\","
           "\"reconstruct_stdout\":\"\",\"reconstruct_stderr\":\"\"}}\n";
    return out.str();
}

int stubPhotosSuccess(const std::filesystem::path& output, const std::filesystem::path& images,
                      bool hashBad)
{
    std::error_code ec;
    std::filesystem::create_directories(output / "logs", ec);
    std::wstring photoError;
    const std::size_t views = std::max<std::size_t>(countPhotos(images, photoError), 1);
    stubWriteModel(output / "model", views);
    stubWriteBinaryPly(output / "run" / "mesh.ply");
    stubWriteGlb(output / "run" / "model.glb");
    const std::string sha = hashBad ? std::string(64, '0') : sha256File(output / "run" / "model.glb");
    stubWriteText(output / "run" / "export.json",
                  "{\"ok\":true,\"policy\":\"preserve\",\"glb_sha256\":\"" + sha +
                      "\",\"inferred_faces\":0}\n");
    stubWriteText(output / "run" / "audit.json",
                  "{\"components\":1,\"boundary_edges\":0,\"non_manifold_edges\":0}\n");
    stubWriteText(output / "run" / "extract-debris.json", "{}\n");
    stubWriteText(output / "run" / "manifest.json",
                  "{\"stages\":[{\"name\":\"export\",\"status\":\"succeeded\",\"detail\":\"stub\"}]}\n");
    const std::string report = stubPhotosJson(output, images, true, "", "", true,
                                              static_cast<long long>(views),
                                              static_cast<long long>(views));
    stubWriteText(output / "photos.json", report);
    std::printf("%s", report.c_str());
    std::fflush(stdout);
    return 0;
}

} // namespace

int fixturePhotosCli(const std::vector<std::wstring>& args)
{
    if (args.empty()) {
        return 1;
    }
    if (args[0] == L"reconstruct") {
        std::printf("arcmesh reconstruct --model D --images D --run D --device cpu "
                    "--geometry-only --export-policy preserve --adopt-geometry\n");
        return 1; // missing-args usage, same shape the probe keys on
    }
    // args[0] == L"photos"
    std::filesystem::path images, output;
    for (std::size_t i = 1; i + 1 < args.size(); ++i) {
        if (args[i] == L"--images") {
            images = args[++i];
        } else if (args[i] == L"--output") {
            output = args[++i];
        }
    }
    if (images.empty() || output.empty()) {
        std::fprintf(stderr,
                     "Photos: photos requires --images DIRECTORY --output DIRECTORY "
                     "[--device cpu] [--json].\n");
        return 1;
    }
    wchar_t variantBuf[128];
    const DWORD n = GetEnvironmentVariableW(L"ARCMESH_WB_PHOTOS_STUB_MODE", variantBuf, 128);
    const std::wstring variant = n ? std::wstring(variantBuf, n) : L"success";
    std::error_code ec;
    std::filesystem::create_directories(output, ec);

    if (variant == L"hang") {
        for (;;) {
            std::printf("stub photos build in progress\n");
            std::fflush(stdout);
            Sleep(100);
        }
    }
    if (variant == L"success") {
        return stubPhotosSuccess(output, images, false);
    }
    if (variant == L"hashbad") {
        return stubPhotosSuccess(output, images, true);
    }
    if (variant == L"badjson") {
        stubWriteText(output / "photos.json", "{not json");
        std::printf("{not json");
        return 1;
    }
    if (variant == L"nojson") {
        std::printf("stub photos finished without a report\n");
        return 0;
    }
    if (variant == L"refuse-align") {
        const std::string report = stubPhotosJson(
            output, images, false, "align",
            "partial registration: 2 of 3 views (stub fixture)", false, 3, 2);
        stubWriteText(output / "photos.json", report);
        std::printf("%s", report.c_str());
        return 1;
    }
    if (variant == L"refuse-envelope") {
        stubWriteModel(output / "model", 3);
        const std::string report = stubPhotosJson(
            output, images, false, "capture-envelope",
            "covering radius 69.18 degrees exceeds the 35 degree bound (stub fixture)", false, 3, 3);
        stubWriteText(output / "photos.json", report);
        std::printf("%s", report.c_str());
        return 1;
    }
    if (variant == L"refuse-surface") {
        // Mirror the CLI: stage under run-candidate, retain at rejected-run/.
        stubWriteModel(output / "model", 3);
        std::filesystem::create_directories(output / "run-candidate", ec);
        stubWriteBinaryPly(output / "run-candidate" / "mesh.ply");
        stubWriteText(output / "run-candidate" / "model.glb", "wb-photos-stub-glb-v1");
        stubWriteText(output / "run-candidate" / "audit.json", "{}\n");
        stubWriteText(output / "run-candidate" / "export.json", "{}\n");
        stubWriteText(output / "run-candidate" / "extract-debris.json", "{}\n");
        std::filesystem::rename(output / "run-candidate", output / "rejected-run", ec);
        const std::string report = stubPhotosJson(
            output, images, false, "surface-quality",
            "surface-quality-v1: components 25 exceeds 20 (stub fixture)", false, 3, 3);
        stubWriteText(output / "photos.json", report);
        std::printf("%s", report.c_str());
        return 1;
    }
    std::fprintf(stderr, "unknown stub variant\n");
    return 1;
}

namespace {

bool stubWritePng(const std::filesystem::path& path, int seed)
{
    constexpr std::uint32_t w = 64, h = 64;
    std::vector<float> rgb(static_cast<std::size_t>(w) * h * 3);
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            const std::size_t i = (static_cast<std::size_t>(y) * w + x) * 3;
            rgb[i + 0] = static_cast<float>((x * 4 + seed * 37) % 256) / 255.0f;
            rgb[i + 1] = static_cast<float>((y * 4 + seed * 91) % 256) / 255.0f;
            rgb[i + 2] = static_cast<float>((x + y + seed * 53) % 256) / 255.0f;
        }
    }
    const std::vector<std::uint8_t> png =
        arcmesh::encodePngRgb(w, h, rgb.data(), arcmesh::PngTransfer::sRGB);
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    return out.good();
}

} // namespace

// Headless photos-journey driver. Stub mode (realMode=false) uses this binary
// itself as the CLI (env-gated stub above) and runs the full success/refusal
// matrix through the ordinary handlers. Real mode probes a real arcmesh.exe and
// runs the same handler on a tiny fresh synthetic set, expecting a named
// refusal understood exactly as the CLI recorded it. Both modes cap the driver
// process at two logical CPUs (children inherit the affinity mask).
int runPhotosTest(const std::filesystem::path& outDir, const std::filesystem::path& cli,
                  bool realMode, bool expectSuccess = false,
                  const std::filesystem::path& imagesDirArg = {})
{
    SetProcessAffinityMask(GetCurrentProcess(), 3); // two logical CPUs, best effort
    if (outDir.empty()) {
        std::fprintf(stderr, "--photos-test requires an explicit fresh --out directory\n");
        return 1;
    }
    {
        std::error_code ec;
        if (std::filesystem::exists(outDir, ec)) {
            const bool isDir = std::filesystem::is_directory(outDir, ec) && !ec;
            const bool empty = isDir && std::filesystem::directory_iterator(outDir, ec) ==
                                            std::filesystem::directory_iterator() && !ec;
            if (!empty) {
                std::fprintf(stderr,
                             "--photos-test: --out exists and is not empty (refusing to reuse): %s\n",
                             toUtf8(outDir.wstring()).c_str());
                return 1;
            }
        }
    }
    ensureCliRuntimeOnPath();
    std::filesystem::create_directories(outDir / "shots");
    std::filesystem::create_directories(outDir / "attempts");
    const std::filesystem::path photosDir = outDir / "photos";
    for (int i = 0; i < 3; ++i) {
        if (!stubWritePng(photosDir / ("photo" + std::to_string(i) + ".png"), i + 1)) {
            std::fprintf(stderr, "--photos-test: cannot write synthetic fixture photos\n");
            return 1;
        }
    }
    wchar_t selfBuf[MAX_PATH];
    GetModuleFileNameW(nullptr, selfBuf, MAX_PATH);
    g.cliExe = realMode ? cli : std::filesystem::path(selfBuf);
    SetEnvironmentVariableW(L"ARCMESH_WB_PHOTOS_STUB_MODE", L"success");

    HWND hwnd = createMainWindow(true); // SW_SHOWNOACTIVATE, headless driver
    if (!hwnd) {
        std::fprintf(stderr, "--photos-test: cannot create window\n");
        return 1;
    }
    g.defaultRunRoot = outDir / "runs";
    g.monitorRunRoot = outDir / "monitor-runs";

    std::vector<std::string> checks;
    int passed = 0;
    const std::string receiptName = realMode ? "photos-real-test.json" : "photos-test.json";
    auto flushJson = [&] {
        std::ostringstream json;
        json << "{\"photos_test\":\"arcmesh_workbench photos journey\",\"mode\":\""
             << (realMode ? "real-cli" : "stub-cli") << "\",\"checks\":[";
        for (std::size_t i = 0; i < checks.size(); ++i) {
            if (i) {
                json << ",";
            }
            json << checks[i];
        }
        json << "],\"passed\":" << passed << ",\"total\":" << checks.size() << "}";
        std::ofstream out(outDir / receiptName, std::ios::trunc);
        out << json.str();
    };
    auto check = [&](const char* name, bool ok, const std::string& detail) {
        std::ostringstream c;
        c << "{\"name\":\"" << name << "\",\"ok\":" << (ok ? "true" : "false") << ",\"detail\":\""
          << toUtf8(jsonEscape(toWide(detail))) << "\"}";
        checks.push_back(c.str());
        if (ok) {
            ++passed;
        }
        flushJson();
    };

    probeCliCapabilities();
    check("probe-photos-capability",
          g.cliUsable && g.cliHasPhotos,
          std::string("usable=") + (g.cliUsable ? "1" : "0") +
              " photos=" + (g.cliHasPhotos ? "1" : "0") + " cli=" +
              toUtf8(g.cliExe.wstring()));
    layout();

    auto runAttempt = [&](const wchar_t* variant, const std::filesystem::path& output,
                          int timeoutMs) -> bool {
        SetEnvironmentVariableW(L"ARCMESH_WB_PHOTOS_STUB_MODE", variant);
        if (!startPhotosBuild(photosDir, output)) {
            return false;
        }
        pumpUntil([&] { return !g.job.running(); }, timeoutMs);
        pumpFor(150);
        return true;
    };

    std::filesystem::path successOutput, successRun;
    std::string successSha;
    if (!realMode) {
        // Pre-existing output: refused before any launch, nothing written.
        const std::filesystem::path preexisting = outDir / "attempts" / "preexisting-output";
        std::filesystem::create_directories(preexisting);
        const bool startedExisting = startPhotosBuild(photosDir, preexisting);
        check("existing-output-refused-before-launch",
              !startedExisting && !g.job.running() &&
                  g.statusLeft.find(L"already exists") != std::wstring::npos &&
                  !std::filesystem::exists(preexisting / "photos.json"),
              "started=" + std::to_string(startedExisting ? 1 : 0) + " status=" +
                  toUtf8(g.statusLeft));

        // Success: typed publication into model/run/viewport.
        successOutput = outDir / "attempts" / "success-output";
        const bool started = runAttempt(L"success", successOutput, 60000);
        successRun = g.proj.photosBuild.published ? g.proj.runDir : successOutput / "run";
        successSha = g.proj.photosBuild.glbSha256;
        std::vector<std::uint32_t> pixels;
        g.viewport.render(320, 240, pixels);
        std::set<std::uint32_t> distinct;
        for (const std::uint32_t px : pixels) {
            if (px != 0xFF17181Cu) {
                distinct.insert(px);
            }
        }
        const bool shotOk = capturePng(outDir / "shots" / "01-photos-published.png");
        check("success-publishes-typed-build",
              started && g.proj.photosBuild.known && g.proj.photosBuild.published &&
                  g.proj.photosBuild.policy == L"photos-v6" &&
                  g.proj.runDir == successOutput / "run" &&
                  g.proj.modelDir == successOutput / "model" &&
                  g.proj.exportState.hasVerified &&
                  g.proj.exportState.verifiedPolicy == L"preserve" &&
                  g.proj.exportState.glbOnDiskMatchesVerified &&
                  g.viewport.sourceTriangles >= 1 && g.viewport.lastStats.pixelsWritten > 0 &&
                  g.viewport.textured() && g.viewport.textureWidth == 8 &&
                  g.viewport.texturedTriangles >= 1 &&
                  g.viewport.lastStats.texturedPixels > 0 && distinct.size() >= 4 &&
                  g.statusLeft.find(L"Photos build published") != std::wstring::npos && shotOk,
              "published=" + std::string(g.proj.photosBuild.published ? "1" : "0") +
                  " tris=" + std::to_string(g.viewport.sourceTriangles) +
                  " pixelsWritten=" + std::to_string(g.viewport.lastStats.pixelsWritten) +
                  " texturedPixels=" + std::to_string(g.viewport.lastStats.texturedPixels) +
                  " distinct=" + std::to_string(distinct.size()) +
                  " tex=" + std::to_string(g.viewport.textureWidth) + "x" +
                  std::to_string(g.viewport.textureHeight) +
                  " sha=" + successSha.substr(0, 12) + " status=" + toUtf8(g.statusLeft));

        // Reopen the output root in-session: state re-derives from photos.json.
        openRunDir(successOutput);
        check("reopen-output-root",
              g.proj.photosBuild.published && g.proj.runDir == successOutput / "run" &&
                  g.proj.exportState.hasVerified &&
                  g.proj.exportState.verifiedGlbSha256 == successSha &&
                  g.proj.cameraCount == 3 && g.viewport.sourceTriangles >= 1 &&
                  g.viewport.textured(),
              "cams=" + std::to_string(g.proj.cameraCount) +
                  " tris=" + std::to_string(g.viewport.sourceTriangles) +
                  " textured=" + std::string(g.viewport.textured() ? "1" : "0"));

        const auto expectRefusal = [&](const char* name, const wchar_t* variant,
                                       const wchar_t* stage, const char* reasonNeedle) {
            const std::filesystem::path output =
                outDir / "attempts" / (std::string(name) + "-output");
            const bool s = runAttempt(variant, output, 60000);
            const bool retained = g.proj.runDir == successRun &&
                                  g.proj.exportState.hasVerified &&
                                  g.proj.exportState.verifiedGlbSha256 == successSha &&
                                  g.proj.exportState.glbOnDiskMatchesVerified;
            check(name, s && g.proj.photosBuild.known && !g.proj.photosBuild.published &&
                            g.proj.photosBuild.failedStage == stage &&
                            toUtf8(g.proj.photosBuild.reason).find(reasonNeedle) !=
                                std::string::npos &&
                            retained &&
                            g.statusLeft.find(L"Photos refused at") != std::wstring::npos,
                  "stage=" + toUtf8(g.proj.photosBuild.failedStage) + " reason=" +
                      toUtf8(g.proj.photosBuild.reason) + " retained=" +
                      std::string(retained ? "1" : "0") + " status=" + toUtf8(g.statusLeft));
            return output;
        };
        expectRefusal("refuse-align", L"refuse-align", L"align", "partial registration");
        expectRefusal("refuse-capture-envelope", L"refuse-envelope", L"capture-envelope",
                      "covering radius");
        const std::filesystem::path surfaceOut =
            expectRefusal("refuse-surface-quality", L"refuse-surface", L"surface-quality",
                          "surface-quality-v1");
        check("surface-refusal-not-published-as-run",
              !std::filesystem::exists(surfaceOut / "run" / "model.glb") &&
                  std::filesystem::exists(surfaceOut / "rejected-run" / "model.glb") &&
                  g.proj.runDir == successRun,
              "rejected-run retained, proj.runDir unchanged");
        expectRefusal("hash-mismatch-not-published", L"hashbad", L"publication", "export.json");
        expectRefusal("malformed-photos-json", L"badjson", L"photos", "no valid photos.json");
        expectRefusal("missing-photos-json", L"nojson", L"photos", "no valid photos.json");

        // Cancellation scoped to the owned job + duplicate refusal while running.
        const std::filesystem::path hangOutput = outDir / "attempts" / "hang-output";
        SetEnvironmentVariableW(L"ARCMESH_WB_PHOTOS_STUB_MODE", L"hang");
        const bool hangStarted = startPhotosBuild(photosDir, hangOutput);
        pumpFor(1500);
        const bool stillRunning = g.job.running();
        const bool duplicateRefused =
            !startPhotosBuild(photosDir, outDir / "attempts" / "hang-second-output");
        g.job.cancel();
        pumpUntil([&] { return !g.job.running(); }, 20000);
        pumpFor(300);
        int members = g.job.jobObjectMemberCount();
        for (int i = 0; i < 20 && members != 0; ++i) {
            pumpFor(100);
            members = g.job.jobObjectMemberCount();
        }
        capturePng(outDir / "shots" / "02-photos-cancelled.png");
        check("cancel-owned-job-no-orphan",
              hangStarted && stillRunning && duplicateRefused &&
                  g.proj.photosBuild.known && !g.proj.photosBuild.published &&
                  g.proj.photosBuild.failedStage == L"cancelled" && members == 0 &&
                  g.proj.runDir == successRun &&
                  g.proj.exportState.verifiedGlbSha256 == successSha,
              "running=" + std::string(stillRunning ? "1" : "0") +
                  " dupRefused=" + std::string(duplicateRefused ? "1" : "0") +
                  " jobMembers=" + std::to_string(members) + " status=" +
                  toUtf8(g.statusLeft));
        (void)successOutput;
    } else if (expectSuccess) {
        // Real success: caller-supplied fresh synthetic photos (e.g. a
        // synth-capture Fibonacci-sphere set) through the ordinary handler
        // against the real qualified CLI. Publication + textured preview +
        // reopen are all asserted; the GLB bytes are the CLI's, untouched.
        const std::filesystem::path output = outDir / "attempts" / "real-success-output";
        SetEnvironmentVariableW(L"ARCMESH_WB_PHOTOS_STUB_MODE", L"success"); // unused by real CLI
        const auto t0 = std::chrono::steady_clock::now();
        const bool started = startPhotosBuild(imagesDirArg, output);
        pumpUntil([&] { return !g.job.running(); }, 5400000); // 90 min cap
        pumpFor(300);
        const double elapsedMin =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 60.0;
        std::vector<std::uint32_t> pixels;
        if (g.proj.photosBuild.published) {
            g.viewport.render(800, 600, pixels);
        }
        std::set<std::uint32_t> distinct;
        for (const std::uint32_t px : pixels) {
            if (px != 0xFF17181Cu) {
                distinct.insert(px);
            }
        }
        const std::size_t texturedPx = g.viewport.lastStats.texturedPixels;
        const bool shotOk = capturePng(outDir / "shots" / "01-real-success.png");
        bool diskOkTyped = false;
        bool rok = false;
        const std::string diskText = readTextFile(output / "photos.json", rok);
        JsonValue diskDoc;
        if (rok && parseObject(diskText, diskDoc)) {
            bool okFlag = false;
            diskOkTyped = boolMember(diskDoc, "ok", okFlag) && okFlag;
        }
        std::error_code ec;
        const std::filesystem::path glbPath = output / "run" / "model.glb";
        const long long glbBytes =
            std::filesystem::exists(glbPath, ec)
                ? static_cast<long long>(std::filesystem::file_size(glbPath, ec))
                : 0;
        check("real-cli-success-publishes-textured",
              started && !g.job.running() && g.proj.photosBuild.known &&
                  g.proj.photosBuild.published &&
                  g.proj.photosBuild.policy == L"photos-v6" && diskOkTyped &&
                  g.proj.runDir == output / "run" &&
                  g.proj.exportState.hasVerified &&
                  g.proj.exportState.verifiedPolicy == L"preserve" &&
                  g.proj.exportState.glbOnDiskMatchesVerified &&
                  g.proj.exportState.verifiedGlbSha256 ==
                      g.proj.photosBuild.glbSha256 &&
                  glbBytes > 0 && g.viewport.sourceTriangles > 1000 &&
                  g.viewport.textured() && g.viewport.texturedTriangles > 1000 &&
                  texturedPx > 10000 && distinct.size() >= 64 && shotOk,
              "elapsedMin=" + std::to_string(elapsedMin) +
                  " tris=" + std::to_string(g.viewport.sourceTriangles) +
                  " texturedTris=" + std::to_string(g.viewport.texturedTriangles) +
                  " tex=" + std::to_string(g.viewport.textureWidth) + "x" +
                  std::to_string(g.viewport.textureHeight) +
                  " texturedPixels=" + std::to_string(texturedPx) +
                  " distinct=" + std::to_string(distinct.size()) +
                  " glbBytes=" + std::to_string(glbBytes) +
                  " glbSha=" + g.proj.photosBuild.glbSha256.substr(0, 12) +
                  " stage=" + toUtf8(g.proj.photosBuild.failedStage) +
                  " reason=" + toUtf8(g.proj.photosBuild.reason) +
                  " status=" + toUtf8(g.statusLeft));
        // Reopen the output root: published state + textured preview re-derive
        // from disk alone.
        bool reopenOk = false;
        std::size_t reopenTexturedPx = 0;
        if (g.proj.photosBuild.published) {
            openRunDir(output);
            std::vector<std::uint32_t> again;
            g.viewport.render(800, 600, again);
            reopenTexturedPx = g.viewport.lastStats.texturedPixels;
            reopenOk = g.proj.photosBuild.published &&
                       g.proj.runDir == output / "run" && g.viewport.textured() &&
                       reopenTexturedPx > 10000 &&
                       g.proj.exportState.verifiedGlbSha256 ==
                           g.proj.photosBuild.glbSha256;
        }
        check("real-cli-success-reopen-textured", reopenOk,
              "reopenTexturedPixels=" + std::to_string(reopenTexturedPx) +
                  " status=" + toUtf8(g.statusLeft));
    } else {
        const std::filesystem::path output = outDir / "attempts" / "real-output";
        SetEnvironmentVariableW(L"ARCMESH_WB_PHOTOS_STUB_MODE", L"success"); // unused by real CLI
        const bool started = startPhotosBuild(photosDir, output);
        pumpUntil([&] { return !g.job.running(); }, 900000);
        pumpFor(200);
        bool diskTyped = false;
        std::string diskStage;
        bool diskOk = true;
        bool rok = false;
        const std::string diskText = readTextFile(output / "photos.json", rok);
        JsonValue diskDoc;
        if (rok && parseObject(diskText, diskDoc)) {
            bool okFlag = true;
            diskTyped = boolMember(diskDoc, "ok", okFlag);
            diskOk = okFlag;
            diskStage = stringMember(diskDoc, "failed_stage");
        }
        const bool shotOk = capturePng(outDir / "shots" / "01-real-refusal.png");
        check("real-cli-refusal-understood",
              started && !g.job.running() && g.proj.photosBuild.known &&
                  !g.proj.photosBuild.published &&
                  !g.proj.photosBuild.failedStage.empty() &&
                  g.proj.photosBuild.failedStage != L"cancelled" && diskTyped && !diskOk &&
                  diskStage == toUtf8(g.proj.photosBuild.failedStage) &&
                  !std::filesystem::exists(output / "run" / "model.glb") &&
                  g.proj.runDir.empty() && shotOk &&
                  g.statusLeft.find(L"Photos refused at") != std::wstring::npos,
              "stage=" + toUtf8(g.proj.photosBuild.failedStage) + " diskStage=" + diskStage +
                  " reason=" + toUtf8(g.proj.photosBuild.reason) +
                  " status=" + toUtf8(g.statusLeft));
    }

    flushJson();
    DestroyWindow(hwnd);
    return passed == static_cast<int>(checks.size()) ? 0 : 1;
}

// Standalone GLB texture proof (second process, no window): loads ONLY the
// published GLB from disk, renders it textured, writes a preview PNG and a
// receipt. This is the reopen guarantee for the texture itself: a fresh
// process seeing nothing but model.glb reproduces the textured preview.
int runGlbTextureTest(const std::filesystem::path& glbPath,
                      const std::filesystem::path& outDir)
{
    SetProcessAffinityMask(GetCurrentProcess(), 3); // two logical CPUs, best effort
    if (glbPath.empty() || outDir.empty()) {
        std::fprintf(stderr, "--glb-texture-test requires --glb <model.glb> --out <fresh dir>\n");
        return 2;
    }
    {
        std::error_code ec;
        if (std::filesystem::exists(outDir, ec)) {
            const bool isDir = std::filesystem::is_directory(outDir, ec) && !ec;
            const bool empty = isDir && std::filesystem::directory_iterator(outDir, ec) ==
                                            std::filesystem::directory_iterator() && !ec;
            if (!empty) {
                std::fprintf(stderr,
                             "--glb-texture-test: --out exists and is not empty (refusing to reuse)\n");
                return 1;
            }
        }
    }
    std::filesystem::create_directories(outDir);
    Viewport viewport;
    std::wstring error;
    const bool loaded = viewport.loadGlb(glbPath, error);
    std::vector<std::uint32_t> pixels;
    std::size_t distinct = 0;
    bool previewOk = false;
    if (loaded) {
        viewport.render(800, 600, pixels);
        std::set<std::uint32_t> colors;
        std::vector<float> rgb(pixels.size() * 3);
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            if (pixels[i] != 0xFF17181Cu) {
                colors.insert(pixels[i]);
            }
            rgb[i * 3 + 0] = static_cast<float>(pixels[i] & 0xFFu) / 255.0f;
            rgb[i * 3 + 1] = static_cast<float>((pixels[i] >> 8) & 0xFFu) / 255.0f;
            rgb[i * 3 + 2] = static_cast<float>((pixels[i] >> 16) & 0xFFu) / 255.0f;
        }
        distinct = colors.size();
        const std::vector<std::uint8_t> png = arcmesh::encodePngRgb(
            800, 600, rgb.data(), arcmesh::PngTransfer::sRGB);
        std::ofstream out(outDir / "glb-preview.png", std::ios::binary | std::ios::trunc);
        if (out) {
            out.write(reinterpret_cast<const char*>(png.data()),
                      static_cast<std::streamsize>(png.size()));
            previewOk = out.good();
        }
    }
    const std::string sha = sha256File(glbPath);
    std::error_code ec;
    const long long bytes = std::filesystem::exists(glbPath, ec)
                                ? static_cast<long long>(std::filesystem::file_size(glbPath, ec))
                                : 0;
    std::ostringstream json;
    json << "{\"glb_texture_test\":\"arcmesh_workbench glb preview\",\"glb\":\""
         << toUtf8(jsonEscape(glbPath.wstring())) << "\",\"sha256\":\"" << sha
         << "\",\"bytes\":" << bytes << ",\"loaded\":" << (loaded ? "true" : "false")
         << ",\"error\":\"" << toUtf8(jsonEscape(error)) << "\""
         << ",\"triangles\":" << viewport.sourceTriangles
         << ",\"textured_triangles\":" << viewport.texturedTriangles
         << ",\"texture_width\":" << viewport.textureWidth
         << ",\"texture_height\":" << viewport.textureHeight
         << ",\"pixels_written\":" << viewport.lastStats.pixelsWritten
         << ",\"textured_pixels\":" << viewport.lastStats.texturedPixels
         << ",\"distinct_colors\":" << distinct
         << ",\"preview_written\":" << (previewOk ? "true" : "false") << "}";
    std::ofstream out(outDir / "glb-texture-test.json", std::ios::trunc);
    out << json.str();
    return loaded && viewport.textured() && viewport.lastStats.texturedPixels > 0 &&
                   distinct >= 4 && previewOk
               ? 0
               : 1;
}

// Second-process reopen: this runs in a NEW workbench process and reads the
// run's persisted state from disk (manifest + workbench-state.json + a fresh
// GLB hash). Dumps what an independent process sees; no window, no jobs.
int runReopenDump(const std::filesystem::path& runDir, const std::filesystem::path& outFile)
{
    ProjectState state;
    state.runDir = runDir;
    const bool manifestOk = readManifest(runDir, state);
    readExportFacts(runDir, state);
    std::error_code ec;
    if (std::filesystem::exists(runDir / "model.json", ec)) {
        bool ok = false;
        const std::string t = readTextFile(runDir / "model.json", ok);
        if (ok) {
            state.viewCount = static_cast<std::size_t>(jsonNumberField(t, "model_images", 0.0));
        }
    }
    if (std::filesystem::exists(runDir / "texture.json", ec)) {
        bool ok = false;
        const std::string t = readTextFile(runDir / "texture.json", ok);
        if (ok) {
            state.bakeViews = static_cast<long long>(
                jsonNumberField(t.substr(t.find("\"views\":{")), "count", -1.0));
            const std::size_t mpos = t.find("\"metrics\":{");
            if (mpos != std::string::npos) {
                const std::string m = t.substr(mpos);
                state.triCoverage = jsonNumberField(m, "triangle_coverage_fraction", -1.0);
                state.triObservedTexels =
                    static_cast<long long>(jsonNumberField(m, "observed_texels", -1.0));
                state.triTexels =
                    static_cast<long long>(jsonNumberField(m, "triangle_texels", -1.0));
            }
        }
    }
    const auto& es = state.exportState;
    std::ostringstream json;
    json << "{\"reopen_dump\":\"arcmesh_workbench w4 second process\",\"run\":\""
         << toUtf8(jsonEscape(runDir.wstring())) << "\",\"manifest_ok\":" << (manifestOk ? "true" : "false")
         << ",\"stages\":" << state.stages.size()
         << ",\"export_known\":" << (state.exportKnown ? "true" : "false")
         << ",\"verified_present\":" << (es.hasVerified ? "true" : "false")
         << ",\"verified_policy\":\"" << toUtf8(jsonEscape(es.verifiedPolicy)) << "\""
         << ",\"verified_sha256\":\"" << es.verifiedGlbSha256 << "\""
         << ",\"verified_run_dir\":\"" << toUtf8(jsonEscape(es.verifiedRunDir.wstring())) << "\""
         << ",\"glb_matches_verified\":" << (es.glbOnDiskMatchesVerified ? "true" : "false")
         << ",\"invalidated\":" << (es.invalidated ? "true" : "false")
         << ",\"invalidated_reason\":\"" << toUtf8(jsonEscape(es.invalidatedReason)) << "\""
         << ",\"published_inferred_faces\":" << es.publishedInferredFaces
         << ",\"published_inferred_area\":" << es.publishedInferredArea
         << ",\"published_fill_label\":\"" << toUtf8(jsonEscape(inferredFillLabel(state)))
         << "\""
         << ",\"attempt_policy\":\"" << toUtf8(jsonEscape(es.attemptPolicy)) << "\""
         << ",\"attempt_ok\":" << (es.attemptOk ? "true" : "false")
         << ",\"attempt_refusal\":\"" << toUtf8(jsonEscape(es.attemptRefusal)) << "\""
         << ",\"attempt_inferred_faces\":" << es.inferredFaces
         << ",\"attempt_inferred_area\":" << es.inferredArea
         << ",\"model_views\":" << state.viewCount << ",\"bake_views\":" << state.bakeViews
         << ",\"surface_coverage\":" << state.triCoverage
         << ",\"tri_texels\":" << state.triTexels
         << ",\"observed_tri_texels\":" << state.triObservedTexels << "}";
    std::ofstream out(outFile, std::ios::trunc);
    out << json.str();
    // Fail closed: a marked record is not a verified publication until the CLI
    // revalidates or re-publishes it (the reader never clears the marker).
    return (manifestOk && state.exportKnown && es.hasVerified && es.glbOnDiskMatchesVerified &&
            !es.invalidated) ? 0 : 1;
}
} // namespace

} // namespace wb

namespace wb {

// Bounded lease probe: acquires the machine-wide named OS lease, reports, holds
// for <ms>, releases. Exit 0 = acquired, 4 = contention (fail closed). Used to
// prove the lease scope is NOT per---out: run two instances with different --out.
int runLeaseHold(long long ms, const std::filesystem::path& outFile)
{
    std::wstring detail;
    const bool acquired = acquireNamedMonitorLease(detail);
    {
        std::ostringstream j;
        j << "{\"kind\":\"arcmesh_monitor_lease_probe\",\"name\":\""
          << toUtf8(jsonEscape(std::wstring(kMonitorLeaseName)))
          << "\",\"acquired\":" << (acquired ? "true" : "false") << ",\"pid\":"
          << GetCurrentProcessId() << ",\"detail\":\"" << toUtf8(jsonEscape(detail))
          << "\"}";
        std::ofstream f(outFile, std::ios::trunc);
        f << j.str();
    }
    if (acquired) {
        Sleep(static_cast<DWORD>(ms));
        releaseNamedMonitorLease();
        return 0;
    }
    return 4;
}

// CPU-only replay seam: parse an existing witness receipt directory READ-ONLY
// through the production parseWitnessOutcome (no window, no job, no device).
// Exit 0 exactly when the parsed verdict matches the expectation. The receipt
// on disk is never modified.
int runWitnessReplay(const std::filesystem::path& receiptRoot, int launcherExit, bool expectOk,
                     const std::filesystem::path& outFile)
{
    bool ih = false, rh = false;
    std::wstring det;
    const bool ok = parseWitnessOutcome(receiptRoot, launcherExit, ih, rh, det);
    const bool pass = (ok == expectOk);
    std::ostringstream j;
    j << "{\"kind\":\"arcmesh_witness_replay\",\"receipt\":\""
      << toUtf8(jsonEscape(receiptRoot.wstring())) << "\",\"launcher_exit\":" << launcherExit
      << ",\"ok\":" << (ok ? "true" : "false") << ",\"idle_healthy\":" << (ih ? "true" : "false")
      << ",\"recovery_healthy\":" << (rh ? "true" : "false") << ",\"expect_ok\":"
      << (expectOk ? "true" : "false") << ",\"pass\":" << (pass ? "true" : "false")
      << ",\"detail\":\"" << toUtf8(jsonEscape(det)) << "\"}";
    const std::string text = j.str();
    if (!outFile.empty()) {
        std::ofstream out(outFile, std::ios::binary | std::ios::trunc);
        out << text;
    }
    fwprintf(stdout, L"%hs\n", text.c_str());
    return pass ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Single explicit bounded NON-ACTIVATING development workflow for the pre-live
// monitored handoff. Modes:
//   offline (default): stub/dry only — print-only stub for witnesses, receipt
//     stub for jobs, synthetic negatives. Never touches a device.
//   --plan-only: executes the REAL live-branch PLANNING distinct from stub:
//     fresh-out + 12-RGB byte manifest + full approval pins (incl. Workbench
//     itself) + per-stage witness argv and exact job argv with real bounds,
//     fail-fast injection tests. The job stage is planned via the production
//     dry-run manifest and NEVER launched; witnesses run on the print-only
//     double through real PowerShell -File transport (no GPU, no real sampler).
//   --live: real later run, only with explicit --pins matching every current
//     hash. LIVE PATH RULES: never read/copy fixture producer/model, never set
//     stub env, never run synthetic negatives, never use synthetic artifacts in
//     place of real output; GPU output starts empty and must register exactly
//     the 12 manifest names; Reconstruct runs real owned monitored with scoped
//     --freeze; every stage stops immediately on lease/pins/witness/startup/
//     wait/timeout/coverage/artifact failure (no continuation after an asserted
//     failure); zero job members measured from Job Object accounting (global
//     process-name count is supplemental only).
// Bounds: witness 300 s worker + 60 s overhead; Align 600 s + 120 s overhead;
// Reconstruct 1260 s + 120 s overhead; live CPU adopt 1200 s internal pipeline
// budget + 1260 s external owned-job hard timeout.
// ---------------------------------------------------------------------------

// Single explicit documented live CPU-adopt budget, justified by the standalone
// measurement cpu-cont-20261204T185439Z (real A770-produced mesh adopted end-to-end
// in 633.6 s CPU). Internal budget passed to the CLI as --budget-seconds 1200;
// external hard wall-clock bound on the owned Windows Job Object: 1260 s.
constexpr long long kAdoptInternalBudgetSeconds = 1200;
constexpr long long kAdoptExternalJobTimeoutSeconds = 1260;

// Single source for the CPU-adopt wait deadline, used BOTH by the live dispatch wait
// and by the plan evidence: the external hard bound on the owned Windows Job Object is
// 1260 s for real live runs (the internal 1200 s pipeline budget goes to the CLI as
// --budget-seconds); offline/injected tests keep the internal-test value unchanged.
long long adoptExternalDeadlineMs(bool realLive, const std::wstring& injectFail,
                                  long long injectDeadlineMs)
{
    if (injectFail == L"adopt-timeout" && injectDeadlineMs > 0) {
        return injectDeadlineMs; // focused stub timeout test only
    }
    return realLive ? kAdoptExternalJobTimeoutSeconds * 1000
                    : kAdoptInternalBudgetSeconds * 1000;
}

int runMonitoredDevRun(const std::filesystem::path& outDir, const std::filesystem::path& cli,
                       const std::filesystem::path& imagesDir,
                       const std::filesystem::path& modelDirArg, bool live, bool planOnly,
                       const std::wstring& injectFail, long long injectDeadlineMs,
                       const std::filesystem::path& pinsFile,
                       const std::filesystem::path& scriptArg,
                       const std::filesystem::path& jobStub)
{
    const bool plan = planOnly;
    const bool realLive = live && !plan; // plan mode never launches real jobs
    if (outDir.empty()) {
        fwprintf(stderr, L"--monitored-dev-run requires an explicit fresh --out\n");
        return 2;
    }
    {
        std::error_code ec;
        if (std::filesystem::exists(outDir / "runs", ec) ||
            std::filesystem::exists(outDir / "monitor-runs", ec)) {
            fwprintf(stderr,
                     L"--out refused: runs/ or monitor-runs/ already exists (fresh output "
                     L"required exclusively)\n");
            return 3;
        }
    }
    if (!modelDirArg.empty()) {
        fwprintf(stderr, L"--monitored-dev-run refuses a supplied model (12 unordered dev RGB "
                         L"are the acceptance input)\n");
        return 2;
    }
    if (live && !plan && (pinsFile.empty() || scriptArg.empty())) {
        fwprintf(stderr, L"--live requires --pins <pins.json> and the real pinned --monitor-script\n");
        return 2;
    }
    ensureCliRuntimeOnPath();
    std::error_code ec;
    std::filesystem::create_directories(outDir / "shots", ec);
    std::filesystem::create_directories(outDir / "runs", ec);
    g.cliExe = cli;
    g.defaultRunRoot = outDir / "runs";
    g.monitorRunRoot = outDir / "monitor-runs";
    g.gpuMonitoredEnabled = true;
    probeCliCapabilities();
    g.proj.imagesDir = imagesDir; // 12 unordered dev RGB only — no supplied model

    if (live || plan) {
        g.fixtureSeamAllowed = false;              // real mode only
        if (!scriptArg.empty()) {
            g.monitorScript = scriptArg;           // explicit real pinned script
        }
        // Empty --monitor-script: use the executable-relative approved default.
        g.monitorDryRun = plan;                    // plan: never launch the job stage
    } else {
        if (scriptArg.empty() || jobStub.empty()) {
            fwprintf(stderr, L"offline default requires --monitor-script <print-only stub> "
                             L"--job-stub <receipt stub>\n");
            return 2;
        }
        g.monitorScriptOverride = scriptArg; // explicit internal print-only fixture
        g.fixtureSeamAllowed = true;
    }

    std::vector<std::string> checks;
    int passed = 0;
    auto flushJson = [&] {
        std::ostringstream json;
        json << "{\"monitored_dev_run\":\"arcmesh_workbench w4 pre-live single workflow\",\"live\":"
             << (live ? "true" : "false") << ",\"plan_only\":" << (plan ? "true" : "false")
             << ",\"checks\":[";
        for (std::size_t i = 0; i < checks.size(); ++i) {
            if (i) {
                json << ",";
            }
            json << checks[i];
        }
        json << "],\"passed\":" << passed << ",\"total\":" << checks.size() << "}";
        std::ofstream out(outDir / "monitored-dev-run.json", std::ios::trunc);
        out << json.str(); // rewritten after every check: partial evidence survives
    };
    auto check = [&](const char* name, bool ok, const std::string& detail) {
        std::ostringstream c;
        c << "{\"name\":\"" << name << "\",\"ok\":" << (ok ? "true" : "false")
          << ",\"detail\":\"" << toUtf8(jsonEscape(toWide(detail))) << "\"}";
        checks.push_back(c.str());
        if (ok) {
            ++passed;
        }
        flushJson();
    };
    HWND hwnd = createMainWindow(true);
    check("mdr-window-created", hwnd != nullptr, hwnd ? "SW_SHOWNOACTIVATE" : "failed");
    pumpFor(300);

    const std::filesystem::path powershell =
        L"C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe";
    wchar_t self[MAX_PATH];
    GetModuleFileNameW(nullptr, self, MAX_PATH);
    const std::string selfSha = sha256File(self);
    auto spawnSelf = [&](const std::vector<std::wstring>& a, int timeoutMs) -> long {
        std::wstring cmd = L"\"" + std::wstring(self) + L"\"";
        for (const auto& x : a) {
            cmd += L" \"" + x + L"\"";
        }
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si,
                            &pi)) {
            return -100;
        }
        const DWORD w = WaitForSingleObject(pi.hProcess, timeoutMs);
        DWORD code = 0;
        if (w == WAIT_TIMEOUT) {
            TerminateProcess(pi.hProcess, 9);
            code = 9;
        } else {
            GetExitCodeProcess(pi.hProcess, &code);
        }
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
        return static_cast<long>(code);
    };
    auto nowEpoch = [] {
        return static_cast<double>(std::chrono::duration_cast<std::chrono::seconds>(
                                       std::chrono::system_clock::now().time_since_epoch())
                                       .count());
    };
    // Fail-fast: assert and STOP — no continuation after an asserted failure.
    bool aborted = false;
    std::string abortDetail;
    auto failFast = [&](const char* name, const std::string& detail) -> bool {
        check(name, false, detail);
        aborted = true;
        abortDetail = detail;
        if (g.job.running()) {
            g.job.cancel();
            pumpUntil([&] { return !g.job.running(); }, 30000);
        }
        return false;
    };

    // Pinned dev RGB byte manifest: exactly 12 supported photos, hashed.
    std::vector<std::pair<std::string, std::string>> rgbManifest;
    {
        std::vector<std::filesystem::path> photos;
        for (const auto& e : std::filesystem::directory_iterator(imagesDir, ec)) {
            if (!e.is_regular_file()) {
                continue;
            }
            std::wstring ext = e.path().extension().wstring();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::towlower);
            if (ext == L".png" || ext == L".jpg" || ext == L".jpeg" || ext == L".tif" ||
                ext == L".tiff" || ext == L".bmp") {
                photos.push_back(e.path());
            }
        }
        std::sort(photos.begin(), photos.end());
        for (const auto& p : photos) {
            rgbManifest.emplace_back(toUtf8(p.filename().wstring()), sha256File(p));
        }
        std::ostringstream mj;
        mj << "{\"kind\":\"arcmesh_dev_rgb_manifest\",\"count\":" << rgbManifest.size()
           << ",\"files\":[";
        for (std::size_t i = 0; i < rgbManifest.size(); ++i) {
            if (i) {
                mj << ",";
            }
            mj << "{\"name\":\"" << rgbManifest[i].first << "\",\"sha256\":\"" << rgbManifest[i].second
               << "\"}";
        }
        mj << "]}";
        std::ofstream f(outDir / "dev-rgb-manifest.json", std::ios::trunc);
        f << mj.str();
        check("mdr-rgb-manifest-exactly-12", rgbManifest.size() == 12,
              "count=" + std::to_string(rgbManifest.size()));
    }

    // (a) preflight: hashed identities + named machine-wide lease held this process
    const std::filesystem::path receipt0 = outDir / "runs" / "preflight-receipt";
    std::filesystem::create_directories(receipt0, ec);
    MonitorPreflight pf;
    const bool pfOk = runMonitorPreflight(receipt0, live && !plan, pf);
    bool pjOk = false;
    const std::string pj = readTextFile(receipt0 / "preflight.json", pjOk);
    if (!live && !plan) {
        check("mdr-preflight-identities-lease",
              pfOk && pf.leaseAcquired && pjOk && isSha256Text(pf.workerSha) &&
                  isSha256Text(pf.samplerSha) &&
                  pj.find("ARCMeshW4MonitoredJobLease") != std::string::npos,
              "pfOk=" + std::to_string(pfOk ? 1 : 0) + " detail=" + toUtf8(pf.detail));
    } else {
        if (!pfOk || !pf.leaseAcquired || !pjOk) {
            failFast("mdr-live-preflight-fails", toUtf8(pf.detail));
            SendMessageW(hwnd, WM_CLOSE, 0, 0);
            pumpFor(200);
            flushJson();
            return 1;
        }
        check("mdr-live-preflight-identities-lease", true,
              "worker=" + pf.workerSha.substr(0, 12) + " sampler=" + pf.samplerSha.substr(0, 12));
    }

    // full approval pins incl. Workbench itself (live and plan)
    if (live || plan) {
        bool pinsOk = false;
        const std::string pt = readTextFile(pinsFile, pinsOk);
        JsonValue pinsDoc;
        const bool parsed = pinsOk && parseObject(pt, pinsDoc);
        const bool pinMatch =
            parsed && stringMember(pinsDoc, "workbench_sha256") == selfSha &&
            stringMember(pinsDoc, "worker_sha256") == pf.workerSha &&
            stringMember(pinsDoc, "sampler_sha256") == pf.samplerSha &&
            stringMember(pinsDoc, "powershell_sha256") == pf.powershellSha &&
            stringMember(pinsDoc, "monitor_script_sha256") == pf.scriptSha &&
            stringMember(pinsDoc, "oneapi_svml_sha256") == pf.oneApiLibSha;
        const bool injected = injectFail == L"pins";
        if (!pinMatch || injected) {
            failFast("mdr-live-immutable-pins-incl-workbench",
                     injected ? "injected pins failure" : "pins mismatch vs current hashes");
            SendMessageW(hwnd, WM_CLOSE, 0, 0);
            pumpFor(200);
            flushJson();
            return 1;
        }
        check("mdr-live-immutable-pins-incl-workbench", true,
              "workbench=" + selfSha.substr(0, 12) + " worker=" + pf.workerSha.substr(0, 12));
    }

    // (b) named lease is machine-wide: second process under a DIFFERENT --out contends
    {
        const bool injected = injectFail == L"lease";
        if (injected) {
            releaseNamedMonitorLease();
        }
        const std::filesystem::path otherRoot = outDir / "other-root";
        std::filesystem::create_directories(otherRoot, ec);
        const std::filesystem::path leaseB = otherRoot / "leaseB.json";
        const long cB = spawnSelf({L"--lease-hold", L"4000", L"--out", leaseB.wstring()}, 30000);
        bool bOk = false;
        const std::string bj = readTextFile(leaseB, bOk);
        const bool contended = cB == 4 && bOk && bj.find("\"acquired\":false") != std::string::npos;
        if (injected) {
            // we released our hold; the child owns it now: our re-acquire must fail
            std::wstring lerr;
            const bool reacq = acquireNamedMonitorLease(lerr);
            if (reacq) {
                failFast("mdr-lease-injection", "re-acquire unexpectedly succeeded");
                SendMessageW(hwnd, WM_CLOSE, 0, 0);
                pumpFor(200);
                flushJson();
                return 1;
            }
            check("mdr-named-lease-contention-other-out", contended && !reacq,
                  "childExit=" + std::to_string(cB) + " reacquireFailed=1 (injected lease fail-fast)");
            // fail-fast proof: workflow stops here
            failFast("mdr-lease-failfast-aborts", "injected lease contention stops the workflow");
            SendMessageW(hwnd, WM_CLOSE, 0, 0);
            pumpFor(200);
            flushJson();
            return 1;
        }
        check("mdr-named-lease-contention-other-out", contended, "childExit=" + std::to_string(cB));
    }

    // (c) contract guard (offline/plan doubles only): the OLD broken witness argv
    // (-Workload Reconstruct -NoWorkload without -ReconstructArgs) must fail through
    // the real PowerShell -File transport.
    {
        const std::filesystem::path doubleScript = (!live && !plan) ? scriptArg : jobStub;
        if (!doubleScript.empty()) {
            const std::filesystem::path tmpRoot = outDir / "runs" / "guard-probe";
            std::filesystem::create_directories(tmpRoot, ec);
            const std::vector<std::wstring> oldArgv = {
                L"-NoProfile", L"-NonInteractive", L"-File", doubleScript.wstring(), L"-BuildDir",
                cli.parent_path().wstring(), L"-RunRoot", tmpRoot.wstring(), L"-Workload",
                L"Reconstruct", L"-NoWorkload", L"-WorkerTimeoutSeconds", L"60"};
            g.job.start(hwnd, powershell, oldArgv, tmpRoot / "old-argv.log", L"guard-probe");
            pumpUntil([&] { return !g.job.running(); }, 30000);
            check("mdr-old-witness-argv-guard-fails", g.lastJobExitCode != 0,
                  "exit=" + std::to_string(g.lastJobExitCode));
        }
    }

    // plan accumulator (plan mode): exact live argv per stage
    std::ostringstream planJson;
    if (plan) {
        planJson << "{\"kind\":\"arcmesh_monitored_dev_plan\",\"workbench_sha256\":\"" << selfSha
                 << "\",\"pins\":{\"worker_sha256\":\"" << pf.workerSha << "\",\"sampler_sha256\":\""
                 << pf.samplerSha << "\",\"powershell_sha256\":\"" << pf.powershellSha
                 << "\",\"monitor_script_sha256\":\"" << pf.scriptSha << "\",\"oneapi_svml_sha256\":\""
                 << pf.oneApiLibSha << "\"},\"bounds_seconds\":{\"witness\":360,\"align\":720,"
                    "\"reconstruct\":1380,\"adopt_internal\":1200,\"adopt_external\":1260},"
                    "\"stages\":[";
        // regression evidence: the actual live dispatch deadline is DERIVED from the
        // same helper (adoptExternalDeadlineMs) and is 1260000 ms — not just JSON text
        const long long derivedAdoptMs = adoptExternalDeadlineMs(true, L"", 0);
        check("mdr-plan-adopt-deadline-derived-1260000", derivedAdoptMs == 1260000,
              "adoptExternalDeadlineMs(realLive)=" + std::to_string(derivedAdoptMs) +
                  "ms (kAdoptExternalJobTimeoutSeconds*1000)");
    }

    // (d) per-stage workflow. Live/plan: witness (actual -NoWorkload, default
    // workload) validated with per-stage fresh pins, then the normal monitored job.
    // Offline: stub job with simulated artifacts (offline branch only).
    const std::filesystem::path devAlignModel =
        L"D:/ARCMesh-w4-workbench/selftest-20261202-075237/runs/wb-20261202-075239/align";
    std::filesystem::path stageReconRun;
    std::string freezeMeshSha;
    int stagePlanIdx = 0;
    for (int stage = 0; stage < 2; ++stage) {
        const bool align = stage == 0;
        const std::wstring stageName = align ? L"align" : L"reconstruct";
        const long long witnessDeadlineMs =
            (injectDeadlineMs > 0 && injectFail == L"jobwait" + std::to_wstring(stage))
                ? injectDeadlineMs
                : 360000; // 300 s worker bound + 60 s monitor overhead
        const long long jobDeadlineMs = align ? 720000 : 1380000; // 600/1260 s + 120 s overhead

        // per-stage fresh preflight: both stage witnesses are tied to the CURRENT
        // worker/sampler/PowerShell/script hashes
        const std::filesystem::path spReceipt =
            g.monitorRunRoot / (L"preflight-stage" + std::to_wstring(stage));
        std::filesystem::create_directories(spReceipt, ec);
        MonitorPreflight spf;
        const bool spfOk = runMonitorPreflight(spReceipt, false, spf);
        if (live || plan) {
            if (!spfOk || spf.workerSha != pf.workerSha || spf.samplerSha != pf.samplerSha ||
                spf.powershellSha != pf.powershellSha || spf.scriptSha != pf.scriptSha) {
                failFast((std::string("mdr-stage") + std::to_string(stage) + "-pins-fresh").c_str(),
                         "per-stage hashes changed");
                SendMessageW(hwnd, WM_CLOSE, 0, 0);
                pumpFor(200);
                flushJson();
                return 1;
            }
            check((std::string("mdr-stage") + std::to_string(stage) + "-pins-fresh").c_str(), true,
                  "per-stage current hashes match");
        } else {
            check((std::string("mdr-stage") + std::to_string(stage) + "-preflight").c_str(), spfOk,
                  toUtf8(spf.detail));
        }

        // witness stage
        const std::filesystem::path wreceipt =
            g.monitorRunRoot / (L"witness-stage" + std::to_wstring(stage));
        std::filesystem::create_directories(wreceipt, ec);
        {
            std::ofstream lf(wreceipt / "launch.json", std::ios::trunc);
            lf << "{\"workload\":\"PatchMatch\",\"worker_sha256\":\"" << spf.workerSha
               << "\",\"sampler_sha256\":\"" << spf.samplerSha
               << "\",\"worker_timeout_seconds\":300,\"consumer\":{\"pid\":"
               << GetCurrentProcessId() << ",\"exe\":\"arcmesh_workbench.exe\",\"sha256\":\""
               << selfSha << "\"}}";
        }
        // witness argv uses the monitor DEFAULT workload (no -Workload flag)
        std::vector<std::wstring> wargs;
        {
            const auto savedOverride = g.monitorScriptOverride;
            if (plan) {
                g.monitorScriptOverride = jobStub; // plan: print-only double for the witness
            }
            wargs = witnessArgv(wreceipt);
            if (plan) {
                g.monitorScriptOverride = savedOverride;
            }
        }
        bool hasNoWorkload = false, hasWorkloadFlag = false;
        for (const auto& a : wargs) {
            if (a == L"-NoWorkload") hasNoWorkload = true;
            if (a == L"-Workload") hasWorkloadFlag = true;
        }
        check((std::string("mdr-witness-argv-default-workload-stage") + std::to_string(stage))
                  .c_str(),
              hasNoWorkload && !hasWorkloadFlag,
              "noWorkload=" + std::to_string(hasNoWorkload ? 1 : 0) + " workloadFlag=" +
                  std::to_string(hasWorkloadFlag ? 1 : 0));
        if (injectFail == L"witness" + std::to_wstring(stage)) {
            SetEnvironmentVariableW(L"ARCMESH_PRINTSTUB_MODE", L"idle-fault");
        }
        if (injectFail == L"jobwait" + std::to_wstring(stage)) {
            SetEnvironmentVariableW(L"ARCMESH_PRINTSTUB_MODE", L"hang");
        }
        const bool wstarted =
            g.job.start(hwnd, powershell, wargs, wreceipt / "witness.log", L"witness");
        // accepted dispatch checked IMMEDIATELY — never a stale exit/active receipt
        check((std::string("mdr-witness-stage") + std::to_string(stage) + "-dispatch-accepted")
                  .c_str(),
              wstarted && g.job.running(),
              "started=" + std::to_string(wstarted ? 1 : 0) + " running=" +
                  std::to_string(g.job.running() ? 1 : 0) + " lastErr=" +
                  std::to_string(g.job.lastError()));
        if ((live || plan) && !(wstarted && g.job.running())) {
            failFast((std::string("mdr-witness-stage") + std::to_string(stage) +
                      "-dispatch-refused-fail-fast")
                         .c_str(),
                     "witness dispatch not accepted");
            SendMessageW(hwnd, WM_CLOSE, 0, 0);
            pumpFor(200);
            flushJson();
            return 1;
        }
        {
            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::milliseconds(witnessDeadlineMs);
            while (g.job.running() && std::chrono::steady_clock::now() < deadline) {
                pumpFor(50);
            }
            if (g.job.running()) {
                g.job.cancel(); // clean bounded cancellation on witness timeout
                pumpUntil([&] { return !g.job.running(); }, 30000);
                SetEnvironmentVariableW(L"ARCMESH_PRINTSTUB_MODE", L"");
                if (live || plan) {
                    failFast((std::string("mdr-witness-stage") + std::to_string(stage) + "-timeout")
                                 .c_str(),
                             "witness exceeded its bound; cancelled cleanly; aborting");
                    SendMessageW(hwnd, WM_CLOSE, 0, 0);
                    pumpFor(200);
                    flushJson();
                    return 1;
                }
                check((std::string("mdr-witness-stage") + std::to_string(stage) + "-timeout").c_str(),
                      false, "witness timed out (offline stub bound)");
            } else {
                SetEnvironmentVariableW(L"ARCMESH_PRINTSTUB_MODE", L"");
            }
        }
        bool ih = false, rh = false;
        std::wstring wdet;
        // live/plan keep the real protection: global ARCMesh quiescence AND checked
        // Job Object zero. CPU-only offline stub tests self-check via their own Job
        // Object accounting only (a concurrent unrelated CPU worker is not this
        // workflow's leftover and is never classified as one).
        const bool globalZero = (live || plan);
        const bool wok =
            parseWitnessOutcome(wreceipt, g.lastJobExitCode, ih, rh, wdet, globalZero);
        const int jobMembers = g.job.jobObjectMemberCount(); // Job Object accounting (-1 = fail closed)
        const int rem = countRemainingArcmeshProcesses();     // supplemental global count
        const bool witnessOk = wok && ih && rh && !g.lastJobCancelled && jobMembers == 0 &&
                               (!globalZero || rem == 0);
        check((std::string("mdr-witness-stage") + std::to_string(stage)).c_str(), witnessOk,
              "ok=" + std::to_string(wok ? 1 : 0) + " idle=" + std::to_string(ih ? 1 : 0) +
                  " recovery=" + std::to_string(rh ? 1 : 0) + " cancelled=" +
                  std::to_string(g.lastJobCancelled ? 1 : 0) + " jobMembers=" +
                  std::to_string(jobMembers) + " globalRemaining=" + std::to_string(rem) +
                  " det=" + toUtf8(wdet));
        if ((live || plan) && !witnessOk) {
            failFast((std::string("mdr-witness-stage") + std::to_string(stage) + "-fail-fast").c_str(),
                     toUtf8(wdet) + " jobMembers=" + std::to_string(jobMembers));
            SendMessageW(hwnd, WM_CLOSE, 0, 0);
            pumpFor(200);
            flushJson();
            return 1;
        }
        g.witnessOk = witnessOk;
        g.witnessEpoch = nowEpoch();
        { // per-run EVIDENCE only — never admission for actual GPU
            std::ofstream wf(wreceipt / "witness.json", std::ios::trunc);
            wf << "{\"schema_version\":1,\"kind\":\"arcmesh_monitor_witness\",\"time_epoch\":"
               << static_cast<long long>(g.witnessEpoch) << ",\"worker_sha256\":\"" << spf.workerSha
               << "\",\"sampler_sha256\":\"" << spf.samplerSha
               << "\",\"consumer_pid\":" << GetCurrentProcessId()
               << ",\"consumer_sha256\":\"" << selfSha << "\",\"no_prior_worker\":true"
               << ",\"idle_healthy\":" << (ih ? "true" : "false")
               << ",\"recovery_healthy\":" << (rh ? "true" : "false")
               << ",\"job_object_members\":" << jobMembers
               << ",\"zero_remaining\":true,\"evidence_only\":true}";
        }
        if (plan) {
            if (stagePlanIdx++) {
                planJson << ",";
            }
            planJson << "{\"stage\":\"" << toUtf8(stageName) << "\",\"witness_argv\":[";
            for (std::size_t i = 0; i < wargs.size(); ++i) {
                if (i) {
                    planJson << ",";
                }
                planJson << "\"" << toUtf8(jsonEscape(wargs[i])) << "\"";
            }
            planJson << "],\"witness_bound_seconds\":360";
        }

        // immediately the normal monitored job dispatch for this stage
        if (live || plan) {
            g.proj.runDir = outDir / "runs" / (align ? L"stage-align" : L"stage-recon");
            std::filesystem::create_directories(g.proj.runDir, ec);
            if (align) {
                stageReconRun = g.proj.runDir;
                // GPU output must start EMPTY — never pre-seeded on the live path
                const bool gpuOutEmpty =
                    !std::filesystem::exists(g.proj.runDir / "align-gpu", ec);
                check("mdr-live-align-output-starts-empty", gpuOutEmpty,
                      "align-gpu exists before dispatch=" +
                          std::to_string(!gpuOutEmpty ? 1 : 0));
                if (!gpuOutEmpty) {
                    failFast("mdr-live-align-output-not-empty", "align-gpu pre-exists");
                    SendMessageW(hwnd, WM_CLOSE, 0, 0);
                    pumpFor(200);
                    flushJson();
                    return 1;
                }
            } else {
                stageReconRun = g.proj.runDir;
                // live geometry output must NOT be pre-seeded
                const bool preseeded = std::filesystem::exists(stageReconRun / "mesh.ply", ec) ||
                                      std::filesystem::exists(stageReconRun / "baseline.json", ec);
                check("mdr-live-recon-output-not-preseeded", !preseeded,
                      "mesh/baseline pre-exist=" + std::to_string(preseeded ? 1 : 0));
                if (preseeded) {
                    failFast("mdr-live-recon-preseeded", "geometry artifacts pre-exist");
                    SendMessageW(hwnd, WM_CLOSE, 0, 0);
                    pumpFor(200);
                    flushJson();
                    return 1;
                }
            }
            if (plan) {
                // plan the job through the production dry-run manifest (never launched);
                // in plan mode the model path is the one the live stage-0 Align would
                // publish — set as a path only, never read or copied
                if (!align && g.proj.modelDir.empty()) {
                    g.proj.modelDir = outDir / "runs" / "stage-align" / "align-gpu";
                }
                // clear older manifests so only THIS stage's is read
                for (const auto& e :
                     std::filesystem::recursive_directory_iterator(g.monitorRunRoot, ec)) {
                    if (e.is_regular_file() && e.path().filename() == "dry-run-manifest.json") {
                        std::filesystem::remove(e.path(), ec);
                    }
                }
                g.monitorDryRun = true;
                onGpuMonitored(align);
                g.monitorDryRun = false;
                std::string manifest;
                bool mOk = false;
                for (const auto& e :
                     std::filesystem::recursive_directory_iterator(g.monitorRunRoot, ec)) {
                    if (e.is_regular_file() && e.path().filename() == "dry-run-manifest.json") {
                        manifest = readTextFile(e.path(), mOk);
                    }
                }
                const bool wantFreeze = !align; // reconstruct carries the scoped --freeze
                const bool planned = !g.job.running() && mOk &&
                                     manifest.find("\"launched\":false") != std::string::npos &&
                                     manifest.find("--device gpu") != std::string::npos &&
                                     (!wantFreeze ||
                                      (manifest.find("--freeze") != std::string::npos &&
                                       manifest.find("baseline.json") != std::string::npos &&
                                       manifest.find("--geometry-only") != std::string::npos));
                check((std::string("mdr-plan-stage") + std::to_string(stage) + "-job-argv").c_str(),
                      planned,
                      "manifestBytes=" + std::to_string(manifest.size()) + " running=" +
                          std::to_string(g.job.running() ? 1 : 0));
                if (!planned) {
                    failFast((std::string("mdr-plan-stage") + std::to_string(stage) + "-fail").c_str(),
                             "job plan manifest missing");
                    SendMessageW(hwnd, WM_CLOSE, 0, 0);
                    pumpFor(200);
                    flushJson();
                    return 1;
                }
                if (plan) {
                    planJson << ",\"job_dry_run_manifest\":\"" << toUtf8(jsonEscape(toWide(manifest)))
                             << "\",\"job_bound_seconds\":" << (align ? 720 : 1380) << "}";
                }
                g.witnessOk = false; // plan: witness consumed by the (planned) job
            } else {
                onGpuMonitored(align); // live: real owned monitored dispatch
                // accepted dispatch checked IMMEDIATELY — never a stale exit/active receipt
                check((std::string("mdr-live-stage") + std::to_string(stage) + "-dispatch-accepted")
                          .c_str(),
                      g.job.running(),
                      "running=" + std::to_string(g.job.running() ? 1 : 0) + " status=" +
                          toUtf8(jsonEscape(g.statusLeft)));
                if (!g.job.running()) {
                    failFast((std::string("mdr-live-stage") + std::to_string(stage) +
                              "-dispatch-refused-fail-fast")
                                 .c_str(),
                             toUtf8(g.statusLeft));
                    SendMessageW(hwnd, WM_CLOSE, 0, 0);
                    pumpFor(200);
                    flushJson();
                    return 1;
                }
                const auto deadline = std::chrono::steady_clock::now() +
                                      std::chrono::milliseconds(jobDeadlineMs);
                while (g.job.running() && std::chrono::steady_clock::now() < deadline) {
                    pumpFor(50);
                }
                if (g.job.running()) {
                    g.job.cancel();
                    pumpUntil([&] { return !g.job.running(); }, 30000);
                    failFast((std::string("mdr-live-stage") + std::to_string(stage) + "-timeout")
                                 .c_str(),
                             "job exceeded its bound; cancelled; aborting");
                    SendMessageW(hwnd, WM_CLOSE, 0, 0);
                    pumpFor(200);
                    flushJson();
                    return 1;
                }
                parseMonitorOutcome(g.activeMonitorRoot, g.lastMonitor, g.lastJobExitCode);
                const int jm = g.job.jobObjectMemberCount(); // -1 on query failure: fails closed
                const int rem = countRemainingArcmeshProcesses(); // supplemental only
                const bool cleanExit = !g.lastJobCancelled;       // owned clean exit, not cancelled
                if (align) {
                    std::size_t registered = 0, eligible = 0, omitted = 0;
                    std::wstring vErr;
                    const bool vok = validateAlignOutput(g.lastJobOutputDir, imagesDir, registered,
                                                         eligible, omitted, vErr);
                    // exactly the 12 manifest names, no supplied model
                    bool namesExact = vok && registered == 12 && eligible == 12 && omitted == 0;
                    if (namesExact) {
                        const arcmesh::ColmapModel m = arcmesh::loadColmapTextModel(g.lastJobOutputDir);
                        std::set<std::string> want;
                        for (const auto& f : rgbManifest) {
                            want.insert(f.first);
                        }
                        std::set<std::string> got;
                        for (const auto& [id, img] : m.images) {
                            got.insert(img.name);
                        }
                        namesExact = got == want;
                    }
                    const bool ok =
                        g.lastMonitor.ok && namesExact && cleanExit && jm == 0 && rem == 0;
                    check("mdr-live-stage0-align-12-names", ok,
                          "monitorOk=" + std::to_string(g.lastMonitor.ok ? 1 : 0) +
                              " registered=" + std::to_string(registered) +
                              " namesExact=" + std::to_string(namesExact ? 1 : 0) +
                              " cleanExit=" + std::to_string(cleanExit ? 1 : 0) +
                              " jobMembers=" + std::to_string(jm) + " globalRemaining=" +
                              std::to_string(rem));
                    if (!ok) {
                        failFast("mdr-live-stage0-fail-fast", toUtf8(vErr));
                        SendMessageW(hwnd, WM_CLOSE, 0, 0);
                        pumpFor(200);
                        flushJson();
                        return 1;
                    }
                } else {
                    const bool ok = g.lastMonitor.ok && g.proj.geometryHandoff.valid && cleanExit &&
                                    jm == 0 && rem == 0;
                    // artifacts must come from the real job, not pre-seeded
                    const bool artifacts =
                        std::filesystem::exists(stageReconRun / "mesh.ply", ec) &&
                        std::filesystem::exists(stageReconRun / "baseline.json", ec) &&
                        std::filesystem::exists(stageReconRun / "audit.json", ec);
                    check("mdr-live-stage1-recon-handoff", ok && artifacts,
                          "monitorOk=" + std::to_string(g.lastMonitor.ok ? 1 : 0) +
                              " handoff=" + std::to_string(g.proj.geometryHandoff.valid ? 1 : 0) +
                              " artifacts=" + std::to_string(artifacts ? 1 : 0) +
                              " cleanExit=" + std::to_string(cleanExit ? 1 : 0) +
                              " jobMembers=" + std::to_string(jm) + " globalRemaining=" +
                              std::to_string(rem) + " reason=" +
                              toUtf8(g.proj.geometryHandoff.invalidReason));
                    if (!ok || !artifacts) {
                        failFast("mdr-live-stage1-fail-fast", "handoff/artifacts failed");
                        SendMessageW(hwnd, WM_CLOSE, 0, 0);
                        pumpFor(200);
                        flushJson();
                        return 1;
                    }
                }
                // before the next stage: clean owned exit + TRUE zero remaining
                {
                    const int jm2 = g.job.jobObjectMemberCount();
                    const int rem2 = countRemainingArcmeshProcesses();
                    const bool noRemaining = !g.lastJobCancelled && jm2 == 0 && rem2 == 0;
                    check((std::string("mdr-live-stage") + std::to_string(stage) +
                           "-no-remaining-before-next")
                              .c_str(),
                          noRemaining,
                          "cleanExit=" + std::to_string(!g.lastJobCancelled ? 1 : 0) +
                              " jobMembers=" + std::to_string(jm2) +
                              " globalRemaining=" + std::to_string(rem2));
                    if (!noRemaining) {
                        failFast((std::string("mdr-live-stage") + std::to_string(stage) +
                                  "-remaining-fail-fast")
                                     .c_str(),
                                 "owned tree not drained to verified zero");
                        SendMessageW(hwnd, WM_CLOSE, 0, 0);
                        pumpFor(200);
                        flushJson();
                        return 1;
                    }
                }
                check((std::string("mdr-witness-consumed-stage") + std::to_string(stage)).c_str(),
                      !g.witnessOk, "witnessOkAfterJob=" + std::to_string(g.witnessOk ? 1 : 0));
            }
        } else {
            // ---- offline branch only: stub job with simulated artifacts ----
            g.monitorScriptOverride = jobStub;
            if (align) {
                g.proj.runDir = outDir / "runs" / "stage-align";
                std::filesystem::create_directories(g.proj.runDir, ec);
                const std::filesystem::path alignGpu = g.proj.runDir / "align-gpu";
                std::filesystem::create_directories(alignGpu, ec);
                for (const char* f : {"cameras.txt", "images.txt", "points3D.txt"}) {
                    std::filesystem::copy_file(devAlignModel / f, alignGpu / f,
                                               std::filesystem::copy_options::overwrite_existing, ec);
                }
                SetEnvironmentVariableW(L"ARCMESH_STUB_MODE", L"success");
                SetEnvironmentVariableW(L"ARCMESH_STUB_IMAGES", imagesDir.c_str());
                onGpuMonitored(true);
                pumpUntil([&] { return !g.job.running(); }, 60000);
                parseMonitorOutcome(g.activeMonitorRoot, g.lastMonitor, g.lastJobExitCode);
                check("mdr-stage0-align-job-published",
                      g.lastMonitor.ok && g.proj.modelDir.filename() == L"align-gpu",
                      "monitorOk=" + std::to_string(g.lastMonitor.ok ? 1 : 0));
                for (const char* f : {"cameras.txt", "images.txt", "points3D.txt"}) {
                    std::filesystem::copy_file(devAlignModel / f, g.proj.modelDir / f,
                                               std::filesystem::copy_options::overwrite_existing, ec);
                }
            } else {
                g.proj.runDir = outDir / "runs" / "stage-recon";
                std::filesystem::create_directories(g.proj.runDir, ec);
                stageReconRun = g.proj.runDir;
                const std::filesystem::path freezeDir = outDir / "runs" / "freeze-src";
                std::filesystem::create_directories(freezeDir, ec);
                const std::vector<std::wstring> frArgs = {
                    L"reconstruct", L"--model", g.proj.modelDir.wstring(), L"--images",
                    imagesDir.wstring(), L"--run", freezeDir.wstring(), L"--device", L"cpu",
                    L"--views", L"1,2", L"--planes", L"16", L"--geometry-only", L"--freeze",
                    (freezeDir / "baseline.json").wstring(), L"--budget-seconds", L"240", L"--json"};
                g.job.start(hwnd, cli, frArgs, outDir / "runs" / "freeze.log", L"freeze-src");
                pumpUntil([&] { return !g.job.running(); }, 200000);
                const bool frozen = std::filesystem::exists(freezeDir / "mesh.ply", ec) &&
                                    std::filesystem::exists(freezeDir / "baseline.json", ec);
                check("mdr-stage1-geometry-frozen", frozen,
                      "frozen=" + std::to_string(frozen ? 1 : 0));
                freezeMeshSha = sha256File(freezeDir / "mesh.ply");
                for (const char* f : {"mesh.ply", "baseline.json", "manifest.json", "model.json",
                                      "audit.json"}) {
                    std::filesystem::copy_file(freezeDir / f, stageReconRun / f,
                                               std::filesystem::copy_options::overwrite_existing, ec);
                }
                SetEnvironmentVariableW(L"ARCMESH_STUB_MODE", L"success");
                onGpuMonitored(false);
                pumpUntil([&] { return !g.job.running(); }, 60000);
                parseMonitorOutcome(g.activeMonitorRoot, g.lastMonitor, g.lastJobExitCode);
                check("mdr-stage1-recon-handoff-valid",
                      g.lastMonitor.ok && g.proj.geometryHandoff.valid,
                      "monitorOk=" + std::to_string(g.lastMonitor.ok ? 1 : 0) + " reason=" +
                          toUtf8(g.proj.geometryHandoff.invalidReason));
            }
            check((std::string("mdr-witness-consumed-stage") + std::to_string(stage)).c_str(),
                  !g.witnessOk, "witnessOkAfterJob=" + std::to_string(g.witnessOk ? 1 : 0));
            g.monitorScriptOverride = scriptArg;
        }
    }
    if (plan) {
        planJson << "]}";
        std::ofstream pf2(outDir / "plan.json", std::ios::trunc);
        pf2 << planJson.str();
    }

    // (e) synthetic witness negatives — OFFLINE branch only; never on the live path
    if (!live && !plan) {
        std::wstring det;
        g.witnessOk = true;
        g.witnessEpoch = nowEpoch() - 700.0;
        check("mdr-witness-expiry-fails", !witnessAdmitsJob(det), toUtf8(det));
        g.witnessOk = false;
        {
            const bool savedFlag = g.fixtureSeamAllowed;
            const auto savedOverride = g.monitorScriptOverride;
            g.fixtureSeamAllowed = false;
            g.monitorScriptOverride.clear();
            g.proj.runDir = outDir / "runs" / "gate-refusal";
            std::filesystem::create_directories(g.proj.runDir, ec);
            onGpuMonitored(false);
            check("mdr-no-witness-handler-refuses",
                  !g.job.running() && g.statusLeft.find(L"witness") != std::wstring::npos,
                  "status=" + toUtf8(jsonEscape(g.statusLeft)));
            g.fixtureSeamAllowed = savedFlag;
            g.monitorScriptOverride = savedOverride;
            g.proj.runDir = stageReconRun;
        }
        const auto runStubWitness = [&](const wchar_t* mode) -> bool {
            const std::filesystem::path r = g.monitorRunRoot / (L"neg-" + std::wstring(mode));
            std::filesystem::create_directories(r, ec);
            {
                std::ofstream lf(r / "launch.json", std::ios::trunc);
                lf << "{\"workload\":\"PatchMatch\",\"worker_sha256\":\"" << pf.workerSha
                   << "\",\"sampler_sha256\":\"" << pf.samplerSha
                   << "\",\"worker_timeout_seconds\":300}";
            }
            SetEnvironmentVariableW(L"ARCMESH_PRINTSTUB_MODE", mode);
            const auto wa = witnessArgv(r);
            g.job.start(hwnd, powershell, wa, r / "witness.log", L"neg-witness");
            pumpUntil([&] { return !g.job.running(); }, 60000);
            SetEnvironmentVariableW(L"ARCMESH_PRINTSTUB_MODE", L"");
            bool a = false, b = false;
            std::wstring d;
            // offline self-check: own Job Object accounting, global count not required
            return parseWitnessOutcome(r, g.lastJobExitCode, a, b, d, false);
        };
        check("mdr-witness-idle-lane-fault-fails", !runStubWitness(L"idle-fault"), "idle-fault");
        check("mdr-witness-timeout-fails", !runStubWitness(L"timeout"), "timeout");
        {
            const std::filesystem::path r = g.monitorRunRoot / "neg-identity";
            std::filesystem::create_directories(r, ec);
            {
                std::ofstream lf(r / "launch.json", std::ios::trunc);
                lf << "{\"workload\":\"PatchMatch\",\"worker_sha256\":\"" << pf.workerSha
                   << "\",\"sampler_sha256\":\"" << std::string(64, '0')
                   << "\",\"worker_timeout_seconds\":300}";
            }
            const auto wa = witnessArgv(r);
            g.job.start(hwnd, powershell, wa, r / "witness.log", L"neg-identity");
            pumpUntil([&] { return !g.job.running(); }, 60000);
            bool a = false, b = false;
            std::wstring d;
            check("mdr-witness-identity-mismatch-fails",
                  !parseWitnessOutcome(r, g.lastJobExitCode, a, b, d, false), toUtf8(d));
        }
        {
            // Offline self-check isolation: the deliberate dummy is a process BOUND TO
            // OUR OWN job object (never a global count), started from a dummy exe kept
            // under this out dir. A healthy receipt alone must NOT admit while our job
            // still has members (jobMembers==0 is the admission gate); after cancel the
            // owned tree must drain to an explicitly verified zero.
            const std::filesystem::path dummy = outDir / "runs" / "arcmesh.exe";
            std::filesystem::copy_file(L"C:/Windows/System32/ping.exe", dummy,
                                       std::filesystem::copy_options::overwrite_existing, ec);
            const std::filesystem::path r = g.monitorRunRoot / "neg-own-members";
            std::filesystem::create_directories(r, ec);
            const std::vector<std::wstring> darg = {
                L"-NoProfile", L"-NonInteractive", L"-Command",
                L"Start-Process -FilePath '" + dummy.wstring() + L"' -ArgumentList '-n 25 127.0.0.1'"};
            const bool dstart =
                g.job.start(hwnd, powershell, darg, r / "dummy.log", L"neg-own-members");
            pumpUntil([&] { return !g.job.running(); }, 30000); // launcher exit
            pumpFor(500);
            const int jmWhile = g.job.jobObjectMemberCount();
            bool a = false, b = false;
            std::wstring d;
            const std::filesystem::path good = g.monitorRunRoot / "witness-stage0";
            const bool parsed = parseWitnessOutcome(good, 0, a, b, d, false); // healthy receipt
            const bool blocked = parsed && jmWhile > 0; // own members alone block admission
            g.job.cancel();
            pumpUntil([&] { return !g.job.running(); }, 30000);
            bool drained = false;
            for (int i = 0; i < 100; ++i) {
                if (g.job.jobObjectMemberCount() == 0) {
                    drained = true;
                    break;
                }
                pumpFor(100);
            }
            const int jmAfter = g.job.jobObjectMemberCount();
            check("mdr-witness-zero-members-enforced",
                  dstart && blocked && drained && jmAfter == 0,
                  "started=" + std::to_string(dstart ? 1 : 0) + " jobMembersWhile=" +
                      std::to_string(jmWhile) + " blocked=" + std::to_string(blocked ? 1 : 0) +
                      " drained=" + std::to_string(drained ? 1 : 0) + " jobMembersAfter=" +
                      std::to_string(jmAfter) + " dummyUnderOut=" +
                      std::to_string(dummy.wstring().find(outDir.wstring()) == 0 ? 1 : 0));
        }
        {
            // Owned fixture: the launcher (powershell) exits while a bound
            // descendant (ping, automatically in the job) is still active. The
            // launcher exit makes running() false, but Job Object accounting must
            // still report the live descendant (incomplete, never a false zero);
            // cancel() must terminate the owned tree to an explicitly verified 0.
            const std::filesystem::path r = g.monitorRunRoot / "neg-owned-descendant";
            std::filesystem::create_directories(r, ec);
            const std::vector<std::wstring> darg = {
                L"-NoProfile", L"-NonInteractive", L"-Command",
                L"Start-Process -FilePath 'C:/Windows/System32/ping.exe' "
                   "-ArgumentList '-n 30 127.0.0.1'"};
            const bool dstart =
                g.job.start(hwnd, powershell, darg, r / "descendant.log", L"owned-descendant");
            pumpUntil([&] { return !g.job.running(); }, 30000); // launcher exit
            pumpFor(500);
            const int jmWhile = g.job.jobObjectMemberCount();
            const bool incomplete = dstart && !g.lastJobCancelled && jmWhile > 0;
            g.job.cancel(); // TerminateJobObject on the owned tree only
            pumpUntil([&] { return !g.job.running(); }, 30000);
            bool drained = false;
            for (int i = 0; i < 100; ++i) { // up to 10 s for the accounting to reach 0
                if (g.job.jobObjectMemberCount() == 0) {
                    drained = true;
                    break;
                }
                pumpFor(100);
            }
            const int jmAfter = g.job.jobObjectMemberCount();
            check("mdr-owned-descendant-incomplete-then-verified-zero",
                  incomplete && drained && jmAfter == 0,
                  "started=" + std::to_string(dstart ? 1 : 0) + " jmWhile=" +
                      std::to_string(jmWhile) + " drained=" + std::to_string(drained ? 1 : 0) +
                      " jmAfter=" + std::to_string(jmAfter));
        }
        g.monitorScriptOverride = scriptArg;
    }

    // (f) CPU adopt after the geometry stage — a MANDATORY successful bounded stage
    // on live/plan (never skipped, never unbounded). Live: real producer output.
    // Offline: simulated (copied) producer output. Verifies source mesh SHA
    // unchanged, adopt manifest with NO geometry stages, typed reopened GLB.
    if (!g.proj.geometryHandoff.valid) {
        if (realLive) {
            failFast("mdr-live-adopt-mandatory-fail-fast",
                     "no verified handoff after reconstruct; CPU adopt is mandatory on the "
                     "live path: " + toUtf8(g.proj.geometryHandoff.invalidReason));
            SendMessageW(hwnd, WM_CLOSE, 0, 0);
            pumpFor(200);
            flushJson();
            return 1;
        }
        if (plan) {
            check("mdr-plan-adopt-stage-mandatory", true,
                  "planned: mandatory bounded CPU adopt stage (1200 s internal budget / 1260 s "
                  "external owned-job timeout + owned cancel), source SHA-unchanged and "
                  "no-geometry-manifest enforced; no real producer in plan mode");
        } else {
            check("mdr-cpu-adopt-verified", false, "no valid handoff after stage 1");
        }
    } else {
        g.optTexelsPerUnit = 200.0;
        // live only: documented single explicit budget (1200 s internal; the external
        // owned-job hard timeout is 1260 s) propagated to the actual CLI invocation
        g.optAdoptBudgetSeconds = realLive ? kAdoptInternalBudgetSeconds : 0;
        onTexture(); // builds the adopt argv synchronously; flag consumed there
        g.optAdoptBudgetSeconds = 0;
        const bool astarted = g.job.running();
        check("mdr-adopt-started", astarted, toUtf8(g.statusLeft));
        if (realLive && !astarted) {
            failFast("mdr-live-adopt-dispatch-refused-fail-fast", toUtf8(g.statusLeft));
            SendMessageW(hwnd, WM_CLOSE, 0, 0);
            pumpFor(200);
            flushJson();
            return 1;
        }
        // bounded wait with owned cancellation on timeout (no unbounded pumpUntil).
        // The actual wait deadline comes from the SAME helper the plan evidence uses:
        // real live binds the external owned-job bound 1260000 ms (internal CLI budget
        // stays 1200 s); offline keeps the internal-test value; --inject-fail
        // adopt-timeout shortens it for the focused stub timeout test only.
        const long long adoptBudgetMs = adoptExternalDeadlineMs(realLive, injectFail, injectDeadlineMs);
        const auto adoptDeadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(adoptBudgetMs);
        while (g.job.running() && std::chrono::steady_clock::now() < adoptDeadline) {
            pumpFor(50);
        }
        bool adoptTimedOut = false;
        if (g.job.running()) {
            g.job.cancel();
            pumpUntil([&] { return !g.job.running(); }, 30000);
            adoptTimedOut = true;
        }
        if (realLive && adoptTimedOut) {
            failFast("mdr-live-adopt-timeout-fail-fast",
                     "CPU adopt exceeded its bound; owned tree cancelled; aborting");
            SendMessageW(hwnd, WM_CLOSE, 0, 0);
            pumpFor(200);
            flushJson();
            return 1;
        }
        const int ajm = g.job.jobObjectMemberCount(); // -1 on query failure: fails closed
        const bool cleanAdopt = !adoptTimedOut && !g.lastJobCancelled && ajm == 0;
        check("mdr-adopt-clean-owned-exit-zero", cleanAdopt,
              "timedOut=" + std::to_string(adoptTimedOut ? 1 : 0) + " cancelled=" +
                  std::to_string(g.lastJobCancelled ? 1 : 0) + " jobMembers=" +
                  std::to_string(ajm));
        if (realLive && !cleanAdopt) {
            failFast("mdr-live-adopt-unclean-fail-fast", "adopt did not end clean with zero members");
            SendMessageW(hwnd, WM_CLOSE, 0, 0);
            pumpFor(200);
            flushJson();
            return 1;
        }
        const std::filesystem::path adopt1 = g.lastCompletedAdoptDest;
        const std::string adoptMesh = !adopt1.empty() ? sha256File(adopt1 / "mesh.ply") : "";
        std::wstring why;
        const bool pubOk =
            !adopt1.empty() && verifyAdoptPublication(adopt1, g.proj.geometryHandoff, why);
        ProjectState re;
        re.runDir = adopt1;
        const bool mok = !adopt1.empty() && readManifest(adopt1, re);
        readExportFacts(adopt1, re);
        const bool meshPinned = live || plan
                                    ? adoptMesh == g.proj.geometryHandoff.meshSha256
                                    : adoptMesh == freezeMeshSha &&
                                          adoptMesh == g.proj.geometryHandoff.meshSha256;
        // producer source must be byte-unchanged by the adopt (read-only source)
        const std::string srcMeshSha =
            sha256File(g.proj.geometryHandoff.sourceRun / "mesh.ply");
        check("mdr-adopt-source-mesh-unchanged", srcMeshSha == g.proj.geometryHandoff.meshSha256,
              "srcSha=" + srcMeshSha.substr(0, 12) + " pinned=" +
                  g.proj.geometryHandoff.meshSha256.substr(0, 12));
        // the adopt manifest must contain NO geometry stages (depth-*/refine-*/
        // consistency/fuse/extract) and a succeeded adopt-geometry stage
        bool noGeom = mok;
        bool adoptStageOk = false;
        for (const auto& st : re.stages) {
            const std::wstring& n = st.name;
            if (n == L"consistency" || n == L"fuse" || n == L"extract" ||
                (n.size() > 6 && n.compare(0, 6, L"depth-") == 0) ||
                (n.size() > 7 && n.compare(0, 7, L"refine-") == 0)) {
                noGeom = false;
            }
            if (n == L"adopt-geometry" && st.status == L"succeeded") {
                adoptStageOk = true;
            }
        }
        check("mdr-adopt-manifest-no-geometry-stages", noGeom && adoptStageOk,
              "manifestOk=" + std::to_string(mok ? 1 : 0) + " stages=" +
                  std::to_string(re.stages.size()) + " noGeom=" + std::to_string(noGeom ? 1 : 0) +
                  " adoptStageOk=" + std::to_string(adoptStageOk ? 1 : 0));
        check("mdr-cpu-adopt-verified",
              pubOk && mok && re.exportState.hasVerified &&
                  re.exportState.glbOnDiskMatchesVerified && meshPinned &&
                  g.proj.exportRunDir == adopt1 && cleanAdopt &&
                  srcMeshSha == g.proj.geometryHandoff.meshSha256 && noGeom && adoptStageOk,
              "meshSha=" + adoptMesh.substr(0, 12) + " producerSha=" +
                  g.proj.geometryHandoff.meshSha256.substr(0, 12) + " verified=" +
                  std::to_string(re.exportState.hasVerified ? 1 : 0) + " glbMatch=" +
                  std::to_string(re.exportState.glbOnDiskMatchesVerified ? 1 : 0) + " why=" +
                  toUtf8(why));
    }

    capturePng(outDir / "shots" / "monitored-dev-run.png");
    SendMessageW(hwnd, WM_CLOSE, 0, 0);
    pumpFor(200);
    flushJson();
    return (passed == static_cast<int>(checks.size()) && !aborted) ? 0 : 1;
}

} // namespace wb

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR cmdLine, int showCmd)
{
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    std::vector<std::wstring> args;
    if (argv) {
        for (int i = 1; i < argc; ++i) {
            args.emplace_back(argv[i]);
        }
    }
    if (argv) {
        LocalFree(argv);
    }

    // Stub-CLI dispatch (photos test fixtures only): when the stub-mode env var
    // is set, this binary acts as a faithful `arcmesh photos`/`reconstruct`
    // CLI for the workbench's own JobRunner. Production launches never set the
    // variable, and a bare `photos` first argument otherwise opens the GUI.
    if (!args.empty() && (args[0] == L"photos" || args[0] == L"reconstruct")) {
        wchar_t stubMode[128];
        if (GetEnvironmentVariableW(L"ARCMESH_WB_PHOTOS_STUB_MODE", stubMode, 128) > 0) {
            return wb::fixturePhotosCli(args);
        }
    }

    std::filesystem::path outDir, cli, fixture, mesh, imagesDir, modelDir, runDirArg;
    bool selfTest = false, demo = false, noActivate = false, renderTest = false,
         exportTest = false, watertightTest = false, readinessTest = false, reopenDump = false,
         probeOnly = false, probeFixtureTest = false, monitorTest = false, seamTest = false,
         defaultMonitorTest = false, gpuMonitored = false, fullchainTest = false, devRun = false,
         live = false, planOnly = false, photosTest = false, photosRealTest = false,
         glbTextureTest = false, expectSuccess = false;
    std::filesystem::path pinsArg, jobStubArg;
    std::filesystem::path controlArg, controlModelArg, refusedArg;
    std::filesystem::path fixturesArg, oldCliArg, exportFixtureArg;
    std::filesystem::path witnessReplayRoot;
    int witnessReplayExit = 0;
    bool witnessReplaySet = false, expectFail = false;
    std::wstring injectFail;
    long long injectDeadlineMs = 0;
    long long leaseHoldMs = -1;
    std::wstring monMode, monOut;
    std::filesystem::path monitorScriptArg;
    double texelsArg = 0.0;
    bool texelsSeen = false, texelsBad = false;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (args[i] == L"--self-test") {
            selfTest = true;
        } else if (args[i] == L"--render-test") {
            renderTest = true;
        } else if (args[i] == L"--export-test") {
            exportTest = true;
        } else if (args[i] == L"--watertight-test") {
            watertightTest = true;
        } else if (args[i] == L"--readiness-test") {
            readinessTest = true;
        } else if (i + 1 < args.size() && args[i] == L"--fixtures") {
            fixturesArg = args[++i];
        } else if (i + 1 < args.size() && args[i] == L"--old-cli") {
            oldCliArg = args[++i];
        } else if (i + 1 < args.size() && args[i] == L"--export-fixture") {
            exportFixtureArg = args[++i];
        } else if (i + 1 < args.size() && args[i] == L"--control") {
            controlArg = args[++i];
        } else if (i + 1 < args.size() && args[i] == L"--control-model") {
            controlModelArg = args[++i];
        } else if (i + 1 < args.size() && args[i] == L"--refused") {
            refusedArg = args[++i];
        } else if (args[i] == L"--photos-test") {
            photosTest = true;
        } else if (args[i] == L"--photos-real-test") {
            photosRealTest = true;
        } else if (args[i] == L"--glb-texture-test") {
            glbTextureTest = true;
        } else if (args[i] == L"--expect-success") {
            expectSuccess = true;
        } else if (i + 1 < args.size() && args[i] == L"--glb") {
            mesh = args[++i]; // authoritative model.glb path for --glb-texture-test
        } else if (args[i] == L"--fullchain-test") {
            fullchainTest = true;
        } else if (args[i] == L"--monitored-dev-run") {
            devRun = true;
        } else if (args[i] == L"--live") {
            live = true;
        } else if (args[i] == L"--plan-only") {
            planOnly = true;
        } else if (i + 1 < args.size() && args[i] == L"--inject-fail") {
            injectFail = args[++i];
        } else if (i + 1 < args.size() && args[i] == L"--inject-deadline-ms") {
            injectDeadlineMs = _wtoi64(args[++i].c_str());
        } else if (i + 1 < args.size() && args[i] == L"--pins") {
            pinsArg = args[++i];
        } else if (i + 1 < args.size() && args[i] == L"--job-stub") {
            jobStubArg = args[++i];
        } else if (i + 1 < args.size() && args[i] == L"--lease-hold") {
            leaseHoldMs = _wtoi64(args[++i].c_str());
        } else if (i + 1 < args.size() && args[i] == L"--witness-replay") {
            witnessReplayRoot = args[++i];
            witnessReplaySet = true;
        } else if (i + 1 < args.size() && args[i] == L"--launcher-exit") {
            witnessReplayExit = _wtoi(args[++i].c_str());
        } else if (args[i] == L"--expect-fail") {
            expectFail = true;
        } else if (args[i] == L"--reopen-dump") {
            reopenDump = true;
        } else if (args[i] == L"--probe-only") {
            probeOnly = true;
        } else if (args[i] == L"--probe-fixture-test") {
            probeFixtureTest = true;
        } else if (args[i] == L"--monitor-test") {
            monitorTest = true;
        } else if (args[i] == L"--monitor-default-test") {
            defaultMonitorTest = true;
        } else if (args[i] == L"--monitor-seam-test") {
            seamTest = true;
        } else if (args[i] == L"--gpu-monitored") {
            gpuMonitored = true;
        } else if (i + 1 < args.size() && args[i] == L"--monitor-script") {
            monitorScriptArg = args[++i];
        } else if (args[i].rfind(L"--fixture-monitor=", 0) == 0) {
            monMode = args[i].substr(18);
        } else if (args[i].rfind(L"--fixture-monitor-out=", 0) == 0) {
            monOut = args[i].substr(22);
        } else if (args[i] == L"--fixture-stream" || args[i] == L"--fixture-stall" ||
                   args[i] == L"--fixture-inherit" || args[i] == L"--fixture-lease") {
            return wb::fixtureMain(args[i]); // synthetic bounded child fixture
        } else if (args[i] == L"--demo") {
            demo = true;
        } else if (args[i] == L"--no-activate") {
            noActivate = true;
        } else if (i + 1 < args.size() && args[i] == L"--out") {
            outDir = args[++i];
        } else if (i + 1 < args.size() && args[i] == L"--cli") {
            cli = args[++i];
        } else if (i + 1 < args.size() && args[i] == L"--fixture") {
            fixture = args[++i];
        } else if (i + 1 < args.size() && args[i] == L"--mesh") {
            mesh = args[++i];
        } else if (i + 1 < args.size() && args[i] == L"--images") {
            imagesDir = args[++i];
        } else if (i + 1 < args.size() && args[i] == L"--model") {
            modelDir = args[++i];
        } else if (i + 1 < args.size() && args[i] == L"--run") {
            runDirArg = args[++i];
        } else if (i + 1 < args.size() && args[i] == L"--texels-per-unit") {
            // Bounded opt-in atlas density for CPU adopt handoffs: must be a
            // finite positive number; anything else refuses before any write.
            const std::wstring v = args[++i];
            wchar_t* end = nullptr;
            const double d = wcstod(v.c_str(), &end);
            if (end == v.c_str() || *end != L'\0' || !std::isfinite(d) || d <= 0.0) {
                texelsBad = true;
            } else {
                texelsArg = d;
                texelsSeen = true;
            }
        }
    }
    if (texelsBad) {
        fwprintf(stderr,
                 L"--texels-per-unit must be a finite positive number; refused before any write\n");
        return 2;
    }
    if (texelsSeen) {
        wb::g.optTexelsPerUnit = texelsArg;
    }
    if (leaseHoldMs >= 0) {
        // --out is the probe's JSON output file path here.
        return wb::runLeaseHold(leaseHoldMs,
                                outDir.empty() ? L"D:/ARCMesh-w4-workbench/lease-probe.json" : outDir);
    }
    if (witnessReplaySet) {
        // read-only replay of an existing witness receipt through the production parser
        return wb::runWitnessReplay(witnessReplayRoot, witnessReplayExit, !expectFail, outDir);
    }
    if (devRun) {
        return wb::runMonitoredDevRun(outDir, cli, imagesDir, modelDir, live, planOnly, injectFail,
                                      injectDeadlineMs, pinsArg, monitorScriptArg, jobStubArg);
    }
    if (reopenDump) {
        return wb::runReopenDump(runDirArg,
                                 outDir.empty() ? L"D:/ARCMesh-w4-workbench/reopen-dump.json"
                                                : outDir);
    }
    if (probeFixtureTest) {
        return wb::runProbeFixtureTest(
            outDir.empty() ? L"D:/ARCMesh-w4-workbench/probe-fixture-test" : outDir, cli);
    }
    if (!monMode.empty()) {
        return wb::fixtureMonitor(monMode, monOut);
    }
    if (monitorTest) {
        return wb::runMonitorTest(outDir.empty() ? L"D:/ARCMesh-w4-workbench/monitor-test" : outDir,
                                  cli, modelDir, imagesDir);
    }
    if (seamTest) {
        return wb::runSeamTest(outDir.empty() ? L"D:/ARCMesh-w4-workbench/seam-test" : outDir, cli,
                               monitorScriptArg, modelDir, imagesDir);
    }
    if (defaultMonitorTest) {
        if (outDir.empty() || cli.empty()) {
            fwprintf(stderr, L"--monitor-default-test requires --out <fresh dir> --cli <worker>\n");
            return 2;
        }
        return wb::runMonitorDefaultTest(outDir, cli);
    }
    if (glbTextureTest) {
        return wb::runGlbTextureTest(mesh, outDir);
    }
    if (photosRealTest) {
        return wb::runPhotosTest(outDir, cli, true, expectSuccess, imagesDir);
    }
    if (photosTest) {
        return wb::runPhotosTest(outDir, cli, false);
    }
    if (probeOnly) {
        wb::ensureCliRuntimeOnPath();
        wb::g.cliExe = wb::findCli(cli);
        const double ms = wb::probeCliCapabilities();
        std::ostringstream j;
        j << "{\"probe_ms\":" << ms << ",\"cliProbed\":" << (wb::g.cliProbed ? "true" : "false")
          << ",\"exitCode\":" << wb::g.lastProbeExitCode
          << ",\"outputBytes\":" << wb::g.lastProbeOutputBytes
          << ",\"output\":\"" << wb::toUtf8(wb::jsonEscape(wb::g.lastProbeOutput)) << "\""
          << ",\"cliUsable\":" << (wb::g.cliUsable ? "true" : "false")
          << ",\"exportPolicy\":" << (wb::g.cliHasExportPolicy ? "true" : "false")
          << ",\"geometryOnly\":" << (wb::g.cliHasGeometryOnly ? "true" : "false")
          << ",\"device\":" << (wb::g.cliHasDevice ? "true" : "false")
          << ",\"photos\":" << (wb::g.cliHasPhotos ? "true" : "false")
          << ",\"photosProbeOutput\":\""
          << wb::toUtf8(wb::jsonEscape(wb::g.lastPhotosProbeOutput)) << "\""
          << ",\"texelsPerUnit\":" << wb::g.optTexelsPerUnit << "}";
        std::ofstream out(outDir.empty() ? L"D:/ARCMesh-w4-workbench/probe.json" : outDir,
                          std::ios::trunc);
        out << j.str();
        return wb::g.cliUsable ? 0 : 1;
    }

    if (selfTest) {
        return wb::runSelfTest(outDir.empty() ? L"D:/ARCMesh-w4-workbench/selftest" : outDir,
                               cli, fixture, mesh);
    }
    if (renderTest) {
        return wb::runRenderTest(outDir.empty() ? L"D:/ARCMesh-w4-workbench/rendertest" : outDir,
                                 mesh, modelDir);
    }
    if (exportTest) {
        return wb::runExportTest(outDir.empty() ? L"D:/ARCMesh-w4-workbench/exporttest" : outDir,
                                 cli, modelDir, imagesDir);
    }
    if (watertightTest) {
        if (outDir.empty() || cli.empty() || modelDir.empty() || imagesDir.empty() ||
            controlArg.empty() || controlModelArg.empty() || refusedArg.empty() ||
            monitorScriptArg.empty()) {
            fwprintf(stderr,
                     L"--watertight-test requires --out --cli --model --images --control "
                     L"--control-model --refused --monitor-script\n");
            return 2;
        }
        return wb::runWatertightTest(outDir, cli, modelDir, imagesDir, controlArg, controlModelArg,
                                     refusedArg, monitorScriptArg);
    }
    if (readinessTest) {
        if (outDir.empty() || cli.empty() || imagesDir.empty() || fixturesArg.empty() ||
            oldCliArg.empty() || exportFixtureArg.empty()) {
            fwprintf(stderr,
                     L"--readiness-test requires --out --cli --images --fixtures --old-cli "
                     L"--export-fixture\n");
            return 2;
        }
        return wb::runReadinessTest(outDir, cli, imagesDir, fixturesArg, oldCliArg,
                                    exportFixtureArg);
    }
    if (fullchainTest) {
        // No default root: runFullchainTest requires an explicit fresh --out.
        return wb::runFullchainTest(outDir, cli, imagesDir);
    }

    wb::g.cliExe = wb::findCli(cli);
    wb::probeCliCapabilities();
    wb::g.gpuMonitoredEnabled = gpuMonitored;
    if (!monitorScriptArg.empty()) {
        // Production monitor script path — NOT a fixture override: outside the
        // internal test modes this never enters fixture simulation.
        wb::g.monitorScript = monitorScriptArg;
    }
    // Development/demo monitored roots: an explicit --out is accepted only when
    // fresh (no pre-existing runs/ or monitor-runs/ inside); otherwise refuse
    // before any write. Test modes set their own roots earlier and never reach here.
    if (!outDir.empty()) {
        std::error_code ec;
        const std::filesystem::path runsRoot = outDir / "runs";
        const std::filesystem::path monRoot = outDir / "monitor-runs";
        if (std::filesystem::exists(runsRoot, ec) || std::filesystem::exists(monRoot, ec)) {
            fwprintf(stderr,
                     L"--out refused: it already contains runs/ or monitor-runs/ (fresh explicit root required)\n");
            return 3;
        }
        wb::g.defaultRunRoot = runsRoot;
        wb::g.monitorRunRoot = monRoot;
    }
    HWND hwnd = wb::createMainWindow(demo && noActivate);
    if (!hwnd) {
        return 1;
    }
    if (demo) {
        if (!fixture.empty()) {
            wb::g.proj.imagesDir = fixture / "images";
            wb::g.proj.modelDir = fixture / "model";
            wb::g.proj.projectName = fixture.filename().wstring();
            wb::g.proj.photoCount = wb::countPhotos(wb::g.proj.imagesDir, wb::g.proj.photoError);
        }
        if (!imagesDir.empty()) {
            wb::g.proj.imagesDir = imagesDir;
            wb::g.proj.projectName = imagesDir.filename().wstring();
            wb::g.proj.photoCount = wb::countPhotos(imagesDir, wb::g.proj.photoError);
        }
        if (!modelDir.empty()) {
            wb::g.proj.modelDir = modelDir;
        }
        if (!mesh.empty() && std::filesystem::exists(mesh)) {
            std::wstring err;
            wb::g.viewport.loadMesh(mesh, err);
        }
        if (!wb::g.proj.modelDir.empty()) {
            std::wstring err;
            wb::g.viewport.loadCameras(wb::g.proj.modelDir, err);
            try {
                const arcmesh::ColmapModel model =
                    arcmesh::loadColmapTextModel(wb::g.proj.modelDir);
                wb::g.proj.cameraCount = model.images.size();
            } catch (...) {
            }
        }
        wb::reloadProjectViews();
        wb::layout(); // recompute button enabled states now that inputs are set
        InvalidateRect(wb::g.hwnd, nullptr, FALSE);
    }
    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return static_cast<int>(msg.wParam);
}
