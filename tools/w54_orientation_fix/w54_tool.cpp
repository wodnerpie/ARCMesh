// W54 orientation-fix tool (evaluation only).
// Usage: w54_tool <in.ply> <out.ply> <report.json>
// Reads a binary_little_endian PLY, solves the directed-edge parity system
// per edge-connected patch (see w54_orient.hpp), and on success writes the
// output PLY as a byte copy of the input (header and vertex block verbatim)
// with only the two last indices swapped for flipped faces. On any
// fail-closed diagnostic it writes the report JSON, creates NO output PLY,
// and exits 3. Exit 2 = usage/IO/PLY-format error (report still written
// when a report path is available). Exit 0 = success.
#include "w54_orient.hpp"

#include <windows.h>
#include <psapi.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string fmtDouble(double v)
{
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string jsonEscape(const std::string& s)
{
    std::string out;
    for (char c : s) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out += c;
            }
        }
    }
    return out;
}

long long peakWorkingSetBytes()
{
    PROCESS_MEMORY_COUNTERS_EX pm{};
    pm.cb = sizeof(pm);
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pm), sizeof(pm)))
        return static_cast<long long>(pm.PeakWorkingSetSize);
    return -1;
}

struct PlyInfo {
    std::vector<std::uint8_t> bytes;
    std::size_t headerBytes = 0;
    std::size_t vertexOffset = 0;
    std::size_t vertexStride = 0;
    std::size_t faceOffset = 0;
    std::size_t faceStride = 0; // 1 + 12 for uchar count
    long long vertexCount = 0;
    long long faceCount = 0;
    int posOffset = -1; // byte offset of x within a vertex record (float)
    int nrmOffset = -1; // byte offset of nx, or -1
    bool hasNormalsFlag = false;
    w54::InputMesh mesh;
    std::string error;
};

int scalarSize(const std::string& t)
{
    if (t == "char" || t == "int8" || t == "uchar" || t == "uint8") return 1;
    if (t == "short" || t == "int16" || t == "ushort" || t == "uint16") return 2;
    if (t == "int" || t == "int32" || t == "uint" || t == "uint32" || t == "float" || t == "float32") return 4;
    if (t == "double" || t == "float64" || t == "longlong" || t == "int64" || t == "ulonglong" || t == "uint64") return 8;
    return -1;
}

bool parsePly(const std::string& path, PlyInfo& info)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) { info.error = "cannot open input PLY"; return false; }
    in.seekg(0, std::ios::end);
    const std::streampos endPos = in.tellg();
    if (endPos <= 0) { info.error = "empty input PLY"; return false; }
    info.bytes.resize(static_cast<std::size_t>(endPos));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(info.bytes.data()), endPos)) { info.error = "cannot read input PLY"; return false; }

    const std::string all(reinterpret_cast<const char*>(info.bytes.data()),
                          reinterpret_cast<const char*>(info.bytes.data() + info.bytes.size()));
    const std::size_t eh = all.find("end_header");
    if (eh == std::string::npos) { info.error = "PLY end_header not found"; return false; }
    std::size_t dataOff = eh + std::string("end_header").size();
    if (dataOff < all.size() && all[dataOff] == '\r') ++dataOff;
    if (dataOff < all.size() && all[dataOff] == '\n') ++dataOff;
    info.headerBytes = dataOff;
    const std::string header = all.substr(0, eh);

    bool binaryLE = false;
    int section = 0; // 1 vertex, 2 face
    std::size_t vOff = 0, fOff = 0;
    std::map<std::string, int> floatOffsets; // name -> offset for float32 props
    int faceCountSize = 1;
    std::istringstream hs(header);
    std::string line;
    while (std::getline(hs, line)) {
        std::istringstream ls(line);
        std::string tok;
        if (!(ls >> tok)) continue;
        if (tok == "format") {
            std::string fmt, ver;
            ls >> fmt >> ver;
            binaryLE = (fmt == "binary_little_endian");
            if (!binaryLE) { info.error = "only binary_little_endian PLY supported"; return false; }
        } else if (tok == "element") {
            std::string name; long long n = 0;
            ls >> name >> n;
            if (name == "vertex") { section = 1; info.vertexCount = n; }
            else if (name == "face") { section = 2; info.faceCount = n; }
            else section = 0;
        } else if (tok == "property" && section == 1) {
            std::string type, name;
            ls >> type >> name;
            const int sz = scalarSize(type);
            if (sz < 0) { info.error = "unsupported vertex property type " + type; return false; }
            if (type == "float" || type == "float32") floatOffsets[name] = static_cast<int>(vOff);
            vOff += static_cast<std::size_t>(sz);
        } else if (tok == "property" && section == 2) {
            std::string kind; ls >> kind;
            if (kind == "list") {
                std::string ct, it, name;
                ls >> ct >> it >> name;
                faceCountSize = scalarSize(ct);
                const int isz = scalarSize(it);
                if (faceCountSize < 0 || isz != 4) { info.error = "unsupported face list types"; return false; }
                fOff += static_cast<std::size_t>(faceCountSize + 3 * isz);
            } else {
                const int sz = scalarSize(kind);
                if (sz < 0) { info.error = "unsupported face property"; return false; }
                fOff += static_cast<std::size_t>(sz);
            }
        }
    }
    if (info.vertexCount < 0 || info.faceCount < 0) { info.error = "bad element counts"; return false; }
    info.vertexStride = vOff;
    info.faceStride = fOff;
    info.vertexOffset = info.headerBytes;
    info.faceOffset = info.headerBytes + static_cast<std::size_t>(info.vertexCount) * vOff;
    const std::size_t expected = info.faceOffset + static_cast<std::size_t>(info.faceCount) * fOff;
    if (expected != info.bytes.size()) {
        info.error = "PLY size mismatch expected=" + std::to_string(expected) +
                     " actual=" + std::to_string(info.bytes.size());
        return false;
    }
    auto findOff = [&](const char* n) -> int {
        auto it = floatOffsets.find(n);
        return it == floatOffsets.end() ? -1 : it->second;
    };
    const int xo = findOff("x"), yo = findOff("y"), zo = findOff("z");
    if (xo < 0 || yo < 0 || zo < 0) { info.error = "PLY vertex x/y/z float properties missing"; return false; }
    const int nxo = findOff("nx"), nyo = findOff("ny"), nzo = findOff("nz");
    info.hasNormalsFlag = (nxo >= 0 && nyo >= 0 && nzo >= 0);
    info.posOffset = xo;
    info.nrmOffset = nxo;

    auto readF = [&](std::size_t off) {
        float v = 0;
        std::memcpy(&v, info.bytes.data() + off, sizeof(v));
        return v;
    };
    info.mesh.pos.resize(static_cast<std::size_t>(info.vertexCount));
    if (info.hasNormalsFlag) info.mesh.nrm.resize(static_cast<std::size_t>(info.vertexCount));
    info.mesh.hasNormals = info.hasNormalsFlag;
    for (long long i = 0; i < info.vertexCount; ++i) {
        const std::size_t base = info.vertexOffset + static_cast<std::size_t>(i) * info.vertexStride;
        info.mesh.pos[static_cast<std::size_t>(i)] = {readF(base + static_cast<std::size_t>(xo)),
                                                      readF(base + static_cast<std::size_t>(yo)),
                                                      readF(base + static_cast<std::size_t>(zo))};
        if (info.hasNormalsFlag) {
            info.mesh.nrm[static_cast<std::size_t>(i)] = {readF(base + static_cast<std::size_t>(nxo)),
                                                          readF(base + static_cast<std::size_t>(nyo)),
                                                          readF(base + static_cast<std::size_t>(nzo))};
        }
    }
    info.mesh.tris.resize(static_cast<std::size_t>(info.faceCount));
    for (long long i = 0; i < info.faceCount; ++i) {
        const std::size_t base = info.faceOffset + static_cast<std::size_t>(i) * info.faceStride;
        std::uint32_t cnt = 0;
        if (faceCountSize == 1) cnt = info.bytes[base];
        else if (faceCountSize == 4) { std::memcpy(&cnt, info.bytes.data() + base, 4); }
        else { info.error = "unsupported face count size"; return false; }
        if (cnt != 3) { info.error = "non-triangle face in input"; return false; }
        std::array<std::uint32_t, 3> t{};
        std::memcpy(t.data(), info.bytes.data() + base + static_cast<std::size_t>(faceCountSize), 12);
        info.mesh.tris[static_cast<std::size_t>(i)] = t;
    }
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    const auto t0 = std::chrono::steady_clock::now();
    if (argc != 4) {
        std::cerr << "usage: w54_tool <in.ply> <out.ply> <report.json>\n";
        return 2;
    }
    const std::string inPath = argv[1], outPath = argv[2], reportPath = argv[3];

    PlyInfo info;
    std::string code, message;
    int exitCode = 2;
    w54::SolveResult result;
    bool solved = false;

    if (!parsePly(inPath, info)) {
        code = "W54_IO_ERROR";
        message = info.error;
    } else {
        const auto ts = std::chrono::steady_clock::now();
        result = w54::solveOrientation(info.mesh);
        const auto te = std::chrono::steady_clock::now();
        const double solveMs = std::chrono::duration<double, std::milli>(te - ts).count();
        code = result.code;
        message = result.message;
        if (result.ok) {
            solved = true;
            exitCode = 0;
            // Byte-copy output: swap indices 1<->2 for flipped faces only.
            std::vector<std::uint8_t> out = info.bytes;
            const std::size_t itemOff = (info.faceStride >= 13) ? (info.faceStride - 12) : 1;
            for (long long f = 0; f < info.faceCount; ++f) {
                if (!result.flip[static_cast<std::size_t>(f)]) continue;
                const std::size_t base = info.faceOffset + static_cast<std::size_t>(f) * info.faceStride + itemOff;
                std::uint32_t a = 0, b = 0;
                std::memcpy(&a, out.data() + base + 4, 4);
                std::memcpy(&b, out.data() + base + 8, 4);
                std::memcpy(out.data() + base + 4, &b, 4);
                std::memcpy(out.data() + base + 8, &a, 4);
            }
            std::ofstream os(outPath, std::ios::binary);
            if (!os) {
                code = "W54_IO_ERROR";
                message = "cannot write output PLY";
                exitCode = 2;
                solved = false;
            } else {
                os.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
                os.close();
                if (!os) {
                    code = "W54_IO_ERROR";
                    message = "failed writing output PLY";
                    exitCode = 2;
                    solved = false;
                }
            }
        } else {
            exitCode = 3; // fail closed: no output PLY created
        }
        // stash solve time in a thread_local-ish way via static for report below
        static double gSolveMs = 0.0;
        gSolveMs = solveMs;
        (void)gSolveMs;
        // Report is built below using a captured value through result diag + timing recompute:
        // (solveMs is in scope here but report building is after; store in a file-scope via lambda capture workaround)
        // We instead build the report inside this branch.
        const auto tEnd = std::chrono::steady_clock::now();
        const double totalMs = std::chrono::duration<double, std::milli>(tEnd - t0).count();
        const long long peak = peakWorkingSetBytes();
        std::ostringstream js;
        js << "{\n";
        js << "  \"status\": \"" << (result.ok ? "OK" : "FAIL_CLOSED") << "\",\n";
        js << "  \"code\": \"" << jsonEscape(code) << "\",\n";
        js << "  \"message\": \"" << jsonEscape(message) << "\",\n";
        js << "  \"input\": \"" << jsonEscape(inPath) << "\",\n";
        js << "  \"output\": \"" << (result.ok ? jsonEscape(outPath) : std::string("null")) << "\",\n";
        js << "  \"vertices\": " << info.vertexCount << ",\n";
        js << "  \"faces\": " << info.faceCount << ",\n";
        js << "  \"solvems\": " << fmtDouble(solveMs) << ",\n";
        js << "  \"totalms\": " << fmtDouble(totalMs) << ",\n";
        js << "  \"peakWorkingSetBytes\": " << peak << ",\n";
        js << "  \"extraBytesEstimate\": " << result.diag.extraBytesEstimate << ",\n";
        js << "  \"patches\": " << result.diag.patchList.size() << ",\n";
        js << "  \"boundaryEdges\": " << result.diag.boundaryEdges << ",\n";
        js << "  \"interiorEdges\": " << result.diag.interiorEdges << ",\n";
        js << "  \"initiallyMisoriented\": " << result.diag.initiallyMisoriented << ",\n";
        js << "  \"flippedFaces\": " << result.diag.flippedFaces << ",\n";
        js << "  \"storedDisagreeFaces\": " << result.diag.storedDisagreeFaces << ",\n";
        js << "  \"degenerateFaces\": " << result.diag.degenerateFaces << ",\n";
        js << "  \"sharpFoldEdgesGt90\": " << result.diag.sharpFoldEdgesGt90 << ",\n";
        js << "  \"totalArea\": " << fmtDouble(result.diag.totalArea) << ",\n";
        js << "  \"patchList\": [";
        for (std::size_t i = 0; i < result.diag.patchList.size(); ++i) {
            const auto& p = result.diag.patchList[i];
            if (i) js << ",";
            js << "\n    {\"faces\": " << p.faces
               << ", \"interiorEdges\": " << p.interiorEdges
               << ", \"boundaryEdges\": " << p.boundaryEdges
               << ", \"initiallyMisoriented\": " << p.initiallyMisoriented
               << ", \"flippedFaces\": " << p.flippedFaces
               << ", \"evidencePosFaces\": " << p.evidencePosFaces
               << ", \"evidenceNegFaces\": " << p.evidenceNegFaces
               << ", \"evidenceZeroFaces\": " << p.evidenceZeroFaces
               << ", \"unsupportedFaces\": " << p.unsupportedFaces
               << ", \"storedDisagreeFaces\": " << p.storedDisagreeFaces
               << ", \"degenerateFaces\": " << p.degenerateFaces
               << ", \"evidenceBefore\": " << fmtDouble(p.evidenceBefore)
               << ", \"evidenceAfter\": " << fmtDouble(p.evidenceAfter)
               << ", \"evidenceMargin\": " << fmtDouble(p.evidenceMargin)
               << ", \"area\": " << fmtDouble(p.area) << "}";
        }
        js << (result.diag.patchList.empty() ? "]\n" : "\n  ]\n");
        js << "}\n";
        std::ofstream rs(reportPath);
        if (rs) rs << js.str();
        std::cout << "STATUS=" << (result.ok ? "OK" : "FAIL_CLOSED") << " code=" << code
                  << " faces=" << info.faceCount << " patches=" << result.diag.patchList.size()
                  << " initiallyMisoriented=" << result.diag.initiallyMisoriented
                  << " flippedFaces=" << result.diag.flippedFaces
                  << " storedDisagreeFaces=" << result.diag.storedDisagreeFaces
                  << " degenerateFaces=" << result.diag.degenerateFaces
                  << " sharpFoldEdgesGt90=" << result.diag.sharpFoldEdgesGt90
                  << " solveMs=" << fmtDouble(solveMs) << " peakWorkingSetBytes=" << peak
                  << " extraBytesEstimate=" << result.diag.extraBytesEstimate << "\n";
        return exitCode;
    }

    // IO/format error path: still try to write a minimal report.
    {
        const auto tEnd = std::chrono::steady_clock::now();
        const double totalMs = std::chrono::duration<double, std::milli>(tEnd - t0).count();
        std::ostringstream js;
        js << "{\n  \"status\": \"FAIL_CLOSED\",\n";
        js << "  \"code\": \"" << jsonEscape(code) << "\",\n";
        js << "  \"message\": \"" << jsonEscape(message) << "\",\n";
        js << "  \"input\": \"" << jsonEscape(inPath) << "\",\n";
        js << "  \"output\": null,\n";
        js << "  \"vertices\": " << info.vertexCount << ",\n";
        js << "  \"faces\": " << info.faceCount << ",\n";
        js << "  \"solvems\": 0,\n";
        js << "  \"totalms\": " << fmtDouble(totalMs) << ",\n";
        js << "  \"peakWorkingSetBytes\": " << peakWorkingSetBytes() << ",\n";
        js << "  \"extraBytesEstimate\": 0,\n  \"patches\": 0,\n  \"patchList\": []\n}\n";
        std::ofstream rs(reportPath);
        if (rs) rs << js.str();
        std::cout << "STATUS=FAIL_CLOSED code=" << code << " message=" << message << "\n";
    }
    (void)solved;
    return exitCode;
}
