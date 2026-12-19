#pragma once

#include "app/json_escape.h"
#include "app/json_read.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace arcmesh::app::photos {

struct SurfaceQuality {
    bool checked = false;
    bool passed = false;
    int components = 0;
    int triangles = 0;
    int boundaryEdges = 0;
    int nonManifoldEdges = 0;
    double largestFraction = 0.0;
    std::string reason;
    // Reliable-geometry candidate (photos-v9): dense/sparse agreement from the
    // reconstruct manifest depth-stage sparse checks. Zero/unchecked on the
    // qualified v6 path, whose publication behaviour is unchanged.
    bool reliableChecked = false;
    int sparseCheckViews = 0;
    double sparseMedianMeanRelative = 0.0;
    double sparseP90MeanRelative = 0.0;
};

// Aggregates of the per-view "sparse check ... mean relative X" values the
// depth stages record in manifest.json (dense depth vs sparse-model points).
struct SparseCheck {
    int views = 0;
    double medianMeanRelative = 0.0;
    double p90MeanRelative = 0.0; // nearest-rank 90th percentile
};

inline SparseCheck parseSparseCheck(std::string_view text)
{
    SparseCheck result;
    std::vector<double> values;
    constexpr std::string_view needle = "mean relative ";
    std::size_t at = 0;
    while (true) {
        const std::size_t found = text.find(needle, at);
        if (found == std::string_view::npos) {
            break;
        }
        const std::string tail(text.substr(found + needle.size()));
        char* end = nullptr;
        const double value = std::strtod(tail.c_str(), &end);
        if (end != tail.c_str() && std::isfinite(value) && value >= 0.0) {
            values.push_back(value);
        }
        at = found + needle.size();
    }
    if (values.empty()) {
        return result;
    }
    std::sort(values.begin(), values.end());
    result.views = static_cast<int>(values.size());
    const std::size_t middle = values.size() / 2;
    result.medianMeanRelative = values.size() % 2 == 1
                                    ? values[middle]
                                    : 0.5 * (values[middle - 1] + values[middle]);
    const std::size_t rank = static_cast<std::size_t>(
        std::ceil(0.90 * static_cast<double>(values.size())));
    result.p90MeanRelative = values[std::min(rank, values.size()) - 1];
    return result;
}

// Joint dense/sparse disagreement clause, calibrated on fresh development
// captures (accurate meshes: median <= 0.043 and p90 <= 0.104 over views;
// a deliberate wrong-focal mesh on the same scene: median 0.066, p90 0.192).
// Both aggregates must exceed their limits so a single hard view or a single
// hard scene statistic cannot refuse an otherwise consistent surface.
inline bool sparseCheckUnreliable(const SparseCheck& check)
{
    return check.views >= 8 && check.medianMeanRelative > 0.06 &&
           check.p90MeanRelative > 0.16;
}

inline SurfaceQuality assess(std::string_view text)
{
    using namespace json_parse;
    SurfaceQuality result;
    result.checked = true;
    result.reason = "surface rejected: incomplete or inconsistent audit.json";
    JsonValue audit;
    if (!JsonReader(text).parse(audit) || audit.kind != JsonValue::Kind::object) {
        return result;
    }
    for (const auto& entry : audit.members) {
        if (audit.member(entry.first) != &entry.second) {
            return result;
        }
    }
    const auto count = [&](const char* name, int& destination) {
        const auto* item = audit.member(name);
        if (!item || item->kind != JsonValue::Kind::number || !std::isfinite(item->number) ||
            item->number < 0 || item->number > std::numeric_limits<int>::max() ||
            std::trunc(item->number) != item->number) {
            return false;
        }
        destination = static_cast<int>(item->number);
        return true;
    };
    const auto* fraction = audit.member("largest_component_face_fraction");
    int largest = 0;
    if (!count("triangles", result.triangles) || result.triangles == 0 ||
        !count("components", result.components) || result.components == 0 ||
        !count("boundary_edges", result.boundaryEdges) ||
        !count("non_manifold_edges", result.nonManifoldEdges) ||
        !count("largest_component_faces", largest) || largest == 0 ||
        largest > result.triangles - (result.components - 1) ||
        !fraction || fraction->kind != JsonValue::Kind::number ||
        !std::isfinite(fraction->number) || fraction->number < 0 || fraction->number > 1) {
        return result;
    }
    result.largestFraction = static_cast<double>(largest) / result.triangles;
    // The audit writer serializes the redundant ratio at 12 significant digits.
    if (std::abs(result.largestFraction - fraction->number) > 1e-12) {
        return result;
    }
    result.passed = result.components <= 20 && result.largestFraction >= 0.90 &&
                    result.boundaryEdges <= 100 && result.nonManifoldEdges <= 4;
    result.reason.clear();
    if (!result.passed) {
        std::ostringstream reason;
        reason << "surface rejected: components " << result.components << " (limit 20), "
               << "largest component face fraction " << result.largestFraction
               << " (minimum 0.90), boundary edges " << result.boundaryEdges
               << " (limit 100), non-manifold edges " << result.nonManifoldEdges
               << " (limit 4)";
        result.reason = reason.str();
    }
    return result;
}

// Only the two run-level records name the staging root. Preserve every other
// byte (including stage fingerprints, artifact digests and input paths).
inline std::string relocated(std::string text, bool manifest,
                             const std::filesystem::path& from, const std::filesystem::path& to)
{
    const auto field = [manifest](const std::filesystem::path& path) {
        std::ostringstream out;
        out << (manifest ? "\"run\":{\"directory\":" : "\"run\":");
        writeJsonText(out, manifest ? std::filesystem::absolute(path).lexically_normal().generic_string()
                                    : path.generic_string());
        return out.str();
    };
    const auto old = field(from);
    const auto start = text.find(old);
    if (start == std::string::npos || text.find(old, start + old.size()) != std::string::npos) {
        throw std::runtime_error("missing or ambiguous staging path in reconstruction record");
    }
    text.replace(start, old.size(), field(to));
    return text;
}

inline std::filesystem::path finish(const std::filesystem::path& staging,
                                    bool reconstructed, bool artifactsPresent,
                                    const SurfaceQuality& surface)
{
    namespace fs = std::filesystem;
    const bool publish = reconstructed && artifactsPresent && surface.checked && surface.passed;
    const auto destination = staging.parent_path() / (publish ? "run" : "rejected-run");
    for (const bool manifest : {true, false}) {
        const auto path = staging / (manifest ? "manifest.json" : "run-provenance.json");
        if (!publish && !fs::exists(path)) {
            continue;
        }
        std::ifstream in(path, std::ios::binary);
        const std::string text{std::istreambuf_iterator<char>(in), {}};
        in.close();
        const auto record = relocated(text, manifest, staging, destination);
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << record;
        out.close();
        if (!out) {
            throw std::runtime_error("cannot update staged reconstruction record");
        }
    }
    fs::rename(staging, destination);
    return destination;
}

} // namespace arcmesh::app::photos
