#include "sfm/subject_handoff.h"

#include "image/decode.h"
#include "image/encode.h"
#include "sfm/background_separation.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace arcmesh::sfm {
namespace {

[[nodiscard]] std::string jsonString(std::string_view value)
{
    std::string out;
    out.reserve(value.size() + 2);
    out.push_back('"');
    for (const char character : value) {
        const unsigned char byte = static_cast<unsigned char>(character);
        switch (character) {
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
                char escaped[7]{};
                std::snprintf(escaped, sizeof(escaped), "\\u%04x", static_cast<unsigned>(byte));
                out += escaped;
            } else {
                out.push_back(character);
            }
            break;
        }
    }
    out.push_back('"');
    return out;
}

[[nodiscard]] std::string lowercase(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    return value;
}

[[nodiscard]] std::string lowerExtension(const std::filesystem::path& path)
{
    return lowercase(path.extension().string());
}

[[nodiscard]] double polygonArea(const std::vector<std::pair<double, double>>& points)
{
    double twice = 0.0;
    for (std::size_t index = 0; index < points.size(); ++index) {
        const auto& first = points[index];
        const auto& second = points[(index + 1) % points.size()];
        twice += first.first * second.second - second.first * first.second;
    }
    return std::fabs(twice) * 0.5;
}

[[nodiscard]] bool finitePoint(const std::pair<double, double>& point)
{
    return std::isfinite(point.first) && std::isfinite(point.second);
}

struct LoadedSource {
    LinearImage image;
    std::string sha256;
    std::uint16_t orientation = 1;
    std::uint32_t storedWidth = 0;
    std::uint32_t storedHeight = 0;
};

[[nodiscard]] LoadedSource loadSource(const std::filesystem::path& source)
{
    const ImageProbe probe = probeImage(source);
    LoadedSource loaded;
    loaded.orientation = probe.orientation;
    loaded.storedWidth = probe.storedWidth;
    loaded.storedHeight = probe.storedHeight;
    // Upright PNGs keep the existing readPng/writePng byte path. Everything else, including
    // a PNG with eXIf orientation, goes through the same WIC decode normal align uses.
    if (lowerExtension(source) == ".png" && probe.orientation == 1) {
        loaded.image = readPng(source);
        loaded.sha256 = sha256FileHex(source);
    } else {
        DecodedImage decoded = decodeImage(source);
        loaded.image = std::move(decoded.pixels);
        loaded.sha256 = decoded.metadata.sha256;
        loaded.orientation = decoded.metadata.orientation;
        loaded.storedWidth = decoded.metadata.storedWidth;
        loaded.storedHeight = decoded.metadata.storedHeight;
    }
    if (loaded.image.width != probe.width || loaded.image.height != probe.height) {
        throw std::runtime_error(
            "subject handoff decoded size " + std::to_string(loaded.image.width) + "x" +
            std::to_string(loaded.image.height) + " disagrees with the probed oriented size " +
            std::to_string(probe.width) + "x" + std::to_string(probe.height) + " for " +
            source.string());
    }
    return loaded;
}

void maskOutsidePolygon(LinearImage& image, std::vector<std::pair<double, double>> polygon,
                        double marginPixels)
{
    if (polygon.size() < 3 || image.width == 0 || image.height == 0) {
        throw std::runtime_error("subject handoff received a degenerate hull");
    }
    double centerX = 0.0;
    double centerY = 0.0;
    for (const auto& point : polygon) {
        if (!finitePoint(point)) {
            throw std::runtime_error("subject handoff hull contains a non-finite point");
        }
        centerX += point.first;
        centerY += point.second;
    }
    centerX /= static_cast<double>(polygon.size());
    centerY /= static_cast<double>(polygon.size());
    for (auto& point : polygon) {
        const double dx = point.first - centerX;
        const double dy = point.second - centerY;
        const double length = std::hypot(dx, dy);
        if (length > 1e-9) {
            point.first += marginPixels * dx / length;
            point.second += marginPixels * dy / length;
        }
    }
    if (polygonArea(polygon) < 1.0) {
        throw std::runtime_error("subject handoff hull has no usable area");
    }
    std::vector<unsigned char> mask(
        static_cast<std::size_t>(image.width) * static_cast<std::size_t>(image.height), 0);
    double minY = polygon.front().second;
    double maxY = polygon.front().second;
    for (const auto& point : polygon) {
        minY = std::min(minY, point.second);
        maxY = std::max(maxY, point.second);
    }
    for (int y = std::max(0, static_cast<int>(std::floor(minY)));
         y <= std::min(static_cast<int>(image.height) - 1, static_cast<int>(std::ceil(maxY)));
         ++y) {
        std::vector<double> crossings;
        for (std::size_t index = 0; index < polygon.size(); ++index) {
            const auto& first = polygon[index];
            const auto& second = polygon[(index + 1) % polygon.size()];
            if ((first.second <= static_cast<double>(y) &&
                 second.second > static_cast<double>(y)) ||
                (second.second <= static_cast<double>(y) &&
                 first.second > static_cast<double>(y))) {
                const double t = (static_cast<double>(y) - first.second) /
                                 (second.second - first.second);
                crossings.push_back(first.first + t * (second.first - first.first));
            }
        }
        if (crossings.size() < 2) {
            continue;
        }
        std::sort(crossings.begin(), crossings.end());
        for (std::size_t index = 0; index + 1 < crossings.size(); index += 2) {
            const int x0 = std::max(0, static_cast<int>(std::ceil(crossings[index])));
            const int x1 = std::min(static_cast<int>(image.width) - 1,
                                    static_cast<int>(std::floor(crossings[index + 1])));
            for (int x = x0; x <= x1; ++x) {
                mask[static_cast<std::size_t>(y) * static_cast<std::size_t>(image.width) +
                     static_cast<std::size_t>(x)] = 1;
            }
        }
    }
    std::size_t kept = 0;
    for (std::size_t index = 0; index < mask.size(); ++index) {
        if (mask[index] == 0) {
            image.rgba[index * 4 + 0] = 0.0f;
            image.rgba[index * 4 + 1] = 0.0f;
            image.rgba[index * 4 + 2] = 0.0f;
            image.rgba[index * 4 + 3] = 1.0f;
        } else {
            ++kept;
        }
    }
    if (kept == 0) {
        throw std::runtime_error("subject handoff hull covers no pixels");
    }
}

} // namespace

SubjectHandoffReport writeSubjectHandoff(const SfmModel& model,
                                         const std::vector<ImageFeatures>& features,
                                         const std::vector<SubjectHull>& hulls,
                                         const std::filesystem::path& sourceDirectory,
                                         const std::filesystem::path& outputDirectory,
                                         double marginPixels,
                                         const std::vector<std::vector<std::uint8_t>>* foregroundMasks)
{
    if (outputDirectory.empty()) {
        throw std::invalid_argument("subject handoff output directory is empty");
    }
    std::error_code existsEc;
    if (std::filesystem::exists(outputDirectory, existsEc)) {
        throw std::runtime_error("subject handoff output already exists: " +
                                 outputDirectory.string());
    }
    if (existsEc) {
        throw std::runtime_error("cannot inspect subject handoff output " +
                                 outputDirectory.string() + ": " + existsEc.message());
    }
    std::unordered_map<std::string, const SubjectHull*> hullByName;
    std::unordered_map<std::string, const std::vector<std::uint8_t>*> maskByName;
    if (foregroundMasks != nullptr) {
        if (foregroundMasks->size() != features.size()) {
            throw std::runtime_error(
                "subject handoff foreground masks must be parallel to the features");
        }
        for (std::size_t index = 0; index < features.size(); ++index) {
            if (features[index].name.empty()) {
                throw std::runtime_error("subject handoff feature has an empty image name");
            }
            if ((*foregroundMasks)[index].size() !=
                static_cast<std::size_t>(features[index].width) * features[index].height) {
                throw std::runtime_error("subject handoff foreground mask size mismatch for " +
                                         features[index].name);
            }
            if (!maskByName.emplace(features[index].name, &(*foregroundMasks)[index]).second) {
                throw std::runtime_error("subject handoff received duplicate feature name " +
                                         features[index].name);
            }
        }
    } else {
        for (const SubjectHull& hull : hulls) {
            if (hull.image.empty()) {
                throw std::runtime_error(
                    "subject handoff received a hull with an empty image name");
            }
            if (!hullByName.emplace(hull.image, &hull).second) {
                throw std::runtime_error("subject handoff received duplicate hull for " +
                                         hull.image);
            }
        }
    }
    std::vector<const SfmImage*> registered;
    for (const SfmImage& image : model.images) {
        if (image.registered) {
            registered.push_back(&image);
        }
    }
    if (registered.empty()) {
        throw std::runtime_error("subject handoff requires at least one registered image");
    }
    std::unordered_set<std::string> registeredNames;
    for (const SfmImage* image : registered) {
        if (image->name.empty()) {
            throw std::runtime_error("subject handoff model has an empty registered image name");
        }
        if (!registeredNames.insert(image->name).second) {
            throw std::runtime_error("subject handoff model has duplicate registered image name " +
                                     image->name);
        }
        if (std::filesystem::path(image->name).filename().string() != image->name) {
            throw std::runtime_error("subject handoff model image name must be a filename: " +
                                     image->name);
        }
        if (foregroundMasks != nullptr) {
            const auto found = maskByName.find(image->name);
            if (found == maskByName.end()) {
                throw std::runtime_error("subject handoff has no foreground mask for view " +
                                         image->name);
            }
            if (found->second->size() !=
                static_cast<std::size_t>(image->camera.width) * image->camera.height) {
                throw std::runtime_error("subject handoff foreground mask does not match model "
                                         "camera for " + image->name);
            }
            bool any = false;
            for (const std::uint8_t value : *found->second) {
                any = any || value != 0;
            }
            if (!any) {
                throw std::runtime_error("subject handoff foreground mask is empty for " +
                                         image->name);
            }
        } else {
            const auto found = hullByName.find(image->name);
            if (found == hullByName.end()) {
                throw std::runtime_error("subject handoff has no hull for registered view " +
                                         image->name);
            }
            const SubjectHull& hull = *found->second;
            if (hull.points.size() < 3 || polygonArea(hull.points) < 1.0) {
                throw std::runtime_error("subject handoff has a missing or degenerate hull for " +
                                         image->name);
            }
        }
    }
    if (foregroundMasks == nullptr) {
        for (const auto& entry : hullByName) {
            if (registeredNames.find(entry.first) == registeredNames.end()) {
                throw std::runtime_error("subject handoff hull names an unknown view: " +
                                         entry.first);
            }
        }
    }
    std::vector<std::string> handoffNames(registered.size());
    std::unordered_map<std::string, std::string> handoffToSource;
    for (std::size_t index = 0; index < registered.size(); ++index) {
        const std::filesystem::path sourceName(registered[index]->name);
        const std::string stem = sourceName.stem().string();
        if (stem.empty()) {
            throw std::runtime_error("subject handoff cannot derive a PNG name from " +
                                     registered[index]->name);
        }
        const std::string handoff = stem + ".png";
        // Windows destinations are case-insensitive; compare folded names so a.png and
        // A.PNG cannot silently overwrite each other.
        const std::string handoffKey = lowercase(handoff);
        const auto inserted = handoffToSource.emplace(handoffKey, registered[index]->name);
        if (!inserted.second) {
            throw std::runtime_error("subject handoff name collision: " + inserted.first->second +
                                     " and " + registered[index]->name + " both map to " +
                                     handoff);
        }
        handoffNames[index] = handoff;
    }

    SubjectHandoffReport report;
    bool created = false;
    try {
        std::filesystem::create_directories(outputDirectory / "images");
        created = true;
        SfmModel handoffModel = model;
        for (std::size_t index = 0; index < registered.size(); ++index) {
            const SfmImage* image = registered[index];
            const std::filesystem::path source = sourceDirectory / image->name;
            if (!std::filesystem::is_regular_file(source)) {
                throw std::runtime_error("subject handoff source is not a regular file: " +
                                         source.string());
            }
            LoadedSource loaded = loadSource(source);
            if (loaded.image.width != image->camera.width ||
                loaded.image.height != image->camera.height) {
                throw std::runtime_error(
                    "subject handoff oriented image " + std::to_string(loaded.image.width) + "x" +
                    std::to_string(loaded.image.height) + " does not match model camera " +
                    std::to_string(image->camera.width) + "x" +
                    std::to_string(image->camera.height) + " for " + image->name +
                    " (source orientation " + std::to_string(loaded.orientation) + ")");
            }
            if (foregroundMasks != nullptr) {
                std::vector<std::uint8_t> mask = *maskByName.at(image->name);
                const int radius = std::max(0, static_cast<int>(std::lround(marginPixels)));
                mask = dilateBinaryMask(mask, loaded.image.width, loaded.image.height, radius);
                std::size_t kept = 0;
                for (std::size_t index = 0; index < mask.size(); ++index) {
                    if (mask[index] != 0) {
                        ++kept;
                        continue;
                    }
                    loaded.image.rgba[index * 4 + 0] = 0.0f;
                    loaded.image.rgba[index * 4 + 1] = 0.0f;
                    loaded.image.rgba[index * 4 + 2] = 0.0f;
                    loaded.image.rgba[index * 4 + 3] = 1.0f;
                }
                if (kept == 0) {
                    throw std::runtime_error("subject handoff foreground mask covers no pixels for " +
                                             image->name);
                }
            } else {
                const SubjectHull& hull = *hullByName.at(image->name);
                maskOutsidePolygon(loaded.image, hull.points, marginPixels);
            }
            const std::filesystem::path destination =
                outputDirectory / "images" / handoffNames[index];
            writePng(destination, loaded.image, PngTransfer::sRGB);
            SubjectHandoffImage entry;
            entry.source = image->name;
            entry.image = handoffNames[index];
            entry.sourceSha256 = loaded.sha256;
            entry.sourceOrientation = loaded.orientation;
            entry.sourceStoredWidth = loaded.storedWidth;
            entry.sourceStoredHeight = loaded.storedHeight;
            entry.width = loaded.image.width;
            entry.height = loaded.image.height;
            report.entries.push_back(std::move(entry));
            report.imageBytes += std::filesystem::file_size(destination);
            for (SfmImage& stored : handoffModel.images) {
                if (stored.id == image->id) {
                    stored.name = handoffNames[index];
                    break;
                }
            }
        }
        writeColmapTextModel(handoffModel, features, outputDirectory);
        report.images = static_cast<std::uint64_t>(report.entries.size());

        std::ofstream manifest(outputDirectory / "handoff.json");
        if (!manifest) {
            throw std::runtime_error("cannot write subject handoff manifest");
        }
        manifest << "{\"schema\":\"arcmesh-subject-handoff-v1\",\"mask_source\":\""
                 << (foregroundMasks != nullptr ? "foreground_mask" : "subject_hull")
                 << "\",\"margin_px\":" << marginPixels
                 << ",\"model\":\"cameras.txt,images.txt,points3D.txt\""
                 << ",\"images_directory\":\"images\",\"images\":" << report.images
                 << ",\"entries\":[";
        for (std::size_t index = 0; index < report.entries.size(); ++index) {
            if (index != 0) {
                manifest << ',';
            }
            const SubjectHandoffImage& entry = report.entries[index];
            manifest << "{\"source\":" << jsonString(entry.source)
                     << ",\"image\":" << jsonString(entry.image)
                     << ",\"source_sha256\":" << jsonString(entry.sourceSha256)
                     << ",\"source_orientation\":" << entry.sourceOrientation
                     << ",\"source_stored_width\":" << entry.sourceStoredWidth
                     << ",\"source_stored_height\":" << entry.sourceStoredHeight
                     << ",\"width\":" << entry.width << ",\"height\":" << entry.height << '}';
        }
        manifest << "]}\n";
        if (!manifest) {
            throw std::runtime_error("subject handoff manifest write failed");
        }
    } catch (...) {
        if (created) {
            std::error_code cleanupEc;
            std::filesystem::remove_all(outputDirectory, cleanupEc);
        }
        throw;
    }
    return report;
}

} // namespace arcmesh::sfm
