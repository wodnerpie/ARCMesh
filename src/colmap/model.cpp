#include "colmap/model.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace arcmesh {
namespace {

struct Line {
    std::string text;
    std::size_t number = 0;
};

std::string trim(std::string_view text)
{
    std::size_t first = 0;
    while (first < text.size() &&
           std::isspace(static_cast<unsigned char>(text[first])) != 0) {
        ++first;
    }
    std::size_t last = text.size();
    while (last > first &&
           std::isspace(static_cast<unsigned char>(text[last - 1])) != 0) {
        --last;
    }
    return std::string(text.substr(first, last - first));
}

[[noreturn]] void fail(const std::filesystem::path& file, std::size_t line,
                       std::string_view message)
{
    throw std::runtime_error(file.filename().string() + ":" + std::to_string(line) + ": " +
                             std::string(message));
}

std::vector<Line> readLines(const std::filesystem::path& file)
{
    std::ifstream input(file);
    if (!input) {
        throw std::runtime_error("Cannot open COLMAP model file: " + file.string());
    }
    std::vector<Line> lines;
    std::string text;
    std::size_t number = 0;
    while (std::getline(input, text)) {
        ++number;
        if (!text.empty() && text.back() == '\r') {
            text.pop_back();
        }
        if (number == 1 && text.size() >= 3 &&
            static_cast<unsigned char>(text[0]) == 0xef &&
            static_cast<unsigned char>(text[1]) == 0xbb &&
            static_cast<unsigned char>(text[2]) == 0xbf) {
            text.erase(0, 3);
        }
        lines.push_back({std::move(text), number});
    }
    if (!input.eof()) {
        throw std::runtime_error("Cannot read COLMAP model file: " + file.string());
    }
    return lines;
}

bool isComment(std::string_view text)
{
    const auto stripped = trim(text);
    return !stripped.empty() && stripped.front() == '#';
}

std::uint64_t positiveId(std::int64_t value, const std::filesystem::path& file,
                         std::size_t line, std::string_view label)
{
    if (value <= 0) {
        fail(file, line, std::string(label) + " must be positive.");
    }
    return static_cast<std::uint64_t>(value);
}

std::uint32_t positiveU32(std::int64_t value, const std::filesystem::path& file,
                          std::size_t line, std::string_view label)
{
    if (value <= 0 || static_cast<std::uint64_t>(value) > std::numeric_limits<std::uint32_t>::max()) {
        fail(file, line, std::string(label) + " is outside the supported range.");
    }
    return static_cast<std::uint32_t>(value);
}

std::uint32_t nonNegativeU32(std::int64_t value, const std::filesystem::path& file,
                             std::size_t line, std::string_view label)
{
    if (value < 0 || static_cast<std::uint64_t>(value) > std::numeric_limits<std::uint32_t>::max()) {
        fail(file, line, std::string(label) + " is outside the supported range.");
    }
    return static_cast<std::uint32_t>(value);
}

void requireFinite(double value, const std::filesystem::path& file, std::size_t line,
                   std::string_view label)
{
    if (!std::isfinite(value)) {
        fail(file, line, std::string(label) + " must be finite.");
    }
}

Intrinsics mapCamera(const std::string& model, const std::vector<double>& params,
                     std::uint32_t width, std::uint32_t height,
                     const std::filesystem::path& file, std::size_t line)
{
    Intrinsics intrinsics;
    const auto count = params.size();
    const auto requireCount = [&](std::size_t expected) {
        if (count != expected) {
            fail(file, line, "Camera model " + model + " expects " + std::to_string(expected) +
                                 " parameters, got " + std::to_string(count) + ".");
        }
    };
    for (std::size_t index = 0; index < count; ++index) {
        requireFinite(params[index], file, line, "Camera parameter");
    }

    if (model == "SIMPLE_PINHOLE") {
        requireCount(3);
        intrinsics.model = CameraModel::pinhole;
        intrinsics.fx = params[0];
        intrinsics.fy = params[0];
        intrinsics.cx = params[1] - 0.5;
        intrinsics.cy = params[2] - 0.5;
    } else if (model == "PINHOLE") {
        requireCount(4);
        intrinsics.model = CameraModel::pinhole;
        intrinsics.fx = params[0];
        intrinsics.fy = params[1];
        intrinsics.cx = params[2] - 0.5;
        intrinsics.cy = params[3] - 0.5;
    } else if (model == "SIMPLE_RADIAL") {
        requireCount(4);
        intrinsics.model = CameraModel::radialTangential;
        intrinsics.fx = params[0];
        intrinsics.fy = params[0];
        intrinsics.cx = params[1] - 0.5;
        intrinsics.cy = params[2] - 0.5;
        intrinsics.k1 = params[3];
    } else if (model == "RADIAL") {
        requireCount(5);
        intrinsics.model = CameraModel::radialTangential;
        intrinsics.fx = params[0];
        intrinsics.fy = params[0];
        intrinsics.cx = params[1] - 0.5;
        intrinsics.cy = params[2] - 0.5;
        intrinsics.k1 = params[3];
        intrinsics.k2 = params[4];
    } else if (model == "OPENCV") {
        requireCount(8);
        intrinsics.model = CameraModel::radialTangential;
        intrinsics.fx = params[0];
        intrinsics.fy = params[1];
        intrinsics.cx = params[2] - 0.5;
        intrinsics.cy = params[3] - 0.5;
        intrinsics.k1 = params[4];
        intrinsics.k2 = params[5];
        intrinsics.p1 = params[6];
        intrinsics.p2 = params[7];
    } else {
        fail(file, line, "Unsupported COLMAP camera model " + model +
                              "; supported models are SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, "
                              "RADIAL and OPENCV.");
    }

    if (width == 0 || height == 0 || intrinsics.fx <= 0.0 || intrinsics.fy <= 0.0) {
        fail(file, line, "Camera dimensions and focal lengths must be positive.");
    }
    Camera camera;
    camera.width = width;
    camera.height = height;
    camera.intrinsics = intrinsics;
    std::string error;
    if (!validateCamera(camera, &error)) {
        fail(file, line, "Invalid camera: " + error);
    }
    return intrinsics;
}

std::unordered_map<std::uint64_t, ColmapCamera> loadCameras(const std::filesystem::path& file)
{
    std::unordered_map<std::uint64_t, ColmapCamera> cameras;
    for (const auto& line : readLines(file)) {
        if (trim(line.text).empty() || isComment(line.text)) {
            continue;
        }
        std::istringstream input(line.text);
        std::int64_t id = 0;
        std::string model;
        std::int64_t width = 0;
        std::int64_t height = 0;
        if (!(input >> id >> model >> width >> height)) {
            fail(file, line.number, "Malformed camera header.");
        }
        const auto cameraId = positiveId(id, file, line.number, "CAMERA_ID");
        const auto cameraWidth = positiveU32(width, file, line.number, "camera width");
        const auto cameraHeight = positiveU32(height, file, line.number, "camera height");
        std::vector<double> params;
        double parameter = 0.0;
        while (input >> parameter) {
            params.push_back(parameter);
        }
        if (!input.eof()) {
            fail(file, line.number, "Malformed camera parameters.");
        }
        ColmapCamera camera;
        camera.id = cameraId;
        camera.model = std::move(model);
        camera.width = cameraWidth;
        camera.height = cameraHeight;
        camera.params = params;
        camera.intrinsics =
            mapCamera(camera.model, params, cameraWidth, cameraHeight, file, line.number);
        if (!cameras.emplace(cameraId, std::move(camera)).second) {
            fail(file, line.number, "Duplicate CAMERA_ID.");
        }
    }
    if (cameras.empty()) {
        throw std::runtime_error(file.filename().string() + ": no cameras were loaded.");
    }
    return cameras;
}

std::unordered_map<std::uint64_t, ColmapImage> loadImages(
    const std::filesystem::path& file, const std::unordered_map<std::uint64_t, ColmapCamera>& cameras)
{
    std::vector<Line> lines;
    for (auto& line : readLines(file)) {
        if (!isComment(line.text)) {
            lines.push_back(std::move(line));
        }
    }

    std::unordered_map<std::uint64_t, ColmapImage> images;
    std::size_t index = 0;
    while (index < lines.size()) {
        while (index < lines.size() && trim(lines[index].text).empty()) {
            ++index;
        }
        if (index == lines.size()) {
            break;
        }
        const auto& header = lines[index++];
        if (index == lines.size()) {
            fail(file, header.number, "Image header has no POINTS2D line.");
        }
        const auto& pointLine = lines[index++];

        std::istringstream input(header.text);
        std::int64_t id = 0;
        double qw = 0.0;
        double qx = 0.0;
        double qy = 0.0;
        double qz = 0.0;
        double tx = 0.0;
        double ty = 0.0;
        double tz = 0.0;
        std::int64_t cameraIdValue = 0;
        if (!(input >> id >> qw >> qx >> qy >> qz >> tx >> ty >> tz >> cameraIdValue)) {
            fail(file, header.number, "Malformed image header.");
        }
        std::string name;
        std::getline(input, name);
        name = trim(name);
        if (name.empty()) {
            fail(file, header.number, "Image name is empty.");
        }
        if (!isSafeRelativeImageName(name)) {
            fail(file, header.number, "Image name must be relative and must not contain '..'.");
        }
        const auto imageId = positiveId(id, file, header.number, "IMAGE_ID");
        const auto cameraId = positiveId(cameraIdValue, file, header.number, "CAMERA_ID");
        if (cameras.find(cameraId) == cameras.end()) {
            fail(file, header.number, "Image references an unknown CAMERA_ID.");
        }
        requireFinite(qw, file, header.number, "Quaternion");
        requireFinite(qx, file, header.number, "Quaternion");
        requireFinite(qy, file, header.number, "Quaternion");
        requireFinite(qz, file, header.number, "Quaternion");
        requireFinite(tx, file, header.number, "Translation");
        requireFinite(ty, file, header.number, "Translation");
        requireFinite(tz, file, header.number, "Translation");
        if (qw * qw + qx * qx + qy * qy + qz * qz < 1e-24) {
            fail(file, header.number, "Image quaternion has zero norm.");
        }

        ColmapImage image;
        image.id = imageId;
        image.cameraId = cameraId;
        image.name = std::move(name);
        image.worldToCamera = {quaternionToRotation(qw, qx, qy, qz), {tx, ty, tz}};

        std::istringstream points(pointLine.text);
        while (true) {
            double x = 0.0;
            if (!(points >> x)) {
                if (points.eof()) {
                    break;
                }
                fail(file, pointLine.number, "Malformed POINTS2D triplets.");
            }
            double y = 0.0;
            std::int64_t pointIdValue = 0;
            if (!(points >> y >> pointIdValue)) {
                fail(file, pointLine.number, "Malformed POINTS2D triplets.");
            }
            requireFinite(x, file, pointLine.number, "POINTS2D x");
            requireFinite(y, file, pointLine.number, "POINTS2D y");
            ColmapObservation observation;
            observation.pixel = {x - 0.5, y - 0.5};
            observation.point2DIndex = static_cast<std::uint32_t>(image.points2D.size());
            if (pointIdValue == -1) {
                observation.point3DId = 0;
            } else if (pointIdValue > 0) {
                observation.point3DId = static_cast<std::uint64_t>(pointIdValue);
            } else {
                fail(file, pointLine.number, "POINTS2D POINT3D_ID must be -1 or positive.");
            }
            image.points2D.push_back(observation);
        }
        if (image.points2D.size() > std::numeric_limits<std::uint32_t>::max()) {
            fail(file, pointLine.number, "Too many POINTS2D entries.");
        }
        if (!images.emplace(imageId, std::move(image)).second) {
            fail(file, header.number, "Duplicate IMAGE_ID.");
        }
    }
    if (images.empty()) {
        throw std::runtime_error(file.filename().string() + ": no images were loaded.");
    }
    return images;
}

std::unordered_map<std::uint64_t, ColmapPoint3D> loadPoints(const std::filesystem::path& file)
{
    std::unordered_map<std::uint64_t, ColmapPoint3D> points;
    for (const auto& line : readLines(file)) {
        if (trim(line.text).empty() || isComment(line.text)) {
            continue;
        }
        std::istringstream input(line.text);
        std::int64_t idValue = 0;
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        std::int64_t red = 0;
        std::int64_t green = 0;
        std::int64_t blue = 0;
        double error = 0.0;
        if (!(input >> idValue >> x >> y >> z >> red >> green >> blue >> error)) {
            fail(file, line.number, "Malformed 3D point header.");
        }
        const auto id = positiveId(idValue, file, line.number, "POINT3D_ID");
        requireFinite(x, file, line.number, "3D point x");
        requireFinite(y, file, line.number, "3D point y");
        requireFinite(z, file, line.number, "3D point z");
        requireFinite(error, file, line.number, "3D point error");
        if (red < 0 || red > 255 || green < 0 || green > 255 || blue < 0 || blue > 255) {
            fail(file, line.number, "3D point color must be in [0, 255].");
        }

        ColmapPoint3D point;
        point.id = id;
        point.position = {x, y, z};
        point.color = {static_cast<std::uint8_t>(red), static_cast<std::uint8_t>(green),
                       static_cast<std::uint8_t>(blue)};
        point.error = error;
        while (true) {
            std::int64_t imageIdValue = 0;
            if (!(input >> imageIdValue)) {
                if (input.eof()) {
                    break;
                }
                fail(file, line.number, "Malformed track pairs.");
            }
            std::int64_t point2DIndexValue = 0;
            if (!(input >> point2DIndexValue)) {
                fail(file, line.number, "Malformed track pairs.");
            }
            const auto imageId = positiveId(imageIdValue, file, line.number, "track IMAGE_ID");
            const auto point2DIndex =
                nonNegativeU32(point2DIndexValue, file, line.number, "track POINT2D_IDX");
            point.track.push_back({imageId, point2DIndex});
        }
        if (point.track.empty()) {
            fail(file, line.number, "3D point has an empty track.");
        }
        if (!points.emplace(id, std::move(point)).second) {
            fail(file, line.number, "Duplicate POINT3D_ID.");
        }
    }
    return points;
}

void validateReferences(const ColmapModel& model)
{
    for (const auto& [imageId, image] : model.images) {
        for (const auto& observation : image.points2D) {
            if (observation.point3DId == 0) {
                continue;
            }
            const auto pointIt = model.points.find(observation.point3DId);
            if (pointIt == model.points.end()) {
                throw std::runtime_error("Image " + std::to_string(imageId) +
                                         " references an unknown POINT3D_ID " +
                                         std::to_string(observation.point3DId) + ".");
            }
            bool found = false;
            for (const auto& entry : pointIt->second.track) {
                if (entry.imageId == imageId &&
                    entry.point2DIndex == observation.point2DIndex) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                throw std::runtime_error("Point " + std::to_string(observation.point3DId) +
                                         " track does not contain the image observation.");
            }
        }
    }

    for (const auto& [pointId, point] : model.points) {
        for (const auto& entry : point.track) {
            const auto imageIt = model.images.find(entry.imageId);
            if (imageIt == model.images.end()) {
                throw std::runtime_error("Point " + std::to_string(pointId) +
                                         " references an unknown IMAGE_ID " +
                                         std::to_string(entry.imageId) + ".");
            }
            if (entry.point2DIndex >= imageIt->second.points2D.size()) {
                throw std::runtime_error("Point " + std::to_string(pointId) +
                                         " references a POINT2D_IDX outside image " +
                                         std::to_string(entry.imageId) + ".");
            }
            const auto& observation = imageIt->second.points2D[entry.point2DIndex];
            if (observation.point3DId != pointId) {
                throw std::runtime_error("Point " + std::to_string(pointId) +
                                         " track does not match the image observation.");
            }
        }
    }
}

} // namespace

bool isSafeRelativeImageName(std::string_view name)
{
    if (name.empty()) {
        return false;
    }
    const std::filesystem::path path{std::string(name)};
    if (path.is_absolute() || path.has_root_name() || path.has_root_directory()) {
        return false;
    }
    for (const auto& component : path) {
        if (component == ".." || component == ".") {
            return false;
        }
    }
    return true;
}

std::filesystem::path resolveImagePath(const std::filesystem::path& root, std::string_view name)
{
    if (!isSafeRelativeImageName(name)) {
        throw std::invalid_argument("Unsafe relative image name: " + std::string(name));
    }
    return root / std::filesystem::path(std::string(name));
}

Mat3 quaternionToRotation(double qw, double qx, double qy, double qz)
{
    const double norm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    if (!std::isfinite(norm) || norm < 1e-12) {
        throw std::invalid_argument("Quaternion must have a finite positive norm.");
    }
    qw /= norm;
    qx /= norm;
    qy /= norm;
    qz /= norm;
    return {{
        1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz),
        2.0 * (qx * qz + qw * qy),
        2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz),
        2.0 * (qy * qz - qw * qx),
        2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx),
        1.0 - 2.0 * (qx * qx + qy * qy),
    }};
}

Camera cameraForImage(const ColmapModel& model, const ColmapImage& image)
{
    const auto cameraIt = model.cameras.find(image.cameraId);
    if (cameraIt == model.cameras.end()) {
        throw std::out_of_range("Image references an unknown COLMAP camera.");
    }
    Camera camera;
    camera.id = image.id;
    camera.width = cameraIt->second.width;
    camera.height = cameraIt->second.height;
    camera.intrinsics = cameraIt->second.intrinsics;
    camera.worldToCamera = image.worldToCamera;
    return camera;
}

ColmapModel loadColmapTextModel(const std::filesystem::path& directory)
{
    const auto camerasFile = directory / "cameras.txt";
    const auto imagesFile = directory / "images.txt";
    const auto pointsFile = directory / "points3D.txt";
    if (!std::filesystem::exists(camerasFile) &&
        std::filesystem::exists(directory / "cameras.bin")) {
        throw std::runtime_error(
            "Binary COLMAP models are not supported; export text with "
            "`colmap model_converter --output_type TXT`.");
    }
    ColmapModel model;
    model.cameras = loadCameras(camerasFile);
    model.images = loadImages(imagesFile, model.cameras);
    model.points = loadPoints(pointsFile);
    validateReferences(model);
    return model;
}

} // namespace arcmesh
