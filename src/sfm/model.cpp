#include "sfm/model.h"

#include "geometry/math.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace arcmesh::sfm {
namespace {

// Rotation matrix to Hamilton quaternion (qw, qx, qy, qz), the COLMAP order.
[[nodiscard]] std::array<double, 4> rotationToQuaternion(const Mat3& rotation)
{
    const double trace = rotation.at(0, 0) + rotation.at(1, 1) + rotation.at(2, 2);
    std::array<double, 4> q{};
    if (trace > 0.0) {
        const double s = std::sqrt(trace + 1.0) * 2.0;
        q = {0.25 * s, (rotation.at(2, 1) - rotation.at(1, 2)) / s,
             (rotation.at(0, 2) - rotation.at(2, 0)) / s, (rotation.at(1, 0) - rotation.at(0, 1)) / s};
    } else if (rotation.at(0, 0) > rotation.at(1, 1) && rotation.at(0, 0) > rotation.at(2, 2)) {
        const double s = std::sqrt(1.0 + rotation.at(0, 0) - rotation.at(1, 1) - rotation.at(2, 2)) * 2.0;
        q = {(rotation.at(2, 1) - rotation.at(1, 2)) / s, 0.25 * s,
             (rotation.at(0, 1) + rotation.at(1, 0)) / s, (rotation.at(0, 2) + rotation.at(2, 0)) / s};
    } else if (rotation.at(1, 1) > rotation.at(2, 2)) {
        const double s = std::sqrt(1.0 + rotation.at(1, 1) - rotation.at(0, 0) - rotation.at(2, 2)) * 2.0;
        q = {(rotation.at(0, 2) - rotation.at(2, 0)) / s, (rotation.at(0, 1) + rotation.at(1, 0)) / s,
             0.25 * s, (rotation.at(1, 2) + rotation.at(2, 1)) / s};
    } else {
        const double s = std::sqrt(1.0 + rotation.at(2, 2) - rotation.at(0, 0) - rotation.at(1, 1)) * 2.0;
        q = {(rotation.at(1, 0) - rotation.at(0, 1)) / s, (rotation.at(0, 2) + rotation.at(2, 0)) / s,
             (rotation.at(1, 2) + rotation.at(2, 1)) / s, 0.25 * s};
    }
    const double length = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (double& value : q) {
        value /= length;
    }
    return q;
}

void openOrThrow(std::ofstream& file, const std::filesystem::path& path)
{
    file.open(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        throw std::runtime_error("cannot write " + path.string());
    }
    file << std::setprecision(17);
}

// The camera parameters that determine projection. A pinhole record ignores the
// distortion coefficients, so its effective distortion is exactly zero; a radial
// record projects with every coefficient it carries.
struct EffectiveIntrinsics {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double k1 = 0.0;
    double k2 = 0.0;
    double p1 = 0.0;
    double p2 = 0.0;
    double k3 = 0.0;
};

[[nodiscard]] EffectiveIntrinsics effectiveIntrinsics(const Intrinsics& intrinsics)
{
    EffectiveIntrinsics effective;
    effective.fx = intrinsics.fx;
    effective.fy = intrinsics.fy;
    effective.cx = intrinsics.cx;
    effective.cy = intrinsics.cy;
    if (intrinsics.model == CameraModel::radialTangential) {
        effective.k1 = intrinsics.k1;
        effective.k2 = intrinsics.k2;
        effective.p1 = intrinsics.p1;
        effective.p2 = intrinsics.p2;
        effective.k3 = intrinsics.k3;
    }
    return effective;
}

[[nodiscard]] bool sameEffectiveIntrinsics(const EffectiveIntrinsics& lhs,
                                          const EffectiveIntrinsics& rhs)
{
    return lhs.fx == rhs.fx && lhs.fy == rhs.fy && lhs.cx == rhs.cx && lhs.cy == rhs.cy &&
           lhs.k1 == rhs.k1 && lhs.k2 == rhs.k2 && lhs.p1 == rhs.p1 && lhs.p2 == rhs.p2 &&
           lhs.k3 == rhs.k3;
}

void requireExportableCamera(const Camera& camera, std::string_view subject)
{
    if (camera.width == 0 || camera.height == 0) {
        throw std::runtime_error("writeColmapTextModel: " + std::string(subject) +
                                 " has no image dimensions");
    }
    if (camera.intrinsics.model != CameraModel::pinhole &&
        camera.intrinsics.model != CameraModel::radialTangential) {
        throw std::runtime_error("writeColmapTextModel: " + std::string(subject) +
                                 " has an unsupported camera model");
    }
    if (!isFinite(camera.intrinsics) || camera.intrinsics.fx <= 0.0 ||
        camera.intrinsics.fy <= 0.0) {
        throw std::runtime_error("writeColmapTextModel: " + std::string(subject) +
                                 " has invalid intrinsics");
    }
}

} // namespace

ColmapExportReport writeColmapTextModel(const SfmModel& model,
                                        const std::vector<ImageFeatures>& features,
                                        const std::filesystem::path& directory)
{
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if (!std::filesystem::is_directory(directory)) {
        throw std::runtime_error("cannot create output directory " + directory.string());
    }
    std::unordered_map<std::uint64_t, const ImageFeatures*> byId;
    for (const ImageFeatures& feature : features) {
        byId[feature.imageId] = &feature;
    }
    if (model.images.empty()) {
        throw std::invalid_argument("writeColmapTextModel: the model has no images");
    }

    // One shared camera record is written for every exported (registered) image.
    // It is taken from the first registered image - unregistered images are not
    // exported, so their cameras must neither govern the record nor block it
    // (with no registered image the front camera is kept, as before). Every
    // registered image must share the same dimensions and the same effective
    // (projection) intrinsics; anything else is refused before any file is
    // written rather than silently collapsed onto an arbitrary image's camera.
    const SfmImage* referenceImage = &model.images.front();
    for (const SfmImage& image : model.images) {
        if (image.registered) {
            referenceImage = &image;
            break;
        }
    }
    const Camera& any = referenceImage->camera;
    requireExportableCamera(any, "the shared camera");
    const EffectiveIntrinsics shared = effectiveIntrinsics(any.intrinsics);
    for (const SfmImage& image : model.images) {
        if (!image.registered) {
            continue;
        }
        requireExportableCamera(image.camera, "registered image " + image.name);
        if (image.camera.width != any.width || image.camera.height != any.height) {
            throw std::runtime_error("writeColmapTextModel: mixed image dimensions (" +
                                     std::to_string(any.width) + "x" +
                                     std::to_string(any.height) + " and " +
                                     std::to_string(image.camera.width) + "x" +
                                     std::to_string(image.camera.height) +
                                     ") are not supported by the single-camera export");
        }
        if (!sameEffectiveIntrinsics(effectiveIntrinsics(image.camera.intrinsics), shared)) {
            throw std::runtime_error(
                "writeColmapTextModel: registered image " + image.name +
                " does not share the camera intrinsics of the other registered images; "
                "the single-camera export cannot represent it");
        }
    }
    // Pick the smallest record that represents the effective intrinsics exactly:
    // PINHOLE when there is no effective distortion, RADIAL for the {k1, k2}
    // subset with fx == fy, OPENCV (already accepted by the importer) when
    // tangential terms or fx != fy must be preserved. k3 has no representation
    // in any model the importer accepts, so it is refused instead of dropped.
    const bool distorted = shared.k1 != 0.0 || shared.k2 != 0.0 || shared.p1 != 0.0 ||
                           shared.p2 != 0.0 || shared.k3 != 0.0;
    if (shared.k3 != 0.0) {
        throw std::runtime_error(
            "writeColmapTextModel: k3 distortion is not representable in a supported "
            "COLMAP camera model");
    }

    ColmapExportReport report{};
    {
        std::ofstream cameras;
        openOrThrow(cameras, directory / "cameras.txt");
        cameras << "# Camera list with one line of data per camera:\n"
                << "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
                << "# Number of cameras: 1\n";
        // Our convention is integer pixel centers and COLMAP's is corner-based,
        // so the stored principal point is ours shifted by half a pixel.
        if (!distorted) {
            cameras << "1 PINHOLE " << any.width << ' ' << any.height << ' ' << shared.fx << ' '
                    << shared.fy << ' ' << (shared.cx + 0.5) << ' ' << (shared.cy + 0.5) << '\n';
        } else if (shared.p1 == 0.0 && shared.p2 == 0.0 && shared.fx == shared.fy) {
            cameras << "1 RADIAL " << any.width << ' ' << any.height << ' ' << shared.fx << ' '
                    << (shared.cx + 0.5) << ' ' << (shared.cy + 0.5) << ' ' << shared.k1 << ' '
                    << shared.k2 << '\n';
        } else {
            cameras << "1 OPENCV " << any.width << ' ' << any.height << ' ' << shared.fx << ' '
                    << shared.fy << ' ' << (shared.cx + 0.5) << ' ' << (shared.cy + 0.5) << ' '
                    << shared.k1 << ' ' << shared.k2 << ' ' << shared.p1 << ' ' << shared.p2
                    << '\n';
        }
    }
    {
        std::ofstream images;
        openOrThrow(images, directory / "images.txt");
        images << "# Image list with two lines of data per image:\n"
               << "#   IMAGE_ID, QW QX QY QZ TX TY TZ, CAMERA_ID, NAME\n"
               << "#   POINTS2D[] as (X, Y, POINT3D_ID)\n";
        for (const SfmImage& image : model.images) {
            if (!image.registered) {
                continue;
            }
            const auto q = rotationToQuaternion(image.camera.worldToCamera.rotation);
            const Vec3& t = image.camera.worldToCamera.translation;
            images << image.id << ' ' << q[0] << ' ' << q[1] << ' ' << q[2] << ' ' << q[3] << ' '
                   << t.x << ' ' << t.y << ' ' << t.z << " 1 " << image.name << '\n';
            const ImageFeatures* feature = nullptr;
            if (const auto found = byId.find(image.id); found != byId.end()) {
                feature = found->second;
            }
            // COLMAP expects one POINTS2D entry per feature of the image, in that image's
            // own keypoint order, with -1 for untracked ones; the importer validates the
            // reciprocal index mapping, so the rows must be complete and in order.
            if (feature != nullptr) {
                std::vector<long long> pointOfKeypoint(feature->keypoints.size(), -1);
                for (std::size_t point = 0; point < model.points.size(); ++point) {
                    for (const TrackObservation& observation : model.points[point].observations) {
                        if (observation.imageId == image.id &&
                            observation.keypointIndex < pointOfKeypoint.size()) {
                            pointOfKeypoint[observation.keypointIndex] =
                                static_cast<long long>(point + 1);
                            ++report.observations;
                        }
                    }
                }
                std::string observations;
                for (std::size_t keypoint = 0; keypoint < feature->keypoints.size(); ++keypoint) {
                    const FeaturePoint& point2d = feature->keypoints[keypoint];
                    // COLMAP stores corner-based coordinates; ours are integer centers.
                    observations += (keypoint == 0 ? "" : " ");
                    observations += std::to_string(point2d.x + 0.5);
                    observations += ' ';
                    observations += std::to_string(point2d.y + 0.5);
                    observations += ' ';
                    observations += std::to_string(pointOfKeypoint[keypoint]);
                }
                images << observations << '\n';
            } else {
                ++report.skippedObservations;
                images << '\n';
            }
            ++report.images;
        }
    }
    {
        std::ofstream points;
        openOrThrow(points, directory / "points3D.txt");
        points << "# 3D point list with one line of data per point:\n"
               << "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n";
        for (std::size_t index = 0; index < model.points.size(); ++index) {
            const SfmPoint& point = model.points[index];
            points << (index + 1) << ' ' << point.position.x << ' ' << point.position.y << ' '
                   << point.position.z << " 128 128 128 " << point.meanReprojectionError;
            for (const TrackObservation& observation : point.observations) {
                points << ' ' << observation.imageId << ' ' << observation.keypointIndex;
            }
            points << '\n';
            ++report.points;
        }
    }
    return report;
}

} // namespace arcmesh::sfm
