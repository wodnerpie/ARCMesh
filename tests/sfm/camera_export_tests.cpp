#include "colmap/model.h"
#include "geometry/camera.h"
#include "sfm/model.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::CameraModel;
using arcmesh::ColmapModel;
using arcmesh::Intrinsics;
using arcmesh::sfm::FeaturePoint;
using arcmesh::sfm::ImageFeatures;
using arcmesh::sfm::SfmImage;
using arcmesh::sfm::SfmModel;
using arcmesh::sfm::SfmPoint;
using arcmesh::sfm::TrackObservation;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

void requireNear(double actual, double expected, double tolerance, std::string_view message)
{
    if (std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error(std::string(message) + " (actual " + std::to_string(actual) +
                                 ", expected " + std::to_string(expected) + ")");
    }
}

class TempDir {
public:
    TempDir()
    {
        static int counter = 0;
        ++counter;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = std::filesystem::temp_directory_path() /
                ("arcmesh-sfm-camera-export-" + std::to_string(stamp) + "-" +
                 std::to_string(counter));
        std::filesystem::create_directories(path_);
    }

    ~TempDir()
    {
        std::error_code error;
        std::filesystem::remove_all(path_, error);
    }

    [[nodiscard]] const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

[[nodiscard]] Intrinsics pinholeIntrinsics()
{
    Intrinsics intrinsics;
    intrinsics.model = CameraModel::pinhole;
    intrinsics.fx = 500.0;
    intrinsics.fy = 520.5;
    intrinsics.cx = 319.25;
    intrinsics.cy = 239.75;
    return intrinsics;
}

[[nodiscard]] Intrinsics radialIntrinsics(double k1, double k2)
{
    Intrinsics intrinsics;
    intrinsics.model = CameraModel::radialTangential;
    intrinsics.fx = 500.0;
    intrinsics.fy = 500.0;
    intrinsics.cx = 319.25;
    intrinsics.cy = 239.75;
    intrinsics.k1 = k1;
    intrinsics.k2 = k2;
    return intrinsics;
}

SfmImage makeImage(std::uint64_t id, const std::string& name, bool registered,
                   const Intrinsics& intrinsics, std::uint32_t width = 640,
                   std::uint32_t height = 480)
{
    SfmImage image;
    image.id = id;
    image.name = name;
    image.registered = registered;
    image.camera.id = 1;
    image.camera.width = width;
    image.camera.height = height;
    image.camera.intrinsics = intrinsics;
    image.camera.worldToCamera.translation = {0.1 * static_cast<double>(id), 0.0, 0.0};
    return image;
}

// Three homogeneous views sharing `intrinsics`; one point tracked by every view.
[[nodiscard]] SfmModel baseModel(const Intrinsics& intrinsics)
{
    SfmModel model;
    model.images.push_back(makeImage(1, "img1.png", true, intrinsics));
    model.images.push_back(makeImage(2, "img2.png", true, intrinsics));
    model.images.push_back(makeImage(3, "img3.png", true, intrinsics));
    SfmPoint point;
    point.position = {0.1, 0.2, 3.0};
    point.observations = {TrackObservation{1, 0}, TrackObservation{2, 0}, TrackObservation{3, 0}};
    point.meanReprojectionError = 0.25;
    model.points.push_back(point);
    return model;
}

[[nodiscard]] std::vector<ImageFeatures> baseFeatures()
{
    std::vector<ImageFeatures> features;
    for (std::uint64_t id = 1; id <= 3; ++id) {
        ImageFeatures feature;
        feature.imageId = id;
        feature.name = "img" + std::to_string(id) + ".png";
        feature.width = 640;
        feature.height = 480;
        feature.keypoints = {FeaturePoint{100.0, 120.0}, FeaturePoint{200.0, 220.0}};
        features.push_back(feature);
    }
    return features;
}

[[nodiscard]] std::string camerasLine(const std::filesystem::path& directory)
{
    std::ifstream input(directory / "cameras.txt");
    require(static_cast<bool>(input), "cameras.txt must exist");
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.front() != '#') {
            return line;
        }
    }
    throw std::runtime_error("cameras.txt has no camera record");
}

void requireProjectionEquivalent(const Intrinsics& original, const Intrinsics& imported,
                                 std::string_view label)
{
    Camera fromOriginal;
    fromOriginal.width = 640;
    fromOriginal.height = 480;
    fromOriginal.intrinsics = original;
    Camera fromImported = fromOriginal;
    fromImported.intrinsics = imported;
    const double grid[] = {-0.6, -0.3, 0.0, 0.3, 0.6};
    for (const double nx : grid) {
        for (const double ny : grid) {
            const arcmesh::Vec3 point{nx * 2.5, ny * 2.5, 2.5};
            const auto a = arcmesh::projectCamera(fromOriginal, point);
            const auto b = arcmesh::projectCamera(fromImported, point);
            require(a.valid && b.valid, std::string(label) + ": grid point must project");
            requireNear(b.u, a.u, 1e-9, std::string(label) + ": u differs");
            requireNear(b.v, a.v, 1e-9, std::string(label) + ": v differs");
        }
    }
}

void requireIntrinsicsExact(const Intrinsics& expected, const Intrinsics& actual,
                            std::string_view label)
{
    require(actual.model == expected.model, std::string(label) + ": model differs");
    require(actual.fx == expected.fx && actual.fy == expected.fy &&
                actual.cx == expected.cx && actual.cy == expected.cy &&
                actual.k1 == expected.k1 && actual.k2 == expected.k2 &&
                actual.p1 == expected.p1 && actual.p2 == expected.p2 &&
                actual.k3 == expected.k3,
            std::string(label) + ": intrinsics differ after round trip");
}

[[nodiscard]] ColmapModel exportAndImport(const SfmModel& model,
                                          const std::vector<ImageFeatures>& features,
                                          const std::filesystem::path& directory)
{
    (void)arcmesh::sfm::writeColmapTextModel(model, features, directory);
    return arcmesh::loadColmapTextModel(directory);
}

template <class Action>
void expectExportThrow(Action action, const std::filesystem::path& directory,
                       std::string_view label)
{
    bool threw = false;
    try {
        action();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw, std::string(label) + ": export must refuse");
    require(!std::filesystem::exists(directory / "cameras.txt"),
            std::string(label) + ": refusal must not leave a cameras.txt behind");
}

// Supported defaults: byte-identical records, exact intrinsics, equivalent projection.
void testSupportedDefaults()
{
    {
        TempDir temp;
        const Intrinsics intrinsics = pinholeIntrinsics();
        const ColmapModel imported =
            exportAndImport(baseModel(intrinsics), baseFeatures(), temp.path());
        require(camerasLine(temp.path()) == "1 PINHOLE 640 480 500 520.5 319.75 240.25",
                "PINHOLE default record must be byte-identical");
        const Intrinsics& roundTripped = imported.cameras.at(1).intrinsics;
        requireIntrinsicsExact(intrinsics, roundTripped, "PINHOLE");
        requireProjectionEquivalent(intrinsics, roundTripped, "PINHOLE");
    }
    {
        TempDir temp;
        const Intrinsics intrinsics = radialIntrinsics(-0.25, 0.0);
        const ColmapModel imported =
            exportAndImport(baseModel(intrinsics), baseFeatures(), temp.path());
        require(camerasLine(temp.path()) ==
                    "1 RADIAL 640 480 500 319.75 240.25 -0.25 0",
                "RADIAL k1-only default record must be byte-identical");
        requireIntrinsicsExact(intrinsics, imported.cameras.at(1).intrinsics, "RADIAL k1");
        requireProjectionEquivalent(intrinsics, imported.cameras.at(1).intrinsics, "RADIAL k1");
    }
    {
        TempDir temp;
        const Intrinsics intrinsics = radialIntrinsics(-0.25, 0.03125);
        const ColmapModel imported =
            exportAndImport(baseModel(intrinsics), baseFeatures(), temp.path());
        require(camerasLine(temp.path()) ==
                    "1 RADIAL 640 480 500 319.75 240.25 -0.25 0.03125",
                "RADIAL k1+k2 default record must be byte-identical");
        requireIntrinsicsExact(intrinsics, imported.cameras.at(1).intrinsics, "RADIAL k1+k2");
        requireProjectionEquivalent(intrinsics, imported.cameras.at(1).intrinsics,
                                    "RADIAL k1+k2");
    }
    std::cout << "PASS supported defaults (PINHOLE/RADIAL byte identity + round trip)\n";
}

// k2 must survive even when k1 is exactly zero; the record selector must look at
// every effective distortion coefficient, not k1 alone.
void testK2WithoutK1()
{
    TempDir temp;
    const Intrinsics intrinsics = radialIntrinsics(0.0, 0.03125);
    const ColmapModel imported =
        exportAndImport(baseModel(intrinsics), baseFeatures(), temp.path());
    require(camerasLine(temp.path()).rfind("1 RADIAL ", 0) == 0,
            "k1 == 0 with k2 != 0 must export RADIAL, got: " + camerasLine(temp.path()));
    requireIntrinsicsExact(intrinsics, imported.cameras.at(1).intrinsics, "k2-only RADIAL");
    requireProjectionEquivalent(intrinsics, imported.cameras.at(1).intrinsics, "k2-only RADIAL");
    std::cout << "PASS k2 preserved when k1 == 0\n";
}

// Zero distortion in a radialTangential record projects exactly like PINHOLE and
// has always been exported as PINHOLE; keep that output.
void testZeroDistortionRadial()
{
    TempDir temp;
    const Intrinsics intrinsics = radialIntrinsics(0.0, 0.0);
    const ColmapModel imported =
        exportAndImport(baseModel(intrinsics), baseFeatures(), temp.path());
    require(camerasLine(temp.path()) == "1 PINHOLE 640 480 500 500 319.75 240.25",
            "zero-distortion radial must keep the PINHOLE record");
    requireProjectionEquivalent(intrinsics, imported.cameras.at(1).intrinsics,
                                "zero-distortion radial");
    std::cout << "PASS zero-distortion radial stays PINHOLE (projection equivalent)\n";
}

// A pinhole record ignores distortion fields when projecting, so exporting it as
// PINHOLE is projection-equivalent even if stale coefficients are present.
void testPinholeWithStaleDistortionFields()
{
    TempDir temp;
    Intrinsics intrinsics = pinholeIntrinsics();
    intrinsics.k1 = -0.25;
    intrinsics.k2 = 0.03125;
    const ColmapModel imported =
        exportAndImport(baseModel(intrinsics), baseFeatures(), temp.path());
    require(camerasLine(temp.path()).rfind("1 PINHOLE ", 0) == 0,
            "pinhole model must export PINHOLE");
    requireProjectionEquivalent(intrinsics, imported.cameras.at(1).intrinsics,
                                "pinhole with stale distortion fields");
    std::cout << "PASS pinhole with stale distortion fields is projection equivalent\n";
}

// Tangential terms and asymmetric focals are representable exactly through the
// OPENCV record the importer already supports; they must not be dropped/refused.
void testTangentialAndAsymmetricFocal()
{
    {
        TempDir temp;
        Intrinsics intrinsics = radialIntrinsics(-0.25, 0.03125);
        intrinsics.fy = 510.25;
        intrinsics.p1 = 0.001953125;
        intrinsics.p2 = -0.0009765625;
        const ColmapModel imported =
            exportAndImport(baseModel(intrinsics), baseFeatures(), temp.path());
        require(camerasLine(temp.path()) ==
                    "1 OPENCV 640 480 500 510.25 319.75 240.25 -0.25 0.03125 0.001953125 "
                    "-0.0009765625",
                "tangential record must be exact OPENCV, got: " + camerasLine(temp.path()));
        requireIntrinsicsExact(intrinsics, imported.cameras.at(1).intrinsics, "OPENCV");
        requireProjectionEquivalent(intrinsics, imported.cameras.at(1).intrinsics, "OPENCV");
    }
    {
        TempDir temp;
        Intrinsics intrinsics = radialIntrinsics(-0.25, 0.0);
        intrinsics.fy = 510.25;
        const ColmapModel imported =
            exportAndImport(baseModel(intrinsics), baseFeatures(), temp.path());
        require(camerasLine(temp.path()).rfind("1 OPENCV ", 0) == 0,
                "fx != fy with distortion must export OPENCV, got: " + camerasLine(temp.path()));
        requireIntrinsicsExact(intrinsics, imported.cameras.at(1).intrinsics, "asymmetric RADIAL");
        requireProjectionEquivalent(intrinsics, imported.cameras.at(1).intrinsics,
                                    "asymmetric RADIAL");
    }
    std::cout << "PASS tangential/asymmetric focal round trip via OPENCV\n";
}

// The shared record is taken from the first registered image, not from
// images.front(): an unregistered front image with different dimensions and
// intrinsics must neither poison the record nor block the export.
void testUnregisteredFrontImage()
{
    TempDir temp;
    const Intrinsics registered = radialIntrinsics(-0.25, 0.03125);
    Intrinsics frontIntrinsics = registered;
    frontIntrinsics.fx = 999.0;
    frontIntrinsics.fy = 999.0;
    SfmModel model;
    model.images.push_back(makeImage(1, "img1.png", false, frontIntrinsics, 320, 240));
    model.images.push_back(makeImage(2, "img2.png", true, registered));
    model.images.push_back(makeImage(3, "img3.png", true, registered));
    SfmPoint point;
    point.position = {0.1, 0.2, 3.0};
    point.observations = {TrackObservation{2, 0}, TrackObservation{3, 0}};
    model.points.push_back(point);
    const ColmapModel imported = exportAndImport(model, baseFeatures(), temp.path());
    require(camerasLine(temp.path()) ==
                "1 RADIAL 640 480 500 319.75 240.25 -0.25 0.03125",
            "record must come from the registered views, got: " + camerasLine(temp.path()));
    require(imported.images.size() == 2, "only registered views are exported");
    requireIntrinsicsExact(registered, imported.cameras.at(1).intrinsics, "unregistered front");
    requireProjectionEquivalent(registered, imported.cameras.at(1).intrinsics,
                                "unregistered front");
    std::cout << "PASS unregistered front image does not poison the shared record\n";
}

// With no registered image the historical exporter behavior (front camera
// record, no image records) is preserved. Such a model is not importable - the
// importer refuses an empty image list - which is pre-existing behavior outside
// this exporter's contract; production callers refuse before publishing instead.
void testNoRegisteredImages()
{
    TempDir temp;
    SfmModel model;
    model.images.push_back(makeImage(1, "img1.png", false, pinholeIntrinsics()));
    model.images.push_back(makeImage(2, "img2.png", false, pinholeIntrinsics()));
    (void)arcmesh::sfm::writeColmapTextModel(model, baseFeatures(), temp.path());
    require(camerasLine(temp.path()) == "1 PINHOLE 640 480 500 520.5 319.75 240.25",
            "no-registered fallback record must stay the front camera");
    require(std::filesystem::exists(temp.path() / "images.txt"),
            "images.txt must still be written");
    std::cout << "PASS no-registered fallback preserved\n";
}

void expectRefusal(const SfmModel& model, std::string_view label)
{
    TempDir temp;
    const std::vector<ImageFeatures> features = baseFeatures();
    const std::filesystem::path directory = temp.path() / "model";
    expectExportThrow([&] { (void)arcmesh::sfm::writeColmapTextModel(model, features, directory); },
                      directory, label);
}

void testRejections()
{
    // k3 has no representation in any camera model the importer accepts
    // (OPENCV stops at p1/p2; FULL_OPENCV is rejected on import), so a nonzero
    // k3 must be refused rather than silently dropped.
    {
        SfmModel model = baseModel(radialIntrinsics(-0.25, 0.03125));
        for (SfmImage& image : model.images) {
            image.camera.intrinsics.k3 = 0.0009765625;
        }
        expectRefusal(model, "nonzero k3");
    }
    // Heterogeneous registered intrinsics cannot share one camera record; the
    // front image's values must not silently overwrite the others.
    {
        SfmModel model = baseModel(pinholeIntrinsics());
        model.images[1].camera.intrinsics.fx = 501.0;
        expectRefusal(model, "heterogeneous fx");
    }
    {
        SfmModel model = baseModel(radialIntrinsics(-0.25, 0.0));
        model.images[2].camera.intrinsics.k1 = -0.5;
        expectRefusal(model, "heterogeneous k1");
    }
    {
        SfmModel model = baseModel(pinholeIntrinsics());
        model.images[1].camera.intrinsics.cx = 320.25;
        expectRefusal(model, "heterogeneous cx");
    }
    // Mixed registered dimensions were already refused; keep refusing, now
    // before any file is written.
    {
        SfmModel model = baseModel(pinholeIntrinsics());
        model.images[1].camera.width = 800;
        expectRefusal(model, "mixed registered dimensions");
    }
    // Non-finite / non-positive / unsupported intrinsics are refused instead of
    // being written for the importer to reject later.
    {
        Intrinsics intrinsics = pinholeIntrinsics();
        intrinsics.fx = std::numeric_limits<double>::quiet_NaN();
        expectRefusal(baseModel(intrinsics), "non-finite fx");
    }
    {
        Intrinsics intrinsics = pinholeIntrinsics();
        intrinsics.fy = 0.0;
        expectRefusal(baseModel(intrinsics), "zero fy");
    }
    {
        Intrinsics intrinsics = pinholeIntrinsics();
        intrinsics.model = static_cast<CameraModel>(99);
        expectRefusal(baseModel(intrinsics), "unsupported camera model enum");
    }
    std::cout << "PASS rejections (k3, heterogeneous, mixed dimensions, invalid)\n";
}

template <class Action>
void run(std::string_view name, Action action)
{
    action();
    std::cout << "PASS " << name << '\n';
}

} // namespace

int main()
{
    try {
        run("supported defaults", testSupportedDefaults);
        run("k2 without k1", testK2WithoutK1);
        run("zero-distortion radial", testZeroDistortionRadial);
        run("pinhole stale distortion", testPinholeWithStaleDistortionFields);
        run("tangential and asymmetric focal", testTangentialAndAsymmetricFocal);
        run("unregistered front image", testUnregisteredFrontImage);
        run("no registered images", testNoRegisteredImages);
        run("rejections", testRejections);
        std::cout << "All SfM camera export tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "SfM camera export test failed: " << error.what() << '\n';
        return 1;
    }
}
