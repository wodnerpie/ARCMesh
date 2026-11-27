#include "colmap/diagnostics.h"
#include "colmap/model.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using arcmesh::ColmapModel;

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

template <class Error, class Action>
void expectThrow(Action action, std::string_view message)
{
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(std::string(message));
}

template <class Action>
void expectModelError(Action action, std::string_view text)
{
    try {
        action();
    } catch (const std::exception& error) {
        if (std::string_view(error.what()).find(text) == std::string_view::npos) {
            throw std::runtime_error(std::string("Wrong model error: ") + error.what());
        }
        return;
    }
    throw std::runtime_error("Expected COLMAP model error.");
}

class TempDir {
public:
    TempDir()
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = std::filesystem::temp_directory_path() /
                ("arcmesh-colmap-" + std::to_string(stamp));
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

void writeFile(const std::filesystem::path& path, std::string_view text)
{
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Cannot write test file: " + path.string());
    }
    output << text;
    if (!output) {
        throw std::runtime_error("Cannot write test file: " + path.string());
    }
}

void writeBasicModel(const std::filesystem::path& directory)
{
    std::filesystem::create_directories(directory);
    writeFile(directory / "cameras.txt",
              "# Camera list\n"
              "1 PINHOLE 640 480 500 500 320 240\n"
              "2 SIMPLE_RADIAL 640 480 500 320 240 -0.1\n");
    writeFile(directory / "images.txt",
              "# Image list\n"
              "10 1 0 0 0 0 0 0 1 a.png\n"
              "325 237.5 100\n"
              "11 1 0 0 0 0 0 0 1 b.png\n"
              "325 237.5 100\n"
              "12 1 0 0 0 0 0 0 2 c.png\n"
              "344.9921875 252.49609375 101\n");
    writeFile(directory / "points3D.txt",
              "# Points\n"
              "100 0.02 -0.01 2 10 20 30 0 10 0 11 0\n"
              "101 0.1 0.05 2 1 2 3 0 12 0\n");
}

void testQuaternion()
{
    const auto identity = arcmesh::quaternionToRotation(1.0, 0.0, 0.0, 0.0);
    for (std::size_t index = 0; index < 9; ++index) {
        requireNear(identity.m[index], arcmesh::identity3().m[index], 1e-15,
                    "Identity quaternion.");
    }
    const double half = std::sqrt(0.5);
    const auto quarter = arcmesh::quaternionToRotation(half, 0.0, 0.0, half);
    const auto rotated = quarter * arcmesh::Vec3{1.0, 0.0, 0.0};
    requireNear(rotated.x, 0.0, 1e-12, "Quaternion Z rotation x.");
    requireNear(rotated.y, 1.0, 1e-12, "Quaternion Z rotation y.");
    requireNear(rotated.z, 0.0, 1e-12, "Quaternion Z rotation z.");
    expectThrow<std::invalid_argument>(
        [] { (void)arcmesh::quaternionToRotation(0.0, 0.0, 0.0, 0.0); },
        "Zero quaternion must be rejected.");
}

void testBasicModel()
{
    TempDir temp;
    writeBasicModel(temp.path());
    const auto model = arcmesh::loadColmapTextModel(temp.path());
    require(model.cameras.size() == 2, "Camera count.");
    require(model.images.size() == 3, "Image count.");
    require(model.points.size() == 2, "Point count.");
    requireNear(model.cameras.at(1).intrinsics.cx, 319.5, 1e-12, "COLMAP corner-to-center cx.");
    requireNear(model.cameras.at(1).intrinsics.cy, 239.5, 1e-12, "COLMAP corner-to-center cy.");
    requireNear(model.cameras.at(2).intrinsics.k1, -0.1, 1e-12, "COLMAP radial coefficient.");
    require(model.images.at(10).points2D.size() == 1, "Image observation count.");
    require(model.images.at(10).name == "a.png", "Image name.");
    require(model.points.at(100).track.size() == 2, "Track length.");

    const auto camera = arcmesh::cameraForImage(model, model.images.at(10));
    const auto projected = arcmesh::project(camera, model.points.at(100).position);
    require(projected.valid, "Model point must project.");
    requireNear(projected.u, 324.5, 1e-12, "Pinhole reprojection u.");
    requireNear(projected.v, 237.0, 1e-12, "Pinhole reprojection v.");

    const auto diagnostics = arcmesh::diagnoseColmapModel(model);
    require(diagnostics.cameraCount == 2 && diagnostics.imageCount == 3 &&
                diagnostics.pointCount == 2,
            "Diagnostic counts.");
    require(diagnostics.observationCount == 3 && diagnostics.associatedObservationCount == 3,
            "Diagnostic observation counts.");
    require(diagnostics.trackEntryCount == 3, "Diagnostic track count.");
    require(diagnostics.minTrackLength == 1 && diagnostics.maxTrackLength == 2,
            "Diagnostic track length bounds.");
    requireNear(diagnostics.meanTrackLength, 1.5, 1e-12, "Diagnostic mean track length.");
    require(diagnostics.reprojectionCount == 3, "Diagnostic reprojection count.");
    require(diagnostics.invalidProjectionCount == 0, "Diagnostic invalid count.");
    requireNear(diagnostics.meanReprojectionErrorPx, 0.0, 1e-9, "Mean reprojection.");
    requireNear(diagnostics.maxReprojectionErrorPx, 0.0, 1e-9, "Max reprojection.");
    require(diagnostics.colmapErrorPointCount == 2, "COLMAP error comparison count.");
    requireNear(diagnostics.meanAbsoluteColmapErrorDifferencePx, 0.0, 1e-9,
                "COLMAP error difference.");
    require(diagnostics.cameras.size() == 2, "Per-camera diagnostics count.");
    require(diagnostics.cameras[0].cameraId == 1 && diagnostics.cameras[0].imageCount == 2,
            "Camera 1 usage.");
    require(diagnostics.cameras[1].cameraId == 2 && diagnostics.cameras[1].imageCount == 1,
            "Camera 2 usage.");
    require(diagnostics.imageFiles.empty(), "No image checks without a directory.");
}

void testImageChecks()
{
    TempDir temp;
    const auto modelDir = temp.path() / "model";
    const auto imageDir = temp.path() / "images";
    std::filesystem::create_directories(modelDir);
    std::filesystem::create_directories(imageDir);
    writeFile(modelDir / "cameras.txt", "1 PINHOLE 7 5 10 10 3.5 2.5\n");
    writeFile(modelDir / "images.txt", "1 1 0 0 0 0 0 0 1 odd.png\n3.5 2.5 1\n");
    writeFile(modelDir / "points3D.txt", "1 0 0 1 0 0 0 0 1 0\n");
    std::filesystem::copy_file(std::filesystem::path(ARCMESH_IMAGE_FIXTURE_DIR) / "odd.png",
                               imageDir / "odd.png");
    const auto model = arcmesh::loadColmapTextModel(modelDir);
    const auto diagnostics = arcmesh::diagnoseColmapModel(model, imageDir);
    require(diagnostics.imageFiles.size() == 1, "Image check count.");
    const auto& check = diagnostics.imageFiles[0];
    require(check.exists && check.probed, "Image must exist and probe.");
    require(check.width == 7 && check.height == 5 && check.dimensionsMatch,
            "Image dimensions must match the camera.");
    require(check.error.empty(), "Valid image must not report an error.");

    require(arcmesh::isSafeRelativeImageName("sub/a.png"), "Safe relative name.");
    require(!arcmesh::isSafeRelativeImageName("../a.png"), "Parent traversal rejected.");
    require(!arcmesh::isSafeRelativeImageName("C:/a.png"), "Drive path rejected.");
    require(!arcmesh::isSafeRelativeImageName("/a.png"), "Absolute path rejected.");
    require(!arcmesh::isSafeRelativeImageName("a/../b.png"), "Nested traversal rejected.");
    require(arcmesh::resolveImagePath(imageDir, "odd.png").filename() == "odd.png",
            "Safe image path resolution.");
}

void testDuplicateTrackImageEntries()
{
    TempDir temp;
    writeFile(temp.path() / "cameras.txt", "1 PINHOLE 640 480 500 500 320 240\n");
    writeFile(temp.path() / "images.txt",
              "1 1 0 0 0 0 0 0 1 a.png\n"
              "325 237.5 1 325 237.5 1\n");
    writeFile(temp.path() / "points3D.txt",
              "1 0.02 -0.01 2 1 2 3 0 1 0 1 1\n");
    const auto model = arcmesh::loadColmapTextModel(temp.path());
    require(model.points.at(1).track.size() == 2, "Repeated image track entries must be preserved.");
    const auto diagnostics = arcmesh::diagnoseColmapModel(model);
    require(diagnostics.duplicateTrackImageEntryCount == 1,
            "Repeated image track entries must be reported.");
    require(diagnostics.reprojectionCount == 2, "Both repeated observations must reproject.");
}

void testEmptyPointLine()
{
    TempDir temp;
    writeFile(temp.path() / "cameras.txt", "1 PINHOLE 7 5 10 10 3.5 2.5\n");
    writeFile(temp.path() / "images.txt", "1 1 0 0 0 0 0 0 1 empty.png\n\n");
    writeFile(temp.path() / "points3D.txt", "# no points\n");
    const auto model = arcmesh::loadColmapTextModel(temp.path());
    require(model.images.size() == 1 && model.images.at(1).points2D.empty(),
            "Empty POINTS2D line must be accepted.");
    require(model.points.empty(), "Empty point file must be accepted.");
    const auto diagnostics = arcmesh::diagnoseColmapModel(model);
    require(diagnostics.pointCount == 0 && diagnostics.observationCount == 0,
            "Empty model diagnostics.");
}

void testRejections()
{
    const auto make = [](const std::filesystem::path& directory, std::string cameras,
                          std::string images, std::string points) {
        std::filesystem::create_directories(directory);
        writeFile(directory / "cameras.txt", cameras);
        writeFile(directory / "images.txt", images);
        writeFile(directory / "points3D.txt", points);
    };
    const std::string camera = "1 PINHOLE 640 480 500 500 320 240\n";
    const std::string image = "1 1 0 0 0 0 0 0 1 a.png\n325 237.5 -1\n";
    const std::string points = "1 0 0 2 1 2 3 0 1 0\n";

    TempDir unsupported;
    make(unsupported.path(), "1 FULL_OPENCV 640 480 500 500 320 240 0 0 0 0 0 0\n",
         image, points);
    expectModelError([&] { (void)arcmesh::loadColmapTextModel(unsupported.path()); },
                     "Unsupported COLMAP camera model");

    TempDir wrongParams;
    make(wrongParams.path(), "1 PINHOLE 640 480 500 500 320\n", image, points);
    expectModelError([&] { (void)arcmesh::loadColmapTextModel(wrongParams.path()); },
                     "expects 4");

    TempDir duplicate;
    make(duplicate.path(), camera + camera, image, points);
    expectModelError([&] { (void)arcmesh::loadColmapTextModel(duplicate.path()); },
                     "Duplicate CAMERA_ID");

    TempDir missingCamera;
    make(missingCamera.path(), camera,
         "1 1 0 0 0 0 0 0 99 a.png\n325 237.5 -1\n", "# no points\n");
    expectModelError([&] { (void)arcmesh::loadColmapTextModel(missingCamera.path()); },
                     "unknown CAMERA_ID");

    TempDir zeroQuaternion;
    make(zeroQuaternion.path(), camera,
         "1 0 0 0 0 0 0 0 1 a.png\n325 237.5 -1\n", "# no points\n");
    expectModelError([&] { (void)arcmesh::loadColmapTextModel(zeroQuaternion.path()); },
                     "zero norm");

    TempDir malformed;
    make(malformed.path(), camera, "1 1 0 0 0 0 0 0 1 a.png\n325 237.5\n", "# no points\n");
    expectModelError([&] { (void)arcmesh::loadColmapTextModel(malformed.path()); },
                     "Malformed POINTS2D");

    TempDir unsafeName;
    make(unsafeName.path(), camera,
         "1 1 0 0 0 0 0 0 1 ../a.png\n325 237.5 -1\n", "# no points\n");
    expectModelError([&] { (void)arcmesh::loadColmapTextModel(unsafeName.path()); },
                     "Image name must be relative");

    TempDir dangling;
    make(dangling.path(), camera, "1 1 0 0 0 0 0 0 1 a.png\n325 237.5 99\n", "# no points\n");
    expectModelError([&] { (void)arcmesh::loadColmapTextModel(dangling.path()); },
                     "unknown POINT3D_ID");

    TempDir badIndex;
    make(badIndex.path(), camera, image, "1 0 0 2 1 2 3 0 1 5\n");
    expectModelError([&] { (void)arcmesh::loadColmapTextModel(badIndex.path()); },
                     "outside image");

    TempDir mismatch;
    make(mismatch.path(), camera, image, "1 0 0 2 1 2 3 0 1 0\n");
    expectModelError([&] { (void)arcmesh::loadColmapTextModel(mismatch.path()); },
                     "does not match");

    TempDir binary;
    writeFile(binary.path() / "cameras.bin", "binary");
    expectModelError([&] { (void)arcmesh::loadColmapTextModel(binary.path()); },
                     "Binary COLMAP models are not supported");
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
        run("quaternion", testQuaternion);
        run("basic model and diagnostics", testBasicModel);
        run("image checks", testImageChecks);
        run("duplicate track image entries", testDuplicateTrackImageEntries);
        run("empty points line", testEmptyPointLine);
        run("rejections", testRejections);
        std::cout << "All COLMAP model tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "COLMAP model test failed: " << error.what() << '\n';
        return 1;
    }
}
