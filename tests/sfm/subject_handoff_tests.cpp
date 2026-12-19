// Focused tests for the subject-to-dense handoff package. The public seam writes a copied
// model whose images.txt names match upright PNG files; these tests cover the happy path and
// the fail-closed cases that must never leave a partial handoff directory.

#include "image/encode.h"
#include "image/decode.h"
#include "sfm/subject_handoff.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using arcmesh::LinearImage;
using arcmesh::PngTransfer;
using arcmesh::readPng;
using arcmesh::writePng;
using arcmesh::sfm::ImageFeatures;
using arcmesh::sfm::SfmImage;
using arcmesh::sfm::SfmModel;
using arcmesh::sfm::SubjectHull;
using arcmesh::sfm::writeSubjectHandoff;

int failures = 0;

void expect(bool condition, const std::string& message)
{
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

struct Fixture {
    SfmModel model;
    std::vector<ImageFeatures> features;
    std::vector<SubjectHull> hulls;
};

[[nodiscard]] Fixture makeFixture(const std::vector<std::string>& names, std::uint32_t width,
                                  std::uint32_t height)
{
    Fixture fixture;
    for (std::size_t index = 0; index < names.size(); ++index) {
        const std::uint64_t id = index + 1;
        SfmImage image;
        image.id = id;
        image.name = names[index];
        image.registered = true;
        image.camera.id = 1;
        image.camera.width = width;
        image.camera.height = height;
        image.camera.intrinsics.fx = 50.0;
        image.camera.intrinsics.fy = 50.0;
        image.camera.intrinsics.cx = static_cast<double>(width) * 0.5;
        image.camera.intrinsics.cy = static_cast<double>(height) * 0.5;
        fixture.model.images.push_back(std::move(image));
        fixture.model.registeredCount = static_cast<std::uint32_t>(index + 1);

        ImageFeatures features;
        features.imageId = id;
        features.name = names[index];
        features.width = width;
        features.height = height;
        fixture.features.push_back(std::move(features));

        SubjectHull hull;
        hull.image = names[index];
        hull.points = {{8.0, 8.0}, {static_cast<double>(width) - 8.0, 8.0},
                       {static_cast<double>(width) - 8.0, static_cast<double>(height) - 8.0},
                       {8.0, static_cast<double>(height) - 8.0}};
        fixture.hulls.push_back(std::move(hull));
    }
    return fixture;
}

void writeSource(const std::filesystem::path& path, std::uint32_t width, std::uint32_t height)
{
    LinearImage image;
    image.width = width;
    image.height = height;
    image.rgba.assign(static_cast<std::size_t>(width) * height * 4, 1.0f);
    for (std::size_t index = 0; index < image.pixelCount(); ++index) {
        image.rgba[index * 4 + 0] = 0.2f;
        image.rgba[index * 4 + 1] = 0.4f;
        image.rgba[index * 4 + 2] = 0.6f;
        image.rgba[index * 4 + 3] = 1.0f;
    }
    writePng(path, image, PngTransfer::sRGB);
}

void testHappyPath(const std::filesystem::path& root)
{
    const auto source = root / "happy-source";
    const auto output = root / "happy-output";
    std::filesystem::create_directories(source);
    Fixture fixture = makeFixture({"a.png", "b.png"}, 64, 48);
    writeSource(source / "a.png", 64, 48);
    writeSource(source / "b.png", 64, 48);
    const auto report =
        writeSubjectHandoff(fixture.model, fixture.features, fixture.hulls, source, output, 3.0);
    expect(report.images == 2, "happy path writes two images");
    expect(std::filesystem::is_regular_file(output / "cameras.txt"), "happy cameras");
    expect(std::filesystem::is_regular_file(output / "images.txt"), "happy images model");
    expect(std::filesystem::is_regular_file(output / "points3D.txt"), "happy points");
    expect(std::filesystem::is_regular_file(output / "handoff.json"), "happy manifest");
    expect(std::filesystem::is_regular_file(output / "images" / "a.png"), "happy a.png");
    expect(std::filesystem::is_regular_file(output / "images" / "b.png"), "happy b.png");
    const std::string text = [&]() {
        std::ifstream input(output / "images.txt");
        return std::string(std::istreambuf_iterator<char>(input),
                           std::istreambuf_iterator<char>());
    }();
    expect(text.find("a.png") != std::string::npos && text.find("b.png") != std::string::npos,
           "handoff model names match files");
    const LinearImage decoded = readPng(output / "images" / "a.png");
    expect(decoded.width == 64 && decoded.height == 48, "handoff PNG keeps model dimensions");
}

void testMissingHullFailsClosed(const std::filesystem::path& root)
{
    const auto source = root / "missing-source";
    const auto output = root / "missing-output";
    std::filesystem::create_directories(source);
    Fixture fixture = makeFixture({"a.png", "b.png"}, 64, 48);
    writeSource(source / "a.png", 64, 48);
    writeSource(source / "b.png", 64, 48);
    fixture.hulls.resize(1);
    bool threw = false;
    try {
        (void)writeSubjectHandoff(fixture.model, fixture.features, fixture.hulls, source, output,
                                  3.0);
    } catch (const std::exception&) {
        threw = true;
    }
    expect(threw, "missing hull throws");
    expect(!std::filesystem::exists(output), "missing hull creates no output directory");
}

void testDegenerateHullFailsClosed(const std::filesystem::path& root)
{
    const auto source = root / "degenerate-source";
    const auto output = root / "degenerate-output";
    std::filesystem::create_directories(source);
    Fixture fixture = makeFixture({"a.png"}, 64, 48);
    writeSource(source / "a.png", 64, 48);
    fixture.hulls[0].points.resize(2);
    bool threw = false;
    try {
        (void)writeSubjectHandoff(fixture.model, fixture.features, fixture.hulls, source, output,
                                  3.0);
    } catch (const std::exception&) {
        threw = true;
    }
    expect(threw, "degenerate hull throws");
    expect(!std::filesystem::exists(output), "degenerate hull creates no output directory");
}

void testCollisionFailsClosed(const std::filesystem::path& root)
{
    const auto source = root / "collision-source";
    const auto output = root / "collision-output";
    std::filesystem::create_directories(source);
    Fixture fixture = makeFixture({"a.png", "a.jpg"}, 64, 48);
    writeSource(source / "a.png", 64, 48);
    std::ofstream(source / "a.jpg") << "not an image";
    bool threw = false;
    try {
        (void)writeSubjectHandoff(fixture.model, fixture.features, fixture.hulls, source, output,
                                  3.0);
    } catch (const std::exception&) {
        threw = true;
    }
    expect(threw, "same-stem collision throws");
    expect(!std::filesystem::exists(output), "collision creates no output directory");
}

void testCaseCollisionFailsClosed(const std::filesystem::path& root)
{
    const auto source = root / "case-collision-source";
    const auto output = root / "case-collision-output";
    std::filesystem::create_directories(source);
    Fixture fixture = makeFixture({"a.png", "A.PNG"}, 64, 48);
    writeSource(source / "a.png", 64, 48);
    bool threw = false;
    try {
        (void)writeSubjectHandoff(fixture.model, fixture.features, fixture.hulls, source, output,
                                  3.0);
    } catch (const std::exception&) {
        threw = true;
    }
    expect(threw, "case-folded PNG collision throws");
    expect(!std::filesystem::exists(output), "case collision creates no output directory");
}

void testDecodeFailureFailsClosed(const std::filesystem::path& root)
{
    const auto source = root / "decode-source";
    const auto output = root / "decode-output";
    std::filesystem::create_directories(source);
    Fixture fixture = makeFixture({"a.png", "b.jpg"}, 64, 48);
    writeSource(source / "a.png", 64, 48);
    std::ofstream(source / "b.jpg") << "not an image";
    bool threw = false;
    try {
        (void)writeSubjectHandoff(fixture.model, fixture.features, fixture.hulls, source, output,
                                  3.0);
    } catch (const std::exception&) {
        threw = true;
    }
    expect(threw, "decode failure throws");
    expect(!std::filesystem::exists(output), "decode failure cleans the handoff directory");
}

void testDimensionMismatchFailsClosed(const std::filesystem::path& root)
{
    const auto source = root / "dimension-source";
    const auto output = root / "dimension-output";
    std::filesystem::create_directories(source);
    Fixture fixture = makeFixture({"a.png"}, 32, 24);
    writeSource(source / "a.png", 64, 48);
    bool threw = false;
    try {
        (void)writeSubjectHandoff(fixture.model, fixture.features, fixture.hulls, source, output,
                                  3.0);
    } catch (const std::exception&) {
        threw = true;
    }
    expect(threw, "oriented dimension mismatch throws");
    expect(!std::filesystem::exists(output), "dimension mismatch creates no output directory");
}

void testForegroundMaskHandoff(const std::filesystem::path& root)
{
    const auto source = root / "mask-source";
    const auto output = root / "mask-output";
    std::filesystem::create_directories(source);
    Fixture fixture = makeFixture({"a.png", "b.png"}, 64, 48);
    writeSource(source / "a.png", 64, 48);
    writeSource(source / "b.png", 64, 48);
    fixture.hulls.clear(); // foreground masks replace the sparse-point hulls
    std::vector<std::vector<std::uint8_t>> masks(
        2, std::vector<std::uint8_t>(64 * 48, 0));
    for (std::uint32_t y = 15; y < 33; ++y) {
        for (std::uint32_t x = 20; x < 44; ++x) {
            for (auto& mask : masks) {
                mask[static_cast<std::size_t>(y) * 64 + x] = 1;
            }
        }
    }
    const auto report = writeSubjectHandoff(fixture.model, fixture.features, fixture.hulls,
                                            source, output, 3.0, &masks);
    expect(report.images == 2, "foreground-mask happy path writes two images");
    expect(std::filesystem::is_regular_file(output / "handoff.json"), "mask manifest written");
    const std::string manifest = [&]() {
        std::ifstream input(output / "handoff.json");
        return std::string(std::istreambuf_iterator<char>(input),
                           std::istreambuf_iterator<char>());
    }();
    expect(manifest.find("\"mask_source\":\"foreground_mask\"") != std::string::npos,
           "manifest records the foreground-mask source");
    const LinearImage decoded = readPng(output / "images" / "a.png");
    expect(decoded.width == 64 && decoded.height == 48, "mask handoff keeps dimensions");
    const auto pixel = [&](std::uint32_t x, std::uint32_t y) {
        const std::size_t index = (static_cast<std::size_t>(y) * 64 + x) * 4;
        return decoded.rgba[index + 0] + decoded.rgba[index + 1] + decoded.rgba[index + 2];
    };
    // Original source colour is (0.2, 0.4, 0.6) linear; outside the dilated mask is black.
    expect(pixel(32, 24) > 0.5f, "foreground pixel is preserved");
    expect(pixel(18, 24) > 0.5f, "three-pixel margin keeps a pixel just outside the mask");
    expect(pixel(14, 24) <= 1e-6f, "far background pixel is zeroed");
    expect(pixel(0, 0) <= 1e-6f, "corner background pixel is zeroed");
}

void testForegroundMaskFailuresFailClosed(const std::filesystem::path& root)
{
    const auto source = root / "mask-fail-source";
    std::filesystem::create_directories(source);
    Fixture fixture = makeFixture({"a.png", "b.png"}, 64, 48);
    writeSource(source / "a.png", 64, 48);
    writeSource(source / "b.png", 64, 48);
    fixture.hulls.clear();

    auto expectFailure = [&](const std::string& name,
                             const std::vector<std::vector<std::uint8_t>>& masks) {
        const auto output = root / name;
        bool threw = false;
        try {
            (void)writeSubjectHandoff(fixture.model, fixture.features, fixture.hulls, source,
                                      output, 3.0, &masks);
        } catch (const std::exception&) {
            threw = true;
        }
        expect(threw, name + " throws");
        expect(!std::filesystem::exists(output), name + " leaves no output directory");
    };
    std::vector<std::vector<std::uint8_t>> wrongCount(
        1, std::vector<std::uint8_t>(64 * 48, 1));
    expectFailure("mask-count-output", wrongCount);
    std::vector<std::vector<std::uint8_t>> wrongSize(
        2, std::vector<std::uint8_t>(64 * 47, 1));
    expectFailure("mask-size-output", wrongSize);
    std::vector<std::vector<std::uint8_t>> empty(
        2, std::vector<std::uint8_t>(64 * 48, 0));
    expectFailure("mask-empty-output", empty);
    // Neither hulls nor masks: must still fail closed.
    const auto output = root / "mask-nohandoff-output";
    bool threw = false;
    try {
        (void)writeSubjectHandoff(fixture.model, fixture.features, fixture.hulls, source, output,
                                  3.0);
    } catch (const std::exception&) {
        threw = true;
    }
    expect(threw, "empty hulls without masks throw");
    expect(!std::filesystem::exists(output), "empty hulls without masks create no output");
}

} // namespace

int main()
{
    const auto root = std::filesystem::temp_directory_path() /
                      ("arcmesh_subject_handoff_" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(root);
    try {
        testHappyPath(root);
        testMissingHullFailsClosed(root);
        testDegenerateHullFailsClosed(root);
        testCollisionFailsClosed(root);
        testCaseCollisionFailsClosed(root);
        testDecodeFailureFailsClosed(root);
        testDimensionMismatchFailsClosed(root);
        testForegroundMaskHandoff(root);
        testForegroundMaskFailuresFailClosed(root);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    std::error_code cleanupEc;
    std::filesystem::remove_all(root, cleanupEc);
    if (failures == 0) {
        std::cout << "subject-handoff tests passed\n";
    }
    return failures == 0 ? 0 : 1;
}
