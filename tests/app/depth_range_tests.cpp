// Regression for the photos workflow's full-cloud depth range.
//
// The historical range projects only the reference image's own sparse track
// points. Those tracks cluster on the well-matched central surface, so on a
// full-surround object they describe a thin band around the front and clip the
// silhouette. The cloud policy projects every sparse model point into the view
// and takes robust quantiles. This test pins both behaviours on the same model:
// the historical policy must stay narrow and unchanged by default, and the
// cloud policy must cover the wide surface.

#include "app/dense_common.h"
#include "colmap/model.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::ColmapCamera;
using arcmesh::ColmapImage;
using arcmesh::ColmapModel;
using arcmesh::ColmapObservation;
using arcmesh::ColmapPoint3D;
using arcmesh::app::dense::DepthRangePolicy;
using arcmesh::Vec3;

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

struct Fixture {
    ColmapModel model;
    ColmapImage reference;
};

Fixture makeFixture()
{
    Fixture fixture;
    ColmapCamera camera;
    camera.id = 1;
    camera.model = "PINHOLE";
    camera.width = 100;
    camera.height = 100;
    camera.params = {100.0, 100.0, 50.0, 50.0};
    camera.intrinsics.model = arcmesh::CameraModel::pinhole;
    camera.intrinsics.fx = 50.0;
    camera.intrinsics.fy = 50.0;
    camera.intrinsics.cx = 50.0;
    camera.intrinsics.cy = 50.0;
    fixture.model.cameras.emplace(camera.id, camera);

    fixture.reference.id = 1;
    fixture.reference.cameraId = 1;
    fixture.reference.name = "reference.png";

    std::uint64_t pointId = 1;
    // Observed tracks: a narrow, central front band at z in [5, 5.5].
    for (int row = 0; row < 8; ++row) {
        for (int column = 0; column < 5; ++column) {
            const double z = 5.0 + 0.05 * row;
            const double u = 35.0 + 7.5 * column;
            const double v = 25.0 + 6.0 * row;
            ColmapPoint3D point;
            point.id = pointId;
            point.position = {(u - 50.0) * z / camera.intrinsics.fx,
                              (v - 50.0) * z / camera.intrinsics.fy, z};
            point.track.push_back({fixture.reference.id,
                                   static_cast<std::uint32_t>(fixture.reference.points2D.size())});
            fixture.reference.points2D.push_back({{u, v}, pointId,
                                                  static_cast<std::uint32_t>(
                                                      fixture.reference.points2D.size())});
            fixture.model.points.emplace(point.id, point);
            ++pointId;
        }
    }

    // Unobserved sparse points across the full visible frustum, z in [3, 9].
    // They are part of the model cloud but do not belong to this image's tracks.
    for (int depthIndex = 0; depthIndex < 7; ++depthIndex) {
        const double z = 3.0 + depthIndex;
        for (int sample = 0; sample < 5; ++sample) {
            const double u = 10.0 + 20.0 * sample;
            const double v = 10.0 + 20.0 * ((depthIndex + sample) % 5);
            ColmapPoint3D point;
            point.id = pointId;
            point.position = {(u - 50.0) * z / camera.intrinsics.fx,
                              (v - 50.0) * z / camera.intrinsics.fy, z};
            fixture.model.points.emplace(point.id, point);
            ++pointId;
        }
    }
    fixture.model.images.emplace(fixture.reference.id, fixture.reference);
    return fixture;
}

void run()
{
    const Fixture fixture = makeFixture();

    bool fromSparse = false;
    const arcmesh::DepthRange legacy = arcmesh::app::dense::resolveDepthRange(
        fixture.model, fixture.reference, 0.0, 0.0, fromSparse);
    require(fromSparse, "legacy range is marked as sparse-derived");
    require(legacy.sampleCount == 40,
            "legacy range samples only the reference image's own tracks");
    require(legacy.minDepth > 4.7 && legacy.maxDepth < 5.9,
            "legacy range is the narrow central track band");

    const arcmesh::DepthRange cloud = arcmesh::app::dense::resolveDepthRange(
        fixture.model, fixture.reference, 0.0, 0.0, fromSparse,
        DepthRangePolicy::CloudQuantile);
    require(fromSparse, "cloud range is marked as sparse-derived");
    require(cloud.sampleCount > legacy.sampleCount,
            "cloud range samples the whole sparse cloud");
    require(cloud.minDepth < 4.0,
            "cloud range reaches the near part of the object");
    require(cloud.maxDepth > 7.0,
            "cloud range reaches the far part of the object");
    require(cloud.minDepth < legacy.minDepth && cloud.maxDepth > legacy.maxDepth,
            "cloud range strictly contains the legacy range on this fixture");

    // Explicit bounds keep precedence under either policy.
    const arcmesh::DepthRange explicitRange = arcmesh::app::dense::resolveDepthRange(
        fixture.model, fixture.reference, 2.0, 10.0, fromSparse,
        DepthRangePolicy::CloudQuantile);
    require(!fromSparse, "explicit bounds are not labelled sparse-derived");
    requireNear(explicitRange.minDepth, 2.0, 1e-12, "explicit minimum is preserved");
    requireNear(explicitRange.maxDepth, 10.0, 1e-12, "explicit maximum is preserved");

    // The choice is deterministic.
    const arcmesh::DepthRange repeat = arcmesh::app::dense::resolveDepthRange(
        fixture.model, fixture.reference, 0.0, 0.0, fromSparse,
        DepthRangePolicy::CloudQuantile);
    require(repeat.minDepth == cloud.minDepth && repeat.maxDepth == cloud.maxDepth &&
                repeat.sampleCount == cloud.sampleCount,
            "cloud range is deterministic");

    // No usable cloud is a named failure, not a silent zero range.
    Fixture empty = fixture;
    empty.model.points.clear();
    empty.reference.points2D.clear();
    empty.model.images[empty.reference.id] = empty.reference;
    bool threw = false;
    try {
        static_cast<void>(arcmesh::app::dense::resolveDepthRange(
            empty.model, empty.reference, 0.0, 0.0, fromSparse,
            DepthRangePolicy::CloudQuantile));
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, "an empty sparse cloud is refused with an exception");

    std::cout << "legacy [" << legacy.minDepth << ", " << legacy.maxDepth << "], cloud ["
              << cloud.minDepth << ", " << cloud.maxDepth << "] across "
              << cloud.sampleCount << " points\n";
}

} // namespace

int main()
{
    try {
        run();
        std::cout << "All depth-range tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Depth-range test failed: " << error.what() << '\n';
        return 1;
    }
}
