#include "geometry/surface_placement.h"

#include "geometry/marching_cubes.h"
#include "geometry/mesh_audit.h"
#include "testkit/sweep_scene.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using arcmesh::Camera;
using arcmesh::Mesh;
using arcmesh::PlacementDepthView;
using arcmesh::SurfacePlacementOptions;
using arcmesh::SurfacePlacementStats;
using arcmesh::SweepPixel;

void require(bool condition, std::string_view message)
{
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

Mesh makePlane(double z)
{
    Mesh mesh;
    constexpr int side = 5;
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            arcmesh::MeshVertex vertex;
            vertex.position = {-0.4 + 0.2 * x, -0.4 + 0.2 * y, z};
            vertex.normal = {0.0, 0.0, 1.0};
            vertex.confidence = 1.0f;
            mesh.vertices.push_back(vertex);
        }
    }
    for (int y = 0; y < side - 1; ++y) {
        for (int x = 0; x < side - 1; ++x) {
            const std::uint32_t a = static_cast<std::uint32_t>(y * side + x);
            mesh.triangles.push_back({a, a + 1, a + side});
            mesh.triangles.push_back({a + 1, a + side + 1, a + side});
        }
    }
    return mesh;
}

std::vector<SweepPixel> makeDepth(std::uint32_t width, std::uint32_t height, double depth)
{
    std::vector<SweepPixel> pixels(static_cast<std::size_t>(width) * height);
    for (SweepPixel& pixel : pixels) {
        pixel.depth = depth;
        pixel.inverseDepth = 1.0 / depth;
        pixel.valid = true;
        pixel.support = 2;
    }
    return pixels;
}

struct ViewSet {
    std::vector<Camera> cameras;
    std::vector<std::vector<SweepPixel>> maps;
    std::vector<PlacementDepthView> views;
};

Camera cameraAt(std::uint64_t id, const arcmesh::Vec3& center)
{
    Camera camera;
    camera.id = id;
    camera.width = arcmesh::testkit::kWidth;
    camera.height = arcmesh::testkit::kHeight;
    camera.intrinsics.model = arcmesh::CameraModel::pinhole;
    camera.intrinsics.fx = arcmesh::testkit::kFocal;
    camera.intrinsics.fy = arcmesh::testkit::kFocal;
    camera.intrinsics.cx = arcmesh::testkit::kCx;
    camera.intrinsics.cy = arcmesh::testkit::kCy;
    camera.worldToCamera.translation = {-center.x, -center.y, -center.z};
    return camera;
}

ViewSet makeViews(const std::vector<arcmesh::Vec3>& centers, double planeZ)
{
    ViewSet set;
    for (std::size_t index = 0; index < centers.size(); ++index) {
        set.cameras.push_back(cameraAt(index + 1, centers[index]));
        const double depth = planeZ - centers[index].z;
        set.maps.push_back(makeDepth(set.cameras.back().width, set.cameras.back().height,
                                     depth));
    }
    for (std::size_t index = 0; index < set.cameras.size(); ++index) {
        set.views.push_back({set.cameras[index], set.maps[index].data(),
                             set.cameras[index].width, set.cameras[index].height});
    }
    return set;
}

double meanAbsolutePlaneError(const Mesh& mesh, double planeZ)
{
    double sum = 0.0;
    for (const auto& vertex : mesh.vertices) {
        sum += std::fabs(vertex.position.z - planeZ);
    }
    return mesh.vertices.empty() ? 0.0 : sum / static_cast<double>(mesh.vertices.size());
}

} // namespace

int main()
{
    try {
        SurfacePlacementOptions options;
        options.minimumSupport = 3;
        options.minimumSeparationDeg = 2.0;
        options.maximumDepthResidualVoxels = 3.0;
        options.maximumPlaneResidualVoxels = 1.5;
        options.minimumNormalAlignment = 0.5;
        options.maximumCorrectionVoxels = 2.0;
        options.minimumCorrectionVoxels = 0.05;
        const double voxel = 0.06;

        Mesh offset = makePlane(2.1);
        const Mesh original = offset;
        const double before = meanAbsolutePlaneError(offset, 2.0);
        ViewSet plane = makeViews({{-0.5, 0.0, 0.0}, {0.0, -0.5, 0.0}, {0.5, 0.4, 0.1}}, 2.0);
        const SurfacePlacementStats corrected =
            arcmesh::applySurfacePlacement(offset, plane.views, voxel, options);
        require(corrected.corrected > 0, "true offset: vertices are corrected");
        require(corrected.vertices == original.vertices.size(),
                "true offset: vertex count unchanged");
        require(offset.triangles == original.triangles,
                "true offset: triangle list unchanged");
        const double after = meanAbsolutePlaneError(offset, 2.0);
        require(after < before - 0.02,
                "true offset: mean placement error decreases materially");
        require(offset.vertices.size() == original.vertices.size(),
                "true offset: no vertices added");

        Mesh thin = makePlane(2.0);
        ViewSet occluded = makeViews({{-0.5, 0.0, 0.0}, {0.0, -0.5, 0.0}, {0.5, 0.4, 0.1}}, 2.0);
        occluded.maps[1] = makeDepth(occluded.cameras[1].width,
                                     occluded.cameras[1].height, 1.5);
        occluded.views[1].pixels = occluded.maps[1].data();
        const SurfacePlacementStats rejectedThin =
            arcmesh::applySurfacePlacement(thin, occluded.views, voxel, options);
        require(rejectedThin.corrected == 0,
                "thin sheet/occlusion: conflicting ray is rejected");
        require(rejectedThin.rejectedSupport > 0,
                "thin sheet/occlusion: support gate rejects the sheet");

        Mesh correlated = makePlane(2.1);
        ViewSet sameCenter = makeViews({{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}, 2.0);
        const SurfacePlacementStats rejectedCorrelated =
            arcmesh::applySurfacePlacement(correlated, sameCenter.views, voxel, options);
        require(rejectedCorrelated.corrected == 0,
                "correlated views: no correction");
        require(rejectedCorrelated.rejectedSeparation > 0,
                "correlated views: separation gate rejects the fold");

        Mesh repeat = makePlane(2.1);
        const SurfacePlacementStats repeatStats =
            arcmesh::applySurfacePlacement(repeat, plane.views, voxel, options);
        require(repeatStats.corrected == corrected.corrected,
                "placement: deterministic correction count");
        require(repeat.vertices.size() == offset.vertices.size(),
                "placement: deterministic vertex count");
        for (std::size_t index = 0; index < repeat.vertices.size(); ++index) {
            require(std::fabs(repeat.vertices[index].position.z -
                              offset.vertices[index].position.z) < 1e-12,
                    "placement: deterministic positions");
        }

        std::cout << "surface placement: corrected " << corrected.corrected << "/"
                  << corrected.vertices << ", mean error " << before << " -> " << after
                  << ", thin corrected " << rejectedThin.corrected
                  << ", correlated corrected " << rejectedCorrelated.corrected << '\n';
        std::cout << "All surface placement tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Surface placement test failed: " << error.what() << '\n';
        return 1;
    }
}
