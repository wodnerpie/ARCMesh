#pragma once

#include "geometry/camera.h"

#include <array>
#include <cstdint>
#include <vector>

namespace arcmesh {

struct SceneObservation {
    Vec2 pixel;
    double depth = 0.0;
    bool valid = false;
};

struct SyntheticScene {
    std::array<Camera, 2> cameras;
    std::vector<Vec3> points;
    std::vector<Vec3> normals;
    std::array<std::vector<SceneObservation>, 2> observations;
};

struct TwoCameraOptions {
    std::uint32_t width = 640;
    std::uint32_t height = 480;
    double focal = 520.0;
    double baseline = 0.25;
    double distance = 2.0;
    std::uint32_t gridX = 9;
    std::uint32_t gridY = 7;
    std::uint32_t sphereLatitudes = 9;
    std::uint32_t sphereLongitudes = 16;
};

// Camera 0 is at the origin looking down +Z. Camera 1 is translated by
// +baseline along world X with the same orientation. Points are generated in
// world space; both views are projected explicitly, without calling project().
[[nodiscard]] SyntheticScene makeTwoCameraPlaneScene(const TwoCameraOptions& options = {});
[[nodiscard]] SyntheticScene makeTwoCameraSphereScene(const TwoCameraOptions& options = {});

} // namespace arcmesh
