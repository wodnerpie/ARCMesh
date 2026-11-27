#include "gpu/camera.h"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <stdexcept>

namespace arcmesh {
namespace {

bool finiteFloat(float value)
{
    return sycl::fabs(value) <= 3.402823466e38f;
}

} // namespace

std::vector<ProjectionF> projectPoints(DeviceContext& context, const Camera& camera,
                                       std::span<const Vec3> worldPoints)
{
    if (worldPoints.empty()) {
        return {};
    }
    const auto cameraFloat = toFloatCamera(camera);
    std::vector<Point3f> input(worldPoints.size());
    for (std::size_t index = 0; index < worldPoints.size(); ++index) {
        input[index] = {static_cast<float>(worldPoints[index].x),
                        static_cast<float>(worldPoints[index].y),
                        static_cast<float>(worldPoints[index].z)};
    }

    auto deviceInput = context.allocate<Point3f>(input.size());
    auto deviceOutput = context.allocate<ProjectionF>(input.size());
    context.wait(context.submit([&](sycl::handler& command, Point3f* destination) {
        command.copy(input.data(), destination, input.size());
    }, deviceInput));

    const std::size_t count = input.size();
    context.wait(context.submit([=](sycl::handler& command, const Point3f* source,
                                    ProjectionF* destination) {
        command.parallel_for(sycl::range<1>{count}, [=](sycl::id<1> id) {
            const auto point = source[id];
            ProjectionF result;
            const auto& rotation = cameraFloat.rotation;
            const float cameraX = rotation[0] * point.x + rotation[1] * point.y +
                                  rotation[2] * point.z + cameraFloat.translation[0];
            const float cameraY = rotation[3] * point.x + rotation[4] * point.y +
                                  rotation[5] * point.z + cameraFloat.translation[1];
            const float cameraZ = rotation[6] * point.x + rotation[7] * point.y +
                                  rotation[8] * point.z + cameraFloat.translation[2];
            if (cameraFloat.model <= 1 && cameraZ > 1e-6f && finiteFloat(cameraX) &&
                finiteFloat(cameraY) && finiteFloat(cameraZ)) {
                const float x = cameraX / cameraZ;
                const float y = cameraY / cameraZ;
                float distortedX = x;
                float distortedY = y;
                if (cameraFloat.model == 1) {
                    const float r2 = x * x + y * y;
                    const float radial = 1.0f + cameraFloat.k1 * r2 +
                                         cameraFloat.k2 * r2 * r2 +
                                         cameraFloat.k3 * r2 * r2 * r2;
                    distortedX = x * radial + 2.0f * cameraFloat.p1 * x * y +
                                 cameraFloat.p2 * (r2 + 2.0f * x * x);
                    distortedY = y * radial + cameraFloat.p1 * (r2 + 2.0f * y * y) +
                                 2.0f * cameraFloat.p2 * x * y;
                }
                const float u = cameraFloat.fx * distortedX + cameraFloat.cx;
                const float v = cameraFloat.fy * distortedY + cameraFloat.cy;
                if (finiteFloat(u) && finiteFloat(v)) {
                    result.u = u;
                    result.v = v;
                    result.depth = cameraZ;
                    result.valid = 1;
                }
            }
            destination[id] = result;
        });
    }, deviceInput, deviceOutput));

    std::vector<ProjectionF> output(count);
    context.wait(context.submit([&](sycl::handler& command, const ProjectionF* source) {
        command.copy(source, output.data(), count);
    }, deviceOutput));
    context.checkpoint();
    return output;
}

std::vector<UnprojectionF> unprojectPixels(DeviceContext& context, const Camera& camera,
                                           std::span<const PixelDepthF> pixels)
{
    if (pixels.empty()) {
        return {};
    }
    const auto cameraFloat = toFloatCamera(camera);
    std::vector<PixelDepthF> input(pixels.begin(), pixels.end());

    auto deviceInput = context.allocate<PixelDepthF>(input.size());
    auto deviceOutput = context.allocate<UnprojectionF>(input.size());
    context.wait(context.submit([&](sycl::handler& command, PixelDepthF* destination) {
        command.copy(input.data(), destination, input.size());
    }, deviceInput));

    const std::size_t count = input.size();
    context.wait(context.submit([=](sycl::handler& command, const PixelDepthF* source,
                                    UnprojectionF* destination) {
        command.parallel_for(sycl::range<1>{count}, [=](sycl::id<1> id) {
            const auto pixel = source[id];
            UnprojectionF result;
            bool valid = pixel.depth > 1e-6f && finiteFloat(pixel.u) &&
                         finiteFloat(pixel.v) && finiteFloat(pixel.depth) &&
                         cameraFloat.fx != 0.0f && cameraFloat.fy != 0.0f;
            if (valid && cameraFloat.model != 0 && cameraFloat.model != 1) {
                valid = false;
            }
            if (valid) {
                const float distortedX = (pixel.u - cameraFloat.cx) / cameraFloat.fx;
                const float distortedY = (pixel.v - cameraFloat.cy) / cameraFloat.fy;
                float x = distortedX;
                float y = distortedY;
                if (cameraFloat.model == 1) {
                    bool converged = false;
                    for (int iteration = 0; iteration < 20; ++iteration) {
                        const float r2 = x * x + y * y;
                        const float radial = 1.0f + cameraFloat.k1 * r2 +
                                             cameraFloat.k2 * r2 * r2 +
                                             cameraFloat.k3 * r2 * r2 * r2;
                        const float radialX =
                            2.0f * x * (cameraFloat.k1 + 2.0f * cameraFloat.k2 * r2 +
                                        3.0f * cameraFloat.k3 * r2 * r2);
                        const float radialY =
                            2.0f * y * (cameraFloat.k1 + 2.0f * cameraFloat.k2 * r2 +
                                        3.0f * cameraFloat.k3 * r2 * r2);
                        const float currentX = x * radial +
                                               2.0f * cameraFloat.p1 * x * y +
                                               cameraFloat.p2 * (r2 + 2.0f * x * x);
                        const float currentY = y * radial +
                                               cameraFloat.p1 * (r2 + 2.0f * y * y) +
                                               2.0f * cameraFloat.p2 * x * y;
                        const float residualX = currentX - distortedX;
                        const float residualY = currentY - distortedY;
                        const float j00 = radial + x * radialX +
                                          2.0f * cameraFloat.p1 * y +
                                          6.0f * cameraFloat.p2 * x;
                        const float j01 = x * radialY + 2.0f * cameraFloat.p1 * x +
                                          2.0f * cameraFloat.p2 * y;
                        const float j10 = y * radialX + 2.0f * cameraFloat.p1 * x +
                                          2.0f * cameraFloat.p2 * y;
                        const float j11 = radial + y * radialY +
                                          6.0f * cameraFloat.p1 * y +
                                          2.0f * cameraFloat.p2 * x;
                        const float determinant = j00 * j11 - j01 * j10;
                        if (!finiteFloat(determinant) || sycl::fabs(determinant) < 1e-12f) {
                            valid = false;
                            break;
                        }
                        const float stepX = (residualX * j11 - residualY * j01) / determinant;
                        const float stepY = (residualY * j00 - residualX * j10) / determinant;
                        x -= stepX;
                        y -= stepY;
                        if (!finiteFloat(x) || !finiteFloat(y)) {
                            valid = false;
                            break;
                        }
                        if (sycl::fabs(stepX) + sycl::fabs(stepY) < 1e-5f) {
                            converged = true;
                            break;
                        }
                    }
                    if (!converged) {
                        valid = false;
                    }
                }
                if (valid) {
                    const Point3f cameraPoint{x * pixel.depth, y * pixel.depth, pixel.depth};
                    const auto& rotation = cameraFloat.rotation;
                    const float tx = cameraPoint.x - cameraFloat.translation[0];
                    const float ty = cameraPoint.y - cameraFloat.translation[1];
                    const float tz = cameraPoint.z - cameraFloat.translation[2];
                    result.world.x = rotation[0] * tx + rotation[3] * ty + rotation[6] * tz;
                    result.world.y = rotation[1] * tx + rotation[4] * ty + rotation[7] * tz;
                    result.world.z = rotation[2] * tx + rotation[5] * ty + rotation[8] * tz;
                    result.valid = finiteFloat(result.world.x) && finiteFloat(result.world.y) &&
                                   finiteFloat(result.world.z);
                }
            }
            destination[id] = result;
        });
    }, deviceInput, deviceOutput));

    std::vector<UnprojectionF> output(count);
    context.wait(context.submit([&](sycl::handler& command, const UnprojectionF* source) {
        command.copy(source, output.data(), count);
    }, deviceOutput));
    context.checkpoint();
    return output;
}

} // namespace arcmesh
