// Wide-baseline PatchMatch probe: slanted plane, source camera rotated ~50deg
// from the reference (not parallel-axis). Diagnostic only (not a test):
// measures sweep vs PatchMatch depth error with/without oracle occlusion map
// and with/without sweep prior.
#include "geometry/camera.h"
#include "geometry/patchmatch.h"
#include "testkit/sweep_scene.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace arcmesh;
using namespace arcmesh::testkit;

static Camera lookAt(std::uint64_t id, Vec3 eye, Vec3 target) {
    Camera c;
    c.id = id; c.width = kWidth; c.height = kHeight;
    c.intrinsics.model = CameraModel::pinhole;
    c.intrinsics.fx = kFocal; c.intrinsics.fy = kFocal;
    c.intrinsics.cx = kCx; c.intrinsics.cy = kCy;
    Vec3 fwd = normalized(target - eye);
    Vec3 up{0.0, 1.0, 0.0};
    Vec3 right = normalized(cross(fwd, up));
    Vec3 down = cross(fwd, right);
    c.worldToCamera.rotation = Mat3{{right.x, right.y, right.z, down.x, down.y, down.z,
                                     fwd.x, fwd.y, fwd.z}};
    c.worldToCamera.translation = -(c.worldToCamera.rotation * eye);
    return c;
}

static void report(const char* name, const SweepResult* sw, const PatchMatchResult* pm,
                   const Camera& cam0, const Vec3& normal, double d,
                   const std::vector<char>& bothVisible) {
    double sum = 0, mx = 0; std::size_t n = 0, valid = 0;
    std::vector<double> errs;
    for (std::uint32_t y = 2; y < kHeight - 2; ++y)
        for (std::uint32_t x = 2; x < kWidth - 2; ++x) {
            std::size_t i = std::size_t(y) * kWidth + x;
            if (!bothVisible[i]) continue;
            Vec3 dir{(double(x) - kCx) / kFocal, (double(y) - kCy) / kFocal, 1.0};
            double z = d / dot(normal, dir);
            double dep = pm ? pm->pixels[i].depth : sw->pixels[i].depth;
            bool v = pm ? pm->pixels[i].valid : sw->pixels[i].valid;
            if (!v) continue;
            ++valid;
            double e = std::fabs(dep - z);
            errs.push_back(e); sum += e; mx = std::max(mx, e); ++n;
        }
    std::sort(errs.begin(), errs.end());
    double med = n ? errs[n / 2] : -1;
    double frac = 0;
    for (double e : errs) frac += (e <= 0.05);
    std::printf("%-28s valid=%zu/%zu mean=%.4f med=%.4f max=%.4f frac<=0.05=%.3f\n",
                name, valid, std::size_t(std::count(bothVisible.begin(), bothVisible.end(), 1)), n ? sum / n : -1, med, mx,
                n ? frac / n : -1);
}

int main(int argc, char** argv) {
    double az = argc > 1 ? std::atof(argv[1]) : 50.0;      // degrees
    double tilt = argc > 2 ? std::atof(argv[2]) : 30.0;    // plane normal tilt deg
    double freq = argc > 3 ? std::atof(argv[3]) : 40.0;
    double azr = az * 3.14159265358979 / 180.0;
    double tiltr = tilt * 3.14159265358979 / 180.0;
    Vec3 normal{std::sin(tiltr), 0.0, std::cos(tiltr)};
    Vec3 P{0.0, 0.0, 2.0};
    double d = dot(normal, P);
    std::vector<Surface> surfaces{{normal, d}};

    Camera cam0 = testCamera(0, 0.0);
    Vec3 eye{0.0, 0.0, 2.0};
    Vec3 dirSrc{std::sin(azr), 0.25, -std::cos(azr)};
    dirSrc = normalized(dirSrc);
    eye = P + dirSrc * 3.0;
    Camera cam1 = lookAt(1, eye, P);
    std::printf("az=%.0f tilt=%.0f freq=%.0f srcEye=(%.2f,%.2f,%.2f)\n", az, tilt, freq,
                eye.x, eye.y, eye.z);

    auto img0 = renderSurfaces(cam0, surfaces, freq);
    auto img1 = renderSurfaces(cam1, surfaces, freq);
    auto map0 = analyticDepthMap(cam0, surfaces);
    auto map1 = analyticDepthMap(cam1, surfaces);
    std::vector<char> both(kWidth * kHeight, 0);
    std::size_t visCount = 0;
    for (std::size_t i = 0; i < both.size(); ++i) {
        both[i] = (map0[i].valid && map1[i].valid) ? 1 : 0;
        visCount += both[i];
    }
    std::printf("both-visible pixels=%zu\n", visCount);

    SweepOptions so = defaultOptions(1.2, 3.2);
    SweepResult sweep = sweepPlanes(cam0, sweepImage(img0), {{cam1, sweepImage(img1)}}, so);
    report("sweep(translated)", &sweep, nullptr, cam0, normal, d, both);

    PatchMatchOptions po;
    po.minDepth = 1.2; po.maxDepth = 3.2; po.iterations = 12; po.convergenceTolerance = 0.0;

    PatchMatchResult pmOcc = patchMatch(cam0, sweepImage(img0),
        {{cam1, sweepImage(img1), map1.data()}}, po, &sweep);
    report("pm prior+occMap", nullptr, &pmOcc, cam0, normal, d, both);

    PatchMatchResult pmNoOcc = patchMatch(cam0, sweepImage(img0),
        {{cam1, sweepImage(img1), nullptr}}, po, &sweep);
    report("pm prior noOcc", nullptr, &pmNoOcc, cam0, normal, d, both);

    PatchMatchResult pmNoPrior = patchMatch(cam0, sweepImage(img0),
        {{cam1, sweepImage(img1), map1.data()}}, po, nullptr);
    report("pm noPrior+occMap", nullptr, &pmNoPrior, cam0, normal, d, both);

    po.iterations = 40;
    PatchMatchResult pmLong = patchMatch(cam0, sweepImage(img0),
        {{cam1, sweepImage(img1), map1.data()}}, po, &sweep);
    report("pm prior+occMap iter40", nullptr, &pmLong, cam0, normal, d, both);
    return 0;
}
