// W2 offline evaluation seam for the controlled camera x intrinsics x depth-search
// experiment (Docs/09_roadmap/w2_photos_only_geometry_spec.md, "Controlled camera and
// depth search experiment"). EXCLUDE_FROM_ALL: this tool is never part of `arcmesh
// align` / `arcmesh reconstruct` / product configuration, and no rig or scan data is
// ever passed to a product command. It links the SAME production CPU sweep
// (arcmesh::sweepPlanes) and the SAME level loader (app/dense_common.h loadLevelView)
// and only swaps in-memory camera sets across arms, in one common metric gauge:
//   arm nn: Sim(3)-mapped native extrinsics x native intrinsics
//   arm nr: Sim(3)-mapped native extrinsics x rig intrinsics
//   arm rn: actual rig extrinsics            x native intrinsics
//   arm rr: actual rig extrinsics            x rig intrinsics
// The Sim(3) (Umeyama scale + Horn quaternion on common camera centers, the verified
// --align-cameras seam) is fitted OFFLINE by tools/score_dtu_mesh.py and passed in as a
// text file. Depth-search windows are the native automatic sparse-quantile intervals
// mapped by the gauge scale (never scan geometry). Evaluation samples are the frozen
// scorer-identical truth points (evaluation only; they set pixels, not windows).
//
//   arcmesh_camdepth_control --self-test
//   arcmesh_camdepth_control --run --scan scan1 --native-model DIR --rig-model DIR
//       --images DIR --sim3 FILE --samples FILE --out FILE.json
//       [--scale 0.25] [--planes 64] [--patch 2] [--min-support 1]
//       [--views 1,2,...] [--arms nn,nr,rn,rr]
//
// sim3 FILE: "s\n r00 r01 r02 r10 ... r22\n t0 t1 t2"
// samples FILE: "N\n x y z" per line (gauge frame = rig frame).

#include "app/dense_common.h"
#include "colmap/model.h"
#include "geometry/camera.h"
#include "geometry/math.h"
#include "geometry/se3.h"
#include "geometry/sweep.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace arcmesh;

struct Sim3 {
    double s = 1.0;
    Mat3 R;
    Vec3 t;
};

struct Sample {
    Vec3 p;
};

// Map a world-to-camera transform into the gauge X' = s*Rg*X + tg. The mapped
// camera satisfies Xc' = s * Xc, so camera-z scales by exactly s.
Rigid3 mapCamera(const Rigid3& w2c, const Sim3& g)
{
    const Mat3 rgT = transpose(g.R);
    const Mat3 rp = w2c.rotation * rgT;
    const Vec3 tp = g.s * w2c.translation - rp * g.t;
    return {rp, tp};
}

Sim3 readSim3(const std::string& path)
{
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open sim3 file " + path);
    }
    Sim3 g;
    in >> g.s;
    for (int i = 0; i < 9; ++i) {
        in >> g.R.m[i];
    }
    in >> g.t.x >> g.t.y >> g.t.z;
    if (!in || !(g.s > 0.0)) {
        throw std::runtime_error("Bad sim3 file " + path);
    }
    return g;
}

std::vector<Sample> readSamples(const std::string& path)
{
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open samples file " + path);
    }
    std::size_t n = 0;
    in >> n;
    std::vector<Sample> samples(n);
    for (std::size_t i = 0; i < n; ++i) {
        in >> samples[i].p.x >> samples[i].p.y >> samples[i].p.z;
    }
    if (!in) {
        throw std::runtime_error("Bad samples file " + path);
    }
    return samples;
}

struct Options {
    bool selfTest = false;
    std::string scan;
    std::filesystem::path nativeModel;
    std::filesystem::path rigModel;
    std::filesystem::path images;
    std::string sim3File;
    std::string samplesFile;
    std::filesystem::path out;
    double scale = 0.25;
    std::uint32_t planes = 64;
    std::uint32_t patch = 2;
    std::uint32_t minSupport = 1;
    std::vector<std::uint64_t> views;
    std::vector<std::string> arms = {"nn", "nr", "rn", "rr"};
};

Options parse(int argc, char* argv[])
{
    Options o;
    auto need = [&](int& i) -> std::string {
        if (++i == argc) {
            throw std::invalid_argument("missing value");
        }
        return argv[i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--self-test") {
            o.selfTest = true;
        } else if (flag == "--run") {
            // mode marker
        } else if (flag == "--scan") {
            o.scan = need(i);
        } else if (flag == "--native-model") {
            o.nativeModel = need(i);
        } else if (flag == "--rig-model") {
            o.rigModel = need(i);
        } else if (flag == "--images") {
            o.images = need(i);
        } else if (flag == "--sim3") {
            o.sim3File = need(i);
        } else if (flag == "--samples") {
            o.samplesFile = need(i);
        } else if (flag == "--out") {
            o.out = need(i);
        } else if (flag == "--scale") {
            o.scale = std::stod(need(i));
        } else if (flag == "--planes") {
            o.planes = static_cast<std::uint32_t>(std::stoul(need(i)));
        } else if (flag == "--patch") {
            o.patch = static_cast<std::uint32_t>(std::stoul(need(i)));
        } else if (flag == "--min-support") {
            o.minSupport = static_cast<std::uint32_t>(std::stoul(need(i)));
        } else if (flag == "--views") {
            const std::string text = need(i);
            std::size_t start = 0;
            while (start <= text.size()) {
                const auto comma = text.find(',', start);
                const auto part = text.substr(start, comma == std::string::npos
                                                            ? std::string::npos
                                                            : comma - start);
                if (!part.empty()) {
                    o.views.push_back(std::stoull(part));
                }
                if (comma == std::string::npos) {
                    break;
                }
                start = comma + 1;
            }
        } else if (flag == "--arms") {
            o.arms.clear();
            const std::string text = need(i);
            std::size_t start = 0;
            while (start <= text.size()) {
                const auto comma = text.find(',', start);
                const auto part = text.substr(start, comma == std::string::npos
                                                            ? std::string::npos
                                                            : comma - start);
                if (!part.empty()) {
                    o.arms.push_back(part);
                }
                if (comma == std::string::npos) {
                    break;
                }
                start = comma + 1;
            }
        } else {
            throw std::invalid_argument("Unknown option " + flag);
        }
    }
    return o;
}

// ---------------------------------------------------------------------------
// Self-test: synthetic known-geometry rig. Three pinhole cameras looking along +z
// at a fronto-parallel textured plane at world z = zPlane.
// ---------------------------------------------------------------------------

struct SynthRig {
    std::vector<Camera> cameras; // full-res synthetic cameras
    double zPlane = 5.0;
};

double texture(double X, double Y)
{
    return 0.5 + 0.35 * std::sin(6.3 * X + 1.7) * std::cos(5.1 * Y - 0.3) +
           0.15 * std::sin(31.0 * X + 17.0 * Y);
}

Camera synthCamera(std::uint64_t id, const Vec3& center, const Mat3& rotation, std::uint32_t w,
                   std::uint32_t h)
{
    Camera c;
    c.id = id;
    c.width = w;
    c.height = h;
    c.intrinsics.model = CameraModel::pinhole;
    c.intrinsics.fx = 250.0;
    c.intrinsics.fy = 250.0;
    c.intrinsics.cx = w / 2.0;
    c.intrinsics.cy = h / 2.0;
    c.worldToCamera.rotation = rotation;
    c.worldToCamera.translation = -(rotation * center);
    return c;
}

// Render the plane (world z = zPlane) as seen by the camera, linear-light gray RGB.
std::vector<float> renderPlane(const Camera& c, double zPlane)
{
    std::vector<float> rgb(static_cast<std::size_t>(c.width) * c.height * 3);
    for (std::uint32_t y = 0; y < c.height; ++y) {
        for (std::uint32_t x = 0; x < c.width; ++x) {
            const double dx = (static_cast<double>(x) - c.intrinsics.cx) / c.intrinsics.fx;
            const double dy = (static_cast<double>(y) - c.intrinsics.cy) / c.intrinsics.fy;
            const Vec3 camPoint = {zPlane * dx, zPlane * dy, zPlane};
            const Vec3 world = c.worldToCamera.applyInverse(camPoint);
            const double v = texture(world.x, world.y);
            const std::size_t index = (static_cast<std::size_t>(y) * c.width + x) * 3;
            rgb[index] = static_cast<float>(v);
            rgb[index + 1] = static_cast<float>(v);
            rgb[index + 2] = static_cast<float>(v);
        }
    }
    return rgb;
}

SweepResult sweepSynth(const Camera& ref, const std::vector<float>& refRgb,
                       const std::vector<std::pair<Camera, std::vector<float>>>& sources,
                       double minDepth, double maxDepth, std::uint32_t planes)
{
    SweepOptions options;
    options.minDepth = minDepth;
    options.maxDepth = maxDepth;
    options.planeCount = planes;
    options.patchRadius = 2;
    options.minSupport = 1;
    std::vector<SweepSourceView> sourceViews;
    for (const auto& source : sources) {
        sourceViews.push_back({source.first, {source.second.data(), source.first.width,
                                              source.first.height},
                               nullptr});
    }
    return sweepPlanes(ref, {refRgb.data(), ref.width, ref.height}, sourceViews, options);
}

double medianOf(std::vector<double> values)
{
    if (values.empty()) {
        return std::nan("");
    }
    std::sort(values.begin(), values.end());
    const std::size_t mid = values.size() / 2;
    return values.size() % 2 == 1 ? values[mid] : 0.5 * (values[mid - 1] + values[mid]);
}

int selfTest()
{
    const std::uint32_t w = 320, h = 240;
    const Mat3 I = identity3();
    SynthRig rig;
    rig.zPlane = 5.0;
    rig.cameras.push_back(synthCamera(1, {-0.4, 0.0, 0.0}, I, w, h));
    rig.cameras.push_back(synthCamera(2, {0.0, 0.0, 0.0}, I, w, h));
    rig.cameras.push_back(synthCamera(3, {0.4, 0.0, 0.0}, I, w, h));

    std::vector<std::vector<float>> images;
    for (const auto& c : rig.cameras) {
        images.push_back(renderPlane(c, rig.zPlane));
    }
    auto sourcesFor = [&](std::size_t refIndex) {
        std::vector<std::pair<Camera, std::vector<float>>> sources;
        for (std::size_t i = 0; i < rig.cameras.size(); ++i) {
            if (i != refIndex) {
                sources.emplace_back(rig.cameras[i], images[i]);
            }
        }
        return sources;
    };

    // Case 1: known geometry, healthy cameras. Window [4,6], 64 planes.
    const SweepResult base = sweepSynth(rig.cameras[1], images[1], sourcesFor(1), 4.0, 6.0, 64);
    {
        std::vector<double> errors;
        std::size_t valid = 0;
        for (const auto& p : base.pixels) {
            if (p.valid) {
                ++valid;
                errors.push_back(std::fabs(p.depth - rig.zPlane));
            }
        }
        const double validFraction =
            static_cast<double>(valid) / static_cast<double>(base.pixels.size());
        const double med = medianOf(errors);
        // plane step at z=5: z^2 * (1/4 - 1/6) / 63 = 0.03307
        std::cout << "SELFTEST known-geometry: valid " << valid << "/" << base.pixels.size()
                  << " (" << validFraction << "), median|dz| " << med << " (plane step 0.0331)\n";
        if (!(validFraction > 0.6) || !(med < 0.06)) {
            std::cerr << "SELFTEST FAIL known-geometry\n";
            return 1;
        }
    }

    // Case 2: gauge invariance. Random Sim(3) applied to cameras + window; per-pixel
    // plane indices must be (nearly) identical and depth'/s == depth.
    {
        Sim3 g;
        g.s = 2.7;
        g.R = so3Exp({0.3, -0.2, 0.5});
        g.t = {1.0, -2.0, 0.5};
        std::vector<Camera> mapped(3);
        for (std::size_t i = 0; i < 3; ++i) {
            mapped[i] = rig.cameras[i];
            mapped[i].worldToCamera = mapCamera(rig.cameras[i].worldToCamera, g);
        }
        const SweepResult mappedResult =
            sweepSynth(mapped[1], images[1], {{mapped[0], images[0]}, {mapped[2], images[2]}},
                       4.0 * g.s, 6.0 * g.s, 64);
        std::size_t same = 0;
        double maxRel = 0.0;
        for (std::size_t i = 0; i < base.pixels.size(); ++i) {
            if (base.pixels[i].valid != mappedResult.pixels[i].valid) {
                continue;
            }
            if (base.pixels[i].planeIndex == mappedResult.pixels[i].planeIndex) {
                ++same;
            }
            if (base.pixels[i].valid && mappedResult.pixels[i].valid) {
                maxRel = std::max(maxRel, std::fabs(mappedResult.pixels[i].depth / g.s -
                                                    base.pixels[i].depth));
            }
        }
        const double fraction = static_cast<double>(same) / base.pixels.size();
        std::cout << "SELFTEST gauge-invariance: same planeIndex " << fraction
                  << ", max |depth'/s - depth| " << maxRel << "\n";
        if (!(fraction > 0.999) || !(maxRel < 1e-9)) {
            std::cerr << "SELFTEST FAIL gauge-invariance\n";
            return 1;
        }
    }

    // Case 3: pose perturbation. Rotate ONE source camera by 1 degree (image unchanged,
    // assumed pose wrong) -> the prediction map must change measurably. A global Sim(3)
    // on all cameras (case 2) cannot produce this; it is only a coordinate change.
    {
        Camera perturbed = rig.cameras[0];
        perturbed.worldToCamera.rotation = so3Exp({0.0, 0.01745, 0.0}) * rig.cameras[0].worldToCamera.rotation;
        const SweepResult perturbedResult =
            sweepSynth(rig.cameras[1], images[1], {{perturbed, images[0]}, {rig.cameras[2], images[2]}},
                       4.0, 6.0, 64);
        std::size_t changed = 0;
        for (std::size_t i = 0; i < base.pixels.size(); ++i) {
            if (base.pixels[i].valid != perturbedResult.pixels[i].valid ||
                base.pixels[i].planeIndex != perturbedResult.pixels[i].planeIndex) {
                ++changed;
            }
        }
        const double fraction = static_cast<double>(changed) / base.pixels.size();
        std::cout << "SELFTEST pose-perturbation (1 deg on one source): changed plane/valid "
                  << fraction << " of pixels\n";
        if (!(fraction > 0.005)) {
            std::cerr << "SELFTEST FAIL pose-perturbation\n";
            return 1;
        }
    }

    // Case 4: fixed cameras, injected depth error. ALL images re-rendered for a plane
    // at z = 5.2 (camera models unchanged): the readout must find ~5.2, detectably off
    // the case-1 truth 5.0 by far more than one plane step.
    {
        std::vector<float> shifted0 = renderPlane(rig.cameras[0], 5.2);
        std::vector<float> shifted1 = renderPlane(rig.cameras[1], 5.2);
        std::vector<float> shifted2 = renderPlane(rig.cameras[2], 5.2);
        const SweepResult shifted = sweepSynth(
            rig.cameras[1], shifted1, {{rig.cameras[0], shifted0}, {rig.cameras[2], shifted2}},
            4.0, 6.0, 64);
        std::vector<double> depths;
        for (const auto& p : shifted.pixels) {
            if (p.valid) {
                depths.push_back(p.depth);
            }
        }
        const double med = medianOf(depths);
        std::cout << "SELFTEST fixed-camera depth error (plane 5.2): median depth " << med
                  << " (truth 5.2, original 5.0, plane step 0.0331)\n";
        if (!(std::fabs(med - 5.2) < 0.06) || !(std::fabs(med - 5.0) > 0.1)) {
            std::cerr << "SELFTEST FAIL fixed-camera depth error\n";
            return 1;
        }
    }

    std::cout << "SELFTEST PASS (known-geometry, gauge-invariance, pose-perturbation, "
                 "fixed-camera depth error)\n";
    return 0;
}

// ---------------------------------------------------------------------------
// Run mode
// ---------------------------------------------------------------------------

struct ArmCamera {
    Camera full; // full-resolution gauge-frame camera for one image
};

void writeJsonNumber(std::ostream& out, double v)
{
    if (!std::isfinite(v)) {
        out << "null";
    } else {
        out << v;
    }
}

int run(const Options& o)
{
    const ColmapModel native = loadColmapTextModel(o.nativeModel);
    const ColmapModel rig = loadColmapTextModel(o.rigModel);
    const Sim3 gauge = readSim3(o.sim3File);
    const std::vector<Sample> samples = readSamples(o.samplesFile);

    // Match images by name between the two models.
    std::map<std::string, std::pair<const ColmapImage*, const ColmapImage*>> byName;
    for (const auto& entry : native.images) {
        byName[entry.second.name].first = &entry.second;
    }
    for (const auto& entry : rig.images) {
        byName[entry.second.name].second = &entry.second;
    }
    for (const auto& entry : byName) {
        if (entry.second.first == nullptr || entry.second.second == nullptr) {
            throw std::runtime_error("Image name not common to both models: " + entry.first);
        }
    }

    std::vector<std::uint64_t> views = o.views;
    if (views.empty()) {
        for (const auto& entry : native.images) {
            views.push_back(entry.first);
        }
        std::sort(views.begin(), views.end());
    }

    // Per-image cameras per arm factor, full resolution, gauge frame.
    struct ViewCameras {
        std::uint64_t id = 0;
        std::string name;
        Camera nativeGauge; // sim3-mapped native extrinsics + native intrinsics
        Camera nativeRigK;  // sim3-mapped native extrinsics + rig intrinsics
        Camera rigNativeK;  // rig extrinsics + native intrinsics
        Camera rigRigK;     // rig extrinsics + rig intrinsics
    };
    std::vector<ViewCameras> viewCameras;
    for (const auto id : views) {
        const auto nativeIt = native.images.find(id);
        if (nativeIt == native.images.end()) {
            throw std::runtime_error("Native model has no image id " + std::to_string(id));
        }
        const ColmapImage& nImg = nativeIt->second;
        const ColmapImage& rImg = *byName.at(nImg.name).second;
        const Camera nFull = cameraForImage(native, nImg);
        const Camera rFull = cameraForImage(rig, rImg);
        ViewCameras vc;
        vc.id = id;
        vc.name = nImg.name;
        vc.nativeGauge = nFull;
        vc.nativeGauge.worldToCamera = mapCamera(nFull.worldToCamera, gauge);
        vc.nativeRigK = vc.nativeGauge;
        vc.nativeRigK.intrinsics = rFull.intrinsics;
        vc.rigNativeK = rFull;
        vc.rigNativeK.intrinsics = nFull.intrinsics;
        vc.rigRigK = rFull;
        viewCameras.push_back(vc);
    }

    // Frozen source pairs: production sourcesFor rule on NATIVE camera centers
    // (nearest, ties by id), computed once, shared by every arm.
    std::map<std::uint64_t, std::vector<std::uint64_t>> sourcesOf;
    {
        auto center = [&](std::uint64_t id) {
            const auto it = native.images.find(id);
            return cameraForImage(native, it->second).worldToCamera.center();
        };
        for (const auto id : views) {
            const Vec3 ref = center(id);
            std::vector<std::pair<double, std::uint64_t>> candidates;
            for (const auto other : views) {
                if (other == id) {
                    continue;
                }
                const Vec3 c = center(other);
                const Vec3 d = c - ref;
                candidates.emplace_back(std::sqrt(dot(d, d)), other);
            }
            std::sort(candidates.begin(), candidates.end());
            std::vector<std::uint64_t> sources;
            for (const auto& candidate : candidates) {
                if (sources.size() == 2) {
                    break;
                }
                sources.push_back(candidate.second);
            }
            sourcesOf[id] = sources;
        }
    }

    // Native automatic depth windows per view, mapped to the gauge by x s.
    std::map<std::uint64_t, DepthRange> windowOf;
    for (const auto id : views) {
        bool fromSparse = false;
        const DepthRange range =
            app::dense::resolveDepthRange(native, native.images.at(id), 0.0, 0.0, fromSparse);
        if (!fromSparse) {
            throw std::runtime_error("Expected sparse-quantile depth range for view " +
                                     std::to_string(id));
        }
        windowOf[id] = range;
    }

    // Load each view's image once at the working scale (product loader, product pyramid).
    std::map<std::uint64_t, app::dense::LevelView> level;
    for (const auto id : views) {
        level.emplace(id, app::dense::loadLevelView(native, native.images.at(id), o.images,
                                                    o.scale));
    }

    std::ofstream out(o.out);
    if (!out) {
        throw std::runtime_error("Cannot open output " + o.out.string());
    }
    out << std::setprecision(17);
    out << "{\"schema_version\":1,\"tool\":\"arcmesh_camdepth_control\",\"scan\":\"" << o.scan
        << "\",\"gauge\":\"rig frame (mm); native cameras mapped by the evaluation Sim(3); "
           "camera-z scales by exactly s\",\"sim3\":{\"s\":" << gauge.s << ",\"R\":[";
    for (int i = 0; i < 9; ++i) {
        out << (i == 0 ? "" : ",") << gauge.R.m[i];
    }
    out << "],\"t\":[" << gauge.t.x << "," << gauge.t.y << "," << gauge.t.z
        << "]},\"scale\":" << o.scale << ",\"planes\":" << o.planes << ",\"patch\":" << o.patch
        << ",\"min_support\":" << o.minSupport << ",\"n_samples\":" << samples.size()
        << ",\"native_model\":\"" << o.nativeModel.string() << "\",\"rig_model\":\""
        << o.rigModel.string() << "\",\"images\":\"" << o.images.string()
        << "\",\"arms\":[";

    bool firstArm = true;
    for (const auto& arm : o.arms) {
        if (arm != "nn" && arm != "nr" && arm != "rn" && arm != "rr") {
            throw std::invalid_argument("Unknown arm " + arm);
        }
        if (!firstArm) {
            out << ",";
        }
        firstArm = false;
        out << "{\"arm\":\"" << arm << "\",\"views\":[";
        bool firstView = true;
        for (const auto& vc : viewCameras) {
            const auto& lv = level.at(vc.id);
            const Camera& full =
                arm == "nn" ? vc.nativeGauge
                            : (arm == "nr" ? vc.nativeRigK : (arm == "rn" ? vc.rigNativeK : vc.rigRigK));
            Camera refLevel = full;
            refLevel.intrinsics = scaledIntrinsics(full.intrinsics, lv.scale);
            refLevel.width = lv.camera.width;
            refLevel.height = lv.camera.height;

            std::vector<SweepSourceView> sourceViews;
            for (const auto sourceId : sourcesOf.at(vc.id)) {
                const auto& slv = level.at(sourceId);
                const ViewCameras* svc = nullptr;
                for (const auto& cand : viewCameras) {
                    if (cand.id == sourceId) {
                        svc = &cand;
                        break;
                    }
                }
                const Camera& sourceFull = arm == "nn" ? svc->nativeGauge
                                              : (arm == "nr" ? svc->nativeRigK
                                                             : (arm == "rn" ? svc->rigNativeK : svc->rigRigK));
                Camera sourceLevel = sourceFull;
                sourceLevel.intrinsics = scaledIntrinsics(sourceFull.intrinsics, slv.scale);
                sourceLevel.width = slv.camera.width;
                sourceLevel.height = slv.camera.height;
                sourceViews.push_back({sourceLevel, slv.image, nullptr});
            }

            const DepthRange nativeWindow = windowOf.at(vc.id);
            SweepOptions options;
            options.minDepth = gauge.s * nativeWindow.minDepth;
            options.maxDepth = gauge.s * nativeWindow.maxDepth;
            options.planeCount = o.planes;
            options.patchRadius = o.patch;
            options.minSupport = o.minSupport;

            const auto start = std::chrono::steady_clock::now();
            const SweepResult result =
                sweepPlanes(refLevel, lv.image, sourceViews, options);
            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

            if (!firstView) {
                out << ",";
            }
            firstView = false;
            out << "{\"id\":" << vc.id << ",\"name\":\"" << vc.name << "\",\"sources\":[";
            for (std::size_t i = 0; i < sourcesOf.at(vc.id).size(); ++i) {
                out << (i == 0 ? "" : ",") << sourcesOf.at(vc.id)[i];
            }
            out << "],\"window_native\":[" << nativeWindow.minDepth << ","
                << nativeWindow.maxDepth << "],\"window_gauge\":[" << options.minDepth << ","
                << options.maxDepth << "],\"stats\":{\"pixels\":" << result.stats.pixelCount
                << ",\"valid\":" << result.stats.validCount << ",\"flat\":" << result.stats.flatCount
                << ",\"low_support\":" << result.stats.lowSupportCount
                << ",\"border\":" << result.stats.borderCount
                << ",\"max_plane_step\":" << result.stats.maxPlaneStep
                << ",\"mean_cost\":" << result.stats.meanCost
                << ",\"mean_support\":" << result.stats.meanSupport
                << "},\"seconds\":" << seconds << ",\"eval\":{\"n_samples\":" << samples.size()
                << ",\"rows\":[";

            // Evaluation readout on the frozen sample identities. Product sparse-check
            // pixel convention: full-res projection, then (u+0.5)*scale-0.5, lround.
            std::size_t inBounds = 0;
            bool firstRow = true;
            for (std::size_t s = 0; s < samples.size(); ++s) {
                const ProjectedPoint projected = project(full, samples[s].p);
                if (!projected.valid || !inImage(full, projected.u, projected.v)) {
                    continue;
                }
                const double us = (projected.u + 0.5) * lv.scale - 0.5;
                const double vs = (projected.v + 0.5) * lv.scale - 0.5;
                const auto x = static_cast<std::int64_t>(std::lround(us));
                const auto y = static_cast<std::int64_t>(std::lround(vs));
                if (x < 0 || y < 0 || x >= static_cast<std::int64_t>(result.width) ||
                    y >= static_cast<std::int64_t>(result.height)) {
                    continue;
                }
                ++inBounds;
                const SweepPixel& pixel =
                    result.pixels[static_cast<std::size_t>(y) * result.width +
                                  static_cast<std::uint32_t>(x)];
                const Vec3 cam = full.worldToCamera.apply(samples[s].p);
                if (!firstRow) {
                    out << ",";
                }
                firstRow = false;
                out << "[" << s << "," << (pixel.valid ? 1 : 0) << ",";
                writeJsonNumber(out, pixel.valid ? pixel.depth : std::nan(""));
                out << ",";
                writeJsonNumber(out, cam.z);
                out << "]";
            }
            out << "],\"n_inbounds\":" << inBounds << "}}";
            std::cerr << "arm " << arm << " view " << vc.id << " (" << vc.name << ") done in "
                      << seconds << " s, valid " << result.stats.validCount << "/"
                      << result.stats.pixelCount << ", in-bounds eval " << inBounds << "\n";
        }
        out << "]}";
    }
    out << "]}\n";
    out.close();
    if (!out) {
        throw std::runtime_error("Failed writing output " + o.out.string());
    }
    std::cerr << "wrote " << o.out.string() << "\n";
    return 0;
}

} // namespace

int main(int argc, char* argv[])
{
    try {
        const Options options = parse(argc, argv);
        if (options.selfTest) {
            return selfTest();
        }
        if (options.nativeModel.empty() || options.rigModel.empty() || options.images.empty() ||
            options.sim3File.empty() || options.samplesFile.empty() || options.out.empty()) {
            throw std::invalid_argument(
                "run requires --scan ID --native-model DIR --rig-model DIR --images DIR "
                "--sim3 FILE --samples FILE --out FILE [--scale S] [--planes N] [--patch N] "
                "[--min-support N] [--views ID,...] [--arms nn,nr,rn,rr]");
        }
        return run(options);
    } catch (const std::exception& error) {
        std::cerr << "camdepth_control: " << error.what() << '\n';
        return 1;
    }
}
