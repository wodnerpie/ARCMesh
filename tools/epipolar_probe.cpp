// Native epipolar correspondence probe: pair top-K identity and a three-view track.
//
// Reads two source views of the frozen controlled fixture (RGB + exact camera/depth
// labels), searches the epipolar line with a 5x5 NCC, records top-K, and (for the
// subset with a best match in both sources) triangulates a three-view track. Exact
// depth labels correctness only; the correspondence search uses RGB and cameras.
//
//   arcmesh_epipolar_probe --fixture DIR --out FILE [--stride N]

#include "app/stage_artifacts.h"
#include "geometry/camera.h"
#include "geometry/math.h"
#include "image/encode.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kPatch = 2;
constexpr double kVoxel = 0.002;
constexpr double kTol = 1.5 * kVoxel;
constexpr std::size_t kTopK = 100;

using arcmesh::Camera;
using arcmesh::Mat3;
using arcmesh::Vec3;
namespace artifacts = arcmesh::app::artifacts;

struct Options {
    std::filesystem::path fixture;
    std::filesystem::path out;
    int stride = 97;
};

Options parse(int argc, char* argv[])
{
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        auto need = [&](const char* name) -> std::string {
            if (++index == argc) {
                throw std::invalid_argument(std::string("missing value for ") + name);
            }
            return argv[index];
        };
        if (flag == "--fixture") {
            options.fixture = need("--fixture");
        } else if (flag == "--out") {
            options.out = need("--out");
        } else if (flag == "--stride") {
            options.stride = std::stoi(need("--stride"));
        } else {
            throw std::invalid_argument("unknown option " + flag);
        }
    }
    if (options.fixture.empty() || options.out.empty() || options.stride <= 0) {
        throw std::invalid_argument("requires --fixture DIR --out FILE");
    }
    return options;
}

Mat3 multiply(const Mat3& a, const Mat3& b)
{
    Mat3 out;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out.m[r * 3 + c] = a.m[r * 3 + 0] * b.m[0 * 3 + c] +
                               a.m[r * 3 + 1] * b.m[1 * 3 + c] +
                               a.m[r * 3 + 2] * b.m[2 * 3 + c];
        }
    }
    return out;
}

Mat3 inverse(const Mat3& a)
{
    const double det = a.m[0] * (a.m[4] * a.m[8] - a.m[5] * a.m[7]) -
                       a.m[1] * (a.m[3] * a.m[8] - a.m[5] * a.m[6]) +
                       a.m[2] * (a.m[3] * a.m[7] - a.m[4] * a.m[6]);
    Mat3 out;
    out.m[0] = (a.m[4] * a.m[8] - a.m[5] * a.m[7]) / det;
    out.m[1] = (a.m[2] * a.m[7] - a.m[1] * a.m[8]) / det;
    out.m[2] = (a.m[1] * a.m[5] - a.m[2] * a.m[4]) / det;
    out.m[3] = (a.m[5] * a.m[6] - a.m[3] * a.m[8]) / det;
    out.m[4] = (a.m[0] * a.m[8] - a.m[2] * a.m[6]) / det;
    out.m[5] = (a.m[2] * a.m[3] - a.m[0] * a.m[5]) / det;
    out.m[6] = (a.m[3] * a.m[7] - a.m[4] * a.m[6]) / det;
    out.m[7] = (a.m[1] * a.m[6] - a.m[0] * a.m[7]) / det;
    out.m[8] = (a.m[0] * a.m[4] - a.m[1] * a.m[3]) / det;
    return out;
}

Mat3 probeSkew(const Vec3& t)
{
    return Mat3{{0.0, -t.z, t.y, t.z, 0.0, -t.x, -t.y, t.x, 0.0}};
}

Mat3 intrinsics(const Camera& camera)
{
    return Mat3{{camera.intrinsics.fx, 0.0, camera.intrinsics.cx,
                 0.0, camera.intrinsics.fy, camera.intrinsics.cy,
                 0.0, 0.0, 1.0}};
}

struct Candidate {
    double score = -2.0;
    double u = 0.0;
    double v = 0.0;
};

struct Image {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<float> gray;
};

Image loadImage(const std::filesystem::path& path)
{
    const arcmesh::LinearImage image = arcmesh::readPng(path);
    Image out;
    out.width = image.width;
    out.height = image.height;
    out.gray.resize(static_cast<std::size_t>(image.width) * image.height);
    for (std::size_t index = 0; index < out.gray.size(); ++index) {
        const float* rgba = image.rgba.data() + index * 4;
        out.gray[index] = 0.2126f * rgba[0] + 0.7152f * rgba[1] + 0.0722f * rgba[2];
    }
    return out;
}

double sample(const Image& image, double u, double v)
{
    const int x0 = static_cast<int>(std::floor(u));
    const int y0 = static_cast<int>(std::floor(v));
    if (x0 < 0 || y0 < 0 || x0 + 1 >= static_cast<int>(image.width) ||
        y0 + 1 >= static_cast<int>(image.height)) {
        return 0.0;
    }
    const double fx = u - x0;
    const double fy = v - y0;
    const auto at = [&](int x, int y) {
        return static_cast<double>(image.gray[static_cast<std::size_t>(y) * image.width + x]);
    };
    return (1 - fx) * (1 - fy) * at(x0, y0) + fx * (1 - fy) * at(x0 + 1, y0) +
           (1 - fx) * fy * at(x0, y0 + 1) + fx * fy * at(x0 + 1, y0 + 1);
}

double nccPatch(const Image& a, int ax, int ay, const Image& b, double bu, double bv)
{
    double meanA = 0.0;
    double meanB = 0.0;
    std::array<double, 25> pa{};
    std::array<double, 25> pb{};
    for (int dy = -kPatch; dy <= kPatch; ++dy) {
        for (int dx = -kPatch; dx <= kPatch; ++dx) {
            const int x = ax + dx;
            const int y = ay + dy;
            if (x < 0 || y < 0 || x >= static_cast<int>(a.width) ||
                y >= static_cast<int>(a.height)) {
                return 0.0;
            }
            const std::size_t idx = static_cast<std::size_t>((dy + kPatch) * 5 + (dx + kPatch));
            pa[idx] = a.gray[static_cast<std::size_t>(y) * a.width + x];
            pb[idx] = sample(b, bu + dx, bv + dy);
            meanA += pa[idx];
            meanB += pb[idx];
        }
    }
    meanA /= 25.0;
    meanB /= 25.0;
    double num = 0.0;
    double da = 0.0;
    double db = 0.0;
    for (std::size_t i = 0; i < pa.size(); ++i) {
        const double va = pa[i] - meanA;
        const double vb = pb[i] - meanB;
        num += va * vb;
        da += va * va;
        db += vb * vb;
    }
    const double den = std::sqrt(da * db);
    return den > 1e-12 ? num / den : 0.0;
}

Vec3 probeUnproject(const Camera& camera, double u, double v, double z)
{
    const Vec3 cameraPoint{(u - camera.intrinsics.cx) / camera.intrinsics.fx * z,
                           (v - camera.intrinsics.cy) / camera.intrinsics.fy * z, z};
    return camera.worldToCamera.applyInverse(cameraPoint);
}

bool probeProject(const Camera& camera, const Vec3& p, double& u, double& v, double& z)
{
    const Vec3 c = camera.worldToCamera.apply(p);
    if (!(c.z > 1e-9)) {
        return false;
    }
    u = camera.intrinsics.fx * c.x / c.z + camera.intrinsics.cx;
    v = camera.intrinsics.fy * c.y / c.z + camera.intrinsics.cy;
    z = c.z;
    return u >= 0 && v >= 0 && u < camera.width && v < camera.height;
}

std::array<double, 3> triangulate(const Camera& a, double au, double av,
                                  const Camera& b, double bu, double bv)
{
    const Vec3 oa = a.worldToCamera.center();
    const Vec3 ob = b.worldToCamera.center();
    const Vec3 da = arcmesh::normalized(probeUnproject(a, au, av, 1.0) - oa);
    const Vec3 db = arcmesh::normalized(probeUnproject(b, bu, bv, 1.0) - ob);
    const double aa = arcmesh::dot(da, da);
    const double bb = arcmesh::dot(da, db);
    const double cc = arcmesh::dot(db, db);
    const Vec3 w = oa - ob;
    const double d = arcmesh::dot(da, w);
    const double e = arcmesh::dot(db, w);
    const double den = aa * cc - bb * bb;
    if (std::fabs(den) < 1e-12) {
        return {0.0, 0.0, 0.0};
    }
    const double ta = (bb * e - cc * d) / den;
    const Vec3 p = oa + da * ta;
    return {p.x, p.y, p.z};
}

std::string number(double value)
{
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}

} // namespace

int main(int argc, char* argv[])
{
    try {
        const Options options = parse(argc, argv);
        const auto start = std::chrono::steady_clock::now();
        const std::array<int, 3> views{1, 3, 4};
        std::array<artifacts::DepthArtifact, 3> depth;
        std::array<Image, 3> images;
        for (int index = 0; index < 3; ++index) {
            depth[index] = artifacts::readDepth(
                options.fixture / "exact-depth" / (std::to_string(views[index]) + ".depth"));
            std::ostringstream imageName;
            imageName << "view-" << std::setw(3) << std::setfill('0') << (views[index] - 1)
                      << ".png";
            images[index] = loadImage(options.fixture / "images" / imageName.str());
        }
        const Camera& ref = depth[0].camera;
        const Mat3 kr = intrinsics(ref);
        const Mat3 krInv = inverse(kr);
        std::array<Mat3, 2> fundamental;
        for (int s = 0; s < 2; ++s) {
            const Camera& src = depth[s + 1].camera;
            const Mat3 rs = src.worldToCamera.rotation;
            const Mat3 rr = ref.worldToCamera.rotation;
            const Vec3 ts = src.worldToCamera.translation;
            const Vec3 tr = ref.worldToCamera.translation;
            const Mat3 rrel = multiply(rs, arcmesh::transpose(rr));
            const Vec3 trel = ts - rrel * tr;
            fundamental[s] = multiply(multiply(arcmesh::transpose(inverse(intrinsics(src))),
                                               probeSkew(trel)),
                                     multiply(rrel, krInv));
        }

        std::array<std::size_t, 2> visible{};
        std::array<std::array<std::size_t, 7>, 2> top{};
        std::array<std::size_t, 2> samples{};
        std::size_t topkTrackAttempts = 0;
        std::size_t topkTrackCorrect = 0;
        std::size_t topkTrackWrongFront = 0;
        std::size_t topkTrackWrongBehind = 0;
        std::size_t trackAttempts = 0;
        std::size_t trackVisible = 0;
        std::size_t trackCorrect = 0;
        std::size_t trackWrongFront = 0;
        std::size_t trackWrongBehind = 0;
        std::array<std::size_t, 2> acceptedVisible{};
        std::array<std::size_t, 2> acceptedCorrect{};
        std::array<std::size_t, 2> acceptedWrong{};
        std::array<std::size_t, 2> acceptedOccluded{};
        std::array<std::size_t, 2> backgroundSamples{};
        std::array<std::size_t, 2> backgroundAccepted{};
        std::array<std::size_t, 2> occludedTotal{};
        std::array<bool, 2> bestAccepted{};
        std::size_t backgroundRef = 0;
        std::size_t backgroundFalse = 0;
        std::size_t lowTexture = 0;
        const std::array<std::size_t, 7> ks{1, 3, 5, 10, 20, 50, 100};

        for (std::size_t index = 0; index < ref.width * ref.height; index += options.stride) {
            if (!depth[0].pixels[index].valid) {
                continue;
            }
            const int x = static_cast<int>(index % ref.width);
            const int y = static_cast<int>(index / ref.width);
            const double z = depth[0].pixels[index].depth;
            const Vec3 p = probeUnproject(ref, x, y, z);
            // Reference patch texture.
            double mean = 0.0;
            double sq = 0.0;
            for (int dy = -kPatch; dy <= kPatch; ++dy) {
                for (int dx = -kPatch; dx <= kPatch; ++dx) {
                    const double value = images[0].gray[static_cast<std::size_t>(y + dy) * ref.width + x + dx];
                    mean += value;
                    sq += value * value;
                }
            }
            mean /= 25.0;
            const double variance = std::max(0.0, sq / 25.0 - mean * mean);
            if (variance < 1e-6) {
                ++lowTexture;
                continue;
            }
            std::array<Candidate, 2> best;
            std::array<std::vector<Candidate>, 2> topCandidates;
            std::array<double, 2> trueU{};
            std::array<double, 2> trueV{};
            std::array<bool, 2> trueInside{};
            std::array<double, 2> trueZ{};
            bool trackUse = true;
            for (int s = 0; s < 2; ++s) {
                ++samples[s];
                const Camera& src = depth[s + 1].camera;
                trueInside[s] = probeProject(src, p, trueU[s], trueV[s], trueZ[s]);
                const Vec3 line = fundamental[s] * Vec3{static_cast<double>(x), static_cast<double>(y), 1.0};
                double u0 = 0.0;
                double v0 = 0.0;
                double u1 = static_cast<double>(src.width - 1);
                double v1 = static_cast<double>(src.height - 1);
                if (std::fabs(line.y) > 1e-9) {
                    v0 = -(line.x * u0 + line.z) / line.y;
                    v1 = -(line.x * u1 + line.z) / line.y;
                } else {
                    v0 = 0.0;
                    v1 = static_cast<double>(src.height - 1);
                    u0 = -(line.y * v0 + line.z) / line.x;
                    u1 = -(line.y * v1 + line.z) / line.x;
                }
                const double length = std::hypot(u1 - u0, v1 - v0);
                if (!(length > 1e-9)) {
                    continue;
                }
                const double dx = (u1 - u0) / length;
                const double dy = (v1 - v0) / length;
                std::vector<Candidate> candidates;
                for (double t = -length; t < 2.0 * length; t += 1.0) {
                    const double u = u0 + t * dx;
                    const double v = v0 + t * dy;
                    if (u < kPatch || v < kPatch || u >= src.width - kPatch ||
                        v >= src.height - kPatch) {
                        continue;
                    }
                    candidates.push_back({nccPatch(images[0], x, y, images[s + 1], u, v), u, v});
                }
                std::sort(candidates.begin(), candidates.end(),
                          [](const Candidate& a, const Candidate& b) { return a.score > b.score; });
                if (candidates.empty()) {
                    continue;
                }
                best[s] = candidates.front();
                topCandidates[s].assign(candidates.begin(),
                                        candidates.begin() + std::min<std::size_t>(10, candidates.size()));
                bestAccepted[s] = candidates.size() > 1 && best[s].score >= 0.7 &&
                                  best[s].score - candidates[1].score >= 0.05;
                if (!trueInside[s]) {
                    trackUse = false;
                    continue;
                }
                // Visibility of true correspondence in source exact depth.
                const int ti = static_cast<int>(std::llround(trueU[s]));
                const int tj = static_cast<int>(std::llround(trueV[s]));
                const auto& pixel = depth[s + 1].pixels[static_cast<std::size_t>(tj) * src.width + ti];
                if (!pixel.valid) {
                    ++backgroundRef;
                    ++backgroundSamples[s];
                    if (bestAccepted[s]) {
                        ++backgroundAccepted[s];
                    }
                    if (best[s].score > 0.7) {
                        ++backgroundFalse;
                    }
                    trackUse = false;
                    continue;
                }
                if (std::fabs(pixel.depth - trueZ[s]) > kTol) {
                    ++occludedTotal[s];
                    if (bestAccepted[s]) {
                        ++acceptedOccluded[s];
                    }
                    trackUse = false;
                    continue;
                }
                ++visible[s];
                if (!bestAccepted[s]) {
                    trackUse = false;
                } else {
                    ++acceptedVisible[s];
                    const double trueDistance = std::hypot(best[s].u - trueU[s], best[s].v - trueV[s]);
                    if (trueDistance <= 2.0) {
                        ++acceptedCorrect[s];
                    } else {
                        ++acceptedWrong[s];
                    }
                }
                // Rank of the candidate nearest the true correspondence.
                double bestDistance = 1e30;
                std::size_t trueIndex = 0;
                for (std::size_t c = 0; c < candidates.size(); ++c) {
                    const double distance =
                        std::hypot(candidates[c].u - trueU[s], candidates[c].v - trueV[s]);
                    if (distance < bestDistance) {
                        bestDistance = distance;
                        trueIndex = c;
                    }
                }
                for (std::size_t k = 0; k < ks.size(); ++k) {
                    if (trueIndex < ks[k]) {
                        ++top[s][k];
                    }
                }
            }
            if (!topCandidates[0].empty() && !topCandidates[1].empty()) {
                Vec3 chosen;
                double chosenCost = 1e30;
                for (const Candidate& a : topCandidates[0]) {
                    for (const Candidate& b : topCandidates[1]) {
                        const auto x3 = triangulate(ref, x, y, depth[1].camera, a.u, a.v);
                        const auto x4 = triangulate(ref, x, y, depth[2].camera, b.u, b.v);
                        const Vec3 sum{x3[0] + x4[0], x3[1] + x4[1], x3[2] + x4[2]};
                        const Vec3 track = sum * 0.5;
                        double ru = 0.0;
                        double rv = 0.0;
                        double rz = 0.0;
                        if (!probeProject(ref, track, ru, rv, rz)) {
                            continue;
                        }
                        const double e0 = std::hypot(ru - x, rv - y);
                        double u3 = 0.0, v3 = 0.0, z3 = 0.0;
                        double u4 = 0.0, v4 = 0.0, z4 = 0.0;
                        if (!probeProject(depth[1].camera, track, u3, v3, z3) ||
                            !probeProject(depth[2].camera, track, u4, v4, z4)) {
                            continue;
                        }
                        const double e3 = std::hypot(u3 - a.u, v3 - a.v);
                        const double e4 = std::hypot(u4 - b.u, v4 - b.v);
                        const double maxError = std::max({e0, e3, e4});
                        if (maxError > 2.0) {
                            continue;
                        }
                        const double photo = (1.0 - a.score) + (1.0 - b.score);
                        if (photo > 0.6) {
                            continue;
                        }
                        const double cost = photo + 0.02 * maxError;
                        if (cost < chosenCost) {
                            chosenCost = cost;
                            chosen = track;
                        }
                    }
                }
                if (chosenCost < 1e29) {
                    ++topkTrackAttempts;
                    double tu = 0.0, tv = 0.0, tz = 0.0;
                    if (!probeProject(ref, chosen, tu, tv, tz)) {
                        ++topkTrackWrongBehind;
                    } else if (std::fabs(tz - z) <= kTol) {
                        ++topkTrackCorrect;
                    } else if (tz < z - kTol) {
                        ++topkTrackWrongFront;
                    } else {
                        ++topkTrackWrongBehind;
                    }
                }
            }
            if (trackUse && bestAccepted[0] && bestAccepted[1] &&
                best[0].score > -1.5 && best[1].score > -1.5) {
                ++trackAttempts;
                // Both true correspondences visible and accepted; triangulate top-1.
                const auto q3 = best[0];
                const auto q4 = best[1];
                const auto x3 = triangulate(ref, x, y, depth[1].camera, q3.u, q3.v);
                const auto x4 = triangulate(ref, x, y, depth[2].camera, q4.u, q4.v);
                const Vec3 sum{x3[0] + x4[0], x3[1] + x4[1], x3[2] + x4[2]};
                const Vec3 track = sum * 0.5;
                ++trackVisible;
                double tu = 0.0;
                double tv = 0.0;
                double tz = 0.0;
                if (!probeProject(ref, track, tu, tv, tz)) {
                    ++trackWrongBehind;
                } else if (std::fabs(tz - z) <= kTol) {
                    ++trackCorrect;
                } else if (tz < z - kTol) {
                    ++trackWrongFront;
                } else {
                    ++trackWrongBehind;
                }
            }
        }

        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::ostringstream json;
        json << std::setprecision(17) << "{\n  \"schema_version\": 1,\n"
             << "  \"kind\": \"arcmesh_epipolar_probe\",\n"
             << "  \"fixture\": \"" << options.fixture.generic_string() << "\",\n"
             << "  \"views\": [1, 3, 4],\n  \"stride\": " << options.stride << ",\n"
             << "  \"patch_radius\": " << kPatch << ",\n"
             << "  \"samples\": [" << samples[0] << ", " << samples[1] << "],\n"
             << "  \"visible\": [" << visible[0] << ", " << visible[1] << "],\n"
             << "  \"background_ref\": " << backgroundRef << ",\n"
             << "  \"background_false_ncc_gt_0_7\": " << backgroundFalse << ",\n"
             << "  \"low_texture\": " << lowTexture << ",\n"
             << "  \"topk\": [";
        for (int s = 0; s < 2; ++s) {
            json << (s ? ", " : "") << "{";
            for (std::size_t k = 0; k < ks.size(); ++k) {
                json << (k ? ", " : "") << "\"top" << ks[k] << "\": "
                     << (visible[s] ? static_cast<double>(top[s][k]) / visible[s] : 0.0);
            }
            json << "}";
        }
        json << "],\n  \"accepted\": [";
        for (int s = 0; s < 2; ++s) {
            json << (s ? ", " : "") << "{\"visible\": " << acceptedVisible[s]
                 << ", \"correct\": " << acceptedCorrect[s]
                 << ", \"wrong\": " << acceptedWrong[s]
                 << ", \"occluded\": " << acceptedOccluded[s]
                 << ", \"background_samples\": " << backgroundSamples[s]
                 << ", \"background_accepted\": " << backgroundAccepted[s] << "}";
        }
        json << "],\n  \"occluded_total\": [" << occludedTotal[0] << ", " << occludedTotal[1]
             << "],\n  \"topk_track\": {\"attempts\": " << topkTrackAttempts
             << ", \"samples\": " << samples[0]
             << ", \"coverage\": "
             << (samples[0] ? static_cast<double>(topkTrackAttempts) / samples[0] : 0.0)
             << ", \"correct\": " << topkTrackCorrect
             << ", \"wrong_front\": " << topkTrackWrongFront
             << ", \"wrong_behind\": " << topkTrackWrongBehind
             << ", \"correct_fraction\": "
             << (topkTrackAttempts ? static_cast<double>(topkTrackCorrect) / topkTrackAttempts : 0.0)
             << "},\n  \"track\": {\"attempts\": " << trackAttempts
             << ", \"visible\": " << trackVisible << ", \"correct\": " << trackCorrect
             << ", \"wrong_front\": " << trackWrongFront
             << ", \"wrong_behind\": " << trackWrongBehind
             << ", \"correct_fraction\": "
             << (trackVisible ? static_cast<double>(trackCorrect) / trackVisible : 0.0)
             << "},\n  \"seconds\": " << seconds
             << ",\n  \"estimated_bytes\": "
             << (images[0].gray.size() * sizeof(float) * 3 + 512 * 64 * sizeof(Candidate))
             << ",\n  \"note\": \"exact depth/cameras label correctness only; correspondence uses RGB; pair top-K and a three-view track\"\n}\n";
        std::ofstream out(options.out, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("cannot write " + options.out.generic_string());
        }
        out << json.str();
        std::cout << json.str();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "epipolar_probe: " << error.what() << '\n';
        return 1;
    }
}
