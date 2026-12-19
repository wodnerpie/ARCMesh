// Offline W1 scoring seam (never part of production `arcmesh align`): compares a native
// align output (COLMAP text model) with an independent reference text model through ONE
// global Sim(3) fitted on the common registered camera centers (Umeyama/Horn, FP64).
// Reports per-camera rotation error, camera-center error (absolute and relative to the
// reference scene diameter), translation error, the fitted gauge, the native model's own
// track reprojection statistics, track support and graph connectivity, and evaluates the
// preregistered dev thresholds from runs/w1-own-plan.md (defaults hardcoded below; they were
// frozen before any run). Reference data is used here only for scoring.
//
//   arcmesh_sfm_score --model OUR_TEXT_DIR --reference REF_TEXT_DIR --out report.json

#include "colmap/diagnostics.h"
#include "colmap/model.h"
#include "geometry/math.h"
#include "geometry/se3.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace arcmesh;

struct Options {
    std::filesystem::path model;
    std::filesystem::path reference;
    std::filesystem::path out;
    int minRegistered = 10;
    int totalImages = 12;
    double rotMedianDeg = 1.0;
    double rotMaxDeg = 3.0;
    double centerMedianRel = 0.01;
    double centerMaxRel = 0.03;
    double trackMeanPx = 2.0;
    double trackP95Px = 5.0;
    int minTracksLen3 = 500;
};

Options parse(int argc, char* argv[])
{
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        auto value = [&]() {
            if (++index == argc) {
                throw std::invalid_argument("missing value for " + flag);
            }
            return std::string(argv[index]);
        };
        if (flag == "--model") {
            options.model = value();
        } else if (flag == "--reference") {
            options.reference = value();
        } else if (flag == "--out") {
            options.out = value();
        } else if (flag == "--min-registered") {
            options.minRegistered = std::stoi(value());
        } else if (flag == "--total-images") {
            options.totalImages = std::stoi(value());
        } else {
            throw std::invalid_argument("unknown flag " + flag);
        }
    }
    if (options.model.empty() || options.reference.empty()) {
        throw std::invalid_argument("--model and --reference are required");
    }
    return options;
}

std::string num(double value)
{
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.10g", value);
    return buffer;
}

std::string esc(const std::string& text)
{
    std::string out;
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
        }
        out += c;
    }
    return out;
}

// Horn quaternion rotation maximizing sum (Q_i . R P_i) over centered point sets.
Mat3 hornRotation(const std::vector<Vec3>& p, const std::vector<Vec3>& q)
{
    // Cross-covariance S = sum p q^T; the optimal rotation maximizes trace(R S) with
    // R = V U^T from the SVD of S, computed here via the eigendecomposition of the
    // symmetric 4x4 quaternion matrix built from S (Horn 1987).
    double sxx = 0, sxy = 0, sxz = 0, syx = 0, syy = 0, syz = 0, szx = 0, szy = 0, szz = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        sxx += p[i].x * q[i].x;
        sxy += p[i].x * q[i].y;
        sxz += p[i].x * q[i].z;
        syx += p[i].y * q[i].x;
        syy += p[i].y * q[i].y;
        syz += p[i].y * q[i].z;
        szx += p[i].z * q[i].x;
        szy += p[i].z * q[i].y;
        szz += p[i].z * q[i].z;
    }
    double n[4][4];
    n[0][0] = sxx + syy + szz;
    n[0][1] = syz - szy;
    n[0][2] = szx - sxz;
    n[0][3] = sxy - syx;
    n[1][0] = syz - szy;
    n[1][1] = sxx - syy - szz;
    n[1][2] = sxy + syx;
    n[1][3] = szx + sxz;
    n[2][0] = szx - sxz;
    n[2][1] = sxy + syx;
    n[2][2] = -sxx + syy - szz;
    n[2][3] = syz + szy;
    n[3][0] = sxy - syx;
    n[3][1] = szx + sxz;
    n[3][2] = syz + szy;
    n[3][3] = -sxx - syy + szz;
    // Jacobi eigenvalue iteration on the symmetric 4x4.
    double a[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            a[i][j] = n[i][j];
        }
    }
    double v[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                off += a[i][j] * a[i][j];
            }
        }
        if (off < 1e-30) {
            break;
        }
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                if (std::fabs(a[i][j]) < 1e-300) {
                    continue;
                }
                const double theta = (a[j][j] - a[i][i]) / (2.0 * a[i][j]);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) /
                                 (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for (int k = 0; k < 4; ++k) {
                    const double aik = a[i][k];
                    const double ajk = a[j][k];
                    a[i][k] = c * aik - s * ajk;
                    a[j][k] = s * aik + c * ajk;
                }
                for (int k = 0; k < 4; ++k) {
                    const double aki = a[k][i];
                    const double akj = a[k][j];
                    a[k][i] = c * aki - s * akj;
                    a[k][j] = s * aki + c * akj;
                }
                for (int k = 0; k < 4; ++k) {
                    const double vik = v[k][i];
                    const double vjk = v[k][j];
                    v[k][i] = c * vik - s * vjk;
                    v[k][j] = s * vik + c * vjk;
                }
            }
        }
    }
    int best = 0;
    for (int i = 1; i < 4; ++i) {
        if (a[i][i] > a[best][best]) {
            best = i;
        }
    }
    double qw = v[0][best];
    double qx = v[1][best];
    double qy = v[2][best];
    double qz = v[3][best];
    const double nrm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    qw /= nrm;
    qx /= nrm;
    qy /= nrm;
    qz /= nrm;
    Mat3 r{};
    r.at(0, 0) = 1 - 2 * (qy * qy + qz * qz);
    r.at(0, 1) = 2 * (qx * qy - qz * qw);
    r.at(0, 2) = 2 * (qx * qz + qy * qw);
    r.at(1, 0) = 2 * (qx * qy + qz * qw);
    r.at(1, 1) = 1 - 2 * (qx * qx + qz * qz);
    r.at(1, 2) = 2 * (qy * qz - qx * qw);
    r.at(2, 0) = 2 * (qx * qz - qy * qw);
    r.at(2, 1) = 2 * (qy * qz + qx * qw);
    r.at(2, 2) = 1 - 2 * (qx * qx + qy * qy);
    return r;
}

double rotationAngleDeg(const Mat3& a, const Mat3& b)
{
    const Mat3 product = a * transpose(b);
    double cosine = (product.at(0, 0) + product.at(1, 1) + product.at(2, 2) - 1.0) * 0.5;
    cosine = std::min(1.0, std::max(-1.0, cosine));
    return std::acos(cosine) * 180.0 / 3.14159265358979323846;
}

} // namespace

int main(int argc, char* argv[])
{
    try {
        const Options options = parse(argc, argv);
        const ColmapModel ours = loadColmapTextModel(options.model);
        const ColmapModel reference = loadColmapTextModel(options.reference);
        std::map<std::string, ColmapImage> refByName;
        for (const auto& entry : reference.images) {
            refByName[entry.second.name] = entry.second;
        }
        // Common images by name.
        std::vector<std::string> common;
        for (const auto& entry : ours.images) {
            if (refByName.count(entry.second.name) != 0) {
                common.push_back(entry.second.name);
            }
        }
        std::sort(common.begin(), common.end());
        if (common.size() < 2) {
            throw std::runtime_error("fewer than two common images between the models");
        }
        std::vector<Vec3> centersOurs;
        std::vector<Vec3> centersRef;
        for (const std::string& name : common) {
            const ColmapImage& o = ours.images.at(
                [&] {
                    for (const auto& entry : ours.images) {
                        if (entry.second.name == name) {
                            return entry.first;
                        }
                    }
                    throw std::runtime_error("missing " + name);
                }());
            const ColmapImage& r = refByName.at(name);
            centersOurs.push_back(o.worldToCamera.applyInverse({0, 0, 0}));
            centersRef.push_back(r.worldToCamera.applyInverse({0, 0, 0}));
        }
        // One global Sim(3) from our centers to the reference centers (Umeyama scale + Horn).
        Vec3 meanO{0, 0, 0};
        Vec3 meanR{0, 0, 0};
        for (std::size_t i = 0; i < common.size(); ++i) {
            meanO = meanO + centersOurs[i];
            meanR = meanR + centersRef[i];
        }
        meanO = meanO / static_cast<double>(common.size());
        meanR = meanR / static_cast<double>(common.size());
        std::vector<Vec3> p(centersOurs.size());
        std::vector<Vec3> q(centersRef.size());
        double varP = 0.0;
        for (std::size_t i = 0; i < common.size(); ++i) {
            p[i] = centersOurs[i] - meanO;
            q[i] = centersRef[i] - meanR;
            varP += dot(p[i], p[i]);
        }
        varP /= static_cast<double>(common.size());
        const Mat3 rotation = hornRotation(p, q);
        double scale = 0.0;
        for (std::size_t i = 0; i < common.size(); ++i) {
            scale += dot(q[i], rotation * p[i]);
        }
        scale = varP > 0.0 ? scale / (varP * static_cast<double>(common.size())) : 1.0;
        const Vec3 translation = meanR - scale * (rotation * meanO);
        // Reference scene diameter for relative errors.
        double diameter = 0.0;
        for (std::size_t i = 0; i < centersRef.size(); ++i) {
            for (std::size_t j = i + 1; j < centersRef.size(); ++j) {
                diameter = std::max(diameter, norm(centersRef[i] - centersRef[j]));
            }
        }
        // Per-image errors after applying the Sim(3) to our model.
        std::vector<double> rotErrors;
        std::vector<double> centerErrorsRel;
        std::vector<double> transErrorsRel;
        std::string imagesJson;
        for (std::size_t i = 0; i < common.size(); ++i) {
            std::uint64_t id = 0;
            for (const auto& entry : ours.images) {
                if (entry.second.name == common[i]) {
                    id = entry.first;
                }
            }
            const ColmapImage& o = ours.images.at(id);
            const ColmapImage& r = refByName.at(common[i]);
            const Mat3 rotOursTransformed = o.worldToCamera.rotation * transpose(rotation);
            const Vec3 centerTransformed =
                scale * (rotation * centersOurs[i]) + translation;
            const Vec3 transTransformed =
                scale * o.worldToCamera.translation - rotOursTransformed * translation;
            const double rotErr = rotationAngleDeg(rotOursTransformed, r.worldToCamera.rotation);
            const double centerErr = norm(centerTransformed - centersRef[i]);
            const double transErr = norm(transTransformed - r.worldToCamera.translation);
            rotErrors.push_back(rotErr);
            centerErrorsRel.push_back(diameter > 0.0 ? centerErr / diameter : 0.0);
            transErrorsRel.push_back(diameter > 0.0 ? transErr / diameter : 0.0);
            if (!imagesJson.empty()) {
                imagesJson += ',';
            }
            imagesJson += "{\"name\":\"" + esc(common[i]) + "\",\"rot_err_deg\":" +
                          num(rotErr) + ",\"center_err\":" + num(centerErr) +
                          ",\"center_err_rel\":" + num(centerErrorsRel.back()) +
                          ",\"trans_err_rel\":" + num(transErrorsRel.back()) + '}';
        }
        std::sort(rotErrors.begin(), rotErrors.end());
        std::sort(centerErrorsRel.begin(), centerErrorsRel.end());
        std::sort(transErrorsRel.begin(), transErrorsRel.end());
        const auto median = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v.empty() ? 0.0 : v[v.size() / 2];
        };
        const double rotMedian = median(rotErrors);
        const double rotMax = rotErrors.empty() ? 0.0 : rotErrors.back();
        const double centerMedian = median(centerErrorsRel);
        const double centerMax = centerErrorsRel.empty() ? 0.0 : centerErrorsRel.back();
        // Track support and connectivity of our model.
        const ColmapDiagnostics diagnostics = diagnoseColmapModel(ours);
        int tracksLen3 = 0;
        int finitePoints = 0;
        for (const auto& entry : ours.points) {
            if (entry.second.track.size() >= 3) {
                ++tracksLen3;
            }
            if (isFinite(entry.second.position)) {
                ++finitePoints;
            }
        }
        // Union-find over images sharing a 3D point.
        std::unordered_map<std::uint64_t, std::uint64_t> parent;
        auto find = [&](std::uint64_t x) {
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        };
        for (const auto& entry : ours.images) {
            parent[entry.first] = entry.first;
        }
        for (const auto& entry : ours.points) {
            for (std::size_t i = 1; i < entry.second.track.size(); ++i) {
                const std::uint64_t a = find(entry.second.track[0].imageId);
                const std::uint64_t b = find(entry.second.track[i].imageId);
                if (a != b) {
                    parent[a] = b;
                }
            }
        }
        std::map<std::uint64_t, int> componentSizes;
        for (const auto& entry : ours.images) {
            ++componentSizes[find(entry.first)];
        }
        int largestComponent = 0;
        int components = 0;
        for (const auto& entry : componentSizes) {
            largestComponent = std::max(largestComponent, entry.second);
            ++components;
        }
        const int registered = static_cast<int>(ours.images.size());
        // Threshold evaluation (preregistered defaults).
        const bool passRegistered = registered >= options.minRegistered;
        const bool passRot = rotMedian <= options.rotMedianDeg && rotMax <= options.rotMaxDeg;
        const bool passCenter =
            centerMedian <= options.centerMedianRel && centerMax <= options.centerMaxRel;
        const bool passTrack = diagnostics.meanReprojectionErrorPx <= options.trackMeanPx &&
                               diagnostics.p95ReprojectionErrorPx <= options.trackP95Px;
        const bool passSupport = tracksLen3 >= options.minTracksLen3 &&
                                 finitePoints == static_cast<int>(ours.points.size());
        const bool passSingleComponent = components == 1 &&
                                         largestComponent == registered;
        const bool pass = passRegistered && passRot && passCenter && passTrack && passSupport &&
                          passSingleComponent;
        std::string text =
            "{\"model\":\"" + esc(options.model.string()) + "\",\"reference\":\"" +
            esc(options.reference.string()) + "\",\"common_images\":" +
            std::to_string(common.size()) + ",\"registered\":" + std::to_string(registered) +
            ",\"sim3\":{\"scale\":" + num(scale) + ",\"diameter_ref\":" + num(diameter) +
            "},\"rotation_err_deg\":{\"median\":" + num(rotMedian) + ",\"max\":" + num(rotMax) +
            "},\"center_err_rel\":{\"median\":" + num(centerMedian) + ",\"max\":" + num(centerMax) +
            "},\"trans_err_rel\":{\"median\":" + num(median(transErrorsRel)) +
            ",\"max\":" + (transErrorsRel.empty() ? std::string("0") : num(transErrorsRel.back())) +
            "},\"track_reprojection_px\":{\"mean\":" + num(diagnostics.meanReprojectionErrorPx) +
            ",\"median\":" + num(diagnostics.medianReprojectionErrorPx) + ",\"p95\":" +
            num(diagnostics.p95ReprojectionErrorPx) + ",\"max\":" +
            num(diagnostics.maxReprojectionErrorPx) + "},\"points\":" +
            std::to_string(ours.points.size()) + ",\"tracks_len_ge_3\":" + std::to_string(tracksLen3) +
            ",\"finite_points\":" + std::to_string(finitePoints) + ",\"components\":" +
            std::to_string(components) + ",\"largest_component\":" + std::to_string(largestComponent) +
            ",\"thresholds\":{\"registered\":" + (passRegistered ? "true" : "false") +
            ",\"rotation\":" + (passRot ? "true" : "false") + ",\"center\":" +
            (passCenter ? "true" : "false") + ",\"track_reprojection\":" +
            (passTrack ? "true" : "false") + ",\"support\":" + (passSupport ? "true" : "false") +
            ",\"single_component\":" + (passSingleComponent ? "true" : "false") +
            "},\"pass\":" + (pass ? "true" : "false") + ",\"images\":[" + imagesJson + "]}\n";
        if (!options.out.empty()) {
            std::ofstream file(options.out, std::ios::binary);
            file << text;
        }
        std::cout << text;
        return pass ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "sfm_score failed: " << error.what() << '\n';
        return 2;
    }
}
