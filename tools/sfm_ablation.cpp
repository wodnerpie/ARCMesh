// Offline W1 diagnostic (never part of production `arcmesh align`): evaluates the native
// two-view verifier, the native extractor/matcher and the full native incremental driver
// against trusted SIFT correspondences exported from an independent reference database
// (runs/w1-own-export-fixture.py -> ARCABL01 binary fixture). Reference poses/calibration are
// used ONLY here, at the evaluation seam, for gauge/pose checks and precision/recall scoring;
// nothing in this tool is reachable from `arcmesh align`.
//
// Modes:
//   verify           --fixture F --reference REF_TEXT_DIR --focal-list a,b,c --out report.json
//                      Runs the native verifyPair on the trusted inlier matches of every pair
//                      at every focal candidate; compares the recovered relative pose with the
//                      reference relative pose (rotation angle, translation direction, baseline).
//   match            --fixture F --images DIR --out report.json
//                      Decodes the real images, runs the native extractor + matcher on all pairs,
//                      and scores precision/recall against the trusted inlier set (a native match
//                      is correct when both endpoints lie within 2 px of a trusted match).
//   pipeline         --fixture F --focal-list a,b,c --out report.json
//                      Full native alignFeatures driven by the trusted SIFT descriptors through
//                      the native matcher (no injected matches).
//   pipeline-inject  --fixture F --focal-list a,b,c --out report.json
//                      Full native alignFeatures with the trusted inlier matches injected
//                      through the AlignOptions::injectedMatches evaluation seam.

#include "app/json.h"
#include "colmap/model.h"
#include "geometry/math.h"
#include "geometry/se3.h"
#include "image/decode.h"
#include "sfm/extract_opencv.h"
#include "sfm/verify_opencv.h"
#include "sfm/five_point.h"
#include "sfm/features.h"
#include "sfm/incremental.h"
#include "sfm/matching.h"
#include "sfm/two_view.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace arcmesh;
using namespace arcmesh::sfm;

struct FixtureImage {
    std::uint64_t id = 0;
    std::string name;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<FeaturePoint> keypoints;
    std::vector<std::uint8_t> descriptors; // rows*128, COLMAP uint8 SIFT
};

struct FixturePair {
    std::uint64_t firstId = 0;
    std::uint64_t secondId = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> matches;
};

struct Fixture {
    std::vector<FixtureImage> images;
    std::vector<FixturePair> pairs;
};

struct Reader {
    const std::uint8_t* data;
    std::size_t size;
    std::size_t pos = 0;
    template <typename T>
    T read()
    {
        if (pos + sizeof(T) > size) {
            throw std::runtime_error("fixture truncated");
        }
        T value;
        std::memcpy(&value, data + pos, sizeof(T));
        pos += sizeof(T);
        return value;
    }
    std::string readString()
    {
        const std::uint32_t length = read<std::uint32_t>();
        if (pos + length > size) {
            throw std::runtime_error("fixture truncated (string)");
        }
        std::string value(reinterpret_cast<const char*>(data + pos), length);
        pos += length;
        return value;
    }
    std::vector<std::uint8_t> readBytes(std::size_t count)
    {
        if (pos + count > size) {
            throw std::runtime_error("fixture truncated (bytes)");
        }
        std::vector<std::uint8_t> out(data + pos, data + pos + count);
        pos += count;
        return out;
    }
};

Fixture loadFixture(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot open fixture " + path.string());
    }
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(file)),
                                    std::istreambuf_iterator<char>());
    Reader reader{bytes.data(), bytes.size()};
    char magic[8];
    std::memcpy(magic, reader.readBytes(8).data(), 8);
    if (std::memcmp(magic, "ARCABL01", 8) != 0) {
        throw std::runtime_error("bad fixture magic");
    }
    Fixture fixture;
    const std::uint32_t imageCount = reader.read<std::uint32_t>();
    for (std::uint32_t index = 0; index < imageCount; ++index) {
        FixtureImage image;
        image.id = reader.read<std::uint64_t>();
        image.name = reader.readString();
        image.width = reader.read<std::uint32_t>();
        image.height = reader.read<std::uint32_t>();
        const std::uint32_t keypointCount = reader.read<std::uint32_t>();
        image.keypoints.reserve(keypointCount);
        for (std::uint32_t k = 0; k < keypointCount; ++k) {
            const double x = reader.read<double>();
            const double y = reader.read<double>();
            image.keypoints.push_back({x, y});
        }
        image.descriptors = reader.readBytes(static_cast<std::size_t>(keypointCount) * 128);
        fixture.images.push_back(std::move(image));
    }
    const std::uint32_t pairCount = reader.read<std::uint32_t>();
    for (std::uint32_t index = 0; index < pairCount; ++index) {
        FixturePair pair;
        pair.firstId = reader.read<std::uint32_t>();
        pair.secondId = reader.read<std::uint32_t>();
        const std::uint32_t matchCount = reader.read<std::uint32_t>();
        pair.matches.reserve(matchCount);
        for (std::uint32_t m = 0; m < matchCount; ++m) {
            const std::uint32_t a = reader.read<std::uint32_t>();
            const std::uint32_t b = reader.read<std::uint32_t>();
            pair.matches.push_back({a, b});
        }
        reader.read<std::uint8_t>(); // has reference pose flag (unused; poses come from the model)
        fixture.pairs.push_back(std::move(pair));
    }
    return fixture;
}

std::vector<double> parseFocalList(const std::string& text)
{
    std::vector<double> values;
    std::size_t pos = 0;
    while (pos <= text.size()) {
        const std::size_t comma = text.find(',', pos);
        const std::string token =
            text.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!token.empty()) {
            values.push_back(std::stod(token));
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    if (values.empty()) {
        throw std::invalid_argument("empty focal list");
    }
    return values;
}


static std::function<void(const std::string&)> g_debugSink =
    [](const std::string& line) { std::cerr << "[dbg] " << line << '\n'; };

static ImageFeatures extractWith(const std::filesystem::path& file, std::uint64_t id,
                                 const std::string& name, const std::string& extractor)
{
    const DecodedImage decoded = decodeImage(file);
    FeatureOptions featureOptions;
    featureOptions.maxKeypoints = 8000;
    featureOptions.contrastThreshold = 0.02;
    return extractor == "opencv" ? extractFeaturesOpencv(decoded.pixels, id, name, featureOptions)
                                 : extractFeatures(decoded.pixels, id, name, featureOptions);
}

struct Options {
    std::string mode;
    std::string extractor = "opencv";
    std::string verifier = "native";
    std::filesystem::path fixture;
    std::filesystem::path reference;
    std::filesystem::path images;
    std::filesystem::path out;
    std::filesystem::path modelOut; // optional COLMAP text model export (diagnostics only)
    std::filesystem::path pnpInput; // optional isolated PnP probe input (diagnostics only)
    double pnpFocal = 480.0;
    std::uint32_t pnpWidth = 512;
    std::uint32_t pnpHeight = 512;
    bool pnpLocal = false;
    bool calibratedRefit = false;
    std::vector<double> focalList = {0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2};
};

Options parse(int argc, char* argv[])
{
    Options options;
    if (argc < 2) {
        throw std::invalid_argument("usage: sfm_ablation MODE [--fixture F] [--reference DIR] "
                                    "[--images DIR] [--focal-list a,b,c] [--out report.json]");
    }
    options.mode = argv[1];
    for (int index = 2; index < argc; ++index) {
        const std::string flag = argv[index];
        auto value = [&]() {
            if (++index == argc) {
                throw std::invalid_argument("missing value for " + flag);
            }
            return std::string(argv[index]);
        };
        if (flag == "--fixture") {
            options.fixture = value();
        } else if (flag == "--reference") {
            options.reference = value();
        } else if (flag == "--images") {
            options.images = value();
        } else if (flag == "--out") {
            options.out = value();
        } else if (flag == "--model-out") {
            options.modelOut = value();
        } else if (flag == "--pnp-input") {
            options.pnpInput = value();
        } else if (flag == "--pnp-focal") {
            options.pnpFocal = std::stod(value());
        } else if (flag == "--pnp-width") {
            options.pnpWidth = static_cast<std::uint32_t>(std::stoul(value()));
        } else if (flag == "--pnp-height") {
            options.pnpHeight = static_cast<std::uint32_t>(std::stoul(value()));
        } else if (flag == "--pnp-local") {
            options.pnpLocal = true;
        } else if (flag == "--calibrated-refit") {
            options.calibratedRefit = true;
        } else if (flag == "--extractor") {
            options.extractor = value();
        } else if (flag == "--verifier") {
            options.verifier = value();
        } else if (flag == "--focal-list") {
            options.focalList = parseFocalList(value());
        } else {
            throw std::invalid_argument("unknown flag " + flag);
        }
    }
    if (options.fixture.empty() && options.mode != "pnp-probe" &&
        options.mode != "five-point-probe") {
        throw std::invalid_argument("--fixture is required");
    }
    return options;
}

// Relative pose of `second` in `first`'s camera frame from two world-to-camera poses:
// Xc2 = R2 R1^T Xc1 + (t2 - R2 R1^T t1), so with the first camera at the origin the
// second camera's world-to-camera pose is (R2 R1^T, t2 - R2 R1^T t1).
Rigid3 relativePose(const Rigid3& first, const Rigid3& second)
{
    Rigid3 result;
    result.rotation = second.rotation * transpose(first.rotation);
    result.translation = second.translation - result.rotation * first.translation;
    return result;
}

double rotationAngleDeg(const Mat3& a, const Mat3& b)
{
    const Mat3 product = a * transpose(b);
    double cosine = (product.at(0, 0) + product.at(1, 1) + product.at(2, 2) - 1.0) * 0.5;
    cosine = std::min(1.0, std::max(-1.0, cosine));
    return std::acos(cosine) * 180.0 / 3.14159265358979323846;
}

double angleBetweenDeg(const Vec3& a, const Vec3& b)
{
    const double na = norm(a);
    const double nb = norm(b);
    if (na < 1e-12 || nb < 1e-12) {
        return 180.0;
    }
    double cosine = dot(a, b) / (na * nb);
    cosine = std::min(1.0, std::max(-1.0, cosine));
    return std::acos(cosine) * 180.0 / 3.14159265358979323846;
}

std::string escJson(const std::string& text)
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

void writeReport(const Options& options, const std::string& body)
{
    std::string text = "{\"mode\":\"" + escJson(options.mode) + "\",\"fixture\":\"" +
                       escJson(options.fixture.string()) + "\"," + body + "}\n";
    if (!options.out.empty()) {
        std::ofstream file(options.out, std::ios::binary);
        file << text;
    }
    std::cout << text;
}

// ---------------------------------------------------------------------------
// verify mode: native verifier on trusted matches across focal candidates.
// ---------------------------------------------------------------------------
int runVerify(const Options& options)
{
    const Fixture fixture = loadFixture(options.fixture);
    if (options.reference.empty()) {
        throw std::invalid_argument("verify mode needs --reference TEXT_MODEL_DIR");
    }
    const ColmapModel reference = loadColmapTextModel(options.reference);
    std::map<std::string, ColmapImage> referenceByName;
    for (const auto& entry : reference.images) {
        referenceByName[entry.second.name] = entry.second;
    }
    std::map<std::uint64_t, std::size_t> indexOfId;
    for (std::size_t index = 0; index < fixture.images.size(); ++index) {
        indexOfId[fixture.images[index].id] = index;
    }
    std::string pairsJson;
    int totalOk = 0;
    for (const FixturePair& pair : fixture.pairs) {
        const FixtureImage& first = fixture.images[indexOfId.at(pair.firstId)];
        const FixtureImage& second = fixture.images[indexOfId.at(pair.secondId)];
        const auto refA = referenceByName.find(first.name);
        const auto refB = referenceByName.find(second.name);
        if (refA == referenceByName.end() || refB == referenceByName.end()) {
            continue;
        }
        const Rigid3 refRelative =
            relativePose(refA->second.worldToCamera, refB->second.worldToCamera);
        std::string focalJson;
        for (const double factor : options.focalList) {
            const Intrinsics intrinsicsFirst = priorIntrinsics(first.width, first.height, factor);
            const Intrinsics intrinsicsSecond = priorIntrinsics(second.width, second.height, factor);
            TwoViewOptions twoView;
            const TwoViewResult result =
                options.verifier == "opencv"
                    ? verifyPairOpencv(intrinsicsFirst, intrinsicsSecond, first.keypoints,
                                       second.keypoints, pair.matches, twoView)
                    : verifyPair(intrinsicsFirst, intrinsicsSecond, first.keypoints,
                                 second.keypoints, pair.matches, twoView);
            std::string entry = "{\"factor\":" + std::to_string(factor) + ",\"ok\":" +
                                (result.ok ? "true" : "false") + ",\"inliers\":" +
                                std::to_string(static_cast<int>([&] {
                                    std::size_t n = 0;
                                    for (const char flag : result.inliers) {
                                        if (flag != 0) {
                                            ++n;
                                        }
                                    }
                                    return n;
                                }())) +
                                ",\"mean_sampson_px\":" +
                                std::to_string(result.meanSampsonError);
            if (!result.ok) {
                entry += ",\"rejection\":\"" + result.rejection + "\"";
            } else {
                ++totalOk;
                entry += ",\"rot_err_deg\":" +
                         std::to_string(rotationAngleDeg(result.relativePose.rotation,
                                                         refRelative.rotation)) +
                         ",\"t_dir_err_deg\":" +
                         std::to_string(angleBetweenDeg(result.relativePose.translation,
                                                        refRelative.translation)) +
                         ",\"baseline_ratio\":" +
                         std::to_string(norm(result.relativePose.translation) /
                                        std::max(norm(refRelative.translation), 1e-12));
            }
            entry += '}';
            if (!focalJson.empty()) {
                focalJson += ',';
            }
            focalJson += entry;
        }
        if (!pairsJson.empty()) {
            pairsJson += ',';
        }
        pairsJson += "{\"pair\":\"" + first.name + "-" + second.name + "\",\"trusted_matches\":" +
                     std::to_string(pair.matches.size()) + ",\"focals\":[" + focalJson + "]}";
    }
    writeReport(options, "\"pairs_ok_any_focal\":" + std::to_string(totalOk) + ",\"pairs\":[" +
                             pairsJson + "]");
    return 0;
}

// ---------------------------------------------------------------------------
// match mode: native extractor + matcher scored against the trusted set.
// ---------------------------------------------------------------------------
int runMatch(const Options& options)
{
    const Fixture fixture = loadFixture(options.fixture);
    if (options.images.empty()) {
        throw std::invalid_argument("match mode needs --images DIR");
    }
    // Optional gold via shared reference 3D point ids: a native match (i in A, j in B) is
    // correct iff some reference 3D point is observed in A within 2.5 px of keypoint i and
    // in B within 2.5 px of keypoint j. Robust to the two extractors localizing differently.
    std::map<std::string, std::vector<std::pair<Vec2, std::uint64_t>>> refObsByImage;
    if (!options.reference.empty()) {
        const ColmapModel reference = loadColmapTextModel(options.reference);
        for (const auto& entry : reference.images) {
            std::vector<std::pair<Vec2, std::uint64_t>> observations;
            for (const ColmapObservation& observation : entry.second.points2D) {
                if (observation.point3DId != 0) {
                    observations.push_back({observation.pixel, observation.point3DId});
                }
            }
            refObsByImage[entry.second.name] = std::move(observations);
        }
    }
    std::map<std::string, std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(options.images)) {
        if (entry.is_regular_file()) {
            files[entry.path().filename().string()] = entry.path();
        }
    }
    // Native features per fixture image, in fixture order.
    std::vector<ImageFeatures> native(fixture.images.size());
    std::map<std::uint64_t, std::size_t> indexOfId;
    for (std::size_t index = 0; index < fixture.images.size(); ++index) {
        indexOfId[fixture.images[index].id] = index;
        const FixtureImage& image = fixture.images[index];
        const auto file = files.find(image.name);
        if (file == files.end()) {
            throw std::runtime_error("missing image file for " + image.name);
        }
        const DecodedImage decoded = decodeImage(file->second);
        native[index] = extractWith(file->second, image.id, image.name, options.extractor);
    }
    // Trusted gold set per pair: (firstId, secondId) -> matches.
    std::map<std::pair<std::uint64_t, std::uint64_t>,
             const std::vector<std::pair<std::uint32_t, std::uint32_t>>*>
        gold;
    for (const FixturePair& pair : fixture.pairs) {
        gold[{pair.firstId, pair.secondId}] = &pair.matches;
    }
    std::string pairsJson;
    int totalNative = 0;
    int totalCorrect = 0;
    int totalGold = 0;
    double sumPrecision = 0.0;
    int precisionPairs = 0;
    for (std::size_t first = 0; first < fixture.images.size(); ++first) {
        for (std::size_t second = first + 1; second < fixture.images.size(); ++second) {
            const ImageFeatures& a = native[first];
            const ImageFeatures& b = native[second];
            const auto matches = matchImagePair(nullptr, a, b, MatchOptions{});
            totalNative += static_cast<int>(matches.size());
            const auto goldIt = gold.find({fixture.images[first].id, fixture.images[second].id});
            if (goldIt == gold.end()) {
                continue;
            }
            const FixtureImage& goldA = fixture.images[first];
            const FixtureImage& goldB = fixture.images[second];
            const auto& trusted = *goldIt->second;
            totalGold += static_cast<int>(trusted.size());
            // A native match is correct when both endpoints lie within 2 px of a trusted
            // match's endpoints (the trusted keypoints are the reference extractor's), or,
            // when a reference model is given, when both endpoints see the same reference 3D
            // point within 2.5 px (robust to the two extractors localizing differently).
            int correct = 0;
            std::vector<char> covered(trusted.size(), 0);
            const auto& refA = refObsByImage.count(a.name) ? refObsByImage.at(a.name)
                                                            : std::vector<std::pair<Vec2, std::uint64_t>>{};
            const auto& refB = refObsByImage.count(b.name) ? refObsByImage.at(b.name)
                                                            : std::vector<std::pair<Vec2, std::uint64_t>>{};
            for (const auto& match : matches) {
                const FeaturePoint& pa = a.keypoints[match.first];
                const FeaturePoint& pb = b.keypoints[match.second];
                bool isCorrect = false;
                for (std::size_t t = 0; t < trusted.size() && !isCorrect; ++t) {
                    const FeaturePoint& qa = goldA.keypoints[trusted[t].first];
                    const FeaturePoint& qb = goldB.keypoints[trusted[t].second];
                    if (std::hypot(pa.x - qa.x, pa.y - qa.y) <= 2.0 &&
                        std::hypot(pb.x - qb.x, pb.y - qb.y) <= 2.0) {
                        isCorrect = true;
                        covered[t] = 1;
                    }
                }
                if (!isCorrect && !refA.empty() && !refB.empty()) {
                    for (const auto& oa : refA) {
                        if (std::hypot(pa.x - oa.first.x, pa.y - oa.first.y) > 2.5) {
                            continue;
                        }
                        for (const auto& ob : refB) {
                            if (ob.second == oa.second &&
                                std::hypot(pb.x - ob.first.x, pb.y - ob.first.y) <= 2.5) {
                                isCorrect = true;
                                break;
                            }
                        }
                        if (isCorrect) {
                            break;
                        }
                    }
                }
                if (isCorrect) {
                    ++correct;
                }
            }
            int coveredCount = 0;
            for (const char flag : covered) {
                if (flag != 0) {
                    ++coveredCount;
                }
            }
            totalCorrect += correct;
            const double precision =
                matches.empty() ? 0.0 : static_cast<double>(correct) / matches.size();
            const double recall =
                trusted.empty() ? 0.0 : static_cast<double>(coveredCount) / trusted.size();
            sumPrecision += precision;
            ++precisionPairs;
            if (!pairsJson.empty()) {
                pairsJson += ',';
            }
            pairsJson += "{\"pair\":\"" + a.name + "-" + b.name + "\",\"native\":" +
                         std::to_string(matches.size()) + ",\"trusted\":" +
                         std::to_string(trusted.size()) + ",\"correct\":" +
                         std::to_string(correct) + ",\"precision\":" + std::to_string(precision) +
                         ",\"recall\":" + std::to_string(recall) + '}';
        }
    }
    std::string keypointsJson;
    for (std::size_t index = 0; index < native.size(); ++index) {
        if (!keypointsJson.empty()) {
            keypointsJson += ',';
        }
        keypointsJson += "{\"name\":\"" + native[index].name + "\",\"native_kps\":" +
                         std::to_string(native[index].keypoints.size()) + ",\"trusted_kps\":" +
                         std::to_string(fixture.images[index].keypoints.size()) + '}';
    }
    writeReport(options,
                "\"native_matches_total\":" + std::to_string(totalNative) +
                    ",\"correct_total\":" + std::to_string(totalCorrect) +
                    ",\"trusted_total\":" + std::to_string(totalGold) +
                    ",\"mean_precision\":" +
                    std::to_string(precisionPairs > 0 ? sumPrecision / precisionPairs : 0.0) +
                    ",\"overall_precision\":" +
                    std::to_string(totalNative > 0 ? static_cast<double>(totalCorrect) / totalNative
                                                   : 0.0) +
                    ",\"overall_recall\":" +
                    std::to_string(totalGold > 0 ? static_cast<double>(totalCorrect) / totalGold
                                                 : 0.0) +
                    ",\"images\":[" + keypointsJson + "],\"pairs\":[" + pairsJson + "]");
    return 0;
}

// ---------------------------------------------------------------------------
// descdiag mode: is the native descriptor discriminative at all? For one pair, report the
// distribution of best-match dot scores over all keypoints of A, and the dot scores of the
// trusted correspondences (mapped to the nearest native keypoints within 2.5 px).
// ---------------------------------------------------------------------------
int runDescDiag(const Options& options)
{
    const Fixture fixture = loadFixture(options.fixture);
    if (options.images.empty() || options.out.empty()) {
        throw std::invalid_argument("descdiag needs --images and --out");
    }
    // images: first two fixture images that share a trusted pair
    std::size_t ai = 0;
    std::size_t bi = 0;
    const FixturePair* pair = nullptr;
    for (const FixturePair& p : fixture.pairs) {
        if (p.matches.size() >= 50) {
            std::map<std::uint64_t, std::size_t> indexOfId;
            for (std::size_t i = 0; i < fixture.images.size(); ++i) {
                indexOfId[fixture.images[i].id] = i;
            }
            ai = indexOfId.at(p.firstId);
            bi = indexOfId.at(p.secondId);
            pair = &p;
            break;
        }
    }
    const FixtureImage& fa = fixture.images[ai];
    const FixtureImage& fb = fixture.images[bi];
    std::map<std::string, std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(options.images)) {
        if (entry.is_regular_file()) {
            files[entry.path().filename().string()] = entry.path();
        }
    }
    const ImageFeatures A = extractWith(files.at(fa.name), fa.id, fa.name, options.extractor);
    const ImageFeatures B = extractWith(files.at(fb.name), fb.id, fb.name, options.extractor);
    // best-match dot for every keypoint of A against B (no filtering)
    const TopMatches top = matchTop1Cpu(A.descriptors.data(), A.keypoints.size(),
                                         B.descriptors.data(), B.keypoints.size(), 128);
    std::vector<float> bestScores(top.bestScore.begin(), top.bestScore.end());
    std::sort(bestScores.begin(), bestScores.end());
    auto pct = [&](double p) {
        return bestScores.empty() ? 0.0f
                                  : bestScores[std::min(bestScores.size() - 1,
                                                        static_cast<std::size_t>(p * bestScores.size()))];
    };
    // trusted correspondence dots mapped to nearest native keypoints
    std::vector<float> trustedDots;
    int mapped = 0;
    for (const auto& m : pair->matches) {
        const FeaturePoint& qa = fa.keypoints[m.first];
        const FeaturePoint& qb = fb.keypoints[m.second];
        int bestA = -1;
        double bestDa = 1e9;
        for (std::size_t i = 0; i < A.keypoints.size(); ++i) {
            const double d = std::hypot(A.keypoints[i].x - qa.x, A.keypoints[i].y - qa.y);
            if (d < bestDa) {
                bestDa = d;
                bestA = static_cast<int>(i);
            }
        }
        int bestB = -1;
        double bestDb = 1e9;
        for (std::size_t j = 0; j < B.keypoints.size(); ++j) {
            const double d = std::hypot(B.keypoints[j].x - qb.x, B.keypoints[j].y - qb.y);
            if (d < bestDb) {
                bestDb = d;
                bestB = static_cast<int>(j);
            }
        }
        if (bestA >= 0 && bestB >= 0 && bestDa <= 2.5 && bestDb <= 2.5) {
            ++mapped;
            float dot = 0.0f;
            for (int d = 0; d < 128; ++d) {
                dot += A.descriptors[bestA * 128 + d] * B.descriptors[bestB * 128 + d];
            }
            trustedDots.push_back(dot);
        }
    }
    std::sort(trustedDots.begin(), trustedDots.end());
    auto tpct = [&](double p) {
        return trustedDots.empty()
                   ? 0.0f
                   : trustedDots[std::min(trustedDots.size() - 1,
                                          static_cast<std::size_t>(p * trustedDots.size()))];
    };
    // within-image descriptor spread for A (sampled): mean pairwise dot of 200 random pairs
    double withinMean = 0.0;
    int withinN = 0;
    for (int s = 0; s < 200; ++s) {
        const std::size_t i = (static_cast<std::size_t>(s) * 2654435761u) % A.keypoints.size();
        const std::size_t j = (static_cast<std::size_t>(s) * 40503u + 7u) % A.keypoints.size();
        if (i == j) {
            continue;
        }
        float dot = 0.0f;
        for (int d = 0; d < 128; ++d) {
            dot += A.descriptors[i * 128 + d] * A.descriptors[j * 128 + d];
        }
        withinMean += dot;
        ++withinN;
    }
    withinMean = withinN > 0 ? withinMean / withinN : 0.0;
    // Mean descriptor over A: a large common component (mean pairwise dot ~= its squared
    // norm) means the descriptor encodes global image structure rather than local texture.
    std::vector<double> meanDesc(128, 0.0);
    for (std::size_t i = 0; i < A.keypoints.size(); ++i) {
        for (int d = 0; d < 128; ++d) {
            meanDesc[d] += A.descriptors[i * 128 + d];
        }
    }
    for (double& v : meanDesc) {
        v /= static_cast<double>(A.keypoints.size());
    }
    double meanNorm = 0.0;
    for (const double v : meanDesc) {
        meanNorm += v * v;
    }
    meanNorm = std::sqrt(meanNorm);
    std::vector<std::pair<double, int>> bins;
    for (int d = 0; d < 128; ++d) {
        bins.push_back({meanDesc[d], d});
    }
    std::sort(bins.begin(), bins.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });
    std::string topBins;
    for (int i = 0; i < 8 && i < static_cast<int>(bins.size()); ++i) {
        if (!topBins.empty()) {
            topBins += ',';
        }
        topBins += std::to_string(bins[i].second) + ":" + std::to_string(bins[i].first);
    }
    writeReport(options,
                "\"pair\":\"" + escJson(fa.name + "-" + fb.name) + "\",\"A_kps\":" +
                    std::to_string(A.keypoints.size()) + ",\"B_kps\":" +
                    std::to_string(B.keypoints.size()) + ",\"best_score\":{\"p10\":" +
                    std::to_string(pct(0.10)) + ",\"p50\":" + std::to_string(pct(0.50)) +
                    ",\"p90\":" + std::to_string(pct(0.90)) + ",\"max\":" +
                    std::to_string(bestScores.empty() ? 0.0f : bestScores.back()) +
                    "},\"trusted_dots\":{\"mapped\":" + std::to_string(mapped) + ",\"of\":" +
                    std::to_string(pair->matches.size()) + ",\"p10\":" + std::to_string(tpct(0.10)) +
                    ",\"p50\":" + std::to_string(tpct(0.50)) + ",\"p90\":" +
                    std::to_string(tpct(0.90)) + ",\"max\":" +
                    std::to_string(trustedDots.empty() ? 0.0f : trustedDots.back()) +
                    "},\"within_image_mean_dot\":" + std::to_string(withinMean) +
                    ",\"mean_desc_norm\":" + std::to_string(meanNorm) + ",\"mean_desc_top_bins\":\"" +
                    topBins + "\"");
    return 0;
}

// ---------------------------------------------------------------------------
// isolated PnP probe: one file with N rows "X Y Z u v" (diagnostics only).
// ---------------------------------------------------------------------------
int runPnpProbe(const Options& options)
{
    if (options.pnpInput.empty()) {
        throw std::invalid_argument("pnp-probe needs --pnp-input FILE");
    }
    std::ifstream file(options.pnpInput);
    if (!file) {
        throw std::runtime_error("cannot open " + options.pnpInput.string());
    }
    std::size_t count = 0;
    file >> count;
    std::vector<Vec3> points(count);
    std::vector<Vec2> pixels(count);
    for (std::size_t i = 0; i < count; ++i) {
        file >> points[i].x >> points[i].y >> points[i].z >> pixels[i].x >> pixels[i].y;
    }
    if (!file) {
        throw std::runtime_error("short pnp input");
    }
    Intrinsics intrinsics{};
    intrinsics.fx = options.pnpFocal;
    intrinsics.fy = options.pnpFocal;
    intrinsics.cx = static_cast<double>(options.pnpWidth) * 0.5;
    intrinsics.cy = static_cast<double>(options.pnpHeight) * 0.5;
    intrinsics.model = CameraModel::pinhole;
    PnpOptions pnp;
    pnp.localOptimization = options.pnpLocal;
    const PnpResult native = solvePnP(intrinsics, points, pixels, pnp);
    std::size_t nativeInliers = 0;
    for (const char flag : native.inliers) {
        nativeInliers += flag != 0 ? 1 : 0;
    }
    std::string json = "{\"mode\":\"pnp-probe\",\"correspondences\":" + std::to_string(count) +
                       ",\"native_ok\":" + (native.ok ? "true" : "false") +
                       ",\"native_inliers\":" + std::to_string(nativeInliers) +
                       ",\"native_rejection\":\"" + escJson(native.rejection) +
                       "\",\"native_mean_px\":" + std::to_string(native.meanReprojectionError);
    if (opencvVerifierAvailable()) {
        const PnpResult opencv = solvePnPRobustOpencv(intrinsics, points, pixels, pnp);
        std::size_t opencvInliers = 0;
        for (const char flag : opencv.inliers) {
            opencvInliers += flag != 0 ? 1 : 0;
        }
        json += ",\"opencv_ok\":" + std::string(opencv.ok ? "true" : "false") +
                ",\"opencv_inliers\":" + std::to_string(opencvInliers) +
                ",\"opencv_rejection\":\"" + escJson(opencv.rejection) + "\"";
    }
    json += "}\n";
    std::cout << json;
    if (!options.out.empty()) {
        std::ofstream out(options.out, std::ios::binary);
        out << json;
    }
    return native.ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// isolated five-point probe: five rows "x1 y1 x2 y2" in camera-normalized coords.
// ---------------------------------------------------------------------------
int runFivePointProbe(const Options& options)
{
    if (options.pnpInput.empty()) {
        throw std::invalid_argument("five-point-probe needs --pnp-input FILE");
    }
    std::ifstream file(options.pnpInput);
    std::array<Vec2, 5> first{};
    std::array<Vec2, 5> second{};
    for (int i = 0; i < 5; ++i) {
        file >> first[static_cast<std::size_t>(i)].x >> first[static_cast<std::size_t>(i)].y >>
            second[static_cast<std::size_t>(i)].x >> second[static_cast<std::size_t>(i)].y;
    }
    std::array<Mat3, 10> solutions{};
    const int count = solveEssentialFivePoint(first, second, solutions);
    std::string json = "{\"mode\":\"five-point-probe\",\"solutions\":" + std::to_string(count);
    json += ",\"residuals\":[";
    for (int s = 0; s < count; ++s) {
        double worst = 0.0;
        for (int i = 0; i < 5; ++i) {
            const Vec3 a{first[static_cast<std::size_t>(i)].x,
                         first[static_cast<std::size_t>(i)].y, 1.0};
            const Vec3 b{second[static_cast<std::size_t>(i)].x,
                         second[static_cast<std::size_t>(i)].y, 1.0};
            worst = std::max(worst, std::fabs(dot(b, solutions[static_cast<std::size_t>(s)] * a)));
        }
        if (s != 0) {
            json += ',';
        }
        json += std::to_string(worst);
    }
    json += "]}\n";
    std::cout << json;
    return count > 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------
// pipeline modes: full native driver on trusted descriptors or injected matches.
// ---------------------------------------------------------------------------
int runPipeline(const Options& options, bool inject)
{
    const Fixture fixture = loadFixture(options.fixture);
    std::vector<ImageFeatures> features;
    if (!options.images.empty()) {
        // Native path: decode the real images and run the real extractor (keypoints and
        // descriptors both native); the fixture is then used only for injected matches.
        std::map<std::string, std::filesystem::path> files;
        for (const auto& entry : std::filesystem::directory_iterator(options.images)) {
            if (entry.is_regular_file()) {
                files[entry.path().filename().string()] = entry.path();
            }
        }
        for (const FixtureImage& image : fixture.images) {
            features.push_back(
                extractWith(files.at(image.name), image.id, image.name, options.extractor));
        }
    } else {
    for (const FixtureImage& image : fixture.images) {
        ImageFeatures feature;
        feature.imageId = image.id;
        feature.name = image.name;
        feature.width = image.width;
        feature.height = image.height;
        feature.keypoints = image.keypoints;
        feature.descriptors.assign(image.keypoints.size() * 128, 0.0f);
        for (std::size_t k = 0; k < image.keypoints.size(); ++k) {
            double normSq = 0.0;
            for (int d = 0; d < 128; ++d) {
                const double value = image.descriptors[k * 128 + d] / 255.0;
                normSq += value * value;
            }
            const double inv = normSq > 0.0 ? 1.0 / std::sqrt(normSq) : 0.0;
            for (int d = 0; d < 128; ++d) {
                feature.descriptors[k * 128 + d] =
                    static_cast<float>(image.descriptors[k * 128 + d] / 255.0 * inv);
            }
        }
        features.push_back(std::move(feature));
    }
    }
    AlignOptions alignOptions;
    alignOptions.verifier = options.verifier == "opencv" ? PairVerifier::OpenCV : PairVerifier::Native;
    alignOptions.focalPriorFactor = options.focalList.front();
    alignOptions.focalCandidates = options.focalList;
    alignOptions.pnp.localOptimization = options.pnpLocal;
    alignOptions.twoView.calibratedEssentialRefit = options.calibratedRefit;
    std::vector<InjectedPair> injected;
    if (inject) {
        // Sort exactly like the driver, then map fixture ids to sorted indices.
        std::vector<std::size_t> order(features.size());
        for (std::size_t i = 0; i < order.size(); ++i) {
            order[i] = i;
        }
        // Mirror the driver's in-place sort exactly (content key, then image id), so
        // injected pair indices refer to the post-sort feature order.
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            const std::uint64_t ka = featureContentKey(features[a]);
            const std::uint64_t kb = featureContentKey(features[b]);
            if (ka != kb) {
                return ka < kb;
            }
            return features[a].imageId < features[b].imageId;
        });
        std::map<std::uint64_t, std::size_t> sortedIndexOfId;
        for (std::size_t i = 0; i < order.size(); ++i) {
            sortedIndexOfId[features[order[i]].imageId] = i;
        }
        for (const FixturePair& pair : fixture.pairs) {
            InjectedPair injectedPair;
            injectedPair.first = sortedIndexOfId.at(pair.firstId);
            injectedPair.second = sortedIndexOfId.at(pair.secondId);
            injectedPair.matches = pair.matches;
            injected.push_back(std::move(injectedPair));
        }
        alignOptions.injectedMatches = &injected;
    }
    alignOptions.debugLog = &g_debugSink;
    const AlignOutput output = alignFeatures(nullptr, std::move(features), alignOptions);
    if (!options.modelOut.empty()) {
        // Evaluation-only model export: lets the frozen camera report read the exact sparse
        // model this diagnostic produced. Never part of `arcmesh align`.
        std::filesystem::create_directories(options.modelOut);
        (void)writeColmapTextModel(output.model, output.features, options.modelOut);
    }
    const AlignReport& report = output.report;
    std::string imagesJson;
    for (const SfmImage& image : output.model.images) {
        if (!imagesJson.empty()) {
            imagesJson += ',';
        }
        imagesJson += "{\"name\":\"" + escJson(image.name) +
                      "\",\"registered\":" + (image.registered ? "true" : "false") + '}';
    }
    std::string skippedJson;
    for (const std::string& entry : report.skippedImages) {
        if (!skippedJson.empty()) {
            skippedJson += ',';
        }
        skippedJson += "\"" + escJson(entry) + "\"";
    }
    std::string rejectedJson;
    for (const std::string& entry : report.rejectedPairs) {
        if (!rejectedJson.empty()) {
            rejectedJson += ',';
        }
        rejectedJson += "\"" + escJson(entry) + "\"";
    }
    writeReport(options,
                "\"registered\":" + std::to_string(report.imagesRegistered) + ",\"used\":" +
                    std::to_string(report.imagesUsed) + ",\"pairs_considered\":" +
                    std::to_string(report.pairsConsidered) + ",\"pairs_verified\":" +
                    std::to_string(report.pairsVerified) + ",\"raw_matches\":" +
                    std::to_string(report.rawMatches) + ",\"points\":" +
                    std::to_string(report.points) + ",\"focal_factor_used\":" +
                    std::to_string(report.focalFactorUsed) + ",\"mean_reproj_px\":" +
                    std::to_string(report.meanReprojectionError) + ",\"median_reproj_px\":" +
                    std::to_string(report.medianReprojectionError) + ",\"seed_pair\":\"" +
                    escJson(report.seedPair) + "\",\"failure\":\"" + escJson(report.failure) +
                    "\",\"skipped\":[" + skippedJson + "],\"rejected\":[" + rejectedJson +
                    "],\"images\":[" + imagesJson + "]");
    return report.imagesRegistered >= 2 && report.failure.empty() ? 0 : 1;
}

} // namespace

int main(int argc, char* argv[])
{
    try {
        const Options options = parse(argc, argv);
        if (options.mode == "verify") {
            return runVerify(options);
        }
        if (options.mode == "match") {
            return runMatch(options);
        }
        if (options.mode == "descdiag") {
            return runDescDiag(options);
        }
        if (options.mode == "pipeline") {
            return runPipeline(options, false);
        }
        if (options.mode == "pipeline-inject") {
            return runPipeline(options, true);
        }
        if (options.mode == "pnp-probe") {
            return runPnpProbe(options);
        }
        if (options.mode == "five-point-probe") {
            return runFivePointProbe(options);
        }
        throw std::invalid_argument("unknown mode " + options.mode);
    } catch (const std::exception& error) {
        std::cerr << "sfm_ablation failed: " << error.what() << '\n';
        return 2;
    }
}
