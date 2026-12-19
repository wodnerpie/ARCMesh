// Offline matched-control attribution for the native RGB-only aligner. This tool is
// evaluation-only (EXCLUDE_FROM_ALL) and is never reachable from `arcmesh align`.
//
// It reproduces the production pre-solve exactly: the same OpenCV/native extractor
// settings, the same content-key pair direction, one strict (ratio + mutual-best) and one
// wide (ratio-only) descriptor match per unordered pair, and then verifies the SAME
// matches at the SAME focal hypothesis with three independent backends:
//
//   native : native focal-free fundamental RANSAC + native pose/cheirality support
//   opencv : pinned OpenCV 5-point essential RANSAC + the same native support gates
//   screen : 2D fundamental/homography RANSAC only (the capture-screen pair contract,
//            no pose/cheirality gate), on the same native matches
//
// The report lets a reviewer separate matching loss, verification loss, focal/seed loss
// and resection loss on disjoint fresh controls instead of comparing counts produced by
// different feature sets, pair populations or camera hypotheses. No reference cameras,
// truth, calibration or extraction setting enters inference; the tool only reads images.
//
// Usage:
//   arcmesh_align_attribution --images DIR --focal-factor 0.9375 --out report.json
//                              [--extractor opencv|native] [--pair-limit N]

#include "app/json.h"
#include "image/decode.h"
#include "sfm/extract_opencv.h"
#include "sfm/features.h"
#include "sfm/incremental.h"
#include "sfm/matching.h"
#include "sfm/model.h"
#include "sfm/two_view.h"
#include "sfm/verify_opencv.h"

#ifdef ARCMESH_HAVE_OPENCV
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace arcmesh;
using namespace arcmesh::sfm;

struct Options {
    std::filesystem::path images;
    std::filesystem::path out;
    double focalFactor = 0.9375;
    std::string extractor = "opencv";
    int pairLimit = 0; // 0 = all pairs
    bool refineDegeneratePose = false; // opt-in focal-free-F pose fallback
};

Options parse(int argc, char** argv)
{
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char* what) -> std::string {
            if (++i >= argc) {
                throw std::invalid_argument(std::string(what) + " needs a value");
            }
            return argv[i];
        };
        if (arg == "--images") {
            options.images = need("--images");
        } else if (arg == "--out") {
            options.out = need("--out");
        } else if (arg == "--focal-factor") {
            options.focalFactor = std::stod(need("--focal-factor"));
        } else if (arg == "--extractor") {
            options.extractor = need("--extractor");
            if (options.extractor != "opencv" && options.extractor != "native") {
                throw std::invalid_argument("--extractor must be opencv or native");
            }
        } else if (arg == "--pair-limit") {
            options.pairLimit = std::stoi(need("--pair-limit"));
        } else if (arg == "--refine-degenerate-pose") {
            options.refineDegeneratePose = true;
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (options.images.empty() || options.out.empty()) {
        throw std::invalid_argument("--images and --out are required");
    }
    return options;
}

std::string escape(const std::string& value)
{
    std::string out;
    for (const char c : value) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
        }
        out.push_back(c);
    }
    return out;
}

struct MethodResult {
    bool ok = false;
    int inliers = 0;
    std::string rejection;
};

std::string num(double value)
{
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.9g", value);
    return buffer;
}

int countInliers(const TwoViewResult& result)
{
    int count = 0;
    for (const char flag : result.inliers) {
        count += flag != 0 ? 1 : 0;
    }
    return count;
}

struct Components {
    std::vector<int> parent;
    explicit Components(std::size_t n) : parent(n)
    {
        std::iota(parent.begin(), parent.end(), 0);
    }
    int find(int x)
    {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(int a, int b)
    {
        a = find(a);
        b = find(b);
        if (a != b) {
            parent[b] = a;
        }
    }
    std::vector<int> sizes(std::size_t n)
    {
        std::vector<int> counts(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            ++counts[static_cast<std::size_t>(find(static_cast<int>(i)))];
        }
        std::vector<int> out;
        for (const int count : counts) {
            if (count != 0) {
                out.push_back(count);
            }
        }
        std::sort(out.begin(), out.end(), std::greater<int>());
        return out;
    }
};

} // namespace

int main(int argc, char** argv)
{
    try {
        const Options options = parse(argc, argv);
        if (options.extractor == "opencv" && !opencvExtractorAvailable()) {
            throw std::runtime_error("opencv extractor not built in");
        }
        std::vector<std::filesystem::path> files;
        for (const auto& entry : std::filesystem::directory_iterator(options.images)) {
            if (entry.is_regular_file()) {
                files.push_back(entry.path());
            }
        }
        std::sort(files.begin(), files.end());
        std::vector<ImageFeatures> features;
        const FeatureOptions featureOptions{3, 0.02, 10.0, 8000};
        for (const auto& path : files) {
            const DecodedImage decoded = decodeImage(path);
            features.push_back(options.extractor == "opencv"
                                   ? extractFeaturesOpencv(decoded.pixels, 0,
                                                           path.filename().string(),
                                                           featureOptions)
                                   : extractFeatures(decoded.pixels, 0,
                                                     path.filename().string(), featureOptions));
        }
        std::sort(features.begin(), features.end(),
                  [](const ImageFeatures& a, const ImageFeatures& b) {
                      return featureContentKey(a) < featureContentKey(b);
                  });
        for (std::size_t i = 0; i < features.size(); ++i) {
            features[i].imageId = i + 1;
        }
        const std::size_t imageCount = features.size();
        std::vector<std::uint64_t> contentKey(imageCount);
        for (std::size_t i = 0; i < imageCount; ++i) {
            contentKey[i] = featureContentKey(features[i]);
        }
        Components nativeComponents(imageCount);
        Components opencvComponents(imageCount);
        Components screenComponents(imageCount);
        MatchOptions matchOptions;
        TwoViewOptions twoView;
        twoView.refineDegeneratePose = options.refineDegeneratePose;
        TwoViewOptions wideTwoView = twoView;
        int considered = 0;
        int strictNonEmpty = 0;
        int wideNonEmpty = 0;
        int nativeAccepted = 0;
        int opencvAccepted = 0;
        int screenAccepted = 0;
        int opencvFNativeAccepted = 0;
        int nativeStrictF = 0;
        std::ofstream out(options.out);
        if (!out) {
            throw std::runtime_error("cannot write " + options.out.string());
        }
        out << "{\"tool\":\"align-attribution-v1\",\"focal_factor\":"
            << options.focalFactor << ",\"extractor\":\"" << options.extractor << "\","
            << "\"images\":[";
        for (std::size_t i = 0; i < imageCount; ++i) {
            out << (i == 0 ? "" : ",") << "{\"index\":" << i << ",\"name\":\""
                << escape(features[i].name) << "\",\"keypoints\":"
                << features[i].keypoints.size() << "}";
        }
        out << "],\"pairs\":[";
        bool firstRecord = true;
        for (std::size_t a = 0; a < imageCount; ++a) {
            for (std::size_t b = a + 1; b < imageCount; ++b) {
                if (options.pairLimit > 0 && considered >= options.pairLimit) {
                    break;
                }
                ++considered;
                const std::size_t lo = contentKey[a] <= contentKey[b] ? a : b;
                const std::size_t hi = contentKey[a] <= contentKey[b] ? b : a;
                MatchOptions wideOptions = matchOptions;
                wideOptions.requireMutualBest = false;
                auto [strict, wide] = matchImagePairBoth(nullptr, features[lo], features[hi],
                                                        matchOptions, wideOptions);
                if (!strict.empty()) {
                    ++strictNonEmpty;
                }
                if (!wide.empty()) {
                    ++wideNonEmpty;
                }
                Intrinsics K1 = priorIntrinsics(features[lo].width, features[lo].height,
                                                options.focalFactor);
                Intrinsics K2 = priorIntrinsics(features[hi].width, features[hi].height,
                                                options.focalFactor);
                FundamentalEstimate nativeFundamental;
                TwoViewResult nativeResult;
                std::string nativeStage = "strict";
                if (!strict.empty()) {
                    nativeFundamental = estimateFundamentalRansac(
                        features[lo].keypoints, features[hi].keypoints, strict, twoView);
                }
                if (nativeFundamental.ok) {
                    ++nativeStrictF;
                    nativeResult = verifyPairWithFundamental(
                        K1, K2, features[lo].keypoints, features[hi].keypoints, strict, twoView,
                        nativeFundamental);
                } else {
                    nativeResult.rejection = nativeFundamental.rejection;
                }
                if (!nativeResult.ok && !wide.empty()) {
                    const FundamentalEstimate wideFundamental = estimateFundamentalRansac(
                        features[lo].keypoints, features[hi].keypoints, wide, twoView);
                    if (wideFundamental.ok) {
                        const TwoViewResult wideResult = verifyPairWithFundamental(
                            K1, K2, features[lo].keypoints, features[hi].keypoints, wide, twoView,
                            wideFundamental);
                        if (wideResult.ok) {
                            nativeResult = wideResult;
                            nativeStage = "wide";
                        }
                    }
                }
                // OpenCV verifier on exactly the same strict then wide match sets.
                TwoViewResult opencvResult;
                std::string opencvStage = "strict";
                if (!strict.empty()) {
                    opencvResult = verifyPairOpencv(K1, K2, features[lo].keypoints,
                                                    features[hi].keypoints, strict, twoView);
                } else {
                    opencvResult.rejection = "no strict matches";
                }
                if (!opencvResult.ok && !wide.empty()) {
                    const TwoViewResult wideResult = verifyPairOpencv(
                        K1, K2, features[lo].keypoints, features[hi].keypoints, wide, twoView);
                    if (wideResult.ok) {
                        opencvResult = wideResult;
                        opencvStage = "wide";
                    }
                }
                // Screen pair contract: 2D homography/fundamental RANSAC only.
                int screenInliers = 0;
                bool screenOk = false;
                std::string screenModel;
#ifdef ARCMESH_HAVE_OPENCV
                if (strict.size() >= 8) {
                    std::vector<cv::Point2d> p1(strict.size());
                    std::vector<cv::Point2d> p2(strict.size());
                    for (std::size_t i = 0; i < strict.size(); ++i) {
                        p1[i] = {features[lo].keypoints[strict[i].first].x,
                                 features[lo].keypoints[strict[i].first].y};
                        p2[i] = {features[hi].keypoints[strict[i].second].x,
                                 features[hi].keypoints[strict[i].second].y};
                    }
                    cv::Mat hmask;
                    cv::Mat h = cv::findHomography(p1, p2, cv::RANSAC, 3.0, hmask, 2000, 0.995);
                    int hInliers = 0;
                    if (!h.empty()) {
                        hInliers = cv::countNonZero(hmask);
                    }
                    cv::Mat fmask;
                    cv::Mat f = cv::findFundamentalMat(p1, p2, cv::FM_RANSAC, 2.0, 0.995, fmask);
                    int fInliers = 0;
                    if (!f.empty()) {
                        fInliers = cv::countNonZero(fmask);
                    }
                    screenInliers = std::max(hInliers, fInliers);
                    screenModel = fInliers >= hInliers ? "fundamental" : "homography";
                    screenOk = screenInliers >= 10 &&
                               screenInliers >= static_cast<int>(0.30 * strict.size());
                }
#endif
                // Same focal-free F contract, but the pinned OpenCV fundamental RANSAC;
                // then the native pose/support pass on that F. Separates a bad F estimator
                // from the focal-free-F model itself.
                FundamentalEstimate opencvFundamental;
                TwoViewResult opencvFNativeResult;
                if (!strict.empty()) {
                    opencvFundamental = estimateFundamentalRansacOpencv(
                        features[lo].keypoints, features[hi].keypoints, strict, twoView);
                }
                if (opencvFundamental.ok) {
                    opencvFNativeResult = verifyPairWithFundamental(
                        K1, K2, features[lo].keypoints, features[hi].keypoints, strict, twoView,
                        opencvFundamental);
                } else {
                    opencvFNativeResult.rejection = opencvFundamental.rejection;
                }
                if (nativeResult.ok) {
                    ++nativeAccepted;
                    nativeComponents.unite(static_cast<int>(lo), static_cast<int>(hi));
                }
                if (opencvResult.ok) {
                    ++opencvAccepted;
                    opencvComponents.unite(static_cast<int>(lo), static_cast<int>(hi));
                }
                if (opencvFNativeResult.ok) {
                    ++opencvFNativeAccepted;
                }
                if (screenOk) {
                    ++screenAccepted;
                    screenComponents.unite(static_cast<int>(lo), static_cast<int>(hi));
                }
                out << (firstRecord ? "" : ",");
                firstRecord = false;
                auto writeMethod = [&](const MethodResult& result, const char* stage) {
                    out << "{\"ok\":" << (result.ok ? "true" : "false")
                        << ",\"inliers\":" << result.inliers
                        << ",\"stage\":\"" << stage << "\",\"rejection\":\""
                        << escape(result.rejection) << "\"}";
                };
                MethodResult nativeMethod{nativeResult.ok, countInliers(nativeResult),
                                          nativeResult.rejection};
                MethodResult opencvMethod{opencvResult.ok, countInliers(opencvResult),
                                          opencvResult.rejection};
                MethodResult screenMethod{screenOk, screenInliers, screenModel};
                out << "{\"first\":" << lo << ",\"second\":" << hi
                    << ",\"first_name\":\"" << escape(features[lo].name)
                    << "\",\"second_name\":\"" << escape(features[hi].name)
                    << "\",\"strict_matches\":" << strict.size()
                    << ",\"wide_matches\":" << wide.size()
                    << ",\"native_fundamental_ok\":" << (nativeFundamental.ok ? "true" : "false")
                    << ",\"native_fundamental_inliers\":" << nativeFundamental.inlierCount
                    << ",\"native\":";
                writeMethod(nativeMethod, nativeStage.c_str());
                out << ",\"opencv_f_native\":";
                writeMethod(MethodResult{opencvFNativeResult.ok,
                                         countInliers(opencvFNativeResult),
                                         opencvFNativeResult.rejection},
                            "fundamental");
                out << ",\"opencv\":";
                writeMethod(opencvMethod, opencvStage.c_str());
                out << ",\"screen\":";
                writeMethod(screenMethod, "2d");
                out << "}";
            }
        }
        out << "],\"summary\":{\"considered\":" << considered
            << ",\"strict_nonempty\":" << strictNonEmpty
            << ",\"wide_nonempty\":" << wideNonEmpty
            << ",\"native_fundamental_ok\":" << nativeStrictF
            << ",\"native_accepted\":" << nativeAccepted
            << ",\"opencv_accepted\":" << opencvAccepted
            << ",\"opencv_f_native_accepted\":" << opencvFNativeAccepted
            << ",\"screen_accepted\":" << screenAccepted << ",\"components\":{";
        const char* names[3] = {"native", "opencv", "screen"};
        Components* methods[3] = {&nativeComponents, &opencvComponents, &screenComponents};
        for (int m = 0; m < 3; ++m) {
            const auto sizes = methods[m]->sizes(imageCount);
            out << (m == 0 ? "" : ",") << "\"" << names[m] << "\":[";
            for (std::size_t i = 0; i < sizes.size(); ++i) {
                out << (i == 0 ? "" : ",") << sizes[i];
            }
            out << "]";
        }
        out << "}}}\n";
        out.close();
        std::cout << "{\"decision\":\"complete\",\"pairs\":" << considered
                  << ",\"native_accepted\":" << nativeAccepted
                  << ",\"opencv_accepted\":" << opencvAccepted
                  << ",\"screen_accepted\":" << screenAccepted << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "align attribution failed: " << error.what() << '\n';
        return 1;
    }
}
