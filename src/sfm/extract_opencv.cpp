#include "sfm/extract_opencv.h"

#ifdef ARCMESH_HAVE_OPENCV

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace arcmesh::sfm {

bool opencvExtractorAvailable()
{
    return true;
}

ImageFeatures extractFeaturesOpencv(const LinearImage& image, std::uint64_t imageId,
                                    const std::string& name, const FeatureOptions& options)
{
    if (image.width < 16 || image.height < 16) {
        throw std::invalid_argument("extractFeaturesOpencv: image " + name + " is too small (" +
                                    std::to_string(image.width) + "x" +
                                    std::to_string(image.height) + ")");
    }
    // Same grayscale conversion as the native extractor (linear Rec.709 -> sRGB 8-bit),
    // quantized to CV_8UC1 for OpenCV.
    const std::vector<float> gray = toGrayscale255(image);
    cv::Mat grayMat(static_cast<int>(image.height), static_cast<int>(image.width), CV_8UC1);
    for (std::uint32_t y = 0; y < image.height; ++y) {
        auto* row = grayMat.ptr<uchar>(static_cast<int>(y));
        for (std::uint32_t x = 0; x < image.width; ++x) {
            const float value = gray[y * image.width + x];
            row[x] = static_cast<uchar>(std::lround(std::min(255.0f, std::max(0.0f, value))));
        }
    }
    cv::Mat detectionMask;
    if (options.detectionMask != nullptr) {
        if (options.detectionMask->size() !=
            static_cast<std::size_t>(image.width) * static_cast<std::size_t>(image.height)) {
            throw std::invalid_argument(
                "extractFeaturesOpencv: detection mask size does not match image " + name);
        }
        detectionMask = cv::Mat(static_cast<int>(image.height), static_cast<int>(image.width),
                                CV_8UC1);
        double sum = 0.0;
        std::size_t count = 0;
        for (std::uint32_t y = 0; y < image.height; ++y) {
            auto* row = detectionMask.ptr<uchar>(static_cast<int>(y));
            for (std::uint32_t x = 0; x < image.width; ++x) {
                const std::uint8_t maskValue =
                    (*options.detectionMask)[static_cast<std::size_t>(y) * image.width + x];
                row[x] = maskValue != 0 ? 255 : 0;
                if (maskValue != 0) {
                    sum += grayMat.at<uchar>(static_cast<int>(y), static_cast<int>(x));
                    ++count;
                }
            }
        }
        // cv::SIFT ranks keypoints by response over the WHOLE image before applying its
        // input mask, so a high-contrast background can consume the entire nfeatures cap
        // while the subject receives almost none. Replace masked-out pixels with the mean
        // foreground level before blur/CLAHE/SIFT so the response budget is spent on the
        // subject region alone. The mask is still passed to detectAndCompute.
        if (count > 0) {
            const uchar fill = static_cast<uchar>(
                std::lround(std::min(255.0, std::max(0.0, sum / static_cast<double>(count)))));
            for (std::uint32_t y = 0; y < image.height; ++y) {
                auto* grayRow = grayMat.ptr<uchar>(static_cast<int>(y));
                const auto* maskRow = detectionMask.ptr<uchar>(static_cast<int>(y));
                for (std::uint32_t x = 0; x < image.width; ++x) {
                    if (maskRow[x] == 0) {
                        grayRow[x] = fill;
                    }
                }
            }
        }
    }
    if (options.localContrast) {
        // Opt-in measured preconditioner for realistic captures: suppress sensor/JPEG
        // noise with a sub-pixel Gaussian, then flatten illumination gradients and
        // normalize local contrast with CLAHE so soft-lit, pastel or low-luminance
        // colour textures still produce repeatable SIFT keypoints. Only the grayscale
        // input to cv::SIFT changes; keypoint coordinates and descriptor convention
        // are unchanged.
        cv::Mat smoothed;
        cv::GaussianBlur(grayMat, smoothed, cv::Size(0, 0), 0.8);
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(16.0, cv::Size(6, 6));
        clahe->apply(smoothed, grayMat);
    }
    // nfeatures caps the count keeping the strongest responses; the contrast/edge
    // thresholds and the octave layer count map directly onto FeatureOptions.
    const cv::Ptr<cv::SIFT> sift = cv::SIFT::create(
        options.maxKeypoints > 0 ? options.maxKeypoints : 0, options.intervals,
        options.contrastThreshold, options.edgeRatio, 1.6);
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
    if (options.detectionMask != nullptr) {
        sift->detectAndCompute(grayMat, detectionMask, keypoints, descriptors);
    } else {
        sift->detectAndCompute(grayMat, cv::noArray(), keypoints, descriptors);
    }
    if (descriptors.empty()) {
        throw std::runtime_error("extractFeaturesOpencv: cv::SIFT found no descriptors in " +
                                 name);
    }
    if (descriptors.cols != 128 || descriptors.type() != CV_32F) {
        throw std::runtime_error("extractFeaturesOpencv: unexpected descriptor shape " +
                                 std::to_string(descriptors.cols) + "x" +
                                 std::to_string(descriptors.rows));
    }
    ImageFeatures features;
    features.imageId = imageId;
    features.name = name;
    features.width = image.width;
    features.height = image.height;
    features.keypoints.reserve(keypoints.size());
    features.descriptors.resize(keypoints.size() * 128);
    for (std::size_t index = 0; index < keypoints.size(); ++index) {
        features.keypoints.push_back({static_cast<double>(keypoints[index].pt.x),
                                      static_cast<double>(keypoints[index].pt.y)});
        const float* row = descriptors.ptr<float>(static_cast<int>(index));
        float norm = 0.0f;
        for (int d = 0; d < 128; ++d) {
            norm += row[d] * row[d];
        }
        const float inv = norm > 0.0f ? 1.0f / std::sqrt(norm) : 0.0f;
        for (int d = 0; d < 128; ++d) {
            features.descriptors[index * 128 + d] = row[d] * inv;
        }
    }
    return features;
}

} // namespace arcmesh::sfm

#else // !ARCMESH_HAVE_OPENCV

#include <stdexcept>

namespace arcmesh::sfm {

bool opencvExtractorAvailable()
{
    return false;
}

ImageFeatures extractFeaturesOpencv(const LinearImage&, std::uint64_t, const std::string& name,
                                    const FeatureOptions&)
{
    throw std::runtime_error(
        "extractFeaturesOpencv: this binary was built without the pinned OpenCV pack "
        "(ARCMESH_HAVE_OPENCV undefined); configure with ARCMESH_OPENCV_ROOT pointing at the "
        "extracted .tools/opencv-4.10.0 pack or use --extractor native (image " +
        name + ")");
}

} // namespace arcmesh::sfm

#endif
