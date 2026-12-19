#pragma once

// Optional in-process classical feature extraction through the pinned OpenCV build
// (Apache-2.0, see environment.lock.json "opencv_stack"): cv::SIFT detectAndCompute on the
// same grayscale conversion the native extractor uses. Compiled only when CMake found the
// pinned pack (ARCMESH_HAVE_OPENCV); otherwise `arcmesh align --extractor opencv` fails
// with an explicit message and the native extractor is the only one.
//
// Coordinates follow OpenCV's convention, where (0,0) is the center of the top-left pixel
// — identical to ARC Mesh's integer pixel-center convention, so no shift is applied.

#include "image/linear_image.h"
#include "sfm/features.h"
#include "sfm/model.h"

#include <cstdint>
#include <string>

namespace arcmesh::sfm {

// Extracts keypoints and 128-D L2-normalized float SIFT descriptors with cv::SIFT.
// `options.maxKeypoints` caps the count (strongest first, as in the native extractor),
// `options.contrastThreshold`/`edgeThreshold`/`intervals` map onto the cv::SIFT
// constructor arguments. Throws std::runtime_error when OpenCV support is not compiled in
// or the extraction fails.
[[nodiscard]] ImageFeatures extractFeaturesOpencv(const LinearImage& image,
                                                  std::uint64_t imageId,
                                                  const std::string& name,
                                                  const FeatureOptions& options);

// True when the binary was built with the pinned OpenCV pack.
[[nodiscard]] bool opencvExtractorAvailable();

} // namespace arcmesh::sfm
