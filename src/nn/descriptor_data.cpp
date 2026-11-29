#include "nn/descriptor_data.h"

#include "colmap/model.h"
#include "image/decode.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace arcmesh::nn {
namespace {

constexpr int patchRadius = static_cast<int>(DescriptorCorpus::patchExtent / 2);
constexpr std::size_t maxViews = 256;
constexpr std::size_t maxImagePixels = 8'000'000;
constexpr std::size_t maxPatchBytes = 64u << 20;
constexpr std::size_t maxPairCandidates = 1'000'000;
constexpr std::size_t maxTracksPerPair = 512;

struct Observation {
    std::size_t view;
    std::uint32_t point2DIndex;
    Vec2 pixel;
    double error;
};

bool patchFits(Vec2 pixel, const Camera& camera)
{
    return camera.width > 2 * patchRadius && camera.height > 2 * patchRadius &&
           pixel.x >= patchRadius && pixel.y >= patchRadius &&
           pixel.x <= static_cast<double>(camera.width - 1) - patchRadius &&
           pixel.y <= static_cast<double>(camera.height - 1) - patchRadius;
}

bool patchesOverlap(Vec2 a, Vec2 b)
{
    return std::abs(a.x - b.x) < DescriptorCorpus::patchExtent &&
           std::abs(a.y - b.y) < DescriptorCorpus::patchExtent;
}

void extractPatch(const LinearImage& image, Vec2 center, std::span<float> output)
{
    constexpr auto extent = DescriptorCorpus::patchExtent;
    for (std::size_t y = 0; y < extent; ++y) {
        for (std::size_t x = 0; x < extent; ++x) {
            const double u = center.x - patchRadius + static_cast<double>(x);
            const double v = center.y - patchRadius + static_cast<double>(y);
            const auto u0 = static_cast<std::uint32_t>(u);
            const auto v0 = static_cast<std::uint32_t>(v);
            const auto u1 = std::min(u0 + 1, image.width - 1);
            const auto v1 = std::min(v0 + 1, image.height - 1);
            const auto s = static_cast<float>(u - u0);
            const auto t = static_cast<float>(v - v0);
            const auto* tl = image.pixel(u0, v0);
            const auto* tr = image.pixel(u1, v0);
            const auto* bl = image.pixel(u0, v1);
            const auto* br = image.pixel(u1, v1);
            for (std::size_t channel = 0; channel < 3; ++channel) {
                output[(channel * extent + y) * extent + x] =
                    std::lerp(std::lerp(tl[channel], tr[channel], s),
                              std::lerp(bl[channel], br[channel], s), t);
            }
        }
    }
}

} // namespace

DescriptorCorpus::DescriptorCorpus(const ColmapModel& model, const std::filesystem::path& images)
{
    if (model.images.size() < 3 || model.images.size() > maxViews) {
        throw std::invalid_argument("The descriptor pilot needs 3 to 256 registered views.");
    }
    std::vector<const ColmapImage*> views;
    for (const auto& [id, image] : model.images) {
        views.push_back(&image);
    }
    // Video frames in this pilot are named in capture order.
    std::ranges::sort(views, {}, [](const ColmapImage* image) {
        return std::pair{std::string_view(image->name), image->id};
    });
    std::map<std::uint64_t, std::size_t> viewIndices;
    std::vector<Camera> cameras;
    for (const auto* view : views) {
        viewIndices.emplace(view->id, cameras.size());
        cameras.push_back(cameraForImage(model, *view));
    }

    std::vector<const ColmapPoint3D*> tracks;
    for (const auto& [id, point] : model.points) {
        if (point.error <= 1.0 && point.track.size() >= 3) {
            tracks.push_back(&point);
        }
    }
    std::ranges::sort(tracks, {}, &ColmapPoint3D::id);

    std::vector<Observation> samples;
    std::map<std::array<std::size_t, 2>, std::vector<Pair>> candidates;
    std::size_t candidatesCount = 0;
    for (const auto* point : tracks) {
        std::vector<Observation> visible;
        for (const auto& entry : point->track) {
            const auto view = viewIndices.at(entry.imageId);
            const auto& camera = cameras[view];
            const Vec2 pixel = views[view]->points2D.at(entry.point2DIndex).pixel;
            if (!patchFits(pixel, camera)) {
                continue;
            }
            const auto projected = project(camera, point->position);
            const double error = std::hypot(projected.u - pixel.x, projected.v - pixel.y);
            if (projected.valid && error <= 2.0) {
                visible.push_back({view, entry.point2DIndex, pixel, error});
            }
        }
        std::ranges::stable_sort(visible, [](const Observation& a, const Observation& b) {
            return std::pair{a.view, a.error} < std::pair{b.view, b.error};
        });
        // Some COLMAP tracks list several keypoints in one image. Keep the best.
        const auto duplicates = std::ranges::unique(visible, {}, &Observation::view);
        visible.erase(duplicates.begin(), duplicates.end());
        if (visible.size() < 3) {
            continue;
        }
        if (samples.size() + visible.size() > maxPatchBytes / sizeof(Patch)) {
            throw std::runtime_error("Descriptor patch cache would exceed 64 MiB.");
        }
        ++eligibleTracks_;
        const auto begin = samples.size();
        samples.insert(samples.end(), visible.begin(), visible.end());
        for (std::size_t a = 0; a < visible.size(); ++a) {
            for (std::size_t b = a + 1; b < visible.size(); ++b) {
                // Reject nearly adjacent video frames as the only positive examples.
                const auto gap = visible[b].view - visible[a].view;
                if (gap >= 3 && gap <= 12) {
                    if (++candidatesCount > maxPairCandidates) {
                        throw std::runtime_error("Too many descriptor pair candidates for the pilot.");
                    }
                    candidates[{visible[a].view, visible[b].view}].push_back({begin + a, begin + b});
                }
            }
        }
    }

    for (const auto& [viewsKey, pool] : candidates) {
        std::vector<Pair> distinct;
        for (const auto& pair : pool) {
            const auto overlaps = [&](const Pair& other) {
                return patchesOverlap(samples[pair[0]].pixel, samples[other[0]].pixel) ||
                       patchesOverlap(samples[pair[1]].pixel, samples[other[1]].pixel);
            };
            if (std::ranges::none_of(distinct, overlaps)) {
                distinct.push_back(pair);
                if (distinct.size() == maxTracksPerPair) {
                    break;
                }
            }
        }
        if (distinct.size() >= 2) {
            pairsByView_.push_back(std::move(distinct));
        }
    }
    if (pairsByView_.empty()) {
        throw std::runtime_error("No descriptor image pair has two separated, verified tracks.");
    }

    std::vector<std::vector<std::size_t>> patchesByView(views.size());
    keypoints_.reserve(samples.size());
    for (const auto& sample : samples) {
        patchesByView[sample.view].push_back(keypoints_.size());
        keypoints_.push_back({views[sample.view]->id, sample.point2DIndex});
    }
    patches_.resize(samples.size());
    for (std::size_t view = 0; view < views.size(); ++view) {
        if (patchesByView[view].empty()) {
            continue;
        }
        const auto path = resolveImagePath(images, views[view]->name);
        const auto size = probeImage(path);
        const auto& camera = cameras[view];
        if (size.width != camera.width || size.height != camera.height ||
            static_cast<std::uint64_t>(size.width) * size.height > maxImagePixels) {
            throw std::runtime_error("Descriptor image size differs from the model or exceeds 8 MP.");
        }
        const auto image = decodeImage(path);
        if (image.pixels.width != size.width || image.pixels.height != size.height) {
            throw std::runtime_error("Descriptor image dimensions changed during decoding.");
        }
        for (const auto index : patchesByView[view]) {
            extractPatch(image.pixels, samples[index].pixel, patches_[index]);
        }
    }
}

std::size_t DescriptorCorpus::imagePairCount(std::size_t minTracks) const
{
    return static_cast<std::size_t>(std::ranges::count_if(pairsByView_, [minTracks](const auto& pool) {
        return pool.size() >= minTracks;
    }));
}

DescriptorPairBatch DescriptorCorpus::batch(std::uint32_t seed, std::uint32_t step,
                                            std::size_t count) const
{
    if (count < 2 || count > maxBatchSize) {
        throw std::invalid_argument("The descriptor batch must have 2 to 16 pairs.");
    }
    const auto available = imagePairCount(count);
    if (available == 0) {
        throw std::runtime_error("No image pair has enough separated tracks for the batch.");
    }
    std::seed_seq stepSeed{seed, step};
    std::mt19937 generator(stepSeed);
    auto selected = std::uniform_int_distribution<std::size_t>(0, available - 1)(generator);
    for (const auto& pool : pairsByView_) {
        if (pool.size() < count) {
            continue;
        }
        if (selected-- != 0) {
            continue;
        }
        std::vector<Pair> subset;
        subset.reserve(count);
        std::ranges::sample(pool, std::back_inserter(subset), count, generator);
        std::vector<float> first;
        std::vector<float> second;
        std::vector<std::array<DescriptorKeypoint, 2>> keypoints;
        first.reserve(count * patchValues);
        second.reserve(count * patchValues);
        keypoints.reserve(count);
        for (const auto& pair : subset) {
            const auto& a = patches_[pair[0]];
            const auto& b = patches_[pair[1]];
            first.insert(first.end(), a.begin(), a.end());
            second.insert(second.end(), b.begin(), b.end());
            keypoints.push_back({keypoints_[pair[0]], keypoints_[pair[1]]});
        }
        const Shape shape{static_cast<std::int64_t>(count), 3, patchExtent, patchExtent};
        return {Tensor::fromData(shape, std::move(first)), Tensor::fromData(shape, std::move(second)),
                std::move(keypoints)};
    }
    throw std::logic_error("Descriptor image pair selection fell outside the corpus.");
}

} // namespace arcmesh::nn
