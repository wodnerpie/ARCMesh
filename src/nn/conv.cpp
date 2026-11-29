#include "nn/conv.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace arcmesh::nn {
namespace {

// One validated convolution geometry: everything a kernel loop needs.
struct Geometry {
    std::int64_t batches = 0;
    std::int64_t channels = 0;
    std::int64_t height = 0;
    std::int64_t width = 0;
    std::int64_t outChannels = 0;
    std::int64_t kernelHeight = 0;
    std::int64_t kernelWidth = 0;
    std::int64_t outHeight = 0;
    std::int64_t outWidth = 0;
    Conv2dOptions options;
};

void validateOptions(const Conv2dOptions& options, const char* op)
{
    if (options.stride <= 0 || options.dilation <= 0 || options.padding < 0) {
        throw std::invalid_argument(std::string(op) +
                                    ": stride and dilation must be positive and padding "
                                    "non-negative, got stride " +
                                    std::to_string(options.stride) + ", dilation " +
                                    std::to_string(options.dilation) + ", padding " +
                                    std::to_string(options.padding));
    }
}

[[nodiscard]] Geometry validateGeometry(const Tensor& input, const Tensor& weight,
                                        const Conv2dOptions& options, const char* op)
{
    validateOptions(options, op);
    if (input.rank() != 4) {
        throw std::invalid_argument(std::string(op) + ": input must be (N, C, H, W), got " +
                                    detail::shapeTextFor(input.shape()));
    }
    if (weight.rank() != 4) {
        throw std::invalid_argument(std::string(op) + ": weight must be (O, C, KH, KW), got " +
                                    detail::shapeTextFor(weight.shape()));
    }
    Geometry geometry;
    geometry.batches = input.size(0);
    geometry.channels = input.size(1);
    geometry.height = input.size(2);
    geometry.width = input.size(3);
    geometry.outChannels = weight.size(0);
    geometry.kernelHeight = weight.size(2);
    geometry.kernelWidth = weight.size(3);
    geometry.options = options;
    if (weight.size(1) != geometry.channels) {
        throw std::invalid_argument(std::string(op) + ": weight has " +
                                    std::to_string(weight.size(1)) + " input channels, input has " +
                                    std::to_string(geometry.channels));
    }
    geometry.outHeight =
        convOutputExtent(geometry.height, geometry.kernelHeight, options, op);
    geometry.outWidth = convOutputExtent(geometry.width, geometry.kernelWidth, options, op);
    return geometry;
}

} // namespace

std::int64_t convOutputExtent(std::int64_t extent, std::int64_t kernel,
                              const Conv2dOptions& options, const char* op)
{
    validateOptions(options, op);
    if (kernel <= 0) {
        throw std::invalid_argument(std::string(op) + ": kernel extent must be positive");
    }
    const std::int64_t covered = options.dilation * (kernel - 1) + 1;
    const std::int64_t span = extent + 2 * options.padding - covered;
    if (span < 0) {
        throw std::invalid_argument(std::string(op) + ": kernel of " + std::to_string(covered) +
                                    " (dilated) does not fit extent " + std::to_string(extent) +
                                    " with padding " + std::to_string(options.padding));
    }
    return span / options.stride + 1;
}

Tensor im2col(const Tensor& input, std::int64_t kernelHeight, std::int64_t kernelWidth,
              const Conv2dOptions& options)
{
    detail::requireFinite(input, "im2col");
    validateOptions(options, "im2col");
    if (input.rank() != 4) {
        throw std::invalid_argument("im2col: input must be (N, C, H, W), got " +
                                    detail::shapeTextFor(input.shape()));
    }
    if (kernelHeight <= 0 || kernelWidth <= 0) {
        throw std::invalid_argument("im2col: kernel extents must be positive");
    }
    const std::int64_t batches = input.size(0);
    const std::int64_t channels = input.size(1);
    const std::int64_t height = input.size(2);
    const std::int64_t width = input.size(3);
    const std::int64_t outHeight = convOutputExtent(height, kernelHeight, options, "im2col");
    const std::int64_t outWidth = convOutputExtent(width, kernelWidth, options, "im2col");
    const std::int64_t rows = channels * kernelHeight * kernelWidth;
    const std::int64_t columns = outHeight * outWidth;

    const float* source = input.data();
    std::vector<float> values(static_cast<std::size_t>(batches * rows * columns), 0.0f);
    for (std::int64_t batch = 0; batch < batches; ++batch) {
        for (std::int64_t channel = 0; channel < channels; ++channel) {
            for (std::int64_t ky = 0; ky < kernelHeight; ++ky) {
                for (std::int64_t kx = 0; kx < kernelWidth; ++kx) {
                    const std::int64_t row = (channel * kernelHeight + ky) * kernelWidth + kx;
                    float* target =
                        values.data() + static_cast<std::size_t>((batch * rows + row) * columns);
                    for (std::int64_t y = 0; y < outHeight; ++y) {
                        const std::int64_t iy = y * options.stride + ky * options.dilation -
                                                options.padding;
                        for (std::int64_t x = 0; x < outWidth; ++x) {
                            const std::int64_t ix = x * options.stride + kx * options.dilation -
                                                    options.padding;
                            if (iy < 0 || iy >= height || ix < 0 || ix >= width) {
                                continue; // zero padding stays zero
                            }
                            target[static_cast<std::size_t>(y * outWidth + x)] =
                                source[static_cast<std::size_t>((batch * channels + channel) *
                                                                     height * width +
                                                                 iy * width + ix)];
                        }
                    }
                }
            }
        }
    }
    return Tensor(detail::makeNode(
        Shape{batches, rows, columns}, std::move(values), {input},
        [input, batches, channels, height, width, kernelHeight, kernelWidth, rows, outHeight,
         outWidth, options = options](const std::vector<float>& gradOut) {
            if (!input.requiresGrad()) {
                return;
            }
            std::vector<float>& target = detail::mutableGrad(*input.node());
            const std::int64_t columns = outHeight * outWidth;
            for (std::int64_t batch = 0; batch < batches; ++batch) {
                for (std::int64_t channel = 0; channel < channels; ++channel) {
                    for (std::int64_t ky = 0; ky < kernelHeight; ++ky) {
                        for (std::int64_t kx = 0; kx < kernelWidth; ++kx) {
                            const std::int64_t row =
                                (channel * kernelHeight + ky) * kernelWidth + kx;
                            const float* gradRow =
                                gradOut.data() +
                                static_cast<std::size_t>((batch * rows + row) * columns);
                            for (std::int64_t y = 0; y < outHeight; ++y) {
                                const std::int64_t iy =
                                    y * options.stride + ky * options.dilation - options.padding;
                                if (iy < 0 || iy >= height) {
                                    continue;
                                }
                                for (std::int64_t x = 0; x < outWidth; ++x) {
                                    const std::int64_t ix = x * options.stride +
                                                            kx * options.dilation -
                                                            options.padding;
                                    if (ix < 0 || ix >= width) {
                                        continue;
                                    }
                                    target[static_cast<std::size_t>(
                                        (batch * channels + channel) * height * width +
                                        iy * width + ix)] +=
                                        gradRow[static_cast<std::size_t>(y * outWidth + x)];
                                }
                            }
                        }
                    }
                }
            }
        }));
}

Tensor conv2d(const Tensor& input, const Tensor& weight, const Conv2dOptions& options)
{
    return conv2d(input, weight, Tensor(), options);
}

Tensor conv2d(const Tensor& input, const Tensor& weight, const Tensor& bias,
              const Conv2dOptions& options)
{
    detail::requireFinite(input, "conv2d");
    detail::requireFinite(weight, "conv2d");
    const bool hasBias = bias.valid();
    if (hasBias) {
        detail::requireFinite(bias, "conv2d");
        if (bias.rank() != 1 || bias.size(0) != weight.size(0)) {
            throw std::invalid_argument("conv2d: bias must be (" +
                                        std::to_string(weight.size(0)) + ",), got " +
                                        detail::shapeTextFor(bias.shape()));
        }
    }
    const Geometry geometry = validateGeometry(input, weight, options, "conv2d");
    const std::int64_t planes = geometry.height * geometry.width;
    const std::int64_t outPlanes = geometry.outHeight * geometry.outWidth;
    const auto outCount =
        static_cast<std::size_t>(geometry.batches * geometry.outChannels * outPlanes);

    const float* source = input.data();
    const float* filters = weight.data();
    const float* biasValues = hasBias ? bias.data() : nullptr;
    std::vector<float> values(outCount);
    for (std::int64_t batch = 0; batch < geometry.batches; ++batch) {
        for (std::int64_t outChannel = 0; outChannel < geometry.outChannels; ++outChannel) {
            const float* filter = filters + static_cast<std::size_t>(
                                               outChannel * geometry.channels *
                                               geometry.kernelHeight * geometry.kernelWidth);
            const float biasValue = biasValues != nullptr ? biasValues[outChannel] : 0.0f;
            for (std::int64_t y = 0; y < geometry.outHeight; ++y) {
                for (std::int64_t x = 0; x < geometry.outWidth; ++x) {
                    float total = biasValue;
                    for (std::int64_t channel = 0; channel < geometry.channels; ++channel) {
                        const float* plane =
                            source + static_cast<std::size_t>((batch * geometry.channels +
                                                               channel) *
                                                              planes);
                        const float* filterPlane =
                            filter + static_cast<std::size_t>(
                                         channel * geometry.kernelHeight * geometry.kernelWidth);
                        for (std::int64_t ky = 0; ky < geometry.kernelHeight; ++ky) {
                            const std::int64_t iy = y * options.stride +
                                                    ky * options.dilation - options.padding;
                            if (iy < 0 || iy >= geometry.height) {
                                continue;
                            }
                            for (std::int64_t kx = 0; kx < geometry.kernelWidth; ++kx) {
                                const std::int64_t ix = x * options.stride +
                                                        kx * options.dilation - options.padding;
                                if (ix < 0 || ix >= geometry.width) {
                                    continue;
                                }
                                total +=
                                    filterPlane[static_cast<std::size_t>(ky * geometry.kernelWidth +
                                                                         kx)] *
                                    plane[static_cast<std::size_t>(iy * geometry.width + ix)];
                            }
                        }
                    }
                    values[static_cast<std::size_t>(
                        (batch * geometry.outChannels + outChannel) * outPlanes + y *
                            geometry.outWidth + x)] = total;
                }
            }
        }
    }

    std::vector<Tensor> inputs{input, weight};
    if (hasBias) {
        inputs.push_back(bias);
    }
    return Tensor(detail::makeNode(
        Shape{geometry.batches, geometry.outChannels, geometry.outHeight, geometry.outWidth},
        std::move(values), inputs,
        [input, weight, bias, hasBias, geometry](const std::vector<float>& gradOut) {
            const bool needInput = input.requiresGrad();
            const bool needWeight = weight.requiresGrad();
            const bool needBias = hasBias && bias.requiresGrad();
            if (!needInput && !needWeight && !needBias) {
                return;
            }
            const std::int64_t planes = geometry.height * geometry.width;
            const std::int64_t outPlanes = geometry.outHeight * geometry.outWidth;
            const float* source = input.data();
            const float* filters = weight.data();
            // Local buffers, then one accumulate: the same weight or input may feed
            // two convolutions, so a gradient must add rather than replace.
            std::vector<float> inputGradStorage(
                needInput ? static_cast<std::size_t>(input.numel()) : 0, 0.0f);
            std::vector<float> weightGradStorage(
                needWeight ? static_cast<std::size_t>(weight.numel()) : 0, 0.0f);
            std::vector<float> biasGradStorage(
                needBias ? static_cast<std::size_t>(bias.numel()) : 0, 0.0f);
            std::vector<float>* inputGrad = needInput ? &inputGradStorage : nullptr;
            std::vector<float>* weightGrad = needWeight ? &weightGradStorage : nullptr;
            std::vector<float>* biasGrad = needBias ? &biasGradStorage : nullptr;
            // One pass over the output; every term of dInput, dWeight and dBias is
            // touched here, in a fixed order, so the result is reproducible.
            for (std::int64_t batch = 0; batch < geometry.batches; ++batch) {
                for (std::int64_t outChannel = 0; outChannel < geometry.outChannels;
                     ++outChannel) {
                    const float* filter =
                        filters + static_cast<std::size_t>(outChannel * geometry.channels *
                                                           geometry.kernelHeight *
                                                           geometry.kernelWidth);
                    for (std::int64_t y = 0; y < geometry.outHeight; ++y) {
                        for (std::int64_t x = 0; x < geometry.outWidth; ++x) {
                            const auto outIndex = static_cast<std::size_t>(
                                (batch * geometry.outChannels + outChannel) * outPlanes +
                                y * geometry.outWidth + x);
                            const float grad = gradOut[outIndex];
                            if (biasGrad != nullptr) {
                                (*biasGrad)[static_cast<std::size_t>(outChannel)] += grad;
                            }
                            for (std::int64_t channel = 0; channel < geometry.channels;
                                 ++channel) {
                                const auto planeOffset = static_cast<std::size_t>(
                                    (batch * geometry.channels + channel) * planes);
                                float* inputPlane =
                                    inputGrad != nullptr ? inputGrad->data() + planeOffset
                                                         : nullptr;
                                const float* sourcePlane = source + planeOffset;
                                float* filterGrad =
                                    weightGrad != nullptr
                                        ? weightGrad->data() +
                                              static_cast<std::size_t>(
                                                  (outChannel * geometry.channels + channel) *
                                                  geometry.kernelHeight *
                                                  geometry.kernelWidth)
                                        : nullptr;
                                for (std::int64_t ky = 0; ky < geometry.kernelHeight; ++ky) {
                                    const std::int64_t iy = y * geometry.options.stride +
                                                            ky * geometry.options.dilation -
                                                            geometry.options.padding;
                                    if (iy < 0 || iy >= geometry.height) {
                                        continue;
                                    }
                                    for (std::int64_t kx = 0; kx < geometry.kernelWidth; ++kx) {
                                        const std::int64_t ix =
                                            x * geometry.options.stride +
                                            kx * geometry.options.dilation -
                                            geometry.options.padding;
                                        if (ix < 0 || ix >= geometry.width) {
                                            continue;
                                        }
                                        const auto sourceIndex =
                                            static_cast<std::size_t>(iy * geometry.width + ix);
                                        const auto kernelIndex = static_cast<std::size_t>(
                                            ky * geometry.kernelWidth + kx);
                                        const float filterValue =
                                            filter[static_cast<std::size_t>(
                                                       channel * geometry.kernelHeight *
                                                           geometry.kernelWidth +
                                                       ky * geometry.kernelWidth + kx)];
                                        if (inputPlane != nullptr) {
                                            inputPlane[sourceIndex] += grad * filterValue;
                                        }
                                        if (filterGrad != nullptr) {
                                            filterGrad[kernelIndex] +=
                                                grad * sourcePlane[sourceIndex];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (inputGrad != nullptr) {
                detail::accumulate(*input.node(), inputGrad->data(), inputGrad->size());
            }
            if (weightGrad != nullptr) {
                detail::accumulate(*weight.node(), weightGrad->data(), weightGrad->size());
            }
            if (biasGrad != nullptr) {
                detail::accumulate(*bias.node(), biasGrad->data(), biasGrad->size());
            }
        }));
}

} // namespace arcmesh::nn
