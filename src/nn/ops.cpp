#include "nn/ops.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace arcmesh::nn {
namespace {

using detail::Node;

// Broadcast shape of two shapes, right aligned: an axis of extent 1 stretches, a
// missing leading axis is 1, anything else must match.
[[nodiscard]] Shape broadcastShapeOf(const Shape& left, const Shape& right, const char* op)
{
    const Shape& wide = left.size() >= right.size() ? left : right;
    const Shape& narrow = left.size() >= right.size() ? right : left;
    Shape out = wide;
    const auto shift = static_cast<std::int64_t>(wide.size() - narrow.size());
    for (std::int64_t axis = 0; axis < static_cast<std::int64_t>(wide.size()); ++axis) {
        if (axis < shift) {
            continue;
        }
        const std::int64_t extent = narrow[static_cast<std::size_t>(axis - shift)];
        if (extent == 1) {
            continue;
        }
        const auto index = static_cast<std::size_t>(axis);
        if (wide[index] == 1) {
            out[index] = extent;
        } else if (wide[index] != extent) {
            throw std::invalid_argument(std::string(op) + ": shapes " +
                                        detail::shapeTextFor(left) + " and " +
                                        detail::shapeTextFor(right) + " do not broadcast");
        }
    }
    return out;
}

// Strides of `from` in the rank of `to`: 0 on an axis that stretches.
[[nodiscard]] Shape broadcastStrides(const Shape& from, const Shape& to)
{
    const Shape fromStrides = detail::stridesOf(from);
    Shape strides(to.size(), 0);
    const auto shift = static_cast<std::int64_t>(to.size() - from.size());
    for (std::int64_t axis = shift; axis < static_cast<std::int64_t>(to.size()); ++axis) {
        const auto index = static_cast<std::size_t>(axis - shift);
        strides[static_cast<std::size_t>(axis)] = from[index] == 1 ? 0 : fromStrides[index];
    }
    return strides;
}

// Walks a shape and reports the linear offset in a tensor carrying `strides`
// (0 on a broadcast axis). The carry loop runs once per wrap of each axis, so the
// body is O(1) amortised - the loop a T036 device kernel fuses away.
class StrideCursor {
public:
    StrideCursor(const Shape& shape, const Shape& strides)
        : shape_(shape), strides_(strides), index_(shape.size(), 0)
    {
    }

    [[nodiscard]] std::int64_t offset() const { return offset_; }

    void advance()
    {
        for (std::size_t axis = shape_.size(); axis-- > 0;) {
            ++index_[axis];
            offset_ += strides_[axis];
            if (index_[axis] < shape_[axis]) {
                return;
            }
            index_[axis] = 0;
            offset_ -= strides_[axis] * shape_[axis];
        }
    }

private:
    Shape shape_;
    Shape strides_;
    std::vector<std::int64_t> index_;
    std::int64_t offset_ = 0;
};

// Adds a gradient over `outShape` into a node that may be a broadcast sub-shape.
void accumulateBroadcast(Node& node, const Shape& outShape, const std::vector<float>& values)
{
    if (node.shape == outShape) {
        detail::accumulate(node, values.data(), values.size());
        return;
    }
    const Shape strides = broadcastStrides(node.shape, outShape);
    std::vector<float>& target = detail::mutableGrad(node);
    StrideCursor cursor(outShape, strides);
    for (const float value : values) {
        target[static_cast<std::size_t>(cursor.offset())] += value;
        cursor.advance();
    }
}

enum class Binary { Add, Sub, Mul, Div };

[[nodiscard]] float applyBinary(Binary kind, float x, float y)
{
    switch (kind) {
    case Binary::Add:
        return x + y;
    case Binary::Sub:
        return x - y;
    case Binary::Mul:
        return x * y;
    case Binary::Div:
        return x / y;
    }
    throw std::logic_error("unknown binary op");
}

[[nodiscard]] float partialLeft(Binary kind, float x, float y)
{
    switch (kind) {
    case Binary::Add:
    case Binary::Sub:
        return 1.0f;
    case Binary::Mul:
        return y;
    case Binary::Div:
        return 1.0f / y;
    }
    throw std::logic_error("unknown binary op");
}

[[nodiscard]] float partialRight(Binary kind, float x, float y)
{
    switch (kind) {
    case Binary::Add:
        return 1.0f;
    case Binary::Sub:
        return -1.0f;
    case Binary::Mul:
        return x;
    case Binary::Div:
        return -x / (y * y);
    }
    throw std::logic_error("unknown binary op");
}

[[nodiscard]] Tensor binaryTensor(const char* name, Binary kind, const Tensor& a, const Tensor& b)
{
    detail::requireFinite(a, name);
    detail::requireFinite(b, name);
    const Shape outShape = broadcastShapeOf(a.shape(), b.shape(), name);
    const Shape aStrides = broadcastStrides(a.shape(), outShape);
    const Shape bStrides = broadcastStrides(b.shape(), outShape);
    const auto count = static_cast<std::size_t>(detail::numelOf(outShape));
    std::vector<float> values(count);
    const float* left = a.data();
    const float* right = b.data();
    const bool divide = kind == Binary::Div;
    {
        StrideCursor aCursor(outShape, aStrides);
        StrideCursor bCursor(outShape, bStrides);
        for (std::size_t index = 0; index < count; ++index) {
            const float numerator = left[aCursor.offset()];
            const float denominator = right[bCursor.offset()];
            // An exact zero divisor has no finite value, and the inf it would produce
            // is what a fast-math build is allowed to reassociate into anything, so it
            // is refused here instead. A tiny non-zero divisor may still overflow to
            // inf, which is a product overflow and is caught by the optimizer.
            if (divide && denominator == 0.0f) {
                throw std::domain_error(std::string(name) + ": zero divisor at element " +
                                        std::to_string(index) + " of shape " +
                                        detail::shapeTextFor(outShape));
            }
            values[index] = applyBinary(kind, numerator, denominator);
            aCursor.advance();
            bCursor.advance();
        }
    }
    return Tensor(detail::makeNode(
        outShape, std::move(values), {a, b},
        [a, b, kind, outShape, aStrides, bStrides](const std::vector<float>& gradOut) {
            const std::size_t elements = gradOut.size();
            const float* leftValues = a.data();
            const float* rightValues = b.data();
            const bool needLeft = a.requiresGrad();
            const bool needRight = b.requiresGrad();
            std::vector<float> leftGrad(needLeft ? elements : 0);
            std::vector<float> rightGrad(needRight ? elements : 0);
            {
                StrideCursor aCursor(outShape, aStrides);
                StrideCursor bCursor(outShape, bStrides);
                for (std::size_t index = 0; index < elements; ++index) {
                    const float x = leftValues[aCursor.offset()];
                    const float y = rightValues[bCursor.offset()];
                    if (needLeft) {
                        leftGrad[index] = gradOut[index] * partialLeft(kind, x, y);
                    }
                    if (needRight) {
                        rightGrad[index] = gradOut[index] * partialRight(kind, x, y);
                    }
                    aCursor.advance();
                    bCursor.advance();
                }
            }
            if (needLeft) {
                accumulateBroadcast(*a.node(), outShape, leftGrad);
            }
            if (needRight) {
                accumulateBroadcast(*b.node(), outShape, rightGrad);
            }
        }));
}

[[nodiscard]] Tensor binaryScalar(const char* name, Binary kind, const Tensor& a, float b)
{
    return binaryTensor(name, kind, a, Tensor::scalar(b));
}

template <class Forward, class LocalDerivative>
[[nodiscard]] Tensor unaryTensor(const char* name, const Tensor& x, Forward forward,
                                 LocalDerivative derivative)
{
    detail::requireFinite(x, name);
    const auto count = static_cast<std::size_t>(x.numel());
    std::vector<float> values(count);
    const float* input = x.data();
    for (std::size_t index = 0; index < count; ++index) {
        values[index] = forward(input[index]);
    }
    return Tensor(detail::makeNode(
        x.shape(), std::move(values), {x},
        [x, derivative](const std::vector<float>& gradOut) {
            if (!x.requiresGrad()) {
                return;
            }
            std::vector<float>& target = detail::mutableGrad(*x.node());
            const float* saved = x.data();
            for (std::size_t index = 0; index < gradOut.size(); ++index) {
                target[index] += gradOut[index] * derivative(saved[index]);
            }
        }));
}

// The largest finite float32, and log of it: exp(x) for x at or above this point is
// not representable.
constexpr float kLargest = std::numeric_limits<float>::max();
constexpr float kExpSaturation = 88.72283905206835f;

// exp saturated at the largest finite float32 instead of overflowing to inf. A
// finite input can therefore never produce inf here, which matters because an inf
// anywhere in a loss poisons every reduction behind it (0 * inf and inf - inf are
// NaN), and because a fast-math build is allowed to reassociate the arithmetic that
// produced it. exp(-x) for large x underflows to zero, which is the exact limit.
[[nodiscard]] float saturatingExp(float x)
{
    if (x >= kExpSaturation) {
        return kLargest;
    }
    return std::exp(x);
}

// log refuses a non-positive argument: no finite answer exists there, and inf/NaN
// would propagate preset-dependently (a fast-math build may reassociate the 0 * -inf
// that follows into anything). The derivative is 1/x, clamped at the largest finite
// float so that a subnormal positive argument cannot produce an inf gradient.
[[nodiscard]] float guardedLog(float x)
{
    if (!(x > 0.0f)) {
        throw std::domain_error("log: argument " + std::to_string(x) + " is not positive");
    }
    return std::log(x);
}

[[nodiscard]] float guardedLogDerivative(float x)
{
    return std::min(1.0f / x, kLargest);
}

// sigmoid without an overflowing exponential: the argument of exp is always
// non-positive, so the result is in [0, 1] for every finite input, and its
// derivative s * (1 - s) is in [0, 1/4]. At -100 the exponential is 3.8e-44 in a
// precise build and 0 in one that flushes denormals; both are finite and both are
// the correct limit, and nothing downstream depends on which.
[[nodiscard]] float stableSigmoid(float x)
{
    if (x >= 0.0f) {
        return 1.0f / (1.0f + std::exp(-x));
    }
    const float exponential = std::exp(x);
    return exponential / (1.0f + exponential);
}

// Sorted, validated axes; an empty list means every axis.
[[nodiscard]] std::vector<std::int64_t> normalizeAxes(const Tensor& x,
                                                      const std::vector<std::int64_t>& axes,
                                                      const char* op)
{
    const std::int64_t rank = x.rank();
    if (axes.empty()) {
        std::vector<std::int64_t> all(static_cast<std::size_t>(rank));
        std::iota(all.begin(), all.end(), std::int64_t{0});
        return all;
    }
    std::vector<std::int64_t> out;
    out.reserve(axes.size());
    for (std::int64_t axis : axes) {
        if (axis < 0) {
            axis += rank;
        }
        if (axis < 0 || axis >= rank) {
            throw std::out_of_range(std::string(op) + ": axis " + std::to_string(axis) +
                                    " out of range for shape " +
                                    detail::shapeTextFor(x.shape()));
        }
        out.push_back(axis);
    }
    std::sort(out.begin(), out.end());
    if (std::adjacent_find(out.begin(), out.end()) != out.end()) {
        throw std::invalid_argument(std::string(op) + ": duplicate axis for shape " +
                                    detail::shapeTextFor(x.shape()));
    }
    return out;
}

struct AxisSplit {
    std::int64_t outer = 1;  // elements before the axis
    std::int64_t extent = 1; // the axis
    std::int64_t inner = 1;  // elements after the axis
};

[[nodiscard]] AxisSplit splitAxis(const Tensor& x, std::int64_t axis, const char* op)
{
    const std::int64_t rank = x.rank();
    if (axis < 0) {
        axis += rank;
    }
    if (axis < 0 || axis >= rank) {
        throw std::out_of_range(std::string(op) + ": axis " + std::to_string(axis) +
                                " out of range for shape " + detail::shapeTextFor(x.shape()));
    }
    AxisSplit split;
    for (std::int64_t d = 0; d < rank; ++d) {
        const std::int64_t extent = x.shape()[static_cast<std::size_t>(d)];
        if (d < axis) {
            split.outer *= extent;
        } else if (d == axis) {
            split.extent = extent;
        } else {
            split.inner *= extent;
        }
    }
    return split;
}

[[nodiscard]] Tensor reduceAxes(const char* name, const Tensor& x,
                                const std::vector<std::int64_t>& axesIn, bool keepDim,
                                bool average)
{
    detail::requireFinite(x, name);
    const Shape& inShape = x.shape();
    const auto rank = static_cast<std::int64_t>(inShape.size());
    const std::vector<std::int64_t> axes = normalizeAxes(x, axesIn, name);
    std::vector<bool> reduced(inShape.size(), false);
    std::int64_t reducedCount = 1;
    for (const std::int64_t axis : axes) {
        reduced[static_cast<std::size_t>(axis)] = true;
        reducedCount *= inShape[static_cast<std::size_t>(axis)];
    }
    if (average && reducedCount == 0) {
        throw std::invalid_argument(std::string(name) + ": mean over zero elements, shape " +
                                    detail::shapeTextFor(inShape));
    }
    Shape outShape;
    for (std::int64_t axis = 0; axis < rank; ++axis) {
        if (reduced[static_cast<std::size_t>(axis)]) {
            if (keepDim) {
                outShape.push_back(1);
            }
        } else {
            outShape.push_back(inShape[static_cast<std::size_t>(axis)]);
        }
    }
    const Shape outStrides = detail::stridesOf(outShape);
    // Output stride per input axis: 0 on a reduced axis, otherwise the stride of
    // the output axis it kept, so one cursor maps every input element to its
    // output slot. A reduced axis still consumes an output axis when keepDim kept
    // its 1 - forgetting that silently reads and writes one stride too far.
    Shape mapped(inShape.size(), 0);
    std::size_t outAxis = 0;
    for (std::int64_t axis = 0; axis < rank; ++axis) {
        if (reduced[static_cast<std::size_t>(axis)]) {
            if (keepDim) {
                ++outAxis;
            }
            continue;
        }
        mapped[static_cast<std::size_t>(axis)] = outStrides[outAxis];
        ++outAxis;
    }
    const auto scale = average ? 1.0f / static_cast<float>(reducedCount) : 1.0f;
    const auto count = static_cast<std::size_t>(x.numel());
    std::vector<float> values(static_cast<std::size_t>(detail::numelOf(outShape)), 0.0f);
    const float* input = x.data();
    {
        StrideCursor cursor(inShape, mapped);
        for (std::size_t index = 0; index < count; ++index) {
            values[static_cast<std::size_t>(cursor.offset())] += input[index];
            cursor.advance();
        }
    }
    if (average) {
        for (float& value : values) {
            value *= scale;
        }
    }
    return Tensor(detail::makeNode(
        outShape, std::move(values), {x},
        [x, inShape, mapped, scale](const std::vector<float>& gradOut) {
            if (!x.requiresGrad()) {
                return;
            }
            std::vector<float>& target = detail::mutableGrad(*x.node());
            StrideCursor cursor(inShape, mapped);
            for (std::size_t index = 0; index < target.size(); ++index) {
                target[index] +=
                    gradOut[static_cast<std::size_t>(cursor.offset())] * scale;
                cursor.advance();
            }
        }));
}

// softmax (or log-softmax) over one axis, split as [outer, extent, inner].
[[nodiscard]] Tensor softmaxLike(const char* name, const Tensor& x, std::int64_t axis,
                                 bool takeLog)
{
    detail::requireFinite(x, name);
    const AxisSplit split = splitAxis(x, axis, name);
    if (split.extent == 0) {
        throw std::invalid_argument(std::string(name) + ": axis has zero extent, shape " +
                                    detail::shapeTextFor(x.shape()));
    }
    const auto count = static_cast<std::size_t>(x.numel());
    const auto step = static_cast<std::size_t>(split.inner);
    std::vector<float> values(count);
    const float* input = x.data();
    for (std::int64_t outer = 0; outer < split.outer; ++outer) {
        for (std::int64_t inner = 0; inner < split.inner; ++inner) {
            const auto base = static_cast<std::size_t>(outer * split.extent * split.inner + inner);
            float maximum = -std::numeric_limits<float>::infinity();
            for (std::int64_t k = 0; k < split.extent; ++k) {
                maximum = std::max(maximum, input[base + static_cast<std::size_t>(k) * step]);
            }
            float total = 0.0f;
            for (std::int64_t k = 0; k < split.extent; ++k) {
                const auto index = base + static_cast<std::size_t>(k) * step;
                values[index] = std::exp(input[index] - maximum);
                total += values[index];
            }
            const double logTotal = std::log(static_cast<double>(total));
            for (std::int64_t k = 0; k < split.extent; ++k) {
                const auto index = base + static_cast<std::size_t>(k) * step;
                if (!takeLog) {
                    // total >= 1 because the maximum contributes exp(0) = 1 and every
                    // term is in [0, 1], so the quotient is in [0, 1] for any finite
                    // logits: no overflow and no division by zero.
                    values[index] = values[index] / total;
                    continue;
                }
                // log-softmax needs x - max - log(total). The shift alone is not
                // representable in float when the logits span more than the float range
                // (-FLT_MAX - FLT_MAX is -6.8e38), so it is formed in double and clamped
                // at the largest finite float: finite for any finite logit and still
                // monotone, because every clamped value lies below every unclamped one.
                const double shifted = static_cast<double>(input[index]) -
                                       static_cast<double>(maximum) - logTotal;
                values[index] =
                    static_cast<float>(std::max(shifted, -static_cast<double>(kLargest)));
            }
        }
    }
    return Tensor(detail::makeNode(
        x.shape(), std::move(values), {x},
        [x, split, step, takeLog](const std::vector<float>& gradOut) {
            if (!x.requiresGrad()) {
                return;
            }
            std::vector<float>& target = detail::mutableGrad(*x.node());
            const float* saved = x.data();
            // The probability vector is recomputed per row from the saved logits
            // rather than stored: the same arithmetic as the forward, so the
            // backward sees exactly the y the forward wrote, and a -1000 logit does
            // not lose its probability to an underflowed copy.
            std::vector<float> probability(static_cast<std::size_t>(split.extent));
            for (std::int64_t outer = 0; outer < split.outer; ++outer) {
                for (std::int64_t inner = 0; inner < split.inner; ++inner) {
                    const auto base =
                        static_cast<std::size_t>(outer * split.extent * split.inner + inner);
                    float maximum = -std::numeric_limits<float>::infinity();
                    for (std::int64_t k = 0; k < split.extent; ++k) {
                        maximum =
                            std::max(maximum, saved[base + static_cast<std::size_t>(k) * step]);
                    }
                    float total = 0.0f;
                    for (std::int64_t k = 0; k < split.extent; ++k) {
                        probability[static_cast<std::size_t>(k)] =
                            std::exp(saved[base + static_cast<std::size_t>(k) * step] - maximum);
                        total += probability[static_cast<std::size_t>(k)];
                    }
                    for (float& value : probability) {
                        value /= total;
                    }
                    if (takeLog) {
                        // d/dx_j logsoftmax_i = delta_ij - p_j:
                        // dx_j = g_j - p_j * sum_i g_i.
                        float gradTotal = 0.0f;
                        for (std::int64_t k = 0; k < split.extent; ++k) {
                            gradTotal += gradOut[base + static_cast<std::size_t>(k) * step];
                        }
                        for (std::int64_t k = 0; k < split.extent; ++k) {
                            const auto index = base + static_cast<std::size_t>(k) * step;
                            target[index] +=
                                gradOut[index] -
                                probability[static_cast<std::size_t>(k)] * gradTotal;
                        }
                    } else {
                        // dx_j = y_j * (g_j - sum_i g_i y_i).
                        float dot = 0.0f;
                        for (std::int64_t k = 0; k < split.extent; ++k) {
                            dot += gradOut[base + static_cast<std::size_t>(k) * step] *
                                   probability[static_cast<std::size_t>(k)];
                        }
                        for (std::int64_t k = 0; k < split.extent; ++k) {
                            const auto index = base + static_cast<std::size_t>(k) * step;
                            target[index] += probability[static_cast<std::size_t>(k)] *
                                             (gradOut[index] - dot);
                        }
                    }
                }
            }
        }));
}

} // namespace

Tensor add(const Tensor& a, const Tensor& b)
{
    return binaryTensor("add", Binary::Add, a, b);
}

Tensor sub(const Tensor& a, const Tensor& b)
{
    return binaryTensor("sub", Binary::Sub, a, b);
}

Tensor mul(const Tensor& a, const Tensor& b)
{
    return binaryTensor("mul", Binary::Mul, a, b);
}

Tensor div(const Tensor& a, const Tensor& b)
{
    return binaryTensor("div", Binary::Div, a, b);
}

Tensor add(const Tensor& a, float b)
{
    return binaryScalar("add", Binary::Add, a, b);
}

Tensor sub(const Tensor& a, float b)
{
    return binaryScalar("sub", Binary::Sub, a, b);
}

Tensor mul(const Tensor& a, float b)
{
    return binaryScalar("mul", Binary::Mul, a, b);
}

Tensor div(const Tensor& a, float b)
{
    return binaryScalar("div", Binary::Div, a, b);
}

Tensor neg(const Tensor& x)
{
    return unaryTensor("neg", x, [](float value) { return -value; },
                       [](float) { return -1.0f; });
}

Tensor relu(const Tensor& x)
{
    return unaryTensor("relu", x, [](float value) { return value > 0.0f ? value : 0.0f; },
                       [](float value) { return value > 0.0f ? 1.0f : 0.0f; });
}

Tensor sigmoid(const Tensor& x)
{
    return unaryTensor("sigmoid", x, [](float value) { return stableSigmoid(value); },
                       [](float value) {
                           const float s = stableSigmoid(value);
                           return s * (1.0f - s);
                       });
}

Tensor tanh(const Tensor& x)
{
    return unaryTensor("tanh", x, [](float value) { return std::tanh(value); },
                       [](float value) {
                           const float t = std::tanh(value);
                           return 1.0f - t * t;
                       });
}

Tensor exp(const Tensor& x)
{
    // Value and derivative are the same function, so a saturated forward has the
    // matching saturated backward instead of an inf derivative.
    return unaryTensor("exp", x, saturatingExp, saturatingExp);
}

Tensor log(const Tensor& x)
{
    return unaryTensor("log", x, guardedLog, guardedLogDerivative);
}

Tensor matmul(const Tensor& a, const Tensor& b)
{
    detail::requireFinite(a, "matmul");
    detail::requireFinite(b, "matmul");
    if (a.rank() < 2 || b.rank() < 2) {
        throw std::invalid_argument("matmul: both operands need rank >= 2, got " +
                                    detail::shapeTextFor(a.shape()) + " and " +
                                    detail::shapeTextFor(b.shape()));
    }
    const std::int64_t rows = a.size(-2);
    const std::int64_t inner = a.size(-1);
    const std::int64_t outside = b.size(-1);
    if (b.size(-2) != inner) {
        throw std::invalid_argument("matmul: inner dimensions " + std::to_string(inner) +
                                    " and " + std::to_string(b.size(-2)) + " do not match, " +
                                    detail::shapeTextFor(a.shape()) + " x " +
                                    detail::shapeTextFor(b.shape()));
    }
    const Shape leadingA(a.shape().begin(), a.shape().end() - 2);
    const Shape leadingB(b.shape().begin(), b.shape().end() - 2);
    if (leadingA != leadingB) {
        throw std::invalid_argument("matmul: leading dimensions " +
                                    detail::shapeTextFor(leadingA) + " and " +
                                    detail::shapeTextFor(leadingB) +
                                    " differ (no batch broadcasting)");
    }
    Shape outShape = leadingA;
    outShape.push_back(rows);
    outShape.push_back(outside);
    const std::int64_t batches = detail::numelOf(leadingA);
    const auto batchElements = static_cast<std::size_t>(rows * outside);
    std::vector<float> values(static_cast<std::size_t>(batches) * batchElements);
    const float* left = a.data();
    const float* right = b.data();
    for (std::int64_t batch = 0; batch < batches; ++batch) {
        const float* leftBatch = left + static_cast<std::size_t>(batch * rows * inner);
        const float* rightBatch = right + static_cast<std::size_t>(batch * inner * outside);
        float* outBatch = values.data() + static_cast<std::size_t>(batch * rows * outside);
        for (std::int64_t row = 0; row < rows; ++row) {
            for (std::int64_t column = 0; column < outside; ++column) {
                float total = 0.0f;
                for (std::int64_t k = 0; k < inner; ++k) {
                    total += leftBatch[static_cast<std::size_t>(row * inner + k)] *
                             rightBatch[static_cast<std::size_t>(k * outside + column)];
                }
                outBatch[static_cast<std::size_t>(row * outside + column)] = total;
            }
        }
    }
    return Tensor(detail::makeNode(
        outShape, std::move(values), {a, b},
        [a, b, rows, inner, outside, batches](const std::vector<float>& gradOut) {
            const bool needLeft = a.requiresGrad();
            const bool needRight = b.requiresGrad();
            if (!needLeft && !needRight) {
                return;
            }
            const float* leftValues = a.data();
            const float* rightValues = b.data();
            std::vector<float> leftGrad(needLeft ? static_cast<std::size_t>(a.numel()) : 0,
                                        0.0f);
            std::vector<float> rightGrad(needRight ? static_cast<std::size_t>(b.numel()) : 0,
                                         0.0f);
            for (std::int64_t batch = 0; batch < batches; ++batch) {
                const float* leftBatch = leftValues + static_cast<std::size_t>(batch * rows * inner);
                const float* rightBatch =
                    rightValues + static_cast<std::size_t>(batch * inner * outside);
                const float* outBatch =
                    gradOut.data() + static_cast<std::size_t>(batch * rows * outside);
                if (needLeft) {
                    float* target =
                        leftGrad.data() + static_cast<std::size_t>(batch * rows * inner);
                    for (std::int64_t row = 0; row < rows; ++row) {
                        for (std::int64_t k = 0; k < inner; ++k) {
                            float total = 0.0f;
                            for (std::int64_t column = 0; column < outside; ++column) {
                                total +=
                                    outBatch[static_cast<std::size_t>(row * outside + column)] *
                                    rightBatch[static_cast<std::size_t>(k * outside + column)];
                            }
                            target[static_cast<std::size_t>(row * inner + k)] += total;
                        }
                    }
                }
                if (needRight) {
                    float* target =
                        rightGrad.data() + static_cast<std::size_t>(batch * inner * outside);
                    for (std::int64_t k = 0; k < inner; ++k) {
                        for (std::int64_t column = 0; column < outside; ++column) {
                            float total = 0.0f;
                            for (std::int64_t row = 0; row < rows; ++row) {
                                total += leftBatch[static_cast<std::size_t>(row * inner + k)] *
                                         outBatch[static_cast<std::size_t>(row * outside +
                                                                           column)];
                            }
                            target[static_cast<std::size_t>(k * outside + column)] += total;
                        }
                    }
                }
            }
            if (needLeft) {
                detail::accumulate(*a.node(), leftGrad.data(), leftGrad.size());
            }
            if (needRight) {
                detail::accumulate(*b.node(), rightGrad.data(), rightGrad.size());
            }
        }));
}

Tensor sum(const Tensor& x)
{
    return reduceAxes("sum", x, {}, false, false);
}

Tensor mean(const Tensor& x)
{
    return reduceAxes("mean", x, {}, false, true);
}

Tensor sum(const Tensor& x, std::int64_t axis, bool keepDim)
{
    return reduceAxes("sum", x, {axis}, keepDim, false);
}

Tensor mean(const Tensor& x, std::int64_t axis, bool keepDim)
{
    return reduceAxes("mean", x, {axis}, keepDim, true);
}

Tensor sum(const Tensor& x, const std::vector<std::int64_t>& axes, bool keepDim)
{
    return reduceAxes("sum", x, axes, keepDim, false);
}

Tensor mean(const Tensor& x, const std::vector<std::int64_t>& axes, bool keepDim)
{
    return reduceAxes("mean", x, axes, keepDim, true);
}

Tensor softmax(const Tensor& x, std::int64_t axis)
{
    return softmaxLike("softmax", x, axis, false);
}

Tensor logSoftmax(const Tensor& x, std::int64_t axis)
{
    return softmaxLike("logSoftmax", x, axis, true);
}

Tensor layerNorm(const Tensor& x, const Tensor& gamma, const Tensor& beta, float epsilon)
{
    detail::requireFinite(x, "layerNorm");
    detail::requireFinite(gamma, "layerNorm");
    detail::requireFinite(beta, "layerNorm");
    if (!(epsilon > 0.0f)) {
        throw std::invalid_argument("layerNorm: epsilon must be positive");
    }
    if (x.rank() < 1) {
        throw std::invalid_argument("layerNorm: needs at least one axis");
    }
    const std::int64_t columns = x.size(-1);
    if (columns == 0) {
        throw std::invalid_argument("layerNorm: last axis has zero extent");
    }
    if (gamma.shape() != Shape{columns}) {
        throw std::invalid_argument("layerNorm: gamma shape " +
                                    detail::shapeTextFor(gamma.shape()) + " is not (" +
                                    std::to_string(columns) + ",)");
    }
    if (beta.shape() != Shape{columns}) {
        throw std::invalid_argument("layerNorm: beta shape " +
                                    detail::shapeTextFor(beta.shape()) + " is not (" +
                                    std::to_string(columns) + ",)");
    }
    const std::int64_t rows = x.numel() / columns;
    const auto width = static_cast<std::size_t>(columns);
    const float* input = x.data();
    const float* gammaValues = gamma.data();
    const float* betaValues = beta.data();
    std::vector<float> values(static_cast<std::size_t>(x.numel()));
    std::vector<float> normalized(static_cast<std::size_t>(x.numel()));
    // Row statistics in double. A row holding -FLT_MAX and FLT_MAX overflows the sum
    // and the sum of squares in float, and the inf that appears then makes
    // y = (x - mean) * inverse an inf * 0 = NaN. Double covers the whole float range
    // with room to square it, so mean, variance and 1/sqrt(var + epsilon) are finite
    // for every finite row; epsilon > 0 keeps the root strictly positive. |xhat| is
    // bounded by sqrt(N) and the inverse by 1/sqrt(epsilon), so the output and the
    // backward stay finite as well.
    for (std::int64_t row = 0; row < rows; ++row) {
        const auto offset = static_cast<std::size_t>(row * columns);
        const float* source = input + offset;
        float* destination = values.data() + offset;
        float* unitValues = normalized.data() + offset;
        double total = 0.0;
        for (std::size_t column = 0; column < width; ++column) {
            total += static_cast<double>(source[column]);
        }
        const double mean = total / static_cast<double>(columns);
        double squared = 0.0;
        for (std::size_t column = 0; column < width; ++column) {
            const double delta = static_cast<double>(source[column]) - mean;
            squared += delta * delta;
        }
        const double variance = squared / static_cast<double>(columns);
        const double inverse = 1.0 / std::sqrt(variance + static_cast<double>(epsilon));
        for (std::size_t column = 0; column < width; ++column) {
            const double scaled = (static_cast<double>(source[column]) - mean) * inverse;
            unitValues[column] = static_cast<float>(scaled);
            destination[column] = static_cast<float>(
                static_cast<double>(gammaValues[column]) * scaled +
                static_cast<double>(betaValues[column]));
        }
    }
    return Tensor(detail::makeNode(
        x.shape(), std::move(values), {x, gamma, beta},
        [x, gamma, beta, rows, columns, epsilon, width,
         normalized = std::move(normalized)](const std::vector<float>& gradOut) {
            const bool needInput = x.requiresGrad();
            const bool needGamma = gamma.requiresGrad();
            const bool needBeta = beta.requiresGrad();
            if (!needInput && !needGamma && !needBeta) {
                return;
            }
            const float* source = x.data();
            const float* gammaValues = gamma.data();
            std::vector<float> gammaGrad(needGamma ? width : 0, 0.0f);
            std::vector<float> betaGrad(needBeta ? width : 0, 0.0f);
            // d/dx is only touched when the input needs a gradient, so an unused
            // vector stays empty instead of being a dangling reference.
            std::vector<float>* inputGrad =
                needInput ? &detail::mutableGrad(*x.node()) : nullptr;
            for (std::int64_t row = 0; row < rows; ++row) {
                const auto offset = static_cast<std::size_t>(row * columns);
                const float* unit = normalized.data() + offset;
                const float* gradRow = gradOut.data() + offset;
                // dhat = dy * gamma is what the row statistics gather; using dy there
                // is the classic layer-norm backward mistake.
                double gradMean = 0.0;
                double gradUnitDot = 0.0;
                for (std::size_t column = 0; column < width; ++column) {
                    const double gradUnit = static_cast<double>(gradRow[column]) *
                                            static_cast<double>(gammaValues[column]);
                    gradMean += gradUnit;
                    gradUnitDot += gradUnit * static_cast<double>(unit[column]);
                }
                const double gradUnitMean = gradMean / static_cast<double>(columns);
                const double gradUnitDotMean = gradUnitDot / static_cast<double>(columns);
                // The same statistics as the forward, in the same precision.
                double total = 0.0;
                for (std::size_t column = 0; column < width; ++column) {
                    total += static_cast<double>(source[offset + column]);
                }
                const double mean = total / static_cast<double>(columns);
                double squared = 0.0;
                for (std::size_t column = 0; column < width; ++column) {
                    const double delta = static_cast<double>(source[offset + column]) - mean;
                    squared += delta * delta;
                }
                const double variance = squared / static_cast<double>(columns);
                const double inverse = 1.0 / std::sqrt(variance + static_cast<double>(epsilon));
                for (std::size_t column = 0; column < width; ++column) {
                    if (needGamma) {
                        gammaGrad[column] += gradRow[column] * unit[column];
                    }
                    if (needBeta) {
                        betaGrad[column] += gradRow[column];
                    }
                    if (inputGrad != nullptr) {
                        // dx = inverse * (dhat - mean(dhat) - xhat * mean(dhat * xhat)).
                        const double gradUnit = static_cast<double>(gradRow[column]) *
                                                static_cast<double>(gammaValues[column]);
                        (*inputGrad)[offset + column] += static_cast<float>(
                            inverse * (gradUnit - gradUnitMean -
                                       static_cast<double>(unit[column]) * gradUnitDotMean));
                    }
                }
            }
            if (needGamma) {
                detail::accumulate(*gamma.node(), gammaGrad.data(), gammaGrad.size());
            }
            if (needBeta) {
                detail::accumulate(*beta.node(), betaGrad.data(), betaGrad.size());
            }
        }));
}

Tensor layerNorm(const Tensor& x, const Tensor& gamma, float epsilon)
{
    if (x.rank() < 1) {
        throw std::invalid_argument("layerNorm: needs at least one axis");
    }
    return layerNorm(x, gamma, Tensor::zeros({x.size(-1)}), epsilon);
}

Tensor layerNorm(const Tensor& x, float epsilon)
{
    if (x.rank() < 1) {
        throw std::invalid_argument("layerNorm: needs at least one axis");
    }
    const std::int64_t columns = x.size(-1);
    return layerNorm(x, Tensor::full({columns}, 1.0f), Tensor::zeros({columns}), epsilon);
}

Tensor reshape(const Tensor& x, const Shape& shape)
{
    detail::requireFinite(x, "reshape");
    detail::validateShape(shape);
    if (detail::numelOf(shape) != x.numel()) {
        throw std::invalid_argument("reshape: " + std::to_string(x.numel()) +
                                    " elements cannot fill shape " +
                                    detail::shapeTextFor(shape));
    }
    const auto count = static_cast<std::size_t>(x.numel());
    std::vector<float> values(x.data(), x.data() + count);
    return Tensor(detail::makeNode(shape, std::move(values), {x},
                                   [x, count](const std::vector<float>& gradOut) {
                                       if (x.requiresGrad()) {
                                           detail::accumulate(*x.node(), gradOut.data(), count);
                                       }
                                   }));
}

Tensor flatten(const Tensor& x)
{
    return reshape(x, {x.numel()});
}

Tensor transpose(const Tensor& x, std::int64_t axis0, std::int64_t axis1)
{
    detail::requireFinite(x, "transpose");
    const std::int64_t rank = x.rank();
    if (axis0 < 0) {
        axis0 += rank;
    }
    if (axis1 < 0) {
        axis1 += rank;
    }
    if (axis0 < 0 || axis0 >= rank || axis1 < 0 || axis1 >= rank) {
        throw std::out_of_range("transpose: axes out of range for shape " +
                                detail::shapeTextFor(x.shape()));
    }
    if (axis0 == axis1) {
        return reshape(x, x.shape());
    }
    const Shape& inShape = x.shape();
    Shape outShape = inShape;
    std::swap(outShape[static_cast<std::size_t>(axis0)],
              outShape[static_cast<std::size_t>(axis1)]);
    const Shape outStrides = detail::stridesOf(outShape);
    // Input axis d lands on output axis d' (the swapped pair), so the output offset
    // per input step is the output stride of that axis.
    Shape mapped(static_cast<std::size_t>(rank), 0);
    for (std::int64_t axis = 0; axis < rank; ++axis) {
        std::int64_t target = axis;
        if (axis == axis0) {
            target = axis1;
        } else if (axis == axis1) {
            target = axis0;
        }
        mapped[static_cast<std::size_t>(axis)] = outStrides[static_cast<std::size_t>(target)];
    }
    const auto count = static_cast<std::size_t>(x.numel());
    std::vector<float> values(count);
    const float* input = x.data();
    {
        StrideCursor cursor(inShape, mapped);
        for (std::size_t index = 0; index < count; ++index) {
            values[static_cast<std::size_t>(cursor.offset())] = input[index];
            cursor.advance();
        }
    }
    return Tensor(detail::makeNode(
        outShape, std::move(values), {x},
        [x, inShape, mapped](const std::vector<float>& gradOut) {
            if (!x.requiresGrad()) {
                return;
            }
            std::vector<float>& target = detail::mutableGrad(*x.node());
            StrideCursor cursor(inShape, mapped);
            for (std::size_t index = 0; index < target.size(); ++index) {
                target[index] += gradOut[static_cast<std::size_t>(cursor.offset())];
                cursor.advance();
            }
        }));
}

Tensor slice(const Tensor& x, std::int64_t axis, std::int64_t start, std::int64_t length)
{
    detail::requireFinite(x, "slice");
    const std::int64_t rank = x.rank();
    std::int64_t positive = axis < 0 ? axis + rank : axis;
    if (positive < 0 || positive >= rank) {
        throw std::out_of_range("slice: axis " + std::to_string(axis) +
                                " out of range for shape " + detail::shapeTextFor(x.shape()));
    }
    const std::int64_t extent = x.shape()[static_cast<std::size_t>(positive)];
    if (start < 0 || length < 0 || start + length > extent) {
        throw std::out_of_range("slice: [" + std::to_string(start) + ", " +
                                    std::to_string(start + length) + ") on axis " +
                                    std::to_string(positive) + " of extent " +
                                    std::to_string(extent));
    }
    const Shape& inShape = x.shape();
    const Shape inStrides = x.strides();
    Shape outShape = inShape;
    outShape[static_cast<std::size_t>(positive)] = length;
    // The output is the same row-major box, so walking the output shape with the
    // input strides visits the source window in order.
    Shape mapped(inShape.size(), 0);
    for (std::int64_t d = 0; d < rank; ++d) {
        mapped[static_cast<std::size_t>(d)] = inStrides[static_cast<std::size_t>(d)];
    }
    const std::int64_t shift = start * inStrides[static_cast<std::size_t>(positive)];
    const auto count = static_cast<std::size_t>(detail::numelOf(outShape));
    std::vector<float> values(count);
    const float* input = x.data();
    {
        StrideCursor cursor(outShape, mapped);
        for (std::size_t index = 0; index < count; ++index) {
            values[index] = input[static_cast<std::size_t>(cursor.offset() + shift)];
            cursor.advance();
        }
    }
    return Tensor(detail::makeNode(
        outShape, std::move(values), {x},
        [x, outShape, mapped, shift](const std::vector<float>& gradOut) {
            if (!x.requiresGrad()) {
                return;
            }
            std::vector<float>& target = detail::mutableGrad(*x.node());
            StrideCursor cursor(outShape, mapped);
            for (std::size_t index = 0; index < gradOut.size(); ++index) {
                target[static_cast<std::size_t>(cursor.offset() + shift)] += gradOut[index];
                cursor.advance();
            }
        }));
}

} // namespace arcmesh::nn
