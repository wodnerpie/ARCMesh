#pragma once

// T030 forward ops and their backward closures.
//
// Every op here is a pure function of its inputs' contiguous float32 blocks and
// shapes, and writes one contiguous result block: no op owns state, no op takes a
// pointer to a buffer it does not own, and the backward closure of an op uses only
// saved values plus the same shape arithmetic. That is the property T035 needs:
// replacing a loop body with a SYCL kernel does not change which buffers are read
// or written.
//
// Broadcasting: the elementwise ops follow the usual right-aligned rule (an axis
// of extent 1 stretches, a missing leading axis is 1, otherwise the shapes must be
// equal) and the backward closure reduces the gradient back over the stretched
// axes. Broadcasting is exercised by tests, including the gradient reduction.
//
// Axes accept a negative index counted from the last axis. Reductions take an axis
// list; an empty list means every axis, as in a full sum. Duplicate axes are
// rejected (one axis reduced twice has no meaning here) rather than silently
// deduplicated.
//
// matmul takes 2-D operands or a batched stack whose leading axes are *equal* on
// both sides - no batch broadcasting. T031/T032 hold one weight matrix and a batch
// of activations, which is a 2-D x 2-D product per sample or an explicit reshape;
// silently broadcasting a batch axis would hide the shape mistake that a training
// run cannot afford.

#include "nn/tensor.h"

#include <cstdint>
#include <vector>

namespace arcmesh::nn {

// ---- elementwise (tensor-tensor with broadcasting, and scalar forms) ----
[[nodiscard]] Tensor add(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor sub(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor mul(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor div(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor add(const Tensor& a, float b);
[[nodiscard]] Tensor sub(const Tensor& a, float b);
[[nodiscard]] Tensor mul(const Tensor& a, float b);
[[nodiscard]] Tensor div(const Tensor& a, float b);
[[nodiscard]] Tensor neg(const Tensor& x);

// ---- unary ----
[[nodiscard]] Tensor relu(const Tensor& x); // derivative 0 at exactly 0
[[nodiscard]] Tensor sigmoid(const Tensor& x);
[[nodiscard]] Tensor tanh(const Tensor& x);
[[nodiscard]] Tensor exp(const Tensor& x);
[[nodiscard]] Tensor log(const Tensor& x);

// ---- dense product ----
// (..., M, K) x (..., K, N) -> (..., M, N); leading axes must be equal.
[[nodiscard]] Tensor matmul(const Tensor& a, const Tensor& b);

// ---- reductions ----
// Full reduction to a rank-0 tensor.
[[nodiscard]] Tensor sum(const Tensor& x);
[[nodiscard]] Tensor mean(const Tensor& x);
[[nodiscard]] Tensor sum(const Tensor& x, std::int64_t axis, bool keepDim = false);
[[nodiscard]] Tensor mean(const Tensor& x, std::int64_t axis, bool keepDim = false);
[[nodiscard]] Tensor sum(const Tensor& x, const std::vector<std::int64_t>& axes,
                         bool keepDim = false);
[[nodiscard]] Tensor mean(const Tensor& x, const std::vector<std::int64_t>& axes,
                          bool keepDim = false);

// ---- normalisation ----
// Numerically stable over `axis`: the maximum is subtracted before exp, so a
// logit of 1000 does not produce inf / inf.
[[nodiscard]] Tensor softmax(const Tensor& x, std::int64_t axis);
// log(softmax(x)) computed as x - max - log(sum exp(x - max)); the form that stays
// finite when softmax(x) underflows.
[[nodiscard]] Tensor logSoftmax(const Tensor& x, std::int64_t axis);
// Over the last axis, biased variance (divide by N), epsilon inside the sqrt:
// y = gamma * (x - mean) / sqrt(var + epsilon) + beta.
[[nodiscard]] Tensor layerNorm(const Tensor& x, const Tensor& gamma, const Tensor& beta,
                               float epsilon = 1e-5f);
[[nodiscard]] Tensor layerNorm(const Tensor& x, const Tensor& gamma, float epsilon = 1e-5f);
[[nodiscard]] Tensor layerNorm(const Tensor& x, float epsilon = 1e-5f);

// ---- views (copies, with the inverse scatter as their gradient) ----
[[nodiscard]] Tensor reshape(const Tensor& x, const Shape& shape);
[[nodiscard]] Tensor flatten(const Tensor& x);
[[nodiscard]] Tensor transpose(const Tensor& x, std::int64_t axis0, std::int64_t axis1);
// `length` elements of `axis` starting at `start`, keeping every other axis.
[[nodiscard]] Tensor slice(const Tensor& x, std::int64_t axis, std::int64_t start,
                           std::int64_t length);

// ---- arithmetic operators (same contracts as the named functions) ----
[[nodiscard]] inline Tensor operator+(const Tensor& a, const Tensor& b) { return add(a, b); }
[[nodiscard]] inline Tensor operator-(const Tensor& a, const Tensor& b) { return sub(a, b); }
[[nodiscard]] inline Tensor operator*(const Tensor& a, const Tensor& b) { return mul(a, b); }
[[nodiscard]] inline Tensor operator/(const Tensor& a, const Tensor& b) { return div(a, b); }
[[nodiscard]] inline Tensor operator-(const Tensor& x) { return neg(x); }
[[nodiscard]] inline Tensor operator+(const Tensor& a, float b) { return add(a, b); }
[[nodiscard]] inline Tensor operator-(const Tensor& a, float b) { return sub(a, b); }
[[nodiscard]] inline Tensor operator*(const Tensor& a, float b) { return mul(a, b); }
[[nodiscard]] inline Tensor operator/(const Tensor& a, float b) { return div(a, b); }
// The scalar side of `1 - x` is a rank-0 constant, so it broadcasts.
[[nodiscard]] inline Tensor operator+(float a, const Tensor& b)
{
    return add(Tensor::scalar(a), b);
}
[[nodiscard]] inline Tensor operator-(float a, const Tensor& b)
{
    return sub(Tensor::scalar(a), b);
}
[[nodiscard]] inline Tensor operator*(float a, const Tensor& b)
{
    return mul(Tensor::scalar(a), b);
}
[[nodiscard]] inline Tensor operator/(float a, const Tensor& b)
{
    return div(Tensor::scalar(a), b);
}

} // namespace arcmesh::nn
