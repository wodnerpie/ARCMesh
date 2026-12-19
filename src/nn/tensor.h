#pragma once

// T030 native tensor and explicit reverse-mode autograd.
//
// The project forbids imported pretrained weights and any Python ML runtime, so
// the matcher (T031), the stereo network (T032) and the neural field (T033/T034)
// are trained by code in this repository, on this machine. This is the value type
// they are written against, and the reason its contracts are spelled out here
// rather than discovered later.
//
// Layout. A tensor is one dense, contiguous, row-major (C order) float32 block
// plus a shape. Strides are therefore a pure function of the shape (the outermost
// axis has the largest stride); they are stored so index arithmetic does not
// recompute them, and are exposed for callers that write their own loop. There
// are no strided views: transpose, slice and reshape produce a new contiguous
// block and their backward closure scatters in the opposite direction. That is a
// decision, not a shortcut: every kernel then takes (const float*, Shape) and
// writes a contiguous (float*, Shape), which is exactly what a SYCL kernel wants
// in the T036 device runtime. A strided input would have to be materialised before any device
// pass anyway, and supporting strides in every op is where a tensor library
// spends most of its complexity.
//
// Element type is float32 only. The training contract in
// Docs/04_learning/native_training.md keeps FP32 master weights, gradients,
// optimizer moments and reductions, including with mixed-precision activations,
// so a second dtype is not needed for T030. Half or bfloat16 storage, if the T036
// device runtime wants it, is a storage variant behind the same shape contract - not a template
// parameter threaded through every kernel.
//
// Graph. Each op allocates exactly one result node. A node records its input
// nodes and a backward closure that reads the node's own accumulated gradient and
// *adds* into its inputs' gradients. backward() walks a topological order of the
// nodes reachable from the output, so a tensor used twice in one expression is
// visited once and receives the sum of both contributions - the case a naive
// per-op implementation gets wrong. Gradients are allocated on first accumulation
// (so an inference-only graph costs nothing), accumulate rather than overwrite,
// and zeroGrad exists both per tensor and over a parameter list.
//
// Copying a Tensor copies a handle: storage and graph are shared, as in PyTorch.
// detach() copies the values into a fresh leaf. Only a leaf may be written
// through data()/atMutable()/atMutableLinear(); writing the result of an op would
// corrupt the values its backward closure saved, so it throws instead.
//
// Numerical policy. Every op validates that its inputs are finite and throws
// std::domain_error naming the op on NaN/Inf, so a NaN is caught where it entered
// the graph rather than at the optimizer step. That is one extra FP32 scan per
// operand per op: cheap next to the arithmetic here, and the place where a
// skipped update must be visible (see optim.h).
//
// A finite input must not become inf or NaN inside an op, because one inf poisons
// every reduction behind it and a fast-math build may reassociate the failure into
// something unreproducible. So the ops that can leave the representable range
// saturate or refuse instead of propagating (see ops.h for each one): exp saturates
// at the largest finite float and its derivative with it, softmax/logSoftmax/
// layerNorm/sigmoid/tanh are finite by construction over the whole float range, log
// refuses a non-positive argument, and division refuses an exact zero divisor. A
// *product* of two large finite values can still overflow, and that is caught by the
// optimizer, which refuses to step on a non-finite gradient instead of clamping it.
// Shape errors are std::invalid_argument; index errors are std::out_of_range.
//
// Subnormals are not part of any contract: this project builds the same source in
// Debug and in RelWithDebInfo, and the optimised build flushes denormals (measured:
// sigmoid(-100) is 0x0000001b in Debug and 0x00000000 in RelWithDebInfo). No op's
// correctness, and no test threshold, may depend on which of the two happened.
//
// Deliberately left out of T030: strided views, in-place arithmetic, gather or
// index_select, pooling/resize, bilinear sampling, correlation, transposed
// convolution, mixed precision, graph capture and every device path. T031-T034
// add ops as they need them; the T036 device runtime replaces the loop bodies
// with SYCL kernels behind these same shape contracts, and the host graph stays
// host-only.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace arcmesh::nn {

// Elements per axis, outermost first. Row-major (C order) throughout the module.
using Shape = std::vector<std::int64_t>;

class Tensor;

namespace detail {

struct Node;

using NodePtr = std::shared_ptr<Node>;

// One node of the reverse-mode graph.
struct Node {
    Shape shape;
    Shape strides;
    std::vector<float> data;
    // Own gradient: same shape as the data, allocated on first accumulation.
    std::vector<float> grad;
    bool requiresGrad = false;
    bool isLeaf = true;
    std::vector<NodePtr> inputs;
    // Reads this node's accumulated gradient and adds the matching gradient into
    // each input that requires one. Empty for a leaf and for a node that needs no
    // gradient.
    std::function<void(const std::vector<float>&)> backward;

    [[nodiscard]] std::int64_t numel() const;
};

[[nodiscard]] std::int64_t numelOf(const Shape& shape);
[[nodiscard]] Shape stridesOf(const Shape& shape);
// "(2, 3)" for error messages.
[[nodiscard]] std::string shapeTextFor(const Shape& shape);

// Throws std::invalid_argument when an axis is negative.
void validateShape(const Shape& shape);

// Returns the node's gradient buffer, allocating and zero-filling it on first
// use. The buffer always has the node's element count.
[[nodiscard]] std::vector<float>& mutableGrad(Node& node);

// Adds `count` values into the node's gradient; `count` must equal the node's
// element count.
void accumulate(Node& node, const float* values, std::size_t count);

} // namespace detail

class Tensor {
public:
    Tensor() = default;
    explicit Tensor(detail::NodePtr node);

    // Leaves. requiresGrad marks a trainable parameter: grads are accumulated into
    // leaves and into every intermediate that needs one.
    [[nodiscard]] static Tensor zeros(const Shape& shape, bool requiresGrad = false);
    [[nodiscard]] static Tensor full(const Shape& shape, float value,
                                     bool requiresGrad = false);
    [[nodiscard]] static Tensor fromData(const Shape& shape, std::vector<float> values,
                                         bool requiresGrad = false);
    // 1-D, count elements, start + step * i. Never carries a gradient.
    [[nodiscard]] static Tensor arange(std::int64_t count, float start = 0.0f,
                                       float step = 1.0f);
    // Rank-0 tensor, one element.
    [[nodiscard]] static Tensor scalar(float value, bool requiresGrad = false);

    [[nodiscard]] bool valid() const { return node_ != nullptr; }
    [[nodiscard]] const Shape& shape() const;
    [[nodiscard]] const Shape& strides() const;
    [[nodiscard]] std::int64_t rank() const;
    // Axis length; a negative axis counts from the last axis.
    [[nodiscard]] std::int64_t size(std::int64_t axis) const;
    [[nodiscard]] std::int64_t numel() const;

    // Reading is always allowed, including on the result of an op.
    [[nodiscard]] const float* data() const;
    [[nodiscard]] const float& atLinear(std::int64_t index) const;
    [[nodiscard]] const float& at(std::initializer_list<std::int64_t> index) const;
    // Writing is only allowed on a leaf: an op result's values are exactly what its
    // backward closure saved, and changing them would silently corrupt the gradient.
    // A separate name, so a read never depends on whether the handle is const.
    [[nodiscard]] float* data();
    [[nodiscard]] float& atMutableLinear(std::int64_t index);
    [[nodiscard]] float& atMutable(std::initializer_list<std::int64_t> index);
    // Value of a one-element tensor (rank 0 or any shape with one element).
    [[nodiscard]] float item() const;

    [[nodiscard]] bool requiresGrad() const;
    // Freezing: a leaf keeps whatever gradient it already accumulated.
    void setRequiresGrad(bool requiresGrad);
    [[nodiscard]] bool hasGrad() const;
    [[nodiscard]] const std::vector<float>& grad() const;
    void zeroGrad();
    void accumulateGrad(const std::vector<float>& values);

    // Seeds this node's gradient with 1 and runs the reverse pass. Requires a
    // one-element output (a loss). The seed replaces any previous gradient, so a
    // fresh graph or zeroGrad gives an unambiguous result.
    void backward();

    // Copies the values into a new leaf with no graph connection.
    [[nodiscard]] Tensor detach() const;

    // Internal: the graph node. Op implementations need it; user code should not.
    [[nodiscard]] const detail::NodePtr& node() const { return node_; }

private:
    [[nodiscard]] detail::Node& requireNode(const char* what) const;
    [[nodiscard]] detail::Node& requireLeaf(const char* what) const;
    [[nodiscard]] std::int64_t offsetOf(std::initializer_list<std::int64_t> index) const;

    detail::NodePtr node_;
};

// Leaf and result-node constructors used by the op implementations.
namespace detail {

// requiresGrad of the result is the OR over the inputs; when it is false the
// backward closure is dropped, so an inference graph holds no closures.
[[nodiscard]] NodePtr makeLeaf(const Shape& shape, bool requiresGrad);
[[nodiscard]] NodePtr makeNode(const Shape& shape, std::vector<float> data,
                               std::vector<Tensor> inputs,
                               std::function<void(const std::vector<float>&)> backward);

// Throws std::domain_error("<op>: non-finite input") if any element is not finite.
void requireFinite(const Tensor& value, const char* op);

} // namespace detail

// Zeroes the gradient of every parameter that has one.
void zeroGrad(const std::vector<Tensor*>& parameters);

} // namespace arcmesh::nn
