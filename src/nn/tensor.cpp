#include "nn/tensor.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace arcmesh::nn {
namespace detail {
std::string shapeTextFor(const Shape& shape)
{
    std::string text = "(";
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        if (axis != 0) {
            text += ", ";
        }
        text += std::to_string(shape[axis]);
    }
    if (!shape.empty()) {
        text += ", ";
    }
    text += ")";
    return text;
}

std::int64_t Node::numel() const
{
    return numelOf(shape);
}

std::int64_t numelOf(const Shape& shape)
{
    std::int64_t count = 1;
    for (const std::int64_t extent : shape) {
        count *= extent;
    }
    return count;
}

Shape stridesOf(const Shape& shape)
{
    Shape strides(shape.size(), 1);
    for (std::size_t axis = shape.size(); axis-- > 1;) {
        strides[axis - 1] = strides[axis] * shape[axis];
    }
    return strides;
}

void validateShape(const Shape& shape)
{
    for (const std::int64_t extent : shape) {
        if (extent < 0) {
            throw std::invalid_argument("tensor shape has a negative axis " + detail::shapeTextFor(shape));
        }
    }
}

std::vector<float>& mutableGrad(Node& node)
{
    const auto count = static_cast<std::size_t>(node.numel());
    if (node.grad.size() != count) {
        node.grad.assign(count, 0.0f);
    }
    return node.grad;
}

void accumulate(Node& node, const float* values, std::size_t count)
{
    if (count != static_cast<std::size_t>(node.numel())) {
        throw std::logic_error("gradient accumulate: element count " + std::to_string(count) +
                               " does not match shape " + detail::shapeTextFor(node.shape));
    }
    std::vector<float>& target = mutableGrad(node);
    for (std::size_t index = 0; index < count; ++index) {
        target[index] += values[index];
    }
}

NodePtr makeLeaf(const Shape& shape, bool requiresGrad)
{
    validateShape(shape);
    auto node = std::make_shared<Node>();
    node->shape = shape;
    node->strides = stridesOf(shape);
    node->data.assign(static_cast<std::size_t>(node->numel()), 0.0f);
    node->requiresGrad = requiresGrad;
    node->isLeaf = true;
    return node;
}

NodePtr makeNode(const Shape& shape, std::vector<float> data, std::vector<Tensor> inputs,
                 std::function<void(const std::vector<float>&)> backward)
{
    validateShape(shape);
    auto node = std::make_shared<Node>();
    node->shape = shape;
    node->strides = stridesOf(shape);
    node->data = std::move(data);
    if (node->data.size() != static_cast<std::size_t>(numelOf(shape))) {
        throw std::logic_error("tensor result for shape " + detail::shapeTextFor(shape) +
                               " holds " + std::to_string(node->data.size()) + " elements");
    }
    node->isLeaf = false;
    for (const Tensor& input : inputs) {
        if (!input.valid()) {
            throw std::invalid_argument("tensor op received an undefined input");
        }
        if (input.requiresGrad()) {
            node->requiresGrad = true;
        }
        node->inputs.push_back(input.node());
    }
    if (node->requiresGrad) {
        node->backward = std::move(backward);
    }
    return node;
}

void requireFinite(const Tensor& value, const char* op)
{
    const float* elements = value.data();
    const auto count = static_cast<std::size_t>(value.numel());
    for (std::size_t index = 0; index < count; ++index) {
        if (!std::isfinite(elements[index])) {
            throw std::domain_error(std::string(op) + ": non-finite input at element " +
                                    std::to_string(index) + " of shape " +
                                    shapeTextFor(value.shape()));
        }
    }
}

} // namespace detail

Tensor::Tensor(detail::NodePtr node) : node_(std::move(node)) {}

Tensor Tensor::zeros(const Shape& shape, bool requiresGrad)
{
    return Tensor(detail::makeLeaf(shape, requiresGrad));
}

Tensor Tensor::full(const Shape& shape, float value, bool requiresGrad)
{
    detail::NodePtr node = detail::makeLeaf(shape, requiresGrad);
    node->data.assign(node->data.size(), value);
    return Tensor(std::move(node));
}

Tensor Tensor::fromData(const Shape& shape, std::vector<float> values, bool requiresGrad)
{
    detail::validateShape(shape);
    if (values.size() != static_cast<std::size_t>(detail::numelOf(shape))) {
        throw std::invalid_argument("Tensor::fromData: " + std::to_string(values.size()) +
                                    " values for shape " + detail::shapeTextFor(shape));
    }
    detail::NodePtr node = detail::makeLeaf(shape, requiresGrad);
    node->data = std::move(values);
    return Tensor(std::move(node));
}

Tensor Tensor::arange(std::int64_t count, float start, float step)
{
    if (count < 0) {
        throw std::invalid_argument("Tensor::arange: negative count");
    }
    Tensor tensor = zeros({count});
    for (std::int64_t index = 0; index < count; ++index) {
        tensor.node_->data[static_cast<std::size_t>(index)] =
            start + step * static_cast<float>(index);
    }
    return tensor;
}

Tensor Tensor::scalar(float value, bool requiresGrad)
{
    return full({}, value, requiresGrad);
}

detail::Node& Tensor::requireNode(const char* what) const
{
    if (node_ == nullptr) {
        throw std::logic_error(std::string("undefined tensor used by ") + what);
    }
    return *node_;
}

const Shape& Tensor::shape() const
{
    return requireNode("shape()").shape;
}

const Shape& Tensor::strides() const
{
    return requireNode("strides()").strides;
}

std::int64_t Tensor::rank() const
{
    return static_cast<std::int64_t>(requireNode("rank()").shape.size());
}

std::int64_t Tensor::size(std::int64_t axis) const
{
    const Shape& extents = shape();
    if (axis < 0) {
        axis += static_cast<std::int64_t>(extents.size());
    }
    if (axis < 0 || axis >= static_cast<std::int64_t>(extents.size())) {
        throw std::out_of_range("tensor axis " + std::to_string(axis) + " out of range for shape " +
                                detail::shapeTextFor(extents));
    }
    return extents[static_cast<std::size_t>(axis)];
}

std::int64_t Tensor::numel() const
{
    return requireNode("numel()").numel();
}

const float* Tensor::data() const
{
    return requireNode("data()").data.data();
}

float* Tensor::data()
{
    detail::Node& node = requireLeaf("data()");
    return node.data.data();
}

detail::Node& Tensor::requireLeaf(const char* what) const
{
    detail::Node& node = requireNode(what);
    if (!node.isLeaf) {
        throw std::logic_error(std::string(what) +
                               ": only a leaf may be written, and this node is the result of an "
                               "op whose backward closure saved its values");
    }
    return node;
}

float& Tensor::atMutableLinear(std::int64_t index)
{
    detail::Node& node = requireLeaf("atMutableLinear()");
    if (index < 0 || index >= node.numel()) {
        throw std::out_of_range("atMutableLinear(): element " + std::to_string(index) +
                                " out of range for shape " + detail::shapeTextFor(node.shape));
    }
    return node.data[static_cast<std::size_t>(index)];
}

const float& Tensor::atLinear(std::int64_t index) const
{
    const detail::Node& node = requireNode("atLinear()");
    if (index < 0 || index >= node.numel()) {
        throw std::out_of_range("atLinear(): element " + std::to_string(index) +
                                " out of range for shape " + detail::shapeTextFor(node.shape));
    }
    return node.data[static_cast<std::size_t>(index)];
}

std::int64_t Tensor::offsetOf(std::initializer_list<std::int64_t> index) const
{
    const detail::Node& node = requireNode("at()");
    if (index.size() != node.shape.size()) {
        throw std::out_of_range("at(): " + std::to_string(index.size()) + " indices for shape " +
                                detail::shapeTextFor(node.shape));
    }
    std::int64_t offset = 0;
    std::size_t axis = 0;
    for (const std::int64_t position : index) {
        const std::int64_t extent = node.shape[axis];
        if (position < 0 || position >= extent) {
            throw std::out_of_range("at(): index " + std::to_string(position) + " on axis " +
                                    std::to_string(axis) + " out of range for shape " +
                                    detail::shapeTextFor(node.shape));
        }
        offset += position * node.strides[axis];
        ++axis;
    }
    return offset;
}

const float& Tensor::at(std::initializer_list<std::int64_t> index) const
{
    return atLinear(offsetOf(index));
}

float& Tensor::atMutable(std::initializer_list<std::int64_t> index)
{
    return atMutableLinear(offsetOf(index));
}

float Tensor::item() const
{
    const detail::Node& node = requireNode("item()");
    if (node.numel() != 1) {
        throw std::invalid_argument("item(): tensor has " + std::to_string(node.numel()) +
                                    " elements, shape " + detail::shapeTextFor(node.shape));
    }
    return node.data[0];
}

bool Tensor::requiresGrad() const
{
    return requireNode("requiresGrad()").requiresGrad;
}

void Tensor::setRequiresGrad(bool requiresGrad)
{
    requireNode("setRequiresGrad()").requiresGrad = requiresGrad;
}

bool Tensor::hasGrad() const
{
    return !requireNode("hasGrad()").grad.empty();
}

const std::vector<float>& Tensor::grad() const
{
    const detail::Node& node = requireNode("grad()");
    if (node.grad.empty()) {
        throw std::logic_error("grad(): no gradient accumulated for shape " +
                               detail::shapeTextFor(node.shape) +
                               " (requiresGrad is " + (node.requiresGrad ? "true" : "false") + ")");
    }
    return node.grad;
}

void Tensor::zeroGrad()
{
    requireNode("zeroGrad()").grad.clear();
}

void Tensor::accumulateGrad(const std::vector<float>& values)
{
    detail::Node& node = requireNode("accumulateGrad()");
    if (values.size() != static_cast<std::size_t>(node.numel())) {
        throw std::invalid_argument("accumulateGrad(): " + std::to_string(values.size()) +
                                    " values for shape " + detail::shapeTextFor(node.shape));
    }
    detail::accumulate(node, values.data(), values.size());
}

void Tensor::backward()
{
    detail::Node& output = requireNode("backward()");
    if (output.numel() != 1) {
        throw std::invalid_argument("backward(): output must have one element, shape " +
                                    detail::shapeTextFor(output.shape));
    }
    if (!output.requiresGrad) {
        return;
    }
    output.grad = {1.0f};

    // Iterative post-order over the requiringGrad subgraph. A node that does not
    // require a gradient cannot have an input that does, so the prune is exact.
    std::vector<detail::Node*> postorder;
    std::vector<std::pair<detail::Node*, std::size_t>> stack;
    std::unordered_set<detail::Node*> seen;
    stack.emplace_back(&output, 0);
    seen.insert(&output);
    while (!stack.empty()) {
        detail::Node* current = stack.back().first;
        const std::size_t next = stack.back().second;
        if (next < current->inputs.size()) {
            ++stack.back().second;
            detail::Node* input = current->inputs[next].get();
            if (input->requiresGrad && seen.insert(input).second) {
                stack.emplace_back(input, 0);
            }
        } else {
            postorder.push_back(current);
            stack.pop_back();
        }
    }

    // Reverse post-order: a node runs only after every consumer has contributed,
    // so a tensor used twice in one expression is complete when its closure runs.
    for (auto node = postorder.rbegin(); node != postorder.rend(); ++node) {
        detail::Node& current = **node;
        if (current.grad.empty() || !current.backward) {
            continue;
        }
        current.backward(current.grad);
    }
}

Tensor Tensor::detach() const
{
    const detail::Node& node = requireNode("detach()");
    detail::NodePtr copy = detail::makeLeaf(node.shape, false);
    copy->data = node.data;
    return Tensor(std::move(copy));
}

void zeroGrad(const std::vector<Tensor*>& parameters)
{
    for (Tensor* parameter : parameters) {
        parameter->zeroGrad();
    }
}

} // namespace arcmesh::nn
