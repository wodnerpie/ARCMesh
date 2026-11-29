#pragma once

// T030 optimizers: AdamW and plain SGD.
//
// The forms are the ones the training contract in
// Docs/04_learning/native_training.md specifies, written out here so that a test
// can compare them against a hand computation and so that a checkpoint written
// later can state exactly which arithmetic produced it.
//
// AdamW, step count t (1-based, counting successful updates only):
//   m_t = beta1 * m_{t-1} + (1 - beta1) * g
//   v_t = beta2 * v_{t-1} + (1 - beta2) * g * g
//   m_hat = m_t / (1 - beta1^t),  v_hat = v_t / (1 - beta2^t)
//   w   <- (1 - learningRate * weightDecay) * w          (decoupled, applied first)
//   w   <- w - learningRate * m_hat / (sqrt(v_hat) + epsilon)
// Epsilon is *outside* the sqrt, as in the contract and as in PyTorch's AdamW. The
// decay is applied to the weight itself, not added to the gradient, which is the
// point of decoupling: a parameter with a large gradient is not shrunk
// proportionally to that gradient.
//
// SGD with momentum, step count t:
//   g' = g + weightDecay * w        (coupled L2: the decay term enters the gradient)
//   b_t = momentum * b_{t-1} + g'
//   w <- w - learningRate * b_t
// With momentum 0 this is plain w <- w - learningRate * g'. The coupled form is
// kept because it is what the classical baseline (T013/T015 patchmatch refinement)
// compares against; the two decay conventions are stated per optimizer rather than
// hidden behind one flag.
//
// Moment state is FP32, which is what the contract keeps for master weights,
// moments and reductions. State is keyed by the parameter's graph node, so the
// parameter list may be reordered between steps; a parameter that has no gradient
// on a step is skipped entirely (no decay, no moment update), so a frozen branch
// does not silently decay.
//
// A non-finite parameter or gradient throws std::runtime_error before any weight is
// touched and does not advance the step counter. That is the "skip_update" branch
// of the training loop: the caller sees the failure instead of a silently clamped
// weight.

#include "nn/tensor.h"

#include <cstdint>
#include <vector>

namespace arcmesh::nn {

struct AdamWOptions {
    float learningRate = 1e-3f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float epsilon = 1e-8f;   // added outside the square root
    float weightDecay = 1e-2f; // decoupled, multiplies the weight each step
};

class AdamW {
public:
    explicit AdamW(const AdamWOptions& options = {});

    // Adds the update to every parameter that has a gradient. Parameters that need
    // no gradient or have none are skipped.
    void step(const std::vector<Tensor*>& parameters);

    [[nodiscard]] std::uint64_t steps() const { return steps_; }
    [[nodiscard]] const AdamWOptions& options() const { return options_; }

private:
    struct Slot {
        const detail::Node* key = nullptr;
        std::vector<float> firstMoment;
        std::vector<float> secondMoment;
    };

    AdamWOptions options_;
    std::vector<Slot> slots_;
    std::uint64_t steps_ = 0;
};

struct SgdOptions {
    float learningRate = 1e-2f;
    float momentum = 0.0f;
    float weightDecay = 0.0f; // coupled L2, added to the gradient
};

class Sgd {
public:
    explicit Sgd(const SgdOptions& options = {});

    void step(const std::vector<Tensor*>& parameters);

    [[nodiscard]] std::uint64_t steps() const { return steps_; }
    [[nodiscard]] const SgdOptions& options() const { return options_; }

private:
    struct Slot {
        const detail::Node* key = nullptr;
        std::vector<float> velocity;
    };

    SgdOptions options_;
    std::vector<Slot> slots_;
    std::uint64_t steps_ = 0;
};

} // namespace arcmesh::nn
