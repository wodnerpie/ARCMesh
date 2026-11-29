#include "nn/optim.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace arcmesh::nn {
namespace {

void validateLearningRate(float learningRate, const char* op)
{
    if (!(learningRate > 0.0f) || !std::isfinite(learningRate)) {
        throw std::invalid_argument(std::string(op) + ": learning rate must be positive and "
                                                      "finite");
    }
}

// Throws before any weight is modified: a NaN that reached the gradient must abort
// the update, not be clamped into a plausible number.
void requireFiniteState(const Tensor& parameter, const std::vector<float>& gradient,
                        const char* op, const char* what)
{
    const float* values = parameter.data();
    for (std::int64_t index = 0; index < parameter.numel(); ++index) {
        if (!std::isfinite(values[index])) {
            throw std::runtime_error(std::string(op) + ": non-finite parameter at element " +
                                     std::to_string(index) + " (" + what + ")");
        }
    }
    for (std::size_t index = 0; index < gradient.size(); ++index) {
        if (!std::isfinite(gradient[index])) {
            throw std::runtime_error(std::string(op) + ": non-finite gradient at element " +
                                     std::to_string(index) + " (" + what + ")");
        }
    }
}

} // namespace

AdamW::AdamW(const AdamWOptions& options) : options_(options)
{
    validateLearningRate(options_.learningRate, "AdamW");
    if (!(options_.beta1 >= 0.0f && options_.beta1 < 1.0f) ||
        !(options_.beta2 >= 0.0f && options_.beta2 < 1.0f)) {
        throw std::invalid_argument("AdamW: beta1 and beta2 must lie in [0, 1)");
    }
    if (!(options_.epsilon > 0.0f) || !(options_.weightDecay >= 0.0f)) {
        throw std::invalid_argument("AdamW: epsilon must be positive and weight decay "
                                    "non-negative");
    }
}

void AdamW::step(const std::vector<Tensor*>& parameters)
{
    // Validate the whole list before touching any parameter, so a failure leaves the
    // step atomic: either every listed parameter is updated or none is.
    for (const Tensor* parameter : parameters) {
        if (parameter == nullptr) {
            throw std::invalid_argument("AdamW: null parameter");
        }
        if (parameter->requiresGrad() && parameter->hasGrad()) {
            requireFiniteState(*parameter, parameter->grad(), "AdamW", "step validation");
        }
    }
    // One step advances the counter once for the whole list: the bias correction is
    // a property of the update, not of the parameter.
    const auto stepIndex = steps_ + 1;
    const float beta1 = options_.beta1;
    const float beta2 = options_.beta2;
    const auto bias1 = 1.0f - std::pow(beta1, static_cast<float>(stepIndex));
    const auto bias2 = 1.0f - std::pow(beta2, static_cast<float>(stepIndex));
    bool updated = false;
    for (Tensor* parameter : parameters) {
        if (!parameter->requiresGrad() || !parameter->hasGrad()) {
            continue;
        }
        const detail::Node* key = parameter->node().get();
        Slot* slot = nullptr;
        for (Slot& candidate : slots_) {
            if (candidate.key == key) {
                slot = &candidate;
                break;
            }
        }
        if (slot == nullptr) {
            Slot fresh;
            fresh.key = key;
            fresh.firstMoment.assign(static_cast<std::size_t>(parameter->numel()), 0.0f);
            fresh.secondMoment.assign(static_cast<std::size_t>(parameter->numel()), 0.0f);
            slots_.push_back(std::move(fresh));
            slot = &slots_.back();
        }
        const float* gradient = parameter->grad().data();
        float* weight = parameter->data();
        const auto count = static_cast<std::size_t>(parameter->numel());
        for (std::size_t index = 0; index < count; ++index) {
            const float g = gradient[index];
            slot->firstMoment[index] = beta1 * slot->firstMoment[index] + (1.0f - beta1) * g;
            slot->secondMoment[index] =
                beta2 * slot->secondMoment[index] + (1.0f - beta2) * g * g;
        }
        for (std::size_t index = 0; index < count; ++index) {
            // Same arithmetic order as the header: decay, then bias-corrected update.
            const float firstHat = slot->firstMoment[index] / bias1;
            const float secondHat = slot->secondMoment[index] / bias2;
            float value = weight[index];
            value *= 1.0f - options_.learningRate * options_.weightDecay;
            value -= options_.learningRate * firstHat / (std::sqrt(secondHat) + options_.epsilon);
            weight[index] = value;
        }
        updated = true;
    }
    if (updated) {
        steps_ = stepIndex;
    }
}

Sgd::Sgd(const SgdOptions& options) : options_(options)
{
    validateLearningRate(options_.learningRate, "Sgd");
    if (!(options_.momentum >= 0.0f && options_.momentum < 1.0f)) {
        throw std::invalid_argument("Sgd: momentum must lie in [0, 1)");
    }
    if (!(options_.weightDecay >= 0.0f)) {
        throw std::invalid_argument("Sgd: weight decay must be non-negative");
    }
}

void Sgd::step(const std::vector<Tensor*>& parameters)
{
    for (const Tensor* parameter : parameters) {
        if (parameter == nullptr) {
            throw std::invalid_argument("Sgd: null parameter");
        }
        if (parameter->requiresGrad() && parameter->hasGrad()) {
            requireFiniteState(*parameter, parameter->grad(), "Sgd", "step validation");
        }
    }
    for (Tensor* parameter : parameters) {
        if (!parameter->requiresGrad() || !parameter->hasGrad()) {
            continue;
        }
        const detail::Node* key = parameter->node().get();
        Slot* slot = nullptr;
        for (Slot& candidate : slots_) {
            if (candidate.key == key) {
                slot = &candidate;
                break;
            }
        }
        if (slot == nullptr) {
            Slot fresh;
            fresh.key = key;
            fresh.velocity.assign(static_cast<std::size_t>(parameter->numel()), 0.0f);
            slots_.push_back(std::move(fresh));
            slot = &slots_.back();
        }
        const float* gradient = parameter->grad().data();
        float* weight = parameter->data();
        const auto count = static_cast<std::size_t>(parameter->numel());
        for (std::size_t index = 0; index < count; ++index) {
            const float g = gradient[index] + options_.weightDecay * weight[index];
            slot->velocity[index] = options_.momentum * slot->velocity[index] + g;
            weight[index] -= options_.learningRate * slot->velocity[index];
        }
    }
    ++steps_;
}

} // namespace arcmesh::nn
