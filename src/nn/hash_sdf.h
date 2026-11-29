#pragma once

// T033 second slice: the smallest native hash SDF, CPU reference.
//
// Docs/05_surface/representation.md fixes the global hash SDF as a multiresolution
// feature grid followed by a small MLP and a signed distance head. The grid is already
// nn/hash_grid.h; this module is the head and the MLP, i.e. the field itself, as the
// function the later training, meshing and device-port slices compare against. Meshing,
// marching, TSDF fusion, second derivatives, a data path, autosaving and any generic
// layer abstraction are out of scope, and nothing here trains or optimises.
//
// The field, for a normalized position p in the closed box [0, 1]^3:
//
//     sdf(p) = (sqrt(|p - c|^2 + eps) - r) + (W2 * tanh(Wf * e(p) + Wp * p + b1) + b2)
//
// with c = (0.5, 0.5, 0.5), r = kRadius, eps = kNormEpsilon and e(p) the encoder's
// [N, L * F] features. Positive is free space, negative is inside, zero is the surface.
// The first bracket is a coarse sphere. The second is the trainable residual, a fixed
// 16-wide tanh layer whose two affine terms are written as one (N, L * F) x (L * F, 16)
// and one (N, 3) x (3, 16) product summed before the bias, which is the same arithmetic as
// one concatenated (N, L * F + 3) x (L * F + 3, 16) product. The feature width is L * F
// because the encoder returns the level-major concatenation. Keeping the factors separate
// makes the parameter order and the two initial scales explicit without adding a layer
// type to the tensor core.
//
// The sphere is a constant of the function, not a parameter: it is the analytic warm
// start, since no pretrained weights exist here, and training moves the residual alone.
// The eps inside the root keeps the base gradient defined at the centre. Both effects are
// intended and belong next to any number measured against this field:
//   * the base is off by at most sqrt(eps) = 1e-4 anywhere, and its radial gradient is
//     |d| / sqrt(|d|^2 + eps): 1 - 5e-7 at |d| = 0.1, 0.995 at 1e-3, 0.707 at 1e-4 and
//     exactly 0 at the centre. At |d| >= 0.05 the bias is below 1e-6, which is where the
//     sphere tests sample; inside a 1e-4 shell neither the value nor the gradient is a
//     meaningful distance;
//   * the sphere is not geometry. It is a plausible, differentiable starting field, and
//     a residual initialised near zero leaves an untrained field a bumpy sphere, bounded
//     by 16 * 0.05 * 1 = 0.8 from the initial scales and far smaller in practice (the
//     tests print the measured maximum over the default options).
//
// Frozen inference. The class owns its parameters, never writes them, keeps no optimizer,
// resumes nothing and autosaves nothing. evaluate() builds the ordinary T030 graph over
// every parameter and over whichever input requires a gradient, so the field is
// differentiable in both the table and the MLP on the first step; a caller that only
// wants values reads them and never calls backward(). There is no second derivative
// anywhere: spatialGradient() is central differences of evaluate(), not a derivative of
// the graph, and its result is always detached.
//
// Parameters, stable order: the encoder's L tables (level order), then featureWeight
// [L * F, kHiddenWidth], pointWeight [3, kHiddenWidth], hiddenBias [kHiddenWidth],
// outputWeight [kHiddenWidth, 1] and outputBias [1]. The last two are the output
// projection, so zeroing them leaves exactly the sphere, which is how the tests separate
// the analytic base from the residual without reading any weight value.
//
// Bounds, chosen here and inclusive: 1..HashGridEncoder::kMaximumPoints positions per
// call, each finite and inside the closed box [0, 1]^3 - HashGridEncoder::encode enforces
// both, so this class does not repeat those checks and inherits its exact messages; hidden
// width exactly kHiddenWidth = 16; the finite-difference step must be finite and positive,
// large enough that p - step and p + step are float32 numbers distinct from p on every axis
// (a step that rounds back onto the coordinate is refused, not returned as a zero
// derivative), and small enough to keep both samples inside the box, otherwise the call is
// refused instead of being clipped into a one-sided difference.

#include "nn/hash_grid.h"
#include "nn/tensor.h"

#include <cstdint>
#include <vector>

namespace arcmesh::nn {

class HashSdf {
public:
    // Fixed by the design: a 16-wide tanh residual over the encoded features and the raw
    // position. Not a template parameter, so a device port has one width to match.
    static constexpr std::int64_t kHiddenWidth = 16;
    static constexpr float kCenter = 0.5f;
    static constexpr float kRadius = 0.25f;
    // Inside the root, so the base gradient exists at the centre. See the header note.
    static constexpr float kNormEpsilon = 1e-8f;

    // The encoder validates `options` and throws std::invalid_argument for a bad one; the
    // residual is initialised from `seed` together with the tables, so the same
    // (options, seed) pair always gives the same field.
    HashSdf(const HashGridOptions& options, std::uint32_t seed);

    // Finite (N, 3) normalized positions in the closed box [0, 1]^3 -> (N, 1) signed
    // distance in normalized units. Throws std::invalid_argument for a shape, size or
    // range violation and std::domain_error for a non-finite coordinate, both from the
    // encoder.
    [[nodiscard]] Tensor evaluate(const Tensor& normalizedPoints) const;

    // Detached (N, 3) central differences of evaluate() with the caller's step h,
    //     g[:, a] = (evaluate(p + h * e_a) - evaluate(p - h * e_a)) / (2h),
    // differentiated in double and stored back as float. The step is the caller's because
    // the right h depends on the field's curvature; the two samples must stay inside the
    // closed box, so a position within h of a face is refused (naming the element and the
    // axis inside the message) rather than evaluated with a clipped point.
    [[nodiscard]] Tensor spatialGradient(const Tensor& normalizedPoints, float step) const;

    // Tables and residual in the stable order documented above. The pointers are stable
    // for the object's lifetime: every tensor is created once in the constructor.
    [[nodiscard]] std::vector<Tensor*> parameters();

    [[nodiscard]] const HashGridEncoder& encoder() const { return encoder_; }
    [[nodiscard]] std::uint32_t seed() const { return seed_; }

private:
    HashGridEncoder encoder_;
    std::uint32_t seed_ = 0;
    Tensor featureWeight_; // [L * F, kHiddenWidth]
    Tensor pointWeight_;   // [3, kHiddenWidth]
    Tensor hiddenBias_;    // [kHiddenWidth]
    Tensor outputWeight_;  // [kHiddenWidth, 1]
    Tensor outputBias_;    // [1]
};

} // namespace arcmesh::nn
