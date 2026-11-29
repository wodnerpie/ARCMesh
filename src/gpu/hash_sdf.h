#pragma once

// T033 bounded A770 forward parity slice for the hash SDF.
//
// nn/hash_sdf.h fixes the field: a coarse sphere plus a 16-wide tanh residual over the
// multiresolution hash-grid features and the raw position. This module evaluates exactly
// that field on the device for a bounded batch of normalized points, so a CPU/GPU parity
// test exists before any training, meshing or rendering slice is attempted.
//
// Scope: the forward value and one parameter backward. There is no optimizer, no second
// derivative, no checkpointing, no renderer and no generic neural runtime. The CPU class
// stays the reference; these are two kernels that reproduce it, one of which accumulates
// the parameter gradients of an externally supplied scalar cotangent.
//
// Supported field: any HashSdf whose grid options are inside the encoder's own caps
// (at most 8 levels, resolutions 1..256 strictly increasing, 1..4 features per level,
// 1..4096 slots per level) and whose hidden width is the fixed 16. The per-level metadata
// is read from the field, not assumed: a level is dense when the CPU encoder made it
// dense, and the slot formula follows that flag, so the default {4, 8, 16} grid and a
// forced one-slot collision grid are both supported. Parameter order is the CPU order:
// the level tables, then featureWeight [L * F, 16], pointWeight [3, 16], hiddenBias [16],
// outputWeight [16, 1] and outputBias [1].
//
// Contract: 1..4096 finite points in the closed box [0, 1]^3. Every exposed parameter
// tensor is checked for shape and finiteness before any device work, because
// parameters() hands out mutable handles. One work item per point gathers its eight
// corner features per level and evaluates the fixed MLP; a dispatch covers at most 512
// points and at most two are in flight before the queue is drained, which is the pacing
// policy the other device slices use. FP32 throughout, no FP64.
//
// The 32-bit hash constants and the per-level dense/hashed formulas are copied from
// nn/hash_grid.cpp (that file's definition lives in a non-SYCL translation unit, so a
// device kernel cannot call it) and must stay bit-identical: the parity test covers both
// a hashed level and a forced one-slot collision, and the strengthened-field case makes a
// wrong slot visible in the value rather than in the last bits.

#include "gpu/runtime.h"
#include "nn/hash_sdf.h"
#include "nn/tensor.h"

#include <cstdint>

namespace arcmesh {

// Bounded pilot batch: one call evaluates at most this many points, which keeps a
// dispatch count and the read-back small on purpose.
inline constexpr std::int64_t kMaxHashSdfBatch = 4096;

// Finite (N, 3) normalized positions, 1 <= N <= 4096, to the field's (N, 1) signed
// distance in normalized units. The result is detached and holds no graph edge to the
// field's parameters; the field is read, never written.
[[nodiscard]] nn::Tensor evaluateHashSdfGpu(DeviceContext& context, nn::HashSdf& field,
                                            const nn::Tensor& normalizedPoints);

// Bounded backward pilot: one call accumulates parameter gradients for at most this many
// points, half of the forward batch, because every point scatters into the shared tables
// and the MLP parameters.
inline constexpr std::int64_t kMaxHashSdfGradientBatch = 512;

// Adds the gradients of the scalar objective  sum_i dSdf[i, 0] * sdf(points[i])
// into the field's parameters: the per-parameter tensors returned by parameters() get
// these values added into their .grad() buffers, exactly as an autograd backward pass
// would. Nothing else is touched: no weight is written, no optimizer steps, no coordinate
// gradient of the positions is produced or required, and the field is left bit-identical.
//
// dSdf is the external cotangent, finite (N, 1) - one signed scalar per point. Signed
// values are expected, so a caller is not restricted to a positive loss. Every parameter
// is accumulated into only when the whole read-back is finite, and only when its tensor
// is grad-enabled; a frozen (requiresGrad() == false) parameter is skipped.
//
// The forward activations are recomputed in the same kernel from the same gather and MLP
// helpers as evaluateHashSdfGpu, so the two paths cannot disagree about the features or
// the hidden units. The scatter uses per-point atomic adds into packed gradient buffers
// that start at zero, which is what makes the collision case correct: two lattice
// vertices hashing to the same slot add rather than overwrite. Float atomics complete in
// an unspecified order, so a repeated call on the same input can differ in the last bits;
// the caller should compare with a tolerance, not bit-exactly, and a hash table row that
// many points hit is the worst case. FP32 throughout, no FP64.
//
// Throws std::invalid_argument for a shape, size or range violation (including a dSdf
// that does not match the positions) and std::domain_error for a non-finite coordinate,
// cotangent or parameter.
void accumulateHashSdfGradientsGpu(DeviceContext& context, nn::HashSdf& field,
                                   const nn::Tensor& normalizedPoints, const nn::Tensor& dSdf);

} // namespace arcmesh
