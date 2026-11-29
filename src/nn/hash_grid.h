#pragma once

// T033 first slice: a multiresolution hash-grid feature encoder, CPU reference.
//
// Docs/05_surface/representation.md describes the global hash SDF as "scale the
// normalized position to grid resolution N_l, fetch 8 vertex feature vectors,
// trilinearly interpolate, concatenate all levels". This module is exactly that
// encoder and nothing else: one trainable feature table per level, the trilinear
// interpolation, and an analytic backward pass. The MLP, the SDF head, mesh
// extraction, rendering and the device kernels are later slices; no second
// derivative, no TSDF, no generic autograd machinery and no data path is added here.
//
// Layout. Level l has R_l cells per axis over the *closed* unit box, so its vertex
// lattice is (R_l + 1)^3 vertices at integer grid coordinates 0..R_l. A normalized
// point p in [0, 1]^3 maps to g = p * R_l; the integer cell is floor(g) clamped to
// R_l - 1 and the fractional part is g - cell. p = 1 therefore uses the last cell
// with fraction 1 and lands exactly on the upper face, and p = 0 uses the first cell
// with fraction 0, so the closed box has no gap and no doubling at the ends. The
// result is [N, L * F], level major then feature: out[n, l * F + f].
//
// Vertex address. When a level's whole vertex lattice fits under its slot cap the
// level is *dense* and the address is the bijection
//     idx = x + (R_l + 1) * (y + (R_l + 1) * z)
// with x, y and z in 0..R_l; a dense level has exactly (R_l + 1)^3 slots. Otherwise
// the level *hashes*, with maxSlotsPerLevel slots, using
//     h = x * 0x8da6b343u ^ y * 0xd8163841u ^ z * 0xcb1ab31fu
//     h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16
//     slot = h % slots
// Every step is 32-bit unsigned with wraparound, which a scalar CPU loop and a device
// unsigned int both provide, so no table index can depend on signed overflow or on
// floating point. The final avalanche is what keeps one lattice axis from staying in
// a fixed bit range after the three prime multiplies. `vertexSlot` below is the
// single definition of the address, so a device implementation and the parity tests
// resolve the same slot; the bit-exact hash is the part a GPU port must copy, not
// re-derive.
//
// Gradients. Backward adds into each table's gradient at the addressed slot, so two
// lattice vertices that collide and two samples that share a cell accumulate (that is
// the accepted hash-grid approximation, not a bug), and it differentiates the
// trilinear form with respect to the coordinates *inside the chosen cell*: the
// derivative in one axis is the eight corners weighted by +-1 in that axis, and
// dfrac/dp = R_l. That derivative is the one of the chosen cell and is not continuous
// across a cell boundary, which is normal for a hash grid; the boundary itself is
// tested by value. An input that does not require a gradient - frozen points, a frozen
// table - is skipped entirely and gets no gradient buffer allocated. The backward pass
// re-derives each cell from the point values instead of saving a plan, so, as everywhere
// else in this module, an input must not be mutated between the forward and the backward
// pass; a device port would keep the plan on the device instead.

#include "nn/tensor.h"

#include <cstdint>
#include <vector>

namespace arcmesh::nn {

// Pilot-sized model. The document proposes L = 12..16 levels and F = 2..4 features for
// the eventual network; this slice caps the grid so one encode pass, its gradient and a
// CPU parity test stay small on purpose.
struct HashGridOptions {
    // Cells per axis, one entry per level: 1..256, strictly increasing, at most 8 levels.
    std::vector<std::int64_t> resolutions{4, 8, 16};
    // Features per vertex, 1..4.
    std::int64_t featuresPerLevel = 2;
    // Rows in one hashed level's table, 1..4096. A level is dense when its whole vertex
    // lattice fits in this many rows, which is the document's "dense at coarse levels,
    // hash at fine levels" split expressed as one number.
    std::int64_t maxSlotsPerLevel = 256;
};

// Per-level metadata a device implementation needs to reproduce this encoder exactly:
// the resolution, the lattice width, the slot count and which address mode the level
// uses. Slot counts are part of the contract because the table shape depends on them.
struct HashGridLevel {
    std::int64_t resolution;      // cells per axis, R_l
    std::int64_t verticesPerAxis; // R_l + 1
    std::int64_t slots;           // rows in this level's feature table
    bool dense;                   // true: bijective index, false: hash modulo slots
};

class HashGridEncoder {
public:
    static constexpr std::int64_t kMaximumLevels = 8;
    static constexpr std::int64_t kMaximumResolution = 256;
    static constexpr std::int64_t kMaximumFeatures = 4;
    static constexpr std::int64_t kMaximumSlots = 4096;
    // One call encodes at most this many points, so the [N, L * F] result is a bounded
    // allocation rather than a caller-controlled one.
    static constexpr std::int64_t kMaximumPoints = 1 << 20;
    // Half the T031/T032 initial-weight bound: an untrained field is close to zero but
    // not zero, so the first backward pass reaches every level instead of starting from
    // an exact zero.
    static constexpr float kInitialFeatureScale = 0.1f;

    // Throws std::invalid_argument when the options are outside the caps above. Tables
    // are (slots, F) leaves filled deterministically from `seed`, level by level through
    // a splitmix-style seed mix, so the same options and seed always give the same table.
    HashGridEncoder(const HashGridOptions& options, std::uint32_t seed);

    // Finite (N, 3) normalized positions in the closed box [0, 1]^3 -> (N, L * F).
    // Throws std::invalid_argument for a shape, size or range violation and
    // std::domain_error for a non-finite coordinate.
    [[nodiscard]] Tensor encode(const Tensor& normalizedPoints) const;

    // One (slots, F) trainable table per level, in level order. The pointers are stable
    // for the encoder's lifetime: the table vector is filled once in the constructor.
    [[nodiscard]] std::vector<Tensor*> parameters();

    [[nodiscard]] const std::vector<HashGridLevel>& levels() const { return levels_; }
    [[nodiscard]] std::int64_t featuresPerLevel() const { return featuresPerLevel_; }

    // Slot of one lattice vertex inside `level`, using that level's address mode. Public
    // so a device kernel and a CPU/GPU parity test resolve the same slot from one
    // definition instead of two copies of the hash.
    [[nodiscard]] static std::int64_t vertexSlot(const HashGridLevel& level, std::int64_t x,
                                                 std::int64_t y, std::int64_t z);

private:
    std::vector<HashGridLevel> levels_;
    std::int64_t featuresPerLevel_ = 0;
    std::vector<Tensor> tables_;
};

} // namespace arcmesh::nn
