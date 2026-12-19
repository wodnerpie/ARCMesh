#pragma once

#include "surface_stage.h"

#include <cstdint>
#include <filesystem>
#include <string>

namespace arcmesh::app {

// Atlas records (atlas.json) carry their own schema version, separate from the other stage
// records: version 1 serialized doubles with 12 significant digits, which does not always
// round-trip a double, so a rebuilt layout could digest differently than the recorded one.
// Version 2 serializes with max_digits10 and round-trips bit-exactly.
constexpr std::uint32_t kAtlasRecordSchemaVersion = 2;

// What the bake and the export need to rebuild the very same layout. Recording the *requested*
// density rather than the achieved one matters: the packer may lower the density to make the
// charts fit, and rebuilding from the lowered value would not reproduce the layout.
struct AtlasRecord {
    std::uint32_t atlas = 0;
    std::uint32_t gutter = 0;
    double texelsPerUnit = 0.0;         // the requested density, 0 when it was derived
    double derivedTexelsPerUnit = 0.0;  // what the measurement gave, 0 when it was requested
    double wantedTexelsPerUnit = 0.0;
    std::uint64_t digest = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::size_t charts = 0;
};

[[nodiscard]] std::string atlasDocument(const surface::AtlasRequest& request,
                                        const surface::AtlasResult& atlas,
                                        const arcmesh::Mesh& mesh);

// Reads a version 1 or version 2 record; both remain readable so existing run directories
// stay interpretable. Only version 2 is written.
[[nodiscard]] AtlasRecord readAtlasRecord(const std::filesystem::path& path);

// Same read, plus the sha256 of the exact file bytes the record was parsed from. The record
// and its key come from a single read, so the key can never describe bytes the parse did not
// see; no lock is claimed or needed. Used to bind an in-invocation cache entry to the full
// rebuild inputs (requested and derived density, gutter, atlas size, digest, dimensions):
// any edit of the record, even one that keeps the digest and dimensions, changes the key.
[[nodiscard]] AtlasRecord readAtlasRecord(const std::filesystem::path& path,
                                          std::string& recordSha256);

} // namespace arcmesh::app
