#pragma once

#include "geometry/atlas.h"
#include "geometry/glb.h"
#include "geometry/marching_cubes.h"
#include "geometry/mesh_orient.h"
#include "geometry/texture.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace arcmesh::app::surface {

struct GlbRequest {
    std::filesystem::path output;
    std::vector<std::uint64_t> textureSourceIds;
    // A COLMAP model without a metric calibration is unitless, so an export never claims
    // metres unless the caller says it may.
    bool metricScale = false;
    // "preserve" (default): the measured surface, gaps kept, zero inferred faces.
    // "watertight": bounded, labelled fill of suitable boundary loops; throws when the
    // mesh cannot be filled within the bounds, so no watertight result is published.
    std::string exportPolicy = "preserve";
};

// The export with its provenance: the orientation cleanup that every export applies
// (the source mesh artifact is never rewritten), and for "watertight" the fill result
// with per-face inferred flags, counts and areas.
struct ExportResult {
    bool ok = true; // false when the export was refused (watertight fill or the normal-repair
                    // capacity preflight); no GLB is written then
    std::string refusal; // actionable reason when !ok
    arcmesh::GlbReport report;
    arcmesh::OrientationResult orientation;
    arcmesh::FillResult fill;
    std::string policy = "preserve";
};

[[nodiscard]] ExportResult exportGlbChecked(const arcmesh::Mesh& mesh,
                                            const arcmesh::AtlasLayout& layout,
                                            const arcmesh::Texture& texture,
                                            const GlbRequest& request);

// Unchecked preserve-policy wrapper: forces "preserve" exactly as before and
// returns the report on success. When the checked export refuses (ok ==
// false, e.g. the normal-repair capacity preflight) it throws
// std::runtime_error carrying the checked refusal verbatim, so a refused
// export can never be reported as success by a caller holding only a report;
// writer exceptions propagate unchanged. Callers that need the refusal as
// data should use exportGlbChecked.
[[nodiscard]] arcmesh::GlbReport exportGlb(const arcmesh::Mesh& mesh,
                                           const arcmesh::AtlasLayout& layout,
                                           const arcmesh::Texture& texture,
                                           const GlbRequest& request);

} // namespace arcmesh::app::surface
