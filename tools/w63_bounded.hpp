// W63 bounded composition (evaluation only): the pristine W59
// combineBounded extract+validate stages (via its orient-disabled path,
// so block validation, extraction, the descriptive pre-orient audit,
// statistics and the serialized-geometry validate stage are reused
// verbatim) followed by a compact orient stage (w63_orient.hpp) under
// identical stage telemetry, hooks, preflight and failure mapping.
// Only the orient stage differs from w59::combineBounded: no float-mesh
// or output-mesh copy, no repeated geometry validations (see
// w63_orient.hpp for the invariance argument), flat solver storage, and
// the proven compact demand in orientLowerBoundBytes63 replaces the
// baseline orient lower bound in the stage preflight.
#pragma once

#include "w59_bounded.hpp"
#include "w63_orient.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>

namespace w59 {

// Same signature/stage contract as combineBounded. When orient is
// disabled this is exactly combineBounded.
[[nodiscard]] inline BoundedResult combineBounded63(const arcmesh::FusionResult& field,
                                                    const w56::Options& options,
                                                    JobCap* job, MemorySampler* sampler,
                                                    Telemetry& telem, const Hooks& hooks,
                                                    StageControl* control)
{
    // Config checks identical to w59::combineBounded/w56::combine. They
    // must run here because the disabled call below would skip the
    // orientEnabled check.
    {
        BoundedResult early;
        std::snprintf(early.refusalKind, sizeof(early.refusalKind), "phase");
        if (options.orientEnabled && !options.extract.conflictLocalTriangulation) {
            early.code = w56::kFailInvalidConfig;
            early.message = "orientEnabled requires conflictLocalTriangulation (W53 candidate extraction)";
            early.failedStage = "validate";
            return early;
        }
        if (options.extract.conflictLocalTriangulation && options.extract.strictNoSharedFaceDiagonals) {
            early.code = w56::kFailInvalidConfig;
            early.message = "conflictLocalTriangulation + strictNoSharedFaceDiagonals is invalid";
            early.failedStage = "validate";
            return early;
        }
    }

    w56::Options disabled = options;
    disabled.orientEnabled = false;
    BoundedResult res = combineBounded(field, disabled, job, sampler, telem, hooks, control);
    if (!options.orientEnabled || !res.ok) return res;

    StageControl localControl;
    StageControl* ctrl = control != nullptr ? control : &localControl;
    const std::size_t oi = static_cast<std::size_t>(Stage::Orient);
    const auto stageStart = std::chrono::steady_clock::now();
    auto endOrientStage = [&]() {
        const MemSnapshot snap = snapshotMemory();
        telem.privateAtStageEnd[oi] = snap.privateBytes;
        telem.peakAtStageEnd[oi] = snap.peakPrivateBytes;
        telem.stageSeconds[oi] =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - stageStart).count();
    };

    // beginStage(Orient), mirroring combineBounded exactly.
    {
        const MemSnapshot snap = snapshotMemory();
        telem.privateAtStageStart[oi] = snap.privateBytes;
        telem.peakAtStageStart[oi] = snap.peakPrivateBytes;
        if (sampler != nullptr) sampler->setStage(Stage::Orient);
        if (hooks.beforeStage) hooks.beforeStage(Stage::Orient);
        telem.limitInStage[oi] = ctrl->active[oi] ? ctrl->limit[oi]
                                  : (job != nullptr && job->active() ? job->limit() : kNoLimit);
        const MemSnapshot snap2 = snapshotMemory();
        telem.privateAtStageStart[oi] = snap2.privateBytes;
        telem.peakAtStageStart[oi] = snap2.peakPrivateBytes;
    }
    const bool cappedHere = ctrl->active[oi];

    // Preflight with the proven compact demand (never weaker than the
    // allocations this stage provably makes coexisting; see w63_orient.hpp).
    const std::uint64_t lb =
        w63::orientLowerBoundBytes63(res.mesh.vertices.size(), res.mesh.triangles.size());
    telem.lowerBoundInStage[oi] = lb;
    if (cappedHere && preflightRefuses(telem.privateAtStageStart[oi], ctrl->limit[oi], lb,
                                       ctrl->reserveBytes)) {
        res.ok = false;
        res.memoryFailure = true;
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "preflight");
        res.failedStage = stageName(Stage::Orient);
        res.code = capCodeFor(Stage::Orient);
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "preflight refusal at stage %s: baseline=%llu lowerBound=%llu reserve=%llu limit=%llu",
                      stageName(Stage::Orient),
                      static_cast<unsigned long long>(telem.privateAtStageStart[oi]),
                      static_cast<unsigned long long>(lb),
                      static_cast<unsigned long long>(ctrl->reserveBytes),
                      static_cast<unsigned long long>(ctrl->limit[oi]));
        storeExceptionWhat(res.exceptionWhat, sizeof(res.exceptionWhat), buf);
        res.mesh = arcmesh::Mesh{};
        endOrientStage();
        return res;
    }

    w63::InPlaceOutcome63 outcome;
    try {
        outcome = w63::orientInPlace63(res.mesh, options.orientExtraBytesBudget);
    } catch (const std::exception& e) {
        if (isAllocationFailure(e)) {
            res.ok = false;
            res.memoryFailure = true;
            std::snprintf(res.refusalKind, sizeof(res.refusalKind), "allocation");
            res.failedStage = stageName(Stage::Orient);
            res.code = cappedHere ? capCodeFor(Stage::Orient) : kFailBadAlloc;
            storeExceptionWhat(res.exceptionWhat, sizeof(res.exceptionWhat), e.what());
            res.mesh = arcmesh::Mesh{};
            endOrientStage();
            return res;
        }
        res.ok = false;
        res.code = kFailPhaseException;
        storeExceptionWhat(res.exceptionWhat, sizeof(res.exceptionWhat), e.what());
        res.failedStage = stageName(Stage::Orient);
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "phase");
        res.mesh = arcmesh::Mesh{};
        endOrientStage();
        return res;
    } catch (...) {
        res.ok = false;
        res.code = kFailPhaseException;
        storeExceptionWhat(res.exceptionWhat, sizeof(res.exceptionWhat),
                           "unknown exception during orient stage");
        res.failedStage = stageName(Stage::Orient);
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "phase");
        res.mesh = arcmesh::Mesh{};
        endOrientStage();
        return res;
    }
    res.diag = std::move(outcome.diag);
    res.budgetEstimateUpperBound = outcome.budgetEstimateUpperBound;
    // res.geometry holds the validate-stage verdict on the same mesh;
    // index swaps cannot change it (w63_orient.hpp header argument).
    if (!outcome.ok) {
        res.ok = false;
        res.code = outcome.code;
        res.message = outcome.message;
        res.failedStage = stageName(Stage::Orient);
        std::snprintf(res.refusalKind, sizeof(res.refusalKind), "phase");
        res.mesh = arcmesh::Mesh{};
        endOrientStage();
        return res;
    }
    res.ok = true;
    res.code = kOk;
    res.message = outcome.message;
    // res.mesh.stats already carries the extraction statistics (the mesh
    // object moved through the disabled combine is the extracted mesh).
    res.oriented = true;
    std::snprintf(res.refusalKind, sizeof(res.refusalKind), "none");
    endOrientStage();
    return res;
}

} // namespace w59
