#include "pipeline.h"

#include <stdexcept>

namespace arcmesh::app {

const StageRecord* PipelineResult::find(const std::string&) const
{
    return nullptr;
}

PipelineResult runPipeline(const std::vector<Stage>&, const PipelineOptions&)
{
    throw std::runtime_error("T023 pipeline: runPipeline is not implemented yet");
}

std::filesystem::path writeManifest(const PipelineResult&, const PipelineOptions&)
{
    throw std::runtime_error("T023 pipeline: writeManifest is not implemented yet");
}

std::vector<StageRecord> readManifest(const std::filesystem::path&)
{
    throw std::runtime_error("T023 pipeline: readManifest is not implemented yet");
}

} // namespace arcmesh::app
