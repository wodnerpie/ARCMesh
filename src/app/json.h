#pragma once

#include <iosfwd>
#include <string_view>

namespace arcmesh {
struct DeviceInfo;
struct MemoryStats;
}

namespace arcmesh::app {

void writeJsonString(std::ostream& out, std::string_view text);
void writeJsonDevice(std::ostream& out, const DeviceInfo& device);
void writeJsonMemory(std::ostream& out, const MemoryStats& memory);

} // namespace arcmesh::app
