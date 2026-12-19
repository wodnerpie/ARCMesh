#pragma once
// W69 compile-only SYCL type shim (evaluation only, new file).
//
// src/app/surface_stage.cpp includes src/gpu/runtime.h, which includes
// <sycl/sycl.hpp>. The W69 candidate target compiles that exact,
// unmodified production translation unit with MSVC (/Gy) so that the
// linker can dead-strip every GPU-referencing function in it
// (sweepViewDepth, fuseDepthMapsDevice, ...) and retain only the
// CPU export path that w69_probe actually calls
// (arcmesh::app::surface::exportGlbChecked). This header provides
// just the four SYCL type names that runtime.h's declarations spell,
// so the TU parses under MSVC. It defines no behaviour: no SYCL
// object is ever constructed, submitted, or called by retained code,
// and the evaluator additionally scans the linked probe executable
// for GPU symbols/imports and refuses the run if any survive
// dead-stripping. If the link cannot dead-strip the GPU functions,
// this build fails loudly (unresolved sweepPlanesGpu/fuseViewsGpu)
// instead of falling back to a stub, and W69 reports that blocker.
namespace sycl {
struct device {};
struct queue {};
struct event {};
struct handler {};
} // namespace sycl
