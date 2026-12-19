# W70 isolated opt-in native Windows CPU verification of the ACTUAL
# application export (evaluation only).
#
# W69 failed because the actual export lived in the combined GPU TU
# src/app/surface_stage.cpp: linking it into a CPU-only probe demanded
# the four SYCL GPU symbols (no CPU implementation, no stubs allowed).
# W70 is the targeted production split: GlbRequest, ExportResult,
# exportGlbChecked and exportGlb moved verbatim into the CPU-only
# module src/app/surface_export.{h,cpp}. This project pulls in the
# exact, unchanged W66 standalone project (tools/w66_integration) via
# add_subdirectory, which in turn pulls the exact W65 project
# (tools/w65_integration): candidate worker (W62 streaming load + W63
# compact orient + W61 extractor + W64 audit), baseline worker (W62
# runner + W61 extractor + production audit), the exact W60 supervised
# Job-zero launcher (tools/w60_runner.cpp), per-variant production
# geometry libraries, and the repo tests from generated copies.
#
# Binary layout under the chosen build dir <B> (VS2022 multi-config):
#   <B>/w65stack/Release/*.exe          (all W65 stack targets, incl. workers)
#   <B>/w66_integration/Release/w66_probe.exe
#   <B>/generated-tests/                (generated repo test copies)
#   <B>/Release/w70_surface_export.lib (actual src/app/surface_export.cpp)
#   <B>/Release/w70_probe_cand.exe      (this project's candidate probe)
#
# The probe LINKs and CALLS the actual application export,
# arcmesh::app::surface::exportGlbChecked from the production CPU-only
# translation unit src/app/surface_export.cpp (library target
# w70_surface_export). Nothing of that function's body is copied or
# reimplemented in the probe; no SYCL shim, no stubs and no
# surface_stage.cpp TU are involved. The W61 overlay include dir
# precedes src so the export TU and the probe see the same
# marching_cubes.h variant (with the enlarged MeshStats inside Mesh)
# as the candidate geometry library -- the production and overlay
# Mesh layouts differ in size, and mixing them across the
# ExportResult boundary would corrupt copies.
#
# Probe modes: (a) genfield writing a fresh disjoint two-sphere
# synthetic field (w70d1 dev / w70p1 prospective), (b) texture driving
# a published PLY through production atlas/bake/evaluation and then
# the ACTUAL exportGlbChecked preserve export, (c) controls with a
# synthetic open sheet carrying deliberately flipped faces plus
# invalid-policy refusal attempts, also through exportGlbChecked, and
# (d) a read-only validate mode. No build directory, compiler, or
# output path is baked in.
cmake_minimum_required(VERSION 3.25)
project(w70_integration LANGUAGES CXX)

get_filename_component(W70_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT WIN32)
    message(FATAL_ERROR "W70 integration build is Windows/MSVC only")
endif()

# Exact unchanged W66 stack (which pulls in the exact unchanged W65 stack).
add_subdirectory("${W70_REPO}/tools/w66_integration" "${CMAKE_BINARY_DIR}/w66_integration")

# The ACTUAL CPU-only application export TU, unmodified. Include order:
# W61 overlay (same marching_cubes.h variant as w65_geom_cand), then
# production src. The TU includes only geometry headers via
# surface_export.h; it has no GPU or SYCL reference at all.
add_library(w70_surface_export STATIC "${W70_REPO}/src/app/surface_export.cpp")
set_target_properties(w70_surface_export PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w70_surface_export)
target_compile_features(w70_surface_export PRIVATE cxx_std_20)
target_include_directories(w70_surface_export PRIVATE
    "${W70_REPO}/tools/w61_lowmem/overlay"
    "${W70_REPO}/src")

add_executable(w70_probe_cand "${CMAKE_CURRENT_SOURCE_DIR}/w70_probe.cpp")
set_target_properties(w70_probe_cand PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w70_probe_cand)
target_compile_features(w70_probe_cand PRIVATE cxx_std_20)
target_compile_definitions(w70_probe_cand PRIVATE W70_IS_CANDIDATE=1)
target_include_directories(w70_probe_cand PRIVATE "${W70_REPO}/src/app")
target_link_libraries(w70_probe_cand PRIVATE w70_surface_export w65_geom_cand w65_image)
