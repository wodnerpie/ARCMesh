# W69 isolated opt-in native Windows CPU verification of the ACTUAL
# application export (evaluation only).
#
# This project does NOT copy or fork the W66/W65 native stack. It pulls in
# the exact, unchanged W66 standalone project (tools/w66_integration) via
# add_subdirectory, which in turn pulls the exact W65 project
# (tools/w65_integration): candidate worker (W62 streaming load + W63
# compact orient + W61 extractor + W64 audit), baseline worker (W62 runner +
# W61 extractor + production audit), the exact W60 supervised Job-zero
# launcher (tools/w60_runner.cpp), per-variant production geometry
# libraries, and the repo tests from generated copies.
#
# Binary layout under the chosen build dir <B> (VS2022 multi-config):
#   <B>/w65stack/Release/*.exe          (all W65 stack targets, incl. workers)
#   <B>/w66_integration/Release/w66_probe.exe
#   <B>/generated-tests/                (generated repo test copies)
#   <B>/Release/w69_surface_stage.lib   (actual src/app/surface_stage.cpp)
#   <B>/Release/w69_probe_cand.exe      (this project's candidate probe)
#
# W69's decisive difference from W68: the probe LINKs and CALLS the actual
# application export, arcmesh::app::surface::exportGlbChecked from the
# unmodified production translation unit src/app/surface_stage.cpp
# (library target w69_surface_stage above). Nothing of that function's body
# is copied or reimplemented in the probe; W68's mirrored export is gone.
# surface_stage.cpp also defines the GPU sweep/fusion device paths, so it
# is compiled with MSVC /Gy (function-level linking) against a compile-only
# SYCL type shim (sycl_shim/, four empty type declarations, no behaviour)
# and the probe is linked /OPT:REF, so every function the probe never
# calls -- including all GPU-referencing ones -- is dead-stripped before
# it can demand a GPU symbol. The evaluator scans the linked executable
# for surviving GPU markers (sycl/dxgi/d3d11 bytes and the mangled
# sweepPlanesGpu/fuseViewsGpu/DeviceContext names) and fails the run if
# any are present; no GPU path is ever executed. The shim include dir is
# FIRST so <sycl/sycl.hpp> resolves to it, and the W61 overlay include dir
# precedes src so this TU sees the same marching_cubes.h variant (with the
# enlarged MeshStats inside Mesh) as the candidate geometry library and
# the probe -- the production and overlay Mesh layouts differ in size, and
# mixing them across the ExportResult boundary would corrupt copies.
#
# The probe adds (a) a fresh disjoint two-sphere synthetic field writer
# (w69d1 dev / w69p1 prospective), (b) a "texture" mode driving a published
# PLY through production atlas/bake/evaluation and then the ACTUAL
# exportGlbChecked preserve export, (c) a "controls" mode with a synthetic
# open sheet carrying deliberately flipped faces plus invalid-policy
# refusal attempts, also exported through exportGlbChecked, and (d) a
# read-only "validate" mode. No build directory, compiler, or output path
# is baked in.
cmake_minimum_required(VERSION 3.25)
project(w69_integration LANGUAGES CXX)

get_filename_component(W69_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT WIN32)
    message(FATAL_ERROR "W69 integration build is Windows/MSVC only")
endif()

# Exact unchanged W66 stack (which pulls in the exact unchanged W65 stack).
add_subdirectory("${W69_REPO}/tools/w66_integration" "${CMAKE_BINARY_DIR}/w66_integration")

# The ACTUAL application translation unit, unmodified, compiled /Gy so the
# linker can dead-strip its GPU-referencing functions. Include order:
# compile-only SYCL shim first (<sycl/sycl.hpp>), then the W61 overlay
# (same marching_cubes.h variant as w65_geom_cand), then production src.
add_library(w69_surface_stage STATIC "${W69_REPO}/src/app/surface_stage.cpp")
set_target_properties(w69_surface_stage PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w69_surface_stage)
target_compile_features(w69_surface_stage PRIVATE cxx_std_20)
target_include_directories(w69_surface_stage PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/sycl_shim"
    "${W69_REPO}/tools/w61_lowmem/overlay"
    "${W69_REPO}/src")
target_compile_options(w69_surface_stage PRIVATE /Gy)

add_executable(w69_probe_cand "${CMAKE_CURRENT_SOURCE_DIR}/w69_probe.cpp")
set_target_properties(w69_probe_cand PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w69_probe_cand)
target_compile_features(w69_probe_cand PRIVATE cxx_std_20)
target_compile_definitions(w69_probe_cand PRIVATE W69_IS_CANDIDATE=1)
target_include_directories(w69_probe_cand PRIVATE "${W69_REPO}/src/app")
target_link_libraries(w69_probe_cand PRIVATE w69_surface_stage w65_geom_cand w65_image)
target_link_options(w69_probe_cand PRIVATE /OPT:REF)
