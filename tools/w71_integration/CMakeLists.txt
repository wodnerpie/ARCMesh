# W71 isolated opt-in native Windows CPU verification (evaluation only).
#
# Reuses the exact unchanged W66/W65 stack via add_subdirectory (which
# provides w65_geom_cand and w65_image, the same candidate geometry
# components W70 linked) and builds the ACTUAL production CPU export
# TU src/app/surface_export.cpp as w71_surface_export, with the W61
# overlay include dir first exactly as in W70 (same Mesh layout as
# w65_geom_cand). The probe calls
# arcmesh::app::surface::exportGlbChecked for both the "preserve" and
# the optional "watertight" policy; no part of that function is copied
# or reimplemented, and surface_stage.cpp (the GPU TU) is not linked.
# Build only the w71_probe_cand target; the rest of the W65 stack is
# configured but not built or run for W71.
cmake_minimum_required(VERSION 3.25)
project(w71_integration LANGUAGES CXX)

get_filename_component(W71_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT WIN32)
    message(FATAL_ERROR "W71 integration build is Windows/MSVC only")
endif()

# Exact unchanged W66 stack (which pulls in the exact unchanged W65 stack).
add_subdirectory("${W71_REPO}/tools/w66_integration" "${CMAKE_BINARY_DIR}/w66_integration")

# The ACTUAL CPU-only application export TU, unmodified. Include order:
# W61 overlay (same marching_cubes.h variant as w65_geom_cand), then
# production src.
add_library(w71_surface_export STATIC "${W71_REPO}/src/app/surface_export.cpp")
set_target_properties(w71_surface_export PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w71_surface_export)
target_compile_features(w71_surface_export PRIVATE cxx_std_20)
target_include_directories(w71_surface_export PRIVATE
    "${W71_REPO}/tools/w61_lowmem/overlay"
    "${W71_REPO}/src")

add_executable(w71_probe_cand "${CMAKE_CURRENT_SOURCE_DIR}/w71_probe.cpp")
set_target_properties(w71_probe_cand PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w71_probe_cand)
target_compile_features(w71_probe_cand PRIVATE cxx_std_20)
target_compile_definitions(w71_probe_cand PRIVATE W71_IS_CANDIDATE=1)
target_include_directories(w71_probe_cand PRIVATE "${W71_REPO}/src/app")
target_link_libraries(w71_probe_cand PRIVATE w71_surface_export w65_geom_cand w65_image)
