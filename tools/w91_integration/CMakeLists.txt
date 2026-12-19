# W91 isolated opt-in native Windows CPU probe (evaluation only).
#
# Pulls the exact unchanged W66 stack (which pulls the exact unchanged W65
# stack) solely to reuse its production-parameterised geometry library build,
# then adds its own surface_export library target (the actual CPU TU
# src/app/surface_export.cpp, unmodified) and the W91 probe. The probe links
# w65_geom_base: the production-parameterised variant (production
# marching_cubes.cpp + production mesh_audit.cpp; the geometry TUs shared by
# both variants -- ply, mesh_orient, atlas, glb, texture -- are the identical
# production sources). No GPU/SYCL/DirectX dependency is introduced.
cmake_minimum_required(VERSION 3.25)
project(w91_integration LANGUAGES CXX)

get_filename_component(W91_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT WIN32)
    message(FATAL_ERROR "W91 integration build is Windows/MSVC only")
endif()

# Exact unchanged W66 stack (which pulls in the exact unchanged W65 stack).
add_subdirectory("${W91_REPO}/tools/w66_integration" "${CMAKE_BINARY_DIR}/w66_integration")

# The ACTUAL CPU-only application export TU, unmodified (same pattern as W72).
add_library(w91_surface_export STATIC "${W91_REPO}/src/app/surface_export.cpp")
set_target_properties(w91_surface_export PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w91_surface_export)
target_compile_features(w91_surface_export PRIVATE cxx_std_20)
target_include_directories(w91_surface_export PRIVATE "${W91_REPO}/src")

add_executable(w91_probe "${CMAKE_CURRENT_SOURCE_DIR}/w91_probe.cpp")
set_target_properties(w91_probe PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w91_probe)
target_compile_features(w91_probe PRIVATE cxx_std_20)
target_include_directories(w91_probe PRIVATE "${W91_REPO}/src/app")
target_link_libraries(w91_probe PRIVATE w91_surface_export w65_geom_base w65_image)
