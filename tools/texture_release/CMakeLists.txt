# Texture-release probe (evaluation only).
#
# Standalone CMake project in the W104 pattern: production geometry/image
# sources plus production src/app/surface_export.cpp, compiled with MSVC.
# One executable, no overlay variant: this is the fixed binary whose
# single decisive measurement is described in
# Docs/07_validation/texture-release/PLAN.md. CPU only: no GPU/SYCL/
# DirectX dependency (windowscodecs/ole32/bcrypt from the production
# image library; psapi read by the probe for its own peak working set).
cmake_minimum_required(VERSION 3.25)
project(texture_release LANGUAGES CXX)

get_filename_component(TR_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(TR_SRC "${TR_REPO}/src")

if(NOT WIN32)
    message(FATAL_ERROR "texture_release integration build is Windows/MSVC only")
endif()

add_library(tr_image STATIC
    "${TR_SRC}/image/color.cpp"
    "${TR_SRC}/image/decode.cpp"
    "${TR_SRC}/image/orientation.cpp"
    "${TR_SRC}/image/pyramid.cpp"
    "${TR_SRC}/image/tile_cache.cpp"
    "${TR_SRC}/image/encode.cpp")
target_compile_features(tr_image PUBLIC cxx_std_20)
target_include_directories(tr_image PUBLIC "${TR_SRC}")
set_target_properties(tr_image PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(tr_image PRIVATE windowscodecs ole32 bcrypt)

add_library(tr_geom STATIC
    "${TR_SRC}/geometry/camera.cpp"
    "${TR_SRC}/geometry/se3.cpp"
    "${TR_SRC}/geometry/synthetic.cpp"
    "${TR_SRC}/geometry/sweep.cpp"
    "${TR_SRC}/geometry/stereo_prior.cpp"
    "${TR_SRC}/geometry/patchmatch.cpp"
    "${TR_SRC}/geometry/fusion.cpp"
    "${TR_SRC}/geometry/surface_refine.cpp"
    "${TR_SRC}/geometry/surface_placement.cpp"
    "${TR_SRC}/geometry/depth_consensus.cpp"
    "${TR_SRC}/geometry/component_support.cpp"
    "${TR_SRC}/geometry/mesh_orient.cpp"
    "${TR_SRC}/geometry/ply.cpp"
    "${TR_SRC}/geometry/analytic_field.cpp"
    "${TR_SRC}/geometry/texture.cpp"
    "${TR_SRC}/geometry/bvh.cpp"
    "${TR_SRC}/geometry/bake.cpp"
    "${TR_SRC}/geometry/glb.cpp"
    "${TR_SRC}/geometry/raster.cpp"
    "${TR_SRC}/geometry/metrics.cpp"
    "${TR_SRC}/geometry/atlas.cpp"
    "${TR_SRC}/geometry/marching_cubes.cpp"
    "${TR_SRC}/geometry/mesh_audit.cpp")
target_compile_features(tr_geom PUBLIC cxx_std_20)
target_include_directories(tr_geom PUBLIC "${TR_SRC}")
set_target_properties(tr_geom PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(tr_geom PRIVATE tr_image)

add_executable(texture_release_probe
    "${CMAKE_CURRENT_SOURCE_DIR}/texture_release_probe.cpp"
    "${TR_SRC}/app/surface_export.cpp")
set_target_properties(texture_release_probe PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(texture_release_probe PRIVATE cxx_std_20)
target_include_directories(texture_release_probe PRIVATE "${TR_SRC}")
target_link_libraries(texture_release_probe PRIVATE tr_geom tr_image psapi)
