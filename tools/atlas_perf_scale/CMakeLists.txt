# Atlas-perf-scale probe (evaluation only).
#
# Standalone CMake project in the texture-release pattern: production
# geometry/image sources plus production src/app/surface_export.cpp,
# compiled with MSVC, CPU only (windowscodecs/ole32/bcrypt from the
# production image library; psapi read by the probe for its own peak
# working set). One executable, no overlay variant: atlas-only scaling,
# full-pipeline measurement and controls for
# Docs/07_validation/atlas-perf-scale/PLAN.md.
cmake_minimum_required(VERSION 3.25)
project(atlas_perf_scale LANGUAGES CXX)

get_filename_component(AP_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(AP_SRC "${AP_REPO}/src")

if(NOT WIN32)
    message(FATAL_ERROR "atlas_perf_scale integration build is Windows/MSVC only")
endif()

add_library(ap_image STATIC
    "${AP_SRC}/image/color.cpp"
    "${AP_SRC}/image/decode.cpp"
    "${AP_SRC}/image/orientation.cpp"
    "${AP_SRC}/image/pyramid.cpp"
    "${AP_SRC}/image/tile_cache.cpp"
    "${AP_SRC}/image/encode.cpp")
target_compile_features(ap_image PUBLIC cxx_std_20)
target_include_directories(ap_image PUBLIC "${AP_SRC}")
set_target_properties(ap_image PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(ap_image PRIVATE windowscodecs ole32 bcrypt)

add_library(ap_geom STATIC
    "${AP_SRC}/geometry/camera.cpp"
    "${AP_SRC}/geometry/se3.cpp"
    "${AP_SRC}/geometry/synthetic.cpp"
    "${AP_SRC}/geometry/sweep.cpp"
    "${AP_SRC}/geometry/stereo_prior.cpp"
    "${AP_SRC}/geometry/patchmatch.cpp"
    "${AP_SRC}/geometry/fusion.cpp"
    "${AP_SRC}/geometry/surface_refine.cpp"
    "${AP_SRC}/geometry/surface_placement.cpp"
    "${AP_SRC}/geometry/depth_consensus.cpp"
    "${AP_SRC}/geometry/component_support.cpp"
    "${AP_SRC}/geometry/mesh_orient.cpp"
    "${AP_SRC}/geometry/ply.cpp"
    "${AP_SRC}/geometry/analytic_field.cpp"
    "${AP_SRC}/geometry/texture.cpp"
    "${AP_SRC}/geometry/bvh.cpp"
    "${AP_SRC}/geometry/bake.cpp"
    "${AP_SRC}/geometry/glb.cpp"
    "${AP_SRC}/geometry/raster.cpp"
    "${AP_SRC}/geometry/metrics.cpp"
    "${AP_SRC}/geometry/atlas.cpp"
    "${AP_SRC}/geometry/marching_cubes.cpp"
    "${AP_SRC}/geometry/mesh_audit.cpp")
target_compile_features(ap_geom PUBLIC cxx_std_20)
target_include_directories(ap_geom PUBLIC "${AP_SRC}")
set_target_properties(ap_geom PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(ap_geom PRIVATE ap_image)

add_executable(atlas_perf_probe
    "${CMAKE_CURRENT_SOURCE_DIR}/atlas_perf_probe.cpp"
    "${AP_SRC}/app/surface_export.cpp")
set_target_properties(atlas_perf_probe PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(atlas_perf_probe PRIVATE cxx_std_20)
target_include_directories(atlas_perf_probe PRIVATE "${AP_SRC}")
target_link_libraries(atlas_perf_probe PRIVATE ap_geom ap_image psapi)
