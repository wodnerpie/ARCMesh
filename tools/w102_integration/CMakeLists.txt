# W102 isolated CPU synthetic feasibility probe (evaluation only).
#
# Four executables from one probe source (tools/w102_integration/
# w102_probe.cpp, based on the W101 probe by copy):
#   w102_probe_base         links production src/geometry/bake.cpp
#   w102_probe_overlay      links the W101 overlay by reference
#                           (tools/w101_integration/overlay/geometry/
#                           bake.cpp, unedited)
#   w102_probe_base_instr   links instr_base/geometry/bake.cpp
#                           (production copy + instrumentation hunks)
#   w102_probe_overlay_instr links instr_overlay/geometry/bake.cpp
#                           (W101 overlay copy + identical hunks)
# Every other production TU is the unchanged common geometry/image
# source set (production marching_cubes and mesh_audit variants, as in
# the W65/W101 baseline geometry library, minus bake.cpp which is
# supplied per variant). The probe itself ray-renders its source
# views with its own BVH, builds the one fixed geometry-only atlas,
# runs the variant bake (pre-seam and seam), and emits the census/
# parity/tap/strict-footprint records. No GLB export, no GPU/SYCL/
# DirectX dependency.
cmake_minimum_required(VERSION 3.25)
project(w102_integration LANGUAGES CXX)

get_filename_component(W102_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(W102_SRC "${W102_REPO}/src")

if(NOT WIN32)
    message(FATAL_ERROR "W102 integration build is Windows/MSVC only")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- Production image library (pyramid + PNG helpers; CPU only) -------
add_library(w102_image STATIC
    "${W102_SRC}/image/color.cpp"
    "${W102_SRC}/image/decode.cpp"
    "${W102_SRC}/image/orientation.cpp"
    "${W102_SRC}/image/pyramid.cpp"
    "${W102_SRC}/image/tile_cache.cpp"
    "${W102_SRC}/image/encode.cpp")
target_compile_features(w102_image PUBLIC cxx_std_20)
target_include_directories(w102_image PUBLIC "${W102_SRC}")
set_target_properties(w102_image PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w102_image PRIVATE windowscodecs ole32 bcrypt)

# --- Shared production geometry TUs (everything except bake.cpp) -------
set(W102_GEOM_COMMON
    "${W102_SRC}/geometry/camera.cpp"
    "${W102_SRC}/geometry/se3.cpp"
    "${W102_SRC}/geometry/synthetic.cpp"
    "${W102_SRC}/geometry/sweep.cpp"
    "${W102_SRC}/geometry/stereo_prior.cpp"
    "${W102_SRC}/geometry/patchmatch.cpp"
    "${W102_SRC}/geometry/fusion.cpp"
    "${W102_SRC}/geometry/marching_cubes.cpp"
    "${W102_SRC}/geometry/surface_refine.cpp"
    "${W102_SRC}/geometry/surface_placement.cpp"
    "${W102_SRC}/geometry/depth_consensus.cpp"
    "${W102_SRC}/geometry/component_support.cpp"
    "${W102_SRC}/geometry/mesh_orient.cpp"
    "${W102_SRC}/geometry/ply.cpp"
    "${W102_SRC}/geometry/analytic_field.cpp"
    "${W102_SRC}/geometry/texture.cpp"
    "${W102_SRC}/geometry/bvh.cpp"
    "${W102_SRC}/geometry/atlas.cpp"
    "${W102_SRC}/geometry/raster.cpp"
    "${W102_SRC}/geometry/metrics.cpp"
    "${W102_SRC}/geometry/mesh_audit.cpp")
add_library(w102_geom_common STATIC ${W102_GEOM_COMMON})
target_compile_features(w102_geom_common PUBLIC cxx_std_20)
target_include_directories(w102_geom_common PUBLIC "${W102_SRC}")
set_target_properties(w102_geom_common PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w102_geom_common PRIVATE w102_image)

# --- Per-variant bake.cpp ------------------------------------------------
add_library(w102_bake_base STATIC "${W102_SRC}/geometry/bake.cpp")
target_compile_features(w102_bake_base PUBLIC cxx_std_20)
target_include_directories(w102_bake_base PUBLIC "${W102_SRC}")
set_target_properties(w102_bake_base PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w102_bake_base PRIVATE w102_image w102_geom_common)

add_library(w102_bake_overlay STATIC
    "${W102_REPO}/tools/w101_integration/overlay/geometry/bake.cpp")
target_compile_features(w102_bake_overlay PUBLIC cxx_std_20)
target_include_directories(w102_bake_overlay PUBLIC "${W102_SRC}")
set_target_properties(w102_bake_overlay PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w102_bake_overlay PRIVATE w102_image w102_geom_common)

add_library(w102_bake_base_instr STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/instr_base/geometry/bake.cpp")
target_compile_features(w102_bake_base_instr PUBLIC cxx_std_20)
target_include_directories(w102_bake_base_instr PUBLIC "${W102_SRC}")
set_target_properties(w102_bake_base_instr PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w102_bake_base_instr PRIVATE w102_image w102_geom_common)

add_library(w102_bake_overlay_instr STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/instr_overlay/geometry/bake.cpp")
target_compile_features(w102_bake_overlay_instr PUBLIC cxx_std_20)
target_include_directories(w102_bake_overlay_instr PUBLIC "${W102_SRC}")
set_target_properties(w102_bake_overlay_instr PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w102_bake_overlay_instr PRIVATE w102_image w102_geom_common)

# --- Probe executables (one source, variant selected at build time) ----
foreach(_variant IN ITEMS base overlay base_instr overlay_instr)
    if(_variant STREQUAL "base")
        set(_vnum 0)
        set(_bake w102_bake_base)
    elseif(_variant STREQUAL "overlay")
        set(_vnum 1)
        set(_bake w102_bake_overlay)
    elseif(_variant STREQUAL "base_instr")
        set(_vnum 2)
        set(_bake w102_bake_base_instr)
    else()
        set(_vnum 3)
        set(_bake w102_bake_overlay_instr)
    endif()
    add_executable(w102_probe_${_variant} "${CMAKE_CURRENT_SOURCE_DIR}/w102_probe.cpp")
    set_target_properties(w102_probe_${_variant} PROPERTIES CXX_EXTENSIONS OFF
        OUTPUT_NAME w102_probe_${_variant})
    target_compile_features(w102_probe_${_variant} PRIVATE cxx_std_20)
    target_compile_definitions(w102_probe_${_variant} PRIVATE W102_VARIANT=${_vnum})
    target_link_libraries(w102_probe_${_variant} PRIVATE
        w102_geom_common ${_bake} w102_image)
endforeach()
