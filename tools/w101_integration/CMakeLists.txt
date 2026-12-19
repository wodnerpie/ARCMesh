# W101 isolated CPU synthetic AW-fallback probe (evaluation only).
#
# Two executables from one probe source: w101_probe_base links the
# exact production src/geometry/bake.cpp and w101_probe_overlay links
# the isolated overlay copy (tools/w101_integration/overlay/geometry/
# bake.cpp, production copy plus the two frozen AW-fallback hunks).
# Every other production TU is the unchanged common geometry/image
# source set (production marching_cubes and mesh_audit variants, as in
# the W65 baseline geometry library, minus bake.cpp which is supplied
# per variant). The probe itself ray-renders its source views with its
# own BVH, builds the one fixed geometry-only atlas, runs the variant
# bake (pre-seam and seam), and emits the census/parity/tap records.
# No GLB export, no GPU/SYCL/DirectX dependency.
cmake_minimum_required(VERSION 3.25)
project(w101_integration LANGUAGES CXX)

get_filename_component(W101_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(W101_SRC "${W101_REPO}/src")

if(NOT WIN32)
    message(FATAL_ERROR "W101 integration build is Windows/MSVC only")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- Production image library (pyramid + PNG helpers; CPU only) -------
add_library(w101_image STATIC
    "${W101_SRC}/image/color.cpp"
    "${W101_SRC}/image/decode.cpp"
    "${W101_SRC}/image/orientation.cpp"
    "${W101_SRC}/image/pyramid.cpp"
    "${W101_SRC}/image/tile_cache.cpp"
    "${W101_SRC}/image/encode.cpp")
target_compile_features(w101_image PUBLIC cxx_std_20)
target_include_directories(w101_image PUBLIC "${W101_SRC}")
set_target_properties(w101_image PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w101_image PRIVATE windowscodecs ole32 bcrypt)

# --- Shared production geometry TUs (everything except bake.cpp) -------
set(W101_GEOM_COMMON
    "${W101_SRC}/geometry/camera.cpp"
    "${W101_SRC}/geometry/se3.cpp"
    "${W101_SRC}/geometry/synthetic.cpp"
    "${W101_SRC}/geometry/sweep.cpp"
    "${W101_SRC}/geometry/stereo_prior.cpp"
    "${W101_SRC}/geometry/patchmatch.cpp"
    "${W101_SRC}/geometry/fusion.cpp"
    "${W101_SRC}/geometry/marching_cubes.cpp"
    "${W101_SRC}/geometry/surface_refine.cpp"
    "${W101_SRC}/geometry/surface_placement.cpp"
    "${W101_SRC}/geometry/depth_consensus.cpp"
    "${W101_SRC}/geometry/component_support.cpp"
    "${W101_SRC}/geometry/mesh_orient.cpp"
    "${W101_SRC}/geometry/ply.cpp"
    "${W101_SRC}/geometry/analytic_field.cpp"
    "${W101_SRC}/geometry/texture.cpp"
    "${W101_SRC}/geometry/bvh.cpp"
    "${W101_SRC}/geometry/atlas.cpp"
    "${W101_SRC}/geometry/raster.cpp"
    "${W101_SRC}/geometry/metrics.cpp"
    "${W101_SRC}/geometry/mesh_audit.cpp")
add_library(w101_geom_common STATIC ${W101_GEOM_COMMON})
target_compile_features(w101_geom_common PUBLIC cxx_std_20)
target_include_directories(w101_geom_common PUBLIC "${W101_SRC}")
set_target_properties(w101_geom_common PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w101_geom_common PRIVATE w101_image)

# --- Per-variant bake.cpp ------------------------------------------------
add_library(w101_bake_base STATIC "${W101_SRC}/geometry/bake.cpp")
target_compile_features(w101_bake_base PUBLIC cxx_std_20)
target_include_directories(w101_bake_base PUBLIC "${W101_SRC}")
set_target_properties(w101_bake_base PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w101_bake_base PRIVATE w101_image w101_geom_common)

add_library(w101_bake_overlay STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/overlay/geometry/bake.cpp")
target_compile_features(w101_bake_overlay PUBLIC cxx_std_20)
target_include_directories(w101_bake_overlay PUBLIC "${W101_SRC}")
set_target_properties(w101_bake_overlay PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w101_bake_overlay PRIVATE w101_image w101_geom_common)

# --- Probe executables (one source, variant selected at build time) ----
foreach(_variant base overlay)
    if(_variant STREQUAL "base")
        set(_vnum 0)
        set(_bake w101_bake_base)
    else()
        set(_vnum 1)
        set(_bake w101_bake_overlay)
    endif()
    add_executable(w101_probe_${_variant} "${CMAKE_CURRENT_SOURCE_DIR}/w101_probe.cpp")
    set_target_properties(w101_probe_${_variant} PROPERTIES CXX_EXTENSIONS OFF
        OUTPUT_NAME w101_probe_${_variant})
    target_compile_features(w101_probe_${_variant} PRIVATE cxx_std_20)
    target_compile_definitions(w101_probe_${_variant} PRIVATE W101_VARIANT=${_vnum})
    target_link_libraries(w101_probe_${_variant} PRIVATE
        w101_geom_common ${_bake} w101_image)
endforeach()
