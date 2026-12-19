# W104 isolated CPU atlas correctness experiment (evaluation only).
#
# Standalone CMake project. It builds two geometry libraries that are
# identical except for ONE translation unit:
#   w104_geom_base  production src/geometry/atlas.cpp
#   w104_geom_cand  tools/w104_overlay/geometry/atlas.cpp (a generated copy
#                   of the production atlas.cpp plus the W104 within-chart
#                   positive-area overlap detection in chart acceptance,
#                   merge, a post-pack float32 safety net and validateAtlas)
# Everything else (marching_cubes, mesh_audit, bake, metrics, ply, ...)
# is the production source, and the two probe executables share one source
# file, one CMake configuration and one compiler invocation shape. The
# paired comparison therefore isolates the atlas.cpp overlay and nothing
# else. Production bakeTexture / evaluateTexture / measureViewVisibility /
# buildAtlas / buildAtlasCompact / validateAtlas / readPly are called
# unmodified from both libraries. CPU only: no GPU/SYCL/DirectX dependency
# (windowscodecs/ole32/bcrypt come from the production image library, psapi
# is used by the probe only to read its own peak working set).
cmake_minimum_required(VERSION 3.25)
project(w104_integration LANGUAGES CXX)

get_filename_component(W104_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(W104_SRC "${W104_REPO}/src")
set(W104_OVERLAY_ATLAS "${W104_REPO}/tools/w104_overlay/geometry/atlas.cpp")

if(NOT WIN32)
    message(FATAL_ERROR "W104 integration build is Windows/MSVC only")
endif()

# --- Production image library (linked by both geometry variants) ----------
add_library(w104_image STATIC
    "${W104_SRC}/image/color.cpp"
    "${W104_SRC}/image/decode.cpp"
    "${W104_SRC}/image/orientation.cpp"
    "${W104_SRC}/image/pyramid.cpp"
    "${W104_SRC}/image/tile_cache.cpp"
    "${W104_SRC}/image/encode.cpp")
target_compile_features(w104_image PUBLIC cxx_std_20)
target_include_directories(w104_image PUBLIC "${W104_SRC}")
set_target_properties(w104_image PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w104_image PRIVATE windowscodecs ole32 bcrypt)

# --- Production geometry TUs shared by both variants (atlas.cpp excluded) -
set(W104_GEOM_COMMON
    "${W104_SRC}/geometry/camera.cpp"
    "${W104_SRC}/geometry/se3.cpp"
    "${W104_SRC}/geometry/synthetic.cpp"
    "${W104_SRC}/geometry/sweep.cpp"
    "${W104_SRC}/geometry/stereo_prior.cpp"
    "${W104_SRC}/geometry/patchmatch.cpp"
    "${W104_SRC}/geometry/fusion.cpp"
    "${W104_SRC}/geometry/surface_refine.cpp"
    "${W104_SRC}/geometry/surface_placement.cpp"
    "${W104_SRC}/geometry/depth_consensus.cpp"
    "${W104_SRC}/geometry/component_support.cpp"
    "${W104_SRC}/geometry/mesh_orient.cpp"
    "${W104_SRC}/geometry/ply.cpp"
    "${W104_SRC}/geometry/analytic_field.cpp"
    "${W104_SRC}/geometry/texture.cpp"
    "${W104_SRC}/geometry/bvh.cpp"
    "${W104_SRC}/geometry/bake.cpp"
    "${W104_SRC}/geometry/glb.cpp"
    "${W104_SRC}/geometry/raster.cpp"
    "${W104_SRC}/geometry/metrics.cpp"
    "${W104_SRC}/geometry/marching_cubes.cpp"
    "${W104_SRC}/geometry/mesh_audit.cpp")

add_library(w104_geom_base STATIC
    ${W104_GEOM_COMMON}
    "${W104_SRC}/geometry/atlas.cpp")
target_compile_features(w104_geom_base PUBLIC cxx_std_20)
target_include_directories(w104_geom_base PUBLIC "${W104_SRC}")
set_target_properties(w104_geom_base PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w104_geom_base PRIVATE w104_image)

add_library(w104_geom_cand STATIC
    ${W104_GEOM_COMMON}
    "${W104_OVERLAY_ATLAS}")
target_compile_features(w104_geom_cand PUBLIC cxx_std_20)
target_include_directories(w104_geom_cand PUBLIC "${W104_SRC}")
set_target_properties(w104_geom_cand PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w104_geom_cand PRIVATE w104_image)

foreach(_variant base cand)
    add_executable(w104_probe_${_variant} "${CMAKE_CURRENT_SOURCE_DIR}/w104_probe.cpp")
    set_target_properties(w104_probe_${_variant} PROPERTIES CXX_EXTENSIONS OFF
        OUTPUT_NAME w104_probe_${_variant})
    target_compile_features(w104_probe_${_variant} PRIVATE cxx_std_20)
    target_link_libraries(w104_probe_${_variant} PRIVATE
        w104_geom_${_variant} w104_image psapi)
endforeach()
