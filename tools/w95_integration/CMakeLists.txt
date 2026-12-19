# W95 isolated baseline-vs-candidate production-path probe (evaluation only).
#
# One probe source is linked twice against the SAME current production
# geometry/image libraries (including the W94 glb.cpp): w95_probe_base links
# the preserved pre-W95 src/app/surface_export.cpp, w95_probe_cand links the
# current production src/app/surface_export.cpp. Both drive the real
# exportGlbChecked seam; there is no overlay in either variant. The harness
# also builds cleanup-disabled generated copies of the relevant repo suites
# (atlas/bake/glb/raster/mesh_orient) via the unchanged
# tools/w65_make_test_copies.py. No GPU/SYCL/DirectX dependency is introduced.
cmake_minimum_required(VERSION 3.25)
project(w95_integration LANGUAGES CXX)

get_filename_component(W95_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT WIN32)
    message(FATAL_ERROR "W95 integration build is Windows/MSVC only")
endif()

set(W95_BASELINE_SURFACE_EXPORT "D:/ARCMesh/W95-20261213-010238/preserved/src/app/surface_export.cpp"
    CACHE FILEPATH "Preserved pre-W95 surface_export.cpp (baseline variant)")
if(NOT EXISTS "${W95_BASELINE_SURFACE_EXPORT}")
    message(FATAL_ERROR "W95 baseline surface_export not found: ${W95_BASELINE_SURFACE_EXPORT}")
endif()

# --- Production image library (GLB PNG embedding; CPU only) ----------------
add_library(w95_image STATIC
    "${W95_REPO}/src/image/color.cpp"
    "${W95_REPO}/src/image/decode.cpp"
    "${W95_REPO}/src/image/orientation.cpp"
    "${W95_REPO}/src/image/pyramid.cpp"
    "${W95_REPO}/src/image/tile_cache.cpp"
    "${W95_REPO}/src/image/encode.cpp")
set_target_properties(w95_image PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w95_image)
target_compile_features(w95_image PUBLIC cxx_std_20)
target_include_directories(w95_image PUBLIC "${W95_REPO}/src")
target_link_libraries(w95_image PRIVATE windowscodecs ole32 bcrypt)

# --- Production geometry library (exact production TU list) ----------------
add_library(w95_geom STATIC
    "${W95_REPO}/src/geometry/camera.cpp"
    "${W95_REPO}/src/geometry/se3.cpp"
    "${W95_REPO}/src/geometry/synthetic.cpp"
    "${W95_REPO}/src/geometry/sweep.cpp"
    "${W95_REPO}/src/geometry/stereo_prior.cpp"
    "${W95_REPO}/src/geometry/patchmatch.cpp"
    "${W95_REPO}/src/geometry/fusion.cpp"
    "${W95_REPO}/src/geometry/marching_cubes.cpp"
    "${W95_REPO}/src/geometry/surface_refine.cpp"
    "${W95_REPO}/src/geometry/surface_placement.cpp"
    "${W95_REPO}/src/geometry/depth_consensus.cpp"
    "${W95_REPO}/src/geometry/mesh_audit.cpp"
    "${W95_REPO}/src/geometry/component_support.cpp"
    "${W95_REPO}/src/geometry/mesh_orient.cpp"
    "${W95_REPO}/src/geometry/ply.cpp"
    "${W95_REPO}/src/geometry/analytic_field.cpp"
    "${W95_REPO}/src/geometry/texture.cpp"
    "${W95_REPO}/src/geometry/bvh.cpp"
    "${W95_REPO}/src/geometry/atlas.cpp"
    "${W95_REPO}/src/geometry/bake.cpp"
    "${W95_REPO}/src/geometry/glb.cpp"
    "${W95_REPO}/src/geometry/raster.cpp"
    "${W95_REPO}/src/geometry/metrics.cpp")
set_target_properties(w95_geom PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w95_geom)
target_compile_features(w95_geom PUBLIC cxx_std_20)
target_include_directories(w95_geom PUBLIC "${W95_REPO}/src")
target_link_libraries(w95_geom PRIVATE w95_image)

# --- The two surface_export variants (only the split repair differs) -------
add_library(w95_surface_export_base STATIC
    "${W95_BASELINE_SURFACE_EXPORT}" "${W95_REPO}/src/app/surface_export.h")
set_target_properties(w95_surface_export_base PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w95_surface_export_base)
target_compile_features(w95_surface_export_base PRIVATE cxx_std_20)
target_include_directories(w95_surface_export_base PRIVATE "${W95_REPO}/src" "${W95_REPO}/src/app")

add_library(w95_surface_export_cand STATIC
    "${W95_REPO}/src/app/surface_export.cpp" "${W95_REPO}/src/app/surface_export.h")
set_target_properties(w95_surface_export_cand PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w95_surface_export_cand)
target_compile_features(w95_surface_export_cand PRIVATE cxx_std_20)
target_include_directories(w95_surface_export_cand PRIVATE "${W95_REPO}/src" "${W95_REPO}/src/app")

# --- Probes (one source, two links) -----------------------------------------
add_executable(w95_probe_base "${CMAKE_CURRENT_SOURCE_DIR}/w95_probe.cpp")
set_target_properties(w95_probe_base PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w95_probe_base)
target_compile_features(w95_probe_base PRIVATE cxx_std_20)
target_compile_definitions(w95_probe_base PRIVATE W95_CANDIDATE=0)
target_include_directories(w95_probe_base PRIVATE "${W95_REPO}/src/app")
target_link_libraries(w95_probe_base PRIVATE w95_surface_export_base w95_geom w95_image)

add_executable(w95_probe_cand "${CMAKE_CURRENT_SOURCE_DIR}/w95_probe.cpp")
set_target_properties(w95_probe_cand PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w95_probe_cand)
target_compile_features(w95_probe_cand PRIVATE cxx_std_20)
target_compile_definitions(w95_probe_cand PRIVATE W95_CANDIDATE=1)
target_include_directories(w95_probe_cand PRIVATE "${W95_REPO}/src/app")
target_link_libraries(w95_probe_cand PRIVATE w95_surface_export_cand w95_geom w95_image)

# --- Cleanup-disabled generated copies of relevant repo suites --------------
find_program(W95_PYTHON NAMES python python3)
if(NOT W95_PYTHON)
    message(FATAL_ERROR "python interpreter not found (needed to generate W95 test copies)")
endif()
set(W95_GEN_DIR "${CMAKE_BINARY_DIR}/generated-tests")
execute_process(
    COMMAND "${W95_PYTHON}" "${W95_REPO}/tools/w65_make_test_copies.py"
            --repo "${W95_REPO}" --out "${W95_GEN_DIR}"
            --log "${CMAKE_BINARY_DIR}/generated-tests.diff.log"
    RESULT_VARIABLE _w95_gen_rc OUTPUT_VARIABLE _w95_gen_out ERROR_VARIABLE _w95_gen_err)
message(STATUS "w95 generated test copies: ${_w95_gen_out}${_w95_gen_err}")
if(NOT _w95_gen_rc EQUAL 0)
    message(FATAL_ERROR "w65_make_test_copies.py failed with ${_w95_gen_rc}")
endif()

foreach(_mod atlas bake glb raster mesh_orient)
    add_executable(w95_${_mod}_tests_copy "${W95_GEN_DIR}/${_mod}_tests.cpp")
    set_target_properties(w95_${_mod}_tests_copy PROPERTIES CXX_EXTENSIONS OFF
        OUTPUT_NAME w95_${_mod}_tests_copy)
    target_compile_features(w95_${_mod}_tests_copy PRIVATE cxx_std_20)
    target_include_directories(w95_${_mod}_tests_copy PRIVATE "${W95_REPO}/tests")
    target_link_libraries(w95_${_mod}_tests_copy PRIVATE w95_geom w95_image)
endforeach()
