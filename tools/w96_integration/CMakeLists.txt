# W96 isolated baseline-vs-candidate production-path probe (evaluation only).
#
# One probe source is linked twice against the SAME current production
# geometry/image libraries (including the W96 glb.cpp): w96_probe_base links
# the preserved pre-W96 (W95) src/app/surface_export.cpp, w96_probe_cand links
# the current production src/app/surface_export.cpp. Both drive the real
# exportGlbChecked seam; there is no overlay in either variant. writeGlb is
# unchanged by W96, so baseline/candidate export bytes are directly comparable;
# validateGlb in both binaries is the new full-scan validator, and the old
# first-64 expectation is supplied by the python oracle. The harness also
# builds cleanup-disabled generated copies of the relevant repo suites
# (atlas/bake/glb/raster/mesh_orient) via the unchanged
# tools/w65_make_test_copies.py. No GPU/SYCL/DirectX dependency is introduced.
cmake_minimum_required(VERSION 3.25)
project(w96_integration LANGUAGES CXX)

get_filename_component(W96_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT WIN32)
    message(FATAL_ERROR "W96 integration build is Windows/MSVC only")
endif()

set(W96_BASELINE_SURFACE_EXPORT "D:/ARCMesh/W96-20261213-012554/preserved/src/app/surface_export.cpp"
    CACHE FILEPATH "Preserved pre-W96 (W95) surface_export.cpp (baseline variant)")
if(NOT EXISTS "${W96_BASELINE_SURFACE_EXPORT}")
    message(FATAL_ERROR "W96 baseline surface_export not found: ${W96_BASELINE_SURFACE_EXPORT}")
endif()

# --- Production image library (GLB PNG embedding; CPU only) ----------------
add_library(w96_image STATIC
    "${W96_REPO}/src/image/color.cpp"
    "${W96_REPO}/src/image/decode.cpp"
    "${W96_REPO}/src/image/orientation.cpp"
    "${W96_REPO}/src/image/pyramid.cpp"
    "${W96_REPO}/src/image/tile_cache.cpp"
    "${W96_REPO}/src/image/encode.cpp")
set_target_properties(w96_image PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w96_image)
target_compile_features(w96_image PUBLIC cxx_std_20)
target_include_directories(w96_image PUBLIC "${W96_REPO}/src")
target_link_libraries(w96_image PRIVATE windowscodecs ole32 bcrypt)

# --- Production geometry library (exact production TU list) ----------------
add_library(w96_geom STATIC
    "${W96_REPO}/src/geometry/camera.cpp"
    "${W96_REPO}/src/geometry/se3.cpp"
    "${W96_REPO}/src/geometry/synthetic.cpp"
    "${W96_REPO}/src/geometry/sweep.cpp"
    "${W96_REPO}/src/geometry/stereo_prior.cpp"
    "${W96_REPO}/src/geometry/patchmatch.cpp"
    "${W96_REPO}/src/geometry/fusion.cpp"
    "${W96_REPO}/src/geometry/marching_cubes.cpp"
    "${W96_REPO}/src/geometry/surface_refine.cpp"
    "${W96_REPO}/src/geometry/surface_placement.cpp"
    "${W96_REPO}/src/geometry/depth_consensus.cpp"
    "${W96_REPO}/src/geometry/mesh_audit.cpp"
    "${W96_REPO}/src/geometry/component_support.cpp"
    "${W96_REPO}/src/geometry/mesh_orient.cpp"
    "${W96_REPO}/src/geometry/ply.cpp"
    "${W96_REPO}/src/geometry/analytic_field.cpp"
    "${W96_REPO}/src/geometry/texture.cpp"
    "${W96_REPO}/src/geometry/bvh.cpp"
    "${W96_REPO}/src/geometry/atlas.cpp"
    "${W96_REPO}/src/geometry/bake.cpp"
    "${W96_REPO}/src/geometry/glb.cpp"
    "${W96_REPO}/src/geometry/raster.cpp"
    "${W96_REPO}/src/geometry/metrics.cpp")
set_target_properties(w96_geom PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w96_geom)
target_compile_features(w96_geom PUBLIC cxx_std_20)
target_include_directories(w96_geom PUBLIC "${W96_REPO}/src")
target_link_libraries(w96_geom PRIVATE w96_image)

# --- The two surface_export variants (only the capacity preflight differs) --
add_library(w96_surface_export_base STATIC
    "${W96_BASELINE_SURFACE_EXPORT}" "${W96_REPO}/src/app/surface_export.h")
set_target_properties(w96_surface_export_base PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w96_surface_export_base)
target_compile_features(w96_surface_export_base PRIVATE cxx_std_20)
target_include_directories(w96_surface_export_base PRIVATE "${W96_REPO}/src" "${W96_REPO}/src/app")

add_library(w96_surface_export_cand STATIC
    "${W96_REPO}/src/app/surface_export.cpp" "${W96_REPO}/src/app/surface_export.h")
set_target_properties(w96_surface_export_cand PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w96_surface_export_cand)
target_compile_features(w96_surface_export_cand PRIVATE cxx_std_20)
target_include_directories(w96_surface_export_cand PRIVATE "${W96_REPO}/src" "${W96_REPO}/src/app")

# --- Probes (one source, two links) -----------------------------------------
add_executable(w96_probe_base "${CMAKE_CURRENT_SOURCE_DIR}/w96_probe.cpp")
set_target_properties(w96_probe_base PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w96_probe_base)
target_compile_features(w96_probe_base PRIVATE cxx_std_20)
target_compile_definitions(w96_probe_base PRIVATE W96_CANDIDATE=0)
target_include_directories(w96_probe_base PRIVATE "${W96_REPO}/src/app")
target_link_libraries(w96_probe_base PRIVATE w96_surface_export_base w96_geom w96_image)

add_executable(w96_probe_cand "${CMAKE_CURRENT_SOURCE_DIR}/w96_probe.cpp")
set_target_properties(w96_probe_cand PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w96_probe_cand)
target_compile_features(w96_probe_cand PRIVATE cxx_std_20)
target_compile_definitions(w96_probe_cand PRIVATE W96_CANDIDATE=1)
target_include_directories(w96_probe_cand PRIVATE "${W96_REPO}/src/app")
target_link_libraries(w96_probe_cand PRIVATE w96_surface_export_cand w96_geom w96_image)

# --- Cleanup-disabled generated copies of relevant repo suites --------------
find_program(W96_PYTHON NAMES python python3)
if(NOT W96_PYTHON)
    message(FATAL_ERROR "python interpreter not found (needed to generate W96 test copies)")
endif()
set(W96_GEN_DIR "${CMAKE_BINARY_DIR}/generated-tests")
execute_process(
    COMMAND "${W96_PYTHON}" "${W96_REPO}/tools/w65_make_test_copies.py"
            --repo "${W96_REPO}" --out "${W96_GEN_DIR}"
            --log "${CMAKE_BINARY_DIR}/generated-tests.diff.log"
    RESULT_VARIABLE _w96_gen_rc OUTPUT_VARIABLE _w96_gen_out ERROR_VARIABLE _w96_gen_err)
message(STATUS "w96 generated test copies: ${_w96_gen_out}${_w96_gen_err}")
if(NOT _w96_gen_rc EQUAL 0)
    message(FATAL_ERROR "w65_make_test_copies.py failed with ${_w96_gen_rc}")
endif()

foreach(_mod atlas bake glb raster mesh_orient)
    add_executable(w96_${_mod}_tests_copy "${W96_GEN_DIR}/${_mod}_tests.cpp")
    set_target_properties(w96_${_mod}_tests_copy PROPERTIES CXX_EXTENSIONS OFF
        OUTPUT_NAME w96_${_mod}_tests_copy)
    target_compile_features(w96_${_mod}_tests_copy PRIVATE cxx_std_20)
    target_include_directories(w96_${_mod}_tests_copy PRIVATE "${W96_REPO}/tests")
    target_link_libraries(w96_${_mod}_tests_copy PRIVATE w96_geom w96_image)
endforeach()
