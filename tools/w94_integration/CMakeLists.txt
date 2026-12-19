# W94 isolated opt-in native Windows CPU probe (evaluation only).
#
# Builds ONE production variant (no overlay): the probe links the actual
# production src/geometry/glb.cpp (via the production geometry TU list) and
# the unmodified production src/app/surface_export.cpp, and drives
# exportGlbChecked / validateGlb / readGlbGeometry from tools/w94_* specs.
# It also builds cleanup-disabled generated copies of the affected repo
# geometry suites (atlas/bake/glb/raster) using the unchanged
# tools/w65_make_test_copies.py generation step into the build tree.
# No GPU/SYCL/DirectX dependency is introduced.
cmake_minimum_required(VERSION 3.25)
project(w94_integration LANGUAGES CXX)

get_filename_component(W94_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT WIN32)
    message(FATAL_ERROR "W94 integration build is Windows/MSVC only")
endif()

# --- Production image library (GLB PNG embedding; CPU only) ----------------
add_library(w94_image STATIC
    "${W94_REPO}/src/image/color.cpp"
    "${W94_REPO}/src/image/decode.cpp"
    "${W94_REPO}/src/image/orientation.cpp"
    "${W94_REPO}/src/image/pyramid.cpp"
    "${W94_REPO}/src/image/tile_cache.cpp"
    "${W94_REPO}/src/image/encode.cpp")
set_target_properties(w94_image PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w94_image)
target_compile_features(w94_image PUBLIC cxx_std_20)
target_include_directories(w94_image PUBLIC "${W94_REPO}/src")
target_link_libraries(w94_image PRIVATE windowscodecs ole32 bcrypt)

# --- Production geometry library (exact production TU list) ----------------
add_library(w94_geom STATIC
    "${W94_REPO}/src/geometry/camera.cpp"
    "${W94_REPO}/src/geometry/se3.cpp"
    "${W94_REPO}/src/geometry/synthetic.cpp"
    "${W94_REPO}/src/geometry/sweep.cpp"
    "${W94_REPO}/src/geometry/stereo_prior.cpp"
    "${W94_REPO}/src/geometry/patchmatch.cpp"
    "${W94_REPO}/src/geometry/fusion.cpp"
    "${W94_REPO}/src/geometry/marching_cubes.cpp"
    "${W94_REPO}/src/geometry/surface_refine.cpp"
    "${W94_REPO}/src/geometry/surface_placement.cpp"
    "${W94_REPO}/src/geometry/depth_consensus.cpp"
    "${W94_REPO}/src/geometry/mesh_audit.cpp"
    "${W94_REPO}/src/geometry/component_support.cpp"
    "${W94_REPO}/src/geometry/mesh_orient.cpp"
    "${W94_REPO}/src/geometry/ply.cpp"
    "${W94_REPO}/src/geometry/analytic_field.cpp"
    "${W94_REPO}/src/geometry/texture.cpp"
    "${W94_REPO}/src/geometry/bvh.cpp"
    "${W94_REPO}/src/geometry/atlas.cpp"
    "${W94_REPO}/src/geometry/bake.cpp"
    "${W94_REPO}/src/geometry/glb.cpp"
    "${W94_REPO}/src/geometry/raster.cpp"
    "${W94_REPO}/src/geometry/metrics.cpp")
set_target_properties(w94_geom PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w94_geom)
target_compile_features(w94_geom PUBLIC cxx_std_20)
target_include_directories(w94_geom PUBLIC "${W94_REPO}/src")
target_link_libraries(w94_geom PRIVATE w94_image)

# --- Actual production application export TU, unmodified -------------------
add_library(w94_surface_export STATIC "${W94_REPO}/src/app/surface_export.cpp")
set_target_properties(w94_surface_export PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w94_surface_export)
target_compile_features(w94_surface_export PRIVATE cxx_std_20)
target_include_directories(w94_surface_export PRIVATE "${W94_REPO}/src")

# --- Production probe --------------------------------------------------------
add_executable(w94_probe "${CMAKE_CURRENT_SOURCE_DIR}/w94_probe.cpp")
set_target_properties(w94_probe PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w94_probe)
target_compile_features(w94_probe PRIVATE cxx_std_20)
target_include_directories(w94_probe PRIVATE "${W94_REPO}/src/app")
target_link_libraries(w94_probe PRIVATE w94_surface_export w94_geom w94_image)

# --- Cleanup-disabled generated copies of affected repo suites --------------
find_program(W94_PYTHON NAMES python python3)
if(NOT W94_PYTHON)
    message(FATAL_ERROR "python interpreter not found (needed to generate W94 test copies)")
endif()
set(W94_GEN_DIR "${CMAKE_BINARY_DIR}/generated-tests")
execute_process(
    COMMAND "${W94_PYTHON}" "${W94_REPO}/tools/w65_make_test_copies.py"
            --repo "${W94_REPO}" --out "${W94_GEN_DIR}"
            --log "${CMAKE_BINARY_DIR}/generated-tests.diff.log"
    RESULT_VARIABLE _w94_gen_rc OUTPUT_VARIABLE _w94_gen_out ERROR_VARIABLE _w94_gen_err)
message(STATUS "w94 generated test copies: ${_w94_gen_out}${_w94_gen_err}")
if(NOT _w94_gen_rc EQUAL 0)
    message(FATAL_ERROR "w65_make_test_copies.py failed with ${_w94_gen_rc}")
endif()

foreach(_mod atlas bake glb raster)
    add_executable(w94_${_mod}_tests_copy "${W94_GEN_DIR}/${_mod}_tests.cpp")
    set_target_properties(w94_${_mod}_tests_copy PROPERTIES CXX_EXTENSIONS OFF
        OUTPUT_NAME w94_${_mod}_tests_copy)
    target_compile_features(w94_${_mod}_tests_copy PRIVATE cxx_std_20)
    target_include_directories(w94_${_mod}_tests_copy PRIVATE "${W94_REPO}/tests")
    target_link_libraries(w94_${_mod}_tests_copy PRIVATE w94_geom w94_image)
endforeach()
