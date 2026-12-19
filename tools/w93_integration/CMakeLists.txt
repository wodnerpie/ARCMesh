# W93 isolated opt-in native Windows CPU probe (evaluation only).
#
# Pulls the exact unchanged W66 stack (-> W65 stack) for the production
# geometry library (w65_geom_base, which contains the production glb TU),
# then builds:
#   w93_probe_prod  baseline probe: production surface_export TU +
#                   w65_geom_base (production writeGlb/validateGlb);
#   w93_probe_cand  candidate probe: the SAME probe source compiled with
#                   W93_CANDIDATE=1, linked against a geometry library
#                   built from the same production TUs EXCEPT glb.cpp,
#                   plus the ONE generated glb overlay TU produced at
#                   configure time by tools/w93_make_overlay.py into
#                   ${CMAKE_BINARY_DIR}/w93_generated_glb/glb.cpp
#                   (referenced-maximum writer width + reserved-value
#                   validator; every other line identical to production).
# The candidate additionally links the unchanged W92 overlay TU
# (tools/w92_integration/w92_overlay.cpp) by reference. No production
# source is modified; no GPU/SYCL/DirectX dependency is introduced.
cmake_minimum_required(VERSION 3.25)
project(w93_integration LANGUAGES CXX)

get_filename_component(W93_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT WIN32)
    message(FATAL_ERROR "W93 integration build is Windows/MSVC only")
endif()

# Exact unchanged W66 stack (which pulls in the exact unchanged W65 stack).
add_subdirectory("${W93_REPO}/tools/w66_integration" "${CMAKE_BINARY_DIR}/w66_integration")

# --- Generated glb overlay (configure-time, scratch/build dir only) -------
find_program(W93_PYTHON NAMES python python3)
if(NOT W93_PYTHON)
    message(FATAL_ERROR "python interpreter not found (needed to generate the W93 glb overlay)")
endif()
set(W93_GEN_DIR "${CMAKE_BINARY_DIR}/w93_generated_glb")
execute_process(
    COMMAND "${W93_PYTHON}" "${W93_REPO}/tools/w93_make_overlay.py"
            --src "${W93_REPO}/src/geometry/glb.cpp"
            --out "${W93_GEN_DIR}/glb.cpp"
            --log "${W93_GEN_DIR}/make_overlay.log"
    RESULT_VARIABLE _w93_gen_rc OUTPUT_VARIABLE _w93_gen_out ERROR_VARIABLE _w93_gen_err)
message(STATUS "w93 generated glb overlay: ${_w93_gen_out}${_w93_gen_err}")
if(NOT _w93_gen_rc EQUAL 0)
    message(FATAL_ERROR "w93_make_overlay.py failed with ${_w93_gen_rc}")
endif()

add_library(w93_glb_cand STATIC "${W93_GEN_DIR}/glb.cpp")
set_target_properties(w93_glb_cand PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w93_glb_cand)
target_compile_features(w93_glb_cand PRIVATE cxx_std_20)
target_include_directories(w93_glb_cand PRIVATE "${W93_REPO}/src")
target_link_libraries(w93_glb_cand PRIVATE w65_image)

# --- Production geometry TUs except glb.cpp (candidate library) -----------
# Identical list to w65_geom_base minus src/geometry/glb.cpp, plus the
# production marching_cubes/mesh_audit TUs exactly as w65_geom_base does.
set(W93_GEOM_NOGLB
    "${W93_REPO}/src/geometry/camera.cpp"
    "${W93_REPO}/src/geometry/se3.cpp"
    "${W93_REPO}/src/geometry/synthetic.cpp"
    "${W93_REPO}/src/geometry/sweep.cpp"
    "${W93_REPO}/src/geometry/stereo_prior.cpp"
    "${W93_REPO}/src/geometry/patchmatch.cpp"
    "${W93_REPO}/src/geometry/fusion.cpp"
    "${W93_REPO}/src/geometry/surface_refine.cpp"
    "${W93_REPO}/src/geometry/surface_placement.cpp"
    "${W93_REPO}/src/geometry/depth_consensus.cpp"
    "${W93_REPO}/src/geometry/component_support.cpp"
    "${W93_REPO}/src/geometry/mesh_orient.cpp"
    "${W93_REPO}/src/geometry/ply.cpp"
    "${W93_REPO}/src/geometry/analytic_field.cpp"
    "${W93_REPO}/src/geometry/texture.cpp"
    "${W93_REPO}/src/geometry/bvh.cpp"
    "${W93_REPO}/src/geometry/atlas.cpp"
    "${W93_REPO}/src/geometry/bake.cpp"
    "${W93_REPO}/src/geometry/raster.cpp"
    "${W93_REPO}/src/geometry/metrics.cpp"
    "${W93_REPO}/src/geometry/marching_cubes.cpp"
    "${W93_REPO}/src/geometry/mesh_audit.cpp")
add_library(w93_geom_nogl STATIC ${W93_GEOM_NOGLB})
set_target_properties(w93_geom_nogl PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w93_geom_nogl)
target_compile_features(w93_geom_nogl PRIVATE cxx_std_20)
target_include_directories(w93_geom_nogl PRIVATE "${W93_REPO}/src")
target_link_libraries(w93_geom_nogl PRIVATE w65_image)

# --- Actual production application export TU, unmodified -------------------
add_library(w93_surface_export STATIC "${W93_REPO}/src/app/surface_export.cpp")
set_target_properties(w93_surface_export PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w93_surface_export)
target_compile_features(w93_surface_export PRIVATE cxx_std_20)
target_include_directories(w93_surface_export PRIVATE "${W93_REPO}/src")

# --- Unchanged W92 overlay, by reference (evaluation only) -----------------
add_library(w93_overlay STATIC
    "${W93_REPO}/tools/w92_integration/w92_overlay.cpp"
    "${W93_REPO}/tools/w92_integration/w92_overlay.h")
set_target_properties(w93_overlay PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w93_overlay)
target_compile_features(w93_overlay PRIVATE cxx_std_20)
target_include_directories(w93_overlay PRIVATE "${W93_REPO}/src" "${W93_REPO}/tools/w92_integration")
target_link_libraries(w93_overlay PRIVATE w93_geom_nogl)

# --- Probes (one source, two variants) -------------------------------------
add_executable(w93_probe_prod "${CMAKE_CURRENT_SOURCE_DIR}/w93_probe.cpp")
set_target_properties(w93_probe_prod PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w93_probe_prod)
target_compile_features(w93_probe_prod PRIVATE cxx_std_20)
target_compile_definitions(w93_probe_prod PRIVATE W93_CANDIDATE=0)
target_include_directories(w93_probe_prod PRIVATE "${W93_REPO}/src/app" "${W93_REPO}/tools/w92_integration")
target_link_libraries(w93_probe_prod PRIVATE w93_surface_export w65_geom_base w65_image)

add_executable(w93_probe_cand "${CMAKE_CURRENT_SOURCE_DIR}/w93_probe.cpp")
set_target_properties(w93_probe_cand PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w93_probe_cand)
target_compile_features(w93_probe_cand PRIVATE cxx_std_20)
target_compile_definitions(w93_probe_cand PRIVATE W93_CANDIDATE=1)
target_include_directories(w93_probe_cand PRIVATE "${W93_REPO}/src/app" "${W93_REPO}/tools/w92_integration")
target_link_libraries(w93_probe_cand PRIVATE w93_surface_export w93_overlay w93_geom_nogl w93_glb_cand w65_image)
