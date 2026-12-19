# W65 isolated opt-in native integration build (evaluation only).
#
# Standalone CMake project: it does NOT include or modify the production
# build. It references the exact prior-variant sources in-tree (no copies
# of runner forks) and builds, in one configure:
#   candidate worker  tools/w63_runner.cpp (W62 streaming load via
#                     w62_stream_load.hpp, W63 compact orient via
#                     w63_bounded.hpp/w63_orient.hpp) linked with the
#                     W61 low-memory marching_cubes TU and the W64
#                     compact audit TU;
#   baseline worker   tools/w62_runner.cpp (streaming load, frozen
#                     W56/W54 orient) linked with the same W61 extractor
#                     TU and the production src/geometry/mesh_audit.cpp;
#   launcher          tools/w60_runner.cpp built exactly as in W60
#                     (W53 overlay TU linked; the launcher never extracts);
#   geometry libs     production src/geometry TUs in cand/base variants
#                     differing ONLY in marching_cubes (W61 overlay vs
#                     production) and mesh_audit (W64 vs production),
#                     for the repo regression tests;
#   repo tests        tests/geometry/{marching_cubes,mesh_orient,atlas,
#                     bake,glb,raster}_tests.cpp, built from build-generated
#                     copies with only cleanup calls disabled (see
#                     tools/w65_make_test_copies.py), against BOTH libs;
#   prior unit tests  tools/w61_tests.cpp, w62_tests.cpp, w63_tests.cpp
#                     (candidate), plus W65's own audit differential test
#                     against the actual production audit TU.
#
# No GPU/SYCL/DirectX dependency: targets link only psapi and, via the
# production image library needed by GLB PNG embedding, windowscodecs /
# ole32 / bcrypt. No build directory, compiler, or output path is baked
# in: choose the binary dir at configure time (see README.md).
cmake_minimum_required(VERSION 3.25)
project(w65_integration LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(W65_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(W65_TOOLS "${W65_REPO}/tools")
set(W65_SRC "${W65_REPO}/src")
set(W65_TESTS "${W65_REPO}/tests")
set(W65_W61_OVL "${W65_TOOLS}/w61_lowmem/overlay")
set(W65_W53_OVL "${W65_TOOLS}/w53_conflict_local/overlay")
set(W65_W56 "${W65_TOOLS}/w56_hardening")
set(W65_W54 "${W65_TOOLS}/w54_orientation_fix")

if(NOT WIN32)
    message(FATAL_ERROR "W65 integration build is Windows/MSVC only")
endif()

# --- Build-generated repo test copies (cleanup calls disabled only)--------
find_program(W65_PYTHON NAMES python python3)
if(NOT W65_PYTHON)
    message(FATAL_ERROR "python interpreter not found (needed to generate W65 test copies)")
endif()
set(W65_GEN_DIR "${CMAKE_BINARY_DIR}/generated-tests")
execute_process(
    COMMAND "${W65_PYTHON}" "${W65_TOOLS}/w65_make_test_copies.py"
            --repo "${W65_REPO}" --out "${W65_GEN_DIR}"
            --log "${CMAKE_BINARY_DIR}/generated-tests.diff.log"
    RESULT_VARIABLE _w65_gen_rc OUTPUT_VARIABLE _w65_gen_out ERROR_VARIABLE _w65_gen_err)
message(STATUS "w65 test-copy generation:\n${_w65_gen_out}${_w65_gen_err}")
if(NOT _w65_gen_rc EQUAL 0)
    message(FATAL_ERROR "w65_make_test_copies.py failed with ${_w65_gen_rc}")
endif()

# --- Production image library (GLB PNG embedding; CPU only) ----------------
add_library(w65_image STATIC
    "${W65_SRC}/image/color.cpp"
    "${W65_SRC}/image/decode.cpp"
    "${W65_SRC}/image/orientation.cpp"
    "${W65_SRC}/image/pyramid.cpp"
    "${W65_SRC}/image/tile_cache.cpp"
    "${W65_SRC}/image/encode.cpp")
target_compile_features(w65_image PUBLIC cxx_std_20)
target_include_directories(w65_image PUBLIC "${W65_SRC}")
set_target_properties(w65_image PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w65_image PRIVATE windowscodecs ole32 bcrypt)

# --- Production geometry TUs (shared, swapped per variant below) -----------
set(W65_GEOM_COMMON
    "${W65_SRC}/geometry/camera.cpp"
    "${W65_SRC}/geometry/se3.cpp"
    "${W65_SRC}/geometry/synthetic.cpp"
    "${W65_SRC}/geometry/sweep.cpp"
    "${W65_SRC}/geometry/stereo_prior.cpp"
    "${W65_SRC}/geometry/patchmatch.cpp"
    "${W65_SRC}/geometry/fusion.cpp"
    "${W65_SRC}/geometry/surface_refine.cpp"
    "${W65_SRC}/geometry/surface_placement.cpp"
    "${W65_SRC}/geometry/depth_consensus.cpp"
    "${W65_SRC}/geometry/component_support.cpp"
    "${W65_SRC}/geometry/mesh_orient.cpp"
    "${W65_SRC}/geometry/ply.cpp"
    "${W65_SRC}/geometry/analytic_field.cpp"
    "${W65_SRC}/geometry/texture.cpp"
    "${W65_SRC}/geometry/bvh.cpp"
    "${W65_SRC}/geometry/atlas.cpp"
    "${W65_SRC}/geometry/bake.cpp"
    "${W65_SRC}/geometry/glb.cpp"
    "${W65_SRC}/geometry/raster.cpp"
    "${W65_SRC}/geometry/metrics.cpp")

# Candidate geometry: W61 extractor TU/header + W64 compact audit TU.
# The overlay include dir comes FIRST for every TU in this library (and for
# its consumers via PUBLIC), so all TUs see one marching_cubes.h variant.
add_library(w65_geom_cand STATIC
    ${W65_GEOM_COMMON}
    "${W65_W61_OVL}/geometry/marching_cubes.cpp"
    "${W65_TOOLS}/w64_mesh_audit.cpp")
target_compile_features(w65_geom_cand PUBLIC cxx_std_20)
target_include_directories(w65_geom_cand PUBLIC "${W65_W61_OVL}" "${W65_SRC}")
set_target_properties(w65_geom_cand PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w65_geom_cand PRIVATE w65_image)

# Baseline geometry: production extractor + production audit, production
# header everywhere.
add_library(w65_geom_base STATIC
    ${W65_GEOM_COMMON}
    "${W65_SRC}/geometry/marching_cubes.cpp"
    "${W65_SRC}/geometry/mesh_audit.cpp")
target_compile_features(w65_geom_base PUBLIC cxx_std_20)
target_include_directories(w65_geom_base PUBLIC "${W65_SRC}")
set_target_properties(w65_geom_base PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(w65_geom_base PRIVATE w65_image)

# --- Workers and launcher --------------------------------------------------
# Shared production TUs the runner stack links (exactly the W61-W64 bats).
set(W65_WORKER_COMMON
    "${W65_SRC}/geometry/ply.cpp"
    "${W65_SRC}/geometry/fusion.cpp"
    "${W65_SRC}/geometry/camera.cpp"
    "${W65_SRC}/geometry/sweep.cpp"
    "${W65_SRC}/geometry/se3.cpp"
    "${W65_SRC}/geometry/raster.cpp"
    "${W65_SRC}/geometry/analytic_field.cpp")

function(w65_add_worker target runner mc_tu audit_tu mc_include)
    add_executable(${target}
        "${runner}" "${mc_tu}" "${audit_tu}" ${W65_WORKER_COMMON})
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(${target} PRIVATE cxx_std_20)
    target_include_directories(${target} PRIVATE
        "${mc_include}" "${W65_TOOLS}" "${W65_W56}" "${W65_W54}" "${W65_SRC}")
    target_link_libraries(${target} PRIVATE psapi)
    target_link_options(${target} PRIVATE /STACK:4194304)
endfunction()

# Candidate: exact W63 runner (streaming load + compact orient), W61 TU,
# W64 compact audit TU. Driven only in "worker" mode by the W60 launcher.
w65_add_worker(w65_worker_cand "${W65_TOOLS}/w63_runner.cpp"
    "${W65_W61_OVL}/geometry/marching_cubes.cpp"
    "${W65_TOOLS}/w64_mesh_audit.cpp"
    "${W65_W61_OVL}")
set_target_properties(w65_worker_cand PROPERTIES OUTPUT_NAME w65_worker_cand)

# Baseline: exact W62 runner (streaming load, frozen W56/W54 orient),
# same W61 TU, production audit TU.
w65_add_worker(w65_worker_base "${W65_TOOLS}/w62_runner.cpp"
    "${W65_W61_OVL}/geometry/marching_cubes.cpp"
    "${W65_SRC}/geometry/mesh_audit.cpp"
    "${W65_W61_OVL}")
set_target_properties(w65_worker_base PROPERTIES OUTPUT_NAME w65_worker_base)

# Launcher: exact W60 runner built as in W60/W62/W63/W64 (W53 overlay TU).
w65_add_worker(w65_launcher "${W65_TOOLS}/w60_runner.cpp"
    "${W65_W53_OVL}/geometry/marching_cubes.cpp"
    "${W65_SRC}/geometry/mesh_audit.cpp"
    "${W65_W53_OVL}")
set_target_properties(w65_launcher PROPERTIES OUTPUT_NAME w60_runner)

# --- W65-owned probe / ABI / audit-differential executables ----------------
add_executable(w65_probe "${CMAKE_CURRENT_SOURCE_DIR}/w65_probe.cpp")
set_target_properties(w65_probe PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(w65_probe PRIVATE cxx_std_20)
target_link_libraries(w65_probe PRIVATE w65_geom_cand)

foreach(_variant cand base)
    add_executable(w65_abi_${_variant} "${CMAKE_CURRENT_SOURCE_DIR}/w65_abi_check.cpp")
    set_target_properties(w65_abi_${_variant} PROPERTIES CXX_EXTENSIONS OFF
        OUTPUT_NAME w65_abi_${_variant})
    target_compile_features(w65_abi_${_variant} PRIVATE cxx_std_20)
    target_link_libraries(w65_abi_${_variant} PRIVATE w65_geom_${_variant})
endforeach()

# Differential audit test: W64 TU vs the actual production TU (renamed via
# wrapper). Links neither geometry library (would duplicate auditMesh).
add_executable(w65_audit_diff_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/w65_audit_diff_tests.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/audit_prod_wrapper.cpp"
    "${W65_TOOLS}/w64_mesh_audit.cpp")
set_target_properties(w65_audit_diff_tests PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(w65_audit_diff_tests PRIVATE cxx_std_20)
target_include_directories(w65_audit_diff_tests PRIVATE "${W65_SRC}")

# --- Repo geometry regression tests (generated copies), cand + base -------
foreach(_variant cand base)
    foreach(_mod marching_cubes mesh_orient atlas bake glb raster)
        add_executable(w65_${_mod}_tests_${_variant}
            "${W65_GEN_DIR}/${_mod}_tests.cpp")
        set_target_properties(w65_${_mod}_tests_${_variant} PROPERTIES
            CXX_EXTENSIONS OFF OUTPUT_NAME w65_${_mod}_tests_${_variant})
        target_compile_features(w65_${_mod}_tests_${_variant} PRIVATE cxx_std_20)
        target_include_directories(w65_${_mod}_tests_${_variant} PRIVATE "${W65_TESTS}")
        target_link_libraries(w65_${_mod}_tests_${_variant} PRIVATE
            w65_geom_${_variant} w65_image)
    endforeach()
endforeach()

# --- Prior W61/W62/W63 native unit tests (candidate stack) -----------------
add_executable(w65_w61_tests "${W65_TOOLS}/w61_tests.cpp")
set_target_properties(w65_w61_tests PROPERTIES CXX_EXTENSIONS OFF OUTPUT_NAME w61_tests)
target_compile_features(w65_w61_tests PRIVATE cxx_std_20)
target_include_directories(w65_w61_tests PRIVATE "${W65_W61_OVL}" "${W65_SRC}")
target_link_libraries(w65_w61_tests PRIVATE w65_geom_cand)

foreach(_prior w62 w63)
    add_executable(w65_${_prior}_tests "${W65_TOOLS}/${_prior}_tests.cpp")
    set_target_properties(w65_${_prior}_tests PROPERTIES CXX_EXTENSIONS OFF
        OUTPUT_NAME ${_prior}_tests)
    target_compile_features(w65_${_prior}_tests PRIVATE cxx_std_20)
    target_include_directories(w65_${_prior}_tests PRIVATE
        "${W65_W61_OVL}" "${W65_TOOLS}" "${W65_W56}" "${W65_W54}" "${W65_SRC}")
    target_link_libraries(w65_${_prior}_tests PRIVATE w65_geom_cand psapi)
endforeach()
