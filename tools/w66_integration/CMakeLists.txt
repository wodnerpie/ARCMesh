# W66 isolated opt-in native integration build (evaluation only).
#
# This project does NOT copy or fork the W65 native stack. It pulls in the
# exact, unchanged W65 standalone project (tools/w65_integration) via
# add_subdirectory, which builds in one configure:
#   candidate worker  tools/w63_runner.cpp (W62 streaming load + W63
#                     compact orient) + W61 marching_cubes TU + W64 audit TU;
#   baseline worker   tools/w62_runner.cpp + same W61 TU + production
#                     mesh_audit.cpp;
#   launcher          tools/w60_runner.cpp built exactly as in W60;
#   per-variant production geometry libraries and repo regression tests
#                     (build-generated copies, cleanup calls disabled -
#                     see tools/w65_make_test_copies.py, run by the W65
#                     CMakeLists at configure time);
#   prior w61/w62/w63 unit suites and the W65 audit differential test.
# Binary layout under the chosen build dir <B> (VS2022 multi-config):
#   <B>/w65stack/Release/*.exe        (all W65 stack targets)
#   <B>/generated-tests/              (generated repo test copies; the
#                                      W65 CMakeLists uses CMAKE_BINARY_DIR,
#                                      i.e. the top-level binary dir)
#   <B>/generated-tests.diff.log
#   <B>/Release/w66_probe.exe         (this project's only new target)
#
# W66's only native addition is w66_probe.cpp: the W65 probe interface
# (genfield AMTS writer + downstream production-PLY consumer) with
# W66-disjoint synthetic specs (w66d*/w66p*). It links the candidate
# geometry library exactly as w65_probe did.
#
# No GPU/SYCL/DirectX dependency (inherited from the W65 project: psapi
# and, via the production image library, windowscodecs/ole32/bcrypt).
# No build directory, compiler, or output path is baked in.
cmake_minimum_required(VERSION 3.25)
project(w66_integration LANGUAGES CXX)

get_filename_component(W66_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT WIN32)
    message(FATAL_ERROR "W66 integration build is Windows/MSVC only")
endif()

# Exact unchanged W65 stack. Its generated test copies and diff log land
# in ${CMAKE_BINARY_DIR}/ (the top-level binary dir; see
# tools/w65_integration/CMakeLists.txt).
add_subdirectory("${W66_REPO}/tools/w65_integration" "${CMAKE_BINARY_DIR}/w65stack")

add_executable(w66_probe "${CMAKE_CURRENT_SOURCE_DIR}/w66_probe.cpp")
set_target_properties(w66_probe PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w66_probe)
target_compile_features(w66_probe PRIVATE cxx_std_20)
target_link_libraries(w66_probe PRIVATE w65_geom_cand)
