# W67 isolated opt-in native Windows CPU mesh-to-textured-GLB qualification
# (evaluation only).
#
# This project does NOT copy or fork the W66/W65 native stack. It pulls in
# the exact, unchanged W66 standalone project (tools/w66_integration) via
# add_subdirectory, which in turn pulls the exact W65 project
# (tools/w65_integration): candidate worker (W62 streaming load + W63
# compact orient + W61 extractor + W64 audit), baseline worker (W62 runner +
# W61 extractor + production audit), the exact W60 supervised Job-zero
# launcher (tools/w60_runner.cpp), per-variant production geometry
# libraries, and the repo geometry regression tests built from
# build-generated copies.
#
# Binary layout under the chosen build dir <B> (VS2022 multi-config):
#   <B>/w65stack/Release/*.exe          (all W65 stack targets, incl. workers)
#   <B>/w66_integration/Release/w66_probe.exe
#   <B>/generated-tests/                (generated repo test copies; the W65
#                                        CMakeLists uses CMAKE_BINARY_DIR,
#                                        i.e. the top-level binary dir)
#   <B>/Release/w67_probe_cand.exe      (this project's candidate probe)
#   <B>/Release/w67_probe_base.exe      (this project's baseline probe)
#
# W67's only native additions are the two w67_probe_* targets: one source
# (w67_probe.cpp) built twice, once against the candidate geometry library
# and once against the baseline geometry library, exactly like the
# w65_abi_{cand,base} pattern. The probe adds (a) a fresh disjoint
# two-sphere synthetic field writer (main sphere + separated small sphere)
# and (b) a "texture" mode that drives a published PLY through the
# production atlas, bake, evaluation and GLB writer with explicit
# synthetic test cameras and an original world-space RGB pattern
# (src/app/texture.cpp order; geometry APIs as in tests/geometry).
#
# No GPU/SYCL/DirectX dependency and no rendering device is touched: the
# W65 project links only psapi and, via the production image library,
# windowscodecs/ole32/bcrypt (CPU PNG). No build directory, compiler, or
# output path is baked in.
cmake_minimum_required(VERSION 3.25)
project(w67_integration LANGUAGES CXX)

get_filename_component(W67_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT WIN32)
    message(FATAL_ERROR "W67 integration build is Windows/MSVC only")
endif()

# Exact unchanged W66 stack (which pulls in the exact unchanged W65 stack).
add_subdirectory("${W67_REPO}/tools/w66_integration" "${CMAKE_BINARY_DIR}/w66_integration")

foreach(_variant cand base)
    add_executable(w67_probe_${_variant} "${CMAKE_CURRENT_SOURCE_DIR}/w67_probe.cpp")
    set_target_properties(w67_probe_${_variant} PROPERTIES CXX_EXTENSIONS OFF
        OUTPUT_NAME w67_probe_${_variant})
    target_compile_features(w67_probe_${_variant} PRIVATE cxx_std_20)
    if(_variant STREQUAL "cand")
        target_compile_definitions(w67_probe_${_variant} PRIVATE W67_IS_CANDIDATE=1)
    else()
        target_compile_definitions(w67_probe_${_variant} PRIVATE W67_IS_CANDIDATE=0)
    endif()
    target_link_libraries(w67_probe_${_variant} PRIVATE w65_geom_${_variant} w65_image)
endforeach()
