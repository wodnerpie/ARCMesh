# W100 isolated CPU synthetic coverage-diagnosis probe (evaluation only).
#
# Pulls in the exact unchanged W66 standalone project (which pulls the
# exact unchanged W65 stack) for the candidate geometry library, and
# links the production candidate geometry/image libraries. The probe
# uses production readPly, syntheticViewImage, renderUntextured depth,
# buildAtlasCompact (one fixed geometry-only density for every rig),
# bakeTexture, testVisibility and evaluateTexture (no held-out views);
# the W100 census (W99 code reused by reference and extended with the
# FN_normal raw/AW/W95/fold/shadow/tap diagnostics), fresh
# sphere/doublecone rigs, own-BVH independent ray and the classifier
# live only in w100_probe.cpp. No GLB export is performed.
cmake_minimum_required(VERSION 3.25)
project(w100_integration LANGUAGES CXX)

get_filename_component(W100_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT WIN32)
    message(FATAL_ERROR "W100 integration build is Windows/MSVC only")
endif()

# Exact unchanged W66 stack (which pulls in the exact unchanged W65 stack).
add_subdirectory("${W100_REPO}/tools/w66_integration" "${CMAKE_BINARY_DIR}/w66_integration")

add_executable(w100_probe_cand "${CMAKE_CURRENT_SOURCE_DIR}/w100_probe.cpp")
set_target_properties(w100_probe_cand PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w100_probe_cand)
target_compile_features(w100_probe_cand PRIVATE cxx_std_20)
target_link_libraries(w100_probe_cand PRIVATE w65_geom_cand w65_image)
