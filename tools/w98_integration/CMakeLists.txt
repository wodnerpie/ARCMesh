# W98 isolated CPU coverage-diagnosis probe (evaluation only).
#
# Pulls in the exact unchanged W66 standalone project (which pulls the
# exact unchanged W65 stack) for the candidate geometry library, and
# links the production candidate geometry/image libraries. The probe
# uses production readPly, syntheticCameras/syntheticViewImage,
# renderUntextured depth, buildAtlasCompact, bakeTexture,
# testVisibility and evaluateTexture (no held-out views); the W98
# census, fresh ring/single rigs, own-BVH independent ray and the
# classifier live only in w98_probe.cpp. No GLB export is performed.
cmake_minimum_required(VERSION 3.25)
project(w98_integration LANGUAGES CXX)

get_filename_component(W98_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT WIN32)
    message(FATAL_ERROR "W98 integration build is Windows/MSVC only")
endif()

# Exact unchanged W66 stack (which pulls in the exact unchanged W65 stack).
add_subdirectory("${W98_REPO}/tools/w66_integration" "${CMAKE_BINARY_DIR}/w66_integration")

add_executable(w98_probe_cand "${CMAKE_CURRENT_SOURCE_DIR}/w98_probe.cpp")
set_target_properties(w98_probe_cand PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w98_probe_cand)
target_compile_features(w98_probe_cand PRIVATE cxx_std_20)
target_link_libraries(w98_probe_cand PRIVATE w65_geom_cand w65_image)
