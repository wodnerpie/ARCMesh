# W103 focused CPU synthetic leakage diagnostic (evaluation only).
#
# Pulls in the exact unchanged W66 standalone project (tools/w66_integration,
# which pulls the exact unchanged W65 project) for the candidate geometry
# library, exactly as W72 did, then adds only the W103 probe. The probe calls
# the unmodified production bakeTexture / evaluateTexture / testVisibility /
# buildAtlasCompact / readPly and, read-only, replicates the writer-owner and
# evaluator-owner selection rules from src/geometry/bake.cpp and
# src/geometry/metrics.cpp solely to attribute texels; parity gates in the
# evaluator script require the replicas to reproduce the production counts
# exactly before any attribution is trusted. No production file is copied or
# edited. CPU only (inherited W65 stack has no GPU/SYCL/DirectX dependency).
cmake_minimum_required(VERSION 3.25)
project(w103_integration LANGUAGES CXX)

get_filename_component(W103_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT WIN32)
    message(FATAL_ERROR "W103 integration build is Windows/MSVC only")
endif()

# Exact unchanged W66 stack (which pulls in the exact unchanged W65 stack).
add_subdirectory("${W103_REPO}/tools/w66_integration" "${CMAKE_BINARY_DIR}/w66_integration")

add_executable(w103_probe "${CMAKE_CURRENT_SOURCE_DIR}/w103_probe.cpp")
set_target_properties(w103_probe PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w103_probe)
target_compile_features(w103_probe PRIVATE cxx_std_20)
target_link_libraries(w103_probe PRIVATE w65_geom_cand w65_image)
