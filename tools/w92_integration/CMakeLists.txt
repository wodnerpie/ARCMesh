# W92 isolated opt-in native Windows CPU probe (evaluation only).
#
# Pulls the exact unchanged W66 stack (-> W65 stack) solely to reuse its
# production-parameterised geometry library build, then adds the actual
# production TU src/app/surface_export.cpp (unmodified), the ONE isolated
# w92 overlay TU, and the w92 probe. The overlay is never linked into any
# production target. No GPU/SYCL/DirectX dependency is introduced.
cmake_minimum_required(VERSION 3.25)
project(w92_integration LANGUAGES CXX)

get_filename_component(W92_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT WIN32)
    message(FATAL_ERROR "W92 integration build is Windows/MSVC only")
endif()

# Exact unchanged W66 stack (which pulls in the exact unchanged W65 stack).
add_subdirectory("${W92_REPO}/tools/w66_integration" "${CMAKE_BINARY_DIR}/w66_integration")

# The ACTUAL CPU-only application export TU, unmodified (same pattern as W91).
add_library(w92_surface_export STATIC "${W92_REPO}/src/app/surface_export.cpp")
set_target_properties(w92_surface_export PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w92_surface_export)
target_compile_features(w92_surface_export PRIVATE cxx_std_20)
target_include_directories(w92_surface_export PRIVATE "${W92_REPO}/src")

# The ONE isolated W92 overlay; evaluation-only library.
add_library(w92_overlay STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/w92_overlay.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/w92_overlay.h")
set_target_properties(w92_overlay PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w92_overlay)
target_compile_features(w92_overlay PRIVATE cxx_std_20)
target_include_directories(w92_overlay PRIVATE "${W92_REPO}/src" "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(w92_overlay PRIVATE w65_geom_base)

add_executable(w92_probe "${CMAKE_CURRENT_SOURCE_DIR}/w92_probe.cpp")
set_target_properties(w92_probe PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w92_probe)
target_compile_features(w92_probe PRIVATE cxx_std_20)
target_include_directories(w92_probe PRIVATE "${W92_REPO}/src/app" "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(w92_probe PRIVATE w92_surface_export w92_overlay w65_geom_base w65_image)
