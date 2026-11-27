cmake_minimum_required(VERSION 3.25)
project(ARCMesh VERSION 0.1.0 LANGUAGES CXX)

add_library(arcmesh_gpu STATIC
    src/gpu/bench.cpp
    src/gpu/bench_matrix.cpp
    src/gpu/doctor.cpp
    src/gpu/runtime.cpp
    src/gpu/soak.cpp
)
target_compile_features(arcmesh_gpu PUBLIC cxx_std_20)
target_include_directories(arcmesh_gpu PUBLIC src)
set_target_properties(arcmesh_gpu PROPERTIES CXX_EXTENSIONS OFF)
# Treat oneAPI's SDK headers as system headers, including in the device pass.
set(ARCMESH_SYCL_COMPILE_OPTIONS
    -fsycl
    /clang:--system-header-prefix=sycl/
    /clang:--system-header-prefix=CL/
)
target_compile_options(arcmesh_gpu PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
target_link_options(arcmesh_gpu INTERFACE -fsycl)
target_link_libraries(arcmesh_gpu PRIVATE dxgi)

add_executable(arcmesh src/app/main.cpp src/app/doctor.cpp src/app/bench.cpp src/app/json.cpp
    src/app/soak.cpp src/app/soak_checkpoint.cpp)
target_compile_features(arcmesh PRIVATE cxx_std_20)
set_target_properties(arcmesh PROPERTIES CXX_EXTENSIONS OFF)
target_compile_definitions(arcmesh PRIVATE
    ARCMESH_VERSION="${PROJECT_VERSION}"
    ARCMESH_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    ARCMESH_BUILD_TYPE="$<CONFIG>"
)
target_link_libraries(arcmesh PRIVATE arcmesh_gpu)

include(CTest)
option(ARCMESH_ONEDNN_PROBE "Build the standalone oneDNN GPU conformance probe" OFF)
option(ARCMESH_TINY_NN_PROBE "Build the standalone tiny-dpcpp-nn audit" OFF)
if(ARCMESH_ONEDNN_PROBE OR ARCMESH_TINY_NN_PROBE)
    add_subdirectory(tools/probes)
endif()

if(BUILD_TESTING)
    add_test(NAME arcmesh_smoke COMMAND arcmesh --version)
    foreach(mode IN ITEMS level_zero opencl_only)
        add_test(NAME arcmesh_doctor_${mode}
            COMMAND ${CMAKE_COMMAND}
                "-Darcmesh=$<TARGET_FILE:arcmesh>" "-Dmode=${mode}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/doctor.cmake")
        set_tests_properties(arcmesh_doctor_${mode} PROPERTIES LABELS gpu TIMEOUT 60)
    endforeach()
    set_tests_properties(arcmesh_doctor_opencl_only PROPERTIES
        ENVIRONMENT "ONEAPI_DEVICE_SELECTOR=opencl:*")

    add_executable(arcmesh_gpu_tests tests/gpu/runtime.cpp)
    set_target_properties(arcmesh_gpu_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_options(arcmesh_gpu_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_gpu_tests PRIVATE arcmesh_gpu)
    add_test(NAME arcmesh_gpu_runtime COMMAND arcmesh_gpu_tests)
    set_tests_properties(arcmesh_gpu_runtime PROPERTIES LABELS gpu TIMEOUT 60)

    add_test(NAME arcmesh_gpu_bench
        COMMAND ${CMAKE_COMMAND} "-Darcmesh=$<TARGET_FILE:arcmesh>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/bench.cmake")
    set_tests_properties(arcmesh_gpu_bench PROPERTIES LABELS gpu TIMEOUT 90)

    add_test(NAME arcmesh_gpu_soak_restart
        COMMAND powershell.exe -NoProfile -NonInteractive
            -File "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu/soak-restart.ps1"
            -Executable "$<TARGET_FILE:arcmesh>" -OutputRoot "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(arcmesh_gpu_soak_restart PROPERTIES LABELS gpu TIMEOUT 120 RUN_SERIAL TRUE)
endif()
