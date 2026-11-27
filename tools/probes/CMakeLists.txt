cmake_minimum_required(VERSION 3.25)

if(ARCMESH_ONEDNN_PROBE)
    find_package(dnnl 3.11.2 EXACT CONFIG REQUIRED)
    if(NOT DNNL_GPU_RUNTIME STREQUAL "SYCL" OR NOT DNNL_GPU_VENDOR STREQUAL "INTEL")
        message(FATAL_ERROR "The oneDNN probe requires an Intel GPU build of oneDNN with SYCL enabled.")
    endif()

    add_executable(arcmesh_onednn_probe onednn.cpp)
    set_target_properties(arcmesh_onednn_probe PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_options(arcmesh_onednn_probe PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS}
        /clang:--system-header-prefix=oneapi/dnnl/)
    target_link_libraries(arcmesh_onednn_probe PRIVATE arcmesh_gpu DNNL::dnnl)

    if(BUILD_TESTING)
        add_test(NAME arcmesh_onednn_probe COMMAND arcmesh_onednn_probe)
        set_tests_properties(arcmesh_onednn_probe PROPERTIES LABELS gpu TIMEOUT 90)
    endif()
endif()

if(ARCMESH_TINY_NN_PROBE)
    set(ARCMESH_TINY_NN_SOURCE "${PROJECT_SOURCE_DIR}/.tools/tiny-dpcpp-nn" CACHE PATH
        "Patched, pinned tiny-dpcpp-nn source")
    set(ARCMESH_TINY_NN_BUILD "${PROJECT_SOURCE_DIR}/build/t004-tiny-native" CACHE PATH
        "Release build directory of the pinned tiny-dpcpp-nn source")

    if(NOT CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo" AND NOT CMAKE_BUILD_TYPE STREQUAL "Release")
        message(FATAL_ERROR "Match tiny-dpcpp-nn's release MSVC runtime.")
    endif()

    find_package(oneDPL CONFIG REQUIRED)
    find_package(MKL CONFIG REQUIRED)
    add_executable(arcmesh_tiny_nn_probe tiny_nn.cpp)
    set_target_properties(arcmesh_tiny_nn_probe PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_definitions(arcmesh_tiny_nn_probe PRIVATE TARGET_DEVICE=1)
    target_compile_options(arcmesh_tiny_nn_probe PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS}
        -fsycl-device-code-split=per_kernel /fp:precise)
    target_include_directories(arcmesh_tiny_nn_probe SYSTEM PRIVATE
        "${ARCMESH_TINY_NN_SOURCE}/include/common"
        "${ARCMESH_TINY_NN_SOURCE}/include/network"
        "${ARCMESH_TINY_NN_SOURCE}/include/encodings"
        "${ARCMESH_TINY_NN_SOURCE}/extern/json")
    target_link_libraries(arcmesh_tiny_nn_probe PRIVATE arcmesh_gpu oneDPL
        "${ARCMESH_TINY_NN_BUILD}/source/network/network.lib"
        "${ARCMESH_TINY_NN_BUILD}/source/network/kernels.lib"
        "${ARCMESH_TINY_NN_BUILD}/source/common/common.lib"
        MKL::MKL_SYCL::BLAS MKL::MKL_SYCL::RNG)

    if(BUILD_TESTING)
        add_test(NAME arcmesh_tiny_nn_probe COMMAND arcmesh_tiny_nn_probe)
        set_tests_properties(arcmesh_tiny_nn_probe PROPERTIES LABELS gpu TIMEOUT 120)
    endif()
endif()
