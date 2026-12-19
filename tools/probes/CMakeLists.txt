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

# Bounded T036 slice: oneDNN primitives borrowing DeviceContext buffers on the
# context's own queue, resident FP32 matmul fwd/dX/dW + device AdamW steps.
if(ARCMESH_RESIDENT_TRAIN_PROBE)
    find_package(dnnl 3.11.2 EXACT CONFIG REQUIRED)
    if(NOT DNNL_GPU_RUNTIME STREQUAL "SYCL" OR NOT DNNL_GPU_VENDOR STREQUAL "INTEL")
        message(FATAL_ERROR "The resident training probe requires an Intel GPU build of oneDNN with SYCL enabled.")
    endif()

    add_executable(arcmesh_resident_train_probe resident_train.cpp)
    set_target_properties(arcmesh_resident_train_probe PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_options(arcmesh_resident_train_probe PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS}
        /clang:--system-header-prefix=oneapi/dnnl/)
    target_link_libraries(arcmesh_resident_train_probe PRIVATE arcmesh_gpu DNNL::dnnl)

    if(BUILD_TESTING)
        add_test(NAME arcmesh_resident_train COMMAND arcmesh_resident_train_probe)
        set_tests_properties(arcmesh_resident_train PROPERTIES LABELS gpu TIMEOUT 120 RUN_SERIAL TRUE)
    endif()
endif()

# Bounded T036 conv slice: T004-audited conv shape, resident fwd/bwd/AdamW.
if(ARCMESH_RESIDENT_CONV_PROBE)
    find_package(dnnl 3.11.2 EXACT CONFIG REQUIRED)
    if(NOT DNNL_GPU_RUNTIME STREQUAL "SYCL" OR NOT DNNL_GPU_VENDOR STREQUAL "INTEL")
        message(FATAL_ERROR "The resident conv probe requires an Intel GPU build of oneDNN with SYCL enabled.")
    endif()

    add_executable(arcmesh_resident_conv_probe resident_conv.cpp)
    set_target_properties(arcmesh_resident_conv_probe PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_options(arcmesh_resident_conv_probe PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS}
        /clang:--system-header-prefix=oneapi/dnnl/)
    target_link_libraries(arcmesh_resident_conv_probe PRIVATE arcmesh_gpu DNNL::dnnl)

    if(BUILD_TESTING)
        add_test(NAME arcmesh_resident_conv COMMAND arcmesh_resident_conv_probe)
        set_tests_properties(arcmesh_resident_conv PROPERTIES LABELS gpu TIMEOUT 180 RUN_SERIAL TRUE)
    endif()
endif()

# Bounded T036 multi-op graph slice: T032-shaped conv+tanh+conv+matmul+loss+AdamW,
# T030 CPU oracle parity harness (--cpu-only) and resident device runner.
if(ARCMESH_RESIDENT_GRAPH_PROBE)
    find_package(dnnl 3.11.2 EXACT CONFIG REQUIRED)
    if(NOT DNNL_GPU_RUNTIME STREQUAL "SYCL" OR NOT DNNL_GPU_VENDOR STREQUAL "INTEL")
        message(FATAL_ERROR "The resident graph probe requires an Intel GPU build of oneDNN with SYCL enabled.")
    endif()

    add_executable(arcmesh_resident_graph_probe resident_graph.cpp)
    set_target_properties(arcmesh_resident_graph_probe PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_options(arcmesh_resident_graph_probe PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS}
        /clang:--system-header-prefix=oneapi/dnnl/)
    target_link_libraries(arcmesh_resident_graph_probe PRIVATE arcmesh_gpu arcmesh_nn DNNL::dnnl)

    if(BUILD_TESTING)
        add_test(NAME arcmesh_resident_graph COMMAND arcmesh_resident_graph_probe)
        set_tests_properties(arcmesh_resident_graph PROPERTIES LABELS gpu TIMEOUT 300 RUN_SERIAL TRUE)
        add_test(NAME arcmesh_resident_graph_cpu COMMAND arcmesh_resident_graph_probe --cpu-only)
        set_tests_properties(arcmesh_resident_graph_cpu PROPERTIES LABELS nn TIMEOUT 120)
    endif()
endif()

# Opt-in PTI View copy tracer (T036 hidden-copy evidence). Default builds are
# unchanged; these targets link Pti::pti_view from the installed PTI 1.0 package.
if(ARCMESH_PTI_PROBE)
    set(pti_DIR "C:/Program Files (x86)/Intel/oneAPI/pti/1.0/lib/cmake/pti" CACHE PATH
        "Installed PTI cmake package")
    find_package(PTI CONFIG REQUIRED)
    find_package(dnnl 3.11.2 EXACT CONFIG REQUIRED)

    add_executable(arcmesh_pti_copy_control pti_copy_control.cpp)
    set_target_properties(arcmesh_pti_copy_control PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_options(arcmesh_pti_copy_control PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_pti_copy_control PRIVATE Pti::pti_view)

    add_executable(arcmesh_resident_graph_pti resident_graph.cpp)
    set_target_properties(arcmesh_resident_graph_pti PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_definitions(arcmesh_resident_graph_pti PRIVATE ARCMESH_PTI_TRACE)
    target_compile_options(arcmesh_resident_graph_pti PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS}
        /clang:--system-header-prefix=oneapi/dnnl/)
    target_link_libraries(arcmesh_resident_graph_pti PRIVATE arcmesh_gpu arcmesh_nn DNNL::dnnl Pti::pti_view)

    if(BUILD_TESTING)
        add_test(NAME arcmesh_pti_copy_control COMMAND arcmesh_pti_copy_control)
        set_tests_properties(arcmesh_pti_copy_control PROPERTIES LABELS gpu TIMEOUT 90 RUN_SERIAL TRUE)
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
