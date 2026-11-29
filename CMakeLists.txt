cmake_minimum_required(VERSION 3.25)
project(ARCMesh VERSION 0.1.0 LANGUAGES CXX)
add_library(arcmesh_geometry STATIC
    src/geometry/camera.cpp
    src/geometry/se3.cpp
    src/geometry/synthetic.cpp
    src/geometry/sweep.cpp
    src/geometry/stereo_prior.cpp
    src/geometry/patchmatch.cpp
    src/geometry/fusion.cpp
    src/geometry/marching_cubes.cpp
    src/geometry/mesh_audit.cpp
    src/geometry/ply.cpp
    src/geometry/analytic_field.cpp
    src/geometry/texture.cpp
    src/geometry/bvh.cpp
    src/geometry/atlas.cpp
    src/geometry/bake.cpp
    src/geometry/glb.cpp
    src/geometry/raster.cpp
    src/geometry/metrics.cpp
)
target_compile_features(arcmesh_geometry PUBLIC cxx_std_20)
target_include_directories(arcmesh_geometry PUBLIC src)
set_target_properties(arcmesh_geometry PROPERTIES CXX_EXTENSIONS OFF)
add_library(arcmesh_gpu STATIC
    src/gpu/bench.cpp
    src/gpu/bench_matrix.cpp
    src/gpu/camera.cpp
    src/gpu/doctor.cpp
    src/gpu/runtime.cpp
    src/gpu/soak.cpp
    src/gpu/sweep.cpp
    src/gpu/patchmatch.cpp
    src/gpu/fusion.cpp
    src/gpu/descriptor.cpp
    src/gpu/stereo_refiner.cpp
    src/gpu/hash_sdf.cpp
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
# Device code of the dense kernels is always built for speed. An unoptimised SYCL
# kernel is ~33x slower (one 768x576 64-plane sweep: 3.1 s against 94 ms), and a
# slow kernel is a long dispatch, which on this driver is what starves the display
# and every other GPU client. -O2 also wins over the preset's /Od because it comes
# later on the command line. Limit this to workload kernels: optimising the
# joint-matrix probe at -O2 crashes IGC 2026.1, and host code is nicer to debug
# as-is.
set_source_files_properties(
    src/gpu/sweep.cpp
    src/gpu/patchmatch.cpp
    src/gpu/fusion.cpp
    src/gpu/descriptor.cpp
    src/gpu/stereo_refiner.cpp
    src/gpu/hash_sdf.cpp
    PROPERTIES COMPILE_OPTIONS "-O2"
)
target_link_options(arcmesh_gpu INTERFACE -fsycl)
target_link_libraries(arcmesh_gpu PRIVATE dxgi arcmesh_geometry)
add_library(arcmesh_image STATIC
    src/image/color.cpp
    src/image/decode.cpp
    src/image/orientation.cpp
    src/image/pyramid.cpp
    src/image/tile_cache.cpp
    src/image/encode.cpp
)
target_compile_features(arcmesh_image PUBLIC cxx_std_20)
target_include_directories(arcmesh_image PUBLIC src)
set_target_properties(arcmesh_image PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(arcmesh_image PRIVATE windowscodecs ole32 bcrypt)
# GLB export embeds a PNG, so the geometry layer needs the image codec layer
# (not the other way round: arcmesh_image knows nothing about meshes).
target_link_libraries(arcmesh_geometry PRIVATE arcmesh_image)
add_library(arcmesh_colmap STATIC
    src/colmap/diagnostics.cpp
    src/colmap/model.cpp
)
target_compile_features(arcmesh_colmap PUBLIC cxx_std_20)
target_include_directories(arcmesh_colmap PUBLIC src)
set_target_properties(arcmesh_colmap PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(arcmesh_colmap PUBLIC arcmesh_geometry PRIVATE arcmesh_image)
add_library(arcmesh_pipeline STATIC src/app/pipeline.cpp)
target_compile_features(arcmesh_pipeline PUBLIC cxx_std_20)
target_include_directories(arcmesh_pipeline PUBLIC src)
set_target_properties(arcmesh_pipeline PROPERTIES CXX_EXTENSIONS OFF)

add_executable(arcmesh src/app/main.cpp src/app/doctor.cpp src/app/bench.cpp src/app/json.cpp
    src/app/soak.cpp src/app/soak_checkpoint.cpp src/app/image.cpp src/app/colmap.cpp
    src/app/sweep.cpp src/app/patchmatch.cpp src/app/extract.cpp src/app/texture.cpp src/app/reconstruct.cpp src/app/surface_stage.cpp)
target_compile_features(arcmesh PRIVATE cxx_std_20)
set_target_properties(arcmesh PROPERTIES CXX_EXTENSIONS OFF)
target_compile_definitions(arcmesh PRIVATE
    ARCMESH_VERSION="${PROJECT_VERSION}"
    ARCMESH_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    ARCMESH_BUILD_TYPE="$<CONFIG>"
)
target_link_libraries(arcmesh PRIVATE arcmesh_pipeline arcmesh_gpu arcmesh_image arcmesh_colmap)
add_library(arcmesh_nn STATIC
    # BEGIN T030 NN SOURCES
    src/nn/tensor.cpp
    src/nn/ops.cpp
    src/nn/conv.cpp
    src/nn/optim.cpp
    # END T030 NN SOURCES
    src/nn/descriptor.cpp
    src/nn/warp.cpp
    src/nn/stereo_cost.cpp
    src/nn/stereo_refiner.cpp
    src/nn/stereo_evidence.cpp
    src/nn/hash_grid.cpp
    src/nn/hash_sdf.cpp
)
target_compile_features(arcmesh_nn PUBLIC cxx_std_20)
target_include_directories(arcmesh_nn PUBLIC src)
set_target_properties(arcmesh_nn PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(arcmesh_nn PUBLIC arcmesh_geometry)
target_link_libraries(arcmesh_gpu PRIVATE arcmesh_nn)
add_executable(arcmesh_descriptor_pilot EXCLUDE_FROM_ALL
    tools/train_descriptor.cpp src/nn/descriptor_data.cpp)
set_target_properties(arcmesh_descriptor_pilot PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_descriptor_pilot PRIVATE cxx_std_20)
target_compile_options(arcmesh_descriptor_pilot PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
target_link_libraries(arcmesh_descriptor_pilot PRIVATE arcmesh_gpu arcmesh_nn arcmesh_colmap arcmesh_image)
add_executable(arcmesh_stereo_prior EXCLUDE_FROM_ALL tools/filter_stereo_prior.cpp)
set_target_properties(arcmesh_stereo_prior PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_stereo_prior PRIVATE cxx_std_20)
target_link_libraries(arcmesh_stereo_prior PRIVATE arcmesh_geometry arcmesh_image)
# Opt-in T032 pilot: one bounded training pair and a bounded prediction path on the
# A770. EXCLUDE_FROM_ALL because it is an experiment runner that reads a specific
# reconstruction's artifacts, not a build artifact or a CTest case.
add_executable(arcmesh_stereo_pilot EXCLUDE_FROM_ALL tools/stereo_pilot.cpp)
set_target_properties(arcmesh_stereo_pilot PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_stereo_pilot PRIVATE cxx_std_20)
target_compile_options(arcmesh_stereo_pilot PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
target_link_libraries(arcmesh_stereo_pilot PRIVATE arcmesh_gpu arcmesh_nn arcmesh_colmap arcmesh_image)
include(CTest)
option(ARCMESH_ONEDNN_PROBE "Build the standalone oneDNN GPU conformance probe" OFF)
option(ARCMESH_TINY_NN_PROBE "Build the standalone tiny-dpcpp-nn audit" OFF)
if(ARCMESH_ONEDNN_PROBE OR ARCMESH_TINY_NN_PROBE)
    add_subdirectory(tools/probes)
endif()
# Opt-in desktop responsiveness probe. EXCLUDE_FROM_ALL because it samples the
# live desktop and supervises a child process: it is a measurement tool, not a
# build artifact or a CTest case. Build it explicitly with
# `cmake --build <dir> --target arcmesh_desktop_probe`.
if(WIN32)
    add_executable(arcmesh_desktop_probe EXCLUDE_FROM_ALL tools/desktop_probe.cpp)
    set_target_properties(arcmesh_desktop_probe PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_desktop_probe PRIVATE cxx_std_20)
    target_link_libraries(arcmesh_desktop_probe PRIVATE d3d11 dxgi user32)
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
    add_executable(arcmesh_image_tests tests/image/image_tests.cpp)
    set_target_properties(arcmesh_image_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_image_tests PRIVATE cxx_std_20)
    target_compile_definitions(arcmesh_image_tests PRIVATE
        ARCMESH_IMAGE_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/images")
    target_link_libraries(arcmesh_image_tests PRIVATE arcmesh_image)
    add_test(NAME arcmesh_image COMMAND arcmesh_image_tests)
    set_tests_properties(arcmesh_image PROPERTIES LABELS image TIMEOUT 120)
    add_test(NAME arcmesh_image_cli
        COMMAND ${CMAKE_COMMAND} "-Darcmesh=$<TARGET_FILE:arcmesh>"
            "-Dimage=${CMAKE_CURRENT_SOURCE_DIR}/tests/images/orientation6.tiff"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/image/cli.cmake")
    set_tests_properties(arcmesh_image_cli PROPERTIES LABELS image TIMEOUT 60)
    add_executable(arcmesh_geometry_tests tests/geometry/camera_tests.cpp)
    set_target_properties(arcmesh_geometry_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_geometry_tests PRIVATE cxx_std_20)
    target_link_libraries(arcmesh_geometry_tests PRIVATE arcmesh_geometry)
    add_test(NAME arcmesh_geometry COMMAND arcmesh_geometry_tests)
    set_tests_properties(arcmesh_geometry PROPERTIES LABELS geometry TIMEOUT 60)
    add_executable(arcmesh_sweep_tests tests/geometry/sweep_tests.cpp)
    set_target_properties(arcmesh_sweep_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_sweep_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_sweep_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(arcmesh_sweep_tests PRIVATE arcmesh_geometry)
    add_test(NAME arcmesh_sweep COMMAND arcmesh_sweep_tests)
    set_tests_properties(arcmesh_sweep PROPERTIES LABELS geometry TIMEOUT 180)
    add_executable(arcmesh_patchmatch_tests tests/geometry/patchmatch_tests.cpp)
    set_target_properties(arcmesh_patchmatch_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_patchmatch_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_patchmatch_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(arcmesh_patchmatch_tests PRIVATE arcmesh_geometry)
    add_test(NAME arcmesh_patchmatch COMMAND arcmesh_patchmatch_tests)
    set_tests_properties(arcmesh_patchmatch PROPERTIES LABELS geometry TIMEOUT 300)
    add_executable(arcmesh_fusion_tests tests/geometry/fusion_tests.cpp)
    set_target_properties(arcmesh_fusion_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_fusion_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_fusion_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(arcmesh_fusion_tests PRIVATE arcmesh_geometry)
    add_test(NAME arcmesh_fusion COMMAND arcmesh_fusion_tests)
    add_executable(arcmesh_stereo_prior_tests tests/geometry/stereo_prior_tests.cpp)
    set_target_properties(arcmesh_stereo_prior_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_stereo_prior_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_stereo_prior_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(arcmesh_stereo_prior_tests PRIVATE arcmesh_geometry)
    add_test(NAME arcmesh_stereo_prior COMMAND arcmesh_stereo_prior_tests)
    set_tests_properties(arcmesh_stereo_prior PROPERTIES LABELS geometry TIMEOUT 60)
    set_tests_properties(arcmesh_fusion PROPERTIES LABELS geometry TIMEOUT 300)
    add_executable(arcmesh_marching_cubes_tests tests/geometry/marching_cubes_tests.cpp)
    set_target_properties(arcmesh_marching_cubes_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_marching_cubes_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_marching_cubes_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(arcmesh_marching_cubes_tests PRIVATE arcmesh_geometry)
    add_test(NAME arcmesh_marching_cubes COMMAND arcmesh_marching_cubes_tests)
    set_tests_properties(arcmesh_marching_cubes PROPERTIES LABELS geometry TIMEOUT 600)
    # T022 texture pipeline, one executable per module so a failure names the
    # module. All of them are CPU-only: charting, baking and rasterisation are
    # host work by design, and the A770 is not needed to check correctness.
    foreach(texture_module IN ITEMS atlas bake glb raster)
        add_executable(arcmesh_${texture_module}_tests tests/geometry/${texture_module}_tests.cpp)
        set_target_properties(arcmesh_${texture_module}_tests PROPERTIES CXX_EXTENSIONS OFF)
        target_compile_features(arcmesh_${texture_module}_tests PRIVATE cxx_std_20)
        target_include_directories(arcmesh_${texture_module}_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/tests)
        target_link_libraries(arcmesh_${texture_module}_tests PRIVATE arcmesh_geometry arcmesh_image)
        add_test(NAME arcmesh_${texture_module} COMMAND arcmesh_${texture_module}_tests)
        set_tests_properties(arcmesh_${texture_module} PROPERTIES LABELS texture TIMEOUT 600)
    endforeach()
    # BEGIN T030 NN TESTS
    add_executable(arcmesh_nn_tests
        tests/nn/tensor_tests.cpp
        tests/nn/gradcheck_tests.cpp
        tests/nn/optim_tests.cpp
        tests/nn/train_tests.cpp
        tests/nn/warp_tests.cpp
        tests/nn/stereo_cost_tests.cpp
        tests/nn/stereo_refiner_tests.cpp
        tests/nn/stereo_evidence_tests.cpp
        tests/nn/hash_grid_tests.cpp
        tests/nn/hash_sdf_tests.cpp)
    set_target_properties(arcmesh_nn_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_nn_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_nn_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(arcmesh_nn_tests PRIVATE arcmesh_nn)
    add_test(NAME arcmesh_nn COMMAND arcmesh_nn_tests)
    set_tests_properties(arcmesh_nn PROPERTIES LABELS nn TIMEOUT 600)
    # END T030 NN TESTS
    # this test, so the test does not compile the .cpp through an include.
    add_executable(arcmesh_pipeline_tests tests/app/pipeline_tests.cpp)
    set_target_properties(arcmesh_pipeline_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_pipeline_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_pipeline_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(arcmesh_pipeline_tests PRIVATE arcmesh_pipeline arcmesh_geometry)
    add_test(NAME arcmesh_pipeline COMMAND arcmesh_pipeline_tests)
    set_tests_properties(arcmesh_pipeline PROPERTIES LABELS app TIMEOUT 300)
    add_executable(arcmesh_colmap_tests tests/colmap/model_tests.cpp)
    set_target_properties(arcmesh_colmap_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_colmap_tests PRIVATE cxx_std_20)
    target_compile_definitions(arcmesh_colmap_tests PRIVATE
        ARCMESH_IMAGE_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/images")
    target_link_libraries(arcmesh_colmap_tests PRIVATE arcmesh_colmap)
    add_test(NAME arcmesh_colmap COMMAND arcmesh_colmap_tests)
    set_tests_properties(arcmesh_colmap PROPERTIES LABELS colmap TIMEOUT 120)
    add_executable(arcmesh_gpu_camera_tests tests/gpu/camera.cpp)
    set_target_properties(arcmesh_gpu_camera_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_options(arcmesh_gpu_camera_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_gpu_camera_tests PRIVATE arcmesh_gpu)
    add_test(NAME arcmesh_gpu_camera COMMAND arcmesh_gpu_camera_tests)
    set_tests_properties(arcmesh_gpu_camera PROPERTIES LABELS gpu TIMEOUT 120 RUN_SERIAL TRUE)
    add_executable(arcmesh_gpu_sweep_tests tests/gpu/sweep.cpp)
    set_target_properties(arcmesh_gpu_sweep_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_gpu_sweep_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_gpu_sweep_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_compile_options(arcmesh_gpu_sweep_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_gpu_sweep_tests PRIVATE arcmesh_gpu)
    add_test(NAME arcmesh_gpu_sweep COMMAND arcmesh_gpu_sweep_tests)
    set_tests_properties(arcmesh_gpu_sweep PROPERTIES LABELS gpu TIMEOUT 1800 RUN_SERIAL TRUE)
    add_executable(arcmesh_gpu_patchmatch_tests tests/gpu/patchmatch.cpp)
    set_target_properties(arcmesh_gpu_patchmatch_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_gpu_patchmatch_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_gpu_patchmatch_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_compile_options(arcmesh_gpu_patchmatch_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_gpu_patchmatch_tests PRIVATE arcmesh_gpu)
    add_test(NAME arcmesh_gpu_patchmatch COMMAND arcmesh_gpu_patchmatch_tests)
    set_tests_properties(arcmesh_gpu_patchmatch PROPERTIES LABELS gpu TIMEOUT 1800 RUN_SERIAL TRUE)
    add_executable(arcmesh_gpu_fusion_tests tests/gpu/fusion.cpp)
    set_target_properties(arcmesh_gpu_fusion_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_gpu_fusion_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_gpu_fusion_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_compile_options(arcmesh_gpu_fusion_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_gpu_fusion_tests PRIVATE arcmesh_gpu)
    add_test(NAME arcmesh_gpu_fusion COMMAND arcmesh_gpu_fusion_tests)
    set_tests_properties(arcmesh_gpu_fusion PROPERTIES LABELS gpu TIMEOUT 300 RUN_SERIAL TRUE)
    add_executable(arcmesh_gpu_descriptor_tests tests/gpu/descriptor.cpp)
    set_target_properties(arcmesh_gpu_descriptor_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_gpu_descriptor_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_gpu_descriptor_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_gpu_descriptor_tests PRIVATE arcmesh_gpu arcmesh_nn)
    add_test(NAME arcmesh_gpu_descriptor COMMAND arcmesh_gpu_descriptor_tests)
    set_tests_properties(arcmesh_gpu_descriptor PROPERTIES LABELS gpu TIMEOUT 300 RUN_SERIAL TRUE)
    add_executable(arcmesh_gpu_stereo_refiner_tests tests/gpu/stereo_refiner.cpp)
    set_target_properties(arcmesh_gpu_stereo_refiner_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_gpu_stereo_refiner_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_gpu_stereo_refiner_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_gpu_stereo_refiner_tests PRIVATE arcmesh_gpu arcmesh_nn)
    add_test(NAME arcmesh_gpu_stereo_refiner COMMAND arcmesh_gpu_stereo_refiner_tests)
    set_tests_properties(arcmesh_gpu_stereo_refiner PROPERTIES LABELS gpu TIMEOUT 300 RUN_SERIAL TRUE)
    add_executable(arcmesh_gpu_hash_sdf_tests tests/gpu/hash_sdf.cpp)
    set_target_properties(arcmesh_gpu_hash_sdf_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_gpu_hash_sdf_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_gpu_hash_sdf_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_gpu_hash_sdf_tests PRIVATE arcmesh_gpu arcmesh_nn)
    add_test(NAME arcmesh_gpu_hash_sdf COMMAND arcmesh_gpu_hash_sdf_tests)
    set_tests_properties(arcmesh_gpu_hash_sdf PROPERTIES LABELS gpu TIMEOUT 300 RUN_SERIAL TRUE)
    # Pure policy arithmetic: no device, so it runs with the CPU tests.
    add_executable(arcmesh_pacing_tests tests/gpu/pacing_tests.cpp)
    set_target_properties(arcmesh_pacing_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_pacing_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_pacing_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_pacing_tests PRIVATE arcmesh_gpu)
    add_test(NAME arcmesh_pacing COMMAND arcmesh_pacing_tests)
    set_tests_properties(arcmesh_pacing PROPERTIES LABELS geometry TIMEOUT 60)
endif()
