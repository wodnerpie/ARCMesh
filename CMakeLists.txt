cmake_minimum_required(VERSION 3.25)
project(ARCMesh VERSION 0.1.0 LANGUAGES CXX)
# --- Blank-flags guard (build provenance prevention) ---
# CMake populates default CMAKE_CXX_FLAGS_<CONFIG> values only when the cache
# variable is ABSENT at first configure. A present-but-empty entry (e.g. from
# an explicit -DCMAKE_CXX_FLAGS_RELWITHDEBINFO= or a manual cache edit)
# silently yields unoptimized Release/RelWithDebInfo builds whose timings
# mimic algorithmic regressions (AUDIT-REPORT-flags-provenance). Fail closed
# for optimized configs when the per-config cache entry is present-but-empty
# and no optimization token survives in the effective base+config string.
# Legitimate custom builds can opt out explicitly (logged warning):
#   -DARCMESH_ALLOW_EMPTY_CONFIG_FLAGS=ON
option(ARCMESH_ALLOW_EMPTY_CONFIG_FLAGS
    "Allow present-but-empty CMAKE_CXX_FLAGS_<CONFIG> in optimized configs (custom builds only)" OFF)
function(ARCMESH_CHECK_BLANK_CONFIG_FLAGS _config)
    string(TOUPPER "${_config}" _cfg_upper)
    set(_var "CMAKE_CXX_FLAGS_${_cfg_upper}")
    if(NOT DEFINED CACHE{${_var}})
        return()  # absent: CMake defaults will populate it; nothing to guard
    endif()
    get_property(_cfg_value CACHE ${_var} PROPERTY VALUE)
    string(STRIP "${_cfg_value}" _cfg_stripped)
    set(_combined "${CMAKE_CXX_FLAGS} ${_cfg_value}")
    string(TOLOWER "${_combined}" _lower)
    set(_opt_found OFF)
    foreach(_tok IN ITEMS /o2 /o1 /ox -o2 -o3 -os)
        if(_lower MATCHES "(^| )${_tok}( |;|$)")
            set(_opt_found ON)
        endif()
    endforeach()
    set(_noopt_found OFF)
    foreach(_tok IN ITEMS /od /o0 -o0)
        if(_lower MATCHES "(^| )${_tok}( |;|$)")
            set(_noopt_found ON)
        endif()
    endforeach()
    if(_opt_found AND _noopt_found)
        message(FATAL_ERROR
            "ARCMesh blank-flags guard: ${_var}='${_cfg_value}' combines optimization and "
            "no-optimization tokens (contradictory). Fix the flag string; see "
            "Docs/09_roadmap/developer-fast-loop.md / build-provenance records.")
    endif()
    if(_cfg_stripped STREQUAL "" AND NOT _opt_found)
        if(ARCMESH_ALLOW_EMPTY_CONFIG_FLAGS)
            message(WARNING
                "ARCMesh blank-flags guard: ${_var} is present-but-empty in optimized config "
                "${_config}; allowed only via ARCMESH_ALLOW_EMPTY_CONFIG_FLAGS=ON. Timing "
                "evidence from this build must record the empty cache tuple (provenance check).")
            return()
        endif()
        message(FATAL_ERROR
            "ARCMesh blank-flags guard: ${_var} is present-but-empty for optimized config "
            "${_config} and no optimization token is present in CMAKE_CXX_FLAGS='${CMAKE_CXX_FLAGS}'. "
            "This silently disables CMake's optimized defaults. Recovery: use a fresh build dir, "
            "or restore defaults explicitly, e.g. "
            "-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=\"/O2 /Ob1 /DNDEBUG\" (RelWithDebInfo), then verify "
            "with build_provenance_check.py. Custom builds may opt out with "
            "-DARCMESH_ALLOW_EMPTY_CONFIG_FLAGS=ON.")
    endif()
endfunction()
if(CMAKE_CONFIGURATION_TYPES)
    foreach(_cfg IN LISTS CMAKE_CONFIGURATION_TYPES)
        if(_cfg MATCHES "^(Release|RelWithDebInfo|MinSizeRel)$")
            ARCMESH_CHECK_BLANK_CONFIG_FLAGS(${_cfg})
        endif()
    endforeach()
elseif(CMAKE_BUILD_TYPE MATCHES "^(Release|RelWithDebInfo|MinSizeRel)$")
    ARCMESH_CHECK_BLANK_CONFIG_FLAGS(${CMAKE_BUILD_TYPE})
endif()
# Avoid contraction changes in PatchMatch's near-tie comparisons after
# outlining the pixel loop. Keep the sweep scorer's existing FP model.
if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM" AND WIN32)
    set_source_files_properties(src/geometry/patchmatch.cpp
        PROPERTIES COMPILE_OPTIONS "/fp:strict")
endif()

add_library(arcmesh_geometry STATIC
    src/geometry/camera.cpp
    src/geometry/se3.cpp
    src/geometry/capture_envelope.cpp
    src/geometry/synthetic.cpp
    src/geometry/sweep.cpp
    src/geometry/stereo_prior.cpp
    src/geometry/patchmatch.cpp
    src/geometry/exact_consensus.cpp
    src/geometry/fusion.cpp
    src/geometry/marching_cubes.cpp
    src/geometry/surface_refine.cpp
    src/geometry/surface_placement.cpp
    src/geometry/depth_consensus.cpp
    src/geometry/mesh_audit.cpp
    src/geometry/component_support.cpp
    src/geometry/mesh_orient.cpp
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
    src/gpu/matching.cpp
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
    src/gpu/matching.cpp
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
# Streaming SHA-256 for artifact integrity checks lives with the image codec's
# Windows CNG hashing helpers; the pipeline is otherwise standard-library only.
target_link_libraries(arcmesh_pipeline PUBLIC arcmesh_image)

# The atlas record (atlas.json) writer/reader, kept in a library so the double round-trip
# precision is covered by a real regression test (arcmesh_atlas_record_tests).
add_library(arcmesh_atlas_record STATIC src/app/atlas_record.cpp)
target_compile_features(arcmesh_atlas_record PUBLIC cxx_std_20)
target_include_directories(arcmesh_atlas_record PUBLIC src)
set_target_properties(arcmesh_atlas_record PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(arcmesh_atlas_record PUBLIC arcmesh_geometry arcmesh_image)

add_executable(arcmesh src/app/main.cpp src/app/doctor.cpp src/app/bench.cpp src/app/json.cpp
    src/app/soak.cpp src/app/soak_checkpoint.cpp src/app/image.cpp src/app/colmap.cpp
    src/app/align.cpp src/app/focal_profile.cpp
    src/app/sweep.cpp src/app/patchmatch.cpp src/app/extract.cpp src/app/texture.cpp src/app/reconstruct.cpp src/app/synth.cpp src/app/surface_stage.cpp src/app/surface_export.cpp src/app/readiness.cpp src/app/photos.cpp
    src/app/photometric_bake.cpp
    src/app/exact_feed_confidence.cpp)
target_compile_features(arcmesh PRIVATE cxx_std_20)
set_target_properties(arcmesh PROPERTIES CXX_EXTENSIONS OFF)
target_compile_definitions(arcmesh PRIVATE
    ARCMESH_VERSION="${PROJECT_VERSION}"
    ARCMESH_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    ARCMESH_BUILD_TYPE="$<CONFIG>"
)
target_link_libraries(arcmesh PRIVATE arcmesh_pipeline arcmesh_atlas_record arcmesh_gpu arcmesh_image arcmesh_colmap arcmesh_sfm)
# Copies the pinned OpenCV runtime DLLs next to an executable so the build tree runs
# standalone (vendor binaries stay out of the repo: .tools/ and build/ are git-ignored).
function(arcmesh_copy_opencv_runtime target)
    if(ARCMESH_HAVE_OPENCV AND ARCMESH_OPENCV_RUNTIME_DLLS)
        foreach(_dll ${ARCMESH_OPENCV_RUNTIME_DLLS})
            add_custom_command(TARGET ${target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:${target}>")
        endforeach()
    endif()
endfunction()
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
# W1 native alignment: classical feature extraction, two-view geometry, PnP, the FP64
# Schur bundle adjustment and the incremental driver. Matching itself lives in
# arcmesh_gpu (src/gpu/matching.cpp); this library holds the CPU reference and the model.
#
# Optional pinned classical extraction backend: the OpenCV Windows pack (Apache-2.0)
# installed under the git-ignored .tools/ per Docs/02_platform/windows_toolchain.md.
# ARCMESH_OPENCV_ROOT points at the extracted pack root (the one containing opencv/build);
# it defaults to .tools/opencv-4.10.0 when present. Without it the build stays portable
# and only the native extractor is available (align --extractor opencv then fails with an
# explicit message).
set(ARCMESH_OPENCV_ROOT "" CACHE PATH "Extracted pinned OpenCV pack root (contains opencv/build/OpenCVConfig.cmake)")
if(ARCMESH_OPENCV_ROOT STREQUAL "" AND EXISTS "${CMAKE_SOURCE_DIR}/.tools/opencv-4.10.0/opencv/build/OpenCVConfig.cmake")
    set(ARCMESH_OPENCV_ROOT "${CMAKE_SOURCE_DIR}/.tools/opencv-4.10.0")
endif()
set(ARCMESH_HAVE_OPENCV OFF)
if(ARCMESH_OPENCV_ROOT STREQUAL "")
    message(STATUS "ARCMESH: OpenCV pack not found; building with the native extractor only (set ARCMESH_OPENCV_ROOT to enable --extractor opencv)")
else()
    set(OpenCV_DIR "${ARCMESH_OPENCV_ROOT}/opencv/build")
    find_package(OpenCV REQUIRED)
    set(ARCMESH_HAVE_OPENCV ON)
    message(STATUS "ARCMESH: OpenCV ${OpenCV_VERSION} found at ${ARCMESH_OPENCV_ROOT} (libs: ${OpenCV_LIBS})")
endif()
add_library(arcmesh_sfm STATIC
    src/sfm/linalg.cpp
    src/sfm/model.cpp
    src/sfm/two_view.cpp
    src/sfm/five_point.cpp
    src/sfm/solve.cpp
    src/sfm/features.cpp
    src/sfm/extract_opencv.cpp
    src/sfm/verify_opencv.cpp
    src/sfm/refit_accept.cpp
    src/sfm/camera_qualification.cpp
    src/sfm/matching.cpp
    src/sfm/global_sfm.cpp
    src/sfm/subject_motion.cpp
    src/sfm/background_separation.cpp
    src/sfm/photometric_normalization.cpp
    src/sfm/albedo_recovery.cpp
    src/sfm/subject_handoff.cpp
    src/sfm/incremental.cpp
    src/sfm/island_bridge.cpp
)
target_compile_features(arcmesh_sfm PUBLIC cxx_std_20)
target_include_directories(arcmesh_sfm PUBLIC src)
set_target_properties(arcmesh_sfm PROPERTIES CXX_EXTENSIONS OFF)
target_link_libraries(arcmesh_sfm PUBLIC arcmesh_geometry arcmesh_image arcmesh_gpu)
if(ARCMESH_HAVE_OPENCV)
    target_compile_definitions(arcmesh_sfm PUBLIC ARCMESH_HAVE_OPENCV=1)
    target_include_directories(arcmesh_sfm PUBLIC ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(arcmesh_sfm PUBLIC ${OpenCV_LIBS})
    # Keep the runtime DLL next to every executable that links arcmesh_sfm so the build
    # tree is self-contained (build/ is git-ignored; the vendor pack stays in .tools/).
    file(GLOB ARCMESH_OPENCV_RUNTIME_DLLS
        "${ARCMESH_OPENCV_ROOT}/opencv/build/x64/*/bin/opencv_world*.dll")
    # Both release and debug variants are copied: a Debug exe links opencv_world*d.lib
    # and needs opencv_world*d.dll next to it, a RelWithDebInfo exe the release one.
    arcmesh_copy_opencv_runtime(arcmesh)
endif()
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
# W1 offline evaluation seams: diagnostic tools that score the native verifier/matcher/
# driver against trusted correspondences and compare an align output with an independent
# reference through one global Sim(3). EXCLUDE_FROM_ALL: they are evaluation tooling, never
# part of `arcmesh align`; the only production-code hook is the documented
# AlignOptions::injectedMatches seam, which production never sets.
add_executable(arcmesh_sfm_ablation EXCLUDE_FROM_ALL tools/sfm_ablation.cpp)
set_target_properties(arcmesh_sfm_ablation PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_sfm_ablation PRIVATE cxx_std_20)
target_compile_options(arcmesh_sfm_ablation PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
target_link_libraries(arcmesh_sfm_ablation PRIVATE arcmesh_sfm arcmesh_colmap arcmesh_image)
arcmesh_copy_opencv_runtime(arcmesh_sfm_ablation)
arcmesh_copy_opencv_runtime(arcmesh_sfm_ablation)
# Matched-control attribution: identical fresh features/matches/pair population and one
# focal hypothesis through the native verifier, the pinned OpenCV verifier and the screen
# pair contract. Evaluation-only; never part of production align.
add_executable(arcmesh_align_attribution EXCLUDE_FROM_ALL tools/align_attribution.cpp)
set_target_properties(arcmesh_align_attribution PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_align_attribution PRIVATE cxx_std_20)
target_compile_options(arcmesh_align_attribution PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
target_link_libraries(arcmesh_align_attribution PRIVATE arcmesh_sfm arcmesh_colmap arcmesh_image)
arcmesh_copy_opencv_runtime(arcmesh_align_attribution)
add_executable(arcmesh_sfm_score EXCLUDE_FROM_ALL tools/sfm_score.cpp)
set_target_properties(arcmesh_sfm_score PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_sfm_score PRIVATE cxx_std_20)
target_compile_options(arcmesh_sfm_score PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
target_link_libraries(arcmesh_sfm_score PRIVATE arcmesh_colmap arcmesh_geometry)
arcmesh_copy_opencv_runtime(arcmesh_sfm_score)

add_executable(arcmesh_camera_qualify EXCLUDE_FROM_ALL tools/camera_qualify.cpp)
set_target_properties(arcmesh_camera_qualify PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_camera_qualify PRIVATE cxx_std_20)
target_compile_options(arcmesh_camera_qualify PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
target_link_libraries(arcmesh_camera_qualify PRIVATE arcmesh_sfm arcmesh_colmap arcmesh_geometry)
arcmesh_copy_opencv_runtime(arcmesh_camera_qualify)

# Scratch CPU-first visibility-constrained cell fusion over cached depth artifacts.
# Kept out of the production fuse path so the W2 fuse owner's surfaces are untouched.
add_executable(arcmesh_visibility_fusion EXCLUDE_FROM_ALL tools/visibility_fusion.cpp)
set_target_properties(arcmesh_visibility_fusion PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_visibility_fusion PRIVATE cxx_std_20)
target_link_libraries(arcmesh_visibility_fusion PRIVATE arcmesh_geometry)
# W2 offline evaluation seam: controlled camera x intrinsics x depth-search factor
# experiment (runs/w2-camera-depth-control). EXCLUDE_FROM_ALL: evaluation tooling only;
# it reuses the production CPU sweep (arcmesh::sweepPlanes) and level loader with
# in-memory camera-set swaps and is never part of `arcmesh align`/`reconstruct`.
add_executable(arcmesh_camdepth_control EXCLUDE_FROM_ALL tools/camdepth_control.cpp)
set_target_properties(arcmesh_camdepth_control PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_camdepth_control PRIVATE cxx_std_20)
target_link_libraries(arcmesh_camdepth_control PRIVATE arcmesh_colmap arcmesh_image)
# Offline fixed-graph calibration ablation (W1 dense-calibration milestone): loads an
# exported text model, re-runs one native BA variant on the identical track graph, and
# writes the refined model back. Never part of `arcmesh align`/`reconstruct`.
add_executable(arcmesh_dense_calib_ablation EXCLUDE_FROM_ALL tools/dense_calib_ablation.cpp)
set_target_properties(arcmesh_dense_calib_ablation PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_dense_calib_ablation PRIVATE cxx_std_20)
target_compile_options(arcmesh_dense_calib_ablation PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
target_link_libraries(arcmesh_dense_calib_ablation PRIVATE arcmesh_sfm arcmesh_colmap arcmesh_geometry)
# W2 evaluation seam: run the production extractor on a frozen field.tsdf with
# opt-in MarchingCubesOptions (flag-off output must stay byte-identical to the
# product mesh). EXCLUDE_FROM_ALL; never part of `arcmesh reconstruct`/export.
add_executable(arcmesh_stage_isolation EXCLUDE_FROM_ALL tools/stage_isolation.cpp)
set_target_properties(arcmesh_stage_isolation PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_stage_isolation PRIVATE cxx_std_20)
target_link_libraries(arcmesh_stage_isolation PRIVATE arcmesh_geometry arcmesh_image arcmesh_colmap)
add_executable(arcmesh_epipolar_probe EXCLUDE_FROM_ALL tools/epipolar_probe.cpp)
set_target_properties(arcmesh_epipolar_probe PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_epipolar_probe PRIVATE cxx_std_20)
target_link_libraries(arcmesh_epipolar_probe PRIVATE arcmesh_geometry arcmesh_image)
add_executable(arcmesh_camera_receipt EXCLUDE_FROM_ALL tools/camera_receipt.cpp)
set_target_properties(arcmesh_camera_receipt PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_camera_receipt PRIVATE cxx_std_20)
target_link_libraries(arcmesh_camera_receipt PRIVATE arcmesh_geometry)
add_executable(arcmesh_fuse_depth_dir EXCLUDE_FROM_ALL tools/fuse_depth_dir.cpp)
set_target_properties(arcmesh_fuse_depth_dir PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_fuse_depth_dir PRIVATE cxx_std_20)
target_link_libraries(arcmesh_fuse_depth_dir PRIVATE arcmesh_geometry)
add_executable(arcmesh_depth_consensus EXCLUDE_FROM_ALL tools/depth_consensus.cpp)
set_target_properties(arcmesh_depth_consensus PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_depth_consensus PRIVATE cxx_std_20)
target_link_libraries(arcmesh_depth_consensus PRIVATE arcmesh_geometry)
add_executable(arcmesh_surface_placement EXCLUDE_FROM_ALL tools/surface_placement.cpp)
set_target_properties(arcmesh_surface_placement PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_surface_placement PRIVATE cxx_std_20)
target_link_libraries(arcmesh_surface_placement PRIVATE arcmesh_geometry)
add_executable(arcmesh_extract_field EXCLUDE_FROM_ALL tools/extract_field.cpp)
set_target_properties(arcmesh_extract_field PROPERTIES CXX_EXTENSIONS OFF)
target_compile_features(arcmesh_extract_field PRIVATE cxx_std_20)
target_link_libraries(arcmesh_extract_field PRIVATE arcmesh_geometry)
include(CTest)
option(ARCMESH_ONEDNN_PROBE "Build the standalone oneDNN GPU conformance probe" OFF)
option(ARCMESH_TINY_NN_PROBE "Build the standalone tiny-dpcpp-nn audit" OFF)
option(ARCMESH_RESIDENT_TRAIN_PROBE "Build the bounded T036 resident oneDNN training probe" OFF)
option(ARCMESH_RESIDENT_CONV_PROBE "Build the bounded T036 resident oneDNN convolution probe" OFF)
option(ARCMESH_RESIDENT_GRAPH_PROBE "Build the bounded T036 resident multi-op graph probe" OFF)
option(ARCMESH_PTI_PROBE "Build the opt-in PTI View copy-trace control and PTI-instrumented graph probe" OFF)
if(ARCMESH_ONEDNN_PROBE OR ARCMESH_TINY_NN_PROBE OR ARCMESH_RESIDENT_TRAIN_PROBE OR ARCMESH_RESIDENT_CONV_PROBE OR ARCMESH_RESIDENT_GRAPH_PROBE OR ARCMESH_PTI_PROBE)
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

    # Supported monitored launch path. The launcher owns the monitor/fixture in a
    # kill-on-close Job before resume, holds the named lease for the attempt, and writes
    # a machine-readable receipt. The fixture exists for focused ownership tests.
    add_executable(arcmesh_supervisor_launch tools/supervisor_launch.cpp)
    set_target_properties(arcmesh_supervisor_launch PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_supervisor_launch PRIVATE cxx_std_20)
    target_include_directories(arcmesh_supervisor_launch PRIVATE src)

    add_executable(arcmesh_supervisor_fixture tools/supervisor_fixture.cpp)
    set_target_properties(arcmesh_supervisor_fixture PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_supervisor_fixture PRIVATE cxx_std_20)
endif()
if(BUILD_TESTING)
    if(WIN32)
        # Native supervisor tests use the real launcher and fixture; the fixture writes
        # its first-action Job proof before doing any work.
        add_executable(arcmesh_supervisor_tests tests/tools/supervisor_tests.cpp)
        set_target_properties(arcmesh_supervisor_tests PROPERTIES CXX_EXTENSIONS OFF)
        target_compile_features(arcmesh_supervisor_tests PRIVATE cxx_std_20)
        target_include_directories(arcmesh_supervisor_tests PRIVATE src)
        add_dependencies(arcmesh_supervisor_tests arcmesh_supervisor_launch
                         arcmesh_supervisor_fixture)
        add_test(NAME arcmesh_supervisor
                 COMMAND arcmesh_supervisor_tests
                         $<TARGET_FILE:arcmesh_supervisor_launch>
                         $<TARGET_FILE:arcmesh_supervisor_fixture>)
        set_tests_properties(arcmesh_supervisor PROPERTIES LABELS supervisor TIMEOUT 180)
    endif()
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

    add_executable(arcmesh_global_sfm_tests tests/sfm/global_sfm_tests.cpp)
    set_target_properties(arcmesh_global_sfm_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_global_sfm_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_global_sfm_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_global_sfm_tests PRIVATE arcmesh_sfm)
    add_test(NAME arcmesh_global_sfm COMMAND arcmesh_global_sfm_tests)
    set_tests_properties(arcmesh_global_sfm PROPERTIES LABELS sfm TIMEOUT 180)
    add_executable(arcmesh_pair_refit_tests tests/sfm/pair_refit_tests.cpp)
    set_target_properties(arcmesh_pair_refit_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_pair_refit_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_pair_refit_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_pair_refit_tests PRIVATE arcmesh_sfm)
    arcmesh_copy_opencv_runtime(arcmesh_pair_refit_tests)
    add_test(NAME arcmesh_pair_refit COMMAND arcmesh_pair_refit_tests)
    set_tests_properties(arcmesh_pair_refit PROPERTIES LABELS sfm TIMEOUT 120)
    add_executable(arcmesh_refit_accept_tests tests/sfm/refit_accept_tests.cpp)
    set_target_properties(arcmesh_refit_accept_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_refit_accept_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_refit_accept_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_refit_accept_tests PRIVATE arcmesh_sfm)
    arcmesh_copy_opencv_runtime(arcmesh_refit_accept_tests)
    add_test(NAME arcmesh_refit_accept COMMAND arcmesh_refit_accept_tests)
    set_tests_properties(arcmesh_refit_accept PROPERTIES LABELS sfm TIMEOUT 120)
    add_executable(arcmesh_camera_qualification_tests tests/sfm/camera_qualification_tests.cpp)
    set_target_properties(arcmesh_camera_qualification_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_camera_qualification_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_camera_qualification_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_camera_qualification_tests PRIVATE arcmesh_sfm)
    arcmesh_copy_opencv_runtime(arcmesh_camera_qualification_tests)
    add_test(NAME arcmesh_camera_qualification COMMAND arcmesh_camera_qualification_tests)
    set_tests_properties(arcmesh_camera_qualification PROPERTIES LABELS sfm TIMEOUT 180)
    add_executable(arcmesh_subject_motion_tests tests/sfm/subject_motion_tests.cpp)
    set_target_properties(arcmesh_subject_motion_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_subject_motion_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_subject_motion_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_subject_motion_tests PRIVATE arcmesh_sfm)
    arcmesh_copy_opencv_runtime(arcmesh_subject_motion_tests)
    add_test(NAME arcmesh_subject_motion COMMAND arcmesh_subject_motion_tests)
    set_tests_properties(arcmesh_subject_motion PROPERTIES LABELS sfm TIMEOUT 180)
    add_executable(arcmesh_subject_handoff_tests tests/sfm/subject_handoff_tests.cpp)
    set_target_properties(arcmesh_subject_handoff_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_subject_handoff_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_subject_handoff_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_subject_handoff_tests PRIVATE arcmesh_sfm)
    arcmesh_copy_opencv_runtime(arcmesh_subject_handoff_tests)
    add_test(NAME arcmesh_subject_handoff COMMAND arcmesh_subject_handoff_tests)
    set_tests_properties(arcmesh_subject_handoff PROPERTIES LABELS sfm TIMEOUT 180)
    add_executable(arcmesh_background_separation_tests tests/sfm/background_separation_tests.cpp)
    set_target_properties(arcmesh_background_separation_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_background_separation_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_background_separation_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_background_separation_tests PRIVATE arcmesh_sfm)
    arcmesh_copy_opencv_runtime(arcmesh_background_separation_tests)
    add_test(NAME arcmesh_background_separation COMMAND arcmesh_background_separation_tests)
    set_tests_properties(arcmesh_background_separation PROPERTIES LABELS sfm TIMEOUT 180)
    add_executable(arcmesh_photometric_normalization_tests tests/sfm/photometric_normalization_tests.cpp)
    set_target_properties(arcmesh_photometric_normalization_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_photometric_normalization_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_photometric_normalization_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_photometric_normalization_tests PRIVATE arcmesh_sfm arcmesh_image)
    arcmesh_copy_opencv_runtime(arcmesh_photometric_normalization_tests)
    add_test(NAME arcmesh_photometric_normalization COMMAND arcmesh_photometric_normalization_tests)
    set_tests_properties(arcmesh_photometric_normalization PROPERTIES LABELS sfm TIMEOUT 120)
    add_executable(arcmesh_albedo_recovery_tests tests/sfm/albedo_recovery_tests.cpp)
    set_target_properties(arcmesh_albedo_recovery_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_albedo_recovery_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_albedo_recovery_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_albedo_recovery_tests PRIVATE arcmesh_sfm)
    arcmesh_copy_opencv_runtime(arcmesh_albedo_recovery_tests)
    add_test(NAME arcmesh_albedo_recovery COMMAND arcmesh_albedo_recovery_tests)
    set_tests_properties(arcmesh_albedo_recovery PROPERTIES LABELS sfm TIMEOUT 180)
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
    add_executable(arcmesh_exact_consensus_tests tests/geometry/exact_consensus_tests.cpp)
    set_target_properties(arcmesh_exact_consensus_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_exact_consensus_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_exact_consensus_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(arcmesh_exact_consensus_tests PRIVATE arcmesh_geometry)
    add_test(NAME arcmesh_exact_consensus COMMAND arcmesh_exact_consensus_tests)
    set_tests_properties(arcmesh_exact_consensus PROPERTIES LABELS geometry TIMEOUT 600)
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
    add_executable(arcmesh_surface_placement_tests tests/geometry/surface_placement_tests.cpp)
    set_target_properties(arcmesh_surface_placement_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_surface_placement_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_surface_placement_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(arcmesh_surface_placement_tests PRIVATE arcmesh_geometry)
    add_test(NAME arcmesh_surface_placement COMMAND arcmesh_surface_placement_tests)
    set_tests_properties(arcmesh_surface_placement PROPERTIES LABELS geometry TIMEOUT 120)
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
    add_executable(arcmesh_mesh_orient_tests tests/geometry/mesh_orient_tests.cpp)
    set_target_properties(arcmesh_mesh_orient_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_mesh_orient_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_mesh_orient_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(arcmesh_mesh_orient_tests PRIVATE arcmesh_geometry)
    add_test(NAME arcmesh_mesh_orient COMMAND arcmesh_mesh_orient_tests)
    set_tests_properties(arcmesh_mesh_orient PROPERTIES LABELS geometry TIMEOUT 60)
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
    target_link_libraries(arcmesh_pipeline_tests PRIVATE arcmesh_pipeline arcmesh_geometry arcmesh_image)
    add_test(NAME arcmesh_pipeline COMMAND arcmesh_pipeline_tests)
    set_tests_properties(arcmesh_pipeline PROPERTIES LABELS app TIMEOUT 300)
    # Production-entry contract: drives the shipped `arcmesh reconstruct` binary
    # through a 33-view analytic capture, a cold budget refusal, a valid bounded
    # resume, and a refused finer job that must keep a verified prior field/mesh.
    add_executable(arcmesh_reconstruct_budget_tests tests/app/reconstruct_budget_tests.cpp)
    set_target_properties(arcmesh_reconstruct_budget_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_reconstruct_budget_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_reconstruct_budget_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    add_dependencies(arcmesh_reconstruct_budget_tests arcmesh)
    add_test(NAME arcmesh_reconstruct_budget
        COMMAND arcmesh_reconstruct_budget_tests $<TARGET_FILE:arcmesh>)
    set_tests_properties(arcmesh_reconstruct_budget PROPERTIES LABELS app TIMEOUT 300)
    # Checkpoint reuse across a byte-identical copy/relocation, plus tampered
    # artifacts/inputs and changed settings, through the shipped CLI.
    add_executable(arcmesh_reconstruct_reuse_tests tests/app/reconstruct_reuse_tests.cpp)
    set_target_properties(arcmesh_reconstruct_reuse_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_reconstruct_reuse_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_reconstruct_reuse_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    add_dependencies(arcmesh_reconstruct_reuse_tests arcmesh)
    target_link_libraries(arcmesh_reconstruct_reuse_tests PRIVATE arcmesh_geometry)
    add_test(NAME arcmesh_reconstruct_reuse
        COMMAND arcmesh_reconstruct_reuse_tests $<TARGET_FILE:arcmesh>)
    set_tests_properties(arcmesh_reconstruct_reuse PROPERTIES LABELS app TIMEOUT 600)
    # Host-only opt-in GPU dense contract: dense_backend.h admission policy
    # and photos/reconstruct parsing refusals on nonexistent paths, all
    # landing before any device discovery. The test generates no fixture
    # data, reads no generated data, and never clears a directory.
    # Deliberately NOT labelled gpu: it touches no device and must run
    # under `ctest -LE gpu`.
    add_executable(arcmesh_gpu_dense_tests tests/app/gpu_dense_tests.cpp)
    set_target_properties(arcmesh_gpu_dense_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_gpu_dense_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_gpu_dense_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(arcmesh_gpu_dense_tests PRIVATE arcmesh_pipeline)
    add_dependencies(arcmesh_gpu_dense_tests arcmesh)
    add_test(NAME arcmesh_gpu_dense
        COMMAND arcmesh_gpu_dense_tests $<TARGET_FILE:arcmesh>)
    set_tests_properties(arcmesh_gpu_dense PROPERTIES LABELS app TIMEOUT 300)
    add_executable(arcmesh_readiness_tests tests/app/readiness_tests.cpp)
    set_target_properties(arcmesh_readiness_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_readiness_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_readiness_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    add_test(NAME arcmesh_readiness COMMAND arcmesh_readiness_tests)
    set_tests_properties(arcmesh_readiness PROPERTIES LABELS app TIMEOUT 60)
    add_executable(arcmesh_depth_range_tests tests/app/depth_range_tests.cpp)
    set_target_properties(arcmesh_depth_range_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_depth_range_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_depth_range_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(arcmesh_depth_range_tests PRIVATE
        arcmesh_colmap arcmesh_geometry arcmesh_image)
    add_test(NAME arcmesh_depth_range COMMAND arcmesh_depth_range_tests)
    set_tests_properties(arcmesh_depth_range PROPERTIES LABELS app TIMEOUT 60)
    # Exact-feed fusion confidence (surface-completeness): support-fraction
    # weighting derived from exact-consensus per-pixel support, at the seam the
    # fuse stage calls. CPU-only, no SYCL: compiles exact_feed_confidence.cpp
    # directly alongside the test.
    add_executable(arcmesh_exact_feed_confidence_tests
        tests/app/exact_feed_confidence_tests.cpp src/app/exact_feed_confidence.cpp)
    set_target_properties(arcmesh_exact_feed_confidence_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_exact_feed_confidence_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_exact_feed_confidence_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/app)
    target_link_libraries(arcmesh_exact_feed_confidence_tests PRIVATE arcmesh_geometry arcmesh_image)
    add_test(NAME arcmesh_exact_feed_confidence COMMAND arcmesh_exact_feed_confidence_tests)
    set_tests_properties(arcmesh_exact_feed_confidence PROPERTIES LABELS app TIMEOUT 60)
    add_executable(arcmesh_atlas_record_tests tests/app/atlas_record_tests.cpp)
    set_target_properties(arcmesh_atlas_record_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_atlas_record_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_atlas_record_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(arcmesh_atlas_record_tests PRIVATE arcmesh_atlas_record arcmesh_geometry)
    add_test(NAME arcmesh_atlas_record COMMAND arcmesh_atlas_record_tests)
    set_tests_properties(arcmesh_atlas_record PROPERTIES LABELS app TIMEOUT 60)
    # W95 production-seam normal-repair regression: drives exportGlbChecked
    # directly (orient -> UV swap -> optional fill -> localized split -> writeGlb).
    add_executable(arcmesh_surface_export_tests tests/app/surface_export_tests.cpp src/app/surface_export.cpp)
    set_target_properties(arcmesh_surface_export_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_surface_export_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_surface_export_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/app)
    target_link_libraries(arcmesh_surface_export_tests PRIVATE arcmesh_geometry arcmesh_image)
    add_test(NAME arcmesh_surface_export COMMAND arcmesh_surface_export_tests)
    set_tests_properties(arcmesh_surface_export PROPERTIES LABELS app TIMEOUT 120)
    add_executable(arcmesh_atlas_compact_tests tests/geometry/atlas_compact_tests.cpp)
    set_target_properties(arcmesh_atlas_compact_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_atlas_compact_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_atlas_compact_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(arcmesh_atlas_compact_tests PRIVATE arcmesh_geometry)
    add_test(NAME arcmesh_atlas_compact COMMAND arcmesh_atlas_compact_tests)
    set_tests_properties(arcmesh_atlas_compact PROPERTIES LABELS geometry TIMEOUT 300)
    add_executable(arcmesh_colmap_tests tests/colmap/model_tests.cpp)
    set_target_properties(arcmesh_colmap_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_colmap_tests PRIVATE cxx_std_20)
    target_compile_definitions(arcmesh_colmap_tests PRIVATE
        ARCMESH_IMAGE_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/images")
    target_link_libraries(arcmesh_colmap_tests PRIVATE arcmesh_colmap)
    add_test(NAME arcmesh_colmap COMMAND arcmesh_colmap_tests)
    set_tests_properties(arcmesh_colmap PROPERTIES LABELS colmap TIMEOUT 120)
    add_executable(arcmesh_sfm_tests tests/sfm/sfm_tests.cpp)
    set_target_properties(arcmesh_sfm_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_sfm_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_sfm_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(arcmesh_sfm_tests PRIVATE arcmesh_sfm arcmesh_colmap arcmesh_image)
    arcmesh_copy_opencv_runtime(arcmesh_sfm_tests)
    # arcmesh_sfm as three disjoint shards (same binary, env-filtered by
    # exact subtest name): two heavy subtests measured 91 s and 71 s of the
    # ~156 s serial test, the other 23 together ~7 s, so the split wall is
    # bounded by the 91 s shard. The union of the filters is every subtest
    # in sfm_tests.cpp main(); no assertion changes. test_speed.py's
    # recorded-slow list names the two heavy shards.
    add_test(NAME arcmesh_sfm_endtoend COMMAND arcmesh_sfm_tests)
    set_tests_properties(arcmesh_sfm_endtoend PROPERTIES LABELS sfm TIMEOUT 600
        ENVIRONMENT "ARCMESH_SFM_TEST_FILTER=endToEndSynthetic")
    add_test(NAME arcmesh_sfm_graph_growth COMMAND arcmesh_sfm_tests)
    set_tests_properties(arcmesh_sfm_graph_growth PROPERTIES LABELS sfm TIMEOUT 600
        ENVIRONMENT "ARCMESH_SFM_TEST_FILTER=graphGrowthAdversarial")
    add_test(NAME arcmesh_sfm_fast_rest COMMAND arcmesh_sfm_tests)
    set_tests_properties(arcmesh_sfm_fast_rest PROPERTIES LABELS sfm TIMEOUT 600
        ENVIRONMENT "ARCMESH_SFM_TEST_FILTER=linalg,choleskyFactorReuse,bundleFrozenBlocks,twoView,fivePoint,loPnp,twoViewNoisyOutliers,refineDegeneratePose,pnpAndBundle,matchingCpu,matchingRatioSemantics,matchingBothSweep,similarity3,pnPRobustOpencv,sharedIntrinsicsRecovery,commonValidationAdversarial,cameraPolish,cvRefine,structureQuarantine,jointCalibrationK2,ppGuard,candidateRanking,autoPolicyAdoption")
    add_executable(arcmesh_sfm_camera_export_tests tests/sfm/camera_export_tests.cpp)
    set_target_properties(arcmesh_sfm_camera_export_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_sfm_camera_export_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_sfm_camera_export_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_sfm_camera_export_tests PRIVATE arcmesh_sfm arcmesh_colmap arcmesh_image)
    arcmesh_copy_opencv_runtime(arcmesh_sfm_camera_export_tests)
    add_test(NAME arcmesh_sfm_camera_export COMMAND arcmesh_sfm_camera_export_tests)
    set_tests_properties(arcmesh_sfm_camera_export PROPERTIES LABELS sfm TIMEOUT 120)
    add_executable(arcmesh_photos_publication_tests tests/app/photos_publication_tests.cpp)
    target_compile_features(arcmesh_photos_publication_tests PRIVATE cxx_std_20)
    target_include_directories(arcmesh_photos_publication_tests PRIVATE src)
    add_test(NAME arcmesh_photos_publication COMMAND arcmesh_photos_publication_tests)
    set_tests_properties(arcmesh_photos_publication PROPERTIES LABELS app)

    # Camera-recovery release acceptance (binary-level): demoted plain default,
    # opt-in --auto-policy adoption rule, explicit-arm bypass, and failed-retry
    # diagnostics preservation. Needs a Python interpreter with numpy/PIL;
    # absent otherwise (unit coverage in arcmesh_sfm remains).
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME arcmesh_camera_recovery_acceptance
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/camera_recovery_acceptance.py
                --exe $<TARGET_FILE:arcmesh> --work ${CMAKE_CURRENT_BINARY_DIR}/camera-recovery-acceptance)
        set_tests_properties(arcmesh_camera_recovery_acceptance PROPERTIES LABELS app TIMEOUT 1200)
        # The workflow acceptance as two CTest tests (--only subcases of one
        # script, same checks): the positive capture dominates the suite, the
        # negative refusal is independent state-disjoint work a scheduler can
        # overlap. Standalone script default remains both, sequentially.
        add_test(NAME arcmesh_photos_positive_acceptance
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/photos_workflow_acceptance.py
                --exe $<TARGET_FILE:arcmesh> --work ${CMAKE_CURRENT_BINARY_DIR}/photos-positive-acceptance --only positive)
        set_tests_properties(arcmesh_photos_positive_acceptance PROPERTIES LABELS app TIMEOUT 3000)
        add_test(NAME arcmesh_photos_negative_acceptance
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/photos_workflow_acceptance.py
                --exe $<TARGET_FILE:arcmesh> --work ${CMAKE_CURRENT_BINARY_DIR}/photos-negative-acceptance --only negative)
        set_tests_properties(arcmesh_photos_negative_acceptance PROPERTIES LABELS app TIMEOUT 1200)
        add_test(NAME arcmesh_photos_lighting_cli
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/photos_lighting_cli_test.py
                --exe $<TARGET_FILE:arcmesh> --work ${CMAKE_CURRENT_BINARY_DIR}/photos-lighting-cli)
        set_tests_properties(arcmesh_photos_lighting_cli PROPERTIES LABELS app TIMEOUT 120)
        # test_speed.py self-tests (ctest stubbed; no native workload).
        add_test(NAME arcmesh_test_speed_tool
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/tool/test_speed_tests.py)
        set_tests_properties(arcmesh_test_speed_tool PROPERTIES LABELS tool TIMEOUT 120)
    endif()
    add_executable(arcmesh_gpu_matching_tests tests/gpu/matching.cpp)
    set_target_properties(arcmesh_gpu_matching_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_gpu_matching_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_gpu_matching_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_gpu_matching_tests PRIVATE arcmesh_gpu arcmesh_sfm)
    add_test(NAME arcmesh_gpu_matching COMMAND arcmesh_gpu_matching_tests)
    set_tests_properties(arcmesh_gpu_matching PROPERTIES LABELS gpu TIMEOUT 300 RUN_SERIAL TRUE)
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
    # Pure host-accounting test for the GPU result-to-field conversion. It does
    # not call Level Zero discovery, so it runs on CPU-only dispatch.
    add_test(NAME arcmesh_gpu_conversion COMMAND arcmesh_gpu_fusion_tests --conversion-only)
    set_tests_properties(arcmesh_gpu_conversion PROPERTIES LABELS app TIMEOUT 60)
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
    # Pure telemetry accounting (header-only accumulator): no device.
    add_executable(arcmesh_kernel_telemetry_tests tests/gpu/kernel_telemetry_tests.cpp)
    set_target_properties(arcmesh_kernel_telemetry_tests PROPERTIES CXX_EXTENSIONS OFF)
    target_compile_features(arcmesh_kernel_telemetry_tests PRIVATE cxx_std_20)
    target_compile_options(arcmesh_kernel_telemetry_tests PRIVATE ${ARCMESH_SYCL_COMPILE_OPTIONS})
    target_link_libraries(arcmesh_kernel_telemetry_tests PRIVATE arcmesh_gpu)
    add_test(NAME arcmesh_kernel_telemetry COMMAND arcmesh_kernel_telemetry_tests)
    set_tests_properties(arcmesh_kernel_telemetry PROPERTIES LABELS geometry TIMEOUT 60)
endif()

# W4 desktop workbench: separate native Win32 GUI target (additive, isolated).
# CPU-only: links the geometry/image/colmap libraries, never the SYCL GPU
# stack, so the workbench builds and runs independently of the device toolchain.
option(ARCMESH_BUILD_WORKBENCH "Build the native W4 desktop workbench GUI" ON)
if(WIN32 AND ARCMESH_BUILD_WORKBENCH)
    add_executable(arcmesh_workbench
        src/workbench/main.cpp
        src/workbench/viewport.cpp
        src/workbench/job.cpp
    )
    set_target_properties(arcmesh_workbench PROPERTIES
        CXX_EXTENSIONS OFF
        WIN32_EXECUTABLE ON
    )
    target_compile_features(arcmesh_workbench PRIVATE cxx_std_20)
    # Sources are UTF-8 (labels contain typographic characters).
    target_compile_options(arcmesh_workbench PRIVATE /utf-8)
    target_include_directories(arcmesh_workbench PRIVATE src)
    target_link_libraries(arcmesh_workbench PRIVATE
        arcmesh_geometry
        arcmesh_image
        arcmesh_colmap
        user32 gdi32 comdlg32 ole32 shell32 bcrypt uuid
    )
endif()
