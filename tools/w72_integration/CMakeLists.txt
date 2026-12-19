# W72 isolated opt-in native Windows CPU qualification (evaluation only).
#
# Real pipeline handoff on already-reconstructed synthetic meshes: a retained
# PLY is atlas-charted (production buildAtlasCompact), baked from the original
# RGBs through production cameras (production COLMAP loader + loadLevelView +
# the View::finalise convention) with production bakeTexture, and exported
# through the ACTUAL application function
# arcmesh::app::surface::exportGlbChecked (src/app/surface_export.cpp,
# "preserve") exactly as in the W70 target. This project pulls in the exact
# unchanged W66 standalone project (tools/w66_integration, which pulls the
# exact W65 project) for the candidate geometry library and image library,
# then adds its own surface_export library target and probe. Nothing of the
# export, atlas, bake, camera or image code is copied into the probe beyond
# the thin stage wrappers documented in w72_probe.cpp (finalise / density /
# atlas-request), which call the same production geometry APIs the wrappers
# in src/app/surface_stage.cpp call; that TU also contains the GPU sweep and
# fusion paths, so (as in W70) it is not linked into this CPU probe.
#
# Probe modes:
#   denominators  geometry-only freeze support: mesh census + per-held-view
#                 covered-pixel denominators from renderUntextured. No bake,
#                 no RGB colour is read (cameras come from cameraForImage +
#                 scaledIntrinsics at the frozen scale).
#   run           the single retained evaluation path: PLY -> views (bake set
#                 and disjoint held-out set by image name) -> finalise ->
#                 derived density -> atlas -> bake -> evaluate (+held-out) ->
#                 per-component unpainted -> exportGlbChecked("preserve") ->
#                 native validateGlb + readGlbGeometry round-trip multisets.
cmake_minimum_required(VERSION 3.25)
project(w72_integration LANGUAGES CXX)

get_filename_component(W72_REPO "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

if(NOT WIN32)
    message(FATAL_ERROR "W72 integration build is Windows/MSVC only")
endif()

# Exact unchanged W66 stack (which pulls in the exact unchanged W65 stack).
add_subdirectory("${W72_REPO}/tools/w66_integration" "${CMAKE_BINARY_DIR}/w66_integration")

# The ACTUAL CPU-only application export TU, unmodified (same pattern as W70).
add_library(w72_surface_export STATIC "${W72_REPO}/src/app/surface_export.cpp")
set_target_properties(w72_surface_export PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w72_surface_export)
target_compile_features(w72_surface_export PRIVATE cxx_std_20)
target_include_directories(w72_surface_export PRIVATE
    "${W72_REPO}/tools/w61_lowmem/overlay"
    "${W72_REPO}/src")

# Production COLMAP text-model loader TU (CPU-only), compiled into the probe
# so the probe uses the production camera conversion incl. RADIAL distortion.
add_executable(w72_probe_cand
    "${CMAKE_CURRENT_SOURCE_DIR}/w72_probe.cpp"
    "${W72_REPO}/src/colmap/model.cpp")
set_target_properties(w72_probe_cand PROPERTIES CXX_EXTENSIONS OFF
    OUTPUT_NAME w72_probe_cand)
target_compile_features(w72_probe_cand PRIVATE cxx_std_20)
target_include_directories(w72_probe_cand PRIVATE "${W72_REPO}/src/app")
target_link_libraries(w72_probe_cand PRIVATE w72_surface_export w65_geom_cand w65_image)
