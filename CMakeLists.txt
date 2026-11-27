cmake_minimum_required(VERSION 3.25)
project(ARCMesh VERSION 0.1.0 LANGUAGES CXX)

add_executable(arcmesh src/app/main.cpp)
target_compile_features(arcmesh PRIVATE cxx_std_20)
set_target_properties(arcmesh PROPERTIES CXX_EXTENSIONS OFF)
target_compile_definitions(arcmesh PRIVATE ARCMESH_VERSION="${PROJECT_VERSION}")

include(CTest)
if(BUILD_TESTING)
    add_test(NAME arcmesh_smoke COMMAND arcmesh --version)
endif()
