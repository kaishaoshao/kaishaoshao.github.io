# Standalone CMake project for native libhipvortex + unit test (Chapter 7 / L07.2)
cmake_minimum_required(VERSION 3.20)
project(hipvortex LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_VORTEX_SDK "Link against real Vortex libvortex (-DHAVE_VORTEX2_H)" OFF)
set(VORTEX_HOME "/home/kaikai/vortex-word/vortex" CACHE PATH "Path to Vortex source root")
set(VORTEX_BUILD "${VORTEX_HOME}/build64" CACHE PATH "Path to Vortex build64 directory")

add_library(hipvortex SHARED
  hip_vortex.cpp
)

target_include_directories(hipvortex
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
)

if(USE_VORTEX_SDK)
  target_compile_definitions(hipvortex PRIVATE HAVE_VORTEX2_H=1)
  target_include_directories(hipvortex PRIVATE
    "${VORTEX_HOME}/sw/runtime/include"
    "${VORTEX_BUILD}/sw"
  )
  target_link_directories(hipvortex PRIVATE "${VORTEX_BUILD}/sw/runtime")
  target_link_libraries(hipvortex PRIVATE vortex pthread)
  set_target_properties(hipvortex PROPERTIES
    BUILD_RPATH "${VORTEX_BUILD}/sw/runtime"
    INSTALL_RPATH "$ORIGIN"
  )
else()
  target_link_libraries(hipvortex PRIVATE pthread)
endif()

add_executable(test_runtime_unit test_runtime_unit.cpp)
target_link_libraries(test_runtime_unit PRIVATE hipvortex)
