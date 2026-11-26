# Standalone CMake skeleton for native libhipvortex (Chapter 7 / L07.2)
cmake_minimum_required(VERSION 3.20)
project(hipvortex LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(VORTEX_HOME "/home/kaikai/vortex-word/vortex" CACHE PATH "Path to Vortex source root")
set(VORTEX_BUILD "${VORTEX_HOME}/build64" CACHE PATH "Path to Vortex build64 directory")

add_library(hipvortex SHARED
  hip_vortex.cpp
)

target_include_directories(hipvortex
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
  PRIVATE
    "${VORTEX_HOME}/sw/runtime/include"
    "${VORTEX_BUILD}/sw"
)

target_link_directories(hipvortex PRIVATE
  "${VORTEX_BUILD}/sw/runtime"
)

target_link_libraries(hipvortex PRIVATE
  vortex
  pthread
)

set_target_properties(hipvortex PROPERTIES
  BUILD_RPATH "${VORTEX_BUILD}/sw/runtime"
  INSTALL_RPATH "$ORIGIN"
)
