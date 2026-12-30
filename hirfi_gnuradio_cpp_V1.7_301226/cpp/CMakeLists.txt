cmake_minimum_required(VERSION 3.15)
# V1.1_121226
project(hi_rfi_clean VERSION 1.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP)   # optional: multi-threaded network

# header-only library target
add_library(hi_rfi_clean INTERFACE)
target_include_directories(hi_rfi_clean INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
if(OpenMP_CXX_FOUND)
  target_link_libraries(hi_rfi_clean INTERFACE OpenMP::OpenMP_CXX)
endif()
if(MSVC)
  target_compile_options(hi_rfi_clean INTERFACE /bigobj)   # the embedded weights are a large array
endif()

# command-line cleaner for ezCol files
add_executable(ezcol_clean ezcol_clean.cpp)
target_link_libraries(ezcol_clean PRIVATE hi_rfi_clean)

# C-callable DLL / shared library (C#, Delphi, VB, Python ctypes ...)
add_library(hi_rfi_clean_dll SHARED hi_rfi_c_api.cpp)
set_target_properties(hi_rfi_clean_dll PROPERTIES OUTPUT_NAME hi_rfi_clean)
target_link_libraries(hi_rfi_clean_dll PRIVATE hi_rfi_clean)

# check against the Python reference (see README_cpp.md)
add_executable(check_vs_python check_vs_python.cpp)
target_link_libraries(check_vs_python PRIVATE hi_rfi_clean)
