# The native core (ADR-0009, QS-702). scikit-build-core runs this; build with `uv sync` or `uv build`.
cmake_minimum_required(VERSION 3.26...3.31)
project(${SKBUILD_PROJECT_NAME} VERSION ${SKBUILD_PROJECT_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# One module for Python 3.12 and later, through the stable ABI (ADR-0009 D2).
# scikit-build-core sets SKBUILD_SABI_COMPONENT from wheel.py-api in pyproject.toml.
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})
find_package(nanobind CONFIG REQUIRED)

# The SIMD kernels need no compiler flags: avx2.cpp turns AVX2 on for itself, and dispatch.cpp checks
# the processor when the module loads (QS-705).
nanobind_add_module(_native STABLE_ABI NB_STATIC src/native/module.cpp
                    src/native/simd/dispatch.cpp src/native/simd/avx2.cpp src/native/simd/neon.cpp)
target_include_directories(_native PRIVATE src/native/include)

# Threads (ADR-0009 D5). On Windows, MSVC's own OpenMP 2.0 runtime (vcomp140.dll): the kernels'
# loops use signed 64-bit indices, which it supports, and unlike the LLVM runtime it may be shipped
# inside a wheel (QS-709). Apple's clang has no OpenMP: the libomp in OpenMP_ROOT is used if that's
# set (the wheels build one, environment/build_libomp.sh), else Homebrew's if it's installed;
# without either the module is single-threaded and ketjet.native_info() says so.
if(APPLE AND NOT DEFINED OpenMP_ROOT AND NOT DEFINED ENV{OpenMP_ROOT})
  execute_process(COMMAND brew --prefix libomp OUTPUT_VARIABLE homebrew_libomp
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(homebrew_libomp)
    set(OpenMP_ROOT "${homebrew_libomp}")
  endif()
endif()
find_package(OpenMP COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_link_libraries(_native PRIVATE OpenMP::OpenMP_CXX)
  message(STATUS "ketjet: OpenMP ${OpenMP_CXX_VERSION}, multithreaded kernels")
else()
  message(STATUS "ketjet: no OpenMP, single-threaded kernels")
  if(NOT MSVC)
    target_compile_options(_native PRIVATE -Wno-unknown-pragmas)
  endif()
endif()

if(MSVC)
  # MSVC reports __cplusplus as 199711L unless told otherwise.
  target_compile_options(_native PRIVATE /W4 /Zc:__cplusplus)
else()
  target_compile_options(_native PRIVATE -Wall -Wextra -Wpedantic)
endif()

install(TARGETS _native LIBRARY DESTINATION ketjet)
