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

nanobind_add_module(_native STABLE_ABI NB_STATIC src/native/module.cpp)
target_include_directories(_native PRIVATE src/native/include)

if(MSVC)
  # MSVC reports __cplusplus as 199711L unless told otherwise.
  target_compile_options(_native PRIVATE /W4 /Zc:__cplusplus)
else()
  target_compile_options(_native PRIVATE -Wall -Wextra -Wpedantic)
endif()

install(TARGETS _native LIBRARY DESTINATION ketjet)
