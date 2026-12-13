# C++ unit tests for the native core (ADR-0009 D6, QS-708). They build without Python:
#
#   cmake -S src/native/tests -B build/native-tests -DKETJET_SANITIZE=ON
#   cmake --build build/native-tests
#   ctest --test-dir build/native-tests --output-on-failure
cmake_minimum_required(VERSION 3.26...3.31)
project(ketjet_native_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(KETJET_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer (GCC, Clang)" OFF)

add_executable(native_tests main.cpp test_kernels.cpp test_build_info.cpp)
target_include_directories(native_tests PRIVATE ../include ../third_party)

if(MSVC)
  target_compile_options(native_tests PRIVATE /W4 /Zc:__cplusplus)
else()
  target_compile_options(native_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(KETJET_SANITIZE)
  # Any finding stops the run with a failure, rather than printing and carrying on.
  set(sanitizers -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
  target_compile_options(native_tests PRIVATE ${sanitizers})
  target_link_options(native_tests PRIVATE ${sanitizers})
endif()

enable_testing()
add_test(NAME native_tests COMMAND native_tests)
