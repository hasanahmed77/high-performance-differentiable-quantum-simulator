#include <string_view>

#include "doctest/doctest.h"
#include "ketjet/build_info.hpp"

TEST_CASE("the build info names a known compiler and C++20") {
    const std::string_view compiler = ketjet::compiler;
    CHECK((compiler.starts_with("GCC ") || compiler.starts_with("Clang ") ||
           compiler.starts_with("MSVC ")));
    CHECK(ketjet::cxx_standard >= 202002L);
}
