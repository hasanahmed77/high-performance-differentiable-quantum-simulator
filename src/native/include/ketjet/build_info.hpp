// What the native module was built with (QS-702). Reported by ketjet._native, so a bug report or a
// benchmark result can say which compiler made the binary.
#pragma once

#define KETJET_STRINGIFY_(x) #x
#define KETJET_STRINGIFY(x) KETJET_STRINGIFY_(x)

namespace ketjet {

#if defined(__clang__)
inline constexpr const char* compiler =
    "Clang " KETJET_STRINGIFY(__clang_major__) "." KETJET_STRINGIFY(__clang_minor__);
#elif defined(__GNUC__)
inline constexpr const char* compiler =
    "GCC " KETJET_STRINGIFY(__GNUC__) "." KETJET_STRINGIFY(__GNUC_MINOR__);
#elif defined(_MSC_VER)
inline constexpr const char* compiler = "MSVC " KETJET_STRINGIFY(_MSC_VER);
#else
inline constexpr const char* compiler = "unknown";
#endif

// The C++ standard the module was compiled as, e.g. 202002 for C++20.
inline constexpr long cxx_standard = __cplusplus;

static_assert(cxx_standard >= 202002L, "ketjet's native core needs C++20 (ADR-0009 D1)");

}  // namespace ketjet
