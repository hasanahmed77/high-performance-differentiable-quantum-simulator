// Picks the SIMD kernels when the module loads (QS-705).
#include "ketjet/simd.hpp"

#include <atomic>

#include "tables.hpp"

#if defined(KETJET_SIMD_AVX2) && defined(_MSC_VER) && !defined(__clang__)
#include <immintrin.h>
#include <intrin.h>
#endif

namespace ketjet::simd {
namespace {

bool supported() {
#if defined(KETJET_SIMD_NEON)
    return true;
#elif defined(KETJET_SIMD_AVX2) && defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool fma = (r[2] >> 12) & 1, osxsave = (r[2] >> 27) & 1;
    // The operating system must save the wide registers too: XCR0 bits 1 and 2.
    if (!fma || !osxsave || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] >> 5) & 1;
#elif defined(KETJET_SIMD_AVX2)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

const bool available = supported();
std::atomic<bool> on{available};

}  // namespace

template <>
const Kernels<float>* active<float>() {
    if (!on.load(std::memory_order_relaxed)) return nullptr;
#if defined(KETJET_SIMD_AVX2)
    return &avx2_float;
#elif defined(KETJET_SIMD_NEON)
    return &neon_float;
#else
    return nullptr;
#endif
}

template <>
const Kernels<double>* active<double>() {
    if (!on.load(std::memory_order_relaxed)) return nullptr;
#if defined(KETJET_SIMD_AVX2)
    return &avx2_double;
#elif defined(KETJET_SIMD_NEON)
    return &neon_double;
#else
    return nullptr;
#endif
}

const char* name() {
    if (!on.load(std::memory_order_relaxed)) return "none";
#if defined(KETJET_SIMD_AVX2)
    return "avx2";
#else
    return "neon";
#endif
}

void enable(bool value) { on.store(value && available); }

}  // namespace ketjet::simd
