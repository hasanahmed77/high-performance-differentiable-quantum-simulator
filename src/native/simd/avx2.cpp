// The AVX2 and FMA kernels for x86-64 (QS-705). Only this file is compiled for AVX2, and it's
// called only after dispatch.cpp has checked the processor. The instruction set is turned on here,
// not by a compiler flag, so the headers above the pragma are compiled for any x86-64.
#include "ketjet/simd.hpp"

#include "tables.hpp"

#ifdef KETJET_SIMD_AVX2

#include <immintrin.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define KETJET_INLINE __forceinline
#else
#define KETJET_INLINE __attribute__((always_inline)) inline
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif

namespace ketjet::simd {
namespace {

template <typename T>
struct Vec;

template <>
struct Vec<double> {
    using reg = __m256d;
    static constexpr unsigned width = 2;
    static KETJET_INLINE reg load(const double* p) { return _mm256_loadu_pd(p); }
    static KETJET_INLINE void store(double* p, reg x) { _mm256_storeu_pd(p, x); }
    static KETJET_INLINE reg gather(const double* p, const std::uint64_t* at) {
        return _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(p + at[0])),
                                    _mm_loadu_pd(p + at[1]), 1);
    }
    static KETJET_INLINE void scatter(double* p, const std::uint64_t* at, reg x) {
        _mm_storeu_pd(p + at[0], _mm256_castpd256_pd128(x));
        _mm_storeu_pd(p + at[1], _mm256_extractf128_pd(x, 1));
    }
    static KETJET_INLINE reg set1(double x) { return _mm256_set1_pd(x); }
    static KETJET_INLINE reg alt(double x) { return _mm256_setr_pd(-x, x, -x, x); }
    static KETJET_INLINE reg swap(reg x) { return _mm256_permute_pd(x, 0b0101); }
    static KETJET_INLINE reg mul(reg a, reg b) { return _mm256_mul_pd(a, b); }
    static KETJET_INLINE reg fma(reg a, reg b, reg c) { return _mm256_fmadd_pd(a, b, c); }
};

template <>
struct Vec<float> {
    using reg = __m256;
    static constexpr unsigned width = 4;
    static KETJET_INLINE reg load(const float* p) { return _mm256_loadu_ps(p); }
    static KETJET_INLINE void store(float* p, reg x) { _mm256_storeu_ps(p, x); }
    static KETJET_INLINE __m128 two(const float* p, std::uint64_t a, std::uint64_t b) {
        const __m128 low = _mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<const __m64*>(p + a));
        return _mm_loadh_pi(low, reinterpret_cast<const __m64*>(p + b));
    }
    static KETJET_INLINE reg gather(const float* p, const std::uint64_t* at) {
        return _mm256_insertf128_ps(_mm256_castps128_ps256(two(p, at[0], at[1])),
                                    two(p, at[2], at[3]), 1);
    }
    static KETJET_INLINE void scatter(float* p, const std::uint64_t* at, reg x) {
        const __m128 low = _mm256_castps256_ps128(x);
        const __m128 high = _mm256_extractf128_ps(x, 1);
        _mm_storel_pi(reinterpret_cast<__m64*>(p + at[0]), low);
        _mm_storeh_pi(reinterpret_cast<__m64*>(p + at[1]), low);
        _mm_storel_pi(reinterpret_cast<__m64*>(p + at[2]), high);
        _mm_storeh_pi(reinterpret_cast<__m64*>(p + at[3]), high);
    }
    static KETJET_INLINE reg set1(float x) { return _mm256_set1_ps(x); }
    static KETJET_INLINE reg alt(float x) { return _mm256_setr_ps(-x, x, -x, x, -x, x, -x, x); }
    static KETJET_INLINE reg swap(reg x) { return _mm256_permute_ps(x, 0b10110001); }
    static KETJET_INLINE reg mul(reg a, reg b) { return _mm256_mul_ps(a, b); }
    static KETJET_INLINE reg fma(reg a, reg b, reg c) { return _mm256_fmadd_ps(a, b, c); }
};

template <typename T>
struct Wide : Vec<double> {};

template <>
struct Wide<float> : Vec<double> {
    static KETJET_INLINE reg load(const float* p) { return _mm256_cvtps_pd(_mm_loadu_ps(p)); }
    static KETJET_INLINE reg gather(const float* p, const std::uint64_t* at) {
        return _mm256_cvtps_pd(Vec<float>::two(p, at[0], at[1]));
    }
};

#include "kernels_impl.hpp"

}  // namespace

const Kernels<float> avx2_float = table<float>();
const Kernels<double> avx2_double = table<double>();

}  // namespace ketjet::simd

#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

#endif  // KETJET_SIMD_AVX2
