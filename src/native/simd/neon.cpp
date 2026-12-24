// The NEON kernels for 64-bit ARM (QS-705), where every processor has NEON.
#include "ketjet/simd.hpp"

#include "tables.hpp"

#ifdef KETJET_SIMD_NEON

#include <arm_neon.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define KETJET_INLINE __forceinline
#else
#define KETJET_INLINE __attribute__((always_inline)) inline
#endif

namespace ketjet::simd {
namespace {

template <typename T>
struct Vec;

template <>
struct Vec<double> {
    using reg = float64x2_t;
    static constexpr unsigned width = 1;
    static KETJET_INLINE reg load(const double* p) { return vld1q_f64(p); }
    static KETJET_INLINE void store(double* p, reg x) { vst1q_f64(p, x); }
    static KETJET_INLINE reg gather(const double* p, const std::uint64_t* at) {
        return vld1q_f64(p + at[0]);
    }
    static KETJET_INLINE void scatter(double* p, const std::uint64_t* at, reg x) {
        vst1q_f64(p + at[0], x);
    }
    static KETJET_INLINE reg set1(double x) { return vdupq_n_f64(x); }
    static KETJET_INLINE reg alt(double x) {
        const double v[2] = {-x, x};
        return vld1q_f64(v);
    }
    static KETJET_INLINE reg swap(reg x) { return vextq_f64(x, x, 1); }
    static KETJET_INLINE reg mul(reg a, reg b) { return vmulq_f64(a, b); }
    static KETJET_INLINE reg fma(reg a, reg b, reg c) { return vfmaq_f64(c, a, b); }
};

template <>
struct Vec<float> {
    using reg = float32x4_t;
    static constexpr unsigned width = 2;
    static KETJET_INLINE reg load(const float* p) { return vld1q_f32(p); }
    static KETJET_INLINE void store(float* p, reg x) { vst1q_f32(p, x); }
    static KETJET_INLINE reg gather(const float* p, const std::uint64_t* at) {
        return vcombine_f32(vld1_f32(p + at[0]), vld1_f32(p + at[1]));
    }
    static KETJET_INLINE void scatter(float* p, const std::uint64_t* at, reg x) {
        vst1_f32(p + at[0], vget_low_f32(x));
        vst1_f32(p + at[1], vget_high_f32(x));
    }
    static KETJET_INLINE reg set1(float x) { return vdupq_n_f32(x); }
    static KETJET_INLINE reg alt(float x) {
        const float v[4] = {-x, x, -x, x};
        return vld1q_f32(v);
    }
    static KETJET_INLINE reg swap(reg x) { return vrev64q_f32(x); }
    static KETJET_INLINE reg mul(reg a, reg b) { return vmulq_f32(a, b); }
    static KETJET_INLINE reg fma(reg a, reg b, reg c) { return vfmaq_f32(c, a, b); }
};

template <typename T>
struct Wide : Vec<double> {};

template <>
struct Wide<float> : Vec<double> {
    static KETJET_INLINE reg load(const float* p) { return vcvt_f64_f32(vld1_f32(p)); }
    static KETJET_INLINE reg gather(const float* p, const std::uint64_t* at) {
        return load(p + at[0]);
    }
};

#include "kernels_impl.hpp"

}  // namespace

const Kernels<float> neon_float = table<float>();
const Kernels<double> neon_double = table<double>();

}  // namespace ketjet::simd

#endif  // KETJET_SIMD_NEON
