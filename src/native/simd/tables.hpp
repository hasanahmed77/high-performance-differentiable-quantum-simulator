// Which instruction sets this build has kernels for.
#pragma once

#include "ketjet/simd.hpp"

#if defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))
#define KETJET_SIMD_AVX2
#elif defined(__aarch64__) || defined(_M_ARM64)
#define KETJET_SIMD_NEON
#endif

namespace ketjet::simd {

#if defined(KETJET_SIMD_AVX2)
extern const Kernels<float> avx2_float;
extern const Kernels<double> avx2_double;
#elif defined(KETJET_SIMD_NEON)
extern const Kernels<float> neon_float;
extern const Kernels<double> neon_double;
#endif

}  // namespace ketjet::simd
