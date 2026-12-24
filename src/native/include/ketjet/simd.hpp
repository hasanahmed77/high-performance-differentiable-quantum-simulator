// SIMD versions of the kernels' inner loops, chosen when the module loads (QS-705, ADR-0009 D4).
//
// kernels.hpp owns the threads and the fixed chunks. For each range of loop indices it calls either
// its own scalar loop or a function from the table here: AVX2 with FMA on x86-64, NEON on 64-bit
// ARM. src/native/simd/ implements them.
#pragma once

#include <cstdint>

namespace ketjet::simd {

// Where a kernel's amplitudes are. Loop index k gets zero bits inserted at `lo` and, for loops over
// two wires, then at `hi`; off[j] is added to reach the j-th amplitude of the group.
struct Place {
    unsigned lo;
    unsigned hi;
    std::uint64_t off[4];
};

// A state is passed as its real numbers: re, im, re, im, ... A range [begin, end) must start and
// end on a multiple of min_groups. A group's result doesn't depend on the range it's computed in,
// so a state comes out bit-for-bit the same however the threads divide the work.
template <typename T>
struct Kernels {
    // A row-major dense matrix on one wire, on one wire under a control, and on two wires.
    void (*dense_1q)(T* psi, std::uint64_t begin, std::uint64_t end, const Place& at, const T* m);
    void (*controlled_1q)(T* psi, std::uint64_t begin, std::uint64_t end, const Place& at,
                          const T* m);
    void (*dense_2q)(T* psi, std::uint64_t begin, std::uint64_t end, const Place& at, const T* m);
    // Amplitude to.off[a] becomes phase[a] times amplitude from.off[a], for a < count.
    void (*perm_1q)(T* psi, std::uint64_t begin, std::uint64_t end, const Place& from,
                    const Place& to, unsigned count, const T* phase);
    void (*perm_2q)(T* psi, std::uint64_t begin, std::uint64_t end, const Place& from,
                    const Place& to, unsigned count, const T* phase);
    // Sums of conj(bra[r]) * ket[c] over the range, for the 4 or 16 pairs (r, c), or only r == c.
    void (*transition_1q)(const T* bra, const T* ket, std::uint64_t begin, std::uint64_t end,
                          const Place& at, bool diagonal, double* re, double* im);
    void (*transition_2q)(const T* bra, const T* ket, std::uint64_t begin, std::uint64_t end,
                          const Place& at, bool diagonal, double* re, double* im);
    // Re <a|b> over amplitudes [begin, end), which may be any range.
    double (*inner_re)(const T* a, const T* b, std::uint64_t begin, std::uint64_t end);
};

// The most loop indices any vector covers. Smaller loops use the scalar kernels.
inline constexpr std::uint64_t min_groups = 4;

// The table in use, or null for the scalar kernels.
template <typename T>
const Kernels<T>* active();
template <>
const Kernels<float>* active<float>();
template <>
const Kernels<double>* active<double>();

// "avx2", "neon" or "none".
const char* name();

// Turn SIMD on (if this machine has it) or off. It starts on; ketjet.threads turns it off if the
// environment variable KETJET_SIMD is 0. Not to be called while a kernel is running.
void enable(bool on);

}  // namespace ketjet::simd
