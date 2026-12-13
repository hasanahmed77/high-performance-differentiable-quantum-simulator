// Dense 1- and 2-qubit gate kernels (ADR-0009 D4, QS-703). They update the state in place.
//
// Indexing follows ADR-0001 D2: wire w of an n-wire state is bit n - 1 - w of an amplitude's
// index, and a gate's matrix takes its first wire as the most significant bit.
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>

namespace ketjet {

// Below this many amplitudes a kernel runs on one thread: starting threads costs more than it
// saves (ADR-0009 D5; measured on the workstation in QS-704). OpenMP's `if` clause applies it.
inline constexpr std::uint64_t parallel_threshold = std::uint64_t{1} << 14;

// Every iteration of a kernel's loop reads and writes its own 2 or 4 amplitudes, and nothing is
// summed across iterations, so a static schedule gives bit-for-bit the same state on any number
// of threads (ADR-0009 D5). Built without OpenMP, the pragmas are ignored.

// a * b written out. std::complex's operator* calls a library routine (__muldc3) to get infinities
// and NaNs right, which makes a kernel several times slower; a state's amplitudes are finite.
template <typename T>
constexpr std::complex<T> mul(std::complex<T> a, std::complex<T> b) {
    return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}

// Spread k's bits apart, leaving a zero at bit position `bit`.
constexpr std::uint64_t insert_zero_bit(std::uint64_t k, unsigned bit) {
    const std::uint64_t low = k & ((std::uint64_t{1} << bit) - 1);
    return ((k >> bit) << (bit + 1)) | low;
}

// Apply the row-major 2x2 matrix m to wire `wire` of an n_wires state.
template <typename T>
void apply_1q(std::complex<T>* psi, unsigned n_wires, unsigned wire, const std::complex<T>* m) {
    const unsigned bit = n_wires - 1 - wire;
    const std::uint64_t mask = std::uint64_t{1} << bit;
    const std::uint64_t pairs = std::uint64_t{1} << (n_wires - 1);
    const std::complex<T> m00 = m[0], m01 = m[1], m10 = m[2], m11 = m[3];
    const auto n_pairs = static_cast<std::int64_t>(pairs);
#pragma omp parallel for schedule(static) if (2 * pairs >= parallel_threshold)
    for (std::int64_t k = 0; k < n_pairs; ++k) {
        const std::uint64_t i0 = insert_zero_bit(static_cast<std::uint64_t>(k), bit);
        const std::uint64_t i1 = i0 | mask;
        const std::complex<T> a = psi[i0];
        const std::complex<T> b = psi[i1];
        psi[i0] = mul(m00, a) + mul(m01, b);
        psi[i1] = mul(m10, a) + mul(m11, b);
    }
}

// Apply the row-major 4x4 matrix m to wires (wire0, wire1) of an n_wires state; wire0 is the
// matrix's most significant bit. The wires must differ.
template <typename T>
void apply_2q(std::complex<T>* psi, unsigned n_wires, unsigned wire0, unsigned wire1,
              const std::complex<T>* m) {
    const unsigned bit0 = n_wires - 1 - wire0;
    const unsigned bit1 = n_wires - 1 - wire1;
    const unsigned lo = bit0 < bit1 ? bit0 : bit1;
    const unsigned hi = bit0 < bit1 ? bit1 : bit0;
    const std::uint64_t mask0 = std::uint64_t{1} << bit0;
    const std::uint64_t mask1 = std::uint64_t{1} << bit1;
    const std::uint64_t quads = std::uint64_t{1} << (n_wires - 2);
    const auto n_quads = static_cast<std::int64_t>(quads);
#pragma omp parallel for schedule(static) if (4 * quads >= parallel_threshold)
    for (std::int64_t k = 0; k < n_quads; ++k) {
        const std::uint64_t base =
            insert_zero_bit(insert_zero_bit(static_cast<std::uint64_t>(k), lo), hi);
        const std::uint64_t idx[4] = {base, base | mask1, base | mask0, base | mask0 | mask1};
        const std::complex<T> v[4] = {psi[idx[0]], psi[idx[1]], psi[idx[2]], psi[idx[3]]};
        for (int r = 0; r < 4; ++r) {
            const std::complex<T>* row = m + 4 * r;
            psi[idx[r]] = mul(row[0], v[0]) + mul(row[1], v[1]) + mul(row[2], v[2]) +
                          mul(row[3], v[3]);
        }
    }
}

}  // namespace ketjet
