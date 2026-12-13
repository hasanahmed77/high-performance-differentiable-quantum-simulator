// 1- and 2-qubit gate kernels (ADR-0009 D4): dense (QS-703), and phased-permutation and
// controlled ones that skip work a gate's structure makes unnecessary (QS-706). They update the
// state in place.
//
// Indexing follows ADR-0001 D2: wire w of an n-wire state is bit n - 1 - w of an amplitude's
// index, and a gate's matrix takes its first wire as the most significant bit.
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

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


// The sub-indices a 2-qubit phased permutation actually changes: those it moves to another row
// or multiplies by a phase other than 1. A diagonal gate is the case perm[j] == j, so a CZ changes
// one sub-index in four and a CNOT two; the rest are neither read nor written.
template <typename T>
struct ActiveSet {
    unsigned count = 0;
    std::uint8_t j[4] = {};
    ActiveSet(const std::uint8_t* perm, const std::complex<T>* phase, unsigned dim) {
        for (unsigned k = 0; k < dim; ++k) {
            if (perm[k] != k || phase[k] != std::complex<T>(1)) {
                j[count++] = static_cast<std::uint8_t>(k);
            }
        }
    }
};

// Apply the phased permutation U|j> = phase[j] |perm[j]> to wire `wire`. perm must be a
// permutation of {0, 1}; this isn't checked here (the binding checks it). A 1-qubit phased
// permutation is either diagonal (RZ, S, T, Z) or anti-diagonal (X, Y), and each has its own
// loop: a generic one over the changed sub-indices is slower than the dense kernel here.
template <typename T>
void apply_perm_1q(std::complex<T>* psi, unsigned n_wires, unsigned wire, const std::uint8_t* perm,
                   const std::complex<T>* phase) {
    const unsigned bit = n_wires - 1 - wire;
    const std::uint64_t mask = std::uint64_t{1} << bit;
    const std::uint64_t pairs = std::uint64_t{1} << (n_wires - 1);
    const auto n_pairs = static_cast<std::int64_t>(pairs);
    const bool parallel = 2 * pairs >= parallel_threshold;
    const std::complex<T> p0 = phase[0], p1 = phase[1];
    const std::complex<T> one(1);
    if (perm[0] == 1) {  // anti-diagonal: |0> -> p0 |1>, |1> -> p1 |0>
#pragma omp parallel for schedule(static) if (parallel)
        for (std::int64_t k = 0; k < n_pairs; ++k) {
            const std::uint64_t i0 = insert_zero_bit(static_cast<std::uint64_t>(k), bit);
            const std::uint64_t i1 = i0 | mask;
            const std::complex<T> a = psi[i0];
            psi[i0] = mul(p1, psi[i1]);
            psi[i1] = mul(p0, a);
        }
    } else if (p0 == one) {  // diag(1, p1): only the |1> half changes
        if (p1 == one) return;
#pragma omp parallel for schedule(static) if (parallel)
        for (std::int64_t k = 0; k < n_pairs; ++k) {
            const std::uint64_t i1 = insert_zero_bit(static_cast<std::uint64_t>(k), bit) | mask;
            psi[i1] = mul(p1, psi[i1]);
        }
    } else {
#pragma omp parallel for schedule(static) if (parallel)
        for (std::int64_t k = 0; k < n_pairs; ++k) {
            const std::uint64_t i0 = insert_zero_bit(static_cast<std::uint64_t>(k), bit);
            const std::uint64_t i1 = i0 | mask;
            psi[i0] = mul(p0, psi[i0]);
            psi[i1] = mul(p1, psi[i1]);
        }
    }
}

// Apply the phased permutation U|j> = phase[j] |perm[j]> to wires (wire0, wire1); wire0 is the
// most significant bit of j. perm must be a permutation of {0, 1, 2, 3}, and the wires must differ.
template <typename T>
void apply_perm_2q(std::complex<T>* psi, unsigned n_wires, unsigned wire0, unsigned wire1,
                   const std::uint8_t* perm, const std::complex<T>* phase) {
    const ActiveSet<T> active(perm, phase, 4);
    if (active.count == 0) return;
    const unsigned bit0 = n_wires - 1 - wire0;
    const unsigned bit1 = n_wires - 1 - wire1;
    const unsigned lo = bit0 < bit1 ? bit0 : bit1;
    const unsigned hi = bit0 < bit1 ? bit1 : bit0;
    const std::uint64_t mask0 = std::uint64_t{1} << bit0;
    const std::uint64_t mask1 = std::uint64_t{1} << bit1;
    const std::uint64_t quads = std::uint64_t{1} << (n_wires - 2);
    const auto n_quads = static_cast<std::int64_t>(quads);
    const bool parallel = 4 * quads >= parallel_threshold;
    if (active.count == 1 && active.j[0] == 3) {  // a controlled phase or CZ: only |11> changes
        const std::complex<T> p3 = phase[3];
        const std::uint64_t both = mask0 | mask1;
#pragma omp parallel for schedule(static) if (parallel)
        for (std::int64_t k = 0; k < n_quads; ++k) {
            const std::uint64_t i =
                insert_zero_bit(insert_zero_bit(static_cast<std::uint64_t>(k), lo), hi) | both;
            psi[i] = mul(p3, psi[i]);
        }
        return;
    }
#pragma omp parallel for schedule(static) if (parallel)
    for (std::int64_t k = 0; k < n_quads; ++k) {
        const std::uint64_t base =
            insert_zero_bit(insert_zero_bit(static_cast<std::uint64_t>(k), lo), hi);
        const std::uint64_t idx[4] = {base, base | mask1, base | mask0, base | mask0 | mask1};
        std::complex<T> v[4];
        for (unsigned a = 0; a < active.count; ++a) v[a] = psi[idx[active.j[a]]];
        for (unsigned a = 0; a < active.count; ++a) {
            const unsigned j = active.j[a];
            psi[idx[perm[j]]] = mul(phase[j], v[a]);
        }
    }
}

// Apply the row-major 2x2 matrix m to wire `target`, only where wire `control` is
// `control_value`: half the work of the equivalent 4x4 matrix, which is the identity elsewhere.
// The wires must differ.
template <typename T>
void apply_controlled_1q(std::complex<T>* psi, unsigned n_wires, unsigned control,
                         bool control_value, unsigned target, const std::complex<T>* m) {
    const unsigned cbit = n_wires - 1 - control;
    const unsigned tbit = n_wires - 1 - target;
    const unsigned lo = cbit < tbit ? cbit : tbit;
    const unsigned hi = cbit < tbit ? tbit : cbit;
    const std::uint64_t on = control_value ? std::uint64_t{1} << cbit : 0;
    const std::uint64_t tmask = std::uint64_t{1} << tbit;
    const std::complex<T> m00 = m[0], m01 = m[1], m10 = m[2], m11 = m[3];
    const std::uint64_t quads = std::uint64_t{1} << (n_wires - 2);
    const auto n_quads = static_cast<std::int64_t>(quads);
#pragma omp parallel for schedule(static) if (4 * quads >= parallel_threshold)
    for (std::int64_t k = 0; k < n_quads; ++k) {
        const std::uint64_t i0 =
            insert_zero_bit(insert_zero_bit(static_cast<std::uint64_t>(k), lo), hi) | on;
        const std::uint64_t i1 = i0 | tmask;
        const std::complex<T> a = psi[i0];
        const std::complex<T> b = psi[i1];
        psi[i0] = mul(m00, a) + mul(m01, b);
        psi[i1] = mul(m10, a) + mul(m11, b);
    }
}


// Re <a|b>, summed in fixed chunks in a fixed order, so the result is bit-for-bit the same on any
// number of threads (ADR-0009 D5). Each chunk is summed on one thread and the chunk sums are added
// in order afterwards. Sums are kept in double for float states too. size may be any length.
inline constexpr std::uint64_t reduction_chunk = std::uint64_t{1} << 12;

template <typename T>
double inner_re(const std::complex<T>* a, const std::complex<T>* b, std::uint64_t size) {
    const std::uint64_t chunks = (size + reduction_chunk - 1) / reduction_chunk;
    std::vector<double> partial(chunks);
    const auto n_chunks = static_cast<std::int64_t>(chunks);
#pragma omp parallel for schedule(static) if (size >= parallel_threshold)
    for (std::int64_t c = 0; c < n_chunks; ++c) {
        const std::uint64_t begin = static_cast<std::uint64_t>(c) * reduction_chunk;
        const std::uint64_t end = begin + reduction_chunk < size ? begin + reduction_chunk : size;
        double sum = 0;
        for (std::uint64_t i = begin; i < end; ++i) {
            sum += static_cast<double>(a[i].real()) * static_cast<double>(b[i].real()) +
                   static_cast<double>(a[i].imag()) * static_cast<double>(b[i].imag());
        }
        partial[static_cast<std::size_t>(c)] = sum;
    }
    double total = 0;
    for (const double s : partial) total += s;
    return total;
}

}  // namespace ketjet
