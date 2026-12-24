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

#include "ketjet/simd.hpp"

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

// Run f(begin, end) over [0, groups) in fixed ranges, threaded if the state is large. The SIMD
// kernels (simd.hpp) work on a range at a time; groups must be a power of two.
template <typename F>
void for_ranges(std::uint64_t groups, bool parallel, F f) {
    constexpr std::uint64_t range = 128;
    static_assert(range % simd::min_groups == 0);
    const std::uint64_t step = groups < range ? groups : range;
    const auto n_ranges = static_cast<std::int64_t>(groups / step);
#pragma omp parallel for schedule(static) if (parallel)
    for (std::int64_t r = 0; r < n_ranges; ++r) {
        const std::uint64_t begin = static_cast<std::uint64_t>(r) * step;
        f(begin, begin + step);
    }
}

// A complex array as its real numbers, which the standard allows: re, im, re, im, ...
template <typename T>
T* reals(std::complex<T>* p) {
    return reinterpret_cast<T*>(p);
}
template <typename T>
const T* reals(const std::complex<T>* p) {
    return reinterpret_cast<const T*>(p);
}

// Apply the row-major 2x2 matrix m to wire `wire` of an n_wires state.
template <typename T>
void apply_1q(std::complex<T>* psi, unsigned n_wires, unsigned wire, const std::complex<T>* m) {
    const unsigned bit = n_wires - 1 - wire;
    const std::uint64_t mask = std::uint64_t{1} << bit;
    const std::uint64_t pairs = std::uint64_t{1} << (n_wires - 1);
    if (const auto* v = simd::active<T>(); v && pairs >= simd::min_groups) {
        const simd::Place at{bit, bit, {0, mask, 0, 0}};
        for_ranges(pairs, 2 * pairs >= parallel_threshold, [&](std::uint64_t b, std::uint64_t e) {
            v->dense_1q(reals(psi), b, e, at, reals(m));
        });
        return;
    }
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
    if (const auto* v = simd::active<T>(); v && quads >= simd::min_groups) {
        const simd::Place at{lo, hi, {0, mask1, mask0, mask0 | mask1}};
        for_ranges(quads, 4 * quads >= parallel_threshold, [&](std::uint64_t b, std::uint64_t e) {
            v->dense_2q(reals(psi), b, e, at, reals(m));
        });
        return;
    }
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
    if (const auto* v = simd::active<T>(); v && pairs >= simd::min_groups) {
        const ActiveSet<T> active(perm, phase, 2);
        if (active.count == 0) return;
        const std::uint64_t off[2] = {0, mask};
        simd::Place from{bit, bit, {}}, to{bit, bit, {}};
        std::complex<T> phases[2];
        for (unsigned a = 0; a < active.count; ++a) {
            from.off[a] = off[active.j[a]];
            to.off[a] = off[perm[active.j[a]]];
            phases[a] = phase[active.j[a]];
        }
        for_ranges(pairs, 2 * pairs >= parallel_threshold, [&](std::uint64_t b, std::uint64_t e) {
            v->perm_1q(reals(psi), b, e, from, to, active.count, reals(phases));
        });
        return;
    }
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
    if (const auto* v = simd::active<T>(); v && quads >= simd::min_groups) {
        const std::uint64_t off[4] = {0, mask1, mask0, mask0 | mask1};
        simd::Place from{lo, hi, {}}, to{lo, hi, {}};
        std::complex<T> phases[4];
        for (unsigned a = 0; a < active.count; ++a) {
            from.off[a] = off[active.j[a]];
            to.off[a] = off[perm[active.j[a]]];
            phases[a] = phase[active.j[a]];
        }
        for_ranges(quads, parallel, [&](std::uint64_t b, std::uint64_t e) {
            v->perm_2q(reals(psi), b, e, from, to, active.count, reals(phases));
        });
        return;
    }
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
    if (const auto* v = simd::active<T>(); v && quads >= simd::min_groups) {
        const simd::Place at{lo, hi, {on, on | tmask, 0, 0}};
        for_ranges(quads, 4 * quads >= parallel_threshold, [&](std::uint64_t b, std::uint64_t e) {
            v->controlled_1q(reals(psi), b, e, at, reals(m));
        });
        return;
    }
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
    const auto* const vectors = simd::active<T>();
#pragma omp parallel for schedule(static) if (size >= parallel_threshold)
    for (std::int64_t c = 0; c < n_chunks; ++c) {
        const std::uint64_t begin = static_cast<std::uint64_t>(c) * reduction_chunk;
        const std::uint64_t end = begin + reduction_chunk < size ? begin + reduction_chunk : size;
        if (vectors) {
            partial[static_cast<std::size_t>(c)] = vectors->inner_re(reals(a), reals(b), begin, end);
            continue;
        }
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

// The transition matrix of a gate's wires: out[r * Dim + c] = sum over the other wires of
// conj(bra[r]) * ket[c], where r and c are the values of the gate's wires. Then
// <bra| D |ket> = sum of D[r][c] * out[r][c] for any matrix D on those wires, so one pass over the
// state serves every parameter of a gate or a fused block (ADR-0010 D5).
//
// Dim is 2 (wire0 only) or 4 (wire0 is the most significant bit). With `diagonal`, only the
// entries r == c are computed and the rest are 0. Sums are kept in double and added up in fixed
// chunks in a fixed order, like inner_re's, so the result doesn't depend on the thread count.
template <unsigned Dim, typename T>
void transition(const std::complex<T>* bra, const std::complex<T>* ket, unsigned n_wires,
                unsigned wire0, unsigned wire1, bool diagonal, std::complex<double>* out) {
    static_assert(Dim == 2 || Dim == 4);
    constexpr unsigned entries = Dim * Dim;
    constexpr std::uint64_t chunk = reduction_chunk / Dim;
    const unsigned bit0 = n_wires - 1 - wire0;
    const unsigned bit1 = Dim == 4 ? n_wires - 1 - wire1 : bit0;
    const unsigned lo = bit0 < bit1 ? bit0 : bit1;
    const unsigned hi = bit0 < bit1 ? bit1 : bit0;
    const std::uint64_t mask0 = std::uint64_t{1} << bit0;
    const std::uint64_t mask1 = std::uint64_t{1} << bit1;
    const std::uint64_t size = std::uint64_t{1} << n_wires;
    const std::uint64_t groups = size / Dim;
    const std::uint64_t chunks = (groups + chunk - 1) / chunk;
    std::vector<double> partial(chunks * 2 * entries);
    const auto n_chunks = static_cast<std::int64_t>(chunks);
    const auto* const vectors = groups >= simd::min_groups ? simd::active<T>() : nullptr;
    simd::Place at{lo, hi, {0, mask0, 0, 0}};
    if constexpr (Dim == 4) at = {lo, hi, {0, mask1, mask0, mask0 | mask1}};
#pragma omp parallel for schedule(static) if (size >= parallel_threshold)
    for (std::int64_t c = 0; c < n_chunks; ++c) {
        const std::uint64_t begin = static_cast<std::uint64_t>(c) * chunk;
        const std::uint64_t end = begin + chunk < groups ? begin + chunk : groups;
        double re[entries] = {};
        double im[entries] = {};
        if (vectors) {
            const auto run = Dim == 2 ? vectors->transition_1q : vectors->transition_2q;
            run(reals(bra), reals(ket), begin, end, at, diagonal, re, im);
        }
        for (std::uint64_t k = vectors ? end : begin; k < end; ++k) {
            std::uint64_t idx[Dim];
            if constexpr (Dim == 2) {
                idx[0] = insert_zero_bit(k, bit0);
                idx[1] = idx[0] | mask0;
            } else {
                idx[0] = insert_zero_bit(insert_zero_bit(k, lo), hi);
                idx[1] = idx[0] | mask1;
                idx[2] = idx[0] | mask0;
                idx[3] = idx[0] | mask0 | mask1;
            }
            double kr[Dim], ki[Dim];
            for (unsigned j = 0; j < Dim; ++j) {
                kr[j] = static_cast<double>(ket[idx[j]].real());
                ki[j] = static_cast<double>(ket[idx[j]].imag());
            }
            for (unsigned r = 0; r < Dim; ++r) {
                const auto br = static_cast<double>(bra[idx[r]].real());
                const auto bi = static_cast<double>(bra[idx[r]].imag());
                if (diagonal) {
                    re[r * Dim + r] += br * kr[r] + bi * ki[r];
                    im[r * Dim + r] += br * ki[r] - bi * kr[r];
                    continue;
                }
                for (unsigned j = 0; j < Dim; ++j) {
                    re[r * Dim + j] += br * kr[j] + bi * ki[j];
                    im[r * Dim + j] += br * ki[j] - bi * kr[j];
                }
            }
        }
        double* const mine = partial.data() + static_cast<std::uint64_t>(c) * 2 * entries;
        for (unsigned e = 0; e < entries; ++e) {
            mine[2 * e] = re[e];
            mine[2 * e + 1] = im[e];
        }
    }
    for (unsigned e = 0; e < entries; ++e) {
        double re = 0, im = 0;
        for (std::uint64_t c = 0; c < chunks; ++c) {
            re += partial[c * 2 * entries + 2 * e];
            im += partial[c * 2 * entries + 2 * e + 1];
        }
        out[e] = {re, im};
    }
}

}  // namespace ketjet
