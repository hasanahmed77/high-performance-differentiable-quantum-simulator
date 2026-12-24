// The SIMD kernels against the scalar ones (QS-705): every kernel, on every wire placement, in both
// precisions. test_kernels.cpp checks the same kernels, SIMD on where there is any, by hand-worked
// answers. Without AVX2 or NEON both sides are the scalar kernels.
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "doctest/doctest.h"
#include "ketjet/kernels.hpp"

namespace {

template <typename T>
using State = std::vector<std::complex<T>>;

template <typename T>
State<T> random_state(std::size_t size, std::mt19937_64& rng) {
    std::normal_distribution<double> normal;
    State<T> out(size);
    for (auto& z : out) z = {static_cast<T>(normal(rng)), static_cast<T>(normal(rng))};
    return out;
}

template <typename T, typename F>
void check_same(const State<T>& start, double tolerance, F apply) {
    State<T> scalar = start, vector = start;
    ketjet::simd::enable(false);
    apply(scalar.data());
    ketjet::simd::enable(true);
    apply(vector.data());
    double worst = 0;
    for (std::size_t i = 0; i < start.size(); ++i) {
        worst = std::fmax(worst, static_cast<double>(std::abs(scalar[i] - vector[i])));
    }
    CHECK(worst <= tolerance);
}

template <unsigned Dim, typename T>
void check_transition(const State<T>& bra, const State<T>& ket, unsigned n, unsigned w0,
                      unsigned w1, bool diagonal, double tolerance) {
    std::complex<double> scalar[Dim * Dim], vector[Dim * Dim];
    ketjet::simd::enable(false);
    ketjet::transition<Dim>(bra.data(), ket.data(), n, w0, w1, diagonal, scalar);
    ketjet::simd::enable(true);
    ketjet::transition<Dim>(bra.data(), ket.data(), n, w0, w1, diagonal, vector);
    for (unsigned e = 0; e < Dim * Dim; ++e) CHECK(std::abs(scalar[e] - vector[e]) <= tolerance);
}

// Every phased permutation of 4 with a mix of phases that are and aren't 1.
template <typename T>
void check_every_perm_2q(const State<T>& psi, unsigned n, unsigned w0, unsigned w1,
                         const State<T>& phases, double tolerance) {
    for (unsigned code = 0; code < 256; ++code) {
        const std::uint8_t perm[4] = {
            static_cast<std::uint8_t>(code & 3), static_cast<std::uint8_t>((code >> 2) & 3),
            static_cast<std::uint8_t>((code >> 4) & 3), static_cast<std::uint8_t>(code >> 6)};
        unsigned seen = 0;
        for (const auto p : perm) seen |= 1U << p;
        if (seen != 15) continue;
        for (unsigned plain = 0; plain < 16; ++plain) {
            std::complex<T> phase[4];
            for (unsigned j = 0; j < 4; ++j) {
                phase[j] = (plain >> j) & 1 ? std::complex<T>(1) : phases[j];
            }
            check_same<T>(psi, tolerance, [&](std::complex<T>* p) {
                ketjet::apply_perm_2q(p, n, w0, w1, perm, phase);
            });
        }
    }
}

template <typename T>
void check_every_kernel(double tolerance) {
    std::mt19937_64 rng(705);
    for (unsigned n = 1; n <= 6; ++n) {
        const std::size_t size = std::size_t{1} << n;
        const auto psi = random_state<T>(size, rng);
        const auto bra = random_state<T>(size, rng);
        const auto m = random_state<T>(16, rng);
        for (unsigned w = 0; w < n; ++w) {
            check_same<T>(psi, tolerance,
                          [&](std::complex<T>* p) { ketjet::apply_1q(p, n, w, m.data()); });
            for (const auto& perm : {std::vector<std::uint8_t>{0, 1}, {1, 0}}) {
                for (unsigned plain = 0; plain < 4; ++plain) {
                    const std::complex<T> phase[2] = {plain & 1 ? std::complex<T>(1) : m[0],
                                                      plain & 2 ? std::complex<T>(1) : m[1]};
                    check_same<T>(psi, tolerance, [&](std::complex<T>* p) {
                        ketjet::apply_perm_1q(p, n, w, perm.data(), phase);
                    });
                }
            }
            for (const bool diagonal : {false, true}) {
                check_transition<2>(bra, psi, n, w, w, diagonal, tolerance);
            }
            for (unsigned w1 = 0; w1 < n; ++w1) {
                if (w1 == w) continue;
                check_same<T>(psi, tolerance,
                              [&](std::complex<T>* p) { ketjet::apply_2q(p, n, w, w1, m.data()); });
                for (const bool value : {false, true}) {
                    check_same<T>(psi, tolerance, [&](std::complex<T>* p) {
                        ketjet::apply_controlled_1q(p, n, w, value, w1, m.data());
                    });
                }
                for (const bool diagonal : {false, true}) {
                    check_transition<4>(bra, psi, n, w, w1, diagonal, tolerance);
                }
                if (n == 2 || n == 5) check_every_perm_2q<T>(psi, n, w, w1, m, tolerance);
            }
        }
    }
}

}  // namespace

TEST_CASE("the SIMD kernels match the scalar ones, double") { check_every_kernel<double>(1e-13); }

TEST_CASE("the SIMD kernels match the scalar ones, float") { check_every_kernel<float>(5e-5); }

TEST_CASE("inner_re matches the scalar sum for every length") {
    std::mt19937_64 rng(7051);
    const auto a = random_state<double>(5000, rng);
    const auto b = random_state<double>(5000, rng);
    for (std::uint64_t size = 0; size < 5000; size += size < 40 ? 1 : 997) {
        ketjet::simd::enable(false);
        const double scalar = ketjet::inner_re(a.data(), b.data(), size);
        ketjet::simd::enable(true);
        CHECK(std::abs(ketjet::inner_re(a.data(), b.data(), size) - scalar) <= 1e-10);
    }
}

TEST_CASE("the SIMD kernels are the same bit for bit on 1 and 4 threads") {
    constexpr unsigned n = 15;
    std::mt19937_64 rng(7052);
    const auto start = random_state<double>(std::size_t{1} << n, rng);
    const auto m = random_state<double>(16, rng);
    std::vector<State<double>> states;
    std::vector<std::complex<double>> sums[2];
    for (int run : {0, 1}) {
#ifdef _OPENMP
        omp_set_num_threads(run == 0 ? 1 : 4);
#endif
        auto psi = start;
        ketjet::apply_1q(psi.data(), n, n - 1, m.data());
        ketjet::apply_2q(psi.data(), n, 3, n - 1, m.data());
        ketjet::apply_controlled_1q(psi.data(), n, 0, true, 8, m.data());
        sums[run].resize(16);
        ketjet::transition<4>(start.data(), psi.data(), n, 2, n - 1, false, sums[run].data());
        sums[run].push_back(ketjet::inner_re(start.data(), psi.data(), psi.size()));
        states.push_back(psi);
    }
    CHECK(states[0] == states[1]);
    CHECK(sums[0] == sums[1]);
}

TEST_CASE("SIMD can be turned off and on") {
    ketjet::simd::enable(false);
    CHECK(std::strcmp(ketjet::simd::name(), "none") == 0);
    CHECK(ketjet::simd::active<double>() == nullptr);
    ketjet::simd::enable(true);
    const bool any = ketjet::simd::active<double>() != nullptr;
    CHECK(any == (std::strcmp(ketjet::simd::name(), "none") != 0));
}
