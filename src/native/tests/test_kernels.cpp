// The gate kernels against a slow, obviously-correct reference (ADR-0009 D4, QS-708).
#include <algorithm>
#include <complex>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "doctest/doctest.h"
#include "ketjet/kernels.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

template <typename T>
using State = std::vector<std::complex<T>>;

// Bit of wire w in index i, for an n-wire state (ADR-0001 D2: wire 0 is the most significant).
unsigned bit_of(std::uint64_t i, unsigned n, unsigned w) { return (i >> (n - 1 - w)) & 1U; }

// out[i] = sum over j of M[sub(i), sub(j)] * psi[j], over every j that agrees with i off the
// gate's wires. Written from the definition, with no shared code with the kernels.
template <typename T>
State<T> reference(const State<T>& psi, unsigned n, const std::vector<unsigned>& wires,
                   const std::vector<std::complex<T>>& m) {
    const std::uint64_t size = psi.size();
    const std::size_t dim = std::size_t{1} << wires.size();
    std::uint64_t on_wires = 0;
    for (unsigned w : wires) on_wires |= std::uint64_t{1} << (n - 1 - w);
    State<T> out(size);
    for (std::uint64_t i = 0; i < size; ++i) {
        std::size_t row = 0;
        for (unsigned w : wires) row = 2 * row + bit_of(i, n, w);
        for (std::uint64_t j = 0; j < size; ++j) {
            if ((i & ~on_wires) != (j & ~on_wires)) continue;
            std::size_t col = 0;
            for (unsigned w : wires) col = 2 * col + bit_of(j, n, w);
            out[i] += m[row * dim + col] * psi[j];
        }
    }
    return out;
}

template <typename T>
std::vector<std::complex<T>> random_values(std::size_t count, std::mt19937_64& rng) {
    std::normal_distribution<T> normal;
    std::vector<std::complex<T>> values(count);
    for (auto& v : values) v = {normal(rng), normal(rng)};
    return values;
}

template <typename T>
void check_close(const State<T>& actual, const State<T>& expected, T tol) {
    REQUIRE(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        CHECK(std::abs(actual[i] - expected[i]) <= tol);
    }
}

template <typename T>
void check_every_wire(T tol) {
    std::mt19937_64 rng(2026);
    for (unsigned n = 1; n <= 6; ++n) {
        for (unsigned w = 0; w < n; ++w) {
            auto psi = random_values<T>(std::size_t{1} << n, rng);
            const auto m = random_values<T>(4, rng);
            const auto expected = reference<T>(psi, n, {w}, m);
            ketjet::apply_1q(psi.data(), n, w, m.data());
            check_close(psi, expected, tol);
        }
    }
    for (unsigned n = 2; n <= 6; ++n) {
        for (unsigned w0 = 0; w0 < n; ++w0) {
            for (unsigned w1 = 0; w1 < n; ++w1) {
                if (w0 == w1) continue;
                auto psi = random_values<T>(std::size_t{1} << n, rng);
                const auto m = random_values<T>(16, rng);
                const auto expected = reference<T>(psi, n, {w0, w1}, m);
                ketjet::apply_2q(psi.data(), n, w0, w1, m.data());
                check_close(psi, expected, tol);
            }
        }
    }
}

// The dense matrix of U|j> = phase[j] |perm[j]>: column j has phase[j] in row perm[j].
template <typename T>
std::vector<std::complex<T>> perm_matrix(const std::vector<std::uint8_t>& perm,
                                         const std::vector<std::complex<T>>& phase) {
    const std::size_t dim = perm.size();
    std::vector<std::complex<T>> m(dim * dim);
    for (std::size_t j = 0; j < dim; ++j) m[perm[j] * dim + j] = phase[j];
    return m;
}

// Every permutation of 0 ... dim - 1, each with random phases; and the same permutations with
// phases of 1, and the identity with random phases (a diagonal gate), so the kernels' skipping
// of unchanged sub-indices is exercised too.
template <typename T>
std::vector<std::pair<std::vector<std::uint8_t>, std::vector<std::complex<T>>>> perm_cases(
    std::size_t dim, std::mt19937_64& rng) {
    std::vector<std::uint8_t> perm(dim);
    for (std::size_t j = 0; j < dim; ++j) perm[j] = static_cast<std::uint8_t>(j);
    std::vector<std::pair<std::vector<std::uint8_t>, std::vector<std::complex<T>>>> cases;
    do {
        cases.emplace_back(perm, random_values<T>(dim, rng));
        cases.emplace_back(perm, std::vector<std::complex<T>>(dim, std::complex<T>(1)));
    } while (std::next_permutation(perm.begin(), perm.end()));
    // A controlled phase: the identity except one sub-index, as a CZ or a controlled phase gate.
    std::vector<std::complex<T>> one_phase(dim, std::complex<T>(1));
    one_phase[dim - 1] = random_values<T>(1, rng)[0];
    std::sort(perm.begin(), perm.end());
    cases.emplace_back(perm, one_phase);
    return cases;
}

template <typename T>
void check_every_perm(T tol) {
    std::mt19937_64 rng(706);
    for (unsigned n = 1; n <= 5; ++n) {
        for (unsigned w = 0; w < n; ++w) {
            for (const auto& [perm, phase] : perm_cases<T>(2, rng)) {
                auto psi = random_values<T>(std::size_t{1} << n, rng);
                const auto expected = reference<T>(psi, n, {w}, perm_matrix(perm, phase));
                ketjet::apply_perm_1q(psi.data(), n, w, perm.data(), phase.data());
                check_close(psi, expected, tol);
            }
        }
    }
    for (unsigned n = 2; n <= 5; ++n) {
        for (unsigned w0 = 0; w0 < n; ++w0) {
            for (unsigned w1 = 0; w1 < n; ++w1) {
                if (w0 == w1) continue;
                for (const auto& [perm, phase] : perm_cases<T>(4, rng)) {
                    auto psi = random_values<T>(std::size_t{1} << n, rng);
                    const auto expected =
                        reference<T>(psi, n, {w0, w1}, perm_matrix(perm, phase));
                    ketjet::apply_perm_2q(psi.data(), n, w0, w1, perm.data(), phase.data());
                    check_close(psi, expected, tol);
                }
            }
        }
    }
}

// The 4x4 matrix of a 2x2 gate on the target, applied where the control (the most significant
// bit) is control_value: the identity on the other block.
template <typename T>
std::vector<std::complex<T>> controlled_matrix(const std::vector<std::complex<T>>& m,
                                               bool control_value) {
    std::vector<std::complex<T>> full(16);
    for (int i = 0; i < 4; ++i) full[i * 4 + i] = 1;
    const int start = control_value ? 2 : 0;
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 2; ++c) full[(start + r) * 4 + start + c] = m[r * 2 + c];
    }
    return full;
}

template <typename T>
void check_every_controlled(T tol) {
    std::mt19937_64 rng(7060);
    for (unsigned n = 2; n <= 6; ++n) {
        for (unsigned c = 0; c < n; ++c) {
            for (unsigned t = 0; t < n; ++t) {
                if (c == t) continue;
                for (bool value : {true, false}) {
                    auto psi = random_values<T>(std::size_t{1} << n, rng);
                    const auto m = random_values<T>(4, rng);
                    const auto expected = reference<T>(psi, n, {c, t}, controlled_matrix(m, value));
                    ketjet::apply_controlled_1q(psi.data(), n, c, value, t, m.data());
                    check_close(psi, expected, tol);
                }
            }
        }
    }
}

}  // namespace

TEST_CASE("insert_zero_bit leaves a zero at the given bit") {
    CHECK(ketjet::insert_zero_bit(0b111, 0) == 0b1110);
    CHECK(ketjet::insert_zero_bit(0b111, 1) == 0b1101);
    CHECK(ketjet::insert_zero_bit(0b111, 3) == 0b0111);
    CHECK(ketjet::insert_zero_bit(0b101, 2) == 0b1001);
}

TEST_CASE("the hand-written multiply matches std::complex's") {
    const std::complex<double> a{1.5, -2.0}, b{-0.25, 3.0};
    CHECK(std::abs(ketjet::mul(a, b) - a * b) == 0.0);
}

TEST_CASE("X on wire 0 of two wires flips the most significant bit") {
    State<double> psi{1, 0, 0, 0};
    const std::complex<double> x[4] = {0, 1, 1, 0};
    ketjet::apply_1q(psi.data(), 2, 0, x);
    CHECK(psi == State<double>{0, 0, 1, 0});
}

TEST_CASE("CNOT with control 1 and target 0 maps |01> to |11>") {
    State<double> psi{0, 1, 0, 0};
    const std::complex<double> cnot[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0};
    ketjet::apply_2q(psi.data(), 2, 1, 0, cnot);
    CHECK(psi == State<double>{0, 0, 0, 1});
}

TEST_CASE("every 1- and 2-qubit placement matches the reference, double") {
    check_every_wire<double>(1e-12);
}

TEST_CASE("every 1- and 2-qubit placement matches the reference, float") {
    check_every_wire<float>(1e-4F);
}

TEST_CASE("every phased permutation on every placement matches the reference, double") {
    check_every_perm<double>(1e-12);
}

TEST_CASE("every phased permutation on every placement matches the reference, float") {
    check_every_perm<float>(1e-4F);
}

TEST_CASE("CNOT as a permutation with control 1 and target 0 maps |01> to |11>") {
    State<double> psi{0, 1, 0, 0};
    const std::uint8_t perm[4] = {0, 1, 3, 2};
    const std::complex<double> phase[4] = {1, 1, 1, 1};
    ketjet::apply_perm_2q(psi.data(), 2, 1, 0, perm, phase);
    CHECK(psi == State<double>{0, 0, 0, 1});
}

TEST_CASE("a CZ leaves every amplitude but |11>'s untouched, bit for bit") {
    std::mt19937_64 rng(7061);
    const auto start = random_values<double>(8, rng);
    auto psi = start;
    const std::uint8_t perm[4] = {0, 1, 2, 3};
    const std::complex<double> phase[4] = {1, 1, 1, -1};
    ketjet::apply_perm_2q(psi.data(), 3, 0, 2, perm, phase);
    for (std::size_t i = 0; i < 8; ++i) {
        const bool both = (i & 0b100) && (i & 0b001);
        CHECK(psi[i] == (both ? -start[i] : start[i]));
    }
}

TEST_CASE("every controlled 1-qubit placement matches the reference, double") {
    check_every_controlled<double>(1e-12);
}

TEST_CASE("every controlled 1-qubit placement matches the reference, float") {
    check_every_controlled<float>(1e-4F);
}

TEST_CASE("inner_re matches a plain sum, for lengths that aren't a multiple of the chunk") {
    std::mt19937_64 rng(707);
    for (std::size_t size : {std::size_t{1}, std::size_t{7}, std::size_t{4096}, std::size_t{4097},
                             std::size_t{3 * 4096 + 5}}) {
        const auto a = random_values<double>(size, rng);
        const auto b = random_values<double>(size, rng);
        double expected = 0;
        for (std::size_t i = 0; i < size; ++i) expected += (std::conj(a[i]) * b[i]).real();
        CHECK(std::abs(ketjet::inner_re(a.data(), b.data(), size) - expected) <=
              1e-12 * static_cast<double>(size));
    }
}

TEST_CASE("inner_re is the same bit for bit on 1 and 4 threads") {
    constexpr std::size_t size = std::size_t{1} << 16;
    static_assert(size >= ketjet::parallel_threshold);
    std::mt19937_64 rng(7070);
    const auto a = random_values<float>(size, rng);
    const auto b = random_values<float>(size, rng);
    std::vector<double> results;
    for (int threads : {1, 4}) {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#else
        (void)threads;
#endif
        results.push_back(ketjet::inner_re(a.data(), b.data(), size));
    }
    CHECK(results[0] == results[1]);
}

// <bra| D |ket> with D applied by the dense kernels, against the sum of D times the transition
// matrix, on every wire placement.
template <typename T>
void check_every_transition(double tolerance) {
    std::mt19937_64 rng(805);
    constexpr unsigned n = 4;
    const std::size_t size = std::size_t{1} << n;
    const auto bra = random_values<T>(size, rng);
    const auto ket = random_values<T>(size, rng);
    const auto d = random_values<T>(16, rng);
    const auto check = [&](const std::vector<std::complex<T>>& applied, unsigned dim,
                           const std::complex<double>* r, const std::complex<double>* diag) {
        std::complex<double> expected = 0, actual = 0;
        for (std::size_t i = 0; i < size; ++i) {
            expected += std::conj(std::complex<double>(bra[i])) * std::complex<double>(applied[i]);
        }
        for (unsigned e = 0; e < dim * dim; ++e) actual += std::complex<double>(d[e]) * r[e];
        CHECK(std::abs(actual - expected) <= tolerance);
        for (unsigned a = 0; a < dim; ++a) {
            for (unsigned b = 0; b < dim; ++b) {
                CHECK(diag[a * dim + b] == (a == b ? r[a * dim + b] : 0.0));
            }
        }
    };
    for (unsigned w0 = 0; w0 < n; ++w0) {
        std::complex<double> r[16], diag[16];
        auto applied = ket;
        ketjet::apply_1q(applied.data(), n, w0, d.data());
        ketjet::transition<2>(bra.data(), ket.data(), n, w0, w0, false, r);
        ketjet::transition<2>(bra.data(), ket.data(), n, w0, w0, true, diag);
        check(applied, 2, r, diag);
        for (unsigned w1 = 0; w1 < n; ++w1) {
            if (w1 == w0) continue;
            applied = ket;
            ketjet::apply_2q(applied.data(), n, w0, w1, d.data());
            ketjet::transition<4>(bra.data(), ket.data(), n, w0, w1, false, r);
            ketjet::transition<4>(bra.data(), ket.data(), n, w0, w1, true, diag);
            check(applied, 4, r, diag);
        }
    }
}

TEST_CASE("the transition matrix gives every matrix element, double") {
    check_every_transition<double>(1e-12);
}

TEST_CASE("the transition matrix gives every matrix element, float") {
    check_every_transition<float>(1e-4);
}

TEST_CASE("the transition matrix is the same bit for bit on 1 and 4 threads") {
    constexpr unsigned n = 16;
    static_assert((std::uint64_t{1} << n) >= ketjet::parallel_threshold);
    std::mt19937_64 rng(8050);
    const auto bra = random_values<float>(std::size_t{1} << n, rng);
    const auto ket = random_values<float>(std::size_t{1} << n, rng);
    std::complex<double> r[2][16];
    for (int run : {0, 1}) {
#ifdef _OPENMP
        omp_set_num_threads(run == 0 ? 1 : 4);
#endif
        ketjet::transition<4>(bra.data(), ket.data(), n, 11, 2, false, r[run]);
    }
    for (unsigned e = 0; e < 16; ++e) CHECK(r[0][e] == r[1][e]);
}

TEST_CASE("a state above the threading threshold is the same on 1 and 4 threads") {
    // ADR-0009 D5: no thread writes another's amplitudes, so the result is bit-for-bit the same.
    // Without OpenMP this still checks the large-state loops under the sanitizers.
    constexpr unsigned n = 15;
    static_assert((std::uint64_t{1} << n) > ketjet::parallel_threshold);
    std::mt19937_64 rng(704);
    const auto start = random_values<double>(std::size_t{1} << n, rng);
    const auto m1 = random_values<double>(4, rng);
    const auto m2 = random_values<double>(16, rng);
    std::vector<State<double>> results;
    for (int threads : {1, 4}) {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#else
        (void)threads;
#endif
        auto psi = start;
        for (unsigned w = 0; w < n; ++w) ketjet::apply_1q(psi.data(), n, w, m1.data());
        ketjet::apply_2q(psi.data(), n, 0, n - 1, m2.data());
        ketjet::apply_2q(psi.data(), n, 7, 3, m2.data());
        const std::uint8_t swap[4] = {0, 2, 1, 3};
        ketjet::apply_perm_2q(psi.data(), n, 2, 11, swap, m2.data());
        const std::uint8_t flip[2] = {1, 0};
        ketjet::apply_perm_1q(psi.data(), n, 5, flip, m1.data());
        ketjet::apply_controlled_1q(psi.data(), n, 9, true, 4, m1.data());
        results.push_back(psi);
    }
    CHECK(results[0] == results[1]);
}
