// The gate kernels against a slow, obviously-correct reference (ADR-0009 D4, QS-708).
#include <complex>
#include <cstdint>
#include <random>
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
        results.push_back(psi);
    }
    CHECK(results[0] == results[1]);
}
