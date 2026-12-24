// The Python module ketjet._native (ADR-0009). ketjet.backends.native_backend calls it; the
// Python side checks the state's dtype, layout and writability first, so the messages are clear.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <bit>
#include <complex>
#include <cstdint>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "ketjet/build_info.hpp"
#include "ketjet/kernels.hpp"
#include "ketjet/simd.hpp"

namespace nb = nanobind;

namespace {

template <typename T>
using State = nb::ndarray<std::complex<T>, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <typename T>
using Matrix = nb::ndarray<const std::complex<T>, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
template <typename T>
using Phases = nb::ndarray<const std::complex<T>, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using Perm = nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <typename T>
unsigned n_wires_of(const State<T>& state) {
    const std::uint64_t size = state.shape(0);
    if (size < 2 || !std::has_single_bit(size)) {
        throw std::invalid_argument("the state's length must be a power of two, at least 2");
    }
    return static_cast<unsigned>(std::countr_zero(size));
}

template <typename T>
void check_matrix(const Matrix<T>& matrix, std::size_t dim) {
    if (matrix.shape(0) != dim || matrix.shape(1) != dim) {
        throw std::invalid_argument("the gate matrix has the wrong shape");
    }
}

// A phased permutation's perm and phases: perm must hold each of 0 ... dim - 1 once.
template <typename T>
void check_perm(const Perm& perm, const Phases<T>& phase, std::size_t dim) {
    if (perm.shape(0) != dim || phase.shape(0) != dim) {
        throw std::invalid_argument("the permutation and its phases have the wrong length");
    }
    unsigned seen = 0;
    for (std::size_t j = 0; j < dim; ++j) {
        const unsigned row = perm.data()[j];
        if (row >= dim || (seen >> row) & 1U) {
            throw std::invalid_argument("perm is not a permutation");
        }
        seen |= 1U << row;
    }
}

template <typename T>
void apply_1q(State<T> state, Matrix<T> matrix, unsigned wire) {
    const unsigned n = n_wires_of(state);
    check_matrix(matrix, 2);
    if (wire >= n) throw std::invalid_argument("wire out of range");
    nb::gil_scoped_release release;
    ketjet::apply_1q(state.data(), n, wire, matrix.data());
}

template <typename T>
void apply_2q(State<T> state, Matrix<T> matrix, unsigned wire0, unsigned wire1) {
    const unsigned n = n_wires_of(state);
    check_matrix(matrix, 4);
    if (wire0 >= n || wire1 >= n) throw std::invalid_argument("wire out of range");
    if (wire0 == wire1) throw std::invalid_argument("a 2-qubit gate needs two different wires");
    nb::gil_scoped_release release;
    ketjet::apply_2q(state.data(), n, wire0, wire1, matrix.data());
}

template <typename T>
void apply_perm_1q(State<T> state, Perm perm, Phases<T> phase, unsigned wire) {
    const unsigned n = n_wires_of(state);
    check_perm(perm, phase, 2);
    if (wire >= n) throw std::invalid_argument("wire out of range");
    nb::gil_scoped_release release;
    ketjet::apply_perm_1q(state.data(), n, wire, perm.data(), phase.data());
}

template <typename T>
void apply_perm_2q(State<T> state, Perm perm, Phases<T> phase, unsigned wire0, unsigned wire1) {
    const unsigned n = n_wires_of(state);
    check_perm(perm, phase, 4);
    if (wire0 >= n || wire1 >= n) throw std::invalid_argument("wire out of range");
    if (wire0 == wire1) throw std::invalid_argument("a 2-qubit gate needs two different wires");
    nb::gil_scoped_release release;
    ketjet::apply_perm_2q(state.data(), n, wire0, wire1, perm.data(), phase.data());
}

template <typename T>
void apply_controlled_1q(State<T> state, Matrix<T> matrix, unsigned control, bool control_value,
                         unsigned target) {
    const unsigned n = n_wires_of(state);
    check_matrix(matrix, 2);
    if (control >= n || target >= n) throw std::invalid_argument("wire out of range");
    if (control == target) throw std::invalid_argument("the control and target must differ");
    nb::gil_scoped_release release;
    ketjet::apply_controlled_1q(state.data(), n, control, control_value, target, matrix.data());
}

template <typename T>
double inner_re(Phases<T> a, Phases<T> b) {
    if (a.shape(0) != b.shape(0)) throw std::invalid_argument("the states have different lengths");
    nb::gil_scoped_release release;
    return ketjet::inner_re(a.data(), b.data(), a.shape(0));
}

using Out = nb::ndarray<std::complex<double>, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

template <typename T>
unsigned check_transition(const Phases<T>& bra, const Phases<T>& ket, const Out& out,
                          std::size_t dim) {
    const std::uint64_t size = ket.shape(0);
    if (size < 2 || !std::has_single_bit(size)) {
        throw std::invalid_argument("the state's length must be a power of two, at least 2");
    }
    if (bra.shape(0) != size) throw std::invalid_argument("the states have different lengths");
    if (out.shape(0) != dim || out.shape(1) != dim) {
        throw std::invalid_argument("the output has the wrong shape");
    }
    return static_cast<unsigned>(std::countr_zero(size));
}

template <typename T>
void transition_1q(Phases<T> bra, Phases<T> ket, unsigned wire, bool diagonal, Out out) {
    const unsigned n = check_transition(bra, ket, out, 2);
    if (wire >= n) throw std::invalid_argument("wire out of range");
    nb::gil_scoped_release release;
    ketjet::transition<2>(bra.data(), ket.data(), n, wire, wire, diagonal, out.data());
}

template <typename T>
void transition_2q(Phases<T> bra, Phases<T> ket, unsigned wire0, unsigned wire1, bool diagonal,
                   Out out) {
    const unsigned n = check_transition(bra, ket, out, 4);
    if (wire0 >= n || wire1 >= n) throw std::invalid_argument("wire out of range");
    if (wire0 == wire1) throw std::invalid_argument("a 2-qubit gate needs two different wires");
    nb::gil_scoped_release release;
    ketjet::transition<4>(bra.data(), ket.data(), n, wire0, wire1, diagonal, out.data());
}

template <typename T>
void bind_kernels(nb::module_& m) {
    // noconvert: a state of the wrong type is an error, never a silent copy (ADR-0009 D3).
    m.def("apply_1q", &apply_1q<T>, nb::arg("state").noconvert(), nb::arg("matrix").noconvert(),
          nb::arg("wire"), "Apply a 2x2 matrix to one wire, in place.");
    m.def("apply_2q", &apply_2q<T>, nb::arg("state").noconvert(), nb::arg("matrix").noconvert(),
          nb::arg("wire0"), nb::arg("wire1"),
          "Apply a 4x4 matrix to two wires, in place; wire0 is the matrix's most significant bit.");
    m.def("apply_perm_1q", &apply_perm_1q<T>, nb::arg("state").noconvert(),
          nb::arg("perm").noconvert(), nb::arg("phase").noconvert(), nb::arg("wire"),
          "Apply U|j> = phase[j] |perm[j]> to one wire, in place.");
    m.def("apply_perm_2q", &apply_perm_2q<T>, nb::arg("state").noconvert(),
          nb::arg("perm").noconvert(), nb::arg("phase").noconvert(), nb::arg("wire0"),
          nb::arg("wire1"),
          "Apply U|j> = phase[j] |perm[j]> to two wires, in place; wire0 is j's most significant "
          "bit.");
    m.def("apply_controlled_1q", &apply_controlled_1q<T>, nb::arg("state").noconvert(),
          nb::arg("matrix").noconvert(), nb::arg("control"), nb::arg("control_value"),
          nb::arg("target"),
          "Apply a 2x2 matrix to the target wire where the control wire is control_value, in "
          "place.");
    m.def("inner_re", &inner_re<T>, nb::arg("a").noconvert(), nb::arg("b").noconvert(),
          "Re <a|b>, the same on any number of threads.");
    m.def("transition_1q", &transition_1q<T>, nb::arg("bra").noconvert(),
          nb::arg("ket").noconvert(), nb::arg("wire"), nb::arg("diagonal"),
          nb::arg("out").noconvert(),
          "Write R, with <bra|D|ket> = sum(D * R) for every 2x2 matrix D on the wire, to out.");
    m.def("transition_2q", &transition_2q<T>, nb::arg("bra").noconvert(),
          nb::arg("ket").noconvert(), nb::arg("wire0"), nb::arg("wire1"), nb::arg("diagonal"),
          nb::arg("out").noconvert(),
          "Write R, with <bra|D|ket> = sum(D * R) for every 4x4 matrix D on the wires, to out.");
}

bool has_openmp() {
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

int get_num_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void set_num_threads(int n) {
    if (n < 1) throw std::invalid_argument("the thread count must be at least 1");
#ifdef _OPENMP
    omp_set_num_threads(n);
#endif
}

}  // namespace

NB_MODULE(_native, m) {
    m.doc() = "ketjet's compiled core (ADR-0009).";
    m.def("compiler", [] { return ketjet::compiler; },
          "The compiler that built this module, e.g. 'GCC 13.3'.");
    m.def("cxx_standard", [] { return ketjet::cxx_standard; },
          "The C++ standard this module was compiled as, e.g. 202002 for C++20.");
    m.def("has_openmp", &has_openmp, "Whether this module was built with OpenMP.");
    m.def("get_num_threads", &get_num_threads,
          "The number of threads a large kernel uses; 1 without OpenMP.");
    m.def("set_num_threads", &set_num_threads, nb::arg("n"),
          "Set the number of threads; ignored without OpenMP.");
    m.def("simd", &ketjet::simd::name, "The SIMD kernels in use: 'avx2', 'neon' or 'none'.");
    m.def("set_simd", &ketjet::simd::enable, nb::arg("on"),
          "Turn the SIMD kernels on, where the processor has them, or off.");
    bind_kernels<float>(m);
    bind_kernels<double>(m);
}
