// The Python module ketjet._native (ADR-0009). ketjet.backends.native_backend calls it; the
// Python side checks the state's dtype, layout and writability first, so the messages are clear.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <bit>
#include <complex>
#include <cstdint>
#include <stdexcept>

#include "ketjet/build_info.hpp"
#include "ketjet/kernels.hpp"

namespace nb = nanobind;

namespace {

template <typename T>
using State = nb::ndarray<std::complex<T>, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
template <typename T>
using Matrix = nb::ndarray<const std::complex<T>, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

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
void bind_kernels(nb::module_& m) {
    // noconvert: a state of the wrong type is an error, never a silent copy (ADR-0009 D3).
    m.def("apply_1q", &apply_1q<T>, nb::arg("state").noconvert(), nb::arg("matrix").noconvert(),
          nb::arg("wire"), "Apply a 2x2 matrix to one wire, in place.");
    m.def("apply_2q", &apply_2q<T>, nb::arg("state").noconvert(), nb::arg("matrix").noconvert(),
          nb::arg("wire0"), nb::arg("wire1"),
          "Apply a 4x4 matrix to two wires, in place; wire0 is the matrix's most significant bit.");
}

}  // namespace

NB_MODULE(_native, m) {
    m.doc() = "ketjet's compiled core (ADR-0009).";
    m.def("compiler", [] { return ketjet::compiler; },
          "The compiler that built this module, e.g. 'GCC 13.3'.");
    m.def("cxx_standard", [] { return ketjet::cxx_standard; },
          "The C++ standard this module was compiled as, e.g. 202002 for C++20.");
    bind_kernels<float>(m);
    bind_kernels<double>(m);
}
