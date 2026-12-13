// The Python module ketjet._native (ADR-0009). QS-702 builds it; the gate kernels come in QS-703.
#include <nanobind/nanobind.h>

#include "ketjet/build_info.hpp"

namespace nb = nanobind;

NB_MODULE(_native, m) {
    m.doc() = "ketjet's compiled core (ADR-0009).";
    m.def("compiler", [] { return ketjet::compiler; },
          "The compiler that built this module, e.g. 'GCC 13.3'.");
    m.def("cxx_standard", [] { return ketjet::cxx_standard; },
          "The C++ standard this module was compiled as, e.g. 202002 for C++20.");
}
