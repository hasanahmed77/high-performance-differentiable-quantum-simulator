"""ketjet's compiled core (ADR-0009), built from ``src/native/``."""

def compiler() -> str:
    """Return the compiler that built this module, e.g. ``'GCC 13.3'``."""

def cxx_standard() -> int:
    """Return the C++ standard this module was compiled as, e.g. ``202002`` for C++20."""
