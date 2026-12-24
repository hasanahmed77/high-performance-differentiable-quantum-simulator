"""ketjet's compiled core (ADR-0009), built from ``src/native/``."""

import numpy as np
import numpy.typing as npt

_Complex = npt.NDArray[np.complex64] | npt.NDArray[np.complex128]

def compiler() -> str:
    """Return the compiler that built this module, e.g. ``'GCC 13.3'``."""

def cxx_standard() -> int:
    """Return the C++ standard this module was compiled as, e.g. ``202002`` for C++20."""

def apply_1q(state: _Complex, matrix: _Complex, wire: int) -> None:
    """Apply a 2x2 matrix to one wire, in place."""

def apply_2q(state: _Complex, matrix: _Complex, wire0: int, wire1: int) -> None:
    """Apply a 4x4 matrix to two wires, in place; ``wire0`` is the most significant bit."""

def apply_perm_1q(state: _Complex, perm: npt.NDArray[np.uint8], phase: _Complex, wire: int) -> None:
    """Apply ``U|j> = phase[j] |perm[j]>`` to one wire, in place."""

def apply_perm_2q(
    state: _Complex, perm: npt.NDArray[np.uint8], phase: _Complex, wire0: int, wire1: int
) -> None:
    """Apply ``U|j> = phase[j] |perm[j]>`` to two wires, in place; ``wire0`` is the MSB of ``j``."""

def apply_controlled_1q(
    state: _Complex, matrix: _Complex, control: int, control_value: bool, target: int
) -> None:
    """Apply a 2x2 matrix to ``target`` where ``control`` is ``control_value``, in place."""

def inner_re(a: _Complex, b: _Complex) -> float:
    """Return ``Re <a|b>``, bit-for-bit the same on any number of threads."""

def transition_1q(
    bra: _Complex, ket: _Complex, wire: int, diagonal: bool, out: npt.NDArray[np.complex128]
) -> None:
    """Write ``R`` to ``out``: ``<bra|D|ket> = sum(D * R)`` for every 2x2 ``D`` on the wire.

    With ``diagonal``, only the diagonal of ``R`` is computed, which is enough for a diagonal ``D``.
    """

def transition_2q(
    bra: _Complex,
    ket: _Complex,
    wire0: int,
    wire1: int,
    diagonal: bool,
    out: npt.NDArray[np.complex128],
) -> None:
    """Write ``R`` to ``out`` as :func:`transition_1q` does, for 4x4 matrices on two wires."""

def simd() -> str:
    """Return the SIMD kernels in use: ``'avx2'``, ``'neon'`` or ``'none'``."""

def set_simd(on: bool) -> None:
    """Turn the SIMD kernels on, where the processor has them, or off."""

def has_openmp() -> bool:
    """Return whether this module was built with OpenMP."""

def get_num_threads() -> int:
    """Return the number of threads a large kernel uses; 1 without OpenMP."""

def set_num_threads(n: int) -> None:
    """Set the number of threads; ignored without OpenMP."""
