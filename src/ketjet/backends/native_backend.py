"""The native backend: C++ gate kernels on the caller's NumPy array (ADR-0009, QS-703).

Gates on one or two wires, controls included, run in C++ and update the state in place, so no
amplitude is copied. Everything else (gates on three or more wires, measurements, sampling and the
adjoint) uses the NumPy backend's code on the same array (ADR-0009 D4).
"""

import numpy as np

from ketjet import _native
from ketjet.backends.numpy_backend import NumPyBackend
from ketjet.kernels import n_wires_of
from ketjet.operations import Operation
from ketjet.statevector import StateVector

__all__ = ["NativeBackend"]

_NATIVE_DTYPES = (np.dtype(np.complex64), np.dtype(np.complex128))


def _check_state(state: StateVector) -> None:
    """Raise if C++ can't update ``state`` in place; never copy it (ADR-0009 D3)."""
    if not isinstance(state, np.ndarray):
        raise TypeError(f"The native backend needs a NumPy array, not {type(state).__name__}.")
    if state.dtype not in _NATIVE_DTYPES:
        raise TypeError(f"The native backend needs complex64 or complex128, not {state.dtype}.")
    if state.ndim != 1 or not state.flags.c_contiguous:
        raise ValueError("The native backend needs a flat, C-contiguous state.")
    if not state.flags.writeable:
        raise ValueError("The native backend updates the state in place, but it is read-only.")


class NativeBackend(NumPyBackend):
    """Statevector backend with compiled C++ gate kernels.

    Unlike the NumPy backend, :meth:`apply_operation` updates the state it receives and returns
    that same array: callers must use the returned state and never read the one they passed in
    (ADR-0001 D4).

    Examples
    --------
    >>> from ketjet.operations import CNOT, H
    >>> backend = NativeBackend()
    >>> bell = backend.apply_operations(backend.zero_state(2), [H(0), CNOT(0, 1)])
    >>> (backend.to_numpy(bell) + 0.0).round(3)
    array([0.707+0.j, 0.   +0.j, 0.   +0.j, 0.707+0.j])
    """

    name = "native"

    @staticmethod
    def native_ops() -> tuple[str, ...]:
        """Describe what runs in C++; everything else runs on the NumPy kernels (ADR-0009 D4)."""
        return ("gates on 1 wire", "gates on 2 wires, controls included")

    @staticmethod
    def runs_natively(op: Operation) -> bool:
        """Return whether ``op`` runs in C++ rather than on the NumPy fallback."""
        return len(op.all_wires) <= 2

    def apply_operation(self, state: StateVector, op: Operation) -> StateVector:
        """Apply one operation in place and return the same array.

        Raises
        ------
        ValueError
            If the operation uses a wire outside the state, has unbound symbolic parameters, or
            the state isn't flat, C-contiguous and writable.
        TypeError
            If the state isn't a complex64 or complex128 NumPy array.
        """
        if not self.runs_natively(op):
            return super().apply_operation(state, op)
        _check_state(state)
        n = n_wires_of(state)
        out_of_range = [w for w in op.all_wires if w >= n]
        if out_of_range:
            raise ValueError(
                f"{op.gate} uses wire(s) {out_of_range}, but the state has {n} qubit(s)."
            )
        matrix = np.ascontiguousarray(op.matrix(state.dtype), dtype=state.dtype)
        wires = op.all_wires
        if len(wires) == 1:
            _native.apply_1q(state, matrix, wires[0])
        else:
            _native.apply_2q(state, matrix, wires[0], wires[1])
        return state
