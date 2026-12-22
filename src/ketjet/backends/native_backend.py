"""The native backend: C++ gate kernels on the caller's NumPy array (ADR-0009, QS-703).

Gates on one or two wires, controls included, run in C++ and update the state in place, so no
amplitude is copied. Each picks the cheapest kernel its structure allows (QS-706): diagonal and
permutation gates such as ``RZ``, ``CZ`` and ``CNOT`` only move or rescale the amplitudes they
change, and a gate with one control and a dense target touches only the half of the state where the
control fires. The adjoint gradient runs on the same kernels, with inner products that are
bit-for-bit the same on any number of threads (QS-707). Everything else (gates on three or more
wires, measurements and sampling) uses the NumPy backend's code on the same array (ADR-0009 D4).
"""

from collections.abc import Iterable, Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt

from ketjet import _native
from ketjet.adjoint import trainable_by_operation
from ketjet.backends.numpy_backend import NumPyBackend
from ketjet.fusion import check_fusion, fuse_operations
from ketjet.kernels import apply_structured, n_wires_of
from ketjet.observables import Observable
from ketjet.operations import Operation
from ketjet.statevector import DTypeLike, StateVector, as_complex_dtype

__all__ = ["NativeBackend"]

_NATIVE_DTYPES = (np.dtype(np.complex64), np.dtype(np.complex128))

Kernel = Literal["diagonal", "permutation", "controlled", "dense", "numpy"]


def _phased_permutation(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a phased permutation matrix into ``perm`` and ``phase``.

    Column ``j`` of ``matrix`` has its one non-zero entry, ``phase[j]``, in row ``perm[j]``.
    """
    rows = np.argmax(np.abs(matrix), axis=0)
    phase = np.ascontiguousarray(matrix[rows, np.arange(matrix.shape[1])])
    return rows.astype(np.uint8), phase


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


def _own(state: StateVector, psi: StateVector) -> StateVector:
    """Return ``state`` as a writable, C-contiguous array of ``psi``'s dtype, apart from ``psi``.

    An observable may return the state it was given (the identity does), and the λs are updated
    in place.
    """
    own = np.ascontiguousarray(state, dtype=psi.dtype)
    if np.may_share_memory(own, psi) or not own.flags.writeable:
        own = own.copy()
    return own


class NativeBackend(NumPyBackend):
    """Statevector backend with compiled C++ gate kernels.

    Unlike the NumPy backend, :meth:`apply_operation` updates the state it receives and returns
    that same array: callers must use the returned state and never read the one they passed in
    (ADR-0001 D4).

    Parameters
    ----------
    fusion
        Group neighbouring gates into blocks of at most this many wires and apply each in one
        pass (ADR-0010). ``None`` (default) applies every gate on its own. Use 1 or 2: wider
        blocks run on the NumPy fallback. The adjoint gradient doesn't fuse yet.

    Examples
    --------
    >>> from ketjet.operations import CNOT, H
    >>> backend = NativeBackend()
    >>> bell = backend.apply_operations(backend.zero_state(2), [H(0), CNOT(0, 1)])
    >>> (backend.to_numpy(bell) + 0.0).round(3)
    array([0.707+0.j, 0.   +0.j, 0.   +0.j, 0.707+0.j])
    """

    name = "native"

    def __init__(self, *, fusion: int | None = None) -> None:
        self.fusion = None if fusion is None else check_fusion(fusion)

    def apply_operations(self, state: StateVector, ops: Iterable[Operation]) -> StateVector:
        """Apply operations in order, fused if :attr:`fusion` is set, and return the state."""
        if self.fusion is not None:
            ops = fuse_operations(ops, self.fusion)
        return super().apply_operations(state, ops)

    @staticmethod
    def native_ops() -> tuple[str, ...]:
        """Describe what runs in C++; everything else runs on the NumPy kernels (ADR-0009 D4)."""
        return (
            "gates on 1 wire",
            "gates on 2 wires, controls included",
            "diagonal and permutation gates move or rescale only what they change",
            "a dense gate with one control touches only where the control fires",
            "the adjoint gradient",
        )

    @staticmethod
    def runs_natively(op: Operation) -> bool:
        """Return whether ``op`` runs in C++ rather than on the NumPy fallback."""
        return len(op.all_wires) <= 2

    @staticmethod
    def kernel_for(op: Operation) -> Kernel:
        """Return the kernel that applies ``op``: ``"numpy"`` means the NumPy fallback (QS-706)."""
        if len(op.all_wires) > 2:
            return "numpy"
        if op.is_diagonal:
            return "diagonal"
        if op.is_permutation:
            return "permutation"
        if len(op.controls) == 1:
            return "controlled"
        return "dense"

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
        return self._apply(state, op, adjoint=False)

    def _apply(self, state: StateVector, op: Operation, *, adjoint: bool) -> StateVector:
        """Apply ``op``, or its adjoint, to a checked state with the kernel its structure allows.

        The adjoint of a gate has the same structure: diagonal, permutation or controlled.
        """
        kernel = self.kernel_for(op)
        dtype = state.dtype
        if kernel == "numpy":
            matrix = op.matrix(dtype)
            return np.ascontiguousarray(
                apply_structured(
                    state,
                    matrix.conj().T if adjoint else matrix,
                    op.all_wires,
                    diagonal=op.is_diagonal,
                    permutation=op.is_permutation,
                )
            )
        if kernel == "controlled":
            base = op.base_matrix(dtype)
            base = np.ascontiguousarray(base.conj().T if adjoint else base, dtype=dtype)
            _native.apply_controlled_1q(
                state, base, op.controls[0], op.control_values[0], op.wires[0]
            )
            return state
        matrix = op.matrix(dtype)
        matrix = np.ascontiguousarray(matrix.conj().T if adjoint else matrix, dtype=dtype)
        wires = op.all_wires
        if kernel in ("diagonal", "permutation"):
            perm, phase = _phased_permutation(matrix)
            if len(wires) == 1:
                _native.apply_perm_1q(state, perm, phase, wires[0])
            else:
                _native.apply_perm_2q(state, perm, phase, wires[0], wires[1])
        elif len(wires) == 1:
            _native.apply_1q(state, matrix, wires[0])
        else:
            _native.apply_2q(state, matrix, wires[0], wires[1])
        return state

    @staticmethod
    def _apply_derivative(state: StateVector, op: Operation, param_index: int) -> StateVector:
        """Apply ``∂U/∂x`` for parameter ``param_index`` of ``op``, in place where it can.

        The derivative isn't unitary: a diagonal gate's is diagonal, with zeros wherever a control
        doesn't fire, and everything else's is dense.
        """
        dtype = state.dtype
        d = np.ascontiguousarray(op.derivative_matrix(param_index, dtype), dtype=dtype)
        wires = op.all_wires
        if len(wires) > 2:
            return np.ascontiguousarray(apply_structured(state, d, wires, diagonal=op.is_diagonal))
        if op.is_diagonal:
            perm = np.arange(len(d), dtype=np.uint8)
            phase = np.ascontiguousarray(np.diagonal(d))
            if len(wires) == 1:
                _native.apply_perm_1q(state, perm, phase, wires[0])
            else:
                _native.apply_perm_2q(state, perm, phase, wires[0], wires[1])
        elif len(wires) == 1:
            _native.apply_1q(state, d, wires[0])
        else:
            _native.apply_2q(state, d, wires[0], wires[1])
        return state

    def adjoint_jacobian(
        self,
        n_wires: int,
        operations: Sequence[Operation],
        observables: Sequence[Observable],
        trainable: Sequence[tuple[int, int]],
        *,
        dtype: DTypeLike = np.complex128,
    ) -> npt.NDArray[np.float64]:
        """Adjoint Jacobian on the C++ kernels (QS-707).

        The same algorithm and contract as :func:`ketjet.adjoint.adjoint_jacobian`, the oracle it's
        tested against: one backward pass that undoes one gate at a time, holding ``2 + M``
        states for ``M`` observables plus one scratch state, whatever the circuit's depth. The
        result is bit-for-bit the same on any number of threads (ADR-0009 D5).

        Raises
        ------
        ValueError
            If a trainable slot names an operation or parameter that doesn't exist.
        """
        dtype = as_complex_dtype(dtype)
        ops = list(operations)
        by_op = trainable_by_operation(ops, trainable)
        jac = np.zeros((len(observables), len(trainable)))
        if not by_op:
            return jac

        psi = super().apply_operations(self.zero_state(n_wires, dtype), ops)
        lambdas = [_own(obs.apply(psi), psi) for obs in observables]

        first = min(by_op)  # gates before the first trainable one don't affect any gradient
        for k in range(len(ops) - 1, first - 1, -1):
            op = ops[k]
            psi = self._apply(psi, op, adjoint=True)  # now |ψ_{k-1}⟩
            for column, j in by_op.get(k, ()):
                mu = self._apply_derivative(psi.copy(), op, j)
                for m, lam in enumerate(lambdas):
                    jac[m, column] = 2 * _native.inner_re(lam, mu)
                del mu  # free the scratch state before the next slot
            if k > first:
                for m in range(len(lambdas)):
                    lambdas[m] = self._apply(lambdas[m], op, adjoint=True)
        return jac
