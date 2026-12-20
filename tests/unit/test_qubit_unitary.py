"""Tests for arbitrary unitary gates, ``QubitUnitary`` (QS-207, ADR-0010 D7)."""

from typing import Any

import numpy as np
import pytest

from ketjet.backends import Backend
from ketjet.circuit import Circuit
from ketjet.observables import Z
from ketjet.operations import (
    CNOT,
    UNITARY,
    H,
    Operation,
    Parameter,
    QubitUnitary,
    S,
    ctrl,
)
from tests.tolerances import assert_close

DTYPES = [np.complex128, np.complex64]


def _haar(k: int, seed: int) -> np.ndarray:
    """A random 2**k by 2**k unitary (QR of a complex Gaussian, with the phases fixed)."""
    rng = np.random.default_rng(seed)
    size = 1 << k
    z = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    q, r = np.linalg.qr(z)
    return q * (np.diagonal(r) / np.abs(np.diagonal(r)))


def _prepared(n: int) -> Circuit:
    """A circuit that leaves no amplitude zero, so a wrong matrix can't hide."""
    c = Circuit(n)
    for w in range(n):
        c.ry(0.3 + 0.4 * w, w).rz(0.2 * w - 0.5, w)
    for w in range(n - 1):
        c.cnot(w, w + 1)
    return c


class TestConstruction:
    def test_a_single_wire_may_be_given_as_an_int(self) -> None:
        assert QubitUnitary(np.eye(2), 3).wires == (3,)

    def test_the_matrix_size_must_match_the_wires(self) -> None:
        with pytest.raises(ValueError, match="acts on 2 wire"):
            QubitUnitary(np.eye(4), [0])

    @pytest.mark.parametrize("matrix", [np.eye(3), np.ones((2, 4)), np.ones(4), np.eye(1)])
    def test_the_matrix_must_be_square_and_a_power_of_two(self, matrix: Any) -> None:
        with pytest.raises(ValueError, match="square 2\\*\\*k"):
            QubitUnitary(matrix, [0])

    def test_the_matrix_must_be_finite(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            QubitUnitary(np.array([[np.nan, 0], [0, 1]]), 0, check=False)

    def test_a_non_unitary_matrix_raises(self) -> None:
        with pytest.raises(ValueError, match=r"isn't unitary.*check=False"):
            QubitUnitary([[1, 1], [0, 1]], 0)

    def test_the_check_can_be_turned_off(self) -> None:
        op = QubitUnitary([[2, 0], [0, 1]], 0, check=False)
        assert op.matrix()[0, 0] == 2

    def test_rounding_noise_passes_the_check(self) -> None:
        QubitUnitary(_haar(2, 0) + 1e-9, [0, 1])

    def test_only_qubit_unitary_carries_a_matrix(self) -> None:
        with pytest.raises(ValueError, match="needs a matrix"):
            Operation(UNITARY, (0,))
        with pytest.raises(ValueError, match="Only QubitUnitary takes a matrix, not X"):
            Operation("X", (0,), unitary=((0, 1), (1, 0)))

    def test_it_takes_no_parameters(self) -> None:
        with pytest.raises(ValueError, match="takes 0 parameter"):
            Operation(UNITARY, (0,), (0.5,), unitary=((1, 0), (0, 1)))

    def test_equal_matrices_give_equal_hashable_operations(self) -> None:
        a = QubitUnitary(np.eye(2), 0)
        assert a == QubitUnitary([[1, 0], [0, 1]], 0)
        assert a != QubitUnitary(np.diag([1, -1]), 0)
        assert len({a, QubitUnitary(np.eye(2), 0)}) == 1

    def test_structure_is_read_from_the_exact_zeros(self) -> None:
        diagonal = QubitUnitary(np.diag([1, 1j]), 0)
        swap = QubitUnitary(CNOT(0, 1).matrix()[[0, 2, 1, 3]], [0, 1])
        dense = QubitUnitary(H(0).matrix(), 0)
        assert (diagonal.is_diagonal, diagonal.is_permutation) == (True, True)
        assert (swap.is_diagonal, swap.is_permutation) == (False, True)
        assert (dense.is_diagonal, dense.is_permutation) == (False, False)


class TestBehaviour:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_matches_the_named_gate_it_copies(self, backend: Backend[Any], dtype: Any) -> None:
        named = _prepared(3).h(1).cnot(2, 0).s(0)
        copied = (
            _prepared(3)
            .qubit_unitary(H(0).matrix(), 1)
            .qubit_unitary(CNOT(0, 1).matrix(), [2, 0])
            .qubit_unitary(S(0).matrix(), 0)
        )
        assert_close(
            copied.state(backend=backend, dtype=dtype),
            named.state(backend=backend, dtype=dtype),
            dtype,
        )

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize(("k", "wires"), [(1, [2]), (2, [3, 0]), (2, [1, 2]), (3, [2, 0, 3])])
    def test_every_backend_agrees_with_the_oracle(
        self, backend: Backend[Any], dtype: Any, k: int, wires: list[int]
    ) -> None:
        circuit = _prepared(4).qubit_unitary(_haar(k, k), wires)
        expected = np.asarray(circuit.state(dtype=dtype))
        # The oracle itself, against an explicit Kronecker product on the full state.
        order = [*wires, *(w for w in range(4) if w not in wires)]
        full = np.kron(_haar(k, k), np.eye(1 << (4 - k)))
        psi = np.asarray(_prepared(4).state()).reshape([2] * 4).transpose(order).reshape(-1)
        psi = (full @ psi).reshape([2] * 4).transpose(np.argsort(order)).reshape(-1)
        assert_close(expected, psi, dtype)
        assert_close(circuit.state(backend=backend, dtype=dtype), expected, dtype)

    @pytest.mark.parametrize("values", [(), (False,)])
    def test_controls_apply_it_only_where_they_fire(
        self, backend: Backend[Any], values: tuple[bool, ...]
    ) -> None:
        u = _haar(1, 5)
        circuit = _prepared(3).append(ctrl(QubitUnitary(u, 2), [0], values))
        named = _prepared(3).append(
            Operation(UNITARY, (2,), (), (0,), values, tuple(map(tuple, u)))
        )
        assert_close(circuit.state(backend=backend), named.state(), np.complex128)
        assert circuit.operations[-1].controls == (0,)

    def test_the_inverse_undoes_it(self, backend: Backend[Any]) -> None:
        circuit = _prepared(3).qubit_unitary(_haar(2, 7), [2, 1])
        undone = circuit.copy().append(circuit.operations[-1].inverse())
        assert_close(undone.state(backend=backend), _prepared(3).state(), np.complex128)
        assert_close(
            circuit.inverse().inverse().state(backend=backend), circuit.state(), np.complex128
        )

    @pytest.mark.parametrize("method", ["adjoint", "parameter-shift"])
    def test_gradients_pass_through_it(self, backend: Backend[Any], method: str) -> None:
        theta, phi = Parameter("theta"), Parameter("phi")
        circuit = (
            Circuit(2)
            .rx(theta, 0)
            .qubit_unitary(_haar(2, 3), [0, 1])
            .ry(phi, 1)
            .qubit_unitary(_haar(1, 4), 0)
        )
        values = {"theta": 0.4, "phi": -1.1}
        expected = circuit.gradient(Z(0), values, method="finite-diff")
        got = circuit.gradient(Z(0), values, method=method, backend=backend)  # type: ignore[arg-type]
        np.testing.assert_allclose(got, expected, atol=1e-6)


class TestPrintingAndSerialization:
    def test_it_prints_its_size_not_its_numbers(self) -> None:
        circuit = (
            Circuit(3)
            .qubit_unitary(np.eye(4), [2, 0])
            .append(ctrl(QubitUnitary(np.eye(2), 1), [0]))
        )
        assert repr(circuit) == (
            "Circuit(3) [QubitUnitary(<4x4>, 2, 0), ctrl(QubitUnitary(<2x2>, 1), [0])]"
        )

    def test_it_round_trips_through_json(self) -> None:
        circuit = (
            Circuit(3)
            .h(0)
            .qubit_unitary(_haar(2, 9), [1, 2])
            .append(ctrl(QubitUnitary(_haar(1, 1), 0), [2], [False]))
        )
        restored = Circuit.from_json(circuit.to_json())
        assert restored == circuit
        assert_close(restored.state(), circuit.state(), np.complex128)
