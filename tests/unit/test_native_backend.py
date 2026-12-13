"""The native backend: C++ kernels in place on the caller's array (ADR-0009 D3, D4; QS-703)."""

from typing import Any

import numpy as np
import pytest
from benchmarks.circuits import BENCHMARKS
from hypothesis import given, settings
from hypothesis import strategies as st

from ketjet import _native
from ketjet.backends import NativeBackend, NumPyBackend
from ketjet.operations import CNOT, Operation
from tests.random_circuits import random_circuit
from tests.tolerances import assert_close

DTYPES = [np.complex64, np.complex128]


@pytest.mark.parametrize("dtype", DTYPES)
@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), n_wires=st.integers(2, 7))
def test_random_circuits_match_the_numpy_oracle(seed: int, n_wires: int, dtype: Any) -> None:
    ops = random_circuit(n_wires, 25, np.random.default_rng(seed))
    native, oracle = NativeBackend(), NumPyBackend()
    expected = oracle.apply_operations(oracle.zero_state(n_wires, dtype), ops)
    actual = native.apply_operations(native.zero_state(n_wires, dtype), ops)
    assert actual.dtype == expected.dtype
    assert_close(actual, expected, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_a_gate_updates_the_states_own_memory(dtype: Any) -> None:
    backend = NativeBackend()
    state = backend.zero_state(4, dtype)
    address = state.ctypes.data
    for op in [Operation("H", (2,)), CNOT(2, 0), Operation("RY", (1,), (0.3,), (3,), (True,))]:
        result = backend.apply_operation(state, op)
        assert result is state
        assert result.ctypes.data == address


def test_gates_on_three_or_more_wires_fall_back_to_numpy() -> None:
    toffoli = Operation("X", (2,), (), (0, 1), (True, True))
    assert not NativeBackend.runs_natively(toffoli)
    assert NativeBackend.runs_natively(CNOT(0, 1))
    state = NativeBackend().apply_operations(
        NativeBackend().zero_state(3), [Operation("X", (0,)), Operation("X", (1,)), toffoli]
    )
    assert_close(state, np.eye(8)[7], np.complex128)


def test_native_ops_describes_what_runs_in_cxx() -> None:
    assert NativeBackend.native_ops() == ("gates on 1 wire", "gates on 2 wires, controls included")


@pytest.mark.parametrize("benchmark", sorted(BENCHMARKS))
def test_the_benchmark_circuits_gates_all_run_natively(benchmark: str) -> None:
    # ADR-0009 D4: the Sprint 7 suite's circuits must not quietly measure the NumPy fallback.
    spec = BENCHMARKS[benchmark](6)
    assert all(NativeBackend.runs_natively(op) for op in spec.circuit.operations)


@pytest.mark.parametrize(
    ("state", "error", "message"),
    [
        (np.zeros(4), TypeError, "complex64 or complex128, not float64"),
        ([1, 0], TypeError, "needs a NumPy array, not list"),
        (np.zeros(8, np.complex128)[::2], ValueError, "flat, C-contiguous"),
        (np.zeros((2, 2), np.complex128), ValueError, "flat, C-contiguous"),
    ],
)
def test_a_state_it_cannot_update_in_place_is_an_error(
    state: Any, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        NativeBackend().apply_operation(state, Operation("H", (0,)))


def test_a_read_only_state_is_an_error_not_a_copy() -> None:
    state = NativeBackend().zero_state(2)
    state.flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        NativeBackend().apply_operation(state, Operation("H", (0,)))


def test_a_wire_outside_the_state_is_an_error() -> None:
    with pytest.raises(ValueError, match=r"uses wire\(s\) \[2\], but the state has 2 qubit"):
        NativeBackend().apply_operation(NativeBackend().zero_state(2), CNOT(0, 2))


def test_the_compiled_kernels_check_their_own_arguments() -> None:
    # The Python side checks first; these guard direct calls into ketjet._native.
    state = np.zeros(4, np.complex128)
    state[0] = 1
    with pytest.raises(ValueError, match="wrong shape"):
        _native.apply_1q(state, np.eye(4, dtype=np.complex128), 0)
    with pytest.raises(ValueError, match="out of range"):
        _native.apply_1q(state, np.eye(2, dtype=np.complex128), 2)
    with pytest.raises(ValueError, match="out of range"):
        _native.apply_2q(state, np.eye(4, dtype=np.complex128), 0, 2)
    with pytest.raises(ValueError, match="two different wires"):
        _native.apply_2q(state, np.eye(4, dtype=np.complex128), 1, 1)
    with pytest.raises(ValueError, match="power of two"):
        _native.apply_1q(np.zeros(3, np.complex128), np.eye(2, dtype=np.complex128), 0)
    with pytest.raises(TypeError):  # no silent conversion of the state (ADR-0009 D3)
        _native.apply_1q(state.astype(np.complex64), np.eye(2, dtype=np.complex128), 0)
