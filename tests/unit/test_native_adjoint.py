"""The native adjoint Jacobian against the NumPy oracle (QS-707, ADR-0004 D3, ADR-0009 D5)."""

import tracemalloc
from typing import Any

import numpy as np
import pytest

import ketjet
from ketjet import _native
from ketjet import operations as ops
from ketjet.adjoint import adjoint_jacobian
from ketjet.backends import NativeBackend
from ketjet.gradients import grad
from ketjet.observables import I, Observable, Z
from ketjet.operations import Operation
from ketjet.statevector import state_nbytes
from tests.random_circuits import random_circuit, random_observable
from tests.tolerances import assert_close

DTYPES = [np.complex64, np.complex128]


def _every_slot(circuit: list[Operation]) -> list[tuple[int, int]]:
    return [(i, j) for i, op in enumerate(circuit) for j in range(op.spec.num_params)]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", range(12))
def test_random_circuits_match_the_numpy_adjoint(seed: int, dtype: Any) -> None:
    # Every registry gate with up to two random controls (so some fall back to NumPy), every
    # observable type, and a repeated slot.
    rng = np.random.default_rng(seed)
    n_wires = int(rng.integers(2, 6))
    circuit = random_circuit(n_wires, 20, rng)
    observables = [random_observable(n_wires, rng), Z(0)]
    trainable = _every_slot(circuit)
    trainable += trainable[:1]
    expected = adjoint_jacobian(n_wires, circuit, observables, trainable)
    actual = NativeBackend().adjoint_jacobian(n_wires, circuit, observables, trainable, dtype=dtype)
    assert actual.shape == expected.shape
    assert actual.dtype == np.float64
    assert_close(actual, expected, dtype)


def test_it_matches_central_finite_differences() -> None:
    circuit = [
        ops.RX(0.3, 0),
        ops.CRY(0.7, 0, 1),
        ops.RZ(-0.4, 1),
        ops.CRZ(1.1, 1, 0),
        ops.Rot(0.2, -0.5, 0.9, 1),
    ]
    trainable = _every_slot(circuit)
    observable = Z(0) @ Z(1)
    backend = NativeBackend()

    def value(shifted: list[Operation]) -> float:
        return backend.expval(backend.apply_operations(backend.zero_state(2), shifted), observable)

    step = 1e-6
    expected = []
    for i, j in trainable:
        plus, minus = list(circuit), list(circuit)
        params = list(circuit[i].params)
        for sign, target in ((1, plus), (-1, minus)):
            moved = params.copy()
            moved[j] = float(moved[j]) + sign * step  # type: ignore[arg-type]
            op = circuit[i]
            target[i] = Operation(op.gate, op.wires, tuple(moved), op.controls, op.control_values)
        expected.append((value(plus) - value(minus)) / (2 * step))
    actual = backend.adjoint_jacobian(2, circuit, [observable], trainable)
    np.testing.assert_allclose(actual[0], expected, atol=1e-7)


@pytest.mark.parametrize("fusion", [None, 2])
def test_the_gradient_is_the_same_bit_for_bit_on_any_number_of_threads(fusion: Any) -> None:
    # ADR-0009 D5: 15 qubits is above the threading threshold, so the kernels and the inner
    # products' chunks are split across threads.
    rng = np.random.default_rng(707)
    n_wires = 15
    circuit = []
    for layer in range(3):
        circuit += [ops.RY(float(rng.uniform(-3, 3)), w) for w in range(n_wires)]
        circuit += [
            ops.CRX(float(rng.uniform(-3, 3)), w, (w + 1 + layer) % n_wires) for w in range(n_wires)
        ]
        circuit += [ops.CNOT(w, (w + 2) % n_wires) for w in range(0, n_wires, 3)]
    observables = [random_observable(n_wires, rng), Z(3)]
    trainable = _every_slot(circuit)
    before = ketjet.native_info()["num_threads"]
    results = []
    try:
        for count in (1, 2, 6):
            ketjet.set_num_threads(count)
            results.append(
                NativeBackend(fusion=fusion).adjoint_jacobian(
                    n_wires, circuit, observables, trainable
                )
            )
    finally:
        ketjet.set_num_threads(before)
    assert np.array_equal(results[0], results[1])
    assert np.array_equal(results[0], results[2])
    expected = adjoint_jacobian(n_wires, circuit, observables, trainable)
    assert_close(results[0], expected, np.complex128)


def test_an_observable_that_returns_its_input_does_not_alias_the_state() -> None:
    # The identity returns the state it's given; updating that λ in place would corrupt ψ.
    circuit = [ops.RX(0.4, 0), ops.CNOT(0, 1), ops.RY(-0.8, 1)]
    observables: list[Observable] = [I(), Z(1), I()]
    trainable = _every_slot(circuit)
    expected = adjoint_jacobian(2, circuit, observables, trainable)
    actual = NativeBackend().adjoint_jacobian(2, circuit, observables, trainable)
    assert_close(actual, expected, np.complex128)
    np.testing.assert_allclose(actual[0], 0, atol=1e-12)


def test_no_trainable_slots_gives_an_empty_jacobian() -> None:
    jac = NativeBackend().adjoint_jacobian(1, [ops.RX(0.1, 0)], [Z(0)], [])
    assert jac.shape == (1, 0)


def test_a_slot_that_does_not_exist_is_an_error() -> None:
    with pytest.raises(ValueError, match=r"Trainable slot \(0, 1\) doesn't exist"):
        NativeBackend().adjoint_jacobian(1, [ops.RX(0.1, 0)], [Z(0)], [(0, 1)])


def test_the_gradient_api_uses_it() -> None:
    circuit = ketjet.Circuit(1).rx(ops.Parameter("a"), 0)
    result = grad(circuit, Z(0), {"a": 0.5}, backend=NativeBackend())
    np.testing.assert_allclose(result, [-np.sin(0.5)], atol=1e-12)


def _peak_states(n_wires: int, depth: int, fusion: int | None) -> float:
    circuit: list[Operation] = []
    for d in range(depth):
        w = d % n_wires
        circuit += [ops.RX(0.1 * d, w), ops.CNOT(w, (w + 1) % n_wires)]
    layers = np.linspace(0, depth - 1, 20).astype(int)
    trainable = [(2 * int(d), 0) for d in layers]
    backend = NativeBackend(fusion=fusion)
    backend.adjoint_jacobian(n_wires, circuit, [Z(0)], trainable)  # pay one-time costs first
    tracemalloc.start()
    try:
        backend.adjoint_jacobian(n_wires, circuit, [Z(0)], trainable)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / state_nbytes(n_wires)


@pytest.mark.parametrize("fusion", [None, 2])
def test_memory_is_independent_of_depth(fusion: Any) -> None:
    """ψ and one λ, plus the observable's temporaries: a few states at any depth."""
    # Fusing lists the circuit's gates again as blocks, about 100 bytes a gate. At 16 qubits that
    # is small next to a state (1 MiB), so the bound below still measures states.
    n_wires = 14 if fusion is None else 16
    shallow = _peak_states(n_wires, 20, fusion)
    deep = _peak_states(n_wires, 500, fusion)
    assert shallow <= 6
    assert deep <= 6
    assert abs(deep - shallow) <= 0.25


def test_the_compiled_inner_product_checks_its_arguments() -> None:
    a = np.ones(4, np.complex128)
    with pytest.raises(ValueError, match="different lengths"):
        _native.inner_re(a, np.ones(8, np.complex128))
    with pytest.raises(TypeError):  # no silent conversion (ADR-0009 D3)
        _native.inner_re(a, np.ones(4, np.complex64))
    b = np.array([1j, 2, -1, 0.5j], np.complex128)
    assert _native.inner_re(a, b) == np.vdot(a, b).real


def test_the_compiled_transition_matrix_checks_its_arguments() -> None:
    a, out1, out2 = np.ones(4, np.complex128), np.empty((2, 2), complex), np.empty((4, 4), complex)
    with pytest.raises(ValueError, match="different lengths"):
        _native.transition_1q(np.ones(8, np.complex128), a, 0, False, out1)
    with pytest.raises(ValueError, match="power of two"):
        _native.transition_1q(np.ones(3, np.complex128), np.ones(3, np.complex128), 0, False, out1)
    with pytest.raises(ValueError, match="output has the wrong shape"):
        _native.transition_2q(a, a, 0, 1, False, out1)
    with pytest.raises(ValueError, match="wire out of range"):
        _native.transition_1q(a, a, 2, False, out1)
    with pytest.raises(ValueError, match="wire out of range"):
        _native.transition_2q(a, a, 0, 2, False, out2)
    with pytest.raises(ValueError, match="two different wires"):
        _native.transition_2q(a, a, 1, 1, False, out2)
    with pytest.raises(TypeError):  # no silent conversion (ADR-0009 D3)
        _native.transition_1q(a, np.ones(4, np.complex64), 0, False, out1)
