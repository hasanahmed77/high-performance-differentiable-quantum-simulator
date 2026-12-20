"""Tests for the compiler-pass framework (QS-802, ADR-0010 D1)."""

import numpy as np
import pytest

from ketjet import operations as ops
from ketjet.circuit import Circuit
from ketjet.compiler import Pass, drop_identities, pipeline
from tests.random_circuits import random_circuit
from tests.tolerances import assert_close


def _with_identities(n_wires: int, seed: int) -> Circuit:
    rng = np.random.default_rng(seed)
    circuit = Circuit(n_wires)
    for op in random_circuit(n_wires, 30, rng):
        circuit.append(op)
        if rng.random() < 0.3:
            circuit.append(ops.I(int(rng.integers(n_wires))))
    circuit.append(ops.ctrl(ops.I(0), [1]))
    return circuit


def _reverse(circuit: Circuit) -> Circuit:
    return Circuit(circuit.n_wires, reversed(circuit.operations))


def _tag(name: str) -> Pass:
    def tag(circuit: Circuit) -> Circuit:
        return circuit.copy().x(0) if name == "x" else circuit.copy().h(0)

    tag.__name__ = name
    return tag


class TestPurity:
    def test_a_pass_leaves_its_input_unchanged(self) -> None:
        circuit = _with_identities(3, 0)
        before = circuit.operations
        out = drop_identities(circuit)
        assert circuit.operations == before
        assert out is not circuit

    def test_the_pipeline_leaves_its_input_unchanged_even_if_a_pass_mutates(self) -> None:
        def bad(circuit: Circuit) -> Circuit:
            return circuit.x(0)  # mutates its argument

        circuit = Circuit(1).h(0)
        out = pipeline(bad, bad)(circuit)
        assert circuit.operations == (ops.H(0),)
        assert out.operations == (ops.H(0), ops.X(0), ops.X(0))

    def test_an_empty_pipeline_returns_an_equal_copy(self) -> None:
        circuit = Circuit(2).h(0).cnot(0, 1)
        out = pipeline()(circuit)
        assert out == circuit
        assert out is not circuit


class TestComposition:
    def test_passes_run_in_the_order_given(self) -> None:
        x, h = _tag("x"), _tag("h")
        assert pipeline(x, h)(Circuit(1)).operations == (ops.X(0), ops.H(0))
        assert pipeline(h, x)(Circuit(1)).operations == (ops.H(0), ops.X(0))

    def test_pipelines_nest(self) -> None:
        x, h = _tag("x"), _tag("h")
        assert pipeline(pipeline(x, h), x)(Circuit(1)) == pipeline(x, h, x)(Circuit(1))

    def test_the_pipeline_is_named_after_its_passes(self) -> None:
        assert pipeline(drop_identities, _reverse).__name__ == "pipeline(drop_identities, _reverse)"


class TestErrors:
    def test_a_non_callable_pass_is_rejected_when_building(self) -> None:
        with pytest.raises(TypeError, match="must be callable, got int"):
            pipeline(drop_identities, 3)  # type: ignore[arg-type]

    def test_the_pipeline_needs_a_circuit(self) -> None:
        with pytest.raises(TypeError, match="Expected a Circuit, got list"):
            pipeline(drop_identities)([ops.H(0)])  # type: ignore[arg-type]

    def test_a_pass_must_return_a_circuit(self) -> None:
        def to_tuple(circuit: Circuit) -> Circuit:
            return circuit.operations  # type: ignore[return-value]

        with pytest.raises(TypeError, match="Pass to_tuple returned tuple, not a Circuit"):
            pipeline(to_tuple)(Circuit(1))

    def test_a_pass_must_keep_the_number_of_wires(self) -> None:
        def widen(circuit: Circuit) -> Circuit:
            return Circuit(circuit.n_wires + 1, circuit.operations)

        with pytest.raises(ValueError, match="widen changed the number of wires from 2 to 3"):
            pipeline(widen)(Circuit(2))


class TestDropIdentities:
    def test_removes_plain_and_controlled_identities_only(self) -> None:
        circuit = Circuit(2).i(0).h(0).append(ops.ctrl(ops.I(1), [0])).cnot(0, 1).i(1)
        assert drop_identities(circuit).operations == (ops.H(0), ops.CNOT(0, 1))

    @pytest.mark.parametrize("seed", range(5))
    def test_keeps_the_state(self, seed: int) -> None:
        circuit = _with_identities(4, seed)
        out = drop_identities(circuit)
        assert not any(op.gate == "I" for op in out.operations)
        assert_close(out.state(), circuit.state(), np.complex128)

    def test_keeps_symbolic_parameters_and_round_trips(self) -> None:
        theta = ops.Parameter("theta")
        circuit = Circuit(2).rx(theta, 0).i(1).crz(theta, 0, 1)
        out = drop_identities(circuit)
        assert out.parameters == circuit.parameters
        assert Circuit.from_json(out.to_json()) == out
        assert Circuit.from_json(circuit.to_json()).operations[1] == ops.I(1)
