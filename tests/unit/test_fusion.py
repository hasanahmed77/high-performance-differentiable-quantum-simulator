"""Tests for gate fusion: the block, the greedy grouping, and every backend (QS-803, ADR-0010)."""

from typing import Any

import numpy as np
import pytest

from ketjet import operations as ops
from ketjet.backends import Backend, NativeBackend, get_backend
from ketjet.circuit import Circuit
from ketjet.compiler import fuse, pipeline
from ketjet.fusion import (
    BLOCK_COST,
    MAX_FUSION,
    Block,
    GateShape,
    flatten,
    fuse_operations,
    fuse_slots,
    gate_shape,
    group,
)
from ketjet.gradients import grad, jacobian, vjp
from ketjet.observables import X, Z
from ketjet.operations import Operation, Parameter
from tests.random_circuits import random_circuit, symbolize
from tests.tolerances import assert_close

DTYPES = [np.complex128, np.complex64]
SIZES = [1, 2, 3, 4]
N_WIRES = 5


def _random(seed: int, depth: int = 40) -> Circuit:
    rng = np.random.default_rng(seed)
    return Circuit(N_WIRES, random_circuit(N_WIRES, depth, rng))


def _symbolic(seed: int, depth: int = 25) -> tuple[Circuit, dict[str, float]]:
    rng = np.random.default_rng(seed)
    symbolic, values, _ = symbolize(random_circuit(N_WIRES, depth, rng), rng)
    return Circuit(N_WIRES, symbolic), values


def _embedded(op: Operation, n: int) -> np.ndarray:
    """The full ``2**n`` matrix of an operation, column by column on the oracle."""
    from ketjet.kernels import apply_matrix  # noqa: PLC0415

    columns = [apply_matrix(e, op.matrix(), op.all_wires) for e in np.eye(1 << n, dtype=complex)]
    return np.stack(columns, axis=1)


def _dense(*wires: tuple[int, ...]) -> tuple[GateShape, ...]:
    """Dense gates on these wires: at up to two wires, merging them always pays."""
    return tuple(GateShape(w, "dense", BLOCK_COST.get((len(w), "dense"), np.inf)) for w in wires)


def _shapes(gates: list[Operation]) -> tuple[GateShape, ...]:
    return tuple(gate_shape(op.spec, op.wires, op.controls) for op in gates)


class TestGroup:
    def test_a_run_on_one_wire_is_one_group(self) -> None:
        assert group(_dense((0,), (0,), (0,)), 1) == ((0, 1, 2),)

    def test_single_wire_gates_join_their_two_wire_neighbour(self) -> None:
        assert group(_dense((0,), (1,), (0, 1), (1,)), 2) == ((0, 1, 2, 3),)

    def test_a_group_that_does_not_fit_closes_and_the_rest_still_joins(self) -> None:
        # Gate 3 on (1, 2) can't join the block on (0, 1), but takes gate 1 on wire 2 along.
        assert group(_dense((0, 1), (2,), (0,), (1, 2)), 2) == ((0, 2), (1, 3))

    def test_a_gate_wider_than_k_is_a_barrier_on_its_wires_only(self) -> None:
        wires = ((0,), (3,), (0, 1, 2), (0,), (3,))
        assert group(_dense(*wires), 2) == ((0,), (2,), (1, 4), (3,))

    def test_no_gates_no_groups(self) -> None:
        assert group((), 2) == ()

    @pytest.mark.parametrize("k", SIZES)
    @pytest.mark.parametrize("seed", range(20))
    def test_groups_partition_the_circuit_and_never_swap_gates_on_a_wire(
        self, seed: int, k: int
    ) -> None:
        gates = list(_random(seed).operations)
        wires = [op.all_wires for op in gates]
        groups = group(_shapes(gates), k)
        order = [i for g in groups for i in g]
        assert sorted(order) == list(range(len(wires)))
        for w in range(N_WIRES):
            on_wire = [i for i in order if w in wires[i]]
            assert on_wire == sorted(on_wire)
        for g in groups:
            assert len(g) == 1 or len({w for i in g for w in wires[i]}) <= k

    def test_grouping_is_cached_whatever_the_parameter_values(self) -> None:
        group.cache_clear()
        for angle in (0.1, 0.2, 0.3):
            fuse_operations(Circuit(2).rx(angle, 0).cnot(0, 1).ry(angle, 1).operations, 2)
        assert (group.cache_info().misses, group.cache_info().hits) == (1, 2)


class TestCostRule:
    """Which gates are worth merging (QS-804, ADR-0010 D4)."""

    @pytest.mark.parametrize(
        ("gates", "groups"),
        [
            # A quarter-state gate is cheaper alone than inside a wider block.
            ([ops.H(0), ops.CZ(0, 1)], ((0,), (1,))),
            ([ops.RZ(0.1, 0), ops.CZ(0, 1)], ((0,), (1,))),
            # Another cheap gate on the same wires doesn't pay for a full pass either.
            ([ops.CZ(0, 1), ops.CZ(0, 1)], ((0,), (1,))),
            # It joins a block that covers its wires already: that costs nothing.
            ([ops.H(0), ops.CNOT(0, 1), ops.CZ(0, 1)], ((0, 1, 2),)),
            # A CNOT is dear enough for a dense or diagonal neighbour to be worth taking in.
            ([ops.H(0), ops.CNOT(0, 1)], ((0, 1),)),
            ([ops.CNOT(0, 1), ops.CNOT(1, 0)], ((0, 1),)),
            # Two single-wire gates and a CZ between them pay for one dense pass together.
            ([ops.H(0), ops.H(1), ops.CZ(0, 1)], ((0, 1, 2),)),
            # Runs on one wire always merge, whatever their kind.
            ([ops.T(0), ops.H(0), ops.RZ(0.1, 0)], ((0, 1, 2),)),
        ],
    )
    def test_gates_merge_only_where_it_pays(
        self, gates: list[Operation], groups: tuple[tuple[int, ...], ...]
    ) -> None:
        assert group(_shapes(gates), 2) == groups

    def test_a_cz_ladder_keeps_its_fast_kernel(self) -> None:
        ladder: list[Operation] = [ops.CZ(w, w + 1) for w in range(N_WIRES - 1)]
        assert fuse_operations(ladder, 2) == ladder

    def test_the_qft_keeps_its_controlled_phases(self) -> None:
        gates = [
            op
            for w in range(N_WIRES)
            for op in (
                ops.H(w),
                *(ops.ctrl(ops.PhaseShift(0.3, w), [c]) for c in range(w + 1, N_WIRES)),
            )
        ]
        phases = [op for op in gates if op.controls]
        alone = [op for op in fuse_operations(gates, 2) if op.controls]
        assert sorted(map(repr, alone)) == sorted(map(repr, phases))

    def test_layers_of_rz_stay_diagonal(self) -> None:
        layers = [ops.RZ(0.1, w) for _ in range(3) for w in range(N_WIRES)]
        fused = fuse_operations(layers, 2)
        assert len(fused) == N_WIRES
        assert all(op.is_diagonal for op in fused)

    def test_wider_blocks_group_freely(self) -> None:
        assert group(_shapes([ops.H(0), ops.CZ(0, 1), ops.CZ(1, 2)]), 3) == ((0, 1, 2),)

    @pytest.mark.parametrize("seed", range(20))
    def test_the_estimate_never_gets_worse(self, seed: int) -> None:
        gates = [op for op in _random(seed).operations if len(op.all_wires) <= 2]
        fused = fuse_operations(gates, 2)
        cost = sum(
            BLOCK_COST[len(op.wires), op.kind]
            if isinstance(op, Block)
            else gate_shape(op.spec, op.wires, op.controls).cost
            for op in fused
        )
        assert cost <= sum(shape.cost for shape in _shapes(gates)) + 1e-9


class TestBlock:
    def test_wires_params_and_gates(self) -> None:
        theta = Parameter("theta")
        block = Block([ops.RX(theta, 3), ops.CRZ(0.5, 1, 3), ops.Rot(1.0, 2.0, 3.0, 1)])
        assert block.wires == block.all_wires == (1, 3)
        assert block.params == (theta, 0.5, 1.0, 2.0, 3.0)
        assert block.is_parametrized_symbolically

    @pytest.mark.parametrize(
        ("gates", "kind"),
        [
            ([ops.S(0), ops.RZ(0.1, 1), ops.CZ(0, 1)], "diagonal"),
            ([ops.S(0), ops.CNOT(0, 1)], "permutation"),
            ([ops.X(0), ops.SWAP(0, 1)], "permutation"),
            ([ops.S(0), ops.H(0)], "dense"),
            ([ops.H(0), ops.H(0)], "dense"),  # the identity, but never judged from the numbers
        ],
    )
    def test_kind_comes_from_the_gates(self, gates: list[Operation], kind: str) -> None:
        block = Block(gates)
        assert block.kind == kind
        assert (block.is_diagonal, block.is_permutation) == (kind == "diagonal", kind != "dense")

    @pytest.mark.parametrize("seed", range(10))
    def test_the_matrix_is_the_product_of_its_gates(self, seed: int) -> None:
        gates = random_circuit(3, 8, np.random.default_rng(seed))
        expected = np.eye(8, dtype=complex)
        for gate in gates:
            expected = _embedded(gate, 3) @ expected
        assert_close(_embedded(Block(gates), 3), expected, np.complex128)

    @pytest.mark.parametrize("seed", range(5))
    def test_the_derivative_matches_finite_differences(self, seed: int) -> None:
        block = Block(random_circuit(3, 8, np.random.default_rng(seed)))
        h = 1e-6
        for j in range(len(block.params)):
            up, down = (
                block.with_params([p + s * (i == j) for i, p in enumerate(block.params)])  # type: ignore[operator]
                for s in (h, -h)
            )
            numeric = (up.matrix() - down.matrix()) / (2 * h)
            np.testing.assert_allclose(block.derivative_matrix(j), numeric, atol=1e-8)

    def test_inverse_control_and_bind_act_gate_by_gate(self) -> None:
        block = Block([ops.RX(0.3, 0), ops.CNOT(0, 1), ops.T(1)])
        assert_close(block.inverse().matrix() @ block.matrix(), np.eye(4), np.complex128)
        controlled = np.eye(8, dtype=complex)
        controlled[4:, 4:] = block.matrix()
        moved = Block([ops.RX(0.3, 1), ops.CNOT(1, 2), ops.T(2)])
        assert_close(ops.ctrl(moved, [0]).matrix(), controlled, np.complex128)
        theta = Parameter("theta")
        assert Block([ops.RX(theta, 0)]).bind({"theta": 0.5}) == Block([ops.RX(0.5, 0)])

    def test_nested_blocks_open_up(self) -> None:
        inner = Block([ops.H(0), ops.X(0)])
        assert Block([inner, ops.Z(0)]).operations == (ops.H(0), ops.X(0), ops.Z(0))

    def test_errors(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            Block([])
        with pytest.raises(TypeError, match="Expected an Operation, got int"):
            Block([1])  # type: ignore[list-item]
        block = Block([ops.RX(0.1, 0)])
        for j in (-1, 1):
            with pytest.raises(ValueError, match="no parameter"):
                block.derivative_matrix(j)
        with pytest.raises(ValueError, match=r"takes 1 parameter\(s\), got 2"):
            block.with_params([1.0, 2.0])
        with pytest.raises(TypeError, match="no gate specification"):
            _ = block.spec
        with pytest.raises(ValueError, match="unbound"):
            Block([ops.RX(Parameter("a"), 0)]).matrix()

    def test_a_block_outside_the_state_raises(self, backend: Backend[Any]) -> None:
        with pytest.raises(ValueError, match="Block uses wire"):
            backend.apply_operation(backend.zero_state(1), Block([ops.H(0), ops.CNOT(0, 1)]))


class TestGradients:
    """The acceptance criterion of QS-805: gradients are the same with fusion on and off."""

    OBSERVABLES = (Z(0), X(1) @ Z(3))

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("k", [1, 2, 3])
    @pytest.mark.parametrize("method", ["adjoint", "parameter-shift"])
    def test_every_backend_and_method_matches_the_unfused_oracle(
        self, backend: Backend[Any], method: Any, k: int, dtype: Any
    ) -> None:
        for seed in range(3):
            circuit, values = _symbolic(seed)
            want = jacobian(circuit, self.OBSERVABLES, values)
            got = jacobian(
                circuit,
                self.OBSERVABLES,
                values,
                method=method,
                backend=backend,
                dtype=dtype,
                fusion=k,
            )
            assert_close(got, want, dtype)

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("k", SIZES)
    @pytest.mark.parametrize("seed", range(8))
    def test_the_native_adjoint_on_blocks(self, seed: int, k: int, dtype: Any) -> None:
        circuit, values = _symbolic(seed, depth=40)
        engine = NativeBackend(fusion=k)
        got = jacobian(circuit, self.OBSERVABLES, values, backend=engine, dtype=dtype)
        assert_close(got, jacobian(circuit, self.OBSERVABLES, values), dtype)

    def test_finite_differences_agree(self) -> None:
        circuit, values = _symbolic(3)
        got = grad(circuit, Z(0), values, method="finite-diff", fusion=2)
        np.testing.assert_allclose(got, grad(circuit, Z(0), values), atol=1e-6)

    def test_vjp_takes_it(self) -> None:
        circuit, values = _symbolic(4)
        v = [0.5, -2.0]
        got = vjp(circuit, self.OBSERVABLES, values, v, backend=NativeBackend(), fusion=2)
        np.testing.assert_allclose(got, vjp(circuit, self.OBSERVABLES, values, v), atol=1e-12)

    @pytest.mark.parametrize("seed", range(10))
    def test_shared_products_give_each_derivative(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        block = Block(random_circuit(3, 8, rng))
        every = range(len(block.params))
        shared = block.derivative_matrices(every)
        assert len(shared) == len(block.params)
        for j, d in zip(every, shared, strict=True):
            np.testing.assert_allclose(d, block.derivative_matrix(j), atol=1e-12)

    def test_slots_follow_their_gates_into_blocks(self) -> None:
        gates = [ops.RX(0.1, 0), ops.Rot(0.2, 0.3, 0.4, 2), ops.CNOT(0, 1), ops.RY(0.5, 1)]
        gates = [Block(gates[:1]), *gates[1:]]  # a block already there is opened up
        slots = [(3, 0), (1, 2), (0, 0)]
        fused, moved = fuse_slots(gates, slots, 2)
        assert [fused[i].params[j] for i, j in moved] == [0.5, 0.4, 0.1]

    def test_a_slot_that_does_not_exist_is_an_error(self) -> None:
        with pytest.raises(ValueError, match=r"Trainable slot \(0, 1\) doesn't exist"):
            NativeBackend(fusion=2).adjoint_jacobian(1, [ops.RX(0.1, 0)], [Z(0)], [(0, 1)])


class TestFusePass:
    @pytest.mark.parametrize("k", SIZES)
    @pytest.mark.parametrize("seed", range(5))
    def test_shape_of_the_fused_circuit(self, seed: int, k: int) -> None:
        circuit = _random(seed)
        before = circuit.operations
        fused = fuse(k)(circuit)
        assert circuit.operations == before
        assert len(fused) < len(circuit) or k == 1  # at 1, only runs on one wire merge
        for op in fused:
            assert not isinstance(op, Block) or (len(op.wires) <= k and len(op.operations) > 1)
        assert sorted(map(repr, flatten(fused))) == sorted(map(repr, circuit))

    def test_a_lone_gate_stays_that_gate(self) -> None:
        circuit = Circuit(3).h(0).toffoli(0, 1, 2).h(0)
        assert fuse(2)(circuit) == circuit

    def test_fusing_again_regroups_the_gates(self) -> None:
        circuit = _random(1)
        assert fuse(2)(fuse(2)(circuit)) == fuse(2)(circuit)
        assert len(fuse(4)(fuse(1)(circuit))) < len(fuse(1)(circuit))

    def test_it_prints_serializes_and_inverts(self) -> None:
        fused = fuse(2)(Circuit(3).rx(0.5, 0).cnot(0, 1).x(2))
        assert repr(fused) == "Circuit(3) [Block([RX(0.5, 0), CNOT(0, 1)]), X(2)]"
        assert Circuit.from_json(fused.to_json()) == fused
        both = Circuit(3, [*fused, *fused.inverse()])
        assert_close(both.state(), Circuit(3).state(), np.complex128)

    def test_symbols_survive_and_bind_later(self) -> None:
        circuit, values = _symbolic(3)
        fused = pipeline(fuse(2))(circuit)
        assert set(fused.parameters) == set(circuit.parameters)
        assert_close(fused.bind(values).state(), circuit.bind(values).state(), np.complex128)

    @pytest.mark.parametrize(("k", "error"), [(0, ValueError), (9, ValueError), (True, TypeError)])
    def test_the_size_is_checked(self, k: Any, error: type[Exception]) -> None:
        assert MAX_FUSION == 8
        with pytest.raises(error, match="fusion must be"):
            fuse(k)


class TestBackends:
    """The acceptance criterion: a fused circuit equals the original."""

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("k", SIZES)
    def test_fused_circuits_match_the_unfused_oracle(
        self, backend: Backend[Any], k: int, dtype: Any
    ) -> None:
        for seed in range(8):
            circuit = _random(seed)
            fused = fuse(k)(circuit).state(backend=backend, dtype=dtype)
            assert_close(fused, circuit.state(dtype=dtype), dtype)

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("k", SIZES)
    @pytest.mark.parametrize("name", ["native", "jax"])
    def test_a_fusing_backend_matches_the_unfused_oracle(
        self, name: str, k: int, dtype: Any
    ) -> None:
        if name == "jax":
            pytest.importorskip("jax")
        engine = get_backend(name, fusion=k)
        for seed in range(8):
            circuit = _random(seed)
            state = circuit.state(backend=engine, dtype=dtype)
            assert_close(state, circuit.state(dtype=dtype), dtype)

    def test_gradients_of_a_fused_circuit(self, backend: Backend[Any]) -> None:
        circuit, values = _symbolic(7)
        fused = fuse(2)(circuit)
        want = dict(zip(circuit.parameters, circuit.gradient(Z(0), values), strict=True))
        for method in ("adjoint", "parameter-shift"):
            got = fused.gradient(Z(0), values, method=method, backend=backend)
            expected = [want[p] for p in fused.parameters]
            np.testing.assert_allclose(got, expected, atol=1e-9)

    @pytest.mark.parametrize("name", ["native", "jax"])
    def test_a_fusing_backend_keeps_the_parameter_order(self, name: str) -> None:
        if name == "jax":
            pytest.importorskip("jax")
        for seed in range(5):
            circuit, values = _symbolic(seed)
            got = circuit.gradient(Z(0), values, backend=get_backend(name, fusion=2))
            np.testing.assert_allclose(got, circuit.gradient(Z(0), values), atol=1e-9)

    def test_blocks_reach_the_kernel_their_kind_allows(self) -> None:
        kernel = NativeBackend.kernel_for
        assert kernel(Block([ops.S(0), ops.CZ(0, 1)])) == "diagonal"
        assert kernel(Block([ops.X(0), ops.CNOT(0, 1)])) == "permutation"
        assert kernel(Block([ops.H(0), ops.CNOT(0, 1)])) == "dense"
        assert kernel(Block([ops.H(0), ops.Toffoli(0, 1, 2)])) == "numpy"

    def test_the_oracle_never_fuses(self) -> None:
        with pytest.raises(ValueError, match="doesn't fuse"):
            get_backend("numpy", fusion=2)


class TestJaxPrograms:
    @pytest.mark.parametrize("k", SIZES)
    def test_compiled_programs_take_the_original_slots(self, k: int) -> None:
        jb = pytest.importorskip("ketjet.backends.jax_backend")
        for seed in range(4):
            circuit = _random(seed)
            run = jb.compile_circuit(circuit, fusion=k)
            got = np.asarray(run(jb.parameter_values(circuit)))
            assert_close(got, circuit.state(), np.complex128)
            refused = jb.compile_circuit(fuse(2)(circuit), fusion=k)  # blocks open up again
            got = np.asarray(refused(jb.parameter_values(fuse(2)(circuit))))
            assert_close(got, circuit.state(), np.complex128)

    @pytest.mark.parametrize("diff_method", ["backprop", "adjoint"])
    def test_expval_fn(self, diff_method: Any) -> None:
        jax = pytest.importorskip("jax")
        jb = pytest.importorskip("ketjet.backends.jax_backend")
        circuit, values = _symbolic(2)
        x = np.array([values[p.name] for p in circuit.parameters])
        plain, fused = (
            jb.expval_fn(circuit, [Z(0), X(1)], diff_method=diff_method, fusion=k)
            for k in (None, 2)
        )
        np.testing.assert_allclose(fused(x), plain(x), atol=1e-10)
        jac = jax.jacrev(fused)(x)
        np.testing.assert_allclose(jac, jax.jacrev(plain)(x), atol=1e-10)

    def test_new_values_do_not_compile_again(self) -> None:
        jb = pytest.importorskip("ketjet.backends.jax_backend")
        jb.clear_compile_cache()
        jb._TRACES.clear()
        circuit = _random(11)
        n = len(jb.parameter_values(circuit))
        for seed in range(3):
            values = np.random.default_rng(seed).normal(size=n)
            jb.compile_circuit(circuit, fusion=2)(values).block_until_ready()
        assert list(jb._TRACES.values()) == [1]


class TestPennyLane:
    @pytest.mark.parametrize("name", ["native", "jax"])
    def test_the_device_fuses(self, name: str) -> None:
        qml = pytest.importorskip("pennylane")
        if name == "jax":
            pytest.importorskip("jax")

        def results(**options: Any) -> tuple[Any, Any]:
            dev = qml.device("ketjet.qubit", wires=3, **options)

            @qml.qnode(dev, diff_method="adjoint")  # type: ignore[untyped-decorator]
            def energy(x: Any) -> Any:
                qml.Hadamard(0)
                qml.RX(x[0], 1)
                qml.CNOT([0, 1])
                qml.RY(x[1], 2)
                qml.CRZ(x[2], [1, 2])
                qml.RX(x[1], 1)
                return qml.expval(qml.Z(1) @ qml.X(2))

            x = qml.numpy.array([0.3, -0.7, 1.1], requires_grad=True)
            return energy(x), qml.grad(energy)(x)

        want, got = results(), results(backend=name, fusion=2)
        np.testing.assert_allclose(got[0], want[0], atol=1e-10)
        np.testing.assert_allclose(got[1], want[1], atol=1e-10)

    def test_backprop_through_a_fused_program(self) -> None:
        qml = pytest.importorskip("pennylane")
        jax = pytest.importorskip("jax")

        def gradient(fusion: int | None) -> Any:
            dev = qml.device("ketjet.qubit", wires=2, backend="jax", fusion=fusion)

            @qml.qnode(dev, diff_method="backprop", interface="jax")  # type: ignore[untyped-decorator]
            def energy(x: Any) -> Any:
                qml.RY(x[0], 1)
                qml.RX(x[1], 0)
                qml.CNOT([0, 1])
                return qml.expval(qml.Z(1))

            return jax.grad(energy)(jax.numpy.array([0.3, 0.8]))

        np.testing.assert_allclose(gradient(2), gradient(None), atol=1e-10)

    def test_fusion_needs_a_named_backend_that_fuses(self) -> None:
        qml = pytest.importorskip("pennylane")
        with pytest.raises(ValueError, match="doesn't fuse"):
            qml.device("ketjet.qubit", wires=1, fusion=2)
        with pytest.raises(ValueError, match="on the backend instance"):
            qml.device("ketjet.qubit", wires=1, backend=NativeBackend(), fusion=2)
