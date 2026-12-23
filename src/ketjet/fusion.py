"""Gate fusion: neighbouring gates grouped into blocks of a few wires (ADR-0010, QS-803).

A :class:`Block` is an :class:`~ketjet.operations.Operation` that stands for a run of gates and
keeps them, parameters and all. Its matrix is multiplied out from the current parameter values each
time it's applied, so a trainable circuit fuses as well as a fixed one, and one pass over the state
replaces one pass per gate.

Which gates go together depends only on their wires and on what kind of gates they are, never on
parameter values. The grouping is cached, so a training loop groups its gates once.

Blocks of up to two wires only form where one pass is estimated to be cheaper than the passes it
replaces, from measured costs: a CZ touches a quarter of the state, so it's better left alone than
turned into half of a dense two-wire pass (ADR-0010 D4, QS-804).

Fusion regroups gates that act on different wires, so the blocks may hold the gates, and their
parameters, in another order than the circuit. The order on each wire never changes.
"""

import functools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, NamedTuple

import numpy as np
import numpy.typing as npt

from ketjet.gates import GateSpec, Matrix
from ketjet.operations import GateKey, Operation, ParamLike
from ketjet.statevector import DTypeLike, as_complex_dtype

__all__ = [
    "MAX_FUSION",
    "Block",
    "BlockKey",
    "GateShape",
    "check_fusion",
    "flatten",
    "fuse_operations",
    "fuse_slots",
    "gate_shape",
    "group",
]

BLOCK: Final = "Block"
"""The gate name of a :class:`Block`."""

MAX_FUSION: Final = 8
"""The largest block, in wires: a block's matrix has ``4**k`` entries."""

GROUPING_CACHE_SIZE: Final = 128

Kind = Literal["diagonal", "permutation", "dense"]
"""What a block's matrix looks like, known from its gates without looking at the numbers."""

BLOCK_COST: Final[Mapping[tuple[int, Kind], float]] = {
    (1, "diagonal"): 0.35,
    (1, "permutation"): 0.42,
    (1, "dense"): 0.52,
    (2, "diagonal"): 0.89,
    (2, "permutation"): 0.89,
    (2, "dense"): 1.00,
}
"""Cost of one pass over the state by ``(wires, kind)``, relative to a dense two-wire pass.

Measured on the native backend at 20 qubits on one thread (ADR-0010 D4)."""

PHASE_COST: Final[Mapping[int, float]] = {1: 0.27, 2: 0.18}
"""Cost of a gate that only rescales the amplitudes where every one of its wires is 1."""

CONTROLLED_COST: Final[Mapping[Kind, float]] = {
    "diagonal": 0.89,
    "permutation": 0.60,
    "dense": 0.36,
}
"""Cost of a gate with one target and one control, which leaves half of the state alone."""

COSTED_WIRES: Final = 2
"""The largest ``k`` the costs cover. Wider blocks have none measured, so they group freely."""

_PHASE_GATES: Final = frozenset({"I", "Z", "S", "Sdg", "T", "Tdg", "PhaseShift"})


@dataclass(frozen=True, slots=True)
class BlockKey:
    """A block without its parameter values or its place in the circuit.

    Attributes
    ----------
    gates
        ``(gate key, targets, controls, control values)`` of every gate, in order, with wires
        counted from the block's first wire.
    n_wires
        Number of wires of the block.
    kind
        Structure of the block's matrix.
    """

    gates: tuple[tuple[GateKey, tuple[int, ...], tuple[int, ...], tuple[bool, ...]], ...]
    n_wires: int
    kind: Kind


def _apply_to_rows(
    acc: npt.NDArray[np.complex128], matrix: npt.NDArray[Any], axes: Sequence[int]
) -> npt.NDArray[np.complex128]:
    """Multiply ``acc``, a ``2**n``-row matrix, by a gate on the row qubits ``axes``."""
    j, first = len(axes), min(axes)
    size = acc.shape[0]
    if max(axes) - first == j - 1:  # neighbouring qubits: one matmul, several times faster
        if any(a != first + i for i, a in enumerate(axes)):
            order = [axes.index(first + i) for i in range(j)]
            tensor = matrix.reshape((2,) * (2 * j))
            matrix = tensor.transpose(order + [j + i for i in order]).reshape(1 << j, 1 << j)
        return (matrix @ acc.reshape(1 << first, 1 << j, -1)).reshape(size, size)
    rows = acc.reshape((2,) * (size.bit_length() - 1) + (size,))
    out = np.tensordot(matrix.reshape((2,) * (2 * j)), rows, axes=(range(j, 2 * j), axes))
    return np.moveaxis(out, range(j), axes).reshape(size, size)


def kind_of(flags: Iterable[tuple[bool, bool]]) -> Kind:
    """Return a block's kind from its gates' ``(is diagonal, is permutation)`` flags (D4)."""
    pairs = list(flags)
    if all(diagonal for diagonal, _ in pairs):
        return "diagonal"
    if all(diagonal or permutation for diagonal, permutation in pairs):
        return "permutation"
    return "dense"


@dataclass(frozen=True, slots=True, init=False, repr=False)
class Block(Operation):
    """A run of gates applied as one operation (ADR-0010 D2).

    Its wires are the union of the gates' wires and controls, in ascending order, and its
    parameters are the gates' parameters, in order. Blocks inside ``operations`` are opened up, so
    a block only ever holds plain gates.

    Parameters
    ----------
    operations
        The gates it replaces, in circuit order; at least one.

    Raises
    ------
    ValueError
        If ``operations`` is empty.
    TypeError
        If one of them isn't an :class:`~ketjet.operations.Operation`.

    Examples
    --------
    >>> from ketjet.operations import CNOT, H, S
    >>> block = Block([H(0), CNOT(0, 1)])
    >>> block.wires, block.kind, Block([S(0), S(3)]).kind
    ((0, 1), 'dense', 'diagonal')
    >>> block.matrix().real.round(3)[:, 0].tolist()
    [0.707, 0.0, 0.0, 0.707]
    """

    operations: tuple[Operation, ...] = field(default=())
    kind: Kind = field(default="dense")

    def __init__(self, operations: Iterable[Operation]) -> None:
        given = tuple(operations)
        for op in given:
            if not isinstance(op, Operation):
                raise TypeError(f"Expected an Operation, got {type(op).__name__}.")
        gates = tuple(flatten(given))
        if not gates:
            raise ValueError("A block needs at least one operation.")
        fields = {
            "gate": BLOCK,
            "wires": tuple(sorted({w for op in gates for w in op.all_wires})),
            "params": tuple(p for op in gates for p in op.params),
            "controls": (),
            "control_values": (),
            "unitary": None,
            "operations": gates,
            "kind": kind_of((op.is_diagonal, op.is_permutation) for op in gates),
        }
        for name, value in fields.items():
            object.__setattr__(self, name, value)

    def __repr__(self) -> str:
        """Show the gates; everything else follows from them."""
        return f"Block({list(self.operations)!r})"

    @property
    def spec(self) -> GateSpec:
        """Not available: a block isn't one gate.

        Raises
        ------
        TypeError
            Always. Ask the gates in :attr:`operations` instead.
        """
        raise TypeError("A Block has no gate specification; its operations do.")

    @property
    def gate_key(self) -> BlockKey:  # type: ignore[override]
        """The block without its parameter values or its place in the circuit."""
        at = {w: i for i, w in enumerate(self.wires)}
        gates = tuple(
            (
                op.gate_key,
                tuple(at[w] for w in op.wires),
                tuple(at[w] for w in op.controls),
                op.control_values,
            )
            for op in self.operations
        )
        return BlockKey(gates, len(self.wires), self.kind)

    @property
    def is_diagonal(self) -> bool:
        """``True`` if every gate is diagonal."""
        return self.kind == "diagonal"

    @property
    def is_permutation(self) -> bool:
        """``True`` if no gate mixes amplitudes: each one only moves or rescales them."""
        return self.kind != "dense"

    def _slot(self, param_index: int) -> tuple[int, int]:
        """Return ``(gate index, parameter index in that gate)`` of a block parameter."""
        j = param_index
        if j >= 0:
            for i, op in enumerate(self.operations):
                if j < len(op.params):
                    return i, j
                j -= len(op.params)
        raise ValueError(f"{BLOCK} has no parameter {param_index}.")

    def _product(self, matrices: Iterable[Matrix], dtype: DTypeLike) -> Matrix:
        """Multiply one matrix per gate, each on its gate's wires, into one on the block's."""
        at = {w: i for i, w in enumerate(self.wires)}
        size = 1 << len(self.wires)
        acc = np.eye(size, dtype=np.complex128)
        for op, matrix in zip(self.operations, matrices, strict=True):
            acc = _apply_to_rows(acc, matrix, [at[w] for w in op.all_wires])
        return acc.astype(as_complex_dtype(dtype), copy=False)

    def base_matrix(self, dtype: DTypeLike = np.complex128) -> Matrix:
        """Matrix of the block: a block has no controls of its own."""
        return self.matrix(dtype)

    def matrix(self, dtype: DTypeLike = np.complex128) -> Matrix:
        """Product of the gates' matrices on :attr:`wires`, multiplied in double precision."""
        return self._product((op.matrix() for op in self.operations), dtype)

    def derivative_matrix(self, param_index: int, dtype: DTypeLike = np.complex128) -> Matrix:
        """Return the derivative of :meth:`matrix` with respect to one of its parameters.

        By the product rule, it's the same product with that parameter's gate replaced by its
        derivative (ADR-0010 D5).
        """
        i, j = self._slot(param_index)
        return self._product(
            (
                op.derivative_matrix(j) if g == i else op.matrix()
                for g, op in enumerate(self.operations)
            ),
            dtype,
        )

    def derivative_matrices(self, param_indices: Sequence[int]) -> list[npt.NDArray[np.complex128]]:
        """Return :meth:`derivative_matrix` for several parameters, in double precision.

        The products of the gates before and after each one are shared, so the work grows with the
        number of gates plus the number of parameters, not with their product.
        """
        slots = [self._slot(j) for j in param_indices]
        at = {w: i for i, w in enumerate(self.wires)}
        axes = [[at[w] for w in op.all_wires] for op in self.operations]
        matrices = [op.matrix() for op in self.operations]
        eye = np.eye(1 << len(self.wires), dtype=np.complex128)
        before = [eye]
        for matrix, on in zip(matrices, axes, strict=True):
            before.append(_apply_to_rows(before[-1], matrix, on))
        after = [eye]  # after[g] is the product of the last g gates
        for matrix, on in zip(reversed(matrices), reversed(axes), strict=True):
            after.append(after[-1] @ _apply_to_rows(eye, matrix, on))
        return [
            after[len(matrices) - 1 - i]
            @ _apply_to_rows(before[i], self.operations[i].derivative_matrix(j), axes[i])
            for i, j in slots
        ]

    def frequencies(self, param_index: int) -> tuple[float, ...]:
        """Frequencies of one of the block's parameters: those of the gate it belongs to."""
        i, j = self._slot(param_index)
        return self.operations[i].frequencies(j)

    def with_params(self, params: Sequence[ParamLike]) -> "Block":
        """Return the same block with other parameters, shared out over its gates in order.

        Raises
        ------
        ValueError
            If the number of parameters is wrong.
        """
        if len(params) != len(self.params):
            raise ValueError(f"{BLOCK} takes {len(self.params)} parameter(s), got {len(params)}.")
        gates, k = [], 0
        for op in self.operations:
            gates.append(op.with_params(params[k : k + len(op.params)]))
            k += len(op.params)
        return Block(gates)

    def bind(self, values: Mapping[str, float]) -> "Block":
        """Return a copy with symbolic parameters replaced by values, gate by gate."""
        return Block(op.bind(values) for op in self.operations)

    def inverse(self) -> "Block":
        """Return the block that undoes this one: the inverse gates in reverse order."""
        return Block(op.inverse() for op in reversed(self.operations))

    def controlled(self, controls: Sequence[int], control_values: Sequence[bool] = ()) -> "Block":
        """Return the block with control wires added to every gate, which controls the whole."""
        return Block(op.controlled(controls, control_values) for op in self.operations)


def flatten(operations: Iterable[Operation]) -> list[Operation]:
    """Replace every :class:`Block` by its gates, in order: the inverse of fusing.

    Examples
    --------
    >>> from ketjet.operations import H, X
    >>> flatten([Block([H(0), X(0)]), H(1)]) == [H(0), X(0), H(1)]
    True
    """
    gates: list[Operation] = []
    for op in operations:
        gates.extend(op.operations if isinstance(op, Block) else (op,))
    return gates


def check_fusion(fusion: int) -> int:
    """Return ``fusion`` if it's a valid largest block size.

    Raises
    ------
    TypeError
        If it isn't an int.
    ValueError
        If it isn't between 1 and :data:`MAX_FUSION`.
    """
    if isinstance(fusion, bool) or not isinstance(fusion, int | np.integer):
        raise TypeError(f"fusion must be an int, got {type(fusion).__name__}.")
    if not 1 <= fusion <= MAX_FUSION:
        raise ValueError(f"fusion must be between 1 and {MAX_FUSION} wires, got {fusion}.")
    return int(fusion)


class GateShape(NamedTuple):
    """What grouping needs to know about a gate: nothing here depends on its parameter values.

    Attributes
    ----------
    wires
        Every wire it acts on, controls included.
    kind
        Structure of its matrix.
    cost
        Cost of applying it on its own, relative to a dense two-wire pass.
    """

    wires: tuple[int, ...]
    kind: Kind
    cost: float


def gate_shape(spec: GateSpec, wires: Sequence[int], controls: Sequence[int] = ()) -> GateShape:
    """Describe a gate for :func:`group`.

    Examples
    --------
    >>> from ketjet.gates import get_gate
    >>> gate_shape(get_gate("Z"), [1], [0])
    GateShape(wires=(0, 1), kind='diagonal', cost=0.18)
    """
    every = (*controls, *wires)
    kind = kind_of([(spec.is_diagonal, spec.is_permutation)])
    n = len(every)
    if n > COSTED_WIRES:
        cost = float("inf")  # never compared: it's a barrier wherever costs are used
    elif spec.name in _PHASE_GATES:
        cost = PHASE_COST[n]
    elif controls:
        cost = CONTROLLED_COST[kind]
    else:
        cost = BLOCK_COST[n, kind]
    return GateShape(every, kind, cost)


@dataclass(slots=True, eq=False)
class _Open:
    """A group that can still grow."""

    wires: frozenset[int]
    members: list[int]
    kind: Kind
    cost: float


def _merged_kind(kinds: Iterable[Kind]) -> Kind:
    return kind_of((kind == "diagonal", kind == "permutation") for kind in kinds)


@functools.lru_cache(maxsize=GROUPING_CACHE_SIZE)
def group(gates: tuple[GateShape, ...], k: int) -> tuple[tuple[int, ...], ...]:
    """Group gates greedily into blocks of at most ``k`` wires (ADR-0010 D3, D4).

    The scan keeps at most one open group per wire. A gate joins the open groups on its wires that
    fit within ``k`` wires together with it, the ones adding the fewest wires first. The others
    close. A gate wider than ``k`` closes every group on its wires and stays alone.

    With ``k`` up to 2, a gate only joins if the merged pass costs no more than the passes it
    replaces. Otherwise the groups on its wires close and it starts its own.

    Parameters
    ----------
    gates
        The shape of every gate, in circuit order.
    k
        The largest group, in wires.

    Returns
    -------
    tuple of tuple of int
        The gate indices of each group, ascending. Running the groups in this order runs the
        circuit: two gates that share a wire are never swapped.

    Examples
    --------
    >>> from ketjet.gates import get_gate
    >>> h, x, z = get_gate("H"), get_gate("X"), get_gate("Z")
    >>> group((gate_shape(h, [0]), gate_shape(h, [1]), gate_shape(x, [1], [0])), 2)
    ((0, 1, 2),)

    A CZ touches a quarter of the state, so widening an H to take it in doesn't pay:

    >>> group((gate_shape(h, [0]), gate_shape(z, [1], [0])), 2)
    ((0,), (1,))
    """
    costed = k <= COSTED_WIRES
    done: list[tuple[int, ...]] = []
    open_on: dict[int, _Open] = {}
    for i, (gate_wires, gate_kind, gate_cost) in enumerate(gates):
        gate = frozenset(gate_wires)
        touching = list(dict.fromkeys(open_on[w] for w in gate_wires if w in open_on))
        touching.sort(key=lambda g: (len(g.wires - gate), g.members[0]))
        joined, joining = gate, list[_Open]()
        for g in touching:
            if len(joined | g.wires) <= k:
                joined |= g.wires
                joining.append(g)
        kind, cost = gate_kind, gate_cost
        if joining and costed:
            kind = _merged_kind([gate_kind, *(g.kind for g in joining)])
            cost = BLOCK_COST[len(joined), kind]
            if cost > gate_cost + sum(g.cost for g in joining):
                joined, joining, kind, cost = gate, [], gate_kind, gate_cost
        for g in touching:
            if g not in joining:
                done.append(tuple(g.members))
            for w in g.wires:
                del open_on[w]
        if len(gate) > k:
            done.append((i,))
            continue
        merged = _Open(joined, sorted([i, *(m for g in joining for m in g.members)]), kind, cost)
        for w in joined:
            open_on[w] = merged
    left = sorted(dict.fromkeys(open_on.values()), key=lambda g: g.members[0])
    return (*done, *(tuple(g.members) for g in left))


def fuse_operations(operations: Iterable[Operation], k: int) -> list[Operation]:
    """Fuse neighbouring gates into blocks of at most ``k`` wires, where :func:`group` says to.

    A group of one gate stays that gate. Blocks already present are opened up and grouped afresh.

    Examples
    --------
    >>> from ketjet.operations import CNOT, H, X
    >>> [len(getattr(op, "operations", (op,))) for op in
    ...  fuse_operations([H(0), H(1), CNOT(0, 1), X(2)], 2)]
    [3, 1]
    """
    gates = flatten(operations)
    return _build(gates, _groups(gates, k))


def _groups(gates: Sequence[Operation], k: int) -> tuple[tuple[int, ...], ...]:
    shapes = tuple(gate_shape(op.spec, op.wires, op.controls) for op in gates)
    return group(shapes, check_fusion(k))


def _build(gates: Sequence[Operation], groups: Iterable[tuple[int, ...]]) -> list[Operation]:
    return [gates[g[0]] if len(g) == 1 else Block(gates[i] for i in g) for g in groups]


def fuse_slots(
    operations: Sequence[Operation], slots: Iterable[tuple[int, int]], k: int
) -> tuple[list[Operation], list[tuple[int, int]]]:
    """Fuse operations and say where each parameter slot went.

    A slot is ``(operation index, parameter index)``. The slots come back in the order they were
    given, so a gradient taken on the fused operations keeps the original circuit's order.

    Examples
    --------
    >>> from ketjet.operations import CNOT, RX, RY
    >>> ops, slots = fuse_slots([RX(0.1, 0), CNOT(0, 1), RY(0.2, 1)], [(2, 0), (0, 0)], 2)
    >>> len(ops), slots
    (1, [(0, 1), (0, 0)])
    """
    gates = flatten(operations)
    groups = _groups(gates, k)
    place: dict[int, tuple[int, int]] = {}  # gate -> its operation and first parameter there
    for g, members in enumerate(groups):
        offset = 0
        for i in members:
            place[i] = (g, offset)
            offset += len(gates[i].params)
    starts, start = [], 0
    for op in operations:
        starts.append(start)
        start += len(op.operations) if isinstance(op, Block) else 1
    moved = []
    for i, j in slots:
        op = operations[i]
        inside, param = op._slot(j) if isinstance(op, Block) else (0, j)
        g, offset = place[starts[i] + inside]
        moved.append((g, offset + param))
    return _build(gates, groups), moved
