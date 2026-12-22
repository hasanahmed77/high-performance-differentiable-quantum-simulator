"""Gate fusion: neighbouring gates grouped into blocks of a few wires (ADR-0010, QS-803).

A :class:`Block` is an :class:`~ketjet.operations.Operation` that stands for a run of gates and
keeps them, parameters and all. Its matrix is multiplied out from the current parameter values each
time it's applied, so a trainable circuit fuses as well as a fixed one, and one pass over the state
replaces one pass per gate.

Which gates go together depends only on the wires they act on, never on parameter values. The
grouping is cached, so a training loop groups its gates once.

Fusion regroups gates that act on different wires, so the blocks may hold the gates, and their
parameters, in another order than the circuit. The order on each wire never changes.
"""

import functools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt

from ketjet.gates import GateSpec, Matrix
from ketjet.operations import GateKey, Operation, ParamLike
from ketjet.statevector import DTypeLike, as_complex_dtype

__all__ = ["MAX_FUSION", "Block", "BlockKey", "check_fusion", "flatten", "fuse_operations", "group"]

BLOCK: Final = "Block"
"""The gate name of a :class:`Block`."""

MAX_FUSION: Final = 8
"""The largest block, in wires: a block's matrix has ``4**k`` entries."""

GROUPING_CACHE_SIZE: Final = 128

Kind = Literal["diagonal", "permutation", "dense"]
"""What a block's matrix looks like, known from its gates without looking at the numbers."""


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
    """Multiply ``acc``, a matrix with one axis per row qubit, by a gate on ``axes``."""
    j = len(axes)
    out = np.tensordot(matrix.reshape((2,) * (2 * j)), acc, axes=(range(j, 2 * j), axes))
    return np.moveaxis(out, range(j), axes)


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
        acc = np.eye(size, dtype=np.complex128).reshape((2,) * len(self.wires) + (size,))
        for op, matrix in zip(self.operations, matrices, strict=True):
            acc = _apply_to_rows(acc, matrix, [at[w] for w in op.all_wires])
        return acc.reshape(size, size).astype(as_complex_dtype(dtype), copy=False)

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


@dataclass(slots=True, eq=False)
class _Open:
    """A group that can still grow."""

    wires: frozenset[int]
    members: list[int]


@functools.lru_cache(maxsize=GROUPING_CACHE_SIZE)
def group(wires: tuple[tuple[int, ...], ...], k: int) -> tuple[tuple[int, ...], ...]:
    """Group gates greedily into blocks of at most ``k`` wires (ADR-0010 D3).

    The scan keeps at most one open group per wire. A gate joins the open groups on its wires that
    fit within ``k`` wires together with it, the ones adding the fewest wires first. The others
    close. A gate wider than ``k`` closes every group on its wires and stays alone.

    Parameters
    ----------
    wires
        Every wire each gate acts on, controls included, in circuit order.
    k
        The largest group, in wires.

    Returns
    -------
    tuple of tuple of int
        The gate indices of each group, ascending. Running the groups in this order runs the
        circuit: two gates that share a wire are never swapped.

    Examples
    --------
    >>> group(((0,), (1,), (0, 1), (2,), (1, 2)), 2)
    ((0, 1, 2), (3, 4))
    >>> group(((0,), (1,), (0, 1), (2,), (1, 2)), 1)
    ((0,), (1,), (2,), (3,), (4,))
    """
    done: list[tuple[int, ...]] = []
    open_on: dict[int, _Open] = {}
    for i, gate_wires in enumerate(wires):
        gate = frozenset(gate_wires)
        touching = list(dict.fromkeys(open_on[w] for w in gate_wires if w in open_on))
        touching.sort(key=lambda g: (len(g.wires - gate), g.members[0]))
        joined, members = gate, [i]
        for g in touching:
            if len(joined | g.wires) <= k:
                joined |= g.wires
                members += g.members
            else:
                done.append(tuple(g.members))
            for w in g.wires:
                del open_on[w]
        if len(gate) > k:
            done.append((i,))
            continue
        merged = _Open(joined, sorted(members))
        for w in joined:
            open_on[w] = merged
    left = sorted(dict.fromkeys(open_on.values()), key=lambda g: g.members[0])
    return (*done, *(tuple(g.members) for g in left))


def fuse_operations(operations: Iterable[Operation], k: int) -> list[Operation]:
    """Fuse neighbouring gates into blocks of at most ``k`` wires.

    A group of one gate stays that gate. Blocks already present are opened up and grouped afresh.

    Examples
    --------
    >>> from ketjet.operations import CNOT, H, X
    >>> [len(getattr(op, "operations", (op,))) for op in
    ...  fuse_operations([H(0), H(1), CNOT(0, 1), X(2)], 2)]
    [3, 1]
    """
    gates = flatten(operations)
    groups = group(tuple(op.all_wires for op in gates), check_fusion(k))
    return [gates[g[0]] if len(g) == 1 else Block(gates[i] for i in g) for g in groups]
