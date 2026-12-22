"""Compiler passes over circuits (ADR-0010 D1).

A pass is a pure function from a :class:`~ketjet.circuit.Circuit` to a new circuit on the same
wires. It never changes its input, so a pass can be tested on its own and passes can be chained
in any order. :func:`pipeline` chains them and checks each one keeps its side of the contract.

Examples
--------
>>> from ketjet import Circuit
>>> from ketjet.compiler import drop_identities, pipeline
>>> circuit = Circuit(2).h(0).i(1).cnot(0, 1)
>>> pipeline(drop_identities)(circuit)
Circuit(2) [H(0), CNOT(0, 1)]
>>> circuit  # unchanged
Circuit(2) [H(0), I(1), CNOT(0, 1)]
"""

from collections.abc import Callable

from ketjet.circuit import Circuit
from ketjet.fusion import check_fusion, fuse_operations

__all__ = ["Pass", "drop_identities", "fuse", "pipeline"]

type Pass = Callable[[Circuit], Circuit]
"""A compiler pass: a pure function from a circuit to a new circuit on the same wires."""


def _name(p: Pass) -> str:
    return getattr(p, "__name__", repr(p))


def pipeline(*passes: Pass) -> Pass:
    """Chain passes into one pass that runs them in the order given.

    Each pass receives its own copy of the circuit, so a pass that mutates its input by mistake
    can't change the caller's circuit or an earlier pass's output.

    Parameters
    ----------
    *passes
        The passes to run, first to last. With none, the pipeline returns a copy.

    Returns
    -------
    Pass
        A pass that runs them in order.

    Raises
    ------
    TypeError
        If a pass isn't callable (when the pipeline is built), or if the pipeline is given
        something other than a :class:`~ketjet.circuit.Circuit`, or a pass returns one (when it
        runs).
    ValueError
        If a pass returns a circuit on a different number of wires.

    Examples
    --------
    >>> from ketjet import Circuit
    >>> pipeline()(Circuit(1).x(0))
    Circuit(1) [X(0)]
    """
    for p in passes:
        if not callable(p):
            raise TypeError(f"A pass must be callable, got {type(p).__name__}.")

    def run(circuit: Circuit) -> Circuit:
        if not isinstance(circuit, Circuit):
            raise TypeError(f"Expected a Circuit, got {type(circuit).__name__}.")
        out = circuit.copy()
        for p in passes:
            result = p(out.copy())
            if not isinstance(result, Circuit):
                raise TypeError(f"Pass {_name(p)} returned {type(result).__name__}, not a Circuit.")
            if result.n_wires != out.n_wires:
                raise ValueError(
                    f"Pass {_name(p)} changed the number of wires from {out.n_wires} to "
                    f"{result.n_wires}."
                )
            out = result
        return out

    run.__name__ = "pipeline(" + ", ".join(_name(p) for p in passes) + ")"
    return run


def drop_identities(circuit: Circuit) -> Circuit:
    """Remove identity gates, including controlled ones, which never change the state.

    Examples
    --------
    >>> from ketjet import Circuit
    >>> drop_identities(Circuit(2).i(0).x(1).i(1))
    Circuit(2) [X(1)]
    """
    return Circuit(circuit.n_wires, (op for op in circuit.operations if op.gate != "I"))


def fuse(k: int = 2) -> Pass:
    """Return the pass that groups neighbouring gates into blocks of at most ``k`` wires.

    A block is applied in one pass over the state instead of one per gate (see
    :mod:`ketjet.fusion`). The state is the same up to rounding. The fused circuit has the same
    parameters, but :attr:`Circuit.parameters <ketjet.circuit.Circuit.parameters>` may list them
    in another order. To fuse without changing the circuit, set ``fusion=k`` on a backend instead.

    Raises
    ------
    TypeError, ValueError
        If ``k`` isn't an int between 1 and :data:`ketjet.fusion.MAX_FUSION`.

    Examples
    --------
    >>> from ketjet import Circuit
    >>> fuse(2)(Circuit(3).h(0).cnot(0, 1).x(2))
    Circuit(3) [Block([H(0), CNOT(0, 1)]), X(2)]
    """
    size = check_fusion(k)

    def fuse_pass(circuit: Circuit) -> Circuit:
        return Circuit(circuit.n_wires, fuse_operations(circuit.operations, size))

    fuse_pass.__name__ = f"fuse({size})"
    return fuse_pass
