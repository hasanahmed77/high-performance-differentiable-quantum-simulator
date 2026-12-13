"""Test-suite configuration."""

import importlib.util
from typing import Any

import numpy as np
import pytest

from ketjet.backends import Backend, NumPyBackend, get_backend
from ketjet.operations import Operation
from ketjet.statevector import StateVector

# PennyLane is an optional extra (ketjet[pennylane]) and part of the test group. Tests that need it
# use pytest.importorskip, so the suite still runs without it; the shared helper modules must not
# even be collected (pytest imports every module for --doctest-modules) when it's missing.
collect_ignore = (
    []
    if importlib.util.find_spec("pennylane")
    else ["pennylane_support.py", "regression/generate_golden.py"]
)
if not importlib.util.find_spec("jax"):
    collect_ignore += [
        "unit/test_jax_backend.py",
        "unit/test_compile_circuit.py",
        "unit/test_backprop.py",
    ]


class ConsumingBackend(NumPyBackend):
    """The NumPy backend, but it fills every state passed to it with NaN once it's used.

    A backend consumes the states it's given (ADR-0001 D4), and the native one updates them in
    place (ADR-0009 D3). Running the cross-backend tests on this backend shows that no caller
    reads a state after passing it in: if one did, its results would be NaN.
    """

    def apply_operation(self, state: StateVector, op: Operation) -> StateVector:
        """Apply ``op``, then poison the input state."""
        out = super().apply_operation(state, op)
        state[...] = np.nan
        return out


@pytest.fixture(params=["numpy", "native", "jax", "consumed"])
def backend(request: pytest.FixtureRequest) -> Backend[Any]:
    """Every backend in turn (ADR-0001 D4); the JAX one is skipped when JAX isn't installed.

    ``consumed`` is :class:`ConsumingBackend`, which checks that callers never reuse a state.
    """
    if request.param == "jax":
        pytest.importorskip("jax")
    if request.param == "consumed":
        return ConsumingBackend()
    return get_backend(request.param)


@pytest.fixture(params=["numpy", "native", "jax"])
def backend_name(request: pytest.FixtureRequest) -> str:
    """Every backend's name in turn, for APIs that take one (``KetjetQubit(backend=...)``)."""
    if request.param == "jax":
        pytest.importorskip("jax")
    return str(request.param)
