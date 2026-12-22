"""Simulator backends behind one typed protocol (ADR-0001 D4)."""

from typing import Any

from ketjet.backends.base import Backend, StateT
from ketjet.backends.native_backend import NativeBackend
from ketjet.backends.numpy_backend import NumPyBackend

__all__ = ["Backend", "NativeBackend", "NumPyBackend", "StateT", "get_backend"]


def get_backend(name: str, *, fusion: int | None = None) -> Backend[Any]:
    """Return a new backend by name: ``"numpy"``, ``"native"`` or ``"jax"``.

    The JAX backend is imported only when asked for, so ``import ketjet`` never imports JAX
    (ADR-0006 D1). ``fusion`` groups gates into blocks of at most that many wires (ADR-0010); the
    NumPy backend is the reference the others are checked against, so it never fuses.

    Raises
    ------
    ValueError
        If ``name`` isn't a known backend, or ``fusion`` is given for the NumPy backend.
    ImportError
        If the JAX backend is requested and JAX isn't installed.

    Examples
    --------
    >>> get_backend("numpy").name
    'numpy'
    """
    if name == "numpy":
        if fusion is not None:
            raise ValueError("The NumPy backend doesn't fuse gates; use 'native' or 'jax'.")
        return NumPyBackend()
    if name == "native":
        return NativeBackend(fusion=fusion)
    if name == "jax":
        try:
            from ketjet.backends.jax_backend import JaxBackend  # noqa: PLC0415 - optional extra
        except ImportError as exc:
            raise ImportError(
                'The JAX backend needs JAX. Install it with: pip install "ketjet[jax]"'
            ) from exc
        return JaxBackend(fusion=fusion)
    raise ValueError(f"Unknown backend {name!r}. Available: jax, native, numpy.")
