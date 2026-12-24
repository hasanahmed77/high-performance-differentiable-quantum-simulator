"""Threads and SIMD for the native backend's kernels (ADR-0009 D4 and D5, QS-704, QS-705).

The count defaults to OpenMP's (one per core), or to the ``KETJET_NUM_THREADS`` environment
variable when it's set, read once when ketjet is imported. Results don't depend on it: every
thread writes its own amplitudes, so any count gives bit-for-bit the same state.

The kernels use the processor's SIMD instructions where it has them: AVX2 with FMA on x86-64, and
NEON on 64-bit ARM. Setting ``KETJET_SIMD=0`` before ketjet is imported turns them off. The results
agree within rounding, but not bit for bit.
"""

import os
from typing import TypedDict

from ketjet import _native

__all__ = ["NativeInfo", "native_info", "set_num_threads"]

ENV_VAR = "KETJET_NUM_THREADS"
SIMD_ENV_VAR = "KETJET_SIMD"


class NativeInfo(TypedDict):
    """What :func:`native_info` reports."""

    compiler: str
    cxx_standard: int
    openmp: bool
    num_threads: int
    simd: str


def set_num_threads(n: int) -> None:
    """Set how many threads the native backend's kernels use.

    Without OpenMP (Apple's compiler, unless Homebrew's ``libomp`` is installed) the kernels run
    on one thread whatever the count; :func:`native_info` says which.

    Raises
    ------
    ValueError
        If ``n`` is less than 1.

    Examples
    --------
    >>> import ketjet
    >>> before = ketjet.native_info()["num_threads"]
    >>> ketjet.set_num_threads(1)
    >>> ketjet.native_info()["num_threads"]
    1
    >>> ketjet.set_num_threads(before)
    """
    if type(n) is not int or n < 1:  # bool is an int, but not a thread count
        raise ValueError(f"The thread count must be a whole number of at least 1, not {n!r}.")
    _native.set_num_threads(n)


def native_info() -> NativeInfo:
    """Report how the native core was built, and the threads and SIMD instructions it uses.

    ``simd`` is ``"avx2"``, ``"neon"`` or ``"none"``.

    Examples
    --------
    >>> import ketjet
    >>> sorted(ketjet.native_info())
    ['compiler', 'cxx_standard', 'num_threads', 'openmp', 'simd']
    """
    return NativeInfo(
        compiler=_native.compiler(),
        cxx_standard=_native.cxx_standard(),
        openmp=_native.has_openmp(),
        num_threads=_native.get_num_threads() if _native.has_openmp() else 1,
        simd=_native.simd(),
    )


def _from_environment() -> None:
    value = os.environ.get(ENV_VAR)
    if value is None or value.strip() == "":
        return
    try:
        n = int(value)
    except ValueError:
        n = 0
    if n < 1:
        raise ValueError(f"{ENV_VAR} must be a whole number of at least 1, not {value!r}.")
    set_num_threads(n)


def _simd_from_environment() -> None:
    value = os.environ.get(SIMD_ENV_VAR, "").strip()
    if value not in {"", "0", "1"}:
        raise ValueError(f"{SIMD_ENV_VAR} must be 0 or 1, not {value!r}.")
    if value:
        _native.set_simd(value == "1")


_from_environment()
_simd_from_environment()
