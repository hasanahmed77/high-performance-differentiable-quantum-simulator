"""Threads for the native kernels: configurable, and never changing a result (QS-704)."""

import os
import subprocess
import sys
from collections.abc import Iterator

import numpy as np
import pytest

import ketjet
from ketjet import threads
from ketjet.backends import NativeBackend
from tests.random_circuits import random_circuit


@pytest.fixture(autouse=True)
def _restore_thread_count() -> Iterator[None]:
    before = ketjet.native_info()["num_threads"]
    yield
    ketjet.set_num_threads(before)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_every_thread_count_gives_bit_for_bit_the_same_state(dtype: type) -> None:
    # 16 wires is above the size kernels start threads at (2**14 amplitudes).
    ops = random_circuit(16, 60, np.random.default_rng(704))
    backend = NativeBackend()
    states = []
    for count in range(1, 7):
        ketjet.set_num_threads(count)
        states.append(backend.apply_operations(backend.zero_state(16, dtype), ops))
    for state in states[1:]:
        assert state.tobytes() == states[0].tobytes()


def test_set_num_threads_changes_the_count_when_openmp_is_built_in() -> None:
    ketjet.set_num_threads(3)
    info = ketjet.native_info()
    assert info["num_threads"] == (3 if info["openmp"] else 1)


@pytest.mark.parametrize("bad", [0, -2, 1.5, True, "4"])
def test_set_num_threads_rejects_anything_but_a_positive_whole_number(bad: object) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        ketjet.set_num_threads(bad)  # type: ignore[arg-type]


def test_native_info_reports_the_build() -> None:
    info = ketjet.native_info()
    assert info["cxx_standard"] >= 202002
    assert info["compiler"].split()[0] in {"GCC", "Clang", "MSVC"}
    assert isinstance(info["openmp"], bool)
    assert info["num_threads"] >= 1


def _import_with(value: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "KETJET_NUM_THREADS": value}
    code = "import ketjet; i = ketjet.native_info(); print(i['num_threads'] if i['openmp'] else 2)"
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )


def test_the_environment_variable_sets_the_count() -> None:
    result = _import_with("2")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "2"


@pytest.mark.parametrize("value", ["0", "two", "-1"])
def test_a_bad_environment_variable_is_an_error_at_import(value: str) -> None:
    result = _import_with(value)
    assert result.returncode != 0
    assert "KETJET_NUM_THREADS must be a whole number of at least 1" in result.stderr


@pytest.mark.parametrize(("value", "expected"), [("3", 3), ("", None), (" ", None)])
def test_reading_the_environment_sets_the_count_or_leaves_it(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: int | None
) -> None:
    ketjet.set_num_threads(2)
    monkeypatch.setenv("KETJET_NUM_THREADS", value)
    threads._from_environment()
    info = ketjet.native_info()
    if info["openmp"]:
        assert info["num_threads"] == (expected or 2)


def test_reading_an_unset_environment_leaves_the_count(monkeypatch: pytest.MonkeyPatch) -> None:
    ketjet.set_num_threads(2)
    monkeypatch.delenv("KETJET_NUM_THREADS", raising=False)
    threads._from_environment()
    assert ketjet.native_info()["num_threads"] == (2 if ketjet.native_info()["openmp"] else 1)


@pytest.mark.parametrize("value", ["0", "two"])
def test_reading_a_bad_environment_value_is_an_error(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("KETJET_NUM_THREADS", value)
    with pytest.raises(ValueError, match="KETJET_NUM_THREADS must be a whole number"):
        threads._from_environment()
