"""The compiled module is built and importable everywhere ketjet is installed (QS-702)."""

import re
import sys
from pathlib import Path

from ketjet import _native


def test_the_native_module_is_compiled_as_cxx20() -> None:
    assert _native.cxx_standard() >= 202002


def test_the_native_module_names_the_compiler_that_built_it() -> None:
    assert _native.compiler().split()[0] in {"GCC", "Clang", "MSVC"}


def test_the_native_module_uses_the_stable_abi() -> None:
    # One binary for Python 3.12 and later (ADR-0009 D2). Windows names it plain `.pyd`; from
    # Python 3.15 the stable ABI that also serves free-threaded builds is named `abi3t`.
    name = Path(_native.__file__).name
    if sys.platform == "win32":
        assert name.endswith(".pyd")
    else:
        assert re.search(r"\.abi3t?\.", name), name
