"""Check an installed ketjet wheel: its compiled core, its threads and its answers (QS-709).

Run it with the Python the wheel is installed in, from outside the repository so that the
installed package is imported, not ``src/``::

    python environment/check_wheel.py

cibuildwheel runs it on every wheel it builds (``[tool.cibuildwheel]`` in pyproject.toml), and the
release runs it again on the wheel installed from TestPyPI. It needs only ketjet and NumPy, and it
exits non-zero if a check fails:

1. ``ketjet._native`` imports from the installed package, not a source checkout;
2. OpenMP is compiled in and the thread count can be changed (unless ``--allow-no-openmp``);
3. a 12-qubit random circuit and its adjoint gradient on the native backend match the NumPy
   backend, on 1 thread and on 2.
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def main(argv: list[str] | None = None) -> int:
    """Run the checks and print a short report; return 0 if they all pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-no-openmp", action="store_true", help="accept a single-threaded build"
    )
    args = parser.parse_args(argv)

    import ketjet  # noqa: PLC0415 - imported here so a failure is reported, not a traceback
    from ketjet import _native  # noqa: PLC0415
    from ketjet.adjoint import adjoint_jacobian  # noqa: PLC0415
    from ketjet.backends import NativeBackend, NumPyBackend  # noqa: PLC0415
    from ketjet.observables import Z  # noqa: PLC0415
    from ketjet.operations import CNOT, CRZ, RX, RY  # noqa: PLC0415

    failures = []
    module = Path(_native.__file__)
    info = ketjet.native_info()
    print(f"ketjet {ketjet.__version__} on Python {sys.version.split()[0]}")
    print(f"compiled core: {module.name}, {info['compiler']}, C++ {info['cxx_standard']}")
    print(f"OpenMP: {info['openmp']}, {info['num_threads']} thread(s), SIMD: {info['simd']}")
    if "site-packages" not in module.parts:
        failures.append(f"ketjet._native was imported from {module.parent}, not site-packages")
    if not info["openmp"] and not args.allow_no_openmp:
        failures.append("the wheel was built without OpenMP")

    rng = np.random.default_rng(709)
    n = 12
    circuit = []
    for layer in range(3):
        circuit += [RY(float(rng.uniform(-3, 3)), w) for w in range(n)]
        circuit += [CNOT(w, (w + 1 + layer) % n) for w in range(n)]
        circuit += [CRZ(float(rng.uniform(-3, 3)), w, (w + 3) % n) for w in range(0, n, 2)]
        circuit += [RX(float(rng.uniform(-3, 3)), w) for w in range(1, n, 3)]
    trainable = [(i, 0) for i, op in enumerate(circuit) if op.params]
    expected_state = NumPyBackend().apply_operations(NumPyBackend().zero_state(n), circuit)
    expected_grad = adjoint_jacobian(n, circuit, [Z(0)], trainable)
    for threads in (1, 2):
        ketjet.set_num_threads(threads)
        if info["openmp"] and ketjet.native_info()["num_threads"] != threads:
            failures.append(f"set_num_threads({threads}) didn't change the thread count")
        backend = NativeBackend()
        state = backend.apply_operations(backend.zero_state(n), circuit)
        grad = backend.adjoint_jacobian(n, circuit, [Z(0)], trainable)
        state_error = float(np.max(np.abs(state - expected_state)))
        grad_error = float(np.max(np.abs(grad - expected_grad)))
        print(f"{threads} thread(s): state error {state_error:.1e}, gradient {grad_error:.1e}")
        if state_error > 1e-10 or grad_error > 1e-10:
            failures.append(f"the native backend disagrees with NumPy on {threads} thread(s)")

    for failure in failures:
        print(f"FAILED: {failure}")
    print("all checks passed" if not failures else f"{len(failures)} check(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
