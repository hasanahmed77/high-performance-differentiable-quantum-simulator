# ketjet

**A high-performance differentiable quantum statevector simulator, usable as a PennyLane device.**

!!! warning "Alpha"
    The current release is **v0.3.0**: the NumPy reference simulator, a JAX backend and a native C++ backend,
    as a PennyLane device.
    The API can still change before v1.0.0. This site grows with every sprint.

## What it is

ketjet simulates quantum circuits by evolving a statevector of $2^n$ complex amplitudes. It is designed around
three goals, in order:

1. **Correct first.** Every backend is tested against a simple NumPy reference implementation and against
   PennyLane's `default.qubit`, on thousands of random circuits.
2. **Then fast.** JAX (`jit`, `vmap`, GPU), native C++ kernels with SIMD and OpenMP, CUDA kernels, and gate fusion.
3. **Then honest about its speed.** Reproducible benchmarks against existing simulators, including the cases where
   ketjet loses.

## Features and roadmap

| Area | Features | Release |
|---|---|---|
| Core | Circuit API, gate library, measurements, sampling | v0.1.0 |
| Gradients | Adjoint (O(1) memory), parameter-shift, backprop via JAX, native adjoint | v0.1.0 – v0.3.0 |
| PennyLane | `qml.device("ketjet.qubit", wires=n)` | v0.1.0 |
| JAX | `jit`, `vmap` batching, GPU | v0.2.0 |
| Native | C++ kernels, OpenMP, prebuilt wheels | v0.3.0 |
| | SIMD kernels | v0.4.0 |
| Optimization | Gate fusion with autotuning | v0.4.0 |
| GPU | CUDA backend | v0.5.0 |

## Project

- Source code: [GitHub](https://github.com/hasanahmed77/high-performance-differentiable-quantum-simulator)
- Roadmap and process: [`plan.md`](https://github.com/hasanahmed77/high-performance-differentiable-quantum-simulator/blob/main/plan.md)
- License: Apache-2.0
