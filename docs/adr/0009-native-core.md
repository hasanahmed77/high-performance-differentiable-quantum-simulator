# ADR-0009: A C++20 core, bound with nanobind and built by scikit-build-core, works in place on NumPy's memory

| | |
|---|---|
| **Status** | Accepted: approved by the PO on 2026-12-09 in #174. D5 amended in QS-709 (Windows' OpenMP runtime) |
| **Date** | 2026-12-01 |
| **Deciders** | Product Owner / Architect |
| **Related stories** | QS-701 (this ADR); QS-702 (build), QS-703 (kernels), QS-704 (threads), QS-708 (C++ tests); later QS-705 (SIMD), QS-706 (specialized kernels), QS-707 (native adjoint), QS-709 (wheels), and the CUDA backend (Sprints 12–13) |

## Context

Sprint 7 measured where ketjet stands on the CPU: faster than `default.qubit` everywhere, and 1.4 to 7.7 times
slower than the compiled simulators on most circuits at 20 qubits. Goal G3 asks for "within 1.5× of
`lightning.qubit`". The NumPy backend can't get there: every gate makes new arrays (`tensordot`, `moveaxis`,
`ascontiguousarray`), so a 20-qubit complex128 gate reads and writes 16 MB several times. JAX's XLA, on the CPU,
doesn't close the gap either. ketjet needs its own compiled kernels (epic E7, Sprints 8–9).

Before any C++ is written, we need to decide the language and how it's built, how Python calls it, who owns the
state's memory, how threads are used, what happens to operations the native code doesn't cover yet, and how the
C++ is tested. The forces:

- **The state is a NumPy array** (ADR-0001): flat, C-contiguous, complex64 or complex128, wire 0 the most
  significant bit. Backends have value-style signatures, but the caller treats the input as consumed, so a native
  backend may update the state in place and return the same buffer (ADR-0001 D4).
- **Python 3.12 to 3.15 on Linux, macOS and Windows** is the CI matrix. Sprint 9 ships prebuilt wheels (QS-709),
  and every extra wheel is another build to maintain.
- **Memory is the limit at large sizes.** A 30-qubit complex64 state is 8 GB; a copy costs a qubit.
- **The same build has to carry the CUDA backend** in Sprints 12–13.
- **macOS's compiler has no OpenMP,** and Windows' compiler (MSVC) supports only an old OpenMP version by default.
- **One developer, and limited CI minutes.** Tools that need little code and few downloads win.

## Options considered

### How Python calls C++

#### Option A: nanobind ✅
- **Pros:** small, fast bindings (about 10× smaller binaries and faster calls than pybind11, per its authors'
  benchmarks); `nb::ndarray` gives direct access to a NumPy buffer with its dtype, shape and contiguity checked;
  supports Python's **stable ABI** from 3.12, so one wheel per platform covers 3.12 and later; first-class CMake
  support.
- **Cons:** a smaller community than pybind11; needs C++17 or later (not a constraint here).

#### Option B: pybind11
- **Pros:** the most widely used; lots of examples; `lightning.qubit` uses it.
- **Cons:** larger and slower to compile; no stable-ABI wheels, so one wheel per Python version (4 per platform
  today, more each year).

#### Option C: Cython, or a plain C API through `ctypes`/`cffi`
- **Pros:** no C++ binding library.
- **Cons:** Cython is a third language for a C++ codebase, and `ctypes` passes raw pointers with no checking; both
  make dtype and contiguity checks our job.

#### Option D: Rust with PyO3
- **Pros:** memory safety; good tooling (maturin).
- **Cons:** the CUDA backend is C++ and CUDA, so the project would carry two systems languages.

### How it's built

#### Option A: scikit-build-core + CMake ✅
- **Pros:** the standard for CMake projects; editable installs that rebuild on import; fetches CMake and Ninja as
  Python packages when they're missing; CMake handles OpenMP, sanitizers and, later, CUDA; works with
  cibuildwheel (QS-709).
- **Cons:** replaces hatchling as the build backend, so the packaging configuration moves.

#### Option B: meson-python
- **Pros:** fast builds; used by NumPy and SciPy.
- **Cons:** CUDA support is weaker than CMake's, and nanobind's build support is CMake-first.

#### Option C: setuptools with a C extension
- **Pros:** no new tool.
- **Cons:** no good story for OpenMP across compilers, sanitizers or CUDA.

### Who owns the state's memory

#### Option A: Python owns it; C++ updates the NumPy buffer in place ✅
- **Pros:** zero copies in either direction; `to_numpy` returns the same array; every other part of ketjet (the
  NumPy measurements, the PennyLane device) works on the result unchanged; ADR-0001 D4 already allows it.
- **Cons:** any caller that reads a state after passing it to `apply_operation` sees the new values. ADR-0001 D4
  forbids that, but nothing enforces it yet (see D3).

#### Option B: C++ owns the state; Python holds a handle
- **Pros:** C++ controls alignment and allocation (for example, huge pages).
- **Cons:** every measurement, and every handoff to PennyLane, needs a copy out or a view with its lifetime
  managed; two kinds of state in one codebase.

## Decision

**A C++20 core, bound with nanobind (stable ABI), built with scikit-build-core and CMake, that updates the
Python-owned NumPy state in place, threaded with OpenMP, and falls back to the NumPy kernels for anything it doesn't
cover yet.** The main reason is the fewest copies and the fewest wheels: the state never leaves NumPy's memory, and
one wheel per platform covers every supported Python version.

### D1. Language and build

- **C++20,** for `std::span`, concepts and `<bit>`. The compilers we rely on support it: GCC 11+, Clang 14+,
  MSVC 2022.
- **scikit-build-core** replaces hatchling as the build backend (plan.md D8), with CMake 3.26 or later. The version
  keeps coming from `src/ketjet/__init__.py`, through scikit-build-core's regex provider.
- **The extension is required.** Installing from source needs a C++ compiler. No release is planned before v0.3.0,
  which ships prebuilt wheels (QS-709), so only people building from a git checkout are affected until then.
- **Layout:** C++ under `src/native/` (headers in `src/native/include/ketjet/`), compiled into the Python module
  `ketjet._native`. The backend is `ketjet.backends.native_backend.NativeBackend`, and `get_backend("native")`
  returns it.

### D2. One wheel per platform: nanobind's stable ABI

The module is built against Python's **stable ABI** (`abi3`) for 3.12, so the same binary loads on 3.12, 3.13, 3.14,
3.15 and later. The cost is a few nanoseconds per call, negligible against a gate on a state of more than a few
thousand amplitudes. Free-threaded Python (3.13t and later) needs its own build and is out of scope until a user
asks for it.

### D3. Memory: in place, on the caller's buffer, never a silent copy

- A kernel takes the state as `nb::ndarray<std::complex<T>, nb::ndim<1>, nb::c_contig, nb::device::cpu>` and
  writes into it. `apply_operation` returns the same array object.
- **A state that isn't writable, C-contiguous, complex64 or complex128 is an error,** not a copy: the message says
  which condition failed. Callers allocate states with `zero_state`, so in practice this only catches mistakes.
- **Indexing follows ADR-0001 D2:** wire `w` of an `n`-wire state is bit `n - 1 - w` of the amplitude's index.
- **Enforcing "consumed input":** the test suite gains a check, used in the cross-backend tests, that the code
  calling a backend never reads a state after passing it in. Without it, an in-place backend could expose a caller
  that relied on the NumPy backend's purity.

### D4. What the native kernels cover, and the fallback

- **Sprint 8 (QS-703):** dense 1-qubit and 2-qubit gates, with or without controls folded into a 2-qubit matrix,
  templated on `float` and `double`. That is every gate in the Sprint 7 suite's circuits except multi-controlled
  ones.
- **Everything else falls back to the NumPy kernels** on the same array: gates on 3 or more wires, and, until
  Sprint 9, measurements, sampling and the adjoint. The fallback is visible: `NativeBackend.native_ops()` lists what
  runs in C++, and a test checks that the benchmark circuits' gates run natively.
- **Sprint 9:** SIMD with runtime dispatch (QS-705), specialized diagonal, permutation and controlled kernels
  (QS-706), and the native adjoint (QS-707).
- **SIMD (QS-705, amended 2026-12-24):**
  - Every gate kernel and gradient sum has a vector version: AVX2 with FMA on x86-64, and NEON on 64-bit ARM. AVX-512
    is left out, since nothing in the project can run it (the PO's decision, 2026-12-15).
  - They're written once over a small vector type, in `src/native/simd/`. Only `avx2.cpp` is compiled for AVX2, and
    it's called only after a check of the processor when the module loads. So one wheel still runs on any x86-64, with
    the scalar kernels as the fallback.
  - `ketjet.native_info()["simd"]` says which is in use, and `KETJET_SIMD=0` turns them off.
  - Results stay bit-for-bit the same for any thread count (D5). SIMD and scalar results agree within rounding, but not
    bit for bit, because a fused multiply-add rounds once.
  - **Where it helps:** while the state fits in the processor's cache. At 20 qubits on 6 threads, memory is the limit
    and most kernels gain nothing.

### D5. Threads: OpenMP, deterministic, configurable

- Gate kernels split the state into independent groups of 2 (1-qubit gate) or 4 (2-qubit gate) amplitudes, and an
  OpenMP `parallel for` with a static schedule runs over the groups. **No thread writes another's amplitudes and
  there are no reductions, so the result is bit-for-bit the same for any thread count.**
- **Small states run on one thread:** below a size QS-704 measures (expected around 2^14 amplitudes), starting
  threads costs more than it saves.
- **The count** is set by `ketjet.set_num_threads(n)` or the `KETJET_NUM_THREADS` environment variable, and
  defaults to OpenMP's default (all cores). `ketjet.native_info()` reports whether OpenMP is compiled in and the
  current count.
- **macOS:** Apple's clang has no OpenMP. CMake uses Homebrew's `libomp` when it finds it; otherwise the build is
  single-threaded and `native_info()` says so. **Windows:** MSVC's own OpenMP 2.0 runtime (`/openmp`,
  `vcomp140.dll`). The kernels' loops use signed 64-bit indices, which OpenMP 2.0 supports. (Amended in QS-709:
  the first draft chose `/openmp:llvm` for OpenMP 3 features the kernels don't use, and its runtime isn't one
  that may be shipped inside a wheel.) **Wheels** (QS-709) bundle their OpenMP runtime: `libgomp` on Linux,
  `libomp` on macOS, and `vcomp140.dll` on Windows. The macOS `libomp` is built from a pinned LLVM release by
  `environment/build_libomp.sh`, for macOS 11 and later. (Amended after v0.3.0: the wheels first used
  Homebrew's, which has no prebuilt Intel packages any more, so it compiled LLVM and the job overran its time
  limit; Homebrew's also tied the wheel to the runner's own macOS version.)
- Reductions (probabilities, expectation values), when they move to C++ in Sprint 9, must use a fixed chunking so
  that they too don't depend on the thread count.

### D6. C++ tests: doctest, sanitizers on Linux

- **doctest,** a single MIT-licensed header kept in `src/native/third_party/`, so the C++ tests build with no
  download. The tests run each kernel against small hand-computed states and against a naive reference loop.
- **`native.yml`** builds and runs them with **AddressSanitizer and UndefinedBehaviorSanitizer** on Linux, on every
  PR that touches `src/native/`. The sanitizers run on the C++ tests only: sanitizing the Python extension would
  need a specially built Python.
- The Python tests check the module as users see it: the cross-backend suite, with `native` added to the `backend`
  fixture (ADR-0001 D4's contract).

## Consequences

- **Positive:** no state is ever copied between Python and C++; NumPy's measurements and the PennyLane device keep
  working on native states unchanged; one wheel per platform; the CUDA backend reuses the same CMake build.
- **Positive:** results don't depend on the thread count, so a test failure is never a threading accident.
- **Negative:** installing from source needs a C++ compiler, and every CI job compiles the extension. QS-702
  measures the build time and caches it if it's over a minute a job.
- **Negative:** until Sprint 9, the native backend's measurements and gradients run at NumPy's speed, so G3 can't
  be judged on gradient benchmarks yet.
- **Negative:** a build from source on macOS runs single-threaded unless `libomp` is installed (Homebrew's, or
  one in `OpenMP_ROOT`). The macOS wheels bundle their own and need macOS 11 or later.
- **Follow-ups:** QS-702 (build), QS-703 (kernels), QS-704 (threads and the single-thread threshold), QS-708 (C++
  tests); Sprint 9's QS-705, QS-706, QS-707 and QS-709; the "consumed input" check (D3) in QS-703.

## Validation

- **Correctness:** the whole cross-backend suite passes on `native`, in complex64 and complex128, and property
  tests on random circuits match the NumPy oracle (QS-703).
- **Zero copy:** a test checks that a gate leaves the state's data pointer unchanged (QS-703).
- **Determinism:** the same circuit gives bit-for-bit the same state for 1 to 6 threads (QS-704).
- **Speed:** the benchmark suite's `ketjet-native` runner, on the workstation, is faster than `ketjet-numpy` on the
  state benchmarks at 20 qubits, and scales at least 3 times from 1 to 6 threads (QS-704). If it doesn't, this ADR
  is revisited before Sprint 9 builds on it.
- **Builds everywhere:** CI builds and imports the module on all three OSes and Python 3.12 to 3.15 (QS-702).
