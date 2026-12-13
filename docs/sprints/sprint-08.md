# Sprint 08: Native core I

| | |
|---|---|
| **Status** | Planned, waiting for the PO's approval in this PR |
| **Started** | 2026-12-01 |
| **Milestone** | `Sprint 08 – Native core I` |
| **Sprint goal** | A C++ extension that builds on Linux, macOS and Windows and is correct: a `native` backend whose 1- and 2-qubit gate kernels work in place on the NumPy state, multithreaded with OpenMP, passes the same cross-backend suite as NumPy and JAX, and is checked by C++ unit tests under sanitizers. Speed is measured, not yet the goal; that's Sprint 9's SIMD and specialized kernels. |

## Sprint backlog

| ID | Story | Pts | Depends on | PR |
|---|---|---|---|---|
| QS-701 | ADR-0009: the native core (C++20, nanobind, scikit-build-core, memory ownership, threading) | 3 | n/a | |
| QS-702 | The CMake + scikit-build-core + nanobind build, working on all three OSes in CI and in the `ketjet-gpu` image | 5 | QS-701 | |
| QS-703 | Native 1- and 2-qubit gate kernels with zero-copy NumPy interop, as a `native` backend | 5 | QS-702 | |
| QS-704 | OpenMP multithreading with a configurable thread count, and a `ketjet-native` benchmark runner | 3 | QS-703 | |
| QS-708 | C++ unit tests and ASan/UBSan in a `native.yml` workflow | 3 | QS-702 | |
| QS-1109 | **New, stretch:** record the machine's state in every benchmark result, so numbers from different days can be compared | 2 | n/a | |
| | **Total** | **21** (19 committed + 2 stretch) | | |

**Capacity.** Mean throughput over eight sprints is 20.5 points. The 19 committed points are the five E7 stories
plan.md gives this sprint, unchanged. A new build system is the riskiest kind of work this project has done, so
nothing else is committed.

**New story, QS-1109 (stretch).** Sprint 7's rerun was 9% slower on a different day with no code change, which
fails ADR-0008's 5% check (Sprint 7, PO action 6). This sprint's demo compares the native backend with Sprint 7's
numbers, so the comparison needs the machine's state on record: the Windows power plan, the CPU clock while the
run was going, and the CPU temperature, captured in the result JSON. A run then warns if any of them differ from
the run it's compared with. It doesn't hold them steady by itself; that's the PO's call (action 4 below).

**Spike (2026-12-01).** The `ketjet-gpu` image has no C++ compiler, no CMake and no OpenMP, so QS-702 adds them.
scikit-build-core fetches CMake and Ninja as Python packages when they're missing, so the image needs only the
compiler (`g++`) and the OpenMP runtime. The workstation's CPU is an Intel Core i5-9600K: 6 cores, 6 threads,
AVX2 and no AVX-512. GitHub's runners have compilers on all three OSes; their macOS machines are ARM.

**Sequencing.** QS-701 first: the ADR decides everything after it. Then QS-702, the build, which every other story
needs. QS-703 and QS-708 can then go in parallel: the kernels, and the C++ tests that check them. QS-704 last,
because threading is only worth measuring once the kernels are right. QS-1109 is independent and can go in while
another PR waits on CI. One story PR in review at a time (Sprint 6 retro, held in Sprint 7).

### What the ADR (QS-701) will propose

For the PO to approve in its own PR. In short:

- **C++20, built with scikit-build-core and nanobind,** replacing hatchling as the build backend (plan.md D8).
- **nanobind's stable ABI:** one wheel per OS and CPU that works on Python 3.12 and every later version, instead of
  one per Python version. The test matrix runs 3.12 to 3.15, so this avoids 12 builds per platform.
- **Python owns the memory.** The state stays a NumPy array, and the kernels update its buffer in place, so there's
  no copy in either direction and `to_numpy` returns the same array. Measurements, sampling and the adjoint use the
  NumPy backend's code on that same array until Sprint 9 moves them to C++.
- **OpenMP for threads,** with the count set by `ketjet.set_num_threads(n)` or `KETJET_NUM_THREADS`. Gate kernels
  write disjoint amplitudes, so their results are bit-for-bit the same for any thread count. Where OpenMP isn't
  available (Apple's compiler has none) the build is single-threaded, and the backend says so.
- **A fallback:** operations on more than two qubits, and anything else the kernels don't cover yet, run on the
  NumPy kernels, on the same array.
- **C++ tests with doctest,** a single header kept in the repository, so the tests build without downloading
  anything.

## Test plan

| ID | Verification |
|---|---|
| QS-701 | The ADR is approved by the PO in its own PR |
| QS-702 | `uv sync` builds the extension, editable, in the image and on the CI runners; every CI test job, all 3 OSes and Python 3.12 to 3.15, imports the compiled module; the docs, minimum-versions, conformance and nightly asv jobs still pass, now with a build step. **Run the real path right after merge** (Sprint 7 retro): the nightly asv job dispatched by hand |
| QS-703 | The `backend` fixture gains `native`, so the whole cross-backend suite runs on it; property tests compare it with the NumPy oracle on random circuits in complex64 and complex128; a buffer-pointer test shows a gate updates the state's own memory, with no copy |
| QS-704 | The same circuit gives bit-for-bit the same state for 1 to 6 threads; the benchmark suite runs `ketjet-native` at 1 and 6 threads on the workstation, and the speedup at 20+ qubits is recorded (the target is at least 3x at 6 threads; the result is published either way) |
| QS-708 | `native.yml` builds the C++ tests with ASan and UBSan on Linux and runs them on every PR that touches `src/native/`; a test that writes out of bounds, run once by hand, shows that the sanitizers catch it |
| QS-1109 | A unit test fakes the machine readings and checks the JSON records them and the comparison warns when they differ; the workstation's next real run shows the readings |
| Sprint | **Integration:** the full CPU suite on `native` in the image, and the GPU suite unchanged. **Demo:** the native backend against NumPy and JAX on the CPU |

## Demo

The native backend against NumPy and JAX on the CPU, from Sprint 7's suite:

```bash
uv run python -m benchmarks.run --runners ketjet-numpy,ketjet-jax,ketjet-native
uv run python -m benchmarks.compare benchmarks/results/<date>-cpu-complex128.json
```

With plain C++ loops and no SIMD yet, the expected result is: faster than NumPy on gate-heavy circuits, because no
temporary arrays are made, and not yet near `lightning.qubit`. Goal G3, within 1.5x of `lightning.qubit`, is
Sprint 9's to meet.

## Risks

| Risk | What we'll do |
|---|---|
| The build breaks on one OS (Windows' compiler and Apple's lack of OpenMP are the usual ones) | QS-702 builds on all three OSes before any kernel goes in; macOS falls back to one thread rather than blocking the sprint (plan.md's risk table) |
| CI gets slower, because every job now compiles | The extension is small; the build time is measured in QS-702 and cached if it's over a minute a job |
| Installing from source now needs a C++ compiler | No release is planned before v0.3.0 (Sprint 9), which ships prebuilt wheels (QS-709). Until then this only affects people who build from a git checkout |
| GitHub's macOS machines don't show up | `retry-unstarted.yml` (#171) reruns those jobs |

## Actions needed from the PO

1. **Approve this plan** by merging this PR.
2. **Approve ADR-0009** when QS-701's PR is ready.
3. **Approve the image rebuild in QS-702:** it adds the C++ compiler and OpenMP to the `ketjet-gpu` image, a download
   of a few hundred MB from Ubuntu's servers. I'll give you the exact size before downloading.
4. **Decide how to hold the workstation steady for benchmarks** (Sprint 7, action 6). My suggestion: the
   "High performance" power plan, plugged in, nothing else running, and QS-1109's readings to check it. The demo's
   numbers depend on this. **Decided 2026-12-13:** the PO approved this setup, and the demo run used it
   (docs/benchmarks.md, "The native backend").
