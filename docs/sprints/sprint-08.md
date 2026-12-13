# Sprint 08: Native core I

| | |
|---|---|
| **Status** | Done. Plan approved by the PO by merging it (#173) |
| **Finished** | 2026-12-14 |
| **Started** | 2026-12-01 |
| **Milestone** | `Sprint 08 – Native core I` |
| **Sprint goal** | A C++ extension that builds on Linux, macOS and Windows and is correct: a `native` backend whose 1- and 2-qubit gate kernels work in place on the NumPy state, multithreaded with OpenMP, passes the same cross-backend suite as NumPy and JAX, and is checked by C++ unit tests under sanitizers. Speed is measured, not yet the goal; that's Sprint 9's SIMD and specialized kernels. |

## Sprint backlog

| ID | Story | Pts | Depends on | PR |
|---|---|---|---|---|
| QS-701 | ADR-0009: the native core (C++20, nanobind, scikit-build-core, memory ownership, threading) | 3 | n/a | #174 |
| QS-702 | The CMake + scikit-build-core + nanobind build, working on all three OSes in CI and in the `ketjet-gpu` image | 5 | QS-701 | #176 |
| QS-703 | Native 1- and 2-qubit gate kernels with zero-copy NumPy interop, as a `native` backend | 5 | QS-702 | #177 |
| QS-704 | OpenMP multithreading with a configurable thread count, and a `ketjet-native` benchmark runner | 3 | QS-703 | #179 |
| QS-708 | C++ unit tests and ASan/UBSan in a `native.yml` workflow | 3 | QS-702 | #178 |
| QS-1109 | **New, stretch:** record the machine's state in every benchmark result, so numbers from different days can be compared | 2 | n/a | #181 |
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

## Sprint review

**Was the goal met? Yes.** A C++ extension now builds on Linux, macOS and Windows in CI and in the `ketjet-gpu` image.
The `native` backend runs the same cross-backend suite as NumPy and JAX. Its 1- and 2-qubit gate kernels update the
NumPy state in place with no copy, they run on several threads with OpenMP, and C++ unit tests check them under
ASan and UBSan. Speed wasn't this sprint's goal, but it was measured. On circuits at 20 qubits, native is already
2.5 to 7.1 times faster than NumPy.

| ID | Outcome |
|---|---|
| QS-701 | ✅ Done (#174): ADR-0009 was accepted by the PO |
| QS-702 | ✅ Done (#176): CMake, scikit-build-core and nanobind, with one stable-ABI build for Python 3.12 and later. Every CI test job (3 OSes, Python 3.12 to 3.15) imports the compiled module. The image gained `g++` (a 74 MB download). The nightly asv job was run by hand right after the merge and passed (Sprint 7's retro action) |
| QS-703 | ✅ Done (#177): the `backend` fixture gained `native`, so the whole cross-backend suite runs on it. A memory-address test shows that a gate updates the state's own buffer. Operations on more than two qubits fall back to the NumPy kernels on the same array |
| QS-708 | ✅ Done (#178): doctest was added as a single file in the repository. `native.yml` runs the C++ tests under ASan and UBSan on Linux, and without sanitizers on macOS and Windows. A deliberate out-of-bounds write, run once by hand, was caught by ASan as a heap-buffer-overflow |
| QS-704 | ✅ Done (#179): `ketjet.set_num_threads`, `KETJET_NUM_THREADS` and `ketjet.native_info()` were added. Every thread count from 1 to 6 gives a bit-for-bit identical state. **The 3x target at 6 threads was met on 3 of 5 circuits:** 3.7 to 4.3 times on the QFT, the random circuit and CNOT layers, but 2.8 to 2.9 times on layers of single-qubit gates, which are limited by memory bandwidth |
| QS-1109 | ✅ Done, stretch (#181): every result file now records the power plan, the CPU clock, the load and the temperature, and `benchmarks.compare --baseline` warns when two runs differ. The demo run recorded readings before and after (#182) |

### What the numbers say

All figures are from the 2026-12-13 run, on CPU, in complex128 (`docs/benchmarks.md`, "The native backend").

- **On circuits, native is now ketjet's fastest CPU backend.** It is 2.5 to 7.1 times faster than NumPy, and
  2.1 to 3.6 times faster than compiled JAX, at 20 qubits. That's with plain C++ loops and no SIMD.
- **It hasn't yet reached the compiled simulators.** `lightning.qubit` is about twice as fast on the QFT
  (205 ms against 404 ms). Goal G3, within 1.5 times of it, is Sprint 9's.
- **JAX still wins on diagonal gates** (`gate-rz`, by 1.9 times), and **gradients don't use the native kernels
  yet**. `vqe-grad` and `qml-batch` run at NumPy's speed and don't get faster with more threads. Both are
  expected at this stage: the first is QS-706, and the second is the backlog's next step after the kernels.
- **The unchanged NumPy and JAX runners came out 8% faster than in Sprint 7's run.** The likely cause is the new
  power plan, but Sprint 7 recorded no readings to check against. From now on, every run's readings are recorded.

### Test results (sprint-level DoD, plan.md §5.3)

Run on `main` at `a3aac39`, in the `ketjet-gpu` image on the workstation, except where CI is named.

| Suite | Result |
|---|---|
| Full CPU suite | ✅ 2,302 passed, 43 skipped, with the GPU hidden. The skips: 36 comparison tests whose libraries are in the `bench` group, 2 purity tests that the in-place backends skip by design, 2 PennyLane-JAX modules that run in CI's conformance job, the GPU test, and 2 that need `pyyaml` or matplotlib, which CI installs. With the GPU visible, 18 benchmark-suite tests refuse to time JAX "CPU" cases on the GPU, as designed |
| **GPU suite** | ✅ 44 of 44 on the RTX 4060 (driver 610.88) |
| `check_gpu.py` | ✅ All checks passed; complex64 2.2e-8 from the NumPy oracle |
| C++ tests | ✅ 7,092 of 7,092 assertions under ASan and UBSan (g++ 13.3) |
| **Integration** | ✅ The full CPU suite runs on `native` through the `backend` fixture (above). The GPU suite is unchanged |
| Benchmarks | ✅ `benchmarks/results/2026-12-13-cpu-complex128.json`: 145 cases, 0 failed, with the machine's readings before and after |
| Conformance, compatibility, security | ✅ CI on `main` at `a3aac39`: the test matrix, minimum versions, conformance, latest releases, docs and security |
| Docs | ✅ `mkdocs build --strict` |

**Where the sprint fell short of its plan:**

- **The 3x thread target was missed on 2 of 5 circuits** (QS-704, above). The plan said to publish the result
  either way, and it is published.
- **Gradients and batched states don't use the native kernels yet,** so the native backend is no faster than NumPy
  on `vqe-grad`, and 1.1 times slower on `qml-batch`. ADR-0009 planned this: those paths stay in NumPy until
  Sprint 9.
- **The temperature isn't recorded.** Windows reports it only to an administrator, so QS-1109's readings leave it
  empty on the workstation.

**Bugs found:** none reached `main` or a release.

- **ASan, run by hand, found a heap-buffer-overflow** in a kernel under development, before it was committed.
  That's the bug QS-708 exists to catch.
- **CI caught three problems in the PRs.** On Python 3.15, the stable-ABI module is named `.abi3t.so`, which the
  test didn't expect (#176). The new thread code fell short of the 90% coverage gate for changed lines (#179). An
  edit saved `docs/benchmarks.md` in Windows' code page instead of UTF-8, which the strict docs build rejected
  (#181).
- **A slow complex multiply was found by measuring.** GCC's `std::complex` multiply calls a slow helper,
  `__muldc3`, which made the first kernels no faster than NumPy. A hand-written multiply fixed it, and a C++ test
  now checks it against `std::complex`.

### Flow metrics (plan.md §4.2)

| Metric | Value |
|---|---|
| Throughput | 21 of 21 points (19 committed and the 2-point stretch), 6 of 6 stories (Sprint 0: 16, Sprint 1: 18, Sprint 2: 21, Sprint 3: 23, Sprint 4: 28, Sprint 5: 23, Sprint 6: 17, Sprint 7: 18) |
| Cycle time | Median 1 h 15 min from opening a story's PR to merging it (13 minutes to 12 d 21 h), against 46 minutes in Sprint 7. #174, the ADR, took longest: it was opened with the plan on 2026-11-30 and waited for the PO's review, and then for #175's fix to pip-audit |
| Sprint duration | 2026-12-01 to 2026-12-14. Every story after the ADR was opened and merged on 2026-12-13 |
| WIP limits | ✅ Held: one story PR in review at a time, from #176 to #181 |
| Escaped defects | 0 to `main`, 0 to a release |
| CI failures before merge | 3 caused by code (above). 2 more were not: pip-audit failed on #173 and #174 after 30 advisories against `filelock`, which Dependabot's #175 fixed |
| ADR amendments | None. ADR-0009 is new |

### Demo

```bash
uv run python -m benchmarks.run --runners ketjet-numpy,ketjet-jax,ketjet-jax-adjoint,ketjet-native,ketjet-native-1t \
    --machine-state build/state-before.json --machine-state build/state-after.json
```

| Benchmark, 20 qubits | NumPy, ms | JAX, ms | native, ms |
|---|---|---|---|
| `gate-h` | 2,193 | 1,099 | **308** |
| `qft` | 1,003 | 833 | **404** |
| `random` | 1,759 | 863 | **333** |
| `gate-rz` | 1,078 | **167** | 319 |

## Retrospective

| Keep | Change | Try |
|---|---|---|
| **Run the real path right after merge.** The nightly job was dispatched by hand after QS-702, and ASan was shown to catch a real out-of-bounds write. Both checks proved themselves | **The plan and the ADR waited 13 days** before any story work could start, and a security advisory against a dependency then blocked both | Open the next sprint's plan and its ADR early enough for the PO to review them before the sprint starts |
| **Measure before trusting the compiler.** The first kernels were no faster than NumPy, and profiling found `__muldc3` the same day | **An encoding slip reached CI.** Python on Windows writes the system code page by default, and a degree sign broke the docs build | Pass `encoding="utf-8"` every time a file is written from a script, and check the changed files before pushing. Run the CPU suite with the GPU hidden |
| **Hold the machine steady and record it.** The demo is the first run whose conditions are on record, so the next comparison can be checked | **The thread target was set without knowing the memory limit.** Gate layers are bound by bandwidth, which 6 cores can't fix | Set Sprint 9's speed targets per benchmark, from this run's numbers |

## Forecast update

Throughput over nine sprints: 16, 18, 21, 23, 28, 23, 17, 18 and 21 points (mean 20.6). 135 points remain across
Sprints 9–16, after this sprint's 19 committed points; QS-1109 was new. That's about 6.6 sprints at the current pace,
against the 8 planned. Next: Sprint 9, the second half of the native core: SIMD, specialized kernels (QS-706) and
prebuilt wheels for v0.3.0 (QS-709). The target is goal G3, within 1.5 times of `lightning.qubit`.
