# Sprint 09: Native core II and v0.3.0

| | |
|---|---|
| **Status** | Done |
| **Started** | 2026-12-14 |
| **Finished** | 2026-12-15 |
| **Milestone** | `Sprint 09 – Native core II` |
| **Sprint goal** | A fast native CPU backend with its own adjoint, shipped as v0.3.0 with prebuilt wheels: specialized kernels bring the QFT and CNOT layers within 1.5 times of `lightning.qubit` (goal G3), the adjoint gradient runs in C++, and `pip install ketjet` needs no compiler on Linux, macOS or Windows. |

## Sprint backlog

| ID | Story | Pts | Depends on | PR |
|---|---|---|---|---|
| QS-706 | Native specialized kernels: diagonal, permutation and controlled | 5 | n/a | #185 |
| QS-707 | Native adjoint differentiation | 5 | n/a | #186 |
| QS-709 | Prebuilt wheels (cibuildwheel) for Linux x86_64 and aarch64, macOS arm64 and x86_64, and Windows | 5 | n/a | #187, #189 |
| QS-705 | **Stretch:** SIMD kernels (AVX2 on x86, NEON on ARM) with runtime dispatch | 8 | QS-706 | Not started; moved to Sprint 11 |
| | **Total** | **23** (15 committed + 8 stretch) | | |

**Release:** v0.3.0, after QS-709, through the existing `release.yml` (TestPyPI, smoke test, then PyPI with the
PO's approval).

**Capacity.** Mean throughput over nine sprints is 20.6 points. plan.md gives this sprint 23 points of E7 stories
plus QS-507. QS-507 was done in Sprint 5 (#43), so it drops out. Committing all 23 would be 2.4 points over the
mean, and a release on top. So 15 points are committed, and QS-705 is the stretch, for the reason below.

**Why SIMD is the stretch, not the specialized kernels.** Sprint 8's run (2026-12-13) against Sprint 7's
`lightning.qubit` numbers (2026-11-26), at 20 qubits (16 for `qml-batch`), using ketjet's fastest runner each time:

| Benchmark | ketjet, ms | `lightning.qubit`, ms | Ratio | G3 needs at most | Gap closed by |
|---|---|---|---|---|---|
| `gate-h` | 308 (native) | 266 | 1.16 | 399 | already met |
| `gate-rz` | 167 (JAX) | 271 | 0.62 | 407 | already met |
| `random` | 333 (native) | 268 | 1.24 | 402 | already met |
| `vqe-grad` | 2,612 (JAX) | 2,002 | 1.31 | 3,003 | already met |
| `gate-cnot` | 206 (native) | 107 | 1.92 | 161 | **QS-706**: a CNOT is a swap of amplitudes, with no arithmetic, but native applies it as a dense 4x4 matrix |
| `qft` | 404 (native) | 205 | 1.97 | 308 | **QS-706**: most of the QFT is controlled phases, which are diagonal |
| `qml-batch` | 2,249 (JAX) | 398 | 5.65 | 597 | **No Sprint 9 story** (see risks) |

Layers of single-qubit gates already gained only 2.8 to 2.9 times from 6 threads in Sprint 8, the sign that memory
bandwidth, not arithmetic, is their limit. So SIMD can't do much at 20 qubits on 6 threads; it helps most on one
thread and on smaller states.
The specialized kernels are what closes the gap. Sprint 7's `lightning.qubit` numbers were taken on the Balanced power
plan, so this sprint's demo reruns `lightning.qubit` under the steady setup before claiming G3.

**Sequencing.**
1. QS-706 first: it closes two of the three gaps, and QS-705 vectorizes its kernels.
2. QS-707 next. Its inner products are reductions, so ADR-0009 D5's rule applies: a fixed chunking, so that the
   result doesn't depend on the thread count.
3. QS-709 in parallel with either, since it touches only packaging and workflows.
4. The v0.3.0 release once QS-706, QS-707 and QS-709 are merged.
5. QS-705 last, if there's room.

One story PR is in review at a time; QS-709 may run alongside, because it touches no kernel code.

### What each story has to settle

- **QS-706:**
  - Diagonal kernels (`RZ`, `PhaseShift`, `CZ`, controlled phases): one multiply per amplitude.
  - Permutation kernels (`X`, `CNOT`, `SWAP`): swaps only.
  - Controlled kernels that touch only the amplitudes where the controls are 1.
  - The backend picks the kernel from each gate's structure, and a test checks that every gate in the benchmark
    circuits gets the kernel it should.
- **QS-707:**
  - The adjoint method (ADR-0004) on native states: the forward pass, then one backward sweep that un-applies
    each gate and takes inner products.
  - It must match the NumPy adjoint to 1e-10 in complex128.
  - Memory stays at a fixed number of states, whatever the circuit's depth.
- **QS-709:**
  - `release.yml` builds one stable-ABI wheel per platform with cibuildwheel, in place of today's pure-Python `uv build`.
  - OpenMP's runtime has to be bundled in the macOS and Windows wheels (delocate, delvewheel).
  - Every wheel is installed in a clean environment with no compiler, and imported, on its own platform.
- **QS-705:**
  - AVX2 and NEON kernels, chosen when the module loads from what the CPU supports, with the scalar kernels as
    the fallback.
  - AVX-512 is left out: no machine this project uses has it, so it couldn't be tested or measured. Changing the
    story's scope is the PO's call (action 3).

## Test plan

| ID | Verification |
|---|---|
| QS-706 | The cross-backend suite on `native`; each specialized kernel against the dense kernel on every 1- and 2-qubit placement, in C++ (doctest, under ASan and UBSan) and in Python property tests; a test that the benchmark circuits' gates get the specialized kernels; benchmarks for `gate-cnot` and `qft` |
| QS-707 | The native adjoint against the NumPy adjoint and finite differences on random circuits, in complex64 and complex128; bit-for-bit the same gradient on 1 to 6 threads; a memory test showing a fixed number of states however deep the circuit; `vqe-grad` benchmarked on `ketjet-native` |
| QS-709 | Wheels for all five platforms built in CI on every PR that touches packaging; each one installed in a clean environment with no compiler, imported, and run on one small circuit; `ketjet.native_info()` shows OpenMP in the Linux, macOS and Windows wheels |
| QS-705 | The SIMD kernels give the same states as the scalar ones, within rounding, on every placement and both precisions; forcing the scalar path (by environment variable) still passes the whole suite; the speedup is recorded, on 1 and 6 threads |
| Release | v0.3.0 on TestPyPI, the smoke test on 3 OSes, then PyPI with the PO's approval; a clean `pip install ketjet` on the workstation runs the native backend with no compiler |
| Sprint | **Integration:** the full CPU suite on `native` in the image, the GPU suite unchanged, and the C++ tests under sanitizers. **Demo:** the comparison with `lightning.qubit`, Qiskit Aer and Qulacs rerun under the steady setup, with G3 checked per benchmark |

## Demo

ketjet against the other simulators, under the steady setup (the High performance power plan, nothing else
running, with machine-state readings before and after):

```bash
uv sync --group bench
uv run python -m benchmarks.run --machine-state build/state-before.json --machine-state build/state-after.json
uv run python -m benchmarks.compare benchmarks/results/<date>-cpu-complex128.json \
    --baseline benchmarks/results/2026-12-13-cpu-complex128.json
```

Expected: the QFT and CNOT layers within 1.5 times of `lightning.qubit`, joining the four benchmarks already
there; `qml-batch` still outside, and published either way.

## Risks

| Risk | What we'll do |
|---|---|
| **`qml-batch` misses G3** whatever this sprint does: it is 5.6 times behind `lightning.qubit`, and no Sprint 9 story targets batches | Publish it either way, as G3 says. Batching on the native backend becomes a backlog story for the PO to place (action 4); gate fusion (Sprint 10) helps too |
| The OpenMP runtime doesn't load from a wheel on macOS or Windows | The wheel smoke test checks `native_info()` on each platform. If one can't be fixed in the sprint, that platform's wheel ships single-threaded and says so, rather than blocking the release |
| An Intel macOS wheel can't be tested, if GitHub has no Intel macOS runner | Build it on the ARM runner and test it under Rosetta; if that fails too, leave Intel macOS out of v0.3.0 and say so in the release notes |
| `lightning.qubit` is faster under the steady setup than in Sprint 7, so the gaps are bigger than above | The demo reruns it before G3 is claimed; the table is redone from the new run |
| Reductions in the adjoint differ between thread counts | Fixed chunking (ADR-0009 D5), and a bit-for-bit test on 1 to 6 threads |
| GitHub's macOS machines don't show up | `retry-unstarted.yml` reruns those jobs |

## Actions needed from the PO

1. **Approve this plan** by merging this PR.
2. **Approve the v0.3.0 release** when it reaches the PyPI step: `release.yml` waits for your approval in the
   `pypi` environment.
3. **Decide QS-705's scope:** AVX2 and NEON only, without AVX-512, since nothing here can run AVX-512. My suggestion:
   yes, with AVX-512 as a later story if a machine with it turns up.
4. **Decide where native batching goes** (`qml-batch`, above). My suggestion: a new story in Sprint 11 (tuning), after
   gate fusion, so v0.3.0 publishes the gap and v0.4.0 closes it.

**PO decision on action 4 (2026-12-15), after the demo run:** native batching goes to Sprint 11 as QS-710. The
PO also added QS-1110, an end-to-end QML training benchmark against PennyLane with `lightning.qubit`, as Sprint
11's demo. The aim is both a showcase of the engineering and a reason for quantum-ML users to pick ketjet: the
demo showed the native backend within 1.5 times of `lightning.qubit` but not ahead of it, so raw circuit speed
alone doesn't make the case. Nothing else in the plan changes. QS-705 (SIMD) moves to Sprint 11 if it fits.

## Sprint review

**Was the goal met? Mostly.** All three committed stories and the release are done:
- The native backend picks a specialized kernel for each gate.
- Its adjoint gradient runs in C++.
- v0.3.0 is on PyPI, with wheels for five platforms, so `pip install ketjet` needs no compiler.

G3 was met on six of seven benchmarks: native is within 1.5 times of `lightning.qubit` on all but `qml-batch` (2.35
times). The QFT and CNOT layers, the two the goal named, are inside it: the QFT is 1.4 times *faster* than
`lightning.qubit`. The SIMD stretch wasn't started.

| ID | Outcome |
|---|---|
| QS-706 | ✅ Done (#185): diagonal, permutation and controlled kernels, chosen per gate by `NativeBackend.kernel_for`. Every gate matches the NumPy oracle, and CZ is checked bit for bit. At 20 qubits the QFT went from 404 to 145 ms, and CNOT layers from 206 to 134 ms |
| QS-707 | ✅ Done (#186): the adjoint gradient runs on the native kernels, with a fixed-chunk reduction (`inner_re`), so the gradient is the same bit for bit on 1, 2 and 6 threads. It holds at most six states at depth 20 and 500. The VQE gradient went from 6,999 to 2,631 ms, and the batched QML gradient from 4,358 to 902 ms |
| QS-709 | ✅ Done (#187, #189): wheels for Linux x86_64 and aarch64, macOS arm64 and x86_64, and Windows. Each is checked in a clean environment by `environment/check_wheel.py` (OpenMP on, threads, and states and gradients against NumPy). The release builds them, smoke-tests them from TestPyPI on three OSes, and never builds from source. #189 replaced Homebrew's libomp, which made the Intel Mac job overrun (below) |
| v0.3.0 | ✅ Released (#188): tagged on 2026-12-14 and published to PyPI on 2026-12-15 with the PO's approval. A clean install from PyPI passed `check_wheel.py` |
| QS-705 | ❌ Stretch, not started. A quick test showed AVX2 alone gives 1.2 times on one thread. It moves to Sprint 11 if it fits |

### What the numbers say

All figures are from the 2026-12-15 run, on CPU, in complex128 (`docs/benchmarks.md`, "The native backend against the
other simulators"), under the steady setup.

- **G3 is met on six of seven benchmarks, and missed on `qml-batch`** (2.35 times `lightning.qubit`): native runs a
  batch one circuit at a time. That's QS-710, now in Sprint 11. Native beats `default.qubit` everywhere, by 3.3 to
  12.8 times.
- **Passing G3 isn't winning.** Native is 1.2 to 1.3 times slower than `lightning.qubit` on `random`, `gate-cnot` and
  `vqe-grad`, and 1.7 to 2.6 times slower than Qiskit Aer on gate layers, where Aer fuses gates. The PO asked why
  anyone would choose ketjet at that speed. The answer is Sprint 11's new QML training benchmark (QS-1110), and the
  PO's decision above.
- **The QFT is the one clear win:** 1.4 times faster than `lightning.qubit` and level with Aer, because a controlled
  phase now touches only a quarter of the state.
- **Gradients use the native kernels and threads now.** `vqe-grad` is 2.7 times faster than NumPy and 1.9 times faster
  on 6 threads than on one. In Sprint 8 it didn't speed up at all.

### Test results (sprint-level DoD, plan.md §5.3)

Run on `main` at `cbcf3a0`, in the `ketjet-gpu` image on the workstation, except where CI is named.

| Suite | Result |
|---|---|
| Full CPU suite | ✅ 2,460 passed, 43 skipped, with the GPU hidden (158 more tests than Sprint 8, from QS-706, 707 and 709). The skips are Sprint 8's: comparison tests whose libraries are in the `bench` group, purity tests the in-place backends skip by design, and modules that run in CI's conformance job |
| **GPU suite** | ✅ 44 of 44 on the RTX 4060 (driver 610.88) |
| `check_gpu.py` | ✅ All checks passed; complex64 2.2e-8 from the NumPy oracle |
| C++ tests | ✅ 112,293 of 112,293 assertions under ASan and UBSan (7,092 in Sprint 8): every permutation and controlled kernel, and `inner_re` on 1 and 4 threads |
| **Wheels** | ✅ All five built and passed `check_wheel.py` in clean environments, on the PR (#187, #189) and in the release. A clean install of 0.3.0 from PyPI passed too |
| **Integration** | ✅ The full CPU suite runs on `native` through the `backend` fixture, now including the adjoint gradient tests |
| Benchmarks | ✅ `benchmarks/results/2026-12-15-cpu-complex128.json`: 272 cases, 0 failed, with readings before and after both sessions |
| Conformance, compatibility, security | ✅ CI on `main` at `cbcf3a0`: the test matrix, minimum versions, conformance, latest releases, docs and security |
| Docs | ✅ `mkdocs build --strict` |

**Where the sprint fell short of its plan:**

- **`qml-batch` misses G3**, as the plan's risk table expected, and it's published.
- **SIMD wasn't started.** The committed stories and the release filled the sprint.
- **The macOS wheels first needed the build machine's own macOS version** (15 on Intel, 26 on Apple chips), so most
  Macs couldn't use them. #189 fixed this, and the next release's wheels need macOS 11. v0.3.0's Mac wheels, already
  on PyPI, can't be changed.

**Bugs found:** none reached `main`. One reached the release pipeline:

- **The v0.3.0 release's Intel Mac wheel ran past its 45-minute limit.** Homebrew stopped shipping Intel packages in
  September, so `brew install libomp` compiled LLVM. A rerun passed in time, and #189 builds only libomp from a
  pinned LLVM release, in under two minutes.
- **CI caught one problem in a PR.** cibuildwheel's `environment` option can't run a shell command, so both macOS
  wheels failed before building (#187).
- **Measuring caught two before they were committed.** A generic permutation loop made `RZ` twice as slow on one
  thread, which led to the specialized 1-qubit loops. And a C++ test passed an invalid permutation, which the
  argument check rejected.
- **Background load on the host disturbed the demo run.** The 6-thread native `random` cases came out 2.6 times
  slow. `gate-h` and `random` were rerun for every runner and the swap is recorded in the result file. The native
  backend waits for its slowest thread, so any background task that takes a core slows the whole gate.

### Flow metrics (plan.md §4.2)

| Metric | Value |
|---|---|
| Throughput | 15 of 15 committed points, 3 of 3 stories, plus the release. The 8-point stretch wasn't started (Sprint 0: 16, Sprint 1: 18, Sprint 2: 21, Sprint 3: 23, Sprint 4: 28, Sprint 5: 23, Sprint 6: 17, Sprint 7: 18, Sprint 8: 21) |
| Cycle time | Median 40 minutes from opening a story's PR to merging it (11 to 48 minutes), against 1 h 15 min in Sprint 8 |
| Sprint duration | 2026-12-13 to 2026-12-15. The plan was opened with Sprint 8's review this time, as Sprint 8's retro asked, so QS-706 started the evening the plan merged, a day before the planned start |
| WIP limits | ✅ Held, with the planned exception: QS-709 (#187), which touches no kernels, ran beside QS-707 (#186) |
| Escaped defects | 0 to `main`. 1 to the release pipeline: the Intel Mac wheel's timeout, which held the release up but didn't change what was published |
| CI failures before merge | 1, caused by code (#187, above) |
| ADR amendments | ADR-0009 D5, twice: Windows uses MSVC's `vcomp140` OpenMP runtime so it can ship in a wheel (#187), and the macOS wheels build libomp from LLVM instead of using Homebrew's (#189) |

### Demo

```bash
uv sync --group bench
uv run python -m benchmarks.run --machine-state build/state-before.json
```

| Benchmark, 20 qubits | `lightning.qubit`, ms | Qiskit Aer, ms | native, ms | G3 (within 1.5x) |
|---|---|---|---|---|
| `qft` | 203 | 156 | **145** | ✅ |
| `gate-cnot` | 104 | 80 | 134 | ✅ |
| `random` | 253 | 118 | 308 | ✅ |
| `vqe-grad` | 1,967 | n/a | 2,631 | ✅ |
| `qml-batch` (16 qubits) | 384 | n/a | 902 | ❌ |

## Retrospective

| Keep | Change | Try |
|---|---|---|
| **Open the next plan with the review.** Sprint 8's retro asked for it, and Sprint 9's stories started the same evening, against 13 days of waiting last time | **"Passing" a goal was reported as if it were good.** G3's ticks hid that native is still slower, and the PO had to ask | Report a goal's result next to how far it is from winning, not only pass or fail |
| **A watcher for every PR and run.** After the PO asked, every PR waiting on CI and every release run got a background watcher, so a green result is acted on at once | **A release was tagged with an untested time limit.** The Intel Mac wheel had passed its PR in 29 of its 45 minutes, a margin that wasn't questioned | Treat any job that uses more than half its time limit as a risk, and fix it before release |
| **Check a surprising number before publishing it.** The disturbed `random` cases were found because one result went backwards while the rest improved | **The PO's PC wasn't fully idle during a published run** | Before a published run, check the load reading is under 5%, and rerun any case whose processes disagree by more than 25% |

## Forecast update

Throughput over ten sprints: 16, 18, 21, 23, 28, 23, 17, 18, 21 and 15 points (mean 20.0). This sprint's 15 is the
lowest, because it also carried the release. 128 points remain across Sprints 10–16: 135 before this sprint, less
the 15 done, plus the PO's new QS-710 (5) and QS-1110 (3). That's about 6.4 sprints at the current pace, against the
7 planned. Next: Sprint 10, gate fusion (QS-801 to 805), which is aimed at Aer's lead on gate layers.
