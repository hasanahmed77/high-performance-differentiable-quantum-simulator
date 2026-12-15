# Sprint 09: Native core II and v0.3.0

| | |
|---|---|
| **Status** | Planned, waiting for the PO's approval in this PR |
| **Started** | 2026-12-14 |
| **Milestone** | `Sprint 09 – Native core II` |
| **Sprint goal** | A fast native CPU backend with its own adjoint, shipped as v0.3.0 with prebuilt wheels: specialized kernels bring the QFT and CNOT layers within 1.5 times of `lightning.qubit` (goal G3), the adjoint gradient runs in C++, and `pip install ketjet` needs no compiler on Linux, macOS or Windows. |

## Sprint backlog

| ID | Story | Pts | Depends on | PR |
|---|---|---|---|---|
| QS-706 | Native specialized kernels: diagonal, permutation and controlled | 5 | n/a | |
| QS-707 | Native adjoint differentiation | 5 | n/a | |
| QS-709 | Prebuilt wheels (cibuildwheel) for Linux x86_64 and aarch64, macOS arm64 and x86_64, and Windows | 5 | n/a | |
| QS-705 | **Stretch:** SIMD kernels (AVX2 on x86, NEON on ARM) with runtime dispatch | 8 | QS-706 | |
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
