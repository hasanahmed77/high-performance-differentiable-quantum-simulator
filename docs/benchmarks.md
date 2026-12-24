# Benchmarks

ketjet's benchmark suite times five kinds of work on the NumPy and JAX backends and on four other simulators,
and writes the results, with a record of the machine, to `benchmarks/results/`. How it measures is decided in
[ADR-0008](adr/0008-benchmark-methodology.md), and every figure on this page is drawn from the committed
results by one command.

## The benchmarks

| Name | What is timed | Sizes |
|---|---|---|
| `gate-h` | 10 layers of Hadamards on every qubit, a dense single-qubit gate | 4 to 20 qubits |
| `gate-rz` | 10 layers of `RZ` on every qubit, a diagonal gate | 4 to 20 qubits |
| `gate-cnot` | 10 layers of CNOTs on neighbouring pairs, a permutation | 4 to 20 qubits |
| `qft` | The quantum Fourier transform: Hadamards, controlled phases and SWAPs | 4 to 20 qubits |
| `random` | 8 layers of a random rotation per qubit and CNOTs on random pairs | 4 to 20 qubits |
| `vqe-grad` | The gradient of a transverse-field Ising energy, for a 4-layer hardware-efficient ansatz | 4 to 20 qubits |
| `qml-batch` | The gradient of a classifier's mean output over a batch of 32 inputs, with respect to its weights | 4 to 16 qubits |

The state benchmarks start with a layer of `RY` rotations whose angles are inputs, so that no compiler can work out
the answer ahead of time. Every circuit and angle is seeded, so every run and every library gets the same ones.

Each benchmark runs on these **runners**:

- `ketjet-numpy`: the NumPy backend, as `Circuit.state()` or `gradients.grad(..., method="adjoint")`. Batches are
  a Python loop.
- `ketjet-jax`: the JAX backend, compiled, with JAX's own reverse mode for gradients and `jax.vmap` for batches.
- `ketjet-jax-adjoint`: the same with `diff_method="adjoint"`, for the two gradient benchmarks.
- `ketjet-native` and `ketjet-native-1t`: the native backend (C++ kernels, ADR-0009) as `ketjet-numpy` runs it, on one thread per core and on one thread. Each result records `ketjet.native_info()`: the compiler, whether OpenMP is built in, and the thread count.
- `ketjet-native-fused` and `ketjet-jax-fused`: `ketjet-native` and `ketjet-jax` with gates fused into blocks of up to
  2 wires (`fusion=2`, ADR-0010).

And the other simulators, on the CPU (QS-1103):

| Runner | Library | Gradients | Batches | Precisions |
|---|---|---|---|---|
| `pennylane-default` | PennyLane's `default.qubit` | backprop, with autograd | a Python loop (see below) | complex128 |
| `pennylane-lightning` | `lightning.qubit`, PennyLane's C++ simulator | its adjoint method | parameter broadcasting | complex128, complex64 |
| `qiskit-aer` | Qiskit Aer's statevector simulator | none of its own: state benchmarks only | | complex128, complex64 |
| `qulacs` | Qulacs | `ParametricQuantumCircuit.backprop` | a Python loop | complex128 |

Each benchmark circuit is built once, as a ketjet circuit, and translated gate by gate into each library's own
API (`benchmarks/libraries.py`), with the same gates and angles. Each library runs with its default options
and all cores, and its circuit is built outside the timer. Every translation is checked against ketjet's
oracle before it's timed, which is what found the conventions that differ:

- Qiskit and Qulacs number qubits from the least significant bit, ketjet and PennyLane from the most.
- Qulacs's rotation gates turn the opposite way to everyone else's, so its angles and gradients are negated.
- Qiskit's default transpiler removes the QFT's final SWAPs and permutes the qubits instead, which returns a
  different state. Aer runs every benchmark gate natively, so the circuits aren't transpiled.
- `default.qubit`'s parameter broadcasting fails under autograd from 12 qubits, with "shape-mismatch for
  sum" (PennyLane 0.45.1). Its QML batch is a Python loop, as ketjet's NumPy runner's and Qulacs's are.

The libraries are pinned in their own dependency group, `bench`, which users and the normal test run never
install. CI installs it in one job and checks every translation at 3 and 4 qubits, in both precisions where a
library has them (`tests/integration/test_comparison_libraries.py`).

## How it measures

Following ADR-0008:

- **The first call is reported separately.** For JAX it includes the compilation, which can take seconds. The
  headline time is the steady state, the time of later calls.
- **Every answer is checked first.** The first call's result is compared with the NumPy backend's in complex128,
  at the test suite's tolerances. A wrong answer stops the run; it is never timed.
- **Two warm-up calls, then samples of at least 0.2 s.** Fast calls are repeated within a sample. There are 15
  samples, or 5 for a call over 10 s.
- **Each case runs in three fresh processes.** The reported time is the median of the three medians, with the
  interquartile range. The spread between the processes is stored too.
- **JAX results are synchronized** with `block_until_ready`, so a GPU's time is the time until it has finished.
- **GPU calls under 10 ms are marked dispatch-bound,** because their timings are mostly kernel launches.
- **A ratio between 0.9 and 1.1 is "no clear difference",** not a win or a loss.

## Running it

In the GPU workstation image ([GPU workstation](dev/gpu-workstation.md)), from the repository:

```bash
uv sync --group bench                              # the other simulators
uv run python -m benchmarks.run                    # everything on the CPU
uv run python -m benchmarks.run --device gpu       # the JAX runners on the GPU
uv run python -m benchmarks.run --benchmarks qft,vqe-grad --sizes 8,12 --quick
uv run python -m benchmarks.compare benchmarks/results/<file>.json   # ketjet against the others
uv run python -m benchmarks.plots                  # redraws every figure from the JSON
```

`--quick` (one process, five samples) and `--smoke` (one call, 3 qubits) are for development. They are written as
`unpublished-*.json`, which git ignores. CI runs every benchmark at 3 qubits on every pull request
(`tests/integration/test_benchmark_suite.py`), so the suite can't stop working unnoticed.

While a run is going, the machine should be plugged in and otherwise idle: no games, video or other heavy programs
(ADR-0008 D6).

### The machine's state (QS-1109)

Sprint 7's rerun was 9% slower on another day with no code change. So a published run uses the "High performance"
power plan, plugged in, with nothing else running (the PO's decision for Sprint 8), and records the machine's state.
The benchmarks run in Linux, which can't see Windows' power plan or sensors, so the readings are taken on the Windows
side, before and after the run, with the host's Python (the script needs only the standard library):

```powershell
python benchmarks/machine_state.py --out build/state-before.json
# ... the run, in the image, with --machine-state build/state-before.json --machine-state build/state-after.json
python benchmarks/machine_state.py --out build/state-after.json
```

Each reading has the power plan, the CPU's real clock (its base clock times Windows' "% Processor Performance"), its
load, and its temperature when Windows gives it (it needs admin rights; otherwise `null`). Without
`--machine-state`, a run takes one reading of its own machine. `benchmarks.compare --baseline <earlier>.json` then
warns if the power plans differ, the clocks are more than 5% apart, or the temperatures more than 10 °C apart.

## GPU capacity (2026-11-26)

How many qubits the JAX backend fits on the RTX 4060 (8 GB), measured with
`uv run python -m benchmarks.capacity --device gpu` (QS-1108). Each size runs in its own process, growing until
one runs out of memory; the full record, with the peak memory of every size, is in
`benchmarks/capacity/2026-11-26-gpu.json`.

| Workload | complex64 | complex128 | Peak memory, in copies of the state |
|---|---|---|---|
| The `random` circuit's final state | 25 qubits | 24 qubits | 8 to 9 |
| The `vqe-grad` gradient, adjoint | 25 qubits | 24 qubits | 4 to 5 |
| The `vqe-grad` gradient, backprop | 21 qubits | 20 qubits | about 170, and growing with depth |

What it shows:

- **The forward pass uses 8 to 9 states of memory,** where in-place kernels would need one or two. At 26 qubits
  in complex64 a 512 MB state asked for a 4 GB buffer. XLA keeps intermediate copies between gates; this is the
  same overhead that keeps the GPU far from its memory bandwidth (above), and it's the CUDA backend's job to
  remove (Sprints 12â€“13). plan.md Â§4.5 planned 29 and 28 qubits; it now lists these measured numbers too.
- **Adjoint fits as many qubits as the forward pass,** using about half its memory at the largest sizes.
- **Backprop is limited by depth:** it keeps every intermediate state, so at 4 layers it fits 4 qubits fewer than
  adjoint, and a deeper circuit fits fewer still. Adjoint is the method for large circuits (ADR-0007).
- **complex128 is slow on this GPU:** the RTX 4060, like other consumer cards, runs double precision at a small
  fraction of its single-precision rate. The adjoint gradient at 24 qubits took 37 s in complex128 against 2.8 s
  in complex64.

## The result files

Each run writes one JSON file, `benchmarks/results/<date>-<device>-<precision>.json`. It holds:

- `machine`: the date; the CPU, cores, memory, GPUs and NVIDIA driver; the OS, kernel and WSL version, Python, the
  git commit, the Docker image ID and every library's version; thread and device environment variables, and the
  memory cap.
- `settings`: the sample settings used, and whether they're the published ones.
- `cases`: one entry per benchmark, runner and size, with the median, quartiles, minimum, first call, gate and
  parameter counts, and every process's own samples.

- `failed`: any case that failed, with the end of its error: an exception, a wrong answer or running out of
  memory. The larger sizes of the same benchmark and runner are then skipped, and the run goes on.

A file without its machine record is rejected (`benchmarks.harness.validate`).

## Nightly regression tracking

ketjet's own speed is tracked every night with [asv](https://asv.readthedocs.io/), on GitHub's hosted runners
(`.github/workflows/nightly-benchmarks.yml`, ADR-0008 D7). The asv benchmarks, in `asv_benchmarks/`, are a
small set on the CPU: a random circuit's state and the VQE gradient, on NumPy and compiled JAX, at 12 and 16
qubits.

- **Commits are compared within one job,** with `asv continuous`: tonight's `main` against the last night's
  commit. The runner's own speed cancels out.
- **A slowdown of more than 10% is rerun once,** and if it's still there, an issue labelled `perf-regression`
  is opened with asv's comparison. The threshold drops to 5% if the runners turn out quiet enough (ADR-0008 D7).
- **The dashboard** is on this site at [/benchmarks/dashboard/](https://hasanahmed77.github.io/high-performance-differentiable-quantum-simulator/benchmarks/dashboard/), once the first
  nightly run has published it. Its history comes from hosted runners, whose machines vary from night to night,
  so a step in its lines isn't a regression by itself: regressions are judged within one job.
- **Every pull request** runs each asv benchmark once, so a broken one fails CI and not the nightly run.

To compare two commits by hand, or to measure the runners' noise, dispatch the workflow with a `base` commit.
Against a commit whose `src/` is the same, every difference it reports is noise.

## The figures

`uv run python -m benchmarks.plots` draws four figures for each published result file, into
`docs/assets/benchmarks/`, named after the file. A figure never mixes two files, so numbers from two machines or
two runs are never drawn together (ADR-0008 D6).

- `-time`: the steady-state median against qubits for every benchmark and runner, with the interquartile range,
  on log axes.
- `-speedup`: each library's time divided by ketjet's fastest runner's at the same size; above 1, ketjet is
  faster. The grey band is "no clear difference", 0.9 to 1.1.
- `-gradients`: the time of one gradient against qubits, by method: ketjet's adjoint (NumPy and JAX) and
  backprop (JAX), and each library's own.
- `-first-call`: the first call divided by the steady state. For JAX the first call includes compilation.

ketjet's lines are solid and the other libraries' dashed, and every runner has its own colour and marker. The
SVGs are deterministic, and CI checks that the committed figures are what the committed results draw
(`tests/integration/test_benchmark_plots.py`), so a figure can't go stale.

## First results (2026-11-24)

On the GPU workstation: an Intel Core i5-9600K (6 cores), 6 GB for the container, an RTX 4060 (8 GB, driver
610.88), JAX 0.12.0.1, complex128, at commit `199d1ee`. The steady-state median of three processes, in
milliseconds, at the largest size of each benchmark. The full numbers, including the first calls and every size,
are in `benchmarks/results/2026-11-24-cpu-complex128.json` and `2026-11-24-gpu-complex128.json`.

| Benchmark | Qubits | NumPy | JAX, CPU | JAX adjoint, CPU | JAX, GPU | JAX adjoint, GPU |
|---|---|---|---|---|---|---|
| `gate-h` | 20 | 2,364 | 1,042 | | 922 | |
| `gate-rz` | 20 | 1,001 | 160 | | 97 | |
| `gate-cnot` | 20 | 539 | 429 | | 281 | |
| `qft` | 20 | 1,047 | 826 | | 218 | |
| `random` | 20 | 1,842 | 862 | | 661 | |
| `vqe-grad` | 20 | 7,091 | 2,649 | 3,598 | 1,068 | 1,891 |
| `qml-batch` | 16 | 4,849 | 2,258 | 3,188 | 511 | 591 |

![Steady-state time against qubits, 2026-11-24, CPU](assets/benchmarks/2026-11-24-cpu-complex128-time.svg)

![Steady-state time against qubits, 2026-11-24, GPU](assets/benchmarks/2026-11-24-gpu-complex128-time.svg)

What they show:

- **Compiled JAX beats NumPy once it has compiled,** by 1.3 to 6.3 times at 20 qubits on the CPU and by much more
  on small circuits, where NumPy's per-gate Python overhead dominates. The first call, JAX's compilation, takes
  1 to 24 seconds, so a circuit that runs only a few times is faster on NumPy.
- **The GPU helps most where there's the most work per call:** 4.8 times NumPy for the QFT, 6.6 times for the VQE
  gradient and 9.5 times for the batched QML gradient. 26 of the 43 GPU cases take under 10 ms and are marked
  dispatch-bound.
- **Backprop is faster than adjoint** at these depths, by 1.4 times on the CPU and up to 1.8 times on the GPU.
  Adjoint's advantage is memory (ADR-0007), not time.
- **The GPU is far from its memory bandwidth.** A layer of 20 Hadamards on 20 qubits takes about 4 ms per gate on
  the RTX 4060, about 30 times longer than reading and writing the 16 MB state once. The CUDA backend
  (Sprints 12â€“13) and the roofline analysis (QS-1106) are where that gets measured and fixed.
- **Noise:** the median spread between the three processes was 1.8% on the CPU and 1.4% on the GPU. Nine CPU
  cases spread by more than 5%, all of them JAX cases, with the largest 21% (`vqe-grad`, adjoint, 16 qubits).

## SIMD kernels (2026-12-24, CPU)

QS-705's kernels, with AVX2 and FMA, on the native runners against `lightning.qubit`, Qiskit Aer and Qulacs. The machine,
image, library versions and setup are as in the gate fusion run below, at commit `c5a53ab`, all in complex128. The
57-minute run's readings are 4,416 and 4,470 MHz, with 1% and 0% load. The other libraries' times are within 12% of that
run's (median 0.3%), so the two can be compared, and no case's processes disagree by more than 25%. `default.qubit` and ketjet's NumPy
and JAX runners don't use these kernels and weren't rerun. The full numbers are in
`benchmarks/results/2026-12-24-simd-cpu-complex128.json`.

| Benchmark | Qubits | Native, no fusion, ms | Native, fused, ms | `lightning.qubit` | Qiskit Aer | Qulacs |
|---|---|---|---|---|---|---|
| `gate-h` | 20 | 251 | 28.6 | 240: fused **8.4x faster** | 20: fused 1.4x slower | 244: fused **8.5x faster** |
| `gate-rz` | 20 | 258 | 28.7 | 244: fused **8.5x faster** | 97: fused **3.4x faster** | 222: fused **7.7x faster** |
| `gate-cnot` | 20 | 92 | 76 | 98: fused **1.3x faster** | 70: no clear difference | 85: fused **1.1x faster** |
| `qft` | 20 | 113 | 125 | 188: fused **1.5x faster** | 144: fused **1.1x faster** | 197: fused **1.6x faster** |
| `random` | 20 | 250 | 97 | 242: fused **2.5x faster** | 116: fused **1.2x faster** | 229: fused **2.4x faster** |
| `vqe-grad` | 20 | 1,812 | 1,204 | 1,810: fused **1.5x faster** | no gradients | 1,845: fused **1.5x faster** |
| `qml-batch` | 16 | 317 | 403 | 366: no clear difference | no gradients | 469: fused **1.2x faster** |

![Each library's time over ketjet's, 2026-12-24, SIMD, CPU, complex128](assets/benchmarks/2026-12-24-simd-cpu-complex128-speedup.svg)

![Steady-state time against qubits, 2026-12-24, SIMD, CPU, complex128](assets/benchmarks/2026-12-24-simd-cpu-complex128-time.svg)

![Gradient time by method, 2026-12-24, SIMD, CPU, complex128](assets/benchmarks/2026-12-24-simd-cpu-complex128-gradients.svg)

**What SIMD gains, by size.** The scalar kernels' time over the SIMD kernels', on native without fusion with 6 threads,
and on one thread at the largest size:

| Benchmark | 8 qubits | 12 | 16 | 20 | Largest size, 1 thread |
|---|---|---|---|---|---|
| `gate-h` | 1.02 | 2.12 | 3.10 | 1.06 | 3.14 |
| `gate-rz` | 1.01 | 1.33 | 1.66 | 1.02 | 2.26 |
| `gate-cnot` | 1.08 | 1.81 | 2.29 | 1.47 | 4.56 |
| `qft` | 1.04 | 1.26 | 1.54 | 1.31 | 2.51 |
| `random` | 1.10 | 1.74 | 2.26 | 1.14 | 3.38 |
| `vqe-grad` | 1.03 | 1.52 | 1.79 | 1.07 | 2.17 |
| `qml-batch` | 1.03 | 1.76 | 2.59 | | 4.52 |

What it shows:

- **Goal G3's `lightning.qubit` half is met on all seven benchmarks,** for the first time. Native with fusion is faster on
  the six 20-qubit benchmarks and 1.1 times slower on `qml-batch` at 16 qubits, inside the 1.5 times G3 allows. The
  other half, beating `default.qubit`, was met in the fusion run, by at least 4.8 times.
- **`qml-batch` is no longer a loss, but fusion now hurts it.** Without fusion, native takes 317 ms, 1.2 times faster than
  `lightning.qubit`; with fusion, 403. The cost table that decides what to merge was measured on the scalar kernels
  (ADR-0010 D4). Retuning it is part of QS-806.
- **SIMD helps while the state fits in the processor's cache.** At 20 qubits on 6 threads, reading and writing memory is the
  limit, so most benchmarks gain little. CNOTs and controlled phases touch only part of the state, so they still gain.
- **One thread now does much of the work of six.** `gate-cnot` at 20 qubits takes 119 ms on one thread and 92 ms on six.
- **Still losing:** Aer is 1.4 times faster on `gate-h`. `lightning.qubit` is 1.8 times faster on `qml-batch` at 12 qubits
  and 1.1 times faster on `vqe-grad` at 12, against native with fusion. Qulacs is faster than ketjet's native
  backend on every benchmark up to 12 qubits, and on most at 16.
- **Small circuits gain nothing.** Up to 8 qubits, Python's cost per gate is nearly all the time.
- **Noise:** for the 58 cases over 20 ms, the median spread between the three processes was 1.9%, and 8 spread by more
  than 5%. The largest was 24%, `gate-h` on native with fusion at 20 qubits.

## Gate fusion (2026-12-24, CPU)

Sprint 10's demo: gate fusion on and off, on the native and JAX backends, against the same simulators as before.
The `-fused` runners use `fusion=2`; fusion is off by default. The machine, image and library versions are as in the
2026-11-26 run below, at commit `1df4926`, all in complex128, under the "High performance" power plan with nothing else
running. The 169-minute run's readings are 4,340 and 4,318 MHz, with 4% and 14% load. The full numbers are in
`benchmarks/results/2026-12-24-cpu-complex128.json`.

**Two reruns.** Something on the host disturbed `gate-h` and `gate-rz` in the first run: Qulacs' three processes
spread by 112% at 20 qubits, and `default.qubit` took 1.5 times its Sprint 9 time. Both benchmarks were
rerun for every runner the next day. That rerun had one disturbed case of its own, plain native on `gate-h` at 20
qubits: 675 ms, against 265 ms in the first run. So `gate-h` at 16 and 20 qubits was run once more for every runner, with
`vqe-grad` at 4 and 12 qubits, where `lightning.qubit`'s processes had disagreed by more than 25%. Each rerun's cases
replace the earlier ones, whichever was faster, and the file's `reruns` entry records why. No published case's
processes disagree by more than 25%.

| Benchmark | Qubits | Native, no fusion, ms | Native, fused, ms | `default.qubit` | `lightning.qubit` | Qiskit Aer | Qulacs |
|---|---|---|---|---|---|---|---|
| `gate-h` | 20 | 266 | 29.3 | 1,501: fused **51x faster** | 241: fused **8.2x faster** | 20: fused 1.5x slower | 236: fused **8.0x faster** |
| `gate-rz` | 20 | 263 | 29.9 | 1,584: fused **53x faster** | 242: fused **8.1x faster** | 101: fused **3.4x faster** | 225: fused **7.5x faster** |
| `gate-cnot` | 20 | 135 | 117 | 564: fused **4.8x faster** | 103: fused 1.1x slower | 72: fused 1.6x slower | 86: fused 1.4x slower |
| `qft` | 20 | 148 | 147 | 1,937: fused **13x faster** | 186: fused **1.3x faster** | 146: no clear difference | 203: fused **1.4x faster** |
| `random` | 20 | 286 | 133 | 1,716: fused **13x faster** | 242: fused **1.8x faster** | 120: no clear difference | 227: fused **1.7x faster** |
| `vqe-grad` | 20 | 1,945 | 1,301 | 8,552: fused **6.6x faster** | 1,863: fused **1.4x faster** | no gradients | 1,866: fused **1.4x faster** |
| `qml-batch` | 16 | 822 | 686 | 5,048: fused **7.4x faster** | 364: fused 1.9x slower | no gradients | 471: fused 1.5x slower |

![Each library's time over ketjet's, 2026-12-24, CPU, complex128](assets/benchmarks/2026-12-24-cpu-complex128-speedup.svg)

![Steady-state time against qubits, 2026-12-24, CPU, complex128](assets/benchmarks/2026-12-24-cpu-complex128-time.svg)

![Gradient time by method, 2026-12-24, CPU, complex128](assets/benchmarks/2026-12-24-cpu-complex128-gradients.svg)

![First call over steady state, 2026-12-24, CPU, complex128](assets/benchmarks/2026-12-24-cpu-complex128-first-call.svg)

**What fusion gains, by size.** The time without fusion over the time with it, on the native backend with 6 threads;
below 1, fusion is slower:

| Benchmark | 4 qubits | 8 | 12 | 16 | 20 |
|---|---|---|---|---|---|
| `gate-h` | 0.69 | 0.81 | 2.27 | 4.10 | 9.05 |
| `gate-rz` | 1.63 | 1.69 | 2.35 | 2.69 | 8.79 |
| `gate-cnot` | 0.75 | 0.86 | 0.98 | 1.04 | 1.16 |
| `qft` | 0.76 | 0.86 | 0.92 | 0.99 | 1.00 |
| `random` | 0.96 | 0.89 | 1.25 | 1.41 | 2.16 |
| `vqe-grad` | 0.91 | 0.85 | 1.05 | 1.16 | 1.50 |
| `qml-batch` | 0.82 | 0.78 | 1.01 | 1.20 | |

**Goal G3** asks for ketjet to be faster than `default.qubit` on every suite benchmark at 20 qubits or more, and
within 1.5 times of `lightning.qubit`. Native with fusion, over `lightning.qubit`:

| Benchmark | Over `lightning.qubit` | G3 |
|---|---|---|
| `gate-h` | 0.12 | met: ketjet is faster |
| `gate-rz` | 0.12 | met: ketjet is faster |
| `gate-cnot` | 1.13 | met, but still slower |
| `qft` | 0.79 | met: ketjet is faster |
| `random` | 0.55 | met: ketjet is faster |
| `vqe-grad` | 0.70 | met: ketjet is faster |
| `qml-batch` (16 qubits) | 1.88 | **not met** |

What it shows:

- **At 20 qubits, native with fusion beats `lightning.qubit` on five of six benchmarks.** Without fusion, in Sprint 9, it
  beat it on one, the QFT. The exception is CNOT layers, where it's 1.1 times slower.
- **The batched QML gradient still misses G3,** at 1.9 times slower than `lightning.qubit` (2.4 in Sprint 9). Native still
  runs a batch one circuit after another. Native batching is QS-710, in Sprint 11.
- **The VQE gradient went from 1.3 times slower than `lightning.qubit` to 1.4 times faster, but only at 20 qubits.** At 16
  qubits `lightning.qubit` is still 1.6 times faster, and Qulacs 2.3 times.
- **Part of that gain needs no fusion.** QS-805's gradient makes fewer passes over the state, so `vqe-grad` without fusion
  went from 2,631 to 1,945 ms.
- **Aer still leads on two gate layers:** 1.5 times on `gate-h` and 1.6 times on `gate-cnot`, against 12.9 and 1.7 in
  Sprint 9. On `random` its lead went from 2.6 times to 1.1, just inside "no clear difference". Fused native is 3.4 times faster than Aer on `gate-rz`.
- **Fusion gains least where the gates are already cheap.** A CNOT and a controlled phase touch only part of the state, so
  the cost rule (ADR-0010 D4) merges few of them: 1.16 times on `gate-cnot`, and nothing on the QFT.
- **On small circuits, fusion makes native slower,** by up to 1.5 times at 4 and 8 qubits. Building the blocks' matrices
  takes longer than the passes they save. That's why it's off by default. Choosing it per size is QS-806.
- **Below about 12 qubits, use JAX or Qulacs.** Native's Python cost per gate dominates there. Compiled JAX runs the 4-qubit
  VQE gradient in 0.12 ms, against native's 3.0.
- **JAX gains too:** 9.7 times on `gate-h`, 2.2 on `random`, 1.5 on `vqe-grad` and 2.2 on `qml-batch`, at the largest sizes.
  It gains nothing on the QFT.
- **Native is sensitive to other work on the machine.** It splits each gate evenly over the cores and waits for the slowest,
  so one busy core slows every gate. In the disturbed case above that made it 2.5 times slower, while the single-threaded
  runner didn't change.
- **Noise:** for the 126 cases over 20 ms, the median spread between the three processes was 1.8%, and 21 spread by more
  than 5%. The largest was 22%, `default.qubit`'s VQE gradient at 16 qubits.

## The native backend against the other simulators (2026-12-15, CPU)

Sprint 9's demo: ketjet 0.3.0, with QS-706's specialized kernels and QS-707's adjoint gradients in C++, against
PennyLane's `default.qubit` and `lightning.qubit`, Qiskit Aer and Qulacs, in one session. The machine, image and
library versions are as in the 2026-11-26 run below, at commit `e387013`, all in complex128. The machine followed
the PO's steady setup: the "High performance" power plan, plugged in, nothing else running. The 138-minute run's
readings agree, at 4,346 and 4,316 MHz with 8% and 4% load. The full numbers are in
`benchmarks/results/2026-12-15-cpu-complex128.json`.

**A rerun.** Something on the host slowed the 6-thread native runner's `random` cases during the run: 791 ms at
20 qubits, against 267 to 271 ms in quick reruns, and a 2.0 spread between processes at 16 qubits. The
native runner splits every gate evenly across all six cores and waits for the slowest, so a background task
that takes one core slows the whole gate; single-threaded libraries barely notice. `gate-h` and `random` were
rerun for every runner the same afternoon, in the same setup (4,453 and 4,411 MHz, 1% and 8% load), and the
rerun's cases replace the first run's. The file's `reruns` entry records this. In the rerun, the other 78 cases
agreed with the first run (median ratio 1.00, 68 of 80 within 5%), and `random` with 6 threads came out at
308 ms.

| Benchmark | Qubits | ketjet native, ms | `default.qubit` | `lightning.qubit` | Qiskit Aer | Qulacs |
|---|---|---|---|---|---|---|
| `gate-h` | 20 | 276 | 1,526: native **5.5x faster** | 273: no clear difference | 21: native 12.9x slower | 235: native 1.2x slower |
| `gate-rz` | 20 | 263 (JAX: 170) | 1,532: native **5.8x faster** | 264: no clear difference | 102: native 2.6x slower | 222: native 1.2x slower |
| `gate-cnot` | 20 | 134 | 577: native **4.3x faster** | 104: native 1.3x slower | 80: native 1.7x slower | 85: native 1.6x slower |
| `qft` | 20 | 145 | 1,860: native **12.8x faster** | 203: native **1.4x faster** | 156: no clear difference | 192: native **1.3x faster** |
| `random` | 20 | 308 | 1,821: native **5.9x faster** | 253: native 1.2x slower | 118: native 2.6x slower | 246: native 1.3x slower |
| `vqe-grad` | 20 | 2,631 | 8,585: native **3.3x faster** | 1,967: native 1.3x slower | no gradients | 2,021: native 1.3x slower |
| `qml-batch` | 16 | 902 | 5,296: native **5.9x faster** | 384: native 2.4x slower | no gradients | 470: native 1.9x slower |

![Each library's time over ketjet's, 2026-12-15, CPU, complex128](assets/benchmarks/2026-12-15-cpu-complex128-speedup.svg)

![Steady-state time against qubits, 2026-12-15, CPU, complex128](assets/benchmarks/2026-12-15-cpu-complex128-time.svg)

![Gradient time by method, 2026-12-15, CPU, complex128](assets/benchmarks/2026-12-15-cpu-complex128-gradients.svg)

![First call over steady state, 2026-12-15, CPU, complex128](assets/benchmarks/2026-12-15-cpu-complex128-first-call.svg)

**Goal G3** asks for ketjet to be faster than `default.qubit` on every suite benchmark at 20 qubits or more,
and within 1.5 times of `lightning.qubit`, published either way:

| Benchmark | Native over `lightning.qubit` | G3 |
|---|---|---|
| `gate-h` | 1.01 | met |
| `gate-rz` | 0.99 | met |
| `gate-cnot` | 1.29 | met |
| `qft` | 0.72 | met: native is faster |
| `random` | 1.22 | met |
| `vqe-grad` | 1.34 | met |
| `qml-batch` (16 qubits) | 2.35 | **not met** |

What it shows:

- **G3 is met on six of seven benchmarks, and missed on `qml-batch`.** Native beats `default.qubit` on every
  benchmark, by 3.3 to 12.8 times. The batched QML gradient is 2.4 times slower than `lightning.qubit`: native
  runs a batch as one circuit after another, where `lightning.qubit` batches inside C++. Native batching is the
  open PO decision from Sprint 9's planning (suggested for Sprint 11).
- **The QFT is fastest on native,** 1.4 times faster than `lightning.qubit` and level with Aer. QS-706's
  controlled and diagonal kernels make each controlled phase touch only a quarter of the state.
- **Against Sprint 8's run (2026-12-13), with the same machine state,** native's QFT went from 404 to 145 ms,
  CNOT layers from 206 to 134 ms, the VQE gradient from 6,999 to 2,631 ms and the batched QML gradient from
  4,358 to 902 ms. `benchmarks.compare --baseline` finds the two runs' machine states match.
- **Gradients now use the native kernels** (QS-707): `vqe-grad` is 2.7 times faster than NumPy and speeds up
  1.9 times on 6 threads, where Sprint 8's didn't speed up at all.
- **Aer's lead on gate layers is still gate fusion,** most of all on `gate-h`, where ten layers of Hadamards
  cancel in pairs. Fusion is v0.4.0's work. Aer is also 2.6 times faster on `random` and `gate-rz`.
- **JAX is still ketjet's fastest runner on `gate-rz`** (170 ms against native's 263), because it fuses the
  phases into one pass.
- **Threads:** 6 threads are 3.2 to 4.1 times faster than one on circuits, and 2.5 times on `gate-rz`, which
  is limited by memory bandwidth.
- **Noise:** for the 105 cases over 20 ms, the median spread between the three processes was 2.2%, and 23
  spread by more than 5%. The largest was 33%, `default.qubit`'s QFT at 16 qubits. Below 20 ms the timer's
  resolution and the OS matter more.

## The native backend (2026-12-13, CPU)

Sprint 8's demo: the new C++ `native` backend (ADR-0009) against NumPy and JAX, on the same i5-9600K and image
as above, at commit `5c5cc08`, all in complex128. `ketjet-native` uses all 6 cores and `ketjet-native-1t` one.
The machine followed the PO's steady setup: the "High performance" power plan, plugged in, nothing else
running. QS-1109's readings, taken before and after the 95-minute run, agree: 4,376 MHz with 2-3% load both
times (no temperature, since that needs an administrator). The full numbers are in
`benchmarks/results/2026-12-13-cpu-complex128.json`.

| Benchmark | Qubits | NumPy, ms | JAX, ms | native, ms | native over NumPy | native over JAX | 6 threads over 1 |
|---|---|---|---|---|---|---|---|
| `gate-h` | 20 | 2,193 | 1,099 | 308 | **7.1x faster** | **3.6x faster** | 2.9x |
| `gate-rz` | 20 | 1,078 | 167 | 319 | **3.4x faster** | 1.9x slower | 2.8x |
| `gate-cnot` | 20 | 557 | 488 | 206 | **2.7x faster** | **2.4x faster** | 4.0x |
| `qft` | 20 | 1,003 | 833 | 404 | **2.5x faster** | **2.1x faster** | 4.3x |
| `random` | 20 | 1,759 | 863 | 333 | **5.3x faster** | **2.6x faster** | 3.7x |
| `vqe-grad` | 20 | 7,055 | 2,612 | 6,999 | 1.0x | 2.7x slower | 1.0x |
| `qml-batch` | 16 | 3,824 | 2,249 | 4,358 | 1.1x slower | 1.9x slower | 1.2x |

![Steady-state time against qubits, 2026-12-13, CPU, complex128](assets/benchmarks/2026-12-13-cpu-complex128-time.svg)

![Gradient time by method, 2026-12-13, CPU, complex128](assets/benchmarks/2026-12-13-cpu-complex128-gradients.svg)

![First call over steady state, 2026-12-13, CPU, complex128](assets/benchmarks/2026-12-13-cpu-complex128-first-call.svg)

What it shows:

- **On circuits, native is now ketjet's fastest CPU backend:** 2.5 to 7.1 times NumPy and 2.1 to 3.6 times
  compiled JAX at 20 qubits, with plain C++ loops and no SIMD yet. Against Sprint 7's other simulators it is
  still behind: `lightning.qubit` took 205 ms for the QFT and 268 ms for the random circuit, against native's
  404 and 333. Goal G3, within 1.5 times of `lightning.qubit`, is Sprint 9's.
- **JAX still wins on diagonal gates** (`gate-rz`), because it fuses the phases into one pass. Native applies
  each `RZ` as a dense 2x2 matrix. Specialized diagonal kernels are QS-706 (Sprint 9).
- **Gradients don't use the native kernels yet.** `vqe-grad` and `qml-batch` run at NumPy's speed and don't
  speed up with threads, because the gradient methods and batched states still go through NumPy. That's
  expected for this sprint; it's the backlog's next step after the kernels.
- **Threads:** 6 threads are 3.7 to 4.3 times faster than one on the QFT, the random circuit and CNOT layers,
  which meets QS-704's target of 3 times at 20+ qubits. Layers of single-qubit gates (`gate-h`, `gate-rz`)
  reach 2.8 to 2.9 times: they're limited by memory bandwidth, not arithmetic, so more cores help less.
- **On one thread, native loses to NumPy** on the QFT (0.6x) and CNOT layers (0.7x), where NumPy's diagonal and
  permutation kernels avoid the dense matrix product native does. Threads more than make up for it.
- **Compared with Sprint 7's run** (2026-11-26), NumPy and JAX, whose code didn't change, came out 8% faster
  (median of 77 cases), with 20 of 77 within 5%. Sprint 7's run has no machine-state readings, so this can't
  say why; the likely cause is the power plan, since the PC's everyday plan is Balanced. From this run on, every
  result carries its readings, and `benchmarks.compare --baseline` warns when two runs' machines differ.
- **Noise:** the median spread between the three processes was 2.6%, higher than Sprint 7's 1.6%; 33 of 145
  cases spread by more than 5%, the largest 15% (`qft`, JAX, 12 qubits). 21 of the 33 take under 20 ms, where
  the timer's resolution and the OS matter most.

## Against the other simulators (2026-11-26, CPU)

The same machine and image as above, at commit `73a0669`, with PennyLane 0.45.1, `pennylane-lightning` 0.45.0,
Qiskit 2.6.2 with Aer 0.18.4, and Qulacs 0.6.14. Every library ran in the same session, one case after another,
all in complex128. The table shows ketjet's fastest runner (always compiled JAX here) against each library at the
largest size. The full numbers are in `benchmarks/results/2026-11-26-cpu-complex128.json` and
`2026-11-26-cpu-complex64.json`, and the table is regenerated with
`uv run python -m benchmarks.compare <file>` (`--all-sizes` for every size).

| Benchmark | Qubits | ketjet, ms | `default.qubit` | `lightning.qubit` | Qiskit Aer | Qulacs |
|---|---|---|---|---|---|---|
| `gate-h` | 20 | 1,132 | 1,591: ketjet **1.4x faster** | 266: ketjet 4.3x slower | 22: ketjet **52x slower** | 243: ketjet 4.7x slower |
| `gate-rz` | 20 | 172 | 1,549: ketjet **9.0x faster** | 271: ketjet **1.6x faster** | 105: ketjet 1.6x slower | 225: ketjet **1.3x faster** |
| `gate-cnot` | 20 | 465 | 606: ketjet **1.3x faster** | 107: ketjet 4.3x slower | 72: ketjet 6.5x slower | 83: ketjet 5.6x slower |
| `qft` | 20 | 894 | 1,987: ketjet **2.2x faster** | 205: ketjet 4.4x slower | 156: ketjet 5.7x slower | 199: ketjet 4.5x slower |
| `random` | 20 | 934 | 1,731: ketjet **1.9x faster** | 268: ketjet 3.5x slower | 122: ketjet 7.7x slower | 228: ketjet 4.1x slower |
| `vqe-grad` | 20 | 2,841 | 11,746: ketjet **4.1x faster** | 2,002: ketjet 1.4x slower | no gradients | 1,927: ketjet 1.5x slower |
| `qml-batch` | 16 | 2,447 | 6,113: ketjet **2.5x faster** | 398: ketjet 6.1x slower | no gradients | 485: ketjet 5.0x slower |

![Each library's time over ketjet's, 2026-11-26, CPU, complex128](assets/benchmarks/2026-11-26-cpu-complex128-speedup.svg)

![Steady-state time against qubits, 2026-11-26, CPU, complex128](assets/benchmarks/2026-11-26-cpu-complex128-time.svg)

![Gradient time by method, 2026-11-26, CPU, complex128](assets/benchmarks/2026-11-26-cpu-complex128-gradients.svg)

![First call over steady state, 2026-11-26, CPU, complex128](assets/benchmarks/2026-11-26-cpu-complex128-first-call.svg)

What it shows:

- **ketjet loses on the CPU, as expected.** At the largest sizes it is clearly slower in 17 of 26 comparisons,
  and in 53 of 127 across all sizes. The compiled C++ simulators are 1.4 to 7.7 times faster on most circuits.
  ketjet's own compiled backend is Sprint 8's work (goal G3), and these are the numbers it has to beat.
- **ketjet beats `default.qubit` everywhere** at 20 qubits, by 1.3 to 9 times, and it wins on diagonal gates
  (`gate-rz`) against `lightning.qubit` and Qulacs: JAX fuses the phases.
- **Qiskit Aer's lead on gate layers comes from gate fusion.** It merges neighbouring gates before it
  simulates, which is on by default. Ten layers of Hadamards, which cancel in pairs, become almost nothing, so it
  is 52 times faster there. Its lead on the QFT and random circuits, 5.7 and 7.7 times, is the more honest
  measure.
- **On small circuits ketjet's JAX runner is often fastest,** because it has the least overhead per call: for
  `vqe-grad` it is 34 times faster than `lightning.qubit` at 4 qubits, and `lightning.qubit` overtakes it
  between 12 and 16 qubits. Qulacs, which has the least overhead of all, overtakes it at 8 qubits, and is faster
  at every size on every state benchmark except `gate-rz` at 20 qubits.
- **In complex64** (`lightning.qubit` and Aer only), ketjet is slower in all 12 comparisons, by 1.2 to 7.5
  times, and by 28 times for Aer on `gate-h`.

**Noise and a rerun.** The median spread between the three processes was 1.6% in complex128 and 1.8% in
complex64. ADR-0008 asks for a rerun of the headline cases on another day to land within 5%. ketjet's cases
from 2026-11-24 were rerun in this session, and they came out **9% slower** (median), with only 8 of 77 within
5%. ketjet's code didn't change between the two runs, and the JAX cases slowed as much as the NumPy ones, so the
machine itself ran slower; the first run was in the evening, this one overnight. Comparisons within one run, like
the table above, are unaffected, but numbers from different days shouldn't be compared until the machine's
state (its power mode, CPU clock and temperature) is recorded and held steady.

## Against the other simulators (2026-11-29, GPU)

The RTX 4060 (8 GB, driver 610.88), in the same image, at commit `76833b3` plus this change's runner code, with
`pennylane-lightning-gpu` 0.45.0 (cuStateVec 1.6) and `qiskit-aer-gpu` 0.18.4. The GPU libraries need NVIDIA's
cuQuantum, which isn't in the lockfile, so they were installed by hand in a throwaway environment on the GPU
workstation and run by hand (ADR-0007 D5); the GPU is never reachable from CI. The full numbers are in
`benchmarks/results/2026-11-29-gpu-complex128.json` and `2026-11-29-gpu-complex64.json`.

| Benchmark | Qubits | ketjet, complex64, ms | `lightning.gpu` | Aer GPU | ketjet, complex128, ms | `lightning.gpu` | Aer GPU |
|---|---|---|---|---|---|---|---|
| `gate-h` | 20 | 48.9 | 69.8: ketjet **1.4x faster** | 13.9: ketjet 3.5x slower | 1,005 | 86.0: ketjet 11.7x slower | 20.4: ketjet **49x slower** |
| `gate-rz` | 20 | 6.7 | 71.5: ketjet **10.7x faster** | 19.7: ketjet **3.0x faster** | 106 | 82.2: ketjet 1.3x slower | 24.9: ketjet 4.2x slower |
| `gate-cnot` | 20 | 17.9 | 63.5: ketjet **3.6x faster** | 13.4: ketjet 1.3x slower | 314 | 72.8: ketjet 4.3x slower | 21.2: ketjet 14.8x slower |
| `qft` | 20 | 19.3 | 75.0: ketjet **3.9x faster** | 35.5: ketjet **1.8x faster** | 237 | 89.8: ketjet 2.6x slower | 36.1: ketjet 6.6x slower |
| `random` | 20 | 37.5 | 74.5: ketjet **2.0x faster** | 31.4: ketjet 1.2x slower | 722 | 91.8: ketjet 7.9x slower | 34.2: ketjet 21x slower |
| `vqe-grad` | 20 | 106.7 | 121.8: ketjet **1.1x faster** | no gradients | 1,165 | 222.1: ketjet 5.2x slower | no gradients |
| `qml-batch` | 16 | 143.6 | 816.4: ketjet **5.7x faster** | no gradients | 557 | 884.7: ketjet **1.6x faster** | no gradients |

![Each library's time over ketjet's, 2026-11-29, GPU, complex64](assets/benchmarks/2026-11-29-gpu-complex64-speedup.svg)

![Each library's time over ketjet's, 2026-11-29, GPU, complex128](assets/benchmarks/2026-11-29-gpu-complex128-speedup.svg)

![Steady-state time against qubits, 2026-11-29, GPU, complex64](assets/benchmarks/2026-11-29-gpu-complex64-time.svg)

![Gradient time by method, 2026-11-29, GPU, complex64](assets/benchmarks/2026-11-29-gpu-complex64-gradients.svg)

What it shows:

- **In complex64, ketjet's JAX backend holds its own on the GPU.** At the largest sizes it is clearly slower in
  only 3 of 12 comparisons, all against Aer (1.2 to 3.5 times), and in 3 of 59 across all sizes. It is faster
  than `lightning.gpu` everywhere.
- **In complex128 it loses almost everywhere,** in 11 of 12 at the largest sizes, by up to 49 times. The RTX 4060
  runs double precision at a small fraction of its single-precision rate, and ketjet's XLA kernels feel that far
  more than the libraries' hand-written ones: ketjet's own times grow 4 to 20 times from complex64 to
  complex128, the libraries' by less than 2. This is the same gap as in the GPU capacity numbers below, and it's
  the CUDA backend's job (Sprints 12â€“13).
- **`lightning.gpu` costs about 50 ms a call, whatever the size.** Even at 4 qubits it takes 50 to 60 ms, so up
  to 20 qubits its times mostly measure that overhead, and ketjet beats it by 15 to 45 times on small circuits.
  Aer's overhead is 2 to 7 ms.
- **Aer's lead on gate layers is again gate fusion,** as on the CPU: `gate-h`'s cancelling Hadamards cost it
  almost nothing.
- **Fairness:** the libraries' calls return the state (or gradient) to host memory, because that's what their
  APIs give; ketjet's stays on the GPU. At 20 qubits that copy is 8 to 16 MB, about a millisecond, which doesn't
  change any of the comparisons above.

**Noise.** The median spread between the three processes was 2.9% in complex128. 45 of the complex128 cases and
54 of the complex64 ones are marked `dispatch_bound` (under the dispatch threshold), mostly the small sizes,
where the numbers measure call overhead rather than simulation.
