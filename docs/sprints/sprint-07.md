# Sprint 07: Benchmarks and the first performance report

| | |
|---|---|
| **Status** | Done. Plan approved by the PO by merging it (#159) |
| **Finished** | 2026-11-30 |
| **Started** | 2026-11-24 |
| **Milestone** | `Sprint 07 – Benchmarks and first performance report` |
| **Sprint goal** | Honest, reproducible numbers against the competition: one command runs a benchmark suite under ADR-0008, compares ketjet with `default.qubit`, `lightning.qubit`, Qiskit Aer and Qulacs on the same circuits and the same machine, and regenerates every plot, including the ones where ketjet loses. A nightly asv job catches regressions. |

## Sprint backlog

| ID | Story | Pts | Depends on | PR |
|---|---|---|---|---|
| QS-1102 | Benchmark suite and harness: single-gate throughput, QFT, random circuits, a VQE ansatz with gradients, batched QML; JSON results committed | 5 | ADR-0008 | #161 |
| QS-1103 | Comparisons with `default.qubit`, `lightning.qubit`, Qiskit Aer and Qulacs on the CPU; `lightning.gpu` and Aer on the GPU, run by hand | 5 | QS-1102 | #162 (CPU), #163 (GPU) |
| QS-1104 | Plots regenerated from the JSON by one command: time against qubits, speedup, gradient cost | 3 | QS-1102 | #164 |
| QS-1105 | Nightly asv regression tracking, a published dashboard, and an issue opened on a regression over 10% | 3 | n/a | #167 |
| QS-407 | VQE H₂ example converges to the known energy (re-estimated from 2, see below) | 0 | n/a | none: #36 closed on the existing test |
| QS-1108 | **New, stretch:** how many qubits the JAX backend fits on the RTX 4060, for each gradient method and precision | 2 | QS-1102 | #168 |
| | **Total** | **18** (16 committed + 2 stretch) | | |

**Capacity.** Mean throughput over seven sprints is 20.9 points. The 16 committed points leave room for running the
benchmarks themselves, which takes machine time more than coding time, and for the GPU comparisons by hand.

**Re-estimate.** **QS-407, 2 → 0.** Its acceptance is already met: `tests/integration/test_vqe_h2.py` reaches the
FCI energy of H₂ with adjoint on NumPy and backprop on JAX, and Sprint 6's demo did it for 64 starting points on the
GPU. The story closes with that evidence and no new code.

**New story, QS-1108 (stretch).** The Sprint 6 review found that the GPU adjoint uses about 12.5 states at 18
qubits, so plan.md §4.5's limits (27 qubits in complex64, 26 in complex128, on 8 GB) are unverified. QS-1108 finds
the largest circuit that runs for adjoint and backprop in both precisions, and corrects §4.5 with the measured
numbers.

**Spike (2026-11-24).** `pennylane-lightning` 0.45, `qiskit-aer` 0.18.4 and `qulacs` 0.6.14 install together with
PennyLane 0.45.1 and NumPy 2.5.5 on Python 3.13 in the `ketjet-gpu` image, and give the same expectation value on a
3-qubit test circuit. Qulacs's `RY` turns the opposite way to PennyLane's, so every translated circuit is checked
against ketjet's oracle before it's timed (ADR-0008 D1). `qulacs-gpu` hasn't had a release since 2022, so it's left
out.

**Sequencing.** QS-1102 first: the harness, the circuits and the JSON format that everything else reads. Then
QS-1103 adds the other libraries to the same harness, and QS-1104 draws the plots from its JSON. QS-1105 is
independent and can go in while another PR waits on CI. QS-1108 last, at the workstation. One story PR in review at
a time (Sprint 6 retro).

**Scope changes in this plan (for PO approval):**

- **All benchmarks run on the workstation, in the `ketjet-gpu` image.** plan.md planned a Mac for the CPU numbers,
  and there is no Mac. The JSON records the CPU, GPU, driver, library versions and thread settings (ADR-0008 D6).
  The PC should be otherwise idle while a benchmark runs.
- **The GPU comparisons are run by hand,** like every GPU test (ADR-0007 D5, amended): `lightning.gpu` and
  `qiskit-aer-gpu`. They need NVIDIA's cuQuantum and CUDA libraries, a large download, so they stay out of the
  lockfile and are installed in a throwaway environment in the container, after the PO approves the download.
- **Qulacs on the CPU only,** because `qulacs-gpu` is abandoned.
- **The comparison libraries go in their own `bench` dependency group,** with matplotlib and asv, so they never
  reach users or the normal test run.
- **`make plots` becomes `uv run python -m benchmarks.plots`.** The repository has no Makefile, and Windows has no
  `make`.
- **The regression threshold is 10%, not 5%,** as already approved in ADR-0008 D7. It drops to 5% if hosted-runner
  noise turns out to be 2.5% or less.
- **The asv dashboard is published on the existing docs site** (GitHub Pages), under `/benchmarks/`. Its history
  comes from hosted runners, whose machines vary, so the page says that regressions are judged by `asv continuous`
  within one job, not by the dashboard's line.

## Test plan

| ID | Verification |
|---|---|
| QS-1102 | The harness refuses to time a circuit whose result disagrees with the NumPy oracle; warm-up, sample counts and process isolation follow ADR-0008 D1–D3 (a test reads the harness's settings); the JSON validates against a schema; **can't rot:** CI runs every benchmark at a tiny size on every PR |
| QS-1103 | Every library's result equals the oracle on every benchmark circuit at small sizes, in both precisions where the library has them; the results table lists where ketjet loses, with the ratio; the GPU runs' output is pasted into the PR |
| QS-1104 | The plot command regenerates every figure from the committed JSON; a test runs it on a small fixture |
| QS-1105 | `asv run --quick` in CI on every PR; the nightly workflow runs only on `schedule` and `workflow_dispatch` (a test reads the workflow); a deliberately slowed branch, dispatched by hand, opens an issue; the dashboard is reachable on the docs site |
| QS-407 | The existing `tests/integration/test_vqe_h2.py` |
| QS-1108 | The largest qubit count that fits, for adjoint and backprop in complex64 and complex128, measured on the RTX 4060 and written into plan.md §4.5 |
| Sprint | **Integration:** one command, run on a clean checkout in the image, regenerates the JSON and every plot. **Report:** the first numbers, with the hardware record, on the docs site |

## Demo

The first comparison plots, from one command:

```bash
uv run python -m benchmarks.run --suite all    # writes benchmarks/results/<date>.json
uv run python -m benchmarks.plots              # redraws every figure from the JSON
```

And a table of where ketjet loses. The expected answer is "often, on the CPU": `lightning.qubit` is compiled C++,
and ketjet's own native backend is Sprint 8's work (goal G3). The numbers show by how much, and where JAX's
compilation or batching closes the gap.

## Actions needed from the PO

1. ~~**Approve this plan**~~: done, by merging it.
2. ~~**Let the nightly asv job write to the repository**~~: done, with #167.
3. ~~**Approve the GPU download**~~: done; the GPU comparisons are #163.
4. ~~**Should CI automatically retry jobs that GitHub never started?**~~ Yes (2026-11-30). It happened three
   times that day, to #168 and #169: macOS jobs cancelled with "not acquired by Runner" before running a test.
   `retry-unstarted.yml` now reruns them, at most twice per run, and never a job that ran and failed.
5. ~~**Approve Dependabot's #156**~~: done, merged.
6. **New: the 9% slower rerun.** The 2026-11-26 rerun of the 2026-11-24 cases was 9% slower with no code
   change, which fails ADR-0008's 5% check (see `docs/benchmarks.md`). Numbers from different days can't be
   compared until the workstation's power mode, CPU clock and temperature are recorded and held steady.

## Sprint review

**Goal met? Yes, with two parts of it narrower than written.** One command runs the benchmark suite under ADR-0008
and compares ketjet with `default.qubit`, `lightning.qubit`, Qiskit Aer and Qulacs on the same circuits and machine,
on the CPU, and with `lightning.gpu` and Aer on the GPU. One command redraws every plot from the committed JSON,
the losses included. A nightly asv job catches regressions, which was shown by deliberately slowing a branch. The
two narrower parts: the suite takes one command per device and precision, not one for everything, and the asv
dashboard appears only after the first nightly run on `main`, which hadn't happened yet when this review was
written.

| ID | Outcome |
|---|---|
| QS-1102 | ✅ Done (#161): the suite and harness. Answers are checked against the NumPy oracle before timing, there's one process per sample set, the JSON is validated against a schema, and CI runs every benchmark at 3 qubits on every PR |
| QS-1103 | ✅ Done (#162 CPU, #163 GPU): every library matches the oracle on every circuit at 3 and 4 qubits, in each precision it has; the losses are listed with their ratios. GPU output pasted into #163 |
| QS-1104 | ✅ Done (#164): `python -m benchmarks.plots` draws all 22 figures; `--check` in CI fails if a committed figure doesn't match its JSON |
| QS-1105 | ✅ Done (#167, fixed in #169): the nightly comparison opens a `perf-regression` issue after a slowdown over 10% that survives a rerun. **The first acceptance run failed** (see below); after the fix, a branch that doubled the NumPy backend's cost opened #170. The dashboard is still to appear |
| QS-407 | ✅ Done, no code (#36 closed): `tests/integration/test_vqe_h2.py` already met its acceptance |
| QS-1108 | ✅ Done, stretch (#168): 25 qubits in complex64 and 24 in complex128 for a forward pass or adjoint, 21 and 20 for backprop, on the RTX 4060; plan.md §4.5 updated |

### What the numbers say

- **CPU (2026-11-26):** ketjet beats `default.qubit` everywhere, by 1.3 to 9 times at 20 qubits. The compiled
  simulators beat ketjet on most circuits, by 1.4 to 7.7 times, and Aer by 52 times on layers of Hadamards that its
  gate fusion cancels. This is the gap Sprint 8's native backend has to close (goal G3).
- **GPU (2026-11-29):** in complex64, ketjet is faster than `lightning.gpu` in all 7 benchmarks and clearly slower
  than Aer in only 3 of 12 comparisons. In complex128 it's clearly slower in 11 of 12, by up to 49 times: XLA's
  kernels suffer far more from the RTX 4060's slow double precision than the libraries' hand-written ones.
- **GPU capacity:** 4 qubits short of plan.md's 29 and 28, because XLA keeps 8 to 9 copies of the state. Reaching
  goal G5 on this GPU is the CUDA backend's job (Sprints 12–13).

### Test results (sprint-level DoD, plan.md §5.3)

Run on `main` at `64c92db`, in the pinned `ketjet-gpu` image on the workstation, except where CI is named.

| Suite | Result |
|---|---|
| Full CPU suite | ✅ 1,998 passed, 40 skipped: mostly the 36 comparison tests whose libraries (Aer, Qulacs) are in the `bench` group, which the normal run doesn't install, and the JAX 0.10-only module, which runs in the conformance job |
| **GPU suite** | ✅ 44 of 44 on the RTX 4060 (driver 610.88) |
| `check_gpu.py` | ✅ All checks passed; complex64 2.4e-8 from the NumPy oracle |
| GPU comparison oracle tests | ✅ 48 of 48, `lightning.gpu` and Aer GPU against the oracle at 3 and 4 qubits in both precisions, run by hand in the throwaway environment (#163) |
| **Integration** | ⚠️ **Partly.** The plan asked for one command, on a clean checkout, that regenerates the JSON and every plot. `benchmarks.run` regenerates the JSON for one device and precision, so a full refresh is four commands plus `benchmarks.plots`, and the GPU libraries need their hand-installed environment. The plots are regenerated and checked on every PR |
| **Report** | ✅ `docs/benchmarks.md`: first results, the CPU and GPU comparisons, capacity, 22 figures, and each run's hardware record in its JSON |
| Benchmarks | ✅ Four result files committed: 2026-11-24 (CPU and GPU, ketjet only), 2026-11-26 (CPU, 204 and 136 cases), 2026-11-29 (GPU, 102 and 102 cases), and one capacity file |
| Conformance, compatibility, security | ✅ CI on `main`: `pl-device-test`, minimum versions, pip-audit, CodeQL |
| Coverage | ✅ 100% (CI on `main` at `64c92db`) |
| Docs | ✅ `mkdocs build --strict` |

**Where the sprint fell short of its plan:**

- **The integration test is several commands, not one** (above).
- **Results from different days don't agree to ADR-0008's 5%.** The 2026-11-24 cases, rerun on 2026-11-26 with no
  code change, came out 9% slower. Comparisons within one run are unaffected, but the machine's state isn't recorded
  or held steady yet (PO action 6).
- **The asv dashboard isn't on the docs site yet.** It's published by the first nightly run on `main`.

**Bugs found:** one reached `main`, none reached a release.

- **The nightly job couldn't build ketjet** (#167, fixed in #169). asv's default build saves every dependency's wheel
  beside ketjet's and then can't choose. asv exits with 1 for that as for a slowdown, so the job counted it as a
  regression; only the failure of the following step stopped a false issue. PR CI didn't catch it, because its
  `asv run --python=same` builds nothing. It was found by QS-1105's acceptance run, before any scheduled run.
- **CI caught the rest in the PRs:** a lockfile out of date and `lightning.qubit` unusable on Python 3.15 (#162),
  matplotlib's trailing spaces in the SVGs (#164), and a link the strict docs build rejected (#167).
- **Checking every library against the oracle found two translation errors before any timing:** Qiskit's transpiler
  dropped the QFT's swaps, and Qulacs's rotations turn the opposite way.

### Flow metrics (plan.md §4.2)

| Metric | Value |
|---|---|
| Throughput | 18 of 18 points (16 committed and the 2-point stretch), 6 of 6 stories (Sprint 0: 16, Sprint 1: 18, Sprint 2: 21, Sprint 3: 23, Sprint 4: 28, Sprint 5: 23, Sprint 6: 17) |
| Cycle time | Median 46 minutes from opening a story's PR to merging it (10 minutes to 3 d 1 h), against 8 h 49 min in Sprint 6. #162 took longest: it waited three days for the PO's go-ahead to merge |
| Sprint duration | 2026-11-24 to 2026-11-30 |
| WIP limits | ✅ Held: one story PR in review at a time, from #161 to #169 |
| Escaped defects | 1 to `main` (the nightly build, above), 0 to a release |
| CI failures before merge | 5 caused by code or config (above). **GitHub never assigned a macOS machine** 4 times, on #168 (twice), #169 and #171; #171 now reruns those automatically |
| ADR amendments | None |

### Demo

```bash
uv run python -m benchmarks.run --device gpu --precision complex64   # one result file
uv run python -m benchmarks.compare benchmarks/results/2026-11-29-gpu-complex64.json
uv run python -m benchmarks.plots                                     # every figure
```

```text
ketjet is clearly slower in 3 of 12:
- `gate-h`, 20 qubits: qiskit-aer-gpu is 3.5x faster
- `gate-cnot`, 20 qubits: qiskit-aer-gpu is 1.3x faster
- `random`, 20 qubits: qiskit-aer-gpu is 1.2x faster
```

## Retrospective

| Keep | Change | Try |
|---|---|---|
| **One story PR in review at a time.** The median cycle time fell from almost 9 hours to 46 minutes, and no PR queued behind another | **CI exercised the nightly job's cheap path only.** `asv run --python=same` builds nothing, so the nightly's build bug reached `main` and was caught only by running the real thing | Run every new workflow's real path by hand right after it merges, as the acceptance test did |
| **Check every library against the oracle before timing it.** It caught two translation errors that would have produced wrong numbers, not just slow ones | **Benchmark numbers drift between days** by more than ADR-0008 allows | Record the power mode, CPU clock and temperature in every result file, and hold them steady (PO decision) |
| **Write the losses down.** The docs list every case where ketjet is slower, with the ratio | **The full GPU comparison took 2.5 hours,** mostly starting Python processes from the GPU environment on the Windows drive | Keep the throwaway GPU environment on WSL's own disk |

## Forecast update

Throughput over eight sprints: 16, 18, 21, 23, 28, 23, 17 and 18 points (mean 20.5). 154 points remain across Sprints
8–16, after this sprint's 16 committed points and QS-407's re-estimate from 2 to 0; QS-1108 was new. That's about
7.5 sprints at the current pace, against the 9 planned. Next: Sprint 8, ketjet's native CPU backend (goal G3), with
this sprint's CPU numbers as the bar to beat.
