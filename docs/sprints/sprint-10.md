# Sprint 10: Gate fusion

| | |
|---|---|
| **Status** | Done |
| **Started** | 2026-12-15 |
| **Finished** | 2026-12-24 |
| **Milestone** | `Sprint 10 – Gate fusion` |
| **Sprint goal** | Gate fusion that provably keeps results and gradients: a compiler pass groups neighbouring gates into blocks, on every backend, for trainable circuits too, without losing the diagonal and permutation fast paths. It's measured on the suite with fusion on and off. |

## Sprint backlog

| ID | Story | Pts | Depends on | PR |
|---|---|---|---|---|
| QS-801 | ADR: the fusion strategy (ADR-0010) | 2 | n/a | #193 |
| QS-802 | A compiler-pass framework over the IR | 3 | QS-801 | #194 |
| QS-207 | Arbitrary unitary gates (`QubitUnitary`), with an optional unitarity check | 2 | n/a | #195 |
| QS-803 | Greedy gate fusion with a configurable largest block `k` | 5 | QS-802 | #196 |
| QS-804 | Fusion keeps the diagonal and permutation fast paths | 3 | QS-803 | #197 |
| QS-805 | Fusion keeps gradients correct, for adjoint, parameter-shift and backprop | 5 | QS-803 | #198 |
| QS-705 | **Stretch:** SIMD kernels (AVX2 on x86, NEON on ARM) with runtime dispatch | 8 | n/a | #200 |
| | **Total** | **28** (20 committed + 8 stretch) | | |

**Capacity.** Mean throughput over ten sprints is 20.0 points. plan.md gives this sprint the five fusion stories, 18
points. QS-207 (2 points) moves here from Sprint 11, because a fused block and a user's matrix are applied the same
way (ADR-0010 D7). That makes 20 committed. QS-705, Sprint 9's unfinished stretch, is this sprint's stretch too: it
touches only the kernels, so it can run beside the fusion stories. That makes Sprint 11 lighter, which now has
QS-710 and QS-1110 as well.

### What each story has to settle

- **QS-801:** ADR-0010, in this PR. The choice that matters most is how fusion treats trainable gates:
  - **Option B** would leave every trainable gate unfused. That's simple, but a VQE or QML ansatz is mostly
    trainable rotations, so it would barely help the work the PO chose in Sprint 9.
  - **Option C, proposed,** groups gates into blocks that keep their gates. Gradients then differentiate a block
    exactly, by the product rule.
- **QS-802:**
  - `ketjet.compiler`: a pass is a pure function from a circuit to a circuit.
  - `pipeline(...)` composes passes.
  - Each pass is tested alone and on the cross-backend suite.
- **QS-207:**
  - `QubitUnitary(matrix, wires)` on every backend, with a unitarity check that raises unless it's turned off.
  - It serializes, inverts and prints like any other gate.
- **QS-803:**
  - The `Block` operation (ADR-0010 D2) and greedy grouping with largest block `k` (D3).
  - Every backend applies blocks, and `fusion=k` turns fusion on (D6).
  - The grouping is cached per circuit structure, so a training loop fuses once.
- **QS-804:** a block's kind (diagonal, permutation or dense) comes from its gates. Gates merge only
  where the merged pass is estimated to be cheaper (D4, amended with the PO's approval on 2026-12-22).
- **QS-805:** the adjoint method walks blocks and differentiates them by the product rule (D5). Parameter-shift and
  JAX backprop need no change, and tests show it.
- **QS-705:**
  - AVX2 and NEON kernels, chosen when the module loads, with the scalar kernels as the fallback.
  - AVX-512 is left out, as proposed in Sprint 9. That's still the PO's call (action 3).

## Test plan

| ID | Verification |
|---|---|
| QS-802 | Unit tests: passes are pure (the input circuit is unchanged), compose in order, and round-trip through serialization |
| QS-207 | `QubitUnitary` on every backend against the oracle; the unitarity check raises on a non-unitary matrix and can be turned off; inverse and serialization |
| QS-803 | **Property test:** random circuits fused at every `k` from 1 to 4 give the unfused NumPy oracle's state within tolerance, on NumPy, native and JAX, in both precisions. Blocks never exceed `k` wires; no gate is reordered on its wires; a one-gate block stays the original gate |
| QS-804 | Policy tests on canonical circuits (the QFT, CZ ladders, RZ layers): the blocks' kinds and the native kernel each gets. No suite benchmark is slower with `fusion=2` than without |
| QS-805 | On random circuits, with fusion on and off: adjoint, parameter-shift and JAX backprop gradients agree within tolerance; the adjoint's memory stays flat with depth; the JAX backend compiles a fused training loop once, whatever the values |
| QS-705 | SIMD against scalar kernels, within rounding, on every placement and both precisions; the whole suite with SIMD forced off; the speedup on 1 and 6 threads |
| Sprint | **Integration:** the full CPU suite on every backend, with fusion off and with `fusion=2`; the GPU suite with `fusion=2`; the C++ tests under sanitizers. **Demo:** below |

## Demo

The suite with fusion on and off, on native and JAX, under the steady setup:

```bash
uv run python -m benchmarks.run --runners ketjet-native,ketjet-native-fused,ketjet-jax,ketjet-jax-fused \
    --machine-state build/state-before.json
```

The `-fused` runners are new in QS-803. Expected, as estimates to be checked:
- **`gate-h`:** ten layers of Hadamards on 20 wires is 200 passes, which become 10 or fewer, a large speedup. That's
  where Aer leads by 12.9 times today.
- **`gate-cnot` and `random`:** fewer passes, at least 1.3 times faster (ADR-0010's validation threshold).
- **`qft`:** the controlled phases already have fast kernels, so fusion gains less there.
- **`vqe-grad`:** fused trainable rotations should make the gradient faster. That's the case Option C exists for.

## Risks

| Risk | What we'll do |
|---|---|
| Rebuilding block matrices every call costs more than it saves on small circuits | Fusion stays off by default this sprint (ADR-0010 D6). The demo measures 4 to 20 qubits, and Sprint 11 picks the default from QS-807's sweep |
| The adjoint method with blocks has a subtle bug that agrees with itself | Its tests compare it with parameter-shift and finite differences, fused and unfused, and the NumPy oracle never fuses |
| Native can't apply blocks wider than 2 wires, so `k > 2` falls back to NumPy | `k = 2` is the default on native. A 3+ wire native kernel is a follow-up, not in this sprint |
| Fusion is slower on some circuit, against QS-804's acceptance | QS-804 benchmarks every suite circuit with fusion on and off before it merges. A slowdown is fixed in the policy, or published and explained |

## Actions needed from the PO

1. **Approve this plan** by merging this PR.
2. **Review ADR-0010** (`docs/adr/0010-gate-fusion.md`). It's proposed in this PR, and the fusion stories start once
   it's accepted. The main choice is Option C: trainable gates fuse too, and gradients stay exact.
3. **Decide QS-705's scope** (carried over from Sprint 9): AVX2 and NEON only, without AVX-512, since nothing here
   can run AVX-512. My suggestion: yes.

**PO decisions (2026-12-15), on all three:** the plan is approved; ADR-0010 is accepted as proposed (Option C,
blocks that keep their gates); and QS-705's scope is AVX2 and NEON only, without AVX-512, which can become a later
story if a machine with it turns up.

## Sprint review

**Was the goal met? Yes.** Fusion groups neighbouring gates into blocks on every backend, for trainable circuits too, and
keeps results and gradients within tolerance. It's measured on the suite with fusion on and off. At 20 qubits nothing in
the suite gets slower with fusion. The SIMD stretch is done too. With both, native is faster than `lightning.qubit` on all
six 20-qubit benchmarks, and G3's `lightning.qubit` half is met on all seven for the first time.

| ID | Outcome |
|---|---|
| QS-801 | ✅ Done (#193): ADR-0010, accepted with Option C: blocks keep their gates, so trainable gates fuse too |
| QS-802 | ✅ Done (#194): `ketjet.compiler`, where a pass is a pure function from a circuit to a circuit, and `pipeline` composes them |
| QS-207 | ✅ Done (#195): `QubitUnitary` on NumPy, native and JAX, with a unitarity check that can be turned off |
| QS-803 | ✅ Done (#196): the `Block` operation and greedy grouping, on every backend with `fusion=k`, off by default |
| QS-804 | ✅ Done (#197): gates merge only where the merged pass is estimated to be cheaper. This replaced ADR-0010 D4's first rule, with the PO's approval, after measurements showed that rule was slower |
| QS-805 | ✅ Done (#198): the native adjoint gradient walks blocks and needs one pass per block and observable. `jacobian`, `grad` and `vjp` take `fusion=k`. The gradient also makes fewer passes without fusion |
| QS-705 | ✅ Stretch, done (#200): AVX2 and NEON versions of every gate kernel and gradient sum, chosen when ketjet loads. `KETJET_SIMD=0` turns them off |

### What the numbers say

All figures are from 2026-12-24, on CPU, in complex128 (`docs/benchmarks.md`, "SIMD kernels" and "Gate fusion"), at 20
qubits unless stated.

- **Winning:** native with fusion and SIMD against `lightning.qubit` is 8.4 times faster on `gate-h`, 8.5 on `gate-rz`, 2.5
  on `random`, 1.5 on `vqe-grad` and `qft`, and 1.3 on `gate-cnot`. In Sprint 9 it won only on `qft`.
- **`qml-batch` went from 2.4 times slower than `lightning.qubit` to level with it** with fusion, and 1.2 times faster
  without. SIMD made that difference: with fusion alone it was still 1.9 times slower.
- **Still losing:** Aer is 1.4 times faster on `gate-h`, down from 12.9. At 12 qubits `lightning.qubit` is 1.8 times faster
  on `qml-batch` and 1.1 on `vqe-grad`. Qulacs is faster than native on every benchmark up to 12 qubits.
- **Fusion now hurts `qml-batch`** (403 ms against 317). Its cost table was measured on the scalar kernels, before SIMD.
- **Small circuits get slower with fusion on,** by up to 1.5 times at 4 and 8 qubits, so it's off by default.
- **Against the plan's estimates:** `gate-h` (9.1 times) and `random` (2.2 times) beat them. `gate-cnot` was expected to
  gain at least 1.3 times and gained 1.16 on native and 1.23 on JAX: a CNOT is already cheap, so the cost rule merges few
  of them.

### Test results (sprint-level DoD, plan.md §5.3)

Run in the `ketjet-gpu` image on the workstation, on the code that #198 merged, except where CI is named.

| Suite | Result |
|---|---|
| Full CPU suite, fusion off | ✅ 2,958 passed, 39 skipped (498 more tests than Sprint 9) |
| Full CPU suite, `fusion=2` by default | ✅ 2,957 passed, 39 skipped, 1 expected failure: it counts the backward pass's gates and wants three, and fusion had merged the three into one block |
| **GPU suite** | ✅ 44 of 44 on the RTX 4060 (driver 610.88), with fusion off and again with `fusion=2` by default |
| `check_gpu.py` | ✅ All checks passed; complex64 2.2e-8 from the NumPy oracle |
| C++ tests | ✅ 112,757 of 112,757 assertions under ASan and UBSan (112,293 in Sprint 9), and 135,317 of 135,317 with #200 |
| SIMD (#200) | ✅ The full CPU suite with SIMD on and with `KETJET_SIMD=0`: 3,030 passed each time, 3 skipped. The GPU suite wasn't rerun, since no GPU code changed. The Windows, macOS and ARM builds were tested in CI |
| Benchmarks | ✅ `2026-12-24-cpu-complex128.json`: 340 cases, 0 failed, with two reruns recorded in the file. `2026-12-24-simd-cpu-complex128.json`: 195 cases, 0 failed, none disturbed |
| Conformance, compatibility, security | ✅ Every check on #200 passed, on Linux, Windows and macOS. Its merge is main's current code |
| Docs | ✅ `mkdocs build --strict` |

**Where the sprint fell short of its plan:**

- **QS-804's "no slower" bar is met at 20 qubits, not on small circuits.** Choosing fusion per size is QS-806.

**Problems found on the way:**

- **The first SIMD timings looked 2 to 3 times slower on two cases.** Runs that alternated SIMD on and off in one process
  showed it was interference, not the kernels.
- **An approved design rule was wrong.** ADR-0010's rule that a cheap gate never widens a dense block left the QFT slightly
  slower with fusion. Quick measurements before building QS-804 showed it, and the PO approved the cost-based rule.
- **GitHub ran out of Mac machines.** Required macOS jobs were cancelled without ever starting, on #193, #196, #197,
  #198, #199 and #200. #197 waited 21 hours and needed nine attempts. No code was at fault. The PO decided against cutting the macOS tests.
- **Background load disturbed the demo run,** as in Sprint 9. Native splits each gate evenly over the cores and waits for the
  slowest, so one busy core made a case 2.5 times slower.
- **Three published gradient figures had their legend cut off** at the edge. The chart script now wraps it.

### Flow metrics (plan.md §4.2)

| Metric | Value |
|---|---|
| Throughput | 28 points: all 20 committed and the 8-point stretch, 7 of 7 stories |
| Cycle time | From opening a story's PR to merging it: 12 min (#194), 15 min (#195), 1 h 2 min (#196), 20 h 57 min (#197), 1 h 29 min (#198) and 7 h 10 min (#200). #197, #198 and #200 waited for Mac machines |
| Sprint duration | 2026-12-15 to 2026-12-24, including a pause from the 15th to the 20th at the PO's request |
| Escaped defects | 0 known |
| ADR amendments | ADR-0010 D4 (the cost-based merge rule, #197), and a note on D5 (how a block's gradient is gathered, #198) |

### Demo

```bash
uv sync --group bench
uv run python -m benchmarks.run --machine-state build/state-before.json
```

| Benchmark, 20 qubits | `lightning.qubit`, ms | Qiskit Aer, ms | native, ms | native fused, ms | Fused against `lightning.qubit` |
|---|---|---|---|---|---|
| `gate-h` | 240 | **20** | 251 | 29 | 8.4x faster |
| `gate-rz` | 244 | 97 | 258 | **29** | 8.5x faster |
| `gate-cnot` | 98 | **70** | 92 | 76 | 1.3x faster |
| `qft` | 188 | 144 | **113** | 125 | 1.5x faster |
| `random` | 242 | 116 | 250 | **97** | 2.5x faster |
| `vqe-grad` | 1,810 | n/a | 1,812 | **1,204** | 1.5x faster |
| `qml-batch` (16 qubits) | 366 | n/a | **317** | 403 | no clear difference |

## Retrospective

| Keep | Change | Try |
|---|---|---|
| **Prototype a design rule before building it.** A quick probe overturned D4 before any of QS-804 was written | **Waiting on Mac machines held a finished story for 21 hours,** and stacked the next one behind it | Keep retrying automatically, only when no machine was given, and prepare the next PR meanwhile |
| **The spread check from Sprint 9's retro worked.** Rerunning anything whose processes disagree by more than 25% caught five disturbed cases | **The spread check misses a slowdown that lasts for a whole case.** The 675 ms case had a 2% spread, and only comparing it with the earlier run showed it | Also compare every unchanged runner with the last published run, and rerun what moved by more than 25% |
| **Publishing losses beside wins,** including the sizes where a win doesn't hold | **Native's even split over the cores makes it fragile** on a PC that's doing anything else | Look at a dynamic split in Sprint 11's tuning, keeping gradients the same bit for bit |

## Forecast update

Throughput over eleven sprints: 16, 18, 21, 23, 28, 23, 17, 18, 21, 15 and 28 points (mean 20.7). 100 points remain across
Sprints 11–16: 128 before this sprint, less the 28 done. That's about 4.8 sprints at the current pace, against the 6
planned. Next: Sprint 11, tuning and v0.4.0. SIMD already closed most of the gap QS-710 (native batching) was added for, so
that story's value should be checked again in planning.
