# Sprint 11: Tuning and v0.4.0

| | |
|---|---|
| **Status** | Planned |
| **Milestone** | `Sprint 11 – Tuning, roofline` |
| **Sprint goal** | ketjet picks its own best settings, and it's shown on a real QML training run, wins and losses, against the simulators people use now. Then v0.4.0. |

## Where we start

From Sprint 10's runs (`docs/benchmarks.md`, "SIMD kernels" and "Gate fusion"), on the CPU in complex128:

- **At 20 qubits native is fast:** with fusion and SIMD it beats `lightning.qubit` on all six 20-qubit benchmarks.
- **At the sizes most QML uses, it isn't.** On the batched QML gradient:

| Qubits | native, ms | `lightning.qubit`, ms | Qulacs, ms | ketjet's JAX backend, ms |
|---|---|---|---|---|
| 4 | 34 | 33 | **3.0** | **0.44** |
| 8 | 65 | 55 | **7.5** | **2.2** (fused) |
| 12 | 118 | 90 | 71 | **48** (fused) |
| 16 | **317** | 366 | 469 | 1,037 (fused) |

- **The reason is Python, not the kernels.** Native calls C++ once per gate, per input. Up to 8 qubits SIMD and fusion make
  almost no difference to the time, because nearly all of it is those calls.
- **Fusion is off by default,** and its cost table predates SIMD, so it now makes `qml-batch` slower at every size.

## Sprint backlog

| ID | Story | Pts | Depends on | PR |
|---|---|---|---|---|
| QS-807 | A fusion-size sweep, `k` = 1 to 7, with plots | 2 | n/a | |
| QS-806 | An autotuner that picks `k` per machine and circuit size, and caches it | 3 | QS-807 | |
| QS-710 | Native batching: run a batch of parameter sets in one C++ call | 5 | n/a | |
| QS-1110 | An end-to-end QML training benchmark | 3 | n/a | |
| QS-1106 | A roofline analysis of the kernels (CPU part) | 3 | n/a | |
| QS-1107 | The performance report, `docs/performance.md` | 3 | QS-806, 710, 1106 | |
| QS-1204 | `docs/design.md`, first draft | 3 | n/a | |
| QS-206 | **Stretch:** controlled versions of any gate, `ctrl(op, controls)` | 3 | n/a | |
| | **Total** | **25** (22 committed + 3 stretch) | | |

**Capacity.** Mean throughput over eleven sprints is 20.7 points, and Sprint 10 delivered 28. 22 committed is a little above
the mean. QS-206 is the stretch because nothing else depends on it. QS-1106 is 5 points in plan.md; 3 are for the CPU part
and 2 for the GPU part, in Sprint 13.

### What each story has to settle

- **QS-807:** `k` above 2 falls back to NumPy on native today, so the sweep will show whether a 3-wire C++ kernel is worth
  building. It measures the block costs again with SIMD on.
- **QS-806:**
  - Whether fusion is on, and with which `k`, chosen per machine and per number of qubits.
  - `fusion="auto"` is the setting. Making it the default is a separate choice, made from the sweep's numbers.
  - The cost table comes from this machine's measurements.
- **QS-710, proposed with a new target.** The PO added it when `qml-batch` at 16 qubits was the one benchmark outside G3. SIMD
  has closed that gap, so its value is now at 4 to 12 qubits:
  - The circuit is turned into a flat list of kernel calls once, and one C++ call runs the whole batch, gradients included.
  - Its acceptance becomes: each batch member equals its own run, and `qml-batch` at 8 and 12 qubits is no slower than
    `lightning.qubit`, published either way.
  - It changes how Python and C++ share the work, so it starts with a short ADR for the PO's review.
- **QS-1110:** a whole training run: a batch of inputs, gradients and optimizer steps. ketjet's runners against PennyLane with
  `lightning.qubit`, and with `default.qubit` on JAX. Every runner gets the same model, data and steps, and must reach the
  same loss.
- **QS-1106:** measured memory bandwidth against each kernel's. Sprint 10 suggests that at 20 qubits on 6 threads memory is the
  limit; this measures it.
- **QS-1107:** before and after numbers for threads, SIMD, fusion and batching. It also tries handing out work to threads in
  smaller pieces, because one busy core now slows every gate.

## Test plan

| ID | Verification |
|---|---|
| QS-807 | One command reproduces the sweep; its plots are checked against the committed data, as the other figures are |
| QS-806 | The chosen setting is within 5% of the best one on every suite benchmark; the cache is read back, and ignored when the machine or version changes; states and gradients equal the unfused ones |
| QS-710 | Property test: every batch member equals its own unbatched run, state and gradient, in both precisions; the same bit for bit on any thread count; the C++ part under sanitizers |
| QS-1110 | Every runner's loss curve agrees within tolerance before anything is timed |
| QS-1106 | The bandwidth measurement agrees with a STREAM-style loop |
| QS-206 | Against the dense controlled matrix, on every backend |
| Sprint | **Integration:** the full CPU suite with SIMD on and off, and with fusion off and on; the GPU suite; the C++ tests under sanitizers. **Release:** v0.4.0's wheels pass `check_wheel.py` on five platforms |

## Demo

The QML training benchmark (QS-1110), at 4 to 16 qubits, on an idle PC.

**Expected, to be checked:** a win at 16 qubits, and at small sizes ketjet's JAX backend is its fastest option on the CPU. If
native batching works, native should catch `lightning.qubit` at 8 and 12 qubits. Qulacs may still be faster at 4 and 8.

## Release: v0.4.0

Gate fusion, `QubitUnitary`, compiler passes, SIMD, and whatever of QS-806 and QS-710 is done. Tagging and publishing wait for
the PO's explicit yes, as before.

## Risks

| Risk | What we'll do |
|---|---|
| Native batching is a bigger change than 5 points | The ADR comes first. If it's too big, the batch loop moves to C++ in this sprint and the gradient in the next |
| ketjet loses the QML training benchmark | It's published anyway, with the reason. It decides what later sprints work on |
| The autotuner's choice doesn't suit another machine | It measures on the machine it runs on, and a wrong choice costs speed, never correctness |
| GitHub has no Mac machines free, as in Sprint 10 | Jobs that never got a machine are retried automatically. The next story starts meanwhile |

## Actions needed from the PO

1. **Approve this plan** by merging this PR.
2. **Decide QS-710's new target:** small circuits, 8 and 12 qubits, instead of 16. My suggestion: yes, because that's where a QML
   user would still pick something else.
3. **Keep the PC free for about two hours** near the end of the sprint, for the demo's official run.
