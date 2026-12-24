# Sprint 10: Gate fusion

| | |
|---|---|
| **Status** | In progress |
| **Started** | 2026-12-15 |
| **Milestone** | `Sprint 10 – Gate fusion` |
| **Sprint goal** | Gate fusion that provably keeps results and gradients: a compiler pass groups neighbouring gates into blocks, on every backend, for trainable circuits too, without losing the diagonal and permutation fast paths. It's measured on the suite with fusion on and off. |

## Sprint backlog

| ID | Story | Pts | Depends on | PR |
|---|---|---|---|---|
| QS-801 | ADR: the fusion strategy (ADR-0010) | 2 | n/a | #193 |
| QS-802 | A compiler-pass framework over the IR | 3 | QS-801 | |
| QS-207 | Arbitrary unitary gates (`QubitUnitary`), with an optional unitarity check | 2 | n/a | |
| QS-803 | Greedy gate fusion with a configurable largest block `k` | 5 | QS-802 | |
| QS-804 | Fusion keeps the diagonal and permutation fast paths | 3 | QS-803 | |
| QS-805 | Fusion keeps gradients correct, for adjoint, parameter-shift and backprop | 5 | QS-803 | |
| QS-705 | **Stretch:** SIMD kernels (AVX2 on x86, NEON on ARM) with runtime dispatch | 8 | n/a | |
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
