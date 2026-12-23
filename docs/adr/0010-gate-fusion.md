# ADR-0010: Gate fusion groups neighbouring gates into blocks that keep their gates, their fast paths and their gradients

| | |
|---|---|
| **Status** | Accepted: approved by the PO on 2026-12-15 in #193 |
| **Date** | 2026-12-15 |
| **Deciders** | Product Owner / Architect |
| **Related stories** | QS-801 (this ADR); QS-802 (pass framework), QS-803 (greedy fusion), QS-804 (fast paths), QS-805 (gradients), QS-207 (`QubitUnitary`); later QS-806 (autotuning) and QS-807 (the fusion-size sweep) |

## Context

Every gate is one pass over the whole state: 2^n amplitudes read and written. At 20 qubits that is 16 MB a pass in
complex128, and the kernels are limited by memory bandwidth, not arithmetic (Sprint 8's thread results). The fastest
way to apply a circuit is to make fewer passes.

Sprint 9's demo (2026-12-15) shows what that is worth. Qiskit Aer, which fuses by default, is 1.7 to 2.6 times faster
than ketjet's native backend on gate layers, CNOT layers and random circuits, and 12.9 times faster on ten layers of
Hadamards, which cancel in pairs. `lightning.qubit` doesn't fuse, and native is within 1.3 times of it.

The forces:

1. **Results must not change** beyond rounding. G1 asks for 1e-10 from `default.qubit` in complex128.
2. **Gradients must not change** (QS-805), for every method: adjoint, parameter-shift and JAX's backprop. The PO's
   Sprint 9 decision puts quantum-ML training first, and those circuits are mostly trainable rotations. A fusion that
   gives up on trainable gates would speed up almost nothing that matters to that work.
3. **Fast paths must survive** (QS-804, plan.md §3 principle 4). A diagonal gate touches half the state or less on
   native. Turning it into a dense matrix can make a circuit slower.
4. **Parameters change between calls.** A VQE or QML loop runs one circuit structure with new values every step.
   The JAX backend compiles a structure once, whatever the values (ADR-0006). Fusion must not bake values in, or
   JAX would recompile every step.
5. **The backends differ.** Native has dense kernels for 1 and 2 wires only (ADR-0009 D4); wider gates fall back to
   NumPy. JAX and NumPy apply a dense gate of any width.
6. **The NumPy backend is the oracle.** Every other backend is tested against it, so it has to stay simple.

## Options considered

### Option A: Rewrite the circuit into fixed matrices (`QubitUnitary` gates)
Multiply each run of gates into one matrix, once, and replace the run with a `QubitUnitary` holding it.
- **Pros:** the simplest pass; every backend already knows how to apply a matrix.
- **Cons:** the values are baked in, so a new parameter value means fusing again, and JAX recompiles every step
  (force 4). The gates are gone, so the adjoint method can't tell which parameter a derivative belongs to (force 2).
  The only safe rule left is to never fuse a trainable gate.

### Option B: Fuse only gates without trainable parameters
Option A, with every trainable gate as a barrier.
- **Pros:** gradients are untouched by construction.
- **Cons:** in a VQE or QML ansatz, almost every single-qubit gate is trainable, so fusion would merge only the
  CNOTs. It helps the benchmarks and misses the workload the PO chose.

### Option C: Blocks that keep their gates (chosen)
The pass groups gates into **blocks**. A block lists the gates it replaces, in order, and its wires. It holds no
matrix. Each backend builds the block's matrix when it applies the block, from the current values: NumPy and native
multiply small matrices in Python before the pass, and JAX multiplies them inside the traced program.
- **Pros:** the grouping depends only on the structure, so it's computed once and cached, and JAX compiles once.
  Gradients still see every gate: a block's derivative for one of its parameters is its matrix with that gate's
  derivative in place of the gate (the product rule). That's exact, so trainable gates fuse too.
- **Cons:** each call rebuilds the block matrices: a few small products per block, which is negligible at 16+ qubits
  and noticeable below about 10. The adjoint method has to learn about blocks.

### Option D: Fuse in C++, inside the native backend
- **Pros:** the fastest possible on native.
- **Cons:** native only. JAX, the GPU backend and the gradients would each need their own fusion. It would be a
  second compiler hidden in a kernel.

## Decision

**Option C: a compiler pass groups neighbouring gates into blocks of at most `k` wires. A block keeps its gates and
is classified as diagonal, permutation or dense from its gates' structure. Backends build its matrix from the
current values, and gradient methods differentiate it by the product rule.**

### D1. A pass framework over the IR (QS-802)

A pass is a function from a `Circuit` to a `Circuit`, in a new module `ketjet.compiler`. Passes are pure: the input
circuit is unchanged (ADR-0002 D1). `ketjet.compiler.pipeline(*passes)` composes them. Each pass is tested on its
own, and with the cross-backend suite.

### D2. The block (QS-803)

A new IR node, `Block(operations, wires, kind)`:
- `operations`: the gates it replaces, in circuit order, each an ordinary `Operation`, parameters and all.
- `wires`: the union of their wires and controls, sorted; at most `k`.
- `kind`: `diagonal`, `permutation` or `dense` (D4).

A block is an operation like any other to the rest of ketjet: it has wires, it can be applied, inverted, serialized
and printed. Its parameters are its gates' parameters, in order, so `Circuit.parameters` and binding are unchanged.

> **Implementation note (QS-803):** binding is unchanged, but a circuit fused with the `fuse(k)` pass may list its
> parameters in another order: two blocks on different wires can each hold gates that were interleaved. With
> `fusion=k` on a backend, results and gradients stay in the original circuit's order, because ketjet maps the slots
> back.

### D3. Greedy grouping (QS-803)

The pass scans the circuit in order and keeps one open block per wire. A gate joins the open blocks on its wires if
the merged block would have at most `k` wires; otherwise those blocks close and the gate starts a new one. Gates are
never reordered, so only gates that are next to each other on their wires are merged, and the result needs no
commutation rules.

- **`k` is the largest block** in wires: `fusion=k`, with `k = 1` merging single-wire runs only. The default is
  `k = 2`, because native has 1- and 2-wire kernels only. Wider blocks run on JAX and NumPy; on native they fall back
  to NumPy (ADR-0009 D4). QS-806 picks `k` per machine and backend in Sprint 11.
- **A one-gate block is not a block.** The pass leaves it as the original gate.
- **Gates wider than `k`** (a Toffoli at `k = 2`) are barriers: they close the blocks on their wires and stay as they
  are.

> **Implementation note (QS-803):** when a gate can't join every open block on its wires, only the blocks that don't
> fit close; the gate still takes the others along, those adding the fewest wires first. In `H(2)`, `CNOT(0, 1)`,
> `CNOT(1, 2)` at `k = 2`, the `H` joins the second `CNOT` rather than costing a pass of its own. No gate changes
> place on its wires, so the result is the same circuit. `k` is at most 8, since a block's matrix has `4**k` entries.

### D4. Keeping the fast paths (QS-804)

A block's kind comes from its gates' structure, never from inspecting the numbers:
- all gates diagonal → **diagonal** block, applied as a diagonal;
- all gates permutations with phases → **permutation** block, applied as a phased permutation;
- otherwise → **dense**.

One rule protects the fast paths: **gates merge only where the merged pass is estimated to cost no more than the
passes it replaces.** The costs are measured on the native backend (20 qubits, one thread), relative to a dense
2-wire pass:

| Pass | 1 wire | 2 wires |
|---|---|---|
| Phase gate (Z, S, T, PhaseShift; CZ, CPhase) | 0.27 | 0.18 |
| Controlled dense gate | | 0.36 |
| CNOT, CY | | 0.60 |
| Diagonal | 0.35 | 0.89 |
| Permutation | 0.42 | 0.89 |
| Dense | 0.52 | 1.00 |

An `H` next to a CZ stays two passes (0.52 + 0.18 < 1.00). Next to a CNOT it merges (0.52 + 0.60 > 1.00). The rule
applies at `k` up to 2. Wider blocks have no measured costs, so they group by D3 alone.

> **Amended 2026-12-22 (QS-804), approved by the PO.** The original rule was "a diagonal or permutation gate never
> widens a dense block". Measured, it forced more passes than it saved. Speedup over no fusion on the native backend
> at 20 qubits and 6 threads, original rule against this one, in quick runs on a PC in normal use: VQE circuit 1.45x
> and 2.01x, QML circuit 1.23x and 1.71x, random circuit 1.92x and 2.11x, CNOT layers 1.00x and 1.15x.

QS-804's acceptance: on every suite benchmark, fusion on is no slower than fusion off.

### D5. Gradients (QS-805)

- **Adjoint:** the backward pass walks blocks instead of gates. For a parameter of gate `g_j` in a block
  `B = g_m … g_j … g_1`, the derivative is `g_m … g_{j+1} · ∂g_j · g_{j-1} … g_1`, built from the same small
  matrices as the block. Memory stays at the same few states (G2).
- **Parameter-shift:** unchanged. It shifts a parameter, and the block is rebuilt from the shifted value.
- **JAX backprop:** unchanged. The block's matrix is a product of traced matrices, and JAX differentiates through it.

> **Implementation note (QS-805):** the native backend doesn't apply each derivative to the state. For each
> observable it makes one pass that sums `R[r][c] = Σ conj(λ[r]) ψ[c]` over the other wires, and every parameter's
> derivative is then `2 Re Σ D[r][c] R[r][c]` with the block's small derivative matrix `D`. A block with ten
> parameters costs the same passes as one with one, and the scratch state is gone. Unfused gates use it too. NumPy,
> the oracle, still applies each derivative.

QS-805's acceptance: on random circuits, gradients with fusion on equal those with fusion off within the precision's
tolerance, for every method and backend.

### D6. Where fusion is applied

- **Off by default in Sprint 10.** It's turned on with `fusion=k`: on `NativeBackend` and `JaxBackend`, on
  `ketjet.gradients.grad` and `expval_fn`, and on the PennyLane device (`qml.device("ketjet.qubit", fusion=2)`). The
  default is decided in Sprint 11, from QS-807's measurements.
- **The NumPy backend never fuses on its own.** It's the oracle (force 6). It can apply a block that it's given, so
  every test can compare a fused circuit on any backend with the unfused circuit on NumPy.
- **The grouping is cached** on the circuit's structure, like JAX's compilations (ADR-0006), so a training loop fuses
  once.

### D7. `QubitUnitary` (QS-207)

QS-207's arbitrary-unitary gate is added alongside, because a block of fixed gates and a user's matrix are applied the
same way. A `QubitUnitary` is dense unless the user says otherwise, and it can be part of a block. It has no
parameters, so it has no derivative.

> **Implementation note (QS-207):** rather than a user flag, a `QubitUnitary`'s structure is read from its matrix's
> exact zeros: diagonal if every off-diagonal entry is 0, a phased permutation if each row and column has exactly one
> non-zero entry. The matrix is fixed, so this is as much a fact of the structure as a registry gate's flags, and a
> diagonal matrix keeps the fast kernels without the user asking.

## Consequences

- **Positive:** fewer passes on every backend, with one pass and one set of tests. Trainable circuits fuse, which is
  the work the PO chose. JAX still compiles once per structure. The diagonal and permutation kernels from QS-706 keep
  doing their job inside blocks.
- **Positive:** the pass framework gives later passes a home: cancelling inverse pairs, or reordering gates to make
  larger blocks.
- **Negative:** results are no longer bit-for-bit the same with fusion on and off, only equal within rounding (about
  1e-15 in complex128). Bit-for-bit tests compare like with like: fused with fused, unfused with unfused.
- **Negative:** each call rebuilds its blocks' matrices. On small circuits (under about 10 qubits) that can make fusion
  slower than no fusion. That's one reason it's off by default until Sprint 11 measures it.
- **Negative:** the adjoint method gets more complex. Its tests keep comparing it with parameter-shift and finite
  differences, fused and unfused.
- **Follow-ups:** QS-806 (autotune `k` per machine), QS-807 (the `k` sweep, CPU and GPU), and the CUDA backend
  (Sprints 12–13), which applies blocks too. A native kernel for 3+ wires would make `k > 2` worth it on native; it's
  not in the backlog yet.

## Validation

- **Results:** a property test fuses random circuits at every `k` from 1 to 4. On every backend, the state equals the
  unfused NumPy oracle within tolerance.
- **Gradients:** the same random circuits' gradients agree, fused and unfused, by adjoint, parameter-shift and
  backprop.
- **Fast paths:** policy tests on canonical circuits (the QFT, CZ ladders, RZ layers) check the blocks' kinds, and no
  suite benchmark gets slower with fusion on.
- **Speed:** Sprint 10's demo, the suite with `fusion=2` against `fusion` off, on native and JAX at 20 qubits.
  `gate-h`, `gate-cnot` and `random` should improve the most. If `random` doesn't improve by at least 1.3 times, the
  grouping is revisited before Sprint 11 sets the default.
