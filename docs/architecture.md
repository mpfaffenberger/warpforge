# Warpforge architecture (working draft)

This document describes the initial shape of Warpforge. It is intentionally provisional: the ISA and simulator should be built first, and the RTL should follow a stable software model.

## Goals

- A small SIMT GPU that can be completely understood by one motivated engineer.
- Deterministic execution with clear traces and debug information.
- A software-first workflow: write kernels, run them in an emulator, inspect traces, then verify against RTL.
- A narrow, testable hardware interface so the core can target a small FPGA later.

## Non-goals (for now)

- Competing with modern GPUs on performance or features.
- Full graphics APIs, ray tracing hardware, or machine-learning accelerators.
- A production driver stack before the ISA and simulator are stable.
- A large out-of-order CPU or complex memory hierarchy.

## Machine sketch

### Execution model

- SIMT: warps of 16 or 32 lanes execute the same instruction.
- Scalar control path plus per-lane execution units.
- Predicated execution for divergence; no heavy reconvergence stack in v0.
- Synchronization: warp barriers and CTA-level barriers (cooperative groups later).

### Registers and state

- Scalar registers for uniform/control values.
- Vector register file with per-lane entries.
- Program counter, warp state, active mask, scoreboard bits, predicate registers.
- Special registers for lane ID, warp ID, global/thread IDs, cycle count.

### Instruction set (initial categories)

- Arithmetic/logic: integer and floating-point add/sub/mul, shifts, compares.
- Move and conversion: immediate, register, type conversions.
- Memory: global load/store, shared load/store, local/scratchpad.
- Control: branches, predicated branches, warp barriers, halt.
- Warp ops: shuffle, broadcast, lane mask queries (later).
- Special functions: reciprocal, square root, min/max, clamp (later).
- Atomics: shared atomics first, global atomics later.

Exact opcodes, encoding, and semantics belong in `docs/isa.md` once the draft stabilizes.

### Memory model

- Unified 32-bit address space for v0.
- Global memory behind a simple bus; cache and coalescing rules are explicit and configurable in the simulator.
- Per-warp or per-CTA shared scratchpad with banked access.
- Explicit memory ordering rules; start with relaxed loads/stores plus barriers.

### Pipeline sketch

1. Fetch instruction for each warp.
2. Decode and read operands.
3. Issue to scalar or vector functional units.
4. Execute / memory access.
5. Writeback and scoreboard update.

The simulator should expose per-warp state, stalls, active masks, and memory transactions in a trace viewer.

## Software stack

- **Assembler/disassembler:** human-readable assembly ↔ binary instructions.
- **Kernel language/compiler:** a small shader-like language, lowered to the ISA.
- **Runtime:** launch kernels, allocate buffers, copy data, read results.
- **Reference emulator:** bit-exact, deterministic, easy to debug.
- **Cycle-ish simulator:** warp scheduler, caches, banks, occupancy, performance counters.
- **Debugger/tracer:** step a warp, inspect registers/memory, visualize divergence and memory traffic.
- **Test harness:** random instruction tests, golden-model comparisons, conformance suites.

## Hardware path

- Write the core in SystemVerilog only after the software model and ISA are stable.
- Use Verilator for fast simulation and co-simulation against the golden model.
- Start compute-only with a simple memory interface; add display/peripherals later.
- Target a small FPGA where the full design fits comfortably and timing closure is realistic.

## Open questions

1. Warp width: 16 lanes for v0 (decided; see decision log).
2. Instruction encoding: fixed 32-bit for v0 (decided; see decision log).
3. Memory: global memory is unified with instructions; should shared memory remain a
   separate scratchpad or become a window of unified memory? (Phase 1 uses a separate
   scratchpad; see decision log.)
4. Kernel language: custom minimal language vs a restricted C-like frontend?
5. Simulator: Python standard-library reference implementation first (decided; see decision log).
6. Debug format: line info from the start, or add it after the first kernels run?

## Decision log

- **Phase 0 (v0):** Warp width is 16 lanes, with 16 vector registers (`v0`–`v15`) of 32-bit values per lane and no scalar register file yet. Chosen for readable traces and small tests; revisit before RTL.
- **Phase 0 (v0):** Fixed 32-bit instruction encoding with an 8-bit opcode and 4-bit register fields. Full spec in `docs/isa.md`.
- **Phase 0 (v0):** Reference assembler, disassembler, and emulator are implemented in Python (standard library only) for readability and fast iteration.
- **Phase 0 (v0):** Unified byte-addressed data memory with little-endian 4-byte aligned words. The program image is flat from address 0, so instructions and data share the address space.
- **Phase 1 (v0.1):** Shared memory is a separate per-CTA byte-addressed scratchpad
  (default 4 KiB) accessed with `lds`/`sts`; global memory stays unified with instructions.
  `bar` is a warp barrier that completes immediately in the single-warp reference emulator.
- **Phase 1 (v0.1):** Predication uses four predicate registers (`p0`–`p3`, each a 16-bit
  lane mask), `setp` for unsigned comparisons, and a `guard pN` prefix word that intersects
  the current active mask for the next instruction. Branches use `bra` with a signed
  12-bit PC-relative word offset; `@pN bra` / `guard pN` before `bra` sends only lanes
  where the predicate holds to the target while the rest fall through. `ssy` pushes the
  current active mask and `sync` resumes deferred fall-through paths one at a time before
  restoring the pre-divergence mask, giving an explicit structured reconvergence stack
  without a full reconvergence engine.
- **Phase 1 (v0.1):** Host kernel runtime (`warpforge.runtime.KernelRuntime`) loads a
  program at address 0, allocates named word buffers upward from `buffer_base`
  (default `0x100`), copies host words to/from device memory, and launches a
  single-warp kernel on a fresh emulator per launch while preserving global memory
  across launches. Kernel source binds buffer names as assembly symbols via
  `assemble(..., symbols=...)` instead of hard-coding addresses. Multi-warp launches
  and a kernel argument block remain follow-ups.
- **Phase 1 (v0.1):** The kernel library starts with a single-warp sum reduction
  (`warpforge.kernels.warp_reduce_sum`, source in `examples/runtime_reduction.wfasm`).
  The kernel keeps one word per lane in shared memory and reduces in four guarded
  stages (offsets 8, 4, 2, 1 words) using `p0`–`p3`, with `bar` between stages; lane 0
  stores the sum to `OUT[0]`. The host helper chunks arbitrary-length input into
  16-word launches and returns the sum modulo 2^32; matrix multiply remains a
  follow-up.
- **Phase 1 (v0.1):** The kernel library adds an inclusive prefix sum
  (`warpforge.kernels.warp_prefix_sum`, source in
  `examples/runtime_prefix_sum.wfasm`). The kernel runs a four-stage
  Hillis-Steele scan in shared memory: guarded `@p0`–`@p3` stages add the value
  from `lane - 1`, `lane - 2`, `lane - 4`, and `lane - 8` with `bar` between
  stages, then every lane stores its scan result to `OUT[lane]`. The host helper
  chunks arbitrary-length input into 16-word launches and carries the running
  sum across chunks modulo 2^32.

- **Phase 1 (v0.1):** The ISA adds an integer multiply instruction
  (`mul vd, va, vb`, opcode `0x10`, same `rd`/`ra`/`rb` shape as `add`, result
  modulo 2^32, guardable). The kernel library adds a single-warp 4x4 matrix
  multiply (`warpforge.kernels.warp_matmul4`, source in
  `examples/runtime_matmul.wfasm`): row-major `A`/`B`/`OUT` buffers of 16 words,
  one lane per output element `C[row][col]`, and a `k = 0..3` loop driven by a
  uniform guarded backward branch (`@p0 bra`) that never diverges. The host
  helper validates 4x4 shapes and returns a 4x4 list modulo 2^32; larger tiles
  remain a follow-up once multi-warp launches and scalar registers exist.
- **Phase 1 (v0.1):** Randomized instruction testing uses an independent stdlib spec
  oracle (`warpforge.oracle`) for straight-line vector ALU/move instructions,
  predication (`setp` and one-instruction `@pN` guards), and global/shared memory
  (`ldg`/`stg`/`lds`/`sts`). A seeded generator (`warpforge.randomtest`) renders
  assembly, seeds deterministic data memory, reserves safe address registers, runs
  the emulator, compares final registers, predicates, and global/shared memory, and
  reports the case seed; `python3 -m warpforge fuzz` runs it. Randomized
  control-flow/divergence programs remain a follow-up.
