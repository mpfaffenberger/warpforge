# Warpforge roadmap

The roadmap is deliberately incremental: each phase should produce something runnable, testable, or inspectable.

## Phase 0 — Foundations

- [x] Choose the initial warp width and register model.
- [x] Write `docs/isa.md` with instruction encodings and semantics.
- [x] Define assembly syntax and a binary object format.
- [x] Build a reference emulator with execution traces.
- [x] Build an assembler and disassembler.
- [x] Run a hand-written vector-add kernel and inspect the trace.

## Phase 1 — Useful software model

- [x] Add shared memory and barriers.
- [x] Add predication and a first divergence model.
  - [x] Predicate registers, `setp`, and per-instruction `@pN` execution masks.
  - [x] Predicated branches and a reconvergence stack.
- [x] Add a kernel runtime: buffers, launch, copy, results.
- [x] Add a trace viewer/visualizer.
- [x] Add a small kernel library: vector add, reduction, prefix sum, matrix multiply.
  - [x] Warp sum reduction kernel and host helper (`warpforge.kernels.warp_reduce_sum`).
  - [x] Prefix sum kernel.
  - [x] Matrix multiply kernel.
- [ ] Add randomized instruction tests against a spec oracle.
  - [x] Seeded random ALU and predication tests (`warpforge.oracle`, `python3 -m warpforge fuzz`).
  - [x] Seeded random global and shared memory tests (`ldg`/`stg`/`lds`/`sts`), including guards and initial data.
  - [ ] Seeded random control-flow and divergence tests (`ssy`/`bra`/`sync`).

## Phase 2 — Better simulation

- [ ] Add a cycle-ish scheduler and performance counters.
- [ ] Model caches, coalescing, bank conflicts, and occupancy.
- [ ] Add benchmark kernels and regression thresholds.
- [ ] Add a compact kernel language and compiler.
- [ ] Add debug info and source-line stepping.

## Phase 3 — RTL and co-simulation

- [ ] Write the first SystemVerilog core.
- [ ] Build a Verilator testbench.
- [ ] Run randomized programs against the golden model.
- [ ] Add a simple memory interface.
- [ ] Tape out the core to a small FPGA target.

## Phase 4 — Graphics and demos

- [ ] Add a shader-like stage and framebuffer target.
- [ ] Build Mandelbrot and raytracer demos.
- [ ] Build a particle simulation.
- [ ] Build a tiny neural-network inference demo.

## Phase 5 — Ecosystem

- [ ] Package manager / kernel registry.
- [ ] Board support packages.
- [ ] Documentation, tutorials, and reference designs.
- [ ] Community kernel and test suite.

## First three tasks

1. Pick warp width (16 vs 32) and write the first ISA draft.
2. Build the assembler/emulator loop for a single `add` instruction.
3. Add `vector_add` and a terminal trace viewer.
