# Warpforge

> A clean-room SIMT GPU you can understand end to end.

Warpforge is a long-lived project to design, simulate, compile for, and eventually implement a small tile-based SIMT GPU. The goal is not to compete with a modern GPU. The goal is to build a coherent GPU stack — ISA, assembler, compiler, simulator, debugger, RTL, and demos — where every layer is readable, testable, and fun to extend.

## Why Warpforge?

- Modern GPUs are opaque: too many layers, too much magic.
- Warpforge makes the whole stack visible: one instruction from kernel source to lane-level execution.
- Software-first: kernels run in the reference emulator long before any FPGA or silicon exists.
- Every layer is an invitation to contribute: instructions, tools, optimizations, kernels, board targets, docs.

## Stack

| Layer | Responsibility |
| --- | --- |
| Kernel language | Small shader-like language for expressing data-parallel work |
| Compiler / toolchain | Lowering, assembler, disassembler, linker, debug info |
| Reference emulator | Deterministic, readable execution and trace output |
| Cycle-ish simulator | Warp scheduling, caches, coalescing, occupancy, perf counters |
| RTL | SystemVerilog core and Verilator testbench |
| Hardware target | Small FPGA path, starting compute-only |
| Demos | Vector add, Mandelbrot, raytracer, particle sims, tiny NN inference |

## Status

Design phase. The first milestone is a reference emulator, assembler, and trace viewer that can run a simple vector-add kernel.

## Repository guide

- [Architecture](docs/architecture.md) — working draft of the machine and software stack.
- [Roadmap](docs/roadmap.md) — phases, milestones, and first tasks.

## Principles

1. Keep the ISA small enough to implement completely.
2. Make behavior deterministic and inspectable.
3. Build the simulator before the RTL; use it as the golden model.
4. Every layer ships with tests and a demo.
5. Avoid hardware specifics until the software model is useful.
6. Prefer readable, composable pieces over clever monoliths.

## License

TBD.
