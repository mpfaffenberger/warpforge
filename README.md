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

Phase 0 vertical slice is in place: a tiny 16-lane ISA, a standard-library Python
reference assembler/disassembler and emulator with execution traces, and a hand-written
vector-add example. Phase 1 has started with a shared-memory scratchpad (`lds`/`sts`), a
warp barrier (`bar`), predicate registers (`setp`), per-instruction predication (`@pN`),
assembler labels, predicated branches with a structured reconvergence stack
(`ssy`/`bra`/`sync`), and a host-side kernel runtime (`KernelRuntime`) for buffers,
copies, launches, and results, and the ISA now includes an integer multiply (`mul`).
The kernel library has a warp sum reduction (`warpforge.kernels.warp_reduce_sum`),
an inclusive warp prefix sum (`warpforge.kernels.warp_prefix_sum`), and a 4x4
matrix multiply (`warpforge.kernels.warp_matmul4`). Randomized ALU, predication, and global/shared memory instruction tests against an
independent spec oracle are in place (`python3 -m warpforge fuzz`), with randomized
control-flow programs still to come.

## Quickstart

Requires Python 3.11+ (standard library only). Run from the repository root:

```bash
python3 -m unittest discover -s tests -v
python3 -m warpforge assemble examples/vector_add.wfasm -o vector_add.wfbin
python3 -m warpforge disassemble vector_add.wfbin | head
python3 -m warpforge run examples/vector_add.wfasm --trace --dump 0x300:16
python3 -m warpforge run examples/shared_add.wfasm --trace --dump 0x300:16 --dump-shared 0x0:16
python3 -m warpforge run examples/predicated_add.wfasm --trace --dump 0x300:16
python3 -m warpforge run examples/divergent_select.wfasm --trace --dump 0x300:16
python3 -m warpforge fuzz --cases 50 --seed 1
```

The `run` commands execute the vector-add kernels and dump `C[0..15]` at `0x300`; the
shared-memory example also dumps the staged lane values from shared memory, the
predicated example only adds lanes where `B != 0`, and the divergent example takes a
guarded branch to an `if/else` over lanes and reconverges with `sync`. The `fuzz`
command checks seeded random ALU/predication/memory programs against the spec oracle.

## Repository guide

- [Architecture](docs/architecture.md) — working draft of the machine and software stack.
- [ISA v0](docs/isa.md) — instruction encoding, assembly syntax, object format, and emulator behavior.
- [Kernel runtime](docs/runtime.md) — buffers, launches, host/device copies, and results.
- [Kernel library](docs/kernels.md) — reusable kernels and host helpers: warp sum reduction, prefix sum, and 4x4 matrix multiply.
- [Randomized testing](docs/random_testing.md) — seeded random instruction and memory programs checked against a spec oracle.
- [Roadmap](docs/roadmap.md) — phases, milestones, and first tasks.
- [`warpforge/`](warpforge/) — reference assembler, disassembler, emulator, and CLI.
- [`examples/`](examples/) — hand-written kernels.

## Principles

1. Keep the ISA small enough to implement completely.
2. Make behavior deterministic and inspectable.
3. Build the simulator before the RTL; use it as the golden model.
4. Every layer ships with tests and a demo.
5. Avoid hardware specifics until the software model is useful.
6. Prefer readable, composable pieces over clever monoliths.

## Kernel runtime

`warpforge.runtime.KernelRuntime` manages named device buffers, host/device copies, and
kernel launches. Kernel source can reference buffers by name instead of hard-coded
addresses; [`examples/runtime_vector_add.wfasm`](examples/runtime_vector_add.wfasm) is a
runtime-managed version of vector add:

```python
from pathlib import Path

from warpforge import KernelRuntime

runtime = KernelRuntime()
runtime.alloc_buffer("A", list(range(1, 17)))
runtime.alloc_buffer("B", [100 * i for i in range(1, 17)])
c = runtime.alloc_buffer("C", 16)
runtime.load_program(Path("examples/runtime_vector_add.wfasm").read_text())
runtime.launch()
print(runtime.read_buffer(c))
```

See [docs/runtime.md](docs/runtime.md).

## Kernel library

`warpforge.kernels` holds small reusable kernels and host helpers: a single-warp
sum reduction and inclusive prefix sum that process input in 16-word chunks, plus
a 4x4 matrix multiply:

```python
from warpforge.kernels import warp_matmul4, warp_prefix_sum, warp_reduce_sum

print(warp_reduce_sum(list(range(1, 17))))  # 136
print(warp_prefix_sum([1, 2, 3, 4]))        # [1, 3, 6, 10]
a = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]
identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
print(warp_matmul4(a, identity) == a)       # True
```

See [docs/kernels.md](docs/kernels.md).

## Randomized instruction tests

`python3 -m warpforge fuzz --cases 50 --seed 1` generates seeded straight-line
programs from the vector ALU/move, predication, and `ldg`/`stg`/`lds`/`sts` memory
instructions, initializes safe address registers and deterministic data memory, runs
them in the emulator, and compares the final registers, predicates, and global/shared
memory with an independent spec oracle in `warpforge.oracle`. A mismatch reports the
seed and source to reproduce.

See [docs/random_testing.md](docs/random_testing.md).

## Trace viewer

The standard-library trace viewer reads emulator trace output and renders an aligned terminal table, a short summary, or a self-contained interactive HTML page:

```bash
python3 -m warpforge run examples/vector_add.wfasm --trace | python3 -m warpforge.traceview -
python3 -m warpforge.traceview trace.txt --summary
python3 -m warpforge.traceview trace.txt --html trace.html
```

See [docs/trace_viewer.md](docs/trace_viewer.md).

## License

TBD.
