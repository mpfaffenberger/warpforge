# Randomized instruction testing

Warpforge includes a seeded random instruction generator and an independent spec
oracle. Hand-written tests keep known examples stable; randomized tests compare the
reference emulator against a direct reading of [the ISA](isa.md) over a much wider
space of register values, immediates, shifts, memory accesses, and predicates. Every
case is deterministic from its seed, so any failure is reproducible.

## What is covered

The generator produces straight-line programs using the vector ALU/move,
predication, and memory instructions:

- `lid`, `movi`, `addi`, `shli`, `add`, `mul`
- `setp` with all six unsigned condition codes
- one-instruction `@pN` guards on any of the above, including guarded `setp` and
  guarded memory accesses
- inactive-lane preservation for vector registers, predicate registers, and memory
  writes
- global memory loads and stores (`ldg`, `stg`) and shared memory loads and stores
  (`lds`, `sts`)

For memory programs, each generated case starts with a short prologue that seeds
four reserved address registers (`v12`–`v15`): lane-strided and uniform address
bases for both global and shared memory. The uniform addresses deliberately collide
with lane 8's slot, exercising lane-order writes when active lanes share an address.
Random destination writes are confined to `v0`–`v11`, so the address registers keep
valid aligned addresses and generated programs never trap. Each case also seeds
deterministic initial data in the 16-word global region at `0x400` and the 16-word
shared region at `0x40`, including edge values such as `0`, `1`, and `0xFFFFFFFF`.

Each generated program is rendered as assembly, assembled, run in the reference
emulator, and compared with the spec oracle. The comparison checks the final value of
every lane in `v0`–`v15`, every predicate register `p0`–`p3`, the full global memory
space, and the full shared memory space. The oracle validates memory alignment and
range, models all-or-nothing store validation, and writes colliding store lanes in
ascending lane order.

## Running it

From the repository root:

```bash
python3 -m warpforge fuzz --cases 50 --seed 1
```

A passing run prints:

```text
passed 50 randomized instruction cases (base seed 1)
```

Case `N` uses seed `seed + N`. On a mismatch the command exits non-zero, prints the
first differing lanes, predicates, or memory words and the failing assembly source,
and includes the exact command to reproduce that single case, for example:

```bash
python3 -m warpforge fuzz --cases 1 --seed 17
```

## Python API

The generator and oracle are importable for use in tests or custom harnesses:

```python
from warpforge import SpecInstruction, check_case, execute_spec, generate_case

state = execute_spec([
    SpecInstruction("lid", rd=0),
    SpecInstruction("movi", rd=1, imm=-1),
    SpecInstruction("add", rd=2, ra=0, rb=1),
])
print(state.regs[2][0])  # 4294967295

case = generate_case(1234)
check_case(case)
```

- `warpforge.oracle.SpecInstruction` describes one structured instruction; `guard` is
  an optional predicate index.
- `execute_spec(instructions)` executes from reset (all registers, predicates, memory,
  and shared memory zero) and returns an `OracleState` with immutable `regs`, `preds`,
  `memory`, and `shared` tuples. `memory_size`, `shared_size`, `initial_memory`, and
  `initial_shared` optionally set the address-space sizes and starting words.
- `warpforge.randomtest.generate_case(seed)` returns a `RandomCase` containing the
  instructions, rendered assembly source, and deterministic `initial_memory` /
  `initial_shared` `(byte_address, word)` pairs.
- `warpforge.randomtest.check_case(case)` assembles and runs the case, raising
  `RandomTestFailure` with the seed, mismatch details, and source on failure.
- `warpforge.randomtest.run_random_tests(cases, seed)` runs `seed + 0` through
  `seed + cases - 1` and returns the generated cases.

## Limits and follow-ups

The oracle deliberately models only the subset above; it does not call emulator code.
Trapping memory accesses are covered by oracle unit tests, while generated memory
programs stay within safe address ranges. Randomized control-flow/divergence
programs (`ssy`, `bra`, `sync`) need an oracle model of branches and the reconvergence
stack and are a natural follow-up on the same framework.
